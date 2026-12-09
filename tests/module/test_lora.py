"""LoRA on the v1 linears: PEFT numerics, freezing, checkpoint I/O, from-scratch init and merging.

TestLoRALinear
    test_forward_matches_peft: forward is PEFT's with the same A / B, gradients included, and a zero lora_B is
        a no-op.
    test_merge_into_base: the merged linear reproduces the LoRALinear forward.
    test_lora_dropout: the dropout drops the adapter's input only, and only in train mode.
    test_lora_dropout_recompute_rng: activation checkpointing with the RNG state kept recomputes with the
        dropout mask of the first forward.
    test_lora_A_init: lora_A gets the bounds of the ``nn.Linear`` init, which is PEFT's as well.
TestApplyLoRA
    test_config_validation: rank, lora_alpha, lora_dropout and the module names are checked when configured.
    test_target_matching_component: a target is a whole last name component, as PEFT matches it.
    test_default_targets_cover_linear_attention: the default targets wrap the linear-attention projections of a
        hybrid model.
    test_preexisting_freeze_is_preserved: what was frozen before LoRA stays frozen, adapters included.
    test_partial_adapter_and_missing_base_do_not_reset: a half-loaded adapter is reported, and a missing base
        weight is not taken for an adapter.
    test_mtp_eh_proj_hf_keys: an adapter key follows the key rules of its base parameter.
    test_freeze_language_conflicts_with_lora: freeze_language cannot be combined with lora_cfg.
    test_rl_worker_config_rejects_lora: an RL training worker cannot be configured with lora_cfg, its weight
        sync not publishing adapters.
    test_absorbed_mla_target_is_rejected: kv_b_proj is rejected, its base weight being read directly.
    test_unsupported_targets_are_rejected: a target that is not a plain linear, or that matches nothing.
    test_targets_and_freezing: every target linear is wrapped and only the adapter stays trainable.
    test_hf_keys: wrapping keeps the checkpoint keys of every base parameter and names the adapter as PEFT
        does.
    test_init_weights_keeps_adapter_init: default_init_weights initializes the base and leaves lora_B at zero
        and lora_A as initialized.
    test_from_hf: a checkpoint without the adapter leaves the stored parameters (the head included) as they
        are, and one with it restores the adapter.
    test_from_hf_incomplete_checkpoint_is_reported: half an adapter is an error, a missing base weight is
        reported instead of being hidden.
TestLoRAOptimizers
    test_optimizers_take_the_adapter_only: AdamW and Muon group the adapters and nothing frozen.
    test_muon_split_hook_on_wrapped_projection: a wrapped projection still answers the Muon split hook.
TestLoRAFSDP
    test_lora_dropout_forces_recompute_rng_in_dense_and_moe: with LoRA dropout the layers are checkpointed with
        the RNG state kept, whatever FSDPConfig says.
    test_frozen_fp32_declaration_keeps_fp32: a parameter declared as fp32 stays fp32 although LoRA freezes it.
    test_merge_lora_under_fsdp: merged shards equal base + scaling * B @ A and the model loss is unchanged.
    test_merge_lora_with_weights_kept_between_forwards: the same when the units keep their all-gathered weights
        between forwards, as the last MoE layer does: the merge lands in the weights, not in that copy.
TestLoRAResume
    test_resume_after_dcp_matches_continuous_training: a DCP checkpoint restores the trained adapter and its
        optimizer state, so the resumed engine continues where the continuous one is.
"""

import os
import tempfile
from pathlib import Path
from unittest.mock import patch

import peft
import pytest
import torch
import torch.distributed as dist
from safetensors.torch import save_file
from torch import nn
from torch.distributed.fsdp import FSDPModule
from torch.distributed.tensor import DTensor, Replicate
from torch.utils.checkpoint import checkpoint

from xtuner._testing import DeterministicDDPTestCase
from xtuner.v1.config import AdamWConfig, FSDPConfig, MuonConfig
from xtuner.v1.data_proto import SequenceContext
from xtuner.v1.engine.train_engine import TrainEngine
from xtuner.v1.loss import CELossConfig
from xtuner.v1.model.base import ModelItem
from xtuner.v1.model.dense.qwen3 import Qwen3DenseConfig
from xtuner.v1.module.attention import GatedDeltaNet, MHAConfig
from xtuner.v1.module.linear.linear import _Linear
from xtuner.v1.module.lora import LoRAConfig, LoRALinear, is_lora_param, match_target_modules


TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


def _tiny_cfg(lora_cfg: LoRAConfig | None = None) -> Qwen3DenseConfig:
    cfg = Qwen3DenseConfig(
        vocab_size=128,
        max_position_embeddings=4096,
        eos_token_id=2,
        bos_token_id=1,
        num_hidden_layers=2,
        hidden_size=64,
        intermediate_size=128,
        rms_norm_eps=1e-6,
        hidden_act="silu",
        compile_cfg=False,
        attention=MHAConfig(num_attention_heads=4, num_key_value_heads=2, head_dim=16, rms_norm_eps=1e-6),
    )
    cfg.lora_cfg = lora_cfg
    return cfg


def _tiny_moe_cfg(lora_cfg: LoRAConfig | None = None):
    from xtuner.v1.model.moe.qwen3 import Qwen3MoEConfig
    from xtuner.v1.module.router.greedy import GreedyRouterConfig

    return Qwen3MoEConfig(
        vocab_size=32,
        max_position_embeddings=32,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
        num_hidden_layers=2,
        hidden_size=16,
        intermediate_size=32,
        rms_norm_eps=1e-6,
        rope_theta=1e6,
        hidden_act="silu",
        attention=MHAConfig(num_attention_heads=2, num_key_value_heads=1, head_dim=8, qk_norm=True),
        tie_word_embeddings=False,
        n_routed_experts=4,
        n_shared_experts=0,
        num_experts_per_tok=2,
        first_k_dense_replace=0,
        hidden_factor=1.0,
        moe_intermediate_size=8,
        router=GreedyRouterConfig(scoring_func="softmax", norm_topk_prob=True, router_scaling_factor=1.0),
        ep_size=1,
        expert_tp_size=1,
        dispatcher=None,
        compile_cfg=False,
        balancing_loss_cfg=None,
        z_loss_cfg=None,
        lora_cfg=lora_cfg,
    )


def _adapters(model) -> list[LoRALinear]:
    return [module for module in model.modules() if isinstance(module, LoRALinear)]


def _hf_tensors(model) -> dict[str, torch.Tensor]:
    return {key: param for name, param in model.named_parameters() for key in model.to_hf_key_list(name)}


def _write_checkpoint(model, path: Path, adapters: bool, drop: tuple[str, ...] = ()) -> None:
    """Lay the model's parameters out as a HF checkpoint, the layout
    ``HFCheckpointLoader`` reads, without the keys in ``drop``."""
    path.mkdir()
    tensors = {
        key: tensor
        for key, tensor in _hf_tensors(model).items()
        if (adapters or not is_lora_param(key)) and key not in drop
    }
    save_file({key: tensor.detach().contiguous() for key, tensor in tensors.items()}, str(path / "model.safetensors"))


def _loss(model, ids: torch.Tensor) -> torch.Tensor:
    seq_ctx = SequenceContext.from_input_ids((ids[:, :-1],))
    loss_cfg = CELossConfig(mode="eager")
    loss_ctx = loss_cfg.build(data={"shifted_labels": ids[:, 1:]}, sp_mesh=None)
    loss_ctx = loss_cfg.loss_ctx_cls.build_batches([loss_ctx])[0]
    return model(seq_ctx, {"lm": loss_ctx}).loss


def _local(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.to_local() if isinstance(tensor, DTensor) else tensor


def _train_step(engine: TrainEngine, ids: torch.Tensor) -> None:
    """One optimizer step of the engine on ``ids`` (batch 1), as the trainer
    runs it."""
    loss_cfg = CELossConfig()
    loss_ctx = loss_cfg.build(data={"shifted_labels": ids.clone()}, sp_mesh=None)
    loss_ctx = loss_cfg.loss_ctx_cls.build_batches([loss_ctx])[0]
    seq_ctx = SequenceContext.from_input_ids((ids,), device="cuda")
    engine.train_step([ModelItem(seq_ctx=seq_ctx, loss_ctx={"lm": loss_ctx})])
    engine.step_optimizer(engine.clip_grad_norm())


class TestLoRALinear:
    def test_forward_matches_peft(self):
        torch.manual_seed(0)
        base = _Linear(32, 48, bias=False).double()
        layer = LoRALinear(base, LoRAConfig(rank=8, lora_alpha=16)).double()
        x = torch.randn(5, 19, 32, dtype=torch.float64)
        # an untrained adapter does not change the output
        torch.testing.assert_close(layer(x), base(x), rtol=0, atol=0)

        with torch.no_grad():
            layer.lora_A.weight.normal_()
            layer.lora_B.weight.normal_()
        peft_layer = peft.tuners.lora.Linear(base, "default", r=8, lora_alpha=16)
        with torch.no_grad():
            peft_layer.lora_A["default"].weight.copy_(layer.lora_A.weight)
            peft_layer.lora_B["default"].weight.copy_(layer.lora_B.weight)
        torch.testing.assert_close(layer(x), peft_layer(x), rtol=0, atol=0)

        # ... and so are the gradients of the input and of A / B under the same upstream gradient
        ours, theirs = x.clone().requires_grad_(True), x.clone().requires_grad_(True)
        upstream = torch.randn(5, 19, 48, dtype=torch.float64)
        layer(ours).backward(upstream)
        peft_layer(theirs).backward(upstream)
        torch.testing.assert_close(ours.grad, theirs.grad, rtol=0, atol=0)
        torch.testing.assert_close(layer.lora_A.weight.grad, peft_layer.lora_A["default"].weight.grad, rtol=0, atol=0)
        torch.testing.assert_close(layer.lora_B.weight.grad, peft_layer.lora_B["default"].weight.grad, rtol=0, atol=0)

    def test_merge_into_base(self):
        torch.manual_seed(0)
        base = _Linear(32, 48, bias=False).double()
        layer = LoRALinear(base, LoRAConfig(rank=8, lora_alpha=16)).double()
        with torch.no_grad():
            base.weight.normal_()
            layer.lora_A.weight.normal_()
            layer.lora_B.weight.normal_()
        x = torch.randn(5, 19, 32, dtype=torch.float64)
        expected = layer(x)
        merged = layer.merge_into_base()
        assert merged is base
        torch.testing.assert_close(merged(x), expected)

    def test_lora_dropout(self):
        torch.manual_seed(0)
        base = _Linear(32, 48, bias=False).double()
        layer = LoRALinear(base, LoRAConfig(rank=8, lora_alpha=16, lora_dropout=0.5)).double()
        with torch.no_grad():
            layer.lora_B.weight.normal_()  # a trained adapter, so the update is visible
        x = torch.randn(2, 7, 32, dtype=torch.float64)

        # in eval mode the dropout is off
        layer.eval()
        full = layer(x)
        dropout, layer.lora_dropout = layer.lora_dropout, nn.Identity()
        torch.testing.assert_close(layer(x), full, rtol=0, atol=0)
        layer.lora_dropout = dropout

        # in train mode it drops the update's input at random...
        layer.train()
        assert not torch.equal(layer(x), layer(x))
        assert not torch.equal(layer(x), full)
        # ... and nothing else: dropping the whole update leaves the base output as it is
        layer.lora_dropout.p = 1.0
        torch.testing.assert_close(layer(x), base(x), rtol=0, atol=0)

    def test_lora_dropout_recompute_rng(self):
        def run(mode: str):
            torch.manual_seed(0)
            layer = LoRALinear(
                _Linear(8, 6, bias=False).double(),
                LoRAConfig(rank=3, lora_alpha=6, lora_dropout=0.5),
            ).double()
            with torch.no_grad():
                layer.lora_A.weight.normal_()
                layer.lora_B.weight.normal_()
            x = torch.randn(2, 5, 8, dtype=torch.float64, requires_grad=True)
            upstream = torch.randn(2, 5, 6, dtype=torch.float64)
            torch.manual_seed(123)
            if mode == "plain":
                output = layer(x)
            else:
                output = checkpoint(
                    layer,
                    x,
                    use_reentrant=True,
                    preserve_rng_state=mode == "preserved",
                )
            output.backward(upstream)
            return output.detach(), x.grad, layer.lora_A.weight.grad, layer.lora_B.weight.grad

        expected = run("plain")
        restored = run("preserved")
        for actual, reference in zip(restored, expected):
            torch.testing.assert_close(actual, reference, rtol=0, atol=0)

        # The comparison is sensitive to the mask mismatch that this guard prevents.
        broken = run("unpreserved")
        assert any(not torch.equal(actual, reference) for actual, reference in zip(broken, expected))

    def test_lora_A_init(self):
        # kaiming (the ``nn.Linear`` default, PEFT's as well) bounds |A| by 1 / sqrt(fan_in); a 64 x 512 draw
        # comes close to that bound
        in_features, rank = 512, 64
        bound = in_features**-0.5
        layer = LoRALinear(_Linear(in_features, 16, bias=False), LoRAConfig(rank=rank, lora_alpha=16))
        assert layer.lora_A.weight.abs().max() <= bound
        assert layer.lora_A.weight.abs().max() > 0.9 * bound


class TestApplyLoRA:
    def test_config_validation(self):
        invalid_configs = (
            {"rank": 0, "lora_alpha": 8},
            {"rank": -1, "lora_alpha": 8},
            {"rank": 4, "lora_alpha": 0},
            {"rank": 4, "lora_alpha": 8, "lora_dropout": -0.1},
            {"rank": 4, "lora_alpha": 8, "lora_dropout": 1.1},
            {"rank": 4, "lora_alpha": 8, "target_modules": ("",)},
        )
        for kwargs in invalid_configs:
            with pytest.raises(ValueError):
                LoRAConfig(**kwargs)

    def test_target_matching_component(self):
        modules = [(name, nn.Identity()) for name in ("b_proj", "encoder.b_proj", "encoder.q_b_proj", "xb_proj")]
        assert match_target_modules(modules, ("b_proj",)) == ["b_proj", "encoder.b_proj"]

    def test_default_targets_cover_linear_attention(self):
        from xtuner.v1.model.dense.qwen3_5_text import Qwen3_5_VLTextDenseConfig
        from xtuner.v1.module.attention import GatedDeltaNetConfig
        from xtuner.v1.module.rope import RopeParametersConfig

        # a hybrid model in the shape of Qwen3.5: every fourth layer is full attention, the rest linear
        cfg = Qwen3_5_VLTextDenseConfig(
            vocab_size=128,
            max_position_embeddings=4096,
            eos_token_id=2,
            num_hidden_layers=4,
            hidden_size=64,
            intermediate_size=128,
            rms_norm_eps=1e-6,
            hidden_act="silu",
            tie_word_embeddings=True,
            attention=MHAConfig(
                with_gate=True,
                num_attention_heads=4,
                num_key_value_heads=2,
                head_dim=16,
                qk_norm=True,
                rms_norm_eps=1e-6,
                rms_norm_type="zero_centered",
            ),
            linear_attention=GatedDeltaNetConfig(
                num_value_heads=4,
                num_key_heads=4,
                key_head_dim=16,
                value_head_dim=16,
                conv_kernel_dim=4,
                hidden_act="silu",
                rms_norm_eps=1e-6,
            ),
            rope_parameters_cfg=RopeParametersConfig(
                rope_theta=10000000.0, rope_type="qwen3_vl", mrope_section=[11, 11, 10], partial_rotary_factor=0.25
            ),
            compile_cfg=False,
        )
        cfg.lora_cfg = LoRAConfig(rank=4, lora_alpha=8)
        with torch.device("meta"):
            model = cfg.build()

        wrapped = {}
        for name, module in model.named_modules():
            if isinstance(module, LoRALinear):
                wrapped.setdefault(".".join(name.split(".")[:2]), set()).add(name.rsplit(".", 1)[-1])
        mlp = {"gate_proj", "up_proj", "down_proj"}
        assert wrapped["layers.0"] == mlp | {"in_proj_qkv", "in_proj_z", "out_proj"}
        assert wrapped["layers.1"] == wrapped["layers.2"] == wrapped["layers.0"]
        assert wrapped["layers.3"] == mlp | {"q_proj", "k_proj", "v_proj", "o_proj"}
        assert {name for name, param in model.named_parameters() if param.requires_grad} == {
            name for name, _ in model.named_parameters() if is_lora_param(name)
        }

    def test_preexisting_freeze_is_preserved(self):
        model = _tiny_cfg().build()
        model.layers["0"].mlp.requires_grad_(False)
        model.layers["0"].input_layernorm.requires_grad_(False)
        model.config.lora_cfg = LoRAConfig(rank=4, lora_alpha=8, trainable_modules=("norm",))
        model.apply_lora()

        for target in ("gate_proj", "up_proj", "down_proj"):
            adapter = getattr(model.layers["0"].mlp, target)
            assert not adapter.lora_A.weight.requires_grad
            assert not adapter.lora_B.weight.requires_grad
        assert model.layers["0"].self_attn.q_proj.lora_A.weight.requires_grad
        assert not model.layers["0"].input_layernorm.weight.requires_grad
        assert model.layers["1"].input_layernorm.weight.requires_grad
        assert model.norm.weight.requires_grad

    def test_partial_adapter_and_missing_base_do_not_reset(self):
        model = _tiny_cfg(LoRAConfig(rank=4, lora_alpha=8)).build()
        name = "layers.0.mlp.down_proj"
        layer = model.layers["0"].mlp.down_proj
        with torch.no_grad():
            layer.lora_A.weight.fill_(7)
            layer.lora_B.weight.fill_(3)

        with pytest.raises(RuntimeError, match="Incomplete LoRA adapter"):
            model._init_lora_params({f"{name}.lora_B.weight"})
        assert torch.equal(layer.lora_A.weight, torch.full_like(layer.lora_A.weight, 7))
        assert torch.equal(layer.lora_B.weight, torch.full_like(layer.lora_B.weight, 3))

        initialized = model._init_lora_params({f"{name}.base.weight"})
        assert initialized == set()
        assert torch.equal(layer.lora_A.weight, torch.full_like(layer.lora_A.weight, 7))
        assert torch.equal(layer.lora_B.weight, torch.full_like(layer.lora_B.weight, 3))

    def test_mtp_eh_proj_hf_keys(self):
        from xtuner.v1.model.moe.qwen3_5_text import Qwen3_5_VLTextMoE, Qwen3_5_VLTextMoE35BA3BConfig

        mapper = object.__new__(Qwen3_5_VLTextMoE)
        mapper.config = Qwen3_5_VLTextMoE35BA3BConfig()
        assert mapper.to_hf_key_list("mtp_block.layers.0.eh_proj.weight") == ["mtp.fc.weight"]
        assert mapper.to_hf_key_list("mtp_block.layers.0.eh_proj.lora_A.weight") == ["mtp.fc.lora_A.weight"]
        assert mapper.to_hf_key_list("mtp_block.layers.0.eh_proj.lora_B.weight") == ["mtp.fc.lora_B.weight"]

    def test_freeze_language_conflicts_with_lora(self):
        from xtuner.v1.model import Qwen3_5_VLDense0P8BConfig

        config = Qwen3_5_VLDense0P8BConfig(freeze_language=True, compile_cfg=False)
        config.text_config.lora_cfg = LoRAConfig(rank=4, lora_alpha=8)
        with torch.device("meta"), pytest.raises(ValueError, match="freeze_language=True"):
            config.build()

    def test_rl_worker_config_rejects_lora(self):
        # weight sync publishes the training weights under their HF names; an adapter would be sent as keys
        # the rollout engine does not load, so the worker refuses the configuration
        from xtuner.v1.config.optim import LRConfig
        from xtuner.v1.model import Qwen3_5_VLDense0P8BConfig
        from xtuner.v1.rl.loss import GRPOLossConfig
        from xtuner.v1.rl.trainer.worker import WorkerConfig

        def worker_config(model_cfg):
            return WorkerConfig(
                model_cfg=model_cfg,
                optim_cfg=AdamWConfig(lr=1e-6),
                loss_cfg=GRPOLossConfig(policy_loss_cfg={"loss_type": "vanilla"}),
                lr_cfg=LRConfig(lr_type="constant", warmup_ratio=0),
                fsdp_cfg=FSDPConfig(),
                load_from="unused",
                pack_max_length=2048,
            )

        worker_config(_tiny_cfg())  # the same worker without LoRA is accepted
        with pytest.raises(ValueError, match="lora_cfg is not supported in RL training"):
            worker_config(_tiny_cfg(LoRAConfig(rank=4, lora_alpha=8)))
        compose_cfg = Qwen3_5_VLDense0P8BConfig(compile_cfg=False)
        compose_cfg.text_config.lora_cfg = LoRAConfig(rank=4, lora_alpha=8)
        with pytest.raises(ValueError, match="lora_cfg is not supported in RL training"):
            worker_config(compose_cfg)

    def test_absorbed_mla_target_is_rejected(self):
        model = _tiny_cfg().build()
        model.layers["0"].self_attn.kv_b_proj = _Linear(64, 64, bias=False)
        model.config.lora_cfg = LoRAConfig(rank=4, lora_alpha=8, target_modules=("kv_b_proj",))
        with pytest.raises(NotImplementedError, match="absorbed MLA"):
            model.apply_lora()

    def test_unsupported_targets_are_rejected(self):
        # a target that is not a plain linear
        with pytest.raises(TypeError, match="expected a plain linear layer"):
            _tiny_cfg(LoRAConfig(rank=4, lora_alpha=8, target_modules=("norm",))).build()
        # a target that names nothing
        with pytest.raises(ValueError, match="No module matches"):
            _tiny_cfg(LoRAConfig(rank=4, lora_alpha=8, target_modules=("no_such_proj",))).build()

    def test_targets_and_freezing(self):
        model = _tiny_cfg(LoRAConfig(rank=4, lora_alpha=8)).build()
        wrapped = [name for name, module in model.named_modules() if isinstance(module, LoRALinear)]
        assert len(wrapped) == model.config.num_hidden_layers * len(TARGETS)
        assert all(name.endswith(TARGETS) for name in wrapped)
        lora_params = {name for name, _ in model.named_parameters() if is_lora_param(name)}
        assert {name for name, param in model.named_parameters() if param.requires_grad} == lora_params
        assert all((module.lora_B.weight == 0).all() for module in _adapters(model))

        # ``trainable_modules`` keeps the parameters of the modules it names
        model = _tiny_cfg(LoRAConfig(rank=4, lora_alpha=8, trainable_modules=("norm",))).build()
        extra = {name for name, param in model.named_parameters() if param.requires_grad} - lora_params
        norms = ("norm.weight",) + tuple(
            f"layers.{i}.{norm}.weight"
            for i in range(model.config.num_hidden_layers)
            for norm in ("input_layernorm", "post_attention_layernorm")
        )
        assert extra == set(norms)

    def test_hf_keys(self):
        plain = _tiny_cfg().build()
        lora = _tiny_cfg(LoRAConfig(rank=4, lora_alpha=8)).build()
        plain_keys = {key for name in plain.state_dict() for key in plain.to_hf_key_list(name)}
        lora_keys = {name: lora.to_hf_key_list(name) for name in lora.state_dict()}
        # wrapping keeps the checkpoint key of every base parameter
        base_keys = {key for name, keys in lora_keys.items() if not is_lora_param(name) for key in keys}
        assert base_keys == plain_keys
        # and the adapter keys are the target linears' keys with a ``lora_A`` / ``lora_B`` segment inserted
        targets = tuple(f".{target}.weight" for target in TARGETS)
        expected = {
            f"{key[: -len('.weight')]}.lora_{adapter}.weight"
            for key in plain_keys
            if key.endswith(targets)
            for adapter in ("A", "B")
        }
        adapter_keys = {key for name, keys in lora_keys.items() if is_lora_param(name) for key in keys}
        assert adapter_keys == expected

    def test_init_weights_keeps_adapter_init(self):
        # default_init_weights initializes the base and leaves lora_B at zero and lora_A as its init made it
        # (hidden 64, rank 4)
        bound = 64**-0.5
        model = _tiny_cfg(LoRAConfig(rank=4, lora_alpha=8)).build()
        base = model.layers["0"].mlp.down_proj.base.weight.detach().clone()
        model.init_weights()  # raises if a parameter is left uninitialized
        # the base gets the plain N(0, 0.02) once, through its own linear
        initialized = model.layers["0"].mlp.down_proj.base.weight
        assert not torch.equal(initialized, base) and 0.01 < initialized.float().std() < 0.04
        assert all((module.lora_B.weight == 0).all() for module in _adapters(model))
        assert all((module.lora_A.weight != 0).any() for module in _adapters(model))
        assert all(module.lora_A.weight.abs().max() <= bound for module in _adapters(model))
        assert any(module.lora_A.weight.abs().max() > 0.9 * bound for module in _adapters(model))

    def test_from_hf(self, tmp_path):
        torch.manual_seed(0)
        plain = _tiny_cfg().build()
        plain.init_weights()
        _write_checkpoint(plain, tmp_path / "base", adapters=False)

        # A checkpoint without the adapter loads like a plain model: every stored parameter, the head
        # included, comes out as it went in, and only the adapter is initialized.
        lora_cfg = LoRAConfig(rank=4, lora_alpha=8)
        model = _tiny_cfg(lora_cfg).build()
        assert not any(model.from_hf(str(tmp_path / "base"))[1:])
        stored = _hf_tensors(model)
        assert {key for key in stored if not is_lora_param(key)} == set(_hf_tensors(plain))
        for key, tensor in _hf_tensors(plain).items():
            assert torch.equal(stored[key], tensor), key
        assert all((module.lora_B.weight == 0).all() for module in _adapters(model))
        assert all((module.lora_A.weight != 0).any() for module in _adapters(model))

        # A checkpoint that carries the adapter restores it instead of initializing a new one.
        with torch.no_grad():
            for module in _adapters(model):
                module.lora_B.weight.normal_()
        _write_checkpoint(model, tmp_path / "lora", adapters=True)
        reloaded = _tiny_cfg(lora_cfg).build()
        assert not any(reloaded.from_hf(str(tmp_path / "lora"))[1:])
        for (name, param), (other, expected) in zip(model.named_parameters(), reloaded.named_parameters()):
            assert name == other and torch.equal(param, expected), name

    def test_from_hf_incomplete_checkpoint_is_reported(self, tmp_path):
        torch.manual_seed(0)
        lora_cfg = LoRAConfig(rank=4, lora_alpha=8)
        model = _tiny_cfg(lora_cfg).build()
        model.init_weights()
        keys = set(_hf_tensors(model))
        lora_b_key = next(key for key in keys if key.endswith("layers.0.mlp.down_proj.lora_B.weight"))
        base_key = next(key for key in keys if key.endswith("layers.0.mlp.down_proj.weight"))

        # half an adapter is an error, not completed with a fresh half
        _write_checkpoint(model, tmp_path / "half", adapters=True, drop=(lora_b_key,))
        with pytest.raises(RuntimeError, match="Incomplete LoRA adapter"):
            _tiny_cfg(lora_cfg).build().from_hf(str(tmp_path / "half"))

        # a missing base weight is reported like any other missing key; what the checkpoint does have is loaded
        _write_checkpoint(model, tmp_path / "no_base", adapters=True, drop=(base_key,))
        reloaded = _tiny_cfg(lora_cfg).build()
        with pytest.raises(RuntimeError, match="Missing keys"):
            reloaded.from_hf(str(tmp_path / "no_base"))
        _, unloaded, missing = reloaded.from_hf(str(tmp_path / "no_base"), strict=False)
        assert missing == {base_key} and unloaded == {"layers.0.mlp.down_proj.base.weight"}
        expected = dict(model.named_parameters())
        for name, param in reloaded.named_parameters():
            if name != "layers.0.mlp.down_proj.base.weight":
                assert torch.equal(param, expected[name]), name


class TestLoRAOptimizers:
    def test_optimizers_take_the_adapter_only(self):
        # Both optimizers select by ``requires_grad``. Muon routes by shape: the adapter matrices go to its
        # matrix group and the modules ``trainable_modules`` names to its AdamW group.
        model = _tiny_cfg(LoRAConfig(rank=4, lora_alpha=8, trainable_modules=("norm",))).build()
        trainable = {id(param) for param in model.parameters() if param.requires_grad}
        adapters = {id(adapter.lora_A.weight) for adapter in _adapters(model)}
        adapters |= {id(adapter.lora_B.weight) for adapter in _adapters(model)}

        # the optimizers themselves need DTensor parameters and a process group; only their inputs matter here
        with patch("xtuner.v1.config.optim.AdamW") as adamw, patch("xtuner.v1.config.optim.dist"):
            AdamWConfig().build(model)
        assert {id(param) for param in adamw.call_args.args[0]} == trainable

        with patch("xtuner.v1.config.optim.Muon") as muon, patch("xtuner.v1.config.optim.dist"):
            MuonConfig().build(model)
        groups = muon.call_args.args[0]
        assert {id(param) for group in groups if "algorithm" not in group for param in group["params"]} == adapters
        assert {id(param) for group in groups if group.get("algorithm") == "adamw" for param in group["params"]} == (
            trainable - adapters
        )

    def test_muon_split_hook_on_wrapped_projection(self):
        # Muon asks the attention modules for the row blocks of their fused projections, and those hooks
        # read ``projection.weight``: the wrapped projection answers with its (frozen) base weight.
        attn = GatedDeltaNet(
            hidden_size=64,
            num_value_heads=4,
            num_key_heads=4,
            key_head_dim=16,
            value_head_dim=16,
            conv_kernel_dim=4,
            hidden_act="silu",
            rms_norm_eps=1e-6,
        )
        splits = attn.get_muon_split_sizes()
        attn.in_proj_qkv = LoRALinear(attn.in_proj_qkv, LoRAConfig(rank=4, lora_alpha=8))
        assert attn.get_muon_split_sizes() == splits


class TestLoRAFSDP(DeterministicDDPTestCase):
    @property
    def world_size(self) -> int:
        return int(os.getenv("XTUNER_TEST_WORLD_SIZE", "2"))

    def test_lora_dropout_forces_recompute_rng_in_dense_and_moe(self):
        self.create_pg("cuda")
        lora_cfg = LoRAConfig(rank=4, lora_alpha=8, lora_dropout=0.5)
        fsdp_cfg = FSDPConfig(
            recompute_ratio=1.0,
            torch_compile=False,
            checkpoint_preserve_rng_state=False,
        )
        cases = (
            (_tiny_cfg(lora_cfg), "xtuner.v1.model.dense.dense.apply_activation_checkpointing"),
            (_tiny_moe_cfg(lora_cfg), "xtuner.v1.model.moe.moe.apply_activation_checkpointing"),
        )
        for config, checkpoint_path in cases:
            with torch.device("meta"):
                model = config.build()
            with patch(checkpoint_path, side_effect=lambda layer, preserve_rng_state: layer) as checkpointing:
                model.fully_shard(fsdp_cfg)
            assert checkpointing.call_count > 0
            assert all(call.kwargs["preserve_rng_state"] for call in checkpointing.call_args_list)

    def test_frozen_fp32_declaration_keeps_fp32(self):
        # As in training, the model is built in bf16. The first layer's input norm declares fp32 and is frozen
        # by LoRA: it must still be stored in fp32, or loading rounds the fp32 values of a checkpoint to bf16,
        # and it must stay frozen.
        self.create_pg("cuda")
        with torch.device("meta"):
            model = _tiny_cfg(LoRAConfig(rank=8, lora_alpha=16)).build()
        model.layers["0"].input_layernorm.fp32_param_names = ("weight",)
        model = model._to_device_dtype(dtype=torch.bfloat16, skip_buffers_dtype=True)
        model.fully_shard(FSDPConfig(recompute_ratio=0.0, torch_compile=False))
        weight = model.layers["0"].input_layernorm.weight
        assert weight.dtype == torch.float32 and not weight.requires_grad
        assert isinstance(weight, DTensor) and all(isinstance(p, Replicate) for p in weight.placements)
        assert model.layers["1"].input_layernorm.weight.dtype == torch.bfloat16

    def _merge_under_fsdp(self, reshard_after_forward: bool) -> None:
        self.create_pg("cuda")
        torch.manual_seed(0)
        lora_cfg = LoRAConfig(rank=8, lora_alpha=16)
        with torch.device("meta"):
            model = _tiny_cfg(lora_cfg).build()
        model.fully_shard(
            FSDPConfig(reshard_after_forward=reshard_after_forward, recompute_ratio=0.0, torch_compile=False)
        )
        model.init_weights()
        with torch.no_grad():  # a non-trivial adapter, so a wrong scatter would show
            for module in _adapters(model):
                module.lora_B.weight.normal_(std=1e-2)
        model.eval()
        ids = torch.randint(0, 128, (1, 32), device="cuda")
        layer = model.layers["0"].mlp.down_proj
        weight, lora_A, lora_B = layer.base.weight, layer.lora_A.weight, layer.lora_B.weight
        assert all(isinstance(param, DTensor) for param in (weight, lora_A, lora_B))
        expected = weight.full_tensor() + (lora_B.full_tensor() @ lora_A.full_tensor()) * layer.scaling
        loss = _loss(model, ids).item()

        model.merge_lora()
        assert not _adapters(model)
        assert isinstance(model.layers["0"].mlp.down_proj, _Linear)
        # every rank gathers the same whole matrices, so the sum is bitwise on each shard
        assert torch.equal(model.layers["0"].mlp.down_proj.weight.full_tensor(), expected)
        torch.testing.assert_close(_loss(model, ids), torch.tensor(loss, device="cuda"), rtol=1e-4, atol=1e-4)
        # The merge sits in the weight itself, not only in the all-gathered copy a unit hands out until it reshard()s
        for module in model.modules():
            if isinstance(module, FSDPModule):
                module.reshard()
        assert torch.equal(model.layers["0"].mlp.down_proj.weight.full_tensor(), expected)

    def test_merge_lora_under_fsdp(self):
        self._merge_under_fsdp(reshard_after_forward=True)

    def test_merge_lora_with_weights_kept_between_forwards(self):
        # A unit with ``reshard_after_forward=False``, as the last layer of the MoE models, hands out the weights it
        # all-gathered until it reshard()s: the merge must be written into the weights, not into that copy.
        self._merge_under_fsdp(reshard_after_forward=False)


class TestLoRAResume(DeterministicDDPTestCase):
    @property
    def world_size(self) -> int:
        return int(os.getenv("XTUNER_TEST_WORLD_SIZE", "2"))

    def test_resume_after_dcp_matches_continuous_training(self):
        # train 1 step -> save_dcp -> a fresh engine load_dcp -> 1 more step equals 2 steps in one engine.
        # The checkpoint has the frozen parameters left out (``dcp_ignore_frozen_params``), as in training:
        # the saved adapter and its optimizer state must come back, not a re-initialized adapter.
        self.create_pg("cuda")
        torch.accelerator.set_device_index(int(dist.get_rank()))

        def build_engine(lr: float) -> TrainEngine:
            return TrainEngine(
                model_cfg=_tiny_cfg(LoRAConfig(rank=8, lora_alpha=16)),
                optim_cfg=AdamWConfig(lr=lr),
                fsdp_cfg=FSDPConfig(recompute_ratio=0.0, torch_compile=False),
            )

        with tempfile.TemporaryDirectory() as tmpdir:
            syncdir = [tmpdir]
            dist.broadcast_object_list(syncdir, src=0)
            weights_dir = Path(syncdir[0]) / "weights"
            ids = torch.arange(32, device="cuda").reshape(1, -1)

            torch.manual_seed(1234)
            engine = build_engine(1e-4)
            engine.init_model_weights()
            _train_step(engine, ids)
            dist.barrier()
            engine.save_dcp(weights_dir=weights_dir)
            dist.barrier()
            trained = {name: _local(param).clone() for name, param in engine.model.named_parameters()}
            _train_step(engine, ids)

            torch.manual_seed(1234)
            resumed = build_engine(1e-3)
            resumed.init_model_weights()
            resumed.load_dcp(weights_dir=weights_dir)
            dist.barrier()
            for name, param in resumed.model.named_parameters():
                if is_lora_param(name):
                    torch.testing.assert_close(_local(param), trained[name], rtol=0, atol=0)
            assert all(group["lr"] == 1e-4 for group in resumed.optimizer.param_groups)
            _train_step(resumed, ids)

            # model weights and optimizer state: the same as after two steps in one engine
            names = {id(param): name for name, param in engine.model.named_parameters()}
            for (name, param), (_, other) in zip(engine.model.named_parameters(), resumed.model.named_parameters()):
                torch.testing.assert_close(_local(other), _local(param), msg=lambda msg, name=name: f"{name}: {msg}")
            params = [param for group in engine.optimizer.param_groups for param in group["params"]]
            state, other_state = engine.optimizer.state_dict()["state"], resumed.optimizer.state_dict()["state"]
            assert state.keys() == other_state.keys() != set()
            for param_id, other in other_state.items():  # ``state_dict`` numbers the params across groups
                name = names[id(params[param_id])]
                assert other["step"].item() == 2
                for key in ("exp_avg", "exp_avg_sq"):
                    torch.testing.assert_close(
                        _local(other[key]),
                        _local(state[param_id][key]),
                        msg=lambda msg, name=name: f"{name}: {key}: {msg}",
                    )
