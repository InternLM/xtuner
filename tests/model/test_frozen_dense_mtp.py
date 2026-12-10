"""Public dense-MTP construction, loss admission and checkpoint contracts."""

import json
import os
from pathlib import Path

import pytest
import torch

from xtuner.v1.data_proto import SequenceContext
from xtuner.v1.loss import CELossConfig
from xtuner.v1.model.dense.qwen3_5_text import Qwen3_5_VLTextDenseConfig
from xtuner.v1.module.attention import GatedDeltaNetConfig, MHAConfig
from xtuner.v1.module.mtp import MTPConfig
from xtuner.v1.module.rope import RopeParametersConfig


def tiny_config(*, loss_type="ce"):
    return Qwen3_5_VLTextDenseConfig(
        vocab_size=32,
        max_position_embeddings=64,
        eos_token_id=1,
        num_hidden_layers=4,
        hidden_size=64,
        intermediate_size=128,
        rms_norm_eps=1e-6,
        hidden_act="silu",
        tie_word_embeddings=False,
        compile_cfg=False,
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
            num_key_heads=2,
            key_head_dim=16,
            value_head_dim=16,
            conv_kernel_dim=4,
            hidden_act="silu",
            rms_norm_eps=1e-6,
        ),
        rope_parameters_cfg=RopeParametersConfig(
            rope_theta=10000000.0,
            rope_type="qwen3_vl",
            mrope_section=[1, 1, 0],
            partial_rotary_factor=0.25,
        ),
        mtp_config=MTPConfig(num_layers=1, frozen=True, loss_type=loss_type),
        lm_loss_cfg=CELossConfig(mode="eager"),
    )


@pytest.mark.parametrize("share_weights", [False, True])
def test_dense_mtp_keeps_checkpoint_parameters_out_of_training(share_weights):
    cfg = tiny_config()
    if share_weights:
        cfg.mtp_config = MTPConfig(num_layers=2, share_weights=True, frozen=True)
        # Even when the backbone ends in linear attention, Qwen3.5 MTP uses full attention.
        cfg.num_hidden_layers = 3
    with torch.device("meta"):
        model = cfg.build()
    mtp = {name: parameter for name, parameter in model.named_parameters() if name.startswith("mtp_block.")}
    assert len(mtp) == 15
    assert all(not parameter.requires_grad for parameter in mtp.values())
    trainable = {name for name, _ in model.trainable_parameters()}
    assert not (trainable & mtp.keys())
    assert set(mtp) <= model.state_dict().keys()
    assert {key for name in mtp for key in model.to_hf_key_list(name)} == {
        "mtp.pre_fc_norm_embedding.weight",
        "mtp.pre_fc_norm_hidden.weight",
        "mtp.fc.weight",
        "mtp.norm.weight",
        "mtp.layers.0.self_attn.q_proj.weight",
        "mtp.layers.0.self_attn.k_proj.weight",
        "mtp.layers.0.self_attn.v_proj.weight",
        "mtp.layers.0.self_attn.o_proj.weight",
        "mtp.layers.0.self_attn.q_norm.weight",
        "mtp.layers.0.self_attn.k_norm.weight",
        "mtp.layers.0.mlp.gate_proj.weight",
        "mtp.layers.0.mlp.up_proj.weight",
        "mtp.layers.0.mlp.down_proj.weight",
        "mtp.layers.0.input_layernorm.weight",
        "mtp.layers.0.post_attention_layernorm.weight",
    }


@pytest.mark.parametrize("loss_type", ["ce", "e2e_tv"])
def test_frozen_dense_mtp_produces_only_the_main_model_loss_context(loss_type):
    with torch.device("meta"):
        model = tiny_config(loss_type=loss_type).build()
    ids = torch.arange(1, 9).view(1, -1)
    data = {"seq_ctx": SequenceContext.from_input_ids((ids,), device="cpu"), "shifted_labels": ids.roll(-1, 1)}
    actual = model.build_loss_ctx_batch([data])[0]
    assert actual.keys() == {"lm"}
    assert actual["lm"] is not None


@pytest.mark.parametrize(
    "mtp_config, error",
    [
        (MTPConfig(num_layers=0, frozen=True), "requires a positive num_layers"),
        (MTPConfig(num_layers=2, frozen=True), "requires a single physical MTP layer"),
        (MTPConfig(num_layers=2, frozen=False), "requires a single physical MTP layer"),
    ],
)
def test_dense_mtp_rejects_unsupported_configs(mtp_config, error):
    cfg = tiny_config()
    cfg.mtp_config = mtp_config
    with torch.device("meta"), pytest.raises(ValueError, match=error):
        cfg.build()


def test_trained_dense_mtp_is_built_when_not_frozen():
    """``frozen=False`` adds the MTP loss on top of the checkpoint contract tested above: same
    parameters, same HF keys, now trainable."""
    cfg = tiny_config()
    cfg.mtp_config = MTPConfig(num_layers=1, frozen=False)
    with torch.device("meta"):
        model = cfg.build()
        frozen = tiny_config().build()
    mtp = {name: parameter for name, parameter in model.named_parameters() if name.startswith("mtp_block.")}
    frozen_mtp = [name for name in frozen.state_dict() if name.startswith("mtp_block.")]
    assert len(mtp) == 15 and list(mtp) == frozen_mtp
    assert all(parameter.requires_grad for parameter in mtp.values())
    assert {name for name, _ in model.trainable_parameters()} >= mtp.keys()
    assert {key for name in mtp for key in model.to_hf_key_list(name)} == {
        key for name in frozen_mtp for key in frozen.to_hf_key_list(name)
    }


def test_dense_without_mtp_keeps_its_original_parameter_set():
    cfg = tiny_config()
    cfg.mtp_config = None
    with torch.device("meta"):
        model = cfg.build()
    assert not any(name.startswith("mtp_block.") for name in model.state_dict())
    assert model.mtp_block is None


@pytest.fixture
def tiny_checkpoint(tmp_path):
    from safetensors.torch import save_file

    cfg = tiny_config()
    cfg.hf_key_mapping = None
    with torch.device("meta"):
        blueprint = cfg.build()
    generator = torch.Generator().manual_seed(42)
    origin = {
        blueprint.to_hf_key_list(name)[0]: torch.randn(parameter.shape, generator=generator).mul_(0.02).bfloat16()
        for name, parameter in blueprint.named_parameters()
    }
    source = tmp_path / "source"
    source.mkdir()
    (source / "config.json").write_text('{"model_type":"qwen3_5_text","mtp_num_hidden_layers":1}')
    save_file(origin, str(source / "model.safetensors"))
    return cfg, source, origin


@pytest.mark.skipif(not torch.cuda.is_available(), reason="HF I/O profiling requires a CUDA runtime")
def test_frozen_mtp_hf_load_and_export_roundtrip(tmp_path, tiny_checkpoint):
    from safetensors import safe_open

    cfg, source, origin = tiny_checkpoint
    with torch.device("meta"):
        model = cfg.build()
    loaded, unloaded, missing = model.from_hf(source)
    assert not unloaded and not missing
    assert len([name for name in loaded if name.startswith("mtp_block.")]) == 15
    destination = tmp_path / "published"
    model.save_hf(destination)
    assert json.loads((destination / "config.json").read_text())["mtp_num_hidden_layers"] == 1
    index = json.loads((destination / "model.safetensors.index.json").read_text())["weight_map"]
    assert set(index) == set(origin)
    for key in origin:
        with safe_open(str(destination / index[key]), framework="pt", device="cpu") as exported:
            # Norm and A_log tensors intentionally remain fp32 in HF exports.
            torch.testing.assert_close(exported.get_tensor(key), origin[key], rtol=0, atol=0, check_dtype=False)
    with torch.device("meta"):
        restored = cfg.build()
    restored.from_hf(destination)
    for name, parameter in restored.named_parameters():
        torch.testing.assert_close(parameter, dict(model.named_parameters())[name], rtol=0, atol=0)
        if name.startswith("mtp_block."):
            assert not parameter.requires_grad


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Real FSDP and optimizer validation requires CUDA")
def test_frozen_mtp_survives_fsdp_optimizer_and_weight_publication(tmp_path, tiny_checkpoint):
    import torch.distributed as dist

    from xtuner.v1.config import AdamWConfig, FSDPConfig, LRConfig
    from xtuner.v1.engine.train_engine import TrainEngine
    from xtuner.v1.model.base import ModelItem
    from xtuner.v1.rl.loss import GRPOLossConfig
    from xtuner.v1.rl.rollout.worker import RolloutConfig
    from xtuner.v1.rl.trainer import WorkerConfig
    from xtuner.v1.rl.weight_update.data import RolloutWeightUpdateInfo, RolloutWeightUpdateTarget
    from xtuner.v1.rl.weight_update.weight_iterator import WeightIterator
    from xtuner.v1.utils.test_utils import init_data_mesh

    cfg, source, origin = tiny_checkpoint
    dist.init_process_group("nccl", init_method=f"file://{tmp_path}/nccl", rank=0, world_size=1)
    try:
        init_data_mesh("cuda", 1)
        engine = TrainEngine(
            cfg, AdamWConfig(lr=1e-3, foreach=False), FSDPConfig(recompute_ratio=0.0, fp32_lm_head=False)
        )
        engine.model.from_hf(source)
        before = {
            name: p.to_local().clone() for name, p in engine.model.named_parameters() if name.startswith("mtp_block.")
        }
        head_before = engine.model.lm_head.weight.to_local().clone()
        ids = torch.arange(1, 9, device="cuda").view(1, -1)
        seq = SequenceContext.from_input_ids((ids,), device="cuda")
        data = {"seq_ctx": seq, "shifted_labels": ids.roll(-1, 1)}
        loss_context = engine.model.build_loss_ctx_batch([data])[0]
        assert loss_context.keys() == {"lm"}
        engine.train_step([ModelItem(seq_ctx=seq, loss_ctx=loss_context)])
        assert engine.step_optimizer(engine.clip_grad_norm())
        assert not torch.equal(engine.model.lm_head.weight.to_local(), head_before)
        for name, parameter in engine.model.named_parameters():
            if name in before:
                assert parameter.grad is None
                torch.testing.assert_close(parameter.to_local(), before[name], rtol=0, atol=0)
        rollout = RolloutConfig(
            model_path=str(source),
            model_name="dense-mtp-test",
            tokenizer_path=str(source),
            env="swe",
            gpus_per_node=1,
            tensor_parallel_size=1,
            expert_parallel_size=1,
            weight_transport_type="ipc",
            context_length=64,
        )
        target = RolloutWeightUpdateTarget(0, (0,), "http://127.0.0.1:1", "active", (0,))
        info = RolloutWeightUpdateInfo.from_targets(
            rollout_config=rollout, weight_update_targets=(target,), train_rank=0
        )
        worker = WorkerConfig(
            model_cfg=cfg,
            optim_cfg=AdamWConfig(),
            loss_cfg=GRPOLossConfig(
                policy_loss_cfg={"loss_type": "vanilla", "cliprange_low": 0.2, "cliprange_high": 0.2}
            ),
            lr_cfg=LRConfig(),
            fsdp_cfg=FSDPConfig(),
            load_from=str(source),
            pack_max_length=64,
        )
        iterator = WeightIterator(config=worker, engine=engine, rollout_info=info, global_hf_keys_mapping_cache={})
        published = {
            key: tensor.detach().cpu()
            for group in iterator.iter_batch_groups()
            for batch in group
            for key, tensor in batch.state_dict.items()
            if key.startswith("mtp.")
        }
        assert len(published) == 15
        for key, tensor in published.items():
            torch.testing.assert_close(tensor, origin[key], rtol=0, atol=0, check_dtype=False)
        engine.model.save_hf(tmp_path / "after-update")
        saved = json.loads((tmp_path / "after-update/model.safetensors.index.json").read_text())["weight_map"]
        assert set(published) <= saved.keys()
    finally:
        dist.destroy_process_group()


def test_actual_9b_mtp_checkpoint_shapes_match_the_dense_config():
    model_path = os.environ.get("QWEN3_5_DENSE_9B_PATH")
    if not model_path:
        pytest.skip("Set QWEN3_5_DENSE_9B_PATH to a local Qwen3.5-9B checkpoint")
    path = Path(model_path)
    from safetensors import safe_open

    hf = json.loads((path / "config.json").read_text())
    cfg = tiny_config()
    text = hf["text_config"]
    for key in (
        "vocab_size",
        "max_position_embeddings",
        "eos_token_id",
        "num_hidden_layers",
        "hidden_size",
        "intermediate_size",
    ):
        setattr(cfg, key, text[key])
    cfg.attention = MHAConfig(
        with_gate=True,
        num_attention_heads=16,
        num_key_value_heads=4,
        head_dim=256,
        qk_norm=True,
        rms_norm_eps=1e-6,
        rms_norm_type="zero_centered",
    )
    cfg.linear_attention = GatedDeltaNetConfig(
        num_value_heads=32,
        num_key_heads=16,
        key_head_dim=128,
        value_head_dim=128,
        conv_kernel_dim=4,
        hidden_act="silu",
        rms_norm_eps=1e-6,
    )
    with torch.device("meta"):
        model = cfg.build()
    index = json.loads((path / "model.safetensors.index.json").read_text())["weight_map"]
    mapped = {}
    for name, parameter in model.named_parameters():
        if name.startswith("mtp_block."):
            (key,) = model.to_hf_key_list(name)
            with safe_open(str(path / index[key]), framework="pt", device="cpu") as source:
                assert tuple(source.get_slice(key).get_shape()) == tuple(parameter.shape)
            mapped[key] = name
            assert not parameter.requires_grad
    assert set(mapped) == {key for key in index if key.startswith("mtp.")}
