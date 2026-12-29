"""GLM-5.2 配置、HF 转换、路由、checkpoint 与并行数值行为测试。

TestGlm52Config
    test_save_hf_matches_transformers_and_engine_contracts: HF round-trip 与推理引擎字段契约一致。
    test_from_hf_preserves_glm_specific_behavior: HF 配置转换保留 DSA、router 与 MTP 语义。
    test_rejects_shared_physical_mtp_indexer: 非法的 physical MTP indexer 计划会被拒绝。
TestGlm52CheckpointConversion
    test_tiny_model_round_trips_through_hf: tiny 主干与 MTP 参数可经公共 HF API 无损往返。
TestGlm52RouterBias
    test_scratch_init_zeroes_main_and_mtp_biases: 从头初始化清零主干与 MTP router bias。
    test_update_bias_handles_main_and_shared_mtp_loads: bias 更新覆盖主干并聚合共享 MTP 深度。
TestGlm52ExplicitDsaDataflow
    test_model_forward_backward_with_explicit_dsa_dataflow: 模型通过显式 IDs 完成前反向。
TestGlm52SequenceParallel
    test_mtp_loss_and_gradients_match_full_sequence: SP2 的 MTP loss 与梯度匹配完整序列。
"""

import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import pytest
import torch
import torch.distributed as dist

import transformers
from transformers.models.glm_moe_dsa import GlmMoeDsaConfig as HFGlmMoeDsaConfig
from xtuner._testing import DeterministicDDPTestCase, HFConfigFieldDependency, check_hf_config_save
from xtuner.v1.data_proto import SequenceContext
from xtuner.v1.loss.ce_loss import CELossConfig
from xtuner.v1.model import Glm52MoEConfig, get_model_config, get_model_config_from_hf
from xtuner.v1.model.glm52 import DSAMLAConfig
from xtuner.v1.module.mtp import MTPConfig
from xtuner.v1.module.router.noaux_router import NoAuxRouterConfig
from xtuner.v1.utils.test_utils import init_data_mesh


GLM5_2_TINY_MOE_PATH = Path(os.environ["GLM5_2_TINY_MOE_PATH"])


def _tiny_glm52_config() -> Glm52MoEConfig:
    return Glm52MoEConfig(
        vocab_size=32,
        max_position_embeddings=64,
        pad_token_id=0,
        eos_token_id=1,
        hf_eos_token_id=[1, 2],
        num_hidden_layers=3,
        first_k_dense_replace=1,
        hidden_size=16,
        intermediate_size=32,
        moe_intermediate_size=8,
        attention=DSAMLAConfig(
            num_attention_heads=2,
            head_dim=4,
            kv_lora_rank=4,
            q_lora_rank=8,
            qk_nope_head_dim=4,
            qk_rope_head_dim=4,
            v_head_dim=4,
            index_topk=4,
            index_head_dim=16,  # TileLang's BF16 MMA path needs a K dimension of at least 16.
            index_n_heads=2,
            indexer_types=["full", "shared", "shared", "full"],
            sparse_mla_backend="torch",
        ),
        hf_head_dim=4,
        qk_head_dim=8,
        n_routed_experts=4,
        n_shared_experts=1,
        num_experts_per_tok=2,
        router=NoAuxRouterConfig(
            n_group=1,
            topk_group=1,
            scoring_func="sigmoid",
            norm_topk_prob=True,
            router_scaling_factor=2.5,
        ),
        mlp_layer_types=["dense", "sparse", "sparse"],
        num_nextn_predict_layers=1,
        compile_cfg=False,
    )


class TestGlm52Config:
    def test_save_hf_matches_transformers_and_engine_contracts(self):
        # 走公共 from_hf/save_hf 路径，并将当前 Transformers 的强制归一化与 XTuner 丢字段区分开。
        config = get_model_config_from_hf(GLM5_2_TINY_MOE_PATH)
        report = check_hf_config_save(
            config,
            GLM5_2_TINY_MOE_PATH,
            engine_dependencies=(
                HFConfigFieldDependency(
                    engine="vllm",
                    version="0.26.0",
                    path="/topk_method",
                    expected="noaux_tc",
                    reason=(
                        "vLLM only registers gate.e_score_correction_bias for noaux_tc; "
                        "otherwise loading the GLM checkpoint raises KeyError."
                    ),
                    source=(
                        "https://github.com/vllm-project/vllm/blob/v0.26.0/"
                        "vllm/model_executor/models/deepseek_v2.py#L314-L319"
                    ),
                ),
                HFConfigFieldDependency(
                    engine="sglang",
                    version="0.5.16",
                    path="/topk_method",
                    expected="noaux_tc",
                    reason="SGLang uses this field to register and route with the correction-bias parameter.",
                    source=(
                        "https://github.com/sgl-project/sglang/blob/v0.5.16/"
                        "python/sglang/srt/models/deepseek_v2.py#L454-L475"
                    ),
                ),
                HFConfigFieldDependency(
                    engine="sglang",
                    version="0.5.16",
                    path="/moe_layer_freq",
                    expected=1,
                    reason="SGLang directly reads this field when deciding whether a decoder layer is sparse.",
                    source=(
                        "https://github.com/sgl-project/sglang/blob/v0.5.16/"
                        "python/sglang/srt/models/deepseek_v2.py#L2190-L2196"
                    ),
                ),
            ),
        )

        assert report.transformers_version == transformers.__version__
        assert report.checked_engine_versions == ("vllm==0.26.0", "sglang==0.5.16")

    def test_from_hf_preserves_glm_specific_behavior(self):
        # 验证公共 HF 配置转换保留 GLM-5.2 的 DSA、router、MTP 及回写语义。
        hf_config = HFGlmMoeDsaConfig.from_pretrained(GLM5_2_TINY_MOE_PATH)

        config = get_model_config_from_hf(GLM5_2_TINY_MOE_PATH)

        assert isinstance(config, Glm52MoEConfig)
        assert isinstance(get_model_config("glm-5.2"), Glm52MoEConfig)
        assert (config.model_type, config.num_hidden_layers, config.hidden_size) == (
            hf_config.model_type,
            hf_config.num_hidden_layers,
            hf_config.hidden_size,
        )
        assert (
            config.attention.index_topk,
            config.attention.index_head_dim,
            config.attention.index_n_heads,
        ) == (
            hf_config.index_topk,
            hf_config.index_head_dim,
            hf_config.index_n_heads,
        )
        assert config.attention.indexer_types == [*hf_config.indexer_types, "full"]
        assert isinstance(config.router, NoAuxRouterConfig)
        assert (
            config.router.scoring_func,
            config.router.n_group,
            config.router.topk_group,
            config.router.router_scaling_factor,
        ) == (
            hf_config.scoring_func,
            hf_config.n_group,
            hf_config.topk_group,
            hf_config.routed_scaling_factor,
        )
        assert config.mtp_config == MTPConfig(
            num_layers=hf_config.num_nextn_predict_layers,
            share_weights=True,
        )
        assert config.hf_config.indexer_types == hf_config.indexer_types

    def test_rejects_shared_physical_mtp_indexer(self):
        # 验证 physical MTP 首层配置为 shared 时通过公共 build API 明确报错。
        config = _tiny_glm52_config()
        config.attention.indexer_types = ["full", "full", "full", "shared"]
        config.mtp_config = MTPConfig(num_layers=1, share_weights=True)

        with pytest.raises(ValueError, match="physical MTP indexer_types"):
            config.build()


@unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
class TestGlm52CheckpointConversion(DeterministicDDPTestCase):
    def test_tiny_model_round_trips_through_hf(self):
        # 验证 tiny 主干、MoE 与 MTP 参数通过 save_hf/from_hf 公共 API 后逐参数保持一致。
        self.create_pg("cuda")
        config = _tiny_glm52_config()
        config.mtp_config = MTPConfig(num_layers=1)
        with tempfile.TemporaryDirectory() as tmpdir:
            model = config.build().to(device="cuda", dtype=torch.bfloat16)
            model.init_weights()
            model.save_hf(tmpdir)

            restored = config.build().to(device="cuda", dtype=torch.bfloat16)
            restored.from_hf(tmpdir)

            expected_parameters = dict(model.named_parameters())
            actual_parameters = dict(restored.named_parameters())
            assert actual_parameters.keys() == expected_parameters.keys()
            for name, expected in expected_parameters.items():
                torch.testing.assert_close(actual_parameters[name], expected, rtol=0, atol=0)

    @property
    def world_size(self) -> int:
        return 1


class TestGlm52RouterBias:
    def test_scratch_init_zeroes_main_and_mtp_biases(self):
        # 验证 init_weights 会覆盖脏值并清零主干与 MTP 的 NoAux router bias。
        config = _tiny_glm52_config()
        config.mtp_config = MTPConfig(num_layers=1)
        with mock.patch("torch.cuda.Stream"):
            model = config.build()
        routers = [
            model.layers["1"].mlp.gate.router,
            model.layers["2"].mlp.gate.router,
            model.mtp_block.layers[0].decoder_layer.mlp.gate.router,  # type: ignore[union-attr]
        ]
        for router in routers:
            router.e_score_correction_bias.fill_(1.0)

        model.init_weights()

        for router in routers:
            torch.testing.assert_close(
                router.e_score_correction_bias,
                torch.zeros_like(router.e_score_correction_bias),
            )

    def test_update_bias_handles_main_and_shared_mtp_loads(self):
        # 验证主干 router 分别更新，而共享权重的多个 MTP 深度先聚合再只更新一次。
        config = _tiny_glm52_config()
        config.mtp_config = MTPConfig(num_layers=2, share_weights=True)
        with mock.patch("torch.cuda.Stream"):
            model = config.build()
        main_routers = [model.layers[str(idx)].mlp.gate.router for idx in (1, 2)]
        mtp_router = model.mtp_block.layers[0].decoder_layer.mlp.gate.router  # type: ignore[union-attr]
        for router in [*main_routers, mtp_router]:
            router.e_score_correction_bias.zero_()
        device = mtp_router.e_score_correction_bias.device
        expert_counts = torch.tensor(
            [
                [2, 0, 1, 1],
                [0, 2, 1, 1],
                [4, 0, 0, 0],
                [0, 3, 1, 0],
            ],
            device=device,
        )

        model.update_bias(expert_counts, expert_counts.float().mean(dim=1))

        update_speed = config.router.router_bias_update_speed
        torch.testing.assert_close(
            main_routers[0].e_score_correction_bias,
            torch.tensor([-update_speed, update_speed, 0.0, 0.0], device=device),
        )
        torch.testing.assert_close(
            main_routers[1].e_score_correction_bias,
            torch.tensor([update_speed, -update_speed, 0.0, 0.0], device=device),
        )
        torch.testing.assert_close(
            mtp_router.e_score_correction_bias,
            torch.tensor(
                [-update_speed, -update_speed, update_speed, update_speed],
                device=device,
            ),
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
class TestGlm52ExplicitDsaDataflow:
    def test_model_forward_backward_with_explicit_dsa_dataflow(self):
        # 验证 GLM public forward/backward 经显式 DSA IDs 数据流产生有限 loss 和梯度。
        config = _tiny_glm52_config()
        config.mtp_config = None
        model = config.build().to(device="cuda", dtype=torch.bfloat16)
        model.init_weights()

        input_ids = torch.tensor([[2, 3, 4, 5]], device="cuda")
        shifted_labels = torch.tensor([[3, 4, 5, 6]], device="cuda")
        seq_ctx = SequenceContext.from_input_ids((input_ids,), device="cuda")
        data = {"seq_ctx": seq_ctx, "shifted_labels": shifted_labels}
        loss_ctx = model.build_loss_ctx_batch([data], sp_mesh=None)[0]

        output = model(seq_ctx=seq_ctx, loss_ctx=loss_ctx)
        output["loss"].backward()

        assert torch.isfinite(output["loss"])
        assert any(parameter.grad is not None for parameter in model.parameters())


@unittest.skipUnless(torch.cuda.device_count() >= 2, "requires 2 CUDA devices")
class TestGlm52SequenceParallel(DeterministicDDPTestCase):
    def test_mtp_loss_and_gradients_match_full_sequence(self):
        # 验证 packed 序列经 SP2 后的 LM/MTP loss 与全局参数梯度匹配未切分基线。
        self.create_pg("cuda")
        config = _tiny_glm52_config()
        config.hidden_size = 128
        config.intermediate_size = 128
        config.moe_intermediate_size = 128
        config.mtp_config = MTPConfig(num_layers=2, share_weights=True)
        config.lm_loss_cfg = CELossConfig(mode="eager")
        config.dispatcher = None
        config.ep_size = 1

        torch.manual_seed(17)
        baseline_model = config.build().to(device="cuda", dtype=torch.bfloat16)
        baseline_model.init_weights()
        sp_model = config.build().to(device="cuda", dtype=torch.bfloat16)
        sp_model.load_state_dict(baseline_model.state_dict())
        baseline_model.train()
        sp_model.train()

        sequence_0 = torch.tensor([[2, 3, 4, 5, 6, 7]], device="cuda")
        sequence_1 = torch.tensor([[8, 9, 10, 11]], device="cuda")
        packed_inputs = (sequence_0[:, :-1], sequence_1[:, :-1])
        shifted_labels = torch.cat((sequence_0[:, 1:], sequence_1[:, 1:]), dim=1)

        baseline_seq_ctx = SequenceContext.from_input_ids(packed_inputs, device="cuda")
        baseline_data = {"seq_ctx": baseline_seq_ctx, "shifted_labels": shifted_labels}
        baseline_loss_ctx = baseline_model.build_loss_ctx_batch([baseline_data], sp_mesh=None)[0]
        baseline_output = baseline_model(seq_ctx=baseline_seq_ctx, loss_ctx=baseline_loss_ctx)
        (baseline_output["loss"] + baseline_output["mtp_loss"]).backward()

        baseline_gradients = {}
        for name, parameter in baseline_model.named_parameters():
            if parameter.grad is not None:
                gradient = parameter.grad.detach().float().clone()
                dist.all_reduce(gradient)
                baseline_gradients[name] = gradient / dist.get_world_size()

        sp_mesh = init_data_mesh("cuda", sp_size=2)["sp"]
        full_sp_seq_ctx = SequenceContext.from_input_ids(packed_inputs, device="cuda")
        sp_data = {"seq_ctx": full_sp_seq_ctx, "shifted_labels": shifted_labels}
        sp_loss_ctx = sp_model.build_loss_ctx_batch([sp_data], sp_mesh=sp_mesh)[0]
        sp_seq_ctx = full_sp_seq_ctx.split(sp_mesh)
        sp_output = sp_model(seq_ctx=sp_seq_ctx, loss_ctx=sp_loss_ctx)
        (sp_output["loss"] + sp_output["mtp_loss"]).backward()

        sp_gradients = {}
        for name, parameter in sp_model.named_parameters():
            if parameter.grad is not None:
                gradient = parameter.grad.detach().float().clone()
                dist.all_reduce(gradient)
                sp_gradients[name] = gradient / dist.get_world_size()

        torch.testing.assert_close(sp_output["loss"], baseline_output["loss"])
        torch.testing.assert_close(sp_output["mtp_loss"], baseline_output["mtp_loss"])
        self.assertEqual(sp_gradients.keys(), baseline_gradients.keys())
        max_relative_error = max(
            float((sp_gradients[name] - expected).norm() / expected.norm().clamp_min(1e-12))
            for name, expected in baseline_gradients.items()
        )
        min_cosine_similarity = min(
            float(
                torch.nn.functional.cosine_similarity(
                    sp_gradients[name].flatten(),
                    expected.flatten(),
                    dim=0,
                )
            )
            for name, expected in baseline_gradients.items()
        )
        self.assertLess(max_relative_error, 2e-2)
        self.assertGreater(min_cosine_similarity, 0.9999)

    @property
    def world_size(self) -> int:
        return 2


class TestGlm52StackHooks:
    """Glm52StackHooks 与 StandardDecoderLayer 的跨层 DSA 数据流公开行为测试。"""

    def test_hooks_deliver_source_topk_to_shared_only_and_offload_last_consumer(self, monkeypatch):
        from xtuner.v1.model.glm52 import Glm52DSACarry, Glm52StackHooks
        from xtuner.v1.module_core.decoder_layer import LayerForwardOutput

        hooks = Glm52StackHooks([0, 0, 2, 2])
        assert hooks.last_consumers == frozenset({1, 3})
        topk0 = torch.tensor([[1], [2]], dtype=torch.int32)
        topk2 = torch.tensor([[3], [4]], dtype=torch.int32)

        monkeypatch.setenv("XTUNER_DSA_TOPK_OFFLOAD", "1")
        # 层 0 是 source：不接收 carry，on_layer_end 记录其产出的 topk
        assert hooks.before_layer(0, None, Glm52DSACarry(), None) is None
        _, carry = hooks.on_layer_end(
            0,
            torch.ones(1),
            LayerForwardOutput(hidden_states=torch.ones(1), router_results=None, next_carry=topk0),
            None,
            None,
            None,
        )
        # 层 1 是 shared 且为 source 0 的最后消费者：收到 Glm52DSACarry(topk0) 并进入 offload 列表
        c1 = hooks.before_layer(1, None, carry, None)
        assert isinstance(c1, Glm52DSACarry) and c1.dsa_topk_ids is topk0
        assert hooks.offload_tensors_for_layer(1, torch.ones(1), c1) == [topk0]

        # 层 2 是新的 source：不接收前序 carry，且非 source 2 的最后消费者窗口不提前卸载
        assert hooks.before_layer(2, None, carry, None) is None
        _, carry2 = hooks.on_layer_end(
            2,
            torch.ones(1),
            LayerForwardOutput(hidden_states=torch.ones(1), router_results=None, next_carry=topk2),
            None,
            carry,
            None,
        )
        assert hooks.offload_tensors_for_layer(2, torch.ones(1), carry) == []
        c3 = hooks.before_layer(3, None, carry2, None)
        assert isinstance(c3, Glm52DSACarry) and c3.dsa_topk_ids is topk2
        assert hooks.offload_tensors_for_layer(3, torch.ones(1), c3) == [topk2]

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_stack_forward_uses_layer_ctx_without_shared_indexers(self):
        # 公开 model(seq_ctx=...) 走 Glm52StackHooks：shared 层不建 indexer、跨层复用 source topk，缺 hooks 时在 shared 层明确报错
        from xtuner.v1.model_core.stack_hooks import StackHooks

        cfg = _tiny_glm52_config()
        cfg.num_hidden_layers = 4
        cfg.first_k_dense_replace = 0
        cfg.mlp_layer_types = ["sparse"] * 4
        cfg.mtp_config = None
        cfg.attention.indexer_types = ["full", "shared", "full", "shared"]
        cfg.attention.indexer_backend = "torch"
        model = cfg.build().to(device="cuda", dtype=torch.bfloat16)
        model.init_weights()
        assert model.layers["0"].self_attn is not None and hasattr(model.layers["0"].self_attn, "indexer")
        assert not hasattr(model.layers["1"].self_attn, "indexer")
        assert not hasattr(model.layers["3"].self_attn, "indexer")
        assert all(type(layer).__name__ == "StandardDecoderLayer" for layer in model.layers.values())

        input_ids = torch.tensor([[2, 3, 4, 5, 6, 7]], device="cuda")
        seq_ctx = SequenceContext.from_input_ids((input_ids,), device="cuda")
        loss_ctx = model.build_loss_ctx_batch([{"seq_ctx": seq_ctx, "shifted_labels": input_ids.roll(-1, dims=1)}])[0]
        out = model(seq_ctx=seq_ctx, loss_ctx=loss_ctx)
        assert torch.isfinite(out["loss"])
        out["loss"].backward()

        # 换成剥离 carry 的 StackHooks 后，shared 层拿不到 dsa_topk_ids 即按契约报错
        class _DropCarryHooks(StackHooks):
            def before_layer(self, layer_idx, static_meta, carry, stack_acc):
                return None

        model.stack_hooks = _DropCarryHooks()
        with pytest.raises(RuntimeError, match="requires dsa_topk_ids"):
            model(seq_ctx=seq_ctx, loss_ctx=None)

    def test_offload_skips_solo_full_source_layers(self, monkeypatch):
        # source_layers=[0,1,2,2,4,5,5] 中所有 source 层（含 solo full 0/1/2/4/5）都不 offload；仅 shared 末消费层 3/6 offload
        from xtuner.v1.model.glm52 import Glm52StackHooks
        from xtuner.v1.module_core.decoder_layer import LayerForwardOutput

        monkeypatch.setenv("XTUNER_DSA_TOPK_OFFLOAD", "1")
        hooks = Glm52StackHooks([0, 1, 2, 2, 4, 5, 5])
        carry = None
        for layer_idx, src in enumerate((0, 1, 2, 2, 4, 5, 5)):
            layer_carry = hooks.before_layer(layer_idx, None, carry, None)
            offload = hooks.offload_tensors_for_layer(layer_idx, torch.ones(1), layer_carry)
            if layer_idx in (3, 6):
                assert offload == [carry.dsa_topk_ids]
            else:
                assert offload == [], f"layer {layer_idx} must not offload"
            produced = torch.full((4, 1, 2), layer_idx, dtype=torch.int32)
            _, carry = hooks.on_layer_end(
                layer_idx,
                torch.ones(1),
                LayerForwardOutput(hidden_states=torch.ones(1), router_results=None, next_carry=produced),
                None,
                carry,
                None,
            )

    @pytest.mark.parametrize("share_weights", [True, False])
    def test_multi_depth_mtp_index_share_single_and_micro_batch(self, share_weights, monkeypatch):
        # 真实 DSAMultiLatentAttention（torch 后端）+ StandardDecoderLayer + MTPLayer + _Glm52MTPBlock 在 CPU 验证跨深度索引共享
        from xtuner.v1.model.glm52.glm52 import _Glm52MTPBlock, _Glm52MTPLayer
        from xtuner.v1.module import RMSNorm
        from xtuner.v1.module_core.decoder_layer.dense_mlp import DenseMLPConfig
        from xtuner.v1.module_core.decoder_layer.standard_decoder_layer import StandardDecoderLayer

        monkeypatch.delenv("XTUNER_HF_IMPL", raising=False)
        main_layers = 2
        # physical MTP layer 0 为 full（带 indexer），share_weights=False 时 physical MTP layer 1 为 shared（无 indexer）
        cfg = _tiny_glm52_config()
        cfg.attention.indexer_types = ["full", "full", "full", "shared"]
        cfg.attention.indexer_backend = "torch"

        def make_mtp_layer(physical_layer_idx: int) -> _Glm52MTPLayer:
            attn = cfg.attention.build(hidden_size=16, layer_idx=physical_layer_idx)
            dec = StandardDecoderLayer(
                layer_idx=physical_layer_idx,
                attention=attn,
                mlp=DenseMLPConfig(hidden_size=16, intermediate_size=32, hidden_act="silu").build(),
                input_layernorm=RMSNorm(16),
                post_attention_layernorm=RMSNorm(16),
            )
            return _Glm52MTPLayer(hidden_size=16, rms_norm_eps=1e-6, rms_norm_type="default", decoder_layer=dec)

        mtp_cfg = MTPConfig(num_layers=2, share_weights=share_weights)
        mtp_layers = (
            [make_mtp_layer(main_layers)]
            if share_weights
            else [make_mtp_layer(main_layers), make_mtp_layer(main_layers + 1)]
        )
        block = _Glm52MTPBlock(mtp_config=mtp_cfg, mtp_layers=mtp_layers)
        # share_weights=False 时第 2 个物理层确实不建 indexer，必须靠跨深度 prev_topk 才能前向
        if not share_weights:
            assert not hasattr(block.layers[1].decoder_layer.self_attn, "indexer")

        source_attn = block.layers[0].decoder_layer.self_attn
        calls = 0

        def count_calls(*_args):
            nonlocal calls
            calls += 1

        hook = source_attn.indexer.register_forward_hook(count_calls)
        try:
            hidden = torch.randn(1, 8, 16)
            ctx = SequenceContext.from_input_ids((torch.tensor([[2, 3, 4, 5, 6, 7, 8, 9]]),), device="cpu")
            pos = (torch.ones(1, 8, 4), torch.zeros(1, 8, 4))
            outputs = block(
                hidden,
                embed_tokens_fn=lambda ids: (ids.float().unsqueeze(-1).expand(*ids.shape, 16) * 0.1).contiguous(),
                position_embeddings=pos,
                seq_ctx=ctx,
            )
            assert len(outputs) == 2
            assert calls == 1  # 两个 logical depth 共用一次 indexer 输出

            # 微批路径：两个微批共享同一个物理 MTP 层，每个微批仅在深度 0 计算一次 indexer
            calls = 0
            mb_outputs = block(
                [hidden, hidden.clone()],
                embed_tokens_fn=lambda ids: (ids.float().unsqueeze(-1).expand(*ids.shape, 16) * 0.1).contiguous(),
                position_embeddings=[pos, pos],
                seq_ctx=[ctx, ctx],
            )
            assert len(mb_outputs) == 2 and len(mb_outputs[0]) == 2
            assert calls == 2
        finally:
            hook.remove()
