# Copyright (c) OpenMMLab. All rights reserved.
"""BF16 生产融合核分派与 Module D5 ABC 继承公开行为测试。

- TestBF16ProductionFusedDispatch  BF16 生产模式走融合算子、仅 XTUNER_HF_IMPL=true 切回 HF oracle 参考路径。
    - test_hyper_connection_post_dispatches_fused_in_prod_and_oracle_matmul_branch  生产模式（BF16/FP32）调用 hc_post，oracle 模式（BF16/FP32）走 GLM-5.3 matmul 参考分支
    - test_fused_rms_norm_gated_dispatches_fused_kernel_in_prod_and_reference_in_oracle  生产模式调用融合 rms_norm_gated，仅 oracle 条件满足时走 4 算子参考
    - test_rms_norm_cast_before_affine_dispatches_production_op_then_oracle  cast_before_affine=True 生产走生产算子，oracle 走 TorchRMSNormOp(cast_before_affine=True)
- TestModuleD5ABCInheritance  module/ 具体配置与模块继承 module_core Rank-3 ABC 及其构建透传契约测试。
    - test_config_and_module_abc_inheritance  所有迁移后的 module/ Config/Module 满足 issubclass/isinstance 且可具体构建
    - test_mla_forward_dispatches_resolved_attn_op_with_window_size  MLA forward 经 self.attn_op 分派并透传 window_size
    - test_linear_attention_build_passes_layer_idx  GatedDeltaNetConfig/KDAConfig.build 透传 layer_idx
    - test_router_reset_and_update_bias_hooks  NoAuxRouter 的 reset_router_buffers 清零偏置且 update_bias 应用校正
    - test_mhc_and_single_pass_configs_build_connectors  MHCConfig/SinglePassHCConfig 作为 ResidualConfig 可构建对应连接器
    - test_rope_parameters_config_build_and_legacy_conversion  RopeParametersConfig 继承 DefaultRoPEConfig 并能构建 RotaryEmbedding
    - test_sequence_context_deep_sp_methods_used_without_private_fields  MTP/KDA 走 SequenceContext 深 SP 方法且零私有字段访问
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
import torch
from torch import nn

import xtuner.v1.module.attention.gated_deltanet as gdn_mod
import xtuner.v1.module.residual.hyper_connection as hc_mod
from xtuner.v1.data_proto import SequenceContext
from xtuner.v1.module.attention import GatedDeltaNetConfig, KDAConfig, MHAConfig, MLAConfig
from xtuner.v1.module.decoder_layer.contract import (
    AttentionConfig,
    ResidualConfig,
    Router,
    RouterConfig,
    SelfAttentionConfig,
)
from xtuner.v1.module.decoder_layer.draft_head import DraftHead, DraftHeadConfig
from xtuner.v1.module.mtp import MTPBlock, MTPConfig
from xtuner.v1.module.residual import HyperConnection, MHCConfig, SinglePassHC, SinglePassHCConfig
from xtuner.v1.module.rms_norm import RMSNorm
from xtuner.v1.module.rope import (
    InterleavedMRoPEEmbedding,
    RopeParametersConfig,
    RopeScalingConfig,
    RotaryEmbedding,
)
from xtuner.v1.module.rope.protocol import BaseRotaryEmbedding, DefaultRoPEConfig
from xtuner.v1.module.router import GreedyRouter, GreedyRouterConfig, NoAuxRouter, NoAuxRouterConfig
from xtuner.v1.ops.rms_norm import TorchRMSNormOp


class TestBF16ProductionFusedDispatch:
    """BF16 生产模式融合核分派与 oracle 参考分支切换测试。"""

    def test_hyper_connection_post_dispatches_fused_in_prod_and_oracle_matmul_branch(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # 验证生产模式（BF16/FP32）均调用 hc_post，oracle 模式（BF16/FP32）均绕过融合核并按 GLM-5.3 matmul 公式逐位对齐
        torch.manual_seed(0)
        hc = HyperConnection(hidden_size=16, mhc_cfg=MHCConfig(hc_mult=4))
        streams = torch.randn(1, 8, 4, 16, dtype=torch.bfloat16)
        _, state = hc.pre(streams)
        delta = torch.randn(1, 8, 16, dtype=torch.bfloat16)
        fp32_streams = streams.float()
        _, fp32_state = hc.pre(fp32_streams)
        fp32_delta = delta.float()

        calls = {"hc_post": 0}
        orig_hc_post = hc_mod.hc_post

        def _spy_hc_post(*args: Any, **kwargs: Any) -> torch.Tensor:
            calls["hc_post"] += 1
            return orig_hc_post(*args, **kwargs)

        monkeypatch.setattr(hc_mod, "hc_post", _spy_hc_post)

        monkeypatch.setenv("XTUNER_HF_IMPL", "false")
        out_prod = hc.post(delta, state)
        assert calls["hc_post"] == 1
        assert out_prod.shape == (1, 8, 4, 16) and out_prod.dtype == torch.bfloat16
        out_prod_fp32 = hc.post(fp32_delta, fp32_state)
        assert calls["hc_post"] == 2
        assert out_prod_fp32.shape == (1, 8, 4, 16) and out_prod_fp32.dtype == torch.float32

        monkeypatch.setenv("XTUNER_HF_IMPL", "true")
        out_oracle = hc.post(delta, state)
        assert calls["hc_post"] == 2
        dtype = delta.dtype
        expected_oracle = state.post.to(dtype).unsqueeze(-1) * delta.unsqueeze(-2) + torch.matmul(
            state.comb.to(dtype).transpose(-1, -2), state.streams
        )
        torch.testing.assert_close(out_oracle, expected_oracle, atol=0, rtol=0)
        out_oracle_fp32 = hc.post(fp32_delta, fp32_state)
        assert calls["hc_post"] == 2
        dtype = fp32_delta.dtype
        expected_oracle_fp32 = fp32_state.post.to(dtype).unsqueeze(-1) * fp32_delta.unsqueeze(-2) + torch.matmul(
            fp32_state.comb.to(dtype).transpose(-1, -2), fp32_state.streams
        )
        torch.testing.assert_close(out_oracle_fp32, expected_oracle_fp32, atol=0, rtol=0)

    def test_fused_rms_norm_gated_dispatches_fused_kernel_in_prod_and_reference_in_oracle(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # 验证生产模式调用融合 rms_norm_gated 内核，仅 oracle 条件满足时走对齐 HF 舍入的 4 算子参考分支
        import xtuner.v1.ops.gated_deltanet._rms_norm_gated as rms_norm_gated_mod

        torch.manual_seed(1)
        norm = gdn_mod.FusedRMSNormGated(16, eps=1e-6, activation="silu")
        norm.weight.data = torch.rand(16) + 0.5
        x = torch.randn(2, 4, 16, dtype=torch.bfloat16)
        g = torch.randn(2, 4, 16, dtype=torch.bfloat16)

        calls = {"fused": 0}

        def _spy_fused(*args: Any, **kwargs: Any) -> torch.Tensor:
            calls["fused"] += 1
            return torch.zeros_like(args[0])

        monkeypatch.setattr(rms_norm_gated_mod, "rms_norm_gated", _spy_fused)

        monkeypatch.setenv("XTUNER_HF_IMPL", "false")
        out_prod = norm(x, g)
        assert calls["fused"] == 1
        assert torch.equal(out_prod, torch.zeros_like(x))

        monkeypatch.setenv("XTUNER_HF_IMPL", "true")
        out_oracle = norm(x, g)
        assert calls["fused"] == 1
        xf = x.float()
        normed = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + norm.eps)
        expected = (norm.weight.float() * normed.to(x.dtype) * torch.nn.functional.silu(g.float())).to(x.dtype)
        torch.testing.assert_close(out_oracle, expected, atol=0, rtol=0)

        # sigmoid 激活不在 silu/swish oracle 参考分支内，oracle 模式下也必须走融合内核
        sigmoid_norm = gdn_mod.FusedRMSNormGated(16, eps=1e-6, activation="sigmoid")
        calls["fused"] = 0
        _ = sigmoid_norm(x, g)
        assert calls["fused"] == 1

    def test_rms_norm_cast_before_affine_dispatches_production_op_then_oracle(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # 验证 cast_before_affine=True 时生产模式走生产 rms_norm_op，仅 XTUNER_HF_IMPL=true 切到 TorchRMSNormOp(cast_before_affine=True)
        monkeypatch.delenv("XTUNER_HF_IMPL", raising=False)
        monkeypatch.delenv("XTUNER_USE_NATIVE_RMSNORM", raising=False)
        norm = RMSNorm(16, cast_before_affine=True)
        assert not getattr(norm.rms_norm_op, "cast_before_affine", False)
        assert isinstance(norm._oracle_op, TorchRMSNormOp) and norm._oracle_op.cast_before_affine is True
        assert norm.rms_norm_op is not norm._oracle_op

        torch.manual_seed(2)
        x = torch.randn(2, 4, 16, dtype=torch.bfloat16)
        norm.weight.data = torch.randn(16, dtype=torch.bfloat16) * 3 + 5
        expected_prod = norm.rms_norm_op(x, norm.weight, norm.variance_epsilon)
        expected_oracle = norm._oracle_op(x, norm.weight, norm.variance_epsilon)
        assert not torch.equal(expected_prod, expected_oracle)

        monkeypatch.setenv("XTUNER_HF_IMPL", "false")
        torch.testing.assert_close(norm(x), expected_prod, atol=0, rtol=0)

        monkeypatch.setenv("XTUNER_HF_IMPL", "true")
        torch.testing.assert_close(norm(x), expected_oracle, atol=0, rtol=0)

        monkeypatch.setenv("XTUNER_HF_IMPL", "false")
        torch.testing.assert_close(norm(x), expected_prod, atol=0, rtol=0)


class TestModuleD5ABCInheritance:
    """Module/ 具体配置与模块继承 Rank-3 ABC 的契约测试。"""

    def test_config_and_module_abc_inheritance(self) -> None:
        # 验证所有迁移后的 module/ Config/Module 满足 issubclass/isinstance 且具体配置可构建
        config_pairs: list[tuple[type[Any], type[Any]]] = [
            (MHAConfig, SelfAttentionConfig),
            (MLAConfig, SelfAttentionConfig),
            (GatedDeltaNetConfig, AttentionConfig),
            (KDAConfig, AttentionConfig),
            (GreedyRouterConfig, RouterConfig),
            (NoAuxRouterConfig, RouterConfig),
            (MHCConfig, ResidualConfig),
            (SinglePassHCConfig, MHCConfig),
            (RopeParametersConfig, DefaultRoPEConfig),
            (MTPConfig, DraftHeadConfig),
        ]
        for concrete, base in config_pairs:
            assert issubclass(concrete, base), f"{concrete.__name__} must inherit {base.__name__}"

        module_pairs: list[tuple[type[Any], type[Any]]] = [
            (GreedyRouter, Router),
            (NoAuxRouter, Router),
            (RotaryEmbedding, BaseRotaryEmbedding),
            (MTPBlock, DraftHead),
        ]
        for concrete, base in module_pairs:
            assert issubclass(concrete, base), f"{concrete.__name__} must inherit {base.__name__}"

        greedy_cfg = GreedyRouterConfig(scoring_func="softmax", router_scaling_factor=1.0, norm_topk_prob=True)
        noaux_cfg = NoAuxRouterConfig(
            n_group=1, topk_group=1, scoring_func="sigmoid", router_scaling_factor=1.0, norm_topk_prob=True
        )
        assert isinstance(greedy_cfg, RouterConfig) and greedy_cfg.supports_bias_update is False
        assert isinstance(noaux_cfg, RouterConfig) and noaux_cfg.supports_bias_update is True
        greedy_router = greedy_cfg.build(4, 2)
        noaux_router = noaux_cfg.build(4, 2)
        assert isinstance(greedy_router, Router) and isinstance(greedy_router, GreedyRouter)
        assert isinstance(noaux_router, Router) and isinstance(noaux_router, NoAuxRouter)

        assert isinstance(
            MHAConfig(num_attention_heads=2, num_key_value_heads=2, head_dim=8, attn_impl="torch"), SelfAttentionConfig
        )
        mla_cfg = MLAConfig(
            num_attention_heads=2,
            head_dim=8,
            kv_lora_rank=8,
            q_lora_rank=None,
            qk_rope_head_dim=2,
            qk_nope_head_dim=6,
            v_head_dim=6,
            op_backend="torch",
        )
        assert isinstance(mla_cfg, SelfAttentionConfig)
        mla = mla_cfg.build(hidden_size=16, layer_type="sliding_attention", layer_idx=2)
        assert mla.attn_op.name == "torch" and mla.op_backend == "torch"
        assert mla.window_size == (-1, -1)

        mtp_cfg = MTPConfig(num_layers=1, share_weights=True, frozen=True)
        built = mtp_cfg.build(hidden_size=4, build_decoder_layer=lambda _idx: nn.Linear(4, 4))
        assert isinstance(built, DraftHead) and isinstance(built, MTPBlock)
        assert built.iter_stages() == list(built.layers)

    def test_mla_forward_dispatches_resolved_attn_op_with_window_size(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # 验证 MLA forward 经 self.attn_op 分派并透传 window_size，oracle 开关实时切换 oracle_op
        from xtuner.v1.module.attention.mla import MLAConfig as LocalMLAConfig
        from xtuner.v1.module.decoder_layer.contract import AttentionOutput
        from xtuner.v1.ops.attn import TORCH_EAGER_ATTN

        calls: list[dict[str, Any]] = []

        class _RecordingAttnOp:
            name = "recording"

            def is_available(self, device: str = "cuda") -> bool:
                return True

            def oracle_op(self) -> Any:
                return self

            def __call__(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, **kwargs: Any) -> Any:
                calls.append(kwargs)
                return TORCH_EAGER_ATTN(q, k, v, **kwargs)

        mla = (
            LocalMLAConfig(
                num_attention_heads=2,
                head_dim=4,
                kv_lora_rank=4,
                q_lora_rank=None,
                qk_rope_head_dim=2,
                qk_nope_head_dim=2,
                v_head_dim=2,
                sliding_window=3,
                op_backend="torch",
            )
            .build(hidden_size=8, layer_type="sliding_attention", layer_idx=1)
            .cpu()
        )
        mla.attn_op = _RecordingAttnOp()  # type: ignore[assignment]
        seq_ctx = SequenceContext.from_input_ids((torch.ones(1, 4, dtype=torch.long),), device="cpu")
        monkeypatch.setenv("XTUNER_HF_IMPL", "false")
        out = mla(torch.randn(1, 4, 8), (torch.randn(1, 4, 2), torch.randn(1, 4, 2)), seq_ctx)
        assert isinstance(out, AttentionOutput) and out.projected_output.shape == (1, 4, 8)
        assert len(calls) == 1 and calls[0]["window_size"] == (3, 3)

    def test_linear_attention_build_passes_layer_idx(self) -> None:
        # 验证 GatedDeltaNetConfig.build 与 KDAConfig.build 把 layer_idx 透传到具体注意力模块
        gdn_cfg = GatedDeltaNetConfig(
            num_value_heads=2,
            num_key_heads=2,
            key_head_dim=4,
            value_head_dim=4,
            conv_kernel_dim=4,
            hidden_act="silu",
            rms_norm_eps=1e-6,
        )
        gdn = gdn_cfg.build(hidden_size=16, layer_type=None, layer_idx=5)
        assert gdn.layer_idx == 5

        kda_cfg = KDAConfig(num_heads=2, head_dim=4, conv_kernel_size=4)
        kda = kda_cfg.build(hidden_size=16, layer_type=None, layer_idx=7)
        assert kda.layer_idx == 7

    def test_router_reset_and_update_bias_hooks(self) -> None:
        # 验证 NoAuxRouter.reset_router_buffers 清零偏置且 update_bias 同时支持预计算 updates 与 (load_diff, speed)
        cfg = NoAuxRouterConfig(
            n_group=1, topk_group=1, scoring_func="sigmoid", router_scaling_factor=1.0, norm_topk_prob=True
        )
        router = cfg.build(n_routed_experts=4, num_experts_per_tok=2).cpu()
        assert isinstance(router, NoAuxRouter)
        router.e_score_correction_bias.fill_(3.0)
        router.reset_router_buffers()
        assert torch.equal(router.e_score_correction_bias, torch.zeros(4))

        router.update_bias(torch.tensor([0.5, -0.25, 0.0, 1.0]))
        torch.testing.assert_close(router.e_score_correction_bias, torch.tensor([0.5, -0.25, 0.0, 1.0]))

        router.reset_router_buffers()
        router.update_bias(torch.tensor([1.0, -1.0, 0.0, 2.0]), 0.1)
        torch.testing.assert_close(router.e_score_correction_bias, torch.tensor([-0.1, 0.1, 0.0, -0.1]))
        assert not hasattr(router, "e_score_correction_bias_vl")

    def test_mhc_and_single_pass_configs_build_connectors(self) -> None:
        # 验证 MHCConfig/SinglePassHCConfig 作为 ResidualConfig 构建对应连接器且透传可选 norm_eps
        mhc_cfg = MHCConfig(hc_mult=4)
        single_cfg = SinglePassHCConfig()
        assert isinstance(mhc_cfg, ResidualConfig) and isinstance(single_cfg, MHCConfig)
        hc_default = mhc_cfg.build(hidden_size=16)
        assert isinstance(hc_default, HyperConnection) and hc_default.norm_eps == 1e-6
        hc_custom = MHCConfig(hc_mult=4, norm_eps=1e-5).build(hidden_size=16)
        assert isinstance(hc_custom, HyperConnection) and hc_custom.norm_eps == 1e-5
        assert isinstance(single_cfg.build(hidden_size=16), SinglePassHC)

    def test_rope_parameters_config_build_and_legacy_conversion(self) -> None:
        # 验证 RopeParametersConfig 继承 DefaultRoPEConfig、mrope_interleaved 构建与 HF default 导出，以及 Qwen3VLTextRotaryEmbedding 归属 model/qwen3_vl
        import xtuner.v1.module as module_pkg
        import xtuner.v1.module.rope as rope_pkg
        from xtuner.v1.model.qwen3_vl import Qwen3VLTextRotaryEmbedding

        cfg = RopeParametersConfig(rope_theta=500000.0, partial_rotary_factor=0.5)
        assert isinstance(cfg, DefaultRoPEConfig)
        model_cfg = SimpleNamespace(
            max_position_embeddings=32,
            hidden_size=16,
            num_attention_heads=2,
            num_key_value_heads=2,
            rope_parameters_cfg=cfg,
            rope_scaling_cfg=None,
            rope_theta=500000.0,
        )
        rope = cfg.build(model_cfg)
        assert isinstance(rope, RotaryEmbedding) and isinstance(rope, BaseRotaryEmbedding)
        cos, sin = rope(torch.randn(1, 4, 16), torch.arange(4).view(1, 4))
        assert cos.shape == (1, 4, 4) and sin.shape == (1, 4, 4)

        legacy = RopeScalingConfig(type="linear", factor=2.0, partial_rotary_factor=0.5)
        converted = legacy.to_rope_config(rope_theta=1234.0)
        assert isinstance(converted, RopeParametersConfig)
        assert converted.rope_theta == 1234.0 and converted.rope_type == "linear" and converted.factor == 2.0

        mrope_cfg = RopeParametersConfig(rope_theta=5000000.0, rope_type="mrope_interleaved", mrope_section=[2, 1, 1])
        mrope_model_cfg = SimpleNamespace(
            max_position_embeddings=32,
            hidden_size=16,
            num_attention_heads=2,
            num_key_value_heads=2,
            head_dim=8,
            rope_parameters_cfg=mrope_cfg,
            rope_scaling_cfg=None,
            rope_theta=5000000.0,
        )
        mrope = mrope_cfg.build(mrope_model_cfg)
        assert isinstance(mrope, InterleavedMRoPEEmbedding) and isinstance(mrope, BaseRotaryEmbedding)
        assert issubclass(Qwen3VLTextRotaryEmbedding, InterleavedMRoPEEmbedding)
        assert not hasattr(rope_pkg, "Qwen3VLTextRotaryEmbedding")
        assert not hasattr(module_pkg, "Qwen3VLTextRotaryEmbedding")
        hf_params = mrope_cfg.to_rope_parameters_dict()
        assert hf_params is not None
        assert hf_params["rope_type"] == "default" and hf_params["mrope_section"] == [2, 1, 1]
        hf_scaling = mrope_cfg.to_rope_scaling_dict()
        assert hf_scaling is not None and hf_scaling["type"] == "default" and hf_scaling["mrope_section"] == [2, 1, 1]

    def test_sequence_context_deep_sp_methods_used_without_private_fields(self) -> None:
        # 验证 MTP 与 KDA 代码中不再直接访问 SequenceContext 私有 SP 字段
        assert hasattr(SequenceContext, "slice_sp_tokens")
        assert hasattr(SequenceContext, "validate_equal_contiguous_sp_shard")
        assert hasattr(SequenceContext, "clear_raw_inputs_embeds_cache")
        import ast
        from pathlib import Path

        root = Path(__file__).resolve().parents[2]
        for rel in (
            "xtuner/v1/module/mtp/utils.py",
            "xtuner/v1/module/mtp/mtp_block.py",
            "xtuner/v1/module/attention/kda.py",
        ):
            source = (root / rel).read_text(encoding="utf-8")
            assert "._shard_start" not in source and "._shard_size" not in source
            assert "._raw_inputs_embeds" not in source
            ast.parse(source)
