# Copyright (c) OpenMMLab. All rights reserved.
"""Wave S2-1 全链路 ``op_cfg`` 透传、四级优先级、反构造期烘焙与构建期 fail-fast 行为测试。

- TestOpCfgFourTierPrecedence  验证 ``op_override > attn_by_layer_type > op_cfg > module_local > auto`` 四级优先级与零误伤不变式。
    - test_mha_preserves_local_flex_when_op_cfg_only_sets_group_gemm  仅设置 group_gemm 时 MHAConfig(attn_impl='flex_attention') 保持 flex 且 q/k norm 透传 op_cfg
    - test_mla_op_cfg_precedence_and_norm_propagation  MLAConfig 遵循四级优先级、透传 q_a/kv_a norm 并在前向透传 cu_seqlens_q_cpu
- TestModuleCoreAndModuleOpCfgWiring  验证 ``StandardDecoderLayer``、BF16/FP8 分组 GEMM、KDA/GDN、MTP 与 mHC 的 ``op_cfg`` 全链路接线。
    - test_standard_decoder_layer_propagates_all_op_cfg_fields  StandardDecoderLayerConfig.build 将 attn/rms_norm/group_gemm/moe_permute/mhc 全部落位
    - test_build_grouped_linear_propagates_group_gemm_to_bf16_and_fp8  build_grouped_linear 与 MoEBlock 同步向 BF16 与 FP8 GroupedLinear 透传 group_gemm
    - test_kda_gdn_and_mtp_propagate_op_cfg  KDA/GatedDeltaNet 透传 causal_conv1d，MTPConfig/MTPLayer 透传 rms_norm
    - test_mhc_op_cfg_torch_bypasses_triton_post_and_removes_import_time_env  mhc 移除导入期全局变量，op_cfg(mhc='torch') 静态选路 eager
- TestAntiBakingLiveOracleToggle  验证 KDA 与 GatedDeltaNet 不在 ``__init__`` 烘焙 ``XTUNER_HF_IMPL``。
    - test_kda_and_gdn_live_toggle_hf_oracle_after_construction  构造后实时切换 XTUNER_HF_IMPL 即刻在生产与 oracle 核间双向切换
- TestBuildTimeFailFast  验证未接入的 Stage-3 占位后端在构建期立即抛 ``RuntimeError``。
    - test_unwired_stage3_backends_raise_runtime_error_at_build_time  flash_v4、deep_gemm（BF16/FP8）与 tile_kernels 在 build 期 fail-fast
"""

from __future__ import annotations

from typing import Any

import pytest
import torch
import torch.nn as nn

import xtuner.v1.module.residual.mhc as mhc_mod
from xtuner.v1.data_proto import SequenceContext
from xtuner.v1.float8.config import Float8Config, ScalingGranularity
from xtuner.v1.float8.float8_gmm_tile_wise import TileWiseFloat8GroupedLinear
from xtuner.v1.module.attention.gated_deltanet import GatedDeltaNetConfig
from xtuner.v1.module.attention.kda import KDAConfig
from xtuner.v1.module.attention.mha import MHAConfig
from xtuner.v1.module.attention.mla import MLAConfig
from xtuner.v1.module.decoder_layer import (
    MoEFFNConfig,
    StandardDecoderLayerConfig,
)
from xtuner.v1.module.grouped_linear import GroupedLinear, MoEBlock, build_grouped_linear
from xtuner.v1.module.mtp import MTPBlock, MTPConfig, MTPLayer
from xtuner.v1.module.residual import HyperConnection, MHCConfig, SinglePassHC, SinglePassHCConfig
from xtuner.v1.module.rms_norm import RMSNormConfig
from xtuner.v1.ops import AttnOp, AttnOpOutputs, OpBackendConfig
from xtuner.v1.ops.attn import FLEX_ATTN, TORCH_EAGER_ATTN
from xtuner.v1.ops.causal_conv1d import TORCH_CAUSAL_CONV1D
from xtuner.v1.ops.moe import TORCH_FP8_GROUP_GEMM, TORCH_GROUP_GEMM, TORCH_MOE_PERMUTE
from xtuner.v1.ops.rms_norm import TORCH_RMS_NORM


class _DummyOverrideAttnOp(AttnOp):
    name = "dummy_override"

    def is_available(self, device: str = "cuda") -> bool:
        del device
        return True

    def oracle_op(self) -> AttnOp:
        return TORCH_EAGER_ATTN

    def __call__(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, **kwargs: Any) -> AttnOpOutputs:
        return TORCH_EAGER_ATTN(q, k, v, **kwargs)


class TestOpCfgFourTierPrecedence:
    """验证 op_override > attn_by_layer_type > op_cfg > module_local > auto
    四级优先级。"""

    def test_mha_preserves_local_flex_when_op_cfg_only_sets_group_gemm(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # 验证只传 OpBackendConfig(group_gemm='torch') 时 MHAConfig(attn_impl='flex_attention') 保持 flex 零误伤，并验证四级优先级与 q/k norm 透传
        # 示例:
        #   op_cfg = OpBackendConfig(group_gemm="torch") -> attn_op is FLEX_ATTN
        #   op_cfg = OpBackendConfig(attn="torch", attn_by_layer_type={"sliding_attention": "flex"}) -> full=torch, sliding=flex
        monkeypatch.setenv("XTUNER_USE_NATIVE_RMSNORM", "0")
        mha_cfg = MHAConfig(
            num_attention_heads=2,
            num_key_value_heads=2,
            head_dim=8,
            qk_norm=True,
            attn_impl="flex_attention",
        )

        # Tier 4 零误伤：op_cfg.attn 与 attn_by_layer_type 均为 None，局部 flex_attention 保持生效
        mha_flex = mha_cfg.build(
            hidden_size=16,
            layer_type="full_attention",
            op_cfg=OpBackendConfig(group_gemm="torch"),
        )
        assert mha_flex.attn_op is FLEX_ATTN

        # Tier 3 & Tier 2：attn_by_layer_type 覆盖 op_cfg.attn，且 rms_norm 透传至 q_norm / k_norm
        layered_op_cfg = OpBackendConfig(
            attn="torch",
            attn_by_layer_type={"sliding_attention": "flex"},
            rms_norm="torch",
        )
        mha_full = mha_cfg.build(hidden_size=16, layer_type="full_attention", op_cfg=layered_op_cfg)
        mha_sliding = mha_cfg.build(hidden_size=16, layer_type="sliding_attention", op_cfg=layered_op_cfg)
        assert mha_full.attn_op is TORCH_EAGER_ATTN
        assert mha_sliding.attn_op is FLEX_ATTN
        assert mha_full.q_norm.rms_norm_op is TORCH_RMS_NORM
        assert mha_full.k_norm.rms_norm_op is TORCH_RMS_NORM

        # Tier 1：显式 attn_op_override 优先于 attn_by_layer_type 与 op_cfg.attn
        override_op = _DummyOverrideAttnOp()
        mha_override = mha_cfg.build(
            hidden_size=16,
            layer_type="sliding_attention",
            op_cfg=layered_op_cfg,
            attn_op_override=override_op,
        )
        assert mha_override.attn_op is override_op

    def test_mla_op_cfg_precedence_and_norm_propagation(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # 验证 MLAConfig 遵守四级优先级、向 q_a/kv_a layernorm 透传 op_cfg.rms_norm 并在前向透传 cu_seqlens_q_cpu
        monkeypatch.setenv("XTUNER_USE_NATIVE_RMSNORM", "0")
        mla_cfg = MLAConfig(
            num_attention_heads=2,
            head_dim=4,
            kv_lora_rank=4,
            q_lora_rank=4,
            qk_rope_head_dim=2,
            qk_nope_head_dim=2,
            v_head_dim=2,
            op_backend="flex",
        )
        # 仅设置 group_gemm 时保持局部 op_backend="flex"
        mla_flex = mla_cfg.build(
            hidden_size=8, layer_type="full_attention", op_cfg=OpBackendConfig(group_gemm="torch")
        )
        assert mla_flex.attn_op is FLEX_ATTN and mla_flex.op_backend == "flex"

        # op_cfg.attn_by_layer_type 与 rms_norm 透传
        op_cfg = OpBackendConfig(
            attn="flex",
            attn_by_layer_type={"sliding_attention": "torch"},
            rms_norm="torch",
        )
        mla_sliding = mla_cfg.build(hidden_size=8, layer_type="sliding_attention", op_cfg=op_cfg)
        assert mla_sliding.attn_op is TORCH_EAGER_ATTN and mla_sliding.op_backend == "torch"
        assert mla_sliding.q_a_layernorm.rms_norm_op is TORCH_RMS_NORM
        assert mla_sliding.kv_a_layernorm.rms_norm_op is TORCH_RMS_NORM

        # 显式 op_backend 参数高于 op_cfg
        mla_override = mla_cfg.build(hidden_size=8, layer_type="full_attention", op_backend="torch", op_cfg=op_cfg)
        assert mla_override.attn_op is TORCH_EAGER_ATTN

        # 前向透传 cu_seqlens_q_cpu
        seen_kwargs: list[dict[str, Any]] = []

        class _RecordingAttn(AttnOp):
            name = "recording"

            def oracle_op(self) -> AttnOp:
                return self

            def __call__(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, **kwargs: Any) -> AttnOpOutputs:
                seen_kwargs.append(kwargs)
                return TORCH_EAGER_ATTN(q, k, v, **kwargs)

        mla_sliding.attn_op = _RecordingAttn()
        seq_ctx = SequenceContext.from_input_ids((torch.ones(1, 4, dtype=torch.long),), device="cpu")
        monkeypatch.delenv("XTUNER_HF_IMPL", raising=False)
        out = mla_sliding(torch.randn(1, 4, 8), (torch.randn(1, 4, 2), torch.randn(1, 4, 2)), seq_ctx)
        assert out.projected_output.shape == (1, 4, 8)
        assert len(seen_kwargs) == 1 and seen_kwargs[0]["cu_seqlens_q_cpu"] is seq_ctx.cu_seq_lens_q_cpu


class TestModuleCoreAndModuleOpCfgWiring:
    """验证 StandardDecoderLayer、GroupedLinear、KDA/GDN、MTP 与 mHC 的 op_cfg
    全链路接线。"""

    def test_standard_decoder_layer_propagates_all_op_cfg_fields(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # 验证 StandardDecoderLayerConfig.build 将 attn/rms_norm/group_gemm/moe_permute/mhc 全部透传至对应子模块
        monkeypatch.setenv("XTUNER_USE_NATIVE_RMSNORM", "0")
        op_cfg = OpBackendConfig(
            attn="torch",
            rms_norm="torch",
            group_gemm="torch",
            moe_permute="torch",
            mhc="torch",
        )
        layer_cfg = StandardDecoderLayerConfig(
            attention=MHAConfig(
                num_attention_heads=2,
                num_key_value_heads=2,
                head_dim=8,
                qk_norm=True,
                attn_impl="flash_attention",
            ),
            norm_cfg=RMSNormConfig(eps=1e-5),
            attn_output_norm_cfg=RMSNormConfig(eps=1e-5),
            mlp_output_norm_cfg=RMSNormConfig(eps=1e-5),
            moe_ffn_cfg=MoEFFNConfig(
                moe_intermediate_size=8,
                n_routed_experts=2,
                num_experts_per_tok=1,
            ),
            residual_cfg=MHCConfig(hc_mult=2),
        )
        layer = layer_cfg.build(hidden_size=16, layer_idx=0, layer_type="full_attention", op_cfg=op_cfg)
        self_attn: Any = layer.self_attn
        assert self_attn is not None and self_attn.attn_op is TORCH_EAGER_ATTN
        assert self_attn.q_norm.rms_norm_op is TORCH_RMS_NORM
        assert self_attn.k_norm.rms_norm_op is TORCH_RMS_NORM
        for norm in (
            layer.input_layernorm,
            layer.post_attention_layernorm,
            layer.attn_output_norm,
            layer.mlp_output_norm,
        ):
            assert norm is not None and norm.rms_norm_op is TORCH_RMS_NORM
        assert layer.mlp is not None
        assert layer.mlp.experts.fused_w1w3.group_gemm_op is TORCH_GROUP_GEMM  # type: ignore[union-attr]
        assert layer.mlp.experts.fused_w2.group_gemm_op is TORCH_GROUP_GEMM  # type: ignore[union-attr]
        assert layer.mlp.dispatcher.moe_permute_op is TORCH_MOE_PERMUTE  # type: ignore[union-attr]
        assert isinstance(layer.attn_residual, HyperConnection) and layer.attn_residual.mhc_backend == "torch"
        assert isinstance(layer.mlp_residual, HyperConnection) and layer.mlp_residual.mhc_backend == "torch"

    def test_build_grouped_linear_propagates_group_gemm_to_bf16_and_fp8(self) -> None:
        # 验证 build_grouped_linear 与 MoEBlock 将 op_cfg.group_gemm 同时透传给 BF16 GroupedLinear 与 FP8 TileWiseFloat8GroupedLinear
        bf16_layer = build_grouped_linear(128, 128, 2, group_gemm_backend="torch")
        assert isinstance(bf16_layer, GroupedLinear) and bf16_layer.group_gemm_op is TORCH_GROUP_GEMM

        fp8_cfg = Float8Config(scaling_granularity_grouped_gemm=ScalingGranularity.TILEWISE)
        fp8_layer = build_grouped_linear(128, 128, 2, float8_cfg=fp8_cfg, group_gemm_backend="torch")
        assert isinstance(fp8_layer, TileWiseFloat8GroupedLinear)
        assert fp8_layer.fp8_group_gemm_op is TORCH_FP8_GROUP_GEMM

        fp8_block = MoEBlock(
            hidden_size=128,
            moe_intermediate_size=128,
            n_routed_experts=2,
            float8_cfg=fp8_cfg,
            op_cfg=OpBackendConfig(group_gemm="torch"),
        )
        assert isinstance(fp8_block.fused_w1w3, TileWiseFloat8GroupedLinear)
        assert isinstance(fp8_block.fused_w2, TileWiseFloat8GroupedLinear)
        assert fp8_block.fused_w1w3.fp8_group_gemm_op is TORCH_FP8_GROUP_GEMM
        assert fp8_block.fused_w2.fp8_group_gemm_op is TORCH_FP8_GROUP_GEMM

        # build_grouped_linear FP8 分支显式传 device='cpu' 时须按 CPU 解析为 TORCH_FP8_GROUP_GEMM
        fp8_cpu = build_grouped_linear(128, 128, 2, float8_cfg=fp8_cfg, device="cpu")
        assert isinstance(fp8_cpu, TileWiseFloat8GroupedLinear)
        assert fp8_cpu.fp8_group_gemm_op is TORCH_FP8_GROUP_GEMM

    def test_kda_gdn_and_mtp_propagate_op_cfg(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # 验证 KDAConfig/GatedDeltaNetConfig 不再吞掉 op_cfg（透传 causal_conv1d），且 MTPConfig/MTPLayer 透传 rms_norm
        monkeypatch.setenv("XTUNER_USE_NATIVE_RMSNORM", "0")
        conv_cfg = OpBackendConfig(causal_conv1d="torch", rms_norm="torch")

        kda = KDAConfig(num_heads=2, head_dim=4, conv_kernel_size=4).build(
            hidden_size=8,
            layer_idx=1,
            op_cfg=conv_cfg,
        )
        assert kda.causal_conv1d_op is TORCH_CAUSAL_CONV1D
        assert kda.q_conv1d.causal_conv1d_op is TORCH_CAUSAL_CONV1D
        assert kda.k_conv1d.causal_conv1d_op is TORCH_CAUSAL_CONV1D
        assert kda.v_conv1d.causal_conv1d_op is TORCH_CAUSAL_CONV1D

        # KimiDeltaAttention 显式传 device='cpu' 时 q/k/v_conv1d 直接复用已解析算子不回退宿主机 CUDA
        from xtuner.v1.module.attention.kda import KimiDeltaAttention

        kda_cpu = KimiDeltaAttention(hidden_size=8, num_heads=2, head_dim=4, conv_kernel_size=4, device="cpu")
        assert kda_cpu.causal_conv1d_op is TORCH_CAUSAL_CONV1D
        assert kda_cpu.q_conv1d.causal_conv1d_op is kda_cpu.causal_conv1d_op
        assert kda_cpu.k_conv1d.causal_conv1d_op is kda_cpu.causal_conv1d_op
        assert kda_cpu.v_conv1d.causal_conv1d_op is kda_cpu.causal_conv1d_op

        gdn = GatedDeltaNetConfig(
            num_value_heads=2,
            num_key_heads=2,
            key_head_dim=2,
            value_head_dim=2,
            conv_kernel_dim=4,
            hidden_act="silu",
            rms_norm_eps=1e-6,
        ).build(hidden_size=8, layer_idx=2, op_cfg=conv_cfg)
        assert gdn.causal_conv1d_op is TORCH_CAUSAL_CONV1D

        mtp_block = MTPConfig(num_layers=1, share_weights=True, frozen=True).build(
            hidden_size=8,
            build_decoder_layer=lambda _i: nn.Linear(8, 8),
            op_cfg=conv_cfg,
        )
        assert isinstance(mtp_block, MTPBlock)
        mtp_layer = mtp_block.layers[0]
        assert isinstance(mtp_layer, MTPLayer)
        assert mtp_layer.enorm.rms_norm_op is TORCH_RMS_NORM
        assert mtp_layer.hnorm.rms_norm_op is TORCH_RMS_NORM
        assert mtp_layer.final_layernorm.rms_norm_op is TORCH_RMS_NORM

    def test_mhc_op_cfg_torch_bypasses_triton_post_and_removes_import_time_env(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # 验证 mhc.py 已移除导入期 _USE_MHC_KERNELS 与 _hc_post_fused_available，op_cfg(mhc='torch') 静态走 eager
        assert not hasattr(mhc_mod, "_USE_MHC_KERNELS")
        assert not hasattr(mhc_mod, "_hc_post_fused_available")

        hc = MHCConfig(hc_mult=2).build(hidden_size=16, op_cfg=OpBackendConfig(mhc="torch"))
        sp_hc = SinglePassHCConfig(hc_mult=2).build(hidden_size=16, op_cfg=OpBackendConfig(mhc="torch"))
        assert isinstance(hc, HyperConnection) and hc.mhc_backend == "torch"
        assert isinstance(sp_hc, SinglePassHC) and sp_hc.mhc_backend == "torch"

        import xtuner.v1.ops.hc_post as hc_post_ops

        monkeypatch.setattr(
            hc_post_ops,
            "hc_post_fused",
            lambda *a, **kw: (_ for _ in ()).throw(AssertionError("mhc='torch' must not call hc_post_fused")),
        )
        monkeypatch.delenv("XTUNER_HF_IMPL", raising=False)
        streams = torch.randn(1, 4, 2, 16, dtype=torch.bfloat16)
        delta, state = hc.pre(streams)
        out = hc.post(delta, state)
        assert out.shape == streams.shape and torch.isfinite(out).all()


class TestAntiBakingLiveOracleToggle:
    """验证 KDA 与 GatedDeltaNet 不在构造期烘焙 XTUNER_HF_IMPL，前向实时切换。"""

    def test_kda_and_gdn_live_toggle_hf_oracle_after_construction(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # 验证在 XTUNER_HF_IMPL=false 下构造 KDA/GDN 后再切换 XTUNER_HF_IMPL=true/false，内核与门控实时切换而非构造期锁死
        from fla.ops.gated_delta_rule import chunk_gated_delta_rule as hf_chunk_gdn
        from fla.ops.kda import chunk_kda as hf_chunk_kda

        from xtuner.v1.ops.gated_deltanet._chunk_gated_delta_rule import chunk_gated_delta_rule as prod_chunk_gdn
        from xtuner.v1.ops.kda._chunk_kda import chunk_kda as prod_chunk_kda
        from xtuner.v1.ops.kda._fused_kda_gate import (
            fused_kda_gate as prod_kda_gate,
        )
        from xtuner.v1.ops.kda._fused_kda_gate import (
            torch_fused_kda_gate as oracle_kda_gate,
        )

        # 从 prod 态构造后切换到 oracle 再切回 prod
        monkeypatch.setenv("XTUNER_HF_IMPL", "false")
        kda = KDAConfig(num_heads=2, head_dim=4, conv_kernel_size=4).build(
            hidden_size=8, op_cfg=OpBackendConfig(causal_conv1d="torch")
        )
        gdn = GatedDeltaNetConfig(
            num_value_heads=2,
            num_key_heads=2,
            key_head_dim=2,
            value_head_dim=2,
            conv_kernel_dim=4,
            hidden_act="silu",
            rms_norm_eps=1e-6,
        ).build(hidden_size=8, op_cfg=OpBackendConfig(causal_conv1d="torch"))

        assert kda._chunk_kda is prod_chunk_kda and kda._fused_kda_gate is prod_kda_gate
        assert gdn.chunk_gated_delta_rule is prod_chunk_gdn

        monkeypatch.setenv("XTUNER_HF_IMPL", "true")
        assert kda._chunk_kda is hf_chunk_kda and kda._fused_kda_gate is oracle_kda_gate
        assert gdn.chunk_gated_delta_rule is hf_chunk_gdn

        monkeypatch.setenv("XTUNER_HF_IMPL", "false")
        assert kda._chunk_kda is prod_chunk_kda and kda._fused_kda_gate is prod_kda_gate
        assert gdn.chunk_gated_delta_rule is prod_chunk_gdn

        # 反向验证：从 oracle 态构造后再切回 prod，同样不被锁死在 oracle
        monkeypatch.setenv("XTUNER_HF_IMPL", "true")
        kda_oracle_built = KDAConfig(num_heads=2, head_dim=4, conv_kernel_size=4).build(
            hidden_size=8, op_cfg=OpBackendConfig(causal_conv1d="torch")
        )
        gdn_oracle_built = GatedDeltaNetConfig(
            num_value_heads=2,
            num_key_heads=2,
            key_head_dim=2,
            value_head_dim=2,
            conv_kernel_dim=4,
            hidden_act="silu",
            rms_norm_eps=1e-6,
        ).build(hidden_size=8, op_cfg=OpBackendConfig(causal_conv1d="torch"))
        assert kda_oracle_built._chunk_kda is hf_chunk_kda
        assert gdn_oracle_built.chunk_gated_delta_rule is hf_chunk_gdn

        monkeypatch.setenv("XTUNER_HF_IMPL", "false")
        assert kda_oracle_built._chunk_kda is prod_chunk_kda
        assert gdn_oracle_built.chunk_gated_delta_rule is prod_chunk_gdn


class TestBuildTimeFailFast:
    """验证未接入的 Stage-3 占位后端在 cfg.build() 构建期立即抛 RuntimeError。"""

    def test_unwired_stage3_backends_raise_runtime_error_at_build_time(self) -> None:
        # 验证 attn='flash_v4'、group_gemm='deep_gemm'（BF16 与 FP8）和 mhc='tile_kernels' 在构建期即 fail-fast
        with pytest.raises(RuntimeError):
            MHAConfig(num_attention_heads=2, num_key_value_heads=2, head_dim=8).build(
                hidden_size=16,
                op_cfg=OpBackendConfig(attn="flash_v4"),
            )

        moe_cfg = MoEFFNConfig(hidden_size=128, moe_intermediate_size=128, n_routed_experts=2, num_experts_per_tok=1)
        with pytest.raises(RuntimeError):
            moe_cfg.build(op_cfg=OpBackendConfig(group_gemm="deep_gemm"))

        fp8_cfg = Float8Config(scaling_granularity_grouped_gemm=ScalingGranularity.TILEWISE)
        with pytest.raises(RuntimeError):
            moe_cfg.build(float8_cfg=fp8_cfg, op_cfg=OpBackendConfig(group_gemm="deep_gemm"))

        with pytest.raises(RuntimeError):
            MHCConfig(hc_mult=4).build(hidden_size=16, op_cfg=OpBackendConfig(mhc="tile_kernels"))

        with pytest.raises(RuntimeError):
            SinglePassHCConfig(hc_mult=4).build(hidden_size=16, op_cfg=OpBackendConfig(mhc="tile_kernels"))
