# Copyright (c) OpenMMLab. All rights reserved.
"""模型层 ``TransformerConfig.op_cfg`` 全链路接线、Rank-7 子类与纯函数式 ``dropout`` 行为测试。

- TestBackboneModelOpCfgWiring  验证 ``TransformerConfig.op_cfg`` 在 Qwen3MoE 与 GPT-OSS 的全链路接线与序列化隔离。
    - test_qwen3_moe_op_cfg_group_gemm_preserves_flex_attention_and_excludes_serialization  Qwen3MoE 仅设 group_gemm='torch' 时 BF16/FP8 均走 torch、flex 注意力零误伤，且 op_cfg 不进 state_dict 与 HF config.json
    - test_gpt_oss_op_cfg_overrides_flash_sink_and_respects_layer_type  GptOss 传 op_cfg(attn='torch') 走 TORCH_EAGER_ATTN 不被 flash sink 强行覆盖，且支持按 layer_type 覆写与 cu_seqlens_q_cpu 参数契约
- TestRank7SparseModelsOpCfgAndLiveOracle  验证 DeepSeek-V4.1（含 DSpark/CSA2）、GLM-5.2 与 GLM-5.3 的 ``op_cfg`` 透传与实时 oracle 切换。
    - test_deepseek_v41_backbone_and_dspark_op_cfg_and_live_oracle  DeepseekV41 主干与 DSpark 透传全套 op_cfg，CSA2 构造期校验 sink 且前向零重复解析并实时响应 XTUNER_HF_IMPL
    - test_glm52_dsa_mla_op_cfg_and_live_oracle  DSAMLAConfig 透传 op_cfg(sparse_mla/rms_norm) 且构造后实时切换 XTUNER_HF_IMPL
    - test_glm53_nope_dsa_mla_and_mhc_op_cfg_and_live_oracle  Glm53TextMoE 透传 sparse_mla/rms_norm/group_gemm/moe_permute/causal_conv1d/mhc，NoPEDSAMLA 实时切换 XTUNER_HF_IMPL 且 tile_kernels 构建期 fail-fast
- TestPureFunctionalDropoutAndInternS1Vision  验证纯算子包 ``ops/others.py`` 零 ``nn.Module`` 子类导出且 ``intern_s1/vision.py`` ``_Dropout`` 正常工作。
    - test_ops_others_exports_zero_nn_module_subclasses_and_intern_s1_dropout_works  ops.others 零 nn.Module 导出，intern_s1 _Dropout 委托纯函数 dropout 且行为正确
"""

from __future__ import annotations

import inspect
from typing import Any

import pytest
import torch
import torch.nn as nn

import xtuner.v1.model.deepseek_v41.csa2.sparse as csa2_sparse_mod
import xtuner.v1.ops.others as others_mod
from xtuner.v1.data_proto import SequenceContext
from xtuner.v1.float8.config import Float8Config, ScalingGranularity
from xtuner.v1.float8.float8_gmm_tile_wise import TileWiseFloat8GroupedLinear
from xtuner.v1.model.deepseek_v41 import DeepseekV41Config, DeepseekV41MTPConfig
from xtuner.v1.model.deepseek_v41.csa2 import CSA2Config
from xtuner.v1.model.deepseek_v41.csa2.attention import CSA2Attention
from xtuner.v1.model.glm52.dsa_mla import DSAMLAConfig
from xtuner.v1.model.glm53.nope_dsa_mla import NoPEDSAMLAConfig
from xtuner.v1.model.glm53.text import Glm53TextMoEConfig
from xtuner.v1.model.gpt_oss import GptOssConfig
from xtuner.v1.model.gpt_oss.ops import GPT_OSS_FLASH_SINK_ATTN, GptOssFlashSinkAttnOp
from xtuner.v1.model.intern_s1.config import InternS1VisionConfig
from xtuner.v1.model.intern_s1.vision import InternS1VisionAttention, _Dropout
from xtuner.v1.model.qwen3 import Qwen3MoE30BA3Config, Qwen3MoEConfig
from xtuner.v1.module.attention import KDAConfig, MHAConfig
from xtuner.v1.module.residual import HyperConnection, MHCConfig, SinglePassHCConfig
from xtuner.v1.module.router import GreedyRouterConfig, NoAuxRouterConfig
from xtuner.v1.module_core.grouped_linear import GroupedLinear
from xtuner.v1.ops import OpBackendConfig
from xtuner.v1.ops.attn import FLEX_ATTN, TORCH_EAGER_ATTN
from xtuner.v1.ops.causal_conv1d import TORCH_CAUSAL_CONV1D
from xtuner.v1.ops.moe import TORCH_FP8_GROUP_GEMM, TORCH_GROUP_GEMM, TORCH_MOE_PERMUTE
from xtuner.v1.ops.rms_norm import TORCH_RMS_NORM
from xtuner.v1.ops.sparse_mla import TORCH_SPARSE_MLA, SparseMLAOp, SparseMLAOutputs
from xtuner.v1.utils import get_device


class _CountingSparseMLAOp(SparseMLAOp):
    """独立计数生产/oracle 调用次数的测试 SparseMLAOp。"""

    name = "counting_sparse_mla"
    supports_attn_sink = True

    def __init__(self) -> None:
        self.prod_calls = 0
        self.oracle_calls = 0
        self._oracle = _CountingSparseMLAOracle(self)

    def oracle_op(self) -> SparseMLAOp:
        return self._oracle

    def __call__(
        self,
        q: torch.Tensor,
        kv: torch.Tensor,
        indices: torch.Tensor,
        scaling: float | None,
        value_dim: int | None = None,
        *,
        attn_sink: torch.Tensor | None = None,
    ) -> SparseMLAOutputs:
        self.prod_calls += 1
        return TORCH_SPARSE_MLA(q, kv, indices, scaling, value_dim=value_dim, attn_sink=attn_sink)


class _CountingSparseMLAOracle(SparseMLAOp):
    name = "counting_sparse_mla_oracle"
    supports_attn_sink = True

    def __init__(self, parent: _CountingSparseMLAOp) -> None:
        self._parent = parent

    def oracle_op(self) -> SparseMLAOp:
        return self

    def __call__(
        self,
        q: torch.Tensor,
        kv: torch.Tensor,
        indices: torch.Tensor,
        scaling: float | None,
        value_dim: int | None = None,
        *,
        attn_sink: torch.Tensor | None = None,
    ) -> SparseMLAOutputs:
        self._parent.oracle_calls += 1
        return TORCH_SPARSE_MLA(q, kv, indices, scaling, value_dim=value_dim, attn_sink=attn_sink)


class TestBackboneModelOpCfgWiring:
    """验证 TransformerConfig.op_cfg 在 Qwen3MoE 与 GPT-OSS 的全链路接线与序列化隔离。"""

    def test_qwen3_moe_op_cfg_group_gemm_preserves_flex_attention_and_excludes_serialization(self) -> None:
        # 验证 Qwen3MoE 仅传 op_cfg=OpBackendConfig(group_gemm='torch') 时 BF16/FP8 GroupedLinear 均走 torch、flex 注意力零误伤，且 op_cfg 不进 state_dict/hf_config
        common_kwargs: dict[str, Any] = dict(
            vocab_size=64,
            max_position_embeddings=64,
            pad_token_id=0,
            bos_token_id=1,
            eos_token_id=2,
            num_hidden_layers=2,
            first_k_dense_replace=1,
            hidden_size=128,
            intermediate_size=128,
            moe_intermediate_size=128,
            rms_norm_eps=1e-5,
            hidden_act="silu",
            attention=MHAConfig(
                num_attention_heads=4,
                num_key_value_heads=2,
                head_dim=32,
                qk_norm=True,
                attn_impl="flex_attention",
            ),
            n_routed_experts=2,
            n_shared_experts=0,
            num_experts_per_tok=1,
            router=GreedyRouterConfig(scoring_func="softmax", router_scaling_factor=1.0, norm_topk_prob=True),
            compile_cfg=False,
            op_cfg=OpBackendConfig(group_gemm="torch"),
        )
        bf16_cfg = Qwen3MoEConfig(**common_kwargs)
        with torch.device("meta"):
            bf16_model = bf16_cfg.build()

        moe_layer = bf16_model.layers["1"]
        assert moe_layer.self_attn.attn_op is FLEX_ATTN
        assert isinstance(moe_layer.mlp.experts.fused_w1w3, GroupedLinear)
        assert moe_layer.mlp.experts.fused_w1w3.group_gemm_op is TORCH_GROUP_GEMM
        assert moe_layer.mlp.experts.fused_w2.group_gemm_op is TORCH_GROUP_GEMM
        assert not any("op_cfg" in key for key in bf16_model.state_dict())
        hf_dict = bf16_cfg.hf_config.to_dict()
        assert "op_cfg" not in hf_dict

        # 同样验证 FP8 tilewise 路径与 Qwen3MoE30BA3Config 公开入口
        fp8_cfg = Float8Config(scaling_granularity_grouped_gemm=ScalingGranularity.TILEWISE)
        with torch.device("meta"):
            fp8_model = Qwen3MoEConfig(**common_kwargs, float8_cfg=fp8_cfg).build()
        fp8_moe_layer = fp8_model.layers["1"]
        assert fp8_moe_layer.self_attn.attn_op is FLEX_ATTN
        assert isinstance(fp8_moe_layer.mlp.experts.fused_w1w3, TileWiseFloat8GroupedLinear)
        assert fp8_moe_layer.mlp.experts.fused_w1w3.fp8_group_gemm_op is TORCH_FP8_GROUP_GEMM
        assert fp8_moe_layer.mlp.experts.fused_w2.fp8_group_gemm_op is TORCH_FP8_GROUP_GEMM

        preset_cfg = Qwen3MoE30BA3Config(
            num_hidden_layers=1,
            compile_cfg=False,
            op_cfg=OpBackendConfig(group_gemm="torch"),
        )
        preset_cfg.attention = preset_cfg.attention.model_copy(update={"attn_impl": "flex_attention"})
        with torch.device("meta"):
            preset_model = preset_cfg.build()
        assert preset_model.layers["0"].self_attn.attn_op is FLEX_ATTN
        assert preset_model.layers["0"].mlp.experts.fused_w1w3.group_gemm_op is TORCH_GROUP_GEMM

    def test_gpt_oss_op_cfg_overrides_flash_sink_and_respects_layer_type(self) -> None:
        # 验证 GptOss 传 op_cfg(attn='torch') 走 TORCH_EAGER_ATTN 不被 GPT_OSS_FLASH_SINK_ATTN 覆盖，且支持 attn_by_layer_type 与 cu_seqlens_q_cpu 签名
        assert "cu_seqlens_q_cpu" in inspect.signature(GptOssFlashSinkAttnOp.__call__).parameters

        base_kwargs: dict[str, Any] = dict(
            vocab_size=64,
            max_position_embeddings=128,
            pad_token_id=0,
            eos_token_id=1,
            num_hidden_layers=2,
            hidden_size=32,
            intermediate_size=32,
            moe_intermediate_size=32,
            rms_norm_eps=1e-5,
            hidden_act="silu",
            n_routed_experts=4,
            num_experts_per_tok=2,
            n_shared_experts=0,
            router=GreedyRouterConfig(scoring_func="softmax", router_scaling_factor=1.0, norm_topk_prob=True),
            attention=MHAConfig(
                num_attention_heads=2,
                num_key_value_heads=2,
                head_dim=16,
                with_sink=True,
                qkv_bias=True,
                o_bias=True,
                sliding_window=8,
            ),
            compile_cfg=False,
        )
        with torch.device("meta"):
            m_torch = GptOssConfig(**base_kwargs, op_cfg=OpBackendConfig(attn="torch")).build()
        assert m_torch.layers["0"].self_attn.attn_op is TORCH_EAGER_ATTN
        assert m_torch.layers["1"].self_attn.attn_op is TORCH_EAGER_ATTN

        with torch.device("meta"):
            m_mixed = GptOssConfig(
                **base_kwargs,
                op_cfg=OpBackendConfig(
                    attn_by_layer_type={"sliding_attention": "torch"},
                    group_gemm="torch",
                ),
            ).build()
        # GptOss layers_type = ["sliding_attention", "full_attention"]
        assert m_mixed.layers["0"].self_attn.attn_op is TORCH_EAGER_ATTN
        if get_device() == "cuda":
            assert m_mixed.layers["1"].self_attn.attn_op is GPT_OSS_FLASH_SINK_ATTN
        assert m_mixed.layers["0"].mlp.experts.fused_w1w3.group_gemm_op is TORCH_GROUP_GEMM


class TestRank7SparseModelsOpCfgAndLiveOracle:
    """验证 DeepSeek-V4.1（CSA2/DSpark）、GLM-5.2 与 GLM-5.3 的 op_cfg 接线与实时 oracle 切换。"""

    def test_deepseek_v41_backbone_and_dspark_op_cfg_and_live_oracle(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # 验证 DeepseekV41 主干与 DSpark 透传全套 op_cfg，CSA2 构建期校验 sink 且前向零重复解析并实时响应 XTUNER_HF_IMPL
        monkeypatch.setenv("XTUNER_USE_NATIVE_RMSNORM", "0")
        monkeypatch.delenv("XTUNER_HF_IMPL", raising=False)
        csa2_cfg = CSA2Config(
            num_attention_heads=4,
            head_dim=16,
            qk_rope_head_dim=4,
            q_lora_rank=16,
            o_lora_rank=8,
            o_groups=2,
            sliding_window=8,
            rms_norm_eps=1e-6,
            rope_theta=10000.0,
            compress_ratios=[0, 2, 0],
            compress_rope_theta=10000.0,
            kv_source_layer_ids=[1],
            index_source_layer_ids=[1],
            index_n_heads=2,
            index_head_dim=8,
            index_topk=4,
            candidate_source_layer_id=-1,
            candidate_topk_blocks=1,
            candidate_block_size=4,
            sparse_attn_backend="torch",
        )
        # 显式请求不支持 attn_sink 的后端在构建期即抛 RuntimeError；小形状显式 flash_mla_cudnn 抛 ValueError
        for bad_sink_backend in ("tilelang", "cudnn_dsa", "flash_mla"):
            with pytest.raises(RuntimeError, match="attn_sink"):
                csa2_cfg.build(hidden_size=32, layer_idx=0, op_cfg=OpBackendConfig(sparse_mla=bad_sink_backend))
        with pytest.raises(ValueError, match="num_attention_heads"):
            csa2_cfg.build(hidden_size=32, layer_idx=0, op_cfg=OpBackendConfig(sparse_mla="flash_mla_cudnn"))
        # 小形状下 sparse_mla="auto" 自动回退 TORCH_SPARSE_MLA（build 与直接构造路径一致），不绕过形状校验
        auto_built = csa2_cfg.build(hidden_size=32, layer_idx=0, op_cfg=OpBackendConfig(sparse_mla="auto"))
        auto_direct = CSA2Attention(
            hidden_size=32, layer_idx=0, config=csa2_cfg, op_cfg=OpBackendConfig(sparse_mla="auto")
        )
        assert auto_built.sparse_mla_op is TORCH_SPARSE_MLA and auto_direct.sparse_mla_op is TORCH_SPARSE_MLA

        op_cfg = OpBackendConfig(
            sparse_mla="torch",
            rms_norm="torch",
            group_gemm="torch",
            moe_permute="torch",
            mhc="torch",
        )
        v41_cfg = DeepseekV41Config(
            vocab_size=64,
            max_position_embeddings=64,
            eos_token_id=1,
            num_hidden_layers=2,
            hidden_size=32,
            moe_intermediate_size=16,
            n_routed_experts=4,
            n_shared_experts=1,
            num_experts_per_tok=2,
            attention=csa2_cfg,
            hc=SinglePassHCConfig(hc_mult=2),
            engram=None,
            dspark=DeepseekV41MTPConfig(
                num_layers=1,
                target_layer_ids=[0, 1],
                noise_token_id=63,
                n_routed_experts=2,
                num_experts_per_tok=1,
                markov_rank=8,
            ),
            compile_cfg=False,
            op_cfg=op_cfg,
        )
        with torch.device("meta"):
            model = v41_cfg.build()

        assert model.norm.rms_norm_op is TORCH_RMS_NORM
        layer0 = model.layers["0"]
        assert isinstance(layer0.self_attn, CSA2Attention)
        assert layer0.self_attn.sparse_mla_op is TORCH_SPARSE_MLA
        assert layer0.self_attn.q_norm.rms_norm_op is TORCH_RMS_NORM
        assert layer0.self_attn.kv_norm.rms_norm_op is TORCH_RMS_NORM
        assert layer0.input_layernorm.rms_norm_op is TORCH_RMS_NORM
        assert layer0.post_attention_layernorm.rms_norm_op is TORCH_RMS_NORM
        assert layer0.attn_hc.mhc_backend == "torch" and layer0.ffn_hc.mhc_backend == "torch"
        assert layer0.mlp.experts.fused_w1w3.group_gemm_op is TORCH_GROUP_GEMM
        assert layer0.mlp.dispatcher.moe_permute_op is TORCH_MOE_PERMUTE

        # 验证含 compressor/indexer 的 layer1 同步透传 op_cfg 至 compressor.norm 与 indexer.k_norm
        layer1 = model.layers["1"]
        assert isinstance(layer1.self_attn, CSA2Attention)
        assert layer1.self_attn.compressor is not None
        assert layer1.self_attn.compressor.norm.rms_norm_op is TORCH_RMS_NORM
        assert layer1.self_attn.indexer is not None
        assert layer1.self_attn.indexer.k_norm.rms_norm_op is TORCH_RMS_NORM

        assert model.mtp is not None
        stage0 = model.mtp[0]
        assert stage0.main_norm is not None and stage0.main_norm.rms_norm_op is TORCH_RMS_NORM
        assert stage0.norm is not None and stage0.norm.rms_norm_op is TORCH_RMS_NORM
        assert stage0.self_attn.q_norm.rms_norm_op is TORCH_RMS_NORM
        assert stage0.attn_hc.mhc_backend == "torch"
        assert stage0.mlp.experts.fused_w1w3.group_gemm_op is TORCH_GROUP_GEMM

        # 验证 CSA2Attention 前向零重复调用 resolve_sparse_mla_op，且构造后实时响应 XTUNER_HF_IMPL 切换
        attn = csa2_cfg.build(hidden_size=32, layer_idx=0, op_cfg=op_cfg)
        counting_op = _CountingSparseMLAOp()
        attn.sparse_mla_op = counting_op
        monkeypatch.setattr(
            csa2_sparse_mod,
            "resolve_sparse_mla_op",
            lambda *a, **kw: (_ for _ in ()).throw(AssertionError("CSA2 forward must not resolve_sparse_mla_op")),
        )
        seq_ctx = SequenceContext.from_input_ids((torch.ones(1, 4, dtype=torch.long),), device="cpu")
        x = torch.randn(1, 4, 32)
        pos = (torch.ones(1, 4, 4), torch.ones(1, 4, 4))

        monkeypatch.setenv("XTUNER_HF_IMPL", "false")
        attn(x, pos, seq_ctx)
        assert counting_op.prod_calls == 1 and counting_op.oracle_calls == 0

        monkeypatch.setenv("XTUNER_HF_IMPL", "true")
        attn(x, pos, seq_ctx)
        assert counting_op.prod_calls == 1 and counting_op.oracle_calls == 1

        # 验证带 compressor 与 indexer 的 layer1 在 XTUNER_USE_NATIVE_RMSNORM=0 下 CPU 前向正常执行（零 Triton 回退失败）
        monkeypatch.setenv("XTUNER_HF_IMPL", "false")
        layer1_attn = csa2_cfg.build(hidden_size=32, layer_idx=1, op_cfg=op_cfg)
        assert layer1_attn.compressor is not None and layer1_attn.compressor.norm.rms_norm_op is TORCH_RMS_NORM
        assert layer1_attn.indexer is not None and layer1_attn.indexer.k_norm.rms_norm_op is TORCH_RMS_NORM
        layer1_out = layer1_attn(x, pos, seq_ctx)
        assert torch.isfinite(layer1_out["projected_output"]).all()

    def test_glm52_dsa_mla_op_cfg_and_live_oracle(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # 验证 DSAMLAConfig 经 op_cfg 覆盖 sparse_mla_backend、透传 rms_norm 且构造后实时切换 XTUNER_HF_IMPL
        monkeypatch.setenv("XTUNER_USE_NATIVE_RMSNORM", "0")
        monkeypatch.delenv("XTUNER_HF_IMPL", raising=False)
        cfg = DSAMLAConfig(
            num_attention_heads=2,
            head_dim=4,
            kv_lora_rank=8,
            q_lora_rank=8,
            qk_nope_head_dim=4,
            qk_rope_head_dim=4,
            v_head_dim=4,
            index_topk=2,
            index_head_dim=8,
            index_n_heads=2,
            indexer_types=["full"],
            sparse_mla_backend="tilelang",
            indexer_backend="torch",
        )
        attn = cfg.build(
            hidden_size=16,
            layer_idx=0,
            op_cfg=OpBackendConfig(sparse_mla="torch", rms_norm="torch"),
        )
        assert attn.sparse_mla_op is TORCH_SPARSE_MLA and attn.sparse_mla_func is TORCH_SPARSE_MLA
        assert attn.q_a_layernorm.rms_norm_op is TORCH_RMS_NORM
        assert attn.kv_a_layernorm.rms_norm_op is TORCH_RMS_NORM

        counting_op = _CountingSparseMLAOp()
        attn.sparse_mla_op = counting_op
        seq_ctx = SequenceContext.from_input_ids((torch.ones(1, 4, dtype=torch.long),), device="cpu")
        x = torch.randn(1, 4, 16)
        pos = (torch.ones(1, 4, 4), torch.ones(1, 4, 4))

        monkeypatch.setenv("XTUNER_HF_IMPL", "false")
        attn(x, pos, seq_ctx)
        assert counting_op.prod_calls == 1 and counting_op.oracle_calls == 0

        monkeypatch.setenv("XTUNER_HF_IMPL", "true")
        attn(x, pos, seq_ctx)
        assert counting_op.prod_calls == 1 and counting_op.oracle_calls == 1

    def test_glm53_nope_dsa_mla_and_mhc_op_cfg_and_live_oracle(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # 验证 Glm53TextMoE 透传全链路 op_cfg（含 mHC 与 KDA/NoPEDSAMLA），实时响应 XTUNER_HF_IMPL 且 tile_kernels 构建期 fail-fast
        monkeypatch.setenv("XTUNER_USE_NATIVE_RMSNORM", "0")
        monkeypatch.delenv("XTUNER_HF_IMPL", raising=False)
        common_glm53: dict[str, Any] = dict(
            vocab_size=64,
            max_position_embeddings=64,
            pad_token_id=0,
            eos_token_id=1,
            hf_eos_token_id=[1],
            num_hidden_layers=2,
            first_k_dense_replace=1,
            hidden_size=32,
            intermediate_size=32,
            moe_intermediate_size=16,
            n_routed_experts=4,
            n_shared_experts=1,
            num_experts_per_tok=2,
            swiglu_limit=10.0,
            attention=NoPEDSAMLAConfig(
                num_attention_heads=2,
                head_dim=8,
                kv_lora_rank=8,
                q_lora_rank=8,
                qk_rope_head_dim=0,
                qk_nope_head_dim=8,
                v_head_dim=8,
                index_topk=4,
                index_head_dim=8,
                index_n_heads=2,
                index_kpool=2,
                sparse_mla_backend="torch",
                indexer_backend="torch",
            ),
            linear_attention=KDAConfig(num_heads=2, head_dim=4, conv_kernel_size=4),
            router=NoAuxRouterConfig(
                n_group=1,
                topk_group=1,
                scoring_func="sigmoid",
                norm_topk_prob=True,
                router_scaling_factor=1.0,
            ),
            balancing_loss_cfg=None,
            z_loss_cfg=None,
            mhc=MHCConfig(hc_mult=2),
            glm53_layer_types=["linear_attention", "deepseek_sparse_attention"],
            compile_cfg=False,
        )
        op_cfg = OpBackendConfig(
            sparse_mla="torch",
            rms_norm="torch",
            group_gemm="torch",
            moe_permute="torch",
            causal_conv1d="torch",
            mhc="torch",
        )
        with torch.device("meta"):
            model = Glm53TextMoEConfig(**common_glm53, op_cfg=op_cfg).build()

        assert model.norm.rms_norm_op is TORCH_RMS_NORM
        kda_layer = model.layers["0"]
        dsa_layer = model.layers["1"]
        assert kda_layer.self_attn.causal_conv1d_op is TORCH_CAUSAL_CONV1D
        assert isinstance(kda_layer.attn_residual, HyperConnection) and kda_layer.attn_residual.mhc_backend == "torch"
        assert isinstance(kda_layer.ffn_residual, HyperConnection) and kda_layer.ffn_residual.mhc_backend == "torch"
        assert dsa_layer.self_attn.sparse_mla_op is TORCH_SPARSE_MLA
        assert dsa_layer.self_attn.q_a_layernorm.rms_norm_op is TORCH_RMS_NORM
        assert dsa_layer.self_attn.kv_a_layernorm.rms_norm_op is TORCH_RMS_NORM
        assert dsa_layer.mlp.experts.fused_w1w3.group_gemm_op is TORCH_GROUP_GEMM
        assert dsa_layer.mlp.dispatcher.moe_permute_op is TORCH_MOE_PERMUTE

        # mhc='tile_kernels' 在模型构建期即 fail-fast
        with pytest.raises(RuntimeError):
            with torch.device("meta"):
                Glm53TextMoEConfig(**common_glm53, op_cfg=OpBackendConfig(mhc="tile_kernels")).build()

        # NoPEDSAMLA 在小形状下 sparse_mla="auto" 自动回退 TORCH_SPARSE_MLA（alignment=1），显式非法后端或非法形状构建期 fail-fast
        auto_nope = common_glm53["attention"].build(
            hidden_size=32, layer_idx=1, op_cfg=OpBackendConfig(sparse_mla="auto", rms_norm="torch")
        )
        assert auto_nope.sparse_mla_op is TORCH_SPARSE_MLA
        assert auto_nope.sparse_mla_backend == "torch" and auto_nope.alignment == 1
        for unsupported in ("tilelang", "cudnn_dsa", "flash_mla"):
            with pytest.raises(NotImplementedError):
                common_glm53["attention"].build(
                    hidden_size=32, layer_idx=1, op_cfg=OpBackendConfig(sparse_mla=unsupported)
                )
        with pytest.raises(ValueError, match="num_attention_heads"):
            common_glm53["attention"].build(
                hidden_size=32, layer_idx=1, op_cfg=OpBackendConfig(sparse_mla="flash_mla_cudnn")
            )

        # 验证 NoPEDSAMultiLatentAttention 构造期不烘焙 XTUNER_HF_IMPL，前向实时切换（含 oracle 路径）
        monkeypatch.setenv("XTUNER_HF_IMPL", "true")
        nope_attn = common_glm53["attention"].build(hidden_size=32, layer_idx=1, op_cfg=op_cfg)
        counting_op = _CountingSparseMLAOp()
        nope_attn.sparse_mla_op = counting_op
        seq_ctx = SequenceContext.from_input_ids((torch.ones(1, 4, dtype=torch.long),), device="cpu")
        x = torch.randn(1, 4, 32)

        # 构造时 XTUNER_HF_IMPL=true，但切回 false 后应真实执行生产 sparse_mla_op
        monkeypatch.setenv("XTUNER_HF_IMPL", "false")
        nope_attn(x, None, seq_ctx)
        assert counting_op.prod_calls == 1 and counting_op.oracle_calls == 0

        # 切回 true 后走 _hf_oracle_forward（不调用生产 sparse_mla_op）
        monkeypatch.setenv("XTUNER_HF_IMPL", "true")
        out_oracle = nope_attn(x, None, seq_ctx)
        assert counting_op.prod_calls == 1 and torch.isfinite(out_oracle.projected_output).all()


class TestPureFunctionalDropoutAndInternS1Vision:
    """验证纯算子包 ops/others.py 零 nn.Module 子类导出与 intern_s1/vision.py 本地 _Dropout。"""

    def test_ops_others_exports_zero_nn_module_subclasses_and_intern_s1_dropout_works(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # 验证 xtuner.v1.ops.others 无 nn.Module 子类导出，且 intern_s1/vision.py 的 _Dropout 委托纯函数式 dropout
        assert not hasattr(others_mod, "Dropout")
        for attr_name in dir(others_mod):
            val = getattr(others_mod, attr_name)
            assert not (isinstance(val, type) and issubclass(val, nn.Module)), (
                f"ops/others.py must not export nn.Module subclass {attr_name!r}"
            )

        calls: list[tuple[float, bool]] = []
        orig_dropout = others_mod.dropout

        def _spy_dropout(
            x_in: torch.Tensor,
            p: float = 0.5,
            training: bool = True,
            inplace: bool = False,
        ) -> torch.Tensor:
            calls.append((p, training))
            return orig_dropout(x_in, p=p, training=training, inplace=inplace)

        import xtuner.v1.model.intern_s1.vision as intern_vision_mod

        monkeypatch.setattr(intern_vision_mod, "functional_dropout", _spy_dropout)

        drop = _Dropout(p=0.25)
        x = torch.ones(2, 4)
        drop.eval()
        assert torch.equal(drop(x), x)
        assert calls == [(0.25, False)]

        drop.train()
        out_train = drop(x)
        assert out_train.shape == x.shape and calls == [(0.25, False), (0.25, True)]

        v_cfg = InternS1VisionConfig(
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            image_size=(28, 28),
            patch_size=(14, 14),
            projection_dropout=0.1,
            hidden_dropout_prob=0.1,
            attn_impl="eager_attention",
        )
        attn = InternS1VisionAttention(v_cfg)
        assert isinstance(attn.projection_dropout, _Dropout)
