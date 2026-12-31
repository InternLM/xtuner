"""L1/L2 算子 ABC 契约、ops_core 纯 PyTorch 原语与 warmup 契约 Good Tests。

- TestOpBackendABCContracts
  - test_op_backend_defaults_and_require_available  OpBackend 默认类属性/is_available/require_available/warmup 行为与抽象限制
  - test_weight_dequantizer_is_abc_and_FP8_subclasses  验证 WeightDequantizer(ABC) 无法直接实例化且 FP8Block128Dequantizer 显式继承
  - test_ops_core_exports_new_ports  验证 ops_core 顶层导出 OpBackend/WeightDequantizer 与 moe_permute 辅助函数
- TestOpContractsAndConcreteBackends
  - test_eleven_l1_op_contracts_are_abcs 验证 11 个 L1 *Op 契约均继承 OpBackend 且为不可实例化 ABC
  - test_concrete_backends_subclass_contracts 验证全部 L1 具体后端类显式继承对应 *Op ABC 且实例满足 isinstance
  - test_bare_callable_protocols_stay_protocols 验证 9 个 L1 裸函数回调契约仍保留为 Protocol
  - test_moe_permute_handle_alias_and_removed_legacy_module MoEPermuteHandle 别名与旧 ops.quant.protocol 物理删除
- TestOpsCorePurePyTorchPorts
  - test_moe_permute_helpers_match_stable_expert_order  ops_core.moe_permute 的 permuted_rows_of/routing_weights_by_row 顺序与逆映射正确
  - test_group_gemm_warmup_contract  验证 GroupGemmOp 默认 warmup 无操作且 Triton 后端 warmup 实际预热内核缓存
"""

from __future__ import annotations

import importlib
import inspect

import pytest
import torch

from xtuner.v1.ops import (
    OpBackend,
    WeightDequantizer,
    permuted_rows_of,
    routing_weights_by_row,
)
from xtuner.v1.ops.base import WeightDequantizer as CoreWeightDequantizer


class TestOpBackendABCContracts:
    """验证 OpBackend 与 WeightDequantizer 的显式 ABC 默认契约。"""

    def test_op_backend_defaults_and_require_available(self) -> None:
        # 验证 OpBackend 默认属性、is_available/require_available/warmup 行为及 oracle_op 抽象限制
        class _AvailableOp(OpBackend):
            name = "available"

            def oracle_op(self) -> _AvailableOp:
                return self

        class _UnavailableOp(OpBackend):
            name = "unavailable"

            def is_available(self, device: str = "cuda") -> bool:
                return False

            def oracle_op(self) -> _UnavailableOp:
                return self

        with pytest.raises(TypeError):
            OpBackend()  # type: ignore[abstract]
        assert inspect.isabstract(OpBackend)
        assert OpBackend.supports_fullgraph_compile is True
        assert OpBackend.is_non_differentiable_selection is False
        op = _AvailableOp()
        assert op.is_available("cpu") is True
        assert op.require_available("cpu") is None  # type: ignore[func-returns-value]
        assert op.warmup() is None  # type: ignore[func-returns-value]
        assert op.oracle_op() is op
        missing = _UnavailableOp()
        assert missing.is_available("cpu") is False
        with pytest.raises(RuntimeError, match="unavailable"):
            missing.require_available("cpu")

    def test_weight_dequantizer_is_abc_and_FP8_subclasses(self) -> None:
        # 验证 WeightDequantizer 不可实例化，FP8Block128Dequantizer 同时是 WeightDequantizer 与 OpBackend 子类
        from xtuner.v1.ops.quant import FP8Block128Dequantizer, resolve_dequantizer

        assert inspect.isabstract(WeightDequantizer)
        assert WeightDequantizer is CoreWeightDequantizer
        with pytest.raises(TypeError):
            WeightDequantizer()  # type: ignore[abstract]
        assert issubclass(FP8Block128Dequantizer, WeightDequantizer)
        assert issubclass(FP8Block128Dequantizer, OpBackend)
        deq = resolve_dequantizer("fp8_block128")
        assert isinstance(deq, WeightDequantizer)
        assert isinstance(deq, OpBackend)
        assert deq.oracle_op() is deq
        assert deq.warmup() is None  # type: ignore[func-returns-value]

    def test_ops_core_exports_new_ports(self) -> None:
        # 验证 ops_core 顶层导出 OpBackend、WeightDequantizer 以及纯 PyTorch MoE 置换辅助函数
        import xtuner.v1.ops as ops_core

        for name in ("OpBackend", "WeightDequantizer", "permuted_rows_of", "routing_weights_by_row"):
            assert name in ops_core.__all__
        assert ops_core.OpBackend is OpBackend
        assert ops_core.WeightDequantizer is WeightDequantizer
        assert ops_core.permuted_rows_of is permuted_rows_of
        assert ops_core.routing_weights_by_row is routing_weights_by_row


class TestOpContractsAndConcreteBackends:
    """验证 11 个 L1 *Op ABC 契约、全部 L1 具体后端继承关系与保留的裸 Protocol。"""

    def test_eleven_l1_op_contracts_are_abcs(self) -> None:
        # 验证 11 个 L1 *Op 契约全部继承 OpBackend、非 Protocol 且无法直接实例化
        from xtuner.v1.ops.act_fn.protocol import ActFnOp
        from xtuner.v1.ops.attn.protocol import AttnOp
        from xtuner.v1.ops.causal_conv1d.protocol import CausalConv1dOp
        from xtuner.v1.ops.gated_deltanet import ChunkGatedDeltaRuleOp
        from xtuner.v1.ops.kda import ChunkKDAOp
        from xtuner.v1.ops.moe.protocol import GroupGemmOp, MoEPermuteOp
        from xtuner.v1.ops.rms_norm.protocol import RMSNormOp
        from xtuner.v1.ops.rotary_emb.protocol import RoPEOp
        from xtuner.v1.ops.sparse_mla.protocol import DSAIndexerOp, SparseMLAOp

        contracts = (
            ActFnOp,
            AttnOp,
            CausalConv1dOp,
            MoEPermuteOp,
            GroupGemmOp,
            RMSNormOp,
            RoPEOp,
            SparseMLAOp,
            DSAIndexerOp,
            ChunkKDAOp,
            ChunkGatedDeltaRuleOp,
        )
        assert len(contracts) == 11
        for contract in contracts:
            assert issubclass(contract, OpBackend)
            assert not getattr(contract, "_is_protocol", False)
            assert inspect.isabstract(contract)
            with pytest.raises(TypeError):
                contract()  # type: ignore[abstract]

    def test_concrete_backends_subclass_contracts(self) -> None:
        # 验证全部 L1 具体 *Op 后端类显式继承对应契约 ABC，且实例/类均通过 issubclass 与 isinstance 检查
        from xtuner.v1.ops.act_fn import npu as act_npu
        from xtuner.v1.ops.act_fn import triton_clamped_swiglu as act_triton
        from xtuner.v1.ops.act_fn.protocol import ActFnOp
        from xtuner.v1.ops.attn import fa2, fa3, fa4, flex, torch_eager
        from xtuner.v1.ops.attn import npu as attn_npu
        from xtuner.v1.ops.attn.protocol import AttnOp
        from xtuner.v1.ops.causal_conv1d import dao_cuda, fla_triton
        from xtuner.v1.ops.causal_conv1d.protocol import CausalConv1dOp
        from xtuner.v1.ops.gated_deltanet import (
            FLA_CHUNK_GATED_DELTA_RULE,
            TORCH_CHUNK_GATED_DELTA_RULE,
            ChunkGatedDeltaRuleOp,
            FLAChunkGatedDeltaRuleOp,
            TorchChunkGatedDeltaRuleOp,
        )
        from xtuner.v1.ops.kda import (
            FLA_CHUNK_KDA,
            TORCH_CHUNK_KDA,
            ChunkKDAOp,
            FLAChunkKDAOp,
            TorchChunkKDAOp,
        )
        from xtuner.v1.ops.moe.protocol import GroupGemmOp, MoEPermuteOp
        from xtuner.v1.ops.rms_norm import npu as rms_npu
        from xtuner.v1.ops.rms_norm import triton
        from xtuner.v1.ops.rms_norm.protocol import RMSNormOp
        from xtuner.v1.ops.rotary_emb import npu as rope_npu
        from xtuner.v1.ops.rotary_emb.protocol import RoPEOp
        from xtuner.v1.ops.sparse_mla import (
            CUTE_DSL_INDEXER,
            DEEP_GEMM_FP8_INDEXER,
            FLASH_MLA_CUDNN_SPARSE_MLA,
            FLASH_MLA_SPARSE_MLA,
            TILELANG_DEEP_SELECT_INDEXER,
            TILELANG_SPARSE_MLA,
            TORCH_DSA_INDEXER,
            TORCH_SPARSE_MLA,
            CuDNNDSASparseMLAOp,
            CuteDSLDSAIndexerOp,
            DeepGemmFP8DSAIndexerOp,
            FlashMLACuDNNSparseMLAOp,
            FlashMLASparseMLAOp,
            TileLangDeepSelectDSAOp,
            TileLangDSAIndexerOp,
            TileLangSparseMLAOp,
            TorchDSAIndexerOp,
            TorchSparseMLAOp,
        )
        from xtuner.v1.ops.sparse_mla.protocol import DSAIndexerOp, SparseMLAOp

        act_torch = importlib.import_module("xtuner.v1.ops.act_fn.torch")
        conv_torch = importlib.import_module("xtuner.v1.ops.causal_conv1d.torch")
        rms_torch = importlib.import_module("xtuner.v1.ops.rms_norm.torch")
        rope_torch = importlib.import_module("xtuner.v1.ops.rotary_emb.torch")
        group_gemm = importlib.import_module("xtuner.v1.ops.moe.group_gemm")
        permute = importlib.import_module("xtuner.v1.ops.moe.permute")
        rms_pkg = importlib.import_module("xtuner.v1.ops.rms_norm")

        pairs: tuple[tuple[type[OpBackend], tuple[type[object], ...], tuple[object, ...]], ...] = (
            (
                ActFnOp,
                (
                    act_torch.SwiGLUOp,
                    act_torch.ClippedSwiGLUOp,
                    act_torch.ClampedSwiGLUOp,
                    act_torch.ClampedSwiGLUFP32Op,
                    act_torch.ReLU2Op,
                    act_torch.SiTUOp,
                    act_torch.SiLUOp,
                    act_torch.GELUOp,
                    act_torch.GELUTanhOp,
                    act_triton.TritonClampedSwiGLUFP32Op,
                    act_npu.NPUSwiGLUOp,
                    act_npu.NPUGELUOp,
                    act_npu.NPUGELUTanhOp,
                ),
                (
                    act_torch.SWIGLU_ACT,
                    act_torch.CLIPPED_SWIGLU_ACT,
                    act_torch.CLAMPED_SWIGLU_ACT,
                    act_torch.CLAMPED_SWIGLU_FP32_ACT,
                    act_torch.RELU2_ACT,
                    act_torch.SITU_ACT,
                    act_torch.SILU_ACT,
                    act_torch.GELU_ACT,
                    act_torch.GELU_TANH_ACT,
                    act_triton.TRITON_CLAMPED_SWIGLU_FP32_ACT,
                ),
            ),
            (
                AttnOp,
                (
                    torch_eager.TorchEagerAttnOp,
                    fa2.FlashAttnV2Op,
                    fa3.FlashAttnV3Op,
                    fa4.FlashAttnV4Op,
                    flex.FlexAttnOp,
                    attn_npu.NPUPromptFlashAttnOp,
                ),
                (
                    torch_eager.TORCH_EAGER_ATTN,
                    fa2.FlashAttnV2Op(),
                    fa3.FlashAttnV3Op(),
                    fa4.FlashAttnV4Op(),
                    flex.FlexAttnOp(),
                    attn_npu.NPUPromptFlashAttnOp(),
                ),
            ),
            (
                CausalConv1dOp,
                (conv_torch.TorchCausalConv1dOp, dao_cuda.DaoCausalConv1dOp, fla_triton.FLACausalConv1dOp),
                (
                    conv_torch.TORCH_CAUSAL_CONV1D,
                    dao_cuda.DaoCausalConv1dOp(),
                    fla_triton.FLACausalConv1dOp(),
                ),
            ),
            (
                MoEPermuteOp,
                (permute.TorchMoEPermuteOp, permute.CudaGroupedGemmPermuteOp, permute.NPUMoEPermuteOp),
                (
                    permute.TORCH_MOE_PERMUTE,
                    permute.CudaGroupedGemmPermuteOp(),
                    permute.NPUMoEPermuteOp(),
                ),
            ),
            (
                GroupGemmOp,
                (
                    group_gemm.TorchGroupGemmOp,
                    group_gemm.TritonGroupGemmOp,
                    group_gemm.CutlassGroupGemmOp,
                    group_gemm.NPUGroupGemmOp,
                ),
                (
                    group_gemm.TORCH_GROUP_GEMM,
                    group_gemm.TRITON_GROUP_GEMM,
                    group_gemm.CUTLASS_GROUP_GEMM,
                    group_gemm.NPU_GROUP_GEMM,
                ),
            ),
            (
                RMSNormOp,
                (
                    rms_torch.TorchRMSNormOp,
                    rms_torch.ZeroCenteredRMSNormOp,
                    triton.TritonRMSNormOp,
                    rms_npu.NPURMSNormOp,
                ),
                (
                    rms_torch.TORCH_RMS_NORM,
                    rms_torch.ZERO_CENTERED_RMS_NORM,
                    rms_pkg.TRITON_RMS_NORM,
                    rms_pkg.NPU_RMS_NORM,
                ),
            ),
            (
                RoPEOp,
                (
                    rope_torch.SplitHalfRoPEOp,
                    rope_torch.PartialSplitHalfRoPEOp,
                    rope_torch.FoPESepHeadRoPEOp,
                    rope_torch.InterleavedComplexRoPEOp,
                    rope_torch.InverseRoPEOp,
                    rope_npu.NPURoPEOp,
                    rope_npu.NPUSepHeadRoPEOp,
                ),
                (
                    rope_torch.SPLIT_HALF_ROPE,
                    rope_torch.PARTIAL_SPLIT_HALF_ROPE,
                    rope_torch.FOPE_SEP_HEAD_ROPE,
                    rope_torch.INTERLEAVED_ROPE,
                    rope_torch.INVERSE_ROPE,
                    rope_npu.NPURoPEOp(),
                    rope_npu.NPUSepHeadRoPEOp(),
                ),
            ),
            (
                SparseMLAOp,
                (
                    TorchSparseMLAOp,
                    TileLangSparseMLAOp,
                    CuDNNDSASparseMLAOp,
                    FlashMLASparseMLAOp,
                    FlashMLACuDNNSparseMLAOp,
                ),
                (
                    TORCH_SPARSE_MLA,
                    TileLangSparseMLAOp(),
                    CuDNNDSASparseMLAOp(),
                    FlashMLASparseMLAOp(),
                    FlashMLACuDNNSparseMLAOp(),
                ),
            ),
            (
                DSAIndexerOp,
                (
                    TorchDSAIndexerOp,
                    TileLangDSAIndexerOp,
                    TileLangDeepSelectDSAOp,
                    DeepGemmFP8DSAIndexerOp,
                    CuteDSLDSAIndexerOp,
                ),
                (
                    TORCH_DSA_INDEXER,
                    TileLangDSAIndexerOp(),
                    TileLangDeepSelectDSAOp(),
                    DeepGemmFP8DSAIndexerOp(),
                    CuteDSLDSAIndexerOp(),
                ),
            ),
            (
                ChunkKDAOp,
                (TorchChunkKDAOp, FLAChunkKDAOp),
                (TORCH_CHUNK_KDA, FLA_CHUNK_KDA),
            ),
            (
                ChunkGatedDeltaRuleOp,
                (TorchChunkGatedDeltaRuleOp, FLAChunkGatedDeltaRuleOp),
                (TORCH_CHUNK_GATED_DELTA_RULE, FLA_CHUNK_GATED_DELTA_RULE),
            ),
        )
        # 补充纯检查用的完整后端实例清单，确保全部单例与类均显式继承
        assert len(pairs) == 11
        extra_cuda_sparse_instances = (
            TILELANG_SPARSE_MLA,
            FLASH_MLA_SPARSE_MLA,
            FLASH_MLA_CUDNN_SPARSE_MLA,
            TILELANG_DEEP_SELECT_INDEXER,
            DEEP_GEMM_FP8_INDEXER,
            CUTE_DSL_INDEXER,
        )
        for contract, classes, instances in pairs:
            for cls in classes:
                assert issubclass(cls, contract), (cls, contract)
            for instance in instances:
                assert isinstance(instance, contract), (instance, contract)
        for instance in extra_cuda_sparse_instances:
            assert isinstance(instance, (SparseMLAOp, DSAIndexerOp)), instance

    def test_bare_callable_protocols_stay_protocols(self) -> None:
        # 验证 9 个 L1 裸函数回调契约仍为 typing.Protocol 且未被升级为 OpBackend ABC
        from xtuner.v1.ops.flash_attn.protocol import FlashAttnVarlenProtocol
        from xtuner.v1.ops.moe.protocol import GroupGemmProtocol, MoePermuteProtocol, MoeUnpermuteProtocol
        from xtuner.v1.ops.rms_norm.protocol import RMSNormProtocol
        from xtuner.v1.ops.rotary_emb.protocol import ApplyRotaryEmbProtocol, QueryScaleOp
        from xtuner.v1.ops.sparse_mla.protocol import DSATopKIndicesProtocol, SparseMLAProtocol

        protocols = (
            RMSNormProtocol,
            FlashAttnVarlenProtocol,
            ApplyRotaryEmbProtocol,
            QueryScaleOp,
            GroupGemmProtocol,
            MoePermuteProtocol,
            MoeUnpermuteProtocol,
            SparseMLAProtocol,
            DSATopKIndicesProtocol,
        )
        assert len(protocols) == 9
        for protocol in protocols:
            assert getattr(protocol, "_is_protocol", False) is True, protocol
            assert not issubclass(protocol, OpBackend)

    def test_moe_permute_handle_alias_and_removed_legacy_module(self) -> None:
        # 验证 MoEPermuteHandle 是 torch.Tensor 类型别名，且旧 ops.quant.protocol 模块已物理删除
        from xtuner.v1.ops.moe import MoEPermuteHandle
        from xtuner.v1.ops.moe.protocol import MoEPermuteHandle as ProtocolHandle

        assert MoEPermuteHandle is torch.Tensor and ProtocolHandle is torch.Tensor
        with pytest.raises(ModuleNotFoundError):
            importlib.import_module("xtuner.v1.ops.quant.protocol")


class TestOpsCorePurePyTorchPorts:
    """验证 ops_core 下沉的纯 PyTorch MoE 置换辅助与 warmup 契约。"""

    def test_moe_permute_helpers_match_stable_expert_order(self) -> None:
        # 验证 permuted_rows_of 按专家升序且同专家按扁平槽位稳定排序，routing_weights_by_row 返回正逆映射
        ids = torch.tensor([[3, 1], [0, 1], [3, 0]], dtype=torch.int64)
        weights = torch.tensor([[0.30, 0.10], [0.20, 0.40], [0.50, 0.60]])
        rows_in_order = permuted_rows_of(ids)
        assert rows_in_order.tolist() == [2, 5, 1, 3, 0, 4]
        weights_by_row, row_of_slot = routing_weights_by_row(ids, weights)
        assert torch.equal(weights_by_row, weights.reshape(-1).index_select(0, rows_in_order))
        assert torch.equal(row_of_slot, rows_in_order.argsort())
        assert torch.equal(weights_by_row.index_select(0, row_of_slot), weights.reshape(-1))
        flat_ids = torch.tensor([2, 0, 2, 1], dtype=torch.int32)
        assert permuted_rows_of(flat_ids).tolist() == [1, 3, 0, 2]

    def test_group_gemm_warmup_contract(self) -> None:
        # 验证 Torch/Cutlass 分组 GEMM 继承默认 warmup 无操作，Triton warmup 真实预热两套内核缓存
        from xtuner.v1.ops.moe.cuda import triton_kernels
        from xtuner.v1.ops.moe.group_gemm import CUTLASS_GROUP_GEMM, TORCH_GROUP_GEMM, TRITON_GROUP_GEMM

        assert TORCH_GROUP_GEMM.warmup() is None  # type: ignore[func-returns-value]
        assert CUTLASS_GROUP_GEMM.warmup() is None  # type: ignore[func-returns-value]
        triton_kernels._KERNEL_CACHE.clear()
        assert TRITON_GROUP_GEMM.warmup() is None  # type: ignore[func-returns-value]
        assert {"k_grouped_gemm", "m_grouped_gemm"} <= set(triton_kernels._KERNEL_CACHE)
