from __future__ import annotations

from . import moe as _moe_pkg
from . import sparse_mla as _sparse_mla_pkg
from .act_fn import ActFnOp, get_act_fn, get_gated_act_fn, resolve_act_op
from .attn import (
    AttnOp,
    AttnOpOutputs,
    QueryScaleOp,
    SSMaxQueryScaleOp,
    resolve_attn_op,
    slice_sinks_for_sp,
)
from .attn_imp import attn_impl_mapping, get_attn_impl_fn
from .base import (
    ActFnName,
    AttnBackendName,
    Conv1dBackendName,
    GroupGemmBackendName,
    MHCBackendName,
    MoEPermuteBackendName,
    OpBackend,
    OpBackendConfig,
    OptionalDep,
    RMSNormBackendName,
    RoPEStyleName,
    SparseIndexerBackendName,
    SparseMLABackendName,
    TopKSelectorBackendName,
    WeightDequantizer,
    merge_op_choice,
    resolve_backend_choice,
    resolve_device_type,
    use_hf_oracle,
)
from .causal_conv1d import CausalConv1dOp, resolve_causal_conv1d_op
from .comm import (
    all_to_all_single_autograd,
    build_sp_causal_halos,
    causal_halo_exchange,
    gather_for_sequence_parallel,
    split_for_sequence_parallel,
    ulysses_all_to_all,
)
from .comm.deepep_op import (
    buffer_capture,
    deep_ep_combine,
    deep_ep_dispatch,
    get_deepep_buffer,
    get_low_latency_buffer,
)
from .comm.foreach_allgather import foreach_all_gather
from .flash_attn import flash_attn_varlen_func
from .moe import (
    Float8GroupGemmOp,
    GroupGemmOp,
    MoEPermuteOp,
    permuted_rows_of,
    resolve_fp8_group_gemm_op,
    resolve_group_gemm_op,
    resolve_moe_permute_op,
    routing_weights_by_row,
)
from .quant import FP8Block128Dequantizer, FP8Block128DequantOp, resolve_dequantizer
from .rms_norm import RMSNormOp, resolve_rms_norm_op, rms_norm, zero_centered_rms_norm
from .rotary_emb import RoPEOp, get_apply_rotary_emb, resolve_rope_op
from .sparse_mla import (
    DSATopKIndicesProtocol,
    SparseMLAOutputs,
    SparseMLAProtocol,
    dsa_topk_indices,
    get_dsa_topk_indices,
    get_sparse_mla,
)
from .tensor_parallel import (
    AttnColwiseParallelProtocol,
    AttnRowwiseParallelProtocol,
    attn_column_parallel,
    attn_row_parallel,
    get_attn_colwise_parallel,
    get_attn_rowwise_parallel,
)


permute = _moe_pkg.permute
unpermute = _moe_pkg.unpermute
group_gemm = _moe_pkg.group_gemm
# 显式绑定子模块函数，避免 `from .sparse_mla import ...` 留下的同名子模块快照遮蔽 callable 导出
sparse_mla = _sparse_mla_pkg.sparse_mla


__all__ = [
    # Legacy 27 exports
    "all_to_all_single_autograd",
    "ulysses_all_to_all",
    "get_act_fn",
    "AttnOpOutputs",
    "attn_impl_mapping",
    "get_attn_impl_fn",
    "flash_attn_varlen_func",
    "group_gemm",
    "permute",
    "unpermute",
    "rms_norm",
    "zero_centered_rms_norm",
    "get_apply_rotary_emb",
    "DSATopKIndicesProtocol",
    "SparseMLAOutputs",
    "SparseMLAProtocol",
    "dsa_topk_indices",
    "get_dsa_topk_indices",
    "get_sparse_mla",
    "sparse_mla",
    "attn_column_parallel",
    "attn_row_parallel",
    "buffer_capture",
    "deep_ep_combine",
    "deep_ep_dispatch",
    "get_deepep_buffer",
    "get_low_latency_buffer",
    # New Stage 2 PR 2.1b exports
    "OpBackend",
    "OpBackendConfig",
    "OptionalDep",
    "use_hf_oracle",
    "resolve_device_type",
    "merge_op_choice",
    "resolve_backend_choice",
    "AttnBackendName",
    "RoPEStyleName",
    "ActFnName",
    "RMSNormBackendName",
    "Conv1dBackendName",
    "MoEPermuteBackendName",
    "GroupGemmBackendName",
    "SparseMLABackendName",
    "SparseIndexerBackendName",
    "TopKSelectorBackendName",
    "MHCBackendName",
    "AttnOp",
    "RMSNormOp",
    "RoPEOp",
    "ActFnOp",
    "MoEPermuteOp",
    "GroupGemmOp",
    "Float8GroupGemmOp",
    "CausalConv1dOp",
    "QueryScaleOp",
    "SSMaxQueryScaleOp",
    "resolve_attn_op",
    "resolve_rms_norm_op",
    "resolve_rope_op",
    "resolve_act_op",
    "resolve_moe_permute_op",
    "resolve_group_gemm_op",
    "resolve_fp8_group_gemm_op",
    "resolve_causal_conv1d_op",
    "slice_sinks_for_sp",
    "get_gated_act_fn",
    "causal_halo_exchange",
    "build_sp_causal_halos",
    "gather_for_sequence_parallel",
    "split_for_sequence_parallel",
    "foreach_all_gather",
    "permuted_rows_of",
    "routing_weights_by_row",
    "AttnColwiseParallelProtocol",
    "AttnRowwiseParallelProtocol",
    "get_attn_colwise_parallel",
    "get_attn_rowwise_parallel",
    "WeightDequantizer",
    "FP8Block128Dequantizer",
    "FP8Block128DequantOp",
    "resolve_dequantizer",
]
