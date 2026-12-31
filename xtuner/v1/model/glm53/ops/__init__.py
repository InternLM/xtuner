"""Import-safe L2 GLM-5.3 KPool ops and static backend resolver."""

from typing import assert_never

from .kpool import (
    TILELANG_COOPERATIVE_KPOOL,
    TILELANG_DEEP_SELECT_KPOOL,
    TILELANG_KPOOL,
    TORCH_KPOOL,
    TileLangKPoolOp,
    TorchKPoolOp,
    build_pool_index,
    build_pools,
    kpool_output_width,
    kpool_topk_indices,
    pool_causal_ranges,
    torch_kpool_topk_indices,
)
from .lmdeploy_kpool import (
    LMDEPLOY_BF16_KPOOL,
    LMDEPLOY_FP8_KPOOL,
    LMDeployBF16KPoolOp,
    LMDeployFP8KPoolOp,
    lmdeploy_bf16_kpool_topk_indices,
    lmdeploy_fp8_kpool_topk_indices,
    validate_lmdeploy_kpool_config,
)
from .protocol import KPoolIndexerBackend, KPoolOp, KPoolTopKIndicesProtocol


def resolve_kpool_op(backend: KPoolIndexerBackend, *, device: str = "cuda") -> KPoolOp:
    """Static ``match`` resolver for KPool backends, replacing hand-written
    ``ensure_*`` helpers.

    返回具体后端算子并预热可用性；``XTUNER_HF_IMPL`` 的实时 oracle 切换由调用点（KPoolIndexer.forward）查询 ``oracle_op()``。
    """
    match backend:
        case "torch":
            op: KPoolOp = TORCH_KPOOL
        case "tilelang":
            op = TILELANG_KPOOL
        case "tilelang_deepselect":
            op = TILELANG_DEEP_SELECT_KPOOL
        case "tilelang_cooperative":
            op = TILELANG_COOPERATIVE_KPOOL
        case "lmdeploy_fp8":
            op = LMDEPLOY_FP8_KPOOL
        case "lmdeploy_bf16":
            op = LMDEPLOY_BF16_KPOOL
        case _:
            assert_never(backend)
    op.require_available(device)
    return op


def get_kpool_topk_indices(backend: KPoolIndexerBackend) -> KPoolTopKIndicesProtocol:
    """Thin callable selector without eager hardware probing (callable
    ``KPoolOp``)."""
    match backend:
        case "torch":
            return TORCH_KPOOL
        case "tilelang":
            return TILELANG_KPOOL
        case "tilelang_deepselect":
            return TILELANG_DEEP_SELECT_KPOOL
        case "tilelang_cooperative":
            return TILELANG_COOPERATIVE_KPOOL
        case "lmdeploy_fp8":
            return LMDEPLOY_FP8_KPOOL
        case "lmdeploy_bf16":
            return LMDEPLOY_BF16_KPOOL
        case _:
            assert_never(backend)


__all__ = [
    "KPoolIndexerBackend",
    "KPoolOp",
    "KPoolTopKIndicesProtocol",
    "TorchKPoolOp",
    "TileLangKPoolOp",
    "LMDeployBF16KPoolOp",
    "LMDeployFP8KPoolOp",
    "TORCH_KPOOL",
    "TILELANG_KPOOL",
    "TILELANG_DEEP_SELECT_KPOOL",
    "TILELANG_COOPERATIVE_KPOOL",
    "LMDEPLOY_BF16_KPOOL",
    "LMDEPLOY_FP8_KPOOL",
    "resolve_kpool_op",
    "get_kpool_topk_indices",
    "build_pool_index",
    "build_pools",
    "kpool_output_width",
    "kpool_topk_indices",
    "pool_causal_ranges",
    "torch_kpool_topk_indices",
    "lmdeploy_bf16_kpool_topk_indices",
    "lmdeploy_fp8_kpool_topk_indices",
    "validate_lmdeploy_kpool_config",
]
