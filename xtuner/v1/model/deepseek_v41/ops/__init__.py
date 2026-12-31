# Copyright (c) OpenMMLab. All rights reserved.
"""DeepSeek-V4.1 private L2 ops: cache quantization and CSA² indexer scoring."""

from .csa2_indexer import (
    TORCH_CSA2_INDEXER_SCORE,
    TRITON_CSA2_INDEXER_SCORE,
    CSA2IndexerScoreOp,
    TorchCSA2IndexerScoreOp,
    TritonCSA2IndexerScoreOp,
    resolve_csa2_indexer_score_op,
    resolve_triton_bf16_mqa_logits,
)
from .kv_cache_quant import (
    KV_CACHE_QUANT,
    TRITON_CACHE_QUANT,
    CacheQuantBackendName,
    CacheQuantFormat,
    CacheQuantOp,
    TritonCacheQuantOp,
    quantize_cache,
    resolve_cache_quant_op,
    resolve_triton_quantize_cache,
)


__all__ = [
    "CSA2IndexerScoreOp",
    "CacheQuantBackendName",
    "CacheQuantFormat",
    "CacheQuantOp",
    "KV_CACHE_QUANT",
    "TORCH_CSA2_INDEXER_SCORE",
    "TRITON_CACHE_QUANT",
    "TRITON_CSA2_INDEXER_SCORE",
    "TorchCSA2IndexerScoreOp",
    "TritonCSA2IndexerScoreOp",
    "TritonCacheQuantOp",
    "quantize_cache",
    "resolve_cache_quant_op",
    "resolve_csa2_indexer_score_op",
    "resolve_triton_bf16_mqa_logits",
    "resolve_triton_quantize_cache",
]
