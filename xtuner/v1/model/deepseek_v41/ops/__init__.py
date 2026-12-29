# Copyright (c) OpenMMLab. All rights reserved.
"""DeepSeek-V4.1 private L2 ops: straight-through KV cache quantization."""

from .kv_cache_quant import KV_CACHE_QUANT, CacheQuantFormat, CacheQuantOp, quantize_cache


__all__ = ["CacheQuantFormat", "CacheQuantOp", "KV_CACHE_QUANT", "quantize_cache"]
