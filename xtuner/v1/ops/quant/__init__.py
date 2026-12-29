from __future__ import annotations

from typing import Literal

from xtuner.v1.ops_core.quant import WeightDequantizer

from .fp8_block128 import FP8_BLOCK128_DEQUANTIZER, FP8Block128Dequantizer


# 类别名与 `FP8Block128Dequantizer` 指向同一实现，兼容两种命名习惯
FP8Block128DequantOp = FP8Block128Dequantizer


def resolve_dequantizer(
    backend: Literal["auto", "fp8_block128"] | WeightDequantizer = "auto",
) -> WeightDequantizer:
    if not isinstance(backend, str):
        return backend
    match backend:
        case "auto" | "fp8_block128":
            return FP8_BLOCK128_DEQUANTIZER
        case _:
            raise ValueError(f"Unsupported weight dequantizer backend: {backend!r}")


__all__ = [
    "WeightDequantizer",
    "FP8Block128Dequantizer",
    "FP8Block128DequantOp",
    "resolve_dequantizer",
]
