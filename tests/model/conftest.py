"""Scoped pytest fixtures for ``tests/model`` suites.

Only applies to ``@pytest.mark.mounted_conformance`` tests: CPU MoE router forward/backward may call
``torch.histc`` on int64 CPU tensors (or float ``repeat_interleave`` indices) which PyTorch CPU lacks.
Normal Tier 1 / core tests are completely untouched.
"""

from __future__ import annotations

from collections.abc import Iterator
from unittest.mock import patch

import pytest
import torch


_orig_histc = torch.histc
_orig_repeat_interleave = torch.Tensor.repeat_interleave


def _cpu_safe_histc(input: torch.Tensor, bins: int, min: float, max: float) -> torch.Tensor:
    if input.device.type == "cpu" and input.dtype == torch.int64:
        return _orig_histc(input.float(), bins=bins, min=min, max=max)
    return _orig_histc(input, bins=bins, min=min, max=max)


def _cpu_safe_repeat_interleave(
    self: torch.Tensor,
    repeats: torch.Tensor | int | None = None,
    dim: int | None = None,
    output_size: int | None = None,
) -> torch.Tensor:
    from typing import Any, cast

    if isinstance(repeats, torch.Tensor) and self.device.type == "cpu" and repeats.dtype.is_floating_point:
        repeats = repeats.long()
    return cast(Any, _orig_repeat_interleave)(self, repeats=repeats, dim=dim, output_size=output_size)


@pytest.fixture(autouse=True)
def _mounted_cpu_kernel_compat(request: pytest.FixtureRequest) -> Iterator[None]:
    # 只对 mounted_conformance 测试补齐 PyTorch CPU 未实现的 histc(int64) 算子语义，其余测试零影响。
    if "mounted_conformance" in request.node.keywords:
        prev_threads = torch.get_num_threads()
        torch.set_num_threads(min(8, prev_threads))
        try:
            with (
                patch("torch.histc", _cpu_safe_histc),
                patch("torch.Tensor.repeat_interleave", _cpu_safe_repeat_interleave),
            ):
                yield
        finally:
            torch.set_num_threads(prev_threads)
    else:
        yield
