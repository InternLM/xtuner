# Copyright (c) OpenMMLab. All rights reserved.
"""Import-safe public facade for the Triton mHC post kernel (lives in
``_hc_post.py``)."""

from __future__ import annotations

from collections.abc import Callable

import torch

from xtuner.v1.ops.base import OptionalDep


_TRITON_DEP = OptionalDep("triton", install_hint="pip install triton")

__all__ = ["hc_post_fused", "is_available", "resolve_hc_post_fused"]

_hc_post_fused_impl: Callable[..., torch.Tensor] | None = None


def is_available() -> bool:
    """Whether the fused Triton ``hc_post`` can run on this build."""
    return _TRITON_DEP.is_available()


def resolve_hc_post_fused() -> Callable[..., torch.Tensor]:
    """Resolve and cache the fused ``hc_post`` implementation outside compiled
    forward."""
    global _hc_post_fused_impl
    if _hc_post_fused_impl is not None:
        return _hc_post_fused_impl
    if torch.compiler.is_compiling():
        raise RuntimeError(
            "hc_post_fused was accessed cold inside torch.compile(fullgraph=True). "
            "Call resolve_hc_post_fused() outside compiled forward to pre-warm it."
        )
    from . import _hc_post

    _hc_post_fused_impl = _hc_post.hc_post_fused
    return _hc_post_fused_impl


def hc_post_fused(
    x: torch.Tensor,
    residual: torch.Tensor,
    post: torch.Tensor,
    comb: torch.Tensor,
) -> torch.Tensor:
    """Lazily delegate to the Triton ``hc_post`` kernel after compile-safe pre-
    warm."""
    impl = _hc_post_fused_impl
    if impl is None:
        impl = resolve_hc_post_fused()
    return impl(x, residual, post, comb)
