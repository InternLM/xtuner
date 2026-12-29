from __future__ import annotations

from typing import assert_never

import torch

from xtuner.v1.ops_core.base import RoPEStyleName, resolve_device_type, use_hf_oracle

from ...utils import get_logger
from .npu import NPURoPEOp, NPUSepHeadRoPEOp
from .protocol import ApplyRotaryEmbProtocol, QueryScaleOp, RoPEOp
from .torch import (
    FOPE_SEP_HEAD_ROPE,
    INTERLEAVED_ROPE,
    INVERSE_ROPE,
    PARTIAL_SPLIT_HALF_ROPE,
    SPLIT_HALF_ROPE,
    SSMAX_QUERY_SCALE,
    FoPESepHeadRoPEOp,
    InterleavedComplexRoPEOp,
    InverseRoPEOp,
    PartialSplitHalfRoPEOp,
    SplitHalfRoPEOp,
    SSMaxQueryScaleOp,
    repeat_kv,
    rotate_half,
)


logger = get_logger()

_NPU_ROPE = NPURoPEOp()
_NPU_SEP_HEAD_ROPE = NPUSepHeadRoPEOp()


def apply_rotary_pos_emb_cuda(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    position_ids: torch.Tensor | None = None,
    unsqueeze_dim: int = 1,
) -> tuple[torch.Tensor, torch.Tensor]:
    q_out, k_out = SPLIT_HALF_ROPE(q, k, cos, sin, position_ids=position_ids, unsqueeze_dim=unsqueeze_dim)
    assert k_out is not None
    return q_out, k_out


def apply_rotary_pos_emb_cuda_for_partial_rotary(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    position_ids: torch.Tensor | None = None,
    unsqueeze_dim: int = 1,
) -> tuple[torch.Tensor, torch.Tensor]:
    q_out, k_out = PARTIAL_SPLIT_HALF_ROPE(q, k, cos, sin, position_ids=position_ids, unsqueeze_dim=unsqueeze_dim)
    assert k_out is not None
    return q_out, k_out


def apply_rotary_pos_emb_sep_cuda(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    position_ids: torch.Tensor | None = None,
    unsqueeze_dim: int = 1,
) -> tuple[torch.Tensor, torch.Tensor]:
    q_out, k_out = FOPE_SEP_HEAD_ROPE(q, k, cos, sin, position_ids=position_ids, unsqueeze_dim=unsqueeze_dim)
    assert k_out is not None
    return q_out, k_out


def apply_rotary_pos_emb_npu(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    position_ids: torch.Tensor | None = None,
    unsqueeze_dim: int = 1,
) -> tuple[torch.Tensor, torch.Tensor]:
    q_out, k_out = _NPU_ROPE(q, k, cos, sin, position_ids=position_ids, unsqueeze_dim=unsqueeze_dim)
    assert k_out is not None
    return q_out, k_out


def apply_rotary_pos_emb_sep_npu(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    position_ids: torch.Tensor | None = None,
    unsqueeze_dim: int = 1,
) -> tuple[torch.Tensor, torch.Tensor]:
    q_out, k_out = _NPU_SEP_HEAD_ROPE(q, k, cos, sin, position_ids=position_ids, unsqueeze_dim=unsqueeze_dim)
    assert k_out is not None
    return q_out, k_out


def get_apply_rotary_emb(
    fope_sep_head: bool | None = False, enable_partial_rotary: bool = False
) -> ApplyRotaryEmbProtocol:
    device = resolve_device_type(None)
    if device == "npu":
        assert not enable_partial_rotary, "Partial rotary is not supported on NPU yet."
        if fope_sep_head:
            return apply_rotary_pos_emb_sep_npu
        return apply_rotary_pos_emb_npu
    if fope_sep_head:
        logger.debug("Using FoPE with fope_sep_head")
        assert not enable_partial_rotary, "Partial rotary is not supported when using FoPE with sep head."
        return apply_rotary_pos_emb_sep_cuda
    if enable_partial_rotary:
        return apply_rotary_pos_emb_cuda_for_partial_rotary
    return apply_rotary_pos_emb_cuda


def resolve_rope_op(
    style: RoPEStyleName | RoPEOp = "split_half",
    *,
    device: str | torch.device | None = "auto",
    respect_hf_oracle: bool = True,
) -> RoPEOp:
    """Static `match` resolver for RoPE styles; oracle switch honors self-owned `oracle_op()`."""
    dev = resolve_device_type(device)
    hf_oracle = respect_hf_oracle and use_hf_oracle()
    if not isinstance(style, str):
        style.require_available(dev)
        return style.oracle_op() if hf_oracle else style
    use_npu = dev == "npu" and not hf_oracle
    match style:
        case "split_half":
            if use_npu and _NPU_ROPE.is_available("npu"):
                return _NPU_ROPE
            return SPLIT_HALF_ROPE
        case "partial_split_half":
            if use_npu:
                raise AssertionError("Partial rotary is not supported on NPU yet.")
            return PARTIAL_SPLIT_HALF_ROPE
        case "interleaved":
            return INTERLEAVED_ROPE
        case "inverse":
            return INVERSE_ROPE
        case "fope_sep_head":
            if use_npu and _NPU_SEP_HEAD_ROPE.is_available("npu"):
                return _NPU_SEP_HEAD_ROPE
            return FOPE_SEP_HEAD_ROPE
        case _:
            assert_never(style)


__all__ = [
    "RoPEOp",
    "QueryScaleOp",
    "SSMaxQueryScaleOp",
    "SplitHalfRoPEOp",
    "PartialSplitHalfRoPEOp",
    "InterleavedComplexRoPEOp",
    "InverseRoPEOp",
    "FoPESepHeadRoPEOp",
    "NPURoPEOp",
    "NPUSepHeadRoPEOp",
    "resolve_rope_op",
    "rotate_half",
    "repeat_kv",
    "ApplyRotaryEmbProtocol",
    "get_apply_rotary_emb",
    "apply_rotary_pos_emb_cuda",
    "apply_rotary_pos_emb_cuda_for_partial_rotary",
    "apply_rotary_pos_emb_sep_cuda",
    "apply_rotary_pos_emb_sep_npu",
    "apply_rotary_pos_emb_npu",
]
