from __future__ import annotations

import torch

from xtuner.v1.ops.base import OpBackend

from ..attn.protocol import _doc_ids_from_cu_seqlens
from .protocol import RoPEOp


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Rotates half the hidden dims of the input."""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    batch, num_key_value_heads, slen, head_dim = hidden_states.shape
    if n_rep == 1:
        return hidden_states
    hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_key_value_heads, n_rep, slen, head_dim)
    return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)


def _rotate_interleaved(x: torch.Tensor) -> torch.Tensor:
    x_even = x[..., 0::2]
    x_odd = x[..., 1::2]
    return torch.stack((-x_odd, x_even), dim=-1).flatten(-2)


class SplitHalfRoPEOp(RoPEOp):
    name = "split_half"

    def oracle_op(self) -> SplitHalfRoPEOp:
        return self

    def __call__(
        self,
        q: torch.Tensor,
        k: torch.Tensor | None,
        cos: torch.Tensor,
        sin: torch.Tensor,
        position_ids: torch.Tensor | None = None,
        unsqueeze_dim: int = 1,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        _ = position_ids
        c, s = cos.unsqueeze(unsqueeze_dim), sin.unsqueeze(unsqueeze_dim)
        q_out = (q * c) + (rotate_half(q) * s)
        k_out = (k * c) + (rotate_half(k) * s) if k is not None else None
        return q_out, k_out


class PartialSplitHalfRoPEOp(SplitHalfRoPEOp):
    name = "partial_split_half"

    def oracle_op(self) -> PartialSplitHalfRoPEOp:
        return self

    def __call__(
        self,
        q: torch.Tensor,
        k: torch.Tensor | None,
        cos: torch.Tensor,
        sin: torch.Tensor,
        position_ids: torch.Tensor | None = None,
        unsqueeze_dim: int = 1,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        rot_dim = cos.shape[-1]
        q_rot, q_pass = q[..., :rot_dim], q[..., rot_dim:]
        k_rot = k[..., :rot_dim] if k is not None else None
        q_e, k_e = super().__call__(q_rot, k_rot, cos, sin, position_ids=position_ids, unsqueeze_dim=unsqueeze_dim)
        q_out = torch.cat((q_e, q_pass), dim=-1)
        k_out = torch.cat((k_e, k[..., rot_dim:]), dim=-1) if (k is not None and k_e is not None) else None
        return q_out, k_out


class FoPESepHeadRoPEOp(RoPEOp):
    name = "fope_sep_head"

    def oracle_op(self) -> FoPESepHeadRoPEOp:
        return self

    def __call__(
        self,
        q: torch.Tensor,
        k: torch.Tensor | None,
        cos: torch.Tensor,
        sin: torch.Tensor,
        position_ids: torch.Tensor | None = None,
        unsqueeze_dim: int = 1,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        _ = position_ids
        num_groups = int(q.shape[unsqueeze_dim] // cos.shape[unsqueeze_dim])
        cos_rep = repeat_kv(cos, num_groups)
        sin_rep = repeat_kv(sin, num_groups)
        q_embed = (q * cos_rep) + (rotate_half(q) * sin_rep)
        k_embed = (k * cos) + (rotate_half(k) * sin) if k is not None else None
        return q_embed, k_embed


class InterleavedComplexRoPEOp(RoPEOp):
    """Adjacent-pair complex RoPE supporting partial rotation and `k=None`."""

    name = "interleaved"

    def oracle_op(self) -> InterleavedComplexRoPEOp:
        return self

    def __call__(
        self,
        q: torch.Tensor,
        k: torch.Tensor | None,
        cos: torch.Tensor,
        sin: torch.Tensor,
        position_ids: torch.Tensor | None = None,
        unsqueeze_dim: int = 1,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        _ = position_ids
        rot_dim = cos.shape[-1]
        c, s = cos.unsqueeze(unsqueeze_dim), sin.unsqueeze(unsqueeze_dim)
        q_r = q[..., :rot_dim]
        q_e = q_r * c + _rotate_interleaved(q_r) * s
        q_out = torch.cat((q_e, q[..., rot_dim:]), dim=-1) if rot_dim < q.shape[-1] else q_e
        if k is None:
            return q_out, None
        k_r = k[..., :rot_dim]
        k_e = k_r * c + _rotate_interleaved(k_r) * s
        k_out = torch.cat((k_e, k[..., rot_dim:]), dim=-1) if rot_dim < k.shape[-1] else k_e
        return q_out, k_out


class InverseRoPEOp(InterleavedComplexRoPEOp):
    """Inverse adjacent-pair RoPE (`(cos, -sin)`), exact inverse of
    `InterleavedComplexRoPEOp`."""

    name = "inverse"

    def oracle_op(self) -> InverseRoPEOp:
        return self

    def __call__(
        self,
        q: torch.Tensor,
        k: torch.Tensor | None,
        cos: torch.Tensor,
        sin: torch.Tensor,
        position_ids: torch.Tensor | None = None,
        unsqueeze_dim: int = 1,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        return super().__call__(q, k, cos, -sin, position_ids=position_ids, unsqueeze_dim=unsqueeze_dim)


class SSMaxQueryScaleOp(OpBackend):
    """Scalable-Softmax query scaling `q * (scale * log(doc_local_pos +
    2))`."""

    name = "ssmax_query_scale"

    def __init__(self, scale: float = 1.0) -> None:
        self.scale = scale

    def oracle_op(self) -> SSMaxQueryScaleOp:
        return self

    def __call__(self, q: torch.Tensor, cu_seqlens_q: torch.Tensor) -> torch.Tensor:
        seq_len = q.size(2)
        cu = cu_seqlens_q.to(q.device)
        doc_ids = _doc_ids_from_cu_seqlens(cu, seq_len)
        doc_local_pos = torch.arange(seq_len, device=q.device) - cu[doc_ids]
        factor = (self.scale * torch.log((doc_local_pos + 2).to(torch.float32))).view(1, 1, seq_len, 1).to(q.dtype)
        return q * factor


SPLIT_HALF_ROPE = SplitHalfRoPEOp()
PARTIAL_SPLIT_HALF_ROPE = PartialSplitHalfRoPEOp()
FOPE_SEP_HEAD_ROPE = FoPESepHeadRoPEOp()
INTERLEAVED_ROPE = InterleavedComplexRoPEOp()
INVERSE_ROPE = InverseRoPEOp()
SSMAX_QUERY_SCALE = SSMaxQueryScaleOp()
