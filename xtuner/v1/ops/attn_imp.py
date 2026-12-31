from __future__ import annotations

from functools import lru_cache
from typing import Any

import torch
from torch.nn.attention.flex_attention import (
    BlockMask,
)
from torch.nn.attention.flex_attention import (
    create_block_mask as create_block_causal_mask_flex,
)
from torch.nn.attention.flex_attention import (
    flex_attention as torch_flex_attention,
)

from xtuner.v1.ops.base import use_hf_oracle

from .attn.protocol import AttnOpOutputs, _doc_ids_from_cu_seqlens
from .attn.torch_eager import TORCH_EAGER_ATTN, repeat_kv
from .flash_attn import flash_attn_varlen_func


def get_flex_attention_compiled():
    torch._dynamo.config.cache_size_limit = 128
    return torch.compile(torch_flex_attention, dynamic=False)


flex_attention_compiled = None


@torch.compiler.disable(recursive=False)
def compile_friendly_flex_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    block_mask: BlockMask,
    score_mod=None,
    enable_gqa: bool = False,
    scale: float | None = None,
    return_lse: bool = False,
) -> torch.Tensor:
    global flex_attention_compiled
    if flex_attention_compiled is None:
        flex_attention_compiled = get_flex_attention_compiled()
    return flex_attention_compiled(  # type: ignore
        q, k, v, block_mask=block_mask, score_mod=score_mod, scale=scale, enable_gqa=enable_gqa, return_lse=return_lse
    )


def _get_document_ids_from_seq_lens(cu_seq_lens: torch.Tensor) -> torch.Tensor:
    total = int(cu_seq_lens[-1].item())
    return _doc_ids_from_cu_seqlens(cu_seq_lens, total).unsqueeze(0)


def _create_grouped_causal_mask(document_ids: torch.Tensor) -> torch.Tensor:
    _, seq_len = document_ids.shape
    doc_matrix = document_ids.unsqueeze(2) == document_ids.unsqueeze(1)
    causal_mask = torch.tril(torch.ones(seq_len, seq_len, device=document_ids.device)).bool()
    final_mask = doc_matrix & causal_mask
    return torch.where(final_mask, 0.0, float("-inf"))


def _create_grouped_full_mask(document_ids: torch.Tensor) -> torch.Tensor:
    doc_matrix = document_ids.unsqueeze(2) == document_ids.unsqueeze(1)
    return torch.where(doc_matrix, 0.0, float("-inf"))


def _create_windowed_grouped_causal_mask(document_ids: torch.Tensor, window_size: int) -> torch.Tensor:
    _, seq_len = document_ids.shape
    positions = torch.arange(seq_len, device=document_ids.device)
    rel_pos = positions.unsqueeze(1) - positions.unsqueeze(0)
    window_mask = (rel_pos >= 0) & (rel_pos < window_size)
    doc_mask = document_ids.unsqueeze(2) == document_ids.unsqueeze(1)
    return torch.where(doc_mask & window_mask, 0.0, float("-inf"))


@lru_cache(maxsize=64)
def _create_packing_block_causal_mask_cached(
    cu_offsets: tuple[int, ...],
    window_size: tuple[int, int] = (-1, -1),
    causal: bool = True,
    device_str: str = "cuda",
) -> BlockMask:
    if not cu_offsets:
        raise ValueError("cu_offsets must be non-empty")
    max_seq_len = cu_offsets[-1]
    cu_tensor = torch.tensor(cu_offsets, dtype=torch.int64, device=device_str)
    document_ids = _doc_ids_from_cu_seqlens(cu_tensor, max_seq_len).unsqueeze(0)

    def mask_mod(b, h, q_idx, kv_idx):
        causal_mask = q_idx >= kv_idx
        document_mask = document_ids[b, q_idx] == document_ids[b, kv_idx]
        if causal:
            document_causal_mask = causal_mask & document_mask
        else:
            document_causal_mask = document_mask
        if window_size != (-1, -1):
            window_mask = q_idx - kv_idx < window_size[0]
            document_causal_mask = document_causal_mask & window_mask
        return document_causal_mask

    return create_block_causal_mask_flex(mask_mod, None, None, max_seq_len, max_seq_len, device=device_str)


def create_packing_block_causal_mask(
    seq_lens: torch.Tensor | tuple[int, ...],
    window_size: tuple[int, int] = (-1, -1),
    causal: bool = True,
    *,
    cu_seqlens_q_cpu: torch.Tensor | None = None,
    device: str | torch.device | None = None,
) -> BlockMask:
    """Build or fetch a bounded cached BlockMask keyed by pure-Python
    `(cu_offsets, window_size, causal, device)`."""
    if isinstance(seq_lens, torch.Tensor):
        target_device = str(device if device is not None else seq_lens.device)
        host_source = cu_seqlens_q_cpu if cu_seqlens_q_cpu is not None else seq_lens
        cu_offsets = tuple(int(v) for v in host_source.detach().cpu().tolist())
    else:
        target_device = str(device if device is not None else "cuda")
        cu_offsets = tuple(int(v) for v in seq_lens)
    win = (int(window_size[0]), int(window_size[1]))
    return _create_packing_block_causal_mask_cached(cu_offsets, win, bool(causal), target_device)


def eager_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    softmax_scale: float | None = None,
    window_size: tuple[int, int] = (-1, -1),
    dropout_p: float = 0.0,
    s_aux: torch.Tensor | None = None,
    causal: bool = True,
    **kwargs: Any,
) -> AttnOpOutputs:
    """Legacy eager entry backed by `TorchEagerAttnOp` (exact HF BF16 matmul +
    FP32 softmax)."""
    return TORCH_EAGER_ATTN(
        q,
        k,
        v,
        cu_seqlens_q=cu_seqlens_q,
        cu_seqlens_k=kwargs.get("cu_seqlens_k", cu_seqlens_q),
        max_seqlen_q=kwargs.get("max_seqlen_q", q.size(2)),
        max_seqlen_k=kwargs.get("max_seqlen_k", k.size(2)),
        softmax_scale=softmax_scale,
        window_size=window_size,
        dropout_p=dropout_p,
        causal=causal,
        deterministic=kwargs.get("deterministic", False),
        s_aux=s_aux,
    )


def flex_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    softmax_scale: float | None = None,
    window_size: tuple[int, int] = (-1, -1),
    dropout_p: float = 0.0,
    s_aux: torch.Tensor | None = None,
    causal: bool = True,
    cu_seqlens_q_cpu: torch.Tensor | None = None,
    **kwargs: Any,
) -> AttnOpOutputs:
    assert dropout_p == 0.0, "Dropout is not supported in flex attention"
    score_mod_fn = None
    if s_aux is not None:
        raise NotImplementedError("s_aux is not supported in flex attention yet")

    mask = create_packing_block_causal_mask(
        cu_seqlens_q,
        window_size=window_size,
        causal=causal,
        cu_seqlens_q_cpu=cu_seqlens_q_cpu,
        device=q.device,
    )
    enable_gqa = k.size(1) != q.size(1)

    raw_output, softmax_lse = compile_friendly_flex_attention(
        q,
        k,
        v,
        block_mask=mask,
        score_mod=score_mod_fn,
        scale=softmax_scale,
        enable_gqa=enable_gqa,
        return_lse=True,
    )
    raw_output = raw_output.transpose(1, 2).contiguous()
    return {
        "raw_output": raw_output,
        "softmax_lse": softmax_lse.detach(),
        "attn_logits": None,
    }


def flash_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    window_size: tuple[int, int] = (-1, -1),
    s_aux: torch.Tensor | None = None,
    **kwargs: Any,
) -> AttnOpOutputs:
    assert q.size(0) == 1, "Only support batch size 1 for flash attention"
    q3 = q.transpose(1, 2).squeeze(0)
    k3 = k.transpose(1, 2).squeeze(0)
    v3 = v.transpose(1, 2).squeeze(0)

    if s_aux is not None:
        raise NotImplementedError(
            "s_aux is not supported by standard FlashAttention; pass a sink-capable AttnOp via "
            "attn_op_override or use TorchEagerAttnOp / eager_attention instead."
        )
    fla_outputs = flash_attn_varlen_func(q3, k3, v3, window_size=window_size, return_attn_probs=True, **kwargs)
    if isinstance(fla_outputs, tuple):
        raw_output = fla_outputs[0]
        softmax_lse = fla_outputs[1].detach() if fla_outputs[1] is not None else None
    else:
        raw_output = fla_outputs
        softmax_lse = None

    return {
        "raw_output": raw_output if raw_output.dim() == 4 else raw_output[None],
        "softmax_lse": softmax_lse,
        "attn_logits": None,
    }


attn_impl_mapping = {
    "eager_attention": eager_attention,
    "flash_attention": flash_attention,
    "flex_attention": flex_attention,
}


def get_attn_impl_fn(attn_impl: str):
    """Resolve legacy `attn_impl` callable; live `XTUNER_HF_IMPL` forces HF-
    bitwise eager path."""
    if use_hf_oracle():
        return eager_attention
    return attn_impl_mapping[attn_impl]


__all__ = [
    "AttnOpOutputs",
    "eager_attention",
    "flash_attention",
    "flex_attention",
    "attn_impl_mapping",
    "get_attn_impl_fn",
    "create_packing_block_causal_mask",
    "compile_friendly_flex_attention",
    "repeat_kv",
]
