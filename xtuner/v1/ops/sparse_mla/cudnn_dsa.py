# Copyright (c) OpenMMLab. All rights reserved.

import torch
from torch import Tensor

from xtuner.v1.utils import XTUNER_DETERMINISTIC

from .protocol import SparseMLAOutputs
from .tilelang import validate_sparse_mla_inputs


def cudnn_dsa_sparse_mla(
    q: torch.Tensor,
    kv: torch.Tensor,
    indices: torch.Tensor,
    scaling: float | None,
    value_dim: int | None = None,
) -> SparseMLAOutputs:
    _validate_cudnn_dsa_sparse_mla_inputs(q, kv, indices, value_dim)
    indices = indices.to(torch.int32).contiguous()
    # Resolve the default here so the forward and backward kernels use the same scale.
    scaling = q.shape[-1] ** -0.5 if scaling is None else scaling
    raw_output, softmax_lse = _cudnn_dsa_sparse_mla_forward(q, kv, indices, scaling)
    return SparseMLAOutputs(raw_output=raw_output, softmax_lse=softmax_lse)


def _validate_cudnn_dsa_sparse_mla_inputs(
    q: torch.Tensor,
    kv: torch.Tensor,
    indices: torch.Tensor,
    value_dim: int | None,
) -> None:
    validate_sparse_mla_inputs(q, kv, indices, value_dim)
    if kv.shape[1] != 1 or indices.shape[1] != 1:
        raise RuntimeError("cuDNN DSA SparseMLA currently supports kv_group=1 only.")
    if q.shape[1] % 64 != 0 or indices.shape[-1] % 128 != 0:
        raise RuntimeError(
            "cuDNN DSA SparseMLA runs the FlashMLA forward, which needs heads divisible by 64 and topk by 128, "
            f"got heads={q.shape[1]}, topk={indices.shape[-1]}."
        )


@torch.library.custom_op("sparse_mla::cudnn_dsa_sparse_mla_forward", mutates_args=(), device_types="cuda")
def _cudnn_dsa_sparse_mla_forward(
    q: Tensor,
    kv: Tensor,
    indices: Tensor,
    scaling: float,
) -> tuple[Tensor, Tensor]:
    from flash_mla import flash_mla_sparse_fwd

    # FlashMLA's sparse prefill kernel is 1.6x faster than the TileLang forward at the GLM-5.2 512K shape
    # (482 vs 305 TFLOP/s). It treats -1 indices as invalid and returns the natural-log LSE the cuDNN backward takes.
    raw_output, _, softmax_lse = flash_mla_sparse_fwd(q.contiguous(), kv.contiguous(), indices, scaling, d_v=512)
    return raw_output, softmax_lse


@_cudnn_dsa_sparse_mla_forward.register_fake
def _(
    q: Tensor,
    kv: Tensor,
    indices: Tensor,
    scaling: float,
) -> tuple[Tensor, Tensor]:
    return q.new_empty((*q.shape[:-1], 512)), q.new_empty(q.shape[:-1], dtype=torch.float32)


def _setup_cudnn_dsa_sparse_mla_context(ctx, inputs, output) -> None:
    q, kv, indices, scaling = inputs
    raw_output, softmax_lse = output
    ctx.scaling = scaling
    ctx.save_for_backward(q, kv, indices, raw_output, softmax_lse)


def _cudnn_dsa_sparse_mla_backward(ctx, grad_output: Tensor, grad_lse: Tensor):
    q, kv, indices, raw_output, softmax_lse = ctx.saved_tensors
    dq, dkv = _cudnn_dsa_sparse_mla_backward_op(
        q,
        kv,
        raw_output,
        grad_output.contiguous(),
        indices,
        softmax_lse,
        ctx.scaling,
    )
    return dq, dkv, None, None


_cudnn_dsa_sparse_mla_forward.register_autograd(
    _cudnn_dsa_sparse_mla_backward, setup_context=_setup_cudnn_dsa_sparse_mla_context
)


@torch.library.custom_op("sparse_mla::cudnn_dsa_sparse_mla_backward", mutates_args=(), device_types="cuda")
def _cudnn_dsa_sparse_mla_backward_op(
    q: Tensor,
    kv: Tensor,
    raw_output: Tensor,
    grad_output: Tensor,
    indices: Tensor,
    softmax_lse: Tensor,
    scaling: float,
) -> tuple[Tensor, Tensor]:
    if kv.shape[1] != 1 or indices.shape[1] != 1:
        raise RuntimeError("cuDNN DSA SparseMLA backward currently supports kv_group=1 only.")

    # topk_length limits cuDNN to a physical prefix. KPool can put -1 before
    # valid pools or between pools and the appended tail, so compact first.
    # Forward keeps its original order; backward retains every valid duplicate.
    topk_idxs, topk_length = _compact_cudnn_topk_indices(indices[:, 0, :])

    if XTUNER_DETERMINISTIC:
        # Deterministic mode: same cuDNN kernel, but each CTA writes its own FP32
        # dkv slice instead of racing atomics on a shared buffer; slices are reduced
        # in fixed order afterwards (see cudnn_dsa_det.py). Bitwise repeatable at
        # ~1.6x the stock cost. Covers every backend that routes through this op
        # (flash_mla_cudnn and cudnn_dsa).
        from .cudnn_dsa_det import flash_attn_bwd_sm90_multilaunch

        dq, dkv = flash_attn_bwd_sm90_multilaunch(
            q.contiguous(),
            kv[:, 0, :].contiguous(),
            raw_output.contiguous(),
            grad_output.contiguous(),
            softmax_lse.contiguous(),
            topk_idxs,
            topk_length,
            softmax_scale=scaling,
        )
        return dq, dkv.unsqueeze(1)

    from cudnn.deepseek_sparse_attention.sparse_attention_backward import sparse_attention_backward_wrapper

    attn_sink = torch.full((q.shape[1],), float("-inf"), dtype=torch.float32, device=q.device)

    outputs = sparse_attention_backward_wrapper(
        q,
        kv[:, 0, :].contiguous(),
        raw_output.contiguous(),
        grad_output,
        softmax_lse.contiguous(),
        attn_sink,
        topk_idxs,
        softmax_scale=scaling,
        topk_length=topk_length,
    )
    return outputs["dq"], outputs["dkv"].unsqueeze(1)


@_cudnn_dsa_sparse_mla_backward_op.register_fake
def _(
    q: Tensor,
    kv: Tensor,
    raw_output: Tensor,
    grad_output: Tensor,
    indices: Tensor,
    softmax_lse: Tensor,
    scaling: float,
) -> tuple[Tensor, Tensor]:
    return torch.empty_like(q), torch.empty_like(kv)


@torch.library.custom_op("sparse_mla::cudnn_dsa_sparse_mla_backward_with_sink", mutates_args=(), device_types="cuda")
def _cudnn_dsa_sparse_mla_backward_with_sink_op(
    q: Tensor,
    kv: Tensor,
    raw_output: Tensor,
    grad_output: Tensor,
    indices: Tensor,
    softmax_lse: Tensor,
    scaling: float,
    attn_sink: Tensor,
    compacted_topk_idxs: Tensor | None = None,
    topk_length: Tensor | None = None,
    valid_query_rows: Tensor | None = None,
    has_invalid_query: bool | None = None,
    all_invalid_query: bool = False,
) -> tuple[Tensor, Tensor, Tensor]:
    """Backward of the sparse attention whose softmax carries the attention
    sink.

    ``raw_output`` and ``softmax_lse`` are the forward's: the output already weighs the sink, and the
    LSE covers the keys only. Returns ``dq``, ``dkv`` and the gradient of the sink.
    """
    if XTUNER_DETERMINISTIC:
        raise RuntimeError("The deterministic cuDNN sparse attention backward does not support an attention sink.")
    if kv.shape[1] != 1 or indices.shape[1] != 1:
        raise RuntimeError("cuDNN DSA SparseMLA backward currently supports kv_group=1 only.")

    if compacted_topk_idxs is not None and topk_length is not None:
        topk_idxs = compacted_topk_idxs
    else:
        topk_idxs, topk_length = _compact_cudnn_topk_indices(indices[:, 0, :])
    if all_invalid_query:
        return torch.zeros_like(q), torch.zeros_like(kv), torch.zeros_like(attn_sink)
    # The kernel does not return on a query row without a single valid slot, which is what the padding
    # of a packed row produces. Run it on the rows that have one, and leave the others a zero gradient.
    # When the caller precomputed the query-row validity on the CPU (static row layout), no
    # host-synchronizing ``torch.nonzero`` is needed and the all-valid fast path also skips the zero
    # buffer and the index copy.
    if has_invalid_query is None:
        rows = torch.nonzero(topk_length > 0).flatten()
        has_invalid = rows.numel() < q.shape[0]
    elif has_invalid_query:
        rows = valid_query_rows if valid_query_rows is not None else torch.nonzero(topk_length > 0).flatten()
        has_invalid = True
    else:
        rows = None
        has_invalid = False
    if has_invalid:
        assert rows is not None
        if rows.numel() == 0:
            return torch.zeros_like(q), torch.zeros_like(kv), torch.zeros_like(attn_sink)
    kernel_q, kernel_raw, kernel_grad, kernel_lse, kernel_idx, kernel_len = (
        q,
        raw_output,
        grad_output,
        softmax_lse,
        topk_idxs,
        topk_length,
    )
    if has_invalid:
        assert rows is not None
        kernel_q, kernel_raw, kernel_grad, kernel_lse, kernel_idx, kernel_len = (
            tensor.index_select(0, rows)
            for tensor in (q, raw_output, grad_output, softmax_lse, topk_idxs, topk_length)
        )

    from cudnn.deepseek_sparse_attention.sparse_attention_backward import sparse_attention_backward_wrapper

    outputs = sparse_attention_backward_wrapper(
        kernel_q,
        kv[:, 0, :].contiguous(),
        kernel_raw.contiguous(),
        kernel_grad,
        kernel_lse.contiguous(),
        attn_sink.to(torch.float32).contiguous(),
        kernel_idx,
        softmax_scale=scaling,
        topk_length=kernel_len,
    )
    if not has_invalid:
        return outputs["dq"], outputs["dkv"].unsqueeze(1), outputs["d_sink"]
    assert rows is not None
    dq = torch.zeros_like(q)
    dq.index_copy_(0, rows, outputs["dq"])
    return dq, outputs["dkv"].unsqueeze(1), outputs["d_sink"]


@_cudnn_dsa_sparse_mla_backward_with_sink_op.register_fake
def _(
    q: Tensor,
    kv: Tensor,
    raw_output: Tensor,
    grad_output: Tensor,
    indices: Tensor,
    softmax_lse: Tensor,
    scaling: float,
    attn_sink: Tensor,
    compacted_topk_idxs: Tensor | None = None,
    topk_length: Tensor | None = None,
    valid_query_rows: Tensor | None = None,
    has_invalid_query: bool | None = None,
    all_invalid_query: bool = False,
) -> tuple[Tensor, Tensor, Tensor]:
    del compacted_topk_idxs, topk_length, valid_query_rows, has_invalid_query, all_invalid_query
    return torch.empty_like(q), torch.empty_like(kv), torch.empty_like(attn_sink)


def _compact_cudnn_topk_indices(indices: Tensor) -> tuple[Tensor, Tensor]:
    valid = indices != -1
    topk_length = valid.sum(dim=-1, dtype=torch.int32).contiguous()
    # Stable partition preserves valid-key order and multiplicity without a host sync.
    order = torch.argsort((~valid).to(torch.int32), dim=-1, stable=True)
    topk_idxs = indices.gather(-1, order).clamp_min(0).to(torch.int32).contiguous()
    return topk_idxs, topk_length


def ensure_cudnn_dsa_runtime_available() -> None:
    try:
        import cudnn  # noqa: F401
        from cudnn.deepseek_sparse_attention.sparse_attention_backward import (  # noqa: F401
            sparse_attention_backward_wrapper,
        )
        from flash_mla import flash_mla_sparse_fwd  # noqa: F401
    except Exception as exc:
        raise RuntimeError(
            "cuDNN DSA SparseMLA requires flash_mla with flash_mla_sparse_fwd for the forward and "
            "nvidia-cudnn-frontend with cudnn.deepseek_sparse_attention.sparse_attention_backward support."
        ) from exc

    if torch.cuda.is_available():
        major, _ = torch.cuda.get_device_capability()
        if major < 9:
            raise RuntimeError(f"cuDNN DSA SparseMLA requires SM90+, found SM{major}0.")
