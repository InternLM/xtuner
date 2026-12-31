# Copyright (c) OpenMMLab. All rights reserved.
"""Pure scheduling, masking, position, target-alignment and SP gather helpers
for DeepSeek-V4.1 DSpark."""

from __future__ import annotations

from typing import Any, NamedTuple, Sequence

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.distributed.device_mesh import DeviceMesh

from xtuner.v1.data_proto import SequenceContext
from xtuner.v1.utils import IGNORE_INDEX


def validate_dspark_target_layer_ids(layer_ids: Sequence[int], num_target_layers: int) -> list[int]:
    """Validate strictly increasing target capture layer IDs in ``{-1} U [0, num_target_layers - 1]``."""
    resolved = [int(layer_id) for layer_id in layer_ids]
    if not resolved:
        raise ValueError("dspark.target_layer_ids must not be empty")
    end = int(num_target_layers) - 1
    previous: int | None = None
    for layer_id in resolved:
        if not (layer_id == -1 or 0 <= layer_id <= end):
            raise ValueError(
                f"dspark target_layer_id {layer_id} is out of range {{-1}} U [0, {end}] "
                f"for num_hidden_layers={num_target_layers}"
            )
        if previous is not None and layer_id <= previous:
            raise ValueError(f"dspark.target_layer_ids must be strictly increasing, got {resolved}")
        previous = layer_id
    return resolved


def context_doc_ids(seq_lens: torch.Tensor, seq_len: int, device: torch.device) -> torch.Tensor:
    """Per-token document ID ``[batch, seq_len]`` from packed ``seq_lens``
    ``[batch, max_docs]``."""
    boundaries = seq_lens.to(device=device, dtype=torch.long).cumsum(dim=1)
    positions = torch.arange(seq_len, device=device, dtype=torch.long)
    return (boundaries.unsqueeze(1) <= positions.view(1, -1, 1)).sum(dim=2)


def create_position_ids(
    anchor_positions: torch.Tensor,
    block_size: int,
    context_position_ids: torch.Tensor | None = None,
) -> torch.Tensor:
    """Draft query RoPE positions ``[batch, num_anchors * block_size]``."""
    bsz, num_blocks = anchor_positions.shape
    offsets = torch.arange(block_size, device=anchor_positions.device, dtype=torch.long).view(1, 1, -1)
    if context_position_ids is None:
        base = anchor_positions.to(torch.long).unsqueeze(-1)
    else:
        base = torch.gather(context_position_ids.to(torch.long), 1, anchor_positions).unsqueeze(-1)
    return (base + offsets).view(bsz, num_blocks * block_size)


def build_dspark_position_ids(
    anchor_positions: torch.Tensor,
    context_sequence: int,
    block_size: int,
    context_position_ids: torch.Tensor | None = None,
) -> torch.Tensor:
    """Concatenated ``[context, draft]`` position IDs ``[batch,
    context_sequence + num_anchors * block_size]``."""
    if anchor_positions.ndim != 2:
        raise ValueError("DSpark anchor_positions must have shape [batch, num_anchors]")
    if context_position_ids is None:
        context = torch.arange(context_sequence, device=anchor_positions.device, dtype=torch.long).view(1, -1)
        context = context.expand(anchor_positions.shape[0], -1)
    else:
        context = context_position_ids.to(device=anchor_positions.device, dtype=torch.long)
    draft = create_position_ids(anchor_positions, block_size, context_position_ids)
    return torch.cat((context, draft), dim=1)


def build_dspark_attention_mask(
    anchor_positions: torch.Tensor,
    block_keep_mask: torch.Tensor,
    *,
    context_sequence: int,
    block_size: int,
    sliding_window: int,
    dtype: torch.dtype,
    context_doc_ids_tensor: torch.Tensor | None = None,
) -> torch.Tensor:
    """Build the SWA-128 additive attention mask (``[anchor - sw, anchor)`` in-doc + own draft block).

    Dummy padding blocks keep their own in-block keys visible so no attention row is all ``-inf``.
    """
    if anchor_positions.ndim != 2 or block_keep_mask.shape != anchor_positions.shape:
        raise ValueError("DSpark anchors and block_keep_mask must have matching [batch, num_anchors] shapes")
    batch, num_anchors = anchor_positions.shape
    draft_sequence = num_anchors * block_size
    kv_sequence = context_sequence + draft_sequence
    device = anchor_positions.device

    query_index = torch.arange(draft_sequence, device=device).view(1, 1, -1, 1)
    key_index = torch.arange(kv_sequence, device=device).view(1, 1, 1, -1)
    query_block = query_index // block_size
    anchor = anchor_positions.view(batch, 1, num_anchors, 1).repeat_interleave(block_size, dim=2)
    is_context = key_index < context_sequence
    context_visible = is_context & (key_index < anchor) & (key_index >= anchor - sliding_window)
    if context_doc_ids_tensor is not None:
        anchor_doc = torch.gather(context_doc_ids_tensor, 1, anchor_positions)
        anchor_doc = anchor_doc.view(batch, 1, num_anchors, 1).repeat_interleave(block_size, dim=2)
        key_doc = F.pad(context_doc_ids_tensor, (0, draft_sequence), value=-1).view(batch, 1, 1, kv_sequence)
        context_visible = context_visible & (key_doc == anchor_doc)

    is_draft = key_index >= context_sequence
    key_block = (key_index - context_sequence) // block_size
    own_block_visible = is_draft & (query_block == key_block)
    keep = block_keep_mask.view(batch, 1, num_anchors, 1).repeat_interleave(block_size, dim=2)
    visible = (context_visible & keep) | own_block_visible
    return torch.where(visible, visible.new_zeros((), dtype=dtype), float("-inf"))


def create_noise_ids(
    input_ids: torch.Tensor,
    anchor_positions: torch.Tensor,
    block_keep_mask: torch.Tensor,
    *,
    mask_token_id: int,
    block_size: int,
) -> torch.Tensor:
    """Create ``[batch, num_anchors * block_size]`` draft input token IDs
    ``[anchor, noise, ...]``."""
    bsz, num_blocks = input_ids.shape[0], anchor_positions.shape[1]
    device = input_ids.device
    noise_ids = torch.full((bsz, num_blocks * block_size), mask_token_id, dtype=torch.long, device=device)
    block_starts = (torch.arange(num_blocks, device=device) * block_size).unsqueeze(0).expand(bsz, -1)
    anchor_tokens = torch.gather(input_ids.to(torch.long), 1, anchor_positions)
    flat_batch_idx = torch.arange(bsz, device=device).unsqueeze(1).expand(bsz, num_blocks)
    noise_ids[flat_batch_idx, block_starts] = torch.where(block_keep_mask, anchor_tokens, mask_token_id)
    return noise_ids


def create_noise_embed(
    embed_tokens: nn.Module,
    input_ids: torch.Tensor,
    anchor_positions: torch.Tensor,
    block_keep_mask: torch.Tensor,
    *,
    mask_token_id: int,
    block_size: int,
    detach_embed: bool = False,
) -> torch.Tensor:
    """Embed the parallel ``[anchor, noise, ...]`` blocks using
    ``embed_tokens``."""
    noise_ids = create_noise_ids(
        input_ids, anchor_positions, block_keep_mask, mask_token_id=mask_token_id, block_size=block_size
    )
    embedded = embed_tokens(noise_ids)
    return embedded.detach() if detach_embed else embedded


class _GatherSPSequence(torch.autograd.Function):
    """Gather ``[batch, local_seq, ...]`` along ``dim=1`` across ``sp_mesh``
    and slice ``:total_length``."""

    @staticmethod
    def forward(  # type: ignore[override]
        ctx,
        tensor: torch.Tensor,
        sp_group: dist.ProcessGroup,
        sp_size: int,
        total_length: int,
    ) -> torch.Tensor:
        ctx.sp_group = sp_group
        ctx.sp_size = sp_size
        ctx.local_length = tensor.shape[1]
        contiguous = tensor.contiguous()
        shards = [torch.empty_like(contiguous) for _ in range(sp_size)]
        dist.all_gather(shards, contiguous, group=sp_group)
        return torch.cat(shards, dim=1)[:, :total_length]

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> tuple[torch.Tensor, None, None, None]:  # type: ignore[override]
        padded_length = ctx.sp_size * ctx.local_length
        if grad_output.shape[1] < padded_length:
            pad_shape = (grad_output.shape[0], padded_length - grad_output.shape[1], *grad_output.shape[2:])
            grad_padded = torch.cat([grad_output, grad_output.new_zeros(pad_shape)], dim=1)
        else:
            grad_padded = grad_output[:, :padded_length]
        chunks = [chunk.contiguous() for chunk in grad_padded.chunk(ctx.sp_size, dim=1)]
        grad_input = torch.empty_like(chunks[0])
        dist.reduce_scatter(grad_input, chunks, op=dist.ReduceOp.SUM, group=ctx.sp_group)
        return grad_input, None, None, None


def gather_sp_sequence(tensor: torch.Tensor, sp_mesh: DeviceMesh | None, total_length: int) -> torch.Tensor:
    """Gather sequence shards across ``sp_mesh`` back to ``[batch,
    total_length, ...]``."""
    if sp_mesh is None or sp_mesh.size() <= 1:
        return tensor[:, :total_length]
    return _GatherSPSequence.apply(tensor, sp_mesh.get_group(), sp_mesh.size(), total_length)


def build_anchor_candidate_mask(
    *,
    seq_len: int,
    loss_mask: torch.Tensor,
    doc_remaining: torch.Tensor | None = None,
) -> torch.Tensor:
    """Mask of valid anchor positions whose anchor token and first target are
    supervised."""
    num_candidates = max(seq_len - 1, 0)
    if num_candidates == 0:
        return loss_mask[:, :0].bool()
    valid = (loss_mask[:, :num_candidates] > 0.5) & (loss_mask[:, 1 : num_candidates + 1] > 0.5)
    if doc_remaining is not None:
        valid = valid & (doc_remaining[:, :num_candidates] >= 1)
    return valid


def _prioritize_documents(
    order: torch.Tensor,
    valid_counts: torch.Tensor,
    doc_remaining: torch.Tensor | None,
    limit: int,
    generator: torch.Generator | None,
    span_mask: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Give each eligible document a draw, then optionally cover distinct
    supervised spans."""
    n = order.size(1)
    rank = torch.arange(n, device=order.device).expand_as(order)
    valid_rank = rank.masked_fill(rank >= valid_counts[:, None], n)

    def representatives(groups: torch.Tensor) -> torch.Tensor:
        # 按随机排列中的整数名次选每组首个有效位置，避免浮点随机数并列。
        group = groups.gather(1, order)
        first = order.new_full((order.size(0), n + 1), n)
        first.scatter_reduce_(1, group, valid_rank, reduce="amin")
        return first.gather(1, group) == rank

    # 同一文档的候选位置共享结束下标。未提供组包信息时整行视作一个文档。
    ends = rank + doc_remaining[:, :n] if doc_remaining is not None else torch.zeros_like(rank)
    representative = representatives(ends)

    # 行上限小于文档数时按文档等概率抽取，避免长文档凭候选数量抢占首轮名额。
    tie_break = torch.rand(order.shape, dtype=torch.float32, device=order.device, generator=generator)
    priority = rank + 1
    if span_mask is not None:
        # 文档末尾和无监督区间均无候选位置。每篇文档已选的位置也代表所在片段。
        starts = span_mask & ~F.pad(span_mask[:, :-1], (1, 0), value=False)
        span_first = representatives(starts.cumsum(dim=1))
        priority = torch.where(span_first, tie_break + 1, rank + 2)
    priority = torch.where(representative, tie_break, priority)
    selected = priority.topk(min(limit, n), dim=1, largest=False).indices
    return order.gather(1, selected), representative.sum(dim=1)


def sample_anchor_positions(
    *,
    seq_len: int,
    loss_mask: torch.Tensor,
    num_anchors: int,
    device: torch.device,
    doc_remaining: torch.Tensor | None = None,
    generator: torch.Generator | None = None,
    tokens_per_anchor: int | None = None,
    prioritize_spans: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample sorted anchor positions without replacement (uniform, or
    doc/span-prioritized under a token budget).

    Unused slots stay masked so all ranks keep the same draft shape.
    """
    if tokens_per_anchor is not None and tokens_per_anchor <= 0:
        raise ValueError("tokens_per_anchor must be positive")
    valid = build_anchor_candidate_mask(seq_len=seq_len, loss_mask=loss_mask, doc_remaining=doc_remaining)
    valid_counts = valid.sum(dim=1)
    bsz, num_candidates = loss_mask.shape[0], valid.shape[1]
    max_n = int(num_anchors)
    if num_candidates == 0:
        zeros = torch.zeros(bsz, max_n, dtype=torch.long, device=device)
        return zeros, zeros.bool()

    indices = torch.arange(num_candidates, device=device, dtype=torch.long).unsqueeze(0).expand(bsz, -1)
    masked_indices = torch.where(valid, indices, seq_len + 1)
    random_vals = torch.where(valid, torch.rand(bsz, num_candidates, device=device, generator=generator), 2.0)
    _, sorted_idx = random_vals.sort(dim=1)
    budget = valid_counts
    if tokens_per_anchor is not None:
        # 只按可监督的相邻文本位置分配预算，忽略提示、图像、补齐和跨文档位置。
        budget = (valid_counts + tokens_per_anchor - 1) // tokens_per_anchor
    if prioritize_spans or (tokens_per_anchor is not None and doc_remaining is not None):
        sorted_idx, documents = _prioritize_documents(
            sorted_idx, valid_counts, doc_remaining, max_n, generator, valid if prioritize_spans else None
        )
        budget = torch.maximum(budget, documents)
    gathered = torch.gather(masked_indices, 1, sorted_idx)
    if num_candidates < max_n:
        pad = torch.full((bsz, max_n - num_candidates), seq_len + 1, dtype=gathered.dtype, device=device)
        gathered = torch.cat([gathered, pad], dim=1)
    keep_mask = torch.arange(max_n, device=device).unsqueeze(0) < budget.unsqueeze(1)
    selected = gathered[:, :max_n]
    if tokens_per_anchor is not None or prioritize_spans:
        # 先截取随机顺序中的有效名额，再按位置排序，否则短行会偏向开头。
        selected = selected.masked_fill(~keep_mask, seq_len + 1)
    anchors = torch.where(keep_mask, selected.sort(dim=1).values, 0)
    return anchors, keep_mask


def build_eval_mask(
    *,
    seq_len: int,
    loss_mask: torch.Tensor,
    label_indices: torch.Tensor,
    safe_label_indices: torch.Tensor,
    block_keep_mask: torch.Tensor,
    doc_remaining: torch.Tensor | None = None,
    anchor_positions: torch.Tensor | None = None,
) -> torch.Tensor:
    """Contiguous prefix mask ``[batch, num_anchors, block_size]`` stopping at
    document/supervision ends."""
    target_valid = label_indices < seq_len
    target_loss_mask = torch.gather(
        loss_mask.unsqueeze(1).expand(-1, label_indices.size(1), -1), 2, safe_label_indices
    )
    eval_mask = target_valid & (target_loss_mask > 0.5) & block_keep_mask.unsqueeze(-1)
    if doc_remaining is not None:
        if anchor_positions is None:
            raise ValueError("anchor_positions is required when doc_remaining is provided")
        block_size = label_indices.size(-1)
        step = torch.arange(1, block_size + 1, device=label_indices.device).view(1, 1, -1)
        anchor_remaining = torch.gather(doc_remaining, 1, anchor_positions).unsqueeze(-1)
        eval_mask = eval_mask & (step <= anchor_remaining)
    return eval_mask.to(torch.int32).cumprod(dim=-1).bool()


def derive_packing_and_loss_mask(
    seq_ctx: SequenceContext,
    shifted_labels: torch.Tensor,
    *,
    ignore_idx: int = IGNORE_INDEX,
    loss_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Derive unshifted ``(input_ids, token_loss_mask, position_ids,
    doc_remaining, doc_ids)`` from ``seq_ctx``."""
    if seq_ctx.input_ids is None:
        raise ValueError("DeepSeek-V4.1 DSpark requires token input_ids in SequenceContext")
    device = shifted_labels.device
    input_ids = seq_ctx.input_ids.to(device=device, dtype=torch.long)
    bsz, seq_len = input_ids.shape
    if shifted_labels.shape != (bsz, seq_len):
        raise ValueError(f"shifted_labels shape {tuple(shifted_labels.shape)} must match input_ids {(bsz, seq_len)}")

    cu_seq_lens = seq_ctx.cu_seq_lens_k
    cu_seq_lens_cpu = getattr(seq_ctx, "cu_seq_lens_q_cpu", None)
    if cu_seq_lens_cpu is not None and cu_seq_lens is getattr(seq_ctx, "cu_seq_lens_q", None):
        cu_seq_lens = cu_seq_lens_cpu
    offsets = cu_seq_lens.to(device="cpu", dtype=torch.long).tolist()
    real_tokens = max(seq_len - int(seq_ctx.num_padding), 0)

    doc_ids = torch.full((bsz, seq_len), -2, dtype=torch.long, device=device)
    doc_remaining = torch.zeros((bsz, seq_len), dtype=torch.long, device=device)
    doc_starts_mask = torch.zeros((bsz, seq_len), dtype=torch.bool, device=device)
    derived_positions = torch.zeros((bsz, seq_len), dtype=torch.long, device=device)

    doc_idx = 0
    for start, end in zip(offsets[:-1], offsets[1:]):
        clamped_start = min(max(int(start), 0), real_tokens)
        clamped_end = min(max(int(end), 0), real_tokens)
        if clamped_end <= clamped_start:
            continue
        span_len = clamped_end - clamped_start
        doc_ids[:, clamped_start:clamped_end] = doc_idx
        doc_remaining[:, clamped_start:clamped_end] = torch.arange(
            span_len - 1, -1, -1, device=device, dtype=torch.long
        )
        derived_positions[:, clamped_start:clamped_end] = torch.arange(span_len, device=device, dtype=torch.long)
        doc_starts_mask[:, clamped_start] = True
        doc_idx += 1

    if seq_ctx.position_ids is not None and seq_ctx.position_ids.shape == (bsz, seq_len):
        position_ids = seq_ctx.position_ids.to(device=device, dtype=torch.long)
    else:
        position_ids = derived_positions

    if loss_mask is not None:
        token_loss_mask = loss_mask.to(device=device, dtype=torch.float32)
    else:
        prev_supervised = torch.zeros((bsz, seq_len), dtype=torch.bool, device=device)
        if seq_len > 1:
            prev_supervised[:, 1:] = shifted_labels[:, :-1].ne(ignore_idx)
        token_loss_mask = ((doc_ids >= 0) & (~doc_starts_mask) & prev_supervised).to(torch.float32)

    return input_ids, token_loss_mask, position_ids, doc_remaining, doc_ids


def prepare_dspark_targets(
    input_ids: torch.Tensor,
    anchor_positions: torch.Tensor,
    block_keep_mask: torch.Tensor,
    *,
    block_size: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Derive label indices, safe gather indices, target IDs and previous
    tokens of every draft block."""
    _, sequence = input_ids.shape
    num_blocks = anchor_positions.shape[1]
    offsets = torch.arange(1, block_size + 1, device=input_ids.device, dtype=torch.long).view(1, 1, -1)
    label_indices = anchor_positions.unsqueeze(-1) + offsets
    safe_label_indices = torch.where(block_keep_mask.unsqueeze(-1), label_indices.clamp(max=max(sequence - 1, 0)), 0)
    target_ids = torch.gather(input_ids.unsqueeze(1).expand(-1, num_blocks, -1), 2, safe_label_indices)
    anchor_token_ids = torch.gather(input_ids, 1, anchor_positions)
    previous_token_ids = torch.cat((anchor_token_ids.unsqueeze(-1), target_ids[:, :, :-1]), dim=-1)
    return label_indices, safe_label_indices, target_ids, previous_token_ids


def gather_aligned_target_hidden(
    target_last_hidden_states: torch.Tensor,
    safe_label_indices: torch.Tensor,
) -> torch.Tensor:
    """Gather last-layer target states aligned to each draft slot's prediction
    position."""
    num_blocks = safe_label_indices.shape[1]
    target_pred_indices = (safe_label_indices - 1).clamp(min=0)
    return torch.gather(
        target_last_hidden_states.unsqueeze(1).expand(-1, num_blocks, -1, -1),
        2,
        target_pred_indices.unsqueeze(-1).expand(-1, -1, -1, target_last_hidden_states.shape[-1]),
    )


class _DSparkStandaloneSchedule(NamedTuple):
    """Anchor/target bundle matching ``DeepseekV41DSparkLossKwargs`` attributes
    for shared stage execution."""

    input_ids: torch.Tensor
    position_ids: torch.Tensor | None
    doc_ids: torch.Tensor | None
    anchor_positions: torch.Tensor
    block_keep_mask: torch.Tensor
    safe_label_indices: torch.Tensor
    target_ids: torch.Tensor
    previous_token_ids: torch.Tensor
    eval_mask: torch.Tensor


def prepare_dspark_standalone_schedule(
    dspark_cfg: Any,
    input_ids: torch.Tensor,
    loss_mask: torch.Tensor,
    *,
    position_ids: torch.Tensor | None,
    seq_lens: torch.Tensor | None,
    doc_remaining: torch.Tensor | None,
    anchor_positions: torch.Tensor | None,
    block_keep_mask: torch.Tensor | None,
    global_row_index: int | None,
) -> _DSparkStandaloneSchedule:
    """Build anchors, targets, eval mask and packed doc IDs for standalone
    DSpark forward."""
    sequence = input_ids.shape[1]
    packed = seq_lens is not None
    packed_remaining = doc_remaining if packed else None
    if anchor_positions is None:
        anchor_positions, block_keep_mask = sample_anchor_positions(
            seq_len=sequence,
            loss_mask=loss_mask,
            num_anchors=dspark_cfg.num_anchors,
            tokens_per_anchor=dspark_cfg.tokens_per_anchor,
            prioritize_spans=dspark_cfg.prioritize_spans,
            device=input_ids.device,
            doc_remaining=packed_remaining,
            generator=dspark_cfg.anchor_generator(input_ids.device, global_row_index),
        )
    elif block_keep_mask is None:
        block_keep_mask = torch.ones_like(anchor_positions, dtype=torch.bool)
    label_indices, safe_label_indices, target_ids, previous_token_ids = prepare_dspark_targets(
        input_ids, anchor_positions, block_keep_mask, block_size=dspark_cfg.block_size
    )
    eval_mask = build_eval_mask(
        seq_len=sequence,
        loss_mask=loss_mask,
        label_indices=label_indices,
        safe_label_indices=safe_label_indices,
        block_keep_mask=block_keep_mask,
        doc_remaining=packed_remaining,
        anchor_positions=anchor_positions if packed else None,
    )
    doc_ids = context_doc_ids(seq_lens, sequence, input_ids.device) if seq_lens is not None else None
    return _DSparkStandaloneSchedule(
        input_ids=input_ids,
        position_ids=position_ids if packed else None,
        doc_ids=doc_ids,
        anchor_positions=anchor_positions,
        block_keep_mask=block_keep_mask,
        safe_label_indices=safe_label_indices,
        target_ids=target_ids,
        previous_token_ids=previous_token_ids,
        eval_mask=eval_mask,
    )
