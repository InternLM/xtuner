"""Pack collated text rows before sequence parallelism and loss calibration."""

from numbers import Integral

import torch

from .sequence_context import SequenceContext


_ITEM_FIELDS = {"seq_ctx", "shifted_labels", "loss_mask"}
_UNSUPPORTED_CONTEXT_FIELDS = (
    "block_table",
    "inputs_embeds",
    "pixel_values",
    "image_grid_thw",
    "deepstack_visual_embeds",
    "visual_pos_masks",
    "num_img_tokens",
    "rollout_routed_experts",
)


def _validate_item(item: dict) -> tuple[SequenceContext, int, list[int]]:
    if not isinstance(item, dict) or not {"seq_ctx", "shifted_labels"} <= item.keys():
        raise ValueError("Packed microbatches require seq_ctx and shifted_labels in every collated item")
    unknown = item.keys() - _ITEM_FIELDS
    if unknown:
        raise ValueError(f"Packed microbatches do not support collated fields: {sorted(unknown)}")
    ctx = item["seq_ctx"]
    if not isinstance(ctx, SequenceContext):
        raise ValueError("Packed microbatches require a SequenceContext")
    if (
        ctx.sequence_parallel_mesh is not None
        or ctx._raw_input_ids is not None
        or ctx._raw_inputs_embeds is not None
        or ctx._shard_start != 0
        or ctx._shard_size != 0
    ):
        raise ValueError("Pack microbatches before sequence-parallel splitting")
    unsupported = [name for name in _UNSUPPORTED_CONTEXT_FIELDS if getattr(ctx, name) is not None]
    if unsupported or ctx.offload_rollout_routed_experts:
        raise ValueError(f"Packed microbatches support text-only contexts; unsupported metadata: {unsupported}")
    ids = ctx.input_ids
    if not isinstance(ids, torch.Tensor) or ids.ndim != 2 or ids.shape[0] != 1:
        raise ValueError("Packed microbatches require input_ids shaped [1, tokens]")
    if ids.device.type != "cpu" or ids.dtype != torch.long:
        raise ValueError("Pack microbatches on CPU before device transfer; input_ids must have dtype torch.long")
    length = ids.shape[1]
    if (
        isinstance(ctx.num_padding, bool)
        or not isinstance(ctx.num_padding, Integral)
        or not 0 <= ctx.num_padding < length
    ):
        raise ValueError("Packed microbatches require a nonempty valid prefix and a valid num_padding")
    valid = length - int(ctx.num_padding)
    if int(ctx.valid_sequence_length) != valid:
        raise ValueError("valid_sequence_length must match the unsharded non-padding prefix")
    q, k = ctx.cu_seq_lens_q, ctx.cu_seq_lens_k
    for bounds in (q, k):
        if (
            not isinstance(bounds, torch.Tensor)
            or bounds.device.type != "cpu"
            or bounds.ndim != 1
            or bounds.dtype not in (torch.int32, torch.int64)
        ):
            raise ValueError("Packed microbatches require CPU integer document boundaries")
    if not torch.equal(q, k):
        raise ValueError("Packed microbatches require equal query/key boundaries for causal self-attention")
    boundaries = q.tolist()
    if (
        len(boundaries) < 2
        or boundaries[0] != 0
        or boundaries[-1] != length
        or any(a >= b for a, b in zip(boundaries, boundaries[1:]))
    ):
        raise ValueError("Document boundaries must strictly increase from zero through the physical sequence length")
    if valid not in boundaries:
        raise ValueError("The valid prefix must end at a document boundary before padding")
    labels = item["shifted_labels"]
    if (
        not isinstance(labels, torch.Tensor)
        or labels.shape != ids.shape
        or labels.device != ids.device
        or labels.dtype != torch.long
    ):
        raise ValueError("shifted_labels must be a CPU torch.long tensor matching input_ids")
    if not torch.all(labels[:, valid:] == -100):
        raise ValueError("Padding labels must be ignored (-100) before packing")
    positions = ctx.position_ids
    if (
        not isinstance(positions, torch.Tensor)
        or positions.shape != ids.shape
        or positions.device != ids.device
        or positions.dtype != torch.long
    ):
        raise ValueError("Packed text position_ids must be a CPU torch.long tensor matching input_ids")
    if "loss_mask" in item:
        mask = item["loss_mask"]
        if not isinstance(mask, torch.Tensor) or mask.shape != ids.shape or mask.device != ids.device:
            raise ValueError("loss_mask must be a CPU tensor matching input_ids")
        if not torch.all((mask == 0) | (mask == 1)) or torch.any(mask[:, valid:]):
            raise ValueError("loss_mask must be binary and zero on padding")
    return ctx, valid, [end for end in boundaries[1:] if end <= valid]


def pack_micro_batches(data_batch: list[dict], micro_batch_size: int) -> list[dict]:
    """Combine consecutive collated rows into one model input per group.

    This operation must run *before* device transfer, SP splitting, and building
    loss contexts. Already-shifted targets are concatenated without another
    causal shift; in particular the final lookahead target of each row is kept.
    Document boundaries and valid-token position IDs remain independent across
    rows. Existing padding is moved to one final suffix, preserving physical
    token counts and the contiguous-padding contract of ``SequenceContext``.

    The factor-one path returns the exact input object without inspection or
    mutation, preserving existing training paths and custom collators.
    """
    if isinstance(micro_batch_size, bool) or not isinstance(micro_batch_size, Integral) or micro_batch_size < 1:
        raise ValueError("micro_batch_size must be a positive integer")
    if micro_batch_size == 1:
        return data_batch
    if not data_batch or len(data_batch) % micro_batch_size:
        raise ValueError(
            f"DP-local batch length {len(data_batch)} must be positive and divisible by micro_batch_size "
            f"{micro_batch_size}"
        )

    packed = []
    for start in range(0, len(data_batch), micro_batch_size):
        group = data_batch[start : start + micro_batch_size]
        validated = [_validate_item(item) for item in group]
        keys = group[0].keys()
        if any(item.keys() != keys for item in group[1:]):
            raise ValueError("All rows in a packed microbatch must provide the same collated fields")
        if "loss_mask" in keys and any(item["loss_mask"].dtype != group[0]["loss_mask"].dtype for item in group):
            raise ValueError("All loss masks in a packed microbatch must have the same dtype")

        boundaries = [0]
        valid_total = 0
        padding_total = 0
        for ctx, valid, ends in validated:
            boundaries.extend(valid_total + end for end in ends)
            valid_total += valid
            padding_total += int(ctx.num_padding)
        if padding_total:
            boundaries.append(valid_total + padding_total)

        def concatenate(field: str) -> torch.Tensor:
            values = [
                ctx.input_ids if field == "input_ids" else item[field] for item, (ctx, _, _) in zip(group, validated)
            ]
            prefixes = [value[:, :valid] for value, (_, valid, _) in zip(values, validated)]
            tails = [value[:, valid:] for value, (_, valid, _) in zip(values, validated)]
            return torch.cat(prefixes + tails, dim=1)

        positions = [ctx.position_ids[:, :valid] for ctx, valid, _ in validated]
        if padding_total:
            positions.append(torch.arange(padding_total, dtype=torch.long).unsqueeze(0))
        cu = validated[0][0].cu_seq_lens_q.new_tensor(boundaries)
        max_length = max(b - a for a, b in zip(boundaries, boundaries[1:]))
        seq_ctx = SequenceContext(
            input_ids=concatenate("input_ids"),
            cu_seq_lens_q=cu,
            cu_seq_lens_k=cu,
            max_length_q=max_length,
            max_length_k=max_length,
            num_padding=padding_total,
            device="cpu",
            position_ids=torch.cat(positions, dim=1),
            valid_sequence_length=valid_total,
        )
        result = {"seq_ctx": seq_ctx, "shifted_labels": concatenate("shifted_labels")}
        if "loss_mask" in keys:
            result["loss_mask"] = concatenate("loss_mask")
        packed.append(result)
    return packed
