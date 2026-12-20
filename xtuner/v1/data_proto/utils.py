# Copyright (c) OpenMMLab. All rights reserved.
from typing import TypeVar, cast

import torch
import torch.distributed as dist
from torch.distributed.device_mesh import DeviceMesh


T = TypeVar("T", bound=torch.Tensor)

# TODO: (yehaochen) Missing typehint here


def calculate_seq_staleness(model_step: int, current_train_step: int) -> int:
    # model_step 是指哪个 train_step 训练后的模型；完全同步时 current_train_step 领先 1 步。
    return current_train_step - model_step - 1


def pad_to_multiple_of(sequence, padding_value, multiple_of, dim=-1):
    length = sequence.shape[dim]
    if length % multiple_of == 0:
        return sequence

    pad_num = multiple_of - (length % multiple_of)
    pad_shape = (
        (*sequence.shape[:dim], pad_num, *sequence.shape[dim + 1 :]) if dim != -1 else (*sequence.shape[:dim], pad_num)
    )
    pad = torch.full(pad_shape, padding_value, dtype=sequence.dtype, device=sequence.device)
    sequence = torch.cat([sequence, pad], dim=dim)
    return sequence


def pad_to_max_length(sequence, padding_value, max_length, dim=-1):
    length = sequence.shape[dim]
    assert length <= max_length
    pad_num = max_length - length
    pad_shape = (
        (*sequence.shape[:dim], pad_num, *sequence.shape[dim + 1 :]) if dim != -1 else (*sequence.shape[:dim], pad_num)
    )
    pad = torch.full(pad_shape, padding_value, dtype=sequence.dtype, device=sequence.device)
    sequence = torch.cat([sequence, pad], dim=dim)
    return sequence


def unpack_sequence(packed: torch.Tensor, num_tokens: torch.Tensor | list, dim=1):
    if isinstance(num_tokens, torch.Tensor):
        num_tokens = num_tokens.tolist()
    sequences = torch.split(packed, num_tokens, dim=dim)
    return sequences


def pack_sequence(sequences, dim=1):
    num_tokens = torch.IntTensor([seq.size(dim) for seq in sequences])
    packed = torch.cat(sequences, dim=dim)
    return packed, num_tokens.to(packed.device)


def packed_cumulative_length(num_tokens: torch.Tensor):
    device = num_tokens.device
    _zero_pad = torch.zeros(1, device=device)
    _pad_length = torch.cat([_zero_pad, num_tokens]).int()
    return torch.cumsum(_pad_length, 0).int()


def split_for_sequence_parallel(
    input: T,
    dim: int,
    sp_mesh: DeviceMesh,
    split_size: int | None = None,
) -> T:
    """Split ``input`` along ``dim`` for sequence parallel.

    Args:
        input (Tensor): The tensor to be split.
        dim (int): The dimension along which to split.
        sp_mesh (DeviceMesh): The sequence-parallel device mesh.
        split_size (int | None): Per-rank chunk size along ``dim``. When ``None``,
            defaults to ``ceil(input.size(dim) / sp_size)``. When provided,
            ``split_size * sp_size`` may exceed ``input.size(dim)``; trailing
            ranks then receive a shorter (or empty) slice and the caller is
            responsible for any padding back to ``split_size``.

    Returns:
        Tensor: This rank's slice along ``dim`` (possibly empty).
    """
    sp_group = sp_mesh.get_group()
    sp_size = sp_mesh.size()
    if sp_size == 1:
        return input

    rank = dist.get_rank(sp_group)

    if split_size is None:
        split_size = (input.size(dim) + sp_size - 1) // sp_size

    start = min(rank * split_size, input.size(dim))
    end = min(start + split_size, input.size(dim))

    output = input.narrow(dim, start, end - start)
    output = output.contiguous()

    return cast(T, output)


def gather_for_sequence_parallel(input, dim: int, sp_group: dist.ProcessGroup):
    """Gathers the input tensor along a given dimension for sequence parallel.

    Args:
        input: The input tensor to be gathered.
        dim: The dimension along which the tensor should be gathered.
        sp_group: The sequence parallel process group.

    Returns:
        The gathered tensor concatenated along the specified dimension.
    """
    input = input.contiguous()
    world_size = dist.get_world_size(sp_group)
    dist.get_rank(sp_group)

    if world_size == 1:
        return input

    tensor_list = [torch.empty_like(input) for _ in range(world_size)]
    assert input.device.type == "cuda"
    dist.all_gather(tensor_list, input, group=sp_group)

    output = torch.cat(tensor_list, dim=dim).contiguous()

    return output


def convert_padded_to_packed(
    input: torch.Tensor, num_tokens: torch.Tensor | list, padding_side: str = "right"
) -> torch.Tensor:
    """Convert a padded tensor (B, L, ...) to a packed tensor (1,
    sum(num_tokens), ...).

    Args:
        input: The input tensor to be converted.
        num_tokens: The number of tokens of each sequence in the padded input.
    """
    if padding_side not in ("right", "left"):
        raise ValueError(f"Invalid padding_side: {padding_side}. Must be 'right' or 'left'.")
    if isinstance(num_tokens, torch.Tensor):
        num_tokens = num_tokens.tolist()
    if len(num_tokens) == 0:
        return input.new_empty((1, 0, *input.shape[2:]))
    if padding_side == "right":
        return torch.cat([input[i, : num_tokens[i]] for i in range(len(num_tokens))], dim=0).unsqueeze(0)
    seq_len = input.size(1)
    return torch.cat([input[i, seq_len - num_tokens[i] :] for i in range(len(num_tokens))], dim=0).unsqueeze(0)


def convert_packed_to_padded(
    input: torch.Tensor, num_tokens: torch.Tensor | list, padding_value: float, padding_side: str = "right"
) -> torch.Tensor:
    """Convert a packed tensor (1, sum(num_tokens), ...) to a padded tensor
    (len(num_tokens), max(num_tokens), ...).

    Args:
        input: The input tensor to be converted.
        num_tokens: The number of tokens of each sequence in the padded input.
    """
    if padding_side not in ("right", "left"):
        raise ValueError(f"Invalid padding_side: {padding_side}. Must be 'right' or 'left'.")
    if isinstance(num_tokens, torch.Tensor):
        num_tokens = num_tokens.tolist()
    if len(num_tokens) == 0:
        return input.new_empty((0, 0, *input.shape[2:]))
    unpacked_input = unpack_sequence(input, num_tokens)  # list of (1, num_tokens[i], ...)
    max_length = max(num_tokens)
    padded_input = torch.full(
        (len(num_tokens), max_length, *input.shape[2:]), padding_value, dtype=input.dtype, device=input.device
    )
    for i, seq in enumerate(unpacked_input):
        if padding_side == "right":
            padded_input[i, : num_tokens[i]] = seq[0]
        else:
            padded_input[i, max_length - num_tokens[i] :] = seq[0]
    return padded_input


def masked_sum(
    input: torch.Tensor,
    mask: torch.Tensor,
    axis: int | None = None,
    num_tokens: torch.Tensor | list | None = None,
    unpack_sequence: bool = False,
) -> torch.Tensor:
    """
    Args:
        input: The input tensor to be masked.
        mask: The mask tensor to be applied.
        axis: The dimension along which the tensor should be masked.
        num_tokens: The number of tokens of each sequence in the packed input.
        unpack_sequence: Whether to unpack the sequence.
    """
    if unpack_sequence:
        input = convert_packed_to_padded(input, num_tokens, padding_value=0, padding_side="right")  # type: ignore
        mask = convert_packed_to_padded(mask, num_tokens, padding_value=0, padding_side="right")  # type: ignore
    valid_values = torch.where(mask.bool(), input, 0.0)
    return (valid_values * mask).sum(axis=axis)  # type: ignore


def masked_mean(
    input: torch.Tensor,
    mask: torch.Tensor,
    axis: int | None = None,
    num_tokens: torch.Tensor | list | None = None,
    unpack_sequence: bool = False,
) -> torch.Tensor:
    """
    Args:
        input: The input tensor to be masked.
        mask: The mask tensor to be applied.
        axis: The dimension along which the tensor should be masked.
        num_tokens: The number of tokens of each sequence in the packed input.
        unpack_sequence: Whether to unpack the sequence.
    """
    sum = masked_sum(input, mask, axis=axis, num_tokens=num_tokens, unpack_sequence=unpack_sequence)
    return sum / (mask.sum(axis=axis) + 1e-8)  # type: ignore
