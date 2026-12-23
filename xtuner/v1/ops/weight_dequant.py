# Copyright (c) OpenMMLab. All rights reserved.
"""Modified from NVIDIA NeMo AutoModel ``deepseek_v41/state_dict_adapter.py``
(``dequantize_checkpoint_weight``), Apache-2.0.

Decoding of the released DeepSeek-V4.1 weights.

The released checkpoint stores its projection matrices in FP8 E4M3 with E8M0 scales over 32x32 blocks, the
routed experts in FP4 E2M1 packed two per byte with one E8M0 scale per 32 columns of a row, and the Engram
tables in FP8 with one E8M0 scale per 32 columns of a row. An E8M0 scale is a power of two, so a decoded
value is exact in BF16 as well as in FP32: decoding adds no rounding of its own.
"""

import torch


# E2M1 values by 4-bit code: the sign is bit 3, and code 8 is negative zero.
_FP4_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)
_SCALE_COLUMNS = 32
_SCALE_ROWS = 32
# Decoding runs on row slices; this bounds the FP32 temporaries of one slice.
_MAX_TEMPORARY_ELEMENTS = 4 * 1024 * 1024


def dequantize_released_weight(
    weight: torch.Tensor, scale: torch.Tensor, *, dtype: torch.dtype = torch.bfloat16, rowwise: bool = False
) -> torch.Tensor:
    """Decode one matrix of the released checkpoint.

    Args:
        weight (torch.Tensor): ``float8_e4m3fn`` of shape ``[rows, columns]``, or the packed FP4 matrix as
            ``int8`` of shape ``[rows, columns / 2]`` with the even column in the low nibble.
        scale (torch.Tensor): E8M0 scales of shape ``[ceil(rows / 32), ceil(columns / 32)]``, or
            ``[rows, ceil(columns / 32)]`` for a packed matrix or when ``rowwise`` is set.
        dtype (torch.dtype): Storage dtype of the result.
        rowwise (bool): Use one scale per row and 32 columns, as the FP8 Engram tables do. A packed FP4
            matrix always does.

    Returns:
        torch.Tensor: Decoded matrix of shape ``[rows, columns]`` in ``dtype``.

    Raises:
        TypeError: If ``weight`` is neither packed ``int8`` nor ``float8_e4m3fn``, or ``scale`` is
            not floating point.
        ValueError: If the tensors are not two-dimensional, live on different devices, or the scales
            do not cover the weight's blocks.
    """
    if weight.ndim != 2 or scale.ndim != 2:
        raise ValueError(f"A released weight {tuple(weight.shape)} and its scales {tuple(scale.shape)} must be 2-D")
    if scale.device != weight.device:
        raise ValueError(f"The scales live on {scale.device}, the weight on {weight.device}")
    if not scale.dtype.is_floating_point:
        # Integer bytes read as a scale would decode the weight by their bit pattern instead.
        raise TypeError(f"The scales must be floating point, got {scale.dtype}")
    packed = weight.dtype == torch.int8
    if not packed and weight.dtype != torch.float8_e4m3fn:
        raise TypeError(f"Expected a packed int8 FP4 or a float8_e4m3fn weight, got {weight.dtype}")
    columns = weight.shape[1] * (2 if packed else 1)
    if columns == 0:
        return torch.empty((weight.shape[0], 0), dtype=dtype, device=weight.device)
    row_block = 1 if packed or rowwise else _SCALE_ROWS
    expected = ((weight.shape[0] + row_block - 1) // row_block, (columns + _SCALE_COLUMNS - 1) // _SCALE_COLUMNS)
    if tuple(scale.shape) != expected:
        raise ValueError(f"Scale shape {tuple(scale.shape)} does not cover the {expected} blocks of the weight")
    device = weight.device
    output = torch.empty((weight.shape[0], columns), dtype=dtype, device=device)
    column_blocks = torch.arange(columns, device=device) // _SCALE_COLUMNS
    values = torch.tensor(_FP4_VALUES, dtype=torch.float32, device=device) if packed else None
    row_step = max(1, _MAX_TEMPORARY_ELEMENTS // columns)
    for begin in range(0, weight.shape[0], row_step):
        end = min(weight.shape[0], begin + row_step)
        if values is not None:
            packed_rows = weight[begin:end].contiguous().view(torch.uint8)
            decoded = torch.empty((end - begin, columns), dtype=torch.float32, device=device)
            decoded[:, 0::2] = values[(packed_rows & 15).long()]
            decoded[:, 1::2] = values[(packed_rows >> 4).long()]
        else:
            decoded = weight[begin:end].float()
        # Gather in FP32: indexing an E8M0 tensor is not implemented everywhere.
        first_block = begin // row_block
        grid = scale[first_block : (end + row_block - 1) // row_block].float()
        row_blocks = torch.arange(begin, end, device=device) // row_block - first_block
        output[begin:end].copy_(decoded * grid[row_blocks[:, None], column_blocks])
    return output
