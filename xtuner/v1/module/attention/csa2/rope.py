# Copyright (c) OpenMMLab. All rights reserved.
"""DeepSeek-V4.1 rope: frequency-only YaRN angles and adjacent-pair rotation of
the tail channels."""

import math

import torch


def rope_angles(positions: torch.Tensor, *, dim: int, theta: float, scaling: dict | None = None) -> torch.Tensor:
    """Build FP32 phase angles for an adjacent-pair rotation of ``dim``
    channels.

    Args:
        positions (torch.Tensor): Integer tensor of shape ``[...]``.
        dim (int): Number of rotated channels; the last ``dim`` channels of a vector are rotated
            as ``dim // 2`` adjacent pairs.
        theta (float): Rotation base.
        scaling (dict | None): YaRN parameters (``factor``, ``beta_fast``, ``beta_slow``,
            ``original_max_position_embeddings``). Only the frequencies are adjusted; no factor
            multiplies the attention logits.

    Returns:
        torch.Tensor: FP32 angles of shape ``[..., dim // 2]``.
    """
    device = positions.device
    frequencies = 1.0 / (theta ** (torch.arange(0, dim, 2, device=device, dtype=torch.float32) / dim))
    if scaling:
        factor = float(scaling.get("factor", 1.0))
        original_length = int(scaling.get("original_max_position_embeddings", 0))
        if original_length > 0:
            beta_fast = float(scaling.get("beta_fast", 32))
            beta_slow = float(scaling.get("beta_slow", 1))
            low = max(
                math.floor(dim * math.log(original_length / (beta_fast * 2 * math.pi)) / (2 * math.log(theta))), 0
            )
            high = min(
                math.ceil(dim * math.log(original_length / (beta_slow * 2 * math.pi)) / (2 * math.log(theta))),
                dim - 1,
            )
            ramp = ((torch.arange(dim // 2, device=device, dtype=torch.float32) - low) / max(high - low, 1e-3)).clamp(
                0, 1
            )
            frequencies = frequencies / factor * ramp + frequencies * (1 - ramp)
    return positions.float().unsqueeze(-1) * frequencies


def apply_tail_rope(values: torch.Tensor, angles: torch.Tensor, *, inverse: bool = False) -> torch.Tensor:
    """Rotate the last ``2 * angles.shape[-1]`` channels without changing the
    other channels.

    Args:
        values (torch.Tensor): Tensor of shape ``[batch, sequence, channels]`` or
            ``[batch, sequence, heads, channels]``. The last ``2 * angles.shape[-1]`` channels form
            the adjacent pairs that are rotated.
        angles (torch.Tensor): FP32 angles of shape ``[batch, sequence, rotary_pairs]`` from
            :func:`rope_angles`.
        inverse (bool): Conjugate the rotation, for the attention output.

    Returns:
        torch.Tensor: Tensor with the shape and dtype of ``values``, in independent storage.
    """
    rotary_dim = angles.shape[-1] * 2
    pairs = torch.view_as_complex(values[..., -rotary_dim:].float().unflatten(-1, (-1, 2)).contiguous())
    # Keep the complex-multiply rounding of the reference implementation.
    frequencies = torch.polar(torch.ones_like(angles), angles)
    if values.ndim == 4:
        frequencies = frequencies.unsqueeze(2)
    if inverse:
        frequencies = frequencies.conj()
    rotated = torch.view_as_real(pairs * frequencies).flatten(-2).to(values.dtype)
    output = values.clone(memory_format=torch.contiguous_format)
    output[..., -rotary_dim:] = rotated
    return output
