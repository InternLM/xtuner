# Copyright (c) OpenMMLab. All rights reserved.
"""DeepSeek-V4.1 rope: frequency-only YaRN angles and adjacent-pair rotation of
the tail channels."""

import math

import torch

from xtuner.v1.module.rope import RopeParametersConfig


def rope_angles(
    positions: torch.Tensor, *, dim: int, theta: float, scaling: RopeParametersConfig | None = None
) -> torch.Tensor:
    """Build FP32 phase angles for an adjacent-pair rotation of ``dim``
    channels.

    Args:
        positions (torch.Tensor): Integer tensor of shape ``[...]``.
        dim (int): Number of rotated channels; the last ``dim`` channels of a vector are rotated
            as ``dim // 2`` adjacent pairs.
        theta (float): Rotation base.
        scaling (RopeParametersConfig | None): The rope parameters. A ``"yarn"`` type adjusts the
            frequencies (``factor``, ``beta_fast``, ``beta_slow``,
            ``original_max_position_embeddings``); no factor multiplies the attention logits. Any
            other type than ``"default"`` is rejected by :class:`~xtuner.v1.module.attention.csa2.config.CSA2Config`.

    Returns:
        torch.Tensor: FP32 angles of shape ``[..., dim // 2]``.
    """
    device = positions.device
    frequencies = 1.0 / (theta ** (torch.arange(0, dim, 2, device=device, dtype=torch.float32) / dim))
    if scaling is not None and scaling.rope_type == "yarn" and scaling.factor is not None:
        factor = float(scaling.factor)
        original_length = int(scaling.original_max_position_embeddings or 0)
        if original_length > 0:
            beta_fast = float(scaling.beta_fast if scaling.beta_fast is not None else 32)
            beta_slow = float(scaling.beta_slow if scaling.beta_slow is not None else 1)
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


def rope_cos_sin(
    positions: torch.Tensor, *, dim: int, theta: float, scaling: RopeParametersConfig | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Precompute the FP32 ``(cos, sin)`` of the tail rotation for
    ``positions``.

    Args:
        positions (torch.Tensor): Integer positions of shape ``[...]``.
        dim (int): Number of rotated channels (last channels of a vector).
        theta (float): Rotation base.
        scaling (RopeParametersConfig | None): Optional YaRN frequency parameters.

    Returns:
        tuple[torch.Tensor, torch.Tensor]: FP32 ``cos`` and ``sin`` of shape
        ``[..., dim // 2]``.
    """
    angles = rope_angles(positions, dim=dim, theta=theta, scaling=scaling)
    # Store the real/imaginary views of the exact ``torch.polar`` unit phasor so the rotation
    # keeps ``apply_tail_rope``'s complex-multiply rounding on every path.
    phasor = torch.polar(torch.ones_like(angles), angles)
    return phasor.real, phasor.imag


def _apply_tail_rope_cos_sin_torch(
    values: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    *,
    inverse: bool = False,
    inplace: bool = False,
) -> torch.Tensor:
    rotary_dim = cos.shape[-1] * 2
    pairs = torch.view_as_complex(values[..., -rotary_dim:].float().unflatten(-1, (-1, 2)).contiguous())
    frequencies = torch.complex(cos, sin)
    if values.ndim == 4:
        frequencies = frequencies.unsqueeze(2)
    if inverse:
        frequencies = frequencies.conj()
    rotated = torch.view_as_real(pairs * frequencies).flatten(-2).to(values.dtype)
    if inplace:
        values[..., -rotary_dim:] = rotated
        return values
    output = values.clone(memory_format=torch.contiguous_format)
    output[..., -rotary_dim:] = rotated
    return output


def apply_tail_rope_cos_sin(
    values: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    *,
    inverse: bool = False,
    inplace: bool = False,
) -> torch.Tensor:
    """Rotate the last ``2 * cos.shape[-1]`` channels using precomputed
    cos/sin.

    Args:
        values (torch.Tensor): Tensor of shape ``[batch, sequence, channels]`` or
            ``[batch, sequence, heads, channels]``.
        cos (torch.Tensor): FP32 cosines of shape ``[batch, sequence, rotary_pairs]``.
        sin (torch.Tensor): FP32 sines of the same shape.
        inverse (bool): Conjugate the rotation, for the attention output.
        inplace (bool): Rotate only the tail channels of ``values`` in place and return
            ``values``, avoiding a full-tensor clone. Only safe when the caller owns ``values``
            exclusively; tensors saved by another op for its backward (the attention output
            ``attended``) must use the out-of-place path instead.

    Returns:
        torch.Tensor: Tensor with the shape and dtype of ``values``; ``values`` itself when
        ``inplace`` is set, an independent tensor otherwise.
    """
    return _apply_tail_rope_cos_sin_torch(values, cos, sin, inverse=inverse, inplace=inplace)
