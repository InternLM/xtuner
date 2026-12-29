# Copyright (c) OpenMMLab. All rights reserved.
"""DeepSeek-V4.1 rotary angles and tail-channel rotation, against hand-written
formulas."""

import math

import pytest
import torch

from xtuner.v1.module.attention.csa2.config import DEFAULT_ROPE_SCALING
from xtuner.v1.module.attention.csa2.rope import apply_tail_rope, apply_tail_rope_cos_sin, rope_angles, rope_cos_sin
from xtuner.v1.module.rope import RopeParametersConfig


YARN = {"factor": 16, "beta_fast": 32, "beta_slow": 1, "original_max_position_embeddings": 65536}


def _expected_angles(positions: torch.Tensor, dim: int, theta: float, scaling: dict | None) -> torch.Tensor:
    frequencies = []
    for pair in range(dim // 2):
        frequency = theta ** (-2 * pair / dim)
        if scaling:
            low = max(
                math.floor(
                    dim
                    * math.log(scaling["original_max_position_embeddings"] / (scaling["beta_fast"] * 2 * math.pi))
                    / (2 * math.log(theta))
                ),
                0,
            )
            high = min(
                math.ceil(
                    dim
                    * math.log(scaling["original_max_position_embeddings"] / (scaling["beta_slow"] * 2 * math.pi))
                    / (2 * math.log(theta))
                ),
                dim - 1,
            )
            ramp = min(max((pair - low) / max(high - low, 1e-3), 0.0), 1.0)
            frequency = frequency / scaling["factor"] * ramp + frequency * (1 - ramp)
        frequencies.append(frequency)
    return torch.tensor(positions.tolist())[:, :, None] * torch.tensor(frequencies)[None, None, :]


def test_unscaled_angles_are_position_times_frequency():
    positions = torch.tensor([[0, 1, 5, 17]])
    angles = rope_angles(positions, dim=8, theta=10000.0)
    assert angles.dtype == torch.float32
    torch.testing.assert_close(angles, _expected_angles(positions, 8, 10000.0, None), rtol=0, atol=0)


def test_yarn_changes_only_the_frequencies():
    positions = torch.tensor([[0, 3, 40]])
    scaling = RopeParametersConfig(**DEFAULT_ROPE_SCALING)
    assert scaling.rope_type == "yarn"
    angles = rope_angles(positions, dim=64, theta=10000.0, scaling=scaling)
    torch.testing.assert_close(angles, _expected_angles(positions, 64, 10000.0, YARN), rtol=1e-6, atol=0)
    # Only the frequencies change: the ratio to the unscaled angle at another position is
    # ``position * scale``. The high frequencies (small pair index, short waves) are left alone;
    # the lower the frequency, the closer the scale gets to 1 / factor.
    unscaled = rope_angles(torch.tensor([[1]]), dim=64, theta=10000.0)
    ratios = angles[0, 1] / unscaled[0, 0]
    assert torch.allclose(ratios[0], torch.tensor(3.0))
    # 3 * f divided by f carries float32 noise, so compare with a tolerance.
    assert bool((ratios[1:] <= ratios[:-1] + 1e-5).all()) and bool((ratios[1:] < ratios[:-1] - 1e-4).any())
    assert float(ratios[-1]) > 3.0 / 16 and float(ratios[-1]) < 3.0


def test_only_the_tail_channels_rotate_as_adjacent_pairs():
    torch.manual_seed(0)
    values = torch.randn(1, 6, 2, 12)
    angles = rope_angles(torch.arange(6).view(1, 6), dim=8, theta=10000.0)
    rotated = apply_tail_rope(values, angles)
    torch.testing.assert_close(rotated[..., :4], values[..., :4], rtol=0, atol=0)
    for pair in range(4):
        real = values[..., 4 + 2 * pair]
        imaginary = values[..., 5 + 2 * pair]
        expected_real = (
            real * torch.cos(angles[..., pair])[:, :, None] - imaginary * torch.sin(angles[..., pair])[:, :, None]
        )
        expected_imaginary = (
            real * torch.sin(angles[..., pair])[:, :, None] + imaginary * torch.cos(angles[..., pair])[:, :, None]
        )
        torch.testing.assert_close(rotated[..., 4 + 2 * pair], expected_real, rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(rotated[..., 5 + 2 * pair], expected_imaginary, rtol=1e-5, atol=1e-6)


def test_zero_position_is_identity_and_inverse_undoes_the_rotation():
    torch.manual_seed(0)
    values = torch.randn(1, 5, 3, 12)
    angles = rope_angles(torch.zeros(1, 5, dtype=torch.long), dim=8, theta=10000.0)
    torch.testing.assert_close(apply_tail_rope(values, angles), values, rtol=0, atol=0)
    angles = rope_angles(torch.arange(5).view(1, 5), dim=8, theta=10000.0)
    restored = apply_tail_rope(apply_tail_rope(values, angles), angles, inverse=True)
    torch.testing.assert_close(restored, values, rtol=1e-5, atol=1e-6)


def test_rotation_writes_new_storage():
    values = torch.randn(1, 4, 12)
    angles = rope_angles(torch.arange(4).view(1, 4), dim=8, theta=10000.0)
    rotated = apply_tail_rope(values, angles)
    assert rotated.data_ptr() != values.data_ptr()
    assert torch.equal(values[..., :4], rotated[..., :4])


@pytest.mark.parametrize("head_dim,rotary_dim", [(512, 64), (8, 4)])
def test_three_dimensional_and_head_major_inputs_agree(head_dim, rotary_dim):
    torch.manual_seed(1)
    flat = torch.randn(1, 4, head_dim)
    angles = rope_angles(torch.arange(4).view(1, 4), dim=rotary_dim, theta=10000.0)
    from_flat = apply_tail_rope(flat, angles)
    from_heads = apply_tail_rope(flat.unsqueeze(2), angles)
    torch.testing.assert_close(from_heads[:, :, 0], from_flat, rtol=0, atol=0)


def test_the_default_rope_type_leaves_the_frequencies_alone():
    positions = torch.tensor([[0, 3, 40]])
    scaling = RopeParametersConfig(rope_type="default", factor=16, original_max_position_embeddings=65536)
    angles = rope_angles(positions, dim=64, theta=10000.0, scaling=scaling)
    # The same function without scaling: the ``default`` type must not touch a single bit.
    torch.testing.assert_close(angles, rope_angles(positions, dim=64, theta=10000.0), rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("inverse", [False, True])
@pytest.mark.parametrize("use_yarn", [False, True])
def test_rope_cos_sin_matches_apply_tail_rope_bitwise_and_inplace(dtype, inverse, use_yarn):
    torch.manual_seed(42)
    positions = torch.tensor([[0, 1, 7, 19, 1024, 65537]], dtype=torch.long)
    scaling = RopeParametersConfig(**DEFAULT_ROPE_SCALING) if use_yarn else None
    theta = 160000.0 if use_yarn else 10000.0
    angles = rope_angles(positions, dim=64, theta=theta, scaling=scaling)
    cos, sin = rope_cos_sin(positions, dim=64, theta=theta, scaling=scaling)
    for shape in ((1, 6, 128), (1, 6, 4, 128)):
        values = torch.randn(shape, dtype=dtype)
        ref = apply_tail_rope(values, angles, inverse=inverse)
        out_of_place = apply_tail_rope_cos_sin(values, cos, sin, inverse=inverse, inplace=False)
        assert out_of_place.data_ptr() != values.data_ptr()
        assert torch.equal(out_of_place, ref)
        cloned = values.clone()
        ptr_before = cloned.data_ptr()
        in_place = apply_tail_rope_cos_sin(cloned, cos, sin, inverse=inverse, inplace=True)
        assert in_place.data_ptr() == ptr_before
        assert torch.equal(in_place, ref)
