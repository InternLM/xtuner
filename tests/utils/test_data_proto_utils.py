"""Tests for padded/packed sequence conversion utilities.

TestConvertPaddedAndPacked:
    test_left_padding_with_zero_length_sequences
    test_left_padding_all_zero_length_sequences
    test_roundtrip_right_and_left_padding_with_extra_dims
    test_empty_batch_and_invalid_padding_side
"""

import pytest
import torch

from xtuner.v1.data_proto.utils import convert_packed_to_padded, convert_padded_to_packed


class TestConvertPaddedAndPacked:
    """Public behavior tests for convert_padded_to_packed and
    convert_packed_to_padded."""

    @pytest.mark.parametrize("as_tensor", [False, True])
    def test_left_padding_with_zero_length_sequences(self, as_tensor: bool) -> None:
        # Left-padded batches containing zero-length sequences must pack/unpack without slicing full rows or crashing.
        padded = torch.tensor(
            [
                [-1, -1, 10, 11],
                [-1, -1, -1, -1],
                [-1, -1, -1, 20],
            ],
            dtype=torch.long,
        )
        num_tokens: list[int] | torch.Tensor = torch.tensor([2, 0, 1]) if as_tensor else [2, 0, 1]

        packed = convert_padded_to_packed(padded, num_tokens, padding_side="left")
        assert packed.shape == (1, 3)
        assert torch.equal(packed, torch.tensor([[10, 11, 20]], dtype=torch.long))

        repacked = convert_packed_to_padded(packed, num_tokens, padding_value=-1, padding_side="left")
        expected = torch.tensor(
            [
                [10, 11],
                [-1, -1],
                [-1, 20],
            ],
            dtype=torch.long,
        )
        assert torch.equal(repacked, expected)

    def test_left_padding_all_zero_length_sequences(self) -> None:
        # Left-padded batches where every sequence has length zero must produce empty packed/padded tensors.
        padded = torch.full((2, 3), -1, dtype=torch.long)
        packed = convert_padded_to_packed(padded, [0, 0], padding_side="left")
        assert packed.shape == (1, 0)
        assert packed.dtype == padded.dtype

        repacked = convert_packed_to_padded(packed, [0, 0], padding_value=-1, padding_side="left")
        assert repacked.shape == (2, 0)
        assert repacked.dtype == padded.dtype

    @pytest.mark.parametrize("padding_side", ["right", "left"])
    def test_roundtrip_right_and_left_padding_with_extra_dims(self, padding_side: str) -> None:
        # 3D tensors with trailing feature dimensions must roundtrip for both right and left padding.
        packed = torch.arange(1, 7, dtype=torch.float32).reshape(1, 3, 2)
        num_tokens = [2, 0, 1]

        padded = convert_packed_to_padded(packed, num_tokens, padding_value=0.0, padding_side=padding_side)
        assert padded.shape == (3, 2, 2)

        recovered = convert_padded_to_packed(padded, num_tokens, padding_side=padding_side)
        assert torch.equal(recovered, packed)

    @pytest.mark.parametrize("padding_side", ["right", "left"])
    def test_empty_batch_and_invalid_padding_side(self, padding_side: str) -> None:
        # Empty batches must return empty tensors preserving trailing dims, and invalid padding_side must raise ValueError.
        empty_padded = torch.empty((0, 4, 3), dtype=torch.float32)
        empty_packed = convert_padded_to_packed(empty_padded, [], padding_side=padding_side)
        assert empty_packed.shape == (1, 0, 3)

        restored = convert_packed_to_padded(empty_packed, [], padding_value=-1.0, padding_side=padding_side)
        assert restored.shape == (0, 0, 3)

        with pytest.raises(ValueError, match="Invalid padding_side"):
            convert_padded_to_packed(empty_padded, [], padding_side="center")
        with pytest.raises(ValueError, match="Invalid padding_side"):
            convert_packed_to_padded(empty_packed, [], padding_value=0.0, padding_side="center")
