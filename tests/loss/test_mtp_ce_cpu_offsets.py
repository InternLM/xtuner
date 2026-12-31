"""MTP loss builds must agree on CPU boundaries and `like=` inputs.

Covered behavior:
- test_mtp_like_build_matches_explicit_seq_ctx_build: MTPLossConfig 的 like= 与显式 seq_ctx 一致
- test_mtp_e2e_like_build_matches_explicit_seq_ctx_build: MTPE2ETVLossConfig 的 like= 与显式 seq_ctx 一致
- test_mtp_ce_build_matches_gpu_boundaries_and_uses_key_layout: CPU offsets 与 GPU 边界一致（GPU）
"""

import pytest
import torch

from xtuner.v1.data_proto import SequenceContext
from xtuner.v1.loss.mtp_loss import MTPE2ETVLossConfig, MTPLossConfig


def test_mtp_like_build_matches_explicit_seq_ctx_build():
    # 行为：like=seq_ctx 与 data 内显式 seq_ctx 的构建结果一致（标签滚动、边界与设备）。
    seq_ctx = SequenceContext.from_input_ids((torch.zeros(1, 5, dtype=torch.long),), device="cpu")
    labels = torch.tensor([[-100, 1, 2, 3, 4]])
    config = MTPLossConfig(mtp_depth=1)

    by_like = config.build({"shifted_labels": labels}, like=seq_ctx)
    explicit = config.build({"shifted_labels": labels, "seq_ctx": seq_ctx}, device="cpu")

    assert by_like is not None and explicit is not None
    assert by_like.loss_kwargs.shifted_labels.device.type == "cpu"
    torch.testing.assert_close(by_like.loss_kwargs.shifted_labels, explicit.loss_kwargs.shifted_labels)
    torch.testing.assert_close(by_like.loss_kwargs.loss_weight, explicit.loss_kwargs.loss_weight)


def test_mtp_e2e_like_build_matches_explicit_seq_ctx_build():
    # 行为：MTPE2E 的 like= 与 data 内显式 seq_ctx 构建结果一致。
    seq_ctx = SequenceContext.from_input_ids((torch.zeros(1, 4, dtype=torch.long),), device="cpu")
    labels = torch.tensor([[-100, 1, 2, 3]])
    config = MTPE2ETVLossConfig(num_steps=2, chunk_size=2)

    by_like = config.build({"shifted_labels": labels}, like=seq_ctx)
    explicit = config.build({"shifted_labels": labels, "seq_ctx": seq_ctx}, device="cpu")

    assert by_like is not None and explicit is not None
    assert by_like.loss_kwargs.shifted_labels.device.type == "cpu"
    torch.testing.assert_close(by_like.loss_kwargs.shifted_labels, explicit.loss_kwargs.shifted_labels)
    torch.testing.assert_close(by_like.loss_kwargs.loss_weight, explicit.loss_kwargs.loss_weight)
    assert by_like.loss_kwargs.sp_mesh is None and explicit.loss_kwargs.sp_mesh is None


@pytest.mark.gpu
@pytest.mark.parametrize("depth", [1, 7])
def test_mtp_ce_build_matches_gpu_boundaries_and_uses_key_layout(depth: int):
    seq_ctx = SequenceContext.from_input_ids(
        tuple(torch.zeros(1, length, dtype=torch.long) for length in (3, 5, 7)), device="cpu"
    ).to("cuda")
    labels = torch.arange(15, device="cuda")[None, :]
    config = MTPLossConfig(mtp_depth=depth)

    with_cpu_offsets = config.build({"seq_ctx": seq_ctx, "shifted_labels": labels})
    gpu_reference = config.build({"seq_ctx": seq_ctx.copy(cu_seq_lens_q_cpu=None), "shifted_labels": labels})
    assert with_cpu_offsets is not None and gpu_reference is not None
    torch.testing.assert_close(
        with_cpu_offsets.loss_kwargs.shifted_labels,
        gpu_reference.loss_kwargs.shifted_labels,
        atol=0,
        rtol=0,
    )

    # MTP must still follow key boundaries when they differ from query boundaries.
    different_k = seq_ctx.copy(cu_seq_lens_k=torch.tensor([0, 4, 15], dtype=torch.int32, device="cuda"))
    with_cpu_offsets = config.build({"seq_ctx": different_k, "shifted_labels": labels})
    gpu_reference = config.build({"seq_ctx": different_k.copy(cu_seq_lens_q_cpu=None), "shifted_labels": labels})
    assert with_cpu_offsets is not None and gpu_reference is not None
    torch.testing.assert_close(
        with_cpu_offsets.loss_kwargs.shifted_labels,
        gpu_reference.loss_kwargs.shifted_labels,
        atol=0,
        rtol=0,
    )
