"""Modality IDs and SP round-trips for packed sequence contexts.

Covered behavior:
- TestSequenceContextPacking (module-level tests)
    - test_cat_keeps_text_and_padding_offsets: 混合 pack 的文本/padding 模态补 0
    - test_cat_then_split_keeps_odd_length_modality_alignment: 奇数长度 SP 切分的模态对齐
    - test_split_records_global_seq_len_and_copy_preserves_it: split 记录并透传全长
    - test_split_with_size_one_mesh_is_true_noop: sp_size=1 的 split 零克隆 no-op
    - test_gather_sequence_trims_to_global_seq_len_without_sp: 无 SP 裁剪尾部 padding
    - test_gather_sequence_rejects_short_tensor: 短于全长的张量直接报错
- TestSequenceContextSP
    - test_sp2_odd_length_gather_sequence_2d_and_3d: 真实 SP=2 下 2D/3D 张量 bit-identical 拼回
"""

from unittest.mock import Mock

import pytest
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.testing._internal.common_distributed import DistributedTestBase

from xtuner.v1.data_proto import SequenceContext
from xtuner.v1.utils.test_utils import init_data_mesh


def make_context(length, token_types=None, padding=0):
    ctx = SequenceContext.from_input_ids((torch.arange(length).view(1, -1),), device="cpu")
    if token_types is not None:
        ctx.mm_token_type_ids = torch.tensor([token_types], dtype=torch.long)
    ctx.num_padding = padding
    return ctx


@pytest.mark.parametrize("order", [(0, 1, 2), (1, 0, 2)])
def test_cat_keeps_text_and_padding_offsets(order):
    contexts = [make_context(4, [0, 1, 1, 0]), make_context(3), make_context(2, padding=2)]
    contexts[0].pixel_values = torch.ones(8, 3)
    expected_segments = [torch.tensor([[0, 1, 1, 0]]), torch.zeros(1, 3), torch.zeros(1, 2)]

    packed = SequenceContext.cat([contexts[i] for i in order])

    expected = torch.cat([expected_segments[i] for i in order], dim=1).long()
    assert torch.equal(packed.mm_token_type_ids, expected)
    assert packed.mm_token_type_ids.shape == packed.input_ids.shape == (1, 9)
    assert packed.num_padding == 2
    assert packed.mask.tolist() == [[True] * 7 + [False] * 2]
    assert contexts[1].mm_token_type_ids is None
    assert contexts[2].mm_token_type_ids is None


@pytest.mark.parametrize("rank", [0, 1])
def test_cat_then_split_keeps_odd_length_modality_alignment(rank, monkeypatch):
    # Exercise real pad/split tensor operations with mesh metadata only; no collectives.
    monkeypatch.setattr("xtuner.v1.data_proto.utils.dist.get_rank", lambda group: rank)
    mesh = Mock()
    mesh.size.return_value = 2
    mesh.get_local_rank.return_value = rank
    packed = SequenceContext.cat([make_context(4, [0, 1, 1, 0]), make_context(3), make_context(2, padding=2)])

    shard = packed.split(mesh)

    expected = torch.tensor([[0, 1, 1, 0, 0, 0, 0, 0, 0, 0]])[:, rank * 5 : (rank + 1) * 5]
    assert shard.mm_token_type_ids.shape == shard.input_ids.shape == (1, 5)
    assert torch.equal(shard.mm_token_type_ids, expected)


def test_cat_preserves_image_video_order():
    images = [make_context(3, [0, 1, 0]), make_context(4, [0, 1, 1, 0])]
    videos = [make_context(4, [0, 2, 2, 0]), make_context(5, [0, 2, 2, 2, 0])]
    for index, image in enumerate(images):
        image.pixel_values = torch.full((4 * (index + 1), 3), 10.0 + index)
        image.image_grid_thw = torch.tensor([[1, 2, 2 * (index + 1)]])
    for index, video in enumerate(videos):
        video.pixel_values_videos = torch.full((4 * (index + 2), 3), 20.0 + index)
        video.video_grid_thw = torch.tensor([[index + 2, 2, 2]])
    packed = SequenceContext.cat([images[1], videos[0], make_context(2), images[0], videos[1]])

    assert packed.mm_token_type_ids.tolist() == [[0, 1, 1, 0, 0, 2, 2, 0, 0, 0, 0, 1, 0, 0, 2, 2, 2, 0]]
    torch.testing.assert_close(packed.pixel_values, torch.cat([image.pixel_values for image in images[::-1]]))
    torch.testing.assert_close(packed.image_grid_thw, torch.cat([image.image_grid_thw for image in images[::-1]]))
    torch.testing.assert_close(packed.pixel_values_videos, torch.cat([video.pixel_values_videos for video in videos]))
    torch.testing.assert_close(packed.video_grid_thw, torch.cat([video.video_grid_thw for video in videos]))


def test_cat_reuses_single_source_media_bitwise_unchanged():
    # 单来源 merge 复用源张量（与 #2239 的 collator 契约一致）：同一存储、
    # cat 后源保持 bitwise 不变（下游只读约定）；grid 同样复用。
    image = make_context(3, [0, 1, 0])
    image.pixel_values = torch.randn(4, 3)
    image.image_grid_thw = torch.tensor([[1, 2, 2]])
    before = image.pixel_values.clone()

    packed = SequenceContext.cat([image])

    assert packed.pixel_values is image.pixel_values
    assert packed.image_grid_thw is image.image_grid_thw
    assert torch.equal(image.pixel_values, before)


def test_cat_reuses_single_source_video_media():
    video = make_context(4, [0, 2, 2, 0])
    video.pixel_values_videos = torch.randn(6, 3)
    video.video_grid_thw = torch.tensor([[2, 2, 2]])

    packed = SequenceContext.cat([video])

    assert packed.pixel_values_videos is video.pixel_values_videos
    assert packed.video_grid_thw is video.video_grid_thw


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_cat_preserves_modality_dtype_device_and_inputs(dtype: torch.dtype) -> None:
    image = make_context(3, [0, 1, 0])
    image.mm_token_type_ids = image.mm_token_type_ids.to(dtype)
    original = image.mm_token_type_ids.clone()
    text = make_context(2)
    packed = SequenceContext.cat([text, image])

    assert packed.mm_token_type_ids.dtype == dtype
    assert packed.mm_token_type_ids.device == image.mm_token_type_ids.device
    torch.testing.assert_close(image.mm_token_type_ids, original)
    assert text.mm_token_type_ids is None


def test_cat_without_modality_ids_retains_existing_behavior():
    # Other multimodal models do not use GLM's modality IDs.
    image = make_context(3)
    image.pixel_values = torch.ones(4, 3)
    packed = SequenceContext.cat([image, make_context(2)])
    assert packed.mm_token_type_ids is None
    assert packed.input_ids.shape == (1, 5)


def test_cat_supports_inputs_embeds_without_input_ids():
    image = make_context(3, [0, 1, 0]).copy(input_ids=None, inputs_embeds=torch.zeros(1, 3, 4))
    text = make_context(2).copy(input_ids=None, inputs_embeds=torch.zeros(1, 2, 4))
    packed = SequenceContext.cat([image, text])
    assert packed.input_ids is None
    assert packed.inputs_embeds.shape == (1, 5, 4)
    assert packed.mm_token_type_ids.tolist() == [[0, 1, 0, 0, 0]]


def test_cat_rejects_mismatched_modality_length():
    with pytest.raises(ValueError, match="does not match token shape"):
        SequenceContext.cat([make_context(4, [0, 1, 0])])


@pytest.mark.parametrize("media_field", ["pixel_values", "pixel_values_videos"])
def test_cat_does_not_silently_fill_missing_visual_modality_ids(media_field):
    visual = make_context(3)
    setattr(visual, media_field, torch.ones(4, 3))
    with pytest.raises(ValueError, match="visual sequence without mm_token_type_ids"):
        SequenceContext.cat([make_context(2, [0, 0]), visual])


@pytest.mark.parametrize("rank", [0, 1])
def test_split_records_global_seq_len_and_copy_preserves_it(rank, monkeypatch):
    # 行为：SP split 记录切分前全长，copy() 透传；split 后仍能按原始长度裁剪。
    monkeypatch.setattr("xtuner.v1.data_proto.utils.dist.get_rank", lambda group: rank)
    mesh = Mock()
    mesh.size.return_value = 2
    mesh.get_local_rank.return_value = rank
    packed = make_context(9)

    shard = packed.split(mesh)

    assert shard.global_seq_len == 9
    assert shard.copy().global_seq_len == 9
    assert shard.sp_mesh is mesh


def test_gather_sequence_trims_to_global_seq_len_without_sp():
    # 行为：无 SP 时 gather_sequence 零通信，仅裁掉超出原始全长的尾部 padding。
    ctx = make_context(5)
    ctx.split(None)
    assert ctx.global_seq_len == 5

    gathered = ctx.gather_sequence(torch.arange(8, dtype=torch.float32).view(1, -1))

    assert gathered.tolist() == [[0.0, 1.0, 2.0, 3.0, 4.0]]
    assert ctx.copy().global_seq_len == 5


def test_gather_sequence_keeps_tensor_that_already_matches_global_length():
    # 行为：本地张量未带 SP padding 时 gather_sequence 原样返回。
    ctx = make_context(5)
    ctx.split(None)
    local = torch.arange(5, dtype=torch.float32).view(1, -1)

    assert ctx.gather_sequence(local) is local


def test_split_with_size_one_mesh_is_true_noop():
    # 行为：sp_size=1 的 split 不克隆任何张量，仅记录 mesh 与全长。
    ctx = make_context(5)
    input_ids = ctx.input_ids
    cu_seq_lens = ctx.cu_seq_lens_q
    position_ids = ctx.position_ids
    mesh = Mock()
    mesh.size.return_value = 1

    result = ctx.split(mesh)

    assert result is ctx
    assert ctx.input_ids is input_ids
    assert ctx.cu_seq_lens_q is cu_seq_lens
    assert ctx.position_ids is position_ids
    assert ctx.sequence_parallel_mesh is mesh
    assert ctx.sp_rank == 0
    assert ctx.global_seq_len == 5


def test_gather_sequence_rejects_short_tensor():
    # 行为：gathered 张量短于 global_seq_len 说明上下文错配，必须报错而非静默返回。
    ctx = make_context(5)
    ctx.split(None)

    with pytest.raises(ValueError, match="shorter than global_seq_len"):
        ctx.gather_sequence(torch.zeros(1, 4))


class TestSequenceContextSP(DistributedTestBase):
    """真实 SP=2 下的 split/gather 往返（含奇数长度与 2D/3D 张量）。"""

    def test_sp2_odd_length_gather_sequence_2d_and_3d(self):
        # 行为：S=17 经 SP=2 切分后，2D (B,S) 与 3D (B,S,K) 张量都 bit-identical 拼回并裁掉 SP padding。
        device = "cuda"
        pg = self.create_pg(device)
        if self.world_size < 2:
            raise pytest.skip("SP parity tests need sp >= 2")
        mesh = init_data_mesh(device, self.world_size)["sp"]
        rank = dist.get_rank()
        seq_len = 17
        local_seq_len = 9

        ids = torch.arange(seq_len, dtype=torch.long, device=device).view(1, seq_len)
        ctx = SequenceContext.from_input_ids((ids,), device=device)
        split_ctx = ctx.split(mesh)

        assert split_ctx.input_ids.shape == (1, local_seq_len)
        assert split_ctx.cu_seq_lens_q.tolist() == [0, 17, 18]
        assert split_ctx.global_seq_len == 17
        copied = split_ctx.copy()
        assert copied.global_seq_len == 17
        assert copied.sp_mesh is mesh

        original_2d = torch.arange(seq_len, dtype=torch.float32, device=device).view(1, seq_len)
        local_2d = F.pad(original_2d, (0, 1))[:, rank * local_seq_len : (rank + 1) * local_seq_len].contiguous()
        assert torch.equal(split_ctx.gather_sequence(local_2d), original_2d)

        original_3d = torch.arange(seq_len * 8, dtype=torch.float32, device=device).view(1, seq_len, 8)
        local_3d = F.pad(original_3d, (0, 0, 0, 1))[
            :, rank * local_seq_len : (rank + 1) * local_seq_len, :
        ].contiguous()
        assert torch.equal(split_ctx.gather_sequence(local_3d), original_3d)

        with pytest.raises(ValueError, match="shorter than global_seq_len"):
            split_ctx.gather_sequence(local_2d[:, :8])
        dist.destroy_process_group(pg)

    @property
    def world_size(self) -> int:
        return 2
