"""8A Stage 1A SequenceContext 单源字段表、extras 协议与 DeepStackExtra 公开行为测试。

- TestSequenceContextContract
  - test_plain_dict_non_dataclass_supports_vars_roundtrip
  - test_from_broadcast_dict_resets_mesh_and_device_preserving_tensors
  - test_modality_id_frozen_values_and_exports
  - test_extras_get_with_type_check_and_with_extra_immutability
  - test_deepstack_extra_lifecycle_and_split_fail_fast
  - test_deepstack_extra_is_visual_without_slots_dict
  - test_legacy_deepstack_top_level_fields_preserved
- TestSequenceContextLifecycle
  - test_to_keeps_media_on_cpu_and_moves_eager_and_extras
  - test_to_keeps_media_grids_on_cpu_and_cat_copy_preserve
  - test_to_npu_policy_keeps_cu_seq_lens_on_cpu_with_shared_identity
  - test_to_respects_offload_rollout_routed_experts_and_meta_offsets
  - test_copy_invalidates_raw_caches_only_when_overridden
  - test_copy_and_cat_sync_raw_num_padding_with_num_padding
  - test_data_roundtrips_via_constructor
  - test_split_computes_tail_only_padding_and_sp_metadata_without_mutating_source
  - test_split_delegates_extras_and_deepstack_extra_rejects_sp_gt_one
  - test_split_handles_inputs_embeds_only_context
  - test_cat_and_from_list_merge_extras_via_classmethod
  - test_cat_fills_partial_extras_via_fill_missing_hook
  - test_cat_partial_extras_without_hook_or_mixed_types_still_raise
  - test_cat_concatenates_cu_seq_lens_q_cpu_and_handles_optional_none
  - test_chunk_with_2d_block_table_tensor
  - test_sp_domain_slice_validate_shard_size_and_clear_raw_embeds_cache
- TestVisualExtraTeacherStripping
  - test_pack_strips_visual_extras_only_for_plain_text_consumer
"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Any, ClassVar, cast

import numpy as np
import pytest
import torch
from torch.distributed.device_mesh import DeviceMesh

from xtuner.v1.data_proto import ContextExtra, DeepStackExtra, ModalityId, SequenceContext
from xtuner.v1.data_proto.rl_data import RolloutState, Status
from xtuner.v1.rl.distillation.trainer_adapter import DistillationTrainerAdapter
from xtuner.v1.rl.trainer.pack import RankPlan
from xtuner.v1.rl.trainer.train_batch import PackSpec, TrainBatch


class _MarkerExtra:
    """测试用最小 ContextExtra 实现：承载一维 token 序列并在 SP 下按 rank 切分。"""

    __slots__ = ("tokens",)

    def __init__(self, tokens: torch.Tensor) -> None:
        self.tokens = tokens

    def to(self, device: torch.device | str) -> _MarkerExtra:
        return type(self)(self.tokens.to(device))

    def split_sp(self, sp_mesh: DeviceMesh, *, pad_len: int) -> _MarkerExtra:
        padded = torch.nn.functional.pad(self.tokens, (0, pad_len), value=-1)
        size, rank = sp_mesh.size(), sp_mesh.get_local_rank()
        shard = padded.shape[-1] // size
        return type(self)(padded[:, rank * shard : (rank + 1) * shard])

    def to_broadcast_payload(self) -> dict[str, Any]:
        return {"tokens": self.tokens}

    @classmethod
    def from_broadcast_payload(cls, payload: Mapping[str, Any]) -> _MarkerExtra:
        return cls(tokens=payload["tokens"])

    @classmethod
    def cat(cls, extras: Sequence[_MarkerExtra], seq_ctxs: Sequence[SequenceContext]) -> _MarkerExtra:
        return cls(tokens=torch.cat([e.tokens for e in extras], dim=-1))


class _FillableExtra:
    """实现可选 fill_missing 与 is_visual=True 的测试用 ContextExtra。"""

    is_visual: ClassVar[bool] = True
    __slots__ = ("tokens",)

    def __init__(self, tokens: torch.Tensor) -> None:
        self.tokens = tokens

    def to(self, device: torch.device | str) -> _FillableExtra:
        return type(self)(self.tokens.to(device))

    def split_sp(self, sp_mesh: DeviceMesh, *, pad_len: int) -> _FillableExtra:
        return self

    def to_broadcast_payload(self) -> dict[str, Any]:
        return {"tokens": self.tokens}

    @classmethod
    def from_broadcast_payload(cls, payload: Mapping[str, Any]) -> _FillableExtra:
        return cls(tokens=payload["tokens"])

    @classmethod
    def fill_missing(cls, seq_ctx: SequenceContext, reference: _FillableExtra) -> _FillableExtra:
        assert seq_ctx.input_ids is not None
        return cls(reference.tokens.new_full(seq_ctx.input_ids.shape, -1))

    @classmethod
    def cat(cls, extras: Sequence[_FillableExtra], seq_ctxs: Sequence[SequenceContext]) -> _FillableExtra:
        assert len(extras) == len(seq_ctxs)
        return cls(tokens=torch.cat([e.tokens for e in extras], dim=-1))


class _FakeMesh:
    """仅提供 SequenceContext 切分所需的 size/get_local_rank/get_group 元数据接口。"""

    def __init__(self, size: int, rank: int) -> None:
        self._size = size
        self._rank = rank

    def size(self) -> int:
        return self._size

    def get_local_rank(self) -> int:
        return self._rank

    def get_group(self) -> _FakeMesh:
        return self


def _make_ctx(seq_len: int = 9, num_padding: int = 1, **kwargs: Any) -> SequenceContext:
    ids = cast(torch.LongTensor, torch.arange(seq_len, dtype=torch.long).unsqueeze(0))
    cu = torch.IntTensor([0, seq_len])
    kwargs.setdefault("position_ids", ids.clone())
    return SequenceContext(
        input_ids=ids,
        cu_seq_lens_q=cu,
        cu_seq_lens_k=cu,
        max_length_q=seq_len,
        max_length_k=seq_len,
        num_padding=num_padding,
        **kwargs,
    )


class TestSequenceContextContract:
    """验证 SequenceContext 的容器形态、ModalityId 冻结值与 extras 公开 API 契约。"""

    def test_plain_dict_non_dataclass_supports_vars_roundtrip(self) -> None:
        # 验证非 @dataclass 且具备普通 __dict__，vars() 与 __dict__.update 可无损恢复全部属性
        ctx = _make_ctx(extras={"m": _MarkerExtra(torch.tensor([[7, 8]]))})
        assert not dataclasses.is_dataclass(SequenceContext)
        assert not dataclasses.is_dataclass(ctx)
        assert hasattr(ctx, "__dict__") and vars(ctx) is ctx.__dict__
        assert "__slots__" not in SequenceContext.__dict__

        clone = SequenceContext.from_broadcast_dict(vars(ctx))
        assert clone.input_ids is ctx.input_ids
        assert clone.raw_num_padding == 1
        assert clone.get_extra("m", _MarkerExtra) is ctx.extras["m"]

    def test_from_broadcast_dict_resets_mesh_and_device_preserving_tensors(self) -> None:
        # 验证 from_broadcast_dict 重置本地 mesh/device（默认 None/cpu 或显式指定值），保留张量对象身份且不修改源 fields
        mesh = _FakeMesh(2, 1)
        ctx = _make_ctx(sequence_parallel_mesh=mesh, device="meta")  # type: ignore[arg-type]
        fields = dict(vars(ctx))
        assert fields["sequence_parallel_mesh"] is mesh and fields["device"] == "meta"

        restored = SequenceContext.from_broadcast_dict(fields)
        assert restored is not ctx
        assert restored.sequence_parallel_mesh is None and restored.device == "cpu"
        assert restored.input_ids is ctx.input_ids
        assert restored.cu_seq_lens_q is ctx.cu_seq_lens_q and restored.cu_seq_lens_k is ctx.cu_seq_lens_k
        assert restored.position_ids is ctx.position_ids
        assert fields["sequence_parallel_mesh"] is mesh and fields["device"] == "meta"

        custom_dev = torch.device("cpu")
        bound = SequenceContext.from_broadcast_dict(fields, device=custom_dev, sequence_parallel_mesh=mesh)  # type: ignore[arg-type]
        assert bound.device is custom_dev and bound.sequence_parallel_mesh is mesh
        assert bound.input_ids is ctx.input_ids

    def test_modality_id_frozen_values_and_exports(self) -> None:
        # 验证 ModalityId 冻结 0/1/2/3 整数值（含 AUDIO=3 预留）并从 data_proto 包导出
        assert int(ModalityId.TEXT) == 0
        assert int(ModalityId.IMAGE) == 1
        assert int(ModalityId.VIDEO) == 2
        assert int(ModalityId.AUDIO) == 3
        assert ModalityId.TEXT == 0 and isinstance(ModalityId.AUDIO, int)

    def test_extras_get_with_type_check_and_with_extra_immutability(self) -> None:
        # 验证 get_extra 类型校验与缺失返回 None，with_extra 返回新上下文且不改动原 extras
        extra = _MarkerExtra(torch.tensor([[1, 2]]))
        ctx = _make_ctx()
        assert ctx.extras == {}
        assert ctx.get_extra("m", _MarkerExtra) is None

        ctx2 = ctx.with_extra("m", extra)
        assert ctx.extras == {}
        assert ctx2.get_extra("m", _MarkerExtra) is extra
        assert isinstance(ctx2, ContextExtra) is False  # SequenceContext 本身不冒充 ContextExtra

        ctx2.extras["wrong_type"] = extra
        with pytest.raises(TypeError, match="expected DeepStackExtra"):
            ctx2.get_extra("wrong_type", DeepStackExtra)

    def test_deepstack_extra_lifecycle_and_split_fail_fast(self) -> None:
        # 验证 DeepStackExtra 为普通 __slots__ 非 dataclass 实现，to/cat/广播钩子正确且 SP>1 拒绝切分
        ds = DeepStackExtra(
            visual_embeds=[torch.ones(2, 4), torch.ones(4, 4) * 2], visual_pos_masks=torch.ones(1, 6, dtype=torch.bool)
        )
        assert isinstance(ds, ContextExtra)
        assert not dataclasses.is_dataclass(ds)
        assert not hasattr(ds, "__dict__")

        moved = ds.to("meta")
        assert moved is not ds and moved.visual_embeds[0].device.type == "meta"
        assert moved.visual_pos_masks.device.type == "meta"
        assert ds.visual_embeds[0].device.type == "cpu"

        payload = ds.to_broadcast_payload()
        rebuilt = DeepStackExtra.from_broadcast_payload(payload)
        assert rebuilt.visual_pos_masks is ds.visual_pos_masks
        assert len(rebuilt.visual_embeds) == 2

        merged = DeepStackExtra.cat([ds, ds], [])
        assert merged.visual_embeds[0].shape == (4, 4)
        assert merged.visual_embeds[1].shape == (8, 4)
        assert merged.visual_pos_masks.shape == (1, 12)

        with pytest.raises(ValueError, match="Cannot concatenate empty"):
            DeepStackExtra.cat([], [])
        d2 = DeepStackExtra([torch.ones(1, 4), torch.ones(2, 4)], torch.ones(1, 3, dtype=torch.bool))
        d3 = DeepStackExtra([torch.ones(1, 4), torch.ones(2, 4), torch.ones(3, 4)], torch.ones(1, 6, dtype=torch.bool))
        for mismatched in ([d2, d3], [d3, d2]):
            with pytest.raises(ValueError, match="visual_embeds depth"):
                DeepStackExtra.cat(mismatched, [])

        one_mesh = _FakeMesh(1, 0)
        assert ds.split_sp(one_mesh, pad_len=0) is ds  # type: ignore[arg-type]
        with pytest.raises(RuntimeError, match="post-SP"):
            ds.split_sp(_FakeMesh(2, 0), pad_len=1)  # type: ignore[arg-type]

    def test_deepstack_extra_is_visual_without_slots_dict(self) -> None:
        # 验证 DeepStackExtra.is_visual 为类属性 True，不进入 __slots__ 也不产生 __dict__
        assert DeepStackExtra.is_visual is True
        assert "is_visual" not in DeepStackExtra.__slots__
        ds = DeepStackExtra((torch.ones(1, 4),), torch.ones(1, 2, dtype=torch.bool))
        assert ds.is_visual is True and not hasattr(ds, "__dict__")

    def test_deepstack_top_level_fields_removed(self) -> None:
        # 验证已废弃的顶层 DeepStack 字段不再被 SequenceContext 接受或挂载，统一走 extras["deepstack"]
        import inspect

        params = inspect.signature(SequenceContext.__init__).parameters
        assert "deepstack_visual_embeds" not in params and "visual_pos_masks" not in params
        ctx = _make_ctx()
        assert not hasattr(ctx, "deepstack_visual_embeds") and not hasattr(ctx, "visual_pos_masks")
        assert "deepstack_visual_embeds" not in ctx.data and "visual_pos_masks" not in ctx.data


class TestSequenceContextLifecycle:
    """验证单源字段表驱动下 .to() / .copy() / .data / .split() / .cat() 的一致性与传输策略。"""

    def test_to_keeps_media_on_cpu_and_moves_eager_and_extras(self) -> None:
        # 验证 .to(meta) 原地返回自身、媒体像素留 CPU、序列张量与 extras 按设备移动且身份策略正确
        pixels = torch.randn(8, 3)
        video_pixels = torch.randn(4, 3)
        ctx = _make_ctx(
            pixel_values=pixels,
            pixel_values_videos=video_pixels,
            extras={"m": _MarkerExtra(torch.ones(1, 9, dtype=torch.long))},
        )
        ret = ctx.to(torch.device("meta"))
        assert ret is ctx
        assert ctx.pixel_values is pixels and ctx.pixel_values.device.type == "cpu"
        assert ctx.pixel_values_videos is video_pixels and ctx.pixel_values_videos.device.type == "cpu"
        assert ctx.input_ids is not None and ctx.input_ids.device.type == "meta"
        assert ctx.position_ids is not None and ctx.position_ids.device.type == "meta"
        assert ctx.max_length_q.device.type == "cpu" and ctx.max_length_k.device.type == "cpu"
        assert ctx.extras["m"].tokens.device.type == "meta"  # type: ignore[attr-defined]

    def test_to_keeps_media_grids_on_cpu_and_cat_copy_preserve(self) -> None:
        # 验证 image_grid_thw 与 video_grid_thw 经 .to() 保持 CPU 驻留与对象身份，cat() 走 cat0 且 copy() 透传
        # 示例:
        #   c1(img=[[1,2,2]], vid=[[2,2,2]]) + c2(img=[[1,4,4]], vid=[[3,2,2]])
        #   cat -> img=[[1,2,2],[1,4,4]], vid=[[2,2,2],[3,2,2]] (CPU)
        #   packed.to("meta"/"cuda") -> input_ids 上目标设备，image_grid_thw/video_grid_thw 留 CPU 原对象
        c1 = _make_ctx(
            seq_len=4,
            num_padding=0,
            image_grid_thw=torch.tensor([[1, 2, 2]], dtype=torch.long),
            video_grid_thw=torch.tensor([[2, 2, 2]], dtype=torch.long),
            mm_token_type_ids=torch.tensor([[0, 1, 2, 0]], dtype=torch.long),
        )
        c2 = _make_ctx(
            seq_len=5,
            num_padding=1,
            image_grid_thw=torch.tensor([[1, 4, 4]], dtype=torch.long),
            video_grid_thw=torch.tensor([[3, 2, 2]], dtype=torch.long),
            mm_token_type_ids=torch.tensor([[0, 1, 2, 0, 0]], dtype=torch.long),
        )
        packed = SequenceContext.cat([c1, c2])
        assert packed.image_grid_thw is not None and packed.video_grid_thw is not None
        assert packed.image_grid_thw.tolist() == [[1, 2, 2], [1, 4, 4]]
        assert packed.video_grid_thw.tolist() == [[2, 2, 2], [3, 2, 2]]

        img_grid_ref = packed.image_grid_thw
        vid_grid_ref = packed.video_grid_thw
        copied = packed.copy(num_padding=0)
        assert copied.image_grid_thw is img_grid_ref and copied.video_grid_thw is vid_grid_ref

        target_devices: list[torch.device | str] = [torch.device("meta")]
        if torch.cuda.is_available():
            target_devices.append("cuda")
        for target in target_devices:
            ctx = packed.copy()
            ret = ctx.to(target)
            assert ret is ctx
            expected_dev = torch.device(target).type
            assert ctx.input_ids is not None and ctx.input_ids.device.type == expected_dev
            assert ctx.mm_token_type_ids is not None and ctx.mm_token_type_ids.device.type == expected_dev
            assert ctx.image_grid_thw is img_grid_ref and ctx.image_grid_thw.device.type == "cpu"
            assert ctx.video_grid_thw is vid_grid_ref and ctx.video_grid_thw.device.type == "cpu"

    def test_to_npu_policy_keeps_cu_seq_lens_on_cpu_with_shared_identity(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # 验证 NPU 策略下普通张量搬往目标设备（用 meta 标识区分）而 cu_seq_lens_q/k 留 CPU 且共享引用
        real_to = torch.Tensor.to

        def redirect_npu(self: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
            if args and args[0] == "npu":
                return real_to(self, "meta")
            return real_to(self, *args, **kwargs)

        monkeypatch.setattr(torch.Tensor, "to", redirect_npu)
        ctx = _make_ctx()
        ctx.to("npu")
        assert ctx.input_ids is not None and ctx.input_ids.device.type == "meta"
        assert ctx.cu_seq_lens_q.device.type == "cpu" and ctx.cu_seq_lens_k.device.type == "cpu"
        assert ctx.cu_seq_lens_k is ctx.cu_seq_lens_q
        assert ctx.cu_seq_lens_q_cpu is ctx.cu_seq_lens_q

    def test_to_respects_offload_rollout_routed_experts_and_meta_offsets(self) -> None:
        # 验证 rollout_routed_experts 在 offload 开启时不做 H2D、关闭时正常搬运，CPU 偏移引用保持共享
        routes = torch.zeros(9, 2, dtype=torch.int64)
        ctx = _make_ctx(rollout_routed_experts=routes, offload_rollout_routed_experts=True)
        ctx.to("meta")
        assert ctx.rollout_routed_experts is routes and routes.device.type == "cpu"
        ctx.offload_rollout_routed_experts = False
        ctx.to("meta")
        assert ctx.rollout_routed_experts is not None and ctx.rollout_routed_experts.device.type == "meta"

        cpu_ctx = _make_ctx()
        cpu_ctx.to("cpu")
        assert cpu_ctx.cu_seq_lens_q_cpu is cpu_ctx.cu_seq_lens_q
        assert cpu_ctx.cu_seq_lens_k is cpu_ctx.cu_seq_lens_q

    def test_copy_invalidates_raw_caches_only_when_overridden(self) -> None:
        # 验证 copy 在覆盖 input_ids / inputs_embeds 时使对应 raw 缓存失效，显式传入则保留，extras 浅拷贝隔离
        raw_ids = torch.arange(18).view(1, -1)
        raw_emb = torch.ones(1, 18, 4)
        ctx = _make_ctx(
            raw_input_ids=raw_ids,
            raw_inputs_embeds=raw_emb,
            shard_start=0,
            shard_size=9,
            extras={"m": _MarkerExtra(torch.tensor([[3]]))},
        )
        plain = ctx.copy(num_padding=0)
        assert plain._raw_input_ids is raw_ids and plain._raw_inputs_embeds is raw_emb
        assert plain.extras == ctx.extras and plain.extras is not ctx.extras

        overridden = ctx.copy(input_ids=torch.ones(1, 9, dtype=torch.long), inputs_embeds=torch.zeros(1, 9, 4))
        assert overridden._raw_input_ids is None and overridden._raw_inputs_embeds is None

        explicit = ctx.copy(input_ids=torch.ones(1, 9, dtype=torch.long), raw_input_ids=raw_ids)
        assert explicit._raw_input_ids is raw_ids
        explicit.extras["extra_key"] = _MarkerExtra(torch.zeros(1, 1))
        assert "extra_key" not in ctx.extras

        # copy(extras=None) 清空为独立空字典；data["extras"] 返回副本不泄漏内部字典引用
        cleared = ctx.copy(extras=None)
        assert cleared.extras == {} and cleared.extras is not ctx.extras
        exported = ctx.data
        exported["extras"]["injected"] = _MarkerExtra(torch.zeros(1, 1))
        assert "injected" not in ctx.extras and "injected" not in ctx.data["extras"]

    def test_copy_and_cat_sync_raw_num_padding_with_num_padding(self) -> None:
        # 验证非 SP copy 改 num_padding 时同步 raw_num_padding（显式传入除外），cat 由求和后的 num_padding 推导
        ctx = _make_ctx(seq_len=9, num_padding=1)
        assert ctx.raw_num_padding == 1
        assert ctx.copy(num_padding=4).raw_num_padding == 4
        assert ctx.copy(num_padding=4).num_padding == 4
        assert ctx.copy(num_padding=4, raw_num_padding=7).raw_num_padding == 7

        # SP 分片上覆盖局部 num_padding 不应覆写全局 raw_num_padding
        mesh = _FakeMesh(2, 1)
        sp_ctx = _make_ctx(num_padding=2, raw_num_padding=5, sequence_parallel_mesh=mesh)
        assert sp_ctx.copy(num_padding=1).raw_num_padding == 5

        # 模拟 RL TrainBatch._padding_seq_ctx 原地改写 num_padding 后 cat：raw_num_padding 不得用陈旧值累加漂移
        real_seg = _make_ctx(seq_len=4, num_padding=1)
        pad_seg = _make_ctx(seq_len=4, num_padding=4)
        pad_seg.num_padding = 0
        packed = SequenceContext.cat([real_seg, pad_seg])
        assert packed.num_padding == 1 and packed.raw_num_padding == 1

    def test_data_roundtrips_via_constructor(self) -> None:
        # 验证 .data 输出的键全部为合法构造参数，不经 set_sp_mesh 即可由 SequenceContext(**ctx.data) 重建 sp_rank 与 extras
        mesh = _FakeMesh(2, 1)
        extra = _MarkerExtra(torch.tensor([[7]]))
        ctx = _make_ctx(
            sequence_parallel_mesh=mesh, shard_start=5, shard_size=5, raw_num_padding=2, extras={"m": extra}
        )
        rebuilt = SequenceContext(**ctx.data)
        assert rebuilt._shard_start == 5 and rebuilt._shard_size == 5
        assert rebuilt.sp_rank == 1 and rebuilt._sp_rank == 1 and rebuilt.sequence_parallel_mesh is mesh
        assert rebuilt.raw_num_padding == 2 and rebuilt.num_padding == 1
        assert rebuilt.cu_seq_lens_q is ctx.cu_seq_lens_q
        assert rebuilt.get_extra("m", _MarkerExtra) is extra and rebuilt.extras is not ctx.extras

    def test_split_computes_tail_only_padding_and_sp_metadata_without_mutating_source(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # 验证 SP=2 下前部 rank num_padding=0、末部 rank 承担全部尾部 padding，raw_num_padding 为全局尾部值
        monkeypatch.setattr("xtuner.v1.data_proto.utils.dist.get_rank", lambda group: group.get_local_rank())
        ctx = _make_ctx(seq_len=9, num_padding=1)
        ctx.position_ids = cast(torch.LongTensor, torch.arange(9).unsqueeze(0))

        s0 = ctx.split(_FakeMesh(2, 0))  # type: ignore[arg-type]
        s1 = ctx.split(_FakeMesh(2, 1))  # type: ignore[arg-type]

        assert s0.num_padding == 0 and s0.raw_num_padding == 2
        assert s1.num_padding == 2 and s1.raw_num_padding == 2
        assert s0.mask.tolist() == [[True] * 5]
        assert s1.mask.tolist() == [[True, True, True, False, False]]
        assert s0.input_ids is not None and s1.input_ids is not None
        assert s0.input_ids.tolist() == [list(range(5))]
        assert s1.input_ids.tolist() == [[5, 6, 7, 8, 0]]
        assert s0._shard_start == 0 and s0._shard_size == 5 and s0.sp_rank == 0
        assert s1._shard_start == 5 and s1._shard_size == 5 and s1.sp_rank == 1
        assert s0.shard_start == 5 - 5 and s1.shard_start == 5

        # 源上下文不被原地改写
        assert ctx.num_padding == 1 and ctx.position_ids.shape == (1, 9) and ctx.sequence_parallel_mesh is None

        # 多 rank 尾部 padding 分布：seq_len=9, num_padding=4, SP=4 -> pad_len=3, 各分片 num_padding 为 [0, 1, 3, 3]
        ctx4 = _make_ctx(seq_len=9, num_padding=4)
        shards4 = [ctx4.split(_FakeMesh(4, r)) for r in range(4)]  # type: ignore[arg-type]
        assert [s.num_padding for s in shards4] == [0, 1, 3, 3]
        assert all(s.raw_num_padding == 7 for s in shards4)
        assert [int(s.mask.sum().item()) for s in shards4] == [3, 2, 0, 0]

    def test_split_delegates_extras_and_deepstack_extra_rejects_sp_gt_one(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # 验证 .split() 把 (sp_mesh, pad_len) 委派给 extras.split_sp，且 DeepStackExtra 在 SP>1 时 fail-fast
        monkeypatch.setattr("xtuner.v1.data_proto.utils.dist.get_rank", lambda group: group.get_local_rank())
        ctx = _make_ctx(seq_len=9, num_padding=1, extras={"m": _MarkerExtra(torch.arange(9).view(1, -1))})
        s0 = ctx.split(_FakeMesh(2, 0))  # type: ignore[arg-type]
        s1 = ctx.split(_FakeMesh(2, 1))  # type: ignore[arg-type]
        m0 = s0.get_extra("m", _MarkerExtra)
        m1 = s1.get_extra("m", _MarkerExtra)
        assert m0 is not None and m0.tokens.tolist() == [[0, 1, 2, 3, 4]]
        assert m1 is not None and m1.tokens.tolist() == [[5, 6, 7, 8, -1]]
        assert s1.extras is not ctx.extras

        ds_ctx = _make_ctx().with_extra(
            "deepstack", DeepStackExtra((torch.ones(2, 4),), torch.ones(1, 9, dtype=torch.bool))
        )
        with pytest.raises(RuntimeError, match="post-SP"):
            ds_ctx.split(_FakeMesh(2, 0))  # type: ignore[arg-type]

    def test_split_handles_inputs_embeds_only_context(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # 验证仅有 inputs_embeds 的上下文在 pad_len>0 时也同步更新 cu_seq_lens/max_length/mask 并切分路由专家
        monkeypatch.setattr("xtuner.v1.data_proto.utils.dist.get_rank", lambda group: group.get_local_rank())
        ctx = _make_ctx(seq_len=6, num_padding=0).copy(input_ids=None, inputs_embeds=torch.ones(1, 6, 4))
        s1 = ctx.split(_FakeMesh(2, 1))  # type: ignore[arg-type]
        assert s1.input_ids is None
        assert s1.inputs_embeds is not None and s1.inputs_embeds.shape == (1, 3, 4)
        assert s1.position_ids is not None and s1.position_ids.shape[-1] == 3
        assert s1.num_padding == 0 and s1._shard_start == 3 and s1._shard_size == 3

        # seq_len=5, num_padding=1, SP=2 -> pad_len=1, shard_size=3，全局尾部 padding 共 2 个，前 4 个 token 有效
        routes = torch.arange(10, dtype=torch.int64).reshape(5, 2)
        cu = torch.IntTensor([0, 5])
        pad_ctx = SequenceContext(
            input_ids=None,
            inputs_embeds=cast(torch.FloatTensor, torch.ones(1, 5, 4)),
            cu_seq_lens_q=cu,
            cu_seq_lens_k=cu,
            max_length_q=5,
            max_length_k=5,
            num_padding=1,
            rollout_routed_experts=routes,
            position_ids=cast(torch.LongTensor, torch.arange(5).view(1, -1)),
        )
        r0 = pad_ctx.split(_FakeMesh(2, 0))  # type: ignore[arg-type]
        r1 = pad_ctx.split(_FakeMesh(2, 1))  # type: ignore[arg-type]
        assert r0.num_padding == 0 and r1.num_padding == 2
        assert r0.raw_num_padding == 2 and r1.raw_num_padding == 2
        assert r1.mask.tolist() == [[True, False, False]]
        assert r0.cu_seq_lens_q.tolist() == [0, 6] and r1.cu_seq_lens_q.tolist() == [0, 6]
        assert r0.cu_seq_lens_q_cpu is not None and r0.cu_seq_lens_q_cpu.tolist() == [0, 6]
        assert int(r0.max_length_q.item()) == 6 and int(r1.max_length_q.item()) == 6
        assert r1.inputs_embeds is not None and r1.inputs_embeds.shape == (1, 3, 4)
        assert r1.rollout_routed_experts is not None and r1.rollout_routed_experts.shape == (3, 2)
        assert r1.rollout_routed_experts[0].tolist() == [6, 7] and r1.rollout_routed_experts[2].tolist() == [0, 0]
        assert r1.global_seq_len == 5
        assert pad_ctx.cu_seq_lens_q.tolist() == [0, 5] and pad_ctx.num_padding == 1

        # inputs_embeds-only 上下文按与 input_ids 相同的 SP 规则切分路由专家
        pre_ctx = pad_ctx.copy(input_ids=None, rollout_routed_experts=torch.zeros(5, 2, dtype=torch.long))
        pre_r1 = pre_ctx.split(_FakeMesh(2, 1))  # type: ignore[arg-type]
        assert pre_r1.rollout_routed_experts is not None and pre_r1.rollout_routed_experts.shape == (3, 2)

    def test_cat_and_from_list_merge_extras_via_classmethod(self) -> None:
        # 验证 .cat() 与 .from_list() 通过 type(extra).cat 合并 extras，并保留既有拼接数值行为
        c1 = _make_ctx(seq_len=4, num_padding=0, extras={"m": _MarkerExtra(torch.tensor([[1, 2, 3, 4]]))})
        c2 = _make_ctx(seq_len=3, num_padding=1, extras={"m": _MarkerExtra(torch.tensor([[5, 6, 7]]))})
        for c in (c1, c2):
            assert c.input_ids is not None
            c.extras["ds"] = DeepStackExtra((torch.ones(1, 4),), torch.ones(1, c.input_ids.shape[1], dtype=torch.bool))

        for packed in (SequenceContext.cat([c1, c2]), SequenceContext.from_list([c1, c2])):
            assert packed.input_ids is not None and packed.input_ids.shape == (1, 7)
            assert packed.cu_seq_lens_q.tolist() == [0, 4, 7]
            assert packed.num_padding == 1
            m = packed.get_extra("m", _MarkerExtra)
            assert m is not None and m.tokens.tolist() == [[1, 2, 3, 4, 5, 6, 7]]
            ds = packed.get_extra("ds", DeepStackExtra)
            assert ds is not None and ds.visual_pos_masks.shape == (1, 7)

        # 全空 extras 的分段正常拼接为空字典，键集合不一致时显式 ValueError 而非静默丢弃
        assert SequenceContext.cat([_make_ctx(seq_len=2), _make_ctx(seq_len=3)]).extras == {}
        with pytest.raises(ValueError, match="matching extras keys"):
            SequenceContext.cat([c1, _make_ctx(seq_len=2, num_padding=2)])

        # 同名 key 下 ContextExtra 类型不一致时抛出 TypeError 而非 AttributeError 或静默错并
        same_key_diff_type = [
            _make_ctx(seq_len=2, extras={"k": _MarkerExtra(torch.ones(1, 2))}),
            _make_ctx(
                seq_len=3, extras={"k": DeepStackExtra((torch.ones(2, 4),), torch.ones(1, 3, dtype=torch.bool))}
            ),
        ]
        with pytest.raises(TypeError, match="matching ContextExtra types"):
            SequenceContext.cat(same_key_diff_type)

    def test_cat_fills_partial_extras_via_fill_missing_hook(self) -> None:
        # 验证部分分段缺 extra 时按并集遍历并调用 fill_missing 补齐，即使首段缺该 key 也能定位参考 extra
        c_missing_first = _make_ctx(seq_len=3, num_padding=0)
        c_has = _make_ctx(seq_len=2, num_padding=0, extras={"f": _FillableExtra(torch.tensor([[10, 11]]))})
        c_missing_last = _make_ctx(seq_len=4, num_padding=1)
        c_has_2 = _make_ctx(seq_len=2, num_padding=0, extras={"f": _FillableExtra(torch.tensor([[20, 21]]))})

        packed = SequenceContext.cat([c_missing_first, c_has, c_missing_last])
        f = packed.get_extra("f", _FillableExtra)
        assert f is not None
        assert f.tokens.tolist() == [[-1, -1, -1, 10, 11, -1, -1, -1, -1]]
        assert packed.input_ids is not None and packed.input_ids.shape == (1, 9)
        assert packed.num_padding == 1

        # 全部分段均持有 key 时不调用 fill_missing，直接 cat
        packed_all = SequenceContext.cat([c_has, c_has_2])
        f_all = packed_all.get_extra("f", _FillableExtra)
        assert f_all is not None and f_all.tokens.tolist() == [[10, 11, 20, 21]]

    def test_cat_partial_extras_without_hook_or_mixed_types_still_raise(self) -> None:
        # 验证缺 fill_missing 钩子的 extra 在部分缺失时仍抛 ValueError；同 key 持有者类型不同仍抛 TypeError
        c_marker = _make_ctx(seq_len=2, extras={"m": _MarkerExtra(torch.tensor([[1, 2]]))})
        c_plain = _make_ctx(seq_len=3)
        with pytest.raises(ValueError, match="matching extras keys"):
            SequenceContext.cat([c_marker, c_plain])
        with pytest.raises(ValueError, match="matching extras keys"):
            SequenceContext.cat([c_plain, c_marker])

        mixed_types_partial = [
            _make_ctx(seq_len=2, extras={"k": _FillableExtra(torch.ones(1, 2))}),
            _make_ctx(seq_len=3),
            _make_ctx(
                seq_len=2, extras={"k": DeepStackExtra((torch.ones(2, 4),), torch.ones(1, 2, dtype=torch.bool))}
            ),
        ]
        with pytest.raises(TypeError, match="matching ContextExtra types"):
            SequenceContext.cat(mixed_types_partial)

    def test_cat_concatenates_cu_seq_lens_q_cpu_and_handles_optional_none(self) -> None:
        # 验证 cat 按累计偏移拼接 cu_seq_lens_q_cpu（模拟 GPU 上非 CPU 偏移 + CPU 多文档缓存），任一分段为 None 安全置 None
        c1 = _make_ctx(seq_len=4, num_padding=0)
        c2 = _make_ctx(seq_len=3, num_padding=0)
        for ctx, cu_cpu in ((c1, [0, 2, 4]), (c2, [0, 1, 3])):
            ctx.cu_seq_lens_q = torch.empty(len(cu_cpu), dtype=torch.int32, device="meta")
            ctx.cu_seq_lens_k = torch.empty(len(cu_cpu), dtype=torch.int32, device="meta")
            ctx.cu_seq_lens_q_cpu = torch.IntTensor(cu_cpu)

        packed = SequenceContext.cat([c1, c2])
        assert packed.cu_seq_lens_q_cpu is not None
        assert packed.cu_seq_lens_q_cpu.tolist() == [0, 2, 4, 5, 7]

        c2.cu_seq_lens_q_cpu = None
        packed_with_none = SequenceContext.cat([c1, c2])
        assert packed_with_none.cu_seq_lens_q_cpu is None

        c1.cu_seq_lens_q_cpu = None
        assert SequenceContext.cat([c1, c2]).cu_seq_lens_q_cpu is None

    def test_chunk_with_2d_block_table_tensor(self) -> None:
        # 验证 chunk 对 2D block_table Tensor 使用 is not None 判断并逐段切片（不触发 bool(Tensor) 异常）
        ids = torch.arange(8, dtype=torch.long).unsqueeze(0)
        cu = torch.IntTensor([0, 4, 8])
        block_table = torch.arange(8, dtype=torch.int32).reshape(2, 4)
        ctx = SequenceContext(
            input_ids=ids,
            cu_seq_lens_q=cu,
            cu_seq_lens_k=cu.clone(),
            max_length_q=4,
            max_length_k=4,
            block_table=block_table,
            position_ids=ids.clone(),
        )

        chunks = ctx.chunk(2)
        assert len(chunks) == 2
        for i, chunk in enumerate(chunks):
            assert chunk.input_ids is not None and chunk.input_ids.tolist() == ids[:, i * 4 : (i + 1) * 4].tolist()
            assert chunk.block_table is not None
            assert chunk.block_table.tolist() == block_table[i : i + 1].tolist()
            assert chunk.cu_seq_lens_q.tolist() == [0, 4]

        ctx_without_block_table = _make_ctx(seq_len=4).copy(block_table=None)
        assert all(chunk.block_table is None for chunk in ctx_without_block_table.chunk(1))

    def test_sp_domain_slice_validate_shard_size_and_clear_raw_embeds_cache(self) -> None:
        # 验证 SequenceContext 封装 SP 分片切片/连续分片校验/shard_size 只读属性与 raw_inputs_embeds 缓存清理
        mesh = _FakeMesh(2, 1)
        ctx = _make_ctx(seq_len=6, sequence_parallel_mesh=mesh, shard_start=3, shard_size=3)
        assert ctx.shard_size == 3 and ctx.shard_start == 3

        unsharded = torch.arange(36).reshape(1, 6, 6)
        assert torch.equal(ctx.slice_sp_tokens(unsharded), unsharded[:, 3:6, :])
        assert torch.equal(ctx.slice_sp_tokens(unsharded, seq_dim=2), unsharded[:, :, 3:6])
        plain = _make_ctx(seq_len=6)
        assert plain.slice_sp_tokens(unsharded) is unsharded
        one_rank = _make_ctx(seq_len=6, sequence_parallel_mesh=_FakeMesh(1, 0))
        assert one_rank.slice_sp_tokens(unsharded) is unsharded

        ctx.validate_equal_contiguous_sp_shard(3)
        with pytest.raises(ValueError, match="equal contiguous shards"):
            ctx.validate_equal_contiguous_sp_shard(2)
        bad_start = _make_ctx(seq_len=6, sequence_parallel_mesh=mesh, shard_start=2, shard_size=3)
        with pytest.raises(ValueError, match="equal contiguous shards"):
            bad_start.validate_equal_contiguous_sp_shard(3)

        with_raw_cache = _make_ctx(
            seq_len=6,
            inputs_embeds=torch.ones(1, 6, 4),
            sequence_parallel_mesh=mesh,
            shard_start=3,
            shard_size=3,
        )
        with_raw_cache._raw_inputs_embeds = torch.ones(1, 6, 4)
        with_raw_cache.clear_raw_inputs_embeds_cache()
        assert with_raw_cache._raw_inputs_embeds is None


class TestVisualExtraTeacherStripping:
    """验证 TrainBatch.pack 按 ContextExtra.is_visual 剥离视觉 extra 且不污染源 sample。"""

    def test_pack_strips_visual_extras_only_for_plain_text_consumer(self) -> None:
        # 验证纯文本 consumer 剥离 DeepStackExtra 与 is_visual extra 并保留普通 extra；视觉 consumer 仅剥离 DeepStackExtra；源 sample.extras 不被原地修改
        def _make_batch(mm_info: dict | None) -> TrainBatch:
            state = RolloutState(
                rollout_id=1,
                group_id=1,
                message=[],
                prompt_ids=[10, 11, 12, 13],
                response_ids=[20, 21, 22],
                status=Status.COMPLETED,
                mm_info=mm_info,
            )
            state.set_training_fields(
                input_ids=[10, 11, 12, 13, 20, 21, 22],
                labels=[-100, -100, -100, -100, 20, 21, 22],
                logprobs=None,
            )
            batch = TrainBatch(
                [state],
                RankPlan(global_indices=(0,), steps=(((0,),),)),
                {"rollout_idx": 0, "use_3d_position_ids": True, "pack_loss_keys": [], "has_routed_experts": False},
                DistillationTrainerAdapter(None),
                pack_max_length=6,
                model_cfg=cast(Any, SimpleNamespace(n_routed_experts=0)),
                teacher_loss_keys=[],
                distillation_config=None,
            )
            sample_ctx = batch._samples[0].seq_ctx
            sample_ctx.extras["deepstack"] = DeepStackExtra((torch.ones(1, 4),), torch.ones(1, 6, dtype=torch.bool))
            sample_ctx.extras["fillable"] = _FillableExtra(torch.ones(1, 6, dtype=torch.long))
            sample_ctx.extras["plain"] = _MarkerExtra(torch.tensor([[7]]))
            return batch

        pixels = torch.randn(4, 8)
        vlm_batch = _make_batch(
            {
                "pixel_values": pixels,
                "image_grid_thw": np.array([[1, 2, 2]]),
                "mm_token_type_ids": np.array([[0, 1, 1, 0, 0, 0]]),
                "num_img_tokens": [1],
            }
        )
        vlm_student = vlm_batch._samples[0].seq_ctx
        vlm_student_mm = vlm_student.mm_token_type_ids
        vlm_original_keys = set(vlm_student.extras)
        vl_ctx = vlm_batch.pack(
            (0,),
            PackSpec(need_visual=True, need_routed_experts=False, position_layout="mrope_3d", device="cpu"),
        ).seq_ctx
        assert set(vl_ctx.extras) == {"fillable", "plain"}
        assert "deepstack" not in vl_ctx.extras
        fillable = vl_ctx.get_extra("fillable", _FillableExtra)
        assert fillable is not None and fillable.tokens.tolist() == [[1, 1, 1, 1, 1, 1]]
        assert vl_ctx.pixel_values is not None and torch.equal(vl_ctx.pixel_values, pixels)
        assert vl_ctx.mm_token_type_ids is not None and torch.equal(vl_ctx.mm_token_type_ids, vlm_student_mm)
        assert vl_ctx.position_ids is not None and vl_ctx.position_ids.ndim == 3

        # 视觉 pack 不改写源 student 的 extras 字典与视觉张量
        assert set(vlm_student.extras) == vlm_original_keys
        assert vlm_student.pixel_values is pixels
        assert vlm_student.mm_token_type_ids is vlm_student_mm

        text_batch = _make_batch(None)
        text_student = text_batch._samples[0].seq_ctx
        text_original_keys = set(text_student.extras)
        text_student_position_ids = text_student.position_ids
        plain_ctx = text_batch.pack(
            (0,),
            PackSpec(need_visual=False, need_routed_experts=False, device="cpu"),
        ).seq_ctx
        assert set(plain_ctx.extras) == {"plain"}
        marker = plain_ctx.get_extra("plain", _MarkerExtra)
        assert marker is not None and marker.tokens.tolist() == [[7]]
        assert plain_ctx.pixel_values is None and plain_ctx.mm_token_type_ids is None
        assert plain_ctx.position_ids is not None and plain_ctx.position_ids.ndim == 2
        assert set(text_student.extras) == text_original_keys
        assert text_student.position_ids is text_student_position_ids
