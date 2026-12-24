"""sp_batch_broadcast 对 SequenceContext extras 与 ContextExtra 的零拷贝广播公开行为测试。

- TestSPBatchBroadcastContextExtra
  - test_context_extra_roundtrip_zero_copy_and_shared_identity
  - test_non_protocol_custom_object_still_raises_type_error
"""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from datetime import timedelta
from pathlib import Path
from typing import Any, cast

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.distributed.device_mesh import DeviceMesh

from xtuner.v1.data_proto import ContextExtra, DeepStackExtra, SequenceContext
from xtuner.v1.train import sp_batch_broadcast as transport


class _PrivateExtra:
    """测试用私有 ContextExtra：内部含共享引用、嵌套容器与字符串元数据。"""

    __slots__ = ("feat", "alias", "label")

    def __init__(self, feat: torch.Tensor, label: str, alias: torch.Tensor | None = None) -> None:
        self.feat = feat
        self.alias = feat if alias is None else alias
        self.label = label

    def to(self, device: torch.device | str) -> _PrivateExtra:
        moved_feat = self.feat.to(device)
        moved_alias = moved_feat if self.alias is self.feat else self.alias.to(device)
        return type(self)(moved_feat, self.label, moved_alias)

    def split_sp(self, sp_mesh: DeviceMesh, *, pad_len: int) -> _PrivateExtra:
        padded = torch.nn.functional.pad(self.feat, (0, pad_len))
        size, rank = sp_mesh.size(), sp_mesh.get_local_rank()
        shard = padded.shape[-1] // size
        return type(self)(padded[:, rank * shard : (rank + 1) * shard], self.label)

    def to_broadcast_payload(self) -> dict[str, Any]:
        return {
            "feat": self.feat,
            "alias": self.alias,
            "meta": {"label": self.label, "nested": [self.feat, (self.label, 7)]},
        }

    @classmethod
    def from_broadcast_payload(cls, payload: Mapping[str, Any]) -> _PrivateExtra:
        meta = payload["meta"]
        return cls(payload["feat"], meta["label"], payload["alias"])

    @classmethod
    def cat(cls, extras: Sequence[_PrivateExtra], seq_ctxs: Sequence[SequenceContext]) -> _PrivateExtra:
        return cls(torch.cat([e.feat for e in extras], dim=-1), "+".join(e.label for e in extras))


class _OnlyToObject:
    """只有 to 方法但不满足完整 ContextExtra 协议的普通对象。"""

    def to(self, device: torch.device | str) -> _OnlyToObject:
        return self


def _contains_tensor(obj: Any, seen: dict[int, Any] | None = None) -> bool:
    if isinstance(obj, torch.Tensor):
        return True
    if seen is None:
        seen = {}
    if id(obj) in seen:
        return False
    seen[id(obj)] = obj  # 持强引用防止临时 payload 容器释放后 id 被新对象复用
    if isinstance(obj, dict):
        return any(_contains_tensor(k, seen) or _contains_tensor(v, seen) for k, v in obj.items())
    if isinstance(obj, (list, tuple)):
        return any(_contains_tensor(v, seen) for v in obj)
    if isinstance(obj, SequenceContext):
        return _contains_tensor(vars(obj), seen)
    return False


def _collect_unique_tensors(obj: Any, tensors: dict[int, torch.Tensor], visited: dict[int, Any]) -> None:
    if isinstance(obj, torch.Tensor):
        tensors[id(obj)] = obj
        return
    if id(obj) in visited:
        return
    visited[id(obj)] = obj  # 持强引用防止临时 payload 容器释放后 id 被新对象复用
    if isinstance(obj, dict):
        for k, v in obj.items():
            _collect_unique_tensors(k, tensors, visited)
            _collect_unique_tensors(v, tensors, visited)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            _collect_unique_tensors(v, tensors, visited)
    elif isinstance(obj, SequenceContext):
        for v in vars(obj).values():
            _collect_unique_tensors(v, tensors, visited)
    elif isinstance(obj, ContextExtra):
        _collect_unique_tensors(obj.to_broadcast_payload(), tensors, visited)


def _broadcast_worker(rank: int, store_path: str) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = "29611"
    dist.init_process_group(
        "gloo",
        init_method=f"file://{store_path}",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=60),
    )
    captured_control: list[Any] = []
    real_object_list = dist.broadcast_object_list
    real_broadcast = dist.broadcast
    tensor_broadcast_count = 0

    def spy_object_list(values: list[Any], *args: Any, **kwargs: Any) -> Any:
        out = real_object_list(values, *args, **kwargs)
        captured_control.append(values[0])
        return out

    def spy_broadcast(tensor: torch.Tensor, *args: Any, **kwargs: Any) -> Any:
        nonlocal tensor_broadcast_count
        tensor_broadcast_count += 1
        return real_broadcast(tensor, *args, **kwargs)

    dist.broadcast_object_list = spy_object_list  # type: ignore[assignment]
    dist.broadcast = spy_broadcast  # type: ignore[assignment]
    try:
        batch = None
        if rank == 0:
            ids = cast(torch.LongTensor, torch.arange(12, dtype=torch.long).view(1, -1))
            cu = torch.IntTensor([0, 5, 12])
            feat = torch.arange(24, dtype=torch.float32).reshape(1, 12, 2)
            extra = _PrivateExtra(feat, label="marker")  # alias 默认与 feat 同一对象
            ds_mask = torch.zeros(1, 12, dtype=torch.bool)
            ds_mask[0, 2:4] = True
            deepstack = DeepStackExtra((torch.ones(3, 4), torch.ones(2, 4)), ds_mask)
            pos = cast(torch.LongTensor, torch.arange(12).view(1, -1))
            seq_ctx = SequenceContext(
                input_ids=ids,
                cu_seq_lens_q=cu,
                cu_seq_lens_k=cu,
                max_length_q=7,
                max_length_k=7,
                num_padding=2,
                raw_num_padding=2,
                position_ids=pos,
                deepstack_visual_embeds=[torch.ones(3, 4)],
                visual_pos_masks=ds_mask,
                extras={"markers": extra, "deepstack": deepstack},
                shard_start=0,
                shard_size=12,
            )
            # outside_tensor 与 extra.feat 共享底层对象，用于验证跨 ContextExtra 边界的引用去重
            batch = {"seq_ctx": seq_ctx, "outside_tensor": feat, "plain": ("ok", True, 3)}
            unique_tensors: dict[int, torch.Tensor] = {}
            _collect_unique_tensors(batch, unique_tensors, {})
            batch["expected_unique_tensor_count"] = len(unique_tensors)

        got, epoch, draw = transport.broadcast_batch(batch, dist.group.WORLD, epoch=5, seed_draw=True)
        assert epoch == 5 and draw is True
        assert tensor_broadcast_count == got["expected_unique_tensor_count"], (
            f"expected {got['expected_unique_tensor_count']} deduplicated tensor broadcasts, got {tensor_broadcast_count}"
        )

        # 校验两侧收到的 broadcast_control 元数据均不含 Tensor，且张量全走直接广播
        assert captured_control and not _contains_tensor(captured_control[0])
        tree, descriptors, meta_epoch, meta_draw = captured_control[0]
        assert meta_epoch == 5 and meta_draw is True
        assert len(descriptors) == tensor_broadcast_count

        ctx = got["seq_ctx"]
        assert ctx.sequence_parallel_mesh is None and ctx.device == "cpu"
        assert ctx.cu_seq_lens_q is ctx.cu_seq_lens_k and ctx.cu_seq_lens_q_cpu is ctx.cu_seq_lens_q
        assert ctx.cu_seq_lens_q.tolist() == [0, 5, 12]
        assert ctx.position_ids.tolist() == [list(range(12))]
        assert ctx.num_padding == 2 and ctx.raw_num_padding == 2
        assert ctx.input_ids.shape == (1, 12)
        assert ctx.deepstack_visual_embeds is not None and len(ctx.deepstack_visual_embeds) == 1

        private = ctx.get_extra("markers", _PrivateExtra)
        assert private is not None and private.label == "marker"
        assert private.feat.shape == (1, 12, 2)
        torch.testing.assert_close(private.feat, torch.arange(24, dtype=torch.float32).reshape(1, 12, 2))
        # 同一 Tensor 在 payload 多个位置与外层 batch 中重复出现，恢复后仍是同一对象
        assert private.alias is private.feat
        assert got["outside_tensor"] is private.feat

        ds = ctx.get_extra("deepstack", DeepStackExtra)
        assert ds is not None and len(ds.visual_embeds) == 2 and ds.visual_pos_masks.dtype == torch.bool
        dist.barrier()
    finally:
        dist.broadcast_object_list = real_object_list  # type: ignore[assignment]
        dist.broadcast = real_broadcast  # type: ignore[assignment]
        dist.destroy_process_group()


class TestSPBatchBroadcastContextExtra:
    """验证 broadcast_batch 对 ContextExtra 的递归零拷贝张量提取、去重与协议边界。"""

    def test_context_extra_roundtrip_zero_copy_and_shared_identity(self, tmp_path: Path) -> None:
        # 验证 2 进程 Gloo 下 ContextExtra 经 payload 还原、共享 Tensor 去重、元数据无 Tensor 且 __dict__ 字段完整
        mp.spawn(_broadcast_worker, args=(str(tmp_path / "store"),), nprocs=2, join=True)

    def test_non_protocol_custom_object_still_raises_type_error(self, tmp_path: Path) -> None:
        # 验证未实现完整 ContextExtra 协议的自定义对象仍走原有 TypeError 拒绝路径（单进程 Gloo leader 直接报错）
        os.environ["MASTER_ADDR"] = "127.0.0.1"
        os.environ["MASTER_PORT"] = "29611"
        dist.init_process_group(
            "gloo",
            init_method=f"file://{tmp_path / 'single_store'}",
            rank=0,
            world_size=1,
            timeout=timedelta(seconds=30),
        )
        try:
            assert not isinstance(_OnlyToObject(), ContextExtra)
            with pytest.raises(TypeError, match="Unsupported batch value type"):
                transport.broadcast_batch({"bad": _OnlyToObject()}, dist.group.WORLD)
        finally:
            dist.destroy_process_group()
