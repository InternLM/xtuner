"""Tests for saved-tensor offload lifecycle management and pinned slab pooling.

TestOffloadManager:
    test_clear_step_releases_runtime_state_and_preserves_pin_cache
    test_clear_step_is_noop_without_offload
TestOffloadManagerPinnedPool:
    test_same_group_packs_non_overlapping_views_and_separates_groups_and_dtypes
    test_small_requests_share_slabs_without_reserving_cap
    test_large_scaled_requests_fit_about_one_cap
    test_request_larger_than_cap_gets_standalone_slab
    test_variable_shape_reuses_capacity_and_grows
    test_empty_slab_is_dropped_without_stale_retention
    test_clear_frees_pooled_slabs_and_preserves_other_groups
    test_clear_without_cache_keeps_pooled_views
    test_live_views_are_not_reused_after_clear
    test_live_view_survives_shape_change
    test_same_key_waits_for_consumption_and_copy_completion
    test_nonreserved_swap_skips_cache
TestOffloadManagerCudaAsync:
    test_pooled_views_roundtrip_across_streams
"""

import gc
import math
from collections.abc import Iterator
from contextlib import nullcontext
from typing import Any
from unittest import mock

import pytest
import torch

from xtuner.v1.utils import activation_offload
from xtuner.v1.utils.activation_offload import (
    OffloadItem,
    OffloadManager,
    SingletonMeta,
    SwapTensor,
)


@pytest.fixture
def manager() -> Iterator[OffloadManager]:
    # OffloadManager is a process-level singleton; rebuild it per test so no
    # runtime state leaks across cases.
    SingletonMeta._instances.pop(OffloadManager, None)
    yield OffloadManager()
    SingletonMeta._instances.pop(OffloadManager, None)


@pytest.fixture
def pinned_allocations(monkeypatch: pytest.MonkeyPatch) -> list[tuple[int, torch.dtype]]:
    allocations: list[tuple[int, torch.dtype]] = []
    original = torch.empty

    def empty(*args: Any, **kwargs: Any) -> torch.Tensor:
        if kwargs.pop("pin_memory", False) and args:
            first = args[0]
            numel = first if isinstance(first, int) else math.prod(first)
            dtype = kwargs.get("dtype") or torch.get_default_dtype()
            allocations.append((numel, dtype))
        return original(*args, **kwargs)

    monkeypatch.setattr(torch, "empty", empty)
    return allocations


def _allocated_bytes(allocations: list[tuple[int, torch.dtype]]) -> int:
    return sum(numel * dtype.itemsize for numel, dtype in allocations)


def _assert_disjoint(views: list[torch.Tensor]) -> None:
    by_storage: dict[int, list[tuple[int, int]]] = {}
    for view in views:
        ptr = view.untyped_storage().data_ptr()
        by_storage.setdefault(ptr, []).append((view.storage_offset(), view.storage_offset() + view.numel()))
    for ranges in by_storage.values():
        ranges.sort()
        assert all(left[1] <= right[0] for left, right in zip(ranges, ranges[1:])), ranges


class TestOffloadManager:
    def test_clear_step_releases_runtime_state_and_preserves_pin_cache(
        self, manager: OffloadManager, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # clear_step 应同步设备并清除运行态条目，同时保留锁页缓存。
        synchronize = mock.Mock()
        monkeypatch.setattr(torch.cuda, "synchronize", synchronize)
        manager.items["text_0_0"] = OffloadItem()
        manager.may_npu_tensors["text_0_1"] = OffloadItem()
        manager.items["other_0_0"] = OffloadItem()
        manager.pin_memory_cache["text_0_0"] = mock.sentinel.pinned_buffer

        manager.clear_step(group="text")

        synchronize.assert_called_once_with()
        assert "text_0_0" not in manager.items
        assert "text_0_1" not in manager.may_npu_tensors
        assert "other_0_0" in manager.items
        assert manager.pin_memory_cache["text_0_0"] is mock.sentinel.pinned_buffer

    def test_clear_step_is_noop_without_offload(self, manager: OffloadManager) -> None:
        # 无运行态条目时 clear_step 不触发同步且不报错。
        manager.clear_step()  # no entries; must not raise
        assert not manager.items


class TestOffloadManagerPinnedPool:
    """同组锁页缓冲按容量上限打包成互不重叠的 slab 视图。"""

    def test_same_group_packs_non_overlapping_views_and_separates_groups_and_dtypes(
        self, manager: OffloadManager, pinned_allocations: list
    ) -> None:
        # 同组同 dtype 的激活共享 slab 且区间不重叠，不同组或 dtype 分开分配。
        first = manager.get_or_create_pin_memory("text_0_0", (4, 5), torch.float32)
        second = manager.get_or_create_pin_memory("text_0_1", (3,), torch.float32)
        third = manager.get_or_create_pin_memory("text_1_0", (2, 2), torch.float32)
        other = manager.get_or_create_pin_memory("other_0_0", (5,), torch.float32)
        int_view = manager.get_or_create_pin_memory("text_2_0", (5,), torch.float16)

        assert first.untyped_storage().data_ptr() == second.untyped_storage().data_ptr()
        assert first.untyped_storage().data_ptr() == third.untyped_storage().data_ptr()
        assert first.untyped_storage().data_ptr() != other.untyped_storage().data_ptr()
        assert first.untyped_storage().data_ptr() != int_view.untyped_storage().data_ptr()
        _assert_disjoint([first, second, third])
        assert len(pinned_allocations) == 3

        first.fill_(1.0)
        second.fill_(2.0)
        third.fill_(3.0)
        assert torch.all(first == 1.0) and torch.all(second == 2.0) and torch.all(third == 3.0)
        assert manager.get_or_create_pin_memory("text_0_0", (4, 5), torch.float32) is first

    def test_small_requests_share_slabs_without_reserving_cap(
        self, manager: OffloadManager, pinned_allocations: list
    ) -> None:
        # 大量小张量按需共享小 slab，不会按 1GiB 上限预占。
        views = [manager.get_or_create_pin_memory(f"text_0_{idx}", (8,), torch.int32) for idx in range(64)]
        demand = 64 * 8 * torch.int32.itemsize
        allocated = _allocated_bytes(pinned_allocations)

        assert len(pinned_allocations) < len(views)
        assert allocated <= 2 * demand
        assert allocated < (1 << 20)
        _assert_disjoint(views)

    def test_large_scaled_requests_fit_about_one_cap(
        self, manager: OffloadManager, pinned_allocations: list, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # 按比例缩小的 5 x 192 请求装进一个约 1GiB 上限的 slab（缩放到 1024 字节）。
        monkeypatch.setattr(activation_offload, "PIN_MEMORY_SLAB_CAP_BYTES", 1024)
        views = [manager.get_or_create_pin_memory(f"text_0_{idx}", (192,), torch.uint8) for idx in range(5)]

        assert len(pinned_allocations) == 1
        assert pinned_allocations[0] == (1024, torch.uint8)
        assert _allocated_bytes(pinned_allocations) <= 1024
        assert sorted(view.storage_offset() for view in views) == [0, 192, 384, 576, 768]
        assert len({view.untyped_storage().data_ptr() for view in views}) == 1
        _assert_disjoint(views)

        sixth = manager.get_or_create_pin_memory("text_0_5", (192,), torch.uint8)
        assert len(pinned_allocations) == 2
        assert sixth.untyped_storage().data_ptr() != views[0].untyped_storage().data_ptr()
        _assert_disjoint(views + [sixth])

    def test_request_larger_than_cap_gets_standalone_slab(
        self, manager: OffloadManager, pinned_allocations: list, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # 单次超过上限的大请求独立分配完整尺寸，且不把后续小请求塞进整块大 slab。
        monkeypatch.setattr(activation_offload, "PIN_MEMORY_SLAB_CAP_BYTES", 1024)
        big_first = manager.get_or_create_pin_memory("text_0_0", (1500,), torch.uint8)
        big_second = manager.get_or_create_pin_memory("text_0_1", (1500,), torch.uint8)
        small = manager.get_or_create_pin_memory("text_0_2", (8,), torch.uint8)

        assert [numel for numel, _ in pinned_allocations] == [1500, 1500, 64]
        assert big_first.untyped_storage().data_ptr() != big_second.untyped_storage().data_ptr()
        assert small.untyped_storage().data_ptr() not in {
            big_first.untyped_storage().data_ptr(),
            big_second.untyped_storage().data_ptr(),
        }
        assert big_first.shape == (1500,) and big_first.numel() == 1500

    def test_variable_shape_reuses_capacity_and_grows(self, manager: OffloadManager, pinned_allocations: list) -> None:
        # 变长张量在容量内复用同一区间并按需扩容，旧尺寸释放后可回收到 slab。
        anchor = manager.get_or_create_pin_memory("text_9_0", (8,), torch.float32)
        view = manager.get_or_create_pin_memory("text_0_0", (16,), torch.float32)
        storage_ptr = view.untyped_storage().data_ptr()
        offset = view.storage_offset()
        del view
        assert len(pinned_allocations) == 1
        _assert_disjoint([anchor, manager.get_or_create_pin_memory("text_0_0", (16,), torch.float32)])

        same_shape = manager.get_or_create_pin_memory("text_0_0", (16,), torch.float32)
        assert same_shape.untyped_storage().data_ptr() == storage_ptr
        del same_shape

        for shape in [(8,), (12,)]:
            shrunk = manager.get_or_create_pin_memory("text_0_0", shape, torch.float32)
            assert shrunk.untyped_storage().data_ptr() == storage_ptr
            assert shrunk.storage_offset() == offset and shrunk.shape == shape
            del shrunk
            assert len(pinned_allocations) == 1

        grown = manager.get_or_create_pin_memory("text_0_0", (17,), torch.float32)
        assert grown.shape == (17,)
        assert grown.untyped_storage().data_ptr() == storage_ptr
        assert grown.storage_offset() == offset
        del grown
        assert len(pinned_allocations) == 1
        assert anchor.untyped_storage().data_ptr() == storage_ptr

        oscillating = [4, 32, 8, 64, 16, 32]
        for shape in oscillating:
            current = manager.get_or_create_pin_memory("text_0_0", (shape,), torch.float32)
            assert current.shape == (shape,)
            del current
        assert len(pinned_allocations) <= 2

    def test_empty_slab_is_dropped_without_stale_retention(
        self, manager: OffloadManager, pinned_allocations: list
    ) -> None:
        # 最后一个 key 释放后空 slab 从池中移除，后续分配不会保留旧 slab。
        first = manager.get_or_create_pin_memory("text_0_0", (16,), torch.float32)
        del first
        manager.clear(key="text_0_0", clear_pin_memory_cache=True)
        assert not manager._pin_memory_slabs and not manager._pin_slots
        second = manager.get_or_create_pin_memory("text_0_0", (16,), torch.float32)
        assert second.shape == (16,)
        assert len(pinned_allocations) == 2

    def test_clear_frees_pooled_slabs_and_preserves_other_groups(
        self, manager: OffloadManager, pinned_allocations: list
    ) -> None:
        # 清组缓存会释放该组空 slab，其他组缓存与视图保持不变。
        texts = [manager.get_or_create_pin_memory(f"text_0_{idx}", (8,), torch.float32) for idx in range(4)]
        other = manager.get_or_create_pin_memory("other_0_0", (8,), torch.float32)
        other.fill_(7.0)
        del texts
        gc.collect()
        before_clear = len(pinned_allocations)

        manager.clear(group="text", clear_pin_memory_cache=True)

        assert not [key for key in manager.pin_memory_cache if key.startswith("text_")]
        assert "other_0_0" in manager.pin_memory_cache
        assert torch.all(other == 7.0)

        new_text = manager.get_or_create_pin_memory("text_0_0", (8,), torch.float32)
        assert len(pinned_allocations) == before_clear + 1
        assert new_text.untyped_storage().data_ptr() != other.untyped_storage().data_ptr()

        before_other = len(pinned_allocations)
        new_other = manager.get_or_create_pin_memory("other_0_1", (8,), torch.float32)
        assert len(pinned_allocations) == before_other
        assert new_other.untyped_storage().data_ptr() == other.untyped_storage().data_ptr()
        _assert_disjoint([other, new_other])

    def test_clear_without_cache_keeps_pooled_views(self, manager: OffloadManager, pinned_allocations: list) -> None:
        # 默认 clear/clear_step 只清运行态，保留锁页视图与 slab 复用。
        view = manager.get_or_create_pin_memory("text_0_0", (8,), torch.float32)
        view.fill_(5.0)
        storage_ptr = view.untyped_storage().data_ptr()
        offset = view.storage_offset()
        allocations = len(pinned_allocations)

        manager.clear()
        manager.clear_step("text")

        assert manager.pin_memory_cache["text_0_0"] is view
        assert view.untyped_storage().data_ptr() == storage_ptr
        assert view.storage_offset() == offset and torch.all(view == 5.0)
        assert len(pinned_allocations) == allocations

    def test_live_views_are_not_reused_after_clear(self, manager: OffloadManager, pinned_allocations: list) -> None:
        # 清缓存时仍被外部持有的视图不会被新分配覆盖。
        live = manager.get_or_create_pin_memory("text_0_0", (8,), torch.float32)
        live.fill_(1.0)
        manager.clear(key="text_0_0", clear_pin_memory_cache=True)

        withheld = [manager.get_or_create_pin_memory(f"text_0_{idx}", (8,), torch.float32) for idx in range(1, 4)]
        _assert_disjoint([live] + withheld)
        for view in withheld:
            view.fill_(2.0)
        assert torch.all(live == 1.0)

        del live, withheld
        gc.collect()
        reused = manager.get_or_create_pin_memory("text_0_4", (8,), torch.float32)
        assert reused.shape == (8,)

    def test_live_view_survives_shape_change(self, manager: OffloadManager, pinned_allocations: list) -> None:
        # 同 key 改形状时仍在外部使用的旧视图保持数据完整且区间不重叠。
        live = manager.get_or_create_pin_memory("text_0_0", (8,), torch.float32)
        live.fill_(3.0)
        resized = manager.get_or_create_pin_memory("text_0_0", (16,), torch.float32)
        resized.fill_(4.0)

        _assert_disjoint([live, resized])
        assert torch.all(live == 3.0)
        assert torch.all(resized == 4.0)
        del live, resized
        gc.collect()

    @pytest.mark.parametrize("mode", ["unread", "prefetch", "blocking", "load"])
    def test_same_key_waits_for_consumption_and_copy_completion(
        self, manager: OffloadManager, pinned_allocations: list, monkeypatch: pytest.MonkeyPatch, mode: str
    ) -> None:
        # 模拟下一微批次同形状请求：未读或预取未完成时不能覆盖，读回只涉及自己的区间。
        working = mock.Mock()
        monkeypatch.setattr(torch.cuda, "current_stream", lambda: working)
        monkeypatch.setattr(torch.cuda, "stream", lambda stream: nullcontext())
        monkeypatch.setattr(torch.cuda, "Event", mock.Mock)
        monkeypatch.setattr(torch.Tensor, "record_stream", mock.Mock())
        neighbor = manager.get_or_create_pin_memory("text_0_0", (8,), torch.float32).fill_(-1)
        key = "text_1_0"
        view = manager.get_or_create_pin_memory(key, (8,), torch.float32)
        data = torch.arange(8.0)
        swap = SwapTensor(data, "1_0", tensor_cpu=view)
        swap.launch_d2h(mock.Mock())
        swap.d2h_event.query.return_value = True
        data.zero_()
        prefetch = mock.Mock()
        if mode == "prefetch":
            swap.prefetch_launch_h2d(prefetch, True)
            prefetch.wait_event.assert_called_with(swap.d2h_event)
            swap.h2d_event.query.return_value = False
        elif mode == "blocking":
            swap.launch_h2d(prefetch, True, working)
            working.wait_event.assert_called_with(swap.d2h_event)
        elif mode == "load":
            swap.load()
            working.wait_event.assert_called_with(swap.d2h_event)
        if mode != "unread":
            torch.testing.assert_close(data, torch.arange(8.0))
        again = manager.get_or_create_pin_memory(key, (8,), torch.float32)
        if mode in ("unread", "prefetch"):
            _assert_disjoint([view, again, neighbor])
            again.fill_(100)
            torch.testing.assert_close(view, torch.arange(8.0))
        else:
            assert again is view
        assert torch.all(neighbor == -1)

    def test_nonreserved_swap_skips_cache(
        self, manager: OffloadManager, pinned_allocations: list, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # 非预留模式依然按原尺寸独立申请，不进入缓存。
        monkeypatch.setattr(torch.cuda, "Event", mock.Mock)
        swap = SwapTensor(torch.ones(8), "0_0")
        assert swap.tensor_cpu.shape == (8,)
        assert pinned_allocations == [(8, torch.float32)] and not manager.pin_memory_cache


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
class TestOffloadManagerCudaAsync:
    """CUDA 流上的 pooled pinned 视图异步搬运。"""

    def test_pooled_views_roundtrip_across_streams(self, manager: OffloadManager) -> None:
        # 同 slab 的多个视图跨 stream 异步 D2H/H2D 往返，且仅拷贝各自区间。
        first_cpu = manager.get_or_create_pin_memory("text_0_0", (64,), torch.float32)
        second_cpu = manager.get_or_create_pin_memory("text_0_1", (64,), torch.float32)
        assert first_cpu.untyped_storage().data_ptr() == second_cpu.untyped_storage().data_ptr()
        _assert_disjoint([first_cpu, second_cpu])

        working = torch.cuda.current_stream()
        d2h = torch.cuda.Stream()
        h2d = torch.cuda.Stream()
        source = torch.arange(128, dtype=torch.float32, device="cuda")
        first_gpu = source[:64].clone()
        second_gpu = source[64:].clone()
        first_expected = first_gpu.clone()
        second_expected = second_gpu.clone()
        first_swap = SwapTensor(first_gpu, "0_0", tensor_cpu=first_cpu)
        second_swap = SwapTensor(second_gpu, "0_1", tensor_cpu=second_cpu)
        assert first_swap.pin_slot is not None and second_swap.pin_slot is not None

        working.synchronize()
        d2h.wait_stream(working)
        first_swap.launch_d2h(d2h)
        second_swap.launch_d2h(d2h)
        first_swap.launch_h2d(h2d, True, working)
        second_swap.wait_d2h_finished(d2h, True)
        assert second_gpu.untyped_storage().nbytes() == 0
        h2d.wait_stream(working)
        second_swap.prefetch_launch_h2d(h2d, True)
        second_swap.wait_h2d_finished()
        torch.cuda.synchronize()

        assert torch.equal(first_cpu, first_expected.cpu())
        assert torch.equal(second_cpu, second_expected.cpu())
        assert torch.equal(first_gpu, first_expected)
        assert torch.equal(second_gpu, second_expected)
