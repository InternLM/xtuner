"""Tests for saved-tensor offload lifecycle and correctness.

TestOffloadManager
    test_clear_step_releases_runtime_state_and_preserves_pin_cache: step 结束释放运行态并保留 pin_memory 缓存。
    test_clear_step_is_noop_without_offload: 未启用 offload 时 clear_step 安全空转。
TestAsyncSaveOnCpu
    test_last_block_waits_for_d2h_before_h2d: 末块反向 H2D 前等待 D2H 完成，避免读到上一轮脏激活导致梯度静默算错。
    test_non_contiguous_blocks_prefetch_previous_block: 非连续块号反向时正确预取前一个已记录块。
    test_multi_microbatch_releases_all_blocks_without_step_clear: 跨 micro-batch 反向后释放首尾块引用且单块场景不膨胀 pin_memory 缓存。
TestAsyncSaveOnCpuCuda
    test_last_block_d2h_h2d_race_deterministic_on_cuda: 真 CUDA 流延迟 D2H 时末块反向仍产出精确梯度。
"""

import contextlib
from unittest import mock

import pytest
import torch

from xtuner.v1.utils.activation_offload import OffloadItem, OffloadManager, SingletonMeta, async_save_on_cpu


@pytest.fixture
def manager():
    # OffloadManager is a process-level singleton; rebuild it per test so no
    # runtime state leaks across cases.
    SingletonMeta._instances.pop(OffloadManager, None)
    yield OffloadManager()
    SingletonMeta._instances.pop(OffloadManager, None)


class _FakeEvent:
    """Minimal CUDA Event model tracking stream position for deferred async ops."""

    def __init__(self, runtime: "_FakeCudaRuntime"):
        self._runtime = runtime
        self.stream: _FakeStream | None = None
        self.seq: int = 0

    def record(self, stream: "_FakeStream | None" = None) -> None:
        target = stream if stream is not None else self._runtime.current_stream
        self.stream = target
        self.seq = target.last_seq

    def wait(self) -> None:
        self._runtime.current_stream.wait_event(self)


class _FakeStream:
    """Minimal CUDA Stream model with deferred execution for async copy streams."""

    def __init__(self, runtime: "_FakeCudaRuntime", name: str, *, eager: bool = False):
        self._runtime = runtime
        self.name = name
        self.eager = eager
        self.last_seq = 0
        self._pending: list[tuple[int, object]] = []
        self.waited_events: list[_FakeEvent] = []

    def enqueue(self, fn) -> None:
        if self.eager:
            fn()
            return
        self.last_seq += 1
        self._pending.append((self.last_seq, fn))

    def flush_until(self, seq: int) -> None:
        remaining = []
        for op_seq, fn in self._pending:
            if op_seq <= seq:
                fn()
            else:
                remaining.append((op_seq, fn))
        self._pending = remaining

    def flush_all(self) -> None:
        ops = self._pending
        self._pending = []
        for _, fn in ops:
            fn()

    def wait_event(self, event: _FakeEvent) -> None:
        self.waited_events.append(event)
        if event.stream is None or event.stream is self:
            return
        target_stream = event.stream
        target_seq = event.seq
        if self.eager:
            target_stream.flush_until(target_seq)
        else:
            self.enqueue(lambda: target_stream.flush_until(target_seq))

    def wait_stream(self, other: "_FakeStream") -> None:
        if other is self:
            return
        ev = _FakeEvent(self._runtime)
        ev.record(other)
        self.wait_event(ev)


class _FakePinnedTensor(torch.Tensor):
    """CPU tensor subclass that defers non_blocking D2H copies onto fake async streams."""

    _runtime: "_FakeCudaRuntime"

    @staticmethod
    def __new__(cls, data: torch.Tensor, runtime: "_FakeCudaRuntime"):
        obj = torch.Tensor._make_subclass(cls, data, require_grad=False)
        obj._runtime = runtime
        return obj

    def copy_(self, src: torch.Tensor, non_blocking: bool = False):
        stream = self._runtime.current_stream
        if non_blocking and not stream.eager:
            # Snapshot source data at enqueue time; materialize into host buffer only
            # when a consumer waits on the stream/event or synchronizes.
            snapshot = src.detach().clone()

            def _complete_copy():
                super(_FakePinnedTensor, self).copy_(snapshot, non_blocking=False)

            stream.enqueue(_complete_copy)
            return self
        return super().copy_(src, non_blocking=non_blocking)


class _FakeDeviceTensor(torch.Tensor):
    """CPU tensor subclass that accepts record_stream() to exercise offload without CUDA."""

    @staticmethod
    def __new__(cls, data: torch.Tensor, *, requires_grad: bool = False):
        return torch.Tensor._make_subclass(cls, data, require_grad=requires_grad)

    def record_stream(self, stream) -> None:
        return None


class _FakeCudaRuntime:
    """Patches only the external torch.cuda runtime boundary for deterministic CPU tests."""

    def __init__(self):
        self.default_stream = _FakeStream(self, "default", eager=True)
        self.current_stream = self.default_stream
        self._streams = [self.default_stream]

    def make_stream(self, name: str) -> _FakeStream:
        stream = _FakeStream(self, name, eager=False)
        self._streams.append(stream)
        return stream

    @contextlib.contextmanager
    def stream_ctx(self, stream: _FakeStream):
        prev = self.current_stream
        self.current_stream = stream
        try:
            yield
        finally:
            self.current_stream = prev

    def synchronize(self) -> None:
        for stream in self._streams:
            stream.flush_all()

    @contextlib.contextmanager
    def patch(self, monkeypatch: pytest.MonkeyPatch):
        real_empty = torch.empty

        def fake_empty(*args, **kwargs):
            if kwargs.pop("pin_memory", False):
                raw = real_empty(*args, **kwargs)
                raw.zero_()
                return _FakePinnedTensor(raw, self)
            return real_empty(*args, **kwargs)

        monkeypatch.setattr(torch, "empty", fake_empty)
        monkeypatch.setattr(torch.cuda, "Event", lambda: _FakeEvent(self))
        monkeypatch.setattr(torch.cuda, "stream", self.stream_ctx)
        monkeypatch.setattr(torch.cuda, "current_stream", lambda: self.current_stream)
        monkeypatch.setattr(torch.cuda, "default_stream", lambda: self.default_stream)
        monkeypatch.setattr(torch.cuda, "synchronize", self.synchronize)
        yield self


class TestOffloadManager:
    """OffloadManager step-level cleanup contract."""

    def test_clear_step_releases_runtime_state_and_preserves_pin_cache(self, manager, monkeypatch):
        # 验证 step 边界清理释放运行态条目并保留可复用的 pinned CPU 缓存。
        monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
        manager.items["text_0_0"] = OffloadItem()
        manager.may_npu_tensors["text_0_1"] = OffloadItem()
        manager.items["other_0_0"] = OffloadItem()
        manager.pin_memory_cache["text_0_0"] = mock.sentinel.pinned_buffer

        manager.clear_step(group="text")

        assert "text_0_0" not in manager.items
        assert "text_0_1" not in manager.may_npu_tensors
        assert "other_0_0" in manager.items
        assert manager.pin_memory_cache["text_0_0"] is mock.sentinel.pinned_buffer

    def test_clear_step_is_noop_without_offload(self, manager):
        # 验证未触发 offload 时 clear_step 安全空转且不报错。
        manager.clear_step()  # no entries; must not raise
        assert not manager.items


class TestAsyncSaveOnCpu:
    """Public async_save_on_cpu correctness, prefetching, and micro-batch release behavior."""

    def test_last_block_waits_for_d2h_before_h2d(self, manager, monkeypatch):
        # 验证末块在反向 H2D 前等待本张量 D2H 完成，避免读到上一轮复用缓冲区的脏数据导致梯度静默算错。
        runtime = _FakeCudaRuntime()
        offload_stream = runtime.make_stream("offload")

        with runtime.patch(monkeypatch):
            # CPU test covers the is_slice_tensor=True (Tensor.copy_) branch by holding D2H in
            # flight until waited on (snapshot at enqueue models host-buffer ordering only);
            # the contiguous storage().copy_ main path is covered by TestAsyncSaveOnCpuCuda.
            for value in (1.0, 2.0):
                expected_grad = 2.0 * value
                base0 = _FakeDeviceTensor(torch.full((6,), value))
                base1 = _FakeDeviceTensor(torch.full((6,), value))
                x0 = _FakeDeviceTensor(base0[:4].detach(), requires_grad=True)
                x1 = _FakeDeviceTensor(base1[:4].detach(), requires_grad=True)

                with async_save_on_cpu(
                    h2d_stream=offload_stream,
                    d2h_stream=offload_stream,
                    block_idx=0,
                    group="text",
                    custom_check_fn=lambda t, p=x0.data_ptr(): t.data_ptr() == p,
                    prefetch=True,
                    reserve_pin_memory=True,
                ):
                    h = x0.pow(2)

                with async_save_on_cpu(
                    h2d_stream=offload_stream,
                    d2h_stream=offload_stream,
                    block_idx=1,
                    group="text",
                    custom_check_fn=lambda t, p=x1.data_ptr(): t.data_ptr() == p,
                    prefetch=True,
                    reserve_pin_memory=True,
                ):
                    h = h + x1.pow(2)

                h.sum().backward()

                # Block 0 (x0) has its D2H waited by block 1's pack; assert it for cache-reuse regression.
                assert torch.allclose(x0.grad, torch.full_like(x0, expected_grad))
                # Block 1 (x1, last block) discriminates the fix: without waiting on d2h_event before H2D,
                # iter 0 reads zeros (grad=0.0 != 2.0) and iter 1 reads stale 1.0 (grad=2.0 != 4.0).
                assert torch.allclose(x1.grad, torch.full_like(x1, expected_grad))
                runtime.synchronize()

    def test_non_contiguous_blocks_prefetch_previous_block(self, manager, monkeypatch):
        # 验证非连续块号 [0, 2, 5] 在反向时能正确预取前一个已记录块，而非误查 block_idx - 1。
        runtime = _FakeCudaRuntime()
        offload_stream = runtime.make_stream("offload")

        with runtime.patch(monkeypatch):
            blocks = [0, 2, 5]
            inputs = []
            h: torch.Tensor | None = None
            for idx, val in zip(blocks, [1.5, 2.5, 3.5]):
                x = _FakeDeviceTensor(torch.full((4,), val), requires_grad=True)
                inputs.append(x)
                with async_save_on_cpu(
                    h2d_stream=offload_stream,
                    d2h_stream=offload_stream,
                    block_idx=idx,
                    group="text",
                    custom_check_fn=lambda t, p=x.data_ptr(): t.data_ptr() == p,
                    prefetch=True,
                    reserve_pin_memory=True,
                ):
                    term = x.pow(2)
                    h = term if h is None else h + term

            assert h is not None
            assert set(manager.items.keys()) == {"text_0_0", "text_2_0", "text_5_0"}

            prefetched_keys: list[str] = []
            orig_get = manager.get

            def record_get(key):
                prefetched_keys.append(key)
                return orig_get(key)

            monkeypatch.setattr(manager, "get", record_get)

            h.sum().backward()

            # Non-contiguous prefetch keys discriminate the fix (gradients still match even on sync fallback).
            assert prefetched_keys == ["text_2_0", "text_0_0"]
            for x, val in zip(inputs, [1.5, 2.5, 3.5]):
                assert torch.allclose(x.grad, torch.full_like(x, 2.0 * val))

    def test_multi_microbatch_releases_all_blocks_without_step_clear(self, manager, monkeypatch):
        # 验证连续多 micro-batch 反向后首块与末块均从运行态字典释放，且单块场景不膨胀 pin_memory_cache。
        runtime = _FakeCudaRuntime()
        offload_stream = runtime.make_stream("offload")

        with runtime.patch(monkeypatch):
            # Case 1: multi-block [0, 1, 2] across two micro-batches without calling clear_step().
            for mb in range(2):
                val = float(mb + 1)
                xs = [_FakeDeviceTensor(torch.full((4,), val + i), requires_grad=True) for i in range(3)]
                h: torch.Tensor | None = None
                for block_idx, x in enumerate(xs):
                    with async_save_on_cpu(
                        h2d_stream=offload_stream,
                        d2h_stream=offload_stream,
                        block_idx=block_idx,
                        group="text",
                        custom_check_fn=lambda t, p=x.data_ptr(): t.data_ptr() == p,
                        prefetch=True,
                        reserve_pin_memory=True,
                    ):
                        term = x.pow(2)
                        h = term if h is None else h + term

                assert h is not None
                h.sum().backward()

                assert not manager.items
                assert not manager.may_npu_tensors
                assert "text" not in manager.getcnt
                for i, x in enumerate(xs):
                    assert torch.allclose(x.grad, torch.full_like(x, 2.0 * (val + i)))

            assert set(manager.pin_memory_cache.keys()) == {"text_0_0", "text_1_0", "text_2_0"}

            # Case 2: single-block [0] across two micro-batches must reuse pin_memory key "single_0_0".
            for mb in range(2):
                val = float(mb + 3)
                x = _FakeDeviceTensor(torch.full((4,), val), requires_grad=True)
                with async_save_on_cpu(
                    h2d_stream=offload_stream,
                    d2h_stream=offload_stream,
                    block_idx=0,
                    group="single",
                    custom_check_fn=lambda t, p=x.data_ptr(): t.data_ptr() == p,
                    prefetch=True,
                    reserve_pin_memory=True,
                ):
                    loss = x.pow(2).sum()

                loss.backward()

                assert not manager.items
                assert not manager.may_npu_tensors
                assert "single" not in manager.getcnt
                assert torch.allclose(x.grad, torch.full_like(x, 2.0 * val))

            single_cache_keys = {k for k in manager.pin_memory_cache if k.startswith("single_")}
            assert single_cache_keys == {"single_0_0"}

            # Even after all runtime dicts were emptied per micro-batch, clear_step() still drains once at step end.
            sync_calls = 0
            orig_sync = torch.cuda.synchronize

            def count_sync():
                nonlocal sync_calls
                sync_calls += 1
                orig_sync()

            monkeypatch.setattr(torch.cuda, "synchronize", count_sync)
            manager.clear_step()
            assert sync_calls == 1
            # A subsequent clear_step() with no offload activity is a no-op.
            manager.clear_step()
            assert sync_calls == 1


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
class TestAsyncSaveOnCpuCuda:
    """Deterministic CUDA stream-race regression tests on real GPU hardware."""

    def test_last_block_d2h_h2d_race_deterministic_on_cuda(self, manager):
        # 在真实 CUDA 流上用 torch.cuda._sleep（私有 API，仅用于稳定拉长末块 D2H 窗口）验证连续张量主路径反向不读到上一轮旧激活。
        offload_stream = torch.cuda.Stream()
        try:
            # Micro-batch 0 populates pin_memory_cache["cuda_race_0_0"] with 1.0.
            x0 = torch.full((1024, 1024), 1.0, device="cuda", dtype=torch.float32, requires_grad=True)
            with async_save_on_cpu(
                h2d_stream=offload_stream,
                d2h_stream=offload_stream,
                block_idx=0,
                group="cuda_race",
                custom_check_fn=lambda t: t.data_ptr() == x0.data_ptr(),
                prefetch=True,
                reserve_pin_memory=True,
            ):
                loss0 = x0.pow(2).sum()
            loss0.backward()
            torch.cuda.synchronize()
            assert torch.allclose(x0.grad, torch.full_like(x0, 2.0))

            # Micro-batch 1 delays offload_stream before packing x1=2.0 so D2H stays in flight
            # when default stream immediately enters backward and unpacks block 0.
            x1 = torch.full((1024, 1024), 2.0, device="cuda", dtype=torch.float32, requires_grad=True)
            with torch.cuda.stream(offload_stream):
                torch.cuda._sleep(200_000_000)

            with async_save_on_cpu(
                h2d_stream=offload_stream,
                d2h_stream=offload_stream,
                block_idx=0,
                group="cuda_race",
                custom_check_fn=lambda t: t.data_ptr() == x1.data_ptr(),
                prefetch=True,
                reserve_pin_memory=True,
            ):
                loss1 = x1.pow(2).sum()
            loss1.backward()
            torch.cuda.synchronize()

            # Without waiting for d2h_event before H2D, default stream reads stale 1.0 from
            # pin_memory_cache and produces grad == 2.0 instead of 4.0.
            assert torch.allclose(x1.grad, torch.full_like(x1, 4.0))
        finally:
            manager.clear(group="cuda_race", clear_pin_memory_cache=True)
