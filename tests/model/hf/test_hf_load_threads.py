"""HF weight-loading CPU thread scoping behavior tests.

- TestHFLoadCpuThreadsPolicy
  - test_auto_default_respects_host_share_affinity_and_cap
  - test_env_override_disable_and_validation
  - test_context_boosts_and_restores_on_normal_exception_and_nesting
- TestCheckpointIOFromHfThreadScoping
  - test_from_hf_and_prepare_hf_boost_inside_and_restore_after_success_and_error
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.nn as nn
from pydantic import ConfigDict
from safetensors.torch import save_file

from xtuner.v1.model.core.base import BaseModel as CoreBaseModel
from xtuner.v1.model.core.base import CheckpointExtension
from xtuner.v1.model.core.types import HeadConfig, XTunerBaseModelConfig
from xtuner.v1.model.hf import PreparedHFParams, StandardHFWeightAdapter, bind_hf_checkpoint_io
from xtuner.v1.utils.load_spec import LoadSpec
from xtuner.v1.utils.loader import HFCheckpointLoader
from xtuner.v1.utils.process import get_hf_load_num_threads, hf_load_cpu_threads


class _TinyModelConfig(XTunerBaseModelConfig):
    model_config = ConfigDict(extra="forbid")
    head_config: HeadConfig = HeadConfig()
    hidden_size: int = 8


class _TinyModel(CoreBaseModel):
    """Minimal execution-domain model for real safetensors thread-scoping
    tests."""

    config: _TinyModelConfig

    def __init__(self) -> None:
        super().__init__(_TinyModelConfig(compile_cfg=False), checkpoint_io=None)
        self.proj = nn.Linear(8, 8, bias=False)
        self.embed_tokens = nn.Embedding(16, 8)
        self.lm_head = nn.Linear(8, 16, bias=False)


class _ThreadRecorderExtension(CheckpointExtension):
    """Record active PyTorch CPU thread count inside real HF weight
    decoding."""

    def __init__(self, *, fail_on_key: str | None = None) -> None:
        self.observed_threads: list[int] = []
        self._fail_on_key = fail_on_key

    def decode_loaded_tensor(
        self,
        hf_key: str,
        tensor: torch.Tensor,
        checkpoint_loader: Any,
        *,
        rows: tuple[int, int] | None = None,
    ) -> torch.Tensor:
        del checkpoint_loader, rows
        self.observed_threads.append(torch.get_num_threads())
        if self._fail_on_key is not None and hf_key == self._fail_on_key:
            raise RuntimeError(f"injected failure on {hf_key}")
        return tensor

    def load_custom_param(self, param: torch.Tensor, spec: LoadSpec, loader: HFCheckpointLoader) -> list[str] | None:
        del param, spec, loader
        return None


def _write_tiny_checkpoint(ckpt_dir: Path) -> None:
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    save_file(
        {
            "model.proj.weight": torch.ones((8, 8), dtype=torch.float32),
            "model.embed_tokens.weight": torch.ones((16, 8), dtype=torch.float32),
            "model.lm_head.weight": torch.ones((16, 8), dtype=torch.float32),
        },
        str(ckpt_dir / "model.safetensors"),
    )


class TestHFLoadCpuThreadsPolicy:
    """HF 加载 CPU 线程数解析策略与上下文恢复契约测试."""

    def test_auto_default_respects_host_share_affinity_and_cap(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # 未设 XTUNER_HF_LOAD_THREADS 时自动取 min(16, affinity, max(1, host // LOCAL_WORLD_SIZE))。
        # 示例:
        #   NUMA 绑核 H200 (host=192, affinity=64, LOCAL_WORLD_SIZE=8) -> 16
        #   cgroup 限核容器 (host=128, affinity=4, LOCAL_WORLD_SIZE=1) -> 4
        #   8 核 8 卡容器 (host=8, affinity=8, LOCAL_WORLD_SIZE=8) -> 1
        monkeypatch.delenv("XTUNER_HF_LOAD_THREADS", raising=False)
        monkeypatch.setenv("LOCAL_WORLD_SIZE", "8")
        monkeypatch.setattr(os, "cpu_count", lambda: 192)
        if hasattr(os, "sched_getaffinity"):
            monkeypatch.setattr(os, "sched_getaffinity", lambda _pid: set(range(64)))
        assert get_hf_load_num_threads() == 16

        monkeypatch.setenv("LOCAL_WORLD_SIZE", "1")
        monkeypatch.setattr(os, "cpu_count", lambda: 128)
        if hasattr(os, "sched_getaffinity"):
            monkeypatch.setattr(os, "sched_getaffinity", lambda _pid: set(range(4)))
            assert get_hf_load_num_threads() == 4

        monkeypatch.setenv("LOCAL_WORLD_SIZE", "8")
        monkeypatch.setattr(os, "cpu_count", lambda: 8)
        if hasattr(os, "sched_getaffinity"):
            monkeypatch.setattr(os, "sched_getaffinity", lambda _pid: set(range(8)))
        assert get_hf_load_num_threads() == 1

    def test_env_override_disable_and_validation(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # 显式正整数生效，'0'/'off'/'none' 禁用，非法值立即抛 ValueError。
        monkeypatch.setenv("XTUNER_HF_LOAD_THREADS", "6")
        assert get_hf_load_num_threads() == 6

        for disabled in ("0", "off", "OFF", "none", "null", "false", "  "):
            monkeypatch.setenv("XTUNER_HF_LOAD_THREADS", disabled)
            assert get_hf_load_num_threads() is None

        for invalid in ("-1", "abc", "1.5"):
            monkeypatch.setenv("XTUNER_HF_LOAD_THREADS", invalid)
            with pytest.raises(ValueError, match="XTUNER_HF_LOAD_THREADS"):
                get_hf_load_num_threads()

    def test_context_boosts_and_restores_on_normal_exception_and_nesting(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # 上下文内临时抬升线程数，正常返回、异常退出及嵌套调用后均严格恢复原值；自动模式不降级更高调用方设置。
        # 示例:
        #   prev=1, XTUNER_HF_LOAD_THREADS=4 -> with 内为 4，退出（含异常）后恢复 1
        #   prev=6, 自动默认 target=4 -> 保持 6 不降级；显式 XTUNER_HF_LOAD_THREADS=2 -> 内为 2，退出恢复 6
        orig_threads = torch.get_num_threads()
        try:
            torch.set_num_threads(1)
            monkeypatch.setenv("XTUNER_HF_LOAD_THREADS", "4")
            with hf_load_cpu_threads() as active:
                assert active == 4
                assert torch.get_num_threads() == 4
                with hf_load_cpu_threads() as inner:
                    assert inner == 4
                    assert torch.get_num_threads() == 4
                assert torch.get_num_threads() == 4
            assert torch.get_num_threads() == 1

            with pytest.raises(RuntimeError, match="boom"):
                with hf_load_cpu_threads():
                    assert torch.get_num_threads() == 4
                    raise RuntimeError("boom")
            assert torch.get_num_threads() == 1

            # 自动模式不把调用方更高的线程数（6）往下降（4）。
            torch.set_num_threads(6)
            monkeypatch.delenv("XTUNER_HF_LOAD_THREADS", raising=False)
            monkeypatch.setenv("LOCAL_WORLD_SIZE", "1")
            monkeypatch.setattr(os, "cpu_count", lambda: 4)
            if hasattr(os, "sched_getaffinity"):
                monkeypatch.setattr(os, "sched_getaffinity", lambda _pid: set(range(4)))
            with hf_load_cpu_threads() as active:
                assert active == 6
                assert torch.get_num_threads() == 6
            assert torch.get_num_threads() == 6

            # 显式配置（2）允许指定任意目标线程数并在退出后恢复原值（6）。
            monkeypatch.setenv("XTUNER_HF_LOAD_THREADS", "2")
            with hf_load_cpu_threads() as active:
                assert active == 2
                assert torch.get_num_threads() == 2
            assert torch.get_num_threads() == 6
        finally:
            torch.set_num_threads(orig_threads)


class TestCheckpointIOFromHfThreadScoping:
    """真实 CheckpointIO.from_hf 与 prepare_hf 加载窗口的线程隔离集成测试."""

    def test_from_hf_and_prepare_hf_boost_inside_and_restore_after_success_and_error(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # 真实 safetensors 走 from_hf / prepare_hf 时，加载回调内观测到抬升后线程数，退出（含异常）立刻恢复为 1。
        # 示例:
        #   进程保持 torch.set_num_threads(1), XTUNER_HF_LOAD_THREADS=4
        #   from_hf / prepare_hf 内部 decode_loaded_tensor 观测线程均为 4，返回与抛错后均恢复为 1
        ckpt_dir = tmp_path / "tiny_hf"
        _write_tiny_checkpoint(ckpt_dir)

        orig_threads = torch.get_num_threads()
        try:
            torch.set_num_threads(1)
            monkeypatch.setenv("XTUNER_HF_LOAD_THREADS", "4")

            # 1) from_hf 正常路径：内部抬升至 4，退出恢复 1。
            model = _TinyModel()
            ext = _ThreadRecorderExtension()
            cio = bind_hf_checkpoint_io(
                model,
                adapter=StandardHFWeightAdapter(prefix="model.", unprefixed_roots=()),
                extension=ext,
            )
            loaded, unloaded, missing = cio.from_hf(ckpt_dir, strict=True, load_device="cpu")
            assert len(loaded) == 3 and not unloaded and not missing
            assert ext.observed_threads == [4, 4, 4]
            assert torch.get_num_threads() == 1

            # 2) prepare_hf 正常路径：内部抬升至 4，退出恢复 1。
            ext_prepare = _ThreadRecorderExtension()
            cio_prepare = bind_hf_checkpoint_io(
                _TinyModel(),
                adapter=StandardHFWeightAdapter(prefix="model.", unprefixed_roots=()),
                extension=ext_prepare,
            )
            prepared = cio_prepare.prepare_hf(ckpt_dir, strict=True)
            assert isinstance(prepared, PreparedHFParams)
            assert len(prepared.loaded_keys) == 3
            assert ext_prepare.observed_threads == [4, 4, 4]
            assert torch.get_num_threads() == 1

            # 3) from_hf 异常路径：中途失败后仍严格恢复为 1。
            ext_fail = _ThreadRecorderExtension(fail_on_key="model.proj.weight")
            cio_fail = bind_hf_checkpoint_io(
                _TinyModel(),
                adapter=StandardHFWeightAdapter(prefix="model.", unprefixed_roots=()),
                extension=ext_fail,
            )
            with pytest.raises(RuntimeError, match="injected failure"):
                cio_fail.from_hf(ckpt_dir, strict=True, load_device="cpu")
            assert ext_fail.observed_threads == [4]
            assert torch.get_num_threads() == 1

            # 4) XTUNER_HF_LOAD_THREADS=off 显式关闭时，全程维持 1 线程。
            monkeypatch.setenv("XTUNER_HF_LOAD_THREADS", "off")
            ext_off = _ThreadRecorderExtension()
            cio_off = bind_hf_checkpoint_io(
                _TinyModel(),
                adapter=StandardHFWeightAdapter(prefix="model.", unprefixed_roots=()),
                extension=ext_off,
            )
            cio_off.from_hf(ckpt_dir, strict=True, load_device="cpu")
            assert ext_off.observed_threads == [1, 1, 1]
            assert torch.get_num_threads() == 1
        finally:
            torch.set_num_threads(orig_threads)
