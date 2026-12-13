"""Unit tests for sandbox cold-start optimizations."""

from __future__ import annotations

import asyncio
import errno
import logging
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest
from mini_agent import ArchiveInstall, HarnessSpec

import xtuner.v1.rl.agent_loop.trial_agent_loop.sandbox.client as client_mod
import xtuner.v1.rl.agent_loop.trial_agent_loop.sandbox.install as install_mod
from xtuner.v1.rl.agent_loop.trial_agent_loop.sandbox.client import (
    EnvGatewayClient,
    OpenSandboxClient,
    _wait_ready_poll_delay,
)
from xtuner.v1.rl.agent_loop.trial_agent_loop.sandbox.install import (
    _build_tar_extract_cmd,
    _read_bundle_bytes,
    install_archive,
)
from xtuner.v1.rl.agent_loop.trial_agent_loop.sandbox.runtime import SandboxRuntime
from xtuner.v1.rl.agent_loop.trial_agent_loop.sandbox.types import ResourceHandle, SandboxRuntimeConfig


def test_wait_ready_poll_delay_schedule():
    delays = [_wait_ready_poll_delay(i) for i in range(13)]
    assert delays == [0.25, 0.25, 0.25, 0.25, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 1.0, 1.0, 1.0]


def test_opensandbox_wait_ready_uses_progressive_polling(tmp_path, monkeypatch):
    async def _run():
        cred = tmp_path / "cred"
        cred.write_text("test-key")
        cfg = SandboxRuntimeConfig(
            backend="opensandbox",
            platform="dbox",
            endpoint="http://127.0.0.1:8080",
            project="proj",
            credential_file=str(cred),
            harness=HarnessSpec("mini_swe"),
        )
        client = OpenSandboxClient(cfg, session_id="sid-1")
        handle = ResourceHandle(name="main", id="sbx-1", url="http://127.0.0.1:8080", token="tok")

        sleeps: list[float] = []

        async def fake_sleep(delay: float) -> None:
            sleeps.append(delay)

        monkeypatch.setattr(client_mod.asyncio, "sleep", fake_sleep)

        polls = 0

        async def fake_get_info(sandbox_id: str, *, timeout: float):
            nonlocal polls
            polls += 1
            return {"state": "running"} if polls > 11 else {"state": "pending"}

        async def fake_req(method: str, path: str, *, timeout: float, **kwargs):
            return httpx.Response(200, text="ok", request=httpx.Request(method, "http://127.0.0.1:8080" + path))

        client.get_info = fake_get_info  # type: ignore[method-assign]
        client._req = fake_req  # type: ignore[method-assign]
        try:
            assert await client.wait_ready(handle, timeout=30.0) is None
            assert sleeps == [0.25, 0.25, 0.25, 0.25, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 1.0]
        finally:
            await client.aclose()

    asyncio.run(_run())


def test_env_gateway_wait_ready_uses_progressive_polling(tmp_path, monkeypatch):
    async def _run():
        cred = tmp_path / "cred"
        cred.write_text("ak:sk")
        cfg = SandboxRuntimeConfig(
            backend="env_gateway",
            endpoint="http://127.0.0.1:8080",
            project="proj",
            credential_file=str(cred),
            harness=HarnessSpec("mini_swe"),
        )
        client = EnvGatewayClient(cfg)
        handle = ResourceHandle(name="main", id="env-1", url="http://127.0.0.1:9000", token="tok")

        sleeps: list[float] = []

        async def fake_sleep(delay: float) -> None:
            sleeps.append(delay)

        monkeypatch.setattr(client_mod.asyncio, "sleep", fake_sleep)

        polls = 0

        async def fake_req(method: str, url: str, *, timeout: float, **kwargs):
            nonlocal polls
            if url.endswith("/health"):
                return httpx.Response(200, json={"ok": True}, request=httpx.Request(method, url))
            polls += 1
            status = "ready" if polls > 6 else "creating"
            return httpx.Response(
                200,
                json={"status": status, "url": handle.url},
                request=httpx.Request(method, url),
            )

        client._req = fake_req  # type: ignore[method-assign]
        try:
            assert await client.wait_ready(handle, timeout=30.0) is None
            assert sleeps == [0.25, 0.25, 0.25, 0.25, 0.5, 0.5]
        finally:
            await client.aclose()

    asyncio.run(_run())


def test_read_bundle_bytes_node_local_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(install_mod, "_NODE_CACHE_MIN_BYTES", 16)
    cache_dir = tmp_path / "cache"
    monkeypatch.setenv("XTUNER_RUNTIME_CACHE_DIR", str(cache_dir))

    small = tmp_path / "small.tar.gz"
    small.write_bytes(b"tiny")
    assert _read_bundle_bytes(str(small)) == b"tiny"
    assert not cache_dir.exists()

    archive = tmp_path / "runtime-test.tar.gz"
    payload = b"0123456789abcdef" * 4
    archive.write_bytes(payload)

    replace_calls: list[tuple[str, str]] = []
    orig_replace = install_mod.os.replace

    def spy_replace(src, dst):
        replace_calls.append((str(src), str(dst)))
        return orig_replace(src, dst)

    monkeypatch.setattr(install_mod.os, "replace", spy_replace)

    got1 = _read_bundle_bytes(str(archive))
    assert got1 == payload
    assert len(replace_calls) == 1
    cached_files = list(cache_dir.glob("*.bundle"))
    assert len(cached_files) == 1
    assert cached_files[0].read_bytes() == payload
    assert list(cache_dir.glob(".*.tmp")) == []

    # Second read hits node-local cache without re-writing atomically.
    got2 = _read_bundle_bytes(str(archive))
    assert got2 == payload
    assert len(replace_calls) == 1


def test_read_bundle_bytes_single_flight_flock(tmp_path, monkeypatch):
    monkeypatch.setattr(install_mod, "_NODE_CACHE_MIN_BYTES", 16)
    cache_dir = tmp_path / "cache"
    monkeypatch.setenv("XTUNER_RUNTIME_CACHE_DIR", str(cache_dir))

    archive = tmp_path / "runtime.tar.gz"
    payload = b"single-flight-data-" * 4
    archive.write_bytes(payload)

    source_reads = 0
    read_lock = threading.Lock()
    orig_read_bytes = Path.read_bytes

    def counting_read_bytes(self: Path) -> bytes:
        nonlocal source_reads
        if self == archive:
            with read_lock:
                source_reads += 1
            time.sleep(0.05)
        return orig_read_bytes(self)

    monkeypatch.setattr(Path, "read_bytes", counting_read_bytes)

    workers = 8
    barrier = threading.Barrier(workers)

    def _call(_idx: int) -> bytes:
        barrier.wait()
        return _read_bundle_bytes(str(archive))

    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(_call, range(workers)))

    assert results == [payload] * workers
    assert source_reads == 1
    assert len(list(cache_dir.glob("*.bundle"))) == 1


def test_read_bundle_bytes_write_error_cleans_tmp_and_warns_once(tmp_path, monkeypatch, caplog):
    monkeypatch.setattr(install_mod, "_NODE_CACHE_MIN_BYTES", 16)
    cache_dir = tmp_path / "cache-enospc"
    monkeypatch.setenv("XTUNER_RUNTIME_CACHE_DIR", str(cache_dir))

    archive = tmp_path / "runtime.tar.gz"
    payload = b"0123456789abcdef" * 4
    archive.write_bytes(payload)

    orig_write_bytes = Path.write_bytes

    def fail_tmp_write(self: Path, data: bytes) -> int:
        if self.parent == cache_dir and self.suffix == ".tmp":
            orig_write_bytes(self, b"partial-before-enospc")
            raise OSError(errno.ENOSPC, "No space left on device")
        return orig_write_bytes(self, data)

    monkeypatch.setattr(Path, "write_bytes", fail_tmp_write)

    with caplog.at_level(logging.WARNING, logger=install_mod.logger.name):
        assert _read_bundle_bytes(str(archive)) == payload
        assert _read_bundle_bytes(str(archive)) == payload

    assert list(cache_dir.glob("*.tmp")) == []
    assert list(cache_dir.glob(".*.tmp")) == []
    assert list(cache_dir.glob("*.bundle")) == []
    warnings = [r for r in caplog.records if str(cache_dir) in r.getMessage()]
    assert len(warnings) == 1


def test_read_bundle_bytes_prunes_stale_versions_and_propagates_source_errors(tmp_path, monkeypatch):
    monkeypatch.setattr(install_mod, "_NODE_CACHE_MIN_BYTES", 16)
    cache_dir = tmp_path / "cache-prune"
    monkeypatch.setenv("XTUNER_RUNTIME_CACHE_DIR", str(cache_dir))

    archive = tmp_path / "runtime.tar.gz"
    other = tmp_path / "other.tar.gz"
    payload_v1 = b"v1-runtime-archive-" * 2
    payload_v2 = b"v2-updated-runtime-archive-" * 2
    other_payload = b"other-runtime-payload-" * 2
    archive.write_bytes(payload_v1)
    other.write_bytes(other_payload)

    assert _read_bundle_bytes(str(archive)) == payload_v1
    assert _read_bundle_bytes(str(other)) == other_payload
    assert len(list(cache_dir.glob("*.bundle"))) == 2

    archive.write_bytes(payload_v2)
    os.utime(archive, ns=(archive.stat().st_atime_ns, archive.stat().st_mtime_ns + 1_000_000))
    assert _read_bundle_bytes(str(archive)) == payload_v2

    bundles = sorted(cache_dir.glob("*.bundle"))
    assert len(bundles) == 2
    assert {b.read_bytes() for b in bundles} == {payload_v2, other_payload}

    with pytest.raises(FileNotFoundError):
        _read_bundle_bytes(str(tmp_path / "missing.tar.gz"))


def test_build_tar_extract_cmd_is_gzip_and_owner_flags():
    gz_cmd = _build_tar_extract_cmd("/tmp/a.tar", "/opt/rt", is_gzip=True, no_same_owner=False)
    assert gz_cmd.startswith("if command -v pigz")
    assert "tar --use-compress-program=pigz -xf /tmp/a.tar -C /opt/rt" in gz_cmd

    gz_owner_cmd = _build_tar_extract_cmd("/tmp/a.tar", "/opt/rt", is_gzip=True, no_same_owner=True)
    assert "tar --no-same-owner --use-compress-program=pigz -xf /tmp/a.tar -C /opt/rt" in gz_owner_cmd

    plain_cmd = _build_tar_extract_cmd("/tmp/a.tar", "/opt/rt", is_gzip=False, no_same_owner=True)
    assert plain_cmd == "tar --no-same-owner -xf /tmp/a.tar -C /opt/rt"


def test_unpack_bundle_uses_gzip_magic_and_skips_node_cache(tmp_path, monkeypatch):
    async def _run():
        monkeypatch.setattr(install_mod, "_NODE_CACHE_MIN_BYTES", 8)
        cache_dir = tmp_path / "cache"
        monkeypatch.setenv("XTUNER_RUNTIME_CACHE_DIR", str(cache_dir))

        gz_upper = tmp_path / "RUNTIME.TAR.GZ"
        gz_upper.write_bytes(b"\x1f\x8b\x08\x00gz-uppercase")
        gz_no_ext = tmp_path / "sha256_content_addressed_blob"
        gz_no_ext.write_bytes(b"\x1f\x8b\x08\x00gz-no-ext")
        misnamed_plain = tmp_path / "misnamed.tar.gz"
        misnamed_plain.write_bytes(b"plain-tar-not-gzip")

        rt = object.__new__(SandboxRuntime)
        rt.budgets = SimpleNamespace(request=10.0, command=30.0)
        rt.client = SimpleNamespace(
            upload=AsyncMock(return_value=None),
            exec=AsyncMock(return_value=SimpleNamespace(return_code=0, stderr="")),
        )
        handle = ResourceHandle(name="main", id="sbx-1", url="http://127.0.0.1", token="tok")

        for path in (gz_upper, gz_no_ext):
            assert await rt._unpack_bundle(handle, str(path), "/opt/rt") is None
            gz_cmd = rt.client.exec.await_args.args[1]
            assert "command -v pigz" in gz_cmd
            assert "tar --use-compress-program=pigz -xf" in gz_cmd
            assert "else tar -xf" in gz_cmd

        assert await rt._unpack_bundle(handle, str(misnamed_plain), "/opt/rt") is None
        plain_cmd = rt.client.exec.await_args.args[1]
        assert "pigz" not in plain_cmd
        assert "tar -xf" in plain_cmd
        assert not cache_dir.exists()

    asyncio.run(_run())


def test_install_archive_prefers_pigz_by_magic_and_node_cache(tmp_path, monkeypatch):
    async def _run():
        monkeypatch.setattr(install_mod, "_NODE_CACHE_MIN_BYTES", 8)
        cache_dir = tmp_path / "cache"
        monkeypatch.setenv("XTUNER_RUNTIME_CACHE_DIR", str(cache_dir))

        gz_no_ext = tmp_path / "runtime_blob"
        gz_no_ext.write_bytes(b"\x1f\x8b\x08\x00" + b"0123456789abcdef")
        misnamed_plain = tmp_path / "fake.tar.gz"
        misnamed_plain.write_bytes(b"not-actually-gzip-0123456789")

        client = SimpleNamespace(
            upload=AsyncMock(return_value=None),
            exec=AsyncMock(return_value=SimpleNamespace(return_code=0, stderr="")),
        )
        handle = ResourceHandle(name="main", id="sbx-1", url="http://127.0.0.1", token="tok")

        step_gz = ArchiveInstall(source=str(gz_no_ext), dest="/opt/rt", world_readable=True)
        assert await install_archive(client, handle, step_gz, timeout=10.0) is None
        cmd_gz = client.exec.await_args.args[1]
        assert "command -v pigz" in cmd_gz
        assert "tar --no-same-owner --use-compress-program=pigz -xf" in cmd_gz
        assert "chmod -R a+rX /opt/rt" in cmd_gz

        step_plain = ArchiveInstall(source=str(misnamed_plain), dest="/opt/rt", world_readable=False)
        assert await install_archive(client, handle, step_plain, timeout=10.0) is None
        cmd_plain = client.exec.await_args.args[1]
        assert "pigz" not in cmd_plain
        assert "tar --no-same-owner -xf" in cmd_plain

        assert len(list(cache_dir.glob("*.bundle"))) == 2

    asyncio.run(_run())
