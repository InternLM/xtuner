"""Unit tests for sandbox cold-start optimizations."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
from mini_agent import ArchiveInstall, HarnessSpec

import xtuner.v1.rl.agent_loop.trial_agent_loop.sandbox.client as client_mod
import xtuner.v1.rl.agent_loop.trial_agent_loop.sandbox.install as install_mod
from xtuner.v1.rl.agent_loop.trial_agent_loop.sandbox.client import (
    EnvGatewayClient,
    OpenSandboxClient,
    _wait_ready_poll_delay,
)
from xtuner.v1.rl.agent_loop.trial_agent_loop.sandbox.install import _read_bundle_bytes, install_archive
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
    cached_files = list(cache_dir.glob("*runtime-test.tar.gz"))
    assert len(cached_files) == 1
    assert cached_files[0].read_bytes() == payload
    assert list(cache_dir.glob(".*.tmp")) == []

    # Second read hits node-local cache without re-writing atomically.
    got2 = _read_bundle_bytes(str(archive))
    assert got2 == payload
    assert len(replace_calls) == 1


def test_unpack_bundle_prefers_pigz_for_gzipped_archives(tmp_path):
    async def _run():
        gz_archive = tmp_path / "runtime.tar.gz"
        gz_archive.write_bytes(b"gz-payload")
        plain_archive = tmp_path / "runtime.tar"
        plain_archive.write_bytes(b"tar-payload")

        rt = object.__new__(SandboxRuntime)
        rt.budgets = SimpleNamespace(request=10.0, command=30.0)
        rt.client = SimpleNamespace(
            upload=AsyncMock(return_value=None),
            exec=AsyncMock(return_value=SimpleNamespace(return_code=0, stderr="")),
        )
        handle = ResourceHandle(name="main", id="sbx-1", url="http://127.0.0.1", token="tok")

        assert await rt._unpack_bundle(handle, str(gz_archive), "/opt/rt") is None
        gz_cmd = rt.client.exec.await_args.args[1]
        assert "command -v pigz" in gz_cmd
        assert "tar --use-compress-program=pigz -xf" in gz_cmd
        assert "else tar -xf" in gz_cmd

        assert await rt._unpack_bundle(handle, str(plain_archive), "/opt/rt") is None
        plain_cmd = rt.client.exec.await_args.args[1]
        assert "pigz" not in plain_cmd
        assert "tar -xf" in plain_cmd

    asyncio.run(_run())


def test_install_archive_prefers_pigz_and_node_cache(tmp_path, monkeypatch):
    async def _run():
        monkeypatch.setattr(install_mod, "_NODE_CACHE_MIN_BYTES", 8)
        cache_dir = tmp_path / "cache"
        monkeypatch.setenv("XTUNER_RUNTIME_CACHE_DIR", str(cache_dir))

        gz_archive = tmp_path / "runtime.tar.gz"
        gz_archive.write_bytes(b"0123456789abcdef")

        client = SimpleNamespace(
            upload=AsyncMock(return_value=None),
            exec=AsyncMock(return_value=SimpleNamespace(return_code=0, stderr="")),
        )
        handle = ResourceHandle(name="main", id="sbx-1", url="http://127.0.0.1", token="tok")
        step = ArchiveInstall(source=str(gz_archive), dest="/opt/rt", world_readable=True)

        assert await install_archive(client, handle, step, timeout=10.0) is None
        cmd = client.exec.await_args.args[1]
        assert "command -v pigz" in cmd
        assert "tar --no-same-owner --use-compress-program=pigz -xf" in cmd
        assert "chmod -R a+rX /opt/rt" in cmd
        assert len(list(cache_dir.glob("*runtime.tar.gz"))) == 1

    asyncio.run(_run())
