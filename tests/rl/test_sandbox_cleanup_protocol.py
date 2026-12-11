"""Cleanup ownership through public Runtime/Job APIs and external HTTP faults."""

import asyncio
import json
from builtins import BaseExceptionGroup
from collections import Counter
from dataclasses import replace

import httpx
import pytest
from aiohttp import web
from mini_agent import Failure, HarnessSpec
from sandbox_http_fixture import SandboxPlatform
from test_sandbox_runtime_v3 import context, platform_server

from xtuner.v1.rl.agent_loop.trial_agent_loop.sandbox.jobs import NativeJob
from xtuner.v1.rl.agent_loop.trial_agent_loop.sandbox.runtime import SandboxRuntime
from xtuner.v1.rl.agent_loop.trial_agent_loop.sandbox.types import SandboxRuntimeConfig, cmd
from xtuner.v1.rl.agent_loop.trial_agent_loop.trial.base import ResourceSpec
from xtuner.v1.rl.observability import Observation


def runtime(
    path, url, *, fail_fast=False, backend="opensandbox", platform="dbox", require_clean_exit=False, **budgets
):
    key = path / "key"
    key.write_text("external-test-key")
    return SandboxRuntime(
        SandboxRuntimeConfig(
            endpoint=url,
            project="test",
            credential_file=str(key),
            backend=backend,
            platform=platform,
            command_mode="native" if backend == "opensandbox" else "detached",
                    harness=HarnessSpec("mini_swe"),
                    max_turns=1,
                    tool_user=None,
                    tool_env={},
                    require_clean_exit=require_clean_exit),
        replace(context(path, **budgets), fail_fast=fail_fast),
        ResourceSpec(),
    )


def leaves(error):
    if isinstance(error, BaseExceptionGroup):
        return [leaf for item in error.exceptions for leaf in leaves(item)]
    return [error]


def test_ready_resource_is_deleted_while_another_original_create_is_pending(tmp_path):
    async def scenario():
        slow_post, deleted_a = asyncio.Event(), asyncio.Event()
        calls, deleted = Counter(), set()

        async def platform(request):
            if request.method == "POST":
                name = (await request.json())["image"]["uri"]
                calls[name] += 1
                if name == "B":
                    slow_post.set()
                    # Cross the handoff window without blocking A's deletion.
                    await asyncio.sleep(0.3)
                return web.json_response({"id": name})
            sid = request.path.split("/")[3]
            if request.method == "DELETE":
                deleted.add(sid)
                deleted_a.set()
                return web.Response(status=204)
            if request.path.endswith("/ping"):
                return web.json_response({"ok": True})
            return web.Response(status=404) if sid in deleted else web.json_response({"state": "running"})

        async with platform_server(platform) as url:
            sb = runtime(tmp_path, url, cleanup=0.15, create_rpc=1)

            async def attempt():
                async with sb:
                    assert not isinstance(await sb.acquire("A", image="A"), Failure)
                    await sb.acquire("B", image="B")

            owner = asyncio.create_task(attempt())
            await asyncio.wait_for(slow_post.wait(), 2)
            owner.cancel("body cancellation")
            try:
                await asyncio.wait_for(deleted_a.wait(), 0.1)
                owner.cancel("cleanup wait cancellation")
                with pytest.raises(asyncio.CancelledError):
                    await owner
            finally:
                await asyncio.gather(owner, return_exceptions=True)
            assert deleted == {"A"} and calls == {"A": 1, "B": 1}
            report = json.loads((tmp_path / "cleanup.json").read_text())
            assert report["remaining_ids"] == [] and set(report["unresolved_creates"]) == {"B"}

    asyncio.run(scenario())


def test_concurrent_and_repeated_exit_share_deletion_and_keep_each_waiter_cancel(tmp_path, monkeypatch):
    async def scenario():
        deleting, release = asyncio.Event(), asyncio.Event()
        calls = Counter()

        async def platform(request):
            calls[request.method] += 1
            if request.method == "POST":
                return web.json_response({"id": "same-remote-id"})
            if request.method == "DELETE":
                deleting.set()
                await release.wait()
                return web.Response(status=204)
            if request.path.endswith("/ping"):
                return web.json_response({"ok": True})
            return web.Response(status=404) if release.is_set() else web.json_response({"state": "running"})

        async with platform_server(platform) as url:
            sb = runtime(tmp_path, url, cleanup=2)
            close_http = httpx.AsyncClient.aclose

            async def aclose(client):
                if client is sb.client.http:
                    calls["aclose"] += 1
                await close_http(client)

            monkeypatch.setattr(httpx.AsyncClient, "aclose", aclose)
            await sb.__aenter__()
            first, again, second = await asyncio.gather(
                sb.acquire("A", image="test"), sb.acquire("A", image="test"), sb.acquire("B", image="test")
            )
            assert first == again and second.id == first.id
            one, two = asyncio.create_task(sb._close()), asyncio.create_task(sb._close())
            await asyncio.wait_for(deleting.wait(), 2)
            one.cancel("only first waiter")
            await asyncio.sleep(0)
            assert not one.done() and not two.done()
            with pytest.raises(asyncio.CancelledError):
                await sb.acquire("late", image="test")
            with pytest.raises(asyncio.CancelledError):
                await sb.verify(first, command=cmd("true"), outputs=[])
            release.set()
            with pytest.raises(asyncio.CancelledError, match="only first waiter"):
                await one
            await two
            await sb._close()
            assert await sb.__aexit__(None, None, None) is False
            assert calls["POST"] == 2 and calls["DELETE"] == 1 and calls["aclose"] == 1

    asyncio.run(scenario())


@pytest.mark.parametrize("overlap", [False, True])
def test_explicit_release_and_exit_share_remote_id_and_keep_release_waiter_cancel(tmp_path, overlap):
    async def scenario():
        deleting, finish_delete = asyncio.Event(), asyncio.Event()
        calls = Counter()
        deleted = False

        async def platform(request):
            nonlocal deleted
            calls[request.method] += 1
            if request.method == "POST":
                return web.json_response({"id": "shared-id"})
            if request.method == "DELETE":
                deleting.set()
                await finish_delete.wait()
                deleted = True
                return web.Response(status=204)
            if request.path.endswith("/ping"):
                return web.json_response({"ok": True})
            return web.Response(status=404) if deleted else web.json_response({"state": "running"})

        async with platform_server(platform) as url:
            sb = runtime(tmp_path, url, require_clean_exit=True, cleanup=1)
            await asyncio.gather(sb.acquire("A", image="test"), sb.acquire("B", image="test"))
            release = asyncio.create_task(sb.release("A"))
            await asyncio.wait_for(deleting.wait(), 2)
            close = asyncio.create_task(sb.__aexit__(None, None, None)) if overlap else None
            release.cancel("release waiter cancelled")
            await asyncio.sleep(0)
            release.cancel("release waiter cancelled again")
            assert not release.done()
            finish_delete.set()
            with pytest.raises(asyncio.CancelledError, match="release waiter cancelled"):
                await release
            if close is not None:
                await close
            await sb.__aexit__(None, None, None)
            assert await sb.release("A") is None
            assert sb.cleanup_failure is None
        report = json.loads((tmp_path / "cleanup.json").read_text())
        assert calls["POST"] == 2 and calls["DELETE"] == 1
        assert report["release_status"] == {"A": "DELETED", "B": "DELETED"}
        receipts = report["released_resources"]
        assert receipts["A"]["source"] == "explicit" and receipts["B"]["source"] == "close"
        assert {receipt["sandbox_id"] for receipt in receipts.values()} == {"shared-id"}
        assert report["errors"] == []

    with Observation(tmp_path / "observability", {"session_id": "release-race"}).activate():
        asyncio.run(scenario())
    events = [
        json.loads(line)
        for path in (tmp_path / "observability").glob("events.*.jsonl")
        for line in path.read_text().splitlines()
    ]
    created = {
        row["data"]["resource_name"]: row["data"]["operation_id"]
        for row in events
        if row["event"] == "resource_create_started"
    }
    released = [row["data"] for row in events if row["event"] == "resource_released"]
    assert Counter(row["resource_name"] for row in released) == {"A": 1, "B": 1}
    assert all(
        row["operation_id"] == created[row["resource_name"]] and row["sandbox_id"] == "shared-id" for row in released
    )


@pytest.mark.parametrize("fault", ["exception", "cancel"])
@pytest.mark.parametrize("overlap", [False, True])
def test_release_original_delete_error_survives_exit_even_when_isolated(tmp_path, monkeypatch, fault, overlap):
    async def scenario():
        platform = SandboxPlatform(tmp_path / "platform")
        delete_started, finish_delete = asyncio.Event(), asyncio.Event()
        async with platform_server(platform) as url:
            sb = runtime(tmp_path, url, require_clean_exit=True, cleanup=1)
            request_http = httpx.AsyncClient.request
            original_error = ValueError("external DELETE bug")

            async def request(client, method, request_url, *args, **kwargs):
                if client is sb.client.http and method == "DELETE":
                    delete_started.set()
                    await finish_delete.wait()
                    if fault == "cancel":
                        raise asyncio.CancelledError("DELETE self cancellation")
                    raise original_error
                return await request_http(client, method, request_url, *args, **kwargs)

            monkeypatch.setattr(httpx.AsyncClient, "request", request)
            await sb.acquire("A", image="test")
            release = asyncio.create_task(sb.release("A"))
            await asyncio.wait_for(delete_started.wait(), 2)
            close = asyncio.create_task(sb.__aexit__(None, None, None)) if overlap else None
            finish_delete.set()
            with pytest.raises(BaseException) as release_error:
                await release
            if close is None:
                close = asyncio.create_task(sb.__aexit__(None, None, None))
            if fault == "cancel":
                with pytest.raises(BaseException) as close_error:
                    await close
                assert any(isinstance(error, asyncio.CancelledError) for error in leaves(release_error.value))
                assert any(isinstance(error, asyncio.CancelledError) for error in leaves(close_error.value))
                assert sb.cleanup_failure is None
            else:
                await close
                assert original_error in leaves(release_error.value)
                assert sb.cleanup_failure.code == "TRIAL_CLEANUP_EXCEPTION"
        report = json.loads((tmp_path / "cleanup.json").read_text())
        assert report["release_status"] == {"A": "TTL"} and report["released_resources"] == {}
        assert any("release/A" in error for error in report["errors"])

    asyncio.run(scenario())


@pytest.mark.parametrize("strict", [False, True])
def test_strict_exit_requires_a_written_cleanup_report_after_confirmed_release(tmp_path, monkeypatch, strict):
    async def scenario():
        platform = SandboxPlatform(tmp_path / "platform")
        async with platform_server(platform) as url:
            sb = runtime(tmp_path, url, require_clean_exit=strict, cleanup=1)
            write_text = type(tmp_path).write_text

            def write(path, *args, **kwargs):
                if path == tmp_path / "cleanup.json":
                    raise OSError("external disk full")
                return write_text(path, *args, **kwargs)

            monkeypatch.setattr(type(tmp_path), "write_text", write)
            async with sb:
                await sb.acquire("A", image="test")
                assert await sb.release("A") is None
            assert platform.deleted and not (tmp_path / "cleanup.json").exists()
            assert (sb.cleanup_failure.code if sb.cleanup_failure else None) == (
                "SANDBOX_CLEANUP_UNCONFIRMED" if strict else None
            )

    asyncio.run(scenario())


@pytest.mark.parametrize("fail_fast", [False, True])
@pytest.mark.parametrize("strict", [False, True])
def test_client_close_timeout_alone_is_unconfirmed_and_propagates(tmp_path, monkeypatch, fail_fast, strict):
    async def scenario():
        platform = SandboxPlatform(tmp_path / "platform")
        async with platform_server(platform) as url:
            sb = runtime(tmp_path, url, fail_fast=fail_fast, require_clean_exit=strict, cleanup=0.1)
            close_http = httpx.AsyncClient.aclose
            calls = 0

            async def aclose(client):
                nonlocal calls
                if client is sb.client.http:
                    calls += 1
                    try:
                        await asyncio.Event().wait()
                    finally:
                        await close_http(client)
                else:
                    await close_http(client)

            monkeypatch.setattr(httpx.AsyncClient, "aclose", aclose)
            with pytest.raises(TimeoutError):
                async with sb:
                    await sb.acquire("main", image="test")
            assert platform.deleted and calls == 1 and sb.cleanup_failure is None

    asyncio.run(scenario())


@pytest.mark.parametrize("platform_name,contained", [("dbox", False), ("hbox", True)])
@pytest.mark.parametrize("fail_fast", [False, True])
@pytest.mark.parametrize("strict", [False, True])
def test_delete_without_receipt_requires_the_ttl_actually_sent(tmp_path, platform_name, contained, fail_fast, strict):
    async def scenario():
        bodies = []

        async def platform(request):
            if request.method == "POST":
                bodies.append(await request.json())
                return web.json_response({"id": "owned", "accessToken": "server-token"})
            if request.method == "DELETE":
                return web.Response(status=503)
            if request.path.endswith("/ping"):
                return web.json_response({"ok": True})
            return web.json_response({"state": "running", "status": {"state": "Running"}})

        async with platform_server(platform) as url:
            sb = runtime(
                tmp_path,
                url,
                platform=platform_name,
                fail_fast=fail_fast,
                require_clean_exit=strict,
                sandbox_ttl=0.1,
                cleanup=0.04,
            )

            async def attempt():
                async with sb:
                    assert not isinstance(await sb.acquire("main", image="test"), Failure)

            if contained:
                await attempt()
                assert bodies[0]["lifecycleMinutes"] == 1
            else:
                with pytest.raises(RuntimeError, match="no delete receipt or expiry"):
                    await attempt()
                assert bodies[0]["timeout"] == 0
            report = json.loads((tmp_path / "cleanup.json").read_text())
            assert report["remaining_ids"] == ["owned"]
            assert (sb.cleanup_failure.code if sb.cleanup_failure else None) == (
                "SANDBOX_CLEANUP_UNCONFIRMED" if contained and strict else None
            )

    asyncio.run(scenario())


@pytest.mark.parametrize("bad_url", [None, 17, "", "not-an-http-url"])
def test_gateway_partial_receipt_keeps_valid_id_for_delete(tmp_path, bad_url):
    async def scenario():
        deleted = []

        async def platform(request):
            if request.method == "POST":
                return web.json_response({"env": {"env_id": "known-env", "url": bad_url}})
            if request.method == "DELETE":
                deleted.append(request.path.rsplit("/", 1)[-1])
                return web.json_response({"ok": True})
            raise AssertionError("invalid connection parameters must not be used")

        async with platform_server(platform) as url:
            async with runtime(tmp_path, url, backend="env_gateway", cleanup=0.1) as sb:
                result = await sb.acquire("main", image="test")
                assert isinstance(result, Failure) and result.code == "CREATE_FAILED"
        assert deleted == ["known-env"]
        report = json.loads((tmp_path / "cleanup.json").read_text())
        assert report["remaining_ids"] == [] and report["unresolved_creates"] == {}

    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["opensandbox", "env_gateway"])
def test_empty_remote_id_stays_unknown_and_is_never_deleted(tmp_path, backend):
    async def scenario():
        calls = Counter()

        async def platform(request):
            calls[request.method] += 1
            return web.json_response({"id": "", "env": {"env_id": "", "url": "http://unusable"}})

        async with platform_server(platform) as url:
            async with runtime(tmp_path, url, backend=backend, cleanup=0.1, attempt=0.05) as sb:
                result = await sb.acquire("main", image="test")
                assert isinstance(result, Failure) and result.code == "CREATE_FAILED"
        assert calls == {"POST": 1}
        report = json.loads((tmp_path / "cleanup.json").read_text())
        assert report["remaining_ids"] == [] and set(report["unresolved_creates"]) == {"main"}

    asyncio.run(scenario())


@pytest.mark.parametrize("fault", ["unseen_error", "seen_error", "self_cancel"])
@pytest.mark.parametrize("fail_fast", [False, True])
def test_native_launch_original_outcome_survives_resource_cleanup(tmp_path, monkeypatch, fault, fail_fast):
    async def scenario():
        platform = SandboxPlatform(tmp_path / "platform")
        launched, release, finished = asyncio.Event(), asyncio.Event(), asyncio.Event()
        send = httpx.AsyncClient.send
        starts = 0

        async def exchange(client, request, *args, **kwargs):
            nonlocal starts
            if (
                request.method == "POST"
                and request.url.path.endswith("/command")
                and json.loads(request.content).get("background")
            ):
                starts += 1
                launched.set()
                await release.wait()
                finished.set()
                if fault == "self_cancel":
                    raise asyncio.CancelledError("launch cancelled itself")
                raise RuntimeError("original launch failed")
            return await send(client, request, *args, **kwargs)

        monkeypatch.setattr(httpx.AsyncClient, "send", exchange)
        async with platform_server(platform) as url:
            sb = runtime(tmp_path, url, fail_fast=fail_fast, cleanup=0.1, request=5)

            async def attempt():
                async with sb:
                    resource = await sb.acquire("main", image="test")
                    start = asyncio.create_task(
                        sb.start_service(resource, command=cmd("true"), port=80, ready=("true",))
                    )
                    await asyncio.wait_for(launched.wait(), 2)
                    if fault == "seen_error":
                        release.set()
                        with pytest.raises(RuntimeError, match="original launch failed"):
                            await start
                    else:
                        start.cancel()
                        with pytest.raises(asyncio.CancelledError):
                            await start
                        release.set()
                        await finished.wait()
                        await asyncio.sleep(0)

            if fault == "self_cancel":
                with pytest.raises(asyncio.CancelledError):
                    await attempt()
            elif fault == "unseen_error" and fail_fast:
                with pytest.raises(RuntimeError, match="original launch failed"):
                    await attempt()
            else:
                await attempt()
                assert (sb.cleanup_failure is not None) is (fault == "unseen_error")
            assert platform.deleted and starts == 1

    asyncio.run(scenario())


@pytest.mark.parametrize("fail_fast", [False, True])
def test_job_close_raising_cannot_be_isolated_as_a_launch_error(tmp_path, fail_fast):
    class UnconfirmedCloseJob(NativeJob):
        async def close(self):
            await super().close()
            raise RuntimeError("job close did not acknowledge completion")

    async def scenario():
        platform = SandboxPlatform(tmp_path / "platform")

        async def provider(request):
            if request.method == "POST" and request.path.endswith("/command"):
                if (await request.json()).get("background"):
                    return web.Response(text='data: {"type":"init","text":"native-id"}\n\n')
            if "/command/status/" in request.path:
                return web.json_response({"running": False, "exit_code": 0})
            if request.path.endswith("/logs"):
                return web.Response(text="command completed")
            return await platform(request)

        async with platform_server(provider) as url:
            sb = runtime(tmp_path, url, fail_fast=fail_fast, cleanup=0.1)
            # A Job implementation can itself fail to close. Keep native launch,
            # execution and HTTP cleanup real while exercising that contract.
            sb._job_type = UnconfirmedCloseJob
            with pytest.raises(RuntimeError, match="job close did not acknowledge"):
                async with sb:
                    resource = await sb.acquire("main", image="test")
                    evidence = await sb.verify(resource, command=cmd("true"), outputs=[])
                    assert evidence.return_code == 0
            assert platform.deleted and sb.cleanup_failure is None

    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["opensandbox", "env_gateway"])
def test_delete_does_not_reclassify_an_unrelated_timeout(tmp_path, monkeypatch, backend):
    async def scenario():
        async def platform(request):
            return web.Response(status=503)

        async with platform_server(platform) as url:
            sb = runtime(tmp_path, url, backend=backend)
            sleep = asyncio.sleep

            async def interrupted_sleep(delay, *args, **kwargs):
                if delay == 0.5:
                    raise TimeoutError("inner transport deadline")
                return await sleep(delay, *args, **kwargs)

            # Simulate an unrelated timer failure after the real HTTP response;
            # only expiration of delete's own scope may become DELETE_FAILED.
            monkeypatch.setattr(asyncio, "sleep", interrupted_sleep)
            try:
                with pytest.raises(TimeoutError, match="inner transport deadline"):
                    await sb.client.delete("owned", timeout=1)
            finally:
                await sb.client.aclose()

    asyncio.run(scenario())
