"""Runtime lifecycle through a real HTTP connection to an external platform
double.

- TestJobPrivateDirs
  - test_job_private_dirs
  - test_trial_job_directory
"""

import asyncio
import json
import socket
from builtins import BaseExceptionGroup
from contextlib import asynccontextmanager
from pathlib import Path

import pytest
from aiohttp import web
from mini_agent import HarnessSpec, ModelSettings, SequenceLimits
from pydantic import ValidationError

from xtuner.v1.rl.agent_loop.trial_agent_loop.sandbox.client import OpenSandboxClient
from xtuner.v1.rl.agent_loop.trial_agent_loop.sandbox.jobs import shell_command
from xtuner.v1.rl.agent_loop.trial_agent_loop.sandbox.runtime import SandboxRuntime
from xtuner.v1.rl.agent_loop.trial_agent_loop.sandbox.types import SandboxRuntimeConfig
from xtuner.v1.rl.agent_loop.trial_agent_loop.trial.base import Budgets, ResourceSpec, TaskInput, TrialContext


@asynccontextmanager
async def platform_server(handler):
    app = web.Application()
    app.router.add_route("*", "/{path:.*}", handler)
    runner = web.AppRunner(app)
    await runner.setup()
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        sock.listen()
        await web.SockSite(runner, sock).start()
        try:
            yield "http://127.0.0.1:" + str(sock.getsockname()[1])
        finally:
            await runner.cleanup()


def context(path, task=TaskInput(("test", "runtime"), "lifecycle", {}), **budgets):
    return TrialContext(
        task,
        "attempt-1",
        path,
        Budgets(**budgets),
        ModelSettings("http://model", "attempt-1", "test", {}, SequenceLimits(100, 100, 10)),
        None,
    )


def test_hbox_opensandbox_lifecycle_files_and_native_commands(tmp_path):
    from xtuner.v1.rl.agent_loop.trial_agent_loop.sandbox.client import OpenSandboxCommands, make_sandbox_client
    from xtuner.v1.rl.agent_loop.trial_agent_loop.sandbox.types import ResourceHandle

    async def scenario():
        creates, deleted, files = [], [], {}

        async def platform(req):
            if "/proxy/" in req.path:
                assert "project" not in req.query
            else:
                assert req.query["project"] == "hbox-project"
            assert req.headers["OPEN-SANDBOX-API-KEY"] == "external-key"
            if req.path == "/v1/sandboxes":
                creates.append(await req.json())
                return web.json_response(
                    {"id": "hbox-owned", "status": {"state": "Pending"}, "accessToken": "server-sat"},
                    status=202,
                )
            if req.method == "DELETE" and req.path == "/v1/sandboxes/hbox-owned":
                deleted.append("hbox-owned")
                return web.Response(status=204)
            if req.path == "/v1/sandboxes/hbox-owned":
                return web.Response(status=404) if deleted else web.json_response({"status": {"state": "Running"}})
            assert req.headers["X-Sandbox-Access-Token"] == "server-sat"
            if req.path.endswith("/ping"):
                return web.json_response({"ok": True})
            if req.path.endswith("/files/upload"):
                parts = await req.multipart()
                metadata = json.loads(await (await parts.next()).text())
                files[metadata["path"]] = bytes(await (await parts.next()).read())
                return web.Response(status=204)
            if req.path.endswith("/files/download"):
                return web.Response(body=files[req.query["path"]])
            if req.path.endswith("/command"):
                body = await req.json()
                events = [{"type": "init", "text": "native-id"}]
                if not body.get("background"):
                    events += [{"type": "stdout", "text": "hbox-ok"}, {"type": "execution_complete"}]
                return web.Response(text="\n".join(json.dumps(event) for event in events))
            if "/command/status/" in req.path:
                return web.json_response({"running": False, "exit_code": 7})
            if req.path.endswith("/logs"):
                return web.Response(text="native-output")
            raise AssertionError(req.path)

        key = tmp_path / "key"
        key.write_text("external-key")
        async with platform_server(platform) as url:
            client = make_sandbox_client(
                SandboxRuntimeConfig(
                    backend="opensandbox",
                    platform="hbox",
                    endpoint=url,
                    project="hbox-project",
                    credential_file=str(key),
                    command_mode="native",
                    harness=HarnessSpec("mini_swe"),
                ),
                "attempt-1",
            )
            try:
                created = await client.create(
                    image="swe-image",
                    ports=(),
                    resources=ResourceSpec(cpus=2, memory_mb=8192),
                    ttl=45000,
                    token="execd-token",
                    op_id="one-create",
                    timeout=2,
                )
                assert created == ("hbox-owned", "")
                handle = ResourceHandle("main", created[0], token="execd-token")
                assert await client.wait_ready(handle, timeout=2) is None
                assert await client.upload(handle, "/tmp/data", b"actual-bytes", timeout=2) is None
                assert await client.download(handle, "/tmp/data", timeout=2) == b"actual-bytes"
                execution = await client.exec(handle, "printf hbox-ok", cwd="/tmp", timeout=2)
                assert execution.return_code == 0 and execution.stdout == "hbox-ok"
                native = OpenSandboxCommands(client, handle, request_seconds=2)
                assert await native.start_command("exit 7", "/tmp", 2) == "native-id"
                assert await native.get_command_status("native-id") == {"running": False, "return_code": 7}
                assert (await native.get_command_output("native-id"))["stdout"] == "native-output"
                assert await client.delete(handle.id, timeout=2) is None
            finally:
                await client.aclose()
        assert len(creates) == 1 and deleted == ["hbox-owned"]
        assert creates[0]["resources"] == {"cpu": "2", "memory": "8192Mi"}
        assert creates[0]["lifecycleMinutes"] == 750
        assert creates[0]["env"] == {"EXECD_ACCESS_TOKEN": "execd-token"}

    asyncio.run(scenario())


def test_hbox_create_sends_gpfs_read_only_volumes(tmp_path):
    from xtuner.v1.rl.agent_loop.trial_agent_loop.sandbox.client import HBoxClient
    from xtuner.v1.rl.agent_loop.trial_agent_loop.sandbox.types import SandboxVolume

    async def scenario():
        creates = []

        async def platform(req):
            assert req.query["project"] == "hbox-project"
            assert req.method == "POST" and req.path == "/v1/sandboxes"
            creates.append(await req.json())
            return web.json_response({"id": "hbox-vol", "accessToken": "sat"}, status=202)

        key = tmp_path / "key"
        key.write_text("external-key")
        async with platform_server(platform) as url:
            client = HBoxClient(
                SandboxRuntimeConfig(
                    platform="hbox",
                    endpoint=url,
                    project="hbox-project",
                    credential_file=str(key),
                    harness=HarnessSpec("mini_swe"),
                ),
                "attempt-1",
            )
            try:
                created = await client.create(
                    image="swe-image",
                    ports=(),
                    resources=ResourceSpec(cpus=2, memory_mb=8192),
                    ttl=60,
                    token="execd-token",
                    op_id="op-vol",
                    timeout=2,
                    volumes=(
                        SandboxVolume(
                            mount_path="/opt/mini-agent-runtime",
                            host_path="gpfs://gpfs1/llmrazor-share/runtime",
                        ),
                        SandboxVolume(
                            mount_path="/opt/checkpoints",
                            host_path="gpfs://gpfs2/models/",
                            sub_path="checkpoints/2026/",
                        ),
                    ),
                )
            finally:
                await client.aclose()
        assert created == ("hbox-vol", "")
        assert creates[0]["volumes"] == [
            {
                "host": {"path": "gpfs://gpfs1/llmrazor-share/runtime"},
                "mountPath": "/opt/mini-agent-runtime",
                "readOnly": True,
            },
            {
                "host": {"path": "gpfs://gpfs2/models/checkpoints/2026"},
                "mountPath": "/opt/checkpoints",
                "readOnly": True,
            },
        ]
        assert all("subPath" not in volume for volume in creates[0]["volumes"])

    asyncio.run(scenario())


@pytest.mark.parametrize(
    ("host_path", "sub_path", "match"),
    [
        ("@project", None, "gpfs://"),
        ("/mnt/shared-storage-user/zhaopenghao/runtime", None, "gpfs://"),
        ("gpfs://gpfs1/runtime", "../escape", "sub_path"),
        ("gpfs://gpfs1/runtime", "/absolute", "sub_path"),
    ],
)
def test_hbox_create_rejects_unsupported_volumes(tmp_path, host_path, sub_path, match):
    from xtuner.v1.rl.agent_loop.trial_agent_loop.sandbox.client import HBoxClient
    from xtuner.v1.rl.agent_loop.trial_agent_loop.sandbox.types import SandboxVolume

    async def scenario():
        key = tmp_path / "key"
        key.write_text("external-key")
        client = HBoxClient(
            SandboxRuntimeConfig(
                platform="hbox",
                endpoint="http://127.0.0.1:9",
                project="hbox-project",
                credential_file=str(key),
                harness=HarnessSpec("mini_swe"),
            ),
            "attempt-1",
        )
        try:
            with pytest.raises(ValueError, match=match):
                await client.create(
                    image="swe-image",
                    ports=(),
                    resources=ResourceSpec(cpus=2, memory_mb=8192),
                    ttl=60,
                    token="execd-token",
                    op_id="op-bad-volume",
                    timeout=2,
                    volumes=(SandboxVolume(mount_path="/opt/runtime", host_path=host_path, sub_path=sub_path),),
                )
        finally:
            await client.aclose()

    asyncio.run(scenario())


def test_hbox_runtime_acquires_harness_mount_and_checks_it(tmp_path):
    from mini_agent import MountInstall

    from xtuner.v1.rl.agent_loop.trial_agent_loop.sandbox.types import ResourceHandle

    async def scenario():
        creates, commands, deleted = [], [], []

        async def platform(req):
            if "/proxy/" in req.path:
                assert req.headers["X-Sandbox-Access-Token"] == "sat"
            if req.path == "/v1/sandboxes":
                creates.append(await req.json())
                return web.json_response(
                    {"id": "hbox-mount", "status": {"state": "Pending"}, "accessToken": "sat"}, status=202
                )
            if req.method == "DELETE":
                deleted.append("hbox-mount")
                return web.Response(status=204)
            if req.path == "/v1/sandboxes/hbox-mount":
                return web.Response(status=404) if deleted else web.json_response({"status": {"state": "Running"}})
            if req.path.endswith("/ping"):
                return web.json_response({"ok": True})
            if req.path.endswith("/command"):
                commands.append(await req.json())
                return web.Response(
                    text="\n".join(
                        json.dumps(event)
                        for event in (
                            {"type": "stdout", "text": ""},
                            {"type": "execution_complete"},
                        )
                    )
                )
            raise AssertionError(req.path)

        key = tmp_path / "key"
        key.write_text("external-key")
        harness = HarnessSpec(
            "mini_swe",
            install=(
                MountInstall(
                    mount_path="/opt/mini-agent-runtime",
                    source="gpfs://gpfs1/llmrazor-share/runtime",
                    read_only=True,
                    check_path="/opt/mini-agent-runtime/pr.md",
                ),
            ),
        )
        async with platform_server(platform) as url:
            async with SandboxRuntime(
                SandboxRuntimeConfig(
                    platform="hbox",
                    endpoint=url,
                    project="hbox-project",
                    credential_file=str(key),
                    harness=harness,
                    tool_env={},
                ),
                context(tmp_path, attempt=3, cleanup=2),
                ResourceSpec(cpus=2, memory_mb=8192),
            ) as runtime:
                handle = await runtime.acquire("main", image="swe-image", include_harness_mounts=True)
                assert isinstance(handle, ResourceHandle)
                assert await runtime.install_harness(handle, stage="before_agent") is None
        assert deleted == ["hbox-mount"]
        assert creates[0]["volumes"] == [
            {
                "host": {"path": "gpfs://gpfs1/llmrazor-share/runtime"},
                "mountPath": "/opt/mini-agent-runtime",
                "readOnly": True,
            }
        ]
        assert commands == [
            {
                "command": "test -e /opt/mini-agent-runtime/pr.md",
                "cwd": "/",
                "timeout": 30000,
            }
        ]

    asyncio.run(scenario())


@pytest.mark.parametrize("sat_present", [False, True])
def test_hbox_failed_or_missing_sat_keeps_known_id_for_cleanup(tmp_path, sat_present):
    from mini_agent import Failure

    async def scenario():
        deleted = []

        async def platform(req):
            assert req.query["project"] == "test"
            if req.method == "POST":
                body = {"id": "hbox-failed", "status": {"state": "Pending"}}
                if sat_present:
                    body["accessToken"] = "sat"
                return web.json_response(body, status=202)
            if req.method == "DELETE":
                deleted.append("hbox-failed")
                return web.Response(status=204)
            return web.Response(status=404) if deleted else web.json_response({"status": {"state": "Failed"}})

        key = tmp_path / "key"
        key.write_text("external-key")
        async with platform_server(platform) as url:
            async with SandboxRuntime(
                SandboxRuntimeConfig(
                    platform="hbox",
                    endpoint=url,
                    project="test",
                    credential_file=str(key),
                    harness=HarnessSpec("mini_swe"),
                    max_turns=1,
                    tool_user=None,
                    tool_env={},
                ),
                context(tmp_path, attempt=2, cleanup=2),
                ResourceSpec(cpus=2, memory_mb=8192),
            ) as runtime:
                result = await runtime.acquire("main", image="swe-image")
                assert isinstance(result, Failure)
                assert result.code == ("SANDBOX_NOT_READY" if sat_present else "SANDBOX_RESPONSE_INVALID")
        assert deleted == ["hbox-failed"]
        cleanup = json.loads((tmp_path / "cleanup.json").read_text())
        assert cleanup["remaining_ids"] == [] and cleanup["unresolved_creates"] == {}

    asyncio.run(scenario())


@pytest.mark.parametrize("status", [400, 429, 503])
def test_create_rejection_is_distinct_from_unknown_creation_in_cleanup(tmp_path, status):
    from dataclasses import asdict

    from mini_agent import Failure

    from xtuner.v1.rl.observability import Observation, TrialObservation, read_report

    async def scenario():
        calls = []

        async def platform(req):
            calls.append(req.method)
            return web.json_response(
                {"detail": {"code": "QUOTA_EXCEEDED", "message": "CPU quota exceeded"}}, status=status
            )

        key = tmp_path / "key"
        key.write_text("external-test-key")
        observation = Observation(tmp_path / "observability", {"run_id": "runtime", "session_id": "attempt-1"})
        async with platform_server(platform) as url:
            cfg = SandboxRuntimeConfig(
                endpoint=url,
                project="test",
                credential_file=str(key),
                harness=HarnessSpec("mini_swe"),
            )
            with TrialObservation(observation) as attempt:
                async with SandboxRuntime(
                    cfg.model_copy(
                        update={"harness": HarnessSpec("mini_swe"), "max_turns": 1, "tool_user": None, "tool_env": {}}
                    ),
                    context(tmp_path),
                    ResourceSpec(cpus=1, memory_mb=64),
                ) as runtime:
                    result = await runtime.acquire("main", image="test")
                    assert isinstance(result, Failure)
                    if status == 429:
                        assert result.code == "RESOURCE_RATE_LIMITED"
                        assert "QUOTA_EXCEEDED" in result.detail and "CPU quota exceeded" in result.detail
                    attempt.result = {"status": "failed", "error": asdict(result), "score": None}
        assert calls == ["POST"]  # Neither replay a rejected POST nor delete an unknown ID.
        cleanup = json.loads((tmp_path / "cleanup.json").read_text())
        assert len(cleanup["unresolved_creates"]) == int(status == 503)
        assert cleanup["remaining_ids"] == [] and cleanup["errors"] == []
        report = read_report(tmp_path)
        assert report["resources"]["cleanup"]["resources"]["unknown_creates"] == int(status == 503)

    asyncio.run(scenario())


def test_platform_rpc_and_native_logs_use_requested_deadline(tmp_path):
    from mini_agent import Failure

    from xtuner.v1.rl.agent_loop.trial_agent_loop.sandbox.client import OpenSandboxClient, OpenSandboxCommands
    from xtuner.v1.rl.agent_loop.trial_agent_loop.sandbox.types import ResourceHandle

    async def scenario():
        async def platform(req):
            await req.read()
            # Exercise the real former 20s deadline, within the caller's 25s.
            delay = 20.2 if req.method == "POST" else 5.2 if req.path.endswith("/logs") else 0.2
            await asyncio.sleep(delay)
            return web.Response(body=b"complete")

        key = tmp_path / "key"
        key.write_text("external-test-key")
        async with platform_server(platform) as url:
            client = OpenSandboxClient(
                SandboxRuntimeConfig(
                    endpoint=url,
                    project="test",
                    credential_file=str(key),
                    harness=HarnessSpec("mini_swe"),
                ),
                "rpc-budget",
            )
            try:
                handle = ResourceHandle("main", "test-id", token="exec-token")
                uploaded = await client.upload(handle, "/tmp/request", b"payload", timeout=25)
                assert uploaded is None
                logs = await OpenSandboxCommands(client, handle, request_seconds=6).get_command_output("known-command")
                assert logs == {"stdout": "complete", "stderr": ""}
                # A larger HTTP allowance must still respect a short RPC budget.
                downloaded = await client.download(handle, "/tmp/request", timeout=0.02)
                assert isinstance(downloaded, Failure) and downloaded.code == "SANDBOX_IO"
            finally:
                await client.aclose()

    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["opensandbox", "env_gateway"])
@pytest.mark.parametrize("invalid", ["json", "array", "field"])
def test_malformed_readiness_is_failure_and_known_resource_is_deleted(tmp_path, backend, invalid):
    from mini_agent import Failure

    async def scenario():
        creates, deleted = [], []

        async def platform(req):
            if req.method == "POST":
                creates.append(await req.json())
                return web.json_response(
                    {"id": "bad-ready"}
                    if backend == "opensandbox"
                    else {"env": {"env_id": "bad-ready", "url": "http://unused"}}
                )
            if req.method == "DELETE":
                deleted.append("bad-ready")
                return web.json_response({"ok": True})
            if deleted:
                return web.Response(status=404)
            return (
                web.Response(text="{")
                if invalid == "json"
                else web.json_response([] if invalid == "array" else {"state": [], "status": []})
            )

        key = tmp_path / "key"
        key.write_text("external-key")
        async with platform_server(platform) as url:
            async with SandboxRuntime(
                SandboxRuntimeConfig(
                    backend=backend,
                    endpoint=url,
                    project="test",
                    credential_file=str(key),
                    harness=HarnessSpec("mini_swe"),
                    max_turns=1,
                    tool_user=None,
                    tool_env={},
                ),
                context(tmp_path, attempt=2, cleanup=2),
                ResourceSpec(),
            ) as runtime:
                result = await runtime.acquire("main", image="test-image")
                assert isinstance(result, Failure) and result.code == "SANDBOX_RESPONSE_INVALID"
        assert len(creates) == 1 and deleted == ["bad-ready"]
        assert json.loads((tmp_path / "cleanup.json").read_text())["remaining_ids"] == []

    asyncio.run(scenario())


def test_acquire_is_owned_once_and_deletion_is_confirmed(tmp_path):
    async def scenario():
        creates, deleted = [], []

        async def platform(req):
            if req.method == "POST":
                creates.append(await req.json())
                return web.json_response({"id": "owned-main"})
            if req.method == "DELETE":
                deleted.append("owned-main")
                return web.Response(status=204)
            if req.path.endswith("/ping"):
                return web.json_response({"ok": True})
            return web.Response(status=404) if deleted else web.json_response({"state": "running"})

        key = tmp_path / "platform-key"
        key.write_text("external-test-key")
        async with platform_server(platform) as url:
            cfg = SandboxRuntimeConfig(
                endpoint=url,
                project="test",
                credential_file=str(key),
                harness=HarnessSpec("mini_swe"),
            )
            async with SandboxRuntime(
                cfg.model_copy(
                    update={"harness": HarnessSpec("mini_swe"), "max_turns": 1, "tool_user": None, "tool_env": {}}
                ),
                context(tmp_path),
                ResourceSpec(cpus=2, memory_mb=4096),
            ) as sb:
                one = await sb.acquire("main", image="native-image", resources=ResourceSpec(memory_mb=8192))
                two = await sb.acquire("main", image="native-image", resources=ResourceSpec(memory_mb=8192))
                with pytest.raises(ValueError, match="conflicting sandbox"):
                    await sb.acquire("main", image="different-image")
                assert one.id == two.id == "owned-main"
            assert len(creates) == 1
            assert creates[0]["resourceRequests"] == {"cpu": "2", "memory": "8192Mi"}
            assert deleted == ["owned-main"]
        cleanup = json.loads((tmp_path / "cleanup.json").read_text())
        assert cleanup["remaining_ids"] == []
        assert cleanup["errors"] == []

    asyncio.run(scenario())


@pytest.mark.parametrize("phase", ["upload", "delete", "command"])
@pytest.mark.parametrize("body", ["{", "[]", '{"ok": "true"}'])
def test_gateway_malformed_operation_response_is_explicit_failure(tmp_path, phase, body):
    from mini_agent import Failure

    from xtuner.v1.rl.agent_loop.trial_agent_loop.sandbox.client import EnvGatewayClient
    from xtuner.v1.rl.agent_loop.trial_agent_loop.sandbox.types import ResourceHandle

    async def scenario():
        async def platform(req):
            return web.Response(text=body, content_type="application/json")

        key = tmp_path / "key"
        key.write_text("external-key")
        async with platform_server(platform) as url:
            client = EnvGatewayClient(
                SandboxRuntimeConfig(
                    backend="env_gateway",
                    endpoint=url,
                    project="test",
                    credential_file=str(key),
                    harness=HarnessSpec("mini_swe"),
                )
            )
            handle = ResourceHandle("main", "known", url=url + "/env?token=public-test")
            try:
                if phase == "upload":
                    result = await client.upload(handle, "/tmp/test", b"test", timeout=1)
                elif phase == "delete":
                    result = await client.delete(handle.id, timeout=1)
                else:
                    result = await client.exec(handle, "true", cwd="/tmp", timeout=1)
                assert isinstance(result, Failure)
                assert result.code in {"SANDBOX_RESPONSE_INVALID", "COMMAND_UNKNOWN"}
            finally:
                await client.aclose()

    asyncio.run(scenario())


@pytest.mark.parametrize("failure_mode", ["missing", "http_error", "cancelled"])
def test_verify_retains_partial_artifacts_when_later_download_fails(tmp_path, failure_mode):
    from mini_agent import Failure
    from sandbox_http_fixture import SandboxPlatform

    from xtuner.v1.rl.agent_loop.trial_agent_loop.sandbox.types import RESULT_DIR, cmd
    from xtuner.v1.rl.observability import Observation, read_report

    async def scenario():
        platform = SandboxPlatform(tmp_path / "platform")
        downloads = []
        second_started, release_second = asyncio.Event(), asyncio.Event()

        async def sandbox_api(request):
            if request.path.endswith("/files/download") and request.query["path"].endswith("missing.txt"):
                second_started.set()
                if failure_mode == "cancelled":
                    await release_second.wait()
                response = web.Response(status=503 if failure_mode == "http_error" else 404)
            else:
                response = await platform(request)
            if request.path.endswith("/files/download"):
                downloads.append((request.query["path"], response.status))
            return response

        key = tmp_path / "key"
        key.write_text("external-test-key")
        observation = Observation(tmp_path / "observability", {"run_id": "partial", "session_id": "attempt-1"})
        async with platform_server(sandbox_api) as url:
            with observation.activate(role="trial"):
                async with SandboxRuntime(
                    SandboxRuntimeConfig(
                        endpoint=url,
                        project="test",
                        credential_file=str(key),
                        harness=HarnessSpec("mini_swe"),
                        max_turns=1,
                        tool_user=None,
                        tool_env={},
                    ),
                    context(tmp_path, attempt=5, verifier=5, request=2),
                    ResourceSpec(),
                ) as runtime:
                    resource = await runtime.acquire("main", image="test")
                    owner = asyncio.create_task(
                        runtime.verify(
                            resource,
                            command=cmd(
                                "bash", "-c", 'printf evidence > "$1/diagnostic.txt"; exit 7', "_", RESULT_DIR
                            ),
                            outputs=["diagnostic.txt", "missing.txt"],
                        )
                    )
                    try:
                        if failure_mode == "cancelled":
                            await asyncio.wait_for(second_started.wait(), 5)
                            owner.cancel()
                            with pytest.raises(asyncio.CancelledError):
                                await owner
                        else:
                            result = await owner
                            assert isinstance(result, Failure)
                            assert result.code == (
                                "DOWNLOAD_FAILED" if failure_mode == "http_error" else "RESULT_MISSING"
                            )
                    finally:
                        release_second.set()
        report = read_report(tmp_path)
        job = next(item for item in report["attempts"]["attempt-1"]["jobs"].values() if item["kind"] == "grader")
        assert job["return_code"] == 7
        assert Path(job["artifact_paths"]["diagnostic.txt"]).read_bytes() == b"evidence"
        assert job["artifact_errors"] == {}
        assert len([path for path, _ in downloads if path.endswith("diagnostic.txt")]) == 1
        assert platform.deleted
        assert json.loads((tmp_path / "cleanup.json").read_text())["remaining_ids"] == []

    asyncio.run(scenario())


def test_cancel_during_create_retains_late_id_through_repeated_cancel(tmp_path):
    import pytest

    async def scenario():
        started, return_create, deleting, return_delete = (asyncio.Event() for _ in range(4))
        deleted, calls = [], []

        async def platform(req):
            calls.append(req.method)
            if req.method == "POST":
                started.set()
                await return_create.wait()
                return web.json_response({"id": "late-owned-id"})
            if req.method == "DELETE":
                deleting.set()
                await return_delete.wait()
                deleted.append("late-owned-id")
                return web.Response(status=204)
            return web.Response(status=404 if deleted else 200)

        key = tmp_path / "key"
        key.write_text("external-test-key")
        async with platform_server(platform) as url:
            cfg = SandboxRuntimeConfig(
                endpoint=url,
                project="test",
                credential_file=str(key),
                harness=HarnessSpec("mini_swe"),
            )

            async def attempt():
                async with SandboxRuntime(
                    cfg.model_copy(
                        update={"harness": HarnessSpec("mini_swe"), "max_turns": 1, "tool_user": None, "tool_env": {}}
                    ),
                    context(tmp_path, cleanup=2, create_rpc=1),
                    ResourceSpec(),
                ) as sb:
                    await sb.acquire("main", image="test")

            owner = asyncio.create_task(attempt())
            await asyncio.wait_for(started.wait(), 3)
            owner.cancel()
            return_create.set()
            await asyncio.wait_for(deleting.wait(), 3)
            owner.cancel()
            await asyncio.sleep(0.02)
            assert not owner.done()
            return_delete.set()
            with pytest.raises(asyncio.CancelledError):
                await owner
        assert calls.count("POST") == 1
        assert deleted == ["late-owned-id"]
        assert json.loads((tmp_path / "cleanup.json").read_text())["remaining_ids"] == []

    asyncio.run(scenario())


def test_platform_exec_requires_completion_and_preserves_a_real_nonzero_exit(tmp_path):
    from xtuner.v1.rl.agent_loop.trial_agent_loop.sandbox.client import OpenSandboxClient
    from xtuner.v1.rl.agent_loop.trial_agent_loop.sandbox.types import ResourceHandle

    async def scenario():
        replies = [
            [{"type": "stdout", "timestamp": 0, "text": "partial"}],
            (Path(__file__).parent / "fixtures/opensandbox/exit7.events").read_bytes() + b"\n",
        ]
        calls = []

        async def platform(req):
            calls.append(await req.json())
            events = replies.pop(0)
            if isinstance(events, bytes):
                return web.Response(body=events, content_type="text/event-stream")
            return web.Response(
                text="".join("data: " + json.dumps(item) + "\n\n" for item in events), content_type="text/event-stream"
            )

        key = tmp_path / "key"
        key.write_text("external-test-key")
        async with platform_server(platform) as url:
            client = OpenSandboxClient(
                SandboxRuntimeConfig(
                    endpoint=url,
                    project="test",
                    credential_file=str(key),
                    harness=HarnessSpec("mini_swe"),
                ),
                "attempt-1",
            )
            try:
                partial = await client.exec(
                    ResourceHandle("main", "test-id", token="exec-token"), "echo partial", cwd="/tmp", timeout=1
                )
                assert partial.code == "COMMAND_UNKNOWN"
                result = await client.exec(
                    ResourceHandle("main", "test-id", token="exec-token"), "exit 7", cwd="/tmp", timeout=1
                )
                assert result.return_code == 7
                assert len(calls) == 2
            finally:
                await client.aclose()

    asyncio.run(scenario())


def test_prepare_and_verify_run_real_shell_and_preserve_nonzero_grade_evidence(tmp_path):
    from sandbox_http_fixture import SandboxPlatform

    from xtuner.v1.rl.agent_loop.trial_agent_loop.sandbox.types import RESULT_DIR, WORKSPACE, cmd
    from xtuner.v1.rl.observability import Observation, read_report

    async def scenario():
        platform = SandboxPlatform(tmp_path / "platform")
        key = tmp_path / "key"
        key.write_text("external-test-key")
        workspace = str(tmp_path / "workspace")
        async with platform_server(platform) as url:
            cfg = SandboxRuntimeConfig(
                endpoint=url,
                project="test",
                credential_file=str(key),
                harness=HarnessSpec("mini_swe"),
            )
            async with SandboxRuntime(
                cfg.model_copy(
                    update={"harness": HarnessSpec("mini_swe"), "max_turns": 1, "tool_user": None, "tool_env": {}}
                ),
                context(tmp_path, attempt=5, verifier=5, request=1),
                ResourceSpec(),
            ) as sb:
                main = await sb.acquire("main", image="test")
                ws = await sb.prepare(
                    main,
                    workspace=workspace,
                    setup=cmd("bash", "-c", 'mkdir -p "$1"; printf prepared > "$1/marker"', "_", WORKSPACE),
                )
                assert ws.path == workspace
                evidence = await sb.verify(
                    main,
                    workspace=ws.path,
                    command=cmd("bash", "-c", 'cat "$1/marker" > "$2/grade"; exit 1', "_", WORKSPACE, RESULT_DIR),
                    outputs=["grade"],
                )
                assert evidence.return_code == 1
                assert evidence.files == {"grade": b"prepared"}
            assert platform.deleted

    observation = Observation(tmp_path / "observability", {"run_id": "runtime", "session_id": "attempt-1"})
    with observation.activate(role="trial"):
        asyncio.run(scenario())
    jobs = read_report(tmp_path)["attempts"]["attempt-1"]["jobs"]
    assert {job["kind"] for job in jobs.values()} == {"setup", "grader"}
    assert sorted(job["return_code"] for job in jobs.values()) == [0, 1]
    assert all(job["sandbox_id"] == "owned-main" for job in jobs.values())
    assert all(Path(job["diagnostic_path"]).is_file() for job in jobs.values())
    grader = next(job for job in jobs.values() if job["kind"] == "grader")
    assert Path(grader["artifact_paths"]["grade"]).read_bytes() == b"prepared"
    assert grader["artifact_errors"] == {}


def test_runner_setup_failure_deletes_sandbox_and_never_uploads_private_verifier(tmp_path):
    from mini_agent import Failure
    from sandbox_http_fixture import SandboxPlatform

    from xtuner.v1.rl.agent_loop.trial_agent_loop.sandbox.types import cmd
    from xtuner.v1.rl.agent_loop.trial_agent_loop.trial.base import TaskInput
    from xtuner.v1.rl.agent_loop.trial_agent_loop.trial.sandbox_trial import SandboxTrialConfig

    def decode(evidence, options):
        raise AssertionError("failed setup must not be graded")

    async def scenario():
        platform = SandboxPlatform(tmp_path / "platform")
        key = tmp_path / "key"
        key.write_text("external-test-key")
        private = tmp_path / "private-verifier.py"
        private.write_text("raise AssertionError('must not run')")
        async with platform_server(platform) as url:
            cfg = SandboxTrialConfig(
                runtime=SandboxRuntimeConfig(
                    endpoint=url, project="test", credential_file=str(key), harness=HarnessSpec("mini_swe")
                ),
                decode_grade=decode,
            )
            task = TaskInput(
                ("test", "failed-setup"),
                "never starts",
                {
                    "services": [],
                    "sandboxes": {"main": {"image": "test"}},
                    "prepare": {
                        "main": {
                            "workspace": str(tmp_path / "workspace"),
                            "public_bundle": None,
                            "setup": cmd("bash", "-c", "exit 3"),
                        }
                    },
                    "run_agent": {"sandbox": "main"},
                    "verify": {
                        "sandbox": "main",
                        "command": cmd("python", "private-verifier.py", files={"private-verifier.py": str(private)}),
                        "outputs": [],
                    },
                    "grade_options": {},
                },
            )
            result = await cfg.build(context(tmp_path, attempt=5, request=1, task=task)).run()
            assert isinstance(result, Failure) and result.code == "SETUP_FAILED"
            assert platform.deleted
            assert not list(platform.root.rglob("private-verifier.py"))

    asyncio.run(scenario())


def test_http_429_remains_visible_after_setup_failure_and_cleanup(tmp_path):
    from dataclasses import asdict

    from mini_agent import Failure
    from sandbox_http_fixture import SandboxPlatform

    from xtuner.v1.rl.agent_loop.trial_agent_loop.sandbox.types import cmd
    from xtuner.v1.rl.agent_loop.trial_agent_loop.trial.base import TaskInput
    from xtuner.v1.rl.agent_loop.trial_agent_loop.trial.sandbox_trial import SandboxTrialConfig
    from xtuner.v1.rl.observability import Observation, TrialObservation, read_report

    async def scenario():
        async def limited_upload(path):
            raise web.HTTPTooManyRequests(headers={"Retry-After": "2", "X-Request-ID": "rate-limit-request"})

        platform = SandboxPlatform(tmp_path / "platform", on_upload=limited_upload)
        key = tmp_path / "key"
        key.write_text("external-test-key")
        async with platform_server(platform) as url:
            cfg = SandboxTrialConfig(
                runtime=SandboxRuntimeConfig(
                    endpoint=url, project="test", credential_file=str(key), harness=HarnessSpec("mini_swe")
                ),
                decode_grade=lambda *_: 1,
            )
            task = TaskInput(
                ("test", "rate-limited"),
                "unused",
                {
                    "services": [],
                    "sandboxes": {"main": {"image": "test"}},
                    "prepare": {
                        "main": {
                            "workspace": str(tmp_path / "workspace"),
                            "public_bundle": None,
                            "setup": cmd("bash", "-c", "true"),
                        }
                    },
                    "run_agent": {"sandbox": "main"},
                    "verify": {"sandbox": "main", "command": cmd("unused"), "outputs": []},
                    "grade_options": {},
                },
            )
            observation = Observation(tmp_path / "observability", {"run_id": "runtime", "session_id": "attempt-1"})
            with TrialObservation(observation) as attempt:
                result = await cfg.build(context(tmp_path, attempt=5, cleanup=2, task=task)).run()
                assert isinstance(result, Failure) and result.code == "UPLOAD_FAILED"
                attempt.result = {"status": "failed", "error": asdict(result), "score": None}
            assert platform.deleted
        report = read_report(tmp_path)
        assert report["sandbox_http"]["status_counts"]["429"] == 1
        assert report["sandbox_http"]["affected_attempts_by_status"]["429"] == 1
        samples = report["attempts"]["attempt-1"]["http_errors"]
        limited = next(item for item in samples if item["status"] == 429)
        assert limited["retry_after"] == "2" and limited["request_id"] == "rate-limit-request"
        assert limited["operation"].endswith("/files/upload")
        assert limited["phase"] == "job/setup"

    asyncio.run(scenario())


def test_gateway_preserves_query_token_and_does_not_treat_service_failure_as_missing_file(tmp_path):
    from mini_agent import Failure

    from xtuner.v1.rl.agent_loop.trial_agent_loop.sandbox.client import make_sandbox_client
    from xtuner.v1.rl.agent_loop.trial_agent_loop.sandbox.types import ResourceHandle

    async def scenario():
        calls = []

        async def platform(req):
            calls.append((req.path, req.query.get("token")))
            if req.path.endswith("/exec"):
                return web.json_response({"return_code": 1, "stdout": "failed assertion", "stderr": ""})
            return web.json_response({"ok": False}, status=503)

        key = tmp_path / "key"
        key.write_text("external-test-key")
        async with platform_server(platform) as url:
            client = make_sandbox_client(
                SandboxRuntimeConfig(
                    backend="env_gateway",
                    endpoint=url,
                    project="test",
                    credential_file=str(key),
                    harness=HarnessSpec("mini_swe"),
                ),
                "attempt-1",
            )
            try:
                handle = ResourceHandle("main", "test-id", url=url + "/runtime?token=hbox-token")
                execution = await client.exec(handle, "exit 1", cwd="/tmp", timeout=1)
                assert execution.return_code == 1
                content = await client.download(handle, "/result", timeout=1)
                assert isinstance(content, Failure) and content.code == "DOWNLOAD_FAILED"
                with pytest.raises(ValueError, match="env_gateway does not expose service ports"):
                    await client.resolve_endpoint(handle, 8765, timeout=1)
                assert calls == [("/runtime/exec", "hbox-token"), ("/runtime/download", "hbox-token")]
            finally:
                await client.aclose()

    asyncio.run(scenario())


def test_native_command_ids_need_no_pid_files_and_missing_exit_is_a_failure(tmp_path):
    from mini_agent import Failure

    from xtuner.v1.rl.agent_loop.trial_agent_loop.sandbox.types import cmd

    async def scenario(exit_code, folder):
        folder.mkdir()
        calls, uploads, deleted, polls = [], [], [], []

        async def platform(req):
            calls.append(req.path)
            if req.path.endswith("/files/upload"):
                parts = await req.multipart()
                async for part in parts:
                    if part.name == "metadata":
                        uploads.append(json.loads(await part.read())["path"])
                return web.json_response({"ok": True})
            if req.method == "POST" and req.path.endswith("/command"):
                body = await req.json()
                event = (
                    {"type": "init", "text": "native-id", "timestamp": 0}
                    if body.get("background")
                    else {"type": "execution_complete", "timestamp": 0}
                )
                return web.Response(text=json.dumps(event) + "\n", content_type="text/event-stream")
            if "/command/status/" in req.path:
                polls.append(req.path)
                if len(polls) == 1:
                    # A failed proxy read is recoverable while the control
                    # plane still reports Running; it is not proof of OOM.
                    return web.Response(status=409, text="sandbox route not active")
                status = {"running": False, "exit_code": exit_code}
                if exit_code == -1:
                    # Production returned -1 with empty worker output. Keep
                    # its status evidence without interpreting the cause.
                    status.update(
                        started_at="2026-11-28T05:31:00Z",
                        finished_at="2026-11-28T05:32:00Z",
                        content="DO_NOT_RECORD_COMMAND_CONTENT",
                    )
                return web.json_response(status)
            if req.path.endswith("/logs"):
                return web.Response(text="native provider output")
            if req.path.endswith("/ping"):
                return web.json_response({"ok": True})
            if req.method == "POST":
                return web.json_response({"id": "owned-main"})
            if req.method == "DELETE":
                deleted.append(True)
                return web.Response(status=204)
            return web.Response(status=404) if deleted else web.json_response({"state": "running"})

        key = folder / "key"
        key.write_text("external-test-key")
        async with platform_server(platform) as url:
            cfg = SandboxRuntimeConfig(
                endpoint=url,
                project="test",
                credential_file=str(key),
                command_mode="native",
                harness=HarnessSpec("mini_swe"),
            )
            async with SandboxRuntime(
                cfg.model_copy(
                    update={"harness": HarnessSpec("mini_swe"), "max_turns": 1, "tool_user": None, "tool_env": {}}
                ),
                context(folder),
                ResourceSpec(),
            ) as sb:
                main = await sb.acquire("main", image="test")
                evidence = await sb.verify(main, command=cmd("true"), outputs=[])
                if exit_code is None:
                    assert isinstance(evidence, Failure) and evidence.code == "EXIT_CODE_MISSING"
                else:
                    assert evidence.return_code == exit_code
            assert not any(path.endswith(("/pid", "/rc", "/job.sh")) for path in uploads)
            assert not any(path.endswith(("/pid", "/rc")) for path in calls)

    async def run():
        for rc in (0, 1, None, -1):
            await scenario(rc, tmp_path / str(rc))

    from xtuner.v1.rl.observability import Observation, read_report

    observation = Observation(tmp_path / "observability", {"run_id": "native", "session_id": "attempt-1"})
    with observation.activate():
        asyncio.run(run())
    recorded = read_report(tmp_path)["sandbox_commands"]
    assert recorded["status_observations"] == {"not_running_without_exit_code": 1, "negative_exit_code": 1}
    assert recorded["samples"][0]["observed_fields"] == {"running": False, "exit_code": None}
    assert recorded["samples"][0]["native_command_id"] == "native-id"
    assert recorded["samples"][1]["observed_fields"] == {
        "running": False,
        "exit_code": -1,
        "started_at": "2026-11-28T05:31:00Z",
        "finished_at": "2026-11-28T05:32:00Z",
    }
    assert "DO_NOT_RECORD_COMMAND_CONTENT" not in json.dumps(recorded)


def test_upload_uses_permission_digits_and_roundtrips_binary_content(tmp_path):
    from xtuner.v1.rl.agent_loop.trial_agent_loop.sandbox.client import OpenSandboxClient
    from xtuner.v1.rl.agent_loop.trial_agent_loop.sandbox.types import ResourceHandle

    async def scenario():
        uploaded = {}

        async def platform(req):
            if req.method == "GET":
                return web.Response(body=uploaded["content"])
            parts = await req.multipart()
            async for part in parts:
                if part.name == "metadata":
                    uploaded["metadata"] = json.loads(await part.read())
                else:
                    uploaded["content"] = await part.read()
            if uploaded["metadata"]["mode"] != 600:
                return web.json_response(
                    {"code": "INVALID_REQUEST_BODY", "message": "mode contains non-octal digits"}, status=400
                )
            return web.Response(status=200)

        key = tmp_path / "key"
        key.write_text("external-test-key")
        async with platform_server(platform) as url:
            client = OpenSandboxClient(
                SandboxRuntimeConfig(
                    endpoint=url,
                    project="test",
                    credential_file=str(key),
                    harness=HarnessSpec("mini_swe"),
                ),
                "attempt-1",
            )
            handle = ResourceHandle("main", "owned-main", token="exec-token")
            try:
                assert await client.upload(handle, "/tmp/binary", b"exact\x00payload", timeout=1) is None
                assert await client.download(handle, "/tmp/binary", timeout=1) == b"exact\x00payload"
            finally:
                await client.aclose()

    asyncio.run(scenario())


@pytest.mark.parametrize("stop", ["cancel", "timeout"])
def test_native_cancel_during_launch_waits_for_id_and_terminal_without_relaunch(tmp_path, stop):
    import pytest

    from xtuner.v1.rl.agent_loop.trial_agent_loop.sandbox.types import cmd
    from xtuner.v1.rl.observability import Observation, read_report

    async def scenario():
        launch_started, release_id, interrupted, allow_terminal = (asyncio.Event() for _ in range(4))
        launches, deleted, events = [], [], []

        async def platform(req):
            if req.method == "POST" and req.path.endswith("/command"):
                body = await req.json()
                if body.get("background"):
                    launches.append(body)
                    launch_started.set()
                    await release_id.wait()
                    event = {"type": "init", "timestamp": 0, "text": "original-id"}
                else:
                    event = {"type": "execution_complete", "timestamp": 0}
                return web.Response(text=json.dumps(event) + "\n", content_type="text/event-stream")
            if req.method == "DELETE" and req.path.endswith("/command"):
                assert req.query["id"] == "original-id"
                events.append("interrupt")
                interrupted.set()
                return web.Response(status=204)
            if "/command/status/" in req.path:
                if allow_terminal.is_set():
                    events.append("terminal")
                return web.json_response(
                    {"running": not allow_terminal.is_set(), "exit_code": 7 if allow_terminal.is_set() else None}
                )
            if req.method == "POST":
                return web.json_response({"id": "owned-main"})
            if req.method == "DELETE":
                events.append("delete")
                deleted.append(True)
                return web.Response(status=204)
            if req.path.endswith("/ping"):
                return web.json_response({"ok": True})
            return web.Response(status=404) if deleted else web.json_response({"state": "running"})

        key = tmp_path / "key"
        key.write_text("external-test-key")
        async with platform_server(platform) as url:
            cfg = SandboxRuntimeConfig(
                endpoint=url,
                project="test",
                credential_file=str(key),
                command_mode="native",
                harness=HarnessSpec("mini_swe"),
            )

            async def attempt():
                async with SandboxRuntime(
                    cfg.model_copy(
                        update={"harness": HarnessSpec("mini_swe"), "max_turns": 1, "tool_user": None, "tool_env": {}}
                    ),
                    context(tmp_path, verifier=0.1 if stop == "timeout" else 300, request=1),
                    ResourceSpec(),
                ) as sb:
                    main = await sb.acquire("main", image="test")
                    outcome = await sb.verify(main, command=cmd("sleep", "60"), outputs=[])
                    if stop == "timeout":
                        assert outcome.code == "JOB_TIMEOUT"

            owner = asyncio.create_task(attempt())
            await asyncio.wait_for(launch_started.wait(), 3)
            if stop == "cancel":
                owner.cancel()
                await asyncio.sleep(0.02)
                owner.cancel()
            else:
                await asyncio.sleep(0.15)
            release_id.set()
            await asyncio.wait_for(interrupted.wait(), 3)
            assert not owner.done()
            allow_terminal.set()
            if stop == "cancel":
                with pytest.raises(BaseExceptionGroup) as caught:
                    await asyncio.wait_for(owner, 3)
                assert len(caught.value.exceptions) == 2
                assert all(isinstance(error, asyncio.CancelledError) for error in caught.value.exceptions)
            else:
                await asyncio.wait_for(owner, 3)
        assert len(launches) == 1
        assert events == ["interrupt", "terminal", "delete"]

    with Observation(tmp_path / "observability", {"session_id": "attempt-1"}).activate():
        asyncio.run(scenario())
    report = read_report(tmp_path)
    assert report["timing"]["tools/stop_native"]["count"] == 1
    assert next(iter(report["attempts"]["attempt-1"]["jobs"].values()))["return_code"] == 7


def test_cleanup_deletes_resources_in_parallel_under_one_budget(tmp_path):
    async def scenario():
        created, deleted = [], []

        async def platform(req):
            if req.method == "POST":
                sid = "owned-" + str(len(created))
                created.append(sid)
                return web.json_response({"id": sid})
            sid = req.path.split("/")[3]
            if req.method == "DELETE":
                await asyncio.sleep(0.1)
                deleted.append(sid)
                return web.Response(status=204)
            if req.path.endswith("/ping"):
                return web.json_response({"ok": True})
            return web.Response(status=404) if sid in deleted else web.json_response({"state": "running"})

        key = tmp_path / "key"
        key.write_text("external-test-key")
        async with platform_server(platform) as url:
            cfg = SandboxRuntimeConfig(
                endpoint=url,
                project="test",
                credential_file=str(key),
                harness=HarnessSpec("mini_swe"),
            )
            async with SandboxRuntime(
                cfg.model_copy(
                    update={"harness": HarnessSpec("mini_swe"), "max_turns": 1, "tool_user": None, "tool_env": {}}
                ),
                context(tmp_path, cleanup=0.17),
                ResourceSpec(),
            ) as sb:
                await sb.acquire("one", image="test")
                await sb.acquire("two", image="test")
        assert sorted(deleted) == sorted(created)
        assert json.loads((tmp_path / "cleanup.json").read_text())["remaining_ids"] == []

    asyncio.run(scenario())


def test_cleanup_budget_includes_pending_create_handoff_and_records_unconfirmed_delete(tmp_path):
    async def scenario():
        started = asyncio.Event()
        deleted = []

        async def platform(req):
            if req.method == "POST":
                started.set()
                await asyncio.sleep(0.12)
                return web.json_response({"id": "late-owned-id"})
            if req.method == "DELETE":
                await asyncio.sleep(0.12)
                deleted.append(True)
                return web.Response(status=204)
            return web.Response(status=404) if deleted else web.json_response({"state": "running"})

        key = tmp_path / "key"
        key.write_text("external-test-key")
        async with platform_server(platform) as url:
            cfg = SandboxRuntimeConfig(
                endpoint=url,
                project="test",
                credential_file=str(key),
                harness=HarnessSpec("mini_swe"),
            )

            async def attempt():
                async with SandboxRuntime(
                    cfg.model_copy(
                        update={"harness": HarnessSpec("mini_swe"), "max_turns": 1, "tool_user": None, "tool_env": {}}
                    ),
                    context(tmp_path, cleanup=0.2, create_rpc=1),
                    ResourceSpec(),
                ) as sb:
                    await sb.acquire("main", image="test")

            owner = asyncio.create_task(attempt())
            await asyncio.wait_for(started.wait(), 2)
            owner.cancel()
            with pytest.raises(asyncio.CancelledError):
                await owner
            cleanup = json.loads((tmp_path / "cleanup.json").read_text())
            assert cleanup["remaining_ids"] == ["late-owned-id"]
            assert cleanup["errors"] == ["sandbox cleanup timed out"]

    asyncio.run(scenario())


_OOM_REASON = "container sandbox terminated reason=OOMKilled exitCode=137"


@pytest.mark.parametrize(
    "status,metadata_reason,code",
    [
        ({"reason": "OOMKilled"}, "", "SANDBOX_OOM"),
        ({"reason": "", "message": "failed"}, "x " * 300 + _OOM_REASON + " y" * 300, "SANDBOX_OOM"),
        ({"reason": "Evicted"}, _OOM_REASON, "SANDBOX_TERMINATED"),
        ({}, "container sidecar terminated reason=OOMKilled", "SANDBOX_TERMINATED"),
    ],
)
def test_runtime_sandbox_oom_requires_authoritative_reason(tmp_path, status, metadata_reason, code):
    from xtuner.v1.rl.agent_loop.trial_agent_loop.sandbox.client import OpenSandboxCommands
    from xtuner.v1.rl.agent_loop.trial_agent_loop.sandbox.types import ResourceHandle

    async def scenario():
        async def platform(req):
            if "/command/status/" in req.path:
                return web.Response(status=409)
            return web.json_response(
                {
                    "state": "failed",
                    "status": status,
                    "metadata": {"failureReason": metadata_reason},
                    "token": "secret",
                }
            )

        key = tmp_path / "key"
        key.write_text("external-test-key")
        async with platform_server(platform) as url:
            cfg = SandboxRuntimeConfig(
                endpoint=url, project="test", credential_file=str(key), harness=HarnessSpec("mini_swe")
            )
            client = OpenSandboxClient(cfg, "attempt")
            try:
                commands = OpenSandboxCommands(client, ResourceHandle("main", "box", token=""))
                result = await commands.get_command_status("id")
                assert result.code == code
                assert "secret" not in result.detail and len(result.detail.removeprefix("box: ")) <= 500
                if code == "SANDBOX_OOM":
                    assert "OOMKilled" in result.detail
            finally:
                await client.aclose()

    asyncio.run(scenario())


def test_native_job_preserves_confirmed_sandbox_oom_without_recovery_or_replay(tmp_path):
    from time import monotonic

    from mini_agent import Failure

    from xtuner.v1.rl.agent_loop.trial_agent_loop.sandbox.types import cmd
    from xtuner.v1.rl.observability import Observation, read_report

    # Captured by local GETs against the original production sandbox/command.
    captured = json.loads((Path(__file__).parent / "fixtures/opensandbox/oom_native_status.json").read_text())
    failed = captured["calls"][0]["body"]
    native_id = captured["native_command_id"]
    sandbox_id = captured["sandbox_id"]

    async def scenario():
        launched, deleted = False, False
        launches, interrupts, polls = [], [], []

        async def platform(req):
            nonlocal launched, deleted
            if req.path.endswith("/files/upload"):
                await req.read()
                return web.json_response({"ok": True})
            if req.method == "POST" and req.path.endswith("/command"):
                data = await req.json()
                if data.get("background"):
                    launched = True
                    launches.append(data)
                    event = {"type": "init", "text": native_id, "timestamp": 0}
                else:
                    event = {"type": "execution_complete", "timestamp": 0}
                return web.Response(text=json.dumps(event) + "\n", content_type="text/event-stream")
            if "/command/status/" in req.path:
                polls.append(req.path)
                return web.Response(status=409, text=captured["calls"][2]["body"])
            if req.method == "DELETE" and req.path.endswith("/command"):
                interrupts.append(req.path)
                return web.Response(status=409)
            if req.path.endswith("/ping"):
                return web.json_response({"ok": True})
            if req.method == "POST":
                return web.json_response({"id": sandbox_id})
            if req.method == "DELETE":
                deleted = True
                return web.Response(status=204)
            if deleted:
                return web.Response(status=404)
            return web.json_response(failed if launched else {"state": "running"})

        key = tmp_path / "key"
        key.write_text("external-test-key")
        observation = Observation(tmp_path / "observability", {"run_id": "native-oom", "session_id": "attempt-1"})
        async with platform_server(platform) as url:
            with observation.activate():
                async with SandboxRuntime(
                    SandboxRuntimeConfig(
                        endpoint=url,
                        project="test",
                        credential_file=str(key),
                        command_mode="native",
                        harness=HarnessSpec("mini_swe"),
                        max_turns=1,
                        tool_user=None,
                        tool_env={},
                    ),
                    context(tmp_path, verifier=1, read_recovery=300, cleanup=0.5),
                    ResourceSpec(),
                ) as sb:
                    main = await sb.acquire("main", image="test")
                    started = monotonic()
                    result = await sb.verify(main, command=cmd("true"), outputs=[])
                    assert isinstance(result, Failure) and result.code == "SANDBOX_OOM", result
                    assert "OOMKilled" in result.detail and "137" in result.detail
                    assert monotonic() - started < 1
        assert deleted and len(launches) == 1 and len(polls) == 1 and not interrupts
        cleanup = json.loads((tmp_path / "cleanup.json").read_text())
        assert cleanup["remaining_ids"] == [] and cleanup["errors"] == []
        report = read_report(tmp_path)
        assert report["resources"]["runtime_failures"]["by_cause"] == {"OOMKilled": 1}

    asyncio.run(scenario())


@pytest.mark.parametrize("failure_at", ["service", "main", None])
def test_native_job_stops_for_confirmed_service_oom_but_retains_running_service_unknown(tmp_path, failure_at):
    from mini_agent import Failure

    from xtuner.v1.rl.agent_loop.trial_agent_loop.sandbox.types import cmd
    from xtuner.v1.rl.observability import Observation, read_report

    service_failed = failure_at is not None
    captured = json.loads(
        (Path(__file__).parent / "fixtures/opensandbox/service_oom_while_main_running.json").read_text()
    )
    service = next(item for item in captured if item["resource_name"] == "task-server")
    main = next(item for item in captured if item["resource_name"] == "main")

    async def scenario():
        launched, deleted, interrupted = [], set(), []
        main_polls = 0

        async def platform(req):
            nonlocal main_polls
            if req.path.endswith("/files/upload"):
                await req.read()
                return web.json_response({"ok": True})
            if req.path.endswith("/ping"):
                return web.json_response({"ok": True})
            if "/endpoints/" in req.path:
                return web.json_response({"endpoint": "/service"})
            if req.method == "POST" and req.path.endswith("/command"):
                body = await req.json()
                if body.get("background"):
                    kind = "service" if service["sandbox_id"] in req.path else "main"
                    launched.append(kind)
                    event = {"type": "init", "text": kind + "-command", "timestamp": 0}
                elif failure_at == "service" and launched:
                    return web.Response(status=503)
                else:
                    event = {"type": "execution_complete", "timestamp": 0}
                return web.Response(text=json.dumps(event) + "\n", content_type="text/event-stream")
            if "/command/status/service-command" in req.path:
                return web.Response(status=503, text="inactive route")
            if "/command/status/main-command" in req.path:
                main_polls += 1
                running = not interrupted and (service_failed or main_polls < 2)
                return web.json_response({"running": running, "exit_code": None if running else 7})
            if req.method == "DELETE" and req.path.endswith("/command"):
                interrupted.append("main" if main["sandbox_id"] in req.path else "service")
                return web.Response(status=204)
            if req.path.endswith("/logs"):
                return web.Response(text="command output")
            if req.method == "POST":
                body = await req.json()
                resource = service if body["image"]["uri"] == "service-image" else main
                return web.json_response({"id": resource["sandbox_id"]})
            if req.method == "DELETE":
                deleted.add(req.path.rsplit("/", 1)[-1])
                return web.Response(status=204)
            sid = req.path.rsplit("/", 1)[-1]
            if sid in deleted:
                return web.Response(status=404)
            if sid == service["sandbox_id"] and failure_at in launched:
                return web.json_response({"state": service["state"], "status": service["status"]})
            return web.json_response({"state": "running"})

        key = tmp_path / "key"
        key.write_text("external-test-key")
        observation = Observation(tmp_path / "observability", {"run_id": "service-oom", "session_id": "attempt-1"})
        async with platform_server(platform) as url:
            with observation.activate():
                async with SandboxRuntime(
                    SandboxRuntimeConfig(
                        endpoint=url,
                        project="test",
                        credential_file=str(key),
                        command_mode="native",
                        harness=HarnessSpec("mini_swe"),
                        max_turns=1,
                        tool_user=None,
                        tool_env={},
                    ),
                    context(tmp_path, attempt=3, verifier=0.8, read_recovery=300, cleanup=1),
                    ResourceSpec(),
                ) as sb:
                    resource = await sb.acquire("task-server", image="service-image")
                    endpoint = await sb.start_service(resource, command=cmd("service"), port=9111, ready=["ready"])
                    if failure_at == "service":
                        assert isinstance(endpoint, Failure) and endpoint.code == "SANDBOX_OOM", endpoint
                        assert launched == ["service"] and not interrupted
                        return
                    assert not isinstance(endpoint, Failure), endpoint
                    resource = await sb.acquire("main", image="main-image")
                    result = await sb.verify(resource, command=cmd("main"), outputs=[])
                    if service_failed:
                        assert isinstance(result, Failure) and result.code == "SANDBOX_OOM", result
                        assert service["sandbox_id"] in result.detail and "OOMKilled" in result.detail
                    else:
                        assert result.return_code == 7 and result.files == {}, result
        assert launched == ["service", "main"]
        assert deleted == {service["sandbox_id"], main["sandbox_id"]}
        assert interrupted == (["main"] if service_failed else [])
        cleanup = json.loads((tmp_path / "cleanup.json").read_text())
        assert cleanup["remaining_ids"] == [] and cleanup["errors"] == []
        failures = read_report(tmp_path)["resources"]["runtime_failures"]
        assert failures["confirmed"] == int(service_failed)
        assert failures["by_resource_name"] == ({"task-server": 1} if service_failed else {})

    asyncio.run(scenario())


def test_native_interrupt_uses_execd_delete_command_contract(tmp_path):
    from xtuner.v1.rl.agent_loop.trial_agent_loop.sandbox.client import OpenSandboxClient, OpenSandboxCommands
    from xtuner.v1.rl.agent_loop.trial_agent_loop.sandbox.types import ResourceHandle

    async def scenario():
        calls = []

        async def platform(req):
            calls.append((req.method, req.path, dict(req.query)))
            # Execd's generated SDK operation uses DELETE /command?id=...;
            # the unused adapter constant names a nonexistent POST endpoint.
            if req.method == "DELETE" and req.path.endswith("/proxy/44772/command"):
                assert req.query["id"] == "26a7fb50efc7409e832534e043b7960c"
                return web.Response(status=200)
            return web.Response(status=404)

        key = tmp_path / "key"
        key.write_text("external-test-key")
        async with platform_server(platform) as url:
            client = OpenSandboxClient(
                SandboxRuntimeConfig(
                    endpoint=url,
                    project="test",
                    credential_file=str(key),
                    harness=HarnessSpec("mini_swe"),
                ),
                "attempt-1",
            )
            try:
                commands = OpenSandboxCommands(client, ResourceHandle("main", "owned-main", token="exec-token"), 1)
                assert await commands.interrupt_command("26a7fb50efc7409e832534e043b7960c") is None
            finally:
                await client.aclose()
        assert calls == [
            ("DELETE", "/v1/sandboxes/owned-main/proxy/44772/command", {"id": "26a7fb50efc7409e832534e043b7960c"})
        ]

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "command_mode,failed_read", [("native", "artifact"), ("native", "logs"), ("detached", "artifact")]
)
def test_known_job_exit_survives_later_output_read_failure(tmp_path, command_mode, failed_read):
    from mini_agent import Failure
    from sandbox_http_fixture import SandboxPlatform

    from xtuner.v1.rl.agent_loop.trial_agent_loop.sandbox.types import cmd
    from xtuner.v1.rl.observability import Observation, read_report

    async def scenario():
        deleted = False

        async def native_platform(req):
            nonlocal deleted
            if req.path.endswith("/files/upload"):
                await req.read()
                return web.json_response({"ok": True})
            if req.method == "POST" and req.path.endswith("/command"):
                body = await req.json()
                event = (
                    {"type": "init", "timestamp": 0, "text": "completed-command"}
                    if body.get("background")
                    else {"type": "execution_complete", "timestamp": 0}
                )
                return web.Response(text=json.dumps(event) + "\n", content_type="text/event-stream")
            if "/command/status/" in req.path:
                return web.json_response({"running": False, "exit_code": 7})
            if req.path.endswith("/logs"):
                return web.Response(status=500) if failed_read == "logs" else web.Response(text="exit 7")
            if req.path.endswith("/files/download"):
                return web.Response(status=404)
            if req.path.endswith("/ping"):
                return web.json_response({"ok": True})
            if req.method == "POST":
                return web.json_response({"id": "owned-main"})
            if req.method == "DELETE":
                deleted = True
                return web.Response(status=204)
            return web.Response(status=404) if deleted else web.json_response({"state": "running"})

        platform = native_platform if command_mode == "native" else SandboxPlatform(tmp_path / "platform")
        key = tmp_path / "key"
        key.write_text("external-test-key")
        observation = Observation(tmp_path / "observability", {"run_id": "known-exit", "session_id": "attempt-1"})
        async with platform_server(platform) as url:
            with observation.activate():
                async with SandboxRuntime(
                    SandboxRuntimeConfig(
                        endpoint=url,
                        project="test",
                        credential_file=str(key),
                        command_mode=command_mode,
                        harness=HarnessSpec("mini_swe"),
                        max_turns=1,
                        tool_user=None,
                        tool_env={},
                    ),
                    context(tmp_path, verifier=3),
                    ResourceSpec(),
                ) as sb:
                    resource = await sb.acquire("main", image="test")
                    result = await sb.verify(resource, command=cmd("bash", "-c", "exit 7"), outputs=["missing.txt"])
                    assert isinstance(result, Failure), result
                    assert result.code == ("COMMAND_UNKNOWN" if failed_read == "logs" else "RESULT_MISSING"), result
        assert json.loads((tmp_path / "cleanup.json").read_text())["remaining_ids"] == []
        report = read_report(tmp_path)
        job = next(job for job in report["attempts"]["attempt-1"]["jobs"].values() if job["kind"] == "grader")
        assert job["return_code"] == 7
        assert job["error"]["code"] == result.code

    asyncio.run(scenario())


@pytest.mark.parametrize(
    ("override", "expected"),
    [(None, "sysbox-runc"), ("runc", "runc"), ("kata", "kata")],
)
def test_dbox_create_sends_runtime_class(tmp_path, override, expected):
    async def scenario():
        creates = []

        async def provider(request):
            assert request.method == "POST" and request.path == "/v1/sandboxes"
            creates.append(await request.json())
            return web.json_response({"id": "owned"}, status=202)

        key = tmp_path / "key"
        key.write_text("external-key")
        options = {"runtime_class_name": override} if override is not None else {}
        async with platform_server(provider) as url:
            cfg = SandboxRuntimeConfig(
                endpoint=url,
                project="test",
                credential_file=str(key),
                **options,
                harness=HarnessSpec("mini_swe"),
            )
            client = OpenSandboxClient(cfg, "attempt-1")
            try:
                result = await client.create(
                    image="swe-image",
                    ports=(),
                    resources=ResourceSpec(cpus=2, memory_mb=10240),
                    ttl=60,
                    token="execd-token",
                    op_id="op-1",
                    timeout=2,
                )
            finally:
                await client.aclose()
        assert result == ("owned", "")
        assert len(creates) == 1
        assert creates[0]["extensions"]["runtimeClassName"] == expected
        assert creates[0]["resourceRequests"]["memory"] == "10240Mi"

    asyncio.run(scenario())


def test_sandbox_config_rejects_unknown_runtime_class():
    with pytest.raises(ValidationError, match="runtime_class_name"):
        SandboxRuntimeConfig(
            endpoint="http://unused",
            project="test",
            credential_file="unused",
            runtime_class_name="unknown",
            harness=HarnessSpec("mini_swe"),
        )


@pytest.mark.parametrize("platform", ["dbox", "hbox"])
@pytest.mark.parametrize("status", [202, 429, 503])
def test_create_time_network_policy_and_ready_budget(tmp_path, platform, status):
    from mini_agent import Failure

    async def scenario():
        creates, deleted = [], set()

        async def provider(req):
            if req.method == "POST":
                creates.append(await req.json())
                if status != 202:
                    return web.json_response({"message": "capacity exhausted"}, status=status)
                return web.json_response({"id": "owned", "accessToken": "sat"}, status=202)
            if req.method == "DELETE":
                deleted.add("owned")
                return web.Response(status=204)
            if deleted:
                return web.Response(status=404)
            body = {"state": "pending"} if platform == "dbox" else {"status": {"state": "Pending"}}
            return web.json_response(body)

        key = tmp_path / "key"
        key.write_text("external-key")
        async with platform_server(provider) as url:
            async with SandboxRuntime(
                SandboxRuntimeConfig(
                    platform=platform,
                    endpoint=url,
                    project="test",
                    credential_file=str(key),
                    harness=HarnessSpec("mini_swe"),
                    max_turns=1,
                    tool_user=None,
                    tool_env={},
                ),
                context(tmp_path, attempt=3, ready=0.03, cleanup=1),
                ResourceSpec(cpus=2, memory_mb=8192),
            ) as rt:
                result = await rt.acquire(
                    "solver",
                    image="lean-digest",
                    network_policy={"default_action": "deny", "egress": [{"ref": "model_host"}]},
                )
                assert isinstance(result, Failure)
                assert (
                    result.code
                    == {202: "SANDBOX_NOT_READY", 429: "RESOURCE_RATE_LIMITED", 503: "CREATE_FAILED"}[status]
                )
                # A repeated acquire observes the original outcome and never replays POST.
                assert (
                    await rt.acquire(
                        "solver",
                        image="lean-digest",
                        network_policy={"default_action": "deny", "egress": [{"ref": "model_host"}]},
                    )
                    == result
                )
        assert len(creates) == 1
        payload = creates[0]
        assert payload["networkPolicy"] == {
            "defaultAction": "deny",
            "egress": [{"action": "allow", "target": "model"}],
        }
        if platform == "dbox":
            assert payload["extensions"]["sandboxGroup"] == "attempt-1"
            assert payload["extensions"]["disableProjectDataMount"] == "true"
        else:
            assert "extensions" not in payload and payload["lifecycleMinutes"] == 180
        receipts = list(tmp_path.glob("network/*/network_policy.json"))
        assert len(receipts) == 1
        policy = json.loads(receipts[0].read_bytes())
        assert policy["http_status"] == status and policy["resource_name"] == "solver"
        assert policy["sandbox_id"] == ("owned" if status == 202 else None)
        assert policy["time"] > 0
        assert deleted == ({"owned"} if status == 202 else set())

    asyncio.run(scenario())


def test_env_gateway_acquire_returns_handle_after_create_and_wait_ready(tmp_path):
    from xtuner.v1.rl.agent_loop.trial_agent_loop.sandbox.types import ResourceHandle

    async def scenario():
        creates, deleted = [], []

        async def platform(req):
            if req.method == "POST" and req.path == "/envs":
                creates.append(await req.json())
                return web.json_response({"env": {"env_id": "gw-main", "url": f"{url}/gw-main?token=gw-token"}})
            if req.method == "GET" and req.path == "/envs/gw-main":
                return web.json_response({"status": "ready"})
            if req.method == "GET" and req.path == "/gw-main/health":
                assert req.query["token"] == "gw-token"
                return web.json_response({"ok": True})
            if req.method == "DELETE" and req.path == "/envs/gw-main":
                deleted.append("gw-main")
                return web.json_response({"ok": True})
            raise AssertionError(f"{req.method} {req.path}")

        key = tmp_path / "key"
        key.write_text("external-key")
        async with platform_server(platform) as url:
            async with SandboxRuntime(
                SandboxRuntimeConfig(
                    backend="env_gateway",
                    endpoint=url,
                    project="test",
                    credential_file=str(key),
                    harness=HarnessSpec("mini_swe"),
                ),
                context(tmp_path),
                ResourceSpec(cpus=1),
            ) as rt:
                handle = await rt.acquire("main", image="lean")
                assert isinstance(handle, ResourceHandle)
                assert handle.id == "gw-main" and handle.url.endswith("/gw-main?token=gw-token")
        assert len(creates) == 1
        assert deleted == ["gw-main"]
        assert json.loads((tmp_path / "cleanup.json").read_text())["remaining_ids"] == []

    asyncio.run(scenario())


def test_unsupported_policy_backend_fails_without_a_post(tmp_path):
    async def scenario():
        calls = []

        async def provider(req):
            calls.append(req.method)
            return web.Response(status=500)

        key = tmp_path / "key"
        key.write_text("external-key")
        async with platform_server(provider) as url:
            async with SandboxRuntime(
                SandboxRuntimeConfig(
                    backend="env_gateway",
                    endpoint=url,
                    project="test",
                    credential_file=str(key),
                    harness=HarnessSpec("mini_swe"),
                    max_turns=1,
                    tool_user=None,
                    tool_env={},
                ),
                context(tmp_path),
                ResourceSpec(cpus=1),
            ) as rt:
                with pytest.raises(ValueError, match="create-time network policy"):
                    await rt.acquire("judge", image="lean", network_policy={"default_action": "deny", "egress": []})
        assert calls == []

    asyncio.run(scenario())


def named_task(*, shared=False, service_box=None):
    from xtuner.v1.rl.agent_loop.trial_agent_loop.sandbox.types import RESULT_DIR, WORKSPACE, cmd, service_url

    boxes = {name: {"image": "same-digest", "release": "after_last_use"} for name in ("solver", "judge", "unused")}
    prep = {"solver": {"workspace": "/workspace"}, "judge": {"workspace": "/review"}}
    services = []
    if service_box:
        boxes.setdefault(service_box, {"image": "same-digest", "release": "after_last_use"})
        prep.setdefault(service_box, {"workspace": "/lookup"})
        services = [
            {
                "name": "lookup",
                "sandbox": service_box,
                "command": cmd("serve-fixture", WORKSPACE),
                "port": 8080,
                "ready": ["true"],
            }
        ]
    return {
        "sandboxes": boxes,
        "prepare": prep,
        "services": services,
        "run_agent": {"sandbox": "solver", "outputs": {"candidate": "work/a"}},
        "verify": {
            "sandbox": "solver" if shared else "judge",
            "command": cmd("grade-fixture", RESULT_DIR, *([service_url("lookup")] if service_box else [])),
            "inputs": {"input/b": "candidate", "input/c": "candidate"},
            "outputs": ["grade.json"],
        },
        "grade_options": {},
    }


async def run_named_trial(tmp_path, data, platform, *, strict=True, **config_options):
    from types import SimpleNamespace

    from xtuner.v1.rl.agent_loop.trial_agent_loop.trial.sandbox_trial import SandboxTrialConfig
    from xtuner.v1.rl.observability import Observation

    async def finish(*_):
        platform.settled = True

    def decode(evidence, options):
        import hashlib

        expected = hashlib.sha256(platform.proof).hexdigest()
        assert evidence.input_sha256 == {"input/b": expected, "input/c": expected}
        # Both required releases have already reached GET 404 before decoder runs.
        assert set(platform.files) == platform.deleted
        return json.loads(evidence.files["grade.json"])["score"]

    key = tmp_path / "key"
    key.write_text("external-key")
    async with platform_server(platform) as url:
        cfg = SandboxTrialConfig(
            runtime=SandboxRuntimeConfig(
                endpoint=url,
                project="test",
                credential_file=str(key),
                command_mode="native",
                harness=HarnessSpec("mini_swe"),
                require_clean_exit=strict,
                **config_options,
            ),
            decode_grade=decode,
        )
        task = TaskInput.from_dict(json.loads(json.dumps(TaskInput(("test", "named"), "solve", data).to_dict())))
        ctx = TrialContext(
            task,
            "named-sid",
            tmp_path / "attempt",
            Budgets(attempt=2, agent=1, cleanup=0.06, request=1),
            ModelSettings("http://model", "named-sid", "test", {}, SequenceLimits(100, 100, 10)),
            SimpleNamespace(finish_agent_session=SimpleNamespace(remote=finish)),
        )
        with Observation(tmp_path / "observability", {"run_id": "named", "session_id": "named-sid"}).activate():
            return await cfg.build(ctx).run()


class TestJobPrivateDirs:
    """沙盒私有作业目录与同箱复用。"""

    def test_job_private_dirs(self):
        # 只对私有目录及其两层子目录设置权限。
        from xtuner.v1.rl.agent_loop.trial_agent_loop.sandbox.jobs import job_private_dirs

        for root in ("/private", "/tmp/.xtuner-private-1000"):
            assert job_private_dirs(f"{root}/jobs/jid") == (root, f"{root}/jobs", f"{root}/jobs/jid")
        for path in ("/jobs/jid", "/tmp/jobs/jid"):
            with pytest.raises(ValueError):
                job_private_dirs(path)

    @pytest.mark.parametrize("uid", [None, "0", "1000", "invalid"])
    def test_trial_job_directory(self, tmp_path, uid):
        # 同箱 Agent 和评分共用一次目录选择，只有确认非 root 后才允许回落。
        from mini_agent import Failure
        from named_sandbox_http_fixture import NamedSandboxPlatform

        from xtuner.v1.rl.agent_loop.trial_agent_loop.trial.base import TrialResult

        # root 失败用分箱评分触发，避免误用 Agent 所在箱的缓存。
        denied_box = "box1" if uid == "0" else "box0"
        probes = []

        class Platform(NamedSandboxPlatform):
            async def __call__(self, req):
                if req.method == "POST" and req.path.endswith("/command"):
                    command = (await req.json())["command"]
                    if command == "id -u":
                        probes.append(command)
                        return self.events({"type": "stdout", "text": f"{uid}\n"}, {"type": "execution_complete"})
                    if (
                        uid is not None
                        and denied_box in req.path
                        and command.startswith("install -d -m 700 /private ")
                    ):
                        probes.append("denied")
                        return self.events(
                            {"type": "stderr", "text": "Permission denied"},
                            {"type": "error", "error": {"ename": "exit", "evalue": "1", "traceback": []}},
                        )
                return await super().__call__(req)

        platform = Platform()
        result = asyncio.run(run_named_trial(tmp_path, named_task(shared=uid != "0"), platform))
        if uid == "0":
            assert result == Failure("COMMAND_SETUP_FAILED", "grader", "Permission denied")
        elif uid == "invalid":
            assert result == Failure("WORKER_SETUP_FAILED", "worker", "Permission denied")
            assert not platform.commands
        else:
            assert result == TrialResult(1, "MaxTurns", ["observed-a", "observed-b"])
            root = "/private" if uid is None else "/tmp/.xtuner-private-1000"
            assert len(platform.commands) == 2
            assert all(f"{root}/jobs/" in command for _, command in platform.commands.values())
        assert probes == ([] if uid is None else ["denied", "id -u"])


@pytest.mark.parametrize(
    "shared,service_box,count",
    [(True, None, 1), (False, None, 2), (False, "solver", 2), (False, "judge", 2), (False, "third", 3)],
)
@pytest.mark.parametrize("proof", [b"proof\r\n", b""])
def test_named_trial_reuses_resources_services_and_hands_off_original_bytes(
    tmp_path, shared, service_box, count, proof
):
    from named_sandbox_http_fixture import NamedSandboxPlatform

    from xtuner.v1.rl.agent_loop.trial_agent_loop.trial.base import TrialResult

    platform = NamedSandboxPlatform(proof=proof)
    result = asyncio.run(run_named_trial(tmp_path, named_task(shared=shared, service_box=service_box), platform))
    assert result == TrialResult(1, "MaxTurns", ["observed-a", "observed-b"])
    assert len(platform.creates) == len(set(platform.deletes)) == count
    assert len({payload["env"]["EXECD_ACCESS_TOKEN"] for payload in platform.creates}) == count
    assert sum("mini_agent.worker" in command for _, command in platform.commands.values()) == 1
    assert [
        blob
        for files in platform.files.values()
        for path, blob in files.items()
        if path.endswith(("/input/b", "/input/c"))
    ] == [proof, proof]
    assert (tmp_path / "attempt/snapshot/work/a").read_bytes() == proof
    cleanup = json.loads((tmp_path / "attempt/cleanup.json").read_bytes())
    assert cleanup["errors"] == [] and cleanup["remaining_ids"] == []
    assert len(cleanup["released_resources"]) == count
    if service_box:
        owner = next(
            payload for payload in platform.creates if any(port["containerPort"] == 8080 for port in payload["ports"])
        )
        assert owner["image"]["uri"] == "same-digest"
    if not shared and not service_box:
        paths = platform.calls
        assert (
            paths.index(("DELETE", "/v1/sandboxes/box0"))
            < [i for i, call in enumerate(paths) if call == ("POST", "/v1/sandboxes")][1]
        )


@pytest.mark.parametrize(
    "fault,expected,count",
    [
        ("release-box0", "RESOURCE_RELEASE_UNCONFIRMED", 1),
        ("release-box1", "RESOURCE_RELEASE_UNCONFIRMED", 2),
        ("missing", "ARTIFACT_MISSING", 1),
    ],
)
def test_named_trial_blocks_following_stage_or_score_on_missing_evidence(tmp_path, fault, expected, count):
    from mini_agent import Failure
    from named_sandbox_http_fixture import NamedSandboxPlatform

    platform = NamedSandboxPlatform(fault=fault)
    result = asyncio.run(run_named_trial(tmp_path, named_task(), platform))
    assert isinstance(result, Failure) and result.code == expected
    assert len(platform.creates) == count and len(platform.deleted) == count
    assert json.loads((tmp_path / "attempt/cleanup.json").read_bytes())["errors"] == []


@pytest.mark.parametrize(
    "fault",
    [
        "unknown",
        "duplicate-port",
        "forward-service",
        "unbound-artifact",
        "source-path",
        "target-path",
        "mixed",
        "old-format",
        "invalid-port-type",
        "invalid-release",
        "invalid-image-type",
        "static-collision",
        "no-workspace",
    ],
)
def test_task_spec_rejects_invalid_declarations_before_creating(tmp_path, fault):
    from mini_agent import Failure
    from named_sandbox_http_fixture import NamedSandboxPlatform

    from xtuner.v1.rl.agent_loop.trial_agent_loop.sandbox.types import cmd, service_url

    data = named_task(service_box="solver")
    if fault == "unknown":
        data["verify"]["sandbox"] = "missing"
    elif fault == "duplicate-port":
        data["services"].append({**data["services"][0], "name": "second"})
    elif fault == "forward-service":
        data["services"][0]["command"] = cmd("serve-fixture", service_url("lookup"))
    elif fault == "unbound-artifact":
        data["verify"]["inputs"]["input/b"] = "missing"
    elif fault == "source-path":
        data["run_agent"]["outputs"]["candidate"] = "../a"
    elif fault == "target-path":
        data["verify"]["inputs"]["/absolute"] = "candidate"
    elif fault == "mixed":
        data["main"] = {}
    elif fault == "old-format":
        data = {"main": {}, "services": [], "verifier": {}, "grade_options": {}}
    elif fault == "invalid-port-type":
        data["services"][0]["port"] = True
    elif fault == "invalid-release":
        data["sandboxes"]["solver"]["release"] = "now"
    elif fault == "invalid-image-type":
        data["sandboxes"]["solver"]["image"] = 1234
    elif fault == "static-collision":
        data["verify"]["command"]["files"]["input/b"] = str(tmp_path / "private-grader")
    else:
        data["prepare"].pop("solver")
    platform = NamedSandboxPlatform()
    result = asyncio.run(run_named_trial(tmp_path, data, platform))
    assert isinstance(result, Failure) and result.code == "TRIAL_EXECUTION_EXCEPTION"
    assert platform.calls == []


def test_agent_input_binding_detects_tampered_snapshot(tmp_path):
    import hashlib

    from mini_agent import Failure

    from xtuner.v1.rl.agent_loop.trial_agent_loop.trial.sandbox_trial import bind_agent_inputs

    path = tmp_path / "snapshot/work/a"
    path.parent.mkdir(parents=True)
    path.write_bytes(b"original")
    (tmp_path / "snapshot_sha256.json").write_text(json.dumps({"work/a": hashlib.sha256(b"original").hexdigest()}))
    path.write_bytes(b"changed")
    outcome = bind_agent_inputs(tmp_path, {"candidate": "work/a"}, {"work/a": str(path)}, {"input/b": "candidate"})
    assert isinstance(outcome, Failure) and outcome.code == "SNAPSHOT_MISMATCH"


def test_explicit_release_receives_late_id_and_stops_only_readiness(tmp_path):
    from mini_agent import Failure

    async def scenario():
        started, handoff = asyncio.Event(), asyncio.Event()
        posts, deleted = [], []

        async def provider(req):
            if req.method == "POST":
                posts.append(await req.json())
                started.set()
                await handoff.wait()
                return web.json_response({"id": "late-owned"})
            if req.method == "DELETE":
                deleted.append("late-owned")
                return web.Response(status=204)
            return web.Response(status=404) if deleted else web.json_response({"state": "pending"})

        key = tmp_path / "key"
        key.write_text("external-key")
        async with platform_server(provider) as url:
            async with SandboxRuntime(
                SandboxRuntimeConfig(
                    endpoint=url,
                    project="test",
                    credential_file=str(key),
                    harness=HarnessSpec("mini_swe"),
                    max_turns=1,
                    tool_user=None,
                    tool_env={},
                    require_clean_exit=True,
                ),
                context(tmp_path, cleanup=1, create_rpc=1),
                ResourceSpec(),
            ) as rt:
                acquisition = asyncio.create_task(rt.acquire("solver", image="lean"))
                await started.wait()
                release = asyncio.create_task(rt.release("solver"))
                handoff.set()
                assert await release is None
                result = (await asyncio.gather(acquisition, return_exceptions=True))[0]
                assert isinstance(result, (asyncio.CancelledError, Failure))
                assert await rt.release("solver") is None
                with pytest.raises(ValueError, match="already released"):
                    await rt.acquire("solver", image="lean")
        assert len(posts) == 1 and deleted == ["late-owned"]
        cleanup = json.loads((tmp_path / "cleanup.json").read_bytes())
        assert cleanup["errors"] == [] and cleanup["released_resources"]["solver"]["source"] == "explicit"
        assert rt.cleanup_failure is None

    asyncio.run(scenario())


def test_twice_cancelled_explicit_release_waits_for_the_original_delete(tmp_path):
    from named_sandbox_http_fixture import NamedSandboxPlatform

    async def scenario():
        platform = NamedSandboxPlatform(fault="cancel-delete")
        owner = asyncio.create_task(run_named_trial(tmp_path, named_task(), platform))
        await asyncio.wait_for(platform.delete_started.wait(), 2)
        owner.cancel()
        await asyncio.sleep(0)
        owner.cancel()
        platform.finish_delete.set()
        with pytest.raises(asyncio.CancelledError):
            await owner
        assert len(platform.creates) == 1 and platform.deletes == ["box0"]
        cleanup = json.loads((tmp_path / "attempt/cleanup.json").read_bytes())
        assert cleanup["released_resources"]["solver"]["source"] == "explicit" and cleanup["errors"] == []

    asyncio.run(scenario())


@pytest.mark.parametrize("strict,unknown", [(False, False), (True, False), (True, True)])
def test_strict_exit_uses_cleanup_evidence_without_claiming_ttl_as_deletion(tmp_path, strict, unknown):
    async def scenario():
        async def provider(req):
            if req.method == "POST":
                return web.Response(status=503) if unknown else web.json_response({"id": "owned"})
            if req.method == "DELETE":
                return web.Response(status=503)
            if req.path.endswith("/ping"):
                return web.json_response({"ok": True})
            return web.json_response({"state": "running"})

        key = tmp_path / "key"
        key.write_text("external-key")
        async with platform_server(provider) as url:
            rt = SandboxRuntime(
                SandboxRuntimeConfig(
                    endpoint=url,
                    project="test",
                    credential_file=str(key),
                    harness=HarnessSpec("mini_swe"),
                    max_turns=1,
                    tool_user=None,
                    tool_env={},
                    require_clean_exit=strict,
                ),
                context(tmp_path, cleanup=0.03, sandbox_ttl=60),
                ResourceSpec(),
            )

            async def execute():
                async with rt:
                    await rt.acquire("solver", image="lean")

            if unknown:
                with pytest.raises(RuntimeError, match="isolation unconfirmed"):
                    await execute()
            else:
                await execute()
                assert (rt.cleanup_failure.code if rt.cleanup_failure else None) == (
                    "SANDBOX_CLEANUP_UNCONFIRMED" if strict else None
                )
        cleanup = json.loads((tmp_path / "cleanup.json").read_bytes())
        assert cleanup["released_resources"] == {}
        assert bool(cleanup["unresolved_creates"]) == unknown

    asyncio.run(scenario())


@pytest.mark.parametrize("split", [False, True])
def test_documented_named_task_and_custom_build(tmp_path, split):
    import re
    from types import SimpleNamespace

    from mini_agent import Failure
    from named_sandbox_http_fixture import NamedSandboxPlatform

    from xtuner.v1.rl.agent_loop.trial_agent_loop.sandbox.types import cmd
    from xtuner.v1.rl.agent_loop.trial_agent_loop.trial.base import TrialResult
    from xtuner.v1.rl.agent_loop.trial_agent_loop.trial.sandbox_trial import SandboxTrial, SandboxTrialConfig

    repo = Path(__file__).resolve().parents[2]
    readme = repo / "xtuner/v1/rl/agent_loop/trial_agent_loop/README.md"
    (raw,) = re.findall(r"```json\n(.*?)\n```", readme.read_text(), re.S)
    row = json.loads(raw)
    task = TaskInput.from_dict(row["extra_info"]["task"])
    if split:
        task.data["sandboxes"]["judge"] = {"image": "same-digest", "release": "after_last_use"}
        task.data["verify"]["sandbox"] = "judge"
    platform = NamedSandboxPlatform()
    assert asyncio.run(run_named_trial(tmp_path, task.data, platform)) == TrialResult(
        1, "MaxTurns", ["observed-a", "observed-b"]
    )
    assert len(platform.creates) == (2 if split else 1)

    # This is the documented task-specific build(ctx) extension, using the same public lifecycle.
    class CheckTrial(SandboxTrial):
        async def run_task(self, task, rt):
            handle = await rt.acquire("review", image=task.data["image"])
            if isinstance(handle, Failure):
                return handle
            evidence = await rt.verify(handle, command=cmd("grade-fixture"), outputs=["grade.json"])
            if isinstance(evidence, Failure):
                return evidence
            return TrialResult(json.loads(evidence.files["grade.json"])["score"], observed_request_ids=[])

    class CheckConfig(SandboxTrialConfig):
        def build(self, ctx):
            return CheckTrial(self, ctx)

    async def custom():
        external = NamedSandboxPlatform()
        async with platform_server(external) as url:
            cfg = CheckConfig(
                runtime=SandboxRuntimeConfig(
                    endpoint=url,
                    project="test",
                    credential_file=str(tmp_path / "key"),
                    command_mode="native",
                    harness=HarnessSpec("mini_swe"),
                )
            )
            custom_task = TaskInput.from_dict(
                {"key": ["example", "check"], "instruction": "", "data": {"image": "same-digest"}}
            )
            ctx = TrialContext(
                custom_task,
                "custom",
                tmp_path / "custom",
                Budgets(request=1, cleanup=1),
                ModelSettings("http://model", "custom", "example", {}, SequenceLimits(100, 100, 10)),
                SimpleNamespace(),
            )
            assert await cfg.build(ctx).run() == TrialResult(1, observed_request_ids=[])
        assert len(external.creates) == 1 and external.deleted == {"box0"}

    asyncio.run(custom())


@pytest.mark.parametrize(
    "case,error",
    [
        ("overflow", None),
        ("regular-chown", "ordinary inode"),
        ("workspace", "workspace write denied"),
        ("git", "git write denied"),
        ("useradd", "user creation failed"),
        ("private", "private directory setup failed"),
    ],
)
def test_worker_access_accepts_only_overflow_inodes_and_checks_public_writes(tmp_path, case, error):
    from mini_agent import Failure

    from xtuner.v1.rl.agent_loop.trial_agent_loop.sandbox.types import PreparedWorkspace

    workspace = tmp_path / "workspace"
    gitdir = workspace / ".git"
    gitdir.mkdir(parents=True)
    (workspace / "ordinary").touch()
    private = tmp_path / "sandbox-private"
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    platform_command = bin_dir / "platform-command"
    platform_command.write_text(
        """#!/bin/sh
case "${0##*/}" in
    id) exit 1 ;;
    useradd)
        test "$ACCESS_CASE" != useradd || { echo 'user creation failed' >&2; exit 1; }
        ;;
    install)
        test "$ACCESS_CASE" != private || { echo 'private directory setup failed' >&2; exit 1; }
        exec /usr/bin/install "$@"
        ;;
    chown)
        if [ "$1" = -R ]; then
            case "$ACCESS_CASE" in
                overflow|regular-chown) echo 'chown: Operation not permitted' >&2; exit 1 ;;
            esac
        elif [ "$ACCESS_CASE" = regular-chown ]; then
            for path do
                test "${path##*/}" != ordinary || { echo 'ordinary inode' >&2; exit 1; }
            done
        fi
        ;;
    cat)
        case "$1" in
            */overflowuid) echo "$OVERFLOW_UID" ;;
            */overflowgid) echo "$OVERFLOW_GID" ;;
            *) exec /bin/cat "$@" ;;
        esac
        ;;
    runuser) shift 3; exec "$@" ;;
    mktemp)
        case "$ACCESS_CASE:$*" in
            workspace:*/workspace/.mini-agent-access.*) echo 'workspace write denied' >&2; exit 1 ;;
            git:*/.git/.mini-agent-access.*) echo 'git write denied' >&2; exit 1 ;;
        esac
        exec /usr/bin/mktemp "$@"
        ;;
esac
"""
    )
    platform_command.chmod(0o700)
    for name in ("id", "useradd", "install", "chown", "cat", "runuser", "mktemp"):
        (bin_dir / name).symlink_to(platform_command)
    actual = workspace.stat()
    env = {
        "PATH": f"{bin_dir}:/usr/bin:/bin",
        "ACCESS_CASE": case,
        # Model the sandbox kernel reporting overflow IDs for the inodes
        # rejected by its chown. Use real find and the host's fixture inodes.
        "OVERFLOW_UID": str(actual.st_uid if case == "overflow" else 1 + actual.st_uid),
        "OVERFLOW_GID": str(1 + actual.st_gid),
    }

    async def scenario():
        deleted = False
        requests = []

        async def platform(req):
            nonlocal deleted
            if req.path == "/v1/sandboxes":
                return web.json_response({"id": "owned"})
            if req.path == "/v1/sandboxes/owned":
                if req.method == "DELETE":
                    deleted = True
                    return web.Response(status=204)
                return web.Response(status=404) if deleted else web.json_response({"state": "running"})
            if req.path.endswith("/ping"):
                return web.json_response({"ok": True})
            if req.path.endswith("/files/upload"):
                parts = await req.multipart()
                requests.append(json.loads(await (await parts.next()).read()))
                # The test stops where access grants permission to send the worker request.
                return web.Response(status=503)
            assert req.path.endswith("/command")
            body = await req.json()
            if "env -0" in body["command"]:
                stdout, stderr, rc = b"LANG=C\0", b"", 0
            else:
                assert not body["command"].startswith(("id -u", "install -d -m 700 /private "))
                command = body["command"].replace("/private", str(private))
                shell = await asyncio.create_subprocess_exec(
                    "/bin/sh",
                    "-c",
                    command,
                    env=env,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                )
                stdout, stderr = await shell.communicate()
                rc = shell.returncode
            result = [
                {"type": "stdout", "text": stdout.decode()},
                {"type": "stderr", "text": stderr.decode()},
                {"type": "error", "error": {"ename": "exit", "evalue": str(rc), "traceback": []}}
                if rc
                else {"type": "execution_complete"},
            ]
            return web.Response(text="\n".join(map(json.dumps, result)))

        key = tmp_path / "key"
        key.write_text("test")
        async with platform_server(platform) as url:
            async with SandboxRuntime(
                SandboxRuntimeConfig(
                    endpoint=url,
                    project="test",
                    credential_file=str(key),
                    harness=HarnessSpec("claude_code"),
                    max_turns=1,
                    tool_user="agent-tools",
                    tool_env={},
                ),
                context(tmp_path, request=3),
                ResourceSpec(),
            ) as runtime:
                owned = await runtime.acquire("main", image="platform-image")
                outcome = await runtime.run_agent(PreparedWorkspace(owned, str(workspace)), "test")
                assert isinstance(outcome, Failure)
            assert deleted
        if error is None:
            assert outcome.code == "UPLOAD_FAILED" and len(requests) == 1
            assert (private.stat().st_mode & 0o777) == 0o700
            assert ((private / "jobs").stat().st_mode & 0o777) == 0o700
            assert not list(workspace.glob(".mini-agent-access.*"))
            assert not list(gitdir.glob(".mini-agent-access.*"))
        else:
            assert outcome.code == "WORKER_SETUP_FAILED" and outcome.phase == "worker"
            assert error in outcome.detail
            assert requests == []

    asyncio.run(scenario())


@pytest.mark.parametrize("invalid", [0, -1, True, False, 1.0])
def test_sandbox_trial_rejects_invalid_worker_body_limit(tmp_path, invalid):
    from pydantic import ValidationError

    from xtuner.v1.rl.agent_loop.trial_agent_loop.trial.sandbox_trial import SandboxTrialConfig

    with pytest.raises(ValidationError, match="bridge_max_body_bytes"):
        SandboxTrialConfig(
            runtime=SandboxRuntimeConfig(
                endpoint="http://127.0.0.1",
                project="test",
                credential_file=str(tmp_path / "key"),
                harness=HarnessSpec("mini_swe"),
                bridge_max_body_bytes=invalid,
            )
        )


@pytest.mark.parametrize("limit", [None, 2 * 1024**2])
def test_sandbox_trial_sends_body_limit_in_worker_request(tmp_path, limit):
    from mini_agent import WorkerRequest
    from named_sandbox_http_fixture import NamedSandboxPlatform

    from xtuner.v1.rl.agent_loop.trial_agent_loop.trial.base import TrialResult

    platform = NamedSandboxPlatform()
    options = {} if limit is None else {"bridge_max_body_bytes": limit}
    result = asyncio.run(run_named_trial(tmp_path, named_task(shared=True), platform, **options))
    assert isinstance(result, TrialResult), result
    (wire,) = (
        content
        for files in platform.files.values()
        for path, content in files.items()
        if path.endswith("/request.json")
    )
    request = WorkerRequest.from_json(wire.decode())
    assert request.max_request_body_bytes == (16 * 1024**2 if limit is None else limit)


@pytest.mark.parametrize("invalid", [1, 0, "false", None])
def test_sandbox_trial_rejects_non_boolean_reap_descendants(tmp_path, invalid):
    # 宿主配置入口同样拒绝非布尔值，避免静默反转守护进程保留语义。
    from pydantic import ValidationError

    with pytest.raises(ValidationError, match="reap_descendants"):
        SandboxRuntimeConfig(
            endpoint="http://127.0.0.1",
            project="test",
            credential_file=str(tmp_path / "key"),
            harness=HarnessSpec("mini_swe"),
            reap_descendants=invalid,
        )


@pytest.mark.parametrize("reap_descendants", [None, False])
def test_sandbox_trial_sends_reap_descendants_in_worker_request(tmp_path, reap_descendants):
    # 宿主配置必须原样落进 request.json：默认 True，显式 False 不得被默认值覆盖。
    from mini_agent import WorkerRequest
    from named_sandbox_http_fixture import NamedSandboxPlatform

    from xtuner.v1.rl.agent_loop.trial_agent_loop.trial.base import TrialResult

    platform = NamedSandboxPlatform()
    options = {} if reap_descendants is None else {"reap_descendants": reap_descendants}
    result = asyncio.run(run_named_trial(tmp_path, named_task(shared=True), platform, **options))
    assert isinstance(result, TrialResult), result
    (wire,) = (
        content
        for files in platform.files.values()
        for path, content in files.items()
        if path.endswith("/request.json")
    )
    request = WorkerRequest.from_json(wire.decode())
    assert request.reap_descendants is (True if reap_descendants is None else reap_descendants)


def test_task_documentation_entry_links_resolve_to_the_shared_contract():
    import re

    repo = Path(__file__).resolve().parents[2]
    target = repo / "xtuner/v1/rl/agent_loop/trial_agent_loop/README.md"
    for relative in (
        "AGENTS.md",
        "README.md",
        "README_zh-CN.md",
    ):
        path = repo / relative
        links = re.findall(r"\]\(([^)]+)\)", path.read_text())
        assert any((path.parent / link.split("#")[0]).resolve() == target for link in links)
    for relative in (
        "xtuner/v1/rl/agent_loop/trial_agent_loop/README.md",
        "plugins/mini_agent/README.md",
        "xtuner/v1/rl/observability/README.md",
    ):
        path = repo / relative
        for link in re.findall(r"\]\(([^)]+)\)", path.read_text()):
            if not re.match(r"https?:|#", link):
                assert (path.parent / link.split("#")[0]).exists(), (relative, link)


def test_shell_command_uses_absolute_env_to_bypass_image_path_shadows():
    # TB 的 terminalbench-seta 镜像在 /usr/local/bin/env 放了不转发 argv 的包装脚本，
    # 相对名 `env` 会静默执行 0 字节命令；固定绝对路径后 worker 才能真正启动。
    command = shell_command({"LANG": "C.UTF-8"}, ("python3", "-I", "-c", "print(1)"))
    assert command == "/usr/bin/env -u EXECD_ACCESS_TOKEN LANG=C.UTF-8 python3 -I -c 'print(1)'"


class TestWaitReadyDiagnostics:
    """Sandbox/ready 失败终态保留平台诊断，且绝不泄露凭据或非诊断字段。"""

    @staticmethod
    def _dbox_info(**overrides):
        # DBox 真实失败报文的最小完整形状：env.token、image 等非诊断字段不得进入 detail。
        info = {
            "id": "failed-id",
            "sandboxID": "failed-id",
            "state": "failed",
            "status": {"state": "failed"},
            "runtimeType": "container",
            "capabilities": {"snapshot": False, "pause": False},
            "projectID": "test",
            "createdBy": "user",
            "image": {"uri": "registry.example/secret-image:1"},
            "metadata": {"operation_id": "op", "purpose": "agent-rl-attempt"},
            "timeout": 600,
            "maxLifeTime": 600,
            "entrypoint": ["sleep", "inf"],
            "resourceLimits": {"cpu": "1", "memory": "1024Mi"},
            "env": {"EXECD_ACCESS_TOKEN": "sha256:secret-token"},
            "ports": [{"containerPort": 18080, "name": "p18080", "protocol": "tcp"}],
            "extensions": {"project": "test", "runtimeClassName": "sysbox-runc"},
            "backendName": "opensandbox",
        }
        info.update(overrides)
        return info

    @staticmethod
    def _wait_ready(tmp_path, info):
        # 走真实 OpenSandboxClient 与本地 HTTP 平台替身，只替换外部平台报文。
        from mini_agent import Failure

        from xtuner.v1.rl.agent_loop.trial_agent_loop.sandbox.types import ResourceHandle

        async def scenario():
            async def platform(req):
                return web.json_response(info)

            key = tmp_path / "key"
            key.write_text("external-key")
            async with platform_server(platform) as url:
                client = OpenSandboxClient(
                    SandboxRuntimeConfig(
                        endpoint=url,
                        project="test",
                        credential_file=str(key),
                        harness=HarnessSpec("mini_swe"),
                    ),
                    "attempt-1",
                )
                try:
                    return await client.wait_ready(ResourceHandle("main", "failed-id", token="execd"), timeout=2)
                finally:
                    await client.aclose()

        result = asyncio.run(scenario())
        assert isinstance(result, Failure) and result.code == "SANDBOX_NOT_READY"
        return result

    @pytest.mark.parametrize(
        ("info", "expected_detail"),
        [
            (
                {
                    "state": "failed",
                    "status": {"state": "failed", "reason": "ImagePullBackOff", "message": "pull failed"},
                },
                'failed-id: {"message": "pull failed", "reason": "ImagePullBackOff"}',
            ),
            ({"state": "failed", "message": "ImagePullBackOff"}, 'failed-id: {"message": "ImagePullBackOff"}'),
            ({"state": "failed"}, "failed-id"),
        ],
    )
    def test_failed_state_reports_platform_diagnostics(self, tmp_path, info, expected_detail):
        # 失败终态应把平台 status 或顶层 reason/message 拼进 detail，无诊断字段时返回裸 id。
        assert self._wait_ready(tmp_path, info).detail == expected_detail

    def test_full_dbox_payload_never_leaks_env_token(self, tmp_path):
        # 完整 DBox 报文必须使用平铺 message，且 detail 不包含 env 凭据或 image 等非诊断字段。
        detail = self._wait_ready(tmp_path, self._dbox_info(message="ImagePullBackOff: image not found")).detail
        assert detail == 'failed-id: {"message": "ImagePullBackOff: image not found"}'
        assert "secret-token" not in detail
        assert "secret-image" not in detail

    def test_empty_status_fields_fall_back_to_metadata_failure_reason(self, tmp_path):
        # status 的 reason/message 为空串时不得阻止回退，应保留 metadata.failureReason。
        info = self._dbox_info(
            status={"state": "failed", "reason": "", "message": ""},
            metadata={"failureReason": "exitCode=137", "operation_id": "op"},
        )
        detail = self._wait_ready(tmp_path, info).detail
        assert detail == 'failed-id: {"failureReason": "exitCode=137"}'
        assert "secret-token" not in detail

    def test_full_payload_without_diagnostics_returns_bare_id(self, tmp_path):
        # 完整报文没有任何诊断字段时必须严格返回裸 sandbox_id，不 dump 其他配置。
        assert self._wait_ready(tmp_path, self._dbox_info()).detail == "failed-id"

    def test_long_platform_diagnostics_are_truncated(self, tmp_path):
        # 平台报文可能很长，Failure.detail 只保留前 500 个诊断字符。
        detail = self._wait_ready(tmp_path, self._dbox_info(message="x" * 600)).detail
        assert len(detail) == len("failed-id: ") + 500
        assert detail.startswith('failed-id: {"message": "xxxx')

    def test_hbox_failed_state_reports_diagnostics_without_access_token(self, tmp_path):
        # HBox 嵌套 status 失败终态同样保留 reason/message，且不泄露 create 返回的 accessToken。
        from mini_agent import Failure

        from xtuner.v1.rl.agent_loop.trial_agent_loop.sandbox.client import HBoxClient
        from xtuner.v1.rl.agent_loop.trial_agent_loop.sandbox.types import ResourceHandle

        async def scenario():
            async def platform(req):
                assert req.query["project"] == "test"
                if req.method == "POST":
                    return web.json_response(
                        {"id": "hbox-failed", "status": {"state": "Pending"}, "accessToken": "server-secret-sat"},
                        status=202,
                    )
                return web.json_response({"status": {"state": "Failed", "reason": "OOMKilled", "message": "killed"}})

            key = tmp_path / "key"
            key.write_text("external-key")
            async with platform_server(platform) as url:
                client = HBoxClient(
                    SandboxRuntimeConfig(
                        platform="hbox",
                        endpoint=url,
                        project="test",
                        credential_file=str(key),
                        harness=HarnessSpec("mini_swe"),
                    ),
                    "attempt-1",
                )
                try:
                    created = await client.create(
                        image="swe-image",
                        ports=(),
                        resources=ResourceSpec(cpus=1, memory_mb=1024),
                        ttl=60,
                        token="execd-token",
                        op_id="op",
                        timeout=2,
                    )
                    assert created == ("hbox-failed", "")
                    return await client.wait_ready(ResourceHandle("main", created[0], token="execd-token"), timeout=2)
                finally:
                    await client.aclose()

        result = asyncio.run(scenario())
        assert isinstance(result, Failure) and result.code == "SANDBOX_NOT_READY"
        assert result.detail == 'hbox-failed: {"message": "killed", "reason": "OOMKilled"}'
        assert "server-secret-sat" not in result.detail
