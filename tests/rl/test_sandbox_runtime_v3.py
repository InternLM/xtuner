"""Runtime lifecycle through a real HTTP connection to an external platform double."""

import asyncio
import json
import socket
from contextlib import asynccontextmanager
from pathlib import Path

import pytest
from aiohttp import web
from mini_agent import HarnessSpec, ModelSettings, SequenceLimits

from xtuner.v1.rl.agent_loop.trial_agent_loop.sandbox.runtime import SandboxRuntime
from xtuner.v1.rl.agent_loop.trial_agent_loop.sandbox.types import SandboxConfig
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


@pytest.mark.parametrize("credential", ["external:key", '{"access_key_id":"external","secret_key":"key"}'])
def test_hbox_opensandbox_lifecycle_files_and_native_commands(tmp_path, credential):
    from xtuner.v1.rl.agent_loop.trial_agent_loop.sandbox.client import OpenSandboxCommands
    from xtuner.v1.rl.agent_loop.trial_agent_loop.sandbox.types import ResourceHandle

    async def scenario():
        creates, deleted, files = [], [], {}

        async def platform(req):
            if "/proxy/" in req.path:
                assert "project" not in req.query
            else:
                assert req.query["project"] == "hbox-project"
            assert req.headers["OPEN-SANDBOX-API-KEY"] == "external:key"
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
        key.write_text(credential)
        async with platform_server(platform) as url:
            client = SandboxConfig(
                backend="opensandbox",
                platform="hbox",
                endpoint=url,
                project="hbox-project",
                credential_file=str(key),
                command_mode="native",
            ).build("attempt-1")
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
                ctx=context(tmp_path, attempt=2, cleanup=2),
                sandbox_cfg=SandboxConfig(platform="hbox", endpoint=url, project="test", credential_file=str(key)),
                default_resources=ResourceSpec(cpus=2, memory_mb=8192),
                harness=HarnessSpec("mini_swe"),
                max_turns=1,
                tool_user=None,
                tool_env={},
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
            cfg = SandboxConfig(endpoint=url, project="test", credential_file=str(key))
            with TrialObservation(observation) as attempt:
                async with SandboxRuntime(
                    ctx=context(tmp_path),
                    sandbox_cfg=cfg,
                    default_resources=ResourceSpec(cpus=1, memory_mb=64),
                    harness=HarnessSpec("mini_swe"),
                    max_turns=1,
                    tool_user=None,
                    tool_env={},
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
                SandboxConfig(endpoint=url, project="test", credential_file=str(key)), "rpc-budget"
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
                ctx=context(tmp_path, attempt=2, cleanup=2),
                sandbox_cfg=SandboxConfig(backend=backend, endpoint=url, project="test", credential_file=str(key)),
                default_resources=ResourceSpec(),
                harness=HarnessSpec("mini_swe"),
                max_turns=1,
                tool_user=None,
                tool_env={},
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
            cfg = SandboxConfig(endpoint=url, project="test", credential_file=str(key))
            async with SandboxRuntime(
                ctx=context(tmp_path),
                sandbox_cfg=cfg,
                default_resources=ResourceSpec(cpus=2, memory_mb=4096),
                harness=HarnessSpec("mini_swe"),
                max_turns=1,
                tool_user=None,
                tool_env={},
            ) as sb:
                one = await sb.acquire("main", image="native-image", resources=ResourceSpec(memory_mb=8192))
                two = await sb.acquire("main", image="native-image")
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
                SandboxConfig(backend="env_gateway", endpoint=url, project="test", credential_file=str(key))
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
                    ctx=context(tmp_path, attempt=5, verifier=5, request=2),
                    sandbox_cfg=SandboxConfig(endpoint=url, project="test", credential_file=str(key)),
                    default_resources=ResourceSpec(),
                    harness=HarnessSpec("mini_swe"),
                    max_turns=1,
                    tool_user=None,
                    tool_env={},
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
            cfg = SandboxConfig(endpoint=url, project="test", credential_file=str(key))

            async def attempt():
                async with SandboxRuntime(
                    ctx=context(tmp_path, cleanup=2, create_rpc=1),
                    sandbox_cfg=cfg,
                    default_resources=ResourceSpec(),
                    harness=HarnessSpec("mini_swe"),
                    max_turns=1,
                    tool_user=None,
                    tool_env={},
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
            (Path(__file__).parent / "fixtures/opensandbox/exit7.events").read_bytes(),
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
                SandboxConfig(endpoint=url, project="test", credential_file=str(key)), "attempt-1"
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
            cfg = SandboxConfig(endpoint=url, project="test", credential_file=str(key))
            async with SandboxRuntime(
                ctx=context(tmp_path, attempt=5, verifier=5, request=1),
                sandbox_cfg=cfg,
                default_resources=ResourceSpec(),
                harness=HarnessSpec("mini_swe"),
                max_turns=1,
                tool_user=None,
                tool_env={},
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
                sandbox=SandboxConfig(endpoint=url, project="test", credential_file=str(key)),
                harness=HarnessSpec("mini_swe"),
                decode_grade=decode,
            )
            task = TaskInput(
                ("test", "failed-setup"),
                "never starts",
                {
                    "services": [],
                    "main": {
                        "image": "test",
                        "workspace": str(tmp_path / "workspace"),
                        "public_bundle": None,
                        "setup": cmd("bash", "-c", "exit 3"),
                    },
                    "verifier": {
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
                sandbox=SandboxConfig(endpoint=url, project="test", credential_file=str(key)),
                harness=HarnessSpec("mini_swe"),
                decode_grade=lambda *_: 1,
            )
            task = TaskInput(
                ("test", "rate-limited"),
                "unused",
                {
                    "services": [],
                    "main": {
                        "image": "test",
                        "workspace": str(tmp_path / "workspace"),
                        "public_bundle": None,
                        "setup": cmd("bash", "-c", "true"),
                    },
                    "verifier": {},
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
                SandboxConfig(backend="env_gateway", endpoint=url, project="test", credential_file=str(key)),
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
            cfg = SandboxConfig(endpoint=url, project="test", credential_file=str(key), command_mode="native")
            async with SandboxRuntime(
                ctx=context(folder),
                sandbox_cfg=cfg,
                default_resources=ResourceSpec(),
                harness=HarnessSpec("mini_swe"),
                max_turns=1,
                tool_user=None,
                tool_env={},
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
                SandboxConfig(endpoint=url, project="test", credential_file=str(key)), "attempt-1"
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
            cfg = SandboxConfig(endpoint=url, project="test", credential_file=str(key), command_mode="native")

            async def attempt():
                async with SandboxRuntime(
                    ctx=context(tmp_path, verifier=0.1 if stop == "timeout" else 300, request=1),
                    sandbox_cfg=cfg,
                    default_resources=ResourceSpec(),
                    harness=HarnessSpec("mini_swe"),
                    max_turns=1,
                    tool_user=None,
                    tool_env={},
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
                with pytest.raises(asyncio.CancelledError):
                    await asyncio.wait_for(owner, 3)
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
            cfg = SandboxConfig(endpoint=url, project="test", credential_file=str(key))
            async with SandboxRuntime(
                ctx=context(tmp_path, cleanup=0.17),
                sandbox_cfg=cfg,
                default_resources=ResourceSpec(),
                harness=HarnessSpec("mini_swe"),
                max_turns=1,
                tool_user=None,
                tool_env={},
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
            cfg = SandboxConfig(endpoint=url, project="test", credential_file=str(key))

            async def attempt():
                async with SandboxRuntime(
                    ctx=context(tmp_path, cleanup=0.2, create_rpc=1),
                    sandbox_cfg=cfg,
                    default_resources=ResourceSpec(),
                    harness=HarnessSpec("mini_swe"),
                    max_turns=1,
                    tool_user=None,
                    tool_env={},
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
                    ctx=context(tmp_path, verifier=1, read_recovery=300, cleanup=0.5),
                    sandbox_cfg=SandboxConfig(
                        endpoint=url, project="test", credential_file=str(key), command_mode="native"
                    ),
                    default_resources=ResourceSpec(),
                    harness=HarnessSpec("mini_swe"),
                    max_turns=1,
                    tool_user=None,
                    tool_env={},
                ) as sb:
                    main = await sb.acquire("main", image="test")
                    started = monotonic()
                    result = await sb.verify(main, command=cmd("true"), outputs=[])
                    assert isinstance(result, Failure) and result.code == "SANDBOX_TERMINATED", result
                    assert "OOMKilled" in result.detail and "137" in result.detail
                    assert monotonic() - started < 1
        assert deleted and len(launches) == 1 and len(polls) == 1 and not interrupts
        cleanup = json.loads((tmp_path / "cleanup.json").read_text())
        assert cleanup["remaining_ids"] == [] and cleanup["errors"] == []
        report = read_report(tmp_path)
        assert report["resources"]["runtime_failures"]["by_cause"] == {"OOMKilled": 1}

    asyncio.run(scenario())


@pytest.mark.parametrize("service_failed", [True, False])
def test_native_job_stops_for_confirmed_service_oom_but_retains_running_service_unknown(tmp_path, service_failed):
    from mini_agent import Failure

    from xtuner.v1.rl.agent_loop.trial_agent_loop.sandbox.types import cmd
    from xtuner.v1.rl.observability import Observation, read_report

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
            if sid == service["sandbox_id"] and "main" in launched and service_failed:
                return web.json_response({"state": service["state"], "status": service["status"]})
            return web.json_response({"state": "running"})

        key = tmp_path / "key"
        key.write_text("external-test-key")
        observation = Observation(tmp_path / "observability", {"run_id": "service-oom", "session_id": "attempt-1"})
        async with platform_server(platform) as url:
            with observation.activate():
                async with SandboxRuntime(
                    ctx=context(tmp_path, verifier=0.8, read_recovery=300, cleanup=1),
                    sandbox_cfg=SandboxConfig(
                        endpoint=url, project="test", credential_file=str(key), command_mode="native"
                    ),
                    default_resources=ResourceSpec(),
                    harness=HarnessSpec("mini_swe"),
                    max_turns=1,
                    tool_user=None,
                    tool_env={},
                ) as sb:
                    resource = await sb.acquire("task-server", image="service-image")
                    endpoint = await sb.start_service(resource, command=cmd("service"), port=9111, ready=["ready"])
                    assert not isinstance(endpoint, Failure), endpoint
                    resource = await sb.acquire("main", image="main-image")
                    result = await sb.verify(resource, command=cmd("main"), outputs=[])
                    if service_failed:
                        assert isinstance(result, Failure) and result.code == "SANDBOX_TERMINATED", result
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
                SandboxConfig(endpoint=url, project="test", credential_file=str(key)), "attempt-1"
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
                    ctx=context(tmp_path, verifier=3),
                    sandbox_cfg=SandboxConfig(
                        endpoint=url, project="test", credential_file=str(key), command_mode=command_mode
                    ),
                    default_resources=ResourceSpec(),
                    harness=HarnessSpec("mini_swe"),
                    max_turns=1,
                    tool_user=None,
                    tool_env={},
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
