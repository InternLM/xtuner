"""Native workspaces through the Trial, worker, and actual sandbox HTTP adapters."""

import asyncio
import json
import shlex
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from aiohttp import web
from mini_agent import Failure, HarnessSpec, ModelSettings, SequenceLimits
from named_sandbox_http_fixture import NamedSandboxPlatform
from sandbox_http_fixture import SandboxPlatform
from test_sandbox_runtime_v3 import context, named_task, platform_server, run_named_trial

from xtuner.v1.rl.agent_loop.trial_agent_loop.sandbox.client import EnvGatewayClient
from xtuner.v1.rl.agent_loop.trial_agent_loop.sandbox.runtime import SandboxRuntime
from xtuner.v1.rl.agent_loop.trial_agent_loop.sandbox.types import (
    RESULT_DIR,
    TASK_DIR,
    WORKSPACE,
    ResourceHandle,
    SandboxRuntimeConfig,
    cmd,
)
from xtuner.v1.rl.agent_loop.trial_agent_loop.trial.base import (
    Budgets,
    ResourceSpec,
    TaskInput,
    TrialContext,
    TrialResult,
)
from xtuner.v1.rl.agent_loop.trial_agent_loop.trial.sandbox_trial import SandboxTrialConfig, TaskSpec
from xtuner.v1.rl.observability import Observation


class WorkspacePlatform(NamedSandboxPlatform):
    def __init__(self, paths=("/home/user",), *, pwd_text=None, pwd_rc=0):
        super().__init__()
        self.paths = paths
        self.pwd_text = pwd_text
        self.pwd_rc = pwd_rc
        self.requests = []

    async def __call__(self, request):
        if request.path.endswith("/command"):
            box = request.path.split("/")[3]
            raw = await request.read()
            body = json.loads(raw)
            self.requests.append((box, raw))
            if body["command"] == "pwd -P":
                assert "cwd" not in body
                if self.pwd_rc is None:
                    return web.Response(status=503)
                path = self.paths[int(box.removeprefix("box"))]
                events = [{"type": "stdout", "text": self.pwd_text if self.pwd_text is not None else path + "\n"}]
                if self.pwd_rc:
                    events.append({"type": "error", "error": {"evalue": str(self.pwd_rc)}})
                return self.events(*events, {"type": "execution_complete"})
            if body["command"].startswith("test -d "):
                path = self.paths[int(box.removeprefix("box"))]
                if shlex.split(body["command"]) == ["test", "-d", path]:
                    return self.events({"type": "execution_complete"})
                return self.events({"type": "error", "error": {"evalue": "1"}})
        return await super().__call__(request)


@asynccontextmanager
async def runtime_for(tmp_path, platform, *, tool_user=None):
    key = tmp_path / "key"
    key.write_text("external-key")
    async with platform_server(platform) as endpoint:
        async with SandboxRuntime(
            SandboxRuntimeConfig(
                endpoint=endpoint,
                project="test",
                credential_file=str(key),
                harness=HarnessSpec("mini_swe"),
                max_turns=1,
                tool_user=tool_user,
                tool_env={},
            ),
            context(tmp_path, command=2),
            ResourceSpec(),
        ) as runtime:
            yield runtime


def test_native_workspace_round_trips_as_a_required_null():
    data = named_task()
    data["prepare"]["solver"]["workspace"] = None
    task = TaskInput(("test", "native"), "solve", data)
    task = TaskInput.from_dict(json.loads(json.dumps(task.to_dict())))
    spec = TaskSpec.model_validate(task.data)
    spec.validate_references("opensandbox", "http://model")
    assert spec.model_dump()["prepare"]["solver"] == {"workspace": None}


@pytest.mark.parametrize("workspace", ["", {}, {"mode": "native"}, {"mode": "other"}, False])
def test_trial_rejects_invalid_workspace_before_creating_a_sandbox(tmp_path, workspace):
    data = named_task()
    data["prepare"]["solver"]["workspace"] = workspace
    platform = WorkspacePlatform()
    result = asyncio.run(run_named_trial(tmp_path, data, platform))
    assert isinstance(result, Failure) and result.code == "TRIAL_EXECUTION_EXCEPTION"
    assert platform.creates == []


@pytest.mark.parametrize("missing", ["workspace", "prepare", "solver_prepare"])
def test_trial_rejects_missing_workspace_declarations(tmp_path, missing):
    data = named_task()
    if missing == "workspace":
        del data["prepare"]["solver"]["workspace"]
    elif missing == "prepare":
        del data["prepare"]
    else:
        del data["prepare"]["solver"]
    platform = WorkspacePlatform()
    result = asyncio.run(run_named_trial(tmp_path, data, platform))
    assert isinstance(result, Failure) and result.code == "TRIAL_EXECUTION_EXCEPTION"
    assert platform.creates == []


@pytest.mark.parametrize("native_path", ["/home/user", "/"])
def test_native_workspace_wire_and_cache_follow_the_resource_id(tmp_path, native_path):
    spaced_path = "/work space "
    platform = WorkspacePlatform((native_path, spaced_path))

    async def scenario():
        async with runtime_for(tmp_path, platform) as runtime:
            first = await runtime.acquire("solver", image="same-digest")
            second = await runtime.acquire("grader", image="same-digest")
            assert not isinstance(first, Failure) and not isinstance(second, Failure)
            one, repeat, other = await asyncio.gather(
                runtime.prepare(first), runtime.prepare(first, workspace=None), runtime.prepare(second)
            )
            assert not isinstance(one, Failure) and not isinstance(other, Failure)
            assert one == repeat and (one.path, other.path) == (native_path, spaced_path)

    observations = tmp_path / "observability"
    with Observation(observations, {"run_id": "test", "session_id": "attempt-1"}).activate():
        asyncio.run(scenario())

    wire = [(box, json.loads(raw)) for box, raw in platform.requests]
    assert sorted((box, body) for box, body in wire if body["command"] == "pwd -P") == [
        ("box0", {"command": "pwd -P", "timeout": 2000}),
        ("box1", {"command": "pwd -P", "timeout": 2000}),
    ]
    explicit_payload = {"command": f"test -d {native_path}", "cwd": "/tmp", "timeout": 2000}
    assert ("box0", httpx.Request("POST", "http://unused", json=explicit_payload).content) in platform.requests
    assert (
        shlex.split(next(body["command"] for box, body in wire if box == "box1" and "cwd" in body))[2] == spaced_path
    )
    rows = [json.loads(line) for path in observations.glob("events.*.jsonl") for line in path.read_text().splitlines()]
    assert {
        row["data"]["sandbox_id"]: row["data"]["resolved"] for row in rows if row["event"] == "workspace_resolved"
    } == {"box0": native_path, "box1": spaced_path}
    assert platform.deleted == {"box0", "box1"}


@pytest.mark.parametrize(
    ("stdout", "return_code", "code"),
    [
        ("", 0, "NATIVE_CWD_INVALID"),
        ("home/user\n", 0, "NATIVE_CWD_INVALID"),
        ("/one\n/two\n", 0, "NATIVE_CWD_INVALID"),
        ("/home/\0user\n", 0, "NATIVE_CWD_INVALID"),
        ("/valid\n", 7, "NATIVE_CWD_FAILED"),
        (None, None, "COMMAND_UNKNOWN"),
    ],
)
def test_invalid_native_workspace_does_not_fall_back(tmp_path, stdout, return_code, code):
    platform = WorkspacePlatform(pwd_text=stdout, pwd_rc=return_code)

    async def scenario():
        async with runtime_for(tmp_path, platform) as runtime:
            handle = await runtime.acquire("solver", image="test")
            assert not isinstance(handle, Failure)
            result = await runtime.prepare(handle, workspace=None)
            assert isinstance(result, Failure) and result.code == code

    asyncio.run(scenario())
    assert [json.loads(raw)["command"] for _, raw in platform.requests] == ["pwd -P"]
    assert platform.deleted == {"box0"}


@pytest.mark.parametrize("workspace", ["/app", "/testbed"])
def test_missing_explicit_workspace_stays_a_trial_failure(tmp_path, workspace):
    data = named_task(shared=True)
    data["prepare"]["solver"]["workspace"] = workspace
    platform = WorkspacePlatform()
    result = asyncio.run(run_named_trial(tmp_path, data, platform))
    assert isinstance(result, Failure) and result.code == "WORKSPACE_MISSING"
    assert [json.loads(raw)["command"] for _, raw in platform.requests] == [f"test -d {workspace}"]
    assert platform.deleted == {"box0"}


def test_native_workspace_with_tool_user_is_rejected_before_any_command(tmp_path):
    platform = WorkspacePlatform(("/",))

    async def scenario():
        async with runtime_for(tmp_path, platform, tool_user="agent-tools") as runtime:
            handle = await runtime.acquire("solver", image="test")
            assert not isinstance(handle, Failure)
            result = await runtime.prepare(handle, workspace=None)
            assert isinstance(result, Failure) and result.code == "WORKSPACE_ACCESS_POLICY_REQUIRED"

    asyncio.run(scenario())
    assert platform.requests == []
    assert platform.deleted == {"box0"}


def test_gateway_reports_unsupported_native_workspace_without_an_exec(tmp_path):
    platform = WorkspacePlatform()
    key = tmp_path / "key"
    key.write_text("external-key")

    async def scenario():
        async with platform_server(platform) as endpoint:
            client = EnvGatewayClient(
                SandboxRuntimeConfig(
                    backend="env_gateway",
                    endpoint=endpoint,
                    project="test",
                    credential_file=str(key),
                    harness=HarnessSpec("mini_swe"),
                )
            )
            try:
                result = await client.native_cwd(ResourceHandle("solver", "known"), timeout=2)
                assert isinstance(result, Failure) and result.code == "NATIVE_CWD_UNSUPPORTED"
            finally:
                await client.aclose()

    asyncio.run(scenario())
    assert platform.calls == []


@pytest.mark.parametrize("use_workspace", [True, False])
def test_native_workspace_reaches_real_tools_and_verify_cwd(tmp_path, isolated_worker_python, use_workspace):
    native = tmp_path / "home" / "user "
    native.mkdir(parents=True)
    (native / "input.txt").write_text("1")
    platform = SandboxPlatform(tmp_path / "platform", native_cwd=native)
    key = tmp_path / "key"
    key.write_text("external-key")
    tools = iter(["cat input.txt > answer.txt", "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"])

    async def model(request):
        command = next(tools)
        return web.json_response(
            {
                "id": "model-response",
                "object": "chat.completion",
                "created": 0,
                "model": "test",
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": "working",
                            "tool_calls": [
                                {
                                    "id": "tool",
                                    "type": "function",
                                    "function": {"name": "bash", "arguments": json.dumps({"command": command})},
                                }
                            ],
                        },
                        "finish_reason": "tool_calls",
                    }
                ],
            }
        )

    async def finish(*_):
        assert (native / "answer.txt").read_text() == "1"

    def decode(evidence, _):
        assert evidence.return_code == 0
        return float(evidence.files["reward"])

    async def scenario():
        async with platform_server(platform) as endpoint, platform_server(model) as model_url:
            cfg = SandboxTrialConfig(
                runtime=SandboxRuntimeConfig(
                    endpoint=endpoint,
                    project="test",
                    credential_file=str(key),
                    harness=HarnessSpec(
                        "mini_swe",
                        python=isolated_worker_python,
                        options={"prompt_profile": "mini"},
                        env={"PYTHONPATH": str(Path(__file__).resolve().parents[2] / "plugins")},
                    ),
                    max_turns=5,
                ),
                decode_grade=decode,
            )
            expected = "$1" if use_workspace else "$3"
            grade = cmd(
                "bash",
                "-ec",
                f'test "$PWD" = "{expected}"; test "$DECLARED" = "$1"; cat "$1/answer.txt" > "$2/reward"',
                "_",
                WORKSPACE,
                RESULT_DIR,
                TASK_DIR,
                cwd=WORKSPACE if use_workspace else ".",
                env={"DECLARED": WORKSPACE},
            )
            task = TaskInput(
                ("test", "native-worker"),
                "Copy input.txt and submit.",
                {
                    "sandboxes": {"main": {"image": "test"}},
                    "prepare": {"main": {"workspace": None}},
                    "services": [],
                    "run_agent": {"sandbox": "main"},
                    "verify": {"sandbox": "main", "command": grade, "outputs": ["reward"]},
                    "grade_options": {},
                },
            )
            task = TaskInput.from_dict(json.loads(json.dumps(task.to_dict())))
            ctx = TrialContext(
                task,
                "native-sid",
                tmp_path / "attempt",
                Budgets(attempt=30, agent=20, request=10, verifier=5),
                ModelSettings(model_url, "native-sid", "test", {}, SequenceLimits(4096, 4096, 100)),
                SimpleNamespace(finish_agent_session=SimpleNamespace(remote=finish)),
            )
            result = await cfg.build(ctx).run()
            assert isinstance(result, TrialResult) and result.score == 1 and result.terminal == "Complete", result

    asyncio.run(scenario())
    assert platform.deleted
    assert (native / "answer.txt").read_text() == "1"
