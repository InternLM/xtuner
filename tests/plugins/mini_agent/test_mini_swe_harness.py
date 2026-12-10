"""Exercise the built-in mini-swe Harness through the real worker CLI."""

import asyncio
import json
import os
from dataclasses import asdict
from pathlib import Path

import pytest
from aiohttp import web
from mini_agent import (
    AgentReport,
    Failure,
    HarnessLimits,
    HarnessSpec,
    ModelSettings,
    SequenceLimits,
    WorkerRequest,
    decode_worker_result,
)
from mini_agent.harness_api import HarnessContext, ProcessOutput
from mini_agent.harnesses.mini_swe import MiniSweHarness
from test_bridge import model_server


def _completion(
    turn: int,
    *,
    command: str | None,
    finish_reason: str = "tool_calls",
    total_tokens: int = 20,
) -> dict:
    tool_calls = (
        []
        if command is None
        else [
            {
                "id": f"call-{turn}",
                "type": "function",
                "function": {"name": "bash", "arguments": json.dumps({"command": command})},
            }
        ]
    )
    return {
        "id": f"turn-{turn}",
        "object": "chat.completion",
        "created": 0,
        "model": "test",
        "usage": {"prompt_tokens": total_tokens - 10, "completion_tokens": 10, "total_tokens": total_tokens},
        "choices": [
            {
                "index": 0,
                "finish_reason": finish_reason,
                "message": {"role": "assistant", "content": "working", "tool_calls": tool_calls},
            }
        ],
    }


def _request(
    *,
    url: str,
    workspace: Path,
    context: int = 131072,
    max_output: int = 128,
    max_turns: int = 8,
    options: dict | None = None,
):
    return WorkerRequest(
        str(workspace),
        "Fix the reported bug.",
        HarnessSpec("mini_swe", options={"prompt_profile": "swebench"} if options is None else options),
        ModelSettings(
            url + "/v1",
            "attempt-swebench",
            "test",
            {"temperature": 1.0},
            SequenceLimits(context, context, max_output),
        ),
        HarnessLimits(60, 5, command_seconds=10, max_turns=max_turns),
        tool_env={**os.environ, "PAGER": "cat"},
    )


async def _run_worker(tmp_path: Path, request: WorkerRequest, isolated_worker_python: str) -> AgentReport:
    request_file, result_file = tmp_path / "request.json", tmp_path / "result.json"
    request_file.write_text(json.dumps(asdict(request)))
    process = await asyncio.create_subprocess_exec(
        isolated_worker_python,
        "-I",
        "-m",
        "mini_agent.worker",
        "--request",
        str(request_file),
        "--result",
        str(result_file),
        "--fatal",
        str(tmp_path / "fatal.txt"),
        env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    stdout, stderr = await asyncio.wait_for(process.communicate(), timeout=60)
    assert process.returncode == 0, (stdout.decode(), stderr.decode())
    report = decode_worker_result(result_file.read_bytes())
    assert isinstance(report, AgentReport), report
    assert not (tmp_path / "fatal.txt").exists()
    return report


def test_swebench_profile_echoes_raw_multiline_observations(tmp_path, isolated_worker_python):
    calls = []

    async def model(req):
        body = await req.json()
        calls.append(body)
        command = "echo 'a \"quoted\" value'" if len(calls) == 1 else "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"
        return web.json_response(_completion(len(calls), command=command))

    async def scenario():
        async with model_server(model) as url:
            report = await _run_worker(tmp_path, _request(url=url, workspace=tmp_path), isolated_worker_python)
        assert report.terminal == "Complete"
        assert len(calls) == 2
        system, user = calls[0]["messages"]
        assert system["role"] == "system" and "computer shell" in system["content"]
        assert "<pr_description>" in user["content"] and "DO NOT MODIFY: Tests, configuration files" in user["content"]
        assert "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT" in user["content"]
        # 模型中立的 tool-call 说明：不允许出现 Qwen 专用的 XML 工具标签。
        assert "<function=bash" not in user["content"] and "<function=bash" not in system["content"]
        observation = calls[1]["messages"][-1]
        assert observation["role"] == "tool"
        # XML 原样回显：不经过 tojson 转义。
        assert "<returncode>0</returncode>" in observation["content"]
        assert '<output>\na "quoted" value\n</output>' in observation["content"]

    asyncio.run(scenario())


@pytest.mark.parametrize("size,elided", [(20000, 10000), (1500000, 1490000)])
def test_swebench_profile_bounds_long_observations_with_true_output_chars(
    tmp_path, isolated_worker_python, size, elided
):
    calls = []

    async def model(req):
        body = await req.json()
        calls.append(body)
        if len(calls) == 1:
            command = f"python -c \"import sys; sys.stdout.write('a' * {size})\""
        else:
            command = "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"
        return web.json_response(_completion(len(calls), command=command))

    async def scenario():
        async with model_server(model) as url:
            report = await _run_worker(tmp_path, _request(url=url, workspace=tmp_path), isolated_worker_python)
        assert report.terminal == "Complete"
        observation = calls[1]["messages"][-1]["content"]
        assert "<warning>" in observation and "<output_head>" in observation and "<output_tail>" in observation
        assert "<elided_chars>\n" + str(elided) + " characters elided\n</elided_chars>" in observation
        # _capture 截断后只把 head/tail 交给模型；output_chars 保留真实总长度。
        assert len(observation) < 20000

    asyncio.run(scenario())


def test_full_context_length_response_reports_context_limit(tmp_path, isolated_worker_python):
    calls = []

    async def model(req):
        calls.append(await req.json())
        # 正常回复撞到输出上限且总 token 已经占满上下文：这一轮之后不可能再发请求。
        return web.json_response(_completion(1, command=None, finish_reason="length", total_tokens=131072))

    async def scenario():
        async with model_server(model) as url:
            report = await _run_worker(tmp_path, _request(url=url, workspace=tmp_path), isolated_worker_python)
        assert report.terminal == "ContextLimit"
        assert report.submission == ""
        assert report.observed_request_ids == ["turn-1"]
        assert len(calls) == 1

    asyncio.run(scenario())


def test_single_turn_length_below_context_stays_a_format_error(tmp_path, isolated_worker_python):
    calls = []

    async def model(req):
        body = await req.json()
        calls.append(body)
        if len(calls) == 1:
            return web.json_response(_completion(1, command=None, finish_reason="length", total_tokens=100))
        return web.json_response(_completion(len(calls), command="echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"))

    async def scenario():
        async with model_server(model) as url:
            report = await _run_worker(tmp_path, _request(url=url, workspace=tmp_path), isolated_worker_python)
        assert report.terminal == "Complete"
        assert len(calls) == 2
        # 单轮撞 max_tokens 只提醒模型简短重试，不提前判为 ContextLimit。
        feedback = calls[1]["messages"][-1]
        assert feedback["role"] == "user" and "output token limit" in feedback["content"]

    asyncio.run(scenario())


def test_step_limit_reports_max_turns(tmp_path, isolated_worker_python):
    calls = []

    async def model(req):
        calls.append(await req.json())
        return web.json_response(_completion(len(calls), command="true"))

    async def scenario():
        async with model_server(model) as url:
            report = await _run_worker(
                tmp_path, _request(url=url, workspace=tmp_path, max_turns=1), isolated_worker_python
            )
        assert report.terminal == "MaxTurns"
        assert len(calls) == 1

    asyncio.run(scenario())


def test_bridge_context_rejection_maps_to_context_limit(tmp_path, isolated_worker_python):
    calls = []

    async def model(req):
        calls.append(await req.json())
        if len(calls) == 1:
            return web.json_response(_completion(1, command="true"))
        # 与 SessionBridge 超长拒绝的形状一致：400 + context_length_exceeded。
        return web.json_response(
            {
                "error": {
                    "message": "context length exceeded",
                    "type": "invalid_request_error",
                    "code": "context_length_exceeded",
                }
            },
            status=400,
        )

    async def scenario():
        async with model_server(model) as url:
            report = await _run_worker(tmp_path, _request(url=url, workspace=tmp_path), isolated_worker_python)
        assert report.terminal == "ContextLimit"
        # Harness 自己以 LimitsExceeded 正常收尾（而不是靠 Bridge 覆盖崩溃退出）。
        assert report.submission == ""
        assert report.observed_request_ids == ["turn-1"]
        assert len(calls) == 2

    asyncio.run(scenario())


def test_missing_prompt_profile_loads_the_mini_profile(tmp_path, isolated_worker_python):
    calls = []

    async def model(req):
        body = await req.json()
        calls.append(body)
        command = "true" if len(calls) == 1 else "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"
        return web.json_response(_completion(len(calls), command=command))

    async def scenario():
        async with model_server(model) as url:
            report = await _run_worker(
                tmp_path, _request(url=url, workspace=tmp_path, options={}), isolated_worker_python
            )
        assert report.terminal == "Complete"
        system, user = calls[0]["messages"]
        # 缺省加载 plugins/mini_agent/prompts/mini.yaml，而不是 swebench 的 shell 模板。
        assert system["content"].strip() == "You are a helpful assistant that can interact with a computer."
        assert user["content"].startswith("Please solve this issue:")
        assert "<pr_description>" not in user["content"]

    asyncio.run(scenario())


def test_empty_prompt_profile_is_rejected():
    from typing import cast

    from mini_agent.harness_api import HarnessContext
    from mini_agent.harnesses.mini_swe import MiniSweHarness

    with pytest.raises(ValueError, match="prompt_profile"):
        MiniSweHarness().prepare({"prompt_profile": ""}, cast(HarnessContext, None))


def _harness_context(tmp_path):
    return HarnessContext(
        workspace=str(tmp_path / "workspace"),
        instruction="Fix the reported bug.",
        bridge_url="http://127.0.0.1:41235",
        bridge_token="bridge-token",
        work_dir=tmp_path / "work",
        model=ModelSettings(
            "http://127.0.0.1:41235/v1", "attempt", "test-model", {"max_tokens": 128}, SequenceLimits(4096, 4096, 256)
        ),
        limits=HarnessLimits(60, 10, command_seconds=30, max_turns=7),
        tool_user=None,
        tool_env={"PAGER": "cat"},
        env={"LANG": "C.UTF-8"},
    )


def test_prepare_disables_wall_clock_and_sets_format_error_limit(tmp_path):
    ctx = _harness_context(tmp_path)
    ctx.work_dir.mkdir(parents=True)
    MiniSweHarness().prepare({}, ctx)
    driver = json.loads((ctx.work_dir / "mini_swe_config.json").read_text())
    assert driver["agent"]["wall_time_limit_seconds"] == 0
    assert driver["agent"]["max_consecutive_format_errors"] == 5
    assert driver["agent"]["step_limit"] == 7

    MiniSweHarness().prepare({"prompt_profile": "swebench", "max_consecutive_format_errors": 0}, ctx)
    driver = json.loads((ctx.work_dir / "mini_swe_config.json").read_text())
    assert driver["agent"]["max_consecutive_format_errors"] == 0

    for bad in (-1, True, "5"):
        with pytest.raises(ValueError, match="max_consecutive_format_errors"):
            MiniSweHarness().prepare({"max_consecutive_format_errors": bad}, ctx)


def test_time_exceeded_maps_to_agent_timeout(tmp_path):
    ctx = _harness_context(tmp_path)
    ctx.work_dir.mkdir(parents=True)
    (ctx.work_dir / "mini_swe_output.json").write_text(
        json.dumps({"result": {"exit_status": "TimeExceeded", "submission": ""}, "messages": []})
    )
    assert MiniSweHarness().interpret(ProcessOutput(0, b"", b""), ctx) == Failure(
        "AGENT_TIMEOUT", "agent", "mini_swe wall time exceeded"
    )


def test_repeated_format_errors_report_format_error(tmp_path, isolated_worker_python):
    calls = []

    async def model(req):
        calls.append(await req.json())
        return web.json_response(_completion(len(calls), command=None, finish_reason="stop"))

    async def scenario():
        async with model_server(model) as url:
            report = await _run_worker(
                tmp_path, _request(url=url, workspace=tmp_path, max_turns=10), isolated_worker_python
            )
        assert report.terminal == "FormatError"
        assert report.submission == ""
        assert len(calls) == 5

    asyncio.run(scenario())


def test_zero_format_error_limit_disables_early_exit(tmp_path, isolated_worker_python):
    calls = []

    async def model(req):
        calls.append(await req.json())
        if len(calls) <= 6:
            return web.json_response(_completion(len(calls), command=None, finish_reason="stop"))
        return web.json_response(_completion(len(calls), command="echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"))

    async def scenario():
        async with model_server(model) as url:
            report = await _run_worker(
                tmp_path,
                _request(
                    url=url,
                    workspace=tmp_path,
                    max_turns=10,
                    options={"prompt_profile": "swebench", "max_consecutive_format_errors": 0},
                ),
                isolated_worker_python,
            )
        assert report.terminal == "Complete"
        assert len(calls) == 7

    asyncio.run(scenario())
