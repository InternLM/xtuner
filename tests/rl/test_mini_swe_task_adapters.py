"""Task profiles use native mini-swe factories without replacing its driver."""

import json
from types import SimpleNamespace

import pytest


pytest.importorskip("minisweagent")
from mini_agent import AgentReport, Failure, decode_worker_result, encode_worker_result
from mini_agent.harnesses.mini_swe import HARNESS, run_mini_swe_driver
from minisweagent.exceptions import FormatError
from minisweagent.models.test_models import DeterministicModel


ANSWER = '{蓝色}\nsecond line: "$HOME" && `date`'
RAW_ANSWER = ANSWER + "<|user|>"
ILLEGAL_TOOL_CALLS = [{"id": "illegal", "type": "function", "function": {"name": "not_bash", "arguments": "{}"}}]


class PlainTextFinalModel(DeterministicModel):
    final_kwargs = None
    final_messages = None
    query_count = 0

    def query(self, messages, **kwargs):
        type(self).query_count += 1
        if kwargs.get("tool_choice") != "none":
            return super().query(messages, **kwargs)
        type(self).final_kwargs = kwargs
        type(self).final_messages = list(messages)
        self.current_index += 1
        output = self.config.outputs[self.current_index]
        response = {
            "choices": [
                {
                    "finish_reason": output.get("finish_reason", "stop"),
                    "message": {
                        "role": "assistant",
                        "content": output["content"],
                        "tool_calls": output.get("tool_calls"),
                    },
                }
            ]
        }
        raise FormatError({"role": "user", "content": "No tools", "extra": {"response": response, "cost": 0}})


def test_output_limit_roundtrips_without_promoting_format_failures(tmp_path):
    output = tmp_path / "mini_swe_output.json"
    ctx = SimpleNamespace(work_dir=tmp_path)
    output.write_text(json.dumps({"result": {"exit_status": "OutputLimit", "submission": None}}))
    outcome = HARNESS.interpret(None, ctx)
    assert not isinstance(outcome, Failure)
    report = AgentReport(outcome.terminal, outcome.submission, ["completed-request"])
    assert report.terminal == "OutputLimit"
    assert decode_worker_result(encode_worker_result(report)) == report

    output.write_text(json.dumps({"result": {"exit_status": "RepeatedFormatError"}}))
    assert HARNESS.interpret(None, ctx) == Failure("HARNESS_TERMINAL", "agent", "RepeatedFormatError")


@pytest.mark.parametrize("environment_class", [None, "mini_agent.harnesses.mini_swe_env.MiniSweEnvironment"])
def test_profile_selects_native_model_and_environment(tmp_path, environment_class):
    config = {
        "instruction": "Submit the result",
        "tool_user": None,
        "tool_env": {"TASK_MARKER": "kept"},
        "agent": {"system_template": "Task", "instance_template": "{{task}}", "step_limit": 2},
        "model": {
            "model_name": "test",
            "model_class": "deterministic",
            "outputs": [
                {
                    "role": "assistant",
                    "content": "done",
                    "extra": {
                        "cost": 0,
                        "actions": [
                            {"command": 'test "$TASK_MARKER" = kept && echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT'}
                        ],
                    },
                }
            ],
        },
        "environment": {"cwd": str(tmp_path)},
    }
    if environment_class is not None:
        config["environment"]["environment_class"] = environment_class
    path, output = tmp_path / "config.json", tmp_path / "result.json"
    path.write_text(json.dumps(config))
    run_mini_swe_driver(path, output)
    assert json.loads(output.read_text())["result"]["exit_status"] == "Submitted"


def test_profile_rejects_environment_without_tool_constraints(tmp_path):
    config = {
        "instruction": "No tool execution",
        "tool_user": None,
        "tool_env": {},
        "agent": {"system_template": "Task", "instance_template": "{{task}}", "step_limit": 1},
        "model": {
            "model_name": "test",
            "model_class": "deterministic",
            "outputs": [{"role": "assistant", "content": "done", "extra": {"cost": 0, "actions": []}}],
        },
        "environment": {"environment_class": "local", "cwd": str(tmp_path)},
    }
    path, output = tmp_path / "config.json", tmp_path / "result.json"
    path.write_text(json.dumps(config))

    with pytest.raises(ValueError, match="must subclass MiniSweEnvironment"):
        run_mini_swe_driver(path, output)
    assert not output.exists()


@pytest.mark.parametrize(
    "final_output,expected_status",
    [
        ({"content": RAW_ANSWER}, "Submitted"),
        ({"content": RAW_ANSWER, "finish_reason": "length"}, "LimitsExceeded"),
        ({"content": ""}, "LimitsExceeded"),
        ({"content": "<|user|>"}, "LimitsExceeded"),
        ({"content": RAW_ANSWER, "tool_calls": ILLEGAL_TOOL_CALLS}, "LimitsExceeded"),
    ],
)
def test_profile_reserves_last_turn_for_final_answer(tmp_path, monkeypatch, final_output, expected_status):
    PlainTextFinalModel.query_count = 0
    PlainTextFinalModel.final_kwargs = None
    PlainTextFinalModel.final_messages = None
    monkeypatch.setattr("minisweagent.models.get_model_class", lambda *args: PlainTextFinalModel)
    config = {
        "instruction": "Submit the result",
        "tool_user": None,
        "tool_env": {},
        "agent": {
            "system_template": "Task",
            "instance_template": "{{task}}",
            "step_limit": 2,
            "finalize_on_limit": True,
            "final_answer_strip_suffix": "<|user|>",
            "final_answer_instruction": "Return only the final answer without tools.",
        },
        "model": {
            "model_name": "test",
            "model_class": "deterministic",
            "outputs": [
                {
                    "role": "assistant",
                    "content": "inspect",
                    "extra": {"cost": 0, "actions": [{"command": "printf inspected > progress.txt"}]},
                },
                {"role": "assistant", "extra": {"cost": 0, "actions": []}, **final_output},
            ],
        },
        "environment": {"cwd": str(tmp_path)},
    }
    path, output = tmp_path / "config.json", tmp_path / "result.json"
    path.write_text(json.dumps(config))

    run_mini_swe_driver(path, output)

    payload = json.loads(output.read_text())
    assert (tmp_path / "progress.txt").read_text() == "inspected"
    assert payload["result"]["exit_status"] == expected_status
    assert PlainTextFinalModel.query_count == 2
    if expected_status == "LimitsExceeded":
        assert not (tmp_path / "answer.txt").exists()
        return
    assert (tmp_path / "answer.txt").read_text() == ANSWER
    assert payload["messages"][-2]["content"] == RAW_ANSWER
    assert PlainTextFinalModel.final_kwargs == {"tool_choice": "none"}
    assert PlainTextFinalModel.final_messages[-1]["content"] == "Return only the final answer without tools."


def test_profile_without_finalization_keeps_native_limit(tmp_path):
    config = {
        "instruction": "Submit the result",
        "tool_user": None,
        "tool_env": {},
        "agent": {"system_template": "Task", "instance_template": "{{task}}", "step_limit": 1},
        "model": {
            "model_name": "test",
            "model_class": "deterministic",
            "outputs": [
                {
                    "role": "assistant",
                    "content": "inspect",
                    "extra": {"cost": 0, "actions": [{"command": "printf inspected"}]},
                }
            ],
        },
        "environment": {"cwd": str(tmp_path)},
    }
    path, output = tmp_path / "config.json", tmp_path / "result.json"
    path.write_text(json.dumps(config))

    run_mini_swe_driver(path, output)

    assert json.loads(output.read_text())["result"]["exit_status"] == "LimitsExceeded"
    assert not (tmp_path / "answer.txt").exists()


def test_final_answer_write_failure_does_not_submit(tmp_path):
    (tmp_path / "answer.txt").mkdir()
    config = {
        "instruction": "Submit the result",
        "tool_user": None,
        "tool_env": {},
        "agent": {
            "system_template": "Task",
            "instance_template": "{{task}}",
            "step_limit": 1,
            "finalize_on_limit": True,
        },
        "model": {
            "model_name": "test",
            "model_class": "deterministic",
            "outputs": [{"role": "assistant", "content": "{42}", "extra": {"cost": 0, "actions": []}}],
        },
        "environment": {"cwd": str(tmp_path)},
    }
    path, output = tmp_path / "config.json", tmp_path / "result.json"
    path.write_text(json.dumps(config))

    with pytest.raises(RuntimeError, match="Failed to write final answer"):
        run_mini_swe_driver(path, output)

    assert json.loads(output.read_text())["result"]["exit_status"] != "Submitted"
    assert (tmp_path / "answer.txt").is_dir()


@pytest.mark.parametrize(
    "command,agent_overrides,expected_status",
    [
        ("printf inspected", {"cost_limit": 1}, "LimitsExceeded"),
        ("sleep 1.1", {"wall_time_limit_seconds": 1}, "TimeExceeded"),
    ],
)
def test_finalization_does_not_request_after_budget_exhausted(
    tmp_path, monkeypatch, command, agent_overrides, expected_status
):
    PlainTextFinalModel.query_count = 0
    PlainTextFinalModel.final_kwargs = None
    PlainTextFinalModel.final_messages = None
    monkeypatch.setattr("minisweagent.models.get_model_class", lambda *args: PlainTextFinalModel)
    agent = {
        "system_template": "Task",
        "instance_template": "{{task}}",
        "step_limit": 2,
        "finalize_on_limit": True,
        **agent_overrides,
    }
    config = {
        "instruction": "Submit the result",
        "tool_user": None,
        "tool_env": {},
        "agent": agent,
        "model": {
            "model_name": "test",
            "model_class": "deterministic",
            "outputs": [
                {
                    "role": "assistant",
                    "content": "inspect",
                    "extra": {"cost": 1, "actions": [{"command": command}]},
                }
            ],
        },
        "environment": {"cwd": str(tmp_path)},
    }
    path, output = tmp_path / "config.json", tmp_path / "result.json"
    path.write_text(json.dumps(config))

    run_mini_swe_driver(path, output)

    assert json.loads(output.read_text())["result"]["exit_status"] == expected_status
    assert PlainTextFinalModel.query_count == 1
    assert PlainTextFinalModel.final_kwargs is None
    assert not (tmp_path / "answer.txt").exists()
