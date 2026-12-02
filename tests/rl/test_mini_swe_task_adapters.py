"""Task profiles use native mini-swe factories without replacing its driver."""

import json

import pytest


pytest.importorskip("minisweagent")
from mini_agent.harnesses.mini_swe import run_mini_swe_driver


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
