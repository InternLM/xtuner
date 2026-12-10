"""Sample-level Agent/verifier budgets widen the outer attempt and sandbox TTL."""

import pytest
from pydantic import TypeAdapter, ValidationError

from xtuner.v1.rl.agent_loop.trial_agent_loop.sandbox.types import SampleTimeout
from xtuner.v1.rl.agent_loop.trial_agent_loop.trial.base import Budgets, resolve_task_budgets


GLOBAL = Budgets(attempt=9000, agent=7200, verifier=1200, cleanup=120, create_rpc=20, request=900, sandbox_ttl=10800)
PAUSE_SAFE = Budgets(
    attempt=18000, agent=15000, verifier=7200, cleanup=180, create_rpc=20, request=900, sandbox_ttl=21600
)


def _data(*, agent=None, verify=None):
    data = {"run_agent": {"sandbox": "main"}, "verify": {"sandbox": "main", "outputs": []}}
    if agent is not None:
        data["run_agent"]["timeout_sec"] = agent
    if verify is not None:
        data["verify"]["timeout_sec"] = verify
    return data


def test_missing_overrides_keep_the_global_budgets_unchanged():
    assert resolve_task_budgets(GLOBAL, _data()) is GLOBAL


def test_long_sample_budgets_apply_and_widen_attempt_and_ttl():
    resolved = resolve_task_budgets(GLOBAL, _data(agent=10800, verify=3600))
    assert (resolved.agent, resolved.verifier) == (10800, 3600)
    assert resolved.attempt == 10800 + 3600 + GLOBAL.cleanup + GLOBAL.request
    assert resolved.sandbox_ttl == resolved.attempt + GLOBAL.cleanup + GLOBAL.create_rpc
    assert resolved.sandbox_ttl > GLOBAL.sandbox_ttl


def test_single_stage_override_keeps_the_other_stage_global():
    resolved = resolve_task_budgets(GLOBAL, _data(verify=3600))
    assert resolved.agent == GLOBAL.agent and resolved.verifier == 3600
    assert resolved.attempt == GLOBAL.agent + 3600 + GLOBAL.cleanup + GLOBAL.request


def test_sample_agent_timeout_never_shrinks_the_pause_floor_but_verifier_tightens_exactly():
    # run_agent.timeout_sec describes pure execution time; Budgets.agent also covers cross-weight-update
    # pauses, so a short per-task declaration must not lower it.
    resolved = resolve_task_budgets(PAUSE_SAFE, _data(agent=600, verify=900))
    assert (resolved.agent, resolved.verifier) == (PAUSE_SAFE.agent, 900)
    assert resolved.attempt == PAUSE_SAFE.attempt
    assert resolved.sandbox_ttl == PAUSE_SAFE.sandbox_ttl


@pytest.mark.parametrize("value", [0, -1, float("inf"), float("nan"), True, "600", {"seconds": 600}])
def test_invalid_timeout_overrides_are_rejected(value):
    with pytest.raises(ValueError, match=r"timeout_sec must be a finite positive number"):
        resolve_task_budgets(GLOBAL, _data(agent=value))


@pytest.mark.parametrize("stage", ["run_agent", "verify"])
def test_non_object_stage_sections_are_rejected(stage):
    data = _data()
    data[stage] = ["600"]
    with pytest.raises(ValueError, match=rf"task {stage} stage must be a JSON object"):
        resolve_task_budgets(GLOBAL, data)


def test_sample_timeout_accepts_only_strict_finite_positive_numbers():
    adapter = TypeAdapter(SampleTimeout)
    assert adapter.validate_python(600) == 600
    assert adapter.validate_python(600.5) == 600.5
    for value in [True, "600", float("nan"), float("inf"), 0, -1]:
        with pytest.raises(ValidationError):
            adapter.validate_python(value)
