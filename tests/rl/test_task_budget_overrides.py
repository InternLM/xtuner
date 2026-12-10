"""Sample-level Agent/verifier budgets widen the outer attempt and sandbox TTL."""

import pytest
from xtuner.v1.rl.agent_loop.trial_agent_loop.trial.base import Budgets, resolve_task_budgets


GLOBAL = Budgets(attempt=9000, agent=7200, verifier=1200, cleanup=120, create_rpc=20, request=900, sandbox_ttl=10800)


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


@pytest.mark.parametrize("value", [0, -1, float("inf"), float("nan"), True, "600", {"seconds": 600}])
def test_invalid_timeout_overrides_are_rejected(value):
    with pytest.raises(ValueError, match=r"timeout_sec must be a finite positive number"):
        resolve_task_budgets(GLOBAL, _data(agent=value))