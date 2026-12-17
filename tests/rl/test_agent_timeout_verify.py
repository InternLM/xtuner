"""超时补验的核心公开行为测试。"""

import asyncio
import json
from dataclasses import replace
from types import SimpleNamespace

import pytest
from aiohttp import web
from mini_agent import Failure, HarnessSpec, encode_worker_result
from named_sandbox_http_fixture import NamedSandboxPlatform
from test_sandbox_runtime_v3 import context, named_task, platform_server

from xtuner.v1.rl.agent_loop.trial_agent_loop.sandbox.types import SandboxRuntimeConfig
from xtuner.v1.rl.agent_loop.trial_agent_loop.trial.base import TaskInput, TrialResult
from xtuner.v1.rl.agent_loop.trial_agent_loop.trial.sandbox_trial import SandboxTrialConfig
from xtuner.v1.rl.rollout.request_gate import SettlementStatus


TIMEOUT = Failure("AGENT_TIMEOUT", "harness", "worker deadline")


class TimeoutPlatform(NamedSandboxPlatform):
    interrupted = False

    @property
    def graded(self):
        return any("grade-fixture" in cmd for _, cmd in self.commands.values())

    async def __call__(self, req):
        path = req.query.get("path", "")
        if req.path.endswith("/command") and req.method == "DELETE":
            self.interrupted = True
            return web.Response(status=204)
        if "/command/status/" in req.path and self.fault == "running":
            return web.json_response({"running": not self.interrupted, "exit_code": 137})
        if path.endswith("/result.json"):
            if self.fault == "no-result":
                return web.Response(status=404)
            if self.fault == "late":
                await asyncio.sleep(0.25)
            return web.Response(body=encode_worker_result(TIMEOUT))
        if path.endswith("/results/grade.json"):
            assert self.settled
            return web.json_response({"score": 0 if self.fault == "zero" else 1})
        return await super().__call__(req)


def run_trial(tmp_path, platform, *, shared=False, **options):
    async def finish(*_):
        if platform.fault == "unsettled":
            return SettlementStatus("pending_offload", "MODEL_UNSETTLED: request awaits offload")
        platform.settled = True
        return SettlementStatus("settled")

    def decode(evidence, _):
        assert set(platform.files) == platform.deleted
        if platform.fault == "VERIFIER_INCOMPLETE":
            return Failure("VERIFIER_INCOMPLETE", "decoder", "no score")
        return json.loads(evidence.files["grade.json"])["score"]

    async def scenario():
        task = TaskInput(("test", "timeout"), "solve", named_task(shared=shared))
        ctx = context(tmp_path, task, agent=0.15, request=0.5, verifier=0.15, cleanup=0.3)
        ctx = replace(ctx, rollout_ctl=SimpleNamespace(finish_agent_session=SimpleNamespace(remote=finish)))
        key = tmp_path / "key"
        key.write_text("external-key")
        async with platform_server(platform) as url:
            runtime = SandboxRuntimeConfig(
                endpoint=url,
                project="test",
                credential_file=str(key),
                command_mode="native",
                harness=HarnessSpec("mini_swe"),
                require_clean_exit=True,
            )
            return await SandboxTrialConfig(runtime=runtime, decode_grade=decode, **options).build(ctx).run()

    return asyncio.run(scenario())


def test_default_skips_verification(tmp_path):
    # 默认关闭补验，原始超时直接交回。
    platform = TimeoutPlatform()
    assert run_trial(tmp_path, platform) == TIMEOUT
    assert not platform.settled and not platform.graded


@pytest.mark.parametrize("shared,fault,score", [(True, "zero", 0), (False, "late", 1)])
def test_receipt_allows_verification(tmp_path, shared, fault, score):
    # 宽限内收到 worker 超时回执，允许同箱/分箱验分并保留真实分数（含 0 分）。
    platform = TimeoutPlatform(fault=fault)
    result = run_trial(tmp_path, platform, shared=shared, verify_on_agent_timeout=True)
    assert platform.graded and platform.settled
    assert result == TrialResult(score, "AgentTimeout", None)


@pytest.mark.parametrize(
    "fault,code,phase,graded",
    [
        ("running", "AGENT_TIMEOUT", "agent", False),
        ("no-result", "RESULT_MISSING", "worker", False),
        ("unsettled", "MODEL_UNSETTLED", "model/settle", False),
        ("VERIFIER_INCOMPLETE", "AGENT_TIMEOUT", "harness", True),
    ],
)
def test_barriers_and_unscored_fallback(tmp_path, fault, code, phase, graded):
    # 宿主超时、缺回执、未结算均不补验；业务无分回落原超时。
    platform = TimeoutPlatform(fault=fault)
    result = run_trial(tmp_path, platform, verify_on_agent_timeout=True)
    assert isinstance(result, Failure) and (result.code, result.phase) == (code, phase)
    assert platform.graded is graded
