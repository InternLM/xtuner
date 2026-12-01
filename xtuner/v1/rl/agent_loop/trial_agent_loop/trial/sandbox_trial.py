"""A linear sandbox Trial: services, workspace, Agent, then private grading."""

from __future__ import annotations

from typing import Generic, cast

import mini_agent as ma
from mini_agent import Failure

from xtuner.v1.rl.agent_loop.trial_agent_loop.sandbox.runtime import SandboxRuntime
from xtuner.v1.rl.agent_loop.trial_agent_loop.sandbox.types import (
    DefaultMainInput,
    DefaultTaskData,
    DefaultVerifierInput,
    GradeDecoder,
    OptsT,
    SandboxConfig,
)
from xtuner.v1.rl.agent_loop.trial_agent_loop.trial.base import (
    ResourceSpec,
    SerializedResourceSpec,
    TaskInput,
    Trial,
    TrialConfig,
    TrialContext,
    TrialResult,
)
from xtuner.v1.rl.observability import observe_phase
from xtuner.v1.rl.observability.sandbox_http import observe_sandbox_http


class SandboxTrialConfig(TrialConfig, Generic[OptsT]):
    """通用沙箱执行器配置（留在 xtuner）；mini_crg 中常规任务只需继承并预置 decode_grade 与 default_resources。"""

    sandbox: SandboxConfig
    harness: ma.HarnessSpec
    decode_grade: GradeDecoder[OptsT] | None = None  # 走默认 run_task 时必填；子类覆写 run_task 时可省略
    max_turns: int | None = 300
    tool_user: str | None = None  # None=免降权直接运行（默认）；安全任务可显式设为 "agent-tools"
    tool_env: dict[str, str] | None = None
    # Capture in the image before any SDK/control variables are injected.
    tool_env_command: tuple[str, ...] = ("env", "-0")
    fail_fast_on_worker_crash: bool = False  # 默认 False：单样本 Worker 崩溃转 Failure，不炸停整场多机训练

    def build(self, ctx: TrialContext) -> SandboxTrial[OptsT]:
        return SandboxTrial(self, ctx)


class SandboxTrial(Trial, Generic[OptsT]):
    """通用内置沙箱执行器：run 管生命周期壳子，run_task 实现默认线性流程（复杂任务在子类覆写 run_task）。"""

    cfg: SandboxTrialConfig[OptsT]

    def __init__(self, cfg: SandboxTrialConfig[OptsT], ctx: TrialContext) -> None:
        super().__init__(cfg, ctx)
        if type(self).run_task is SandboxTrial.run_task and cfg.decode_grade is None:
            raise ValueError("Default SandboxTrial.run_task requires decode_grade")
        self._decode_grade: GradeDecoder[OptsT] | None = cfg.decode_grade
        if cfg.tool_env is not None:
            self.tool_env: dict[str, str] = dict(cfg.tool_env)
        elif cfg.tool_user is not None:
            self.tool_env = {
                "PATH": "/usr/local/bin:/usr/bin:/bin",
                "HOME": f"/home/{cfg.tool_user}",
                "LANG": "C.UTF-8",
            }
        else:
            self.tool_env = {}

    @observe_phase("trial/run", failure=Failure)
    @observe_sandbox_http
    async def run(self) -> TrialResult | Failure:
        ctx = self.ctx
        attempt_resources: ResourceSpec = self.cfg.resolve_task_resources(ctx.task.resources)
        async with SandboxRuntime(
            ctx=ctx,
            sandbox_cfg=self.cfg.sandbox,
            default_resources=attempt_resources,
            harness=self.cfg.harness,
            max_turns=self.cfg.max_turns,
            tool_user=self.cfg.tool_user,
            tool_env=self.tool_env,
            tool_env_command=self.cfg.tool_env_command,
            fail_fast_on_worker_crash=self.cfg.fail_fast_on_worker_crash,
        ) as sandbox_runtime:
            return await self.run_task(ctx.task, sandbox_runtime)

    async def run_task(self, task: TaskInput, sandbox_runtime: SandboxRuntime) -> TrialResult | Failure:
        """覆盖 90% 常规任务的标准顺序：可选服务 -> 主工作区准备 -> Agent 求解 -> 验证判分。"""
        if self._decode_grade is None:
            raise ValueError("Default SandboxTrial.run_task requires decode_grade")
        data: DefaultTaskData[OptsT] = cast(DefaultTaskData[OptsT], task.data)
        services: dict[str, str] = {}
        for svc in data["services"]:
            raw_svc_res: SerializedResourceSpec | None = svc.get("resources")
            svc_res: ResourceSpec | None = None if raw_svc_res is None else ResourceSpec(**raw_svc_res)
            res = await sandbox_runtime.acquire(
                svc["name"], image=svc["image"], ports=(svc["port"],), resources=svc_res
            )
            if isinstance(res, Failure):
                return res
            ready_url = await sandbox_runtime.start_service(
                res,
                command=svc["command"],
                port=svc["port"],
                ready=svc["ready"],
                services=services,
            )
            if isinstance(ready_url, Failure):
                return ready_url
            services[svc["name"]] = ready_url

        main_spec: DefaultMainInput = data["main"]
        raw_main_res: SerializedResourceSpec | None = main_spec.get("resources")
        main_res_spec: ResourceSpec | None = None if raw_main_res is None else ResourceSpec(**raw_main_res)
        main_res = await sandbox_runtime.acquire("main", image=main_spec["image"], resources=main_res_spec)
        if isinstance(main_res, Failure):
            return main_res
        ws = await sandbox_runtime.prepare(
            main_res,
            workspace=main_spec["workspace"],
            public_bundle=main_spec["public_bundle"],
            setup=main_spec["setup"],
            services=services,
        )
        if isinstance(ws, Failure):
            return ws

        agent = await sandbox_runtime.run_agent(ws, task.instruction)
        if isinstance(agent, Failure):
            return agent

        # run_agent 成功返回意味着工具已停、模型已结算，此时才安全上传并运行私有验证器。
        ver_spec: DefaultVerifierInput = data["verifier"]
        evidence = await sandbox_runtime.verify(
            main_res,
            command=ver_spec["command"],
            outputs=ver_spec["outputs"],
            workspace=ws.path,
            services=services,
        )
        if isinstance(evidence, Failure):
            return evidence

        score: float | Failure = self._decode_grade(evidence, data["grade_options"])
        if isinstance(score, Failure):
            return score
        return TrialResult(
            score=score, terminal=agent.report.terminal, observed_request_ids=agent.report.observed_request_ids
        )
