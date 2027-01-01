"""One process owns one Harness, its bridge and all tool descendants."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import traceback
from builtins import BaseExceptionGroup
from importlib import import_module
from pathlib import Path
from typing import TYPE_CHECKING, Mapping

from .async_utils import run_with_signals
from .harness_api import HarnessAdapter, HarnessContext, Invocation, ProcessOutput, restricted_argv
from .observability import observe_worker, phase, worker_metrics
from .protocol import AgentReport, Failure, JsonScalar, WorkerRequest, encode_worker_result


if TYPE_CHECKING:
    from .bridge import SessionBridge


def load_harness(module_or_name: str, options: Mapping[str, JsonScalar] | None = None) -> HarnessAdapter:
    """Resolve a built-in alias or build an installed external Harness
    config."""
    from .harnesses.registry import HARNESSES

    if module_or_name in HARNESSES:
        return HARNESSES[module_or_name]
    # The runtime owns installed code. Import/config errors remain visible;
    # they never fall back to another Harness or replay an Agent request.
    module_name, _, config_name = module_or_name.partition(":")
    config_type = getattr(import_module(module_name), config_name or "HarnessConfig")
    adapter = config_type(**dict(options or {})).build()
    if not isinstance(adapter, HarnessAdapter):
        raise TypeError(f"{module_or_name}.build() must return a HarnessAdapter")
    return adapter


async def check_tool_environment(
    req: WorkerRequest,
    ctx: HarnessContext,
    bridge: SessionBridge,
    work_dir: Path,
) -> Failure | None:
    """Reject invalid tool identity/workspace before generating any on-policy
    text."""
    from .process_tree import run_process_tree

    if req.tool_user is not None:
        # Infrastructure must work before the first generation. Otherwise a
        # missing identity/launcher would look like repeated on-policy tool errors.
        check = Invocation(
            restricted_argv(req.tool_user, req.tool_env, ("/bin/sh", "-c", "test -w .")),
            ctx.workspace,
            {**os.environ, **ctx.env},
        )
        checked = await run_process_tree(check, bridge.crash_signal, stderr_log=work_dir / "tool-user.stderr")
        if isinstance(checked, Failure):
            return checked
        if checked.exit_code != 0:
            return Failure("TOOL_USER_INVALID", "prepare", checked.stderr.decode(errors="replace")[-2000:])
    return None


def diagnose_harness_outcome(report: AgentReport | Failure, proc_out: ProcessOutput) -> AgentReport | Failure:
    """Keep the real child exit/stderr even when no complete report was
    written."""
    if isinstance(report, Failure):
        detail = (
            f"{report.detail}; harness_exit={proc_out.exit_code}\n"
            f"stderr_tail:\n{proc_out.stderr.decode(errors='replace')[-2000:]}\n"
            f"stdout_tail:\n{proc_out.stdout.decode(errors='replace')[-2000:]}"
        )
        return Failure(report.code, report.phase, detail)
    return report


def _idle_timeout_failure(idle_seconds: float | None) -> Failure:
    assert idle_seconds is not None
    return Failure(
        "AGENT_IDLE_TIMEOUT", "harness", f"agent idle for {idle_seconds:g}s with no in-flight model request"
    )


async def _run_harness_in_bridge(
    adapter: HarnessAdapter, req: WorkerRequest, ctx: HarnessContext, bridge: SessionBridge, work_dir: Path
) -> AgentReport | Failure:
    from .process_tree import AgentStopUnconfirmed, run_process_tree

    environment_error = await check_tool_environment(req, ctx, bridge, work_dir)
    if environment_error is not None:
        return environment_error

    with phase("worker/harness/prepare"):
        invocation: Invocation | Failure = adapter.prepare(req.harness.options, ctx)
    if isinstance(invocation, Failure):
        return invocation
    idle_seconds = req.limits.idle_seconds
    owner = asyncio.current_task()
    assert owner is not None
    # 记录看门狗发出取消前的计数；收尾期间到达的外部取消必须继续传播。
    base_cancels = owner.cancelling()
    idle_fired = False
    watcher: asyncio.Task[None] | None = None
    if idle_seconds is not None and idle_seconds > 0:

        async def watch_idle() -> None:
            nonlocal idle_fired
            await bridge.wait_idle_timeout(idle_seconds)
            idle_fired = True
            # 取消执行它的 worker task：走与 agent 预算超时相同的 run_process_tree 取消收割路径。
            owner.cancel()

        watcher = asyncio.create_task(watch_idle())
    try:
        try:
            proc_out = await run_process_tree(
                invocation,
                bridge.crash_signal,
                stderr_log=work_dir / "harness.stderr",
                reap_descendants=req.reap_descendants,
            )
        finally:
            if watcher is not None:
                watcher.cancel()
                await asyncio.gather(watcher, return_exceptions=True)
    except AgentStopUnconfirmed as exc:
        # 只拿到停止未确认这一份错误，可以交回对应失败码；混有取消的异常组继续上抛。
        return Failure("AGENT_STOP_UNCONFIRMED", "stop", str(exc))
    except (asyncio.CancelledError, BaseExceptionGroup) as exc:
        if not idle_fired:
            raise
        # 先抵消本次 watch_idle 发出的那一次取消；仍有剩余计数说明另有外部 SIGTERM/外层超时，必须继续传播。
        if owner.uncancel() > base_cancels:
            raise
        if isinstance(exc, asyncio.CancelledError):
            return _idle_timeout_failure(idle_seconds)
        # 异常组仅在全成员属于取消/停止未确认时才转换；混有独立异常原样上抛。
        handled, other = exc.split((asyncio.CancelledError, AgentStopUnconfirmed))
        if other is not None:
            raise
        if handled is not None and handled.subgroup(AgentStopUnconfirmed) is not None:
            return Failure("AGENT_STOP_UNCONFIRMED", "stop", str(exc))
        return _idle_timeout_failure(idle_seconds)
    if isinstance(proc_out, Failure):
        return proc_out
    return diagnose_harness_outcome(bridge.finalize_report(adapter.interpret(proc_out, ctx)), proc_out)


def publish_worker_result(result: AgentReport | Failure, result_file: Path) -> None:
    """Publish the core envelope and optional telemetry atomically after
    cleanup.

    Readers must never see a partial JSON document. Observation metadata keeps its existing optional status; it cannot
    change the business score/report.
    """
    payload = encode_worker_result(result)
    observation = worker_metrics()
    if observation is not None:
        payload = json.dumps({**json.loads(payload), "observation": observation}).encode()
    tmp = result_file.with_suffix(".tmp")
    tmp.write_bytes(payload)
    tmp.replace(result_file)


async def _reap_after_deferred_failure(
    result: AgentReport | Failure | None,
    run_error: BaseException | None,
) -> AgentReport | Failure:
    from .process_tree import AgentStopUnconfirmed, cleanup_process_tree

    result_unconfirmed = isinstance(result, Failure) and result.code == "AGENT_STOP_UNCONFIRMED"
    error_unconfirmed = isinstance(run_error, AgentStopUnconfirmed) or (
        isinstance(run_error, BaseExceptionGroup) and run_error.subgroup(AgentStopUnconfirmed) is not None
    )
    already_unconfirmed = result_unconfirmed or error_unconfirmed
    need_reap = not already_unconfirmed and (
        run_error is not None
        or (isinstance(result, Failure) and result.code in {"AGENT_TIMEOUT", "AGENT_IDLE_TIMEOUT"})
    )
    if not need_reap:
        if run_error is not None:
            if result_unconfirmed and not error_unconfirmed:
                # 首次停止未确认叠加关桥期取消或崩溃：不重复等待 10s，保留双份回执。
                assert isinstance(result, Failure)
                raise BaseExceptionGroup(
                    "Harness execution and tool cleanup",
                    [run_error, AgentStopUnconfirmed(result.detail)],
                )
            raise run_error
        assert result is not None
        return result

    # 显式保留模式下关桥确认前发生取消、超时或异常，必须在退出或发布前补完受保护的后代收割。
    stop_error, wait_cancel = await cleanup_process_tree(None, reap=True)
    if run_error is None and wait_cancel is None and isinstance(stop_error, AgentStopUnconfirmed):
        return Failure("AGENT_STOP_UNCONFIRMED", "stop", str(stop_error))
    errors = [error for error in (run_error, wait_cancel, stop_error) if error is not None]
    if errors:
        raise errors[0] if len(errors) == 1 else BaseExceptionGroup("Harness execution and tool cleanup", errors)
    assert result is not None
    return result


@observe_worker
async def run_worker(request_file: Path, result_file: Path) -> None:
    from .bridge import SessionBridge

    req: WorkerRequest = WorkerRequest.from_json(request_file.read_text())
    adapter: HarnessAdapter = load_harness(req.harness.module, req.harness.options)

    result: AgentReport | Failure | None = None
    if req.limits.agent_seconds <= 0:
        result = Failure("AGENT_TIMEOUT", "prepare", "budget exhausted before launch")
    else:
        work_dir: Path = result_file.parent / "work"
        work_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        run_error: BaseException | None = None
        try:
            async with SessionBridge(req, adapter.protocol) as bridge:
                if files := os.environ.pop("MINI_AGENT_TURN_FILES", None):
                    from .turns import TurnRecorder

                    bridge.turn_recorder = TurnRecorder(req.workspace, json.loads(files))
                ctx = HarnessContext(
                    workspace=req.workspace,
                    instruction=req.instruction,
                    bridge_url=bridge.url,
                    bridge_token=bridge.token,
                    work_dir=work_dir,
                    model=req.model,
                    limits=req.limits,
                    tool_user=req.tool_user,
                    tool_env=dict(req.tool_env),
                    env=dict(req.harness.env),
                )
                try:
                    # 一次超时覆盖准备和整个多轮 Harness；请求次数不会重置 Agent 预算。
                    async with asyncio.timeout(req.limits.agent_seconds) as scope:
                        result = await _run_harness_in_bridge(adapter, req, ctx, bridge, work_dir)
                except TimeoutError:
                    if not scope.expired():
                        # worker 计时器尚未到期，这份超时来自内层，保留原来源。
                        raise
                    # 本次 Agent 预算确已用尽，且进程树收尾已返回，才可报告预算超时。
                    result = Failure("AGENT_TIMEOUT", "harness", "agent execution timed out")

            bridge.raise_if_crashed()
            if bridge.turn_recorder:
                try:
                    bridge.turn_recorder.publish(result_file.with_suffix(".turns"))
                except OSError:
                    pass  # The primary result owns the attempt.
        except BaseException as exc:
            if req.reap_descendants:
                raise
            run_error = exc

        if not req.reap_descendants:
            result = await _reap_after_deferred_failure(result, run_error)

    # Bridge 已关闭且无遗留故障，可以发布已知结果；工具停止未确认时只发布对应失败码。
    assert result is not None
    publish_worker_result(result, result_file)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--request", type=Path, required=True)
    parser.add_argument("--result", type=Path, required=True)
    parser.add_argument("--fatal", type=Path, required=True)
    args = parser.parse_args()

    try:
        run_with_signals(run_worker(args.request, args.result))
    except BaseExceptionGroup as exc:
        _, independent = exc.split(asyncio.CancelledError)
        if independent is not None:
            # 取消之外还有独立故障，先留下它的 fatal 回执，再原样传回异常组。
            args.fatal.write_text("".join(traceback.format_exception(independent)))
        raise
    except Exception:
        args.fatal.write_text(traceback.format_exc())
        raise


if __name__ == "__main__":
    main()
