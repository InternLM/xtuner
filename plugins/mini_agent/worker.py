"""One process owns one Harness, its bridge and all tool descendants."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import signal
import traceback
from importlib import import_module
from pathlib import Path
from typing import TYPE_CHECKING

from .harness_api import HarnessAdapter, HarnessContext, Invocation, restricted_argv
from .observability import observe_worker, phase, worker_metrics
from .protocol import AgentReport, Failure, WorkerRequest, encode_worker_result


if TYPE_CHECKING:
    from .bridge import SessionBridge


def load_harness(module_or_name: str) -> HarnessAdapter:
    path = (
        f"mini_agent.harnesses.{module_or_name}"
        if module_or_name in {"mini_swe", "claude_code", "opencode", "codex"}
        else module_or_name
    )
    adapter = import_module(path).HARNESS
    if not isinstance(adapter, HarnessAdapter):
        raise TypeError(f"{path} must export HARNESS: HarnessAdapter")
    return adapter


async def _run_harness_in_bridge(
    adapter: HarnessAdapter,
    req: WorkerRequest,
    ctx: HarnessContext,
    bridge: SessionBridge,
    work_dir: Path,
) -> AgentReport | Failure:
    from .process_tree import AgentStopUnconfirmed, run_process_tree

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

    with phase("worker/harness/prepare"):
        invocation: Invocation | Failure = adapter.prepare(req.harness.options, ctx)
    if isinstance(invocation, Failure):
        return invocation
    try:
        proc_out = await run_process_tree(invocation, bridge.crash_signal, stderr_log=work_dir / "harness.stderr")
    except AgentStopUnconfirmed as exc:
        return Failure("AGENT_STOP_UNCONFIRMED", "stop", str(exc))
    if isinstance(proc_out, Failure):
        return proc_out
    report = bridge.finalize_report(adapter.interpret(proc_out, ctx))
    if isinstance(report, Failure):
        # The worker can return a valid failure envelope after its Harness
        # crashed. Preserve the child diagnostics before the VM is deleted.
        detail = (
            f"{report.detail}; harness_exit={proc_out.exit_code}\n"
            f"stderr_tail:\n{proc_out.stderr.decode(errors='replace')[-2000:]}\n"
            f"stdout_tail:\n{proc_out.stdout.decode(errors='replace')[-2000:]}"
        )
        return Failure(report.code, report.phase, detail)
    return report


@observe_worker
async def run_worker(request_file: Path, result_file: Path) -> None:
    from .bridge import SessionBridge

    req: WorkerRequest = WorkerRequest.from_json(request_file.read_text())
    adapter: HarnessAdapter = load_harness(req.harness.module)

    result: AgentReport | Failure
    if req.limits.agent_seconds <= 0:
        result = Failure("AGENT_TIMEOUT", "prepare", "budget exhausted before launch")
    else:
        work_dir: Path = result_file.parent / "work"
        work_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        async with SessionBridge(req, adapter.protocol) as bridge:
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
                async with asyncio.timeout(req.limits.agent_seconds):
                    result = await _run_harness_in_bridge(adapter, req, ctx, bridge, work_dir)
            except TimeoutError:
                result = Failure("AGENT_TIMEOUT", "harness", "agent execution timed out")

        bridge.raise_if_crashed()

    tmp: Path = result_file.with_suffix(".tmp")
    payload = encode_worker_result(result)
    observation = worker_metrics()
    if observation is not None:
        # Optional envelope metadata keeps AgentReport's three fields and older
        # host decoders compatible; no new WorkerRequest field is required.
        payload = json.dumps({**json.loads(payload), "observation": observation}).encode()
    tmp.write_bytes(payload)
    tmp.replace(result_file)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--request", type=Path, required=True)
    parser.add_argument("--result", type=Path, required=True)
    parser.add_argument("--fatal", type=Path, required=True)
    args = parser.parse_args()

    async def run() -> None:
        task = asyncio.create_task(run_worker(args.request, args.result))
        loop = asyncio.get_running_loop()

        def cancel() -> None:
            # Repeated supervisor signals must not interrupt owned cleanup.
            if not task.cancelling():
                task.cancel()

        for sig in (signal.SIGTERM, signal.SIGINT):
            loop.add_signal_handler(sig, cancel)
        await task

    try:
        asyncio.run(run())
    except Exception:
        args.fatal.write_text(traceback.format_exc())
        raise


if __name__ == "__main__":
    main()
