"""Opt-in real DBox lifecycle smoke; only delete IDs created by this invocation."""

import argparse
import asyncio
import json
import socket
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import httpx
from aiohttp import web
from mini_agent import Failure, HarnessSpec, ModelSettings, SequenceLimits

from xtuner.v1.rl.agent_loop.trial_agent_loop.sandbox.runtime import SandboxRuntime
from xtuner.v1.rl.agent_loop.trial_agent_loop.sandbox.types import SandboxConfig, cmd
from xtuner.v1.rl.agent_loop.trial_agent_loop.trial.base import Budgets, ResourceSpec, TaskInput, TrialContext


async def smoke(args: argparse.Namespace) -> None:
    args.output_dir.mkdir(parents=True, exist_ok=True)
    run_id = "worker4-cleanup-" + uuid4().hex
    events, created, absent = [], {}, {}
    phase = "normal"
    b_created, a_deleted, release_b = (asyncio.Event() for _ in range(3))
    key = args.credential_file.read_text().strip()

    def record(event: str, **fields: object) -> None:
        row = {"at": datetime.now(timezone.utc).isoformat(), "event": event, "phase": phase, **fields}
        events.append(row)
        with (args.output_dir / "http-events.jsonl").open("a") as stream:
            stream.write(json.dumps(row) + "\n")

    async with httpx.AsyncClient(
        headers={"OPEN-SANDBOX-API-KEY": key},
        trust_env=False,
        timeout=120,
    ) as backend:

        async def proxy(request: web.Request) -> web.Response:
            body = await request.read()
            response = await backend.request(
                request.method,
                args.endpoint.rstrip("/") + str(request.rel_url),
                content=body,
                headers={
                    name: value
                    for name, value in request.headers.items()
                    if name.lower() not in {"host", "content-length", "connection"}
                },
            )
            record("platform_response", method=request.method, path=request.path, status=response.status_code)
            if request.method == "POST" and request.path == "/v1/sandboxes" and response.is_success:
                sid = response.json()["id"]
                created.setdefault(phase, []).append(sid)
                (args.output_dir / "created-ids.json").write_text(json.dumps(created, indent=2) + "\n")
                record("created", sandbox_id=sid)
                if phase == "concurrent" and len(created[phase]) == 2:
                    b_created.set()
                    await release_b.wait()  # Hold only B's reply, after its real POST has completed.
                    record("late_create_reply", sandbox_id=sid)
            if phase == "concurrent" and request.method == "DELETE" and created.get(phase):
                if request.path == "/v1/sandboxes/" + created[phase][0]:
                    record("ready_a_delete_before_b_reply", sandbox_id=created[phase][0])
                    a_deleted.set()
                    release_b.set()
            return web.Response(
                body=response.content,
                status=response.status_code,
                headers={"Content-Type": response.headers.get("content-type", "application/json")},
            )

        app = web.Application()
        app.router.add_route("*", "/{path:.*}", proxy)
        runner = web.AppRunner(app)
        await runner.setup()
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            sock.listen()
            await web.SockSite(runner, sock).start()
            endpoint = "http://127.0.0.1:" + str(sock.getsockname()[1])

            def runtime(name: str) -> SandboxRuntime:
                sid = run_id + "-" + name
                return SandboxRuntime(
                    ctx=TrialContext(
                        TaskInput(("smoke", name), "cleanup lifecycle", {}),
                        sid,
                        args.output_dir / name,
                        Budgets(attempt=300, create_rpc=120, request=30, verifier=30, cleanup=90, sandbox_ttl=600),
                        ModelSettings("http://unused", sid, "cpu-lifecycle", {}, SequenceLimits(100, 100, 10)),
                        None,
                    ),
                    sandbox_cfg=SandboxConfig(
                        endpoint=endpoint,
                        project=args.project,
                        credential_file=str(args.credential_file),
                        command_mode="native",
                    ),
                    default_resources=ResourceSpec(cpus=1, memory_mb=2048),
                    harness=HarnessSpec("mini_swe"),
                    max_turns=1,
                    tool_user=None,
                    tool_env={},
                )

            owner = None
            try:
                async with runtime("normal") as sb:
                    resource = await sb.acquire("main", image=args.image)
                    assert not isinstance(resource, Failure), resource
                    result = await sb.verify(
                        resource, command=cmd("bash", "-lc", "printf worker4-native-smoke"), outputs=[]
                    )
                    assert not isinstance(result, Failure) and result.return_code == 0, result
                    record("native_command_completed", sandbox_id=resource.id, return_code=result.return_code)

                phase = "concurrent"

                async def attempt() -> None:
                    async with runtime("concurrent") as sb:
                        ready = await sb.acquire("A", image=args.image)
                        assert not isinstance(ready, Failure), ready
                        record("a_ready", sandbox_id=ready.id)
                        await sb.acquire("B", image=args.image)

                owner = asyncio.create_task(attempt())
                await asyncio.wait_for(b_created.wait(), 300)
                owner.cancel("body cancellation")
                await asyncio.wait_for(a_deleted.wait(), 90)
                owner.cancel("cleanup wait cancellation")
                try:
                    await owner
                except asyncio.CancelledError:
                    record("requested_cancellation_propagated")
                else:
                    raise AssertionError("concurrent cancellation did not propagate")
            finally:
                release_b.set()
                if owner is not None:
                    if not owner.done():
                        owner.cancel()
                    await asyncio.gather(owner, return_exceptions=True)
                # The independent control-plane GET is the acceptance evidence.
                # Emergency cleanup, when needed, can touch only our recorded IDs.
                for sandbox_id in [sid for ids in created.values() for sid in ids]:
                    url = args.endpoint.rstrip("/") + "/v1/sandboxes/" + sandbox_id
                    response = await backend.get(url)
                    record("independent_absence_check", sandbox_id=sandbox_id, status=response.status_code)
                    absent[sandbox_id] = response.status_code
                    if response.status_code != 404:
                        await backend.delete(url)
                        async with asyncio.timeout(120):
                            while (await backend.get(url)).status_code != 404:
                                await asyncio.sleep(0.5)
                        record("emergency_delete_confirmed", sandbox_id=sandbox_id, status=404)
                (args.output_dir / "absence-checks.json").write_text(json.dumps(absent, indent=2) + "\n")
                await runner.cleanup()
    assert len(created.get("normal", [])) == 1 and len(created.get("concurrent", [])) == 2, created
    assert all(status == 404 for status in absent.values()), absent
    assert next(i for i, row in enumerate(events) if row["event"] == "ready_a_delete_before_b_reply") < next(
        i for i, row in enumerate(events) if row["event"] == "late_create_reply"
    )
    print(json.dumps({"status": "passed", "run_id": run_id, "created": created, "GET_statuses": absent}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--endpoint", required=True)
    parser.add_argument("--project", required=True)
    parser.add_argument("--credential-file", required=True, type=Path)
    parser.add_argument("--image", required=True)
    parser.add_argument("--output-dir", required=True, type=Path)
    asyncio.run(smoke(parser.parse_args()))
