"""Public execution lifetime through real CPU Trials and SessionServer settlement."""

import asyncio
import os
import sys
from builtins import BaseExceptionGroup, ExceptionGroup
from contextlib import asynccontextmanager
from dataclasses import replace
from itertools import count

import pytest
import ray
from aiohttp import ClientSession, web
from aiohttp.test_utils import TestServer
from mini_agent import Failure, ModelSettings, SequenceLimits
from test_session_finish_integration import cpu_ray_and_tokenizer, get_store, session_actor  # noqa: F401

from xtuner.v1.rl.agent_loop.trial_agent_loop.trial.base import (
    Budgets,
    TaskInput,
    Trial,
    TrialConfig,
    TrialContext,
    TrialResult,
)
from xtuner.v1.rl.agent_loop.trial_agent_loop.trial.execution import execute_trial, start_trial


pytestmark = pytest.mark.usefixtures("cpu_ray_and_tokenizer")


async def wait_for_file(path):
    async with asyncio.timeout(20):
        while not path.exists():
            await asyncio.sleep(0.01)


class LifecycleRunner(Trial):
    """A third-party Runner with real cleanup barriers shared across processes."""

    async def run(self):
        task, ctx = self.ctx.task, self.ctx
        with (ctx.output_dir / "starts").open("a") as stream:
            stream.write(str(os.getpid()) + "\n")
        try:
            if task.instruction == "wait":
                await asyncio.Event().wait()
            if task.instruction == "complete_after_request":
                await wait_for_file(ctx.output_dir / "request-arrived")
            if task.instruction == "self_cancel":
                raise asyncio.CancelledError("runner cancelled itself")
            if task.instruction == "error":
                raise ValueError("original Trial failed")
            if task.instruction == "failure":
                return Failure("TASK_FAILED", "score", "original business failure")
            return TrialResult(0.5, observed_request_ids=["original-turn"])
        finally:
            (ctx.output_dir / "closing").touch()
            if task.instruction == "wait":
                await wait_for_file(ctx.output_dir / "release")
            (ctx.output_dir / "cleaned").touch()
            if task.data.get("worker_crash"):
                os._exit(17)
            if task.data.get("cleanup_error"):
                raise RuntimeError("remote cleanup failed")


class LifecycleConfig(TrialConfig):
    def build(self, ctx):
        return LifecycleRunner(self, ctx)


@pytest.fixture(scope="module", autouse=True)
def ship_runner():
    ray.cloudpickle.register_pickle_by_value(sys.modules[__name__])
    yield
    ray.cloudpickle.unregister_pickle_by_value(sys.modules[__name__])


@asynccontextmanager
async def model_session(path, tokenizer, *, task, attempt_budget=60, request_budget=5, reject=False, release=None):
    arrived = asyncio.Event()

    async def backend(request):
        await request.json()
        arrived.set()
        if release is not None:
            await release.wait()
        if reject:
            return web.json_response({"error": {"message": "external model failed"}}, status=500)
        return web.json_response(
            {
                "choices": [
                    {
                        "message": {"role": "assistant", "content": "ok"},
                        "finish_reason": "stop",
                        "output_ids": [2],
                        "output_token_logprobs": [[-0.25, 2]],
                    }
                ]
            }
        )

    app = web.Application()
    app.router.add_post("/v1/chat/completions", backend)
    async with TestServer(app) as upstream, session_actor(str(upstream.make_url("")), tokenizer) as (server, url):
        # The real SessionServer implements the same settlement RPC consumed by
        # TrialContext. Full controller routing is exercised by the Loop regression.
        ctx = TrialContext(
            task,
            "execution",
            path,
            Budgets(attempt=attempt_budget, request=request_budget),
            ModelSettings(url, "execution", "test", {}, SequenceLimits(4096, 4096, 10)),
            server,
        )
        async with ClientSession(trust_env=False) as client:

            async def probe(text):
                return await client.post(
                    url + "/sessions/execution/v1/chat/completions",
                    json={"model": "test", "messages": [{"role": "user", "content": text}]},
                )

            try:
                yield ctx, server, probe, arrived
            finally:
                if release is not None:
                    release.set()
                await get_store().release_sessions.remote([ctx.session_id])


@pytest.mark.parametrize("dispatch_mode", ["local", "ray_task"])
@pytest.mark.parametrize("instruction", ["complete", "failure"])
def test_execute_returns_original_result_after_trial_and_model_settlement(
    tmp_path,
    cpu_ray_and_tokenizer,  # noqa: F811
    dispatch_mode,
    instruction,
):
    async def scenario():
        async with model_session(tmp_path, cpu_ray_and_tokenizer, task=TaskInput(("test", "1"), instruction, {})) as (
            ctx,
            _,
            probe,
            _,
        ):
            result = await execute_trial(LifecycleConfig(), ctx, dispatch_mode=dispatch_mode, trial_cpus=0.5)
            expected = (
                TrialResult(0.5, observed_request_ids=["original-turn"])
                if instruction == "complete"
                else Failure("TASK_FAILED", "score", "original business failure")
            )
            assert result == expected
            assert (tmp_path / "cleaned").exists()
            assert len((tmp_path / "starts").read_text().splitlines()) == 1
            assert (await probe("late")).status == 410

    asyncio.run(scenario())


@pytest.mark.parametrize("dispatch_mode", ["local", "ray_task"])
@pytest.mark.parametrize("stop", ["timeout", "caller_cancel"])
def test_stop_waits_for_original_cleanup_and_preserves_mode_order(
    tmp_path,
    cpu_ray_and_tokenizer,  # noqa: F811
    dispatch_mode,
    stop,
):
    async def scenario():
        async with model_session(
            tmp_path,
            cpu_ray_and_tokenizer,
            attempt_budget=5 if stop == "timeout" else 60,
            task=TaskInput(("test", "1"), "wait", {}),
        ) as (
            ctx,
            _,
            probe,
            _,
        ):
            owner = asyncio.create_task(
                execute_trial(LifecycleConfig(), ctx, dispatch_mode=dispatch_mode, trial_cpus=0.5)
            )
            try:
                await wait_for_file(tmp_path / "starts")
                if stop == "caller_cancel":
                    owner.cancel("first caller cancellation")
                await wait_for_file(tmp_path / "closing")
                if dispatch_mode == "local":
                    # Retirement while cleanup is still blocked proves local
                    # settlement is concurrent, rather than a mock call order.
                    async with asyncio.timeout(10):
                        for index in count():
                            response = await probe(f"local-probe-{index}")
                            await response.read()
                            if response.status == 410:
                                break
                            assert response.status == 200
                            await asyncio.sleep(0.01)
                else:
                    response = await probe("before remote finally")
                    assert response.status == 200, await response.text()
                    await response.read()
                assert not owner.done() and not (tmp_path / "cleaned").exists()
                if stop == "caller_cancel":
                    owner.cancel("second caller cancellation")
                    await asyncio.sleep(0)
                    assert not owner.done()
                (tmp_path / "release").touch()
                if stop == "timeout":
                    assert await owner == Failure("ATTEMPT_TIMEOUT", "attempt", ctx.session_id)
                else:
                    with pytest.raises(BaseExceptionGroup) as raised:
                        await owner
                    errors = raised.value.exceptions
                    assert [str(error) for error in errors] == [
                        "first caller cancellation",
                        "second caller cancellation",
                    ]
                    assert all(isinstance(error, asyncio.CancelledError) for error in errors)
                assert (tmp_path / "cleaned").exists()
                assert len((tmp_path / "starts").read_text().splitlines()) == 1
                assert (await probe("after cleanup")).status == 410
            finally:
                (tmp_path / "release").touch()
                if not owner.done():
                    owner.cancel()
                await asyncio.gather(owner, return_exceptions=True)

    asyncio.run(scenario())


@pytest.mark.parametrize("dispatch_mode", ["local", "ray_task"])
def test_repeated_cancellation_during_model_settlement_keeps_the_original_request(
    tmp_path,
    cpu_ray_and_tokenizer,  # noqa: F811
    dispatch_mode,
):
    async def scenario():
        release = asyncio.Event()
        async with model_session(
            tmp_path,
            cpu_ray_and_tokenizer,
            request_budget=10,
            release=release,
            task=TaskInput(("test", "1"), "complete_after_request", {}),
        ) as (
            ctx,
            server,
            probe,
            arrived,
        ):
            request_arrived = tmp_path / "request-arrived"
            owner = asyncio.create_task(
                execute_trial(LifecycleConfig(), ctx, dispatch_mode=dispatch_mode, trial_cpus=0.5)
            )
            pending = None
            try:
                # Ray worker startup belongs to the Trial, before the HTTP timeout starts.
                await wait_for_file(tmp_path / "starts")
                pending = asyncio.create_task(probe("original model request"))
                await asyncio.wait_for(arrived.wait(), 10)
                request_arrived.touch()
                await wait_for_file(tmp_path / "cleaned")
                # A retired SID with an active lease proves that the real
                # model settlement is waiting for its original HTTP request.
                async with asyncio.timeout(10):
                    for index in count():
                        response = await probe(f"late-probe-{index}")
                        await response.read()
                        if response.status == 410:
                            break
                        assert response.status == 500  # Original request is still active.
                        await asyncio.sleep(0.01)
                assert len((await server.request_status.remote())["active"]) == 1
                owner.cancel("first settlement wait cancellation")
                await asyncio.sleep(0)
                owner.cancel("second settlement wait cancellation")
                await asyncio.sleep(0)
                assert not owner.done() and not pending.done()
                release.set()
                with pytest.raises(asyncio.CancelledError, match="first settlement wait cancellation"):
                    await owner
                response = await pending
                assert response.status == 200, await response.text()
                await response.read()
                assert (await server.request_status.remote())["active"] == []
                # Store export/release remains the Loop's responsibility.
                assert await get_store().list_sessions.remote() == [ctx.session_id]
            finally:
                request_arrived.touch()
                release.set()
                if not owner.done():
                    owner.cancel()
                await asyncio.gather(owner, *([pending] if pending is not None else []), return_exceptions=True)

    asyncio.run(scenario())


def test_queued_execute_timeout_never_starts_or_replays_the_trial(tmp_path, cpu_ray_and_tokenizer):  # noqa: F811
    from ray.util.placement_group import placement_group, remove_placement_group

    async def scenario():
        async with model_session(
            tmp_path, cpu_ray_and_tokenizer, attempt_budget=0.05, task=TaskInput(("test", "1"), "complete", {})
        ) as (ctx, _, probe, _):
            reserved = placement_group([{"CPU": 2}], strategy="PACK")
            await asyncio.wait_for(reserved.ready(), 10)
            try:
                result = await execute_trial(LifecycleConfig(), ctx, dispatch_mode="ray_task", trial_cpus=0.5)
                assert result == Failure("ATTEMPT_TIMEOUT", "attempt", ctx.session_id)
                assert not (tmp_path / "starts").exists()
                assert (await probe("late")).status == 410
            finally:
                remove_placement_group(reserved)
            await asyncio.sleep(0.2)
            assert not (tmp_path / "starts").exists()

    asyncio.run(scenario())


def test_unexpected_local_trial_cancellation_is_propagated_after_model_settlement(tmp_path, cpu_ray_and_tokenizer):  # noqa: F811
    async def scenario():
        async with model_session(
            tmp_path, cpu_ray_and_tokenizer, task=TaskInput(("test", "1"), "self_cancel", {})
        ) as (ctx, _, probe, _):
            with pytest.raises(asyncio.CancelledError, match="runner cancelled itself"):
                await execute_trial(LifecycleConfig(), ctx, dispatch_mode="local", trial_cpus=0.5)
            assert (tmp_path / "cleaned").exists()
            assert (await probe("late")).status == 410

    asyncio.run(scenario())


@pytest.mark.parametrize("stop", ["timeout", "caller_cancel"])
@pytest.mark.parametrize("fault", ["cleanup_error", "worker_crash"])
def test_ray_cleanup_error_survives_requested_cancellation(tmp_path, cpu_ray_and_tokenizer, stop, fault):  # noqa: F811
    async def scenario():
        async with model_session(
            tmp_path,
            cpu_ray_and_tokenizer,
            attempt_budget=5 if stop == "timeout" else 60,
            task=TaskInput(("test", "cleanup"), "wait", {fault: True}),
        ) as (ctx, _, probe, _):
            # Warm the independent process before measuring a short Attempt budget.
            warm = tmp_path / "warm"
            warm.mkdir()
            await start_trial(
                LifecycleConfig(),
                replace(ctx, task=TaskInput(("test", "warm"), "complete", {}), output_dir=warm),
                trial_cpus=0.5,
            )
            owner = asyncio.create_task(
                execute_trial(LifecycleConfig(), ctx, dispatch_mode="ray_task", trial_cpus=0.5)
            )
            try:
                await wait_for_file(tmp_path / "starts")
                if stop == "caller_cancel":
                    owner.cancel("caller cancellation")
                await wait_for_file(tmp_path / "closing")
                assert not owner.done()
                (tmp_path / "release").touch()
                with pytest.raises(BaseExceptionGroup) as raised:
                    await owner

                def leaves(error):
                    if isinstance(error, BaseExceptionGroup):
                        return [leaf for item in error.exceptions for leaf in leaves(item)]
                    return [error]

                errors = leaves(raised.value)
                if fault == "cleanup_error":
                    assert any(
                        isinstance(error, ray.exceptions.RayTaskError) and "remote cleanup failed" in str(error)
                        for error in errors
                    )
                else:
                    # Ray can mask this real worker death as C++ TASK_CANCELLED.
                    # Its unconfirmed terminal receipt must still remain fatal.
                    assert any(isinstance(error, ray.exceptions.RayError) for error in errors)
                assert any(isinstance(error, asyncio.CancelledError) for error in errors)
                assert (tmp_path / "cleaned").exists()
                assert len((tmp_path / "starts").read_text().splitlines()) == 1
                assert (await probe("after cleanup failure")).status == 410
            finally:
                (tmp_path / "release").touch()
                await asyncio.gather(owner, return_exceptions=True)

    asyncio.run(scenario())


@pytest.mark.parametrize("dispatch_mode", ["local", "ray_task"])
def test_trial_and_real_model_settlement_errors_both_survive_in_order(tmp_path, cpu_ray_and_tokenizer, dispatch_mode):  # noqa: F811
    async def scenario():
        async with model_session(
            tmp_path,
            cpu_ray_and_tokenizer,
            request_budget=0.5,
            reject=True,
            task=TaskInput(("test", "1"), "error", {}),
        ) as (
            ctx,
            server,
            probe,
            _,
        ):
            response = await probe("external failure")
            assert response.status == 500
            await response.read()
            assert len((await server.request_status.remote())["active"]) == 1
            with pytest.raises(ExceptionGroup) as raised:
                await execute_trial(LifecycleConfig(), ctx, dispatch_mode=dispatch_mode, trial_cpus=0.5)
            model_error, work_error = raised.value.exceptions
            assert isinstance(model_error, RuntimeError) and "MODEL_UNSETTLED" in str(model_error)
            assert isinstance(work_error, ValueError) and "original Trial failed" in str(work_error)
            assert (tmp_path / "cleaned").exists()
            assert len((tmp_path / "starts").read_text().splitlines()) == 1

    asyncio.run(scenario())


def test_driver_settlement_timeout_degrades_to_model_unsettled_without_crashing_task_group(
    tmp_path,
    cpu_ray_and_tokenizer,  # noqa: F811
):
    # Driver 侧结算超时降级为单条 MODEL_UNSETTLED，不向外抛错炸穿 TaskGroup。
    async def scenario():
        release = asyncio.Event()
        async with model_session(
            tmp_path,
            cpu_ray_and_tokenizer,
            request_budget=0.3,
            release=release,
            task=TaskInput(("test", "1"), "complete_after_request", {}),
        ) as (ctx, server, probe, arrived):
            pending = asyncio.create_task(probe("slow model request"))
            try:
                await asyncio.wait_for(arrived.wait(), 10)
                (ctx.output_dir / "request-arrived").touch()
                async with asyncio.TaskGroup() as tg:
                    trial_task = tg.create_task(
                        execute_trial(LifecycleConfig(), ctx, dispatch_mode="local", trial_cpus=0.5)
                    )
                result = trial_task.result()
                assert isinstance(result, Failure)
                assert result.code == "MODEL_UNSETTLED"
                assert result.phase == "model/settle"
                assert len((await server.request_status.remote())["active"]) == 1
            finally:
                release.set()
                response = await pending
                await response.read()

    asyncio.run(scenario())
