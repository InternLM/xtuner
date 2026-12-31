"""CPU-only tests for colocate token-level partial rollout (mid-request suspend frame)."""

import asyncio
import json
import logging
import socket
import unittest
from contextlib import asynccontextmanager, nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, Mock, patch

import numpy as np
import pytest
from aiohttp import web
from aiohttp.streams import StreamReader
from aiohttp.test_utils import TestClient, TestServer, make_mocked_request

from xtuner.v1.rl.rollout.controller import RolloutController, RolloutRequestState
from xtuner.v1.rl.rollout.cross_weight_update_rollout import CrossWeightUpdateRolloutConfig
from xtuner.v1.rl.rollout.export_pipeline import _materialize_chain
from xtuner.v1.rl.rollout.protocol_adapter import (
    FMT_ANTHROPIC,
    FMT_OPENAI,
    build_data_cleaner,
    extract_assistant_turn,
    parse_openai_stream,
)
from xtuner.v1.rl.rollout.request_gate import (
    FORWARD_TIMEOUT,
    PendingBackendError,
    RequestGate,
    RequestLease,
    SettlementReceipt,
)
from xtuner.v1.rl.rollout.rollout_topology import RolloutEngine, RolloutServerProcess, RolloutTopology
from xtuner.v1.rl.rollout.session_forest import TurnNode
from xtuner.v1.rl.rollout.session_server import PreparedTurn, SessionServer
from xtuner.v1.rl.rollout.trace_store import RolloutTraceStore
from xtuner.v1.rl.rollout.utils import discard_lmdeploy_routes, fetch_lmdeploy_routes
from xtuner.v1.rl.rollout.worker import RolloutWorkerInitResult
from xtuner.v1.rl.rollout.worker_registry import RolloutWorkerRegistry
from xtuner.v1.train import rl_trainer as trainer_module
from xtuner.v1.train.rl_trainer import RLColocateTrainer


class _ObjectRef:

    def __init__(self, value):
        self.value = value

    def __await__(self):
        async def _resolve():
            return self.value

        return _resolve().__await__()


class _AsyncStoreProxy:

    def __init__(self, impl):
        self._impl = impl

    def __getattr__(self, name):
        fn = getattr(self._impl, name)

        async def _remote(*args, **kwargs):
            return fn(*args, **kwargs)

        return SimpleNamespace(remote=_remote)


def _routes_client(claim, discard=None):
    store = SimpleNamespace(take_ref=SimpleNamespace(remote=claim))
    if discard is not None:
        store.discard = SimpleNamespace(remote=discard)
    return SimpleNamespace(_lmdeploy_actor=store)


def _prepared_turn():
    return PreparedTurn(
        session_id="s1",
        messages=({"role": "user", "content": "q"}, {"role": "assistant", "content": "old"},
                  {"role": "user", "content": "next"}),
        tools=None, template_args={}, images=(), media_keys=(), is_multimodal=False, parent_seq=None,
        matched_message_count=0, matched_media_count=0, prefix_token_count=0, prefix_routed=False,
        prefix_expert_layout=None, prefix_multimodal_eligible=False, prefix_token_ids=(),
        delta_token_ids=(1, 2), session_has_nodes=False)


def _task_config(proxy=True, *, cls_name="TrialAgentLoopConfig", mode="train"):
    loop = type(cls_name, (), {})()
    loop.requires_rollout_proxy = proxy
    loop.require_turn_provenance = True
    loop.mode = mode
    return SimpleNamespace(
        agent_loop_config=loop, produce_strategy_config=SimpleNamespace(enable_partial_rollout=False))


def _trainer_cfg(tasks, *, timeout=1200, mode="suspend"):
    return SimpleNamespace(
        agent_loop_manager_cfg=SimpleNamespace(tasks=tasks),
        rollout_config=SimpleNamespace(
            cross_weight_update_rollout=CrossWeightUpdateRolloutConfig(partial_rollout_mode=mode),
            health_check_failure_threshold=0, rollout_backend="lmdeploy", session_server_timeout=timeout),
        enable_evaluate=False, enable_initial_evaluate=False, eval_agent_loop_manager_cfg=None,
        load_checkpoint_cfg=SimpleNamespace(checkpoint_path=None), auto_resume=False)


# ---------------------------------------------------------------------------
# Unified route fetch / idempotent discard.
# ---------------------------------------------------------------------------

class TestFetchRoutesAndDiscard(unittest.TestCase):

    def test_multi_key_concatenates_frees_refs_and_single_string_keeps_view(self):
        routes = np.arange(8, dtype=np.uint16).reshape(2, 2, 2)
        ref1, ref2 = _ObjectRef(routes), _ObjectRef(routes)
        client = _routes_client(AsyncMock(side_effect=[(ref1, 2), (ref2, 1)]))
        with patch("xtuner.v1.rl.rollout.utils.free_object_refs") as free:
            result = asyncio.run(fetch_lmdeploy_routes(client, ["k1", "k2"]))
        np.testing.assert_array_equal(result, np.concatenate([routes[:2], routes[:1]], axis=0))
        free.assert_called_once_with([ref1, ref2])
        ref = _ObjectRef(routes)
        with patch("xtuner.v1.rl.rollout.utils.free_object_refs") as free:
            single = asyncio.run(fetch_lmdeploy_routes(_routes_client(AsyncMock(return_value=(ref, 1))), "k1"))
        np.testing.assert_array_equal(single, routes[:1])
        free.assert_not_called()  # zero-copy Plasma view stays alive

    def test_cancel_invalid_rows_free_failure_and_discard(self):
        routes = np.arange(8, dtype=np.uint16).reshape(2, 2, 2)
        ref1 = _ObjectRef(routes)

        async def cancel_claim(key):
            if key == "k1":
                return ref1, 2
            raise asyncio.CancelledError()

        discard = AsyncMock(return_value=None)
        with patch("xtuner.v1.rl.rollout.utils.free_object_refs") as free:
            with pytest.raises(asyncio.CancelledError):
                asyncio.run(fetch_lmdeploy_routes(_routes_client(cancel_claim, discard), ["k1", "k2", "k3"]))
        free.assert_called_once_with([ref1])
        assert [c.args[0] for c in discard.await_args_list] == ["k2", "k3"]
        discard.reset_mock()
        with patch("xtuner.v1.rl.rollout.utils.free_object_refs") as free:
            with pytest.raises(ValueError, match="row count"):
                asyncio.run(fetch_lmdeploy_routes(
                    _routes_client(AsyncMock(return_value=(ref1, 5)), discard), ["k1", "k2"]))
        free.assert_called_once_with([ref1])
        assert [c.args[0] for c in discard.await_args_list] == ["k2"]
        discard.reset_mock()
        with patch("xtuner.v1.rl.rollout.utils.free_object_refs", side_effect=RuntimeError("free failed")):
            with pytest.raises(ValueError, match="take failed"):
                asyncio.run(fetch_lmdeploy_routes(
                    _routes_client(AsyncMock(side_effect=[(ref1, 2), ValueError("take failed")]), discard),
                    ["k1", "k2", "k3"]))
        assert sorted(c.args[0] for c in discard.await_args_list) == ["k2", "k3"]
        discard.reset_mock()
        asyncio.run(discard_lmdeploy_routes(_routes_client(AsyncMock(), discard), "k1"))
        assert [c.args[0] for c in discard.await_args_list] == ["k1"]


@pytest.mark.parametrize("raw", [["k2", "k3"], [[[1, 2]]], "k4"])
def test_discard_lmdeploy_routes_list_and_inline(raw):
    discard = AsyncMock(return_value=None)
    asyncio.run(discard_lmdeploy_routes(_routes_client(AsyncMock(), discard), raw))
    expected = [raw] if isinstance(raw, str) else ["k2", "k3"] if raw and isinstance(raw[0], str) else []
    assert [c.args[0] for c in discard.await_args_list] == expected


# ---------------------------------------------------------------------------
# TurnNode/export and protocol adapter spans.
# ---------------------------------------------------------------------------

def _turn_node(**overrides):
    values = dict(
        request_id="r", parent_seq=None, model_step=0, prompt_delta_ids=(1,),
        completion_ids=(2, 3, 4), completion_logprobs=(-0.1, -0.2, -0.3),
        expert_ref=None, expert_layout=None, routed_experts_shared=False,
        delta_messages=({"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}),
        tools=None, template_args={}, media_keys=(), media_data=(), finish_reason="stop",
        tool_call_count=0, shared_stop_text="", committed_at=0.0, completion_step_spans=((0, 2), (1, 1)))
    values.update(overrides)
    return TurnNode.build_unsequenced(**values)


def test_turn_node_export_and_adapter_normalization():
    def steps(node):
        return _materialize_chain(
            [node], session_id="s", claimed=None, truncated_masked_seqs=None, mask_truncated_turns=False,
            include_tool_turns=False, include_provenance=True, include_finish_reason=False)["response_model_steps"]

    assert steps(_turn_node()) == [0, 0, 1]
    assert steps(_turn_node(model_step=7, completion_step_spans=())) == [7, 7, 7]
    with pytest.raises(ValueError, match="token count mismatch"):
        _turn_node(completion_step_spans=((0, 2), (1, 2)))

    response = {"choices": [{
        "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop",
        "output_ids": [1, 2, 3], "output_token_logprobs": [[-0.1, 1], [-0.2, 2], [-0.3, 3]],
        "weight_version_spans": [[0, 1], [0, 0], [1, 2]]}]}
    assert extract_assistant_turn(response, fmt=FMT_OPENAI).weight_version_spans == ((0, 1), (1, 2))
    for fmt, payload in (
        (FMT_OPENAI, {"weight_version_spans": [[0, 1]], "choices": [{"weight_version_spans": [[0, 1]]}]}),
        (FMT_ANTHROPIC, {"weight_version_spans": [[0, 1]], "output_ids": [1]}),
    ):
        cleaner = build_data_cleaner(
            fmt, orig_return_logprob=False, orig_return_token_ids=False,
            orig_return_routed_experts=False, stop_words=())
        assert cleaner(payload) is True
        assert "weight_version_spans" not in payload
        if "choices" in payload:
            assert "weight_version_spans" not in payload["choices"][0]
    parsed = parse_openai_stream([
        {"choices": [{"delta": {"content": "hi"}, "output_ids": [1]}]},
        {"choices": [{"delta": {}, "finish_reason": "stop", "output_ids": [2],
                      "weight_version_spans": [[0, 1]]}]},
    ], saw_done=True)
    assert "weight_version_spans" not in parsed["choices"][0]


@pytest.mark.parametrize("bad", [[[-1, 1]], [[2, 1], [1, 1]], [["bad", 1]], "bad", [[0]], [[0, -1]]])
def test_adapter_rejects_malformed_spans(bad):
    response = {"choices": [{
        "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop",
        "output_ids": [1, 2, 3], "output_token_logprobs": [[-0.1, 1], [-0.2, 2], [-0.3, 3]],
        "weight_version_spans": bad}]}
    with pytest.raises(RuntimeError, match="Malformed|must be"):
        extract_assistant_turn(response, fmt=FMT_OPENAI)


# ---------------------------------------------------------------------------
# RequestGate suspend semantics and BUG-4 race.
# ---------------------------------------------------------------------------

class TestRequestGateSuspend(unittest.IsolatedAsyncioTestCase):

    async def test_seal_pending_backend_install_reopen_close_and_failures(self):
        gate = RequestGate(wait_timeout=2)
        started, release = asyncio.Event(), asyncio.Event()

        async def timed_out():
            async with gate.request("s") as lease:
                started.set()
                await release.wait()
                lease.settlement = SettlementReceipt(False, FORWARD_TIMEOUT)

        task = asyncio.create_task(timed_out())
        await started.wait()
        snapshot = await gate.seal(1, allow_suspended=True)
        assert (snapshot["open"], snapshot["epoch"], gate._suspended) == (False, 1, True)
        release.set()
        await asyncio.wait_for(task, timeout=1)
        assert set(gate.snapshot()["pending_backend"]) == {"s"}
        await gate.install_version(1, 5)
        await gate.reopen(1)
        assert not gate._suspended
        with pytest.raises(PendingBackendError):
            async with gate.request("s"):
                pass
        with pytest.raises(PendingBackendError):
            await gate.finish_agent_session("s", 1)

        async def healthy():
            async with gate.request("healthy") as lease:
                lease.settlement = SettlementReceipt(True, "trace_committed")

        await healthy()
        assert gate.snapshot()["failures"] == {} and set(gate.snapshot()["pending_backend"]) == {"s"}

        gate2 = RequestGate(wait_timeout=2)
        started2 = asyncio.Event()

        async def serve():
            async with gate2.request("s"):
                started2.set()
                await asyncio.Event().wait()

        task2 = asyncio.create_task(serve())
        await started2.wait()
        await gate2.seal(1, allow_suspended=True)
        await gate2.close()
        assert not gate2._suspended
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task2, timeout=1)

        gate3 = RequestGate(wait_timeout=2)
        started, release = asyncio.Event(), asyncio.Event()

        async def unsettled():
            async with gate3.request("bad"):
                started.set()
                await release.wait()

        task = asyncio.create_task(unsettled())
        await started.wait()
        await gate3.seal(1, allow_suspended=True)
        await gate3.install_version(1, 5)
        release.set()
        await asyncio.wait_for(task, timeout=1)
        assert gate3.snapshot()["failures"]
        with pytest.raises(RuntimeError, match="unsettled or failed"):
            await gate3.install_version(1, 5)
        with pytest.raises(RuntimeError, match="unsettled or failed"):
            await gate3.reopen(1)

        drain = RequestGate(wait_timeout=2)
        started, release = asyncio.Event(), asyncio.Event()

        async def drain_serve():
            async with drain.request("s") as lease:
                started.set()
                await release.wait()
                lease.settlement = SettlementReceipt(True, "trace_committed")

        task = asyncio.create_task(drain_serve())
        await started.wait()
        await drain.seal(2)
        with pytest.raises(RuntimeError, match="drained current barrier"):
            await drain.confirm_offload(2)
        release.set()
        await asyncio.wait_for(task, timeout=1)
        await drain.drain(1)
        await drain.confirm_offload(2)

    async def test_bug4_finish_agent_session_waiting_then_seal_cancels_retired_task(self):
        gate = RequestGate(wait_timeout=5)
        started = asyncio.Event()

        async def serve():
            async with gate.request("s") as lease:
                try:
                    started.set()
                    await asyncio.Event().wait()
                except asyncio.CancelledError:
                    lease.settlement = SettlementReceipt(True, "not_started_cancelled")
                    raise

        task = asyncio.create_task(serve())
        await started.wait()
        finish_task = asyncio.create_task(gate.finish_agent_session("s", 5))
        await asyncio.sleep(0.02)
        assert not finish_task.done()
        await gate.seal(2, allow_suspended=True)
        await asyncio.wait_for(finish_task, timeout=1)
        with pytest.raises(asyncio.CancelledError):
            await task
        snapshot = gate.snapshot()
        assert (snapshot["active"], snapshot["failures"], snapshot["pending_backend"]) == ([], {}, {})


# ---------------------------------------------------------------------------
# SessionServer cancel settlement (real _handle_request / forwarding path).
# ---------------------------------------------------------------------------

class _RecordingGate(RequestGate):

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.leases = []

    @asynccontextmanager
    async def request(self, session_id):
        async with super().request(session_id) as lease:
            self.leases.append(lease)
            yield lease


class TestSessionServerCancelSettlement(unittest.IsolatedAsyncioTestCase):

    async def test_cancel_before_and_after_headers_uses_real_lease_headers_sent(self):
        release_prepare, prepare_entered = asyncio.Event(), asyncio.Event()
        upstream_entered, release_upstream = asyncio.Event(), asyncio.Event()
        upstream_calls = []

        async def upstream_handler(request):
            upstream_calls.append(await request.read())
            upstream_entered.set()
            await release_upstream.wait()
            return web.json_response({"ok": True})

        upstream_app = web.Application()
        upstream_app.router.add_route("*", "/{path:.*}", upstream_handler)
        upstream_server = TestServer(upstream_app)
        await upstream_server.start_server()
        try:
            server = SessionServer.__new__(SessionServer)
            server.worker_base_url = str(upstream_server.make_url("")).rstrip("/")
            server.request_gate = _RecordingGate(wait_timeout=2)
            server.observation_dir = server.run_id = None
            server.partial_rollout_mode = "suspend"
            server.request_timeout, server.read_bufsize = 5.0, 2**20
            server.defer_forward_timeouts, server._pending_prepared = True, {}
            server.tokenizer = Mock()
            server.tokenizer.apply_chat_template.return_value = "rendered prompt"
            server.tokenizer.encode.return_value = [101, 102]
            server.stop_word, server.stop_words = "<eos>", ()
            server.enable_return_routed_experts = False
            server.multimodal_trace_image_token_id = None

            class _BlockingStore:

                def __init__(self):
                    self.prepare_turn = SimpleNamespace(remote=self._prepare)

                async def _prepare(self, *args, **kwargs):
                    prepare_entered.set()
                    await release_prepare.wait()

            server.store = _BlockingStore()
            payload = json.dumps({
                "model": "test-model", "session_id": "s",
                "messages": [{"role": "user", "content": "hi"}], "max_tokens": 8}).encode()

            async def invoke():
                protocol = SimpleNamespace(resume_reading=lambda **k: None, pause_reading=lambda: None)
                reader = StreamReader(protocol, limit=2**20, loop=asyncio.get_running_loop())
                reader.feed_data(payload)
                reader.feed_eof()
                request = make_mocked_request(
                    "POST", "/v1/chat/completions", payload=reader,
                    headers={"Content-Type": "application/json"})
                return await server._handle_request(request)

            task = asyncio.create_task(invoke())
            await asyncio.wait_for(prepare_entered.wait(), timeout=1)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            lease = server.request_gate.leases[0]
            assert not lease.headers_sent
            assert lease.settlement == SettlementReceipt(True, "not_started_cancelled")
            assert server.request_gate.snapshot()["pending_backend"] == {} and upstream_calls == []

            server.request_gate.leases.clear()
            await server.request_gate.seal(1)
            await server.request_gate.install_version(1, 0)
            await server.request_gate.reopen(1)
            server.store = _AsyncStoreProxy(RolloutTraceStore.__ray_metadata__.modified_class())
            task = asyncio.create_task(invoke())
            await asyncio.wait_for(upstream_entered.wait(), timeout=2)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            lease = server.request_gate.leases[0]
            assert lease.headers_sent and lease.settlement == SettlementReceipt(False, FORWARD_TIMEOUT)
            snapshot = server.request_gate.snapshot()
            assert (snapshot["active"], snapshot["failures"]) == ([], {})
            assert set(snapshot["pending_backend"]) == {"s"}
        finally:
            release_prepare.set()
            release_upstream.set()
            await upstream_server.close()

    async def test_cancel_after_headers_respects_defer_and_retired_gate(self):
        upstream_entered, release_upstream = asyncio.Event(), asyncio.Event()

        async def upstream_handler(request):
            await request.read()
            upstream_entered.set()
            await release_upstream.wait()
            return web.json_response({"ok": True})

        upstream_app = web.Application()
        upstream_app.router.add_route("*", "/{path:.*}", upstream_handler)
        upstream_server = TestServer(upstream_app)
        await upstream_server.start_server()
        try:
            async def run_case(*, mode: str, defer: bool, retire: bool):
                upstream_entered.clear()
                gate = _RecordingGate(wait_timeout=2)
                server = _session_server(
                    str(upstream_server.make_url("")).rstrip("/"),
                    gate=gate,
                    store=_AsyncStoreProxy(RolloutTraceStore.__ray_metadata__.modified_class()),
                    defer=defer,
                )
                server.partial_rollout_mode = mode
                payload = json.dumps({
                    "model": "test-model", "session_id": "s",
                    "messages": [{"role": "user", "content": "hi"}], "max_tokens": 8}).encode()
                protocol = SimpleNamespace(resume_reading=lambda **k: None, pause_reading=lambda: None)
                reader = StreamReader(protocol, limit=2**20, loop=asyncio.get_running_loop())
                reader.feed_data(payload)
                reader.feed_eof()
                request = make_mocked_request(
                    "POST", "/v1/chat/completions", payload=reader,
                    headers={"Content-Type": "application/json"})
                task = asyncio.create_task(server._handle_request(request))
                await asyncio.wait_for(upstream_entered.wait(), timeout=2)
                if retire:
                    finish_task = asyncio.create_task(gate.finish_agent_session("s", timeout=2))
                    await asyncio.sleep(0.02)
                    await gate.seal(1, allow_suspended=True)
                    with pytest.raises(PendingBackendError):
                        await asyncio.wait_for(finish_task, timeout=1)
                else:
                    task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await task
                return gate.leases[0], gate.snapshot()

            # drain + defer=False stays fail-closed (poisons failures).
            lease, snap = await run_case(mode="drain", defer=False, retire=False)
            assert lease.headers_sent and lease.settlement is None
            assert snap["failures"] and snap["pending_backend"] == {}

            # suspend + defer=False + unretired cancel stays fail-closed.
            lease, snap = await run_case(mode="suspend", defer=False, retire=False)
            assert lease.headers_sent and lease.settlement is None
            assert snap["failures"] and snap["pending_backend"] == {}

            # suspend + defer=False + retired session (multi-engine without session_affinity) settles to pending_backend.
            lease, snap = await run_case(mode="suspend", defer=False, retire=True)
            assert lease.headers_sent and lease.settlement == SettlementReceipt(False, FORWARD_TIMEOUT)
            assert snap["failures"] == {} and set(snap["pending_backend"]) == {"s"}
        finally:
            release_upstream.set()
            await upstream_server.close()


# ---------------------------------------------------------------------------
# SessionServer pending-backend retry + suspend timeout flow.
# ---------------------------------------------------------------------------

def _session_server(worker_base_url, *, gate, store, timeout=5.0, defer=False):
    server = SessionServer.__new__(SessionServer)
    server.worker_base_url = worker_base_url
    server.request_gate = gate
    server.observation_dir = server.run_id = None
    server.partial_rollout_mode = "suspend"
    server.store = store
    server.tokenizer = Mock()
    server.tokenizer.apply_chat_template.return_value = "rendered prompt"
    server.tokenizer.encode.return_value = [101, 102]
    server.stop_word, server.stop_words = "<eos>", ()
    server.enable_return_routed_experts = False
    server.multimodal_trace_image_token_id = None
    server._lmdeploy_actor = None
    server.request_timeout, server.read_bufsize = timeout, 2**20
    server.defer_forward_timeouts, server._pending_prepared = defer, {}
    return server


class TestSessionServerPendingBackend(unittest.IsolatedAsyncioTestCase):

    async def test_suspend_timeout_reopen_keeps_409_and_healthy_session_200(self):
        store_impl = RolloutTraceStore.__ray_metadata__.modified_class()
        first_started, release_first, upstream_calls = asyncio.Event(), asyncio.Event(), []

        async def upstream_handler(request):
            try:
                payload = json.loads(await request.read())
            except Exception:
                payload = {}
            upstream_calls.append(payload)
            if len(upstream_calls) == 1:
                first_started.set()
                await release_first.wait()
                return web.json_response({}, status=500)
            return web.json_response({
                "id": "upstream-id", "model": "test-model",
                "prompt_token_ids": payload.get("input_ids") or [101, 102],
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"},
                             "finish_reason": "stop", "output_ids": [7],
                             "output_token_logprobs": [[-0.25, 7]], "weight_version_spans": [[4, 1]]}]})

        upstream_app = web.Application()
        upstream_app.router.add_route("*", "/{path:.*}", upstream_handler)
        upstream_server = TestServer(upstream_app)
        await upstream_server.start_server()
        gate = RequestGate(wait_timeout=2)
        server = _session_server(
            str(upstream_server.make_url("")).rstrip("/"), gate=gate,
            store=_AsyncStoreProxy(store_impl), timeout=0.05, defer=True)
        app = web.Application()
        app.router.add_route("*", "/{path:.*}", server._handle_request)
        client = TestClient(TestServer(app))
        await client.start_server()
        try:
            payload = {"model": "test-model", "session_id": "session-0",
                       "messages": [{"role": "user", "content": "hello"}], "max_tokens": 16}
            timed_out = await client.post("/v1/chat/completions", json=payload)
            await asyncio.wait_for(first_started.wait(), timeout=2)
            assert timed_out.status in (500, 504)
            assert set(gate.snapshot()["pending_backend"]) == {"session-0"}
            assert gate.snapshot()["failures"] == {}
            await gate.seal(1, allow_suspended=True)
            await gate.install_version(1, 4)
            await gate.reopen(1)
            assert (await client.post("/v1/chat/completions", json=payload)).status == 409
            with pytest.raises(PendingBackendError):
                await gate.finish_agent_session("session-0", timeout=1)
            healthy = await client.post(
                "/v1/chat/completions", json={**payload, "session_id": "healthy-0"})
            assert healthy.status == 200
            assert gate.snapshot()["failures"] == {} and gate.snapshot()["active"] == []
            assert set(gate.snapshot()["pending_backend"]) == {"session-0"}
            node = next(iter(store_impl.forests["healthy-0"].nodes.values()))
            assert (node.model_step, node.completion_step_spans) == (4, ((4, 1),))
        finally:
            release_first.set()
            await asyncio.sleep(0.01)
            await client.close()
            await upstream_server.close()


# ---------------------------------------------------------------------------
# Spans validation, BUG-5 lower bound and unclaimed R3 cleanup.
# ---------------------------------------------------------------------------

class _CommitTokenizer:
    eos_token = "<eos>"
    all_special_ids = []

    def apply_chat_template(self, messages, **kwargs):
        return "rendered prompt"


def _commit_server():
    committed, discarded = [], []

    class _Store:

        def __init__(self):
            self.commit_turn = SimpleNamespace(remote=self._commit)

        async def _commit(self, session_id, node):
            committed.append((session_id, node))

    async def _discard(key):
        discarded.append(key)

    server = SessionServer.__new__(SessionServer)
    server.tokenizer = _CommitTokenizer()
    server.stop_word, server.stop_words = "<eos>", ()
    server.enable_return_routed_experts = False
    server.multimodal_trace_image_token_id = None
    server._lmdeploy_actor = SimpleNamespace(discard=SimpleNamespace(remote=_discard))
    server.store = _Store()
    server.partial_rollout_mode = "suspend"
    return server, committed, discarded


def _worker_resp(*, output_ids, spans=None, routed=None):
    choice = {"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop",
              "output_ids": output_ids, "output_token_logprobs": [[-0.1, tid] for tid in output_ids]}
    if spans is not None:
        choice["weight_version_spans"] = spans
    if routed is not None:
        choice["routed_experts"] = routed
    return {"id": "upstream", "model": "test-model", "prompt_token_ids": [1, 2], "choices": [choice]}


class TestSessionServerSpansAndR3(unittest.IsolatedAsyncioTestCase):

    def test_completion_step_spans_business_rules_and_bug5_lower_bound(self):
        lease = RequestLease("r", "s", 1, 3)
        assert SessionServer._completion_step_spans((), 2, lease) == ((3, 2),)
        assert SessionServer._completion_step_spans((), 0, lease) == ()
        spans = ((3, 1), (4, 1))
        assert SessionServer._completion_step_spans(spans, 2, lease) == spans
        with pytest.raises(ValueError, match="token count mismatch"):
            SessionServer._completion_step_spans(((3, 2),), 3, lease)
        with pytest.raises(RuntimeError, match="missing weight_version_spans"):
            SessionServer._completion_step_spans((), 2, lease, require_spans=True)
        with pytest.raises(ValueError, match="precedes lease.model_step"):
            SessionServer._completion_step_spans(((0, 2),), 2, lease)

    async def test_on_response_commit_cold_resume_and_bug5_cleanup(self):
        body = {"session_id": "s1", "messages": [{"role": "user", "content": "q"}]}
        server, committed, discarded = _commit_server()
        await server.on_response(
            _worker_resp(output_ids=[21, 22], spans=[[4, 2]]), FMT_OPENAI, body,
            lease=RequestLease("chatcmpl-r", "s1", 1, 0), prepared=_prepared_turn())
        [(_, node)] = committed
        assert (node.model_step, node.completion_step_spans, node.completion_ids) == (4, ((4, 2),), (21, 22))
        assert discarded == []

        server, committed, _ = _commit_server()
        await server.on_response(
            _worker_resp(output_ids=[]), FMT_OPENAI, body,
            lease=RequestLease("chatcmpl-r", "s1", 1, 5), prepared=_prepared_turn())
        [(_, node)] = committed
        assert (node.model_step, node.completion_ids, node.completion_step_spans) == (5, (), ())

        server, committed, _ = _commit_server()
        with pytest.raises(RuntimeError, match="missing weight_version_spans"):
            await server.on_response(
                _worker_resp(output_ids=[21, 22]), FMT_OPENAI, body,
                lease=RequestLease("chatcmpl-r", "s1", 1, 3), prepared=_prepared_turn())
        assert committed == []

        # Cold-start step=0 response finishing before offload legally lacks spans even if
        # on_response runs after RequestGate installed step=1 (must not false-positive fail).
        server, committed, _ = _commit_server()
        gate = RequestGate(wait_timeout=2)
        await gate.seal(1, allow_suspended=True)
        await gate.install_version(1, 1)
        server.request_gate = gate
        await server.on_response(
            _worker_resp(output_ids=[21, 22]), FMT_OPENAI, body,
            lease=RequestLease("chatcmpl-r", "s1", 0, 0), prepared=_prepared_turn())
        [(_, node)] = committed
        assert (node.model_step, node.completion_step_spans) == (0, ((0, 2),))

        # BUG-5: cold-resume spans below lease.model_step fail closed and reclaim keys.
        server, committed, discarded = _commit_server()
        with pytest.raises(ValueError, match="precedes lease.model_step"):
            await server.on_response(
                _worker_resp(output_ids=[21, 22], spans=[[0, 2]], routed=["k1", "k2"]), FMT_OPENAI, body,
                lease=RequestLease("chatcmpl-r", "s1", 1, 3), prepared=_prepared_turn())
        assert committed == [] and sorted(discarded) == ["k1", "k2"]

        server, committed, discarded = _commit_server()
        with pytest.raises(ValueError, match="token count mismatch"):
            await server.on_response(
                _worker_resp(output_ids=[21], spans=[[0, 2]], routed=["k1", "k2"]), FMT_OPENAI, body,
                lease=RequestLease("chatcmpl-r", "s1", 1, 0), prepared=_prepared_turn())
        assert committed == [] and sorted(discarded) == ["k1", "k2"]



@pytest.mark.parametrize("spans,output_ids,error", [
    ([[-1, 1]], [21], RuntimeError),
    ([[2, 1], [1, 1]], [21, 22], RuntimeError),
    ([["bad", 1]], [21], RuntimeError),
    ([[0, 2]], [21], ValueError),
])
def test_on_response_invalid_spans_discards_keys(spans, output_ids, error):
    async def run():
        server, committed, discarded = _commit_server()
        with pytest.raises(error):
            await server.on_response(
                _worker_resp(output_ids=output_ids, spans=spans, routed=["k1", "k2"]), FMT_OPENAI,
                {"session_id": "s1", "messages": [{"role": "user", "content": "q"}]},
                lease=RequestLease("chatcmpl-r", "s1", 1, 0), prepared=_prepared_turn())
        assert committed == [] and sorted(discarded) == ["k1", "k2"]

    asyncio.run(run())


# ---------------------------------------------------------------------------
# Config validation, trainer plumbing and controller suspend flow.
# ---------------------------------------------------------------------------

def test_suspend_config_validation():
    for bad_task in (
        _task_config(False, cls_name="SingleTurnAgentLoopConfig"),
        _task_config(True, cls_name="AgentInSandboxLoopConfig"),
        _task_config(True, cls_name="AgentInLocalhostLoopConfig"),
        _task_config(True, cls_name="TrialAgentLoopConfig", mode="eval"),
    ):
        with pytest.raises(ValueError, match="TrialAgentLoopConfig"):
            trainer_module._validate_cross_weight_update_rollout_config(
                _trainer_cfg([_task_config(True), bad_task]))
    trainer_module._validate_cross_weight_update_rollout_config(_trainer_cfg([_task_config(True)]))
    from xtuner.v1.rl.agent_loop_manager import DisaggAgentLoopManagerConfig
    from xtuner.v1.train.rl_trainer import RLDisaggregatedTrainerConfig

    base = _trainer_cfg([_task_config(True)])
    disagg = RLDisaggregatedTrainerConfig.model_construct(
        agent_loop_manager_cfg=base.agent_loop_manager_cfg, rollout_config=base.rollout_config,
        enable_evaluate=False, enable_initial_evaluate=False, eval_agent_loop_manager_cfg=None,
        load_checkpoint_cfg=base.load_checkpoint_cfg, auto_resume=False, sync_weights_interval=1)
    disagg_manager = _trainer_cfg([_task_config(True)])
    disagg_manager.agent_loop_manager_cfg = DisaggAgentLoopManagerConfig.model_construct(
        tasks=[_task_config(True)])
    for cfg in (disagg, disagg_manager):
        with pytest.raises(ValueError, match="colocated deployment"):
            trainer_module._validate_cross_weight_update_rollout_config(cfg)

    cfg = _trainer_cfg([_task_config(True)])
    cfg.sync_weights_interval = 2
    with pytest.raises(ValueError, match="sync_weights_interval"):
        trainer_module._validate_cross_weight_update_rollout_config(cfg)



@pytest.mark.parametrize("backend,extra", [("vllm", {}), ("sglang", {}), ("lmdeploy", {"lmdeploy_backend": "turbomind"}), ("lmdeploy", {"lmdeploy_backend": "ray"})])
def test_suspend_config_rejects_bad_backend(backend, extra):
    cfg = _trainer_cfg([_task_config(True)])
    cfg.rollout_config.rollout_backend = backend
    cfg.rollout_config.extra_rollout_config = extra
    with pytest.raises(ValueError, match="LMDeploy PyTorch"):
        trainer_module._validate_cross_weight_update_rollout_config(cfg)


@pytest.mark.parametrize("timeout,warned", [(1200, True), (1800, False)])
def test_suspend_config_warns_on_short_timeout(timeout, warned):
    with patch("xtuner.v1.train.rl_trainer.get_logger") as get_logger:
        trainer_module._validate_cross_weight_update_rollout_config(
            _trainer_cfg([_task_config(True)], timeout=timeout))
        assert get_logger.return_value.warning.called is warned


def _trainer(cross_mode="suspend", interval=1, skip_load_weights=False):
    cross = None if cross_mode is None else CrossWeightUpdateRolloutConfig(partial_rollout_mode=cross_mode)
    trainer = RLColocateTrainer.__new__(RLColocateTrainer)
    trainer._rollout_config = SimpleNamespace(
        weight_transport_type="ipc", cross_weight_update_rollout=cross, skip_load_weights=skip_load_weights)
    trainer._sync_weights_interval, trainer._total_train_steps = interval, 10
    trainer._enable_evaluate, trainer._evaluate_step = False, 1
    trainer.logger = MagicMock()
    trainer.rl_health_manager = SimpleNamespace(weight_update_guard=lambda: nullcontext())
    trainer.rollout_controller = SimpleNamespace(
        offload=SimpleNamespace(remote=MagicMock(return_value=None)),
        onload_weights=SimpleNamespace(remote=MagicMock(return_value=None)),
        onload_kvcache=SimpleNamespace(remote=MagicMock(return_value=None)),
        pause_generation=SimpleNamespace(remote=AsyncMock(return_value=None)),
        continue_generation=SimpleNamespace(remote=AsyncMock(return_value=None)))
    trainer.train_controller = SimpleNamespace(offload=MagicMock(), weight_update=MagicMock(), onload=MagicMock())
    trainer._maybe_save_checkpoint, trainer._maybe_save_hf = AsyncMock(), MagicMock()
    return trainer


class TestColocateTrainerModelStep(unittest.TestCase):

    def test_trainer_policy_version_plumbing(self):
        import inspect

        trainer = _trainer()
        with (
            patch("xtuner.v1.train.rl_trainer.ray.get", side_effect=lambda obj, timeout=None: obj),
            patch("xtuner.v1.train.rl_trainer.bind_train_rollout"),
        ):
            for step in (4, 5):
                assert asyncio.run(trainer._sync_weights_and_save(step, {})) is True
                trainer.rollout_controller.onload_kvcache.remote.assert_called_with(policy_version=step)
            for step in (0, 4):
                trainer.rollout_controller.onload_kvcache.remote.reset_mock()
                trainer._sync_weights_from_train_workers(step)
                trainer.rollout_controller.onload_kvcache.remote.assert_called_with(policy_version=step)

        trainer = _trainer(interval=4)
        trainer._cur_step = 5
        trainer._resume_agent_loop_manager = AsyncMock(return_value=5)
        trainer._sync_weights_from_train_workers = MagicMock()
        assert asyncio.run(trainer._initialize_rollout(Path("/tmp/fake-checkpoint"))) == 4
        trainer._sync_weights_from_train_workers.assert_called_once_with(4)
        trainer.rollout_controller.continue_generation.remote.assert_awaited_once_with(model_step=4)

        from xtuner.v1.rl.rollout.lmdeploy import LMDeployWorker
        from xtuner.v1.rl.rollout.sglang import SGLangWorker

        for worker_cls in (SGLangWorker,):
            signature = inspect.signature(worker_cls.onload_kvcache)
            signature.bind(object())
            with pytest.raises(TypeError):
                signature.bind(object(), policy_version=3)
        signature = inspect.signature(LMDeployWorker.onload_kvcache)
        signature.bind(object())
        signature.bind(object(), policy_version=3)
        inspect.signature(LMDeployWorker.offload).bind(object(), mode="suspend")

        non_cross = _trainer(cross_mode=None, interval=4, skip_load_weights=True)
        non_cross._cur_step = 5
        non_cross._resume_agent_loop_manager = AsyncMock(return_value=5)
        with patch("xtuner.v1.train.rl_trainer.ray.get", side_effect=lambda obj, timeout=None: obj):
            assert asyncio.run(non_cross._initialize_rollout(Path("/tmp/fake-checkpoint"))) == 4
        non_cross.rollout_controller.onload_kvcache.remote.assert_called_once_with()
        drain = _trainer(cross_mode="drain", interval=1)
        with (
            patch("xtuner.v1.train.rl_trainer.ray.get", side_effect=lambda obj, timeout=None: obj),
            patch("xtuner.v1.train.rl_trainer.bind_train_rollout"),
        ):
            assert asyncio.run(drain._sync_weights_and_save(4, {})) is True
        drain.rollout_controller.onload_kvcache.remote.assert_called_once_with()


def _remote(value, calls, label):
    class _Remote:
        def remote(self, *args, **kwargs):
            calls.append((label, args, kwargs))
            return value

    return _Remote()


class TestControllerSuspendFlow(unittest.TestCase):

    def _build(self, mode="suspend"):
        calls = []
        server = SimpleNamespace(
            seal_requests=_remote({"pending_backend": {}}, calls, "seal"),
            close_requests=_remote(None, calls, "close"),
            drain_requests=_remote({"pending_backend": {}}, calls, "drain"),
            install_request_version=_remote(None, calls, "install"),
            reopen_requests=_remote(None, calls, "reopen"),
            confirm_offload=_remote(None, calls, "confirm"))
        worker = SimpleNamespace(
            session_url="http://s0",
            actor=SimpleNamespace(
                get_session_server=_remote(server, calls, "get_server"),
                pause_generation=_remote(True, calls, "pause_backend"),
                offload=_remote(None, calls, "offload"),
                onload_weights=_remote(None, calls, "onload_weights"),
                onload_kvcache=_remote(None, calls, "onload_kvcache"),
                continue_generation=_remote(None, calls, "continue_backend")))
        topology = RolloutTopology(engines=(
            RolloutEngine(engine_ranks=(0,), dist_init_addr="addr0",
                          server_processes=(RolloutServerProcess(0, (0,), (0,)),)),))
        registry = RolloutWorkerRegistry(rollout_topology=topology)
        registry.register_started_servers(
            init_results=(RolloutWorkerInitResult(0, worker.session_url, worker.session_url),),
            workers_by_rank=(worker.actor,))
        controller = RolloutController.__new__(RolloutController)
        controller.config = SimpleNamespace(
            cross_weight_update_rollout=CrossWeightUpdateRolloutConfig(
                wait_timeout=10, freeze_timeout=5, drain_timeout=10, partial_rollout_mode=mode),
            health_check_interval_seconds=1, health_check_timeout_seconds=1, health_check_failure_threshold=0)
        controller.registry = registry
        controller.health_manager = SimpleNamespace(
            pause=Mock(), resume=Mock(), wait_recovery_done=lambda timeout: True)
        controller.logger = logging.getLogger(__name__)
        controller._request_state = RolloutRequestState()
        return controller, calls

    def test_suspend_lifecycle_gate_latched_flag_and_abort_on_close(self):
        controller, calls = self._build()
        with patch("xtuner.v1.rl.rollout.controller.ray.get", side_effect=lambda refs, timeout=None: refs):
            controller.pause_generation()
            labels = [label for label, _, _ in calls]
            assert "seal" in labels and "drain" not in labels and "pause_backend" not in labels
            barrier = controller._request_state.barrier
            assert barrier.allow_suspended and barrier.phase == "paused"
            calls.clear()
            controller.offload()
            assert "confirm" not in [label for label, _, _ in calls]
            assert any(label == "offload" and kwargs == {"mode": "suspend"} for label, _, kwargs in calls)
            assert barrier.phase == "offloaded"
            calls.clear()
            with pytest.raises(ValueError, match="onload_weights"):
                controller.onload()
            with pytest.raises(ValueError, match="policy_version"):
                controller.onload_kvcache()
            controller.onload_weights()
            controller.onload_kvcache(policy_version=3)
            assert [c[2] for c in calls if c[0] == "onload_kvcache"] == [{"policy_version": 3}]
            assert barrier.loaded_policy_version == 3
            calls.clear()
            controller.continue_generation(3)
            assert [c[2] for c in calls if c[0] == "install"] == [{}]
            assert [c[2] for c in calls if c[0] == "reopen"] == [{}]
            assert "continue_backend" in [label for label, _, _ in calls]

        controller, calls = self._build()
        with patch("xtuner.v1.rl.rollout.controller.ray.get", side_effect=lambda refs, timeout=None: refs):
            controller.pause_generation()
            controller.offload()
            controller.onload_weights()
            controller.onload_kvcache(policy_version=3)
            calls.clear()
            with pytest.raises(ValueError, match="policy version mismatch"):
                controller.continue_generation(4)
            assert "install" not in [label for label, _, _ in calls]

        controller, calls = self._build(mode="drain")
        with patch("xtuner.v1.rl.rollout.controller.ray.get", side_effect=lambda refs, timeout=None: refs):
            controller.pause_generation()
        labels = [label for label, _, _ in calls]
        assert "drain" in labels and "pause_backend" in labels
        assert [c[2] for c in calls if c[0] == "seal"] == [{}]


@pytest.mark.parametrize("phase", ["paused", "offloaded"])
def test_abort_for_close_broadcasts_in_suspend_phases(phase):
    controller, calls = TestControllerSuspendFlow()._build()
    with patch("xtuner.v1.rl.rollout.controller.ray.get", side_effect=lambda refs, timeout=None: refs):
        controller.pause_generation()
        if phase == "offloaded":
            controller.offload()
        calls.clear()
        controller.abort_for_close()
    labels = [label for label, _, _ in calls]
    assert "close" in labels and "pause_backend" in labels


# ---------------------------------------------------------------------------
# Real cross-repo seam: XTuner SessionServer <-> LMDeploy serving middleware.
# ---------------------------------------------------------------------------

class _LMTokenizer:

    def __init__(self):
        self.model = SimpleNamespace(model="fake-tokenizer")

    def indexes_containing_token(self, word):
        return [9] if word == "</s>" else []

    def decode(self, ids, **kwargs):
        return "".join("" if int(i) == 9 else str(int(i)) for i in ids)

    def detokenize_incrementally(self, ids, state, **kwargs):
        text = self.decode(ids[state.ids_offset:])
        state.ids_offset = len(ids)
        return text, state


class _LMHandle:

    async def async_cancel(self, session_id):
        return None

    async def trim_routed_experts(self, key, num_rows):
        return key


class TestSessionServerLMDeploySeam(unittest.IsolatedAsyncioTestCase):

    async def test_late_request_parks_in_generate_and_resumes_with_spans(self):
        import uvicorn
        from fastapi import APIRouter, FastAPI, Request
        from fastapi.responses import JSONResponse
        from httpx import AsyncClient as HttpxAsyncClient
        try:
            from lmdeploy.messages import EngineOutput, GenerationConfig, ResponseType
            from lmdeploy.serve.core.async_engine import AsyncEngine, PreprocessedRequest
            from lmdeploy.serve.openai.endpoints.management import register as register_management
            from lmdeploy.serve.utils.server_utils import EngineSleepingMiddleware
        except ImportError:
            self.skipTest("lmdeploy is not installed in this environment")
        if not hasattr(ResponseType, "SUSPENDED"):
            self.skipTest("lmdeploy lacks colocate suspend support (InternLM/lmdeploy#5489)")

        route_entered = asyncio.Event()
        frontend = AsyncEngine.__new__(AsyncEngine)
        frontend.model_name, frontend.arch, frontend._has_configured_model_name = "fake-model", None, True
        frontend.tokenizer = _LMTokenizer()
        frontend.num_spec_token = 0
        frontend.request_logger = SimpleNamespace(log_response=lambda *args: None)
        frontend.epoch, frontend.backend = 0, "pytorch"
        frontend.backend_config = SimpleNamespace(
            dp=1, max_batch_size=1, adapters=[], logprobs_mode=None, enable_return_routed_experts=False)
        frontend.is_sleeping, frontend.sleeping_tags, frontend._initial_offload_pending = False, set(), False
        frontend.policy_version, frontend._sleep_mode = None, None
        frontend._resume_event = asyncio.Event()
        frontend._resume_event.set()
        frontend.stop_all_session = AsyncMock()
        frontend.session_mgr = SimpleNamespace(
            remove=lambda session: None, async_abort_all=AsyncMock(), build_request_handle_pool=Mock())

        @asynccontextmanager
        async def safe_run(handle, session=None, **kwargs):
            async def gen():
                yield EngineOutput(ResponseType.SUCCESS, [7])
                yield EngineOutput(ResponseType.FINISH, [9])

            yield gen()

        frontend.safe_run = safe_run
        frontend.engine = SimpleNamespace(
            sleep=AsyncMock(), wakeup=Mock(), get_sleep_error=AsyncMock(return_value=None),
            can_reuse_weight_version=AsyncMock(return_value=True),
            get_health_status=AsyncMock(return_value={"alive": True, "sleeping_tags": []}),
            discard_routed_experts_keys=AsyncMock())
        session_ids = iter(range(1000))

        async def chat_route(raw_request: Request):
            body = await raw_request.json()
            input_ids = list(body.get("input_ids") or [101, 102])
            session = SimpleNamespace(
                session_id=next(session_ids), epoch=None, abort_event=asyncio.Event(),
                _is_disconnected=None, _remove_on_request_exit=False)

            @asynccontextmanager
            async def request_handle(pd_receive=False):
                yield _LMHandle()

            session.request_handle, session.async_abort = request_handle, AsyncMock()
            config = GenerationConfig(
                max_new_tokens=16, return_routed_experts=False, include_stop_str_in_output=True,
                stop_token_ids=[9], stop_words=["</s>"])
            prep = PreprocessedRequest(
                session=session, inputs={"input_ids": input_ids}, input_token_len=len(input_ids),
                gen_config=config, adapter_name=None)
            tokens, spans, finish_reason = [], None, None
            route_entered.set()
            async for out in frontend.generate(prep):
                if out.token_ids:
                    tokens.extend(int(tok) for tok in out.token_ids)
                if out.finish_reason is not None:
                    finish_reason, spans = out.finish_reason, out.weight_version_spans
            return JSONResponse({
                "id": "upstream-id", "model": "test-model", "prompt_token_ids": input_ids,
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"},
                             "finish_reason": finish_reason or "stop", "output_ids": tokens,
                             "output_token_logprobs": [[-0.25, tok] for tok in tokens],
                             "weight_version_spans": spans}]})

        router = APIRouter()
        register_management(router, SimpleNamespace(async_engine=frontend))
        app = FastAPI()
        app.include_router(router)
        app.add_api_route("/v1/chat/completions", chat_route, methods=["POST"])
        app.add_middleware(
            EngineSleepingMiddleware,
            is_sleeping=lambda: frontend.is_sleeping and getattr(frontend, "_sleep_mode", None) != "suspend")
        sock = socket.socket()
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("127.0.0.1", 0))
        sock.listen(128)
        sock.setblocking(False)
        port = sock.getsockname()[1]
        server = uvicorn.Server(uvicorn.Config(
            app=app, host="127.0.0.1", port=port, log_level="warning", lifespan="off"))
        server_task = asyncio.create_task(server.serve(sockets=[sock]))
        for _ in range(500):
            if server.started:
                break
            await asyncio.sleep(0.01)
        assert server.started

        store_impl = RolloutTraceStore.__ray_metadata__.modified_class()
        gate = RequestGate(wait_timeout=5)
        proxy = _session_server(f"http://127.0.0.1:{port}", gate=gate, store=_AsyncStoreProxy(store_impl),
                                timeout=10.0)
        proxy.supports_routed_experts_start_len = False
        proxy_app = web.Application()
        proxy_app.router.add_route("*", "/{path:.*}", proxy._handle_request)
        proxy_client = TestClient(TestServer(proxy_app))
        await proxy_client.start_server()
        await gate.seal(1)
        await gate.install_version(1, 0)
        await gate.reopen(1)
        try:
            async with HttpxAsyncClient() as http:
                response = await http.post(f"http://127.0.0.1:{port}/sleep?level=2&mode=suspend", json={})
                assert response.status_code == 200
                assert (frontend.is_sleeping, frontend._sleep_mode, frontend.policy_version) == (
                    True, "suspend", 0)
                assert not frontend._resume_event.is_set()
                payload = {"model": "test-model", "session_id": "session-0",
                           "messages": [{"role": "user", "content": "hello"}], "max_tokens": 16}
                client_task = asyncio.create_task(proxy_client.post("/v1/chat/completions", json=payload))
                await asyncio.wait_for(route_entered.wait(), timeout=2)
                await asyncio.sleep(0.02)
                assert not client_task.done()
                snapshot = await gate.seal(2, allow_suspended=True)
                assert snapshot["failures"] == {} and snapshot["active"]
                response = await http.post(f"http://127.0.0.1:{port}/wakeup?policy_version=4", json={})
                assert response.status_code == 200 and frontend.policy_version == 4
                assert frontend._sleep_mode is None
                await gate.install_version(2, 4)
                await gate.reopen(2)
            response = await asyncio.wait_for(client_task, timeout=5)
            assert response.status == 200 and (await response.json())["id"].startswith("chatcmpl-")
            snapshot = gate.snapshot()
            assert (snapshot["failures"], snapshot["active"], snapshot["pending_backend"]) == ({}, [], {})
            assert store_impl.list_sessions() == ["session-0"]
            node = next(iter(store_impl.forests["session-0"].nodes.values()))
            assert (node.model_step, node.completion_step_spans, list(node.completion_ids)) == (
                4, ((4, 2),), [7, 9])
            async with HttpxAsyncClient() as http:
                response = await http.post(f"http://127.0.0.1:{port}/sleep?level=2&mode=cancel", json={})
                assert response.status_code == 200
            response = await proxy_client.post("/v1/chat/completions", json={
                "model": "test-model", "session_id": "session-cancel",
                "messages": [{"role": "user", "content": "hello"}], "max_tokens": 16})
            assert response.status == 503 and gate.snapshot()["failures"]
            await gate.seal(3)
            with pytest.raises(RuntimeError, match="Unsettled requests"):
                await gate.drain(1)
        finally:
            await proxy_client.close()
            server.should_exit = True
            await asyncio.wait_for(server_task, timeout=5)
