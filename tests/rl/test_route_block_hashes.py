"""Block-64 R3 route digests: rollout attachment, multi-turn export and tree packing."""

from __future__ import annotations

import asyncio
import hashlib
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, Mock, patch

import httpx
import numpy as np
import pytest

from xtuner.v1.data_proto.rl_data import RolloutState, SampleParams, Status
from xtuner.v1.rl.rollout import session_server as session_server_module
from xtuner.v1.rl.rollout.session_server import SessionServer
from xtuner.v1.rl.rollout.trace_store import RolloutTraceStore
from xtuner.v1.rl.rollout.utils import (
    PartialRolloutHandler,
    compute_route_block_hashes,
    extend_route_block_hashes,
)
from xtuner.v1.rl.rollout.worker import RolloutWorker
from xtuner.v1.rl.trainer.controller import TrainingController
from xtuner.v1.rl.trainer.pack import RLDataPacker, TreePackSample


def _reference_block_hashes(routes: np.ndarray, block_size: int = 64) -> tuple[tuple[int, int], ...]:
    canonical = routes.astype(np.uint16)
    blocks = []
    for start in range(0, canonical.shape[0], block_size):
        block = canonical[start : start + block_size]
        digest = hashlib.blake2b(np.ascontiguousarray(block).tobytes(), digest_size=8).digest()
        blocks.append((int(block.shape[0]), int.from_bytes(digest, "little")))
    return tuple(blocks)


class TestRouteBlockHashHelper:
    def test_canonical_dtypes_and_partition(self):
        rng = np.random.default_rng(7)
        routes = rng.integers(0, 8, size=(137, 2, 2), dtype=np.uint16)
        expected = _reference_block_hashes(routes)
        assert compute_route_block_hashes(routes) == expected
        assert compute_route_block_hashes(routes.astype(np.uint8)) == expected
        assert compute_route_block_hashes(routes.astype(np.int64)) == expected
        assert sum(length for length, _ in expected) == 137
        assert [length for length, _ in expected] == [64, 64, 9]

    def test_global_row_offset_partition(self):
        routes = np.arange(40 * 4, dtype=np.uint16).reshape(40, 2, 2)
        hashes = compute_route_block_hashes(routes, global_row_offset=50)
        reference = _reference_block_hashes(routes[:14])[0], _reference_block_hashes(routes[14:])
        assert [length for length, _ in hashes] == [14, 26]
        assert hashes[0] == reference[0]
        assert hashes[1][0] == 26 and hashes[1][1] == _reference_block_hashes(routes[14:])[0][1]

    def test_streaming_chunks_match_full_array(self):
        rng = np.random.default_rng(11)
        routes = rng.integers(0, 8, size=(150, 2, 2), dtype=np.uint16)
        expected = compute_route_block_hashes(routes)
        cuts = (0, 1, 70, 100, 149, 150)
        pending_bytes = b""
        pending_rows = 0
        pending_hash: int | None = None
        emitted: list[tuple[int, int]] = []
        for start, end in zip(cuts[:-1], cuts[1:]):
            result = extend_route_block_hashes(pending_bytes, pending_rows, routes[start:end])
            assert result is not None
            blocks, pending_bytes, pending_rows, pending_hash = result
            emitted.extend(blocks)
        if pending_rows:
            assert pending_hash is not None
            emitted.append((pending_rows, pending_hash))
        assert tuple(emitted) == expected

    def test_large_signed_routes_abort_streaming_digest(self):
        routes = np.array([[[65536, 0], [1, 2]]], dtype=np.int64)
        assert extend_route_block_hashes(b"", 0, routes) is None


class TestRolloutRouteDigestAttachment:
    @staticmethod
    def _worker() -> RolloutWorker:
        worker = RolloutWorker.__new__(RolloutWorker)
        worker.enable_return_routed_experts = True
        worker.supports_routed_experts_start_len = False
        worker.enable_partial_rollout = False
        worker.receive_abort_request = MagicMock()
        worker.receive_abort_request.is_set.return_value = False
        worker.logger = MagicMock()
        worker._decode_routed_experts = AsyncMock()
        return worker

    def test_single_ref_rollout_state_gets_block_hashes_before_put(self):
        worker = self._worker()
        state = RolloutState(
            message=[],
            prompt_ids=[1, 2],
            tokens=[1, 2],
            sample_params=SampleParams(max_tokens=8, return_token_ids=True, return_logprob=True),
        )
        routes = (np.arange(8, dtype=np.uint16).reshape(2, 2, 2) % 4).astype(np.uint16)
        worker._decode_routed_experts.return_value = routes
        body = httpx.Response(
            200,
            json={
                "text": "text",
                "output_ids": [3],
                "meta_info": {
                    "finish_reason": {"type": "stop"},
                    "prompt_tokens": 2,
                    "completion_tokens": 1,
                    "output_token_logprobs": [[-0.1, 3]],
                    "routed_experts": "store-key",
                },
            },
        )
        with patch("xtuner.v1.rl.rollout.worker.ray.put", side_effect=lambda value: SimpleNamespace(value=value)):
            out = asyncio.run(worker._safe_handle_response(state, body))
        assert out.status == Status.COMPLETED
        assert out.route_block_hashes == compute_route_block_hashes(routes)
        assert out.route_block_hashes == _reference_block_hashes(routes)

    def test_partial_postprocess_attaches_merged_block_hashes(self):
        class FakeObjectRef:
            def __init__(self, value):
                self.value = value

            def __await__(self):
                async def resolve():
                    return self.value

                return resolve().__await__()

        history = FakeObjectRef((np.arange(8, dtype=np.uint16).reshape(2, 2, 2) % 4).tolist())
        current = FakeObjectRef((np.arange(12, dtype=np.uint16).reshape(3, 2, 2) % 4).tolist())
        concat_ref = FakeObjectRef(None)
        state = RolloutState(
            message=[],
            response="old",
            response_ids=[1, 2],
            logprobs=[0.1, 0.2],
            routed_experts=history,
            status=Status.ABORTED,
        )
        with (
            patch("xtuner.v1.rl.rollout.utils.RayObjectRef", FakeObjectRef),
            patch("xtuner.v1.rl.rollout.utils.ray.put", return_value=concat_ref) as ray_put,
            patch("xtuner.v1.rl.rollout.utils.free_object_refs"),
        ):
            out = asyncio.run(
                PartialRolloutHandler().postprocess(
                    state,
                    response="new",
                    response_ids=[3],
                    logprobs=[0.3],
                    routed_experts=current,
                    finish_reason="abort",
                    status=Status.ABORTED,
                    prompt_tokens=3,
                    completion_tokens=1,
                )
            )
        merged = np.asarray(ray_put.call_args.args[0])
        assert out.routed_experts is concat_ref
        assert out.route_block_hashes == compute_route_block_hashes(merged)


class _StoreProxy:
    def __init__(self, impl) -> None:
        self._impl = impl

    def __getattr__(self, name: str):
        fn = getattr(self._impl, name)

        async def _remote(*args, **kwargs):
            return fn(*args, **kwargs)

        return SimpleNamespace(remote=_remote)


class TestSessionServerRouteDigest:
    def test_multiturn_session_digest_matches_aligned_rows(self):
        for incremental in (True, False):
            server = SessionServer.__new__(SessionServer)
            server.enable_return_routed_experts = True
            server.supports_routed_experts_start_len = incremental
            server.stop_word = "<eos>"
            server.tokenizer = Mock()

            def apply_chat_template(messages, *args, **kw):
                if kw.get("add_generation_prompt"):
                    return "prefixdelta" if len(messages) > 1 else "prefix"
                return "prefixdelta" + "".join(
                    message.get("content", "") for message in messages if message.get("role") == "assistant"
                )

            server.tokenizer.apply_chat_template.side_effect = apply_chat_template
            enc_map = {"prefix": list(range(11, 51)), "prefixdelta": list(range(11, 81))}
            server.tokenizer.encode.side_effect = lambda text, *a, **kw: enc_map.get(text, [90, 91])
            store = RolloutTraceStore.__ray_metadata__.modified_class()
            server.store = _StoreProxy(store)

            request1 = {"session_id": "s", "messages": [{"role": "user", "content": "hello"}], "max_tokens": 16}
            payload1 = asyncio.run(server.on_request(request1, session_server_module.FMT_OPENAI))
            total1 = len(payload1["input_ids"]) + 2
            raw1 = (np.arange((total1 - 1) * 4, dtype=np.uint16).reshape(-1, 2, 2) % 8).astype(np.uint16)
            server._decode_routed_experts = AsyncMock(return_value=raw1)
            response1 = {
                "choices": [
                    {
                        "message": {"role": "assistant", "content": "answer1"},
                        "finish_reason": "stop",
                        "output_ids": [16, 17],
                        "output_token_logprobs": [[-0.1, 16], [-0.2, 17]],
                        "routed_experts": "k1",
                    }
                ]
            }
            with patch.object(session_server_module.ray, "put", side_effect=lambda x: x):
                asyncio.run(
                    server.on_response(
                        response1,
                        session_server_module.FMT_OPENAI,
                        request1,
                        routed_experts_start_len=payload1.get("routed_experts_start_len", 0),
                        lease=None,
                    )
                )

            messages2 = [
                {"role": "user", "content": "hello"},
                {"role": "assistant", "content": "answer1"},
                {"role": "user", "content": "again"},
            ]
            request2 = {"session_id": "s", "messages": messages2, "max_tokens": 16}
            payload2 = asyncio.run(server.on_request(request2, session_server_module.FMT_OPENAI))
            start = payload2.get("routed_experts_start_len", 0)
            total2 = len(payload2["input_ids"]) + 2
            raw2 = (np.arange((total2 - 1) * 4, dtype=np.uint16).reshape(-1, 2, 2) % 8).astype(np.uint16)
            server._decode_routed_experts = AsyncMock(return_value=raw2[start:])
            response2 = {
                "choices": [
                    {
                        "message": {"role": "assistant", "content": "answer2"},
                        "finish_reason": "stop",
                        "output_ids": [18, 19],
                        "output_token_logprobs": [[-0.1, 18], [-0.2, 19]],
                        "routed_experts": "k2",
                    }
                ]
            }
            with patch.object(session_server_module.ray, "put", side_effect=lambda x: x):
                asyncio.run(
                    server.on_response(
                        response2,
                        session_server_module.FMT_OPENAI,
                        request2,
                        routed_experts_start_len=start,
                        lease=None,
                    )
                )

            trace = store.export_partial_training_trace("s")
            aligned_parts = []
            for position, chunk in enumerate(trace["routed_experts"]):
                arr = np.asarray(chunk).reshape(-1, 2, 2)
                if position == 0:
                    arr = arr[1:]
                aligned_parts.append(arr)
            aligned = np.concatenate(aligned_parts, axis=0)
            expected = compute_route_block_hashes(aligned)
            assert trace["route_block_hashes"] == expected
            assert sum(length for length, _ in trace["route_block_hashes"]) == len(trace["input_ids"]) - 1
            assert trace["route_block_hashes"] == _reference_block_hashes(aligned)


class TestControllerRouteDigestPacking:
    def test_digest_unlocks_tree_capacity_while_unchecked_keeps_linear_bound(self):
        prompt = [3] * 80
        response_a = list(range(10))
        response_b = list(range(30, 40))
        tokens_a = prompt + response_a
        tokens_b = prompt + response_b
        labels_a = [-100] * 80 + response_a
        labels_b = [-100] * 80 + response_b
        rng = np.random.default_rng(5)
        routes = rng.integers(0, 8, size=(len(tokens_a) - 1, 2, 2), dtype=np.uint16)
        hashes = compute_route_block_hashes(routes)

        key_to_neg: dict[tuple[str, int, int, int], int] = {}
        match_a, digest_a = TrainingController._fold_route_digest(tokens_a, hashes, key_to_neg)
        match_b, digest_b = TrainingController._fold_route_digest(tokens_b, hashes, key_to_neg)
        assert digest_a and digest_b
        assert match_a[0] == match_b[0] < 0
        samples = [
            TreePackSample(tuple(tokens_a), tuple(labels_a), 0, True, match_a, digest_a),
            TreePackSample(tuple(tokens_b), tuple(labels_b), 0, True, match_b, digest_b),
        ]
        packer = RLDataPacker(128, 1, 1, 1, pack_strategy="tree")
        plan = packer.plan([len(tokens_a) - 1, len(tokens_b) - 1], tree_samples=samples)
        assert plan.metrics["tree_pack_count"] == 1.0
        assert plan.metrics["tree_packed_tokens"] < len(tokens_a) - 1 + len(tokens_b) - 1

        unchecked = [
            TreePackSample(tuple(tokens_a), tuple(labels_a), 0, True),
            TreePackSample(tuple(tokens_b), tuple(labels_b), 0, True),
        ]
        plan_unchecked = packer.plan([89, 89], tree_samples=unchecked)
        assert plan_unchecked.metrics["tree_pack_count"] == 2.0

    def test_fold_rejects_mismatched_digest_lengths(self):
        with pytest.raises(ValueError, match="Invalid route_block_hashes"):
            TrainingController._fold_route_digest([1, 2, 3], ((4, 7),), {})
        with pytest.raises(ValueError, match="Invalid route_block_hashes"):
            TrainingController._fold_route_digest([1, 2, 3], (), {})


class TestIncrementalRouteDigest:
    @pytest.mark.parametrize("history_len, suffix_len", [(1, 1), (63, 1), (64, 1), (70, 100), (128, 64), (70, 0)])
    def test_partial_postprocess_extends_history_digest_bit_exact(self, history_len: int, suffix_len: int) -> None:
        rng = np.random.default_rng(history_len * 1000 + suffix_len)
        history = rng.integers(0, 8, size=(history_len, 2, 2), dtype=np.uint16)
        suffix = rng.integers(0, 8, size=(suffix_len, 2, 2), dtype=np.uint16)
        history_hashes = compute_route_block_hashes(history)
        merged = np.concatenate([history, suffix], axis=0)
        expected = _reference_block_hashes(merged)
        state = RolloutState(
            message=[],
            response="old",
            response_ids=[1, 2],
            logprobs=[0.1, 0.2],
            routed_experts=history,
            route_block_hashes=history_hashes,
            status=Status.ABORTED,
        )
        with (
            patch("xtuner.v1.rl.rollout.utils.ray.put", side_effect=lambda value: value),
            patch(
                "xtuner.v1.rl.rollout.utils.compute_route_block_hashes",
                side_effect=AssertionError("full-prefix rehash must not run"),
            ),
        ):
            out = asyncio.run(
                PartialRolloutHandler().postprocess(
                    state,
                    response="new",
                    response_ids=[3],
                    logprobs=[0.3],
                    routed_experts=suffix,
                    finish_reason="abort",
                    status=Status.ABORTED,
                    prompt_tokens=history_len + 1,
                    completion_tokens=suffix_len,
                    routed_experts_start_len=history_len,
                )
            )
        assert np.array_equal(out.routed_experts, merged)
        assert out.route_block_hashes == expected

    @pytest.mark.parametrize("history_len, suffix_len", [(70, 100), (64, 64), (7, 1)])
    def test_merge_incremental_extends_history_digest_bit_exact(self, history_len: int, suffix_len: int) -> None:
        from xtuner.v1.rl.rollout.utils import _merge_incremental_routed_experts_with_hashes

        rng = np.random.default_rng(history_len * 2000 + suffix_len)
        history = rng.integers(0, 8, size=(history_len, 2, 2), dtype=np.uint16)
        suffix = rng.integers(0, 8, size=(suffix_len, 2, 2), dtype=np.uint16)
        history_hashes = compute_route_block_hashes(history)
        merged_ref = np.concatenate([history, suffix], axis=0)
        expected = _reference_block_hashes(merged_ref)
        with (
            patch("xtuner.v1.rl.rollout.utils.ray.put", side_effect=lambda value: value),
            patch(
                "xtuner.v1.rl.rollout.utils.compute_route_block_hashes",
                side_effect=AssertionError("full-prefix rehash must not run"),
            ),
        ):
            merged, hashes = asyncio.run(
                _merge_incremental_routed_experts_with_hashes(
                    history,
                    suffix,
                    start_len=history_len,
                    total_len=history_len + suffix_len,
                    history_hashes=history_hashes,
                )
            )
        assert np.array_equal(merged, merged_ref)
        assert hashes == expected

    def test_chained_incremental_extension_matches_full_digest(self) -> None:
        from xtuner.v1.rl.rollout.utils import _extend_history_route_block_hashes

        rng = np.random.default_rng(99)
        first = rng.integers(0, 8, size=(70, 2, 2), dtype=np.uint16)
        second = rng.integers(0, 8, size=(30, 2, 2), dtype=np.uint16)
        third = rng.integers(0, 8, size=(100, 2, 2), dtype=np.uint16)
        combined = np.concatenate([first, second], axis=0)
        hashes = _extend_history_route_block_hashes(first, second, compute_route_block_hashes(first))
        assert hashes == _reference_block_hashes(combined)
        hashes = _extend_history_route_block_hashes(combined, third, hashes)
        assert hashes == _reference_block_hashes(np.concatenate([combined, third], axis=0))


class TestAsyncRouteHashOffload:
    def test_worker_offloads_full_route_hash_to_thread(self) -> None:
        import time

        from xtuner.v1.rl.rollout import worker as worker_module

        worker = RolloutWorker.__new__(RolloutWorker)
        worker.enable_return_routed_experts = True
        worker.supports_routed_experts_start_len = False
        worker.enable_partial_rollout = False
        worker.receive_abort_request = MagicMock()
        worker.receive_abort_request.is_set.return_value = False
        worker.logger = MagicMock()
        worker._decode_routed_experts = AsyncMock()
        routes = (np.arange(8, dtype=np.uint16).reshape(2, 2, 2) % 4).astype(np.uint16)
        worker._decode_routed_experts.return_value = routes
        state = RolloutState(
            message=[],
            prompt_ids=[1, 2],
            tokens=[1, 2],
            sample_params=SampleParams(max_tokens=8, return_token_ids=True, return_logprob=True),
        )
        body = httpx.Response(
            200,
            json={
                "text": "text",
                "output_ids": [3],
                "meta_info": {
                    "finish_reason": {"type": "stop"},
                    "prompt_tokens": 2,
                    "completion_tokens": 1,
                    "output_token_logprobs": [[-0.1, 3]],
                    "routed_experts": "store-key",
                },
            },
        )
        order: list[str] = []
        original_hash = compute_route_block_hashes

        def slow_hash(value: np.ndarray) -> tuple[tuple[int, int], ...]:
            time.sleep(0.1)
            order.append("hash_done")
            return original_hash(value)

        async def run() -> RolloutState:
            async def ticker() -> None:
                await asyncio.sleep(0.01)
                order.append("tick")

            tick_task = asyncio.create_task(ticker())
            with (
                patch.object(worker_module, "compute_route_block_hashes", new=slow_hash),
                patch("xtuner.v1.rl.rollout.worker.ray.put", side_effect=lambda value: value),
            ):
                out = await worker._safe_handle_response(state, body)
            await tick_task
            return out

        out = asyncio.run(run())
        assert out.status == Status.COMPLETED
        assert order == ["tick", "hash_done"]
        assert out.route_block_hashes == original_hash(routes)
