from __future__ import annotations

import asyncio
import json
import os
import shutil
import socket
import subprocess
import time
import unittest
from dataclasses import dataclass
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import numpy as np
import ray
from tokenizers import Tokenizer
from tokenizers.models import WordLevel

from transformers import PreTrainedTokenizerFast
from xtuner.v1.data_proto.payload_ref import PayloadRef
from xtuner.v1.data_proto.rl_data import (
    RolloutState,
    SampleParams,
    Status,
    TeacherTargets,
    free_rollout_state_refs,
    validate_train_group,
)
from xtuner.v1.rl.replay_buffer import (
    FIFOReplayPolicy,
    NaiveStorage,
    ReplayBuffer,
    SerializedPayloadRef,
    _restore_nested_objectrefs,
    _snapshot_nested_objectrefs,
)
from xtuner.v1.rl.rollout import session_server as session_server_module
from xtuner.v1.rl.rollout.session_server import SessionServer
from xtuner.v1.rl.rollout.storage import (
    LocalPayloadLeaseManager,
    MooncakePayloadStore,
    MooncakeStoreConfig,
    PayloadLeaseManagerActor,
    PayloadStoreConfig,
    RayPayloadStore,
    configure_lease_manager,
    create_payload_store,
    externalize_rollout_state_trajectory,
    get_configured_store_config,
    get_existing_lease_manager,
    get_local_lease_manager,
    hydrate_rollout_state_trajectory,
    release_payload_owner,
    retain_payload_lease,
    shutdown_lease_manager,
)
from xtuner.v1.rl.rollout.trace_store import (
    TokenizedSegment,
    Trie,
)
from xtuner.v1.rl.rollout.utils import PartialRolloutHandler


@dataclass
class _FakeFieldSchema:
    codec: str
    nullable: bool
    metadata: dict


class _FakeReplicateConfig:
    def __init__(self) -> None:
        self.replica_num = 1


class _FakeDistributedStore:
    def __init__(self) -> None:
        self.setup_configs: list[dict] = []
        self.setup_error: int = 0
        self.closed = False
        self.swept_patterns: list[tuple[str, bool]] = []
        self.objects: dict[str, dict] = {}

    def setup(self, cfg: dict) -> int:
        self.setup_configs.append(cfg)
        return self.setup_error

    def remove_by_regex(self, pattern: str, force: bool) -> int:
        self.swept_patterns.append((pattern, force))
        import re

        regex = re.compile(pattern)
        keys = [k for k in list(self.objects) if regex.search(k)]
        for k in keys:
            del self.objects[k]
        return len(keys)

    def close(self) -> None:
        self.closed = True


class _FakeBundleTransfer:
    def __init__(self, fake_store: _FakeDistributedStore, *, key_prefix: str = "xtuner-payload") -> None:
        self.fake_store = fake_store
        self.key_prefix = key_prefix
        self._counter = 0
        self.put_calls: list[dict] = []
        self.get_calls: list[str] = []
        self.released_results: list[dict] = []
        self.deleted_keys: list[str] = []
        self.fail_put_errors: list[Exception] = []
        self.fail_get_errors: list[Exception] = []

    def put(self, value: dict, *, type: str, namespace: str, chunk_bytes=None, config=None, field_schemas=None):
        if self.fail_put_errors:
            raise self.fail_put_errors.pop(0)
        self._counter += 1
        key = f"{self.key_prefix}/obj-{self._counter}"
        copied = {}
        for field_name, arr in value.items():
            if hasattr(arr, "detach"):
                arr_np = arr.detach().cpu().numpy().copy()
                assert arr_np.flags["C_CONTIGUOUS"]
                copied[field_name] = arr_np
            else:
                assert arr.flags["C_CONTIGUOUS"]
                copied[field_name] = arr.copy()
        self.fake_store.objects[key] = copied
        self.put_calls.append(
            {
                "key": key,
                "type": type,
                "namespace": namespace,
                "chunk_bytes": chunk_bytes,
                "config": config,
                "field_schemas": field_schemas,
            }
        )
        return {"bundle_key": key}

    def get(self, remote_ref: dict, *, type: str) -> dict:
        if self.fail_get_errors:
            raise self.fail_get_errors.pop(0)
        key = remote_ref["bundle_key"]
        self.get_calls.append(key)
        # Return mutable buffers that get wiped by release_result to catch aliasing bugs.
        return {field_name: arr.copy() for field_name, arr in self.fake_store.objects[key].items()}

    def release_result(self, result: dict) -> None:
        self.released_results.append(result)
        for arr in result.values():
            if isinstance(arr, np.ndarray):
                arr.fill(99)

    def cleanup_dataproto(self, remote_ref: dict) -> None:
        key = remote_ref["bundle_key"]
        self.deleted_keys.append(key)
        self.fake_store.objects.pop(key, None)


def _make_fake_mooncake_store(
    *,
    replica_num: int = 1,
    run_id: str | None = "run-123",
) -> tuple[MooncakePayloadStore, _FakeDistributedStore, _FakeBundleTransfer]:
    fake_dist = _FakeDistributedStore()
    cfg = MooncakeStoreConfig(
        master_server_address="127.0.0.1:50051",
        metadata_server="127.0.0.1:50050",
        protocol="tcp",
        global_segment_size="64mb",
        local_buffer_size="16mb",
        replica_num=replica_num,
        key_prefix="xtuner-payload",
        run_id=run_id,
        retry_total_seconds=1.0,
    )
    transfer = _FakeBundleTransfer(fake_dist, key_prefix=cfg.run_key_prefix())
    store = MooncakePayloadStore(
        cfg,
        store=fake_dist,
        transfer=transfer,
        field_schema_cls=_FakeFieldSchema,
        replicate_config_cls=_FakeReplicateConfig,
        export_ref_fn=lambda ref: dict(ref),
        import_ref_fn=lambda payload: dict(payload),
        release_result_fn=transfer.release_result,
    )
    return store, fake_dist, transfer


def _dummy_tokenizer() -> PreTrainedTokenizerFast:
    return PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(WordLevel({"[UNK]": 0, "a": 1, "b": 2}, unk_token="[UNK]")),
        chat_template=(
            "{% for message in messages %}{{ message['role'] }}:{{ message['content'] }}<eos>{% endfor %}"
            "{% if add_generation_prompt %}assistant:{% endif %}"
        ),
    )


class TestMooncakePayloadStore(unittest.TestCase):
    def test_config_setup_and_env_resolution(self) -> None:
        cfg = MooncakeStoreConfig(
            master_server_address="10.0.0.1:50051",
            metadata_server="10.0.0.1:50050",
            protocol="rdma",
            device_name="mlx5_0",
            local_hostname="10.0.0.2",
            global_segment_size="2gb",
            local_buffer_size="512mb",
            run_id="abc123",
        )
        self.assertEqual(cfg.run_key_prefix(), "xtuner-payload/abc123")
        writer_cfg = cfg.to_mooncake_setup_config(contribute_segment=True)
        self.assertEqual(writer_cfg["master_server_addr"], "10.0.0.1:50051")
        self.assertEqual(writer_cfg["rdma_devices"], "mlx5_0")
        self.assertEqual(writer_cfg["global_segment_size"], 2 * 1024**3)
        self.assertEqual(writer_cfg["local_buffer_size"], 512 * 1024**2)

        reader_cfg = cfg.to_mooncake_setup_config(contribute_segment=False, zero_local_buffer=True)
        self.assertEqual(reader_cfg["global_segment_size"], 0)
        self.assertEqual(reader_cfg["local_buffer_size"], 0)

        default_ray = create_payload_store(PayloadStoreConfig(backend="ray"))
        self.assertIsInstance(default_ray, RayPayloadStore)

        env_overrides = {
            "XTUNER_PAYLOAD_STORE_BACKEND": "mooncake",
            "XTUNER_OFFLOAD_MULTIMODAL": "0",
            "XTUNER_OFFLOAD_TRAJECTORY": "false",
            "MOONCAKE_MASTER": "10.9.8.7:50051",
            "MOONCAKE_PROTOCOL": "rdma",
            "MOONCAKE_DEVICE": "mlx5_2",
            "MOONCAKE_LOCAL_HOSTNAME": "10.9.8.9",
            "MOONCAKE_GLOBAL_SEGMENT_SIZE": "8gb",
            "MOONCAKE_LOCAL_BUFFER_SIZE": "16gb",
            "MOONCAKE_CHUNK_BYTES": "64mb",
            "MOONCAKE_REPLICA_NUM": "2",
            "MOONCAKE_KEY_PREFIX": "custom-pfx",
        }
        with patch.dict(os.environ, env_overrides, clear=False):
            env_store_cfg = PayloadStoreConfig()
            self.assertEqual(env_store_cfg.backend, "mooncake")
            self.assertFalse(env_store_cfg.offload_multimodal)
            self.assertFalse(env_store_cfg.offload_trajectory)
            self.assertEqual(env_store_cfg.mooncake.master_server_address, "10.9.8.7:50051")
            self.assertEqual(env_store_cfg.mooncake.protocol, "rdma")
            self.assertEqual(env_store_cfg.mooncake.replica_num, 2)
            self.assertEqual(env_store_cfg.mooncake.chunk_bytes, 64 * 1024**2)
            self.assertEqual(env_store_cfg.mooncake.key_prefix, "custom-pfx")
            # Node-local settings remain unset on the serialized model and resolve lazily per worker node.
            self.assertEqual(env_store_cfg.mooncake.device_name, "")
            self.assertIsNone(env_store_cfg.mooncake.local_hostname)
            setup_from_env = env_store_cfg.mooncake.to_mooncake_setup_config(contribute_segment=True)
            self.assertEqual(setup_from_env["rdma_devices"], "mlx5_2")
            self.assertEqual(setup_from_env["local_hostname"], "10.9.8.9")
            self.assertEqual(setup_from_env["global_segment_size"], 8 * 1024**3)
            self.assertEqual(setup_from_env["local_buffer_size"], 16 * 1024**3)

            # Explicit Python kwargs take precedence over environment variables, and model_copy preserves deleter caps.
            explicit_cfg = PayloadStoreConfig(
                backend="ray",
                offload_multimodal=True,
                mooncake=MooncakeStoreConfig(protocol="tcp", local_buffer_size="256mb"),
            )
            self.assertEqual(explicit_cfg.backend, "ray")
            self.assertTrue(explicit_cfg.offload_multimodal)
            self.assertEqual(explicit_cfg.mooncake.protocol, "tcp")
            self.assertEqual(
                explicit_cfg.mooncake.to_mooncake_setup_config(contribute_segment=False)["local_buffer_size"],
                256 * 1024**2,
            )
            capped = env_store_cfg.mooncake.model_copy(update={"local_buffer_size": 64 * 1024**2})
            self.assertEqual(
                capped.to_mooncake_setup_config(contribute_segment=False)["local_buffer_size"], 64 * 1024**2
            )

    def test_put_get_copies_before_release_and_sweeps(self) -> None:
        store, fake_dist, transfer = _make_fake_mooncake_store()
        non_contig = np.arange(24, dtype=np.uint16).reshape(3, 2, 4)[:, ::-1, :]
        assert not non_contig.flags["C_CONTIGUOUS"]

        ref = store.put(non_contig, key="s1/r1/resp", session_id="s1", request_id="r1")
        self.assertIsInstance(ref, PayloadRef)
        self.assertEqual(ref.kind, "routed_experts")
        self.assertEqual(ref.backend, "mooncake")
        self.assertEqual(ref.dtype, "uint16")
        self.assertEqual(ref.shape, (3, 2, 4))
        self.assertEqual(ref.nbytes, non_contig.nbytes)
        self.assertIsNone(transfer.put_calls[0]["field_schemas"])
        with self.assertRaises(ValueError):
            PayloadRef(backend="mooncake", kind="routed_experts", payload={})

        fetched = store.get(ref)
        # release_result filled the temporary transfer buffer with 99; fetched must remain untouched.
        self.assertEqual(len(transfer.released_results), 1)
        np.testing.assert_array_equal(fetched, non_contig)

        # Keep another object under the same prefix to test sweep().
        ref2 = store.put(np.ones((2, 2, 2), dtype=np.uint16), key="s1/r2/resp")
        store.release(ref)
        self.assertNotIn(ref.payload["bundle_key"], fake_dist.objects)
        self.assertIn(ref2.payload["bundle_key"], fake_dist.objects)

        removed = store.sweep()
        self.assertEqual(removed, 1)
        self.assertEqual(fake_dist.objects, {})
        store.close()
        self.assertTrue(fake_dist.closed)

    def test_retry_only_when_replica_num_gt_1(self) -> None:
        store_r2, _, transfer_r2 = _make_fake_mooncake_store(replica_num=2)
        transfer_r2.fail_put_errors = [RuntimeError("put failed for k: -800")]
        ref = store_r2.put(np.zeros((2, 1, 2), dtype=np.uint16))
        self.assertEqual(transfer_r2.put_calls[0]["config"].replica_num, 2)

        transfer_r2.fail_get_errors = [
            RuntimeError("get_into_ranges failed for k: got -703"),
            json.JSONDecodeError("empty", "", 0),
        ]
        arr = store_r2.get(ref)
        self.assertEqual(arr.shape, (2, 1, 2))

        store_r1, _, transfer_r1 = _make_fake_mooncake_store(replica_num=1)
        transfer_r1.fail_put_errors = [RuntimeError("put failed for k: -800")]
        with self.assertRaises(RuntimeError):
            store_r1.put(np.zeros((2, 1, 2), dtype=np.uint16))


class TestPayloadLeaseAndSessionLifecycle(unittest.TestCase):
    def test_local_lease_idempotency_and_shared_release(self) -> None:
        deleted: list[str] = []
        mgr = LocalPayloadLeaseManager(deleter=lambda ref: deleted.append(ref.payload["bundle_key"]))
        ref = PayloadRef(
            backend="mooncake",
            payload={"bundle_key": "k1"},
            dtype="uint16",
            shape=(2, 1, 2),
            nbytes=8,
        )
        self.assertEqual(mgr.retain([ref], "trace:s1"), 1)
        # Idempotent retain by same owner.
        self.assertEqual(mgr.retain([ref], "trace:s1"), 0)
        self.assertEqual(mgr.retain([ref], "state:a"), 1)
        self.assertEqual(mgr.retain([ref], "state:b"), 1)

        self.assertEqual(mgr.release([ref], "trace:s1"), [])
        self.assertEqual(deleted, [])
        self.assertEqual(mgr.release_owner("state:a"), [])
        self.assertEqual(deleted, [])
        expired = mgr.release_owner("state:b")
        self.assertEqual([r.payload["bundle_key"] for r in expired], ["k1"])
        self.assertEqual(deleted, ["k1"])
        self.assertEqual(mgr.active_count(), 0)

    def test_session_server_on_response_mooncake_put_and_rollback(self) -> None:
        async def run() -> None:
            store, fake_dist, _ = _make_fake_mooncake_store()
            mgr = get_local_lease_manager()
            mgr.clear(delete=False)
            mgr.configure(deleter=store.release)
            trie = Trie()
            server = SessionServer.__new__(SessionServer)
            server.tokenizer = _dummy_tokenizer()
            server.stop_word = "<eos>"
            server.enable_return_routed_experts = True
            server.supports_routed_experts_start_len = True
            server.payload_store = store
            server.store = SimpleNamespace(
                search=SimpleNamespace(remote=AsyncMock(side_effect=lambda _sid, key, **kw: trie.search(key, **kw))),
                insert=SimpleNamespace(remote=AsyncMock(side_effect=lambda _sid, key, value: trie.insert(key, value))),
                insert_batch=SimpleNamespace(
                    remote=AsyncMock(side_effect=lambda _sid, items: trie.insert_batch(items))
                ),
            )

            req = {
                "model": "m",
                "session_id": "sess-1",
                "messages": [{"role": "user", "content": "a b"}],
            }
            # prompt tokens = len("user:a b<eos>assistant:") -> let's use whatever tokenizer produces
            old_prompt = server.tokenizer.apply_chat_template(
                req["messages"], add_generation_prompt=True, tokenize=False
            )
            delta_ids = server.tokenizer.encode(old_prompt, add_special_tokens=False)
            output_ids = [1, 2]
            expected_rows = len(delta_ids) + len(output_ids) - 1
            raw_r3 = np.arange(expected_rows * 2, dtype=np.uint16).reshape(expected_rows, 1, 2)
            resp = {
                "choices": [
                    {
                        "message": {"role": "assistant", "content": "a"},
                        "finish_reason": "stop",
                        "output_ids": output_ids,
                        "output_token_logprobs": [[-0.1, 1], [-0.2, 2]],
                        "routed_experts": raw_r3,
                    }
                ]
            }
            lease = SimpleNamespace(request_id="req-1", model_step=0)
            await server.on_response(resp, session_server_module.FMT_OPENAI, req, lease=lease)

            self.assertEqual(len(fake_dist.objects), 2)
            keys = trie.keys()
            self.assertEqual(len(keys), 2)
            _, nodes = trie.search(keys[1], filter_none=True)
            self.assertTrue(all(isinstance(n.value.expert_key, PayloadRef) for n in nodes))

            # Conflicting insert on same key must rollback newly written Mooncake objects.
            before_keys = set(fake_dist.objects.keys())
            with self.assertRaisesRegex(ValueError, "Conflicting trace write"):
                await server.on_response(
                    resp,
                    session_server_module.FMT_OPENAI,
                    req,
                    lease=SimpleNamespace(request_id="req-2", model_step=0),
                )
            self.assertEqual(set(fake_dist.objects.keys()), before_keys)

            # Releasing the trie frees the Mooncake objects even though routed_experts_shared=True!
            trie.release(session_id="sess-1")
            self.assertEqual(fake_dist.objects, {})

        asyncio.run(run())

    def test_shared_trace_export_survives_trace_release_until_all_states_discarded(self) -> None:
        store, fake_dist, _ = _make_fake_mooncake_store()
        # Wire local lease manager with fake store deleter so Ray-less test exercises deletion end-to-end.
        mgr = get_local_lease_manager()
        mgr.clear(delete=False)
        mgr.configure(deleter=store.release)

        ref_p = store.put(np.zeros((2, 1, 2), dtype=np.uint16), key="s0/p", session_id="s0")
        ref_a = store.put(np.ones((2, 1, 2), dtype=np.uint16), key="s0/a", session_id="s0")
        ref_b = store.put(np.full((2, 1, 2), 2, dtype=np.uint16), key="s0/b", session_id="s0")
        mgr.retain([ref_p, ref_a, ref_b], "trace:s0")

        trie = Trie()
        trie.insert(
            "P",
            TokenizedSegment(
                text="P", token_ids=[1, 2], labels=[-100, -100], expert_key=ref_p, routed_experts_shared=True
            ),
        )
        trie.insert(
            "PA",
            TokenizedSegment(text="A", token_ids=[3, 4], labels=[3, 4], expert_key=ref_a, routed_experts_shared=True),
        )
        trie.insert(
            "PB",
            TokenizedSegment(text="B", token_ids=[5, 6], labels=[5, 6], expert_key=ref_b, routed_experts_shared=True),
        )

        from xtuner.v1.rl.rollout.trace_store import _assemble_trace

        _, nodes_a = trie.search("PA", filter_none=True)
        _, nodes_b = trie.search("PB", filter_none=True)
        trace_a = _assemble_trace(nodes_a, "s0")
        trace_b = _assemble_trace(nodes_b, "s0")

        state_a = RolloutState(
            message=[],
            rollout_id=1,
            session_id=100,
            routed_experts=trace_a["routed_experts"],
            routed_experts_shared=trace_a["routed_experts_shared"],
            routed_experts_lease_owner=trace_a["routed_experts_lease_owner"],
        )
        state_b = RolloutState(
            message=[],
            rollout_id=2,
            session_id=100,
            routed_experts=trace_b["routed_experts"],
            routed_experts_shared=trace_b["routed_experts_shared"],
            routed_experts_lease_owner=trace_b["routed_experts_lease_owner"],
        )

        # Releasing the trace keeps all 3 objects because state_a and state_b still hold leases.
        trie.release(session_id="s0")
        self.assertEqual(len(fake_dist.objects), 3)

        # Resetting state_a deletes ref_a, but keeps ref_p (shared with state_b) and ref_b.
        state_a.reset_response()
        self.assertEqual(len(fake_dist.objects), 2)
        np.testing.assert_array_equal(store.get(state_b.routed_experts[0]), np.zeros((2, 1, 2), dtype=np.uint16))

        # Discarding state_b deletes remaining ref_p and ref_b.
        free_rollout_state_refs(state_b)
        self.assertEqual(fake_dist.objects, {})

    def test_partial_rollout_and_replay_buffer_snapshot_restore(self) -> None:
        async def run() -> None:
            store, fake_dist, _ = _make_fake_mooncake_store()
            mgr = get_local_lease_manager()
            mgr.clear(delete=False)
            mgr.configure(deleter=store.release)

            # 1) PartialRolloutHandler merges history + suffix, retains merged, deletes old refs.
            handler = PartialRolloutHandler(payload_store=store)
            hist_arr = np.full((3, 1, 2), 1, dtype=np.uint16)
            cur_arr = np.full((2, 1, 2), 2, dtype=np.uint16)
            hist_ref = store.put(hist_arr, key="r1/hist")
            cur_ref = store.put(cur_arr, key="r1/cur")
            mgr.retain([hist_ref, cur_ref], "state:partial-1")

            state = RolloutState(
                message=[],
                rollout_id=1,
                prompt_ids=[10, 11],
                response_ids=[12, 13],
                logprobs=[-0.1, -0.2],
                routed_experts=hist_ref,
                routed_experts_lease_owner="state:partial-1",
                sample_params=SampleParams(max_tokens=8),
            )
            await handler.postprocess(
                state,
                response="more",
                response_ids=[14, 15],
                logprobs=[-0.3, -0.4],
                routed_experts=cur_ref,
                finish_reason="stop",
                status=Status.COMPLETED,
                prompt_tokens=4,
                completion_tokens=2,
                routed_experts_start_len=3,
            )
            # Only the newly merged ref remains in Mooncake.
            self.assertEqual(len(fake_dist.objects), 1)
            np.testing.assert_array_equal(
                store.get(state.routed_experts),
                np.concatenate([hist_arr, cur_arr], axis=0),
            )

            # 2) ReplayBuffer snapshot/restore preserves Mooncake array across store wipe.
            snap = _snapshot_nested_objectrefs(state, payload_store=store)
            self.assertIsInstance(snap.routed_experts, SerializedPayloadRef)
            self.assertEqual(snap.routed_experts.kind, "routed_experts")

            free_rollout_state_refs(state)
            self.assertEqual(fake_dist.objects, {})

            restored = _restore_nested_objectrefs(snap, payload_store=store)
            self.assertIsInstance(restored.routed_experts, PayloadRef)
            self.assertEqual(restored.routed_experts.kind, "routed_experts")
            self.assertIsNotNone(restored.routed_experts_lease_owner)
            self.assertEqual(len(fake_dist.objects), 1)
            np.testing.assert_array_equal(
                store.get(restored.routed_experts),
                np.concatenate([hist_arr, cur_arr], axis=0),
            )
            free_rollout_state_refs(restored)
            self.assertEqual(fake_dist.objects, {})

        asyncio.run(run())


class TestPayloadLeaseManagerRayActor(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.started_ray = False
        try:
            if not ray.is_initialized():
                ray.init(address="local", num_cpus=2, include_dashboard=False, ignore_reinit_error=True)
                cls.started_ray = True
        except Exception as exc:
            raise unittest.SkipTest(f"Ray init failed for lease-actor tests: {exc}") from exc

    @classmethod
    def tearDownClass(cls) -> None:
        if cls.started_ray and ray.is_initialized():
            ray.shutdown()

    def test_ray_actor_retain_release_and_trace_store_cleanup(self) -> None:
        actor = PayloadLeaseManagerActor.remote()
        try:
            ref = PayloadRef(
                backend="mooncake",
                payload={"bundle_key": "xtuner-payload/run-1/obj-1"},
                dtype="uint16",
                shape=(2, 1, 2),
                nbytes=8,
                session_id="s-ray",
            )
            self.assertEqual(ray.get(actor.retain.remote([ref], "trace:s-ray")), 1)
            self.assertEqual(ray.get(actor.retain.remote([ref], "trace:s-ray")), 0)
            self.assertEqual(ray.get(actor.retain.remote([ref], "state:s1")), 1)
            self.assertEqual(ray.get(actor.active_count.remote()), 1)
            self.assertEqual(ray.get(actor.owners_for.remote(ref.resolved_lease_key())), {"trace:s-ray", "state:s1"})

            self.assertEqual(ray.get(actor.release.remote([ref], "trace:s-ray")), [])
            self.assertEqual(ray.get(actor.active_count.remote()), 1)
            expired = ray.get(actor.release_owner.remote("state:s1"))
            self.assertEqual(len(expired), 1)
            self.assertEqual(ray.get(actor.active_count.remote()), 0)
        finally:
            ray.kill(actor)

    def test_run_scoped_lease_manager_isolation_and_safe_reconfigure(self) -> None:
        cfg_alpha = PayloadStoreConfig(
            backend="mooncake",
            mooncake=MooncakeStoreConfig(master_server_address="10.0.0.11:50051", run_id="run-alpha"),
        )
        cfg_beta = PayloadStoreConfig(
            backend="mooncake",
            mooncake=MooncakeStoreConfig(master_server_address="10.0.0.22:50051", run_id="run-beta"),
        )
        try:
            configure_lease_manager(cfg_alpha)
            configure_lease_manager(cfg_beta)

            actor_alpha = get_existing_lease_manager(run_id="run-alpha")
            actor_beta = get_existing_lease_manager(run_id="run-beta")
            self.assertIsNotNone(actor_alpha)
            self.assertIsNotNone(actor_beta)
            self.assertNotEqual(actor_alpha, actor_beta)
            self.assertEqual(
                ray.get(actor_alpha.get_store_config.remote()).mooncake.master_server_address, "10.0.0.11:50051"
            )
            self.assertEqual(
                ray.get(actor_beta.get_store_config.remote()).mooncake.master_server_address, "10.0.0.22:50051"
            )

            ref_alpha = PayloadRef(
                backend="mooncake",
                payload={"bundle_key": "xtuner-payload/run-alpha/obj-1"},
                dtype="uint16",
                shape=(2, 1, 2),
                nbytes=8,
                run_id="run-alpha",
            )
            ref_beta = PayloadRef(
                backend="mooncake",
                payload={"bundle_key": "xtuner-payload/run-beta/obj-1"},
                dtype="uint16",
                shape=(2, 1, 2),
                nbytes=8,
                run_id="run-beta",
            )
            retain_payload_lease([ref_alpha], owner_id="owner-a")
            retain_payload_lease([ref_beta], owner_id="owner-b")
            self.assertEqual(ray.get(actor_alpha.active_count.remote()), 1)
            self.assertEqual(ray.get(actor_beta.active_count.remote()), 1)

            shutdown_lease_manager(run_id="run-alpha")
            self.assertIsNone(get_existing_lease_manager(run_id="run-alpha"))
            self.assertEqual(ray.get(actor_beta.active_count.remote()), 1)
        finally:
            shutdown_lease_manager(run_id="run-alpha")
            shutdown_lease_manager(run_id="run-beta")
            get_local_lease_manager().reset()

    def test_ray_payload_store_cross_worker_gc_and_plasma_release(self) -> None:
        run_id = "run-ray-cross-worker"

        @ray.remote
        def _producer_task(rid: str) -> tuple[PayloadRef, PayloadRef, str]:
            import gc

            store = RayPayloadStore(run_id=rid)
            pixels = np.arange(65536, dtype=np.float32)  # 256 KB -> Plasma store
            traj = {"input_ids": np.arange(65536, dtype=np.int64)}
            px_ref = store.put_payload(pixels, kind="mm_pixel", key="px:0")
            tr_ref = store.put_bundle(traj, kind="trajectory", key="tr:0")
            retain_payload_lease([px_ref, tr_ref], owner_id="worker-lease:0")
            px_json = px_ref.model_dump_json()
            del pixels, traj
            gc.collect()
            return px_ref, tr_ref, px_json

        @ray.remote
        def _consumer_task(px_ref: PayloadRef, tr_ref: PayloadRef, px_json: str) -> tuple[float, int, float]:
            store = RayPayloadStore()
            px_arr = store.get(px_ref)
            tr_bundle = store.get_bundle(tr_ref)
            restored_px = PayloadRef.model_validate_json(px_json)
            px_from_json = store.get(restored_px)
            return float(px_arr.sum()), int(tr_bundle["input_ids"].sum()), float(px_from_json.sum())

        @ray.remote
        def _read_after_free(px_ref: PayloadRef) -> int:
            return int(np.asarray(ray.get(px_ref.to_ray_object_ref(), timeout=2.0)).size)

        try:
            px_ref, tr_ref, px_json = ray.get(_producer_task.remote(run_id))
            expected_px_sum = float(np.arange(65536, dtype=np.float32).sum())
            expected_tr_sum = int(np.arange(65536, dtype=np.int64).sum())
            px_sum, tr_sum, json_sum = ray.get(_consumer_task.remote(px_ref, tr_ref, px_json))
            self.assertAlmostEqual(px_sum, expected_px_sum)
            self.assertEqual(tr_sum, expected_tr_sum)
            self.assertAlmostEqual(json_sum, expected_px_sum)

            released = release_payload_owner("worker-lease:0", run_id=run_id)
            self.assertEqual(len(released), 2)
            with self.assertRaises(ray.exceptions.RayError):
                ray.get(_read_after_free.remote(px_ref))
        finally:
            shutdown_lease_manager(run_id=run_id)
            get_local_lease_manager().reset()


def _real_mooncake_available() -> bool:
    if shutil.which("mooncake_master") is None:
        return False
    try:
        from mooncake.store import MooncakeDistributedStore  # noqa: F401
        from mooncake.structured_object_store import FieldSchema, MooncakeBundleTransfer  # noqa: F401
    except ImportError:
        return False
    return True


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


@unittest.skipUnless(_real_mooncake_available(), "mooncake_master and mooncake.structured_object_store required")
class TestRealMooncakeMasterIntegration(unittest.TestCase):
    master_proc: subprocess.Popen | None = None
    rpc_port: int = 0

    @classmethod
    def setUpClass(cls) -> None:
        cls.rpc_port = _free_port()
        metrics_port = _free_port()
        cls.master_proc = subprocess.Popen(
            ["mooncake_master", "--rpc_port", str(cls.rpc_port), "--metrics_port", str(metrics_port)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        time.sleep(2.0)
        if cls.master_proc.poll() is not None:
            raise RuntimeError(f"mooncake_master exited unexpectedly with code {cls.master_proc.returncode}")

    @classmethod
    def tearDownClass(cls) -> None:
        if cls.master_proc is not None:
            cls.master_proc.terminate()
            cls.master_proc.wait(timeout=10)
            cls.master_proc = None

    def test_real_mooncake_put_get_release_and_sweep(self) -> None:
        cfg = MooncakeStoreConfig(
            master_server_address=f"127.0.0.1:{self.rpc_port}",
            metadata_server="P2PHANDSHAKE",
            protocol="tcp",
            local_hostname="127.0.0.1",
            global_segment_size="64mb",
            local_buffer_size="64mb",
            key_prefix="xtuner-payload-ut",
            run_id="real-run-1",
        )
        writer = create_payload_store(
            PayloadStoreConfig(backend="mooncake", mooncake=cfg),
            contribute_segment=True,
        )
        reader = create_payload_store(
            PayloadStoreConfig(backend="mooncake", mooncake=cfg),
            contribute_segment=False,
        )
        try:
            arr_u16 = np.arange(24, dtype=np.uint16).reshape(3, 2, 4)[:, ::-1, :]
            ref1 = writer.put(arr_u16, key="sess1/req1/resp", session_id="sess1", request_id="req1")
            self.assertIsInstance(ref1, PayloadRef)
            fetched1 = reader.get(ref1)
            np.testing.assert_array_equal(fetched1, arr_u16)

            arr_i32 = np.arange(16, dtype=np.int32).reshape(2, 2, 4)
            ref2 = writer.put(arr_i32, key="sess1/req2/resp", session_id="sess1", request_id="req2")
            np.testing.assert_array_equal(reader.get(ref2), arr_i32)

            writer.release(ref1)
            with self.assertRaises(Exception):
                reader.get(ref1)

            # ref2 remains readable until swept
            np.testing.assert_array_equal(reader.get(ref2), arr_i32)
            removed = reader.sweep()
            self.assertGreaterEqual(removed, 1)
            with self.assertRaises(Exception):
                reader.get(ref2)
        finally:
            reader.close()
            writer.close()

    def test_real_mooncake_session_server_trace_and_lease_lifecycle(self) -> None:
        async def run() -> None:
            from xtuner.v1.rl.rollout.storage.lease import get_local_lease_manager
            from xtuner.v1.rl.rollout.trace_store import _assemble_trace

            cfg = MooncakeStoreConfig(
                master_server_address=f"127.0.0.1:{self.rpc_port}",
                metadata_server="P2PHANDSHAKE",
                protocol="tcp",
                local_hostname="127.0.0.1",
                global_segment_size="64mb",
                local_buffer_size="64mb",
                key_prefix="xtuner-payload-ut",
                run_id="real-run-lifecycle",
            )
            store_cfg = PayloadStoreConfig(backend="mooncake", mooncake=cfg)
            writer = create_payload_store(store_cfg, contribute_segment=True)
            reader = create_payload_store(store_cfg, contribute_segment=False)

            mgr = get_local_lease_manager()
            mgr.clear(delete=False)
            mgr.configure(store_cfg, deleter=reader.release)

            try:
                trie = Trie()
                server = SessionServer.__new__(SessionServer)
                server.tokenizer = _dummy_tokenizer()
                server.stop_word = "<eos>"
                server.enable_return_routed_experts = True
                server.supports_routed_experts_start_len = True
                server.payload_store = writer
                server.store = SimpleNamespace(
                    search=SimpleNamespace(
                        remote=AsyncMock(side_effect=lambda _sid, key, **kw: trie.search(key, **kw))
                    ),
                    insert=SimpleNamespace(
                        remote=AsyncMock(side_effect=lambda _sid, key, value: trie.insert(key, value))
                    ),
                )

                req = {
                    "model": "m",
                    "session_id": "real-sess",
                    "messages": [{"role": "user", "content": "a b"}],
                }
                old_prompt = server.tokenizer.apply_chat_template(
                    req["messages"], add_generation_prompt=True, tokenize=False
                )
                delta_ids = server.tokenizer.encode(old_prompt, add_special_tokens=False)
                output_ids = [1, 2]
                expected_rows = len(delta_ids) + len(output_ids) - 1
                raw_r3 = np.arange(expected_rows * 4, dtype=np.uint16).reshape(expected_rows, 2, 2)
                resp = {
                    "choices": [
                        {
                            "message": {"role": "assistant", "content": "a"},
                            "finish_reason": "stop",
                            "output_ids": output_ids,
                            "output_token_logprobs": [[-0.1, 1], [-0.2, 2]],
                            "routed_experts": raw_r3,
                        }
                    ]
                }
                lease = SimpleNamespace(request_id="req-real-1", model_step=0)
                await server.on_response(resp, session_server_module.FMT_OPENAI, req, lease=lease)

                full_prompt = trie.keys()[1]
                _, nodes = trie.search(full_prompt, filter_none=True)
                trace = _assemble_trace(nodes, "real-sess")
                state = RolloutState(
                    message=[],
                    rollout_id=10,
                    session_id=999,
                    routed_experts=trace["routed_experts"],
                    routed_experts_shared=trace["routed_experts_shared"],
                    routed_experts_lease_owner=trace["routed_experts_lease_owner"],
                )

                # Releasing the trace must preserve objects still owned by RolloutState.
                trie.release(session_id="real-sess")
                parts = [reader.get(ref) for ref in state.routed_experts]
                reconstructed = np.concatenate(parts, axis=0)[1:, ...]
                np.testing.assert_array_equal(reconstructed, raw_r3)

                # Freeing RolloutState deletes the Mooncake objects.
                saved_refs = list(state.routed_experts)
                free_rollout_state_refs(state)
                for ref in saved_refs:
                    with self.assertRaises(Exception):
                        reader.get(ref)
            finally:
                mgr.reset()
                reader.close()
                writer.close()

        asyncio.run(run())

    def test_real_mooncake_phase2_trajectory_and_mm_roundtrip(self) -> None:
        import torch

        from xtuner.v1.data_proto.sequence_context import SequenceContext
        from xtuner.v1.rl.agent_loop_manager.sampler import _DatasetSampler, put_to_ray
        from xtuner.v1.rl.rollout.storage.lease import get_local_lease_manager
        from xtuner.v1.rl.trainer.train_batch import resolve_mm_inputs

        cfg = MooncakeStoreConfig(
            master_server_address=f"127.0.0.1:{self.rpc_port}",
            metadata_server="P2PHANDSHAKE",
            protocol="tcp",
            local_hostname="127.0.0.1",
            global_segment_size="64mb",
            local_buffer_size="64mb",
            key_prefix="xtuner-payload-ut",
            run_id="real-run-phase2",
        )
        store_cfg = PayloadStoreConfig(backend="mooncake", mooncake=cfg)
        writer = create_payload_store(store_cfg, contribute_segment=True)
        reader = create_payload_store(store_cfg, contribute_segment=False)

        mgr = get_local_lease_manager()
        mgr.clear(delete=False)
        mgr.configure(store_cfg, deleter=reader.release)

        try:
            pixels = np.arange(24, dtype=np.float32).reshape(4, 6)
            videos = np.arange(12, dtype=np.float32).reshape(2, 6)
            grids = np.array([[1, 2, 2]], dtype=np.int64)
            prompt_state = RolloutState(
                message=[{"role": "user", "content": "img"}],
                prompt_ids=[1, 2],
                mm_info={
                    "pixel_values": pixels.copy(),
                    "pixel_values_videos": videos.copy(),
                    "image_grid_thw": grids.copy(),
                    "num_img_tokens": [4],
                },
            )
            put_to_ray(prompt_state, store=writer)
            self.assertIsInstance(prompt_state.mm_info["pixel_values"], PayloadRef)
            self.assertIsInstance(prompt_state.mm_info["pixel_values_videos"], PayloadRef)

            # Simulate K=2 rollouts sharing the same Mooncake pixel refs via _DatasetSampler cloning.
            class _SinglePromptIter:
                def __init__(self, item):
                    self.item = item

                def __iter__(self):
                    return self

                def __next__(self):
                    return [self.item]

            sampler = _DatasetSampler(dataloader=_SinglePromptIter(prompt_state), prompt_repeat_k=2)
            # Bypass dataloader iteration wrapper since prompt_state is already put_to_ray'd.
            group = sampler.sample_from_dataloader()
            self.assertEqual(len(group), 2)
            for idx, item in enumerate(group):
                self.assertIsNotNone(item.mm_lease_owner)
                item.status = Status.COMPLETED
                item.position_ids = np.arange(15, dtype=np.int64).reshape(3, 1, 5) + idx
                item.response_ids = [3 + idx, 4 + idx, 5 + idx]
                item.response_model_steps = [1, 1, 1]
                item.teacher_targets = TeacherTargets(
                    kind="topk",
                    tokens=[[10, 11], [12, 13], [14, 15]],
                    logprobs=[[-0.1, -2.0], [-0.2, -3.0], [-0.3, -4.0]],
                )
                item.set_training_fields(
                    input_ids=[1, 2, 3 + idx, 4 + idx, 5 + idx],
                    labels=[-100, -100, 3 + idx, 4 + idx, 5 + idx],
                    logprobs=[0.0, 0.0, -0.5, -0.6, -0.7],
                )
                externalize_rollout_state_trajectory(item, writer, inplace=True)

            # Heavy trajectory fields must be offloaded from RolloutState.
            state_0, state_1 = group
            self.assertIsNone(state_0.input_ids)
            self.assertIsNone(state_0.labels)
            self.assertIsNone(state_0.teacher_targets)
            self.assertIsNotNone(state_0.trajectory_ref)
            self.assertNotIn("image_grid_thw", state_0.mm_info)

            # Freeing state_0 must delete state_0's trajectory_ref while keeping shared mm_pixel refs alive for state_1.
            traj_ref_0 = state_0.trajectory_ref
            mm_pixel_ref = state_1.mm_info["pixel_values"]
            free_rollout_state_refs(state_0)
            with self.assertRaises(Exception):
                reader.get_bundle(traj_ref_0)
            np.testing.assert_allclose(reader.get(mm_pixel_ref), pixels)

            # Reader hydrates state_1 trajectory & resolves multimodal pixel refs identically.
            hydrated_1 = hydrate_rollout_state_trajectory(state_1, store=reader, inplace=False)
            self.assertEqual(hydrated_1.input_ids, [1, 2, 4, 5, 6])
            self.assertEqual(hydrated_1.labels, [-100, -100, 4, 5, 6])
            self.assertEqual(hydrated_1.logprobs, [0.0, 0.0, -0.5, -0.6, -0.7])
            self.assertEqual(hydrated_1.teacher_targets.tokens, [[10, 11], [12, 13], [14, 15]])
            np.testing.assert_array_equal(hydrated_1.mm_info["image_grid_thw"], grids)

            seq_ctx = SequenceContext.from_input_ids((torch.zeros((1, 4), dtype=torch.long),), device="cpu")
            seq_ctx.pixel_values = [mm_pixel_ref]
            seq_ctx.pixel_values_videos = [state_1.mm_info["pixel_values_videos"]]
            resolve_mm_inputs(seq_ctx, payload_store=reader)
            torch.testing.assert_close(seq_ctx.pixel_values, torch.from_numpy(pixels))
            torch.testing.assert_close(seq_ctx.pixel_values_videos, torch.from_numpy(videos))

            # Freeing state_1 deletes both its trajectory bundle and the shared pixel objects.
            traj_ref_1 = state_1.trajectory_ref
            free_rollout_state_refs(state_1)
            with self.assertRaises(Exception):
                reader.get_bundle(traj_ref_1)
            with self.assertRaises(Exception):
                reader.get(mm_pixel_ref)
        finally:
            mgr.reset()
            reader.close()
            writer.close()

    def test_real_mooncake_lease_manager_internal_deleter(self) -> None:
        cfg = MooncakeStoreConfig(
            master_server_address=f"127.0.0.1:{self.rpc_port}",
            metadata_server="P2PHANDSHAKE",
            protocol="tcp",
            local_hostname="127.0.0.1",
            global_segment_size="64mb",
            local_buffer_size="128mb",
            key_prefix="xtuner-payload-ut",
            run_id="real-run-internal-deleter",
        )
        store_cfg = PayloadStoreConfig(backend="mooncake", mooncake=cfg)
        writer = create_payload_store(store_cfg, contribute_segment=True)
        reader = create_payload_store(store_cfg, contribute_segment=False)
        mgr = LocalPayloadLeaseManager(store_config=store_cfg)

        try:
            r3_ref = writer.put(np.arange(12, dtype=np.uint16).reshape(3, 2, 2), key="r3")
            mm_ref = writer.put_payload(np.arange(6, dtype=np.float32).reshape(2, 3), kind="mm_pixel", key="mm")
            traj_ref = writer.put_bundle(
                {"input_ids": np.array([1, 2, 3], dtype=np.int64)},
                kind="trajectory",
                key="traj",
            )
            mgr.retain([r3_ref, mm_ref, traj_ref], "owner:1")
            expired = mgr.release_owner("owner:1")
            self.assertEqual(len(expired), 3)
            self.assertEqual(mgr.active_count(), 0)

            for ref in (r3_ref, mm_ref):
                with self.assertRaises(Exception):
                    reader.get(ref)
            with self.assertRaises(Exception):
                reader.get_bundle(traj_ref)
        finally:
            mgr.reset()
            reader.close()
            writer.close()


class TestPhase2PayloadStore(unittest.TestCase):
    def test_put_and_get_bundle_copies_before_release_and_supports_ray(self) -> None:
        store, fake_dist, transfer = _make_fake_mooncake_store()
        bundle_in = {
            "input_ids": np.array([1, 2, 3, 4], dtype=np.int64),
            "labels": np.array([-100, -100, 3, 4], dtype=np.int64),
            "logprobs": np.array([0.0, 0.0, -0.25, -0.5], dtype=np.float64),
        }
        ref = store.put_bundle(bundle_in, kind="trajectory", key="t-1")
        self.assertIsInstance(ref, PayloadRef)
        self.assertEqual(ref.kind, "trajectory")
        self.assertEqual(ref.fields, ("input_ids", "labels", "logprobs"))

        out = store.get_bundle(ref)
        self.assertEqual(len(transfer.released_results), 1)
        for key, arr in bundle_in.items():
            np.testing.assert_array_equal(out[key], arr)

        store.release(ref)
        self.assertEqual(fake_dist.objects, {})

    def test_replay_buffer_externalize_staleness_reset_and_snapshot_restore(self) -> None:
        async def run() -> None:
            store, fake_dist, transfer = _make_fake_mooncake_store()
            mgr = get_local_lease_manager()
            mgr.clear(delete=False)
            mgr.configure(deleter=store.release)

            buf = ReplayBuffer(
                policy=FIFOReplayPolicy(),
                storage_backend=NaiveStorage(),
                payload_store=store,
            )

            px_ref = store.put_payload(np.arange(6, dtype=np.float32).reshape(2, 3), kind="mm_pixel", key="px")
            mgr.retain([px_ref], "mm:s1")
            state = RolloutState(
                message=[{"role": "user", "content": "hi"}],
                rollout_id=5,
                status=Status.COMPLETED,
                prompt_ids=[1, 2],
                tokens=[1, 2, 3, 4],
                response_ids=[3, 4],
                response_model_steps=[1, 2],
                mm_info={
                    "pixel_values": px_ref,
                    "image_grid_thw": np.array([[1, 2, 2]], dtype=np.int64),
                    "num_img_tokens": [2],
                },
                mm_lease_owner="mm:s1",
                teacher_targets=TeacherTargets(kind="sampled", tokens=[3, 4], logprobs=[-0.1, -0.2]),
                extra_fields={"train_prompt_ids": [1, 2], "agent_name": "a1"},
            )
            state.set_training_fields(
                input_ids=[1, 2, 3, 4], labels=[-100, -100, 3, 4], logprobs=[0.0, 0.0, -0.3, -0.4]
            )

            await buf.put([state], "math", model_step=2)
            # ReplayBuffer holds lightweight metadata + PayloadRef, NOT full sequence lists.
            self.assertIsNone(state.input_ids)
            self.assertIsNone(state.labels)
            self.assertIsNone(state.logprobs)
            self.assertIsNone(state.teacher_targets)
            self.assertIsNotNone(state.trajectory_ref)
            self.assertEqual(state.min_response_model_step, 1)
            self.assertEqual(state.extra_fields.get("agent_name"), "a1")
            self.assertNotIn("train_prompt_ids", state.extra_fields)
            validate_train_group([state], task_name="math")

            # Seq-level staleness refresh uses min_response_model_step without reading Mooncake!
            get_count_before = len(transfer.get_calls)
            await buf.refresh_staleness(task_stale_thresholds={"math": 10}, current_train_step=4)
            self.assertEqual(len(transfer.get_calls), get_count_before)
            self.assertEqual(state.seq_staleness, 2)

            # Token-level apply_response_mask on externalized state records deferred_response_mask without re-PUT.
            state.apply_response_mask([True, False])
            self.assertEqual(state.deferred_response_mask, [True, False])
            self.assertEqual(state.train_meta.supervised_tokens, 1)
            hydrated = hydrate_rollout_state_trajectory(state, store=store, inplace=False)
            self.assertEqual(hydrated.labels, [-100, -100, 3, -100])
            self.assertEqual(hydrated.extra_fields["train_prompt_ids"], [1, 2])

            # Snapshot/restore preserves both trajectory_ref and mm_pixel PayloadRef across store wipe.
            snap = _snapshot_nested_objectrefs(state, payload_store=store)
            self.assertIsInstance(snap.trajectory_ref, SerializedPayloadRef)
            self.assertIsInstance(snap.mm_info["pixel_values"], SerializedPayloadRef)

            # Reset response on an expired retryable copy recovers prompt_ids and preserves mm_info.
            retry_copy = _restore_nested_objectrefs(snap, payload_store=store)
            old_traj_key = retry_copy.trajectory_ref.resolved_lease_key()
            retry_copy.reset_response()
            self.assertEqual(retry_copy.prompt_ids, [1, 2])
            self.assertIsNone(retry_copy.trajectory_ref)
            self.assertIsInstance(retry_copy.mm_info["pixel_values"], PayloadRef)
            self.assertEqual(mgr.owners_for(old_traj_key), set())
            free_rollout_state_refs(retry_copy)

            # Drop original state and verify all Mooncake objects are deleted.
            free_rollout_state_refs(state)
            self.assertEqual(fake_dist.objects, {})
            mgr.reset()

        asyncio.run(run())

    def test_agent_loop_canonicalize_skips_already_externalized_sibling(self) -> None:
        from unittest.mock import MagicMock

        from xtuner.v1.data_proto.rl_data import TrainMeta
        from xtuner.v1.rl.agent_loop.agent_loop import AgentLoop

        class _ConcreteLoop(AgentLoop):
            async def generate_sample(self, data):
                return data

        loop = _ConcreteLoop.__new__(_ConcreteLoop)
        loop.tokenizer = _dummy_tokenizer()
        loop.logger = MagicMock()

        ext_state = RolloutState(
            message=[{"role": "user", "content": "hi"}],
            rollout_id=126,
            uid=126,
            status=Status.COMPLETED,
            prompt_ids=None,
            input_ids=None,
            labels=None,
            response="ok",
            train_meta=TrainMeta(
                prompt_length=4,
                response_length=2,
                supervised_tokens=2,
                position_layout="1d",
                has_rollout_logprobs=False,
                has_routed_experts=False,
                segment_index=None,
            ),
            trajectory_ref=PayloadRef(
                backend="mooncake",
                kind="trajectory",
                payload={"stage_refs": {"default": {"manifest_key": "k/manifest"}}},
                nbytes=64,
                lease_key="mooncake:trajectory:k",
            ),
        )
        fresh_state = RolloutState(
            message=[{"role": "user", "content": "hi"}],
            rollout_id=127,
            uid=127,
            status=Status.COMPLETED,
            prompt_ids=[1, 2],
            response="a b",
            response_ids=[3, 4],
            logprobs=[-0.1, -0.2],
        )

        loop.canonicalize_train_fields([ext_state, fresh_state])
        self.assertEqual(ext_state.status, Status.COMPLETED)
        self.assertIsNone(ext_state.error_msg)
        self.assertIsNone(ext_state.input_ids)
        self.assertEqual(fresh_state.status, Status.COMPLETED)
        self.assertEqual(fresh_state.input_ids, [1, 2, 3, 4])


class TestMooncakeTrainerIntegration(unittest.TestCase):
    @staticmethod
    def _language_cfg(*, n_routed_experts: int = 256) -> SimpleNamespace:
        return SimpleNamespace(
            n_routed_experts=n_routed_experts,
            num_hidden_layers=2,
            num_experts_per_tok=2,
        )

    def test_resolve_pack_refs_mooncake_single_and_list_parity_with_ray(self) -> None:
        from unittest.mock import patch

        import torch

        from xtuner.v1.rl.trainer.train_batch import resolve_pack_refs

        store, fake_dist, transfer = _make_fake_mooncake_store()
        arr_single = np.array([[[0, 3], [4, 5]], [[6, 7], [8, 9]]], dtype=np.uint16)
        mc_single = store.put(arr_single, key="single")
        ray_single = ray.ObjectRef(bytes(28))

        seq_mc = SimpleNamespace(
            input_ids=torch.zeros((1, 2), dtype=torch.long),
            pixel_values=None,
            pixel_values_videos=None,
            rollout_routed_experts=[mc_single],
        )
        seq_ray = SimpleNamespace(
            input_ids=torch.zeros((1, 2), dtype=torch.long),
            pixel_values=None,
            pixel_values_videos=None,
            rollout_routed_experts=[ray_single],
        )

        resolve_pack_refs(seq_mc, model_cfg=self._language_cfg(), pack_max_length=2, payload_store=store)
        with patch("xtuner.v1.rl.trainer.train_batch.ray.get", return_value=arr_single):
            resolve_pack_refs(seq_ray, model_cfg=self._language_cfg(), pack_max_length=2)

        self.assertEqual(seq_mc.rollout_routed_experts.dtype, torch.uint16)
        torch.testing.assert_close(seq_mc.rollout_routed_experts, seq_ray.rollout_routed_experts)
        self.assertEqual(len(fake_dist.objects), 1)
        self.assertEqual(len(transfer.released_results), 1)

        arr_delta = np.array([[[0, 0], [0, 0]], [[1, 2], [3, 4]]], dtype=np.int32)
        arr_resp = np.array([[[5, 6], [7, 8]]], dtype=np.int32)
        mc_list = [store.put(arr_delta, key="delta"), store.put(arr_resp, key="resp")]
        seq_list = SimpleNamespace(
            input_ids=torch.zeros((1, 2), dtype=torch.long),
            pixel_values=None,
            pixel_values_videos=None,
            rollout_routed_experts=[mc_list],
        )
        resolve_pack_refs(seq_list, model_cfg=self._language_cfg(), pack_max_length=2, payload_store=store)
        torch.testing.assert_close(
            seq_list.rollout_routed_experts,
            torch.tensor([[[1, 2], [3, 4]], [[5, 6], [7, 8]]], dtype=torch.uint16),
        )

    def test_trainer_config_aligns_payload_store_and_releases_leases(self) -> None:
        import os
        import tempfile
        from pathlib import Path
        from unittest.mock import patch

        from xtuner.v1.config.fsdp import FSDPConfig
        from xtuner.v1.config.optim import AdamWConfig, LRConfig
        from xtuner.v1.datasets.config import DataloaderConfig
        from xtuner.v1.model.dense.qwen3 import Qwen3Dense8BConfig
        from xtuner.v1.rl.agent_loop import SingleTurnAgentLoopConfig
        from xtuner.v1.rl.agent_loop_manager import (
            AgentLoopManagerConfig,
            SamplerConfig,
            SyncProduceStrategyConfig,
            TaskSpecConfig,
        )
        from xtuner.v1.rl.loss import GRPOLossConfig
        from xtuner.v1.rl.rollout.worker import RolloutConfig
        from xtuner.v1.rl.trainer.worker import WorkerConfig
        from xtuner.v1.rl.utils import AcceleratorResourcesConfig
        from xtuner.v1.train.rl_trainer import BaseRLTrainer, RLColocateTrainerConfig

        with tempfile.TemporaryDirectory() as tmp_dir, patch.dict(os.environ, {"XTUNER_USE_LMDEPLOY": "1"}):
            model_dir = Path(tmp_dir) / "model"
            model_dir.mkdir()
            (model_dir / "config.json").write_text('{"model_type": "qwen3"}')

            store_cfg = PayloadStoreConfig(
                backend="mooncake",
                mooncake=MooncakeStoreConfig(master_server_address="10.0.0.1:50051"),
            )
            worker_cfg = WorkerConfig(
                model_cfg=Qwen3Dense8BConfig(),
                optim_cfg=AdamWConfig(lr=1e-5),
                loss_cfg=GRPOLossConfig(policy_loss_cfg={"loss_type": "vanilla"}),
                lr_cfg=LRConfig(),
                fsdp_cfg=FSDPConfig(),
                load_from=str(model_dir),
                pack_max_length=128,
            )
            rollout_cfg = RolloutConfig(
                model_path=str(model_dir),
                context_length=1024,
                payload_store=store_cfg,
            )
            task_cfg = TaskSpecConfig(
                task_name="math",
                agent_loop_config=SingleTurnAgentLoopConfig(hf_checkpoint=str(model_dir)),
                produce_strategy_config=SyncProduceStrategyConfig(),
                sampler_config=SamplerConfig(
                    dataloader_cfg=DataloaderConfig(dataset_config_list=[], pack_max_length=128),
                ),
            )
            cfg = RLColocateTrainerConfig(
                train_worker_cfg=worker_cfg,
                rollout_config=rollout_cfg,
                tokenizer_path=str(model_dir),
                agent_loop_manager_cfg=AgentLoopManagerConfig(tasks=task_cfg),
                load_from=str(model_dir),
                total_train_steps=1,
                train_batch_size=2,
                resources=AcceleratorResourcesConfig(num_workers=1),
            )
            self.assertEqual(cfg.train_worker_cfg.payload_store.backend, "mooncake")
            self.assertIsNotNone(cfg.train_worker_cfg.payload_store.mooncake.run_id)
            self.assertEqual(
                cfg.train_worker_cfg.payload_store.mooncake.run_id,
                cfg.rollout_config.payload_store.mooncake.run_id,
            )

            # Zero-code-change env-var activation when neither RolloutConfig nor WorkerConfig sets payload_store.
            with patch.dict(
                os.environ,
                {"XTUNER_PAYLOAD_STORE_BACKEND": "mooncake", "MOONCAKE_MASTER": "10.1.2.3:50051"},
                clear=False,
            ):
                env_cfg = RLColocateTrainerConfig(
                    train_worker_cfg=WorkerConfig(
                        model_cfg=Qwen3Dense8BConfig(),
                        optim_cfg=AdamWConfig(lr=1e-5),
                        loss_cfg=GRPOLossConfig(policy_loss_cfg={"loss_type": "vanilla"}),
                        lr_cfg=LRConfig(),
                        fsdp_cfg=FSDPConfig(),
                        load_from=str(model_dir),
                        pack_max_length=128,
                    ),
                    rollout_config=RolloutConfig(model_path=str(model_dir), context_length=1024),
                    tokenizer_path=str(model_dir),
                    agent_loop_manager_cfg=AgentLoopManagerConfig(tasks=task_cfg),
                    load_from=str(model_dir),
                    total_train_steps=1,
                    train_batch_size=2,
                    resources=AcceleratorResourcesConfig(num_workers=1),
                )
                self.assertEqual(env_cfg.rollout_config.payload_store.backend, "mooncake")
                self.assertEqual(env_cfg.train_worker_cfg.payload_store.backend, "mooncake")
                self.assertEqual(
                    env_cfg.train_worker_cfg.payload_store.mooncake.master_server_address, "10.1.2.3:50051"
                )
                self.assertEqual(
                    env_cfg.train_worker_cfg.payload_store.mooncake.run_id,
                    env_cfg.rollout_config.payload_store.mooncake.run_id,
                )

            # Shared vs isolated Mooncake master check with lmdeploy_kv_transfer_config.
            shared_kv_json = Path(tmp_dir) / "lmdeploy_shared.json"
            shared_kv_json.write_text('{"master_server_address": "10.0.0.1:50051"}', encoding="utf-8")
            isolated_kv_json = Path(tmp_dir) / "lmdeploy_isolated.json"
            isolated_kv_json.write_text('{"master_server_address": "10.0.0.1:50061"}', encoding="utf-8")

            with patch("xtuner.v1.train.rl_trainer.get_logger") as mock_get_logger:
                RLColocateTrainerConfig(
                    train_worker_cfg=worker_cfg.model_copy(deep=True),
                    rollout_config=RolloutConfig(
                        model_path=str(model_dir),
                        context_length=1024,
                        payload_store=store_cfg.model_copy(deep=True),
                        extra_rollout_config={
                            "lmdeploy_kv_transfer_config": {
                                "kv_connector": "MooncakeStoreConnector",
                                "kv_role": "kv_both",
                                "kv_connector_extra_config": {"mooncake_config_path": str(shared_kv_json)},
                            }
                        },
                    ),
                    tokenizer_path=str(model_dir),
                    agent_loop_manager_cfg=AgentLoopManagerConfig(tasks=task_cfg),
                    load_from=str(model_dir),
                    total_train_steps=1,
                    train_batch_size=2,
                    resources=AcceleratorResourcesConfig(num_workers=1),
                )
                mock_get_logger.return_value.warning.assert_called_once()
                self.assertIn("10.0.0.1:50051", mock_get_logger.return_value.warning.call_args[0][0])

            with patch("xtuner.v1.train.rl_trainer.get_logger") as mock_get_logger:
                RLColocateTrainerConfig(
                    train_worker_cfg=worker_cfg.model_copy(deep=True),
                    rollout_config=RolloutConfig(
                        model_path=str(model_dir),
                        context_length=1024,
                        payload_store=store_cfg.model_copy(deep=True),
                        extra_rollout_config={
                            "lmdeploy_kv_transfer_config": {
                                "kv_connector": "MooncakeStoreConnector",
                                "kv_role": "kv_both",
                                "kv_connector_extra_config": {"mooncake_config_path": str(isolated_kv_json)},
                            }
                        },
                    ),
                    tokenizer_path=str(model_dir),
                    agent_loop_manager_cfg=AgentLoopManagerConfig(tasks=task_cfg),
                    load_from=str(model_dir),
                    total_train_steps=1,
                    train_batch_size=2,
                    resources=AcceleratorResourcesConfig(num_workers=1),
                )
                mock_get_logger.return_value.warning.assert_not_called()

        store, fake_dist, _ = _make_fake_mooncake_store()
        mgr = get_local_lease_manager()
        mgr.clear(delete=False)
        mgr.configure(deleter=store.release)
        try:
            ref = store.put(np.zeros((2, 1, 2), dtype=np.uint16), key="s1")
            mgr.retain([ref], "state:batch-1")
            state = RolloutState(
                message=[],
                rollout_id=1,
                session_id=77,
                status=Status.COMPLETED,
                routed_experts=[ref],
                routed_experts_shared=True,
                routed_experts_lease_owner="state:batch-1",
            )
            trainer = BaseRLTrainer.__new__(BaseRLTrainer)
            trainer._release_trace_sessions = lambda _sids: {"77"}
            trainer._release_train_batch_resources([[state]])
            self.assertEqual(fake_dist.objects, {})
            self.assertIsNone(state.routed_experts_lease_owner)
        finally:
            mgr.reset()

    def test_train_batch_resolves_phase2_trajectory_mm_and_critic_and_releases_leases(self) -> None:
        import tempfile
        from pathlib import Path

        import torch

        from xtuner.v1.data_proto.rl_data import TeacherTargets
        from xtuner.v1.rl.distillation import DistillationConfig, DistillationTrainerAdapter, RolloutTeacherConfig
        from xtuner.v1.rl.distillation.config import DistillationLossConfig
        from xtuner.v1.rl.trainer.critic_worker import CriticWorker
        from xtuner.v1.rl.trainer.pack import RankPlan
        from xtuner.v1.rl.trainer.train_batch import TrainBatch, iter_cpu_packs, resolve_pack_refs
        from xtuner.v1.train.rl_trainer import BaseRLTrainer

        store, fake_dist, _ = _make_fake_mooncake_store()
        mgr = get_local_lease_manager()
        mgr.clear(delete=False)
        mgr.configure(deleter=store.release)

        with tempfile.TemporaryDirectory() as tmp_dir:
            try:
                pixels = np.arange(12, dtype=np.float32).reshape(2, 6)
                videos = np.arange(6, dtype=np.float32).reshape(1, 6)
                px_ref = store.put_payload(pixels, kind="mm_pixel", key="mm:pixel_values")
                vd_ref = store.put_payload(videos, kind="mm_pixel", key="mm:pixel_values_videos")
                r3_arr = np.arange(12, dtype=np.uint16).reshape(3, 2, 2)
                r3_ref = store.put(r3_arr, key="r3:1")
                mgr.retain([px_ref, vd_ref], "mm:s1")
                mgr.retain([r3_ref], "state:r3-1")

                state = RolloutState(
                    message=[{"role": "user", "content": "hi"}],
                    rollout_id=1,
                    session_id=88,
                    status=Status.COMPLETED,
                    prompt_ids=[10, 11],
                    response_ids=[12, 13],
                    response_model_steps=[1, 2],
                    position_ids=np.arange(6, dtype=np.int64).reshape(3, 1, 2),
                    mm_info={
                        "pixel_values": px_ref,
                        "pixel_values_videos": vd_ref,
                        "image_grid_thw": np.array([[1, 2, 2]], dtype=np.int64),
                        "num_img_tokens": [2],
                    },
                    mm_lease_owner="mm:s1",
                    routed_experts=r3_ref,
                    routed_experts_lease_owner="state:r3-1",
                    teacher_targets=TeacherTargets(kind="sampled", tokens=[12, 13], logprobs=[-0.2, -0.3]),
                    reward={"score": 1.0},
                    extra_fields={"origin_data_source": "math"},
                )
                state.set_training_fields(
                    input_ids=[10, 11, 12, 13],
                    labels=[-100, -100, 12, 13],
                    logprobs=[0.0, 0.0, -0.4, -0.5],
                )
                externalize_rollout_state_trajectory(state, store, inplace=True)
                state.apply_response_mask([True, False])
                self.assertIsNone(state.input_ids)
                self.assertIsNone(state.labels)
                self.assertIsNotNone(state.trajectory_ref)

                adapter = DistillationTrainerAdapter(
                    DistillationConfig(
                        loss_config=DistillationLossConfig(policy_loss_cfg={"loss_type": "vanilla"}, loss_mode="k1"),
                        teachers=[RolloutTeacherConfig(name="t0", endpoints=["http://127.0.0.1:1234"])],
                        data_source_teacher_map={"math": "t0"},
                    )
                )
                batch = TrainBatch(
                    [state],
                    RankPlan(global_indices=(0,), steps=(((0,),),)),
                    {
                        "rollout_idx": 1,
                        "use_3d_position_ids": True,
                        "pack_loss_keys": ["rollout_logprobs"],
                        "has_routed_experts": True,
                    },
                    adapter,
                    pack_max_length=4,
                    model_cfg=self._language_cfg(),
                    teacher_loss_keys=["teacher_logprobs"],
                    distillation_config=adapter._config,
                    payload_store=store,
                )
                self.assertIsInstance(batch._samples[0].seq_ctx.pixel_values, PayloadRef)

                packs = list(
                    iter_cpu_packs(
                        batch,
                        [(0,)],
                        lambda seq_ctx: resolve_pack_refs(
                            seq_ctx,
                            model_cfg=self._language_cfg(),
                            pack_max_length=4,
                            payload_store=store,
                        ),
                    )
                )
                full_data = packs[0].full_data
                torch.testing.assert_close(full_data["shifted_labels"][:, :3], torch.tensor([[-100, 12, -100]]))
                torch.testing.assert_close(full_data["rollout_logprobs"][:, :3], torch.tensor([[0.0, -0.4, -0.5]]))
                torch.testing.assert_close(full_data["teacher_logprobs"][:, :3], torch.tensor([[0.0, -0.2, -0.3]]))
                torch.testing.assert_close(full_data["seq_ctx"].pixel_values, torch.from_numpy(pixels))
                torch.testing.assert_close(full_data["seq_ctx"].pixel_values_videos, torch.from_numpy(videos))
                torch.testing.assert_close(
                    full_data["seq_ctx"].rollout_routed_experts[:3], torch.from_numpy(r3_arr[:3])
                )

                critic_stub = SimpleNamespace(_payload_store=store)
                critic_packs = list(
                    iter_cpu_packs(
                        batch,
                        [(0,)],
                        lambda seq_ctx: CriticWorker._resolve_refs(critic_stub, seq_ctx),
                    )
                )
                torch.testing.assert_close(critic_packs[0].full_data["seq_ctx"].pixel_values, torch.from_numpy(pixels))
                self.assertIsNone(critic_packs[0].full_data["seq_ctx"].rollout_routed_experts)

                trainer = BaseRLTrainer.__new__(BaseRLTrainer)
                trainer._release_trace_sessions = lambda _sids: {"88"}
                trainer.tokenizer = SimpleNamespace(decode=lambda _ids: "unused", encode=lambda _s, **_kw: [])
                traj_path = Path(tmp_dir) / "traj.jsonl"
                trainer._save_trajectories([[state]], traj_path)
                self.assertTrue(traj_path.exists())

                trainer._release_train_batch_resources([[state]])
                self.assertEqual(fake_dist.objects, {})
                self.assertIsNone(state.mm_lease_owner)
                self.assertIsNone(state.trajectory_lease_owner)
                self.assertIsNone(state.routed_experts_lease_owner)
            finally:
                mgr.reset()


class TestVerifyReviewFixes(unittest.TestCase):
    def tearDown(self) -> None:
        get_local_lease_manager().reset()

    def test_local_reconfigure_rejects_active_conflict_and_closes_idle_store(self) -> None:
        closed_stores: list[str] = []

        class _ClosableStubStore:
            def __init__(self, tag: str) -> None:
                self.tag = tag

            def release(self, _ref: PayloadRef) -> None:
                return None

            def close(self) -> None:
                closed_stores.append(self.tag)

        cfg_a = PayloadStoreConfig(
            backend="mooncake",
            mooncake=MooncakeStoreConfig(master_server_address="10.0.0.1:50051", run_id="r1"),
        )
        cfg_b = PayloadStoreConfig(
            backend="mooncake",
            mooncake=MooncakeStoreConfig(master_server_address="10.0.0.2:50051", run_id="r2"),
        )
        mgr = LocalPayloadLeaseManager(store_config=cfg_a)
        mgr._store = _ClosableStubStore("store-a")  # type: ignore[assignment]
        ref = PayloadRef(
            backend="mooncake",
            kind="trajectory",
            payload={"k": "v"},
            nbytes=16,
            run_id="r1",
            lease_key="mooncake:trajectory:r1:0",
        )
        mgr.retain([ref], "owner-1")
        with self.assertRaisesRegex(RuntimeError, "Cannot reconfigure an active PayloadLeaseManager"):
            mgr.configure(cfg_b)

        mgr.release_owner("owner-1", delete=True)
        mgr.configure(cfg_b)
        self.assertEqual(closed_stores, ["store-a"])
        self.assertIsNone(mgr._store)

    def test_reset_response_preserves_trajectory_ref_when_hydration_fails(self) -> None:
        store, fake_dist, _ = _make_fake_mooncake_store(run_id="r-reset")
        mgr = get_local_lease_manager()
        mgr.reset()
        mgr.configure(deleter=store.release)

        state = RolloutState(
            message=[{"role": "user", "content": "retry me"}],
            rollout_id=301,
            uid=301,
            status=Status.COMPLETED,
            prompt_ids=[11, 12, 13],
            response="bad",
            response_ids=[21, 22],
            input_ids=[11, 12, 13, 21, 22],
            labels=[-100, -100, -100, 21, 22],
        )
        with patch("ray.is_initialized", return_value=False):
            externalize_rollout_state_trajectory(state, store, inplace=True)
            self.assertIsNone(state.prompt_ids)
            self.assertIsNotNone(state.trajectory_ref)
            self.assertEqual(len(fake_dist.objects), 1)

            with patch(
                "xtuner.v1.rl.rollout.storage.hydrate_rollout_state_trajectory",
                side_effect=RuntimeError("transient mooncake timeout"),
            ):
                with self.assertRaisesRegex(RuntimeError, "transient mooncake timeout"):
                    state.reset_response()

            # Prompt reference and lease must remain intact for retry.
            self.assertIsNotNone(state.trajectory_ref)
            self.assertIsNotNone(state.trajectory_lease_owner)
            self.assertEqual(len(fake_dist.objects), 1)

            with patch("xtuner.v1.rl.rollout.storage.payload_store._resolve_read_store", return_value=store):
                state.reset_response()
            self.assertEqual(state.prompt_ids, [11, 12, 13])
            self.assertEqual(state.tokens, [11, 12, 13])
            self.assertIsNone(state.trajectory_ref)
            self.assertIsNone(state.trajectory_lease_owner)
            self.assertEqual(fake_dist.objects, {})

    def test_lease_delete_failure_reports_false_and_retries_pending_deletes(self) -> None:
        attempts = {"count": 0}
        deleted_keys: list[str] = []

        def _flaky_deleter(ref: PayloadRef) -> None:
            attempts["count"] += 1
            if attempts["count"] == 1:
                raise RuntimeError("transient rpc error")
            deleted_keys.append(ref.resolved_lease_key())

        mgr = LocalPayloadLeaseManager(deleter=_flaky_deleter)
        ref = PayloadRef(
            backend="mooncake",
            kind="trajectory",
            payload={"manifest": "m1"},
            nbytes=32,
            lease_key="mooncake:trajectory:m1",
        )
        mgr.retain([ref], "traj:1")
        expired, undeleted, all_deleted = mgr.release_and_report([ref], "traj:1")
        self.assertEqual(len(expired), 1)
        self.assertEqual(len(undeleted), 1)
        self.assertFalse(all_deleted)
        self.assertEqual(mgr.pending_delete_count(), 1)
        self.assertEqual(deleted_keys, [])

        undeleted_retry, retry_ok = mgr.flush_pending_deletes()
        self.assertEqual(undeleted_retry, [])
        self.assertTrue(retry_ok)
        self.assertEqual(mgr.pending_delete_count(), 0)
        self.assertEqual(deleted_keys, ["mooncake:trajectory:m1"])

    def test_trace_store_validation_failure_does_not_leak_state_lease(self) -> None:
        from xtuner.v1.rl.rollout.trace_store import RolloutTraceStore

        raw_cls = getattr(RolloutTraceStore, "__ray_metadata__", None)
        trace_store = raw_cls.modified_class() if raw_cls is not None else RolloutTraceStore()
        mgr = get_local_lease_manager()
        mgr.reset()
        deleted: list[str] = []
        mgr.configure(deleter=lambda r: deleted.append(r.resolved_lease_key()))

        ref = PayloadRef(
            backend="mooncake",
            kind="routed_experts",
            payload={"k": "re-1"},
            dtype="uint16",
            shape=(2, 1, 2),
            nbytes=8,
            lease_key="mooncake:routed_experts:re-1",
        )
        with patch("ray.is_initialized", return_value=False):
            retain_payload_lease([ref], owner_id="trace:s-val")
            trie = trace_store.get_or_create("s-val")
            trie.insert(
                "Hello ",
                TokenizedSegment(
                    text="Hello ",
                    token_ids=[1, 2],
                    labels=[-100, -100],
                    logprobs=[0.0, 0.0],
                    expert_key=ref,
                    request_id="req-1",
                    model_step=0,
                    routed_experts_shared=True,
                ),
            )
            trie.insert(
                "Hello world",
                TokenizedSegment(
                    text="world",
                    token_ids=[3, 4],
                    labels=[3, 4],
                    logprobs=[-0.1, -0.2],
                    expert_key=ref,
                    request_id="req-1",
                    model_step=1,
                    routed_experts_shared=True,
                ),
            )

            with self.assertRaisesRegex(ValueError, "Transcript request IDs do not match"):
                trace_store.export_training_trace(
                    "s-val",
                    "Hello world",
                    expected_request_ids=["wrong-req"],
                    require_routed_experts=True,
                )
            self.assertEqual(mgr.owners_for(ref), {"trace:s-val"})

            exported = trace_store.export_training_trace(
                "s-val",
                "Hello world",
                expected_request_ids=["req-1"],
                require_routed_experts=True,
            )
            owner = exported["routed_experts_lease_owner"]
            self.assertEqual(mgr.owners_for(ref), {"trace:s-val", owner})
            release_payload_owner(owner)
            self.assertEqual(mgr.owners_for(ref), {"trace:s-val"})
            release_payload_owner("trace:s-val")
            self.assertEqual(deleted, ["mooncake:routed_experts:re-1"])

    def test_externalized_trajectory_supervised_tokens_parity_with_tool_holes(self) -> None:
        store, fake_dist, _ = _make_fake_mooncake_store(run_id="r-sup")
        mgr = get_local_lease_manager()
        mgr.reset()
        mgr.configure(deleter=store.release)

        def _make_state() -> RolloutState:
            st = RolloutState(
                message=[{"role": "user", "content": "code"}],
                rollout_id=401,
                uid=401,
                status=Status.COMPLETED,
                prompt_ids=[1, 2],
                response="a b",
                response_ids=[101, 999, 102],
                response_model_steps=[0, 0, 1],
            )
            # Token 999 is a Tool Observation hole (-100) inside the response suffix.
            st.set_training_fields(
                input_ids=[1, 2, 101, 999, 102],
                labels=[-100, -100, 101, -100, 102],
                logprobs=[0.0, 0.0, -0.1, 0.0, -0.2],
            )
            return st

        with patch("ray.is_initialized", return_value=False):
            for mask_seq in (
                [[True, True, True]],
                [[True, True, False]],
                [[False, True, False]],
                [[True, True, True], [False, True, True]],
            ):
                in_memory = _make_state()
                externalized = _make_state()
                externalize_rollout_state_trajectory(externalized, store, inplace=True)
                self.assertEqual(externalized.response_supervision_mask, [True, False, True])

                for mask in mask_seq:
                    in_memory.apply_response_mask(mask)
                    externalized.apply_response_mask(mask)
                    self.assertEqual(
                        externalized.train_meta.supervised_tokens,
                        in_memory.train_meta.supervised_tokens,
                    )
                    self.assertEqual(externalized.train_meta, in_memory.train_meta)

                hydrated = hydrate_rollout_state_trajectory(externalized, store=store, inplace=False)
                self.assertEqual(hydrated.labels, in_memory.labels)
                hydrated.validate_training()
                release_payload_owner(externalized.trajectory_lease_owner)
            self.assertEqual(fake_dist.objects, {})

    def test_session_server_atomic_insert_batch_rolls_back_delta_on_second_failure(self) -> None:
        async def run() -> None:
            store, fake_dist, _ = _make_fake_mooncake_store(run_id="r-atomic")
            mgr = get_local_lease_manager()
            mgr.reset()
            mgr.configure(deleter=store.release)

            trie = Trie()
            server = SessionServer.__new__(SessionServer)
            server.tokenizer = _dummy_tokenizer()
            server.stop_word = "<eos>"
            server.enable_return_routed_experts = True
            server.supports_routed_experts_start_len = True
            server.payload_store = store
            server.store = SimpleNamespace(
                search=SimpleNamespace(remote=AsyncMock(side_effect=lambda _sid, key, **kw: trie.search(key, **kw))),
                insert=SimpleNamespace(remote=AsyncMock(side_effect=lambda _sid, key, value: trie.insert(key, value))),
                insert_batch=SimpleNamespace(
                    remote=AsyncMock(side_effect=lambda _sid, items: trie.insert_batch(items))
                ),
            )

            req = {
                "model": "m",
                "session_id": "sess-atomic",
                "messages": [{"role": "user", "content": "a b"}],
            }
            old_prompt = server.tokenizer.apply_chat_template(
                req["messages"], add_generation_prompt=True, tokenize=False
            )
            new_prompt = server.tokenizer.apply_chat_template(
                [*req["messages"], {"role": "assistant", "content": "a"}],
                add_generation_prompt=False,
                tokenize=False,
            )
            # Pre-populate ONLY new_prompt (2nd insert target) so 1st insert (old_prompt/delta)
            # succeeds initially and 2nd insert (new_prompt/response) conflicts.
            trie.insert(
                new_prompt,
                TokenizedSegment(
                    text="preexisting",
                    token_ids=[1],
                    labels=[1],
                    logprobs=[-0.1],
                    request_id="req-existing",
                    model_step=0,
                ),
            )

            delta_ids = server.tokenizer.encode(old_prompt, add_special_tokens=False)
            output_ids = [1, 2]
            expected_rows = len(delta_ids) + len(output_ids) - 1
            raw_r3 = np.arange(expected_rows * 2, dtype=np.uint16).reshape(expected_rows, 1, 2)
            resp = {
                "choices": [
                    {
                        "message": {"role": "assistant", "content": "a"},
                        "finish_reason": "stop",
                        "output_ids": output_ids,
                        "output_token_logprobs": [[-0.1, 1], [-0.2, 2]],
                        "routed_experts": raw_r3,
                    }
                ]
            }
            with patch("ray.is_initialized", return_value=False):
                with self.assertRaisesRegex(ValueError, "Conflicting trace write"):
                    await server.on_response(
                        resp,
                        session_server_module.FMT_OPENAI,
                        req,
                        lease=SimpleNamespace(request_id="req-new", model_step=0),
                    )
                # Neither delta node nor either Mooncake object may survive after atomic rollback.
                self.assertEqual(trie.keys(), [new_prompt])
                self.assertEqual(fake_dist.objects, {})
                self.assertEqual(mgr.active_count(), 0)

        asyncio.run(run())

    def test_merge_incremental_r3_preserves_history_when_put_fails(self) -> None:
        from xtuner.v1.rl.rollout.utils import merge_incremental_routed_experts

        async def run() -> None:
            store, fake_dist, _ = _make_fake_mooncake_store(run_id="r-merge")
            mgr = get_local_lease_manager()
            mgr.reset()
            mgr.configure(deleter=store.release)

            with patch("ray.is_initialized", return_value=False):
                hist_arr = np.arange(6, dtype=np.uint16).reshape(3, 1, 2)
                cur_arr = np.arange(6, 10, dtype=np.uint16).reshape(2, 1, 2)
                hist_ref = store.put(hist_arr, key="hist")
                cur_ref = store.put(cur_arr, key="cur")
                retain_payload_lease([hist_ref, cur_ref], owner_id="rollout:77")
                self.assertEqual(len(fake_dist.objects), 2)

                with patch.object(store, "put", side_effect=RuntimeError("mooncake out of space")):
                    with self.assertRaisesRegex(RuntimeError, "mooncake out of space"):
                        await merge_incremental_routed_experts(
                            hist_ref,
                            cur_ref,
                            start_len=3,
                            total_len=5,
                            payload_store=store,
                            lease_owner="rollout:77",
                            key="merged",
                        )

                # Both old objects and leases must still be intact for retry!
                self.assertEqual(len(fake_dist.objects), 2)
                self.assertEqual(mgr.owners_for(hist_ref), {"rollout:77"})
                self.assertEqual(mgr.owners_for(cur_ref), {"rollout:77"})

                # Subsequent retry succeeds and releases the old refs cleanly.
                merged_ref = await merge_incremental_routed_experts(
                    hist_ref,
                    cur_ref,
                    start_len=3,
                    total_len=5,
                    payload_store=store,
                    lease_owner="rollout:77",
                    key="merged",
                )
                self.assertEqual(len(fake_dist.objects), 1)
                self.assertEqual(mgr.owners_for(merged_ref), {"rollout:77"})
                np.testing.assert_array_equal(store.get(merged_ref), np.concatenate([hist_arr, cur_arr], axis=0))

                # Also verify PartialRolloutHandler.postprocess preserves history on PUT failure.
                state = RolloutState(
                    message=[{"role": "user", "content": "partial"}],
                    rollout_id=78,
                    uid=78,
                    prompt_ids=[1, 2],
                    response="ab",
                    response_ids=[3, 4, 5, 6],
                    logprobs=[-0.1, -0.1, -0.1, -0.1],
                    routed_experts=merged_ref,
                    routed_experts_lease_owner="rollout:77",
                )
                next_suffix = np.arange(10, 14, dtype=np.uint16).reshape(2, 1, 2)
                next_ref = store.put(next_suffix, key="next")
                retain_payload_lease([next_ref], owner_id="rollout:77")
                handler = PartialRolloutHandler(payload_store=store)
                with patch.object(store, "put", side_effect=RuntimeError("transient put failure")):
                    with self.assertRaisesRegex(RuntimeError, "transient put failure"):
                        await handler.postprocess(
                            state,
                            response="cd",
                            response_ids=[7, 8],
                            logprobs=[-0.2, -0.2],
                            routed_experts=next_ref,
                            finish_reason="stop",
                            status=Status.COMPLETED,
                            prompt_tokens=6,
                            completion_tokens=2,
                            routed_experts_start_len=5,
                        )
                self.assertIs(state.routed_experts, merged_ref)
                self.assertEqual(len(fake_dist.objects), 2)

        asyncio.run(run())

    def test_local_lease_manager_rejects_retain_during_concurrent_delete(self) -> None:
        import threading

        entered_delete = threading.Event()
        allow_finish = threading.Event()
        delete_calls: list[str] = []

        def _slow_deleter(ref: PayloadRef) -> None:
            delete_calls.append(ref.resolved_lease_key())
            entered_delete.set()
            allow_finish.wait(timeout=5.0)

        mgr = LocalPayloadLeaseManager(deleter=_slow_deleter)
        ref = PayloadRef(
            backend="mooncake",
            kind="trajectory",
            payload={"k": "race"},
            nbytes=16,
            lease_key="mooncake:trajectory:race",
        )
        mgr.retain([ref], "owner-1")

        t_del = threading.Thread(target=lambda: mgr.release([ref], "owner-1", delete=True))
        t_del.start()
        self.assertTrue(entered_delete.wait(timeout=5.0))
        try:
            with self.assertRaisesRegex(RuntimeError, "while deletion is in progress"):
                mgr.retain([ref], "owner-2")
            # Concurrent flush must not invoke deleter a second time for the same in-flight key.
            undeleted, ok = mgr.flush_pending_deletes()
            self.assertEqual(undeleted, [])
            self.assertTrue(ok)
            self.assertEqual(len(delete_calls), 1)
        finally:
            allow_finish.set()
            t_del.join(timeout=5.0)
        self.assertEqual(mgr.active_count(), 0)
        self.assertEqual(mgr.pending_delete_count(), 0)

    def test_get_configured_store_config_does_not_fallback_across_runs_and_handles_none_run_id(self) -> None:
        with patch("ray.is_initialized", return_value=False):
            cfg_none = PayloadStoreConfig(backend="mooncake")
            self.assertEqual(cfg_none.resolved_run_id(), "")
            configure_lease_manager(cfg_none)

            cfg_a = PayloadStoreConfig(
                backend="mooncake",
                mooncake=MooncakeStoreConfig(master_server_address="10.0.0.1:50051", run_id="run-A"),
            )
            configure_lease_manager(cfg_a)
            self.assertIs(get_configured_store_config(run_id="run-A"), cfg_a)
            self.assertIsNone(get_configured_store_config(run_id="run-B"))
            self.assertIs(get_configured_store_config(run_id=None), cfg_a)

    def test_sampler_rolls_back_mm_refs_on_retain_failure(self) -> None:
        from xtuner.v1.rl.agent_loop_manager.sampler import _DatasetSampler

        store, fake_dist, _ = _make_fake_mooncake_store(run_id="r-sampler")
        mgr = get_local_lease_manager()
        mgr.reset()
        mgr.configure(deleter=store.release)

        def _make_loader():
            state = RolloutState(
                message=[{"role": "user", "content": "img"}],
                mm_info={"pixel_values": np.ones((2, 4), dtype=np.float32)},
            )
            return [[state]]

        with (
            patch("ray.is_initialized", return_value=False),
            patch("xtuner.v1.rl.agent_loop_manager.sampler._resolve_mm_store", return_value=store),
        ):
            # Case 1: retain fails on the very first copy -> direct store release cleans up.
            sampler1 = _DatasetSampler(dataloader=_make_loader(), prompt_repeat_k=3)  # type: ignore[arg-type]
            with patch(
                "xtuner.v1.rl.agent_loop_manager.sampler.retain_payload_lease",
                side_effect=RuntimeError("lease rpc failed on 1st"),
            ):
                with self.assertRaisesRegex(RuntimeError, "lease rpc failed on 1st"):
                    sampler1.sample_from_dataloader()
            self.assertEqual(fake_dist.objects, {})

            # Case 2: retain succeeds on 1st copy, fails on 2nd copy -> releasing 1st owner cleans up.
            calls = {"n": 0}

            def _fail_second(refs, *, owner_id: str) -> int:
                calls["n"] += 1
                if calls["n"] == 2:
                    raise RuntimeError("lease rpc failed on 2nd")
                return retain_payload_lease(refs, owner_id=owner_id)

            sampler2 = _DatasetSampler(dataloader=_make_loader(), prompt_repeat_k=3)  # type: ignore[arg-type]
            with patch("xtuner.v1.rl.agent_loop_manager.sampler.retain_payload_lease", side_effect=_fail_second):
                with self.assertRaisesRegex(RuntimeError, "lease rpc failed on 2nd"):
                    sampler2.sample_from_dataloader()
            self.assertEqual(fake_dist.objects, {})
            self.assertEqual(mgr.active_count(), 0)

    def test_replay_buffer_snapshot_and_restore_reuses_single_mooncake_client(self) -> None:
        store, fake_dist, _ = _make_fake_mooncake_store(run_id="r-reuse")
        cfg = PayloadStoreConfig(
            backend="mooncake",
            mooncake=MooncakeStoreConfig(master_server_address="127.0.0.1:50051", run_id="r-reuse"),
        )
        mgr = get_local_lease_manager()
        mgr.reset()
        mgr.configure(cfg, deleter=store.release)

        created_count = {"n": 0}
        closed_count = {"n": 0}

        class _CountingProxyStore:
            backend = "mooncake"

            def __init__(self, inner: MooncakePayloadStore) -> None:
                self._inner = inner

            def put(self, *args, **kwargs):
                return self._inner.put(*args, **kwargs)

            def put_payload(self, *args, **kwargs):
                return self._inner.put_payload(*args, **kwargs)

            def put_bundle(self, *args, **kwargs):
                return self._inner.put_bundle(*args, **kwargs)

            def get(self, ref):
                return self._inner.get(ref)

            def get_bundle(self, ref):
                return self._inner.get_bundle(ref)

            def release(self, ref):
                return self._inner.release(ref)

            def close(self) -> None:
                closed_count["n"] += 1

        def _fake_create_store(_cfg, **_kwargs):
            created_count["n"] += 1
            return _CountingProxyStore(store)

        with patch("ray.is_initialized", return_value=False):
            states = []
            for idx in range(3):
                r3_ref = store.put(np.full((2, 1, 2), idx, dtype=np.uint16), key=f"r3:{idx}")
                px_ref = store.put_payload(
                    np.full((2, 2), float(idx), dtype=np.float32), kind="mm_pixel", key=f"px:{idx}"
                )
                st = RolloutState(
                    message=[{"role": "user", "content": f"q{idx}"}],
                    rollout_id=500 + idx,
                    uid=500 + idx,
                    status=Status.COMPLETED,
                    prompt_ids=[1, 2],
                    response="ok",
                    response_ids=[3, 4],
                    input_ids=[1, 2, 3, 4],
                    labels=[-100, -100, 3, 4],
                    routed_experts=r3_ref,
                    mm_info={"pixel_values": px_ref},
                )
                externalize_rollout_state_trajectory(st, store, inplace=True)
                states.append(st)

            with patch("xtuner.v1.rl.rollout.storage.lease.create_payload_store", side_effect=_fake_create_store):
                from xtuner.v1.rl.rollout.storage import close_shared_payload_stores

                close_shared_payload_stores()
                try:
                    snap = _snapshot_nested_objectrefs(states)
                    self.assertEqual(created_count["n"], 1)
                    self.assertEqual(closed_count["n"], 0)

                    restored = _restore_nested_objectrefs(snap)
                    self.assertEqual(created_count["n"], 2)
                    self.assertEqual(closed_count["n"], 0)
                    self.assertEqual(len(restored), 3)
                finally:
                    close_shared_payload_stores()
                    self.assertEqual(closed_count["n"], 2)
