"""CPU unit tests for per-rank compile cache isolation, critic warmup, and DeepEP error dump."""

from __future__ import annotations

import os
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from xtuner.v1.module.dispatcher.deepep import DeepEPDispatcher
from xtuner.v1.rl.distillation import DistillationTrainerAdapter
from xtuner.v1.rl.trainer.critic_worker import CriticWorker
from xtuner.v1.rl.trainer.pack import RankPlan
from xtuner.v1.rl.trainer.train_batch import TrainBatch
from xtuner.v1.rl.utils.ray_accelerator_worker import AutoAcceleratorWorkers


class TestPerRankCompileCacheIsolation(unittest.TestCase):
    def test_from_placement_group_injects_isolated_cache_env_and_preserves_runtime_env(self):
        captured_options: list[dict] = []

        class _FakeRemoteHandle:
            def remote(self, *args, **kwargs):
                return (args, kwargs)

        class _FakeActorClass:
            _default_options = {
                "runtime_env": {
                    "working_dir": "/tmp/demo",
                    "env_vars": {
                        "RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES": "1",
                        "CUSTOM_KEEP": "yes",
                    },
                }
            }

            @classmethod
            def options(cls, **kwargs):
                captured_options.append(kwargs)
                return _FakeRemoteHandle()

        fake_pg = object()
        with (
            patch.dict(os.environ, {"XTUNER_PER_RANK_CACHE_ROOT": "/tmp/custom_cache"}, clear=False),
            patch.object(AutoAcceleratorWorkers, "get_pg_options", return_value={"num_cpus": 0.01, "num_gpus": 0.01}),
            patch.object(AutoAcceleratorWorkers, "get_device_type", return_value="GPU"),
            patch.object(AutoAcceleratorWorkers, "get_spmd_info", return_value=([3, 1, 2], "127.0.0.1", 29500, 3)),
        ):
            workers, rank_bundles = AutoAcceleratorWorkers.from_placement_group(_FakeActorClass, {"cfg": 1}, fake_pg)

        self.assertEqual(len(workers), 3)
        self.assertEqual(rank_bundles, [(0, 3), (1, 1), (2, 2)])
        # Original _default_options must not be mutated.
        self.assertNotIn("TRITON_CACHE_DIR", _FakeActorClass._default_options["runtime_env"]["env_vars"])

        cache_keys = (
            "TRITON_CACHE_DIR",
            "TILELANG_CACHE_DIR",
            "TORCHINDUCTOR_CACHE_DIR",
            "PYTORCH_KERNEL_CACHE_PATH",
        )
        seen_paths: dict[str, set[str]] = {k: set() for k in cache_keys}
        for rank, opts in enumerate(captured_options):
            rt_env = opts["runtime_env"]
            self.assertEqual(rt_env["working_dir"], "/tmp/demo")
            env_vars = rt_env["env_vars"]
            self.assertEqual(env_vars["RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES"], "1")
            self.assertEqual(env_vars["CUSTOM_KEEP"], "yes")
            self.assertEqual(env_vars["TRITON_CACHE_DIR"], f"/tmp/custom_cache/cache_rank_{rank}/triton")
            self.assertEqual(env_vars["TILELANG_CACHE_DIR"], f"/tmp/custom_cache/cache_rank_{rank}/tilelang")
            self.assertEqual(env_vars["TORCHINDUCTOR_CACHE_DIR"], f"/tmp/custom_cache/cache_rank_{rank}/inductor")
            self.assertEqual(env_vars["PYTORCH_KERNEL_CACHE_PATH"], f"/tmp/custom_cache/cache_rank_{rank}/torch_kernels")
            for k in cache_keys:
                seen_paths[k].add(env_vars[k])

        for k in cache_keys:
            self.assertEqual(len(seen_paths[k]), 3)


class TestDeepEPDispatchErrorDump(unittest.TestCase):
    def test_dispatch_logs_diagnostics_on_exception_and_reraises(self):
        dispatcher = DeepEPDispatcher.__new__(DeepEPDispatcher)
        dispatcher._virtual_n_experts = 16
        dispatcher._process_group = MagicMock()
        dispatcher._layer_idx = 7
        dispatcher._dispatch_seq = 0
        DeepEPDispatcher._pack_ordinal = 3

        pre_dispatched = {
            "hidden_states": torch.zeros(2, 4),
            "topk_ids": torch.zeros(2, 2, dtype=torch.int64),
            "topk_weights": torch.ones(2, 2),
            "forward_finished_event": None,
            "backward_previous_event": None,
        }

        try:
            with (
                patch("xtuner.v1.module.dispatcher.deepep._async_dispatch", side_effect=RuntimeError("boom-deepep")),
                patch("xtuner.v1.module.dispatcher.deepep.logger.error") as mock_error,
            ):
                with self.assertRaisesRegex(RuntimeError, "boom-deepep"):
                    dispatcher.dispatch(
                        pre_dispatched=pre_dispatched,  # type: ignore[arg-type]
                        topk_weights=pre_dispatched["topk_weights"],
                    )
        finally:
            DeepEPDispatcher._pack_ordinal = None

        mock_error.assert_called_once()
        msg = mock_error.call_args.args[0]
        self.assertIn("pack_ordinal=3", msg)
        self.assertIn("layer_idx=7", msg)
        self.assertIn("dispatch_seq=1", msg)
        self.assertIn("enter_monotonic_ns=", msg)
        self.assertIn("err_monotonic_ns=", msg)
        self.assertIn("boom-deepep", msg)


class TestCriticWarmupCollect(unittest.TestCase):
    @staticmethod
    def _make_critic(sp_size: int = 1) -> tuple[CriticWorker, list]:
        critic = CriticWorker.__new__(CriticWorker)
        critic.sp_mesh = SimpleNamespace(size=lambda: sp_size)
        critic.device = torch.device("cpu")
        critic.config = SimpleNamespace(offload_rollout_routed_experts=False)
        critic.engine = SimpleNamespace(_maybe_precompute_float8_dynamic_scale_for_fsdp=MagicMock())
        critic._collect_warmed_up = False
        seen_seqs: list = []

        def _fake_forward_only(seq_ctx):
            seen_seqs.append(seq_ctx)
            return torch.zeros(1, seq_ctx.input_ids.shape[1], 1)

        critic.forward_only = _fake_forward_only  # type: ignore[method-assign]
        return critic, seen_seqs

    def test_warmup_collect_1d_and_3d_position_ids_and_fallback_length(self):
        critic_1d, seen_1d = self._make_critic(sp_size=1)
        batch_1d = SimpleNamespace(attrs={"use_3d_position_ids": False})
        critic_1d._warmup_collect(batch_1d)  # type: ignore[arg-type]
        self.assertTrue(critic_1d._collect_warmed_up)
        self.assertEqual(len(seen_1d), 1)
        self.assertEqual(tuple(seen_1d[0].input_ids.shape), (1, 1024))
        self.assertEqual(tuple(seen_1d[0].position_ids.shape), (1, 1024))

        critic_3d, seen_3d = self._make_critic(sp_size=1)
        batch_3d = SimpleNamespace(attrs={"use_3d_position_ids": True, "pack_max_length": 256})
        critic_3d._warmup_collect(batch_3d)  # type: ignore[arg-type]
        self.assertTrue(critic_3d._collect_warmed_up)
        self.assertEqual(len(seen_3d), 1)
        self.assertEqual(tuple(seen_3d[0].input_ids.shape), (1, 256))
        self.assertEqual(tuple(seen_3d[0].position_ids.shape), (3, 1, 256))

        critic_attr, seen_attr = self._make_critic(sp_size=1)
        critic_attr._pack_max_length = 512  # type: ignore[attr-defined]
        critic_attr._warmup_collect(SimpleNamespace(attrs={"use_3d_position_ids": False, "pack_max_length": 256}))  # type: ignore[arg-type]
        self.assertEqual(tuple(seen_attr[0].input_ids.shape), (1, 512))

    def test_collect_values_warms_up_only_once_and_resets_pack_ordinal(self):
        critic, seen = self._make_critic(sp_size=1)
        observed_ordinals: list[int | None] = []
        orig_forward = critic.forward_only

        def _tracking_forward(seq_ctx):
            observed_ordinals.append(DeepEPDispatcher._pack_ordinal)
            return orig_forward(seq_ctx)

        critic.forward_only = _tracking_forward  # type: ignore[method-assign]

        rank_plan = RankPlan(global_indices=(), steps=(((),),))
        batch = TrainBatch(
            [],
            rank_plan,
            {
                "rollout_idx": 0,
                "use_3d_position_ids": False,
                "pack_loss_keys": ["returns", "old_values"],
                "has_routed_experts": False,
            },
            DistillationTrainerAdapter(None),
            pack_max_length=16,
            model_cfg=SimpleNamespace(n_routed_experts=0),
            teacher_loss_keys=[],
            distillation_config=None,
        )

        critic.collect_values(batch, return_values=False)
        critic.collect_values(batch, return_values=False)

        # Call 1: warmup (ordinal=None) + 1 pack (ordinal=0)
        # Call 2: no warmup + 1 pack (ordinal=0)
        self.assertEqual(len(seen), 3)
        self.assertEqual(observed_ordinals, [None, 0, 0])
        self.assertIsNone(DeepEPDispatcher._pack_ordinal)


if __name__ == "__main__":
    unittest.main()
