"""Pure Top-K OPD gating and the ActorWorker fast path end to end."""

from __future__ import annotations

import logging
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from xtuner.v1.data_proto import SequenceContext
from xtuner.v1.loss import LogProbConfig
from xtuner.v1.rl.loss import DistillationLossConfig, GRPOLossConfig
from xtuner.v1.rl.rollout_is import RolloutImportanceSampling
from xtuner.v1.rl.trainer.actor_worker import ActorWorker
from xtuner.v1.rl.utils import gather_logprobs


VOCAB = 17
DIM = 6
TOPK = 2


def _loss_config(**overrides) -> DistillationLossConfig:
    values: dict = {
        "policy_loss_cfg": dict(cliprange_high=0.28, cliprange_low=0.2, loss_type="vanilla"),
        "loss_mode": "reverse",
        "use_policy_gradient": False,
        "task_adv_weight": 0.0,
        "top_k": TOPK,
        "mode": "eager",
    }
    values.update(overrides)
    return DistillationLossConfig(**values)


class TestRequiresOldLogprobs(unittest.TestCase):
    def test_pure_topk_does_not_require_old_logprobs(self) -> None:
        self.assertFalse(_loss_config().requires_old_logprobs)

    def test_policy_gradient_requires_old_logprobs(self) -> None:
        config = _loss_config(loss_mode="k1", use_policy_gradient=True, top_k=None)
        self.assertTrue(config.requires_old_logprobs)

    def test_task_advantage_requires_old_logprobs(self) -> None:
        self.assertTrue(_loss_config(task_adv_weight=0.5).requires_old_logprobs)

    def test_reference_kl_requires_old_logprobs(self) -> None:
        self.assertTrue(_loss_config(use_kl_loss=True).requires_old_logprobs)

    def test_rollout_is_threshold_requires_old_logprobs(self) -> None:
        config = _loss_config(rollout_is=RolloutImportanceSampling(rollout_is_threshold=(2.0, 0.5)))
        self.assertTrue(config.requires_old_logprobs)

    def test_custom_policy_loss_requires_old_logprobs(self) -> None:
        # A custom policy loss cannot prove old logprobs are unused.
        config = _loss_config(policy_loss_cfg=dict(cliprange_high=0.28, cliprange_low=0.2, loss_type="custom.pg_loss"))
        self.assertTrue(config.requires_old_logprobs)

    def test_mask_pg_does_not_require_old_logprobs(self) -> None:
        config = _loss_config(policy_loss_cfg=dict(cliprange_high=0.28, cliprange_low=0.2, loss_type="mask_pg"))
        self.assertFalse(config.requires_old_logprobs)

    def test_other_losses_require_old_logprobs(self) -> None:
        grpo = GRPOLossConfig(policy_loss_cfg={"loss_type": "vanilla"})
        self.assertTrue(grpo.requires_old_logprobs)


class _FakeSpMesh:
    def size(self) -> int:
        return 1


class _FakeEngine:
    """Deterministic CPU student that runs the real loss contexts."""

    def __init__(self) -> None:
        torch.manual_seed(0)
        self.head = torch.nn.Linear(DIM, VOCAB, bias=False)
        self.forward_only_calls = 0
        self.train_step_calls = 0
        # One list of loss contexts per optimizer step, kept for assertions.
        self.step_contexts: list[list] = []

    @staticmethod
    def _hidden(seq_len: int) -> torch.Tensor:
        return torch.zeros(1, seq_len, DIM)

    def _maybe_precompute_float8_dynamic_scale_for_fsdp(self) -> None:
        pass

    def forward_only(self, *, seq_ctx, loss_ctx):
        self.forward_only_calls += 1
        labels = loss_ctx.loss_kwargs.shifted_labels
        return {"loss": gather_logprobs(self.head(self._hidden(labels.size(1))).float(), labels)}

    def train_step(self, *, data_batches):
        self.train_step_calls += 1
        contexts = []
        total = 0.0
        extra_info = None
        for item in data_batches:
            ctx = item["loss_ctx"]["lm"]
            contexts.append(ctx)
            hidden = self._hidden(ctx.loss_kwargs.shifted_labels.size(1))
            loss, (_, extra_info) = ctx.forward(hidden, self.head.weight)
            total += float(loss.detach())
        self.step_contexts.append(contexts)
        return {"total_loss": total, "logs_info": {}, "extra_info": extra_info}

    def clip_grad_norm(self) -> torch.Tensor:
        return torch.tensor(1.0)

    def step_optimizer(self, grad_norm) -> bool:
        return True


class _FakeBatch:
    """Materializes one-sample packs with the fields the recipe consumes."""

    def __init__(self, steps: list[list[int]], *, rollout_idx: int = 3) -> None:
        self.plan = SimpleNamespace(steps=[[(index,) for index in step] for step in steps])
        self.attrs = {"rollout_idx": rollout_idx}
        self._samples = [self._sample(index) for index in range(sum(len(step) for step in steps))]

    @staticmethod
    def _sample(seed: int) -> dict:
        generator = torch.Generator().manual_seed(seed)
        input_ids = torch.randint(0, VOCAB, (1, 8), generator=generator)
        labels = torch.randint(0, VOCAB, (1, 8), generator=generator)
        labels[:, :2] = -100
        return {
            "seq_ctx": SequenceContext.from_input_ids((input_ids,), device="cpu"),
            "shifted_labels": labels,
            "advantages": torch.zeros(1, 8),
            "rollout_logprobs": torch.full((1, 8), -0.5),
            "teacher_logprobs": torch.log_softmax(torch.randn(1, 8, TOPK, generator=generator), dim=-1),
            "target_token_ids": torch.randint(0, VOCAB, (1, 8, TOPK), generator=generator),
        }

    def require_targets(self, role: str) -> None:
        pass

    def materialize(self, indices: tuple[int, ...]):
        from xtuner.v1.rl.trainer.train_batch import FullPack

        row = self._samples[indices[0]]
        return FullPack(
            indices=tuple(indices),
            lengths=(row["shifted_labels"].size(1),),
            full_data=dict(row),
        )


def _make_worker(config: DistillationLossConfig, engine: _FakeEngine) -> ActorWorker:
    worker = ActorWorker.__new__(ActorWorker)
    worker.config = SimpleNamespace(loss_cfg=config, model_cfg=object(), pack_max_length=8)
    worker.loss_cfg = config
    worker.device = "cpu"
    worker.rank = 0
    worker.logger = logging.getLogger("test_actor_worker_fast_path")
    worker.sp_mesh = _FakeSpMesh()
    worker.engine = engine
    worker.logprob_cfg = LogProbConfig(chunk_size=None, mode="eager")
    worker.lr_scheduler = None
    worker._has_ref = False
    worker._train_teacher_manager = None
    worker._skip_old_logprobs_forward = not config.requires_old_logprobs
    worker.mtp_cfgs = []
    worker._mtp_trainable_parameters = []
    worker._sft_dataloader = None
    worker._rollout_steps_per_sft = 1000
    worker._rollout_step = 0
    worker._global_train_step = 0
    worker._global_grad_tokens = None
    worker._profile_step = set()
    worker._profile_time = False
    worker._profile_memory = False
    worker.log_dir = None
    return worker


def _run_fit(worker: ActorWorker, batch: _FakeBatch):
    with (
        patch(
            "xtuner.v1.rl.trainer.role_worker.DEVICE_MODULE",
            SimpleNamespace(reset_peak_memory_stats=lambda: None),
        ),
        patch("xtuner.v1.rl.trainer.role_worker.DEVICE", "cpu"),
        patch("xtuner.v1.rl.trainer.role_worker.get_device_memory_stats", return_value={}),
        patch("torch.distributed.all_reduce", lambda *args, **kwargs: None),
    ):
        return worker.fit(batch)


class TestActorWorkerFastPath(unittest.TestCase):
    def test_fast_path_matches_step0_metrics_of_the_normal_path(self) -> None:
        fast_engine = _FakeEngine()
        fast_worker = _make_worker(_loss_config(), fast_engine)
        with self.assertLogs(fast_worker.logger, level="INFO") as logs:
            fast_result = _run_fit(fast_worker, _FakeBatch([[0, 1], [2]]))
        self.assertTrue(any("[step0-sample]" in line for line in logs.output))

        # The fast path never recomputes old logprobs.
        self.assertEqual(fast_engine.forward_only_calls, 0)
        self.assertEqual(fast_engine.train_step_calls, 2)
        self.assertIsNone(fast_worker._global_grad_tokens)

        # Step 0 captured and consumed its logprobs; step 1 neither captured
        # nor retained any chunk.
        step0_ctxs, step1_ctxs = fast_engine.step_contexts
        self.assertEqual(len(step0_ctxs), 2)
        self.assertTrue(all(ctx._start_logprobs_chunks == [] for ctx in step0_ctxs))
        self.assertTrue(all(ctx.loss_kwargs.old_logprobs is not None for ctx in step0_ctxs))
        self.assertEqual(len(step1_ctxs), 1)
        self.assertTrue(all(ctx._start_logprobs_chunks == [] for ctx in step1_ctxs))
        self.assertFalse(step1_ctxs[0].capture_start_logprobs)

        # The normal path scores the same step-0 packs for comparison.
        normal_engine = _FakeEngine()
        normal_config = _loss_config(rollout_is=RolloutImportanceSampling(rollout_is_threshold=(2.0, 0.5)))
        normal_worker = _make_worker(normal_config, normal_engine)
        normal_result = _run_fit(normal_worker, _FakeBatch([[0, 1]]))
        self.assertEqual(normal_engine.forward_only_calls, 2)
        self.assertIsNotNone(normal_worker._global_grad_tokens)

        self.assertAlmostEqual(fast_result["train_entropy"], normal_result["train_entropy"], places=6)
        self.assertAlmostEqual(fast_result["rollout_entropy"], normal_result["rollout_entropy"], places=6)
        fast_mismatch = fast_result["mismatch_metrics"]
        normal_mismatch = normal_result["mismatch_metrics"]
        self.assertEqual(sorted(fast_mismatch), sorted(normal_mismatch))
        for key, value in fast_mismatch.items():
            if isinstance(value, float):
                self.assertAlmostEqual(value, normal_mismatch[key], places=6)

        # finalize_metrics stays clean without the old-logprob ratio keys.
        train_metrics = fast_result["train_metrics"][0]
        self.assertIn("reduced_distillation_kl", train_metrics)
        self.assertIn("reduced_topk_opd_kl", train_metrics)
        self.assertFalse(any(key.startswith("reduced_train_policy_") for key in train_metrics))
        self.assertNotIn("max_ratio", train_metrics)


if __name__ == "__main__":
    unittest.main()
