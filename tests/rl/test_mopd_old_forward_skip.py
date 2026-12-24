"""Pure Top-K OPD gating and the ActorWorker fast path end to end.

Covered behavior:
- TestRequiresOldLogprobs: 六个独立门控（skip 开关、3 个 rollout_is 阈值、policy/task/KL 项、
  loss_type）决定 loss 是否读取 old-policy logprobs。
  - test_skip_switch_disabled_requires_old_logprobs
  - test_pure_topk_does_not_require_old_logprobs
  - test_policy_gradient_requires_old_logprobs
  - test_task_advantage_requires_old_logprobs
  - test_reference_kl_requires_old_logprobs
  - test_rollout_is_threshold_requires_old_logprobs
  - test_rollout_is_mask_threshold_requires_old_logprobs
  - test_rollout_is_veto_threshold_requires_old_logprobs
  - test_custom_policy_loss_requires_old_logprobs
  - test_mask_pg_does_not_require_old_logprobs
  - test_other_losses_require_old_logprobs
- TestActorWorkerFastPath: 真实 TrainBatch + 真实 loss ctx 上的 Stage 1 跳过与 step-0 指标。
  - test_fast_path_matches_step0_metrics_of_the_normal_path
  - test_fast_path_reads_teacher_targets_from_train_batch
  - test_fast_path_step0_with_empty_scheduling_pack
"""

from __future__ import annotations

import logging
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from xtuner.v1.data_proto.rl_data import RolloutState, Status
from xtuner.v1.loss import LogProbConfig
from xtuner.v1.model.dense.qwen3 import Qwen3Dense0P6BConfig
from xtuner.v1.rl.distillation.trainer_adapter import DistillationTrainerAdapter
from xtuner.v1.rl.loss import DistillationLossConfig, GRPOLossConfig
from xtuner.v1.rl.rollout_is import RolloutImportanceSampling
from xtuner.v1.rl.trainer.actor_worker import ActorWorker
from xtuner.v1.rl.trainer.pack import RankPlan
from xtuner.v1.rl.trainer.train_batch import TrainBatch
from xtuner.v1.rl.utils import gather_logprobs


VOCAB = 17
DIM = 6
TOPK = 2
PACK_MAX_LENGTH = 8


def _loss_config(**overrides) -> DistillationLossConfig:
    values: dict = {
        "policy_loss_cfg": dict(cliprange_high=0.28, cliprange_low=0.2, loss_type="vanilla"),
        "loss_mode": "reverse",
        "use_policy_gradient": False,
        "task_adv_weight": 0.0,
        "top_k": TOPK,
        "mode": "eager",
        "skip_unused_old_logprobs": True,
    }
    values.update(overrides)
    return DistillationLossConfig(**values)


class TestRequiresOldLogprobs(unittest.TestCase):
    """纯 Top-K OPD 快路径的六个独立门控。"""

    def test_skip_switch_disabled_requires_old_logprobs(self) -> None:
        # 未显式 opt-in 时即使纯 Direct GKD 也保持 old logprobs。
        self.assertTrue(_loss_config(skip_unused_old_logprobs=False).requires_old_logprobs)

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

    def test_rollout_is_mask_threshold_requires_old_logprobs(self) -> None:
        config = _loss_config(rollout_is=RolloutImportanceSampling(rollout_is_mask_threshold=(2.0, 0.5)))
        self.assertTrue(config.requires_old_logprobs)

    def test_rollout_is_veto_threshold_requires_old_logprobs(self) -> None:
        config = _loss_config(rollout_is=RolloutImportanceSampling(rollout_is_veto_threshold=(2.0, 0.5)))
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
        self.fp8_precompute_calls = 0
        self.train_step_calls = 0
        # One list of loss contexts per optimizer step, kept for assertions.
        self.step_contexts: list[list] = []

    @staticmethod
    def _hidden(seq_len: int) -> torch.Tensor:
        return torch.zeros(1, seq_len, DIM)

    def _maybe_precompute_float8_dynamic_scale_for_fsdp(self) -> None:
        self.fp8_precompute_calls += 1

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


def _state(uid: int) -> RolloutState:
    prompt = [1, 2]
    response = [3 + uid, 4 + uid, 5 + uid]
    state = RolloutState(
        rollout_id=uid,
        group_id=uid,
        message=[],
        prompt_ids=prompt,
        response_ids=response,
        status=Status.COMPLETED,
    )
    state.set_training_fields(
        input_ids=prompt + response,
        labels=[-100, -100] + response,
        logprobs=[0.0, 0.0, -0.5, -0.5, -0.5],
    )
    return state


def _train_batch(steps: list[list[int]], worker: ActorWorker) -> TrainBatch:
    states = [_state(index) for index in range(sum(len(step) for step in steps))]
    batch = TrainBatch(
        states,
        RankPlan(
            global_indices=tuple(range(len(states))),
            steps=tuple(tuple((index,) for index in step) for step in steps),
        ),
        {
            "rollout_idx": 3,
            "use_3d_position_ids": False,
            "pack_loss_keys": ["rollout_logprobs"],
            "has_routed_experts": False,
        },
        DistillationTrainerAdapter(None),
        pack_max_length=PACK_MAX_LENGTH,
        model_cfg=SimpleNamespace(n_routed_experts=0),  # type: ignore[arg-type]
        teacher_loss_keys=worker.teacher_loss_keys(),
        distillation_config=SimpleNamespace(loss_config=worker.loss_cfg),  # type: ignore[arg-type]
    )
    batch.set_advantages([0.0] * len(states))
    # 真实 TrainBatch 的紧凑 Teacher 槽位：Stage 4 会按 pack 展开为稠密 loss 字段。
    for index, state in enumerate(states):
        sample_logprobs = torch.full((1, 4, TOPK), -1.0)
        sample_ids = torch.zeros((1, 4, TOPK), dtype=torch.long)
        sample_ids[0, :, 0] = torch.tensor(state.input_ids[1:])
        sample_ids[0, :, 1] = (torch.tensor(state.input_ids[1:]) + 8) % VOCAB
        batch.set_teacher_targets(index, logprobs=sample_logprobs, token_ids=sample_ids)
    return batch


def _make_worker(config: DistillationLossConfig, engine: _FakeEngine) -> ActorWorker:
    worker = ActorWorker.__new__(ActorWorker)
    teacher_config = SimpleNamespace(
        rollout_teachers=[object()],
        train_teachers=[],
        loss_config=config,
    )
    worker.config = SimpleNamespace(
        loss_cfg=config,
        model_cfg=Qwen3Dense0P6BConfig(),
        pack_max_length=PACK_MAX_LENGTH,
        distillation_config=teacher_config,
    )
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


def _run_fit(worker: ActorWorker, batch: TrainBatch):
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
    """ActorWorker 在真实 TrainBatch 上跳过零梯度旧策略前向的行为。"""

    def test_fast_path_matches_step0_metrics_of_the_normal_path(self) -> None:
        # 行为:纯 Top-K OPD 跳过旧策略前向后,step 0 前向采集的熵/失配指标与
        # 全量重算路径一致,且不触发 engine.forward_only。
        fast_engine = _FakeEngine()
        fast_worker = _make_worker(_loss_config(), fast_engine)
        with self.assertLogs(fast_worker.logger, level="INFO") as logs:
            fast_result = _run_fit(fast_worker, _train_batch([[0, 1], [2]], fast_worker))
        self.assertTrue(any("[step0-sample]" in line for line in logs.output))

        # The fast path never recomputes old logprobs and skips FP8 scale precompute.
        self.assertEqual(fast_engine.forward_only_calls, 0)
        self.assertEqual(fast_engine.fp8_precompute_calls, 0)
        self.assertEqual(fast_engine.train_step_calls, 2)
        self.assertIsNone(fast_worker._global_grad_tokens)

        # Step 0 captured and consumed its logprobs; step 1 neither captured
        # nor retained any chunk.
        step0_ctxs, step1_ctxs = fast_engine.step_contexts
        self.assertEqual(len(step0_ctxs), 2)
        self.assertTrue(all(ctx._start_logprobs_chunks == [] for ctx in step0_ctxs))
        self.assertTrue(all(ctx.loss_kwargs.old_logprobs is not None for ctx in step0_ctxs))
        # 消费后开关自动复位，后续 step 不再累积（Nit #2）。
        self.assertTrue(all(not ctx.capture_start_logprobs for ctx in step0_ctxs))
        # 快路径不跑任何 CPU iter_packs 快照物化（Nit #3）。
        self.assertEqual(fast_result["packing_pack_time_s"], 0.0)
        self.assertEqual(len(step1_ctxs), 1)
        self.assertTrue(all(ctx._start_logprobs_chunks == [] for ctx in step1_ctxs))
        self.assertFalse(step1_ctxs[0].capture_start_logprobs)

        # The normal path scores the same step-0 packs for comparison.
        normal_engine = _FakeEngine()
        normal_config = _loss_config(rollout_is=RolloutImportanceSampling(rollout_is_threshold=(2.0, 0.5)))
        normal_worker = _make_worker(normal_config, normal_engine)
        normal_result = _run_fit(normal_worker, _train_batch([[0, 1]], normal_worker))
        self.assertEqual(normal_engine.forward_only_calls, 2)
        self.assertEqual(normal_engine.fp8_precompute_calls, 1)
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

    def test_fast_path_step0_with_empty_scheduling_pack(self) -> None:
        # 行为:纯 Top-K OPD 快路径在 step 0 含空调度 pack () 时仍跳过旧策略前向与
        # FP8 预计算,空 pack 正常参与 forward/指标采集且不报错。
        engine = _FakeEngine()
        worker = _make_worker(_loss_config(), engine)
        batch = _train_batch([[0], [1]], worker)
        batch.plan = RankPlan(global_indices=(0, 1), steps=(((0,), ()), ((1,),)))

        result = _run_fit(worker, batch)

        self.assertEqual(engine.forward_only_calls, 0)
        self.assertEqual(engine.fp8_precompute_calls, 0)
        self.assertIn("train_entropy", result)
        self.assertIn("mismatch_metrics", result)
        self.assertEqual(engine.train_step_calls, 2)
        # Step 0 materializes the real pack plus the empty scheduling pack on every rank.
        self.assertEqual(len(engine.step_contexts[0]), 2)
        self.assertTrue(all(ctx._start_logprobs_chunks == [] for ctx in engine.step_contexts[0]))

    def test_fast_path_reads_teacher_targets_from_train_batch(self) -> None:
        # 行为:Stage 4 的 loss ctx 从 TrainBatch 紧凑槽位展开 Teacher 目标,
        # 监督位携带真实值、-100 prompt 位为零,且 top-k id dtype 为 long。
        engine = _FakeEngine()
        worker = _make_worker(_loss_config(), engine)
        batch = _train_batch([[0]], worker)

        _run_fit(worker, batch)

        [ctx] = engine.step_contexts[0]
        teacher_logprobs = ctx.loss_kwargs.teacher_logprobs
        target_token_ids = ctx.loss_kwargs.target_token_ids
        assert teacher_logprobs is not None and target_token_ids is not None
        self.assertEqual(target_token_ids.dtype, torch.long)
        # Sample 0: prompt -100 at position 0, responses 3/4/5 at positions 1..3.
        # Ignored positions are zero-filled, matching the Rollout Teacher contract.
        self.assertEqual(teacher_logprobs[0, 0].tolist(), [0.0, 0.0])
        self.assertEqual(target_token_ids[0, 0].tolist(), [0, 0])
        self.assertEqual(teacher_logprobs[0, 1:4].tolist(), [[-1.0, -1.0]] * 3)
        self.assertEqual(target_token_ids[0, 1:4, 0].tolist(), [3, 4, 5])
        self.assertEqual(target_token_ids[0, 1:4, 1].tolist(), [11, 12, 13])


if __name__ == "__main__":
    unittest.main()
