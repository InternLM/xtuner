"""Gating of the pure Top-K OPD old-logprobs fast path."""

from __future__ import annotations

import unittest

from xtuner.v1.rl.loss import DistillationLossConfig, GRPOLossConfig
from xtuner.v1.rl.rollout_is import RolloutImportanceSampling
from xtuner.v1.rl.trainer.actor_worker import ActorWorker


def _topk_config(**overrides) -> DistillationLossConfig:
    values: dict = {
        "policy_loss_cfg": dict(cliprange_high=0.28, cliprange_low=0.2, loss_type="vanilla"),
        "loss_mode": "reverse",
        "use_policy_gradient": False,
        "task_adv_weight": 0.0,
        "top_k": 8,
    }
    values.update(overrides)
    return DistillationLossConfig(**values)


class TestSkipOldPolicyForward(unittest.TestCase):
    def test_pure_topk_skips_the_recompute_forward(self) -> None:
        self.assertTrue(ActorWorker._skips_old_policy_forward(_topk_config()))

    def test_policy_gradient_never_skips(self) -> None:
        config = _topk_config(loss_mode="k1", use_policy_gradient=True, top_k=None)
        self.assertFalse(ActorWorker._skips_old_policy_forward(config))

    def test_task_advantage_never_skips(self) -> None:
        self.assertFalse(ActorWorker._skips_old_policy_forward(_topk_config(task_adv_weight=0.5)))

    def test_reference_kl_never_skips(self) -> None:
        self.assertFalse(ActorWorker._skips_old_policy_forward(_topk_config(use_kl_loss=True)))

    def test_policy_loss_rollout_is_key_never_skips(self) -> None:
        config = _topk_config(
            policy_loss_cfg=dict(
                cliprange_high=0.28, cliprange_low=0.2, loss_type="vanilla", rollout_is={"level": "token"}
            )
        )
        self.assertFalse(ActorWorker._skips_old_policy_forward(config))

    def test_rollout_importance_sampling_thresholds_never_skip(self) -> None:
        config = _topk_config(rollout_is=RolloutImportanceSampling(rollout_is_threshold=(2.0, 0.5)))
        self.assertFalse(ActorWorker._skips_old_policy_forward(config))

    def test_other_losses_and_missing_config_never_skip(self) -> None:
        grpo = GRPOLossConfig(policy_loss_cfg={"loss_type": "vanilla"})
        self.assertFalse(ActorWorker._skips_old_policy_forward(grpo))
        self.assertFalse(ActorWorker._skips_old_policy_forward(None))


if __name__ == "__main__":
    unittest.main()