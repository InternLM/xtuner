"""Actor snapshot binding on the RL loss context (S3/S4 seam).

Covered behavior:
- TestBindActorSnapshot
    - test_binds_frozen_stage_outputs_without_splitting: 冻结的本地分片直接绑定，不二次切分
    - test_rejects_snapshot_with_different_local_layout: 本地布局不一致时报错
    - test_build_accepts_like_seq_ctx: build(..., like=seq_ctx) 与旧签名兼容
    - test_binds_snapshot_without_old_logprobs: requires_old_logprobs=False 时 old_logprobs 可为 None
"""

from __future__ import annotations

import unittest
from types import SimpleNamespace

import torch

from xtuner.v1.data_proto import SequenceContext
from xtuner.v1.rl.loss import GRPOLossConfig


class TestBindActorSnapshot(unittest.TestCase):
    """ActorSnapshot 冻结字段绑定到 loss context 的公开行为。"""

    def test_binds_frozen_stage_outputs_without_splitting(self):
        # 行为：冻结的本地分片直接绑定到 loss kwargs，不再做二次 SP 切分。
        labels = torch.tensor([[-100, 2, 3]])
        ctx = GRPOLossConfig(policy_loss_cfg={"loss_type": "vanilla"}).build(
            data={"shifted_labels": labels, "advantages": torch.zeros_like(labels, dtype=torch.float32)},
            device="cpu",
        )
        assert ctx is not None
        snapshot = SimpleNamespace(
            shifted_labels=torch.tensor([[-100, -100, 3]]),
            old_logprobs=torch.tensor([[-0.1, -0.2, -0.3]]),
            is_weights=torch.tensor([[1.0, 1.0, 1.5]]),
            ref_logprobs=None,
        )

        ctx.bind_actor_snapshot(snapshot)

        torch.testing.assert_close(ctx.loss_kwargs.shifted_labels, snapshot.shifted_labels)
        torch.testing.assert_close(ctx.loss_kwargs.old_logprobs, snapshot.old_logprobs)
        torch.testing.assert_close(ctx.loss_kwargs.is_weights, snapshot.is_weights)

    def test_rejects_snapshot_with_different_local_layout(self):
        # 行为：快照与当前 context 的本地布局不一致时立即报错。
        labels = torch.tensor([[-100, 2, 3]])
        ctx = GRPOLossConfig(policy_loss_cfg={"loss_type": "vanilla"}).build(
            data={"shifted_labels": labels, "advantages": torch.zeros_like(labels, dtype=torch.float32)},
            device="cpu",
        )
        assert ctx is not None
        snapshot = SimpleNamespace(
            shifted_labels=torch.tensor([[-100, 3]]),
            old_logprobs=torch.tensor([[-0.1, -0.2]]),
            is_weights=None,
            ref_logprobs=None,
        )

        with self.assertRaisesRegex(ValueError, "different local layout"):
            ctx.bind_actor_snapshot(snapshot)

    def test_build_accepts_like_seq_ctx(self):
        # 行为：like=seq_ctx 时沿用其设备，且旧 build(data, sp_mesh=..., device=...) 仍可用。
        labels = torch.tensor([[-100, 2, 3]])
        advantages = torch.zeros_like(labels, dtype=torch.float32)
        seq_ctx = SequenceContext.from_input_ids((torch.zeros(1, 3, dtype=torch.long),), device="cpu")
        cfg = GRPOLossConfig(policy_loss_cfg={"loss_type": "vanilla"})

        by_like = cfg.build({"shifted_labels": labels, "advantages": advantages}, like=seq_ctx)
        legacy = cfg.build({"shifted_labels": labels, "advantages": advantages}, device="cpu")

        assert by_like is not None and legacy is not None
        self.assertEqual(by_like.loss_kwargs.shifted_labels.device.type, "cpu")
        torch.testing.assert_close(by_like.loss_kwargs.shifted_labels, legacy.loss_kwargs.shifted_labels)

    def test_binds_snapshot_without_old_logprobs(self):
        # 行为：requires_old_logprobs=False 的快照可将 old_logprobs 绑为 None，
        # teacher 目标张量仍由 build(data) 正常进入 loss kwargs。
        from xtuner.v1.rl.loss import DistillationLossConfig

        labels = torch.tensor([[-100, 2, 3]])
        teacher_logprobs = torch.tensor([[[-0.1, -2.0], [-0.4, -1.2], [-2.5, -0.3]]])
        target_token_ids = torch.tensor([[[2, 5], [3, 7], [1, 9]]])
        ctx = DistillationLossConfig(
            policy_loss_cfg={"loss_type": "vanilla"},
            loss_mode="reverse",
            use_policy_gradient=False,
            task_adv_weight=0.0,
            top_k=2,
        ).build(
            data={
                "shifted_labels": labels,
                "advantages": torch.zeros_like(labels, dtype=torch.float32),
                "teacher_logprobs": teacher_logprobs,
                "target_token_ids": target_token_ids,
            },
            device="cpu",
        )
        assert ctx is not None
        snapshot = SimpleNamespace(
            shifted_labels=labels,
            old_logprobs=None,
            is_weights=None,
            ref_logprobs=None,
        )

        ctx.bind_actor_snapshot(snapshot)

        self.assertIsNone(ctx.loss_kwargs.old_logprobs)
        torch.testing.assert_close(ctx.loss_kwargs.teacher_logprobs, teacher_logprobs)
        torch.testing.assert_close(ctx.loss_kwargs.target_token_ids, target_token_ids)
