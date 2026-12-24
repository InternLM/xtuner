"""Pure Top-K OPD runs without old logprobs (distillation loss fast path).

Covered behavior:
- TestDistillationLossWithoutOldLogprobs: 纯 Top-K OPD 跳过 old_logprobs 分支的 loss/梯度等价、step-0 捕获与指标收口。
  - test_loss_and_gradients_are_bit_identical: 跳过 old_logprobs 后 loss 与参数梯度逐比特一致
  - test_consumed_logprobs_match_the_forward_logprobs: 捕获的 start logprobs 复用 top-k log-partition 且与单独 gather 一致
  - test_steps_without_capture_keep_no_chunks: 未开启捕获时不挂留 start logprobs chunk
  - test_build_batches_requires_old_logprobs_when_task_term_is_live: task 项存活时禁止省略 old_logprobs
  - test_finalize_metrics_is_clean_without_policy_ratio_keys: 无 policy ratio 键时指标收口仍正确
  - test_audit_mode_runs_without_old_logprobs: tool_protocol_mode="audit" 与 old_logprobs=None 组合可用
"""

from __future__ import annotations

import unittest

import torch
import torch.nn as nn

from xtuner.v1.rl.loss import DistillationLossConfig
from xtuner.v1.rl.utils import gather_logprobs


VOCAB = 17
DIM = 6
SEQ = 8
TOPK = 2


def _model() -> tuple[nn.Embedding, nn.Linear]:
    torch.manual_seed(0)
    return nn.Embedding(VOCAB, DIM), nn.Linear(DIM, VOCAB, bias=False)


def _data() -> dict:
    torch.manual_seed(1)
    labels = torch.randint(0, VOCAB, (1, SEQ))
    labels[:, :2] = -100  # unsupervised prompt positions
    return {
        "input_ids": torch.randint(0, VOCAB, (1, SEQ)),
        "shifted_labels": labels,
        "advantages": torch.randn(1, SEQ),
        "rollout_logprobs": torch.full((1, SEQ), -1.0),
        "teacher_logprobs": torch.log_softmax(torch.randn(1, SEQ, TOPK), dim=-1),
        "target_token_ids": torch.randint(0, VOCAB, (1, SEQ, TOPK)),
    }


def _config(**overrides) -> DistillationLossConfig:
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


def _run(config: DistillationLossConfig, data: dict, *, with_old_logprobs: bool, capture: bool = False):
    emb, head = _model()
    payload = {key: value for key, value in data.items() if key != "input_ids"}
    if with_old_logprobs:
        with torch.no_grad():
            payload["old_logprobs"] = gather_logprobs(head(emb(data["input_ids"])).float(), data["shifted_labels"])
    ctx = config.build(data=payload, device="cpu")
    assert ctx is not None
    ctx.capture_start_logprobs = capture
    [ctx] = config.loss_ctx_cls.build_batches([ctx])
    loss, _ = ctx.forward(emb(data["input_ids"]), head.weight)
    loss.backward()
    return ctx, loss.detach().clone(), emb.weight.grad.detach().clone(), head.weight.grad.detach().clone()


class TestDistillationLossWithoutOldLogprobs(unittest.TestCase):
    """纯 Top-K OPD 快路径：loss/梯度等价、step-0 捕获复用 top-k log-partition、指标收口。"""

    def test_loss_and_gradients_are_bit_identical(self) -> None:
        # 行为:纯 Top-K OPD 下跳过 old_logprobs 分支后,loss 与全部参数梯度
        # 与保留 task 分支(advantage 恒为 0)时逐比特一致。
        data = _data()
        for mode_overrides in ({"mode": "eager"}, {"mode": "chunk", "chunk_size": 3}):
            config = _config(**mode_overrides)
            with self.subTest(**mode_overrides):
                _, loss_with, emb_grad_with, head_grad_with = _run(config, data, with_old_logprobs=True)
                _, loss_without, emb_grad_without, head_grad_without = _run(config, data, with_old_logprobs=False)
                torch.testing.assert_close(loss_without, loss_with, atol=0, rtol=0)
                torch.testing.assert_close(emb_grad_without, emb_grad_with, atol=0, rtol=0)
                torch.testing.assert_close(head_grad_without, head_grad_with, atol=0, rtol=0)
                self.assertGreater(loss_with.abs().item(), 0.0)

    def test_consumed_logprobs_match_the_forward_logprobs(self) -> None:
        # 行为:step 0 捕获的 start logprobs 复用 top-k 的 logsumexp,与单独
        # gather_logprobs 的数值一致,且消费后清空捕获列表。
        data = _data()
        for mode_overrides in ({"mode": "eager"}, {"mode": "chunk", "chunk_size": 3}):
            config = _config(**mode_overrides)
            with self.subTest(**mode_overrides):
                ctx, *_ = _run(config, data, with_old_logprobs=False, capture=True)
                rebuilt = ctx.consume_captured_logprobs()
                emb, head = _model()
                with torch.no_grad():
                    expected = gather_logprobs(head(emb(data["input_ids"])).float(), data["shifted_labels"])
                torch.testing.assert_close(rebuilt, expected, atol=1e-6, rtol=1e-6)
                self.assertEqual(ctx._start_logprobs_chunks, [])

    def test_steps_without_capture_keep_no_chunks(self) -> None:
        # 行为:未开启捕获(step>0)时不挂留任何 start logprobs chunk。
        data = _data()
        ctx, *_ = _run(_config(mode="chunk", chunk_size=3), data, with_old_logprobs=False, capture=False)
        self.assertEqual(ctx._start_logprobs_chunks, [])

    def test_build_batches_requires_old_logprobs_when_task_term_is_live(self) -> None:
        # 行为:task_adv_weight > 0 时禁止省略 old_logprobs,避免静默丢掉策略项。
        config = _config(task_adv_weight=0.5)
        data = {key: value for key, value in _data().items() if key != "input_ids"}
        ctx = config.build(data=data, device="cpu")
        assert ctx is not None
        with self.assertRaisesRegex(AssertionError, "requires_old_logprobs"):
            config.loss_ctx_cls.build_batches([ctx])

    def test_audit_mode_runs_without_old_logprobs(self) -> None:
        # 行为:tool_protocol_mode="audit" 在 old_logprobs=None 下照常前向,
        # 审计指标只读 tool_protocol 与 Top-K 教师目标,不依赖旧策略 logprobs。
        emb, head = _model()
        data = _data()
        payload = {key: value for key, value in data.items() if key != "input_ids"}
        payload["tool_protocol"] = torch.full((1, SEQ, 2), -1, dtype=torch.int32)
        config = _config(tool_protocol_mode="audit")
        ctx = config.build(data=payload, device="cpu")
        assert ctx is not None
        ctx.capture_start_logprobs = True
        [ctx] = config.loss_ctx_cls.build_batches([ctx])
        loss, (_, extra_info) = ctx.forward(emb(data["input_ids"]), head.weight)
        loss.backward()

        self.assertIsNone(ctx.loss_kwargs.old_logprobs)
        self.assertIn("reduced_tool_audited_tokens", extra_info)

    def test_finalize_metrics_is_clean_without_policy_ratio_keys(self) -> None:
        # 行为:快路径缺失 reduced_train_policy_* 时 finalize 仍产出蒸馏指标。
        metrics = _config().finalize_metrics(
            {
                "reduced_distillation_kl_sum": 8.0,
                "reduced_distillation_abs_loss_sum": 10.0,
                "reduced_distillation_valid_count": 2.0,
                "reduced_topk_opd_kl_sum": 8.0,
                "reduced_topk_opd_loss_sum": 4.0,
                "reduced_topk_opd_valid_count": 2.0,
            },
            "cpu",
        )
        self.assertEqual(metrics["reduced_distillation_kl"], 4.0)
        self.assertEqual(metrics["reduced_distillation_abs_loss"], 5.0)
        self.assertEqual(metrics["reduced_topk_opd_kl"], 4.0)
        self.assertNotIn("reduced_train_policy_valid_count", metrics)


if __name__ == "__main__":
    unittest.main()
