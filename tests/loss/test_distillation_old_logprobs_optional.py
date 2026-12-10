"""Pure Top-K OPD runs without old logprobs (distillation loss fast path)."""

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
    }
    values.update(overrides)
    return DistillationLossConfig(**values)


def _run(config: DistillationLossConfig, data: dict, *, with_old_logprobs: bool):
    emb, head = _model()
    payload = {key: value for key, value in data.items() if key != "input_ids"}
    if with_old_logprobs:
        with torch.no_grad():
            payload["old_logprobs"] = gather_logprobs(head(emb(data["input_ids"])).float(), data["shifted_labels"])
    ctx = config.build(data=payload, device="cpu")
    assert ctx is not None
    [ctx] = config.loss_ctx_cls.build_batches([ctx])
    loss, _ = ctx.forward(emb(data["input_ids"]), head.weight)
    loss.backward()
    return ctx, loss.detach().clone(), emb.weight.grad.detach().clone(), head.weight.grad.detach().clone()


class TestDistillationLossWithoutOldLogprobs(unittest.TestCase):
    def test_loss_and_gradients_are_bit_identical(self) -> None:
        # 行为:纯 Top-K OPD 下跳过 old_logprobs 分支后,loss 与全部参数梯度
        # 与保留 task 分支(advantage 恒为 0)时逐比特一致。
        data = _data()
        for mode_overrides in ({"mode": "eager"}, {"mode": "chunk", "chunk_size": 3}):
            config = _config(**mode_overrides)
            with self.subTest(**mode_overrides):
                _, loss_with, emb_grad_with, head_grad_with = _run(config, data, with_old_logprobs=True)
                _, loss_without, emb_grad_without, head_grad_without = _run(
                    config, data, with_old_logprobs=False
                )
                torch.testing.assert_close(loss_without, loss_with, atol=0, rtol=0)
                torch.testing.assert_close(emb_grad_without, emb_grad_with, atol=0, rtol=0)
                torch.testing.assert_close(head_grad_without, head_grad_with, atol=0, rtol=0)
                self.assertGreater(loss_with.abs().item(), 0.0)

    def test_start_logprobs_chunks_rebuild_the_full_logprobs(self) -> None:
        # 行为:chunk 模式下逐 chunk 记录的 start-policy logprobs 按序拼接后,
        # 与用同一份权重单独前向得到的 old logprobs 逐比特一致。
        data = _data()
        config = _config(mode="chunk", chunk_size=3)
        ctx, _, _, _ = _run(config, data, with_old_logprobs=False)
        rebuilt = torch.cat(ctx.start_logprobs_chunks, dim=1)
        emb, head = _model()
        with torch.no_grad():
            expected = gather_logprobs(head(emb(data["input_ids"])).float(), data["shifted_labels"])
        torch.testing.assert_close(rebuilt, expected, atol=0, rtol=0)

    def test_build_batches_requires_old_logprobs_when_task_term_is_live(self) -> None:
        # 行为:task_adv_weight > 0 时禁止省略 old_logprobs,避免静默丢掉策略项。
        config = _config(task_adv_weight=0.5)
        data = {key: value for key, value in _data().items() if key != "input_ids"}
        ctx = config.build(data=data, device="cpu")
        assert ctx is not None
        with self.assertRaisesRegex(AssertionError, "old_logprobs"):
            config.loss_ctx_cls.build_batches([ctx])


if __name__ == "__main__":
    unittest.main()