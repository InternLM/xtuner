"""Score-centering loss and its sampler top-k data contract (CPU only).

Covered behavior:
- TestScoreCenteringGradient: the logits gradient equals a dense, full-vocabulary oracle of the
  centered estimator (head + rescaled trainer tail) for weight none/tis/mis, including a sampled
  token outside the head, padding slots and rows, a head covering the whole vocabulary and a tail
  mass below ``tail_eps``; zero expected gradient for a constant advantage; no correction on-policy.
- TestScoreCenteringModes: chunk and eager modes agree (loss, gradients, metrics, KL penalty);
  sequence parallel (two gloo processes) matches SP=1, including SP padding of the top-k fields.
- TestScoreCenteringSkipOldLogprobs: ``skip_unused_old_logprobs`` needs no KL penalty; without old logprobs the loss
  and gradients are unchanged, the loss records every valid token through ``rollout_is.record_ratio`` and reports the
  self-measured log-probability means; with old logprobs nothing is recorded; step-0 capture records once through the
  old-policy metrics pass.
- TestSamplerTopKContract: SamplerTopK layout checks, RolloutState publication and reset, and
  TrainBatch loading, shifting, padding and value validation through PackSpec.loss_keys.
- TestScoreCenteringConfig: configuration validation and required pack fields.
"""

import logging
from datetime import timedelta
from types import SimpleNamespace
from typing import ClassVar
from unittest.mock import patch

import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from xtuner.v1.data_proto.rl_data import RolloutState, SamplerTopK, Status
from xtuner.v1.loss import LogProbConfig
from xtuner.v1.loss.utils import sp_split
from xtuner.v1.model.dense.qwen3 import Qwen3Dense0P6BConfig
from xtuner.v1.rl.distillation import DistillationTrainerAdapter
from xtuner.v1.rl.loss import GRPOLossConfig, ScoreCenteringLossConfig, kl_penalty
from xtuner.v1.rl.rollout_is import RolloutImportanceSampling
from xtuner.v1.rl.trainer.actor_worker import ActorWorker
from xtuner.v1.rl.trainer.pack import RankPlan
from xtuner.v1.rl.trainer.train_batch import PackSpec, TrainBatch
from xtuner.v1.utils.test_utils import init_data_mesh


IGNORE_IDX = -100
VOCAB_SIZE = 11
HIDDEN_SIZE = 5
MIS_BOUNDS = (2.0, 0.5)
# Fixed per-case seeds; the mis/mixed seed is chosen so that some head ratios fall outside MIS_BOUNDS.
SEEDS = {"mixed": 0, "full_head": 1, "tiny_tail": 2}


def _weight_fn(weight: str, bounds: tuple[float, float]):
    upper, lower = bounds
    if weight == "none":
        return lambda ratio: torch.ones_like(ratio)
    if weight == "tis":
        return lambda ratio: ratio.clamp(max=upper)
    return lambda ratio: torch.where((ratio >= lower) & (ratio <= upper), ratio, torch.zeros_like(ratio))


def _dense_oracle_grad(data: dict, logits: torch.Tensor, weight: str, bounds: tuple[float, float], eps: float):
    """Gradient of the loss w.r.t. logits, written over the full vocabulary.

    The sampler distribution is the recorded head plus the trainer's tail rescaled by rho; the
    gradient of one token is -A / N * (w_y s_y - sum_v qhat_v w_v s_v) with s_v = e_v - p.
    """
    f = _weight_fn(weight, bounds)
    logits = logits.detach().double()[0]
    probs = logits.softmax(-1)
    labels = data["shifted_labels"][0]
    valid = labels != IGNORE_IDX
    num_tokens = max(int(valid.sum()), 1)
    grad = torch.zeros_like(logits)
    for t in range(logits.shape[0]):
        if not valid[t]:
            continue
        p = probs[t]
        ids = data["sampler_topk_ids"][0, t]
        head = ids[ids >= 0]
        q_head = data["sampler_topk_logprobs"][0, t][ids >= 0].double().exp()
        rho = max(1.0 - float(q_head.sum()), eps) / max(1.0 - float(p[head].sum()), eps)
        q_hat = rho * p.clone()
        q_hat[head] = q_head
        weighted = q_hat * f(p / q_hat)
        y = int(labels[t])
        w_y = f((p[y].log() - data["rollout_logprobs"][0, t].double()).exp())
        one_hot = torch.zeros_like(p)
        one_hot[y] = 1.0
        centered = w_y * (one_hot - p) - (weighted - weighted.sum() * p)
        grad[t] = -data["advantages"][0, t].double() * centered / num_tokens
    return grad.unsqueeze(0)


def _sampler_head(q_logp: torch.Tensor, ids: list[int], k: int) -> tuple[torch.Tensor, torch.Tensor]:
    row_ids = torch.full((k,), -1, dtype=torch.long)
    row_logp = torch.full((k,), float("-inf"))
    row_ids[: len(ids)] = torch.tensor(ids, dtype=torch.long)
    row_logp[: len(ids)] = q_logp[ids]
    return row_ids, row_logp


def _make_case(kind: str, seed: int = 0) -> tuple[dict, torch.Tensor]:
    """Return loss data and logits ``[1, T, V]`` of one test layout."""
    gen = torch.Generator().manual_seed(seed)
    if kind == "mixed":
        num_rows, k = 7, 4
    elif kind == "full_head":
        num_rows, k = 3, VOCAB_SIZE
    else:  # tiny_tail
        num_rows, k = 3, VOCAB_SIZE - 1
    logits = torch.randn(1, num_rows, VOCAB_SIZE, generator=gen)
    q_logits = logits + torch.randn(1, num_rows, VOCAB_SIZE, generator=gen)
    if kind == "tiny_tail":
        # The token outside the head has negligible mass under both distributions.
        logits[..., -1] = -40.0
        q_logits[..., -1] = -40.0
    q_logp = q_logits.log_softmax(-1)

    labels = torch.empty(1, num_rows, dtype=torch.long)
    ids = torch.full((1, num_rows, k), -1, dtype=torch.long)
    sampler_logp = torch.full((1, num_rows, k), float("-inf"))
    for t in range(num_rows):
        order = q_logp[0, t].argsort(descending=True).tolist()
        y = int(torch.multinomial(q_logp[0, t].exp(), 1, generator=gen))
        head = order[:k]
        if kind == "mixed":
            if t == 2:  # sampled token outside the head
                y = order[-1]
            elif t == 3:  # two padding slots
                head = order[:2]
            elif t == 4:  # unsupervised row without a recorded distribution (e.g. tool output)
                head = []
            elif t == 0:  # prompt row
                head = []
        labels[0, t] = y
        ids[0, t], sampler_logp[0, t] = _sampler_head(q_logp[0, t], head, k)
    if kind == "mixed":
        labels[0, 0] = IGNORE_IDX
        labels[0, 4] = IGNORE_IDX
        labels[0, 5] = IGNORE_IDX
    rollout_logprobs = q_logp[0].gather(-1, labels[0].clamp_min(0).unsqueeze(-1)).squeeze(-1).unsqueeze(0)
    rollout_logprobs = rollout_logprobs.masked_fill(labels == IGNORE_IDX, 0.0)
    data = {
        "shifted_labels": labels,
        "advantages": torch.randn(1, num_rows, generator=gen).masked_fill(labels == IGNORE_IDX, 0.0),
        "rollout_logprobs": rollout_logprobs,
        "sampler_topk_ids": ids,
        "sampler_topk_logprobs": sampler_logp,
    }
    return data, logits


def _config(weight: str, **kwargs) -> ScoreCenteringLossConfig:
    bounds = MIS_BOUNDS if weight == "mis" else (2.0, 0.0)
    return ScoreCenteringLossConfig(weight=weight, weight_bounds=bounds, **kwargs)


def _logits_grad(cfg: ScoreCenteringLossConfig, data: dict, logits: torch.Tensor):
    """Run the loss with an identity head so the hidden-state gradient is the logits gradient."""
    ctx = cfg.build(data, device="cpu")
    assert ctx is not None
    ctx = ctx.build_batches([ctx])[0]
    hidden = logits.clone().requires_grad_(True)
    loss, (_, extra_info) = ctx.forward(hidden, torch.eye(VOCAB_SIZE))
    loss.backward()
    assert hidden.grad is not None
    return loss.detach(), hidden.grad, extra_info


class TestScoreCenteringGradient:
    @pytest.mark.parametrize("weight", ["none", "tis", "mis"])
    @pytest.mark.parametrize("kind", ["mixed", "full_head", "tiny_tail"])
    def test_gradient_matches_dense_oracle(self, weight, kind):
        # 行为:各权重模式的 logits 梯度与稠密全词表 oracle 一致。
        cfg = _config(weight)
        data, logits = _make_case(kind, seed=SEEDS[kind])
        loss, grad, _ = _logits_grad(cfg, data, logits)

        expected = _dense_oracle_grad(data, logits, weight, cfg.weight_bounds, cfg.tail_eps)
        assert torch.isfinite(loss)
        torch.testing.assert_close(grad.double(), expected, rtol=1e-4, atol=1e-6)
        # Ignored rows get no gradient even though their head slots hold real ids.
        ignored = data["shifted_labels"][0] == IGNORE_IDX
        assert torch.equal(grad[0, ignored], torch.zeros_like(grad[0, ignored]))

    def test_mis_case_zeroes_some_weights(self):
        # 行为:mis 用例确实覆盖到区间外权重清零的分支。
        data, logits = _make_case("mixed", seed=SEEDS["mixed"])
        ratio = (
            logits.log_softmax(-1).gather(-1, data["sampler_topk_ids"].clamp_min(0)) - data["sampler_topk_logprobs"]
        ).exp()
        head = data["sampler_topk_ids"] >= 0
        upper, lower = MIS_BOUNDS
        assert ((ratio[head] < lower) | (ratio[head] > upper)).any()

    @pytest.mark.parametrize("weight", ["none", "tis", "mis"])
    def test_constant_advantage_has_zero_expected_gradient_with_full_head(self, weight):
        # 行为:全词表 head 下常数 advantage 的期望梯度为零。
        cfg = _config(weight)
        gen = torch.Generator().manual_seed(7)
        logits = torch.randn(1, 1, VOCAB_SIZE, generator=gen)
        q_logp = (logits + torch.randn(1, 1, VOCAB_SIZE, generator=gen)).log_softmax(-1)
        ids = torch.arange(VOCAB_SIZE).view(1, 1, -1)
        expected_grad = torch.zeros(1, 1, VOCAB_SIZE, dtype=torch.float64)
        for y in range(VOCAB_SIZE):
            data = {
                "shifted_labels": torch.tensor([[y]]),
                "advantages": torch.ones(1, 1),
                "rollout_logprobs": q_logp[..., y],
                "sampler_topk_ids": ids,
                "sampler_topk_logprobs": q_logp,
            }
            _, grad, _ = _logits_grad(cfg, data, logits)
            expected_grad += q_logp[0, 0, y].double().exp() * grad.double()
        torch.testing.assert_close(expected_grad, torch.zeros_like(expected_grad), rtol=0, atol=1e-6)

    @pytest.mark.parametrize("weight", ["none", "tis"])
    def test_on_policy_correction_has_no_gradient(self, weight):
        # 行为:on-policy 时修正项梯度为零，退化为普通 REINFORCE。
        cfg = _config(weight)
        gen = torch.Generator().manual_seed(3)
        logits = torch.randn(1, 4, VOCAB_SIZE, generator=gen)
        logp = logits.log_softmax(-1)
        ids = logp.topk(4, dim=-1).indices
        labels = torch.tensor([[1, 5, 9, 2]])
        advantages = torch.randn(1, 4, generator=gen)
        data = {
            "shifted_labels": labels,
            "advantages": advantages,
            "rollout_logprobs": logp.gather(-1, labels.unsqueeze(-1)).squeeze(-1),
            "sampler_topk_ids": ids,
            "sampler_topk_logprobs": logp.gather(-1, ids),
        }
        _, grad, _ = _logits_grad(cfg, data, logits)
        # Plain REINFORCE with unit weights: -A / N * (e_y - p).
        one_hot = torch.nn.functional.one_hot(labels, VOCAB_SIZE).float()
        expected = -advantages.unsqueeze(-1) * (one_hot - logp.exp()) / labels.numel()
        torch.testing.assert_close(grad, expected, rtol=1e-5, atol=1e-6)


def _parameter_grads(cfg: ScoreCenteringLossConfig, data: dict, hidden: torch.Tensor, head: torch.Tensor):
    ctx = cfg.build(data, device="cpu")
    assert ctx is not None
    ctx = ctx.build_batches([ctx])[0]
    hidden = hidden.clone().requires_grad_(True)
    head = head.clone().requires_grad_(True)
    loss, (_, extra_info) = ctx.forward(hidden, head)
    loss.backward()
    return loss.detach(), hidden.grad, head.grad, extra_info.get()


def _hidden_case(seed: int, num_rows: int = 9) -> tuple[dict, torch.Tensor, torch.Tensor]:
    data, _ = _make_case("mixed", seed=seed)
    data = {key: torch.cat([value, value[:, :2]], dim=1)[:, :num_rows] for key, value in data.items()}
    gen = torch.Generator().manual_seed(seed + 1)
    hidden = torch.randn(1, num_rows, HIDDEN_SIZE, generator=gen)
    head = torch.randn(VOCAB_SIZE, HIDDEN_SIZE, generator=gen)
    data["ref_logprobs"] = -torch.rand(1, num_rows, generator=gen)
    return data, hidden, head


def _sp_worker(rank: int, rendezvous: str, expected_path: str) -> None:
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo", init_method=f"file://{rendezvous}", rank=rank, world_size=2, timeout=timedelta(seconds=120)
    )
    try:
        sp_mesh = init_data_mesh("cpu", 2)["sp"]
        data, hidden, head = _hidden_case(seed=11)
        cfg = _config("tis", mode="chunk", chunk_size=2, use_kl_loss=True, kl_loss_type="low_var_kl")
        ctx = cfg.build(data, sp_mesh=sp_mesh, device="cpu")
        assert ctx is not None
        # Nine rows split into two shards of five: rank 1 holds one SP padding row.
        kwargs = ctx.loss_kwargs
        assert kwargs.sampler_topk_ids is not None and kwargs.sampler_topk_logprobs is not None
        assert kwargs.sampler_topk_ids.shape == (1, 5, 4)
        if rank == 1:
            assert (kwargs.sampler_topk_ids[0, -1] == -1).all()
            assert torch.isneginf(kwargs.sampler_topk_logprobs[0, -1]).all()
        # Reference logprobs come from an SP-local forward in training; bind the local shard.
        kwargs.ref_logprobs = sp_split(data["ref_logprobs"], sp_mesh=sp_mesh, split_dim=1, padding_value=0.0)
        ctx = ctx.build_batches([ctx])[0]
        local_hidden = sp_split(hidden, sp_mesh=sp_mesh, split_dim=1, padding_value=0.0).requires_grad_(True)
        local_head = head.clone().requires_grad_(True)
        loss, _ = ctx.forward(local_hidden, local_head)
        loss.backward()
        assert local_head.grad is not None and local_hidden.grad is not None
        head_grad = local_head.grad.clone()
        # The autograd all-reduce scales each rank's gradient by the world size.
        dist.all_reduce(head_grad, op=dist.ReduceOp.AVG)
        hidden_grads = [torch.empty_like(local_hidden.grad) for _ in range(2)]
        dist.all_gather(hidden_grads, local_hidden.grad.contiguous())
        hidden_grad = torch.cat(hidden_grads, dim=1)[:, : hidden.shape[1]] / 2

        expected = torch.load(expected_path)
        torch.testing.assert_close(loss.detach(), expected["loss"], rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(head_grad, expected["head_grad"], rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(hidden_grad, expected["hidden_grad"], rtol=1e-5, atol=1e-6)
    finally:
        dist.destroy_process_group()


class TestScoreCenteringModes:
    @pytest.mark.parametrize("weight", ["none", "tis", "mis"])
    def test_chunk_matches_eager(self, weight):
        # 行为:chunk 与 eager 的 loss、梯度与指标一致。
        data, hidden, head = _hidden_case(seed=5)
        kwargs = {"use_kl_loss": True, "kl_loss_type": "low_var_kl", "kl_loss_coef": 0.1}
        eager = _parameter_grads(_config(weight, mode="eager", **kwargs), data, hidden, head)
        chunk = _parameter_grads(_config(weight, mode="chunk", chunk_size=2, **kwargs), data, hidden, head)
        for eager_value, chunk_value in zip(eager[:3], chunk[:3]):
            torch.testing.assert_close(chunk_value, eager_value, rtol=1e-5, atol=1e-6)
        eager_metrics, chunk_metrics = eager[3], chunk[3]
        sc_keys = [key for key in eager_metrics if key.startswith("reduced_sc_")]
        assert "reduced_sc_tail_ratio_max" in sc_keys and "reduced_sc_valid_count" in sc_keys
        for key in sc_keys:
            assert chunk_metrics[key] == pytest.approx(eager_metrics[key], rel=1e-5, abs=1e-6)

    def test_kl_penalty_is_added(self):
        # 行为:use_kl_loss 时精确加上 KL 惩罚项。
        data, hidden, head = _hidden_case(seed=5)
        with_kl = _parameter_grads(
            _config("tis", use_kl_loss=True, kl_loss_type="low_var_kl", kl_loss_coef=0.1), data, hidden, head
        )
        without_kl = _parameter_grads(_config("tis"), data, hidden, head)
        logp = (hidden @ head.T).log_softmax(-1).gather(-1, data["shifted_labels"].clamp_min(0).unsqueeze(-1))
        valid = (data["shifted_labels"] != IGNORE_IDX).float()
        expected_kl = kl_penalty(logp.squeeze(-1), data["ref_logprobs"], valid * 0.1 / valid.sum(), "low_var_kl")
        torch.testing.assert_close(with_kl[0] - without_kl[0], expected_kl, rtol=1e-5, atol=1e-6)

    def test_sequence_parallel_matches_single_rank(self, tmp_path):
        # 行为:SP=2 与 SP=1 的 loss 与梯度一致，含 top-k 字段 SP padding。
        data, hidden, head = _hidden_case(seed=11)
        cfg = _config("tis", mode="eager", use_kl_loss=True, kl_loss_type="low_var_kl")
        loss, hidden_grad, head_grad, _ = _parameter_grads(cfg, data, hidden, head)
        expected_path = tmp_path / "expected.pt"
        torch.save({"loss": loss, "hidden_grad": hidden_grad, "head_grad": head_grad}, expected_path)
        mp.spawn(_sp_worker, args=(str(tmp_path / "rendezvous"), str(expected_path)), nprocs=2, join=True)

    def test_finalize_metrics_reports_token_means(self):
        # 行为:finalize_metrics 把 reduced_sc_* 归约为 token 均值和最大值。
        cfg = _config("mis")
        data, logits = _make_case("mixed", seed=SEEDS["mixed"])
        _, _, extra_info = _logits_grad(cfg, data, logits)
        metrics = cfg.finalize_metrics(extra_info.get(), "cpu")
        valid = data["shifted_labels"] != IGNORE_IDX
        assert not any(key.startswith("reduced_sc_") for key in metrics)
        assert metrics["sc_sampler_head_mass"] == pytest.approx(
            float(data["sampler_topk_logprobs"].exp().sum(-1)[valid].mean()), rel=1e-5
        )
        assert 0.0 <= metrics["sc_weight_zero_frac"] <= 1.0
        assert metrics["sc_tail_ratio_max"] >= metrics["sc_tail_ratio_mean"] > 0.0
        assert metrics["sc_rollout_kl3"] >= 0.0


class _RecordingRolloutIS(RolloutImportanceSampling):
    calls: ClassVar[list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]] = []

    def record_ratio(
        self,
        old_log_prob: torch.Tensor,
        rollout_log_prob: torch.Tensor,
        response_mask: torch.Tensor,
    ) -> None:
        self.calls.append((old_log_prob.clone(), rollout_log_prob.clone(), response_mask.clone()))


class TestScoreCenteringSkipOldLogprobs:
    def test_requires_old_logprobs_follows_skip_and_kl(self):
        # 行为:skip 开关与 KL 项决定是否需要旧策略前向。
        assert ScoreCenteringLossConfig().requires_old_logprobs
        assert ScoreCenteringLossConfig(use_kl_loss=True).requires_old_logprobs
        skipped = ScoreCenteringLossConfig(skip_unused_old_logprobs=True)
        assert not skipped.requires_old_logprobs
        # The reference pass reads the old-policy snapshot, so the KL penalty keeps the forward pass.
        assert ScoreCenteringLossConfig(skip_unused_old_logprobs=True, use_kl_loss=True).requires_old_logprobs

    def test_old_policy_pass_records_through_compute_rollout_importance_weights_and_metrics(self):
        # 行为:常规旧策略指标路径在 compute_rollout... 中调用 record_ratio 一次。
        old_logprobs = torch.log(torch.tensor([[0.5, 0.25]]))
        rollout_logprobs = torch.log(torch.tensor([[0.5, 0.5]]))
        valid = torch.tensor([[True, False]])
        _RecordingRolloutIS.calls.clear()
        _RecordingRolloutIS().compute_rollout_importance_weights_and_metrics(
            old_logprobs, rollout_logprobs, torch.tensor([1]), valid
        )
        assert len(_RecordingRolloutIS.calls) == 1
        for recorded, expected in zip(_RecordingRolloutIS.calls[0], (old_logprobs, rollout_logprobs, valid)):
            assert torch.equal(recorded, expected)
        assert RolloutImportanceSampling().record_ratio(old_logprobs, rollout_logprobs, valid) is None

    @pytest.mark.parametrize("mode", ["eager", "chunk"])
    def test_loss_records_the_ratio_only_without_old_logprobs(self, mode):
        # 行为:无旧策略前向时损失逐 chunk 记录 ratio;有 old_logprobs 时不记录。
        data, hidden, head = _hidden_case(seed=5)
        chunk_size = 2 if mode == "chunk" else None
        cfg = _config("tis", mode=mode, chunk_size=chunk_size, rollout_is=_RecordingRolloutIS())
        _RecordingRolloutIS.calls.clear()
        skipped = _parameter_grads(cfg, data, hidden, head)
        skipped_calls = list(_RecordingRolloutIS.calls)
        _RecordingRolloutIS.calls.clear()
        # The old-policy pass binds old_logprobs before the update; the loss itself never reads them.
        with_old = {**data, "old_logprobs": torch.full_like(data["rollout_logprobs"], -1.5)}
        kept = _parameter_grads(cfg, with_old, hidden, head)

        for skipped_value, kept_value in zip(skipped[:3], kept[:3]):
            assert torch.equal(skipped_value, kept_value)

        logp_y = (hidden @ head.T).log_softmax(-1).gather(-1, data["shifted_labels"].clamp_min(0).unsqueeze(-1))
        logp_y = logp_y.squeeze(-1)
        valid = data["shifted_labels"] != IGNORE_IDX
        num_chunks = (valid.shape[1] + 1) // 2 if mode == "chunk" else 1
        assert len(skipped_calls) == num_chunks
        assert _RecordingRolloutIS.calls == []
        recorded_old = torch.cat([call[0] for call in skipped_calls], dim=1)
        recorded_rollout = torch.cat([call[1] for call in skipped_calls], dim=1)
        recorded_valid = torch.cat([call[2] for call in skipped_calls], dim=1)
        torch.testing.assert_close(recorded_old, logp_y)
        assert torch.equal(recorded_rollout, data["rollout_logprobs"])
        assert torch.equal(recorded_valid, valid)

        sum_keys = ("reduced_sc_train_logp_sum", "reduced_sc_rollout_logp_sum", "reduced_sc_rollout_kl_sum")
        assert all(key in skipped[3] for key in sum_keys)
        assert not any(key in kept[3] for key in sum_keys)
        metrics = cfg.finalize_metrics(skipped[3], "cpu")
        assert metrics["sc_train_logp"] == pytest.approx(float(logp_y[valid].mean()), rel=1e-5)
        assert metrics["sc_rollout_logp"] == pytest.approx(float(data["rollout_logprobs"][valid].mean()), rel=1e-5)
        # Same sign as mismatch_kl: the mean of rollout - train over the valid tokens.
        expected_kl = float((data["rollout_logprobs"] - logp_y)[valid].mean())
        assert metrics["sc_rollout_kl"] == pytest.approx(expected_kl, rel=1e-4, abs=1e-6)
        kept_metrics = cfg.finalize_metrics(kept[3], "cpu")
        assert not {"sc_train_logp", "sc_rollout_logp", "sc_rollout_kl"} & set(kept_metrics)

    @pytest.mark.parametrize("mode", ["eager", "chunk"])
    def test_step0_capture_consumes_logprobs_without_double_recording(self, mode):
        # 行为:step 0 捕获只保存训练 logprob 且不在 loss_fn 记录 ratio;消费后旧策略指标路径记录一次。
        data, hidden, head = _hidden_case(seed=5)
        chunk_size = 2 if mode == "chunk" else None
        cfg = _config(
            "tis",
            mode=mode,
            chunk_size=chunk_size,
            skip_unused_old_logprobs=True,
            rollout_is=_RecordingRolloutIS(),
        )
        ctx = cfg.build(data, device="cpu")
        assert ctx is not None
        ctx.capture_start_logprobs = True
        [ctx] = cfg.loss_ctx_cls.build_batches([ctx])
        hidden_t = hidden.clone().requires_grad_(True)
        head_t = head.clone().requires_grad_(True)
        _RecordingRolloutIS.calls.clear()
        loss, (_, extra_info) = ctx.forward(hidden_t, head_t)
        loss.backward()

        assert _RecordingRolloutIS.calls == []
        logp_y = (hidden @ head.T).log_softmax(-1).gather(-1, data["shifted_labels"].clamp_min(0).unsqueeze(-1))
        captured = ctx.consume_captured_logprobs()
        torch.testing.assert_close(captured, logp_y.squeeze(-1))
        assert ctx.loss_kwargs.old_logprobs is not None
        assert not ctx.capture_start_logprobs
        with pytest.raises(AssertionError):
            ctx.consume_captured_logprobs()

        valid = data["shifted_labels"] != IGNORE_IDX
        ctx.compute_rollout_is(None, torch.tensor([valid.sum()]))
        assert len(_RecordingRolloutIS.calls) == 1
        torch.testing.assert_close(_RecordingRolloutIS.calls[0][0], logp_y.squeeze(-1))
        assert "reduced_sc_train_logp_sum" in extra_info


def _topk(rows: list[list[tuple[int, float]]], k: int) -> SamplerTopK:
    ids = np.full((len(rows), k), -1, dtype=np.int32)
    logprobs = np.full((len(rows), k), -np.inf, dtype=np.float32)
    for index, row in enumerate(rows):
        for slot, (token_id, logprob) in enumerate(row):
            ids[index, slot] = token_id
            logprobs[index, slot] = logprob
    return SamplerTopK(token_ids=ids, logprobs=logprobs)


def _published_state(sampler_topk: SamplerTopK | None, uid: int = 1) -> RolloutState:
    state = RolloutState(
        rollout_id=uid,
        group_id=1,
        message=[],
        prompt_ids=[1, 2, 3],
        response_ids=[4, 5, 6],
        status=Status.COMPLETED,
        reward={"score": 1.0},
    )
    state.response_model_steps = [1, 1, 1]
    state.set_training_fields(
        input_ids=[1, 2, 3, 4, 5, 6],
        labels=[-100, -100, -100, 4, 5, 6],
        logprobs=[0.0, 0.0, 0.0, -0.1, -0.2, -0.3],
        sampler_topk=sampler_topk,
    )
    return state


def _response_topk(k: int = 2) -> SamplerTopK:
    # Prompt rows hold no distribution; response rows 3..5 produced tokens 4, 5, 6.
    return _topk([[], [], [], [(4, -0.1), (7, -2.5)], [(8, -0.5), (5, -0.2)][:k], [(6, -0.3)]], k)


def _train_batch(states: list[RolloutState], loss_cfg, pack_max_length: int | None = None) -> TrainBatch:
    if pack_max_length is None:
        pack_max_length = sum(len(state.input_ids or []) - 1 for state in states)
    return TrainBatch(
        states,
        RankPlan(global_indices=tuple(range(len(states))), steps=((tuple(range(len(states))),),)),
        {  # type: ignore[arg-type]
            "rollout_idx": 0,
            "use_3d_position_ids": False,
            "pack_loss_keys": ["rollout_logprobs"],
            "has_routed_experts": False,
        },
        DistillationTrainerAdapter(None),
        pack_max_length=pack_max_length,
        model_cfg=SimpleNamespace(  # type: ignore[arg-type]
            n_routed_experts=0, num_hidden_layers=1, num_experts_per_tok=1, vocab_size=VOCAB_SIZE
        ),
        teacher_loss_keys=[],
        distillation_config=None,
        required_loss_keys=loss_cfg.required_loss_keys,
    )


_DEFAULT_KEYS = object()


def _spec(loss_cfg, *, loss_keys: tuple[str, ...] | None | object = _DEFAULT_KEYS) -> PackSpec:
    keys = ("advantages", *loss_cfg.required_loss_keys) if loss_keys is _DEFAULT_KEYS else loss_keys
    return PackSpec(
        need_visual=False,
        need_routed_experts=False,
        loss_keys=keys,  # type: ignore[arg-type]
        device="cpu",
    )


class TestSamplerTopKContract:
    def test_sampler_topk_rejects_bad_layout(self):
        # 行为:SamplerTopK 拒绝错误 dtype、形状不一致或宽度为零的数组。
        good_ids = np.zeros((3, 2), dtype=np.int32)
        good_logprobs = np.zeros((3, 2), dtype=np.float32)
        for ids, logprobs in (
            (good_ids.astype(np.int64), good_logprobs),
            (good_ids, good_logprobs.astype(np.float64)),
            (good_ids, good_logprobs[:2]),
            (good_ids[:, :0], good_logprobs[:, :0]),
            (good_ids.reshape(-1), good_logprobs.reshape(-1)),
        ):
            with pytest.raises(ValueError, match="Sampler top-k arrays"):
                SamplerTopK(token_ids=ids, logprobs=logprobs)

    def test_publish_validate_and_reset(self):
        # 行为:set_training_fields 发布摘要，reset_response 清除 sampler_topk。
        state = _published_state(_response_topk())
        assert state.train_meta is not None and state.train_meta.has_sampler_topk
        state.validate_training()

        state.reset_response()
        assert state.sampler_topk is None

        plain = _published_state(None)
        assert plain.train_meta is not None and not plain.train_meta.has_sampler_topk

    def test_row_mismatch_leaves_no_partial_update(self):
        # 行为:行数不匹配时不留下半更新。
        state = _published_state(None)
        with pytest.raises(ValueError, match="sampler_topk rows mismatch"):
            state.set_training_fields(
                input_ids=[1, 2, 3, 4, 5, 6],
                labels=[-100, -100, -100, 4, 5, 6],
                logprobs=None,
                sampler_topk=_topk([[]] * 5, 2),
            )
        assert state.sampler_topk is None
        assert state.logprobs == [0.0, 0.0, 0.0, -0.1, -0.2, -0.3]

    def test_validate_training_detects_stale_flag(self):
        # 行为:摘要与 sampler_topk 不一致时 validate_training 报错。
        state = _published_state(_response_topk())
        state.sampler_topk = None
        with pytest.raises(ValueError, match="inconsistent"):
            state.validate_training()

    def test_train_batch_shifts_and_pads_sampler_topk(self):
        # 行为:TrainBatch 按 PackSpec.loss_keys 请求加载并位移 top-k，padding 槽位补 -1/-inf。
        states = [_published_state(_response_topk(), uid=1), _published_state(_response_topk(), uid=2)]
        loss_cfg = ScoreCenteringLossConfig()
        batch = _train_batch(states, loss_cfg, pack_max_length=13)
        batch.set_advantages([1.0, -1.0])
        pack = batch.pack((0, 1), _spec(loss_cfg))
        ids = pack.loss_fields["sampler_topk_ids"]
        logprobs = pack.loss_fields["sampler_topk_logprobs"]
        assert ids.dtype == torch.long and logprobs.dtype == torch.float32
        assert ids.shape == (1, 13, 2) and logprobs.shape == (1, 13, 2)
        # Shifted like rollout_logprobs: loss position t uses input row t + 1.
        expected_ids = [[-1, -1], [-1, -1], [4, 7], [8, 5], [6, -1]]
        assert ids[0, :5].tolist() == expected_ids
        assert ids[0, 5:10].tolist() == expected_ids
        assert (ids[0, 10:] == -1).all() and torch.isneginf(logprobs[0, 10:]).all()
        torch.testing.assert_close(logprobs[0, 2], torch.tensor([-0.1, -2.5]))
        assert torch.isneginf(logprobs[0, 4, 1])
        assert pack.loss_fields["rollout_logprobs"].shape == (1, 13)

        padding_pack = batch.pack((), _spec(loss_cfg))
        assert padding_pack.loss_fields["sampler_topk_ids"].shape == (1, 13, 2)
        assert (padding_pack.loss_fields["sampler_topk_ids"] == -1).all()

        loss_ctx = loss_cfg.build(pack.loss_fields, like=pack.seq_ctx)
        assert loss_ctx is not None and loss_ctx.loss_kwargs.sampler_topk_ids is not None
        assert loss_ctx.loss_kwargs.sampler_topk_ids.shape == (1, 13, 2)

    def test_train_batch_skips_sampler_topk_for_other_losses(self):
        # 行为:非 score centering 的 loss 不请求也不物化 sampler top-k 字段。
        grpo = GRPOLossConfig(policy_loss_cfg={})
        batch = _train_batch([_published_state(_response_topk())], grpo)
        batch.set_advantages([1.0])
        pack = batch.pack((0,), _spec(grpo, loss_keys=None))
        assert "sampler_topk_ids" not in pack.loss_fields

    def test_train_batch_requires_sampler_topk(self):
        # 行为:loss 要求 top-k 而样本缺失时在构建批次时直接报错。
        with pytest.raises(ValueError, match="requires sampler_topk"):
            _train_batch([_published_state(None)], ScoreCenteringLossConfig())

    @pytest.mark.parametrize(
        "row, message",
        [
            ([(VOCAB_SIZE, -0.1)], "must be -1 or in"),
            ([(4, -0.1), (4, -0.2)], "distinct"),
            ([(4, 0.5)], "finite and <= 0"),
            ([(4, -np.inf)], "finite and <= 0"),
            ([(4, np.nan)], "finite and <= 0"),
        ],
    )
    def test_train_batch_rejects_invalid_values(self, row, message):
        # 行为:非法 id/重复/非法 logprob 在构建批次时被拒绝。
        topk = _topk([[], [], [], row, [(5, -0.2)], [(6, -0.3)]], 2)
        with pytest.raises(ValueError, match=message):
            _train_batch([_published_state(topk)], ScoreCenteringLossConfig())

    def test_train_batch_rejects_supervised_token_without_head(self):
        # 行为:监督位没有记录任何 head 时被拒绝并指出位置。
        topk = _response_topk()
        topk.token_ids[4] = -1
        topk.logprobs[4] = -np.inf
        with pytest.raises(ValueError, match=r"head for every supervised token.*\[3\]"):
            _train_batch([_published_state(topk)], ScoreCenteringLossConfig())

    def test_train_batch_accepts_unsupervised_row_without_head(self):
        # 行为:非监督位可以没有 head。
        state = _published_state(_response_topk())
        state.set_training_fields(
            input_ids=state.input_ids,
            labels=[-100, -100, -100, 4, -100, 6],
            logprobs=state.logprobs,
            sampler_topk=_topk([[], [], [], [(4, -0.1)], [], [(6, -0.3)]], 2),
        )
        loss_cfg = ScoreCenteringLossConfig()
        batch = _train_batch([state], loss_cfg)
        batch.set_advantages([1.0])
        pack = batch.pack((0,), _spec(loss_cfg))
        assert pack.loss_fields["sampler_topk_ids"][0, 3].tolist() == [-1, -1]

    def test_train_batch_rejects_logprob_on_empty_slot(self):
        # 行为:id 为 -1 的槽位 logprob 必须是 -inf。
        topk = _response_topk()
        topk.logprobs[4, 0] = -1.0
        topk.token_ids[4, 0] = -1
        with pytest.raises(ValueError, match="-inf for id -1"):
            _train_batch([_published_state(topk)], ScoreCenteringLossConfig())

    def test_train_batch_ignores_unused_first_row(self):
        # 行为:第 0 行不产生训练位置，其内容不参与校验。
        topk = _response_topk()
        topk.token_ids[0, 0] = VOCAB_SIZE + 5
        topk.logprobs[0, 0] = 1.0
        _train_batch([_published_state(topk)], ScoreCenteringLossConfig())

    def test_train_batch_rejects_mixed_widths(self):
        # 行为:同一 batch 内 top-k 宽度不同时直接报错。
        wide = _topk([[], [], [], [(4, -0.1)], [(5, -0.2)], [(6, -0.3)]], 3)
        states = [_published_state(_response_topk(2), uid=1), _published_state(wide, uid=2)]
        with pytest.raises(ValueError, match="width must be equal"):
            _train_batch(states, ScoreCenteringLossConfig())


class _FakeSpMesh:
    def size(self) -> int:
        return 1


class _FakeEngine:
    """Deterministic CPU student that runs the real score-centering contexts."""

    def __init__(self) -> None:
        torch.manual_seed(0)
        self.head = torch.nn.Linear(HIDDEN_SIZE, VOCAB_SIZE, bias=False)
        self.forward_only_calls = 0
        self.fp8_precompute_calls = 0
        self.train_step_calls = 0
        self.step_contexts: list[list] = []

    @staticmethod
    def _hidden(seq_len: int) -> torch.Tensor:
        return torch.zeros(1, seq_len, HIDDEN_SIZE)

    def _maybe_precompute_float8_dynamic_scale_for_fsdp(self) -> None:
        self.fp8_precompute_calls += 1

    def forward_only(self, *, seq_ctx, loss_ctx):
        self.forward_only_calls += 1
        return {"loss": torch.zeros_like(loss_ctx.loss_kwargs.shifted_labels, dtype=torch.float32)}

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


class TestScoreCenteringActorSkipPath:
    @staticmethod
    def _worker(cfg: ScoreCenteringLossConfig, engine: _FakeEngine) -> ActorWorker:
        worker = ActorWorker.__new__(ActorWorker)
        worker.__dict__.update(
            config=SimpleNamespace(
                loss_cfg=cfg,
                model_cfg=Qwen3Dense0P6BConfig(),
                pack_max_length=8,
                distillation_config=None,
            ),
            loss_cfg=cfg,
            device="cpu",
            rank=0,
            logger=logging.getLogger("test_score_centering_skip"),
            sp_mesh=_FakeSpMesh(),
            engine=engine,
            logprob_cfg=LogProbConfig(chunk_size=None, mode="eager"),
            lr_scheduler=None,
            _has_ref=False,
            _train_teacher_manager=None,
            mtp_cfgs=[],
            _mtp_trainable_parameters=[],
            _sft_dataloader=None,
            _rollout_steps_per_sft=1000,
            _rollout_step=0,
            _global_train_step=0,
            _global_grad_tokens=None,
            _profile_step=set(),
            _profile_time=False,
            _profile_memory=False,
            log_dir=None,
        )
        return worker

    @staticmethod
    def _batch(steps: list[list[int]], worker: ActorWorker) -> TrainBatch:
        states = [_published_state(_response_topk(), uid=index) for index in range(sum(len(step) for step in steps))]
        batch = TrainBatch(
            states,
            RankPlan(
                global_indices=tuple(range(len(states))),
                steps=tuple(tuple((index,) for index in step) for step in steps),
            ),
            {
                "rollout_idx": 0,
                "use_3d_position_ids": False,
                "pack_loss_keys": ["rollout_logprobs"],
                "has_routed_experts": False,
            },
            DistillationTrainerAdapter(None),
            pack_max_length=8,
            model_cfg=SimpleNamespace(
                n_routed_experts=0, num_hidden_layers=1, num_experts_per_tok=1, vocab_size=VOCAB_SIZE
            ),  # type: ignore[arg-type]
            teacher_loss_keys=worker.teacher_loss_keys(),
            distillation_config=None,
            required_loss_keys=worker.loss_cfg.required_loss_keys,
        )
        batch.set_advantages([0.0] * len(states))
        return batch

    def test_skip_old_forward_records_each_token_once_and_consumes_step0_capture(self):
        # 行为:score centering 跳过旧策略前向,step 0 捕获后经旧策略指标路径记录 ratio,后续 step 由 loss 记录,
        # 每个有效 token 恰好被 record_ratio 看到一次。
        cfg = _config("tis", skip_unused_old_logprobs=True, rollout_is=_RecordingRolloutIS())
        engine = _FakeEngine()
        worker = self._worker(cfg, engine)
        batch = self._batch([[0, 1], [2]], worker)
        _RecordingRolloutIS.calls.clear()
        with (
            patch(
                "xtuner.v1.rl.trainer.role_worker.DEVICE_MODULE",
                SimpleNamespace(reset_peak_memory_stats=lambda: None),
            ),
            patch("xtuner.v1.rl.trainer.role_worker.DEVICE", "cpu"),
            patch("xtuner.v1.rl.trainer.role_worker.get_device_memory_stats", return_value={}),
            patch("torch.distributed.all_reduce", lambda *args, **kwargs: None),
        ):
            result = worker.fit(batch)

        assert engine.forward_only_calls == 0 and engine.fp8_precompute_calls == 0
        assert engine.train_step_calls == 2
        step0_ctxs, step1_ctxs = engine.step_contexts
        assert all(ctx.loss_kwargs.old_logprobs is not None for ctx in step0_ctxs)
        assert step1_ctxs[0].loss_kwargs.old_logprobs is None
        assert all(not ctx.capture_start_logprobs for ctx in (*step0_ctxs, *step1_ctxs))
        # Each sampled state has three supervised response tokens.
        recorded_tokens = sum(int(call[2].sum()) for call in _RecordingRolloutIS.calls)
        assert recorded_tokens == 9
        assert result["train_metrics"][0]["sc_train_logp"] < 0.0
        assert result["train_entropy"] > 0.0


class TestScoreCenteringConfig:
    def test_required_loss_keys(self):
        # 行为:配置声明所需 pack 字段;GRPO 不声明额外字段。
        assert ScoreCenteringLossConfig().required_loss_keys == [
            "rollout_logprobs",
            "sampler_topk_ids",
            "sampler_topk_logprobs",
        ]
        assert GRPOLossConfig(policy_loss_cfg={"loss_type": "vanilla"}).required_loss_keys == []

    @pytest.mark.parametrize(
        "rollout_is",
        [
            RolloutImportanceSampling(rollout_is_threshold=(2.0, 0.0)),
            RolloutImportanceSampling(rollout_is_mask_threshold=(2.0, 0.5)),
            RolloutImportanceSampling(rollout_is_veto_threshold=(10.0, 0.1)),
        ],
    )
    def test_rejects_enabled_rollout_is(self, rollout_is):
        # 行为:rollout_is 阈值与 loss 内置权重冲突，配置时拒绝。
        with pytest.raises(ValueError, match="rollout_is"):
            ScoreCenteringLossConfig(rollout_is=rollout_is)

    @pytest.mark.parametrize(
        "policy_loss_cfg",
        [{"cliprange_low": 0.2, "cliprange_high": 0.2}, {"loss_type": "vanilla"}, {"clip_ratio_c": 3.0}],
    )
    def test_rejects_policy_loss_cfg(self, policy_loss_cfg):
        # 行为:score centering 不接受 policy_loss_cfg。
        with pytest.raises(ValueError, match="policy_loss_cfg"):
            ScoreCenteringLossConfig(policy_loss_cfg=policy_loss_cfg)

    @pytest.mark.parametrize("bounds", [(1.0, 1.0), (0.5, 1.0), (2.0, -0.1), (float("inf"), 0.0)])
    def test_rejects_bad_weight_bounds(self, bounds):
        # 行为:weight_bounds 必须是有限且 upper > lower >= 0。
        with pytest.raises(ValueError, match="weight_bounds"):
            ScoreCenteringLossConfig(weight="mis", weight_bounds=bounds)

    def test_rejects_liger_mode_and_bad_eps(self):
        # 行为:liger 模式与非法 tail_eps 被拒绝。
        with pytest.raises(ValueError, match="mode"):
            ScoreCenteringLossConfig(mode="liger")
        with pytest.raises(ValueError, match="tail_eps"):
            ScoreCenteringLossConfig(tail_eps=0.0)

    def test_rejects_unknown_weight(self):
        # 行为:未知权重模式被 pydantic 校验拒绝。
        with pytest.raises(ValueError, match="weight"):
            ScoreCenteringLossConfig(weight="sequence")  # type: ignore[arg-type]
