"""Chunked-loss supervision compaction and MoE dead attention-output release tests.

Covered behavior:
- LMHeadLossContext.chunk_mode drops ``ignore_idx`` positions before ChunkLoss GEMMs (zero-copy
  slice for contiguous response tails, index_select for discontiguous spans, 2-chunk masked
  fallback on 0-supervised ranks so FSDP2 lm_head post-backward hooks fire uniformly) while
  bypassing compaction when ``capture_start_logprobs`` requires full-sequence step-0 logprobs.
- BaseLossKwargs.select_tokens slices or indexes every ``dim > 0`` tensor along ``dim=1`` while
  preserving scalars, ``None``, and non-tensor metadata.
- ModelForwardExtraLogInfo.append accumulates metrics across micro-batches with unequal chunk
  counts while preserving the micro-batch axis when chunk counts match.
- MoEDecoderLayer releases unused ``attn_outputs`` before dispatch/combine unless a subclass
  overrides ``_build_output`` / ``_build_micro_batch_output``.
"""

from __future__ import annotations

import weakref

import pytest
import torch

from xtuner.v1.data_proto import SequenceContext
from xtuner.v1.loss.base_loss_ctx import BaseLossKwargs
from xtuner.v1.loss.ce_loss import CELossConfig, CELossKwargs
from xtuner.v1.model.base import BaseModel, ModelOutputs
from xtuner.v1.model.utils.misc import ModelForwardExtraLogInfo
from xtuner.v1.module.decoder_layer.moe_decoder_layer import MoEDecoderLayer
from xtuner.v1.rl.loss import DistillationLossConfig, DistillationLossContext, GRPOLossConfig, GRPOLossContext
from xtuner.v1.rl.loss.base_loss import BaseRLLossContext
from xtuner.v1.rl.loss.distillation_loss import DistillationLossKwargs
from xtuner.v1.rl.loss.grpo_loss import GRPOLossKwargs
from xtuner.v1.rl.utils import gather_logprobs


POLICY_LOSS_CFG = {"loss_type": "vanilla", "cliprange_low": 0.2, "cliprange_high": 0.2}


def _run_ce(labels: torch.Tensor, hidden: torch.Tensor, head_weight: torch.Tensor, mode: str, chunk_size: int = 4):
    cfg = CELossConfig(mode=mode, chunk_size=chunk_size, loss_reduction="token")
    ctx = cfg.build({"shifted_labels": labels}, sp_mesh=None, device="cpu")
    assert ctx is not None
    ctx = type(ctx).build_batches([ctx])[0]
    h = hidden.detach().clone().requires_grad_(True)
    w = head_weight.detach().clone().requires_grad_(True)
    loss, (_, extra_info) = ctx.forward(h, w)
    loss.backward()
    return loss, h, w, extra_info


@pytest.mark.parametrize("pattern", ["all_masked", "contiguous_tail", "discontiguous", "full", "mixed_batch"])
def test_chunk_mode_matches_eager_with_masked_tokens(pattern: str) -> None:
    torch.manual_seed(0)
    bs, seq, hidden_dim, vocab = 1, 23, 8, 11
    labels = torch.randint(0, vocab, (bs, seq), dtype=torch.long)
    if pattern == "all_masked":
        labels.fill_(-100)
    elif pattern == "contiguous_tail":
        labels[:, :15] = -100
    elif pattern == "discontiguous":
        mask = torch.zeros(bs, seq, dtype=torch.bool)
        mask[:, 5:9] = True
        mask[:, 17:] = True
        labels = labels.masked_fill(~mask, -100)
    elif pattern == "mixed_batch":
        bs = 2
        labels = torch.randint(0, vocab, (bs, seq), dtype=torch.long)
        labels[0].fill_(-100)
        labels[1, :6] = -100
    hidden = torch.randn(bs, seq, hidden_dim)
    head_weight = torch.randn(vocab, hidden_dim)

    eager_loss, eager_h, eager_w, _ = _run_ce(labels, hidden, head_weight, "eager")
    chunk_loss, chunk_h, chunk_w, chunk_extra = _run_ce(labels, hidden, head_weight, "chunk", chunk_size=4)

    torch.testing.assert_close(chunk_loss, eager_loss)
    torch.testing.assert_close(chunk_h.grad, eager_h.grad)
    torch.testing.assert_close(chunk_w.grad, eager_w.grad)
    assert chunk_w.grad is not None
    torch.testing.assert_close(chunk_extra["local_base_loss"], eager_loss.detach())


def test_near_full_discontiguous_pack_skips_redundant_copy() -> None:
    """Packed pretraining with only document-boundary ignore_idx keeps the same chunk count and
    must not allocate an extra gathered hidden_states copy."""
    torch.manual_seed(11)
    bs, seq, hidden_dim, vocab, chunk_size = 1, 16, 6, 9, 4
    labels = torch.randint(0, vocab, (bs, seq), dtype=torch.long)
    # 14/16 supervised tokens with an internal boundary mask -> still ceil(14/4) == 4 chunks.
    labels[0, 0] = -100
    labels[0, 8] = -100
    hidden = torch.randn(bs, seq, hidden_dim)
    head_weight = torch.randn(vocab, hidden_dim)

    cfg = CELossConfig(mode="chunk", chunk_size=chunk_size, loss_reduction="token")
    ctx = cfg.build({"shifted_labels": labels}, sp_mesh=None, device="cpu")
    assert ctx is not None
    [ctx] = type(ctx).build_batches([ctx])

    seen_ptrs: list[int] = []
    orig_loss_fn = ctx.loss_fn

    def _recording_loss_fn(h_chunk, w, b, kw):
        seen_ptrs.append(h_chunk.untyped_storage().data_ptr())
        return orig_loss_fn(h_chunk, w, b, kw)

    ctx.loss_fn = _recording_loss_fn  # type: ignore[method-assign]
    h = hidden.clone().requires_grad_(True)
    w = head_weight.clone().requires_grad_(True)
    loss_c, _ = ctx.forward(h, w)
    loss_c.backward()

    assert len(seen_ptrs) == 4
    assert all(ptr == h.untyped_storage().data_ptr() for ptr in seen_ptrs)

    loss_e, h_e, w_e, _ = _run_ce(labels, hidden, head_weight, "eager", chunk_size=chunk_size)
    torch.testing.assert_close(loss_c, loss_e)
    torch.testing.assert_close(h.grad, h_e.grad)
    torch.testing.assert_close(w.grad, w_e.grad)


def test_all_masked_chunk_loss_is_zero_with_zero_grads() -> None:
    torch.manual_seed(1)
    seq, hidden_dim, vocab = 19, 6, 9
    labels = torch.full((1, seq), -100, dtype=torch.long)
    hidden = torch.randn(1, seq, hidden_dim)
    head_weight = torch.randn(vocab, hidden_dim)

    loss, h, w, extra_info = _run_ce(labels, hidden, head_weight, "chunk", chunk_size=5)
    assert loss.ndim == 0
    torch.testing.assert_close(loss, torch.zeros_like(loss))
    assert h.grad is not None and torch.count_nonzero(h.grad) == 0
    assert w.grad is not None and torch.count_nonzero(w.grad) == 0
    torch.testing.assert_close(extra_info["local_base_loss"], torch.zeros_like(extra_info["local_base_loss"]))


def test_select_tokens_supports_indices_and_zero_copy_slices() -> None:
    class ExtendedKwargs(BaseLossKwargs):
        labels: torch.Tensor
        weights: torch.Tensor
        topk: torch.Tensor
        scalar: torch.Tensor
        optional: torch.Tensor | None = None

    kwargs = ExtendedKwargs(
        labels=torch.arange(8).view(2, 4),
        weights=torch.ones(2, 4),
        topk=torch.arange(24).view(2, 4, 3),
        scalar=torch.tensor(1.0),
    )
    indices = torch.tensor([1, 3])
    selected = kwargs.select_tokens(indices)
    assert isinstance(selected, ExtendedKwargs)
    torch.testing.assert_close(selected.labels, kwargs.labels.index_select(1, indices))
    torch.testing.assert_close(selected.weights, kwargs.weights.index_select(1, indices))
    torch.testing.assert_close(selected.topk, kwargs.topk.index_select(1, indices))
    assert selected.scalar is kwargs.scalar
    assert selected.optional is None

    sliced = kwargs.select_tokens(slice(1, 3))
    torch.testing.assert_close(sliced.topk, kwargs.topk[:, 1:3])
    assert sliced.topk.untyped_storage().data_ptr() == kwargs.topk.untyped_storage().data_ptr()


def test_ce_loss_kwargs_accepts_select_tokens_roundtrip() -> None:
    kwargs = CELossKwargs(shifted_labels=torch.tensor([[1, -100, 2]]), loss_weight=torch.tensor([[1.0, 0.0, 1.0]]))
    selected = kwargs.select_tokens(torch.tensor([0, 2]))
    torch.testing.assert_close(selected.shifted_labels, torch.tensor([[1, 2]]))
    torch.testing.assert_close(selected.loss_weight, torch.tensor([[1.0, 1.0]]))


def _summed(value: torch.Tensor) -> torch.Tensor:
    return value.reshape(-1).sum()


def _grpo_context(mode: str, labels: torch.Tensor, old_logprobs: torch.Tensor, advantages: torch.Tensor):
    cfg = GRPOLossConfig(policy_loss_cfg=POLICY_LOSS_CFG, mode=mode, chunk_size=3)
    ctx = GRPOLossContext(
        cfg,
        GRPOLossKwargs(shifted_labels=labels, old_logprobs=old_logprobs, advantages=advantages),
    )
    return GRPOLossContext.build_batches([ctx])[0]


@pytest.mark.parametrize("labels_kind", ["partial", "all_masked"])
def test_grpo_chunk_mode_compaction_matches_eager(labels_kind: str) -> None:
    torch.manual_seed(2)
    bs, seq, hidden_dim, vocab = 1, 13, 6, 8
    labels = torch.randint(0, vocab, (bs, seq), dtype=torch.long)
    if labels_kind == "all_masked":
        labels.fill_(-100)
    else:
        labels[:, :9] = -100
    hidden = torch.randn(bs, seq, hidden_dim)
    head_weight = torch.randn(vocab, hidden_dim)
    old_logprobs = torch.full((bs, seq), -2.0)
    advantages = torch.linspace(-1.0, 1.0, seq).view(1, seq)

    eager_ctx = _grpo_context("eager", labels, old_logprobs, advantages)
    chunk_ctx = _grpo_context("chunk", labels, old_logprobs, advantages)

    h_e = hidden.clone().requires_grad_(True)
    w_e = head_weight.clone().requires_grad_(True)
    loss_e, (_, info_e) = eager_ctx.forward(h_e, w_e)
    loss_e.backward()
    h_c = hidden.clone().requires_grad_(True)
    w_c = head_weight.clone().requires_grad_(True)
    loss_c, (_, info_c) = chunk_ctx.forward(h_c, w_c)
    loss_c.backward()

    torch.testing.assert_close(loss_c, loss_e)
    torch.testing.assert_close(h_c.grad, h_e.grad)
    torch.testing.assert_close(w_c.grad, w_e.grad)
    torch.testing.assert_close(
        _summed(info_c["reduced_train_policy_valid_count"]), info_e["reduced_train_policy_valid_count"]
    )
    torch.testing.assert_close(
        _summed(info_c["reduced_train_policy_ratio_abs_dev_sum"]),
        info_e["reduced_train_policy_ratio_abs_dev_sum"],
    )


def _distillation_context(mode: str, labels: torch.Tensor, old_logprobs: torch.Tensor, teacher_logprobs: torch.Tensor):
    cfg = DistillationLossConfig(policy_loss_cfg=POLICY_LOSS_CFG, loss_mode="k1", mode=mode, chunk_size=3)
    kwargs = DistillationLossKwargs(
        shifted_labels=labels,
        advantages=torch.zeros_like(labels, dtype=torch.float32),
        old_logprobs=old_logprobs,
        teacher_logprobs=teacher_logprobs,
    )
    ctx = DistillationLossContext(cfg, kwargs)
    assert isinstance(ctx, BaseRLLossContext)
    return DistillationLossContext.build_batches([ctx])[0]


@pytest.mark.parametrize("labels_kind", ["partial", "all_masked"])
def test_distillation_chunk_mode_compaction_matches_eager(labels_kind: str) -> None:
    torch.manual_seed(3)
    bs, seq, hidden_dim, vocab = 1, 11, 6, 7
    labels = torch.randint(0, vocab, (bs, seq), dtype=torch.long)
    if labels_kind == "all_masked":
        labels.fill_(-100)
    else:
        labels[:, :5] = -100
    hidden = torch.randn(bs, seq, hidden_dim)
    head_weight = torch.randn(vocab, hidden_dim)
    old_logprobs = torch.full((bs, seq), -1.5)
    teacher_logprobs = torch.full((bs, seq), -0.5)

    eager_ctx = _distillation_context("eager", labels, old_logprobs, teacher_logprobs)
    chunk_ctx = _distillation_context("chunk", labels, old_logprobs, teacher_logprobs)

    h_e = hidden.clone().requires_grad_(True)
    w_e = head_weight.clone().requires_grad_(True)
    loss_e, (_, info_e) = eager_ctx.forward(h_e, w_e)
    loss_e.backward()
    h_c = hidden.clone().requires_grad_(True)
    w_c = head_weight.clone().requires_grad_(True)
    loss_c, (_, info_c) = chunk_ctx.forward(h_c, w_c)
    loss_c.backward()

    torch.testing.assert_close(loss_c, loss_e)
    torch.testing.assert_close(h_c.grad, h_e.grad)
    torch.testing.assert_close(w_c.grad, w_e.grad)
    torch.testing.assert_close(
        _summed(info_c["reduced_distillation_valid_count"]), info_e["reduced_distillation_valid_count"]
    )
    torch.testing.assert_close(
        _summed(info_c["reduced_distillation_abs_loss_sum"]), info_e["reduced_distillation_abs_loss_sum"]
    )


def test_topk_distillation_compaction_and_step0_capture_bypass() -> None:
    """Top-K OPD compacts on normal steps and preserves full-sequence capture on step 0."""
    torch.manual_seed(4)
    bs, seq, hidden_dim, vocab, topk = 1, 10, 6, 13, 3
    labels = torch.randint(0, vocab, (bs, seq), dtype=torch.long)
    labels[:, :6] = -100
    hidden = torch.randn(bs, seq, hidden_dim)
    head_weight = torch.randn(vocab, hidden_dim)
    payload = {
        "shifted_labels": labels,
        "advantages": torch.zeros(bs, seq),
        "teacher_logprobs": torch.log_softmax(torch.randn(bs, seq, topk), dim=-1),
        "target_token_ids": torch.randint(0, vocab, (bs, seq, topk)),
    }
    base_kwargs = dict(
        policy_loss_cfg={"loss_type": "vanilla"},
        loss_mode="reverse",
        use_policy_gradient=False,
        task_adv_weight=0.0,
        top_k=topk,
        skip_unused_old_logprobs=True,
    )
    eager_cfg = DistillationLossConfig(mode="eager", **base_kwargs)
    chunk_cfg = DistillationLossConfig(mode="chunk", chunk_size=2, **base_kwargs)

    eager_ctx = eager_cfg.build(data=payload, device="cpu")
    chunk_ctx = chunk_cfg.build(data=payload, device="cpu")
    assert eager_ctx is not None and chunk_ctx is not None
    [eager_ctx] = DistillationLossContext.build_batches([eager_ctx])
    [chunk_ctx] = DistillationLossContext.build_batches([chunk_ctx])

    h_e = hidden.clone().requires_grad_(True)
    w_e = head_weight.clone().requires_grad_(True)
    loss_e, _ = eager_ctx.forward(h_e, w_e)
    loss_e.backward()

    h_c = hidden.clone().requires_grad_(True)
    w_c = head_weight.clone().requires_grad_(True)
    loss_c, _ = chunk_ctx.forward(h_c, w_c)
    loss_c.backward()
    torch.testing.assert_close(loss_c, loss_e)
    torch.testing.assert_close(h_c.grad, h_e.grad)
    torch.testing.assert_close(w_c.grad, w_e.grad)

    # Step-0 capture needs full-sequence logprobs across all positions (including ignore_idx).
    capture_ctx = chunk_cfg.build(data=payload, device="cpu")
    assert capture_ctx is not None
    capture_ctx.capture_start_logprobs = True
    [capture_ctx] = DistillationLossContext.build_batches([capture_ctx])
    loss_cap, _ = capture_ctx.forward(hidden.clone().requires_grad_(True), head_weight.clone().requires_grad_(True))
    loss_cap.backward()
    captured = capture_ctx.consume_captured_logprobs()
    expected = gather_logprobs((hidden @ head_weight.t()).float(), labels)
    assert captured.shape == (bs, seq)
    torch.testing.assert_close(captured, expected, atol=1e-6, rtol=1e-6)


def _post_micro_batch_extra_info(infos):
    """Run loss-context extra_info through the MoE wrapper + train-engine append path."""
    outputs = []
    for info in infos:
        mb_info = ModelForwardExtraLogInfo()
        if info:
            mb_info.append(info)
        outputs.append(ModelOutputs(extra_info=mb_info))
    batch_info = BaseModel.post_micro_batch_forward(None, outputs)  # type: ignore[arg-type]
    return batch_info["extra_info"].get()


def _multi_mb_labels(full_seq: int = 16, valid_counts: tuple[int, ...] = (2, 7, 2)) -> list[torch.Tensor]:
    labels_list = []
    for count in valid_counts:
        labels = torch.full((1, full_seq), -100, dtype=torch.long)
        labels[0, :count] = torch.arange(count, dtype=torch.long) % 7
        labels_list.append(labels)
    return labels_list


def _multi_mb_inputs(labels_list, hidden_dim: int = 6, vocab: int = 8):
    torch.manual_seed(7)
    hidden_list = [torch.randn(1, labels.size(1), hidden_dim) for labels in labels_list]
    head_weight = torch.randn(vocab, hidden_dim)
    old_logprobs = [torch.full((1, labels.size(1)), -2.0) for labels in labels_list]
    advantages = [torch.linspace(-1.0, 1.0, labels.size(1)).view(1, -1) for labels in labels_list]
    teacher_logprobs = [torch.full((1, labels.size(1)), -0.5) for labels in labels_list]
    return hidden_list, head_weight, old_logprobs, advantages, teacher_logprobs


def _run_multi_mb_grpo(
    mode: str,
    labels_list: list[torch.Tensor],
    hidden_list: list[torch.Tensor],
    head_weight: torch.Tensor,
    old_logprobs: list[torch.Tensor],
    advantages: list[torch.Tensor],
):
    cfg = GRPOLossConfig(policy_loss_cfg=POLICY_LOSS_CFG, mode=mode, chunk_size=4)
    ctxs = [
        GRPOLossContext(
            cfg,
            GRPOLossKwargs(shifted_labels=labels, old_logprobs=old_lp, advantages=adv),
        )
        for labels, old_lp, adv in zip(labels_list, old_logprobs, advantages, strict=True)
    ]
    ctxs = GRPOLossContext.build_batches(ctxs)
    infos = []
    for ctx, hidden in zip(ctxs, hidden_list, strict=True):
        h = hidden.clone().requires_grad_(True)
        w = head_weight.clone().requires_grad_(True)
        loss, (_, info) = ctx.forward(h, w)
        loss.backward()
        infos.append(info)
    chunk_counts = [info["max_ratio"].shape[0] if mode == "chunk" else 1 for info in infos]
    return _post_micro_batch_extra_info(infos), chunk_counts


def _run_multi_mb_distillation(
    mode: str,
    labels_list: list[torch.Tensor],
    hidden_list: list[torch.Tensor],
    head_weight: torch.Tensor,
    old_logprobs: list[torch.Tensor],
    teacher_logprobs: list[torch.Tensor],
):
    cfg = DistillationLossConfig(policy_loss_cfg=POLICY_LOSS_CFG, loss_mode="k1", mode=mode, chunk_size=4)
    ctxs = [
        DistillationLossContext(
            cfg,
            DistillationLossKwargs(
                shifted_labels=labels,
                advantages=torch.zeros_like(labels, dtype=torch.float32),
                old_logprobs=old_lp,
                teacher_logprobs=teacher_lp,
            ),
        )
        for labels, old_lp, teacher_lp in zip(labels_list, old_logprobs, teacher_logprobs, strict=True)
    ]
    ctxs = DistillationLossContext.build_batches(ctxs)
    infos = []
    for ctx, hidden in zip(ctxs, hidden_list, strict=True):
        h = hidden.clone().requires_grad_(True)
        w = head_weight.clone().requires_grad_(True)
        loss, (_, info) = ctx.forward(h, w)
        loss.backward()
        infos.append(info)
    chunk_counts = [info["max_ratio"].shape[0] if mode == "chunk" else 1 for info in infos]
    return _post_micro_batch_extra_info(infos), chunk_counts


def test_variable_chunk_micro_batches_append_extra_info_matches_eager() -> None:
    """2 vs 7 vs 2 supervised tokens -> unequal chunk counts per microbatch must append cleanly."""
    labels_list = _multi_mb_labels()
    hidden_list, head_weight, old_logprobs, advantages, teacher_logprobs = _multi_mb_inputs(labels_list)

    eager_grpo, _ = _run_multi_mb_grpo("eager", labels_list, hidden_list, head_weight, old_logprobs, advantages)
    chunk_grpo, grpo_chunks = _run_multi_mb_grpo(
        "chunk", labels_list, hidden_list, head_weight, old_logprobs, advantages
    )
    assert grpo_chunks == [1, 2, 1]
    assert set(chunk_grpo) == set(eager_grpo)
    for key in eager_grpo:
        torch.testing.assert_close(chunk_grpo[key], eager_grpo[key], rtol=1e-4, atol=1e-6, msg=f"GRPO {key}")

    eager_distill, _ = _run_multi_mb_distillation(
        "eager", labels_list, hidden_list, head_weight, old_logprobs, teacher_logprobs
    )
    chunk_distill, distill_chunks = _run_multi_mb_distillation(
        "chunk", labels_list, hidden_list, head_weight, old_logprobs, teacher_logprobs
    )
    assert distill_chunks == [1, 2, 1]
    assert set(chunk_distill) == set(eager_distill)
    for key in eager_distill:
        torch.testing.assert_close(chunk_distill[key], eager_distill[key], rtol=1e-4, atol=1e-6, msg=f"Distill {key}")

    for metrics in (chunk_grpo, chunk_distill):
        assert "max_ratio" in metrics
        assert "reduced_train_policy_ratio_min" in metrics
        assert metrics["reduced_train_policy_valid_count"] == pytest.approx(11.0)


def test_equal_chunk_counts_keep_micro_batch_axis_in_extra_log_info() -> None:
    log_info = ModelForwardExtraLogInfo()
    log_info.append({"reduced_train_policy_valid_count": torch.ones((4, 1)), "local_base_loss": torch.tensor(0.5)})
    log_info.append({"reduced_train_policy_valid_count": torch.full((4, 1), 2.0), "local_base_loss": torch.tensor(1.5)})
    assert log_info["reduced_train_policy_valid_count"].shape == (2, 4, 1)
    reduced = log_info.get()
    assert reduced["reduced_train_policy_valid_count"] == pytest.approx(12.0)
    assert reduced["local_base_loss"] == pytest.approx(2.0)


class _LivenessDispatcher:
    def __init__(self, layer: "_AttnLivenessLayer") -> None:
        self.layer = layer

    def dispatch_preprocess(self, *, hidden_states, topk_ids, topk_weights, async_op=False):
        self.layer.alive_at_dispatch_preprocess.append(any(ref() is not None for ref in self.layer.attn_refs))
        return {"hidden_states": hidden_states, "topk_ids": topk_ids}

    def dispatch(self, *, pre_dispatched, topk_weights, async_op=False, decoding=False):
        self.layer.alive_at_dispatch.append(any(ref() is not None for ref in self.layer.attn_refs))
        return {"hidden_states": pre_dispatched["hidden_states"], "topk_weights": topk_weights}

    def dispatch_postprocess(self, *, pre_dispatched, dispatched, async_op=False):
        return {
            "hidden_states": dispatched["hidden_states"],
            "tokens_per_expert": torch.zeros(2, dtype=torch.long),
        }

    def combine_preprocess(
        self, *, hidden_states, pre_dispatched, dispatched, post_dispatched, decoding=False, async_op=False
    ):
        return {"hidden_states": hidden_states}

    def combine(self, *, pre_dispatched, dispatched, post_dispatched, pre_combined, decoding=False, async_op=False):
        return {"hidden_states": pre_combined["hidden_states"]}

    def combine_postprocess(
        self, *, pre_dispatched, dispatched, post_dispatched, pre_combined, combined, async_op=False
    ):
        return {"hidden_states": combined["hidden_states"]}


class _AttnLivenessLayer(MoEDecoderLayer):
    def __init__(self) -> None:
        torch.nn.Module.__init__(self)
        self.n_shared_experts = 0
        self.ep_mesh = None
        self.recv_tokens_hook = None
        self.experts = lambda hidden_states, tokens_per_expert, decoding=False: hidden_states
        self.attn_refs: list[weakref.ReferenceType[torch.Tensor]] = []
        self.alive_at_dispatch_preprocess: list[bool] = []
        self.alive_at_dispatch: list[bool] = []
        self.dispatcher = _LivenessDispatcher(self)

    def _pre_moe_forward(self, *, hidden_states, seq_ctx, position_embeddings, state, attention_kwargs=None):
        hidden = hidden_states * 2
        raw_attn = torch.randn_like(hidden_states)
        dsa_ids = torch.arange(hidden_states.size(1), dtype=torch.int32)
        self.attn_refs.append(weakref.ref(raw_attn))
        router_results = {
            "logits": hidden,
            "router_weights": hidden,
            "topk_ids": torch.zeros(hidden_states.shape[:2], dtype=torch.long),
            "topk_weights": hidden,
        }
        attn_outputs = {"raw_output": raw_attn, "projected_output": hidden, "dsa_topk_ids": dsa_ids}
        return hidden_states, hidden, router_results, attn_outputs

    def _post_moe_forward(self, combined_hidden_states, residual, shared_experts_out):
        return combined_hidden_states + residual


class _CustomOutputAttnLayer(_AttnLivenessLayer):
    def _build_output(self, *, hidden_states, router_results, attn_outputs):
        base = super()._build_output(
            hidden_states=hidden_states, router_results=router_results, attn_outputs=attn_outputs
        )
        return {**base, "dsa_topk_ids": attn_outputs["dsa_topk_ids"]}

    def _build_micro_batch_output(self, *, hidden_states_list, router_results_list, attn_outputs_list):
        base = super()._build_micro_batch_output(
            hidden_states_list=hidden_states_list,
            router_results_list=router_results_list,
            attn_outputs_list=attn_outputs_list,
        )
        return {**base, "dsa_topk_ids": [out["dsa_topk_ids"] for out in attn_outputs_list]}


def test_moe_decoder_layer_releases_unused_attn_outputs_unless_subclass_overrides_output() -> None:
    seq_ctx = SequenceContext.from_input_ids((torch.zeros(1, 6, dtype=torch.long),), device="cpu")
    x = torch.randn(1, 6, 8)

    base_layer = _AttnLivenessLayer()
    base_out = base_layer._forward(hidden_states=x, seq_ctx=seq_ctx, position_embeddings=(None, None))
    assert base_out["hidden_states"].shape == x.shape
    assert base_layer.alive_at_dispatch_preprocess == [False]
    assert base_layer.alive_at_dispatch == [False]

    base_mb_layer = _AttnLivenessLayer()
    base_mb_out = base_mb_layer._micro_batch_forward(
        hidden_states_list=[x, x],
        seq_ctx_list=[seq_ctx, seq_ctx],
        position_embeddings_list=[(None, None), (None, None)],
    )
    assert len(base_mb_out["hidden_states"]) == 2
    assert base_mb_layer.alive_at_dispatch == [False, False]

    sub_layer = _CustomOutputAttnLayer()
    sub_out = sub_layer._forward(hidden_states=x, seq_ctx=seq_ctx, position_embeddings=(None, None))
    assert sub_layer.alive_at_dispatch == [True]
    torch.testing.assert_close(sub_out["dsa_topk_ids"], torch.arange(6, dtype=torch.int32))  # type: ignore[typeddict-item]

    sub_mb_layer = _CustomOutputAttnLayer()
    sub_mb_out = sub_mb_layer._micro_batch_forward(
        hidden_states_list=[x, x],
        seq_ctx_list=[seq_ctx, seq_ctx],
        position_embeddings_list=[(None, None), (None, None)],
    )
    assert sub_mb_layer.alive_at_dispatch == [True, True]
    assert len(sub_mb_out["dsa_topk_ids"]) == 2  # type: ignore[typeddict-item]
