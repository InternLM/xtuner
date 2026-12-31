# Copyright (c) OpenMMLab. All rights reserved.
"""Loss configuration, context, L1 probability-distance kernel and logits
projection for DeepSeek-V4.1 DSpark."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, NamedTuple, Sequence, cast

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.nn.functional import all_reduce as autograd_all_reduce
from torch.utils.checkpoint import checkpoint

from xtuner.v1.data_proto import ModalityId, SequenceContext
from xtuner.v1.data_proto.messages.deepseek_v41_chat import V41ImageMarkersExtra
from xtuner.v1.loss.base_loss_ctx import BaseLossConfig, BaseLossContext, BaseLossKwargs
from xtuner.v1.ops.base import use_hf_oracle
from xtuner.v1.utils import get_device

from .dspark_schedule import (
    build_eval_mask,
    derive_packing_and_loss_mask,
    prepare_dspark_targets,
    sample_anchor_positions,
)


if TYPE_CHECKING:
    from .dspark import DeepseekV41MTPConfig


DEVICE = get_device()


@dataclass
class DeepseekV41DSparkForwardOutput:
    """Aligned DSpark forward tensors consumed by
    :func:`compute_dspark_loss_terms`."""

    draft_logits: torch.Tensor  # [batch, num_anchors, block_size, vocab_size]
    target_ids: torch.Tensor  # [batch, num_anchors, block_size]
    eval_mask: torch.Tensor  # [batch, num_anchors, block_size]
    block_keep_mask: torch.Tensor  # [batch, num_anchors]
    confidence_pred: torch.Tensor | None = None  # [batch, num_anchors, block_size]
    aligned_target_logits: torch.Tensor | None = None  # [batch, num_anchors, block_size, vocab_size]


class DeepseekV41DSparkHeadInputs(NamedTuple):
    """Tensors passed into ``self.lm_head(inputs, dspark_loss_ctx)``."""

    normalized_hidden_states: torch.Tensor  # [batch, num_anchors, block_size, hidden_size]
    transition_logits: torch.Tensor  # [batch, num_anchors, block_size, vocab_size]
    confidence_pred: torch.Tensor | None  # [batch, num_anchors, block_size]
    aligned_target_hidden_states: torch.Tensor | None  # [batch, num_anchors, block_size, hidden_size]


def project_dspark_stage_logits(
    normalized_hidden_states: torch.Tensor,
    transition_logits: torch.Tensor,
    head_weight: torch.Tensor,
    *,
    detach_head: bool,
    aligned_target_hidden_states: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Project final DSpark draft states and optional aligned target states
    into FP32 vocab logits."""
    draft_head_weight = head_weight.detach() if detach_head else head_weight
    with torch.autocast(device_type=normalized_hidden_states.device.type, enabled=False):
        base_logits = F.linear(normalized_hidden_states.float(), draft_head_weight.float())
        draft_logits = base_logits + transition_logits.float()
        aligned_target_logits: torch.Tensor | None = None
        if aligned_target_hidden_states is not None:
            with torch.no_grad():
                aligned_target_logits = F.linear(
                    aligned_target_hidden_states.detach().float(),
                    head_weight.detach().float(),
                )
    return draft_logits, aligned_target_logits


def _build_loss_weight_mask(
    *,
    eval_mask: torch.Tensor,
    block_size: int,
    device: torch.device,
    loss_decay_gamma: float | None,
) -> torch.Tensor:
    loss_weight_mask = eval_mask.to(device=device, dtype=torch.float32)
    if loss_decay_gamma is not None and loss_decay_gamma > 0:
        positions = torch.arange(block_size, device=device, dtype=torch.float32).view(1, 1, -1)
        loss_weight_mask = loss_weight_mask * torch.exp(-positions / float(loss_decay_gamma))
    return loss_weight_mask


def _l1_probability_distance_chunk(draft_logits: torch.Tensor, target_logits: torch.Tensor) -> torch.Tensor:
    draft_probs = torch.softmax(draft_logits.float(), dim=-1)
    target_probs = torch.softmax(target_logits.float(), dim=-1)
    return (draft_probs - target_probs).abs().sum(dim=-1)


def compute_l1_dist_per_token(
    *,
    draft_logits: torch.Tensor,
    aligned_target_logits: torch.Tensor,
    chunk_size: int = 128,
) -> torch.Tensor:
    """Compute exact FP32 probability L1 distances in chunks without full-vocab
    temporaries."""
    output_shape = draft_logits.shape[:-1]
    vocab_size = draft_logits.shape[-1]
    flat_draft = draft_logits.reshape(-1, vocab_size)
    flat_target = aligned_target_logits.reshape(-1, vocab_size)
    distances = []
    for start in range(0, flat_draft.shape[0], chunk_size):
        draft_chunk = flat_draft[start : start + chunk_size]
        target_chunk = flat_target[start : start + chunk_size]
        if torch.is_grad_enabled() and draft_chunk.requires_grad:
            distance = checkpoint(
                _l1_probability_distance_chunk,
                draft_chunk,
                target_chunk,
                use_reentrant=False,
                preserve_rng_state=False,
            )
        else:
            distance = _l1_probability_distance_chunk(draft_chunk, target_chunk)
        distances.append(distance)
    return torch.cat(distances, dim=0).reshape(output_shape)


def compute_dspark_loss_terms(
    *,
    outputs: DeepseekV41DSparkForwardOutput,
    loss_weight_mask: torch.Tensor,
    ce_loss_alpha: float,
    l1_loss_alpha: float,
    confidence_head_alpha: float,
    global_denominator: torch.Tensor | None = None,
    probability_chunk_tokens: int = 128,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Compute local DSpark loss numerators, normalized scalar loss, and
    acceptance diagnostics."""
    draft_logits = outputs.draft_logits
    target_ids = outputs.target_ids
    eval_mask = outputs.eval_mask
    vocab_size = draft_logits.shape[-1]

    flat_logits = draft_logits.reshape(-1, vocab_size)
    flat_targets = target_ids.reshape(-1)
    flat_weights = loss_weight_mask.reshape(-1)
    ce_per_token = F.cross_entropy(flat_logits.float(), flat_targets, reduction="none")
    ce_loss_num = (ce_per_token * flat_weights).sum()
    local_den = flat_weights.sum()

    aligned_target_logits = outputs.aligned_target_logits
    if aligned_target_logits is not None:
        aligned_target_logits = aligned_target_logits.detach()
    has_confidence = outputs.confidence_pred is not None
    if (l1_loss_alpha > 0 or has_confidence) and aligned_target_logits is None:
        raise ValueError("aligned_target_logits is required when l1_loss_alpha > 0 or confidence_pred is enabled")

    l1_dist_per_token: torch.Tensor | None = None
    if aligned_target_logits is not None and (l1_loss_alpha > 0 or has_confidence):
        l1_dist_per_token = compute_l1_dist_per_token(
            draft_logits=draft_logits,
            aligned_target_logits=aligned_target_logits,
            chunk_size=probability_chunk_tokens,
        )
    accept_rate_3d = (1.0 - 0.5 * l1_dist_per_token).clamp(0.0, 1.0) if l1_dist_per_token is not None else None

    zero = ce_loss_num.new_zeros(())
    l1_loss_num = (
        (l1_dist_per_token * loss_weight_mask).sum() if (l1_loss_alpha > 0 and l1_dist_per_token is not None) else zero
    )
    confidence_loss_num = zero
    if has_confidence and outputs.confidence_pred is not None:
        assert accept_rate_3d is not None
        confidence_errors = F.binary_cross_entropy_with_logits(
            outputs.confidence_pred.float(), accept_rate_3d.detach(), reduction="none"
        )
        confidence_loss_num = (confidence_errors * loss_weight_mask).sum()

    def _combine(den_val: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        ce = ce_loss_num / (den_val + 1e-6)
        l1 = l1_loss_num / (den_val + 1e-6) if l1_loss_alpha > 0 else zero
        conf = confidence_loss_num / (den_val + 1e-6) if has_confidence else zero
        total = float(ce_loss_alpha) * ce + float(l1_loss_alpha) * l1 + float(confidence_head_alpha) * conf
        return total, ce, l1, conf

    combined, _, _, _ = _combine(global_denominator if global_denominator is not None else local_den)

    with torch.no_grad():
        local_total, local_ce, local_l1, local_conf = _combine(local_den.detach())
        eval_float = eval_mask.to(torch.float32)
        if accept_rate_3d is not None:
            valid_accept = accept_rate_3d.detach() * eval_float
            valid_blocks = (outputs.block_keep_mask & eval_mask.any(dim=-1)).to(torch.float32)
            tau_per_block = valid_accept.cumprod(dim=-1).sum(dim=-1) + 1.0
            tau = (tau_per_block * valid_blocks).sum() / valid_blocks.sum().clamp_min(1.0)
            accept_rate = valid_accept.sum() / eval_float.sum().clamp_min(1.0)
        else:
            tau = zero.detach()
            accept_rate = zero.detach()
        diagnostics: dict[str, torch.Tensor] = {
            "dspark_local_loss": local_total,
            "dspark_ce_loss": local_ce,
            "dspark_l1_loss": local_l1,
            "dspark_confidence_loss": local_conf,
            "dspark_accept_rate": accept_rate,
            "dspark_tau": tau,
        }
    return combined, diagnostics


class DeepseekV41DSparkLossKwargs(BaseLossKwargs):
    """Prepared per-microbatch anchor & supervision tensors on the full unsplit
    sequence."""

    input_ids: torch.Tensor
    position_ids: torch.Tensor
    doc_ids: torch.Tensor
    anchor_positions: torch.Tensor
    block_keep_mask: torch.Tensor
    target_ids: torch.Tensor
    safe_label_indices: torch.Tensor
    previous_token_ids: torch.Tensor
    eval_mask: torch.Tensor
    loss_weight_mask: torch.Tensor
    global_denominator: torch.Tensor | None = None
    sp_mesh: DeviceMesh | None = None

    def to(self, device: torch.device | str) -> DeepseekV41DSparkLossKwargs:
        for field_name in type(self).model_fields:
            value = getattr(self, field_name)
            if isinstance(value, torch.Tensor):
                setattr(self, field_name, value.to(device))
        return self


class DeepseekV41DSparkLossConfig(BaseLossConfig):
    """Loss configuration building :class:`DeepseekV41DSparkLossContext` from
    unsplit microbatches.

    With ``XTUNER_HF_IMPL=true`` (``use_hf_oracle()``), normalize each microbatch separately
    and then weight it by its share of the step, as in a single-process replay.
    """

    dspark: DeepseekV41MTPConfig

    @property
    def loss_ctx_cls(self) -> type[DeepseekV41DSparkLossContext]:
        return DeepseekV41DSparkLossContext

    @property
    def _loss_kwargs_cls(self) -> type[DeepseekV41DSparkLossKwargs]:
        return DeepseekV41DSparkLossKwargs

    def build(
        self,
        data: dict,
        sp_mesh: DeviceMesh | None = None,
        device: str | torch.device | None = None,
        *,
        like: SequenceContext | None = None,
    ) -> DeepseekV41DSparkLossContext | None:
        if "shifted_labels" not in data:
            return None
        sp_mesh, device = self._resolve_build_target(sp_mesh, device, like, DEVICE)
        seq_ctx: SequenceContext | None = data.get("seq_ctx") or like
        if seq_ctx is None or seq_ctx.input_ids is None:
            return None
        shifted_labels: torch.Tensor = data["shifted_labels"]
        input_ids, token_loss_mask, position_ids, doc_remaining, doc_ids = derive_packing_and_loss_mask(
            seq_ctx, shifted_labels, ignore_idx=self.ignore_idx, loss_mask=data.get("loss_mask")
        )
        _, seq_len = input_ids.shape
        dspark = self.dspark

        # A draft predicts text. Image patches and their delimiters are context even if
        # the caller supplies dense labels or an explicit loss mask. 缺少 mm_token_type_ids 时无法
        # 排除图像 span，带图行或带非 TEXT 图像标记的行必须 fail fast，不能静默把图像 token 采成草稿锚点。
        text_positions = None
        if seq_ctx.mm_token_type_ids is not None:
            text_positions = seq_ctx.mm_token_type_ids.to(input_ids.device) == ModalityId.TEXT
            if text_positions.shape != input_ids.shape:
                raise ValueError("DSpark needs one mm_token_type_ids entry per input token")
        else:
            markers_extra = seq_ctx.get_extra("v41_image_markers", V41ImageMarkersExtra)
            has_image_markers = markers_extra is not None and markers_extra.has_non_text
            if seq_ctx.pixel_values is not None or seq_ctx.image_grid_thw is not None or has_image_markers:
                raise ValueError("DSpark needs mm_token_type_ids on an image-carrying row to exclude image tokens")
        # Padding 的 mm_token_type_ids 也是 TEXT，须按 doc_ids 剔除尾部 padding，保证显式 anchor/loss_mask 同样不越界。
        if seq_ctx.num_padding:
            real = doc_ids >= 0
            text_positions = real if text_positions is None else text_positions & real
        if text_positions is not None:
            token_loss_mask = token_loss_mask.masked_fill(~text_positions, 0.0)

        if "anchor_positions" in data:
            anchor_positions = data["anchor_positions"].to(device=input_ids.device, dtype=torch.long)
            block_keep_mask = data.get("block_keep_mask")
            if block_keep_mask is None:
                block_keep_mask = torch.ones_like(anchor_positions, dtype=torch.bool)
            else:
                block_keep_mask = block_keep_mask.to(device=input_ids.device, dtype=torch.bool)
            if text_positions is not None:
                block_keep_mask = block_keep_mask & text_positions.gather(1, anchor_positions)
        else:
            anchor_positions, block_keep_mask = sample_anchor_positions(
                seq_len=seq_len,
                loss_mask=token_loss_mask,
                num_anchors=dspark.num_anchors,
                tokens_per_anchor=dspark.tokens_per_anchor,
                prioritize_spans=dspark.prioritize_spans,
                device=input_ids.device,
                doc_remaining=doc_remaining,
                generator=dspark.anchor_generator(input_ids.device, data.get("global_row_index")),
            )
            if sp_mesh is not None and sp_mesh.size() > 1 and dist.is_initialized():
                sp_group = sp_mesh.get_group()
                sp_leader = dist.get_process_group_ranks(sp_group)[0]
                sync_anchors, sync_keep = anchor_positions.to(device), block_keep_mask.to(device)
                dist.broadcast(sync_anchors, src=sp_leader, group=sp_group)
                dist.broadcast(sync_keep, src=sp_leader, group=sp_group)
                anchor_positions, block_keep_mask = sync_anchors.to(input_ids.device), sync_keep.to(input_ids.device)

        block_size = dspark.block_size
        label_indices, safe_label_indices, target_ids, previous_token_ids = prepare_dspark_targets(
            input_ids, anchor_positions, block_keep_mask, block_size=block_size
        )
        eval_mask = build_eval_mask(
            seq_len=seq_len,
            loss_mask=token_loss_mask,
            label_indices=label_indices,
            safe_label_indices=safe_label_indices,
            block_keep_mask=block_keep_mask,
            doc_remaining=doc_remaining,
            anchor_positions=anchor_positions,
        )
        loss_weight_mask = _build_loss_weight_mask(
            eval_mask=eval_mask,
            block_size=block_size,
            device=input_ids.device,
            loss_decay_gamma=dspark.loss_decay_gamma,
        )
        kwargs = DeepseekV41DSparkLossKwargs(
            input_ids=input_ids,
            position_ids=position_ids,
            doc_ids=doc_ids,
            anchor_positions=anchor_positions,
            block_keep_mask=block_keep_mask,
            target_ids=target_ids,
            safe_label_indices=safe_label_indices,
            previous_token_ids=previous_token_ids,
            eval_mask=eval_mask,
            loss_weight_mask=loss_weight_mask,
            sp_mesh=sp_mesh,
        ).to(device)
        return DeepseekV41DSparkLossContext(self, kwargs)


class DeepseekV41DSparkLossContext(BaseLossContext):
    """Loss context consumed via ``self.lm_head(dspark_head_inputs,
    dspark_loss_ctx)``."""

    loss_cfg: DeepseekV41DSparkLossConfig
    loss_kwargs: DeepseekV41DSparkLossKwargs

    @staticmethod
    def build_batches(  # type: ignore[override]
        loss_ctx_list: list[DeepseekV41DSparkLossContext],
        cu_seq_lens_list: Sequence[torch.IntTensor] | None = None,
        sp_mesh: DeviceMesh | None = None,
    ) -> list[DeepseekV41DSparkLossContext]:
        """Calibrate global token denominator across all microbatches of one
        step and all ranks."""
        del cu_seq_lens_list, sp_mesh
        assert len(loss_ctx_list) > 0, "loss_ctx_list cannot be empty"
        rank_den = sum(ctx.loss_kwargs.loss_weight_mask.sum() for ctx in loss_ctx_list)
        global_den = cast(torch.Tensor, rank_den).detach().clone()
        if dist.is_initialized():
            dist.all_reduce(global_den, op=dist.ReduceOp.SUM)
        for ctx in loss_ctx_list:
            ctx._batch_size = len(loss_ctx_list)
            ctx.loss_kwargs.global_denominator = global_den
        return loss_ctx_list

    def forward(  # type: ignore[override]
        self,
        head_inputs: DeepseekV41DSparkHeadInputs,
        head_weight: torch.Tensor,
        head_bias: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, tuple[None, dict[str, Any]]]:
        if head_bias is not None:
            raise NotImplementedError("DeepSeek-V4.1 DSpark loss does not support head_bias")
        dspark = self.loss_cfg.dspark
        kwargs = self.loss_kwargs
        draft_logits, aligned_target_logits = project_dspark_stage_logits(
            head_inputs.normalized_hidden_states,
            head_inputs.transition_logits,
            head_weight,
            detach_head=dspark.detach_embed_and_head,
            aligned_target_hidden_states=head_inputs.aligned_target_hidden_states,
        )
        forward_outputs = DeepseekV41DSparkForwardOutput(
            draft_logits=draft_logits,
            target_ids=kwargs.target_ids,
            eval_mask=kwargs.eval_mask,
            block_keep_mask=kwargs.block_keep_mask,
            confidence_pred=head_inputs.confidence_pred,
            aligned_target_logits=aligned_target_logits,
        )
        global_den = kwargs.global_denominator
        if global_den is None:
            global_den = kwargs.loss_weight_mask.sum().detach().clone()
            if dist.is_initialized():
                dist.all_reduce(global_den, op=dist.ReduceOp.SUM)

        oracle = use_hf_oracle()
        loss, diagnostics = compute_dspark_loss_terms(
            outputs=forward_outputs,
            loss_weight_mask=kwargs.loss_weight_mask,
            ce_loss_alpha=dspark.ce_loss_alpha,
            l1_loss_alpha=dspark.l1_loss_alpha,
            confidence_head_alpha=dspark.confidence_head_alpha,
            global_denominator=None if oracle else global_den,
            probability_chunk_tokens=dspark.probability_chunk_tokens,
        )
        if oracle:
            # 单进程回放先算行均值，再将有效位置占比从双精度舍入一次。全局分母包含 SP 副本。
            copies = kwargs.sp_mesh.size() if kwargs.sp_mesh is not None else 1
            local_den = kwargs.loss_weight_mask.sum().detach()
            fraction = (local_den.double() + 1e-6) / (global_den.double() + copies * 1e-6)
            loss = loss * fraction.to(loss.dtype)
        if dist.is_initialized():
            loss = autograd_all_reduce(loss, op=dist.ReduceOp.SUM, group=dist.group.WORLD)
        return loss, (None, diagnostics)


__all__ = [
    "DEVICE",
    "DeepseekV41DSparkForwardOutput",
    "DeepseekV41DSparkHeadInputs",
    "project_dspark_stage_logits",
    "compute_l1_dist_per_token",
    "compute_dspark_loss_terms",
    "DeepseekV41DSparkLossKwargs",
    "DeepseekV41DSparkLossConfig",
    "DeepseekV41DSparkLossContext",
]
