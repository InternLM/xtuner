# Copyright (c) OpenMMLab. All rights reserved.
"""Native DeepSeek-V4.1-Flash DSpark parallel draft module (``mtp.0`` ..
``mtp.2``).

The released checkpoint stores a three-stage parallel five-token drafter under ``mtp.0`` through
``mtp.2``. Unlike the sequential autoregressive MTP block used by earlier DeepSeek models, DSpark
projects multi-layer target features once in ``mtp.0`` (``main_proj`` + ``main_norm``), attends
parallel ``[anchor, noise, ...]`` draft blocks over a document-local SWA-128 target context window
and each block's own parallel draft slots, routes tokens through a 128-expert top-3 MoE with
single-pass 4-stream mHC, and emits final normalized states, rank-factorized first-order Markov
transition logits, and FP32 conditional acceptance confidence logits in ``mtp.2``.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any, Literal, Mapping, NamedTuple, Sequence, cast

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from pydantic import BaseModel, ConfigDict, Field
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.nn.functional import all_reduce as autograd_all_reduce
from torch.utils.checkpoint import checkpoint
from typing_extensions import Self

from xtuner.v1.data_proto import ModalityId, SequenceContext
from xtuner.v1.data_proto.messages.deepseek_v41_chat import TEXT, V41ImageMarkersExtra
from xtuner.v1.loss.base_loss_ctx import BaseLossConfig, BaseLossContext, BaseLossKwargs
from xtuner.v1.model_core.backbone import DTensorEmbedding
from xtuner.v1.model_hf import CheckpointIO
from xtuner.v1.module.residual import hc_collapse
from xtuner.v1.module_core.decoder_layer.contract import PositionEmbeddings
from xtuner.v1.module_core.decoder_layer.draft_head import DraftHead, DraftHeadOutput
from xtuner.v1.module_core.linear import build_linear
from xtuner.v1.module_core.rms_norm import RMSNorm
from xtuner.v1.ops_core.base import OpBackendConfig, use_hf_oracle
from xtuner.v1.utils import IGNORE_INDEX, get_device
from xtuner.v1.utils.dtensor import materialize_full
from xtuner.v1.utils.init_weight import init_params
from xtuner.v1.utils.log_info import ModelForwardExtraLogInfo
from xtuner.v1.utils.router_offload import async_offload_to_cpu

from .csa2.attention import CSA2Attention
from .csa2.config import CSA2Config
from .csa2.rope import apply_tail_rope, rope_angles
from .decoder_layer import DeepseekV41DecoderLayer, build_v41_layer_components
from .ops import quantize_cache


DEVICE = get_device()


class DeepseekV41MTPConfig(BaseModel):
    """Configuration of the DeepSeek-V4.1-Flash native DSpark drafter
    (``mtp.*``).

    Defaults match the released ``DeepSeek-V4.1-Flash`` checkpoint ``text_config``.
    """

    model_config = ConfigDict(extra="forbid", validate_assignment=True)

    num_layers: int = Field(default=3, gt=0)
    block_size: int = Field(default=5, gt=0)
    noise_token_id: int = Field(default=128799, ge=0)
    target_layer_ids: list[int] = Field(default_factory=lambda: [37, 38, 39])
    markov_rank: int = Field(default=256, gt=0)
    n_routed_experts: int = Field(default=128, gt=0)
    num_experts_per_tok: int = Field(default=3, gt=0)
    num_anchors: int = Field(default=16, gt=0)
    tokens_per_anchor: int | None = Field(default=None, gt=0)
    prioritize_spans: bool = False
    attn_backend: Literal["sdpa", "eager"] = "sdpa"
    enable_confidence_head: bool = True
    confidence_head_stop_gradient: bool = False
    detach_target_features: bool = True
    detach_embed_and_head: bool = True
    frozen: bool = False
    loss_scaling_factor: float = Field(default=1.0, ge=0.0)
    ce_loss_alpha: float = Field(default=1.0, ge=0.0)
    l1_loss_alpha: float = Field(default=1.0, ge=0.0)
    confidence_head_alpha: float = Field(default=1.0, ge=0.0)
    loss_decay_gamma: float | None = None
    probability_chunk_tokens: int = Field(default=128, gt=0)
    anchor_seed: int | None = None
    anchor_mode: Literal["fixed", "dynamic"] = "fixed"

    def anchor_generator(self, device: torch.device, global_row_index: int | None) -> torch.Generator | None:
        """Recreate the random stream for a packed training row."""
        seed = self.anchor_seed
        if self.anchor_mode == "dynamic":
            if seed is None or global_row_index is None or global_row_index < 0:
                raise ValueError("Dynamic DSpark sampling requires anchor_seed and a non-negative global_row_index")
            seed = (seed + global_row_index) % (1 << 64)
        # 保留未指定种子时使用 PyTorch 全局随机流的行为。
        return None if seed is None else torch.Generator(device=device).manual_seed(seed)

    def validate_for_backbone(
        self,
        *,
        num_hidden_layers: int,
        compress_ratios: Sequence[int],
        kv_source_layer_ids: Sequence[int],
        index_source_layer_ids: Sequence[int],
        ep_size: int,
        vocab_size: int,
    ) -> None:
        """Validate draft schedule, target capture layers, and expert
        parallelism."""
        validate_dspark_target_layer_ids(self.target_layer_ids, num_hidden_layers)
        if self.noise_token_id >= vocab_size:
            raise ValueError(f"dspark.noise_token_id ({self.noise_token_id}) must be < vocab_size ({vocab_size})")
        if self.num_experts_per_tok > self.n_routed_experts:
            raise ValueError(
                f"dspark.num_experts_per_tok ({self.num_experts_per_tok}) cannot exceed "
                f"dspark.n_routed_experts ({self.n_routed_experts})"
            )
        if self.n_routed_experts % ep_size != 0:
            raise ValueError(
                f"dspark.n_routed_experts ({self.n_routed_experts}) must be divisible by ep_size ({ep_size})"
            )
        required_schedule = num_hidden_layers + self.num_layers
        if len(compress_ratios) < required_schedule:
            raise ValueError(
                f"DeepSeek-V4.1 DSpark requires compress_ratios for {required_schedule} "
                f"backbone and draft layers, got {len(compress_ratios)}"
            )
        draft_ratios = compress_ratios[num_hidden_layers:required_schedule]
        if any(ratio != 0 for ratio in draft_ratios):
            raise ValueError(f"DeepSeek-V4.1 DSpark layers must have compress_ratio=0, got {list(draft_ratios)}")
        draft_indices = set(range(num_hidden_layers, required_schedule))
        if draft_indices.intersection(kv_source_layer_ids) or draft_indices.intersection(index_source_layer_ids):
            raise ValueError("DeepSeek-V4.1 DSpark layers must be SWA-only without KV compressor or sparse indexer")

    @classmethod
    def from_hf(
        cls,
        hf_path: str | Path | Mapping[str, Any],
        *,
        source_dir: Path | None = None,
        **overrides: Any,
    ) -> Self:
        """Read DSpark fields from a released DeepSeek-V4.1 ``config.json``."""
        raw, _ = CheckpointIO.load_raw_hf_config_with_dir(hf_path)
        if raw.get("model_type") != "deepseek_v41":
            raise ValueError(f"Not a DeepSeek-V4.1 checkpoint: model_type={raw.get('model_type')!r}")
        text = raw.get("text_config", raw)
        num_layers = int(text.get("num_nextn_predict_layers", 0))
        if num_layers <= 0 and "num_layers" not in overrides:
            raise ValueError("Checkpoint config.json has num_nextn_predict_layers <= 0")
        fields: dict[str, Any] = {
            "num_layers": num_layers if num_layers > 0 else 3,
            "block_size": int(text.get("dspark_block_size", 5)),
            "noise_token_id": int(text.get("dspark_noise_token_id", 128799)),
            "target_layer_ids": list(text.get("dspark_target_layer_ids", [37, 38, 39])),
            "markov_rank": int(text.get("dspark_markov_rank", 256)),
            "n_routed_experts": int(text.get("dspark_n_routed_experts", 128)),
            "num_experts_per_tok": int(text.get("dspark_num_experts_per_tok", 3)),
        }
        fields.update(overrides)
        return cls(**fields)


DeepseekV41DSparkConfig = DeepseekV41MTPConfig


@dataclass
class DeepseekV41DSparkForwardOutput:
    """Aligned DSpark forward tensors consumed by
    :func:`compute_dspark_loss`."""

    draft_logits: torch.Tensor  # [batch, num_anchors, block_size, vocab_size]
    target_ids: torch.Tensor  # [batch, num_anchors, block_size]
    eval_mask: torch.Tensor  # [batch, num_anchors, block_size]
    block_keep_mask: torch.Tensor  # [batch, num_anchors]
    confidence_pred: torch.Tensor | None = None  # [batch, num_anchors, block_size]
    aligned_target_logits: torch.Tensor | None = None  # [batch, num_anchors, block_size, vocab_size]


@dataclass(frozen=True)
class DeepseekV41DSparkBackboneOutput:
    """Outputs of the 3-stage DSpark backbone before projecting ``lm_head``."""

    normalized_hidden_states: torch.Tensor
    transition_logits: torch.Tensor | None = None
    confidence_pred: torch.Tensor | None = None
    router_logits: dict[str, torch.Tensor] | None = None
    router_weights: dict[str, torch.Tensor] | None = None


class DeepseekV41MTPStageOutput(NamedTuple):
    """Per-stage state kept PyTree-compatible across FSDP2 & activation
    checkpointing."""

    streams: torch.Tensor
    pre_mix: torch.Tensor
    target_hidden_states: torch.Tensor
    normalized_hidden_states: torch.Tensor | None = None
    transition_logits: torch.Tensor | None = None
    confidence_pred: torch.Tensor | None = None
    router_logits: torch.Tensor | None = None
    router_weights: torch.Tensor | None = None


class _DSparkStageResidual(NamedTuple):
    """Opaque residual payload carried from ``_pre_moe_forward`` to
    ``_post_moe_forward``."""

    streams: torch.Tensor
    post: torch.Tensor
    comb: torch.Tensor


def validate_dspark_target_layer_ids(layer_ids: Sequence[int], num_target_layers: int) -> list[int]:
    """Validate strictly increasing target capture layer IDs in ``{-1} U [0, num_target_layers - 1]``."""
    resolved = [int(layer_id) for layer_id in layer_ids]
    if not resolved:
        raise ValueError("dspark.target_layer_ids must not be empty")
    end = int(num_target_layers) - 1
    previous: int | None = None
    for layer_id in resolved:
        if not (layer_id == -1 or 0 <= layer_id <= end):
            raise ValueError(
                f"dspark target_layer_id {layer_id} is out of range {{-1}} U [0, {end}] "
                f"for num_hidden_layers={num_target_layers}"
            )
        if previous is not None and layer_id <= previous:
            raise ValueError(f"dspark.target_layer_ids must be strictly increasing, got {resolved}")
        previous = layer_id
    return resolved


def context_doc_ids(seq_lens: torch.Tensor, seq_len: int, device: torch.device) -> torch.Tensor:
    """Per-token document ID ``[batch, seq_len]`` from packed ``seq_lens``
    ``[batch, max_docs]``."""
    boundaries = seq_lens.to(device=device, dtype=torch.long).cumsum(dim=1)
    positions = torch.arange(seq_len, device=device, dtype=torch.long)
    return (boundaries.unsqueeze(1) <= positions.view(1, -1, 1)).sum(dim=2)


def create_position_ids(
    anchor_positions: torch.Tensor,
    block_size: int,
    context_position_ids: torch.Tensor | None = None,
) -> torch.Tensor:
    """Draft query RoPE positions ``[batch, num_anchors * block_size]``."""
    bsz, num_blocks = anchor_positions.shape
    device = anchor_positions.device
    offsets = torch.arange(block_size, device=device, dtype=torch.long).view(1, 1, -1)
    if context_position_ids is None:
        base = anchor_positions.to(torch.long).unsqueeze(-1)
    else:
        base = torch.gather(context_position_ids.to(torch.long), 1, anchor_positions).unsqueeze(-1)
    return (base + offsets).view(bsz, num_blocks * block_size)


def build_dspark_position_ids(
    anchor_positions: torch.Tensor,
    context_sequence: int,
    block_size: int,
    context_position_ids: torch.Tensor | None = None,
) -> torch.Tensor:
    """Concatenated ``[context, draft]`` position IDs ``[batch,
    context_sequence + num_anchors * block_size]``."""
    if anchor_positions.ndim != 2:
        raise ValueError("DSpark anchor_positions must have shape [batch, num_anchors]")
    if context_position_ids is None:
        context = torch.arange(context_sequence, device=anchor_positions.device, dtype=torch.long).view(1, -1)
        context = context.expand(anchor_positions.shape[0], -1)
    else:
        context = context_position_ids.to(device=anchor_positions.device, dtype=torch.long)
    draft = create_position_ids(anchor_positions, block_size, context_position_ids)
    return torch.cat((context, draft), dim=1)


def build_dspark_attention_mask(
    anchor_positions: torch.Tensor,
    block_keep_mask: torch.Tensor,
    *,
    context_sequence: int,
    block_size: int,
    sliding_window: int,
    dtype: torch.dtype,
    context_doc_ids_tensor: torch.Tensor | None = None,
) -> torch.Tensor:
    """Build the SWA-128 multi-anchor additive attention mask.

    Every draft slot sees the target window ``[anchor - sliding_window, anchor)`` inside its
    anchor's packed document plus all ``block_size`` parallel draft slots of its own block.
    Dummy padding blocks keep their own in-block keys visible so no attention row is all ``-inf``.
    """
    if anchor_positions.ndim != 2 or block_keep_mask.shape != anchor_positions.shape:
        raise ValueError("DSpark anchors and block_keep_mask must have matching [batch, num_anchors] shapes")
    batch, num_anchors = anchor_positions.shape
    draft_sequence = num_anchors * block_size
    kv_sequence = context_sequence + draft_sequence
    device = anchor_positions.device

    query_index = torch.arange(draft_sequence, device=device).view(1, 1, -1, 1)
    key_index = torch.arange(kv_sequence, device=device).view(1, 1, 1, -1)
    query_block = query_index // block_size
    anchor = anchor_positions.view(batch, 1, num_anchors, 1).repeat_interleave(block_size, dim=2)
    is_context = key_index < context_sequence
    context_visible = is_context & (key_index < anchor) & (key_index >= anchor - sliding_window)
    if context_doc_ids_tensor is not None:
        anchor_doc = torch.gather(context_doc_ids_tensor, 1, anchor_positions)
        anchor_doc = anchor_doc.view(batch, 1, num_anchors, 1).repeat_interleave(block_size, dim=2)
        key_doc = F.pad(context_doc_ids_tensor, (0, draft_sequence), value=-1).view(batch, 1, 1, kv_sequence)
        context_visible = context_visible & (key_doc == anchor_doc)

    is_draft = key_index >= context_sequence
    key_block = (key_index - context_sequence) // block_size
    own_block_visible = is_draft & (query_block == key_block)
    keep = block_keep_mask.view(batch, 1, num_anchors, 1).repeat_interleave(block_size, dim=2)
    visible = (context_visible & keep) | own_block_visible
    return torch.where(
        visible,
        torch.tensor(0.0, device=device, dtype=dtype),
        torch.tensor(float("-inf"), device=device, dtype=dtype),
    )


def create_noise_ids(
    input_ids: torch.Tensor,
    anchor_positions: torch.Tensor,
    block_keep_mask: torch.Tensor,
    *,
    mask_token_id: int,
    block_size: int,
) -> torch.Tensor:
    """Create ``[batch, num_anchors * block_size]`` draft input token IDs
    ``[anchor, noise, ...]``."""
    bsz = input_ids.shape[0]
    num_blocks = anchor_positions.shape[1]
    device = input_ids.device
    noise_ids = torch.full(
        (bsz, num_blocks * block_size),
        mask_token_id,
        dtype=torch.long,
        device=device,
    )
    block_starts = (torch.arange(num_blocks, device=device) * block_size).unsqueeze(0).expand(bsz, -1)
    anchor_tokens = torch.gather(input_ids.to(torch.long), 1, anchor_positions)
    flat_batch_idx = torch.arange(bsz, device=device).unsqueeze(1).expand(bsz, num_blocks)
    noise_ids[flat_batch_idx, block_starts] = torch.where(
        block_keep_mask,
        anchor_tokens,
        torch.tensor(mask_token_id, dtype=torch.long, device=device),
    )
    return noise_ids


def create_noise_embed(
    embed_tokens: nn.Module,
    input_ids: torch.Tensor,
    anchor_positions: torch.Tensor,
    block_keep_mask: torch.Tensor,
    *,
    mask_token_id: int,
    block_size: int,
    detach_embed: bool = False,
) -> torch.Tensor:
    """Embed the parallel ``[anchor, noise, ...]`` blocks using
    ``embed_tokens``."""
    noise_ids = create_noise_ids(
        input_ids,
        anchor_positions,
        block_keep_mask,
        mask_token_id=mask_token_id,
        block_size=block_size,
    )
    embedded = embed_tokens(noise_ids)
    return embedded.detach() if detach_embed else embedded


class _GatherSPSequence(torch.autograd.Function):
    """Gather ``[batch, local_seq, ...]`` along ``dim=1`` across ``sp_mesh``
    and slice ``:total_length``."""

    @staticmethod
    def forward(  # type: ignore[override]
        ctx,
        tensor: torch.Tensor,
        sp_group: dist.ProcessGroup,
        sp_size: int,
        total_length: int,
    ) -> torch.Tensor:
        ctx.sp_group = sp_group
        ctx.sp_size = sp_size
        ctx.local_length = tensor.shape[1]
        contiguous = tensor.contiguous()
        shards = [torch.empty_like(contiguous) for _ in range(sp_size)]
        dist.all_gather(shards, contiguous, group=sp_group)
        gathered = torch.cat(shards, dim=1)
        return gathered[:, :total_length]

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> tuple[torch.Tensor, None, None, None]:  # type: ignore[override]
        padded_length = ctx.sp_size * ctx.local_length
        if grad_output.shape[1] < padded_length:
            pad_shape = (
                grad_output.shape[0],
                padded_length - grad_output.shape[1],
                *grad_output.shape[2:],
            )
            grad_padded = torch.cat([grad_output, grad_output.new_zeros(pad_shape)], dim=1)
        else:
            grad_padded = grad_output[:, :padded_length]
        chunks = [chunk.contiguous() for chunk in grad_padded.chunk(ctx.sp_size, dim=1)]
        grad_input = torch.empty_like(chunks[0])
        dist.reduce_scatter(grad_input, chunks, op=dist.ReduceOp.SUM, group=ctx.sp_group)
        return grad_input, None, None, None


def gather_sp_sequence(
    tensor: torch.Tensor,
    sp_mesh: DeviceMesh | None,
    total_length: int,
) -> torch.Tensor:
    """Gather sequence shards across ``sp_mesh`` back to ``[batch,
    total_length, ...]``."""
    if sp_mesh is None or sp_mesh.size() <= 1:
        return tensor[:, :total_length]
    return _GatherSPSequence.apply(tensor, sp_mesh.get_group(), sp_mesh.size(), total_length)


def build_anchor_candidate_mask(
    *,
    seq_len: int,
    loss_mask: torch.Tensor,
    doc_remaining: torch.Tensor | None = None,
) -> torch.Tensor:
    """Mask of valid anchor positions whose anchor token and first target are
    supervised."""
    num_candidates = max(seq_len - 1, 0)
    if num_candidates == 0:
        return loss_mask[:, :0].bool()
    anchor_valid = loss_mask[:, :num_candidates] > 0.5
    first_target_valid = loss_mask[:, 1 : num_candidates + 1] > 0.5
    valid = anchor_valid & first_target_valid
    if doc_remaining is not None:
        valid = valid & (doc_remaining[:, :num_candidates] >= 1)
    return valid


def _prioritize_documents(
    order: torch.Tensor,
    valid_counts: torch.Tensor,
    doc_remaining: torch.Tensor | None,
    limit: int,
    generator: torch.Generator | None,
    span_mask: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Give each eligible document a draw, then optionally cover distinct
    supervised spans."""
    n = order.size(1)
    rank = torch.arange(n, device=order.device).expand_as(order)
    valid_rank = rank.masked_fill(rank >= valid_counts[:, None], n)

    def representatives(groups: torch.Tensor) -> torch.Tensor:
        # 按随机排列中的整数名次选每组首个有效位置，避免浮点随机数并列。
        group = groups.gather(1, order)
        first = order.new_full((order.size(0), n + 1), n)
        first.scatter_reduce_(1, group, valid_rank, reduce="amin")
        return first.gather(1, group) == rank

    # 同一文档的候选位置共享结束下标。未提供组包信息时整行视作一个文档。
    ends = rank + doc_remaining[:, :n] if doc_remaining is not None else torch.zeros_like(rank)
    representative = representatives(ends)

    # 行上限小于文档数时按文档等概率抽取，避免长文档凭候选数量抢占首轮名额。
    tie_break = torch.rand(order.shape, dtype=torch.float32, device=order.device, generator=generator)
    priority = rank + 1
    if span_mask is not None:
        # 文档末尾和无监督区间均无候选位置。每篇文档已选的位置也代表所在片段。
        starts = span_mask & ~F.pad(span_mask[:, :-1], (1, 0), value=False)
        span_first = representatives(starts.cumsum(dim=1))
        priority = torch.where(span_first, tie_break + 1, rank + 2)
    priority = torch.where(representative, tie_break, priority)
    selected = priority.topk(min(limit, n), dim=1, largest=False).indices
    return order.gather(1, selected), representative.sum(dim=1)


def sample_anchor_positions(
    *,
    seq_len: int,
    loss_mask: torch.Tensor,
    num_anchors: int,
    device: torch.device,
    doc_remaining: torch.Tensor | None = None,
    generator: torch.Generator | None = None,
    tokens_per_anchor: int | None = None,
    prioritize_spans: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample sorted positions without replacement, uniformly by default.

    With a token budget, round the eligible position count up to whole blocks and cover each eligible document once if
    the row cap permits. With ``prioritize_spans``, cover documents first and spend remaining slots on distinct
    contiguous runs of eligible positions before drawing additional anchors. This does not increase the row budget.
    Unused slots stay masked so all ranks keep the same draft shape.
    """
    if tokens_per_anchor is not None and tokens_per_anchor <= 0:
        raise ValueError("tokens_per_anchor must be positive")
    valid = build_anchor_candidate_mask(
        seq_len=seq_len,
        loss_mask=loss_mask,
        doc_remaining=doc_remaining,
    )
    valid_counts = valid.sum(dim=1)
    bsz = loss_mask.shape[0]
    num_candidates = valid.shape[1]
    max_n = int(num_anchors)
    if num_candidates == 0:
        anchors = torch.zeros(bsz, max_n, dtype=torch.long, device=device)
        keep_mask = torch.zeros(bsz, max_n, dtype=torch.bool, device=device)
        return anchors, keep_mask

    indices = torch.arange(num_candidates, device=device, dtype=torch.long).unsqueeze(0).expand(bsz, -1)
    masked_indices = torch.where(valid, indices, torch.full_like(indices, seq_len + 1))
    random_vals = torch.rand(bsz, num_candidates, device=device, generator=generator)
    random_vals = torch.where(valid, random_vals, torch.full_like(random_vals, 2.0))
    _, sorted_idx = random_vals.sort(dim=1)
    budget = valid_counts
    if tokens_per_anchor is not None:
        # 只按可监督的相邻文本位置分配预算，忽略提示、图像、补齐和跨文档位置。
        budget = (valid_counts + tokens_per_anchor - 1) // tokens_per_anchor
    if prioritize_spans or (tokens_per_anchor is not None and doc_remaining is not None):
        sorted_idx, documents = _prioritize_documents(
            sorted_idx, valid_counts, doc_remaining, max_n, generator, valid if prioritize_spans else None
        )
        budget = torch.maximum(budget, documents)
    gathered = torch.gather(masked_indices, 1, sorted_idx)
    if num_candidates < max_n:
        pad = torch.full(
            (bsz, max_n - num_candidates),
            seq_len + 1,
            dtype=gathered.dtype,
            device=device,
        )
        gathered = torch.cat([gathered, pad], dim=1)
    keep_mask = torch.arange(max_n, device=device).unsqueeze(0) < budget.unsqueeze(1)
    selected = gathered[:, :max_n]
    if tokens_per_anchor is not None or prioritize_spans:
        # 先截取随机顺序中的有效名额，再按位置排序，否则短行会偏向开头。
        selected = selected.masked_fill(~keep_mask, seq_len + 1)
    anchors = selected.sort(dim=1).values
    anchors = torch.where(keep_mask, anchors, torch.zeros_like(anchors))
    return anchors, keep_mask


def build_eval_mask(
    *,
    seq_len: int,
    loss_mask: torch.Tensor,
    label_indices: torch.Tensor,
    safe_label_indices: torch.Tensor,
    block_keep_mask: torch.Tensor,
    doc_remaining: torch.Tensor | None = None,
    anchor_positions: torch.Tensor | None = None,
) -> torch.Tensor:
    """Contiguous prefix mask ``[batch, num_anchors, block_size]`` stopping at
    document/supervision ends."""
    target_valid = label_indices < seq_len
    target_loss_mask = torch.gather(
        loss_mask.unsqueeze(1).expand(-1, label_indices.size(1), -1),
        2,
        safe_label_indices,
    )
    eval_mask = target_valid & (target_loss_mask > 0.5) & block_keep_mask.unsqueeze(-1)
    if doc_remaining is not None:
        if anchor_positions is None:
            raise ValueError("anchor_positions is required when doc_remaining is provided")
        block_size = label_indices.size(-1)
        step = torch.arange(1, block_size + 1, device=label_indices.device).view(1, 1, -1)
        anchor_remaining = torch.gather(doc_remaining, 1, anchor_positions).unsqueeze(-1)
        eval_mask = eval_mask & (step <= anchor_remaining)
    return eval_mask.to(torch.int32).cumprod(dim=-1).bool()


def derive_packing_and_loss_mask(
    seq_ctx: SequenceContext,
    shifted_labels: torch.Tensor,
    *,
    ignore_idx: int = IGNORE_INDEX,
    loss_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Derive unshifted per-token ``loss_mask`` and packed document metadata
    from XTuner's ``seq_ctx``.

    In XTuner's SFT/RL collator, ``seq_ctx.input_ids`` is ``raw_input_ids[:, :-1]`` and
    ``shifted_labels`` is ``raw_labels[:, 1:]`` (with ``cu_seq_lens`` marking document spans and
    ``num_padding`` marking trailing padding tokens). Therefore, for any non-initial token ``t``
    inside a packed document ``[doc_start, doc_end)``, ``input_ids[t]`` was supervised in
    ``raw_labels`` iff ``shifted_labels[t - 1] != ignore_idx``.

    Returns:
        tuple: ``(input_ids, token_loss_mask, position_ids, doc_remaining, doc_ids)`` all on the
        device of ``shifted_labels`` with leading shape ``[batch, seq_len]``. Padding tokens receive
        ``doc_ids = -2`` and ``doc_remaining = 0`` so they never match any anchor or draft key.
    """
    if seq_ctx.input_ids is None:
        raise ValueError("DeepSeek-V4.1 DSpark requires token input_ids in SequenceContext")
    device = shifted_labels.device
    input_ids = seq_ctx.input_ids.to(device=device, dtype=torch.long)
    bsz, seq_len = input_ids.shape
    if shifted_labels.shape != (bsz, seq_len):
        raise ValueError(f"shifted_labels shape {tuple(shifted_labels.shape)} must match input_ids {(bsz, seq_len)}")

    cu_seq_lens = seq_ctx.cu_seq_lens_k
    cu_seq_lens_cpu = getattr(seq_ctx, "cu_seq_lens_q_cpu", None)
    if cu_seq_lens_cpu is not None and cu_seq_lens is getattr(seq_ctx, "cu_seq_lens_q", None):
        cu_seq_lens = cu_seq_lens_cpu
    offsets = cu_seq_lens.to(device="cpu", dtype=torch.long).tolist()
    real_tokens = max(seq_len - int(seq_ctx.num_padding), 0)

    doc_ids = torch.full((bsz, seq_len), -2, dtype=torch.long, device=device)
    doc_remaining = torch.zeros((bsz, seq_len), dtype=torch.long, device=device)
    doc_starts_mask = torch.zeros((bsz, seq_len), dtype=torch.bool, device=device)
    derived_positions = torch.zeros((bsz, seq_len), dtype=torch.long, device=device)

    doc_idx = 0
    for start, end in zip(offsets[:-1], offsets[1:]):
        clamped_start = min(max(int(start), 0), real_tokens)
        clamped_end = min(max(int(end), 0), real_tokens)
        if clamped_end <= clamped_start:
            continue
        span_len = clamped_end - clamped_start
        doc_ids[:, clamped_start:clamped_end] = doc_idx
        doc_remaining[:, clamped_start:clamped_end] = torch.arange(
            span_len - 1, -1, -1, device=device, dtype=torch.long
        )
        derived_positions[:, clamped_start:clamped_end] = torch.arange(span_len, device=device, dtype=torch.long)
        doc_starts_mask[:, clamped_start] = True
        doc_idx += 1

    if (
        seq_ctx.position_ids is not None
        and seq_ctx.position_ids.ndim == 2
        and seq_ctx.position_ids.shape == (bsz, seq_len)
    ):
        position_ids = seq_ctx.position_ids.to(device=device, dtype=torch.long)
    else:
        position_ids = derived_positions

    if loss_mask is not None:
        token_loss_mask = loss_mask.to(device=device, dtype=torch.float32)
    else:
        prev_supervised = torch.zeros((bsz, seq_len), dtype=torch.bool, device=device)
        if seq_len > 1:
            prev_supervised[:, 1:] = shifted_labels[:, :-1].ne(ignore_idx)
        valid_real = doc_ids >= 0
        token_loss_mask = (valid_real & (~doc_starts_mask) & prev_supervised).to(torch.float32)

    return input_ids, token_loss_mask, position_ids, doc_remaining, doc_ids


def prepare_dspark_targets(
    input_ids: torch.Tensor,
    anchor_positions: torch.Tensor,
    block_keep_mask: torch.Tensor,
    *,
    block_size: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Derive label indices, safe gather indices, target IDs and previous tokens of every draft block."""
    batch, sequence = input_ids.shape
    num_blocks = anchor_positions.shape[1]
    offsets = torch.arange(1, block_size + 1, device=input_ids.device, dtype=torch.long).view(1, 1, -1)
    label_indices = anchor_positions.unsqueeze(-1) + offsets
    safe_label_indices = label_indices.clamp(max=max(sequence - 1, 0))
    safe_label_indices = torch.where(
        block_keep_mask.unsqueeze(-1),
        safe_label_indices,
        torch.zeros_like(safe_label_indices),
    )
    target_ids = torch.gather(
        input_ids.unsqueeze(1).expand(-1, num_blocks, -1),
        2,
        safe_label_indices,
    )
    anchor_token_ids = torch.gather(input_ids, 1, anchor_positions)
    previous_token_ids = torch.cat((anchor_token_ids.unsqueeze(-1), target_ids[:, :, :-1]), dim=-1)
    return label_indices, safe_label_indices, target_ids, previous_token_ids


class DeepseekV41DSparkHeadInputs(NamedTuple):
    """Tensors passed into ``self.lm_head(inputs, dspark_loss_ctx)``."""

    normalized_hidden_states: torch.Tensor  # [batch, num_anchors, block_size, hidden_size]
    transition_logits: torch.Tensor  # [batch, num_anchors, block_size, vocab_size]
    confidence_pred: torch.Tensor | None  # [batch, num_anchors, block_size]
    aligned_target_hidden_states: torch.Tensor | None  # [batch, num_anchors, block_size, hidden_size]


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


def _l1_probability_distance_chunk(
    draft_logits: torch.Tensor,
    target_logits: torch.Tensor,
) -> torch.Tensor:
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
            outputs.confidence_pred.float(),
            accept_rate_3d.detach(),
            reduction="none",
        )
        confidence_loss_num = (confidence_errors * loss_weight_mask).sum()

    den = global_denominator if global_denominator is not None else local_den
    ce_loss = ce_loss_num / (den + 1e-6)
    l1_loss = l1_loss_num / (den + 1e-6) if l1_loss_alpha > 0 else zero
    confidence_loss = confidence_loss_num / (den + 1e-6) if has_confidence else zero
    combined = (
        float(ce_loss_alpha) * ce_loss
        + float(l1_loss_alpha) * l1_loss
        + float(confidence_head_alpha) * confidence_loss
    )

    with torch.no_grad():
        local_ce = ce_loss_num.detach() / (local_den.detach() + 1e-6)
        local_l1 = l1_loss_num.detach() / (local_den.detach() + 1e-6) if l1_loss_alpha > 0 else zero.detach()
        local_conf = confidence_loss_num.detach() / (local_den.detach() + 1e-6) if has_confidence else zero.detach()
        local_total = (
            float(ce_loss_alpha) * local_ce
            + float(l1_loss_alpha) * local_l1
            + float(confidence_head_alpha) * local_conf
        )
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
        for field_name in (
            "input_ids",
            "position_ids",
            "doc_ids",
            "anchor_positions",
            "block_keep_mask",
            "target_ids",
            "safe_label_indices",
            "previous_token_ids",
            "eval_mask",
            "loss_weight_mask",
        ):
            setattr(self, field_name, getattr(self, field_name).to(device))
        if self.global_denominator is not None:
            self.global_denominator = self.global_denominator.to(device)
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
            seq_ctx,
            shifted_labels,
            ignore_idx=self.ignore_idx,
            loss_mask=data.get("loss_mask"),
        )
        bsz, seq_len = input_ids.shape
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
            has_image_markers = markers_extra is not None and bool((markers_extra.unsharded_markers != TEXT).any())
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
                sync_anchors = anchor_positions.to(device)
                sync_keep = block_keep_mask.to(device)
                dist.broadcast(sync_anchors, src=sp_leader, group=sp_group)
                dist.broadcast(sync_keep, src=sp_leader, group=sp_group)
                anchor_positions = sync_anchors.to(input_ids.device)
                block_keep_mask = sync_keep.to(input_ids.device)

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
        draft_head_weight = head_weight.detach() if dspark.detach_embed_and_head else head_weight

        with torch.autocast(device_type=head_inputs.normalized_hidden_states.device.type, enabled=False):
            base_logits = F.linear(head_inputs.normalized_hidden_states.float(), draft_head_weight.float())
            draft_logits = base_logits + head_inputs.transition_logits.float()
            aligned_target_logits: torch.Tensor | None = None
            if head_inputs.aligned_target_hidden_states is not None:
                with torch.no_grad():
                    aligned_target_logits = F.linear(
                        head_inputs.aligned_target_hidden_states.detach().float(),
                        head_weight.detach().float(),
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


class DeepseekV41DSparkAttention(CSA2Attention):
    """Cache-free SWA-only MLA attention over concatenated ``[target_kv,
    draft_kv]``."""

    def __init__(
        self,
        *,
        hidden_size: int,
        layer_idx: int,
        config: CSA2Config,
        attn_backend: Literal["sdpa", "eager"] = "sdpa",
        op_cfg: OpBackendConfig | None = None,
    ) -> None:
        if attn_backend not in ("sdpa", "eager"):
            raise ValueError(f"DeepSeek-V4.1 DSpark attention supports 'sdpa' or 'eager', got {attn_backend!r}")
        super().__init__(hidden_size=hidden_size, layer_idx=layer_idx, config=config, op_cfg=op_cfg)
        if self.compress_ratio != 0 or self.compressor is not None or self.indexer is not None:
            raise ValueError("DeepSeek-V4.1 DSpark layers must be SWA-only with compress_ratio=0")
        self.attn_backend = attn_backend

    def forward(  # type: ignore[override]
        self,
        hidden_states: torch.Tensor,
        target_hidden_states: torch.Tensor,
        *,
        position_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Attend draft queries ``[B, D, H]`` to target context ``[B, C, H]``
        and their own draft block."""
        batch, draft_sequence, _ = hidden_states.shape
        context_sequence = target_hidden_states.shape[1]
        if target_hidden_states.shape[0] != batch:
            raise ValueError("DSpark target and draft hidden states must have the same batch size")
        if position_ids.shape != (batch, context_sequence + draft_sequence):
            raise ValueError("DSpark position_ids must cover the concatenated target and draft sequences")
        expected_mask_shape = (batch, 1, draft_sequence, context_sequence + draft_sequence)
        if attention_mask.shape != expected_mask_shape:
            raise ValueError(f"DSpark attention_mask must have shape {expected_mask_shape}")

        target_angles = rope_angles(
            position_ids[:, :context_sequence],
            dim=self.config.qk_rope_head_dim,
            theta=self.rope_theta,
            scaling=self.rope_scaling,
        )
        draft_angles = rope_angles(
            position_ids[:, context_sequence:],
            dim=self.config.qk_rope_head_dim,
            theta=self.rope_theta,
            scaling=self.rope_scaling,
        )
        query_latent = self.q_norm(self.wq_a(hidden_states))
        query = apply_tail_rope(self.wq_b(query_latent).unflatten(-1, (self.num_heads, self.head_dim)), draft_angles)

        target_kv = quantize_cache(
            apply_tail_rope(self.kv_norm(self.wkv(target_hidden_states)), target_angles),
            format="fp8",
            block_size=32,
        )
        draft_kv = quantize_cache(
            apply_tail_rope(self.kv_norm(self.wkv(hidden_states)), draft_angles),
            format="fp8",
            block_size=32,
        )
        kv = torch.cat((target_kv, draft_kv, target_kv.new_zeros(batch, 1, self.head_dim)), dim=1)

        bias = attention_mask.expand(-1, self.num_heads, -1, -1).float()
        sink = (
            materialize_full(self.attn_sink, name="attn_sink")
            .float()
            .view(1, self.num_heads, 1, 1)
            .expand(batch, -1, draft_sequence, -1)
        )
        bias = torch.cat((bias, sink), dim=-1)

        if self.attn_backend == "sdpa":
            # SDPA 使用原始激活精度，只有包含可学习 sink 的加性掩码保留 FP32。
            with torch.autocast(device_type=query.device.type, enabled=False):
                attended = F.scaled_dot_product_attention(
                    query.transpose(1, 2),
                    kv.unsqueeze(1),
                    kv.unsqueeze(1),
                    attn_mask=bias,
                    dropout_p=0.0,
                    scale=self.head_dim**-0.5,
                ).transpose(1, 2)
        else:
            with torch.autocast(device_type=query.device.type, enabled=False):
                logits = torch.einsum("bshd,btd->bhst", query.float(), kv.float()) * self.head_dim**-0.5
                probabilities = (logits + bias).softmax(dim=-1)
                attended = torch.einsum("bhst,btd->bshd", probabilities, kv.float()).to(query.dtype)

        rotated = apply_tail_rope(attended, draft_angles, inverse=True)
        grouped = rotated.reshape(batch, draft_sequence, self.num_groups, -1)
        return self.wo_b(self.wo_a(grouped).flatten(2))


def _attach_normal_init(module: nn.Module, initializer_range: float) -> None:
    """Attach a leaf ``init_weights`` so ``default_init_weights`` initializes ``weight`` once with ``std``."""

    def init_weights() -> None:
        init_params(module.get_parameter("weight"), partial(nn.init.normal_, mean=0.0, std=initializer_range))

    setattr(module, "init_weights", init_weights)


class DeepseekV41MarkovHead(nn.Module):
    """Rank-factorized first-order token-transition bias
    ``mtp.2.markov_head``."""

    def __init__(self, vocab_size: int, markov_rank: int, initializer_range: float = 0.02) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.markov_rank = markov_rank
        self.embed = DTensorEmbedding(vocab_size, markov_rank)
        self.head = build_linear(markov_rank, vocab_size, bias=False)
        _attach_normal_init(self.embed, initializer_range)
        _attach_normal_init(self.head, initializer_range)

    def forward(self, token_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        embedding = self.embed(token_ids)
        return self.head(embedding), embedding


class DeepseekV41ConfidenceHead(nn.Module):
    """FP32 conditional acceptance predictor ``mtp.2.confidence_head``."""

    def __init__(self, hidden_size: int, markov_rank: int, initializer_range: float = 0.02) -> None:
        super().__init__()
        self.proj = nn.Linear(hidden_size + markov_rank, 1, bias=False, dtype=torch.float32)
        setattr(self.proj, "fp32_param_names", ("weight",))
        _attach_normal_init(self.proj, initializer_range)

    def forward(self, hidden_states: torch.Tensor, markov_embeddings: torch.Tensor) -> torch.Tensor:
        if hidden_states.shape[:-1] != markov_embeddings.shape[:-1]:
            raise ValueError("DSpark hidden states and Markov embeddings must have matching leading dimensions")
        with torch.autocast(device_type=hidden_states.device.type, enabled=False):
            weight = materialize_full(self.proj.weight, name="confidence_head.proj").float()
            features = torch.cat((hidden_states.float(), markov_embeddings.float()), dim=-1)
            return F.linear(features, weight).squeeze(-1)


class DeepseekV41MTPStage(DeepseekV41DecoderLayer):
    """One native DeepSeek-V4.1 DSpark stage (``mtp.{stage_idx}``) on Layer 4's composed decoder layer.

    Reuses ``DeepseekV41DecoderLayer``'s ``SinglePassHC`` sites, ``DeepseekV41Gate`` and ``MoEFFN`` so
    routed experts, shared experts, EP/ExpertTP dispatchers and ``torch_moe_path`` behave identically
    to backbone layers. No ``init_weights`` override: ``default_init_weights`` recurses submodules.
    """

    def __init__(
        self,
        *,
        stage_idx: int,
        dspark_cfg: DeepseekV41MTPConfig,
        vocab_size: int,
        config: Any,
        ep_mesh: DeviceMesh | None = None,
        expert_tp_mesh: DeviceMesh | None = None,
        ep_tp_mesh: DeviceMesh | None = None,
    ) -> None:
        layer_idx = config.num_hidden_layers + stage_idx
        dspark_attn = DeepseekV41DSparkAttention(
            hidden_size=config.hidden_size,
            layer_idx=layer_idx,
            config=config.attention,
            attn_backend=dspark_cfg.attn_backend,
            op_cfg=getattr(config, "op_cfg", None),
        )
        components = build_v41_layer_components(
            config,
            layer_idx,
            attention=dspark_attn,
            engram_cfg=None,
            num_experts_per_tok=dspark_cfg.num_experts_per_tok,
            n_routed_experts=dspark_cfg.n_routed_experts,
            ep_mesh=ep_mesh,
            expert_tp_mesh=expert_tp_mesh,
            ep_tp_mesh=ep_tp_mesh,
            layer_type="full_attention",
        )
        super().__init__(layer_idx, **components)
        self.stage_idx = stage_idx
        self.dspark_cfg = dspark_cfg
        self.main_proj: nn.Module | None = None
        self.main_norm: RMSNorm | None = None
        if stage_idx == 0:
            self.main_proj = build_linear(
                self.hidden_size * len(dspark_cfg.target_layer_ids),
                self.hidden_size,
                bias=False,
            )
            self.main_norm = config.build_norm()

        self.norm: RMSNorm | None = None
        self.markov_head: DeepseekV41MarkovHead | None = None
        self.confidence_head: DeepseekV41ConfidenceHead | None = None
        if stage_idx == dspark_cfg.num_layers - 1:
            self.norm = config.build_norm()
            self.markov_head = DeepseekV41MarkovHead(
                vocab_size=vocab_size,
                markov_rank=dspark_cfg.markov_rank,
                initializer_range=self.initializer_range,
            )
            self.confidence_head = DeepseekV41ConfidenceHead(
                hidden_size=self.hidden_size,
                markov_rank=dspark_cfg.markov_rank,
                initializer_range=self.initializer_range,
            )
            if not dspark_cfg.enable_confidence_head:
                self.confidence_head.requires_grad_(False)

    def get_muon_param_roles(self) -> dict[torch.Tensor, Literal["embedding", "lm_head", "adamw", "matrix"]]:
        """Match NeMo's embedding group, vocab head, and scalar confidence projection."""
        if self.markov_head is None or self.confidence_head is None:
            return {}
        return {
            self.markov_head.embed.weight: "embedding",
            cast(Any, self.markov_head.head).weight: "lm_head",
            self.confidence_head.proj.weight: "adamw",
        }

    def forward(  # type: ignore[override]
        self,
        hidden_states: torch.Tensor,
        pre_mix: torch.Tensor | None,
        target_hidden_states: torch.Tensor,
        *,
        position_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        previous_token_ids: torch.Tensor | None = None,
        enable_confidence_head: bool = True,
        confidence_head_stop_gradient: bool = False,
        keep_router: bool = False,
    ) -> DeepseekV41MTPStageOutput:
        """Apply one DSpark stage over draft streams and target context."""
        draft_target = target_hidden_states
        if self.main_proj is not None and self.main_norm is not None:
            draft_target = self.main_norm(self.main_proj(draft_target))

        incoming_pre = pre_mix
        if incoming_pre is None:
            # 首段没有上游 pre_mix 时固定从第 0 流折叠，与主干 _pre_site 和参考实现一致。
            incoming_pre = torch.zeros(
                *hidden_states.shape[:2], self.hc_cfg.hc_mult, dtype=torch.float32, device=hidden_states.device
            )
            incoming_pre[..., 0] = 1.0

        # 线性内联 self.mlp：mlp 的 hook/Profiler/FSDP 作用域只包 MoE 自身，seq_ctx=None 跳过路由回放。
        streams_in, l_state = self.mlp.prepare_single_input(hidden_states)
        projection_rows = 0 if use_hf_oracle() else None
        attn_in, attn_state = self.attn_hc.pre(
            streams_in, incoming_pre=incoming_pre, projection_block_size=projection_rows
        )
        attended = self.self_attn(
            self.input_layernorm(attn_in),
            draft_target,
            position_ids=position_ids,
            attention_mask=attention_mask,
        )
        streams_mid = self.attn_hc.post(attended, attn_state)
        ffn_in, ffn_state = self.ffn_hc.pre(
            streams_mid, incoming_pre=attn_state.next_pre, projection_block_size=projection_rows
        )
        moe_input = self.post_attention_layernorm(ffn_in)
        mlp_out, router_results = self.mlp(moe_input, layer_state=l_state, projection_block_size=projection_rows)
        streams = self.ffn_hc.post(mlp_out, ffn_state)

        ffn_pre = ffn_state.next_pre
        router_logits = router_results["logits"] if keep_router else None
        router_weights = router_results["topk_weights"] if keep_router else None
        if self.norm is None:
            return DeepseekV41MTPStageOutput(
                streams=streams,
                pre_mix=ffn_pre,
                target_hidden_states=draft_target,
                router_logits=router_logits,
                router_weights=router_weights,
            )

        collapsed_final = hc_collapse(streams, ffn_pre.float())
        normalized_hidden_states = self.norm(collapsed_final)
        transition_logits = None
        confidence_pred = None
        if previous_token_ids is not None:
            assert self.markov_head is not None
            transition_logits, markov_embeddings = self.markov_head(previous_token_ids)
            if enable_confidence_head and self.confidence_head is not None:
                states, embeddings = normalized_hidden_states, markov_embeddings
                if confidence_head_stop_gradient:
                    states, embeddings = states.detach(), embeddings.detach()
                confidence_pred = self.confidence_head(states, embeddings)

        return DeepseekV41MTPStageOutput(
            streams=streams,
            pre_mix=ffn_pre,
            target_hidden_states=draft_target,
            normalized_hidden_states=normalized_hidden_states,
            transition_logits=transition_logits,
            confidence_pred=confidence_pred,
            router_logits=router_logits,
            router_weights=router_weights,
        )


class DeepseekV41DSpark(nn.ModuleList, DraftHead):
    """Native DSpark draft head registered at ``DeepseekV41.mtp``.

    Inherits ``nn.ModuleList`` so ``mtp.0.* .. mtp.{N-1}.*`` parameter keys stay byte-identical to
    the released checkpoint with zero wrapper module allocation.
    """

    def __init__(
        self,
        stages: Sequence[DeepseekV41MTPStage],
        *,
        dspark_cfg: DeepseekV41MTPConfig,
        hc_mult: int,
        sliding_window: int,
        router_async_offload: bool = False,
    ) -> None:
        super().__init__(stages)
        self.dspark_cfg = dspark_cfg
        self.hc_mult = hc_mult
        self.sliding_window = sliding_window
        self.router_async_offload = router_async_offload
        self._offload_stream: torch.cuda.Stream | None = None

    def iter_stages(self) -> Sequence[nn.Module]:
        return list(self)

    @property
    def training_enabled(self) -> bool:
        dspark = self.dspark_cfg
        return bool(
            len(self) > 0
            and not dspark.frozen
            and dspark.loss_scaling_factor > 0
            and (dspark.ce_loss_alpha > 0 or dspark.l1_loss_alpha > 0 or dspark.confidence_head_alpha > 0)
        )

    def forward_dspark_backbone(
        self,
        noise_embeddings: torch.Tensor,
        target_hidden_states: torch.Tensor,
        *,
        position_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        previous_token_ids: torch.Tensor | None = None,
        enable_confidence_head: bool | None = None,
        confidence_head_stop_gradient: bool | None = None,
        keep_router: bool = False,
    ) -> DeepseekV41DSparkBackboneOutput:
        """Run ``mtp.0`` .. ``mtp.{N-1}`` sequentially on prepared draft & target tensors."""
        dspark = self.dspark_cfg
        enable_confidence_head = (
            dspark.enable_confidence_head if enable_confidence_head is None else enable_confidence_head
        )
        confidence_head_stop_gradient = (
            dspark.confidence_head_stop_gradient
            if confidence_head_stop_gradient is None
            else confidence_head_stop_gradient
        )
        streams = noise_embeddings.unsqueeze(2).expand(-1, -1, self.hc_mult, -1).contiguous()
        pre_mix = torch.zeros(
            *noise_embeddings.shape[:2],
            self.hc_mult,
            device=noise_embeddings.device,
            dtype=torch.float32,
        )
        pre_mix[..., 0] = 1.0
        router_logits_dict: dict[str, torch.Tensor] | None = {} if keep_router else None
        router_weights_dict: dict[str, torch.Tensor] | None = {} if keep_router else None

        stage_output: DeepseekV41MTPStageOutput | None = None
        for stage_idx, stage in enumerate(self):
            stage_output = stage(
                streams,
                pre_mix,
                target_hidden_states,
                position_ids=position_ids,
                attention_mask=attention_mask,
                previous_token_ids=previous_token_ids,
                enable_confidence_head=enable_confidence_head,
                confidence_head_stop_gradient=confidence_head_stop_gradient,
                keep_router=keep_router,
            )
            streams = stage_output.streams
            pre_mix = stage_output.pre_mix
            target_hidden_states = stage_output.target_hidden_states
            if keep_router and router_logits_dict is not None and router_weights_dict is not None:
                if stage_output.router_logits is not None:
                    router_logits_dict[f"mtp_layer{stage_idx}"] = stage_output.router_logits
                if stage_output.router_weights is not None:
                    router_weights_dict[f"mtp_layer{stage_idx}"] = stage_output.router_weights

        if stage_output is None or stage_output.normalized_hidden_states is None:
            raise RuntimeError("The final DeepSeek-V4.1 DSpark stage did not produce output states")
        return DeepseekV41DSparkBackboneOutput(
            normalized_hidden_states=stage_output.normalized_hidden_states,
            transition_logits=stage_output.transition_logits,
            confidence_pred=stage_output.confidence_pred,
            router_logits=router_logits_dict,
            router_weights=router_weights_dict,
        )

    def forward_from_anchors(
        self,
        embed_tokens: nn.Module,
        *,
        input_ids: torch.Tensor,
        target_hidden_states: torch.Tensor,
        anchor_positions: torch.Tensor,
        block_keep_mask: torch.Tensor,
        position_ids: torch.Tensor | None,
        context_doc_ids_tensor: torch.Tensor | None,
        previous_token_ids: torch.Tensor,
        keep_router: bool = False,
    ) -> DeepseekV41DSparkBackboneOutput:
        """Embed draft anchors, build positions/mask and run the DSpark stages."""
        dspark = self.dspark_cfg
        block_size = dspark.block_size
        noise_embeddings = create_noise_embed(
            embed_tokens,
            input_ids,
            anchor_positions,
            block_keep_mask,
            mask_token_id=dspark.noise_token_id,
            block_size=block_size,
            detach_embed=dspark.detach_embed_and_head,
        )
        full_position_ids = build_dspark_position_ids(anchor_positions, input_ids.shape[1], block_size, position_ids)
        attention_mask = build_dspark_attention_mask(
            anchor_positions,
            block_keep_mask,
            context_sequence=input_ids.shape[1],
            block_size=block_size,
            sliding_window=self.sliding_window,
            dtype=noise_embeddings.dtype,
            context_doc_ids_tensor=context_doc_ids_tensor,
        )
        return self.forward_dspark_backbone(
            noise_embeddings,
            target_hidden_states,
            position_ids=full_position_ids,
            attention_mask=attention_mask,
            previous_token_ids=previous_token_ids.reshape(input_ids.shape[0], -1),
            keep_router=keep_router,
        )

    def forward_training(
        self,
        *,
        draft_context: torch.Tensor,
        target_last_hidden_states: torch.Tensor | None,
        dspark_loss_ctx: Any,
        sp_mesh: DeviceMesh | None,
        embed_tokens: nn.Module,
        lm_head: nn.Module,
        keep_router: bool,
    ) -> tuple[
        torch.Tensor,
        ModelForwardExtraLogInfo,
        dict[str, torch.Tensor] | None,
        dict[str, torch.Tensor] | None,
    ]:
        dspark = self.dspark_cfg
        kwargs = dspark_loss_ctx.loss_kwargs
        batch, full_seq_len = kwargs.input_ids.shape
        num_blocks = kwargs.anchor_positions.shape[1]
        block_size = dspark.block_size

        target_features = draft_context.detach() if dspark.detach_target_features else draft_context
        full_target_features = gather_sp_sequence(target_features, sp_mesh, full_seq_len)

        aligned_target_hidden: torch.Tensor | None = None
        if dspark.l1_loss_alpha > 0 or dspark.enable_confidence_head:
            assert target_last_hidden_states is not None
            with torch.no_grad():
                full_target_last = gather_sp_sequence(target_last_hidden_states, sp_mesh, full_seq_len)
                target_pred_indices = (kwargs.safe_label_indices - 1).clamp(min=0)
                aligned_target_hidden = torch.gather(
                    full_target_last.unsqueeze(1).expand(-1, num_blocks, -1, -1),
                    2,
                    target_pred_indices.unsqueeze(-1).expand(-1, -1, -1, full_target_last.shape[-1]),
                )

        backbone_out = self.forward_from_anchors(
            embed_tokens,
            input_ids=kwargs.input_ids,
            target_hidden_states=full_target_features,
            anchor_positions=kwargs.anchor_positions,
            block_keep_mask=kwargs.block_keep_mask,
            position_ids=kwargs.position_ids,
            context_doc_ids_tensor=kwargs.doc_ids,
            previous_token_ids=kwargs.previous_token_ids,
            keep_router=keep_router,
        )
        router_logits_out: dict[str, torch.Tensor] | None = None
        router_weights_out: dict[str, torch.Tensor] | None = None
        if keep_router and backbone_out.router_logits is not None and backbone_out.router_weights is not None:
            router_logits_out = {
                layer_key: self._maybe_offload_router(r_logits)
                for layer_key, r_logits in backbone_out.router_logits.items()
            }
            router_weights_out = {
                layer_key: self._maybe_offload_router(r_weights)
                for layer_key, r_weights in backbone_out.router_weights.items()
            }

        if backbone_out.transition_logits is None:
            raise RuntimeError("The final DSpark stage did not produce Markov transition logits")
        head_inputs = DeepseekV41DSparkHeadInputs(
            normalized_hidden_states=backbone_out.normalized_hidden_states.reshape(batch, num_blocks, block_size, -1),
            transition_logits=backbone_out.transition_logits.reshape(batch, num_blocks, block_size, -1),
            confidence_pred=backbone_out.confidence_pred.reshape(batch, num_blocks, block_size)
            if backbone_out.confidence_pred is not None
            else None,
            aligned_target_hidden_states=aligned_target_hidden,
        )
        dspark_loss, (_, dspark_extra) = cast(Any, lm_head)(head_inputs, dspark_loss_ctx)
        return (
            cast(torch.Tensor, dspark_loss) * dspark.loss_scaling_factor,
            ModelForwardExtraLogInfo(dspark_extra),
            router_logits_out,
            router_weights_out,
        )

    def forward_draft(
        self,
        *,
        hidden_states: torch.Tensor | list[torch.Tensor],
        seq_ctx: SequenceContext | list[SequenceContext],
        loss_ctx: dict[str, Any] | list[dict[str, Any]] | None,
        draft_context: Any,
        embed_tokens: nn.Module,
        target_norm: nn.Module,
        lm_head: nn.Module,
        rotary_emb: nn.Module | None,
        position_embeddings: PositionEmbeddings | list[PositionEmbeddings] | None,
        aux_loss: Any = None,
        return_router_logits: bool = False,
        return_router_weights: bool = False,
    ) -> DraftHeadOutput:
        if isinstance(seq_ctx, list):
            if self.training_enabled:
                raise NotImplementedError("DeepSeek-V4.1 DSpark training runs single rows (intra_layer_micro_batch=1)")
            return DraftHeadOutput()
        assert isinstance(hidden_states, torch.Tensor)

        dspark_loss_ctx = loss_ctx.get("dspark") if isinstance(loss_ctx, Mapping) else None
        if not self.training_enabled or dspark_loss_ctx is None or draft_context is None:
            return DraftHeadOutput()

        assert isinstance(dspark_loss_ctx, DeepseekV41DSparkLossContext)
        dspark = self.dspark_cfg
        # 目标末层特征仅在 L1 / 置信度头消费时计算，且只在 no_grad 下跑一次，避免多余 FSDP 解分片与悬空计算图。
        target_last = None
        if dspark.l1_loss_alpha > 0 or dspark.enable_confidence_head:
            with torch.no_grad():
                target_last = target_norm(hidden_states.detach())
        keep_router = return_router_logits or return_router_weights
        dspark_loss, dspark_extra, mtp_r_logits, mtp_r_weights = self.forward_training(
            draft_context=draft_context,
            target_last_hidden_states=target_last,
            dspark_loss_ctx=dspark_loss_ctx,
            sp_mesh=seq_ctx.sequence_parallel_mesh,
            embed_tokens=embed_tokens,
            lm_head=lm_head,
            keep_router=keep_router,
        )
        return DraftHeadOutput(
            loss=dspark_loss,
            router_logits=mtp_r_logits if return_router_logits else None,
            router_weights=mtp_r_weights if return_router_weights else None,
            extra_log_info=dspark_extra,
        )

    def _maybe_offload_router(self, tensor: torch.Tensor) -> torch.Tensor:
        if self.router_async_offload:
            if self._offload_stream is None and torch.cuda.is_available():
                self._offload_stream = torch.cuda.Stream()
            assert self._offload_stream is not None
            return cast(torch.Tensor, async_offload_to_cpu(tensor, self._offload_stream))
        return tensor


__all__ = [
    "DeepseekV41MTPConfig",
    "DeepseekV41DSparkConfig",
    "DeepseekV41DSpark",
    "DeepseekV41DSparkBackboneOutput",
    "DeepseekV41DSparkForwardOutput",
    "DeepseekV41DSparkHeadInputs",
    "DeepseekV41DSparkLossConfig",
    "DeepseekV41DSparkLossKwargs",
    "DeepseekV41DSparkLossContext",
    "DeepseekV41MTPStageOutput",
    "DeepseekV41DSparkAttention",
    "DeepseekV41MarkovHead",
    "DeepseekV41ConfidenceHead",
    "DeepseekV41MTPStage",
    "validate_dspark_target_layer_ids",
    "context_doc_ids",
    "create_position_ids",
    "build_dspark_position_ids",
    "build_dspark_attention_mask",
    "create_noise_ids",
    "create_noise_embed",
    "gather_sp_sequence",
    "build_anchor_candidate_mask",
    "sample_anchor_positions",
    "build_eval_mask",
    "derive_packing_and_loss_mask",
    "prepare_dspark_targets",
    "compute_l1_dist_per_token",
    "compute_dspark_loss_terms",
]
