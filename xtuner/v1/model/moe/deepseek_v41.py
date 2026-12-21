# Copyright (c) OpenMMLab. All rights reserved.
"""DeepSeek-V4.1-Flash text model: CSA² blocks with single-pass mHC, Engram and
MoE.

The residual stream is ``hc_mult`` streams wide from the embedding to the final norm. Each block
takes the ``pre`` mixing weights the previous site left and returns its own for the next block.
The main KV, the indexer keys, the selection and the Engram hash rows travel the same way through
:class:`~xtuner.v1.module.attention.csa2.state.CSA2State`. Only the decoder-stack loop and the
layer construction differ from the generic :class:`~xtuner.v1.model.moe.moe.MoE`.

The vision tower and the aligner live in ``xtuner.v1.model.compose.deepseek_v41``. With
``vision_enabled`` the text backbone takes what they make of the images of a row
(:class:`ImageEmbeddings`, passed to :meth:`DeepseekV41.forward`), writes it over the embeddings of
the image spans, routes their tokens with the router bias of their own and keeps Engram off them.
Set ``enable_mtp=True`` in ``from_hf`` to load the optional parallel DSpark drafter (``mtp.*``).
"""

import contextlib
import json
import math
import os
import re
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple, cast

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from pydantic import Field
from torch.distributed.device_mesh import DeviceMesh, init_device_mesh
from torch.distributed.fsdp import CPUOffloadPolicy
from torch.distributed.tensor import DTensor
from typing_extensions import Self, overload, override

from xtuner.v1.data_proto import SequenceContext
from xtuner.v1.data_proto.messages.deepseek_v41_chat import IMAGE, IMAGE_END, IMAGE_NEW_LINE, IMAGE_START, TEXT
from xtuner.v1.loss import BalancingLossContext, ZLossContext
from xtuner.v1.model.base import HeadLoadPlan, TorchCompileOption
from xtuner.v1.model.moe.moe import BalancingLossConfig, MoE, MoEConfig, MoELossContextDict, MoEModelOutputs
from xtuner.v1.model.utils import ModelForwardExtraLogInfo, apply_activation_checkpointing, module_dict_repr
from xtuner.v1.module.attention.csa2.config import DEFAULT_ROPE_SCALING, CSA2Config
from xtuner.v1.module.attention.csa2.sequence import (
    AlignedRow,
    ShardAlignedRow,
    compression_aligned_row,
    document_ids,
    initial_state,
    shard_aligned_row,
)
from xtuner.v1.module.attention.csa2.state import CSA2State
from xtuner.v1.module.decoder_layer.deepseek_v41.decoder_layer import (
    DeepseekV41DecoderLayer,
    DeepseekV41DecoderLayerOutput,
)
from xtuner.v1.module.decoder_layer.deepseek_v41.dspark import (
    DeepseekV41DSparkBackboneOutput,
    DeepseekV41DSparkConfig,
    DeepseekV41DSparkForwardOutput,
    DeepseekV41DSparkHeadInputs,
    DeepseekV41DSparkLossConfig,
    DeepseekV41DSparkLossContext,
    DeepseekV41MTPConfig,
    DeepseekV41MTPStage,
    build_dspark_attention_mask,
    build_dspark_position_ids,
    build_eval_mask,
    context_doc_ids,
    create_noise_embed,
    gather_sp_sequence,
    run_dspark_stages,
    sample_anchor_positions,
)
from xtuner.v1.module.decoder_layer.deepseek_v41.engram import (
    DeepseekV41Engram,
    EngramConfig,
    EngramNgramHash,
    EngramTable,
    load_token_map,
    shard_row_range,
)
from xtuner.v1.module.decoder_layer.deepseek_v41.engram_save import save_engram_rows
from xtuner.v1.module.decoder_layer.deepseek_v41.hc import SinglePassHCConfig, hc_collapse
from xtuner.v1.module.decoder_layer.moe_decoder_layer import MoEActFnConfig
from xtuner.v1.module.mtp import MTPConfig
from xtuner.v1.module.router.noaux_router import NoAuxRouter, NoAuxRouterConfig
from xtuner.v1.ops.weight_dequant import dequantize_released_weight
from xtuner.v1.utils.device import get_device
from xtuner.v1.utils.load_spec import LoadSpec
from xtuner.v1.utils.loader import HFCheckpointLoader


if TYPE_CHECKING:
    from xtuner.v1.datasets.collator import ColateItem


DEVICE = get_device()


# Attention schedule of the released Flash configuration. The last three zeros are the DSpark
# draft layers, not backbone layers.
FLASH_ATTENTION: dict = {
    "num_attention_heads": 64,
    "head_dim": 512,
    "qk_rope_head_dim": 64,
    "q_lora_rank": 1280,
    "o_lora_rank": 1024,
    "o_groups": 8,
    "sliding_window": 128,
    "rms_norm_eps": 1e-20,
    "rope_theta": 10000.0,
    "rope_scaling": dict(DEFAULT_ROPE_SCALING),
    "compress_ratios": [0, 0] + [2] * 18 + [1] * 20 + [0] * 3,
    "compress_rope_theta": 160000.0,
    "kv_source_layer_ids": [2, 8, 14, 20],
    "index_source_layer_ids": [2, 8, 14, 20, 24, 28, 32, 36],
    "index_n_heads": 32,
    "index_head_dim": 128,
    "index_topk": 512,
    "candidate_source_layer_id": 20,
    "candidate_topk_blocks": 2048,
    "candidate_block_size": 8,
}

FLASH_ENGRAM: dict = {
    "layer_ids": [1, 14],
    "num_embeddings": [384006168, 384016682],
    "max_ngram_size": 4,
    "vocab_size": 16000000,
    "n_heads": 8,
    "head_dim": 256,
    "pad_token_id": 2,
    "compressed_vocab_size": 99092,
    "initializer_range": 0.02,
}

# Checkpoint tensors without a counterpart in the text backbone: the vision tower, the aligner, the
# image delimiters. Draft keys depend on the number of stages built. The image router bias follows
# `vision_enabled` on both the target and the draft stages.
_UNBUILT_CHECKPOINT_KEY = re.compile(r"^(?:vision\.|aligner\.|image_(?:start|end|newline)$)")
_UNBUILT_IMAGE_BIAS_KEY = re.compile(r"^(?:layers|mtp)\.\d+\.ffn\.gate\.bias_vl$")


class ImageEmbeddings(NamedTuple):
    """What the vision side makes of the images of a row, ready for the text
    backbone.

    Args:
        features (torch.Tensor): Features of the image tokens, ``[image tokens, hidden_size]``, in
            the order of the image tokens of the row.
        image_start (torch.Tensor): Learned embedding written at the start of every image span.
        image_end (torch.Tensor): Learned embedding written at its end.
        image_newline (torch.Tensor): Learned embedding written at the end of every image row.
    """

    features: torch.Tensor
    image_start: torch.Tensor
    image_end: torch.Tensor
    image_newline: torch.Tensor


def _linked(embedded: torch.Tensor, images: ImageEmbeddings) -> torch.Tensor:
    """``embedded`` with every tensor of the vision side added as a zero.

    A row, or the stretch of one a rank holds under sequence parallelism, may read none of them. The zero keeps them in
    the graph all the same, so that the backward pass of the vision side runs wherever its parameters are, on every
    rank alike.
    """
    added = (
        images.features[:1].sum()
        + images.image_start[:1].sum()
        + images.image_end[:1].sum()
        + images.image_newline[:1].sum()
    )
    return embedded + added * 0.0


def _align_export_config(raw: dict, weight_map: Mapping[str, str]) -> None:
    text = raw.get("text_config", raw)
    # Released FP8/FP4 weights have a sibling .scale, XTuner FP8 uses
    # .weight_scale_inv. A decoded BF16 export carries neither.
    quantized = any(
        (key.endswith(".scale") and key.removesuffix(".scale") + ".weight" in weight_map)
        or (key.endswith("_scale_inv") and key.removesuffix("_scale_inv") in weight_map)
        for key in weight_map
    )
    if not quantized:
        raw.pop("quantization_config", None)
        text.pop("quantization_config", None)

    stages = {int(match[1]) for key in weight_map if (match := re.match(r"^mtp\.(\d+)\.", key))}
    if stages != set(range(len(stages))):
        raise ValueError("Exported DSpark stages must be contiguous starting at mtp.0")
    if stages or "num_nextn_predict_layers" in text:
        text["num_nextn_predict_layers"] = len(stages)
    if not stages:
        for field in list(text):
            if field.startswith("dspark_"):
                del text[field]


class DeepseekV41(MoE):
    """DeepSeek-V4.1-Flash text backbone with optional native DSpark drafter
    (``mtp.*``)."""

    # The layer constructor takes the mHC and Engram configurations on top of the generic MoE
    # decoder-layer arguments, so `build_layers` below is overridden rather than reused.
    moe_decoder_layer_cls = DeepseekV41DecoderLayer  # type: ignore[assignment]

    config: "DeepseekV41Config"
    # Annotation on purpose, no class-level default: `nn.Module` keeps submodules outside the
    # instance `__dict__`, so a class attribute of the same name would shadow the registered
    # submodule and silently disable Engram or DSpark.
    engram_hash: EngramNgramHash | None
    mtp: nn.ModuleList | None
    # The mesh the Engram tables are split over, set once by `_shard_engram_tables`.
    engram_mesh: DeviceMesh | None
    engram_tables_split: bool
    # What the vision side made of the images of the row `forward` runs on; `_decoder_stack` reads
    # it and clears it. Same reason as `engram_hash` for having no class-level default.
    images: ImageEmbeddings | None

    def __init__(self, config: "DeepseekV41Config") -> None:
        super().__init__(config)
        self.images: ImageEmbeddings | None = None
        if config.reference_numerics:
            from functools import partial

            from xtuner.v1.module.decoder_layer.deepseek_v41 import reference
            from xtuner.v1.module.rms_norm import RMSNorm

            if config.moe_act_fn_cfg.act_type != "clamped_swiglu_fp32" or config.router_compute_dtype != "float32":
                raise ValueError("reference_numerics requires clamped_swiglu_fp32 and FP32 routing")
            # MoEActFnConfig 已校验 clamped_swiglu_fp32 必须提供限幅值。
            clip_limit = config.moe_act_fn_cfg.clip_limit
            assert clip_limit is not None
            if config.hc.projection_block_size or config.router_projection_block_size:
                raise ValueError("reference_numerics uses the aligned row width instead of fixed projection blocks")
            for module in self.modules():
                if isinstance(module, RMSNorm) and not module.zero_centered:
                    module.rms_norm_fn = reference.rms_norm
                if isinstance(module, DeepseekV41DecoderLayer):
                    module.experts.moe_act = partial(reference.swiglu, limit=clip_limit)
                    module.dispatcher.sum_in_expert_order = True
                    # 主干和 DSpark 共享相同的舍入路径。SiLU 的微小差异也可能跨过 BF16 舍入边界。
                    if module.shared_experts is not None:
                        module.shared_experts.act_fn = partial(reference.shared_swiglu, limit=config.swiglu_limit)

    # The overloads of the base class, with the images of the row.
    @overload  # type: ignore
    def __call__(  # type: ignore
        self,
        seq_ctx: SequenceContext,
        loss_ctx: MoELossContextDict | None,
        return_router_logits: bool = False,
        *,
        images: ImageEmbeddings | None = None,
    ) -> MoEModelOutputs: ...

    @overload  # type: ignore
    def __call__(  # type: ignore
        self,
        seq_ctx: list[SequenceContext],
        loss_ctx: list[MoELossContextDict],
        return_router_logits: bool = False,
    ) -> MoEModelOutputs: ...

    __call__ = nn.Module.__call__

    def forward(
        self,
        seq_ctx: list[SequenceContext] | SequenceContext,
        loss_ctx: list[MoELossContextDict] | MoELossContextDict | None,
        return_router_logits: bool = False,
        *,
        images: ImageEmbeddings | None = None,
    ) -> MoEModelOutputs:
        """Run the text backbone on one packed row, with the images of the row.

        Args:
            seq_ctx (list[SequenceContext] | SequenceContext): The packed row. With ``images``,
                ``mm_token_type_ids`` tells the image spans apart: every token inside one carries
                the image token ID.
            loss_ctx (list[MoELossContextDict] | MoELossContextDict | None): What the losses of the
                row read.
            return_router_logits (bool): Also return the router logits of every layer.
            images (ImageEmbeddings | None): What the vision side made of the images of the row. A
                row with images needs it when ``vision_enabled`` is on. A row without images may
                pass the embeddings of a dummy image, to keep the vision side in the backward pass.

        Returns:
            MoEModelOutputs: The outputs of :class:`~xtuner.v1.model.moe.moe.MoE`.
        """
        self.images = images
        return super().forward(seq_ctx, loss_ctx, return_router_logits)

    @override
    @torch.no_grad()
    def init_weights(self) -> None:
        super().init_weights()
        # The bias of the image tokens comes from the checkpoint; from scratch it starts at zero,
        # like the bias of the text.
        for module in self.modules():
            if isinstance(module, NoAuxRouter) and hasattr(module, "e_score_correction_bias_vl"):
                module.e_score_correction_bias_vl.zero_()

    @property
    def _dspark_training_enabled(self) -> bool:
        dspark = self.config.dspark
        return (
            self.mtp is not None
            and dspark is not None
            and not dspark.frozen
            and dspark.loss_scaling_factor > 0
            and (dspark.ce_loss_alpha > 0 or dspark.l1_loss_alpha > 0 or dspark.confidence_head_alpha > 0)
        )

    @property
    @override
    def default_compile_cfg(self) -> dict[str, TorchCompileOption]:
        # The reference path runs eagerly; compiled regions are validated one by one later.
        return {}

    @override
    def _configure_model_specific_layers(self) -> None:
        self.engram_mesh = None
        self.engram_tables_split = False
        engram = self.config.engram
        self.engram_hash = None
        if engram is not None and any(layer_idx < self.config.num_hidden_layers for layer_idx in engram.layer_ids):
            token_map, _ = load_token_map(engram)
            self.engram_hash = EngramNgramHash(engram, token_map)
        self.mtp = self._build_dspark_stages(self.config) if self.config.dspark is not None else None
        if self.config.freeze_backbone:
            for backbone_module in (self.embed_tokens, self.layers, self.norm, self.lm_head):
                backbone_module.requires_grad_(False)
        if self.mtp is not None and not self._dspark_training_enabled:
            self.mtp.requires_grad_(False)

    def _build_dspark_stages(self, config: "DeepseekV41Config") -> nn.ModuleList:
        dspark = config.dspark
        assert dspark is not None
        stages = nn.ModuleList()
        for stage_idx in range(dspark.num_layers):
            stage = DeepseekV41MTPStage(
                stage_idx=stage_idx,
                dspark_cfg=dspark,
                vocab_size=config.vocab_size,
                hidden_size=config.hidden_size,
                intermediate_size=config.intermediate_size,
                moe_intermediate_size=config.moe_intermediate_size,
                mlp_bias=config.mlp_bias,
                gate_bias=config.gate_bias,
                moe_bias=config.moe_bias,
                hidden_act=config.hidden_act,
                swiglu_limit=config.swiglu_limit,
                act_in_fp32=True,
                router_weight_in_activation=True,
                rms_norm_eps=config.rms_norm_eps,
                rms_norm_type=config.rms_norm_type,
                num_experts_per_tok=dspark.num_experts_per_tok,
                n_routed_experts=dspark.n_routed_experts,
                n_shared_experts=config.n_shared_experts,
                with_shared_expert_gate=config.with_shared_expert_gate,
                hidden_factor=config.hidden_factor,
                layer_type="full_attention",
                attention_config=config.attention,
                rope_scaling_cfg=config.rope_scaling_cfg,
                generate_config=config.generate_config,
                router_config=config.router.model_copy(update={"vision_bias": config.vision_enabled}),
                router_compute_dtype=config.router_compute_dtype,
                router_projection_block_size=config.router_projection_block_size,
                moe_act_fn_cfg=config.moe_act_fn_cfg,
                float8_cfg=config.float8_cfg,
                layer_idx=config.num_hidden_layers + stage_idx,
                dispatcher=config.dispatcher,
                ep_mesh=self.ep_mesh,
                expert_tp_mesh=self.expert_tp_mesh,
                ep_tp_mesh=self.ep_tp_mesh,
                hc_cfg=config.hc,
                reference_numerics=config.reference_numerics,
                initializer_range=config.initializer_range,
            )
            if config.freeze_routers:
                gate = cast(nn.Module, stage.gate)
                gate.requires_grad_(False)
                gate.eval()
            stages.append(stage)
        return stages

    @override
    def build_layers(self, config: "DeepseekV41Config") -> nn.ModuleDict:  # type: ignore[override]
        layers = nn.ModuleDict()
        # A backbone that reads images routes their tokens with a bias of their own.
        router_config = config.router.model_copy(update={"vision_bias": config.vision_enabled})
        for layer_idx in range(config.num_hidden_layers):
            layer = self.moe_decoder_layer_cls(
                hidden_size=config.hidden_size,
                intermediate_size=config.intermediate_size,
                moe_intermediate_size=config.moe_intermediate_size,
                mlp_bias=config.mlp_bias,
                gate_bias=config.gate_bias,
                moe_bias=config.moe_bias,
                hidden_act=config.hidden_act,
                swiglu_limit=config.swiglu_limit,
                act_in_fp32=True,
                router_weight_in_activation=True,
                rms_norm_eps=config.rms_norm_eps,
                rms_norm_type=config.rms_norm_type,
                num_experts_per_tok=config.num_experts_per_tok,
                n_routed_experts=config.n_routed_experts,
                n_shared_experts=config.n_shared_experts,
                with_shared_expert_gate=config.with_shared_expert_gate,
                hidden_factor=config.hidden_factor,
                layer_type="full_attention",
                attention_config=config.attention,
                rope_scaling_cfg=config.rope_scaling_cfg,
                generate_config=config.generate_config,
                router_config=router_config,
                router_compute_dtype=config.router_compute_dtype,
                router_projection_block_size=config.router_projection_block_size,
                moe_act_fn_cfg=config.moe_act_fn_cfg,
                float8_cfg=config.float8_cfg,
                layer_idx=layer_idx,
                dispatcher=config.dispatcher,
                ep_mesh=self.ep_mesh,
                expert_tp_mesh=self.expert_tp_mesh,
                ep_tp_mesh=self.ep_tp_mesh,
                hc_cfg=config.hc,
                reference_numerics=config.reference_numerics,
                engram_cfg=config.engram,
                initializer_range=config.initializer_range,
            )
            if config.freeze_routers:
                gate = cast(nn.Module, layer.gate)
                gate.requires_grad_(False)
                gate.eval()
            if config.freeze_engram_tables and layer.engram is not None:
                layer.engram.embed.requires_grad_(False)
            layers[str(layer_idx)] = layer
        layers.__class__.__repr__ = module_dict_repr  # type: ignore[method-assign]
        return layers

    def _compression_alignment(self) -> int:
        """The alignment of a packed row: the least common multiple of the compression ratios."""
        ratios = [ratio for ratio in self.config.attention.compress_ratios[: self.config.num_hidden_layers] if ratio]
        return math.lcm(*ratios)

    def _row_state(self, seq_ctx: SequenceContext, row: AlignedRow | None) -> CSA2State:
        """Build the per-forward state of the row the stack runs on, including
        the Engram hash rows.

        Args:
            seq_ctx (SequenceContext): Context of the caller's row.
            row (AlignedRow | None): The aligned row the stack runs on, if it was re-laid out.

        Returns:
            CSA2State: Token validity, document IDs, document offsets, the mask of the image spans
            and the Engram hash rows.
        """
        if row is None:
            state, input_ids = initial_state(seq_ctx), seq_ctx.input_ids
        else:
            state, input_ids = row.state, row.context.input_ids
        image_mask = self._image_mask(seq_ctx.mm_token_type_ids)
        if image_mask is not None and row is not None:
            image_mask = row.gather(image_mask)
        if self.engram_hash is None:
            return replace(state, image_mask=image_mask)
        assert state.token_valid is not None and input_ids is not None
        # A token of an image is no token of an n-gram: it breaks the n-grams and gets no Engram.
        token_mask = state.token_valid if image_mask is None else state.token_valid & ~image_mask
        hash_ids = self.engram_hash(input_ids, token_mask=token_mask, sequence_ids=state.seq_ids)
        return replace(state, engram_hash_ids=hash_ids, image_mask=image_mask)

    def _shard_row_state(self, seq_ctx: SequenceContext, shard: ShardAlignedRow) -> CSA2State:
        """Build the state of the aligned row for a rank that holds a stretch
        of it.

        Every rank derives the validity and the document IDs of the whole row, and its Engram hash
        rows, from what the split kept of the row: the hash of a token looks back at the tokens
        before it, across the start of the stretch.

        Args:
            seq_ctx (SequenceContext): Context of the caller's shard.
            shard (ShardAlignedRow): The rank's stretch of the aligned row.

        Returns:
            CSA2State: Validity and document IDs of the stretch; the document offsets, the validity,
            the document IDs and the mask of the image spans of the whole row; the Engram hash rows
            of the stretch; and the maps of the stretches.
        """
        maps, raw_input_ids = shard.maps, seq_ctx.raw_input_ids
        assert raw_input_ids is not None
        mask = torch.ones(raw_input_ids.shape[-1], dtype=torch.bool, device=raw_input_ids.device)
        mask[raw_input_ids.shape[-1] - shard.num_padding :] = False
        kept = maps.source >= 0
        source = maps.source.clamp_min(0)
        token_valid = torch.where(kept, mask[source], False)
        seq_ids = document_ids(maps.offsets, maps.length, token_valid)
        stretch = slice(shard.start, shard.start + shard.length)
        raw_mm_token_type_ids = seq_ctx.raw_mm_token_type_ids
        image_mask = self._image_mask(raw_mm_token_type_ids)
        if image_mask is not None:
            image_mask = torch.where(kept, image_mask[0, source], False)
        hash_ids = None
        if self.engram_hash is not None:
            ids = torch.where(kept, raw_input_ids[0, source], 0)
            token_mask = token_valid if image_mask is None else token_valid & ~image_mask
            hash_ids = self.engram_hash(ids, token_mask=token_mask, sequence_ids=seq_ids)[:, stretch]
        return CSA2State(
            token_valid=token_valid[:, stretch],
            seq_ids=seq_ids[:, stretch],
            image_mask=None if image_mask is None else image_mask[:, stretch],
            doc_offsets=maps.offsets,
            engram_hash_ids=hash_ids,
            row_token_valid=token_valid,
            row_seq_ids=seq_ids,
            query_start=shard.start,
            shard=shard,
        )

    def _image_mask(self, mm_token_type_ids: torch.Tensor | None) -> torch.Tensor | None:
        """Tell the tokens inside image spans apart, for a backbone that reads
        images.

        Args:
            mm_token_type_ids (torch.Tensor | None): Token types of a row, ``[1, sequence]``: zero
                at text and at the tokens of the row that are padding.

        Returns:
            torch.Tensor | None: ``None`` when images are off or the row carries no token types;
            otherwise a bool tensor of the same shape, ``True`` at the tokens inside image spans.
        """
        if mm_token_type_ids is None or not self.config.vision_enabled:
            return None
        return mm_token_type_ids > TEXT

    def _merge_images(
        self, hidden_states: torch.Tensor, seq_ctx: SequenceContext, images: ImageEmbeddings
    ) -> torch.Tensor:
        """Write what the vision side made of the images over the embeddings of
        the image spans.

        Args:
            hidden_states (torch.Tensor): Embeddings of the tokens of the caller's row, ``[1,
                sequence, hidden_size]``.
            seq_ctx (SequenceContext): Context of the caller's row. Under sequence parallelism it
                is the rank's shard: the tokens of its image spans are the same tokens as in the
                whole row, at the same positions.
            images (ImageEmbeddings): Features of the image tokens of the whole row, and the
                embeddings of the span markers.

        Returns:
            torch.Tensor: The embeddings of the row with every image span filled in, the vision side
            added as a zero (see :func:`_linked`). A row without token types has no image span: its
            embeddings come back as they are, linked all the same.
        """
        types, raw_types = seq_ctx.mm_token_type_ids, seq_ctx.raw_mm_token_type_ids
        if types is None or raw_types is None:
            return _linked(hidden_states, images)
        types, raw_types = types[0], raw_types[0]
        embedded = hidden_states[0]
        # Where the tokens of this row (this shard) sit among the image tokens of the whole row.
        whole_image = torch.nonzero(raw_types == IMAGE).flatten()
        image_index = torch.zeros(raw_types.shape, dtype=torch.long, device=raw_types.device)
        image_index[whole_image] = torch.arange(whole_image.numel(), device=raw_types.device)
        local_image = torch.nonzero(types == IMAGE).flatten()
        embedded = embedded.index_copy(0, local_image, images.features[image_index[local_image + seq_ctx.shard_start]])
        delimiters = (
            (IMAGE_START, images.image_start),
            (IMAGE_NEW_LINE, images.image_newline),
            (IMAGE_END, images.image_end),
        )
        for marker, embedding in delimiters:
            embedded[types == marker] = embedding.to(embedded.dtype)
        return _linked(embedded, images).unsqueeze(0)

    @override
    def _decoder_stack(
        self,
        *,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        seq_ctx: SequenceContext,
        output: dict,
        keep_router: bool,
        balancing_ctx: BalancingLossContext | None,
        z_ctx: ZLossContext | None,
        nonpad_indices: torch.Tensor,
        non_pad_token: int,
        num_tokens_global: torch.Tensor | None,
        z_world_size: int,
    ) -> torch.Tensor:
        images, self.images = self.images, None
        if images is not None:
            if not self.config.vision_enabled:
                raise ValueError("vision_enabled is off: the text backbone takes no images")
            # The images go in where the embedding of the row is, before the row is re-laid out.
            hidden_states = self._merge_images(hidden_states, seq_ctx, images)
        elif self.config.vision_enabled and seq_ctx.mm_token_type_ids is not None:
            if bool((seq_ctx.mm_token_type_ids > TEXT).any()):
                raise ValueError("A row with image spans needs what the vision side made of the images (`images`)")
        hc_mult = self.config.hc.hc_mult
        streams = (
            hidden_states.unsqueeze(-2)
            .expand(*hidden_states.shape[:-1], hc_mult, hidden_states.shape[-1])
            .contiguous()
        )
        dspark = self.config.dspark if self.mtp is not None else None
        capture_target = dspark is not None and output.get("_capture_dspark_target", False)
        target_layer_set = set(dspark.target_layer_ids) if (capture_target and dspark is not None) else set()
        detach_target = dspark.detach_target_features if dspark is not None else True
        captured_dspark: dict[int, torch.Tensor] = {}
        if capture_target and -1 in target_layer_set:
            captured_dspark[-1] = (streams.detach() if detach_target else streams).mean(dim=-2)

        # The stack runs on the aligned row; only what leaves it goes back to the caller's row. Under
        # sequence parallelism every rank runs on its stretch of that row and the layers gather what
        # the ranks share.
        row, shard = None, None
        sp_mesh = seq_ctx.sequence_parallel_mesh
        if sp_mesh is not None and sp_mesh.size() > 1:
            shard = shard_aligned_row(seq_ctx, self._compression_alignment(), sp_mesh)
        else:
            row = compression_aligned_row(seq_ctx, self._compression_alignment())
        previous: DeepseekV41DecoderLayerOutput = cast(
            DeepseekV41DecoderLayerOutput,
            {
                "pre_mix": None,
                "csa2_state": self._shard_row_state(seq_ctx, shard) if shard else self._row_state(seq_ctx, row),
                "dspark_feature": None,
            },
        )
        if shard is not None:
            streams = shard.gather(streams)
            seq_ctx = shard.context(seq_ctx)
            nonpad_indices = shard.aligned_positions(nonpad_indices)
        elif row is not None:
            streams = row.gather(streams)
            seq_ctx = row.context
            nonpad_indices = row.aligned_positions(nonpad_indices)
        pre_mix = None
        for idx, decoder_layer in self.layers.items():
            layer_idx_int = int(idx)
            layer_results = cast(
                DeepseekV41DecoderLayerOutput,
                self._call_decoder_layer(
                    decoder_layer=decoder_layer,
                    layer_idx=layer_idx_int,
                    hidden_states=streams,
                    position_embeddings=position_embeddings,
                    seq_ctx=seq_ctx,
                    previous_layer_results=previous,
                    capture_dspark_feature=layer_idx_int in target_layer_set,
                    detach_dspark_feature=detach_target,
                ),
            )
            previous = layer_results
            streams = layer_results["hidden_states"]
            pre_mix = layer_results["pre_mix"]
            if layer_idx_int in target_layer_set:
                feature = layer_results.get("dspark_feature")
                assert feature is not None
                if shard is not None:
                    feature = shard.restore(feature)
                elif row is not None:
                    feature = row.restore(feature)
                captured_dspark[layer_idx_int] = feature
            if keep_router:
                router_logits, router_weights = layer_results["router_logits"], layer_results["router_weights"]
                layout = shard if shard is not None else row
                if layout is not None:
                    router_logits, router_weights = (
                        layout.restore_tokens(router_logits),
                        layout.restore_tokens(router_weights),
                    )
                output["router_logits"][f"layer{idx}"] = self._maybe_offload_router(router_logits)
                output["router_weights"][f"layer{idx}"] = self._maybe_offload_router(router_weights)
            streams = self.aux_loss.accumulate(
                selected_router_weights=layer_results["router_weights"]
                .index_select(0, nonpad_indices)
                .contiguous()
                .float(),
                selected_router_logits=layer_results["router_logits"]
                .index_select(0, nonpad_indices)
                .contiguous()
                .float(),
                selected_experts=layer_results["router_topk_ids"].index_select(0, nonpad_indices).contiguous(),
                hidden_states=streams,
                balancing_ctx=balancing_ctx,
                z_ctx=z_ctx,
                num_tokens_local=non_pad_token,
                num_tokens_global=num_tokens_global,
                world_size=z_world_size,
            )
        # The final norm reads one stream: collapse with the last site's pre.
        assert pre_mix is not None
        hidden_states = hc_collapse(streams, pre_mix)
        if capture_target and dspark is not None:
            output["_dspark_target_hidden_states"] = torch.cat(
                [captured_dspark[layer_id] for layer_id in dspark.target_layer_ids],
                dim=-1,
            )
        if shard is not None:
            return shard.restore(hidden_states)
        return hidden_states if row is None else row.restore(hidden_states)

    @override
    def _micro_batch_decoder_stack(self, **kwargs) -> list[torch.Tensor]:
        raise NotImplementedError("DeepSeek-V4.1 does not support intra-layer micro-batches yet")

    @override
    def _call_decoder_layer(
        self,
        *,
        decoder_layer: nn.Module,
        layer_idx: int,
        hidden_states: torch.Tensor | list[torch.Tensor],
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | list[tuple[torch.Tensor, torch.Tensor]],
        seq_ctx: SequenceContext | list[SequenceContext],
        previous_layer_results,
        capture_dspark_feature: bool = False,
        detach_dspark_feature: bool = True,
    ) -> DeepseekV41DecoderLayerOutput:
        """Hand the previous site's ``pre`` and the CSA² state to one decoder
        layer."""
        if isinstance(hidden_states, list):
            raise NotImplementedError("DeepSeek-V4.1 does not support intra-layer micro-batches yet")
        assert isinstance(seq_ctx, SequenceContext)
        previous = cast(DeepseekV41DecoderLayerOutput, previous_layer_results)
        offload_tensors = [hidden_states] if int(os.getenv("XTUNER_ACTIVATION_OFFLOAD", "0")) == 1 else []
        offload_block_idx = sum(
            self.config.first_k_dense_replace <= int(previous_idx) < layer_idx for previous_idx in self.layers
        )
        with self._saved_tensors_offload_ctx(offload_block_idx, offload_tensors):
            layer = cast(DeepseekV41DecoderLayer, decoder_layer)
            return layer(
                hidden_states,
                position_embeddings=position_embeddings,
                seq_ctx=seq_ctx,
                pre_mix=previous["pre_mix"],
                csa2_state=previous["csa2_state"],
                capture_dspark_feature=capture_dspark_feature,
                detach_dspark_feature=detach_dspark_feature,
            )

    @override
    def build_loss_ctx_batch(  # type: ignore[override]
        self,
        data_batch: list["ColateItem"],
        sp_mesh: DeviceMesh | None = None,
    ) -> list[MoELossContextDict]:  # type: ignore[override]
        res = super().build_loss_ctx_batch(data_batch, sp_mesh)
        if not self._dspark_training_enabled:
            for loss_ctx_dict in res:
                loss_ctx_dict["dspark"] = None
            return res

        assert self.config.dspark is not None
        _data_batch: list[dict] = data_batch  # type: ignore[assignment]
        cu_seq_lens_list = [data["seq_ctx"].cu_seq_lens_k for data in data_batch]
        dspark_loss_cfg = DeepseekV41DSparkLossConfig(
            ignore_idx=self.config.lm_loss_cfg.ignore_idx,
            dspark=self.config.dspark,
            reference_numerics=self.config.reference_numerics,
        )
        model_device = next(self.parameters()).device
        first_ctx = dspark_loss_cfg.build(data=_data_batch[0], sp_mesh=sp_mesh, device=model_device)
        if first_ctx is not None:
            raw_contexts = [first_ctx] + [
                dspark_loss_cfg.build(data=d, sp_mesh=sp_mesh, device=model_device) for d in _data_batch[1:]
            ]
            dspark_ctx_list = DeepseekV41DSparkLossContext.build_batches(
                cast(list[DeepseekV41DSparkLossContext], raw_contexts),
                cu_seq_lens_list=cu_seq_lens_list,
                sp_mesh=sp_mesh,
            )
            for idx, dspark_ctx in enumerate(dspark_ctx_list):
                res[idx]["dspark"] = dspark_ctx
        else:
            for loss_ctx_dict in res:
                loss_ctx_dict["dspark"] = None
        return res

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
        """Run the 3-stage cache-free DSpark backbone ``mtp.0`` ..

        ``mtp.{N-1}``.
        """
        if self.mtp is None or self.config.dspark is None:
            raise RuntimeError("DeepSeek-V4.1 DSpark stages are not built; set config.dspark first")
        dspark = self.config.dspark
        return run_dspark_stages(
            self.mtp,
            noise_embeddings,
            target_hidden_states,
            hc_mult=self.config.hc.hc_mult,
            position_ids=position_ids,
            attention_mask=attention_mask,
            previous_token_ids=previous_token_ids,
            enable_confidence_head=dspark.enable_confidence_head
            if enable_confidence_head is None
            else enable_confidence_head,
            confidence_head_stop_gradient=dspark.confidence_head_stop_gradient
            if confidence_head_stop_gradient is None
            else confidence_head_stop_gradient,
            keep_router=keep_router,
        )

    def forward_dspark(
        self,
        input_ids: torch.Tensor,
        target_hidden_states: torch.Tensor,
        loss_mask: torch.Tensor,
        *,
        target_last_hidden_states: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        seq_lens: torch.Tensor | None = None,
        doc_remaining: torch.Tensor | None = None,
        anchor_positions: torch.Tensor | None = None,
        block_keep_mask: torch.Tensor | None = None,
    ) -> DeepseekV41DSparkForwardOutput:
        """Standalone DSpark forward aligned with AutoModel's
        ``DeepseekV41DSparkModel.forward``."""
        if self.mtp is None or self.config.dspark is None:
            raise RuntimeError("DeepSeek-V4.1 DSpark stages are not built; set config.dspark first")
        dspark = self.config.dspark
        batch, sequence = input_ids.shape
        if target_hidden_states.shape[:2] != (batch, sequence):
            raise ValueError("target_hidden_states must match input_ids [batch, sequence]")
        packed = seq_lens is not None
        if anchor_positions is None:
            generator: torch.Generator | None = None
            if dspark.anchor_seed is not None:
                generator = torch.Generator(device=input_ids.device)
                generator.manual_seed(int(dspark.anchor_seed))
            anchor_positions, block_keep_mask = sample_anchor_positions(
                seq_len=sequence,
                loss_mask=loss_mask,
                num_anchors=dspark.num_anchors,
                device=input_ids.device,
                doc_remaining=doc_remaining if packed else None,
                generator=generator,
            )
        elif block_keep_mask is None:
            block_keep_mask = torch.ones_like(anchor_positions, dtype=torch.bool)

        num_blocks = anchor_positions.shape[1]
        block_size = dspark.block_size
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
        noise_embeddings = create_noise_embed(
            self.embed_tokens,
            input_ids,
            anchor_positions,
            block_keep_mask,
            mask_token_id=dspark.noise_token_id,
            block_size=block_size,
            detach_embed=dspark.detach_embed_and_head,
        )
        full_position_ids = build_dspark_position_ids(
            anchor_positions,
            sequence,
            block_size,
            position_ids if packed else None,
        )
        doc_ids = context_doc_ids(seq_lens, sequence, input_ids.device) if packed and seq_lens is not None else None
        attention_mask = build_dspark_attention_mask(
            anchor_positions,
            block_keep_mask,
            context_sequence=sequence,
            block_size=block_size,
            sliding_window=self.config.attention.sliding_window,
            dtype=noise_embeddings.dtype,
            context_doc_ids_tensor=doc_ids,
        )
        target_in = target_hidden_states.detach() if dspark.detach_target_features else target_hidden_states
        backbone_out = self.forward_dspark_backbone(
            noise_embeddings,
            target_in,
            position_ids=full_position_ids,
            attention_mask=attention_mask,
            previous_token_ids=previous_token_ids.reshape(batch, -1),
        )
        normalized = backbone_out.normalized_hidden_states.reshape(batch, num_blocks, block_size, -1)
        eval_mask = build_eval_mask(
            seq_len=sequence,
            loss_mask=loss_mask,
            label_indices=label_indices,
            safe_label_indices=safe_label_indices,
            block_keep_mask=block_keep_mask,
            doc_remaining=doc_remaining if packed else None,
            anchor_positions=anchor_positions if packed else None,
        )

        lm_head_weight = (
            self.lm_head.weight.to_local() if isinstance(self.lm_head.weight, DTensor) else self.lm_head.weight
        )
        draft_head_weight = lm_head_weight.detach() if dspark.detach_embed_and_head else lm_head_weight
        with torch.autocast(device_type=normalized.device.type, enabled=False):
            base_logits = F.linear(normalized.float(), draft_head_weight.float())
            if backbone_out.transition_logits is None:
                raise RuntimeError("The final DSpark stage did not produce Markov transition logits")
            transition_logits = backbone_out.transition_logits.reshape(batch, num_blocks, block_size, -1)
            draft_logits = base_logits + transition_logits.float()

            aligned_target_logits = None
            if target_last_hidden_states is not None:
                if target_last_hidden_states.shape[:2] != (batch, sequence):
                    raise ValueError("target_last_hidden_states must match input_ids [batch, sequence]")
                target_pred_indices = (safe_label_indices - 1).clamp(min=0)
                aligned_hidden = torch.gather(
                    target_last_hidden_states.unsqueeze(1).expand(-1, num_blocks, -1, -1),
                    2,
                    target_pred_indices.unsqueeze(-1).expand(-1, -1, -1, target_last_hidden_states.shape[-1]),
                )
                with torch.no_grad():
                    aligned_target_logits = F.linear(aligned_hidden.detach().float(), lm_head_weight.detach().float())

        confidence_pred = (
            backbone_out.confidence_pred.reshape(batch, num_blocks, block_size)
            if backbone_out.confidence_pred is not None
            else None
        )
        return DeepseekV41DSparkForwardOutput(
            draft_logits=draft_logits,
            target_ids=target_ids,
            eval_mask=eval_mask,
            block_keep_mask=block_keep_mask,
            confidence_pred=confidence_pred,
            aligned_target_logits=aligned_target_logits,
        )

    def _forward_dspark_training(
        self,
        *,
        target_hidden_states: torch.Tensor,
        target_last_hidden_states: torch.Tensor,
        dspark_loss_ctx: DeepseekV41DSparkLossContext,
        sp_mesh: DeviceMesh | None,
        keep_router: bool,
        output: dict,
    ) -> tuple[torch.Tensor, ModelForwardExtraLogInfo]:
        assert self.mtp is not None and self.config.dspark is not None
        dspark = self.config.dspark
        kwargs = dspark_loss_ctx.loss_kwargs
        batch, full_seq_len = kwargs.input_ids.shape
        num_blocks = kwargs.anchor_positions.shape[1]
        block_size = dspark.block_size

        target_features = target_hidden_states.detach() if dspark.detach_target_features else target_hidden_states
        full_target_features = gather_sp_sequence(target_features, sp_mesh, full_seq_len)

        aligned_target_hidden: torch.Tensor | None = None
        if dspark.l1_loss_alpha > 0 or dspark.enable_confidence_head:
            with torch.no_grad():
                full_target_last = gather_sp_sequence(target_last_hidden_states.detach(), sp_mesh, full_seq_len)
                target_pred_indices = (kwargs.safe_label_indices - 1).clamp(min=0)
                aligned_target_hidden = torch.gather(
                    full_target_last.unsqueeze(1).expand(-1, num_blocks, -1, -1),
                    2,
                    target_pred_indices.unsqueeze(-1).expand(-1, -1, -1, full_target_last.shape[-1]),
                )

        noise_embeddings = create_noise_embed(
            self.embed_tokens,
            kwargs.input_ids,
            kwargs.anchor_positions,
            kwargs.block_keep_mask,
            mask_token_id=dspark.noise_token_id,
            block_size=block_size,
            detach_embed=dspark.detach_embed_and_head,
        )
        full_position_ids = build_dspark_position_ids(
            kwargs.anchor_positions,
            full_seq_len,
            block_size,
            kwargs.position_ids,
        )
        attention_mask = build_dspark_attention_mask(
            kwargs.anchor_positions,
            kwargs.block_keep_mask,
            context_sequence=full_seq_len,
            block_size=block_size,
            sliding_window=self.config.attention.sliding_window,
            dtype=noise_embeddings.dtype,
            context_doc_ids_tensor=kwargs.doc_ids,
        )
        backbone_out = self.forward_dspark_backbone(
            noise_embeddings,
            full_target_features,
            position_ids=full_position_ids,
            attention_mask=attention_mask,
            previous_token_ids=kwargs.previous_token_ids.reshape(batch, -1),
            keep_router=keep_router,
        )
        if keep_router and backbone_out.router_logits is not None and backbone_out.router_weights is not None:
            for layer_key, r_logits in backbone_out.router_logits.items():
                output["router_logits"][layer_key] = self._maybe_offload_router(r_logits)
            for layer_key, r_weights in backbone_out.router_weights.items():
                output["router_weights"][layer_key] = self._maybe_offload_router(r_weights)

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
        dspark_loss, (_, dspark_extra) = self.lm_head(head_inputs, dspark_loss_ctx)  # type: ignore[arg-type]
        return cast(torch.Tensor, dspark_loss), cast(ModelForwardExtraLogInfo, dspark_extra)

    @override
    def _forward(
        self,
        seq_ctx: SequenceContext,
        loss_ctx: MoELossContextDict | None,
        return_router_logits: bool = False,
    ) -> MoEModelOutputs:
        dspark_ctx = (
            cast("DeepseekV41DSparkLossContext | None", loss_ctx.get("dspark")) if loss_ctx is not None else None
        )
        run_dspark = self._dspark_training_enabled and dspark_ctx is not None
        if not run_dspark and not self.config.freeze_backbone:
            return super()._forward(seq_ctx, loss_ctx, return_router_logits=return_router_logits)

        input_ids = seq_ctx.input_ids
        position_ids = seq_ctx.position_ids
        assert position_ids is not None

        backbone_trainable = any(
            p.requires_grad for m in (self.embed_tokens, self.layers, self.norm, self.lm_head) for p in m.parameters()
        )
        if not backbone_trainable and seq_ctx.inputs_embeds is not None and seq_ctx.inputs_embeds.requires_grad:
            backbone_trainable = True
        # The image features enter inside the decoder stack. A frozen text model still has to
        # propagate the language loss to a trainable vision tower or projector.
        if self.images is not None and any(t.requires_grad for t in self.images):
            backbone_trainable = True
        backbone_grad_ctx = contextlib.nullcontext() if backbone_trainable else torch.no_grad()

        output: dict = {"_capture_dspark_target": run_dspark}
        if self.config.return_hidden_states:
            output["hidden_states"] = []
        keep_router = self.config.return_router_results or return_router_logits
        if keep_router:
            output["router_logits"] = {}
            output["router_weights"] = {}
        else:
            output["router_logits"] = None
            output["router_weights"] = None

        self._mark_dynamic(seq_ctx)
        balancing_ctx, z_ctx = self._extract_aux_loss_ctx(loss_ctx)
        balancing_ctx = cast(BalancingLossContext | None, balancing_ctx)
        z_ctx = cast(ZLossContext | None, z_ctx)
        nonpad_indices = torch.nonzero(seq_ctx.mask, as_tuple=True)[1]
        non_pad_token = nonpad_indices.numel()
        num_tokens_global, z_world_size = self._z_loss_dist_token_count(z_ctx, non_pad_token, seq_ctx.mask.device)

        with backbone_grad_ctx:
            if input_ids is not None:
                hidden_states = self.embed_tokens(input_ids)
            else:
                assert seq_ctx.inputs_embeds is not None, "inputs_embeds should not be None when input_ids is None"
                hidden_states = seq_ctx.inputs_embeds.clone()
            position_embeddings = self.rotary_emb(hidden_states, position_ids)
            hidden_states = self._decoder_stack(
                hidden_states=hidden_states,
                position_embeddings=position_embeddings,
                seq_ctx=seq_ctx,
                output=output,
                keep_router=keep_router,
                balancing_ctx=balancing_ctx,
                z_ctx=z_ctx,
                nonpad_indices=nonpad_indices,
                non_pad_token=non_pad_token,
                num_tokens_global=num_tokens_global,
                z_world_size=z_world_size,
            )
            hidden_states = self.norm(hidden_states)
            lm_loss_ctx = loss_ctx["lm"] if loss_ctx is not None else None
            loss, (logits, extra_info) = self.lm_head(hidden_states, lm_loss_ctx)  # type: ignore

        output.pop("_capture_dspark_target", None)
        dspark_target = output.pop("_dspark_target_hidden_states", None)
        output["loss"] = loss
        output["logits"] = logits
        output["extra_info"] = extra_info

        if run_dspark:
            assert dspark_ctx is not None and dspark_target is not None and self.config.dspark is not None
            dspark_loss, dspark_extra_info = self._forward_dspark_training(
                target_hidden_states=dspark_target,
                target_last_hidden_states=hidden_states,
                dspark_loss_ctx=dspark_ctx,
                sp_mesh=seq_ctx.sequence_parallel_mesh,
                keep_router=keep_router,
                output=output,
            )
            output["mtp_loss"] = dspark_loss * self.config.dspark.loss_scaling_factor
            if output["extra_info"] is None:
                output["extra_info"] = dspark_extra_info
            elif isinstance(output["extra_info"], dict):
                output["extra_info"].update(dspark_extra_info)

        split_aux_output = self.aux_loss.finalize(
            balancing_ctx=balancing_ctx,
            z_ctx=z_ctx,
            non_pad_token=non_pad_token,
        )
        balancing_loss, z_loss, tokens_per_expert_global = split_aux_output
        if balancing_loss is not None:
            output["balancing_loss"] = balancing_loss
        if z_loss is not None:
            output["z_loss"] = z_loss
        output["tokens_per_expert_global"] = tokens_per_expert_global

        if keep_router:
            for layer_name, router_logits in output["router_logits"].items():
                output["router_logits"][layer_name] = router_logits.detach().unsqueeze(0)

        return MoEModelOutputs(**output)

    def _engram_tables(self) -> list[EngramTable]:
        """The Engram tables of the built layers."""
        tables = []
        for module in self.layers.values():
            engram = getattr(module, "engram", None)
            if isinstance(engram, DeepseekV41Engram):
                tables.append(engram.embed)
        return tables

    def _shard_engram_tables(self, device: str = DEVICE) -> None:
        """Split every Engram table by rows over the ranks, once.

        Each rank keeps its rows as a ``Shard(0)`` DTensor on a mesh of all the ranks, and the tables
        leave FSDP (see :meth:`_fsdp_ignored_params`). A table that is trained keeps the master dtype
        and is cast row by row on lookup, like the parameters FSDP manages. A table that is not
        trained is stored in the dtype of the forward.

        Args:
            device (str): Device of the mesh the tables are split over.
        """
        if self.engram_tables_split:
            return
        self.engram_tables_split = True
        config = self.config.engram
        tables = self._engram_tables() if config is not None and config.shard_rows else []
        world_size = dist.get_world_size() if dist.is_initialized() else 1
        if not tables or world_size == 1:
            return
        self.engram_mesh = init_device_mesh(
            device, (world_size,), mesh_dim_names=(f"{self.config.mesh_prefix}.engram",)
        )
        frozen_dtype = self.fsdp_config.param_dtype if self.fsdp_config is not None else None
        for table in tables:
            table.shard_rows(self.engram_mesh, dtype=frozen_dtype)
        # The mesh of the tables is the one to keep, not the one built above: in a process that built a
        # model already, torch attaches a DTensor given a mesh of a name that is taken to the mesh of
        # that name, over the same ranks.
        self.engram_mesh = cast(DTensor, tables[0].weight).device_mesh

    def _shard_dspark_stages(
        self,
        mesh: DeviceMesh,
        offload_policy: CPUOffloadPolicy | None,
    ) -> None:
        assert self.mtp is not None and self.fsdp_config is not None
        preserve_rng = self.fsdp_config.checkpoint_preserve_rng_state
        for mtp_idx, stage in enumerate(self.mtp):
            if self._should_recompute(None, mtp_idx=mtp_idx):
                stage = apply_activation_checkpointing(stage, preserve_rng_state=preserve_rng)
                self.mtp[mtp_idx] = stage
            stage_reshard = mtp_idx != len(self.mtp) - 1 and self.fsdp_config.reshard_after_forward
            super()._fully_shard(
                mesh=mesh,
                reshard_after_forward=stage_reshard,
                offload_policy=offload_policy,
                module=stage,
            )
        for prev_stage, next_stage in zip(list(self.mtp)[:-1], list(self.mtp)[1:]):
            prev_stage.set_modules_to_forward_prefetch([next_stage])  # type: ignore[attr-defined]

    @override
    def _should_recompute(self, layer_idx: int | None, mtp_idx: int | None) -> bool:
        if self.config.dspark is None:
            return super()._should_recompute(layer_idx, mtp_idx)
        num_layers = self.config.num_hidden_layers
        mtp_layers = self.config.dspark.num_layers
        recompute_ratio = self.fsdp_config.recompute_ratio if self.fsdp_config is not None else 0.0
        total_layers = num_layers + mtp_layers
        num_recompute_layers = int(total_layers * recompute_ratio)
        if layer_idx is not None:
            global_idx = layer_idx
        else:
            assert mtp_idx is not None, "Either layer_idx or mtp_idx must be provided"
            global_idx = num_layers + mtp_idx
        if global_idx == total_layers - 1:
            return False
        return global_idx < num_recompute_layers

    @override
    def _fully_shard(
        self,
        mesh: DeviceMesh,
        reshard_after_forward: bool,
        offload_policy: CPUOffloadPolicy | None,
        module: nn.Module | None = None,
    ) -> None:
        # The tables have to be split before the first `fully_shard` call reads the layers.
        self._shard_engram_tables()
        if module is None and self.mtp is not None:
            self._shard_dspark_stages(mesh, offload_policy)
        super()._fully_shard(mesh, reshard_after_forward, offload_policy, module)

    @override
    def _fsdp_ignored_params(self, module: nn.Module) -> set[nn.Parameter]:
        """Leave the split Engram tables to the model.

        Each rank reads its own rows through all-to-all, so FSDP must neither shard them again nor
        cast them for the forward. Their gradient is a shard on the mesh of the tables, which the
        gradient norm covers on its own.

        Args:
            module (nn.Module): Module about to be passed to ``fully_shard``.

        Returns:
            set[nn.Parameter]: The split Engram tables inside ``module``.
        """
        split = {id(table.weight) for table in self._engram_tables() if table.is_sharded}
        return {parameter for parameter in module.parameters() if id(parameter) in split}

    def _block_hf_keys(self, prefix: str, tail: str, n_routed_experts: int, *, allow_engram: bool) -> list[str]:
        if tail == "input_layernorm.weight":
            tail = "attn_norm.weight"
        elif tail == "post_attention_layernorm.weight":
            tail = "ffn_norm.weight"
        elif tail.startswith("self_attn."):
            tail = "attn." + tail[len("self_attn.") :]
        elif tail == "gate.weight":
            tail = "ffn.gate.weight"
        elif tail == "gate.router.e_score_correction_bias":
            tail = "ffn.gate.bias"
        elif tail == "gate.router.e_score_correction_bias_vl":
            tail = "ffn.gate.bias_vl"
        elif tail.startswith("shared_experts."):
            # XTuner names the shared expert like a gated MLP; the release names the projections
            # w1 (gate), w3 (up) and w2 (down).
            tail = "ffn." + tail
            for xtuner_name, released_name in (("gate_proj", "w1"), ("up_proj", "w3"), ("down_proj", "w2")):
                tail = tail.replace(f".{xtuner_name}.", f".{released_name}.")
        elif tail.startswith("experts."):
            tail = "ffn." + tail
        elif not (tail.startswith("hc_") or (allow_engram and tail.startswith("engram."))):
            raise ValueError(f"Unexpected DeepSeek-V4.1 block key: {prefix}{tail}")
        if tail == "ffn.experts.fused_w1w3.weight":
            return [
                f"{prefix}ffn.experts.{expert}.w{projection}.weight"
                for expert in range(n_routed_experts)
                for projection in (1, 3)
            ]
        if tail == "ffn.experts.fused_w2.weight":
            return [f"{prefix}ffn.experts.{expert}.w2.weight" for expert in range(n_routed_experts)]
        return [prefix + tail]

    def _model_hf_keys(self, key: str) -> list[str]:
        if key == "embed_tokens.weight":
            return ["embed.weight"]
        if key == "norm.weight":
            return ["norm.weight"]
        if key == "lm_head.weight":
            return ["head.weight"]
        mtp_match = re.fullmatch(r"mtp\.(\d+)\.(.+)", key)
        if mtp_match is not None:
            if self.config.dspark is None:
                raise ValueError(f"Unexpected DSpark key while config.dspark is None: {key}")
            stage_idx, tail = int(mtp_match.group(1)), mtp_match.group(2)
            prefix = f"mtp.{stage_idx}."
            if stage_idx == 0 and tail in ("main_proj.weight", "main_norm.weight"):
                return [prefix + tail]
            if stage_idx == self.config.dspark.num_layers - 1 and tail in (
                "norm.weight",
                "markov_head.embed.weight",
                "markov_head.head.weight",
                "confidence_head.proj.weight",
            ):
                return [prefix + tail]
            return self._block_hf_keys(prefix, tail, self.config.dspark.n_routed_experts, allow_engram=False)
        match = re.fullmatch(r"layers\.(\d+)\.(.+)", key)
        if match is None:
            raise ValueError(f"Unexpected DeepSeek-V4.1 key: {key}")
        layer_idx, tail = match.group(1), match.group(2)
        return self._block_hf_keys(f"layers.{layer_idx}.", tail, self.config.n_routed_experts, allow_engram=True)

    def _is_unbuilt_checkpoint_key(self, key: str) -> bool:
        if _UNBUILT_CHECKPOINT_KEY.match(key) or (
            not self.config.vision_enabled and _UNBUILT_IMAGE_BIAS_KEY.match(key)
        ):
            return True
        if not key.startswith("mtp."):
            return False
        if self.mtp is None:
            return True
        mtp_match = re.match(r"^mtp\.(\d+)\.", key)
        return mtp_match is not None and int(mtp_match.group(1)) >= len(self.mtp)

    @override
    def _write_hf_index(self, hf_dir: Path, weight_map: Mapping[str, str]) -> None:
        # Both sync and async exports have the global key set here. Async tensor
        # files need not exist yet, so inspect names rather than opening shards.
        path = hf_dir / "config.json"
        if path.is_file():
            raw = json.loads(path.read_text(encoding="utf-8"))
            if raw.get("model_type") == "deepseek_v41":
                _align_export_config(raw, weight_map)
                path.write_text(json.dumps(raw, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        super()._write_hf_index(hf_dir, weight_map)

    @override
    def _prepare_hf_save_params(
        self, hf_dir: Path, safetensors_prefix: str
    ) -> tuple[list[tuple[torch.Tensor, LoadSpec]], dict[str, str]]:
        params, weight_map = super()._prepare_hf_save_params(hf_dir, safetensors_prefix)
        if self.engram_mesh is None:
            return params, weight_map

        # A single released table occupies 183 GiB in BF16. Even a one-item save bucket would
        # exceed an H200. Write the row shards in place before the ordinary HF snapshot is staged.
        remaining = []
        for param, spec in params:
            if not spec.name.endswith(".engram.embed.weight"):
                remaining.append((param, spec))
                continue
            (key,) = spec.global_hf_keys
            filename = f"{safetensors_prefix}-engram-{spec.name.split('.')[1]}.safetensors"
            dtype = self.precision.save_dtype(spec.name, param.dtype, is_buffer=False)
            save_engram_rows(hf_dir / filename, key, param, dtype, self.config.hf_save_cfg.bucket_size)
            if dist.get_rank() == 0:
                weight_map[key] = filename
        return remaining, weight_map

    @override
    def _prepare_head_load(self, checkpoint_loader: HFCheckpointLoader) -> HeadLoadPlan:
        """Let strict loading accept the checkpoint tensors that are read
        indirectly or not built.

        The scale of a quantized weight is read together with that weight, so it is not a key of any load
        spec. The vision tower, the aligner, the image tokens and unused draft stages have no counterpart
        in the text backbone, nor has the image-token router bias when ``vision_enabled`` is off.

        Args:
            checkpoint_loader (HFCheckpointLoader): Loader of the checkpoint.

        Returns:
            HeadLoadPlan: The head exemptions of the base class, with the keys above added to the
            tolerated extra keys.
        """
        head_load = super()._prepare_head_load(checkpoint_loader)
        expected = {key for spec in self.load_spec_mapping.values() for key in spec.global_hf_keys}
        tolerated = {
            key
            for key in checkpoint_loader.weight_map
            if self._is_unbuilt_checkpoint_key(key)
            or (key.endswith(".scale") and key.removesuffix(".scale") + ".weight" in expected)
        }
        return HeadLoadPlan(head_load.allowed_missing, head_load.allowed_extra | tolerated)

    @override
    def _load_hf_param(
        self, param: torch.Tensor, load_spec: LoadSpec, checkpoint_loader: HFCheckpointLoader
    ) -> list[str]:
        mesh = self.engram_mesh
        if mesh is None or not load_spec.name.endswith(".engram.embed.weight"):
            return super()._load_hf_param(param, load_spec, checkpoint_loader)
        # The table is split by rows: this rank reads its own rows only, 12 GB of a released table
        # of 98 GB on eight ranks instead of the whole table.
        start, end = shard_row_range(mesh.get_local_rank(), param.shape[0], mesh.size())
        (hf_key,) = load_spec.global_hf_keys
        loaded = self._read_hf_tensor(hf_key, checkpoint_loader, rows=(start, end))
        if loaded is None:
            return [hf_key]
        with torch.no_grad():
            cast(DTensor, param).to_local().copy_(loaded)
        return []

    @override
    def _read_hf_tensor(
        self,
        hf_key: str,
        checkpoint_loader: HFCheckpointLoader,
        rows: tuple[int, int] | None = None,
    ) -> torch.Tensor | None:
        """Read one released tensor, decoding it when the checkpoint stores it
        quantized.

        The released checkpoint keeps the projections, the experts and the Engram tables quantized, with
        the scales in a companion tensor that ends in ``.scale`` instead of the ``_scale_inv`` of the
        base class.

        Args:
            hf_key (str): Key of the tensor in the checkpoint.
            checkpoint_loader (HFCheckpointLoader): Loader of the checkpoint.
            rows (tuple[int, int] | None): Range of rows to read, for a tensor of which this rank
                holds a slice. The rows of the scale are read with them.

        Returns:
            torch.Tensor | None: The tensor in BF16, decoded when it was quantized; ``None`` when the
                checkpoint has neither the tensor nor its scale. A quantized weight without a scale
                tensor raises ``ValueError``.
        """
        if rows is None:
            tensor = super()._read_hf_tensor(hf_key, checkpoint_loader)
        else:
            tensor = checkpoint_loader.load_rows(hf_key, *rows)
        if tensor is None or not hf_key.endswith(".weight"):
            return tensor
        scale_key = hf_key.removesuffix(".weight") + ".scale"
        if not checkpoint_loader.is_key_exist(scale_key):
            if tensor.dtype in (torch.float8_e4m3fn, torch.int8):
                raise ValueError(f"Quantized checkpoint tensor {hf_key} has no scale tensor {scale_key}")
            return tensor
        if rows is None:
            scale = checkpoint_loader.load(scale_key)
        else:
            scale = checkpoint_loader.load_rows(scale_key, *rows)
        if scale is None:
            return None
        return dequantize_released_weight(tensor, scale, rowwise=".engram.embed." in hf_key)


class DeepseekV41Config(MoEConfig):
    """Configuration of the DeepSeek-V4.1-Flash text backbone.

    Defaults are the released Flash configuration.

    Args:
        swiglu_limit (float): Clamp of every SwiGLU, dense and routed alike.
        moe_act_fn_cfg (MoEActFnConfig): Activation of the routed experts; the same clamp. The default
            computes it in float32 and rounds once, as the reference ``Expert.forward`` does, and the
            shared experts do the same.
        attention (CSA2Config): CSA² attention schedule.
        router (NoAuxRouterConfig): ``sqrtsoftplus`` router whose correction bias stays frozen. The
            release routes without groups (``n_group=topk_group=1``); ``build`` refuses the rest.
        balancing_loss_cfg (BalancingLossConfig | None): The model is auxiliary-loss free.
        mtp_config (MTPConfig | None): Leave the generic sequential drafter disabled.
        dspark (DeepseekV41MTPConfig | None): Optional native parallel draft stages.
        freeze_backbone (bool): Freeze the text target, including its embeddings and language head.
            ``build`` refuses any other value.
        hc (SinglePassHCConfig): Single-pass mHC residual streams.
        engram (EngramConfig | None): Engram conditional memory; ``None`` disables it.
        freeze_engram_tables (bool): Leave the Engram tables out of training. The tables of the release
            have 384 million rows each; the rest of the Engram modules is trained as usual. A table
            that is not trained is stored in the dtype of the forward.
        initializer_range (float): Standard deviation of the initialized projections.
        router_projection_block_size (int): Row count of every GEMM of the FP32 router projection;
            ``hc.projection_block_size`` is the same for the mHC coefficients. Zero keeps the native
            row count. A positive size runs the projection in GEMMs of that many rows, so its forward
            does not depend on the stretch of the row a GPU holds under sequence parallelism.
        reference_numerics (bool): Use full packed-row projection geometry, compact sparse slots,
            explicit FP32 reductions and CUDA-compiled shared and routed SwiGLU in the backbone
            and DSpark stages to diagnose BF16 differences.
            Costs extra memory and compute. The default keeps the normal training kernels.
        vision_enabled (bool): The backbone reads images. ``forward`` then takes what the vision side
            made of them (:class:`ImageEmbeddings`), every router also carries the bias of the image
            tokens (``layers.*.ffn.gate.bias_vl`` of the checkpoint), and the tokens inside image
            spans take no part in Engram. ``DeepseekV41BaseConfig``, the configuration of the
            vision-language model, turns it on for its text backbone; the text-only model leaves it off.
    """

    model_type: str = "deepseek_v41"
    vocab_size: int = 129280
    max_position_embeddings: int = 1048576
    pad_token_id: int | None = 2
    eos_token_id: int = 1
    num_hidden_layers: int = 40
    first_k_dense_replace: int = 0
    hidden_size: int = 5120
    intermediate_size: int = 2304
    rms_norm_eps: float = 1e-20
    hidden_act: str = "silu"
    swiglu_limit: float = 10.0
    moe_act_fn_cfg: MoEActFnConfig = MoEActFnConfig(act_type="clamped_swiglu_fp32", clip_limit=10.0)
    attention: CSA2Config = CSA2Config(**FLASH_ATTENTION)
    tie_word_embeddings: bool = False
    n_routed_experts: int = 384
    n_shared_experts: int = 1
    num_experts_per_tok: int = 6
    hidden_factor: float = 1.0
    moe_intermediate_size: int = 2304
    router: NoAuxRouterConfig = NoAuxRouterConfig(
        n_group=1,
        topk_group=1,
        scoring_func="sqrtsoftplus",
        norm_topk_prob=True,
        router_scaling_factor=1.5,
        router_bias_update_speed=0.0,
    )
    balancing_loss_cfg: BalancingLossConfig | None = None
    mtp_config: MTPConfig | None = None
    dspark: DeepseekV41MTPConfig | None = None
    freeze_backbone: bool = False
    hc: SinglePassHCConfig = SinglePassHCConfig(hc_mult=4, hc_eps=1e-6, hc_sinkhorn_iters=20)
    engram: EngramConfig | None = EngramConfig(**FLASH_ENGRAM)
    freeze_engram_tables: bool = False
    router_projection_block_size: int = Field(default=0, ge=0)
    reference_numerics: bool = False
    initializer_range: float = 0.02
    vision_enabled: bool = False

    @property
    def layers_type(self) -> list[str]:  # type: ignore[override]
        """Every backbone layer is an attention layer; the window is part of
        the attention."""
        return ["full_attention"] * self.num_hidden_layers

    def build(self) -> DeepseekV41:
        """Validate the layer schedule and build the model.

        The configuration is checked before anything is built: the schedules must cover every
        backbone layer, Engram needs a tokenizer source, per-layer hidden states are not returned,
        and what has not been validated for this model is refused rather than run another way
        (``torch.compile``, FP8, a sequential MTP block, dense layers, grouped routing).

        Returns:
            DeepseekV41: The text backbone.
        """
        attention = self.attention
        if len(attention.compress_ratios) < self.num_hidden_layers:
            raise ValueError("compress_ratios must cover every backbone layer")
        # What is not validated for this model fails here, at configuration time, rather than
        # running something else: compile would compile nothing (``default_compile_cfg`` is empty),
        # FP8 would reach the experts only, and the generic MTP block and dense layers do not fit it.
        if self.compile_cfg:
            raise NotImplementedError(
                "torch.compile is not validated for DeepSeek-V4.1; leave compile_cfg=None (eager) or False."
            )
        if self.float8_cfg is not None and self.float8_cfg.enable_float8:
            raise NotImplementedError("FP8 training is not validated for DeepSeek-V4.1; set float8_cfg=None.")
        if self.mtp_config is not None:
            raise NotImplementedError(
                "DeepSeek-V4.1 uses native DSpark (`dspark=DeepseekV41MTPConfig(...)`) instead of "
                "sequential `mtp_config`; set mtp_config=None."
            )
        if self.dspark is not None:
            if self.head_config.type == "value_head":
                raise ValueError(
                    "head_config.type='value_head' does not support DeepSeek-V4.1 DSpark; set dspark=None"
                )
            self.dspark.validate_for_backbone(
                num_hidden_layers=self.num_hidden_layers,
                compress_ratios=attention.compress_ratios,
                kv_source_layer_ids=attention.kv_source_layer_ids,
                index_source_layer_ids=attention.index_source_layer_ids,
                ep_size=self.ep_size if self.ep_size is not None else 1,
                vocab_size=self.vocab_size,
            )
        if self.first_k_dense_replace:
            raise NotImplementedError("Every layer of DeepSeek-V4.1 is sparse; first_k_dense_replace must be 0.")
        if self.router.n_group != 1 or self.router.topk_group != 1:
            raise NotImplementedError(
                "DeepSeek-V4.1 routes without groups; got router.n_group="
                f"{self.router.n_group}, router.topk_group={self.router.topk_group}."
            )
        if self.router.vision_bias and not self.vision_enabled:
            # `build_layers` makes the routers follow `vision_enabled`.
            raise ValueError("router.vision_bias follows vision_enabled; leave it at False")
        # Source and Engram layers beyond the last backbone layer are not built: that is what a crop
        # of the first layers of the release looks like (see ci/config/deepseek_v41_flash_4layers.py).
        engram = self.engram
        if engram is not None:
            if len(engram.layer_ids) != len(engram.num_embeddings):
                raise ValueError("engram.num_embeddings must contain one row count per engram.layer_ids entry")
            if engram.tokenizer_path is None and engram.token_map is None:
                raise ValueError(
                    "Engram hashes tokens with the checkpoint's tokenizer: set engram.tokenizer_path "
                    "(from_hf does) or engram.token_map, or pass engram=None for a model without Engram"
                )
        if self.return_hidden_states:
            raise NotImplementedError("DeepSeek-V4.1 does not return per-layer hidden states")
        return DeepseekV41(self)

    @classmethod
    def from_hf(cls, hf_path: str | Path, *, enable_mtp: bool = False) -> Self:
        """Read the released ``config.json``.

        The checkpoint's ``model_type`` is unknown to the pinned transformers, so the file is
        parsed directly instead of going through ``AutoConfig``.

        Args:
            hf_path (str | Path): Model directory.
            enable_mtp (bool): Populate ``dspark`` from ``config.json`` when ``True``. Defaults to
                ``False`` so backbone-only crops without ``mtp.*`` shards load unchanged.

        Returns:
            Self: The configuration of the checkpoint. A checkpoint that is not a DeepSeek-V4.1
                text model, or that uses an unsupported router, raises ``ValueError``.
        """
        with open(Path(hf_path) / "config.json", encoding="utf-8") as file:
            raw = json.load(file)
        if raw.get("model_type") != "deepseek_v41":
            raise ValueError(f"Not a DeepSeek-V4.1 checkpoint: model_type={raw.get('model_type')!r}")
        text = raw.get("text_config", raw)
        if text.get("scoring_func") != "sqrtsoftplus" or text.get("topk_method", "noaux_tc") != "noaux_tc":
            raise ValueError("DeepSeek-V4.1 requires the sqrtsoftplus noaux_tc router")
        engram_layer_ids = list(text.get("engram_layer_ids") or [])
        engram = None
        if engram_layer_ids:
            engram = EngramConfig(
                layer_ids=engram_layer_ids,
                num_embeddings=list(text["engram_num_embeddings"]),
                max_ngram_size=text["engram_max_ngram_size"],
                vocab_size=text["engram_vocab_size"],
                n_heads=text["engram_n_heads"],
                head_dim=text["engram_head_dim"],
                pad_token_id=text["engram_pad_token_id"],
                compressed_vocab_size=text["engram_compressed_vocab_size"],
                initializer_range=text["initializer_range"],
                tokenizer_path=str(hf_path),
            )
        return cls(
            vocab_size=text["vocab_size"],
            max_position_embeddings=text["max_position_embeddings"],
            pad_token_id=raw.get("pad_token_id", text.get("pad_token_id")),
            eos_token_id=raw.get("eos_token_id", text.get("eos_token_id")),
            num_hidden_layers=text["num_hidden_layers"],
            hidden_size=text["hidden_size"],
            intermediate_size=text["moe_intermediate_size"],
            rms_norm_eps=text["rms_norm_eps"],
            model_type=raw["model_type"],
            swiglu_limit=text["swiglu_limit"],
            moe_act_fn_cfg=MoEActFnConfig(act_type="clamped_swiglu_fp32", clip_limit=text["swiglu_limit"]),
            attention=CSA2Config(
                num_attention_heads=text["num_attention_heads"],
                num_key_value_heads=text.get("num_key_value_heads", 1),
                head_dim=text["head_dim"],
                qk_rope_head_dim=text["qk_rope_head_dim"],
                q_lora_rank=text["q_lora_rank"],
                o_lora_rank=text["o_lora_rank"],
                o_groups=text["o_groups"],
                sliding_window=text["sliding_window"],
                rms_norm_eps=text["rms_norm_eps"],
                rope_theta=text["rope_theta"],
                rope_scaling=text.get("rope_scaling"),
                compress_ratios=text["compress_ratios"],
                compress_rope_theta=text["compress_rope_theta"],
                kv_source_layer_ids=text["kv_source_layer_ids"],
                index_source_layer_ids=text["index_source_layer_ids"],
                index_n_heads=text["index_n_heads"],
                index_head_dim=text["index_head_dim"],
                index_topk=text["index_topk"],
                candidate_source_layer_id=text["candidate_source_layer_id"],
                candidate_topk_blocks=text["candidate_topk_blocks"],
                candidate_block_size=text["candidate_block_size"],
            ),
            tie_word_embeddings=text["tie_word_embeddings"],
            n_routed_experts=text["n_routed_experts"],
            n_shared_experts=text["n_shared_experts"],
            num_experts_per_tok=text["num_experts_per_tok"],
            moe_intermediate_size=text["moe_intermediate_size"],
            first_k_dense_replace=int(text.get("first_k_dense_replace", 0)),
            hidden_factor=float(text.get("hidden_factor", 1.0)),
            router=NoAuxRouterConfig(
                # Read from the checkpoint; ``build`` refuses the grouped routing this model does not run.
                n_group=int(text.get("n_group", 1)),
                topk_group=int(text.get("topk_group", 1)),
                scoring_func="sqrtsoftplus",
                norm_topk_prob=text["norm_topk_prob"],
                router_scaling_factor=text["routed_scaling_factor"],
                router_bias_update_speed=0.0,
            ),
            balancing_loss_cfg=None,
            hc=SinglePassHCConfig(
                hc_mult=text["hc_mult"],
                hc_eps=text["hc_eps"],
                hc_sinkhorn_iters=text["hc_sinkhorn_iters"],
            ),
            engram=engram,
            dspark=DeepseekV41MTPConfig.from_hf(hf_path) if enable_mtp else None,
            initializer_range=text["initializer_range"],
        )

    @property
    def hf_config(self):
        """Start from the source config and align it with the exported
        weights."""
        return None


__all__ = [
    "DeepseekV41",
    "DeepseekV41Config",
    "DeepseekV41MTPConfig",
    "DeepseekV41DSparkConfig",
    "FLASH_ATTENTION",
    "FLASH_ENGRAM",
]
