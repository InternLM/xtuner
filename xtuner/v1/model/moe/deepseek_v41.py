# Copyright (c) OpenMMLab. All rights reserved.
"""DeepSeek-V4.1-Flash text model: CSA² blocks with single-pass mHC, Engram and
MoE.

The residual stream is ``hc_mult`` streams wide from the embedding to the final norm. Each block
takes the ``pre`` mixing weights the previous site left and returns its own for the next block.
The main KV, the indexer keys, the selection and the Engram hash rows travel the same way through
:class:`~xtuner.v1.module.attention.csa2.state.CSA2State`. On top of the generic
:class:`~xtuner.v1.model.moe.moe.MoE` come the layer construction and the decoder-stack loop that
hands the state on, the loading and the export of the released weights (the Engram tables split by
rows among them), and the FSDP groups those tables need.

The vision tower and the aligner live in ``xtuner.v1.model.compose.deepseek_v41``. With
``vision_enabled`` the text backbone takes what they make of the images of a row
(:class:`ImageEmbeddings`, passed to :meth:`DeepseekV41.forward`), writes it over the embeddings of
the image spans, routes their tokens with the router bias of their own and keeps Engram off them.
The DSpark draft (``mtp.*``) is out of scope.
"""

import json
import math
import os
import re
from concurrent.futures import Future
from dataclasses import replace
from pathlib import Path
from typing import NamedTuple, cast

import torch
import torch.distributed as dist
import torch.nn as nn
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
from xtuner.v1.model.utils import module_dict_repr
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
from xtuner.v1.module.decoder_layer.deepseek_v41.engram import (
    DeepseekV41Engram,
    EngramConfig,
    EngramNgramHash,
    EngramTable,
    load_token_map,
    shard_row_range,
)
from xtuner.v1.module.decoder_layer.deepseek_v41.hc import SinglePassHCConfig, hc_collapse
from xtuner.v1.module.decoder_layer.moe_decoder_layer import MoEActFnConfig
from xtuner.v1.module.mtp import MTPConfig
from xtuner.v1.module.router.noaux_router import NoAuxRouter, NoAuxRouterConfig
from xtuner.v1.ops.weight_dequant import dequantize_released_weight
from xtuner.v1.utils.device import get_device
from xtuner.v1.utils.load_spec import LoadSpec
from xtuner.v1.utils.loader import HFCheckpointLoader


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
# image tokens and the DSpark draft. The router bias that only image tokens use is built when
# `vision_enabled` is on, and tolerated when it is off.
_UNBUILT_CHECKPOINT_KEY = re.compile(r"^(?:vision\.|aligner\.|mtp\.|image_(?:start|end|newline)$)")
_UNBUILT_IMAGE_BIAS_KEY = re.compile(r"^layers\.\d+\.ffn\.gate\.bias_vl$")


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
        images.features.sum()
        + images.image_start[:1].sum()
        + images.image_end[:1].sum()
        + images.image_newline[:1].sum()
    )
    return embedded + added * 0.0

# The weights the release stores quantized, with a scale in a companion ``.scale`` tensor: the
# attention projections, the experts and the Engram tables.
_QUANTIZED_WEIGHT = re.compile(
    r"^layers\.\d+\.(?:attn\.(?:wq_a|wq_b|wkv|wo_a|wo_b|indexer\.wq_b)"
    r"|ffn\.(?:shared_experts|experts\.\d+)\.w[123]|engram\.(?:embed|wkv))\.weight$"
)


class DeepseekV41(MoE):
    """DeepSeek-V4.1-Flash text backbone."""

    # The layer constructor takes the mHC and Engram configurations on top of the generic MoE
    # decoder-layer arguments, so `build_layers` below is overridden rather than reused.
    moe_decoder_layer_cls = DeepseekV41DecoderLayer  # type: ignore[assignment]

    config: "DeepseekV41Config"
    # Annotation on purpose, no class-level default: `nn.Module` keeps submodules outside the
    # instance `__dict__`, so a class attribute of the same name would shadow the registered
    # hash module and silently disable Engram.
    engram_hash: EngramNgramHash | None
    # The mesh the Engram tables are split over, set once by `_shard_engram_tables`.
    engram_mesh: DeviceMesh | None
    engram_tables_split: bool
    # What the vision side made of the images of the row `forward` runs on; `_decoder_stack` reads
    # it and clears it. Same reason as `engram_hash` for having no class-level default.
    images: ImageEmbeddings | None

    def __init__(self, config: "DeepseekV41Config") -> None:
        super().__init__(config)
        self.images: ImageEmbeddings | None = None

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
        try:
            return super().forward(seq_ctx, loss_ctx, return_router_logits)
        finally:
            # A forward that fails before consuming them would otherwise hold the vision side's
            # graph alive on the model, and hand it to the next row.
            self.images = None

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

    @override
    def save_hf(self, hf_dir: Path | str, save_dtype: torch.dtype = torch.bfloat16, safetensors_prefix: str = "model"):
        """Save in the released format; refused while the Engram tables are
        split by rows."""
        self._refuse_split_engram_tables()
        super().save_hf(hf_dir, save_dtype, safetensors_prefix)

    @override
    def async_save_hf(
        self,
        hf_dir: Path | str,
        save_dtype: torch.dtype = torch.bfloat16,
        safetensors_prefix: str = "model",
    ) -> Future[Path]:
        self._refuse_split_engram_tables()
        return super().async_save_hf(hf_dir, save_dtype, safetensors_prefix)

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
        if whole_image.numel() and images.features.shape[0] != whole_image.numel():
            raise ValueError(
                f"The row marks {whole_image.numel()} image tokens, the images of the row make "
                f"{images.features.shape[0]}"
            )
        image_index = torch.zeros(raw_types.shape, dtype=torch.long, device=raw_types.device)
        image_index[whole_image] = torch.arange(whole_image.numel(), device=raw_types.device)
        local_image = torch.nonzero(types == IMAGE).flatten()
        # The aligner may hand out its features in another dtype than the token embeddings, e.g.
        # float32 features under a bfloat16 embedding table.
        features = images.features[image_index[local_image + seq_ctx.shard_start]].to(embedded.dtype)
        embedded = embedded.index_copy(0, local_image, features)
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
            layer_results = cast(
                DeepseekV41DecoderLayerOutput,
                self._call_decoder_layer(
                    decoder_layer=decoder_layer,
                    layer_idx=int(idx),
                    hidden_states=streams,
                    position_embeddings=position_embeddings,
                    seq_ctx=seq_ctx,
                    previous_layer_results=previous,
                ),
            )
            previous = layer_results
            streams = layer_results["hidden_states"]
            pre_mix = layer_results["pre_mix"]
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
            )

    def _engram_tables(self) -> list[EngramTable]:
        """The Engram tables of the built layers."""
        tables = []
        for module in self.layers.values():
            engram = getattr(module, "engram", None)
            if isinstance(engram, DeepseekV41Engram):
                tables.append(engram.embed)
        return tables

    def _refuse_split_engram_tables(self) -> None:
        """Both exports would gather every table whole; refused until they can
        copy the released rows."""
        if any(table.is_sharded for table in self._engram_tables()):
            raise NotImplementedError("Engram tables split by rows cannot be exported in the released format yet")

    @override
    def _prepare_async_hf_snapshot(
        self,
        save_dtype: torch.dtype = torch.bfloat16,
        safetensors_prefix: str = "model",
        device: torch.device | str = DEVICE,
    ) -> tuple[list[tuple[str, list[str]]], dict[str, str]]:
        # A compose model exports through this hook of its parts, without going through
        # ``async_save_hf`` of the language model.
        self._refuse_split_engram_tables()
        return super()._prepare_async_hf_snapshot(
            save_dtype=save_dtype, safetensors_prefix=safetensors_prefix, device=device
        )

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
        # Marked once every table is split: a call that fails halfway is repeated, and splits what is left.
        self.engram_tables_split = True

    @override
    def _fully_shard(
        self,
        mesh: DeviceMesh,
        reshard_after_forward: bool,
        offload_policy: CPUOffloadPolicy | None,
        module: nn.Module | None = None,
    ) -> None:
        if offload_policy is not None:
            raise NotImplementedError(
                "CPU offload is not supported: the Engram tables are split outside FSDP and stay on the device"
            )
        # The tables have to be split before the first `fully_shard` call reads the layers.
        self._shard_engram_tables()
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

    def _model_hf_keys(self, key: str) -> list[str]:
        if key == "embed_tokens.weight":
            return ["embed.weight"]
        if key == "norm.weight":
            return ["norm.weight"]
        if key == "lm_head.weight":
            return ["head.weight"]
        match = re.fullmatch(r"layers\.(\d+)\.(.+)", key)
        if match is None:
            raise ValueError(f"Unexpected DeepSeek-V4.1 key: {key}")
        layer_idx, tail = match.group(1), match.group(2)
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
        elif not tail.startswith(("hc_", "engram.")):
            raise ValueError(f"Unexpected DeepSeek-V4.1 layer key: {key}")
        prefix = f"layers.{layer_idx}."
        n_routed_experts = self.config.n_routed_experts
        if tail == "ffn.experts.fused_w1w3.weight":
            return [
                f"{prefix}ffn.experts.{expert}.w{projection}.weight"
                for expert in range(n_routed_experts)
                for projection in (1, 3)
            ]
        if tail == "ffn.experts.fused_w2.weight":
            return [f"{prefix}ffn.experts.{expert}.w2.weight" for expert in range(n_routed_experts)]
        return [prefix + tail]

    @override
    def from_hf(
        self,
        hf_path: str | Path,
        strict: bool = True,
        *,
        load_device: torch.device | str | None = None,
    ) -> tuple[set[str], set[str], set[str]]:
        """Read a released checkpoint, then rebuild the buffers of the Engram
        hash.

        A ``to_empty`` that came before leaves every buffer of the model as uninitialized memory, and
        the checkpoint has nothing for these: they are rebuilt from the tokenizer, on the device they
        are on.

        Args:
            hf_path (str | Path): Model directory.
            strict (bool): Whether a key of the checkpoint that the model does not build is an error.
            load_device (torch.device | str | None): Where to materialize the parameters; the default is
                the accelerator.

        Returns:
            tuple[set[str], set[str], set[str]]: The keys loaded, the keys of the checkpoint the model does
                not build, and the keys of the model the checkpoint does not hold.
        """
        loaded = super().from_hf(hf_path, strict=strict, load_device=load_device)
        if self.engram_hash is not None:
            self.engram_hash.init_weights()
        return loaded

    @override
    def _prepare_head_load(self, checkpoint_loader: HFCheckpointLoader) -> HeadLoadPlan:
        """Let strict loading accept the checkpoint tensors that are read
        indirectly or not built.

        The scale of a weight the release stores quantized is read together with that weight, so it is
        not a key of any load spec; a scale next to any other weight is nobody's and fails the load.
        The vision tower, the aligner, the image tokens and the draft module have no counterpart
        in the text backbone, nor has the image-token router bias when ``vision_enabled`` is off.

        Args:
            checkpoint_loader (HFCheckpointLoader): Loader of the checkpoint.

        Returns:
            HeadLoadPlan: The head exemptions of the base class, with the keys above added to the
            tolerated extra keys.
        """
        head_load = super()._prepare_head_load(checkpoint_loader)
        expected = {key for spec in self.load_spec_mapping.values() for key in spec.global_hf_keys}
        scales = {
            key.removesuffix(".weight") + ".scale"
            for key in expected
            if _QUANTIZED_WEIGHT.match(key) and key.removesuffix(".weight") + ".scale" in checkpoint_loader.weight_map
        }
        tolerated = {
            key
            for key in checkpoint_loader.weight_map
            if _UNBUILT_CHECKPOINT_KEY.match(key) or _UNBUILT_IMAGE_BIAS_KEY.match(key)
        } | scales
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
        # The tables alone have a scale per row; every other quantized weight has one per block.
        return dequantize_released_weight(tensor, scale, rowwise=hf_key.endswith(".engram.embed.weight"))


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
        mtp_config (MTPConfig | None): Always ``None``; DSpark replaces MTP and is out of scope.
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
    hc: SinglePassHCConfig = SinglePassHCConfig(hc_mult=4, hc_eps=1e-6, hc_sinkhorn_iters=20)
    engram: EngramConfig | None = EngramConfig(**FLASH_ENGRAM)
    freeze_engram_tables: bool = False
    router_projection_block_size: int = Field(default=0, ge=0)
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
        (``torch.compile``, FP8, an MTP block, dense layers, grouped routing).

        Returns:
            DeepseekV41: The text backbone.
        """
        attention = self.attention
        if len(attention.compress_ratios) < self.num_hidden_layers:
            raise ValueError("compress_ratios must cover every backbone layer")
        clip_limit = self.moe_act_fn_cfg.clip_limit
        if clip_limit is not None and clip_limit != self.swiglu_limit:
            raise ValueError("moe_act_fn_cfg.clip_limit must equal swiglu_limit: every SwiGLU clamps alike")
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
            raise NotImplementedError("DeepSeek-V4.1 has no MTP block in XTuner; set mtp_config=None.")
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
    def from_hf(cls, hf_path: str | Path) -> Self:
        """Read the released ``config.json``.

        The checkpoint's ``model_type`` is unknown to the pinned transformers, so the file is
        parsed directly instead of going through ``AutoConfig``.

        Args:
            hf_path (str | Path): Model directory.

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
            initializer_range=text["initializer_range"],
        )

    @property
    def hf_config(self):
        """The released configuration is copied verbatim when saving."""
        return None
