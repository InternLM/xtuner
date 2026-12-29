# Copyright (c) OpenMMLab. All rights reserved.
"""DeepSeek-V4.1-Flash text model: CSA² blocks with single-pass mHC, Engram and
MoE, built on 8A ``StackHooks`` and the composed ``DeepseekV41DecoderLayer``.

The residual stream is ``hc_mult`` streams wide from the embedding to the final collapse. Each block
takes the ``pre`` mixing weights the previous site left and returns its own for the next block. The
main KV, the indexer keys and the selection travel in the tensor-only ``_DeepseekV41Carry`` across
layers, while row layout, document offsets and Engram hash rows live in plain ``__slots__``
``_DeepseekV41StaticMeta``. The stack loops themselves are ``MoE._decoder_stack`` and
``MoE._micro_batch_decoder_stack``, so Domino micro-batches, aux-loss stats and activation offload
stay owned by ``MoE``.

With ``router.vision_bias`` on, tokens inside image spans route with a bias of their own and take
no part in Engram; the vision-language compose model writes their features into ``seq_ctx.inputs_embeds``
while ``seq_ctx.input_ids`` stays available for Engram hashing. ``config.dspark`` builds the native
parallel DSpark drafter (``mtp.*``), trained alongside the target or alone with ``freeze_backbone``.
"""

import contextlib
import json
import math
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple, cast

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from pydantic import Field
from torch.distributed.device_mesh import DeviceMesh, init_device_mesh
from torch.distributed.fsdp import CPUOffloadPolicy, FSDPModule
from torch.distributed.tensor import DTensor
from typing_extensions import Self, override

from xtuner.v1.data_proto import ModalityId, SequenceContext
from xtuner.v1.loss import BalancingLossContext, ZLossContext
from xtuner.v1.model.base import HeadLoadPlan, TorchCompileOption
from xtuner.v1.model.moe.moe import BalancingLossConfig, MoE, MoEConfig, MoELossContextDict, MoEModelOutputs
from xtuner.v1.model.moe.stack_hooks import StackHooks
from xtuner.v1.model.utils import ModelForwardExtraLogInfo, module_dict_repr
from xtuner.v1.model.utils.checkpointing import apply_activation_checkpointing, unwrap_checkpoint
from xtuner.v1.module.attention.csa2.config import DEFAULT_ROPE_SCALING, CSA2Config
from xtuner.v1.module.attention.csa2.rope import rope_cos_sin
from xtuner.v1.module.attention.csa2.sequence import (
    AlignedRow,
    ShardAlignedRow,
    compression_aligned_row,
    document_ids,
    initial_state,
    shard_aligned_row,
)
from xtuner.v1.module.attention.csa2.sequence_parallel import all_gather_stretch
from xtuner.v1.module.attention.csa2.sparse import compact_cudnn_topk_indices, plan_sparse_slots
from xtuner.v1.module.attention.csa2.state import CSA2State
from xtuner.v1.module.decoder_layer.deepseek_v41 import (
    DeepseekV41DecoderLayer,
    DeepseekV41Engram,
    DeepseekV41LayerCtx,
    DeepseekV41LayerExtra,
    EngramConfig,
    EngramNgramHash,
    EngramTable,
    SinglePassHCConfig,
    dequantize_released_weight,
    save_engram_rows,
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
from xtuner.v1.module.decoder_layer.deepseek_v41.engram import load_token_map, shard_row_range
from xtuner.v1.module.decoder_layer.deepseek_v41.router import (
    DeepseekV41NoAuxRouter,
    DeepseekV41NoAuxRouterConfig,
)
from xtuner.v1.module.decoder_layer.moe_decoder_layer import MoEActFnConfig
from xtuner.v1.module.decoder_layer.moe_ffn import LayerForwardOutput
from xtuner.v1.module.decoder_layer.residual_connector import hc_collapse
from xtuner.v1.module.mtp import MTPConfig
from xtuner.v1.module.router.noaux_router import NoAuxRouterConfig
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
# image tokens, the DSpark draft and the router bias that only image tokens use.
_UNBUILT_CHECKPOINT_KEY = re.compile(r"^(?:vision\.|aligner\.|image_(?:start|end|newline)$)")
_UNBUILT_IMAGE_BIAS_KEY = re.compile(r"^(?:layers|mtp)\.\d+\.ffn\.gate\.bias_vl$")

# The weights the release stores quantized, with a scale in a companion ``.scale`` tensor: the
# attention projections, the experts and the Engram tables, plus the draft's projections.
_QUANTIZED_WEIGHT = re.compile(
    r"^(?:layers\.\d+\.(?:attn\.(?:wq_a|wq_b|wkv|wo_a|wo_b|indexer\.wq_b)"
    r"|ffn\.(?:shared_experts|experts\.\d+)\.w[123]|engram\.(?:embed|wkv))"
    r"|mtp\.\d+\.(?:main_proj|attn\.(?:wq_a|wq_b|wkv|wo_a|wo_b)"
    r"|ffn\.(?:shared_experts|experts\.\d+)\.w[123]))\.weight$"
)


def _align_export_config(raw: dict, weight_map: Mapping[str, str]) -> None:
    text = raw.get("text_config", raw)
    # Released FP8/FP4 weights have a sibling .scale; a decoded BF16 export carries none.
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
        raise ValueError("Exported draft stages must be contiguous starting at mtp.0")
    if stages or "num_nextn_predict_layers" in text:
        text["num_nextn_predict_layers"] = len(stages)
    if not stages:
        for field in list(text):
            if field.startswith("dspark_"):
                del text[field]


class _DeepseekV41StaticMeta:
    """Plain ``__slots__`` per-forward metadata: never ``@dataclass`` nor a
    PyTree node.

    Holds row layout, shard maps and constant-across-layers masks/hash rows; none of it is passed
    directly into checkpointed layers except through ``build_layer_ctx`` reconstruction.
    """

    __slots__ = (
        "all_invalid_query",
        "doc_offsets",
        "doc_real_spans",
        "engram_hash_ids",
        "has_invalid_query",
        "image_mask",
        "plan",
        "position_ids",
        "row_cos",
        "row_sin",
        "dspark_captured",
        "query_start",
        "row_seq_ids",
        "row_token_valid",
        "seq_ids",
        "shard",
        "token_valid",
        "valid_query_rows",
        "window_compacted_topk_idxs",
        "window_cos",
        "window_sin",
        "window_slots",
        "window_topk_length",
    )

    def __init__(self, state: CSA2State, plan: AlignedRow | ShardAlignedRow | None) -> None:
        self.plan = plan
        self.shard = state.shard
        self.token_valid = state.token_valid
        self.seq_ids = state.seq_ids
        self.image_mask = state.image_mask
        self.doc_offsets = state.doc_offsets
        self.doc_real_spans = state.doc_real_spans
        self.engram_hash_ids = state.engram_hash_ids
        self.row_token_valid = state.row_token_valid
        self.row_seq_ids = state.row_seq_ids
        self.query_start = state.query_start
        self.position_ids = state.position_ids
        self.window_cos = state.window_cos
        self.window_sin = state.window_sin
        self.row_cos = state.row_cos
        self.row_sin = state.row_sin
        self.valid_query_rows = state.valid_query_rows
        self.has_invalid_query = state.has_invalid_query
        self.all_invalid_query = state.all_invalid_query
        self.window_slots = state.window_slots
        self.window_compacted_topk_idxs = state.window_compacted_topk_idxs
        self.window_topk_length = state.window_topk_length
        self.dspark_captured: dict[int, torch.Tensor] = {}


class _DeepseekV41Carry(NamedTuple):
    """Tensor-only cross-layer dynamic payload tracked by reentrant activation
    checkpointing."""

    pre_mix: torch.Tensor | None = None
    compressed_kv: torch.Tensor | None = None
    index_keys: torch.Tensor | None = None
    compressed_valid: torch.Tensor | None = None
    topk_indices: torch.Tensor | None = None
    candidates: torch.Tensor | None = None
    slots: torch.Tensor | None = None
    compacted_topk_idxs: torch.Tensor | None = None
    topk_length: torch.Tensor | None = None


class DeepseekV41StackHooks(StackHooks[_DeepseekV41StaticMeta, _DeepseekV41Carry]):
    """Drive CSA² row layout, Engram hashing, ``pre_mix`` handoff and
    ``CSA2State`` on ``MoE``'s stack loops.

    ``carry`` is a tensor-only ``NamedTuple`` so reentrant activation checkpointing keeps autograd
    edges for ``pre_mix`` and the shared CSA² KV/index tensors across layers. ``build_layer_ctx``
    rebuilds a fresh ``CSA2State`` per layer from ``static_meta`` and ``carry``; ``after_layer``
    extracts only the dynamic tensor fields back out.
    """

    def __init__(
        self,
        *,
        hc_mult: int,
        alignment: int,
        compression_ratios: Sequence[int],
        kv_source_layer_ids: Sequence[int],
        row_state: Callable[[SequenceContext, AlignedRow | None], CSA2State],
        shard_state: Callable[[SequenceContext, ShardAlignedRow], CSA2State],
        dspark_target_layer_ids: Sequence[int] = (),
        detach_dspark_target: bool = True,
        router_vision_bias: bool = False,
    ) -> None:
        self.hc_mult = hc_mult
        self._dspark_target_layer_ids = tuple(dspark_target_layer_ids)
        self._dspark_target_layer_set = {i for i in dspark_target_layer_ids if i >= 0}
        self._detach_dspark_target = detach_dspark_target
        self._router_vision_bias = router_vision_bias
        self.dspark_capture_enabled = False
        self.captured_dspark_targets: list[torch.Tensor] = []
        self.alignment = alignment
        self._row_state_fn = row_state
        self._shard_state_fn = shard_state
        kv_sources = set(kv_source_layer_ids)
        ratio = 0
        input_ratios: list[int] = []
        for idx, layer_ratio in enumerate(compression_ratios):
            input_ratios.append(ratio)
            if idx in kv_sources:
                ratio = layer_ratio
        # Entering compression_ratio matching the main KV currently carried into each layer.
        self._input_compression_ratios = tuple(input_ratios)
        self._keep_router_logits = True
        self._keep_router_weights = True

    def configure_router_restore(self, *, keep_logits: bool, keep_weights: bool) -> None:
        """Record which router outputs the surrounding stack loop consumes this
        forward."""
        self._keep_router_logits = keep_logits
        self._keep_router_weights = keep_weights

    def before_stack(
        self, hidden_states: torch.Tensor, seq_ctx: SequenceContext
    ) -> tuple[torch.Tensor, _DeepseekV41StaticMeta, _DeepseekV41Carry]:
        types = seq_ctx.mm_token_type_ids
        if self._router_vision_bias and seq_ctx.inputs_embeds is None and types is not None:
            # 图像路由偏置开启时，图像 span 只能填视觉侧产出的 embeddings，不能退化成纯文本词嵌入。
            from xtuner.v1.data_proto.messages.deepseek_v41_chat import V41ImageMarkersExtra

            markers_extra = seq_ctx.get_extra("v41_image_markers", V41ImageMarkersExtra)
            if markers_extra is not None and markers_extra.non_text_count is not None:
                has_non_text = markers_extra.non_text_count > 0
            else:
                has_non_text = bool((types > ModalityId.TEXT).any())
            if has_non_text:
                raise ValueError(
                    "A row with image spans needs its embeddings, with what the vision side made of the images in them"
                )
        # 优先读 inputs_embeds 的残差流由 MoE._forward 给入；seq_ctx.input_ids 保持原样供 Engram 哈希。
        streams = hidden_states.unsqueeze(-2).expand(*hidden_states.shape[:-1], self.hc_mult, -1).contiguous()
        # ``-1`` 目标特征在调用方行/分片布局的流均值处捕获（gather 进对齐行之前），仅作本次栈内局部传递。
        if self.dspark_capture_enabled and -1 in self._dspark_target_layer_ids:
            first = streams.detach() if self._detach_dspark_target else streams
            initial_captured = {-1: first.mean(dim=-2)}
        else:
            initial_captured = {}
        sp_mesh = seq_ctx.sequence_parallel_mesh
        plan: AlignedRow | ShardAlignedRow | None
        if sp_mesh is not None and sp_mesh.size() > 1:
            shard = shard_aligned_row(seq_ctx, self.alignment, sp_mesh)
            row = None
            state = self._shard_state_fn(seq_ctx, shard)
            streams = shard.gather(streams)
            plan = shard
        else:
            shard = None
            row = compression_aligned_row(seq_ctx, self.alignment)
            state = self._row_state_fn(seq_ctx, row)
            if row is not None:
                streams = row.gather(streams)
            plan = row
        static_meta = _DeepseekV41StaticMeta(state, plan)
        static_meta.dspark_captured.update(initial_captured)
        return streams, static_meta, _DeepseekV41Carry()

    def build_layer_ctx(
        self, layer_idx: int, static_meta: _DeepseekV41StaticMeta | None, carry: _DeepseekV41Carry | None
    ) -> DeepseekV41LayerCtx:
        assert static_meta is not None and carry is not None
        csa2_state = CSA2State(
            token_valid=static_meta.token_valid,
            seq_ids=static_meta.seq_ids,
            image_mask=static_meta.image_mask,
            compressed_kv=carry.compressed_kv,
            index_keys=carry.index_keys,
            compressed_valid=carry.compressed_valid,
            compression_ratio=self._input_compression_ratios[layer_idx],
            topk_indices=carry.topk_indices,
            candidates=carry.candidates,
            doc_offsets=static_meta.doc_offsets,
            engram_hash_ids=static_meta.engram_hash_ids,
            row_token_valid=static_meta.row_token_valid,
            row_seq_ids=static_meta.row_seq_ids,
            query_start=static_meta.query_start,
            shard=static_meta.shard,
            position_ids=static_meta.position_ids,
            window_cos=static_meta.window_cos,
            window_sin=static_meta.window_sin,
            row_cos=static_meta.row_cos,
            row_sin=static_meta.row_sin,
            doc_real_spans=static_meta.doc_real_spans,
            valid_query_rows=static_meta.valid_query_rows,
            has_invalid_query=static_meta.has_invalid_query,
            all_invalid_query=static_meta.all_invalid_query,
            window_slots=static_meta.window_slots,
            window_compacted_topk_idxs=static_meta.window_compacted_topk_idxs,
            window_topk_length=static_meta.window_topk_length,
            slots=carry.slots,
            compacted_topk_idxs=carry.compacted_topk_idxs,
            topk_length=carry.topk_length,
        )
        return DeepseekV41LayerCtx(
            pre_mix=carry.pre_mix,
            csa2_state=csa2_state,
            capture_dspark_feature=self.dspark_capture_enabled and layer_idx in self._dspark_target_layer_set,
            detach_dspark_feature=self._detach_dspark_target,
            router_layout=static_meta.plan,
            restore_router_logits=self._keep_router_logits,
            restore_router_weights=self._keep_router_weights,
        )

    def after_layer(
        self,
        layer_idx: int,
        hidden_states: torch.Tensor,
        layer_out: LayerForwardOutput,
        static_meta: _DeepseekV41StaticMeta | None,
        carry: _DeepseekV41Carry | None,
    ) -> tuple[torch.Tensor, _DeepseekV41Carry]:
        extra = cast(DeepseekV41LayerExtra, layer_out.layer_extra)
        if self.dspark_capture_enabled and static_meta is not None and layer_idx in self._dspark_target_layer_set:
            # 层内 ``dspark_feature`` 在栈的对齐行布局，按 ``plan`` 还原回调用方行/分片布局，无 SP 集合通信。
            feature = extra.dspark_feature
            assert isinstance(feature, torch.Tensor)
            if static_meta.plan is not None:
                feature = static_meta.plan.restore(feature)
            static_meta.dspark_captured[layer_idx] = feature
        csa2_state = extra.csa2_state
        next_carry = _DeepseekV41Carry(
            pre_mix=extra.pre_mix,
            compressed_kv=csa2_state.compressed_kv,
            index_keys=csa2_state.index_keys,
            compressed_valid=csa2_state.compressed_valid,
            topk_indices=csa2_state.topk_indices,
            candidates=csa2_state.candidates,
            slots=csa2_state.slots,
            compacted_topk_idxs=csa2_state.compacted_topk_idxs,
            topk_length=csa2_state.topk_length,
        )
        return hidden_states, next_carry

    def after_stack(
        self, hidden_states: torch.Tensor, static_meta: _DeepseekV41StaticMeta | None, carry: _DeepseekV41Carry | None
    ) -> torch.Tensor:
        # final norm 与 mtp_block 只读单流：先用最后一站 pre 折叠，再映射回调用方的行/分片布局。
        assert carry is not None and carry.pre_mix is not None
        collapsed = hc_collapse(hidden_states, carry.pre_mix)
        if self.dspark_capture_enabled and static_meta is not None:
            self.captured_dspark_targets.append(
                torch.cat(
                    [static_meta.dspark_captured[layer_id] for layer_id in self._dspark_target_layer_ids], dim=-1
                )
            )
        if static_meta is not None and static_meta.plan is not None:
            return static_meta.plan.restore(collapsed)
        return collapsed


class DeepseekV41(MoE):
    """DeepSeek-V4.1-Flash text backbone on 8A ``StackHooks``."""

    moe_decoder_layer_cls = DeepseekV41DecoderLayer  # type: ignore[assignment]

    config: "DeepseekV41Config"
    # Annotation on purpose, no class-level default: `nn.Module` keeps submodules outside the
    # instance `__dict__`, so a class attribute of the same name would shadow the registered
    # hash module and silently disable Engram.
    engram_hash: EngramNgramHash | None
    mtp: nn.ModuleList | None
    engram_mesh: DeviceMesh | None
    engram_tables_split: bool

    @property
    @override
    def default_compile_cfg(self) -> dict[str, TorchCompileOption]:
        # The reference path runs eagerly; compiled regions are validated one by one later.
        return {}

    @override
    def _configure_model_specific_layers(self) -> None:
        self.engram_mesh = None
        self.engram_tables_split = False
        self._router_vision_bias = bool(getattr(self.config.router, "vision_bias", False))
        engram = self.config.engram
        self.engram_hash = None
        if engram is not None and any(layer_idx < self.config.num_hidden_layers for layer_idx in engram.layer_ids):
            token_map, _ = load_token_map(engram)
            self.engram_hash = EngramNgramHash(engram, token_map)
        self.mtp = self._build_dspark_stages(self.config) if self.config.dspark is not None else None
        if self.config.reference_numerics and not self.norm.zero_centered:
            # 主干 final norm 不属于任何 DecoderLayer，单独对齐到参考 RMSNorm。
            from xtuner.v1.module.decoder_layer.deepseek_v41 import reference

            self.norm.rms_norm_fn = reference.rms_norm
        if self.config.freeze_backbone:
            for backbone_module in (self.embed_tokens, self.layers, self.norm, self.lm_head):
                backbone_module.requires_grad_(False)
        if self.mtp is not None and not self._dspark_training_enabled:
            self.mtp.requires_grad_(False)

    @override
    @torch.no_grad()
    def init_weights(self) -> None:
        super().init_weights()
        for module in self.modules():
            if isinstance(module, DeepseekV41NoAuxRouter) and module.vision_bias:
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

    @override
    def _build_stack_hooks(self) -> StackHooks[Any, Any]:
        dspark = self.config.dspark
        return DeepseekV41StackHooks(
            hc_mult=self.config.hc.hc_mult,
            alignment=self._compression_alignment(),
            compression_ratios=self.config.attention.compress_ratios[: self.config.num_hidden_layers],
            kv_source_layer_ids=self.config.attention.kv_source_layer_ids,
            row_state=self._row_state,
            shard_state=self._shard_row_state,
            dspark_target_layer_ids=dspark.target_layer_ids if dspark is not None else (),
            detach_dspark_target=dspark.detach_target_features if dspark is not None else True,
            router_vision_bias=self._router_vision_bias,
        )

    @override
    def build_layers(self, config: "DeepseekV41Config") -> nn.ModuleDict:  # type: ignore[override]
        layers = nn.ModuleDict()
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
                router_config=config.router,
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
                reference_numerics=config.reference_numerics,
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
                router_config=config.router,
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

    def _compression_alignment(self) -> int:
        """The alignment of a packed row: the least common multiple of the compression ratios."""
        ratios = [ratio for ratio in self.config.attention.compress_ratios[: self.config.num_hidden_layers] if ratio]
        return math.lcm(*ratios)

    def _image_mask(self, mm_token_type_ids: torch.Tensor | None) -> torch.Tensor | None:
        """Bool mask of non-text (image-span) tokens when the router carries an
        image bias."""
        if mm_token_type_ids is None or not self._router_vision_bias:
            return None
        return mm_token_type_ids > ModalityId.TEXT

    @property
    def _has_window_only_layer(self) -> bool:
        ratios = self.config.attention.compress_ratios[: self.config.num_hidden_layers]
        return any(ratio == 0 for ratio in ratios)

    def _precompute_static_row_fields(
        self,
        *,
        state: CSA2State,
        position_ids: torch.Tensor | None,
        row_position_ids: torch.Tensor | None,
        doc_real_spans: tuple[tuple[int, int], ...],
        query_start: int,
        sequence: int,
        row_length: int,
    ) -> dict[str, Any]:
        """Static per-forward tensors shared by every layer of the stack.

        Precomputes the two rope cos/sin tables (window base without scaling and the compressed base with YaRN), the
        CPU-known valid-query map, and, when the stack has window-only layers, the window-only sparse slots with their
        cuDNN-backward compaction.
        """
        assert state.token_valid is not None
        device = state.token_valid.device
        valid_rows_chunks: list[tuple[int, int]] = []
        for span_begin, span_end in doc_real_spans:
            begin = max(span_begin, query_start)
            end = min(span_end, query_start + sequence)
            if end > begin:
                valid_rows_chunks.append((begin - query_start, end - query_start))
        num_valid = sum(end - begin for begin, end in valid_rows_chunks)
        has_invalid_query = num_valid < sequence
        all_invalid_query = num_valid == 0
        valid_query_rows: torch.Tensor | None = None
        if has_invalid_query and not all_invalid_query:
            valid_query_rows = torch.cat(
                [torch.arange(begin, end, dtype=torch.long) for begin, end in valid_rows_chunks]
            ).to(device)
        window_cos = window_sin = row_cos = row_sin = None
        if position_ids is not None:
            rope_dim = self.config.attention.qk_rope_head_dim
            window_cos, window_sin = rope_cos_sin(
                position_ids, dim=rope_dim, theta=self.config.attention.rope_theta, scaling=None
            )
            if row_position_ids is None:
                row_position_ids = position_ids
            row_cos, row_sin = rope_cos_sin(
                row_position_ids,
                dim=rope_dim,
                theta=self.config.attention.compress_rope_theta,
                scaling=self.config.attention.rope_scaling,
            )
        window_slots = window_compacted_topk_idxs = window_topk_length = None
        if self._has_window_only_layer and position_ids is not None:
            positions = torch.arange(sequence, device=device, dtype=torch.long) + query_start
            window_slots = (
                plan_sparse_slots(
                    token_valid=state.token_valid,
                    seq_ids=state.seq_ids,
                    position_ids=position_ids,
                    positions=positions,
                    window_size=self.config.attention.sliding_window,
                    window_length=row_length,
                    topk_indices=None,
                    kv_token_valid=state.row_token_valid,
                    kv_seq_ids=state.row_seq_ids,
                )
                .to(torch.int32)
                .contiguous()
            )
            window_compacted_topk_idxs, window_topk_length = compact_cudnn_topk_indices(window_slots[0])
        return {
            "window_cos": window_cos,
            "window_sin": window_sin,
            "row_cos": row_cos,
            "row_sin": row_sin,
            "doc_real_spans": doc_real_spans,
            "valid_query_rows": valid_query_rows,
            "has_invalid_query": has_invalid_query,
            "all_invalid_query": all_invalid_query,
            "window_slots": window_slots,
            "window_compacted_topk_idxs": window_compacted_topk_idxs,
            "window_topk_length": window_topk_length,
        }

    def _row_state(self, seq_ctx: SequenceContext, row: AlignedRow | None) -> CSA2State:
        """Build the per-forward CSA² state of the row the stack runs on,
        including Engram hash rows."""
        if row is None:
            state, input_ids = initial_state(seq_ctx), seq_ctx.input_ids
            offsets = state.doc_offsets
            assert offsets is not None
            doc_real_spans: tuple[tuple[int, int], ...] = tuple(zip(offsets[:-1], offsets[1:]))
        else:
            state, input_ids = row.state, row.context.input_ids
            doc_real_spans = row.doc_real_spans
        image_mask = self._image_mask(seq_ctx.mm_token_type_ids)
        if image_mask is not None and row is not None:
            image_mask = row.gather(image_mask).bool()
        position_ids = row.context.position_ids if row is not None else seq_ctx.position_ids
        hash_ids = None
        if self.engram_hash is not None:
            assert state.token_valid is not None and input_ids is not None
            token_mask = state.token_valid if image_mask is None else state.token_valid & ~image_mask
            hash_ids = self.engram_hash(input_ids, token_mask=token_mask, sequence_ids=state.seq_ids)
        assert state.token_valid is not None
        sequence = state.token_valid.shape[1]
        static_fields = self._precompute_static_row_fields(
            state=state,
            position_ids=position_ids,
            row_position_ids=position_ids,
            doc_real_spans=doc_real_spans,
            query_start=0,
            sequence=sequence,
            row_length=sequence,
        )
        return replace(
            state,
            engram_hash_ids=hash_ids,
            image_mask=image_mask,
            position_ids=position_ids,
            **static_fields,
        )

    def _shard_row_state(self, seq_ctx: SequenceContext, shard: ShardAlignedRow) -> CSA2State:
        """Build the CSA² state of a rank's stretch of the aligned row from its
        split context."""
        maps = shard.maps
        raw_input_ids = seq_ctx._raw_input_ids
        caller_length = seq_ctx._shard_size * shard.sp_mesh.size()
        mask = torch.ones(caller_length, dtype=torch.bool, device=maps.source.device)
        mask[caller_length - shard.num_padding :] = False
        kept = maps.source >= 0
        source = maps.source.clamp_min(0)
        token_valid_full = torch.where(kept, mask[source], False)
        seq_ids_full = document_ids(maps.offsets, maps.length, token_valid_full)
        stretch = slice(shard.start, shard.start + shard.length)

        image_mask = self._image_mask(seq_ctx.mm_token_type_ids)
        if image_mask is not None:
            image_mask = shard.gather(image_mask).bool()

        hash_ids = None
        if self.engram_hash is not None:
            assert raw_input_ids is not None
            ids = torch.where(kept, raw_input_ids[0, source], 0)
            # 与 _row_state 一致屏蔽图像 token 及其回溯；image_mask 是本 rank 的 stretch，先 all-gather 回整行。
            token_mask_full = (
                token_valid_full
                if image_mask is None
                else token_valid_full & ~all_gather_stretch(image_mask.to(torch.uint8), shard).bool()
            )
            hash_ids = self.engram_hash(ids, token_mask=token_mask_full, sequence_ids=seq_ids_full)[:, stretch]

        position_ids = shard.gather(seq_ctx.position_ids) if seq_ctx.position_ids is not None else None
        row_position_ids = all_gather_stretch(position_ids, shard) if position_ids is not None else None
        doc_real_spans = tuple((aligned_start, aligned_start + tokens) for _, aligned_start, tokens in maps.documents)
        state = CSA2State(
            token_valid=token_valid_full[:, stretch],
            seq_ids=seq_ids_full[:, stretch],
            image_mask=image_mask,
            doc_offsets=maps.offsets,
            engram_hash_ids=hash_ids,
            row_token_valid=token_valid_full,
            row_seq_ids=seq_ids_full,
            query_start=shard.start,
            shard=shard,
            position_ids=position_ids,
        )
        static_fields = self._precompute_static_row_fields(
            state=state,
            position_ids=position_ids,
            row_position_ids=row_position_ids,
            doc_real_spans=doc_real_spans,
            query_start=shard.start,
            sequence=shard.length,
            row_length=maps.length,
        )
        return replace(state, **static_fields)

    @override
    def build_loss_ctx_batch(  # type: ignore[override]
        self,
        data_batch: list["ColateItem"],
        sp_mesh: DeviceMesh | None = None,
    ) -> list[MoELossContextDict]:
        res = super().build_loss_ctx_batch(data_batch, sp_mesh)
        res_dicts = cast("list[dict[str, Any]]", res)
        if not self._dspark_training_enabled or self.config.dspark is None:
            for loss_ctx_dict in res_dicts:
                loss_ctx_dict["dspark"] = None
            return res

        dspark_loss_cfg = DeepseekV41DSparkLossConfig(
            ignore_idx=self.config.lm_loss_cfg.ignore_idx,
            dspark=self.config.dspark,
            reference_numerics=self.config.reference_numerics,
        )
        model_device = next(self.parameters()).device
        first_data: dict[str, Any] = data_batch[0]  # type: ignore[assignment]
        first_ctx = dspark_loss_cfg.build(data=first_data, sp_mesh=sp_mesh, device=model_device)
        if first_ctx is not None:
            raw_contexts = [first_ctx] + [
                dspark_loss_cfg.build(data=data, sp_mesh=sp_mesh, device=model_device)
                for data in cast("list[dict[str, Any]]", data_batch[1:])
            ]
            dspark_ctx_list = DeepseekV41DSparkLossContext.build_batches(
                cast("list[DeepseekV41DSparkLossContext]", raw_contexts),
                cu_seq_lens_list=[data["seq_ctx"].cu_seq_lens_k for data in data_batch],
                sp_mesh=sp_mesh,
            )
            for idx, dspark_ctx in enumerate(dspark_ctx_list):
                res_dicts[idx]["dspark"] = dspark_ctx
        else:
            for loss_ctx_dict in res_dicts:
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
        """Run the cache-free DSpark stages ``mtp.0`` ..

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
        global_row_index: int | None = None,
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
            anchor_positions, block_keep_mask = sample_anchor_positions(
                seq_len=sequence,
                loss_mask=loss_mask,
                num_anchors=dspark.num_anchors,
                tokens_per_anchor=dspark.tokens_per_anchor,
                prioritize_spans=dspark.prioritize_spans,
                device=input_ids.device,
                doc_remaining=doc_remaining if packed else None,
                generator=dspark.anchor_generator(input_ids.device, global_row_index),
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
        output: dict[str, Any],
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
            router_logits_out = output.get("router_logits")
            router_weights_out = output.get("router_weights")
            for layer_key, r_logits in backbone_out.router_logits.items():
                if router_logits_out is not None:
                    router_logits_out[layer_key] = self._maybe_offload_router(r_logits)
            for layer_key, r_weights in backbone_out.router_weights.items():
                if router_weights_out is not None:
                    router_weights_out[layer_key] = self._maybe_offload_router(r_weights)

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
        return cast("torch.Tensor", dspark_loss), ModelForwardExtraLogInfo(dspark_extra)

    @override
    def _forward(
        self,
        seq_ctx: SequenceContext,
        loss_ctx: MoELossContextDict | None,
        return_router_logits: bool = False,
    ) -> MoEModelOutputs:
        raw_loss_ctx = cast("dict[str, Any] | None", loss_ctx)
        dspark_ctx = (
            cast("DeepseekV41DSparkLossContext | None", raw_loss_ctx.get("dspark"))
            if raw_loss_ctx is not None
            else None
        )
        run_dspark = self._dspark_training_enabled and dspark_ctx is not None
        if not run_dspark and not self.config.freeze_backbone:
            return super()._forward(seq_ctx, loss_ctx, return_router_logits=return_router_logits)

        position_ids = seq_ctx.position_ids
        assert position_ids is not None, "DeepSeek-V4.1 forward requires position_ids"
        backbone_trainable = any(
            p.requires_grad for m in (self.embed_tokens, self.layers, self.norm, self.lm_head) for p in m.parameters()
        )
        if not backbone_trainable and seq_ctx.inputs_embeds is not None and seq_ctx.inputs_embeds.requires_grad:
            backbone_trainable = True
        backbone_grad_ctx = contextlib.nullcontext() if backbone_trainable else torch.no_grad()

        keep_router = self.config.return_router_results or return_router_logits
        output: dict[str, Any] = {
            "router_logits": {} if keep_router else None,
            "router_weights": {} if keep_router else None,
        }
        self._mark_dynamic(seq_ctx)
        balancing_ctx, z_ctx = self._extract_aux_loss_ctx(loss_ctx)
        balancing_ctx = cast("BalancingLossContext | None", balancing_ctx)
        z_ctx = cast("ZLossContext | None", z_ctx)
        nonpad_indices = torch.nonzero(seq_ctx.mask, as_tuple=True)[1]
        non_pad_token = nonpad_indices.numel()
        num_tokens_global, z_world_size = self._z_loss_dist_token_count(z_ctx, non_pad_token, seq_ctx.mask.device)

        hooks = cast("DeepseekV41StackHooks", self.stack_hooks)
        hooks.captured_dspark_targets.clear()
        hooks.dspark_capture_enabled = run_dspark
        dspark_target: torch.Tensor | None = None
        try:
            with backbone_grad_ctx:
                # VL 行同时携带 input_ids（供 Engram 哈希）与写入了图像特征的 inputs_embeds。
                if seq_ctx.inputs_embeds is not None:
                    hidden_states = seq_ctx.inputs_embeds.clone()
                else:
                    assert seq_ctx.input_ids is not None
                    hidden_states = self.embed_tokens(seq_ctx.input_ids)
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
                dspark_target = hooks.captured_dspark_targets.pop(0) if hooks.captured_dspark_targets else None
                hidden_states = self.norm(hidden_states)
                lm_loss_ctx = loss_ctx["lm"] if loss_ctx is not None else None
                loss, (logits, extra_info) = self.lm_head(hidden_states, lm_loss_ctx)  # type: ignore[arg-type]
        finally:
            hooks.dspark_capture_enabled = False
            # 目标特征在 detach=False 时挂着主干 autograd 图，正常与异常出口都不得留在 hooks 上跨步持有。
            hooks.captured_dspark_targets.clear()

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

        if keep_router and output["router_logits"] is not None:
            for layer_name, router_logits in output["router_logits"].items():
                output["router_logits"][layer_name] = router_logits.detach().unsqueeze(0)

        return MoEModelOutputs(**output)

    @override
    def _micro_batch_forward(
        self,
        seq_ctx_list: list[SequenceContext],
        loss_ctx_list: list[MoELossContextDict],
        return_router_logits: bool = False,
    ) -> MoEModelOutputs:
        if self._dspark_training_enabled or self.config.freeze_backbone:
            raise NotImplementedError("DeepSeek-V4.1 DSpark training runs single rows (intra_layer_micro_batch=1)")
        return super()._micro_batch_forward(seq_ctx_list, loss_ctx_list, return_router_logits=return_router_logits)

    def _engram_tables(self) -> list[EngramTable]:
        """The Engram tables of the built layers."""
        tables = []
        for module in self.layers.values():
            layer = unwrap_checkpoint(module)
            engram = getattr(layer, "engram", None)
            if isinstance(engram, DeepseekV41Engram):
                tables.append(engram.embed)
        return tables

    def _shard_engram_tables(self, device: str = DEVICE) -> None:
        """Split every Engram table by rows over the ranks, once, outside
        FSDP."""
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
        # Keep the mesh actually attached to the weights: repeated names reuse the existing mesh.
        self.engram_mesh = cast(DTensor, tables[0].weight).device_mesh
        self.engram_tables_split = True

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
            cast(FSDPModule, prev_stage).set_modules_to_forward_prefetch([cast(FSDPModule, next_stage)])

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
        if offload_policy is not None:
            raise NotImplementedError(
                "CPU offload is not supported: the Engram tables are split outside FSDP and stay on the device"
            )
        # The tables have to be split before the first `fully_shard` call reads the layers.
        self._shard_engram_tables()
        if module is None and self.mtp is not None:
            self._shard_dspark_stages(mesh, offload_policy)
        super()._fully_shard(mesh, reshard_after_forward, offload_policy, module)

    @override
    def _fsdp_ignored_params(self, module: nn.Module) -> set[nn.Parameter]:
        """Leave the row-split Engram tables out of FSDP sharding and dtype
        casts."""
        split = {id(table.weight) for table in self._engram_tables() if table.is_sharded}
        return {parameter for parameter in module.parameters() if id(parameter) in split}

    def _prepare_hf_save_params(
        self, hf_dir: Path, safetensors_prefix: str
    ) -> tuple[list[tuple[torch.Tensor, LoadSpec]], dict[str, str]]:
        params, weight_map = super()._prepare_hf_save_params(hf_dir, safetensors_prefix)
        if not self.engram_tables_split:
            if any(table.is_sharded for table in self._engram_tables()):
                raise RuntimeError("Finish splitting the Engram tables before exporting the model")
            return params, weight_map

        # A released table is ~183 GiB in BF16 and cannot be gathered whole. Write its row shards
        # straight into one single-key safetensors file before the ordinary snapshot is staged.
        remaining = []
        for param, spec in params:
            if not spec.name.endswith(".engram.embed.weight"):
                remaining.append((param, spec))
                continue
            (key,) = spec.global_hf_keys
            match = re.search(r"layers\.(\d+)\.engram\.embed\.weight$", spec.name)
            assert match is not None, f"Unexpected Engram weight name: {spec.name}"
            filename = f"{safetensors_prefix}-engram-{match.group(1)}.safetensors"
            dtype = self.precision.save_dtype(spec.name, param.dtype, is_buffer=False)
            save_engram_rows(hf_dir / filename, key, param, dtype, self.config.hf_save_cfg.bucket_size)
            if dist.get_rank() == 0:
                weight_map[key] = filename
        return remaining, weight_map

    def _write_hf_index(self, hf_dir: Path, weight_map: Mapping[str, str]) -> None:
        # Both sync and async exports have the global key set here; config.json was written just before.
        path = hf_dir / "config.json"
        if path.is_file():
            raw = json.loads(path.read_text(encoding="utf-8"))
            if raw.get("model_type") == "deepseek_v41":
                _align_export_config(raw, weight_map)
                path.write_text(json.dumps(raw, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        super()._write_hf_index(hf_dir, weight_map)

    def _block_hf_keys(self, prefix: str, tail: str, n_routed_experts: int, *, allow_engram: bool) -> list[str]:
        """Map one composed block's parameter tail (``mlp.*`` / ``attn_hc.*`` /
        ``self_attn.*``) to HF names."""
        hc_match = re.fullmatch(r"(attn_hc|ffn_hc)\.(fn|base|scale)", tail)
        if hc_match is not None:
            site = "attn" if hc_match.group(1) == "attn_hc" else "ffn"
            tail = f"hc_{site}_{hc_match.group(2)}"
        elif tail == "input_layernorm.weight":
            tail = "attn_norm.weight"
        elif tail == "post_attention_layernorm.weight":
            tail = "ffn_norm.weight"
        elif tail.startswith("self_attn."):
            tail = "attn." + tail[len("self_attn.") :]
        elif tail == "mlp.gate.weight":
            tail = "ffn.gate.weight"
        elif tail == "mlp.gate.router.e_score_correction_bias":
            tail = "ffn.gate.bias"
        elif tail == "mlp.gate.router.e_score_correction_bias_vl":
            tail = "ffn.gate.bias_vl"
        elif tail.startswith("mlp.shared_experts."):
            # XTuner names the shared expert like a gated MLP; the release names the projections
            # w1 (gate), w3 (up) and w2 (down).
            tail = "ffn." + tail[len("mlp.") :]
            for xtuner_name, released_name in (("gate_proj", "w1"), ("up_proj", "w3"), ("down_proj", "w2")):
                tail = tail.replace(f".{xtuner_name}.", f".{released_name}.")
        elif tail.startswith("mlp.experts."):
            tail = "ffn." + tail[len("mlp.") :]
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

    @override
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
        """Checkpoint keys this build legitimately omits (vision side, unbuilt
        draft stages, unbuilt image bias)."""
        if _UNBUILT_CHECKPOINT_KEY.match(key):
            return True
        if key.startswith("mtp."):
            if self.mtp is None:
                return True
            mtp_match = re.match(r"^mtp\.(\d+)\.", key)
            if mtp_match is not None and int(mtp_match.group(1)) >= len(self.mtp):
                return True
        if _UNBUILT_IMAGE_BIAS_KEY.match(key):
            if key.startswith("mtp.") and (self.mtp is None or int(key.split(".")[1]) >= len(self.mtp)):
                return True
            return not self._router_vision_bias
        return False

    @override
    def from_hf(
        self,
        hf_path: str | Path,
        strict: bool = True,
        *,
        load_device: torch.device | str | None = None,
    ) -> tuple[set[str], set[str], set[str]]:
        """Read a released checkpoint, then rebuild the buffers of the Engram
        hash."""
        loaded = super().from_hf(hf_path, strict=strict, load_device=load_device)
        if self.engram_hash is not None:
            self.engram_hash.init_weights()
        return loaded

    @override
    def _prepare_head_load(self, checkpoint_loader: HFCheckpointLoader) -> HeadLoadPlan:
        """Let strict loading accept quantized scales and checkpoint tensors
        the text model omits."""
        head_load = super()._prepare_head_load(checkpoint_loader)
        expected = {key for spec in self.load_spec_mapping.values() for key in spec.global_hf_keys}
        scales = {
            key.removesuffix(".weight") + ".scale"
            for key in expected
            if _QUANTIZED_WEIGHT.match(key) and key.removesuffix(".weight") + ".scale" in checkpoint_loader.weight_map
        }
        tolerated = {
            key for key in checkpoint_loader.weight_map if key not in expected and self._is_unbuilt_checkpoint_key(key)
        } | scales
        return HeadLoadPlan(head_load.allowed_missing, head_load.allowed_extra | tolerated)

    @override
    def _load_hf_param(
        self, param: torch.Tensor, load_spec: LoadSpec, checkpoint_loader: HFCheckpointLoader
    ) -> list[str]:
        mesh = self.engram_mesh
        if mesh is None or not load_spec.name.endswith(".engram.embed.weight"):
            return super()._load_hf_param(param, load_spec, checkpoint_loader)
        # The table is split by rows: this rank reads its own rows only instead of the whole table.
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
        """Read one released tensor, decoding the release's ``.scale``
        companion when quantized."""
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
        moe_act_fn_cfg (MoEActFnConfig): Activation of the routed experts; computes in FP32 with
            routing weights inside the activation and rounds once, like the shared experts.
        attention (CSA2Config): CSA² attention schedule.
        router (DeepseekV41NoAuxRouterConfig): ``sqrtsoftplus`` router whose correction bias stays
            frozen. The release routes without groups (``n_group=topk_group=1``).
        balancing_loss_cfg (BalancingLossConfig | None): The model is auxiliary-loss free.
        mtp_config (MTPConfig | None): Leave ``None``; sequential MTP is replaced by native DSpark.
        dspark (DeepseekV41MTPConfig | None): Native parallel DSpark draft stages (``mtp.*``).
        freeze_backbone (bool): Freeze embeddings, backbone layers, final norm and LM head so only
            the draft (and any unfrozen vision side feeding ``inputs_embeds``) trains.
        hc (SinglePassHCConfig): Single-pass mHC residual streams.
        engram (EngramConfig | None): Engram conditional memory; ``None`` disables it.
        freeze_engram_tables (bool): Leave the Engram tables out of training.
        reference_numerics (bool): Use FP32 reference norms/HC/SwiGLU, expert-order combine and
            full-width projections for numerical comparisons.
        dispatcher (str | None): Expert dispatcher; when unset, uses TorchAll2All (``"all2all"``,
            ``TorchAll2AllDispatcher``) for ``ep_size > 1`` — which supports ``router_weight_in_activation=True``
            with FP32 combine — and Naive for ``ep_size == 1``; ``"deepep"`` and ``"agrs"`` are opt-in.
        router_projection_block_size (int): Row count of every GEMM of the FP32 router projection;
            ``0`` keeps the native row count.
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
    router: NoAuxRouterConfig = DeepseekV41NoAuxRouterConfig(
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

    @property
    def layers_type(self) -> list[str]:  # type: ignore[override]
        """Every backbone layer is an attention layer; the window is part of
        the attention."""
        return ["full_attention"] * self.num_hidden_layers

    def build(self) -> DeepseekV41:
        """Validate the layer schedule and build the text backbone."""
        attention = self.attention
        if len(attention.compress_ratios) < self.num_hidden_layers:
            raise ValueError("compress_ratios must cover every backbone layer")
        clip_limit = self.moe_act_fn_cfg.clip_limit
        if clip_limit is not None and clip_limit != self.swiglu_limit:
            raise ValueError("moe_act_fn_cfg.clip_limit must equal swiglu_limit: every SwiGLU clamps alike")
        if self.compile_cfg:
            raise NotImplementedError(
                "torch.compile is not validated for DeepSeek-V4.1; leave compile_cfg=None (eager) or False."
            )
        if self.float8_cfg is not None and self.float8_cfg.enable_float8:
            raise NotImplementedError("FP8 training is not validated for DeepSeek-V4.1; set float8_cfg=None.")
        if self.mtp_config is not None:
            raise NotImplementedError(
                "DeepSeek-V4.1 uses native DSpark (`dspark=DeepseekV41MTPConfig(...)`) instead of "
                "sequential MTP `mtp_config`; set mtp_config=None."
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
        if self.reference_numerics and self.router_compute_dtype != "float32":
            raise ValueError("reference_numerics requires router_compute_dtype='float32'")
        if self.reference_numerics and (self.hc.projection_block_size or self.router_projection_block_size):
            raise ValueError("reference_numerics uses the aligned row width instead of fixed projection blocks")
        # Source and Engram layers beyond the last backbone layer are not built: that is what a crop
        # of the first layers of the release looks like.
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
        """Read the released ``config.json`` directly (its ``model_type`` is
        unknown to pinned transformers).

        Args:
            hf_path (str | Path): Model directory.
            enable_mtp (bool): Populate ``dspark`` from ``config.json`` when True; leave False for
                backbone-only crops that omit ``mtp.*`` weights.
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
            router=DeepseekV41NoAuxRouterConfig(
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
        """The source configuration is copied and aligned with the exported
        weights on save."""
        return None


__all__ = [
    "DeepseekV41",
    "DeepseekV41Config",
    "DeepseekV41MTPConfig",
    "DeepseekV41DSparkConfig",
    "FLASH_ATTENTION",
    "FLASH_ENGRAM",
]
