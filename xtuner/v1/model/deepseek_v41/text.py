# Copyright (c) OpenMMLab. All rights reserved.
"""DeepSeek-V4.1-Flash text model: CSA² blocks with single-pass mHC, Engram and
MoE, built on 8A ``StackHooks`` and the composed ``DeepseekV41DecoderLayer``.

The residual stream is ``hc_mult`` streams wide from the embedding to the final collapse. Each block
takes the ``pre`` mixing weights the previous site left and returns its own for the next block. The
main KV, the indexer keys and the selection travel in the tensor-only ``_DeepseekV41Carry`` across
layers, while row layout, document offsets and Engram hash rows live in plain ``__slots__``
``_DeepseekV41StaticMeta``. The stack loops and draft dispatch are owned by ``TransformerBackbone``,
so Domino micro-batches, aux-loss stats and activation offload stay on the shared backbone path.

With ``router.vision_bias`` on, tokens inside image spans route with a bias of their own and take
no part in Engram; the vision-language compose model writes their features into ``seq_ctx.inputs_embeds``
while ``seq_ctx.input_ids`` stays available for Engram hashing. ``config.dspark`` builds the native
parallel DSpark drafter (``mtp.*``), trained alongside the target or alone with ``freeze_backbone``.
"""

import math
import re
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple, cast

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.tensor import DTensor
from typing_extensions import Self, override

from xtuner.v1.config import FSDPConfig
from xtuner.v1.data_proto import ModalityId, SequenceContext
from xtuner.v1.loss import BalancingLossConfig
from xtuner.v1.model_core import (
    DecoderLayerDict,
    MoEConfig,
    StackHooks,
    TorchCompileOption,
    unwrap_checkpoint,
)
from xtuner.v1.model_core.moe import MoE, MoELossContextDict, MoEModelOutputs
from xtuner.v1.model_hf import CheckpointIO, bind_hf_checkpoint_io
from xtuner.v1.module.mtp import MTPConfig
from xtuner.v1.module.residual import SinglePassHCConfig, hc_collapse
from xtuner.v1.module_core.decoder_layer.dense_mlp import DenseMLPConfig
from xtuner.v1.module_core.decoder_layer.draft_head import DraftHead
from xtuner.v1.module_core.decoder_layer.moe_components import MoEActFnConfig
from xtuner.v1.module_core.decoder_layer.moe_ffn import LayerForwardOutput, MoEFFNConfig
from xtuner.v1.module_core.rms_norm import RMSNormConfig
from xtuner.v1.utils.device import get_device
from xtuner.v1.utils.dist_utils import get_device_mesh

from .csa2.config import DEFAULT_ROPE_SCALING, CSA2Config
from .csa2.sequence import (
    AlignedRow,
    CSA2Carry,
    CSA2StaticMeta,
    ShardAlignedRow,
    compression_aligned_row,
    document_ids,
    initial_state,
    shard_aligned_row,
)
from .csa2.sequence_parallel import all_gather_stretch
from .decoder_layer import (
    DeepseekV41DecoderLayer,
    DeepseekV41LayerCtx,
    DeepseekV41LayerExtra,
    build_v41_layer_components,
)
from .dspark import (
    DeepseekV41DSpark,
    DeepseekV41DSparkBackboneOutput,
    DeepseekV41DSparkConfig,
    DeepseekV41DSparkForwardOutput,
    DeepseekV41DSparkLossConfig,
    DeepseekV41DSparkLossContext,
    DeepseekV41MTPConfig,
    DeepseekV41MTPStage,
    build_eval_mask,
    context_doc_ids,
    prepare_dspark_targets,
    sample_anchor_positions,
)
from .engram import DeepseekV41Engram, EngramConfig, EngramNgramHash, EngramTable, load_token_map
from .engram_io import DeepseekV41CheckpointExtension, build_hf_weight_adapter
from .router import DeepseekV41NoAuxRouterConfig


if TYPE_CHECKING:
    from xtuner.v1.datasets.collator import ColateItem


DEVICE = get_device()


class _DeepseekV41StaticMeta(CSA2StaticMeta):
    """Plain ``__slots__`` per-forward metadata: never ``@dataclass`` nor a PyTree node.

    Extends :class:`CSA2StaticMeta` with the row plan the router restores to the caller's layout.
    """

    __slots__ = ("plan",)

    def __init__(self, state: CSA2StaticMeta, plan: AlignedRow | ShardAlignedRow | None) -> None:
        super().__init__(
            token_valid=state.token_valid,
            seq_ids=state.seq_ids,
            image_mask=state.image_mask,
            doc_offsets=state.doc_offsets,
            doc_spans=state.doc_spans,
            engram_hash_ids=state.engram_hash_ids,
            row_token_valid=state.row_token_valid,
            row_seq_ids=state.row_seq_ids,
            query_start=state.query_start,
            shard=state.shard,
            position_ids=state.position_ids,
        )
        self.plan = plan


class _DeepseekV41Carry(NamedTuple):
    """Tensor-only cross-layer dynamic payload tracked by reentrant activation checkpointing."""

    pre_mix: torch.Tensor | None = None
    csa2: CSA2Carry = CSA2Carry()
    dspark_targets: tuple[torch.Tensor | None, ...] = ()


class DeepseekV41StackHooks(StackHooks[_DeepseekV41StaticMeta, _DeepseekV41Carry]):
    """Drive CSA² row layout, Engram hashing, ``pre_mix`` handoff and ``CSA2Carry`` on ``MoE``'s stack loops.

    ``carry`` is a tensor-only ``NamedTuple`` so reentrant activation checkpointing keeps autograd
    edges for ``pre_mix`` and the shared CSA² KV/index tensors across layers. ``build_layer_ctx`` passes
    the read-only ``static_meta`` and tensor ``csa2`` carry straight into the layer without rebuilding
    a dataclass state.
    """

    def __init__(
        self,
        *,
        hc_mult: int,
        alignment: int,
        row_state: Callable[[SequenceContext, AlignedRow | None], CSA2StaticMeta],
        shard_state: Callable[[SequenceContext, ShardAlignedRow], CSA2StaticMeta],
        dspark_target_layer_ids: Sequence[int] = (),
        detach_dspark_target: bool = True,
        router_vision_bias: bool = False,
    ) -> None:
        self.hc_mult = hc_mult
        self._dspark_target_layer_ids = tuple(dspark_target_layer_ids)
        self._dspark_target_layer_set = {i for i in dspark_target_layer_ids if i >= 0}
        self._target_slot_index = {layer_id: pos for pos, layer_id in enumerate(self._dspark_target_layer_ids)}
        self._detach_dspark_target = detach_dspark_target
        self._router_vision_bias = router_vision_bias
        self.alignment = alignment
        self._row_state_fn = row_state
        self._shard_state_fn = shard_state

    def before_stack(
        self, hidden_states: torch.Tensor, seq_ctx: SequenceContext
    ) -> tuple[torch.Tensor, _DeepseekV41StaticMeta, _DeepseekV41Carry]:
        types = seq_ctx.mm_token_type_ids
        if self._router_vision_bias and seq_ctx.inputs_embeds is None and types is not None:
            # 图像路由偏置开启时，图像 span 只能填视觉侧产出的 embeddings，不能退化成纯文本词嵌入。
            if bool((types > ModalityId.TEXT).any()):
                raise ValueError(
                    "A row with image spans needs its embeddings, with what the vision side made of the images in them"
                )
        streams = hidden_states.unsqueeze(-2).expand(*hidden_states.shape[:-1], self.hc_mult, -1).contiguous()
        # ``-1`` 目标特征在调用方行/分片布局的流均值处捕获（gather 进对齐行之前），随本次栈的 carry 局部传递。
        slots: list[torch.Tensor | None] = [None] * len(self._dspark_target_layer_ids)
        if -1 in self._target_slot_index:
            first = streams.detach() if self._detach_dspark_target else streams
            slots[self._target_slot_index[-1]] = first.mean(dim=-2)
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
        return streams, static_meta, _DeepseekV41Carry(dspark_targets=tuple(slots))

    def build_layer_ctx(
        self, layer_idx: int, static_meta: _DeepseekV41StaticMeta | None, carry: _DeepseekV41Carry | None
    ) -> DeepseekV41LayerCtx:
        assert static_meta is not None and carry is not None
        return DeepseekV41LayerCtx(
            pre_mix=carry.pre_mix,
            static_meta=static_meta,
            carry=carry.csa2,
            capture_dspark_feature=layer_idx in self._dspark_target_layer_set,
            detach_dspark_feature=self._detach_dspark_target,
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
        features = carry.dspark_targets if carry is not None else (None,) * len(self._dspark_target_layer_ids)
        if static_meta is not None and layer_idx in self._dspark_target_layer_set:
            # 层内 ``dspark_feature`` 在栈的对齐行布局，按 ``plan`` 还原回调用方行/分片布局，无 SP 集合通信。
            feature = extra.dspark_feature
            assert isinstance(feature, torch.Tensor)
            if static_meta.plan is not None:
                feature = static_meta.plan.restore(feature)
            slots = list(features)
            slots[self._target_slot_index[layer_idx]] = feature
            features = tuple(slots)
        next_carry = _DeepseekV41Carry(
            pre_mix=extra.pre_mix,
            csa2=extra.csa2_carry,
            dspark_targets=features,
        )
        return hidden_states, next_carry

    def after_stack(
        self, hidden_states: torch.Tensor, static_meta: _DeepseekV41StaticMeta | None, carry: _DeepseekV41Carry | None
    ) -> torch.Tensor:
        # final norm 与 mtp_block 只读单流：先用最后一站 pre 折叠，再映射回调用方的行/分片布局。
        assert carry is not None and carry.pre_mix is not None
        collapsed = hc_collapse(hidden_states, carry.pre_mix)
        if static_meta is not None and static_meta.plan is not None:
            return static_meta.plan.restore(collapsed)
        return collapsed

    @override
    def extract_draft_context(
        self, static_meta: _DeepseekV41StaticMeta | None, carry: _DeepseekV41Carry | None
    ) -> torch.Tensor | None:
        # 无状态交接：目标特征只挂在本次栈调用的不可变 carry 上，不在 hooks 实例上跨步残留。
        if carry is None or not carry.dspark_targets or any(f is None for f in carry.dspark_targets):
            return None
        return torch.cat([f for f in carry.dspark_targets if f is not None], dim=-1)


class DeepseekV41(MoE):
    """DeepSeek-V4.1-Flash text backbone on 8A ``StackHooks``."""

    decoder_layer_cls = DeepseekV41DecoderLayer

    config: "DeepseekV41Config"
    # Annotation on purpose, no class-level default: `nn.Module` keeps submodules outside the
    # instance `__dict__`, so a class attribute of the same name would shadow the registered
    # hash module and silently disable Engram.
    engram_hash: EngramNgramHash | None
    mtp: DeepseekV41DSpark | None
    engram_mesh: DeviceMesh | None
    engram_tables_split: bool

    def __init__(
        self,
        config: "DeepseekV41Config",
        *,
        hf_weight_adapter: Any = None,
        weight_dequantizer: Any = None,
        checkpoint_io: CheckpointIO | None = None,
    ) -> None:
        if checkpoint_io is None:
            checkpoint_io = bind_hf_checkpoint_io(
                cast(Any, self),
                adapter=hf_weight_adapter if hf_weight_adapter is not None else build_hf_weight_adapter(config),
                dequantizer=weight_dequantizer,
                extension=DeepseekV41CheckpointExtension(self),
            )
        super().__init__(config, checkpoint_io=checkpoint_io)

    @property
    @override
    def default_compile_cfg(self) -> dict[str, TorchCompileOption]:
        # The reference path runs eagerly; compiled regions are validated one by one later.
        return {}

    @override
    def get_draft_head(self) -> DraftHead | None:
        return self.mtp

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
        if self.config.freeze_backbone:
            for backbone_module in (self.embed_tokens, self.layers, self.norm, self.lm_head):
                backbone_module.requires_grad_(False)
        if self.mtp is not None and not self._dspark_training_enabled:
            self.mtp.requires_grad_(False)

    @property
    def _dspark_training_enabled(self) -> bool:
        return self.mtp is not None and self.mtp.training_enabled

    @override
    def _build_stack_hooks(self) -> StackHooks[Any, Any]:
        dspark = self.config.dspark
        return DeepseekV41StackHooks(
            hc_mult=self.config.hc.hc_mult,
            alignment=self._compression_alignment(),
            row_state=self._row_state,
            shard_state=self._shard_row_state,
            dspark_target_layer_ids=dspark.target_layer_ids
            if (dspark is not None and self._dspark_training_enabled)
            else (),
            detach_dspark_target=dspark.detach_target_features if dspark is not None else True,
            router_vision_bias=self._router_vision_bias,
        )

    @override
    def build_layers(self, config: "DeepseekV41Config") -> nn.ModuleDict:  # type: ignore[override]
        layers = DecoderLayerDict()
        for layer_idx in range(config.num_hidden_layers):
            components = build_v41_layer_components(
                config,
                layer_idx,
                ep_mesh=self.ep_mesh,
                expert_tp_mesh=self.expert_tp_mesh,
                ep_tp_mesh=self.ep_tp_mesh,
            )
            layer = self.decoder_layer_cls(layer_idx, **components)
            if config.freeze_routers:
                gate = cast(nn.Module, layer.gate)
                gate.requires_grad_(False)
                gate.eval()
            if config.freeze_engram_tables and layer.engram is not None:
                layer.engram.embed.requires_grad_(False)
            layers[str(layer_idx)] = layer
        return layers

    def _build_dspark_stages(self, config: "DeepseekV41Config") -> DeepseekV41DSpark:
        dspark = config.dspark
        assert dspark is not None
        stages: list[DeepseekV41MTPStage] = []
        for stage_idx in range(dspark.num_layers):
            stage = DeepseekV41MTPStage(
                stage_idx=stage_idx,
                dspark_cfg=dspark,
                vocab_size=config.vocab_size,
                config=config,
                ep_mesh=self.ep_mesh,
                expert_tp_mesh=self.expert_tp_mesh,
                ep_tp_mesh=self.ep_tp_mesh,
            )
            if config.freeze_routers:
                gate = cast(nn.Module, stage.gate)
                gate.requires_grad_(False)
                gate.eval()
            stages.append(stage)
        return DeepseekV41DSpark(
            stages,
            dspark_cfg=dspark,
            hc_mult=config.hc.hc_mult,
            sliding_window=config.attention.sliding_window,
            router_async_offload=config.router_async_offload,
        )

    def _compression_alignment(self) -> int:
        """The alignment of a packed row: the least common multiple of the compression ratios."""
        ratios = [ratio for ratio in self.config.attention.compress_ratios[: self.config.num_hidden_layers] if ratio]
        return math.lcm(*ratios)

    def _image_mask(self, mm_token_type_ids: torch.Tensor | None) -> torch.Tensor | None:
        """Bool mask of non-text (image-span) tokens when the router carries an image bias."""
        if mm_token_type_ids is None or not self._router_vision_bias:
            return None
        return mm_token_type_ids > ModalityId.TEXT

    def _row_state(self, seq_ctx: SequenceContext, row: AlignedRow | None) -> CSA2StaticMeta:
        """Build the per-forward CSA² static metadata of the row, including Engram hash rows."""
        if row is None:
            state, input_ids = initial_state(seq_ctx), seq_ctx.input_ids
        else:
            state, input_ids = row.state, row.context.input_ids
        image_mask = self._image_mask(seq_ctx.mm_token_type_ids)
        if image_mask is not None and row is not None:
            image_mask = row.gather(image_mask).bool()
        position_ids = row.context.position_ids if row is not None else seq_ctx.position_ids
        hash_ids = None
        if self.engram_hash is not None:
            assert state.token_valid is not None and input_ids is not None
            token_mask = state.token_valid if image_mask is None else state.token_valid & ~image_mask
            hash_ids = self.engram_hash(input_ids, token_mask=token_mask, sequence_ids=state.seq_ids)
        return state.replace(engram_hash_ids=hash_ids, image_mask=image_mask, position_ids=position_ids)

    def _shard_row_state(self, seq_ctx: SequenceContext, shard: ShardAlignedRow) -> CSA2StaticMeta:
        """Build the CSA² static metadata of a rank's stretch of the aligned row from its split context."""
        maps = shard.maps
        raw_input_ids = seq_ctx._raw_input_ids
        caller_length = seq_ctx.shard_size * shard.sp_mesh.size()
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

        doc_spans = tuple((aligned_start, aligned_start + tokens) for _, aligned_start, tokens in maps.documents)
        return CSA2StaticMeta(
            token_valid=token_valid_full[:, stretch],
            seq_ids=seq_ids_full[:, stretch],
            image_mask=image_mask,
            doc_offsets=maps.offsets,
            doc_spans=doc_spans,
            engram_hash_ids=hash_ids,
            row_token_valid=token_valid_full,
            row_seq_ids=seq_ids_full,
            query_start=shard.start,
            shard=shard,
            position_ids=shard.gather(seq_ctx.position_ids) if seq_ctx.position_ids is not None else None,
        )

    @override
    def build_loss_ctx_batch(  # type: ignore[override]
        self,
        data_batch: list["ColateItem"],
        sp_mesh: DeviceMesh | None = None,
    ) -> list[MoELossContextDict]:
        res = super().build_loss_ctx_batch(cast(Any, data_batch), sp_mesh)
        res_dicts = cast("list[dict[str, Any]]", res)
        if not self._dspark_training_enabled or self.config.dspark is None:
            for loss_ctx_dict in res_dicts:
                loss_ctx_dict["dspark"] = None
            return cast("list[MoELossContextDict]", res)

        assert self.config.dspark is not None
        data_batch_dicts = cast("list[dict[str, Any]]", data_batch)
        dspark_loss_cfg = DeepseekV41DSparkLossConfig(
            ignore_idx=self.config.lm_loss_cfg.ignore_idx,
            dspark=self.config.dspark,
        )
        model_device = next(self.parameters()).device
        first_data = data_batch_dicts[0]
        first_ctx = dspark_loss_cfg.build(data=first_data, sp_mesh=sp_mesh, device=model_device)
        if first_ctx is not None:
            raw_contexts = [first_ctx] + [
                dspark_loss_cfg.build(data=data, sp_mesh=sp_mesh, device=model_device) for data in data_batch_dicts[1:]
            ]
            dspark_ctx_list = DeepseekV41DSparkLossContext.build_batches(
                cast("list[DeepseekV41DSparkLossContext]", raw_contexts),
                cu_seq_lens_list=[data["seq_ctx"].cu_seq_lens_k for data in data_batch_dicts],
                sp_mesh=sp_mesh,
            )
            for idx, dspark_ctx in enumerate(dspark_ctx_list):
                res_dicts[idx]["dspark"] = dspark_ctx
        else:
            for loss_ctx_dict in res_dicts:
                loss_ctx_dict["dspark"] = None
        return cast("list[MoELossContextDict]", res)

    @override
    def _micro_batch_forward(
        self,
        seq_ctx_list: list[SequenceContext],
        loss_ctx_list: list[MoELossContextDict],
        return_router_logits: bool = False,
    ) -> MoEModelOutputs:
        if self._dspark_training_enabled or self.config.freeze_backbone:
            raise NotImplementedError("DeepSeek-V4.1 DSpark training runs single rows (intra_layer_micro_batch=1)")
        return cast(
            MoEModelOutputs,
            super()._micro_batch_forward(seq_ctx_list, loss_ctx_list, return_router_logits=return_router_logits),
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
        """Run the cache-free DSpark stages ``mtp.0`` .. ``mtp.{N-1}``."""
        if self.mtp is None or self.config.dspark is None:
            raise RuntimeError("DeepSeek-V4.1 DSpark stages are not built; set config.dspark first")
        return self.mtp.forward_dspark_backbone(
            noise_embeddings,
            target_hidden_states,
            position_ids=position_ids,
            attention_mask=attention_mask,
            previous_token_ids=previous_token_ids,
            enable_confidence_head=enable_confidence_head,
            confidence_head_stop_gradient=confidence_head_stop_gradient,
            keep_router=keep_router,
        )

    def _run_dspark_backbone(
        self,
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
        """Single shared path: embed draft anchors, build positions/mask and run the DSpark stages."""
        if self.mtp is None or self.config.dspark is None:
            raise RuntimeError("DeepSeek-V4.1 DSpark stages are not built; set config.dspark first")
        return self.mtp.forward_from_anchors(
            self.embed_tokens,
            input_ids=input_ids,
            target_hidden_states=target_hidden_states,
            anchor_positions=anchor_positions,
            block_keep_mask=block_keep_mask,
            position_ids=position_ids,
            context_doc_ids_tensor=context_doc_ids_tensor,
            previous_token_ids=previous_token_ids,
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
        """Standalone DSpark forward aligned with AutoModel's ``DeepseekV41DSparkModel.forward``."""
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
        label_indices, safe_label_indices, target_ids, previous_token_ids = prepare_dspark_targets(
            input_ids, anchor_positions, block_keep_mask, block_size=block_size
        )
        doc_ids = context_doc_ids(seq_lens, sequence, input_ids.device) if packed and seq_lens is not None else None
        target_in = target_hidden_states.detach() if dspark.detach_target_features else target_hidden_states
        backbone_out = self._run_dspark_backbone(
            input_ids=input_ids,
            target_hidden_states=target_in,
            anchor_positions=anchor_positions,
            block_keep_mask=block_keep_mask,
            position_ids=position_ids if packed else None,
            context_doc_ids_tensor=doc_ids,
            previous_token_ids=previous_token_ids,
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
        """Split every Engram table by rows over the ranks, once, outside FSDP."""
        if self.engram_tables_split:
            return
        config = self.config.engram
        tables = self._engram_tables() if config is not None and config.shard_rows else []
        world_size = dist.get_world_size() if dist.is_initialized() else 1
        if not tables or world_size == 1:
            return
        self.engram_mesh = get_device_mesh(
            device, (world_size,), mesh_dim_names=(f"{self.config.mesh_prefix}.engram",)
        )
        frozen_dtype = self.fsdp_config.param_dtype if self.fsdp_config is not None else None
        for table in tables:
            table.shard_rows(self.engram_mesh, dtype=frozen_dtype)
        # Keep the mesh actually attached to the weights: repeated names reuse the existing mesh.
        self.engram_mesh = cast(DTensor, tables[0].weight).device_mesh
        self.engram_tables_split = True

    @override
    def _before_fsdp_shard(self, fsdp_config: FSDPConfig) -> None:
        if fsdp_config.cpu_offload:
            raise NotImplementedError(
                "CPU offload is not supported: the Engram tables are split outside FSDP and stay on the device"
            )
        # The tables have to be split before the first `fully_shard` call reads the layers.
        self._shard_engram_tables()

    @override
    def _fsdp_ignored_params(self, module: nn.Module) -> set[nn.Parameter]:
        """Leave the row-split Engram tables out of FSDP sharding and dtype casts."""
        split = {id(table.weight) for table in self._engram_tables() if table.is_sharded}
        return {parameter for parameter in module.parameters() if id(parameter) in split}

    @override
    def from_hf(
        self,
        hf_path: str | Path,
        strict: bool = True,
        *,
        load_device: torch.device | str | None = None,
    ) -> tuple[set[str], set[str], set[str]]:
        """Read a released checkpoint, then rebuild the buffers of the Engram hash."""
        loaded = super().from_hf(hf_path, strict=strict, load_device=load_device)
        if self.engram_hash is not None:
            self.engram_hash.init_weights()
        return loaded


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
    norm_cfg: RMSNormConfig = RMSNormConfig(eps=1e-20)
    mlp_cfg: DenseMLPConfig = DenseMLPConfig(intermediate_size=2304, hidden_act="silu", swiglu_limit=10.0)
    moe_ffn_cfg: MoEFFNConfig = MoEFFNConfig(
        moe_intermediate_size=2304,
        n_routed_experts=384,
        num_experts_per_tok=6,
        n_shared_experts=1,
        swiglu_limit=10.0,
        act_in_fp32=True,
        router_config=DeepseekV41NoAuxRouterConfig(
            n_group=1,
            topk_group=1,
            scoring_func="sqrtsoftplus",
            norm_topk_prob=True,
            router_scaling_factor=1.5,
            router_bias_update_speed=0.0,
        ),
        moe_act_fn_cfg=MoEActFnConfig(act_type="clamped_swiglu_fp32", clip_limit=10.0),
        router_weight_in_activation=True,
    )
    attention: CSA2Config = CSA2Config(**FLASH_ATTENTION)
    tie_word_embeddings: bool = False
    balancing_loss_cfg: BalancingLossConfig | None = None
    mtp_config: MTPConfig | None = None
    dspark: DeepseekV41MTPConfig | None = None
    freeze_backbone: bool = False
    hc: SinglePassHCConfig = SinglePassHCConfig(hc_mult=4, hc_eps=1e-6, hc_sinkhorn_iters=20)
    engram: EngramConfig | None = EngramConfig(**FLASH_ENGRAM)
    freeze_engram_tables: bool = False
    initializer_range: float = 0.02

    @property
    def layers_type(self) -> list[str]:  # type: ignore[override]
        """Every backbone layer is an attention layer; the window is part of the attention."""
        return ["full_attention"] * self.num_hidden_layers

    @override
    def to_moe_ffn_config(self) -> MoEFFNConfig:
        # DeepSeek-V4.1 的共享与路由专家统一在 FP32 激活内吸收路由权重后单次舍入。
        return (
            super().to_moe_ffn_config().model_copy(update={"act_in_fp32": True, "router_weight_in_activation": True})
        )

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
        router = cast(DeepseekV41NoAuxRouterConfig, self.router)
        if router.n_group != 1 or router.topk_group != 1:
            raise NotImplementedError(
                "DeepSeek-V4.1 routes without groups; got router.n_group="
                f"{router.n_group}, router.topk_group={router.topk_group}."
            )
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
    def from_hf(
        cls,
        hf_path: str | Path | Mapping[str, Any],
        *,
        source_dir: Path | None = None,
        enable_mtp: bool = False,
        tokenizer_path: str | None = None,
    ) -> Self:
        """Read the released ``config.json`` directly (its ``model_type`` is unknown to pinned transformers).

        Args:
            hf_path (str | Path | Mapping[str, Any]): Model directory, config file, JSON text or mapping.
            source_dir (Path | None): Persistent checkpoint directory for Engram tokenizer lookup.
            enable_mtp (bool): Populate ``dspark`` from ``config.json`` when True; leave False for
                backbone-only crops that omit ``mtp.*`` weights.
            tokenizer_path (str | None): Explicit tokenizer location for Engram when not loading from a directory.
        """
        raw, resolved_dir = CheckpointIO.load_raw_hf_config_with_dir(hf_path)
        if source_dir is None:
            source_dir = resolved_dir
        if raw.get("model_type") != "deepseek_v41":
            raise ValueError(f"Not a DeepSeek-V4.1 checkpoint: model_type={raw.get('model_type')!r}")
        text = raw.get("text_config", raw)
        if text.get("scoring_func") != "sqrtsoftplus" or text.get("topk_method", "noaux_tc") != "noaux_tc":
            raise ValueError("DeepSeek-V4.1 requires the sqrtsoftplus noaux_tc router")
        engram_layer_ids = list(text.get("engram_layer_ids") or [])
        engram = None
        if engram_layer_ids:
            if tokenizer_path is None and source_dir is None:
                raise ValueError(
                    "DeepseekV41Config with engram_layer_ids requires a persistent checkpoint directory or explicit tokenizer_path"
                )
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
                tokenizer_path=tokenizer_path if tokenizer_path is not None else str(source_dir),
            )
        # 边界 validator 将旧平铺字段折入 norm_cfg/mlp_cfg/moe_ffn_cfg，保留存量实验配置零感知构造。
        return cls(  # type: ignore[call-arg]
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
            dspark=DeepseekV41MTPConfig.from_hf(raw, source_dir=source_dir) if enable_mtp else None,
            initializer_range=text["initializer_range"],
        )

    def patch_hf_config_for_export(self, raw_cfg: dict[str, Any], report: Any) -> None:
        """Align exported draft metadata with the exported ``mtp.*`` weight keys."""
        text = raw_cfg.get("text_config", raw_cfg)
        if not isinstance(text, dict):
            return
        weight_map = getattr(report, "weight_map", {})
        stages = {int(match[1]) for key in weight_map if (match := re.match(r"^mtp\.(\d+)\.", key))}
        if stages != set(range(len(stages))):
            raise ValueError("Exported draft stages must be contiguous starting at mtp.0")
        if stages or "num_nextn_predict_layers" in text:
            text["num_nextn_predict_layers"] = len(stages)
        if not stages:
            for field in list(text):
                if field.startswith("dspark_"):
                    del text[field]

    @property
    def hf_config(self):
        """The source configuration is copied and aligned with the exported weights on save."""
        return None


__all__ = [
    "DeepseekV41",
    "DeepseekV41Config",
    "DeepseekV41MTPConfig",
    "DeepseekV41DSparkConfig",
    "FLASH_ATTENTION",
    "FLASH_ENGRAM",
]
