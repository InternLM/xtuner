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
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple, cast

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.tensor import DTensor
from typing_extensions import override

from xtuner.v1.config import FSDPConfig
from xtuner.v1.data_proto import ModalityId, SequenceContext
from xtuner.v1.model_core import (
    CompileResolver,
    DecoderLayerDict,
    StackHooks,
    TorchCompileOption,
    unwrap_checkpoint,
)
from xtuner.v1.model_core.moe import MoE, MoELossContextDict, MoEModelOutputs
from xtuner.v1.model_hf import CheckpointIO, bind_hf_checkpoint_io
from xtuner.v1.module.residual import hc_collapse
from xtuner.v1.module_core.decoder_layer.draft_head import DraftHead
from xtuner.v1.module_core.decoder_layer.moe_components import MoEMLP
from xtuner.v1.module_core.decoder_layer.moe_ffn import LayerForwardOutput, MoEFFN
from xtuner.v1.module_core.grouped_linear.moe_block import MoEBlock
from xtuner.v1.utils.device import get_device
from xtuner.v1.utils.dist_utils import get_device_mesh

from .csa2.compressor import CSA2Compressor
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
)
from .engram import DeepseekV41Engram, EngramNgramHash, EngramTable, _engram_gate, load_token_map
from .engram_io import DeepseekV41CheckpointExtension, build_hf_weight_adapter
from .text_config import FLASH_ATTENTION, FLASH_ENGRAM, DeepseekV41Config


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
        # Packed row count varies per forward; mark the sequence axis weakly dynamic so a
        # single-document / multi-document switch reuses one compiled graph.
        if not torch.compiler.is_compiling():
            torch._dynamo.maybe_mark_dynamic(streams, 1)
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


# Safe layered compile regions: numerically sensitive or collective regions (Sinkhorn/hc_pre,
# router, CSA2 indexer, row-sharded Engram lookup) are guarded with ``@torch.compiler.disable``
# while these six inner primitives compile with ``fullgraph=True`` without graph breaks or
# routing drift.
DEEPSEEK_V41_COMPILE_CFG: dict[str, TorchCompileOption] = CompileResolver.normalize_compile_cfg(
    {
        MoEBlock.forward: TorchCompileOption(fullgraph=True),
        MoEMLP.forward: TorchCompileOption(fullgraph=True),
        MoEFFN._combine_epilogue: TorchCompileOption(fullgraph=True),
        hc_collapse: TorchCompileOption(fullgraph=True, dynamic=True),
        _engram_gate: TorchCompileOption(fullgraph=True, dynamic=True),
        CSA2Compressor.pool: TorchCompileOption(fullgraph=True, dynamic=True),
    }
)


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
        return DEEPSEEK_V41_COMPILE_CFG.copy()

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
        return self.mtp.forward_dspark(
            embed_tokens=self.embed_tokens,
            lm_head=self.lm_head,
            input_ids=input_ids,
            target_hidden_states=target_hidden_states,
            loss_mask=loss_mask,
            target_last_hidden_states=target_last_hidden_states,
            position_ids=position_ids,
            seq_lens=seq_lens,
            doc_remaining=doc_remaining,
            anchor_positions=anchor_positions,
            block_keep_mask=block_keep_mask,
            global_row_index=global_row_index,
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


__all__ = [
    "DEEPSEEK_V41_COMPILE_CFG",
    "DeepseekV41",
    "DeepseekV41Config",
    "DeepseekV41MTPConfig",
    "DeepseekV41DSparkConfig",
    "FLASH_ATTENTION",
    "FLASH_ENGRAM",
]
