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

import contextlib
import math
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.fsdp import FSDPModule
from torch.distributed.tensor import DTensor
from typing_extensions import Self, override

from xtuner.v1.config import FSDPConfig
from xtuner.v1.data_proto import ModalityId, SequenceContext
from xtuner.v1.data_proto.messages.deepseek_v41_chat import TEXT, V41ImageMarkersExtra
from xtuner.v1.model.core import (
    BatchForwardInfo,
    DataBatchInfo,
    DecoderLayerDict,
    FSDPBlockGroup,
    ModelItem,
    ModelOutputs,
    ModuleCompiler,
    StackHooks,
    TorchCompileOption,
    unwrap_checkpoint,
)
from xtuner.v1.model.core.backbone import MoE, MoELossContextDict, MoEModelOutputs
from xtuner.v1.model.core.fsdp import build_backbone_block_groups
from xtuner.v1.model.hf import CheckpointIO, bind_hf_checkpoint_io
from xtuner.v1.module.decoder_layer.contract import LayerForwardOutput
from xtuner.v1.module.decoder_layer.draft_head import DraftHead
from xtuner.v1.module.decoder_layer.moe_components import MoEMLP
from xtuner.v1.module.decoder_layer.moe_ffn import MoEFFN
from xtuner.v1.module.grouped_linear.moe_block import MoEBlock
from xtuner.v1.module.residual import hc_collapse
from xtuner.v1.utils.device import get_device

from .csa2.compressor import CSA2Compressor
from .csa2.sequence import (
    AlignedRow,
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
    DeepseekV41StaticMeta,
    V41LayerCarry,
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
from .engram_table import LookupPrefetchHandle, _TableStreamManager
from .text_config import FLASH_ATTENTION, FLASH_ENGRAM, DeepseekV41Config


if TYPE_CHECKING:
    from xtuner.v1.datasets.collator import ColateItem


DEVICE = get_device()


_DeepseekV41StaticMeta = DeepseekV41StaticMeta
_DeepseekV41Carry = V41LayerCarry


class _V41StackAcc:
    """Per-micro-batch mutable stack accumulator kept strictly outside
    ``DecoderLayer`` / ``CheckpointWrapper``."""

    __slots__ = ("dspark_targets", "pending_prefetch")

    def __init__(self) -> None:
        self.dspark_targets: dict[int, torch.Tensor] = {}
        self.pending_prefetch: tuple[int, LookupPrefetchHandle] | None = None


class DeepseekV41StackHooks(StackHooks[DeepseekV41StaticMeta, V41LayerCarry, _V41StackAcc]):
    """Drive CSA² row layout, Engram hashing/prefetch/AC-bypass, ``pre_mix``
    handoff and ``CSA2Carry``.

    ``V41LayerCarry`` is a tensor-only ``NamedTuple`` so reentrant activation checkpointing keeps autograd
    edges for ``pre_mix`` and the shared CSA² KV/index tensors across layers. When
    ``bypass_lookup_on_recompute`` is enabled, ``before_layer`` performs Engram table lookups outside each
    layer's ``CheckpointWrapper`` and passes ``engram_embeddings`` through ``V41LayerCarry``; the layer
    clears ``engram_embeddings=None`` on exit so downstream AC frames retain zero stale Engram tensors.
    DSpark tapped features and in-flight Engram prefetch handles live strictly in ``_V41StackAcc``.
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
        engram_layer_ids: Sequence[int] = (),
        engram_hash_index: dict[int, int] | None = None,
        get_engram_table: Callable[[int], EngramTable] | None = None,
        is_outer_fsdp_layer: Callable[[int], bool] | None = None,
        engram_streams: _TableStreamManager | None = None,
        bypass_lookup_on_recompute: bool = True,
        prefetch_across_layers: bool = True,
        before_forward_step: Callable[[], None] | None = None,
    ) -> None:
        self.hc_mult = hc_mult
        self._dspark_target_layer_ids = tuple(dspark_target_layer_ids)
        self._dspark_target_layer_set = frozenset(i for i in dspark_target_layer_ids if i >= 0)
        self._detach_dspark_target = detach_dspark_target
        self._router_vision_bias = router_vision_bias
        self.alignment = alignment
        self._row_state_fn = row_state
        self._shard_state_fn = shard_state
        self._engram_layer_ids = tuple(sorted(engram_layer_ids))
        self._engram_hash_index = dict(engram_hash_index) if engram_hash_index is not None else {}
        self._next_engram_layer = dict(zip(self._engram_layer_ids[:-1], self._engram_layer_ids[1:]))
        self._get_engram_table = get_engram_table
        self._is_outer_fsdp_layer = is_outer_fsdp_layer
        self._engram_streams = engram_streams
        self._bypass_lookup_on_recompute = bool(bypass_lookup_on_recompute and self._engram_layer_ids)
        self._prefetch_across_layers = bool(prefetch_across_layers and self._bypass_lookup_on_recompute)
        self._before_forward_step = before_forward_step

    def _can_hoist_engram_lookup(self, layer_idx: int) -> bool:
        if self._get_engram_table is None:
            return False
        table = self._get_engram_table(layer_idx)
        if table.split_by_rows:
            return True
        # 外层 FSDP 托管的 replicated 表（未 split_by_rows 且已被包为 DTensor 或所属层已挂 FSDPModule）
        # 必须留在 DecoderLayer 内等外层 unshard 与 post-backward 钩子配对，不能越界提前查表。
        if isinstance(table.weight, DTensor):
            return False
        if self._is_outer_fsdp_layer is not None and self._is_outer_fsdp_layer(layer_idx):
            return False
        return True

    def _launch_engram_prefetch(self, layer_idx: int, static_meta: DeepseekV41StaticMeta) -> LookupPrefetchHandle:
        assert self._get_engram_table is not None and static_meta.engram_hash_ids is not None
        table = self._get_engram_table(layer_idx)
        rows = static_meta.engram_hash_ids[:, :, self._engram_hash_index[layer_idx]]
        return table.launch_lookup(
            rows,
            layer_idx=layer_idx,
            dtype=static_meta.embed_dtype,
            stream_manager=self._engram_streams,
        )

    @override
    def before_stack(
        self, hidden_states: torch.Tensor, seq_ctx: SequenceContext
    ) -> tuple[torch.Tensor, DeepseekV41StaticMeta, V41LayerCarry, _V41StackAcc]:
        if self._before_forward_step is not None:
            self._before_forward_step()
        types = seq_ctx.mm_token_type_ids
        if self._router_vision_bias and seq_ctx.inputs_embeds is None and types is not None:
            # 图像路由偏置开启时，图像 span 只能填视觉侧产出的 embeddings，不能退化成纯文本词嵌入。
            if bool((types > ModalityId.TEXT).any()):
                raise ValueError(
                    "A row with image spans needs its embeddings, with what the vision side made of the images in them"
                )
        streams = hidden_states.unsqueeze(-2).expand(*hidden_states.shape[:-1], self.hc_mult, -1).contiguous()
        acc = _V41StackAcc()
        # ``-1`` 目标特征在调用方行/分片布局的流均值处捕获（gather 进对齐行之前），仅留在 CheckpointWrapper 外的 stack_acc。
        if -1 in self._dspark_target_layer_ids:
            first = streams.detach() if self._detach_dspark_target else streams
            acc.dspark_targets[-1] = first.mean(dim=-2)
        sp_mesh = seq_ctx.sequence_parallel_mesh
        plan: AlignedRow | ShardAlignedRow | None
        if sp_mesh is not None and sp_mesh.size() > 1:
            shard = shard_aligned_row(seq_ctx, self.alignment, sp_mesh)
            state = self._shard_state_fn(seq_ctx, shard)
            streams = shard.gather(streams)
            plan = shard
        else:
            row = compression_aligned_row(seq_ctx, self.alignment)
            state = self._row_state_fn(seq_ctx, row)
            if row is not None:
                streams = row.gather(streams)
            plan = row
        static_meta = DeepseekV41StaticMeta(
            state,
            plan,
            embed_dtype=streams.dtype,
            dspark_capture_layers=self._dspark_target_layer_set,
            detach_dspark_target=self._detach_dspark_target,
        )
        # 首个可提升的 Engram 层在入栈前预取（与前置层计算重叠），且位于 CheckpointWrapper 之外。
        if self._prefetch_across_layers and static_meta.engram_hash_ids is not None:
            first_engram = next((lid for lid in self._engram_layer_ids if self._can_hoist_engram_lookup(lid)), None)
            if first_engram is not None:
                acc.pending_prefetch = (first_engram, self._launch_engram_prefetch(first_engram, static_meta))
        # Packed row count varies per forward; mark the sequence axis weakly dynamic so a
        # single-document / multi-document switch reuses one compiled graph.
        if not torch.compiler.is_compiling():
            torch._dynamo.maybe_mark_dynamic(streams, 1)
        return streams, static_meta, V41LayerCarry(), acc

    @override
    def before_layer(
        self,
        layer_idx: int,
        static_meta: DeepseekV41StaticMeta | None,
        carry: V41LayerCarry | None,
        stack_acc: _V41StackAcc | None,
    ) -> V41LayerCarry | None:
        if (
            not self._bypass_lookup_on_recompute
            or layer_idx not in self._engram_hash_index
            or static_meta is None
            or static_meta.engram_hash_ids is None
            or not self._can_hoist_engram_lookup(layer_idx)
        ):
            return carry
        if (
            stack_acc is not None
            and stack_acc.pending_prefetch is not None
            and stack_acc.pending_prefetch[0] == layer_idx
        ):
            _, handle = stack_acc.pending_prefetch
            stack_acc.pending_prefetch = None
            engram_embeddings = handle.wait_and_consume()
        else:
            assert self._get_engram_table is not None
            table = self._get_engram_table(layer_idx)
            rows = static_meta.engram_hash_ids[:, :, self._engram_hash_index[layer_idx]]
            engram_embeddings = table(rows, dtype=static_meta.embed_dtype)
        cur = carry if carry is not None else V41LayerCarry()
        return V41LayerCarry(pre_mix=cur.pre_mix, csa2=cur.csa2, engram_embeddings=engram_embeddings)

    @override
    def on_layer_end(
        self,
        layer_idx: int,
        hidden_states: torch.Tensor,
        layer_out: LayerForwardOutput,
        static_meta: DeepseekV41StaticMeta | None,
        carry: V41LayerCarry | None,
        stack_acc: _V41StackAcc | None,
    ) -> tuple[torch.Tensor, V41LayerCarry | None]:
        del carry
        if layer_out.tap_feature is not None and stack_acc is not None:
            # 层内 tap_feature 在栈的对齐行布局，按 plan 还原回调用方行/分片布局（无 SP 集合通信）并留在 stack_acc。
            feature = layer_out.tap_feature
            if static_meta is not None and static_meta.plan is not None:
                feature = static_meta.plan.restore(feature)
            stack_acc.dspark_targets[layer_idx] = feature
        # 离开当前 Engram 层后立刻启动下一可提升 Engram 层预取，单在途 handle 严守 NCCL PG 流隔离不变量。
        if (
            self._prefetch_across_layers
            and static_meta is not None
            and static_meta.engram_hash_ids is not None
            and stack_acc is not None
            and stack_acc.pending_prefetch is None
        ):
            next_engram = self._next_engram_layer.get(layer_idx)
            while next_engram is not None and not self._can_hoist_engram_lookup(next_engram):
                next_engram = self._next_engram_layer.get(next_engram)
            if next_engram is not None:
                stack_acc.pending_prefetch = (next_engram, self._launch_engram_prefetch(next_engram, static_meta))
        return hidden_states, cast(V41LayerCarry | None, layer_out.next_carry)

    @override
    def after_stack(
        self,
        hidden_states: torch.Tensor,
        static_meta: DeepseekV41StaticMeta | None,
        carry: V41LayerCarry | None,
        stack_acc: _V41StackAcc | None = None,
    ) -> torch.Tensor:
        if stack_acc is not None:
            stack_acc.pending_prefetch = None
        # final norm 与 mtp_block 只读单流：先用最后一站 pre 折叠，再映射回调用方的行/分片布局。
        assert carry is not None and carry.pre_mix is not None
        collapsed = hc_collapse(hidden_states, carry.pre_mix)
        if static_meta is not None and static_meta.plan is not None:
            return static_meta.plan.restore(collapsed)
        return collapsed

    @override
    def extract_draft_context(
        self,
        hidden_states: torch.Tensor,
        static_meta: DeepseekV41StaticMeta | None,
        carry: V41LayerCarry | None,
        stack_acc: _V41StackAcc | None = None,
    ) -> torch.Tensor | None:
        del hidden_states, static_meta, carry
        # 无状态交接：目标特征只存在本次栈调用的独立 stack_acc 上，不在 hooks 实例上跨步残留。
        if not self._dspark_target_layer_ids or stack_acc is None:
            return None
        if any(lid not in stack_acc.dspark_targets for lid in self._dspark_target_layer_ids):
            return None
        return torch.cat([stack_acc.dspark_targets[lid] for lid in self._dspark_target_layer_ids], dim=-1)


# Safe layered compile regions: numerically sensitive or collective regions (Sinkhorn/hc_pre,
# router, CSA2 indexer, row-sharded Engram lookup) are guarded with ``@torch.compiler.disable``
# while these six inner primitives compile with ``fullgraph=True`` without graph breaks or
# routing drift.
DEEPSEEK_V41_COMPILE_CFG: dict[str, TorchCompileOption] = ModuleCompiler.normalize_compile_cfg(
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
        self._engram_streams = _TableStreamManager()
        self._engram_mb_total: int | None = None
        self._engram_mb_seen: int = 0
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

    def _get_engram_table(self, layer_idx: int) -> EngramTable:
        engram = getattr(unwrap_checkpoint(self.layers[str(layer_idx)]), "engram", None)
        assert isinstance(engram, DeepseekV41Engram), f"Layer {layer_idx} does not own an Engram module"
        return engram.embed

    def _is_outer_fsdp_layer(self, layer_idx: int) -> bool:
        return isinstance(self.layers[str(layer_idx)], FSDPModule) or isinstance(self, FSDPModule)

    @override
    def _build_stack_hooks(self) -> StackHooks[Any, Any, Any]:
        dspark = self.config.dspark
        engram = self.config.engram
        engram_layer_ids: list[int] = []
        engram_hash_index: dict[int, int] = {}
        if engram is not None:
            for layer_idx in engram.layer_ids:
                layer_key = str(layer_idx)
                if layer_key in self.layers and isinstance(
                    getattr(unwrap_checkpoint(self.layers[layer_key]), "engram", None), DeepseekV41Engram
                ):
                    engram_layer_ids.append(layer_idx)
                    engram_hash_index[layer_idx] = engram.layer_ids.index(layer_idx)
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
            engram_layer_ids=engram_layer_ids,
            engram_hash_index=engram_hash_index,
            get_engram_table=self._get_engram_table,
            is_outer_fsdp_layer=self._is_outer_fsdp_layer,
            engram_streams=self._engram_streams,
            bypass_lookup_on_recompute=engram.bypass_lookup_on_recompute if engram is not None else False,
            prefetch_across_layers=engram.prefetch_across_layers if engram is not None else False,
            before_forward_step=self._prepare_engram_microbatch,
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
        """Bool mask of non-text (image-span) tokens when the router carries an
        image bias."""
        if mm_token_type_ids is None or not self._router_vision_bias:
            return None
        return mm_token_type_ids > ModalityId.TEXT

    def _row_state(self, seq_ctx: SequenceContext, row: AlignedRow | None) -> CSA2StaticMeta:
        """Build the per-forward CSA² static metadata of the row, including
        Engram hash rows."""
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
        """Build the CSA² static metadata of a rank's stretch of the aligned
        row from its split context."""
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
            # SP 局部 n-1 前驱 halo 窗口哈希：仅计算 [max(0, start - halo), start + length)，与整行哈希 0-bit 一致。
            halo = self.engram_hash.max_ngram_size - 1
            left = max(0, shard.start - halo)
            right = shard.start + shard.length
            win = slice(left, right)
            drop = shard.start - left
            kept_win = kept[:, win]
            source_win = source[:, win]
            ids_win = torch.where(kept_win, raw_input_ids[0, source_win], 0)
            token_valid_win = token_valid_full[:, win]
            seq_ids_win = seq_ids_full[:, win]
            if image_mask is None:
                token_mask_win = token_valid_win
            else:
                # 优先消费 V41ImageMarkersExtra.unsharded_markers 做到零 SP AllGather；仅缺 extra 时安全回退。
                extra = seq_ctx.get_extra("v41_image_markers", V41ImageMarkersExtra)
                if extra is not None and extra.unsharded_markers.numel() == caller_length:
                    unsharded_img = extra.unsharded_markers.reshape(-1).to(device=source_win.device) != TEXT
                    image_mask_win = torch.where(kept_win, unsharded_img[source_win], False)
                else:
                    image_mask_win = all_gather_stretch(image_mask.to(torch.uint8), shard).bool()[:, win]
                token_mask_win = token_valid_win & ~image_mask_win
            hash_ids = self.engram_hash(ids_win, token_mask=token_mask_win, sequence_ids=seq_ids_win)[:, drop:]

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
        """Run the cache-free DSpark stages ``mtp.0`` ..

        ``mtp.{N-1}``.
        """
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
        """Standalone DSpark forward aligned with AutoModel's
        ``DeepseekV41DSparkModel.forward``."""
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

    def _engram_table_entries(self) -> list[tuple[int, EngramTable]]:
        """Built Engram ``(layer_hash_index, EngramTable)`` entries in layer
        order."""
        entries: list[tuple[int, EngramTable]] = []
        for module in self.layers.values():
            layer = unwrap_checkpoint(module)
            engram = getattr(layer, "engram", None)
            if isinstance(engram, DeepseekV41Engram):
                entries.append((engram.layer_hash_index, engram.embed))
        return entries

    def _engram_tables(self) -> list[EngramTable]:
        """The Engram tables of the built layers."""
        return [table for _, table in self._engram_table_entries()]

    def _fsdp_engram_tables(self) -> list[EngramTable]:
        """Engram tables wrapped by ``intra_group_fsdp`` (FSDP2 modules)."""
        return [
            table
            for table in self._engram_tables()
            if table.routing_policy == "intra_group_fsdp" and isinstance(table, FSDPModule)
        ]

    def _shard_engram_tables(self, device: str = DEVICE) -> None:
        """Apply Engram v2 routing policies across every built Engram table,
        once, outside outer FSDP."""
        if self.engram_tables_split:
            return
        config = self.config.engram
        entries = self._engram_table_entries() if config is not None else []
        world_size = dist.get_world_size() if dist.is_initialized() else 1
        if not entries or config is None or world_size <= 1:
            return

        param_dtype = self.fsdp_config.param_dtype if self.fsdp_config is not None else torch.bfloat16
        frozen_dtype = self.fsdp_config.param_dtype if self.fsdp_config is not None else None
        for table_idx, table in entries:
            policy = config.resolve_policy(world_size=world_size, table_idx=table_idx, param_dtype=param_dtype)
            table.apply_routing_policy(
                policy,
                device=device,
                mesh_prefix=self.config.mesh_prefix,
                intra_group_size=config.intra_group_size,
                fsdp_config=self.fsdp_config,
                frozen_dtype=frozen_dtype,
            )
        sharded_tables = [table for _, table in entries if table.is_sharded]
        if sharded_tables:
            # Keep the mesh actually attached to the weights: repeated names reuse the cached mesh.
            self.engram_mesh = cast(DTensor, sharded_tables[0].weight).device_mesh
            self.engram_tables_split = True

    def _prepare_engram_microbatch(self) -> None:
        """Update FSDP2 reshard/grad-sync flags on ``intra_group_fsdp`` tables
        for the current micro-batch."""
        fsdp_tables = self._fsdp_engram_tables()
        if not fsdp_tables:
            return
        self._engram_mb_seen += 1
        caching_active = self._engram_mb_total is not None and self._engram_mb_total > 1
        is_last = self._engram_mb_total is None or self._engram_mb_seen >= self._engram_mb_total
        for table in fsdp_tables:
            fsdp_table = cast(FSDPModule, table)
            if table.weight.requires_grad and torch.is_grad_enabled():
                fsdp_table.set_reshard_after_forward(False)
                fsdp_table.set_reshard_after_backward(is_last)
                fsdp_table.set_requires_gradient_sync(is_last)
                fsdp_table.set_is_last_backward(is_last)
            else:
                # 冻结或 no_grad 前向无 backward 钩子，仅在非末微批期间保持 unsharded，末微批/单批前向后立刻 reshard。
                fsdp_table.set_reshard_after_forward(is_last or not caching_active)

    def _reset_engram_fsdp_cache(self) -> None:
        """Safely reshard any cached ``intra_group_fsdp`` tables and restore
        default single-batch flags."""
        self._engram_mb_total = None
        self._engram_mb_seen = 0
        for table in self._fsdp_engram_tables():
            fsdp_table = cast(FSDPModule, table)
            fsdp_table.reshard()
            fsdp_table.set_reshard_after_forward(not table.weight.requires_grad)
            fsdp_table.set_reshard_after_backward(True)
            fsdp_table.set_requires_gradient_sync(True)
            fsdp_table.set_is_last_backward(True)

    @override
    def forward(
        self,
        seq_ctx: SequenceContext | list[SequenceContext],
        loss_ctx: Any = None,
        return_router_logits: bool = False,
    ) -> MoEModelOutputs:
        try:
            return cast(
                MoEModelOutputs,
                super().forward(seq_ctx, loss_ctx=loss_ctx, return_router_logits=return_router_logits),
            )
        except BaseException:
            self._reset_engram_fsdp_cache()
            raise

    @override
    def pre_micro_batch_forward(self, data_batches: Sequence[ModelItem]) -> DataBatchInfo:
        info = super().pre_micro_batch_forward(data_batches)
        engram = self.config.engram
        fsdp_tables = self._fsdp_engram_tables()
        if engram is not None and engram.cache_unsharded_across_microbatches and fsdp_tables:
            self._engram_mb_total = len(data_batches)
            self._engram_mb_seen = 0
            if self._engram_mb_total > 1:
                for table in fsdp_tables:
                    fsdp_table = cast(FSDPModule, table)
                    fsdp_table.set_reshard_after_forward(False)
                    fsdp_table.set_reshard_after_backward(False)
                    fsdp_table.set_requires_gradient_sync(False)
                    fsdp_table.set_is_last_backward(False)
        else:
            self._engram_mb_total = None
            self._engram_mb_seen = 0
        return info

    @override
    def post_micro_batch_forward(self, batch_outputs: Sequence[ModelOutputs]) -> BatchForwardInfo:
        try:
            return super().post_micro_batch_forward(batch_outputs)
        finally:
            self._reset_engram_fsdp_cache()

    @override
    @torch.no_grad()
    def scale_and_reduce_grad(self) -> None:
        # 汇合异步表梯度流并收尾任何未释放的 FSDP2 unshard 缓存，保证 cal_total_norm 看到完整梯度。
        self._engram_streams.wait_grad_stream()
        self._reset_engram_fsdp_cache()
        super().scale_and_reduce_grad()

    @override
    def destroy_runtime_resources(self) -> None:
        self._engram_streams.destroy()
        self._reset_engram_fsdp_cache()
        super().destroy_runtime_resources()

    @override
    def before_fsdp_shard(self, fsdp_config: FSDPConfig) -> None:
        if fsdp_config.cpu_offload:
            raise NotImplementedError(
                "CPU offload is not supported: the Engram tables are split outside FSDP and stay on the device"
            )
        # The tables have to be split before the first `fully_shard` call reads the layers.
        self._shard_engram_tables()

    @override
    def fsdp_block_groups(self, fsdp_config: FSDPConfig) -> Sequence[FSDPBlockGroup]:
        if self.mtp is None or self._dspark_training_enabled:
            return super().fsdp_block_groups(fsdp_config)
        # DSpark 冻结或关闭损失时：主干末层即最后活跃层（不参与 AC 重算、不向 mtp[0] 挂预取），同时仍对 mtp 分片。
        backbone_groups = build_backbone_block_groups(
            layers=self.layers,
            stages=(),
            mtp_block=None,
            mtp=None,
            fsdp_config=fsdp_config,
            is_moe=self.is_moe,
            compile_ac=bool(self.compile_cfg),
            share_weights=False,
            preserve_rng=fsdp_config.checkpoint_preserve_rng_state,
            schedule_keys=tuple(self.stack_hooks.layer_schedule(list(self.layers.keys()))),
        )
        frozen_mtp_group = FSDPBlockGroup(
            blocks=self.mtp,
            recompute_block_indices=frozenset(),
            reshard_after_forward=fsdp_config.reshard_after_forward,
            last_block_reshard_after_forward=False,
            prefetch=False,
            compile_ac_fullgraph_false=bool(self.compile_cfg),
            preserve_rng_state=fsdp_config.checkpoint_preserve_rng_state,
            layer_idx_offset=len(self.layers),
            replace_in_parent=False,
        )
        return (*backbone_groups, frozen_mtp_group)

    @override
    def fully_shard(
        self,
        fsdp_config: FSDPConfig,
        *,
        materialize_device: torch.device | str | None = None,
    ) -> Self:
        super().fully_shard(fsdp_config, materialize_device=materialize_device)
        if dist.is_initialized():
            self._warm_up_replicated_grad_groups()
        return self

    def _warm_up_replicated_grad_groups(self) -> None:
        """Create the NCCL communicators used by the replicated-grad reduction
        at low water."""
        groups: list[tuple[dist.ProcessGroup, str]] = []
        world_mesh = self.world_mesh
        if world_mesh is not None:
            flat_world = world_mesh._flatten() if world_mesh.ndim > 1 else world_mesh
            groups.append((flat_world.get_group(), flat_world.device_type))
        if self.ep_mesh is not None:
            groups.append((self.ep_mesh.get_group(), self.ep_mesh.device_type))
        seen: set[int] = set()
        for group, device_type in groups:
            if id(group) in seen or dist.get_world_size(group) <= 1:
                continue
            seen.add(id(group))
            reduce_device = "cpu" if dist.get_backend(group) == "gloo" else device_type
            warmup = torch.zeros(1, dtype=torch.float32, device=reduce_device)
            dist.all_reduce(warmup, dist.ReduceOp.SUM, group=group)

    @contextlib.contextmanager
    def _stash_frozen_engram_tables(self):
        """Temporarily detach frozen row-sharded Engram tables from the module
        tree across offload."""
        stashed: list[tuple[EngramTable, nn.Parameter]] = []
        if self.engram_tables_split:
            tables = self._engram_tables()
            if tables and all(not table.weight.requires_grad for table in tables):
                for table in tables:
                    if isinstance(table, FSDPModule):
                        continue
                    weight = table._parameters.get("weight")
                    if weight is not None:
                        stashed.append((table, weight))
                        del table._parameters["weight"]
        try:
            yield
        finally:
            for table, weight in stashed:
                table._parameters["weight"] = weight

    @override
    def to_device(self, device: torch.device | str):
        """Keep the frozen row-sharded Engram tables on their CUDA mesh across
        offload."""
        with self._stash_frozen_engram_tables():
            super().to_device(device)

    @override
    def fsdp_ignored_params(self, module: nn.Module) -> set[nn.Parameter]:
        """Leave the row-split Engram tables out of FSDP sharding and dtype
        casts."""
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
        """Read a released checkpoint, then rebuild the buffers of the Engram
        hash."""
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
