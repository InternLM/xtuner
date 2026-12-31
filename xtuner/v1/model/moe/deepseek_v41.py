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

The vision tower and the aligner are out of scope here; a compose model hands images in through
``seq_ctx.inputs_embeds`` while ``seq_ctx.input_ids`` stays available for Engram hashing. The DSpark
draft (``mtp.*``) is out of scope.
"""

import json
import math
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any, NamedTuple, cast

import torch
import torch.distributed as dist
import torch.nn as nn
from pydantic import Field
from torch.distributed.device_mesh import DeviceMesh, init_device_mesh
from torch.distributed.fsdp import CPUOffloadPolicy
from torch.distributed.tensor import DTensor
from typing_extensions import Self, override

from xtuner.v1.data_proto import ModalityId, SequenceContext
from xtuner.v1.model.base import HeadLoadPlan, TorchCompileOption
from xtuner.v1.model.moe.moe import BalancingLossConfig, MoE, MoEConfig
from xtuner.v1.model.moe.stack_hooks import StackHooks
from xtuner.v1.model.utils import module_dict_repr
from xtuner.v1.model.utils.checkpointing import unwrap_checkpoint
from xtuner.v1.module.attention.csa2.config import DEFAULT_ROPE_SCALING, CSA2Config
from xtuner.v1.module.attention.csa2.sequence import (
    AlignedRow,
    ShardAlignedRow,
    compression_aligned_row,
    document_ids,
    initial_state,
    shard_aligned_row,
)
from xtuner.v1.module.attention.csa2.sequence_parallel import all_gather_stretch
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
from xtuner.v1.module.decoder_layer.deepseek_v41.engram import load_token_map, shard_row_range
from xtuner.v1.module.decoder_layer.deepseek_v41.router import DeepseekV41NoAuxRouterConfig
from xtuner.v1.module.decoder_layer.moe_decoder_layer import MoEActFnConfig
from xtuner.v1.module.decoder_layer.moe_ffn import LayerForwardOutput
from xtuner.v1.module.decoder_layer.residual_connector import hc_collapse
from xtuner.v1.module.mtp import MTPConfig
from xtuner.v1.module.router.noaux_router import NoAuxRouterConfig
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
# image tokens, the DSpark draft and the router bias that only image tokens use.
_UNBUILT_CHECKPOINT_KEY = re.compile(
    r"^(?:vision\.|aligner\.|mtp\.|image_(?:start|end|newline)$|layers\.\d+\.ffn\.gate\.bias_vl$)"
)

# The weights the release stores quantized, with a scale in a companion ``.scale`` tensor: the
# attention projections, the experts and the Engram tables.
_QUANTIZED_WEIGHT = re.compile(
    r"^layers\.\d+\.(?:attn\.(?:wq_a|wq_b|wkv|wo_a|wo_b|indexer\.wq_b)"
    r"|ffn\.(?:shared_experts|experts\.\d+)\.w[123]|engram\.(?:embed|wkv))\.weight$"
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
        "doc_offsets",
        "engram_hash_ids",
        "image_mask",
        "plan",
        "position_ids",
        "query_start",
        "row_seq_ids",
        "row_token_valid",
        "seq_ids",
        "shard",
        "token_valid",
    )

    def __init__(self, state: CSA2State, plan: AlignedRow | ShardAlignedRow | None) -> None:
        self.plan = plan
        self.shard = state.shard
        self.token_valid = state.token_valid
        self.seq_ids = state.seq_ids
        self.image_mask = state.image_mask
        self.doc_offsets = state.doc_offsets
        self.engram_hash_ids = state.engram_hash_ids
        self.row_token_valid = state.row_token_valid
        self.row_seq_ids = state.row_seq_ids
        self.query_start = state.query_start
        self.position_ids = state.position_ids


class _DeepseekV41Carry(NamedTuple):
    """Tensor-only cross-layer dynamic payload tracked by reentrant activation
    checkpointing."""

    pre_mix: torch.Tensor | None = None
    compressed_kv: torch.Tensor | None = None
    index_keys: torch.Tensor | None = None
    compressed_valid: torch.Tensor | None = None
    topk_indices: torch.Tensor | None = None
    candidates: torch.Tensor | None = None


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
    ) -> None:
        self.hc_mult = hc_mult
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

    def before_stack(
        self, hidden_states: torch.Tensor, seq_ctx: SequenceContext
    ) -> tuple[torch.Tensor, _DeepseekV41StaticMeta, _DeepseekV41Carry]:
        # 优先读 inputs_embeds 的残差流由 MoE._forward 给入；seq_ctx.input_ids 保持原样供 Engram 哈希。
        streams = hidden_states.unsqueeze(-2).expand(*hidden_states.shape[:-1], self.hc_mult, -1).contiguous()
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
        return streams, _DeepseekV41StaticMeta(state, plan), _DeepseekV41Carry()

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
        )
        return DeepseekV41LayerCtx(pre_mix=carry.pre_mix, csa2_state=csa2_state, router_layout=static_meta.plan)

    def after_layer(
        self,
        layer_idx: int,
        hidden_states: torch.Tensor,
        layer_out: LayerForwardOutput,
        static_meta: _DeepseekV41StaticMeta | None,
        carry: _DeepseekV41Carry | None,
    ) -> tuple[torch.Tensor, _DeepseekV41Carry]:
        extra = cast(DeepseekV41LayerExtra, layer_out.layer_extra)
        csa2_state = extra.csa2_state
        next_carry = _DeepseekV41Carry(
            pre_mix=extra.pre_mix,
            compressed_kv=csa2_state.compressed_kv,
            index_keys=csa2_state.index_keys,
            compressed_valid=csa2_state.compressed_valid,
            topk_indices=csa2_state.topk_indices,
            candidates=csa2_state.candidates,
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


class DeepseekV41(MoE):
    """DeepSeek-V4.1-Flash text backbone on 8A ``StackHooks``."""

    moe_decoder_layer_cls = DeepseekV41DecoderLayer  # type: ignore[assignment]

    config: "DeepseekV41Config"
    # Annotation on purpose, no class-level default: `nn.Module` keeps submodules outside the
    # instance `__dict__`, so a class attribute of the same name would shadow the registered
    # hash module and silently disable Engram.
    engram_hash: EngramNgramHash | None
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

    @override
    def _build_stack_hooks(self) -> StackHooks[Any, Any]:
        return DeepseekV41StackHooks(
            hc_mult=self.config.hc.hc_mult,
            alignment=self._compression_alignment(),
            compression_ratios=self.config.attention.compress_ratios[: self.config.num_hidden_layers],
            kv_source_layer_ids=self.config.attention.kv_source_layer_ids,
            row_state=self._row_state,
            shard_state=self._shard_row_state,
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

    def _row_state(self, seq_ctx: SequenceContext, row: AlignedRow | None) -> CSA2State:
        """Build the per-forward CSA² state of the row the stack runs on,
        including Engram hash rows."""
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
        return replace(state, engram_hash_ids=hash_ids, image_mask=image_mask, position_ids=position_ids)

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

        return CSA2State(
            token_valid=token_valid_full[:, stretch],
            seq_ids=seq_ids_full[:, stretch],
            image_mask=image_mask,
            doc_offsets=maps.offsets,
            engram_hash_ids=hash_ids,
            row_token_valid=token_valid_full,
            row_seq_ids=seq_ids_full,
            query_start=shard.start,
            shard=shard,
            position_ids=shard.gather(seq_ctx.position_ids) if seq_ctx.position_ids is not None else None,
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

    @override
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
        tolerated = {key for key in checkpoint_loader.weight_map if _UNBUILT_CHECKPOINT_KEY.match(key)} | scales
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
        mtp_config (MTPConfig | None): Always ``None``; DSpark replaces MTP and is out of scope.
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
            raise NotImplementedError("DeepSeek-V4.1 has no MTP block in XTuner; set mtp_config=None.")
        if self.first_k_dense_replace:
            raise NotImplementedError("Every layer of DeepSeek-V4.1 is sparse; first_k_dense_replace must be 0.")
        if self.router.n_group != 1 or self.router.topk_group != 1:
            raise NotImplementedError(
                "DeepSeek-V4.1 routes without groups; got router.n_group="
                f"{self.router.n_group}, router.topk_group={self.router.topk_group}."
            )
        if self.reference_numerics and self.router_compute_dtype != "float32":
            raise ValueError("reference_numerics requires router_compute_dtype='float32'")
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
    def from_hf(cls, hf_path: str | Path) -> Self:
        """Read the released ``config.json`` directly (its ``model_type`` is
        unknown to pinned transformers)."""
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
            initializer_range=text["initializer_range"],
        )

    @property
    def hf_config(self):
        """The source configuration is copied and aligned with the exported
        weights on save."""
        return None
