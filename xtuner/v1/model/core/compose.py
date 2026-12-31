from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Self, cast

import torch
import torch.distributed as dist
import torch.distributed.nn.functional as distF
import torch.nn as nn
import torch.nn.functional as F
from pydantic import ConfigDict
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.fsdp import (
    CPUOffloadPolicy,
    FSDPModule,
    MixedPrecisionPolicy,
)
from torch.distributed.tensor import DTensor
from typing_extensions import override

from xtuner.v1.config import FSDPConfig
from xtuner.v1.loss import BaseLossContext
from xtuner.v1.model.core.base import (
    BaseModel,
    BatchForwardInfo,
    ComposeCheckpointService,
    DataBatchInfo,
    ModelItem,
    ModelOutputs,
    XTunerBaseModelConfig,
)
from xtuner.v1.model.core.fsdp import ParallelTopology, iter_block_group_modules
from xtuner.v1.model.core.runtime_compile import clean_checkpoint_fqn
from xtuner.v1.utils import get_device, get_logger, log_rank0
from xtuner.v1.utils.dist_utils import get_device_mesh


DEVICE = get_device()
logger = get_logger()


class BaseComposeConfig(XTunerBaseModelConfig):
    model_config = ConfigDict(
        title="Base model config for xtuner",
        extra="forbid",
    )
    vision_config: XTunerBaseModelConfig
    projector_config: XTunerBaseModelConfig
    text_config: XTunerBaseModelConfig

    freeze_vision: bool = False
    freeze_projector: bool = False
    freeze_language: bool = False

    def validate_resume_compatibility(self, saved_model_cfg: Mapping[str, Any]) -> None:
        """Delegate resume compatibility validation to each configured sub-
        tower config."""
        for field in ("text_config", "vision_config", "projector_config"):
            sub_cfg = getattr(self, field, None)
            saved_sub = saved_model_cfg.get(field)
            if isinstance(sub_cfg, XTunerBaseModelConfig) and isinstance(saved_sub, Mapping):
                sub_cfg.validate_resume_compatibility(saved_sub)


@dataclass(frozen=True)
class TowerSpec:
    """Declarative tower entry shared by FSDP, HF save/load and RL
    WeightIterator."""

    name: str
    module: BaseModel[Any] | None
    hf_save_prefix: str
    is_language: bool = False
    config_scope: Literal["root", "text_config", "vision_config", "audio_config"] = "root"


def init_world_mesh() -> DeviceMesh:
    return get_device_mesh(DEVICE, (dist.get_world_size(),))


class BaseComposeModel(BaseModel):
    """Infrastructure-only multi-tower container delegating all HF persistence
    to ``ComposeCheckpointService``."""

    language_model: BaseModel[Any]
    vision_tower: BaseModel[Any] | None
    multi_modal_projector: BaseModel[Any] | None
    only_llm_forward: bool = False

    def __init__(
        self,
        config: BaseComposeConfig,
        *,
        checkpoint_io: ComposeCheckpointService | None = None,
    ):
        super().__init__(config, checkpoint_io=checkpoint_io)
        compile_off = config.compile_cfg is False or DEVICE == "npu"

        def build_tower(sub_cfg: XTunerBaseModelConfig | None) -> Any:
            if sub_cfg is None:
                return None
            # 父级显式关闭或指定 dict 编译配置时，在浅拷贝上关闭子塔默认编译，统一由父容器应用且不改动原配置。
            if compile_off or (isinstance(config.compile_cfg, dict) and sub_cfg.compile_cfg is None):
                return sub_cfg.model_copy(update={"compile_cfg": False}).build()
            return sub_cfg.build()

        self.vision_tower = build_tower(config.vision_config)
        self.multi_modal_projector = build_tower(config.projector_config)
        self.language_model = build_tower(config.text_config)

        self._maybe_enable_compile(self.compile_cfg)
        self._freeze_modules()

    def named_towers(self) -> tuple[TowerSpec, ...]:
        """Default 3-tower order; subclasses extend/reorder to declare extra
        (e.g. audio) or ``None`` towers."""
        return (
            TowerSpec(
                "language_model", self.language_model, "model-language", is_language=True, config_scope="text_config"
            ),
            TowerSpec("vision_tower", self.vision_tower, "model-vision", config_scope="vision_config"),
            TowerSpec("multi_modal_projector", self.multi_modal_projector, "model-projector"),
        )

    def prefetch_chain(self) -> list[tuple[nn.Module, list[nn.Module]]]:
        """Derive cross-tower FSDP2 prefetch edges from ``named_towers()`` and
        ``fsdp_block_groups()``."""
        # 预留跨塔前向预取契约：按 named_towers() 顺序衔接各塔首末 FSDP 单元，新增塔只需声明 TowerSpec 与 fsdp_block_groups()
        lang = next((s.module for s in self.named_towers() if s.is_language and s.module is not None), None)
        if lang is None:
            return []
        fsdp_cfg = self.fsdp_config or FSDPConfig()
        edges: list[tuple[nn.Module, list[nn.Module]]] = []
        prev: nn.Module = getattr(lang, "embed_tokens", lang)
        for spec in self.named_towers():
            if spec.is_language or spec.module is None or self.only_llm_forward:
                continue
            blocks = [
                block
                for group in spec.module.fsdp_block_groups(fsdp_cfg)
                if group.prefetch and group.shard_each_block
                for block in iter_block_group_modules(group)
            ]
            first_unit = blocks[0] if blocks else spec.module
            last_unit = blocks[-1] if blocks else spec.module
            edges.append((prev, [first_unit]))
            prev = last_unit
        if prev is not lang:
            edges.append((prev, [lang]))
        layers = getattr(lang, "layers", None)
        if layers is not None and len(layers) > 0:
            first_layer = layers["0"] if isinstance(layers, (dict, nn.ModuleDict)) else layers[0]
            edges.append((lang, [first_layer]))
        return edges

    def iter_weight_sync_towers(self, *, language_only: bool = False) -> list[tuple[str, BaseModel[Any]]]:
        """Return ``(name, module)`` towers for RL HF-bucket weight sync,
        skipping ``None`` towers."""
        return [
            (spec.name, spec.module)
            for spec in self.named_towers()
            if spec.module is not None and (spec.is_language or not language_only)
        ]

    def attach_zero_dummy_visual(
        self, inputs_embeds: torch.Tensor, dummy_fn: Callable[[], torch.Tensor]
    ) -> torch.Tensor:
        """Attach ``dummy_fn() * 0`` so vision FSDP all-gathers stay rank-
        symmetric on empty-media packs."""
        if self.only_llm_forward:
            return inputs_embeds
        return inputs_embeds + (dummy_fn().sum() * 0.0).to(device=inputs_embeds.device, dtype=inputs_embeds.dtype)

    def _freeze_modules(self):
        freeze_vision = self.config.freeze_vision or self.only_llm_forward
        if freeze_vision and self.vision_tower is not None:
            self.vision_tower.requires_grad_(False)
            self.vision_tower.eval()
            log_rank0.info("Freeze vision tower")
        freeze_projector = self.config.freeze_projector or self.only_llm_forward
        if freeze_projector and self.multi_modal_projector is not None:
            self.multi_modal_projector.requires_grad_(False)
            self.multi_modal_projector.eval()
            log_rank0.info("Freeze multi modal projector")
        freeze_language = self.config.freeze_language
        if freeze_language and self.language_model is not None:
            self.language_model.requires_grad_(False)
            self.language_model.eval()
            log_rank0.info("Freeze language model")

    @override
    def init_weights(self) -> None:
        for spec in self.named_towers():
            if spec.module is not None:
                spec.module.init_weights()

    @override
    def set_hf(self, hf_path: str | Path) -> None:
        self._require_checkpoint_io().set_hf(hf_path)

    def fully_shard(
        self,
        fsdp_config: FSDPConfig,
        *,
        materialize_device: torch.device | str | None = None,
    ) -> Self:
        self.fsdp_config = fsdp_config
        self._lock_activation_offload(fsdp_config)
        self.before_fsdp_shard(fsdp_config)
        for spec in self.named_towers():
            if spec.module is not None:
                spec.module.fully_shard(self.fsdp_config, materialize_device=materialize_device)

        # 与 main 对齐：非语言子塔与 Compose 根保持全局 1D FSDP，梯度范数由 cal_total_norm 按各参数 DTensor.device_mesh 分组自洽归约
        topo = ParallelTopology.build(simple_1d=True)
        self._apply_topology(topo)

        mp_policy = MixedPrecisionPolicy(param_dtype=fsdp_config.param_dtype, reduce_dtype=fsdp_config.reduce_dtype)
        self.precision.set_default_mp_policy(mp_policy)
        self.sync_precision()

        has_direct_params = any(True for _ in self.parameters(recurse=False))
        has_fsdp_towers = any(
            isinstance(spec.module, FSDPModule) or any(isinstance(m, FSDPModule) for m in spec.module.modules())
            for spec in self.named_towers()
            if spec.module is not None
        )
        has_unsharded_child_params = any(not isinstance(p, DTensor) for p in self.parameters())
        # PyTorch 2.9 FSDP2 单根约束：5 大 VLM 均在 compose.forward() 中先调用 language_model.embed_tokens 再进入
        # language_model(...)；保持根级 fully_shard(self) 才能建立统一单根 _lazy_init 与跨塔预取共享 _comm_ctx
        # （且当所有子塔已完成分片时 root._fsdp_param_group 为 None，零额外集合通信开销），并接管 fully_shard=False 子塔参数。
        if has_direct_params or has_fsdp_towers or has_unsharded_child_params:
            self._sharder.shard_module(
                self,
                self,
                mesh=topo.shard_mesh,
                world_mesh=topo.world_mesh,
                precision=self.precision,
                reshard_after_forward=fsdp_config.reshard_after_forward,
                offload_policy=CPUOffloadPolicy() if fsdp_config.cpu_offload else None,
                ignored_params_fn=self.fsdp_ignored_params,
            )

        for src, targets in self.prefetch_chain():
            fsdp_targets: list[FSDPModule] = [cast(FSDPModule, t) for t in targets if isinstance(t, FSDPModule)]
            if isinstance(src, FSDPModule) and fsdp_targets:
                src.set_modules_to_forward_prefetch(fsdp_targets)

        self._sharder.materialize_meta(self, materialize_device if materialize_device is not None else self.device)
        # 子塔经父容器分片/物化后参数布局已更新，刷新全部塔的精度声明与 LoadSpec 以同步 DTensor 分片信息
        for spec in self.named_towers():
            if spec.module is not None:
                spec.module._notify_weights_rematerialized()
        self._notify_weights_rematerialized()
        return self

    def prepare_hf(self, hf_path: str | Path, strict: bool = True) -> Any:  # type: ignore[override]
        return self._require_checkpoint_io().prepare_hf(hf_path, strict=strict)

    def materialize_prepared_hf(self, prepared: Any, *, device: torch.device | str = DEVICE) -> None:  # type: ignore[override]
        self._require_checkpoint_io().materialize_prepared_hf(prepared, device=device)

    def from_hf(  # type: ignore[override]
        self,
        hf_path: str | Path,
        strict: bool = True,
        *,
        load_device: torch.device | str | None = None,
    ) -> Any:
        return self._require_checkpoint_io().from_hf(hf_path, strict=strict, load_device=load_device)

    def save_hf(  # type: ignore[override]
        self,
        hf_dir: Path | str,
        save_dtype: torch.dtype = torch.bfloat16,
        safetensors_prefix: str = "model",
    ) -> Any:
        for spec in self.named_towers():
            if spec.module is not None:
                spec.module.sync_precision()
        self.sync_precision()
        return self._require_checkpoint_io().save_hf(hf_dir, save_dtype, safetensors_prefix)

    def collect_optim_param_roles(self) -> dict[str, str]:
        """Aggregate tower roles with ``{tower_name}.`` prefixes and AC-cleaned
        FQNs (F5)."""
        merged = {clean_checkpoint_fqn(k): v for k, v in super().collect_optim_param_roles().items()}
        for spec in self.named_towers():
            if spec.module is None:
                continue
            prefix = clean_checkpoint_fqn(spec.name)
            for sub_name, role in spec.module.collect_optim_param_roles().items():
                merged[f"{prefix}.{clean_checkpoint_fqn(sub_name)}"] = role
        return merged

    def collect_merged_hf_keys(self) -> dict[str, str]:
        """Return HF key -> owning tower name, rejecting cross-tower duplicate
        HF keys (F2)."""
        if isinstance(self._checkpoint_io, ComposeCheckpointService):
            return self._checkpoint_io.collect_merged_hf_keys()
        # 未绑 ComposeCheckpointService 时严格保持纯 Rank-5：只按清洗后的 state_dict 参数名合并查重。
        merged: dict[str, str] = {}
        for spec in self.named_towers():
            tower = spec.module
            if tower is None:
                continue
            for hf_key in sorted({tower._clean_param_name(n) for n in tower.state_dict()}):
                if hf_key in merged:
                    raise ValueError(
                        f"Duplicate HF weight key {hf_key!r} exported by both {merged[hf_key]!r} and {spec.name!r}"
                    )
                merged[hf_key] = spec.name
        return merged

    def pre_micro_batch_forward(self, data_batches: Sequence[ModelItem]) -> DataBatchInfo:
        return self.language_model.pre_micro_batch_forward(data_batches)

    def post_micro_batch_forward(self, batch_outputs: Sequence[ModelOutputs]) -> BatchForwardInfo:
        return self.language_model.post_micro_batch_forward(batch_outputs)

    @override
    def scale_and_reduce_grad(self):
        for spec in self.named_towers():
            if spec.module is not None:
                spec.module.scale_and_reduce_grad()
        super().scale_and_reduce_grad()

    @override
    def destroy_runtime_resources(self) -> None:
        for spec in self.named_towers():
            if spec.module is not None:
                spec.module.destroy_runtime_resources()
        super().destroy_runtime_resources()

    @override
    def build_loss_ctx_batch(  # type: ignore[override]
        self,
        data_batch: list[dict],
        sp_mesh: DeviceMesh | None = None,
    ) -> list[dict[str, BaseLossContext]]:
        """Delegate loss_ctx building to the language model."""
        return cast(Any, self.language_model).build_loss_ctx_batch(data_batch, sp_mesh=sp_mesh)


# --- Reusable Vision SP Sharders & Zero-Sync Splice Primitives (ADR-0004) ---


class ImageFrameSharder:
    """Whole-image / frame SP sharding across SP ranks (InternS1,
    DeepSeek-V4.1); 0 intra-ViT collectives."""

    @staticmethod
    def partition_images(
        image_grids_cpu: Sequence[tuple[int, int, int]] | torch.Tensor,
        *,
        sp_size: int,
    ) -> list[list[int]]:
        """Pack whole images onto ``sp_size`` ranks by descending patch count
        (LPT greedy, pure CPU)."""
        if sp_size < 1:
            raise ValueError(f"sp_size must be >= 1, got {sp_size}")
        grids = _normalize_grids(image_grids_cpu)
        patch_counts = [t * h * w for t, h, w in grids]
        loads = [0] * sp_size
        assigned: list[list[int]] = [[] for _ in range(sp_size)]
        for idx in sorted(range(len(grids)), key=lambda i: (-patch_counts[i], i)):
            r = min(range(sp_size), key=lambda r: (loads[r], r))
            assigned[r].append(idx)
            loads[r] += patch_counts[idx]
        for indices in assigned:
            indices.sort()
        return assigned

    @staticmethod
    def run_sharded(
        pixel_values: torch.Tensor,
        image_grids_cpu: Sequence[tuple[int, int, int]] | torch.Tensor,
        *,
        encode_fn: Callable[[torch.Tensor, list[tuple[int, int, int]]], torch.Tensor | Sequence[torch.Tensor]],
        dummy_fn: Callable[[], torch.Tensor],
        sp_mesh: DeviceMesh | None = None,
    ) -> torch.Tensor:
        """Encode images sharded by whole-image cost and return global-order
        features on every SP rank."""
        grids = _normalize_grids(image_grids_cpu)
        num_images = len(grids)
        patch_counts = [t * h * w for t, h, w in grids]
        total_patches = sum(patch_counts)
        sp_size = sp_mesh.size() if sp_mesh is not None else 1

        # 输入形状不一致在所有 rank 集合通信之前统一报错，避免部分 rank 抛错而其余 rank 卡在 all_gather
        if num_images > 0 and pixel_values.shape[0] == 0:
            raise ValueError(f"pixel_values has 0 rows on dim0 but {num_images} image grids were provided")
        if pixel_values.shape[0] not in (total_patches, num_images) and num_images > 0:
            raise ValueError(
                f"pixel_values dim0 ({pixel_values.shape[0]}) matches neither total patches "
                f"({total_patches}) nor image count ({num_images})."
            )

        if sp_size <= 1:
            if num_images == 0:
                return _dummy_empty_rows(dummy_fn())
            chunks = _flatten_to_2d_chunks(encode_fn(pixel_values, grids), grids, patch_counts)
            return torch.cat(chunks, dim=0)

        assert sp_mesh is not None
        sp_group = sp_mesh.get_group()
        assigned = ImageFrameSharder.partition_images(grids, sp_size=sp_size)
        indices = assigned[sp_mesh.get_local_rank()]

        if not indices:
            # 本 rank 未分到图像：用 dummy * 0 空切片参与集合通信，保证 FSDP 前反向 all-gather/reduce 对称且不污染输出
            send = _dummy_empty_rows(dummy_fn())
            local_out_lens: list[int] = []
        else:
            local_grids = [grids[i] for i in indices]
            if pixel_values.shape[0] == total_patches and (
                pixel_values.ndim == 2 or pixel_values.shape[0] != num_images
            ):
                global_offsets: list[int] = []
                offset = 0
                for c in patch_counts:
                    global_offsets.append(offset)
                    offset += c
                local_pv = torch.cat(
                    [pixel_values[global_offsets[i] : global_offsets[i] + patch_counts[i]] for i in indices],
                    dim=0,
                )
            else:
                local_pv = torch.cat([pixel_values[i : i + 1] for i in indices], dim=0)
            chunks = _flatten_to_2d_chunks(
                encode_fn(local_pv, local_grids),
                local_grids,
                [patch_counts[i] for i in indices],
            )
            local_out_lens = [int(c.shape[0]) for c in chunks]
            send = torch.cat(chunks, dim=0)

        gathered_out_lens: list[list[int]] = [[] for _ in range(sp_size)]
        dist.all_gather_object(gathered_out_lens, local_out_lens, group=sp_group)
        rank_lengths = [sum(lens) for lens in gathered_out_lens]
        max_len = max(rank_lengths)
        if max_len == 0:
            # 全部 rank 均无真实输出 token：各 rank 一致跳过 all_gather，保持集合通信对称
            return send

        if send.shape[0] < max_len:
            pad = send.new_zeros((max_len - send.shape[0], send.shape[1]))
            send = torch.cat([send, pad], dim=0)

        gathered = torch.cat(list(distF.all_gather(send.contiguous(), group=sp_group)), dim=0)
        pieces: dict[int, torch.Tensor] = {}
        for r in range(sp_size):
            lens = gathered_out_lens[r]
            if not lens:
                continue
            rank_block = gathered[r * max_len : r * max_len + rank_lengths[r]]
            for global_idx, img_feat in zip(assigned[r], torch.split(rank_block, lens, dim=0)):
                pieces[global_idx] = img_feat

        if len(pieces) != num_images:
            raise RuntimeError(f"Internal error: gathered {len(pieces)} image feature chunks, expected {num_images}")
        return torch.cat([pieces[i] for i in range(num_images)], dim=0)


class PatchSequenceSharder:
    """Merge-aligned patch sequence SP sharding for Qwen3-VL / GLM-5.3 (runs
    ViT+projector locally per shard)."""

    @staticmethod
    def shard_patches(
        patches: torch.Tensor,
        *,
        merge_unit: int,
        sp_mesh: DeviceMesh | None = None,
        sp_rank: int | None = None,
        sp_size: int | None = None,
    ) -> tuple[torch.Tensor, int]:
        """Shard 1D patches on ``merge_unit``-aligned boundaries, padding the
        tail to equal shard length."""
        if merge_unit < 1:
            raise ValueError(f"merge_unit must be >= 1, got {merge_unit}")
        if sp_size is None:
            sp_size = sp_mesh.size() if sp_mesh is not None else 1
        if sp_size < 1:
            raise ValueError(f"sp_size must be >= 1, got {sp_size}")
        if sp_rank is None:
            sp_rank = sp_mesh.get_local_rank() if sp_mesh is not None else 0
        total = int(patches.shape[0])
        if sp_size == 1:
            return patches, total
        if not 0 <= sp_rank < sp_size:
            raise ValueError(f"sp_rank {sp_rank} out of range for sp_size {sp_size}")

        divisor = sp_size * merge_unit
        padded_total = total + ((-total) % divisor)
        split_size = padded_total // sp_size
        # 先按 rank 区间切片，只为本 rank 尾部补零；绝不 torch.cat 整块 CPU patches（可达 4-5GB）造成全量拷贝
        slice_start = min(sp_rank * split_size, total)
        slice_end = min((sp_rank + 1) * split_size, total)
        local = patches[slice_start:slice_end].contiguous()
        local_pad = split_size - (slice_end - slice_start)
        if local_pad > 0:
            local = torch.cat([local, patches.new_zeros((local_pad, *patches.shape[1:]))], dim=0)
        return local, total

    @staticmethod
    def gather_merged_features(
        local_features: torch.Tensor,
        *,
        total_tokens: int,
        sp_mesh: DeviceMesh | None = None,
    ) -> torch.Tensor:
        """All-gather per-rank merged features differentiably and trim trailing
        SP padding rows."""
        if sp_mesh is None or sp_mesh.size() <= 1:
            return local_features[:total_tokens]
        gathered = distF.all_gather(local_features.contiguous(), group=sp_mesh.get_group())
        return torch.cat(list(gathered), dim=0)[:total_tokens]


def splice_visual_features(
    inputs_embeds: torch.Tensor,
    mask: torch.Tensor,
    features: torch.Tensor,
    *,
    expected_count: int | None = None,
) -> torch.Tensor:
    """Vectorized differentiable splice of visual features into placeholder
    positions (no ``.item()`` sync)."""
    if mask.dtype != torch.bool:
        raise TypeError(f"mask must be torch.bool, got {mask.dtype}")
    out = inputs_embeds.clone()
    if expected_count is not None and features.shape[0] != expected_count:
        raise ValueError(f"Visual feature count {features.shape[0]} != expected_count {expected_count}")
    if mask.shape != out.shape[:-1]:
        raise ValueError(f"Boolean mask shape {tuple(mask.shape)} != token shape {tuple(out.shape[:-1])}")
    out[mask] = features.to(device=out.device, dtype=out.dtype)
    return out


def splice_sharded_visual_features(
    inputs_embeds: torch.Tensor,
    local_mask: torch.Tensor,
    global_mask: torch.Tensor,
    features: torch.Tensor,
    *,
    shard_start: int = 0,
    expected_count: int | None = None,
) -> torch.Tensor:
    """Fixed-shape, zero-sync SP visual splice using ``cumsum`` +
    ``torch.where``."""
    if local_mask.dtype != torch.bool or global_mask.dtype != torch.bool:
        raise TypeError(f"local_mask and global_mask must be torch.bool, got {local_mask.dtype} / {global_mask.dtype}")
    if shard_start < 0:
        raise ValueError(f"shard_start must be >= 0, got {shard_start}")
    if expected_count is not None and features.shape[0] != expected_count:
        raise ValueError(f"Visual feature count {features.shape[0]} != expected_count {expected_count}")
    if local_mask.shape != inputs_embeds.shape[:-1]:
        raise ValueError(
            f"Boolean local_mask shape {tuple(local_mask.shape)} != token shape {tuple(inputs_embeds.shape[:-1])}"
        )
    if global_mask.ndim != local_mask.ndim or global_mask.shape[:-1] != local_mask.shape[:-1]:
        raise ValueError(
            f"global_mask leading shape {tuple(global_mask.shape[:-1])} != local_mask {tuple(local_mask.shape[:-1])}"
        )
    if features.shape[0] == 0:
        return inputs_embeds + features.to(device=inputs_embeds.device, dtype=inputs_embeds.dtype).sum() * 0.0

    local_len = local_mask.shape[-1]
    if global_mask.ndim > 1 and global_mask.numel() != global_mask.shape[-1]:
        flat_global = global_mask.reshape(-1, global_mask.shape[-1]).long()
        row_totals = flat_global.sum(dim=-1, keepdim=True)
        row_offsets = row_totals.cumsum(dim=0) - row_totals
        global_cum = (flat_global.cumsum(dim=-1) + row_offsets).reshape(global_mask.shape)
    else:
        global_cum = global_mask.long().cumsum(dim=-1)

    local_cum = global_cum[..., shard_start : shard_start + local_len]
    if local_cum.shape[-1] < local_len:
        # 兼容调用方在尾部额外 pad 超出 global_mask 长度的切片：超出部分 local_mask 为 False，补 0 不参与写入。
        local_cum = F.pad(local_cum, (0, local_len - local_cum.shape[-1]), value=0)
    safe_idx = (local_cum - 1).clamp(min=0, max=features.shape[0] - 1)
    feats = features.to(device=inputs_embeds.device, dtype=inputs_embeds.dtype)
    gathered = feats[safe_idx]
    return torch.where(local_mask.unsqueeze(-1), gathered, inputs_embeds)


def _normalize_grids(image_grids_cpu: Sequence[tuple[int, int, int]] | torch.Tensor) -> list[tuple[int, int, int]]:
    if isinstance(image_grids_cpu, torch.Tensor):
        if image_grids_cpu.device.type != "cpu":
            raise ValueError(f"image_grids_cpu must be a CPU tensor (0 GPU->CPU syncs), got {image_grids_cpu.device}")
        return [(int(t), int(h), int(w)) for t, h, w in image_grids_cpu.tolist()]
    return [(int(t), int(h), int(w)) for t, h, w in image_grids_cpu]


def _dummy_empty_rows(dummy_out: torch.Tensor) -> torch.Tensor:
    """Build a ``[0, C]`` tensor attached to the dummy graph (safe for
    0-D/1-D/ND dummy outputs)."""
    zero_out = dummy_out * 0.0
    if zero_out.ndim == 0:
        return zero_out.reshape(1, 1)[:0]
    return zero_out.reshape(-1, zero_out.shape[-1])[:0]


def _flatten_to_2d_chunks(
    encoded: torch.Tensor | Sequence[torch.Tensor],
    local_grids: list[tuple[int, int, int]],
    local_patch_counts: list[int],
) -> list[torch.Tensor]:
    """Normalize ``encode_fn`` output into one 2D ``[tokens_i, C]`` tensor per
    local image."""
    if isinstance(encoded, torch.Tensor):
        if encoded.ndim == 2:
            if len(local_grids) == 1:
                chunks = [encoded]
            elif encoded.shape[0] == sum(local_patch_counts):
                chunks = list(torch.split(encoded, local_patch_counts, dim=0))
            else:
                raise ValueError(
                    f"2D encode_fn output rows ({encoded.shape[0]}) != local input patch count sum "
                    f"({sum(local_patch_counts)}) for {len(local_grids)} images; return a sequence of per-image "
                    "tensors ([tokens_i, C]) or [num_local, tokens, C] when per-image token counts differ"
                )
        elif encoded.ndim == 3:
            if encoded.shape[0] != len(local_grids):
                raise ValueError(
                    f"3D encode_fn output dim0 ({encoded.shape[0]}) != local image count ({len(local_grids)})"
                )
            chunks = [c.reshape(-1, c.shape[-1]) for c in encoded.unbind(dim=0)]
        else:
            if encoded.ndim < 2 or len(local_grids) != 1:
                raise ValueError(f"Unsupported encode_fn output shape {tuple(encoded.shape)}")
            chunks = [encoded.reshape(-1, encoded.shape[-1])]
    else:
        if len(encoded) != len(local_grids):
            raise ValueError(f"encode_fn returned {len(encoded)} feature chunks for {len(local_grids)} local images")
        chunks = [c if c.ndim == 2 else c.reshape(-1, c.shape[-1]) for c in encoded]

    if {int(c.shape[-1]) for c in chunks} != {chunks[0].shape[-1]}:
        raise ValueError("encode_fn per-image chunks must share the same feature dimension C")
    return chunks


__all__ = [
    "BaseComposeConfig",
    "BaseComposeModel",
    "ImageFrameSharder",
    "PatchSequenceSharder",
    "TowerSpec",
    "init_world_mesh",
    "splice_sharded_visual_features",
    "splice_visual_features",
]
