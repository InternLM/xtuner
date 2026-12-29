from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Self, cast

import torch
import torch.distributed as dist
import torch.nn as nn
from pydantic import ConfigDict
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.fsdp import (
    CPUOffloadPolicy,
    FSDPModule,
    MixedPrecisionPolicy,
)
from typing_extensions import override

from xtuner.v1.config import FSDPConfig
from xtuner.v1.loss import BaseLossContext
from xtuner.v1.model_core.base import (
    BaseModel,
    BatchForwardInfo,
    DataBatchInfo,
    ModelItem,
    ModelOutputs,
    XTunerBaseModelConfig,
)
from xtuner.v1.model_core.checkpointing import apply_activation_checkpointing, clean_checkpoint_fqn
from xtuner.v1.model_core.ports import ComposeCheckpointService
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
        """Delegate resume compatibility validation to each configured sub-tower config."""
        for field in ("text_config", "vision_config", "projector_config"):
            sub_cfg = getattr(self, field, None)
            saved_sub = saved_model_cfg.get(field)
            if isinstance(sub_cfg, XTunerBaseModelConfig) and isinstance(saved_sub, Mapping):
                sub_cfg.validate_resume_compatibility(saved_sub)


@dataclass(frozen=True)
class TowerSpec:
    """Declarative tower entry shared by FSDP, HF save/load and RL WeightIterator."""

    name: str
    module: BaseModel[Any] | None
    hf_save_prefix: str
    is_language: bool = False
    config_scope: Literal["root", "text_config", "vision_config", "audio_config"] = "root"


def init_world_mesh():
    device = DEVICE
    world_size = dist.get_world_size()
    return get_device_mesh(device, (world_size,))


def shard_vision_tower(
    tower: BaseModel[Any],
    fsdp_config: FSDPConfig,
    *,
    blocks: Sequence[nn.Module] | nn.ModuleList,
    fsdp_mesh: DeviceMesh,
) -> None:
    """Shard a vision tower with fp32 master weights, vision AC, block FSDP and intra-block prefetch."""
    num_recompute = int(len(blocks) * fsdp_config.vision_recompute_ratio)
    if num_recompute > 0 and not isinstance(blocks, nn.ModuleList):
        raise TypeError(
            f"shard_vision_tower requires blocks to be nn.ModuleList when vision_recompute_ratio selects "
            f"{num_recompute} blocks for AC, got {type(blocks).__name__}; pass tower's registered block ModuleList"
        )

    tower.fsdp_config = fsdp_config
    tower._before_fsdp_shard(fsdp_config)
    tower.fsdp_mesh = fsdp_mesh
    tower._fsdp.world_mesh = fsdp_mesh

    mp_policy = MixedPrecisionPolicy(
        param_dtype=fsdp_config.param_dtype,
        reduce_dtype=fsdp_config.reduce_dtype,
        cast_forward_inputs=False,
    )
    tower.precision.set_default_mp_policy(mp_policy)

    if fsdp_config.requires_grad:
        tower._fsdp.cast_trainable_params_to_fp32()
    else:
        for param in tower.parameters():
            param.requires_grad = False

    offload_policy = CPUOffloadPolicy() if fsdp_config.cpu_offload else None
    use_fsdp = getattr(getattr(tower, "config", None), "fully_shard", True)
    fsdp_blocks: list[FSDPModule] = []
    for idx, block in enumerate(blocks):
        if idx < num_recompute:
            block = apply_activation_checkpointing(
                block,
                preserve_rng_state=fsdp_config.checkpoint_preserve_rng_state,
            )
            if isinstance(blocks, nn.ModuleList):
                blocks[idx] = block
        if use_fsdp:
            tower._fsdp.shard_module(
                mesh=fsdp_mesh,
                reshard_after_forward=True,
                offload_policy=offload_policy,
                module=block,
            )
            fsdp_blocks.append(cast(FSDPModule, block))

    if use_fsdp:
        for cur, nxt in zip(fsdp_blocks[:-1], fsdp_blocks[1:]):
            cur.set_modules_to_forward_prefetch([nxt])
        tower._fsdp.shard_module(
            mesh=fsdp_mesh,
            reshard_after_forward=True,
            offload_policy=offload_policy,
        )
    tower._init_load_spec()


class BaseComposeModel(BaseModel):
    """Infrastructure-only multi-tower container delegating all HF persistence to ``ComposeCheckpointService``."""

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
        self.vision_tower = config.vision_config.build() if config.vision_config is not None else None
        self.multi_modal_projector = config.projector_config.build() if config.projector_config is not None else None
        self.language_model = config.text_config.build()

        self._maybe_enable_compile(self.compile_cfg)
        self._freeze_modules()

    def named_towers(self) -> tuple[TowerSpec, ...]:
        """Default 3-tower order; subclasses extend/reorder to declare extra (e.g. audio) or ``None`` towers."""
        return (
            TowerSpec(
                "language_model", self.language_model, "model-language", is_language=True, config_scope="text_config"
            ),
            TowerSpec("vision_tower", self.vision_tower, "model-vision", config_scope="vision_config"),
            TowerSpec("multi_modal_projector", self.multi_modal_projector, "model-projector"),
        )

    def prefetch_chain(self) -> list[tuple[nn.Module, list[nn.Module]]]:
        """Derive cross-tower FSDP2 prefetch edges from ``named_towers()``."""
        # 预留跨塔前向预取契约：按 named_towers() 顺序衔接各塔首末 FSDP 单元，新增塔只需声明 TowerSpec 与 iter_fsdp_blocks()
        lang = next((s.module for s in self.named_towers() if s.is_language and s.module is not None), None)
        if lang is None:
            return []
        edges: list[tuple[nn.Module, list[nn.Module]]] = []
        prev: nn.Module = getattr(lang, "embed_tokens", lang)
        for spec in self.named_towers():
            if spec.is_language or spec.module is None:
                continue
            blocks = list(spec.module.iter_fsdp_blocks())
            if not blocks:
                raw_blocks = getattr(spec.module, "blocks", None)
                if (
                    isinstance(raw_blocks, (nn.ModuleList, list, tuple))
                    and len(raw_blocks) > 0
                    and isinstance(raw_blocks[0], FSDPModule)
                ):
                    blocks = list(raw_blocks)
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
        """Return ``(name, module)`` towers for RL HF-bucket weight sync, skipping ``None`` towers."""
        return [
            (spec.name, spec.module)
            for spec in self.named_towers()
            if spec.module is not None and (spec.is_language or not language_only)
        ]

    def attach_zero_dummy_visual(
        self, inputs_embeds: torch.Tensor, dummy_fn: Callable[[], torch.Tensor]
    ) -> torch.Tensor:
        """Attach ``dummy_fn() * 0`` so vision FSDP all-gathers stay rank-symmetric on empty-media packs."""
        if self.only_llm_forward:
            return inputs_embeds
        return inputs_embeds + (dummy_fn().sum() * 0.0).to(device=inputs_embeds.device, dtype=inputs_embeds.dtype)

    def _freeze_modules(self):
        freeze_vision = self.config.freeze_vision
        if freeze_vision and self.vision_tower is not None:
            self.vision_tower.requires_grad_(False)
            self.vision_tower.eval()
            log_rank0.info("Freeze vision tower")
        freeze_projector = self.config.freeze_projector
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
        for spec in self.named_towers():
            if spec.module is not None:
                spec.module.fully_shard(self.fsdp_config, materialize_device=materialize_device)

        mp_policy = MixedPrecisionPolicy(param_dtype=fsdp_config.param_dtype, reduce_dtype=fsdp_config.reduce_dtype)
        self.precision.set_default_mp_policy(mp_policy)

        self.fsdp_mesh = init_world_mesh()
        assert self.fsdp_mesh is not None

        self._fsdp.shard_module(
            mesh=self.fsdp_mesh,
            reshard_after_forward=fsdp_config.reshard_after_forward,
            offload_policy=CPUOffloadPolicy() if fsdp_config.cpu_offload else None,
        )

        for src, targets in self.prefetch_chain():
            fsdp_targets: list[FSDPModule] = [cast(FSDPModule, t) for t in targets if isinstance(t, FSDPModule)]
            if isinstance(src, FSDPModule) and fsdp_targets:
                src.set_modules_to_forward_prefetch(fsdp_targets)

        self._fsdp.materialize_meta(materialize_device)
        # 子塔经父容器分片/物化后参数布局已更新，刷新全部塔的 LoadSpec 以同步 DTensor 分片信息
        for spec in self.named_towers():
            if spec.module is not None:
                spec.module._init_load_spec()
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
        return self._require_checkpoint_io().save_hf(hf_dir, save_dtype, safetensors_prefix)

    def collect_optim_param_roles(self) -> dict[str, str]:
        """Aggregate tower roles with ``{tower_name}.`` prefixes and AC-cleaned FQNs (F5)."""
        merged = {clean_checkpoint_fqn(k): v for k, v in super().collect_optim_param_roles().items()}
        for spec in self.named_towers():
            if spec.module is None:
                continue
            prefix = clean_checkpoint_fqn(spec.name)
            for sub_name, role in spec.module.collect_optim_param_roles().items():
                merged[f"{prefix}.{clean_checkpoint_fqn(sub_name)}"] = role
        return merged

    def collect_merged_hf_keys(self) -> dict[str, str]:
        """Return verbatim HF key -> owning tower name, rejecting cross-tower duplicate HF keys (F2)."""
        merged: dict[str, str] = {}
        for spec in self.named_towers():
            tower = spec.module
            if tower is None:
                continue
            tower_keys: set[str] = set()
            # 已构建 load_spec_mapping（含 hf_key_mapping 映射结果）时与真实导出键保持一致。
            specs = getattr(getattr(tower, "_checkpoint_io", None), "load_spec_mapping", None)
            if specs:
                for lspec in specs.values():
                    tower_keys.update(lspec.global_hf_keys)
            else:
                for name in tower.state_dict():
                    runtime_name = tower._clean_param_name(name)
                    tower_keys.update(tower.to_hf_key_list(runtime_name))
            for hf_key in sorted(tower_keys):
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
