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
from torch.distributed.tensor import DTensor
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
from xtuner.v1.model_core.checkpointing import clean_checkpoint_fqn
from xtuner.v1.model_core.fsdp_topology import ParallelTopology, iter_block_group_modules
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


def init_world_mesh() -> DeviceMesh:
    return get_device_mesh(DEVICE, (dist.get_world_size(),))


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
        """Derive cross-tower FSDP2 prefetch edges from ``named_towers()`` and ``fsdp_block_groups()``."""
        # 预留跨塔前向预取契约：按 named_towers() 顺序衔接各塔首末 FSDP 单元，新增塔只需声明 TowerSpec 与 fsdp_block_groups()
        lang = next((s.module for s in self.named_towers() if s.is_language and s.module is not None), None)
        if lang is None:
            return []
        fsdp_cfg = self.fsdp_config or FSDPConfig()
        edges: list[tuple[nn.Module, list[nn.Module]]] = []
        prev: nn.Module = getattr(lang, "embed_tokens", lang)
        for spec in self.named_towers():
            if spec.is_language or spec.module is None:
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
        self._lock_activation_offload(fsdp_config)
        self.before_fsdp_shard(fsdp_config)
        for spec in self.named_towers():
            if spec.module is not None:
                spec.module.fully_shard(self.fsdp_config, materialize_device=materialize_device)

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
            cio = tower.checkpoint_io
            # 已构建 load_spec_mapping（含 hf_key_mapping 映射结果）时与真实导出键保持一致。
            if cio is not None and cio.load_spec_mapping:
                for lspec in cio.load_spec_mapping.values():
                    tower_keys.update(lspec.global_hf_keys)
            elif cio is not None:
                for name in tower.state_dict():
                    runtime_name = tower._clean_param_name(name)
                    tower_keys.update(cio.to_hf_key_list(runtime_name))
            else:
                for name in tower.state_dict():
                    tower_keys.add(tower._clean_param_name(name))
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
