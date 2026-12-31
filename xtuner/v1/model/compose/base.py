import json
import multiprocessing as py_mp
from collections.abc import Callable, Sequence
from concurrent.futures import Future
from dataclasses import dataclass
from pathlib import Path
from shutil import rmtree
from typing import Any, Protocol, Self, cast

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
from xtuner.v1.model import BaseModel
from xtuner.v1.model.base import (
    DEVICE_MODULE,
    AsyncHFSaveHandle,
    BatchForwardInfo,
    DataBatchInfo,
    ModelItem,
    ModelOutputs,
    PreparedHFParams,
    XTunerBaseModelConfig,
)
from xtuner.v1.model.utils.checkpointing import apply_activation_checkpointing
from xtuner.v1.utils import get_device, get_logger, log_rank0
from xtuner.v1.utils.dist_utils import get_device_mesh
from xtuner.v1.utils.process import set_async_save_process_qos

from ..utils.misc import update_weight_map_from_safetensors_index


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


@dataclass(frozen=True)
class TowerSpec:
    """Declarative tower entry shared by FSDP, HF save/load and RL
    WeightIterator.

    Args:
        name (str): Attribute name of the tower on the compose model (e.g. ``"vision_tower"``).
        module (BaseModel | None): The tower module; ``None`` towers are skipped everywhere.
        hf_save_prefix (str): Safetensors file prefix used by ``save_hf`` / ``async_save_hf``.
        is_language (bool): Whether this tower is the language backbone.
    """

    name: str
    module: BaseModel | None
    hf_save_prefix: str
    is_language: bool = False


def init_world_mesh():
    device = DEVICE
    world_size = dist.get_world_size()

    # TODO: Support hsdp_sharding_size
    fsdp_mesh = get_device_mesh(device, (world_size,))
    return fsdp_mesh


def to_hf_key_list_wrapper(fn: Callable[[str], list[str]], convertor: Callable[[str], str]):
    def wrapper(self, *args, **kwargs):
        return [convertor(i) for i in fn(*args, **kwargs)]

    return wrapper


class VisionTowerProtocol(Protocol):
    """Minimal contract for vision towers exposing their FSDP block sequence
    for prefetch wiring.

    Implementations return ``self.blocks`` (an ``nn.ModuleList``, also a ``Sequence[nn.Module]``) so AC-wrapped
    blocks stay registered on the tower when passed to ``shard_vision_tower``.
    """

    def iter_fsdp_blocks(self) -> Sequence[nn.Module] | nn.ModuleList: ...


def shard_vision_tower(
    tower: BaseModel,
    fsdp_config: FSDPConfig,
    *,
    blocks: Sequence[nn.Module] | nn.ModuleList,
    fsdp_mesh: DeviceMesh,
) -> None:
    """Shard a vision tower with fp32 master weights, vision AC, block FSDP and
    intra-block prefetch.

    Args:
        tower (BaseModel): Vision tower owning ``blocks`` and its ``precision`` policy.
        fsdp_config (FSDPConfig): Shared FSDP configuration (uses ``vision_recompute_ratio``).
        blocks (Sequence[nn.Module] | nn.ModuleList): Tower block ``nn.ModuleList`` (required when
            ``vision_recompute_ratio`` selects at least one AC block so wrappers register on the tower).
        fsdp_mesh (DeviceMesh): FSDP device mesh for the vision tower.
    """
    num_recompute = int(len(blocks) * fsdp_config.vision_recompute_ratio)
    if num_recompute > 0 and not isinstance(blocks, nn.ModuleList):
        raise TypeError(
            f"shard_vision_tower requires blocks to be nn.ModuleList when vision_recompute_ratio selects "
            f"{num_recompute} blocks for AC, got {type(blocks).__name__}; pass tower's registered block ModuleList"
        )

    tower.fsdp_config = fsdp_config
    tower.fsdp_mesh = fsdp_mesh
    tower._world_mesh = fsdp_mesh

    mp_policy = MixedPrecisionPolicy(
        param_dtype=fsdp_config.param_dtype,
        reduce_dtype=fsdp_config.reduce_dtype,
        cast_forward_inputs=False,
    )
    tower.precision.set_default_mp_policy(mp_policy)

    if fsdp_config.requires_grad:
        for module in tower.modules():
            for p_name, param in module.named_parameters(recurse=False):
                if param.requires_grad:
                    setattr(module, p_name, nn.Parameter(param.to(dtype=torch.float32)))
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
            tower._fully_shard(
                mesh=fsdp_mesh,
                reshard_after_forward=True,
                offload_policy=offload_policy,
                module=block,
            )
            fsdp_blocks.append(cast(FSDPModule, block))

    if use_fsdp:
        for cur, nxt in zip(fsdp_blocks[:-1], fsdp_blocks[1:]):
            cur.set_modules_to_forward_prefetch([nxt])
        tower._fully_shard(
            mesh=fsdp_mesh,
            reshard_after_forward=True,
            offload_policy=offload_policy,
        )
    tower._init_load_spec()


class BaseComposeModel(BaseModel):
    """Infrastructure-only multi-tower container (ADR-0004 Option 5B); each VLM
    writes its own forward."""

    # Legacy VLMs attach nn.Module towers with custom forward signatures rather than BaseModel;
    # new compose models redeclare these attributes with their concrete tower types.
    language_model: Any
    vision_tower: Any
    multi_modal_projector: Any
    only_llm_forward: bool = False

    def __init__(self, config: BaseComposeConfig):
        super().__init__(config)  # type: ignore[arg-type]
        self._hf_path: Path | None = None

        self.vision_tower = config.vision_config.build() if config.vision_config is not None else None
        self.multi_modal_projector = config.projector_config.build() if config.projector_config is not None else None
        self.language_model = config.text_config.build()

        self._maybe_enable_compile(self.compile_cfg)
        self._freeze_modules()

    def named_towers(self) -> tuple[TowerSpec, ...]:
        """Default 3-tower order; subclasses extend/reorder to declare extra
        (e.g. audio) or ``None`` towers.

        Returns:
            tuple[TowerSpec, ...]: Towers in cross-tower execution order.
        """
        return (
            TowerSpec("language_model", self.language_model, "model-language", is_language=True),
            TowerSpec("vision_tower", self.vision_tower, "model-vision"),
            TowerSpec("multi_modal_projector", self.multi_modal_projector, "model-projector"),
        )

    def prefetch_chain(self) -> list[tuple[nn.Module, list[nn.Module]]]:
        """Derive cross-tower FSDP2 prefetch edges from ``named_towers()``.

        Chains ``embed_tokens -> each non-language tower's (first..last FSDP block | whole tower)
        -> language_model -> language_model.layers["0"]``, skipping ``None`` towers.

        Returns:
            list[tuple[nn.Module, list[nn.Module]]]: ``(source, [prefetch_targets])`` edges.
        """
        # 预留动态多塔推导：自动跳过 None 塔并串接 3 塔 VLM 与未来 4 塔 Omni 的 FSDP2 预取链
        lang = next((s.module for s in self.named_towers() if s.is_language and s.module is not None), None)
        if lang is None:
            return []
        edges: list[tuple[nn.Module, list[nn.Module]]] = []
        prev: nn.Module = getattr(lang, "embed_tokens", lang)
        for spec in self.named_towers():
            if spec.is_language or spec.module is None:
                continue
            iter_blocks = getattr(spec.module, "iter_fsdp_blocks", None)
            blocks = list(iter_blocks()) if callable(iter_blocks) else []
            if not blocks:
                # 兼容未实现 iter_fsdp_blocks 但已按 block 做 FSDP 切分的存量视觉塔（Qwen3VL/GLM53）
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

    def iter_weight_sync_towers(self, *, language_only: bool = False) -> list[tuple[str, BaseModel]]:
        """Return ``(name, module)`` towers for RL HF-bucket weight sync,
        skipping ``None`` towers.

        Args:
            language_only (bool): When True, return only ``is_language`` towers.

        Returns:
            list[tuple[str, BaseModel]]: Towers in ``named_towers()`` order.
        """
        return [
            (spec.name, spec.module)
            for spec in self.named_towers()
            if spec.module is not None and (spec.is_language or not language_only)
        ]

    def attach_zero_dummy_visual(
        self, inputs_embeds: torch.Tensor, dummy_fn: Callable[[], torch.Tensor]
    ) -> torch.Tensor:
        """Attach ``dummy_fn() * 0`` so vision FSDP all-gathers stay rank-
        symmetric on empty-media packs.

        Args:
            inputs_embeds (torch.Tensor): Text token embeddings to return unchanged in value.
            dummy_fn (Callable[[], torch.Tensor]): Zero-arg callable running one minimal visual forward.

        Returns:
            torch.Tensor: ``inputs_embeds`` in value, connected to the dummy visual autograd graph.
        """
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
        super().set_hf(hf_path)
        for spec in self.named_towers():
            if spec.module is not None:
                spec.module.set_hf(hf_path)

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
        # Note: 非常关键，不能删除这个 assert
        assert self.fsdp_mesh is not None

        self._fully_shard(
            mesh=self.fsdp_mesh,
            reshard_after_forward=fsdp_config.reshard_after_forward,
            offload_policy=CPUOffloadPolicy() if fsdp_config.cpu_offload else None,
        )

        for src, targets in self.prefetch_chain():
            fsdp_targets: list[FSDPModule] = [cast(FSDPModule, t) for t in targets if isinstance(t, FSDPModule)]
            if isinstance(src, FSDPModule) and fsdp_targets:
                src.set_modules_to_forward_prefetch(fsdp_targets)

        self._to_empty_meta(materialize_device)
        return self

    def prepare_hf(  # type: ignore[override]
        self, hf_path: str | Path, strict: bool = True
    ) -> dict[str, PreparedHFParams]:
        self._hf_path = Path(hf_path)
        prepared = {
            spec.name: spec.module.prepare_hf(hf_path, strict=False)
            for spec in self.named_towers()
            if spec.module is not None
        }
        if strict and prepared:
            missing = set().union(*(item.missing_keys for item in prepared.values()))
            if missing:
                raise RuntimeError(f"Missing parameters from {hf_path}: {list(missing)}. ")
        return prepared

    def materialize_prepared_hf(  # type: ignore[override]
        self,
        prepared: dict[str, PreparedHFParams],
        *,
        device: torch.device | str = DEVICE,
    ) -> None:
        # 兼容直接以 SimpleNamespace 调用未绑定方法的旧单测
        towers = self.named_towers() if hasattr(self, "named_towers") else BaseComposeModel.named_towers(self)
        for spec in towers:
            if spec.module is not None:
                spec.module.materialize_prepared_hf(prepared[spec.name], device=device)

    def from_hf(
        self,
        hf_path: str | Path,
        strict=True,
        *,
        load_device: torch.device | str | None = None,
    ):
        self._hf_path = Path(hf_path)

        if isinstance(hf_path, Path):
            hf_path = str(hf_path)

        missing: set[str] = set()
        for spec in self.named_towers():
            if spec.module is None:
                continue
            _, _, tower_missing = spec.module.from_hf(hf_path, strict=False, load_device=load_device)
            missing |= tower_missing
        if strict and missing:
            raise RuntimeError(f"Missing parameters from {hf_path}: {list(missing)}. ")

    def save_hf(self, hf_dir: Path | str, save_dtype: torch.dtype = torch.bfloat16, safetensors_prefix: str = "model"):
        hf_dir = Path(hf_dir)
        hf_dir.mkdir(parents=True, exist_ok=True)

        weight_map_dict: dict = {}
        for spec in self.named_towers():
            if spec.module is None:
                continue
            spec.module.save_hf(hf_dir, save_dtype, spec.hf_save_prefix)
            update_weight_map_from_safetensors_index(weight_map_dict, hf_dir)

        if not dist.is_initialized() or dist.get_rank() == 0:
            with open(hf_dir / "model.safetensors.index.json", "w") as f:
                json.dump({"weight_map": weight_map_dict}, f, indent=4)
        if dist.is_initialized():
            dist.barrier()

    def async_save_hf(
        self,
        hf_dir: Path | str,
        save_dtype: torch.dtype = torch.bfloat16,
        safetensors_prefix: str = "model",
    ) -> Future[Path]:
        resources = self._get_async_hf_resources()
        if self._hf_path is None and self.config.hf_config is None:
            raise NotImplementedError(
                "The model is not loaded from Huggingface, and the `hf_config` property is not implemented, so it cannot be saved in Huggingface format."
            )
        # Async HF stages tensors in CPU memory before the writer process flushes them to disk.
        # Allowing multiple in-flight HF saves would make these staged tensors accumulate quickly
        # when background I/O cannot keep up with the training loop.
        if self._pending_async_hf is not None:
            raise RuntimeError(
                "Previous async HF save is still pending. Wait for the returned async HF handle before launching a new one."
            )
        rank = dist.get_rank() if dist.is_initialized() else 0

        if isinstance(hf_dir, str):
            hf_dir = Path(hf_dir)
        tmp_hf_dir = hf_dir.with_name(f".{hf_dir.name}.incomplete")
        if rank == 0:
            if tmp_hf_dir.exists():
                rmtree(tmp_hf_dir)
            tmp_hf_dir.mkdir(parents=True, exist_ok=True)

        module_file_to_names: list[tuple[BaseModel, list[tuple[str, list[str]]]]] = []
        merged_weight_map: dict[str, str] = {}
        for spec in self.named_towers():
            if spec.module is None:
                continue
            file_to_names, weight_map = spec.module._prepare_async_hf_snapshot(
                hf_dir=tmp_hf_dir,
                save_dtype=save_dtype,
                safetensors_prefix=spec.hf_save_prefix,
                device=DEVICE,
            )
            module_file_to_names.append((spec.module, file_to_names))
            merged_weight_map.update(weight_map)

        global_weight_map: dict[str, str] = {}
        for rank_weight_map in self._all_gather_async_hf_object(merged_weight_map):
            global_weight_map.update(cast(dict[str, str], rank_weight_map))
        if rank == 0:
            self._write_hf_index_and_config(hf_dir=tmp_hf_dir, weight_map=global_weight_map)
        self._barrier_async_hf()

        if hasattr(DEVICE_MODULE, "synchronize"):
            DEVICE_MODULE.synchronize()

        mp_ctx = py_mp.get_context("fork")
        process = mp_ctx.Process(
            target=self._run_async_hf_compose_writer,
            args=(
                tmp_hf_dir,
                module_file_to_names,
            ),
            daemon=False,
        )
        process.start()

        handle = AsyncHFSaveHandle(
            process=process,
            hf_dir=hf_dir,
            tmp_hf_dir=tmp_hf_dir,
        )
        commit_future = resources.commit_executor.submit(
            self._commit_async_hf_save,
            handle,
        )
        self._pending_async_hf = handle

        def clear_pending_async_hf(_: Future[Path]) -> None:
            self._clear_pending_async_hf(handle)

        commit_future.add_done_callback(clear_pending_async_hf)
        return commit_future

    def _run_async_hf_compose_writer(
        self,
        tmp_hf_dir: Path,
        module_file_to_names: list[tuple[BaseModel, list[tuple[str, list[str]]]]],
    ) -> None:
        log_rank0.info(f"[Async saving HF to {tmp_hf_dir} writer] started")
        try:
            set_async_save_process_qos()
            for module, file_to_names in module_file_to_names:
                self._write_async_hf_module_snapshot(
                    hf_dir=tmp_hf_dir,
                    module=module,
                    file_to_names=file_to_names,
                )
            log_rank0.info(f"[Async saving HF to {tmp_hf_dir} writer] finished")
        except Exception as exc:
            log_rank0.error(f"[Async saving HF to {tmp_hf_dir} writer] failed: {exc}")
            raise

    def _write_async_hf_module_snapshot(
        self,
        hf_dir: Path,
        module: BaseModel,
        file_to_names: list[tuple[str, list[str]]],
    ) -> None:
        for filename, names in file_to_names:
            tensors: dict[str, torch.Tensor] = {}
            for name in names:
                cache_key = (("root", "hf"), ("name", name))
                cached_tensor = module._async_hf_tensor_cache.get(cache_key)
                if cached_tensor is None:
                    raise RuntimeError(f"Missing cached async HF tensor for key: {name}")
                tensors[name] = cached_tensor
            module._write_hf_save_plan({"hf_dir": hf_dir, "save_tasks": [(filename, tensors)]})

    def pre_micro_batch_forward(self, data_batches: Sequence[ModelItem]) -> DataBatchInfo:
        return self.language_model.pre_micro_batch_forward(data_batches)

    def post_micro_batch_forward(self, batch_outputs: Sequence[ModelOutputs]) -> BatchForwardInfo:
        return self.language_model.post_micro_batch_forward(batch_outputs)

    def scale_and_reduce_grad(self):
        for spec in self.named_towers():
            if spec.module is not None:
                spec.module.scale_and_reduce_grad()
        super().scale_and_reduce_grad()

    @override
    def build_loss_ctx_batch(  # type: ignore[override]
        self,
        data_batch: list[dict],
        sp_mesh: DeviceMesh | None = None,
    ) -> list[dict[str, BaseLossContext]]:
        """Delegate loss_ctx building to the language model."""
        # TODO: Maybe we need to consider the `loss_ctx` of vision model.
        return cast(Any, self.language_model).build_loss_ctx_batch(data_batch, sp_mesh=sp_mesh)
