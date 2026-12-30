from __future__ import annotations

import math
import os
from abc import ABC, abstractmethod
from collections.abc import Iterator, Mapping, Sequence
from collections.abc import Set as AbstractSet
from concurrent.futures import Future
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, Generic, Literal, NamedTuple, cast, overload

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from pydantic import ConfigDict
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.tensor import DTensor
from typing_extensions import Self, TypeVar

from xtuner.v1.config import FSDPConfig
from xtuner.v1.data_proto import SequenceContext
from xtuner.v1.float8.float8_handler import Float8Handler
from xtuner.v1.loss import BaseLossConfig, BaseLossContext
from xtuner.v1.model.core.fsdp import (
    FSDPBlockGroup,
    FSDPSharder,
    FSDPShardPlan,
    ParallelTopology,
    reduce_replicated_grads,
)
from xtuner.v1.model.core.precision import PrecisionPolicy
from xtuner.v1.model.core.runtime_compile import ModuleCompiler, clean_checkpoint_fqn, unwrap_checkpoint
from xtuner.v1.model.core.types import (
    DEFAULT_FLOAT8_CFG,
    DEVICE,
    DEVICE_MODULE,
    BatchForwardInfo,
    DataBatchInfo,
    HeadConfig,
    HFSaveCfg,
    ModelItem,
    ModelOutputs,
    TorchCompileOption,
    TransformerConfig,
    XTunerBaseModelConfig,
    is_float8_weight,
)
from xtuner.v1.module.decoder_layer.contract import DecoderLayerContract, PositionEmbeddings
from xtuner.v1.module.rope.protocol import DefaultRoPEConfig, RoPEConfig
from xtuner.v1.ops.base import WeightDequantizer
from xtuner.v1.utils import profile_time_and_memory as profile_time_and_memory
from xtuner.v1.utils.dist_utils import get_device_mesh
from xtuner.v1.utils.load_spec import LoadSpec
from xtuner.v1.utils.log_info import ModelForwardExtraLogInfo


if TYPE_CHECKING:
    from xtuner.v1.utils.loader import HFCheckpointLoader


__all__ = [
    "BaseModel", "BatchForwardInfo", "CheckpointExtension", "CheckpointService", "ComposeCheckpointService",
    "ConfigDict", "ConfigQuantScope", "DEFAULT_FLOAT8_CFG", "DEVICE", "DEVICE_MODULE", "DTensorEmbedding",
    "DataBatchInfo", "DecoderLayerContract", "DecoderLayerDict", "ExportedWeightReport", "FSDPBlockGroup",
    "FSDPShardPlan", "FSDPSharder", "HFConfigProtocol", "HFSaveCfg", "HeadConfig", "HeadLoadPlan", "ModelItem",
    "ModelOutputs", "ModuleCompiler", "ParallelTopology", "PositionEmbeddings", "PrecisionPolicy",
    "TorchCompileOption", "TowerExportReport", "TransformerConfig", "XTunerBaseModelConfig", "is_float8_weight",
    "reduce_replicated_grads", "resolve_rotary_pos_emb",
]  # fmt: skip

ConfigT = TypeVar("ConfigT", bound=XTunerBaseModelConfig, default=XTunerBaseModelConfig)


class BaseModel(nn.Module, Generic[ConfigT]):
    """Pure execution-domain model facade over zero-backpointer precision, FSDP
    and compile services.

    HF checkpoint mapping and persistence state live exclusively in an injected
    ``CheckpointService`` (bound via ``Config.build`` or ``bind_checkpoint_io``).
    """

    fsdp_mesh: DeviceMesh | None = None
    hsdp_mesh: DeviceMesh | None = None
    fsdp_config: FSDPConfig | None = None
    config: ConfigT

    FSDP_SHARD_DIM = 0
    fsdp_root_reshard_after_forward: ClassVar[bool | None] = None

    def __init__(
        self,
        config: ConfigT,
        *,
        checkpoint_io: CheckpointService | None = None,
    ) -> None:
        super().__init__()
        self.config = config
        self.precision = PrecisionPolicy()
        self._checkpoint_io: CheckpointService | None = checkpoint_io
        self._sharder = FSDPSharder()
        self._compiler = ModuleCompiler()
        self._topology: ParallelTopology | None = None
        self._compile_cfg = self._compiler.resolve(self.config, self.default_compile_cfg)
        self._float8_handler: Float8Handler | None = None
        self._activation_offload_cached: bool | None = None

    def _lock_activation_offload(self, fsdp_config: FSDPConfig) -> bool:
        enabled = (
            fsdp_config.activation_offload
            if fsdp_config.activation_offload is not None
            else (os.getenv("XTUNER_ACTIVATION_OFFLOAD", "0") == "1")
        )
        self._activation_offload_cached = enabled
        return enabled

    @property
    def activation_offload_enabled(self) -> bool:
        if self._activation_offload_cached is not None:
            return self._activation_offload_cached
        return os.getenv("XTUNER_ACTIVATION_OFFLOAD", "0") == "1"

    # --- Narrow HF Checkpoint Entrypoints ---

    @property
    def checkpoint_io(self) -> CheckpointService | None:
        """Bound HF checkpoint service, or ``None`` for a pure execution-domain
        model."""
        return self._checkpoint_io

    def bind_checkpoint_io(self, io: CheckpointService) -> None:
        self._checkpoint_io = io
        # 仅在 BaseModel.__init__ 完成后同步扫描 precision（子类可在 super().__init__ 前预先绑定 io）
        if "precision" in self.__dict__:
            self.sync_precision()

    def _require_checkpoint_io(self) -> CheckpointService:
        if self._checkpoint_io is None:
            raise RuntimeError(
                f"{type(self).__name__} has no bound CheckpointService; "
                "call bind_checkpoint_io() or build the model from an HF-aware Config before HF I/O."
            )
        return self._checkpoint_io

    def set_hf(self, hf_path: str | Path) -> None:
        self._require_checkpoint_io().set_hf(hf_path)

    def from_hf(
        self,
        hf_path: str | Path,
        strict: bool = True,
        *,
        load_device: torch.device | str | None = None,
    ) -> tuple[set[str], set[str], set[str]]:
        return self._require_checkpoint_io().from_hf(hf_path, strict=strict, load_device=load_device)

    def save_hf(
        self,
        hf_dir: str | Path,
        save_dtype: torch.dtype = torch.bfloat16,
        safetensors_prefix: str = "model",
    ) -> TowerExportReport | ExportedWeightReport:
        self.sync_precision()
        return self._require_checkpoint_io().save_hf(hf_dir, save_dtype, safetensors_prefix)

    def prepare_hf(self, hf_path: str | Path, strict: bool = True) -> object:
        return self._require_checkpoint_io().prepare_hf(hf_path, strict=strict)

    def materialize_prepared_hf(
        self, prepared: object, *, device: torch.device | str | None = None
    ) -> tuple[set[str], set[str], set[str]] | None:
        return self._require_checkpoint_io().materialize_prepared_hf(prepared, device=device)

    def async_save_hf(
        self,
        hf_dir: str | Path,
        save_dtype: torch.dtype = torch.bfloat16,
        safetensors_prefix: str = "model",
    ) -> Future[Path]:
        self.sync_precision()
        return self._require_checkpoint_io().async_save_hf(hf_dir, save_dtype, safetensors_prefix)

    def destroy_async_hf_resources(self) -> None:
        self._require_checkpoint_io().destroy_async_hf_resources()

    # --- Precision & Weight Rematerialization Synchronization ---

    def sync_precision(self) -> PrecisionPolicy:
        """Scan and validate module-declared FP32 parameters/buffers into
        ``self.precision``."""
        return self.precision.scan(self)

    def _notify_weights_rematerialized(self) -> None:
        """Refresh precision scan and bound ``CheckpointService`` metadata
        after weight changes."""
        self.sync_precision()
        if self._checkpoint_io is not None:
            self._checkpoint_io.on_weights_rematerialized()

    def _apply_topology(self, topology: ParallelTopology) -> None:
        self._topology = topology
        self.fsdp_mesh = topology.fsdp_mesh
        self.hsdp_mesh = topology.hsdp_mesh

    def destroy_runtime_resources(self) -> None:
        """Release model-owned runtime resources (e.g. EP buffers); never
        destroys cached DeviceMeshes."""
        return None

    def trainable_parameters(self):
        return [(name, param) for name, param in self.named_parameters() if param.requires_grad]

    def cal_grad_norm(self, grads: list[DTensor], dtype=torch.float32):
        from xtuner.v1.utils.grad_norm import cal_grad_norm

        return cal_grad_norm(grads, dtype=dtype)

    @property
    def device(self) -> torch.device:
        if self.fsdp_config is not None and self.fsdp_config.cpu_offload:
            return torch.device("cpu")
        return torch.device(DEVICE)

    @property
    def world_mesh(self) -> DeviceMesh | None:
        if self._topology is not None and self._topology.world_mesh is not None:
            return self._topology.world_mesh
        if dist.is_initialized():
            return get_device_mesh(DEVICE, (dist.get_world_size(),))
        return None

    @property
    def topology(self) -> ParallelTopology | None:
        return self._topology

    @property
    def default_compile_cfg(self) -> dict[str, TorchCompileOption]:
        return {}

    @property
    def compile_cfg(self) -> dict[str, TorchCompileOption]:
        cfg = self._compile_cfg.copy()
        for module in self.modules():
            if isinstance(module, BaseModel) and module is not self:
                cfg |= module.compile_cfg
        return cfg

    @property
    def float8_handler(self):
        if (
            self.config.float8_cfg is not None
            and self.config.float8_cfg.enable_float8
            and self._float8_handler is None
        ):
            self._float8_handler = self.config.float8_cfg.build()
            if self.fsdp_mesh is not None:
                self._float8_handler.build_reduce_mesh(self, self.fsdp_mesh)
        return self._float8_handler

    def _clean_param_name(self, name: str) -> str:
        return clean_checkpoint_fqn(name.replace("_orig_mod.", ""))

    def collect_optim_param_roles(self) -> dict[str, str]:
        """Return AC-cleaned FQN -> optimizer role from module hooks and
        explicit embedding/lm_head slots (F5)."""
        owned = list(PrecisionPolicy.iter_owned_modules(self))
        fqns_by_param_id: dict[int, list[str]] = {}
        actual_fqns: set[str] = set()
        for path, module in owned:
            prefix = f"{path}." if path else ""
            for name, param in module.named_parameters(recurse=False):
                fqn = self._clean_param_name(f"{prefix}{name}")
                actual_fqns.add(fqn)
                aliases = fqns_by_param_id.setdefault(id(param), [])
                if fqn not in aliases:
                    aliases.append(fqn)

        roles: dict[str, str] = {}
        role_alias = {"matrix": "muon_matrix", "embed": "embedding"}
        for path, module in owned:
            prefix = f"{path}." if path else ""
            for rel_name in getattr(module, "non_matrix_param_names", ()):
                roles[self._clean_param_name(f"{prefix}{rel_name}")] = "adamw"
            for rel_name, role in dict(getattr(module, "optim_param_roles", {})).items():
                roles[self._clean_param_name(f"{prefix}{rel_name}")] = role_alias.get(str(role), str(role))

            excluded_fn = getattr(module, "get_muon_excluded_params", None)
            if callable(excluded_fn):
                for param in excluded_fn():
                    for fqn in fqns_by_param_id.get(id(param), ()):
                        roles[fqn] = "adamw"
            muon_fn = getattr(module, "get_muon_param_roles", None)
            if callable(muon_fn):
                for param_or_name, role in muon_fn().items():
                    mapped_role = role_alias.get(str(role), str(role))
                    if isinstance(param_or_name, str):
                        # 子模块声明相对自身前缀的字符串参数名时优先命中模块内 FQN，否则回退全局相对名
                        scoped = self._clean_param_name(f"{prefix}{param_or_name}")
                        fqn = scoped if scoped in actual_fqns else self._clean_param_name(param_or_name)
                        roles[fqn] = mapped_role
                    else:
                        for fqn in fqns_by_param_id.get(id(param_or_name), ()):
                            roles[fqn] = mapped_role

        # 显式 embed_tokens / lm_head 槽位角色优先级最高，覆盖上面的通用矩阵归类。
        for slot, role in (("embed_tokens", "embedding"), ("lm_head", "lm_head")):
            mod = getattr(self, slot, None)
            if isinstance(mod, nn.Module):
                for pname, _ in mod.named_parameters():
                    roles[self._clean_param_name(f"{slot}.{pname}")] = role
        return roles

    # --- 3 Declarative Subclass FSDP Hooks ---

    def before_fsdp_shard(self, fsdp_config: FSDPConfig) -> None:
        del fsdp_config

    def fsdp_ignored_params(self, module: nn.Module) -> set[nn.Parameter]:
        del module
        return set()

    def fsdp_block_groups(self, fsdp_config: FSDPConfig) -> Sequence[FSDPBlockGroup]:
        del fsdp_config
        return ()

    def _iter_direct_child_models(self) -> list[BaseModel[Any]]:
        """Return direct owned child ``BaseModel`` instances, stopping
        recursion at each ``BaseModel`` boundary."""
        found: list[BaseModel[Any]] = []
        seen: set[int] = set()

        def walk(module: nn.Module) -> None:
            for child in module.children():
                if isinstance(child, BaseModel):
                    if id(child) not in seen:
                        seen.add(id(child))
                        found.append(child)
                    continue
                walk(child)

        walk(self)
        return found

    def fully_shard(
        self,
        fsdp_config: FSDPConfig,
        *,
        materialize_device: torch.device | str | None = None,
    ) -> Self:
        self.fsdp_config = fsdp_config
        self._lock_activation_offload(fsdp_config)
        self.before_fsdp_shard(fsdp_config)

        topo = ParallelTopology.build(simple_1d=True)
        self._apply_topology(topo)

        # 仅遍历直接拥有的顶层子 BaseModel（遇 BaseModel 即止），由各自 fully_shard 自底向上递归，避免 3+ 层嵌套重复分片。
        for submodel in self._iter_direct_child_models():
            submodel.fully_shard(fsdp_config, materialize_device=materialize_device)

        shard_root = bool(getattr(self.config, "fully_shard", True))
        groups = tuple(self.fsdp_block_groups(fsdp_config))
        plan = FSDPShardPlan(
            fsdp_config=fsdp_config,
            topology=topo,
            precision=self.precision,
            block_groups=groups,
            ignored_params_fn=self.fsdp_ignored_params,
            activation_checkpoint_override=getattr(self.config, "activation_checkpoint_override", None),
            activation_checkpoint_policy_fn=getattr(self, "activation_checkpoint_policy_fn", None),
            shard_root=shard_root,
            root_reshard_after_forward=self.fsdp_root_reshard_after_forward,
            materialize_device=materialize_device if materialize_device is not None else self.device,
            should_materialize_meta=shard_root,
            on_rematerialized=self._notify_weights_rematerialized,
        )
        self._sharder.shard(self, plan)
        return self

    @torch.no_grad()
    def scale_and_reduce_grad(self) -> None:
        self._sharder.reduce_gradients(
            self,
            topology=self._topology,
            precision=self.precision,
            is_moe=False,
        )

    @torch.no_grad()
    def init_weights(self):
        from xtuner.v1.utils import default_init_weights

        initialized_params = default_init_weights(self)
        if missing := {self._clean_param_name(name) for name, _ in self.named_parameters()} - initialized_params:
            raise RuntimeError(f"{missing} is not initialized")
        self._notify_weights_rematerialized()

    def build_rotary_embedding(self, config: TransformerConfig) -> nn.Module:
        rope_cfg: RoPEConfig | None = config.rope_parameters_cfg
        if rope_cfg is None:
            legacy_scaling = config.rope_scaling_cfg
            to_rope_config = getattr(legacy_scaling, "to_rope_config", None)
            if legacy_scaling is not None and callable(to_rope_config):
                rope_cfg = cast(RoPEConfig, to_rope_config(rope_theta=config.rope_theta))
            else:
                theta = config.rope_theta if config.rope_theta is not None else 10000.0
                rope_cfg = DefaultRoPEConfig(rope_theta=theta)
        with torch.device("cpu"):
            return rope_cfg.build(config)

    def _has_meta_param(self, module: nn.Module, recurse: bool = False) -> bool:
        return any(t.is_meta for t in (*module.parameters(recurse=recurse), *module.buffers(recurse=False)))

    def _to_device_dtype(self, device: torch.device | str | None = None, dtype: torch.dtype | None = None, non_blocking: bool = False, skip_buffers_dtype: bool = False) -> Self:  # fmt: skip
        if device is None and dtype is None:
            return self
        if dtype is None:
            self.to(device=device, non_blocking=non_blocking)
            return self
        if not (dtype.is_floating_point or dtype.is_complex):
            raise TypeError(
                f"_to_device_dtype only accepts floating point or complex dtypes, but got desired dtype={dtype}"
            )

        for submodel in self.modules():
            if isinstance(submodel, BaseModel):
                submodel.sync_precision()

        buffer_ids = {
            id(buffer)
            for submodel in self.modules()
            if isinstance(submodel, BaseModel)
            for name, buffer in submodel.named_buffers()
            if submodel.precision.keeps_buffer(submodel._clean_param_name(name))
        }
        if skip_buffers_dtype:
            buffer_ids |= {
                id(buffer) for module in self.modules() for buffer in module._buffers.values() if buffer is not None
            }

        def _convert_tensor(tensor: torch.Tensor) -> torch.Tensor:
            try:
                if id(tensor) in buffer_ids:
                    return tensor if device is None else tensor.to(device=device, non_blocking=non_blocking)
                return tensor.to(
                    device=device,
                    dtype=dtype if tensor.is_floating_point() or tensor.is_complex() else None,
                    non_blocking=non_blocking,
                )
            except NotImplementedError as e:
                if str(e) == "Cannot copy out of meta tensor; no data!":
                    raise NotImplementedError(
                        f"{e} Please use torch.nn.Module.to_empty() instead of torch.nn.Module.to() "
                        f"when moving module from meta to a different device."
                    ) from None
                raise

        self._apply(_convert_tensor)
        return self

    def to_device(self, device: torch.device | str):
        if self.fsdp_config is not None and self.fsdp_config.cpu_offload:
            return
        self.to(device, non_blocking=True)
        DEVICE_MODULE.synchronize()

    def _mark_dynamic(self, seq_ctx: SequenceContext, dim: int = 0):
        if torch.compiler.is_compiling():
            return
        torch._dynamo.maybe_mark_dynamic(seq_ctx.cu_seq_lens_q, dim)
        torch._dynamo.maybe_mark_dynamic(seq_ctx.cu_seq_lens_k, dim)
        if seq_ctx.cu_seq_lens_q_cpu is not None and seq_ctx.cu_seq_lens_q_cpu is not seq_ctx.cu_seq_lens_q:
            torch._dynamo.maybe_mark_dynamic(seq_ctx.cu_seq_lens_q_cpu, dim)

    def build_loss_ctx_batch(
        self, data_batch: list[dict[str, Any]], sp_mesh: DeviceMesh | None = None
    ) -> list[dict[str, BaseLossContext]]:
        """Build and calibrate loss contexts for the entire batch."""
        cu_seq_lens_list = [data["seq_ctx"].cu_seq_lens_k for data in data_batch]
        res: list[dict[str, Any]] = [{} for _ in range(len(data_batch))]
        lm_loss_ctx_list = self._build_loss_ctx(self.config.lm_loss_cfg, data_batch, sp_mesh)
        if lm_loss_ctx_list is not None:
            loss_ctx_cls = lm_loss_ctx_list[0].__class__
            lm_loss_ctx_list = loss_ctx_cls.build_batches(
                lm_loss_ctx_list, cu_seq_lens_list=cu_seq_lens_list, sp_mesh=sp_mesh
            )
            if lm_loss_ctx_list is not None:
                for i, lm_loss_ctx in enumerate(lm_loss_ctx_list):
                    res[i]["lm"] = lm_loss_ctx
        return cast(list[dict[str, BaseLossContext]], res)

    @staticmethod
    def _build_loss_ctx(
        loss_ctx_cfg: BaseLossConfig | None,
        data_batch: list[dict[str, Any]],
        sp_mesh: DeviceMesh | None,
    ) -> list[BaseLossContext] | None:
        if loss_ctx_cfg is None:
            return None
        first_loss_ctx = loss_ctx_cfg.build(data=data_batch[0], sp_mesh=sp_mesh)
        if first_loss_ctx is None:
            return None
        return [first_loss_ctx] + [loss_ctx_cfg.build(data=data, sp_mesh=sp_mesh) for data in data_batch[1:]]  # type: ignore[misc]

    @staticmethod
    def _add_auxiliary_loss(
        loss_name: str,
        loss_cfg: Any,
        data_batch: list[dict[str, Any]],
        res: list[dict[str, Any]],
    ) -> None:
        if loss_cfg is None:
            return
        ctx_list = [loss_cfg.build() for _ in data_batch]
        ctx_list = ctx_list[0].__class__.build_batches(ctx_list)
        for i, ctx in enumerate(ctx_list):
            res[i][loss_name] = ctx

    def pre_micro_batch_forward(self, data_batches: Sequence[ModelItem]) -> DataBatchInfo:
        step_consumed_tokens = 0
        step_seqlen_tokens = 0
        step_consumed_img_tokens = 0
        efficient_forward_tokens = 0
        total_forward_tokens = 0
        img_efficient_forward_tokens = 0
        img_total_forward_tokens = 0

        seq_ctx: SequenceContext | None = None
        for data in data_batches:
            seq_ctx = data["seq_ctx"]
            cu_k = seq_ctx.cu_seq_lens_k
            cu_q_cpu = seq_ctx.cu_seq_lens_q_cpu
            if cu_q_cpu is not None and seq_ctx.cu_seq_lens_q is cu_k and cu_q_cpu.device.type == "cpu":
                offsets = cu_q_cpu.tolist()
            elif cu_k.device.type == "cpu":
                offsets = cu_k.tolist()
            else:
                offsets = cu_k.detach().cpu().tolist()

            if len(offsets) >= 2:
                doc_lens = [offsets[i + 1] - offsets[i] for i in range(len(offsets) - 1)]
                total_len = offsets[-1] - offsets[0]
                efficient_forward_tokens += sum(length * length for length in doc_lens)
                total_forward_tokens += total_len * total_len
            else:
                total_len = 0

            # 仅读 host 侧张量元数据形状与本 rank 尾部 padding，SP 与多 batch 下与 seq_ctx.mask 逐 bit 等价且零 GPU kernel
            shape: tuple[int, ...]
            if seq_ctx.input_ids is not None:
                shape = tuple(seq_ctx.input_ids.shape)
            elif seq_ctx.inputs_embeds is not None:
                shape = tuple(seq_ctx.inputs_embeds.shape[:-1])
            else:
                shape = (int(total_len),)
            local_numel = math.prod(shape)
            pad = int(seq_ctx.num_padding)
            if pad > 0 and shape:
                batch = math.prod(shape[:-1])
                local_consumed = local_numel - batch * min(pad, shape[-1])
            else:
                local_consumed = local_numel
            step_seqlen_tokens += local_numel
            step_consumed_tokens += local_consumed

            if seq_ctx.num_img_tokens is not None:
                total_num_img_tokens = 0
                for num_img_token in seq_ctx.num_img_tokens:
                    sample_img_tokens = sum(num_img_token)
                    step_consumed_img_tokens += sample_img_tokens
                    total_num_img_tokens += sample_img_tokens
                    img_efficient_forward_tokens += sum(t * t for t in num_img_token)
                img_total_forward_tokens += total_num_img_tokens * total_num_img_tokens

        efficient_attn_ratio = (
            float(efficient_forward_tokens) / float(total_forward_tokens) if total_forward_tokens > 0 else 0.0
        )
        img_efficient_attn_ratio = float(img_efficient_forward_tokens) / (float(img_total_forward_tokens) + 1e-8)
        consumed_img_f = float(step_consumed_img_tokens)
        if seq_ctx is not None and seq_ctx.sequence_parallel_mesh:
            consumed_img_f /= seq_ctx.sequence_parallel_mesh.size()
        return {
            "step_consumed_tokens": int(step_consumed_tokens),
            "step_seqlen_tokens": int(step_seqlen_tokens),
            "step_consumed_img_tokens": consumed_img_f,
            "efficient_attn_ratio": efficient_attn_ratio,
            "img_efficient_attn_ratio": img_efficient_attn_ratio,
        }

    def post_micro_batch_forward(self, batch_outputs: Sequence[ModelOutputs]) -> BatchForwardInfo:
        train_engine_extra_info = ModelForwardExtraLogInfo()
        acc_tensors: dict[str, torch.Tensor] = {}
        for output in batch_outputs:
            for name in type(output).model_fields:
                if "loss" not in name:
                    continue
                obj = getattr(output, name)
                if isinstance(obj, torch.Tensor):
                    scalar = obj.detach().float().reshape(())
                    reduced_name = f"reduced_{name}"
                    if reduced_name not in acc_tensors:
                        acc_tensors[reduced_name] = scalar
                    else:
                        prev = acc_tensors[reduced_name]
                        acc_tensors[reduced_name] = prev + (
                            scalar if scalar.device == prev.device else scalar.to(prev.device)
                        )
            if output.extra_info:
                train_engine_extra_info.append(output.extra_info)

        reduced_other_losses: dict[str, float] = {}
        if acc_tensors:
            # 跨 rank 确定性排序后单次堆叠 all_reduce，防止不同 rank 可选 loss 插入顺序不同导致错位归约
            names = sorted(acc_tensors.keys())
            if dist.is_initialized():
                reduce_device = torch.device("cpu") if dist.get_backend() == "gloo" else torch.device(DEVICE)
                stacked = torch.stack([acc_tensors[n].to(device=reduce_device) for n in names])
                dist.all_reduce(stacked, op=dist.ReduceOp.SUM)
                stacked.div_(dist.get_world_size())
            else:
                first_device = acc_tensors[names[0]].device
                stacked = torch.stack(
                    [
                        acc_tensors[n] if acc_tensors[n].device == first_device else acc_tensors[n].to(first_device)
                        for n in names
                    ]
                )
            vals = [float(v) for v in stacked.cpu().tolist()]
            reduced_other_losses = dict(zip(names, vals, strict=True))
            if "reduced_loss" in reduced_other_losses:
                reduced_other_losses["reduced_llm_loss"] = reduced_other_losses.pop("reduced_loss")
        return BatchForwardInfo(logs_info=reduced_other_losses, extra_info=train_engine_extra_info)

    def _disable_compile_cfg(self, obj: object) -> None:
        self._compiler.disable_compile_cfg(obj)

    def _maybe_enable_compile(self, compile_cfg: dict[str, TorchCompileOption]) -> None:
        self._compiler.apply(self, compile_cfg)

    @overload  # type: ignore
    def __call__(self, seq_ctx: SequenceContext, loss_ctx: dict[str, BaseLossContext] | None) -> ModelOutputs: ...

    @overload  # type: ignore
    def __call__(self, seq_ctx: list[SequenceContext], loss_ctx: list[dict[str, BaseLossContext]]) -> ModelOutputs: ...

    __call__ = nn.Module.__call__


class DecoderLayerDict(nn.ModuleDict):
    """Compact repr for homogeneous decoder stacks without mutating global
    ``nn.ModuleDict.__repr__``."""

    def __repr__(self) -> str:
        reprs = [repr(item) for item in self.values()]
        if not reprs:
            return f"{self._get_name()}()"
        groups: list[list[Any]] = [[0, 0, reprs[0]]]
        for i, r in enumerate(reprs[1:], 1):
            if r == groups[-1][2]:
                groups[-1][1] = i
            else:
                groups.append([i, i, r])
        lines = [
            (f"({s}): {b}" if s == e else f"({s}-{e}): {e - s + 1} x {b}").replace("\n", "\n  ") for s, e, b in groups
        ]
        return f"{self._get_name()}(\n  " + "\n  ".join(lines) + "\n)"


class DTensorEmbedding(nn.Embedding):
    """FSDP2/EP-safe Embedding unwrapping sharded weight DTensor without
    runtime MethodType patching."""

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        weight = self.weight.to_local() if isinstance(self.weight, DTensor) else self.weight
        return F.embedding(
            input, weight, self.padding_idx, self.max_norm, self.norm_type, self.scale_grad_by_freq, self.sparse
        )


def resolve_rotary_pos_emb(
    rotary_emb: nn.Module | nn.ModuleDict | None,
    layers_type: Sequence[str] | None,
    layer_idx: int,
    hidden_states: torch.Tensor,
    position_ids: torch.Tensor | None,
    cache: dict[str, PositionEmbeddings | None],
    layer: nn.Module | None = None,
) -> PositionEmbeddings | None:
    """Resolve and cache ``(cos, sin)`` for single RoPE, per-``layer_type``
    ``ModuleDict``, or ``None``/NoPE."""
    if rotary_emb is None:
        return None
    if not isinstance(rotary_emb, nn.ModuleDict):
        if "default" not in cache:
            cache["default"] = rotary_emb(hidden_states, position_ids)
        return cache["default"]
    ltype = getattr(unwrap_checkpoint(layer), "layer_type", None) if layer is not None else None
    cfg_ltype = layers_type[layer_idx] if layers_type is not None and layer_idx < len(layers_type) else None
    explicit = ltype if ltype not in (None, "", "default") else cfg_ltype
    if explicit not in (None, "", "default"):
        key = cast(str, explicit)
        # 显式层类型为 NoPE 或未知类型时不得回退 default RoPE
        if key.lower() in ("nope", "none") or key not in rotary_emb:
            return None
    elif "default" in rotary_emb:
        key = "default"
    else:
        return None
    if key not in cache:
        cache[key] = rotary_emb[key](hidden_states, position_ids)
    return cache[key]


# --- Pure Structural Checkpoint Service Contracts & Export Reports ---

HFConfigProtocol = Mapping[str, object]
ConfigQuantScope = Literal["root", "text_config", "vision_config", "audio_config"]


@dataclass(frozen=True)
class TowerExportReport:
    """Single-tower export provenance produced by the checkpoint service."""

    tower_name: str
    config_scope: ConfigQuantScope = "root"
    weight_map: dict[str, str] = field(default_factory=dict)
    quantized_keys: frozenset[str] = frozenset()
    paired_scale_keys: frozenset[str] = frozenset()
    dtypes: dict[str, str] = field(default_factory=dict)

    @property
    def has_quantized_weights(self) -> bool:
        return bool(self.quantized_keys or self.paired_scale_keys)


@dataclass(frozen=True)
class ExportedWeightReport:
    """Merged multi-tower export report and per-scope quantization
    provenance."""

    weight_map: dict[str, str] = field(default_factory=dict)
    quantized_keys_by_scope: dict[str, frozenset[str]] = field(default_factory=dict)
    paired_scale_keys_by_scope: dict[str, frozenset[str]] = field(default_factory=dict)
    dtypes: dict[str, str] = field(default_factory=dict)
    tower_reports: tuple[TowerExportReport, ...] = ()


class HeadLoadPlan(NamedTuple):
    allowed_missing: set[str]
    allowed_extra: set[str]


class CheckpointExtension(ABC):
    """Explicit additive hook contract for model-specific checkpoint extensions
    (e.g. external tables)."""

    def save_custom_param(
        self,
        param: torch.Tensor,
        spec: LoadSpec,
        *,
        hf_dir: Path,
        safetensors_prefix: str,
        save_dtype: torch.dtype,
    ) -> str | None:
        """Return relative safetensors filename if streamed directly, else
        ``None`` for default bucket save."""
        return None

    def extra_tolerated_keys(
        self,
        checkpoint_loader: HFCheckpointLoader,
        expected_keys: AbstractSet[str],
    ) -> AbstractSet[str]:
        """Return extra tolerated HF checkpoint keys unioned into
        ``HeadLoadPlan.allowed_extra``."""
        return frozenset()

    def load_custom_param(
        self,
        param: torch.Tensor,
        load_spec: LoadSpec,
        checkpoint_loader: HFCheckpointLoader,
    ) -> list[str] | None:
        """Return missing ``hf_key`` list (empty on success) if handled custom,
        else ``None`` for default load."""
        return None

    def decode_loaded_tensor(
        self,
        hf_key: str,
        tensor: torch.Tensor,
        checkpoint_loader: HFCheckpointLoader,
        *,
        rows: tuple[int, int] | None = None,
    ) -> torch.Tensor:
        """Post-process a loaded HF tensor (e.g. companion scale
        dequantization); defaults to identity."""
        return tensor

    def include_in_weight_sync(
        self,
        param: torch.Tensor,
        spec: LoadSpec,
        *,
        trainable_names: AbstractSet[str],
    ) -> bool:
        """Return whether ``spec`` should be streamed on online RL weight
        sync."""
        del param, spec, trainable_names
        return True

    def validate_layer_weight_sync(self) -> None:
        """Validate whether layer-wise online weight sync
        (``iter_layer_hf_batches``) is supported."""
        return None


class CheckpointService(ABC):
    """Checkpoint I/O service injected into ``BaseModel`` by the HF ACL
    layer."""

    load_spec_mapping: dict[str, LoadSpec]
    hf_weight_adapter: object | None
    raw_hf_config: dict[str, object] | None
    weight_dequantizer: WeightDequantizer

    @property
    def hf_path(self) -> Path | None: ...

    @property
    def head_policy(self) -> object: ...

    @head_policy.setter
    def head_policy(self, value: object) -> None: ...

    @abstractmethod
    def from_hf(
        self, hf_path: str | os.PathLike[str], strict: bool = True, *, load_device: torch.device | str | None = None
    ) -> tuple[set[str], set[str], set[str]]: ...

    @abstractmethod
    def save_hf(
        self,
        hf_dir: str | os.PathLike[str],
        save_dtype: torch.dtype = torch.bfloat16,
        safetensors_prefix: str = "model",
    ) -> TowerExportReport | ExportedWeightReport: ...

    @abstractmethod
    def set_hf(self, hf_path: str | os.PathLike[str]) -> None: ...

    @abstractmethod
    def prepare_hf(self, hf_path: str | os.PathLike[str], strict: bool = True) -> object: ...

    @abstractmethod
    def materialize_prepared_hf(
        self, prepared: object, *, device: torch.device | str | None = None
    ) -> tuple[set[str], set[str], set[str]] | None: ...

    @abstractmethod
    def async_save_hf(
        self,
        hf_dir: str | os.PathLike[str],
        save_dtype: torch.dtype = torch.bfloat16,
        safetensors_prefix: str = "model",
    ) -> Future[Path]: ...

    @abstractmethod
    def destroy_async_hf_resources(self) -> None: ...

    @abstractmethod
    def init_load_spec(self) -> None: ...

    def on_weights_rematerialized(self) -> None:
        """Refresh checkpoint metadata after weights are rematerialized or
        resharded."""
        self.init_load_spec()

    @abstractmethod
    def ensure_load_spec_initialized(self) -> None: ...

    @abstractmethod
    def assert_load_spec_initialized(self) -> None: ...

    @abstractmethod
    def to_hf_key_list(self, runtime_name: str) -> list[str]: ...

    @abstractmethod
    def hf_tensor_to_canonical(self, name: str, loaded_tensor: torch.Tensor) -> torch.Tensor: ...

    @abstractmethod
    def param_to_safetensor(self, safetensor: torch.Tensor, hf_param_name: str) -> torch.Tensor: ...

    @abstractmethod
    def get_hf_param(
        self,
        params: list[tuple[torch.Tensor, LoadSpec]],
        dtype: torch.dtype,
        device: torch.device | str = "cpu",
        bucket_size: int | None = None,
        distributed_save: bool = False,
        preserved_fused_shard_group: dist.ProcessGroup | None = None,
        target_fused_key_partition: tuple[int, int] | None = None,
    ) -> Iterator[tuple[list[str], list[torch.Tensor]]]: ...

    @abstractmethod
    def read_hf_tensor(self, hf_key: str, checkpoint_loader: HFCheckpointLoader) -> torch.Tensor | None: ...

    @abstractmethod
    def read_hf_tensors(
        self, hf_keys: list[str], checkpoint_loader: HFCheckpointLoader, *, device: torch.device
    ) -> tuple[list[torch.Tensor], list[str]]: ...

    @abstractmethod
    def collect_full_state_dict(self, module: nn.Module) -> dict[str, torch.Tensor]: ...

    @abstractmethod
    def iter_hf_buckets(
        self,
        *,
        dtype: torch.dtype | None = None,
        device: torch.device | str = "cuda",
        bucket_size: int | None = None,
        preserved_fused_shard_group: dist.ProcessGroup | None = None,
        target_fused_key_partition: tuple[int, int] | None = None,
        language_only: bool = False,
    ) -> Iterator[tuple[dict[str, torch.Tensor], bool]]:
        """Yield ``(same_dtype_hf_state_dict, is_last_tower)`` buckets without
        exposing LoadSpec internals."""

    @abstractmethod
    def iter_layer_hf_batches(self, *, save_dtype: torch.dtype) -> Iterator[dict[str, torch.Tensor]]:
        """Yield per-layer then non-layer unsharded HF state_dicts using
        ``LoadSpec.global_hf_keys``."""


class ComposeCheckpointService(CheckpointService):
    """Multi-tower checkpoint service handling tower fan-out and merged index
    writes."""
