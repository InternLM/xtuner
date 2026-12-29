from __future__ import annotations

import math
import os
from collections.abc import Iterator, Sequence
from concurrent.futures import Future
from pathlib import Path
from typing import TYPE_CHECKING, Any, Generic, cast, overload

import torch
import torch.distributed as dist
import torch.nn as nn
from pydantic import ConfigDict
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.tensor import DTensor
from typing_extensions import Self, TypeVar

from xtuner.v1.config import FSDPConfig
from xtuner.v1.data_proto import SequenceContext
from xtuner.v1.float8.float8_handler import Float8Handler
from xtuner.v1.loss import BaseLossConfig, BaseLossContext
from xtuner.v1.model_core.checkpointing import clean_checkpoint_fqn
from xtuner.v1.model_core.compile_resolver import CompileResolver
from xtuner.v1.model_core.fsdp_topology import FSDPTopology, reduce_replicated_grads
from xtuner.v1.model_core.ports import CheckpointService, ExportedWeightReport, TowerExportReport
from xtuner.v1.model_core.precision import PrecisionPolicy
from xtuner.v1.model_core.types import (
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
from xtuner.v1.module_core.decoder_layer.contract import DecoderLayerContract, PositionEmbeddings
from xtuner.v1.module_core.rope import DefaultRoPEConfig, RoPEConfig
from xtuner.v1.ops_core.quant import WeightDequantizer
from xtuner.v1.utils import profile_time_and_memory as profile_time_and_memory
from xtuner.v1.utils.load_spec import LoadSpec
from xtuner.v1.utils.log_info import ModelForwardExtraLogInfo


if TYPE_CHECKING:
    from xtuner.v1.utils.loader import HFCheckpointLoader


__all__ = [
    "BaseModel", "BatchForwardInfo", "CheckpointService", "CompileResolver", "ConfigDict",
    "DEFAULT_FLOAT8_CFG", "DEVICE", "DEVICE_MODULE", "DataBatchInfo", "DecoderLayerContract",
    "FSDPTopology", "HFSaveCfg", "HeadConfig", "ModelItem", "ModelOutputs", "PositionEmbeddings",
    "PrecisionPolicy", "TorchCompileOption", "TransformerConfig", "XTunerBaseModelConfig",
    "is_float8_weight", "reduce_replicated_grads",
]  # fmt: skip

ConfigT = TypeVar("ConfigT", bound=XTunerBaseModelConfig, default=XTunerBaseModelConfig)


class BaseModel(nn.Module, Generic[ConfigT]):
    """Pure execution-domain model facade over precision, FSDP and compile services.

    HF checkpoint mapping and persistence state live exclusively in an injected
    ``CheckpointService`` (bound via ``Config.build`` or ``bind_checkpoint_io``).
    """

    fsdp_mesh: DeviceMesh | None = None
    hsdp_mesh: DeviceMesh | None = None
    fsdp_config: FSDPConfig | None = None
    config: ConfigT

    FSDP_SHARD_DIM = 0

    def __init__(
        self,
        config: ConfigT,
        *,
        checkpoint_io: CheckpointService | None = None,
    ) -> None:
        super().__init__()
        self.config = config
        self.precision = PrecisionPolicy(self)
        self._checkpoint_io: CheckpointService | None = checkpoint_io
        self._fsdp = FSDPTopology(self)
        self._compiler = CompileResolver(self)
        self._compile_cfg = self._compiler.resolve_compile_cfg(self.config)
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

    def bind_checkpoint_io(self, io: CheckpointService) -> None:
        self._checkpoint_io = io

    def _require_checkpoint_io(self) -> CheckpointService:
        if self._checkpoint_io is None:
            raise RuntimeError(
                f"{type(self).__name__} has no bound CheckpointService; "
                "call bind_checkpoint_io() or build the model from an HF-aware Config before HF I/O."
            )
        return self._checkpoint_io

    @property
    def load_spec_mapping(self) -> dict[str, LoadSpec]:
        return self._require_checkpoint_io().load_spec_mapping

    @property
    def hf_weight_adapter(self) -> object | None:
        return self._require_checkpoint_io().hf_weight_adapter

    @property
    def _hf_path(self) -> Path | None:
        return self._require_checkpoint_io().hf_path

    @property
    def weight_dequantizer(self) -> WeightDequantizer | None:
        if self._checkpoint_io is not None:
            return self._checkpoint_io.weight_dequantizer
        return None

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
        return self._require_checkpoint_io().async_save_hf(hf_dir, save_dtype, safetensors_prefix)

    def destroy_async_hf_resources(self) -> None:
        self._require_checkpoint_io().destroy_async_hf_resources()

    def destroy_runtime_resources(self) -> None:
        """Release model-owned runtime resources (e.g. EP buffers); never destroys cached DeviceMeshes."""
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
        return self._fsdp.world_mesh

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

    def to_hf_key_list(self, key: str) -> list[str]:
        if self._checkpoint_io is not None:
            return self._checkpoint_io.to_hf_key_list(key)
        return self._model_hf_keys(self._clean_param_name(key))

    def _model_hf_keys(self, key: str) -> list[str]:
        return [key]

    def hf_tensor_to_canonical(self, name: str, loaded_tensor: torch.Tensor) -> torch.Tensor:
        return self._require_checkpoint_io().hf_tensor_to_canonical(name, loaded_tensor)

    def param_to_safetensor(self, safetensor: torch.Tensor, hf_param_name: str) -> torch.Tensor:
        return self._require_checkpoint_io().param_to_safetensor(safetensor, hf_param_name)

    def _clean_param_name(self, name: str) -> str:
        return clean_checkpoint_fqn(name.replace("_orig_mod.", ""))

    def _init_load_spec(self) -> None:
        # 纯执行模型未绑定 CheckpointService 时无需构建 HF 权重映射，保证 checkpoint_io=None 可直接前反向与分片。
        if self._checkpoint_io is not None:
            self._checkpoint_io.init_load_spec()

    def collect_optim_param_roles(self) -> dict[str, str]:
        """Return AC-cleaned FQN -> optimizer role from module hooks and explicit embedding/lm_head slots (F5)."""
        owned = list(self.precision._iter_owned_modules())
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

    def fully_shard(self, fsdp_config: FSDPConfig, *, materialize_device: torch.device | str | None = None) -> Self:
        return self._fsdp.fully_shard_base(fsdp_config, materialize_device=materialize_device)

    def _before_fsdp_shard(self, fsdp_config: FSDPConfig) -> None:
        return None

    def iter_fsdp_blocks(self) -> Sequence[nn.Module]:
        return ()

    def _fsdp_ignored_params(self, module: nn.Module) -> set[nn.Parameter]:
        return set()

    @torch.no_grad()
    def scale_and_reduce_grad(self):
        self._fsdp.scale_and_reduce_grad()

    @torch.no_grad()
    def init_weights(self):
        from xtuner.v1.utils import default_init_weights

        initialized_params = default_init_weights(self)
        if missing := {self._clean_param_name(name) for name, _ in self.named_parameters()} - initialized_params:
            raise RuntimeError(f"{missing} is not initialized")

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

    def _collect_full_state_dict(self, module: nn.Module) -> dict[str, torch.Tensor]:
        return self._require_checkpoint_io().collect_full_state_dict(module)

    def _read_hf_tensor(self, hf_key: str, checkpoint_loader: HFCheckpointLoader) -> torch.Tensor | None:
        return self._require_checkpoint_io().read_hf_tensor(hf_key, checkpoint_loader)

    def _read_hf_tensors(
        self, hf_keys: list[str], checkpoint_loader: HFCheckpointLoader, *, device: torch.device
    ) -> tuple[list[torch.Tensor], list[str]]:
        return self._require_checkpoint_io().read_hf_tensors(hf_keys, checkpoint_loader, device=device)

    def _get_hf_param(
        self,
        params: list[tuple[torch.Tensor, LoadSpec]],
        dtype: torch.dtype,
        device: torch.device | str = "cpu",
        bucket_size: int | None = None,
        distributed_save: bool = False,
        preserved_fused_shard_group: dist.ProcessGroup | None = None,
        target_fused_key_partition: tuple[int, int] | None = None,
    ) -> Iterator[tuple[list[str], list[torch.Tensor]]]:
        return self._require_checkpoint_io().get_hf_param(
            params,
            dtype,
            device=device,
            bucket_size=bucket_size,
            distributed_save=distributed_save,
            preserved_fused_shard_group=preserved_fused_shard_group,
            target_fused_key_partition=target_fused_key_partition,
        )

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
        self._compiler.maybe_enable_compile(compile_cfg)

    @overload  # type: ignore
    def __call__(self, seq_ctx: SequenceContext, loss_ctx: dict[str, BaseLossContext] | None) -> ModelOutputs: ...

    @overload  # type: ignore
    def __call__(self, seq_ctx: list[SequenceContext], loss_ctx: list[dict[str, BaseLossContext]]) -> ModelOutputs: ...

    __call__ = nn.Module.__call__
