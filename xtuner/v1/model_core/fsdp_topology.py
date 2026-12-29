"""FSDP2 sharding, activation checkpointing, prefetch, and gradient reduction service."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from typing import TYPE_CHECKING, Any, cast

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import CheckpointWrapper
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.fsdp import CPUOffloadPolicy, FSDPModule, MixedPrecisionPolicy, fully_shard
from torch.distributed.tensor import DTensor, Replicate, distribute_tensor
from tqdm import tqdm

from xtuner.v1.config import FSDPConfig
from xtuner.v1.float8.float8_handler import Float8Handler
from xtuner.v1.model_core import checkpointing as ckpt_utils
from xtuner.v1.model_core.checkpointing import clean_checkpoint_fqn, unwrap_checkpoint
from xtuner.v1.model_core.types import DEVICE_MODULE, MoEConfig
from xtuner.v1.module_core.grouped_linear import MoEBlock
from xtuner.v1.utils import get_device, get_logger, is_sharded_placement, log_rank0
from xtuner.v1.utils.dist_utils import get_device_mesh
from xtuner.v1.utils.dtensor import chunked_l2_norm


if TYPE_CHECKING:
    from xtuner.v1.model_core.base import BaseModel


logger = get_logger()
DEVICE = get_device()


def _is_moe_model(model: Any) -> bool:
    """Resolve whether ``model`` uses MoE FSDP topology from ``model.is_moe`` (fallback: ``MoEConfig``)."""
    return bool(getattr(model, "is_moe", isinstance(getattr(model, "config", None), MoEConfig)))


def reduce_replicated_grads(
    params: Iterable[tuple[str, torch.Tensor]], *, accumulation_dtype: torch.dtype | None = None
) -> None:
    """Mean-reduce the gradients that FSDP leaves unreduced.

    Parameters kept outside FSDP's param groups exist as one full copy per rank, so PyTorch never
    all-reduces their gradients. Replicas are grouped by their target process group and reduced with
    one coalesced collective per group. Plain FSDP shards have no Replicate dimension and are skipped.

    Args:
        params (Iterable[tuple[str, torch.Tensor]]): Runtime names and the parameters to reduce; entries
            whose ``grad`` is ``None`` are ignored.
        accumulation_dtype: Optional higher precision for the collective. The result
            is stored in the original gradient dtype.
    """
    restore: list[tuple[torch.Tensor, torch.Tensor]] = []
    grads_by_group: dict[dist.ProcessGroup, list[torch.Tensor]] = {}
    for _, param in params:
        if param.grad is None or not isinstance(param, DTensor):
            continue
        replicate_dims = [i for i, placement in enumerate(param.placements) if isinstance(placement, Replicate)]
        if not replicate_dims:
            continue

        mesh = param.device_mesh
        if mesh.ndim == 1:
            # The single dimension is the replica dimension: a world mesh (Dense) or an EP sub-mesh.
            group, replica_size = mesh.get_group(), mesh.size()
        else:
            assert mesh.mesh_dim_names is not None
            dim_names = tuple(mesh.mesh_dim_names[i] for i in replicate_dims)
            # `DeviceMesh.get_group()` only supports a single mesh dimension, so calling it directly on
            # a multi-dim sub-mesh raises. `_flatten()` collapses all Replicate dims into a 1D mesh
            # whose process group covers every rank across those dimensions, allowing a single
            # all_reduce regardless of how many Replicate dims exist.
            flat_mesh = mesh[dim_names]._flatten() if len(dim_names) > 1 else mesh[dim_names[0]]
            group, replica_size = flat_mesh.get_group(), flat_mesh.size()

        grad = param.grad.to_local() if isinstance(param.grad, DTensor) else param.grad
        if accumulation_dtype is not None and grad.dtype != accumulation_dtype:
            work = grad.to(accumulation_dtype)
            restore.append((grad, work))
            grad = work
        # Pre-scale locally so the SUM all_reduce below yields the mean across replicas.
        grad.div_(replica_size)
        grads_by_group.setdefault(group, []).append(grad)

    for group, grads in grads_by_group.items():
        with dist._coalescing_manager(group=group):
            for grad in grads:
                dist.all_reduce(grad, dist.ReduceOp.SUM, group=group)
    for original, work in restore:
        original.copy_(work)


def _cast_trainable_params_to_fp32_preserving_ties(root: nn.Module) -> None:
    """Cast trainable parameters to FP32 while keeping tied ``nn.Parameter`` objects identical."""
    memo: dict[int, nn.Parameter] = {}
    for module in root.modules():
        for p_name, param in list(module.named_parameters(recurse=False)):
            if param.requires_grad and param.dtype != torch.float32:
                if id(param) not in memo:
                    memo[id(param)] = nn.Parameter(param.to(dtype=torch.float32), requires_grad=True)
                setattr(module, p_name, memo[id(param)])


class FSDPTopology:
    """Service owning FSDP2 sharding, AC wrapping, prefetch wiring, and grad reduction."""

    _cast_trainable_params_to_fp32_preserving_ties = staticmethod(_cast_trainable_params_to_fp32_preserving_ties)

    def __init__(self, model: BaseModel[Any]) -> None:
        self._model: Any = model
        self._world_mesh: DeviceMesh | None = None

    @property
    def world_mesh(self) -> DeviceMesh | None:
        if self._world_mesh is None:
            self._world_mesh = self._init_world_mesh()
        return self._world_mesh

    @world_mesh.setter
    def world_mesh(self, mesh: DeviceMesh | None) -> None:
        self._world_mesh = mesh

    def _init_world_mesh(self) -> DeviceMesh:
        return get_device_mesh(DEVICE, (dist.get_world_size(),))

    def cast_trainable_params_to_fp32(self, root: nn.Module | None = None) -> None:
        """Cast trainable parameters to FP32 in place, preserving tied parameter identity."""
        _cast_trainable_params_to_fp32_preserving_ties(self._model if root is None else root)

    def materialize_meta(self, device: torch.device | str | None = None) -> None:
        """Materialize remaining meta tensors on ``device`` after sharding."""
        model = self._model
        materialize_device = (
            torch.device(device) if device is not None else torch.device(getattr(model, "device", DEVICE))
        )
        if materialize_device.type == "meta":
            return
        materialize_meta_preserving_ties(model, materialize_device)
        if materialize_device.type != "cpu" and hasattr(DEVICE_MODULE, "synchronize"):
            DEVICE_MODULE.synchronize()

    def fully_shard_base(
        self, fsdp_config: FSDPConfig, *, materialize_device: torch.device | str | None = None
    ) -> Any:
        model = self._model
        model.fsdp_config = fsdp_config
        model._lock_activation_offload(fsdp_config)
        model._before_fsdp_shard(fsdp_config)
        self._world_mesh = self._init_world_mesh()
        model.fsdp_mesh = self._world_mesh

        if fsdp_config.requires_grad:
            self.cast_trainable_params_to_fp32(model)
        else:
            for param in model.parameters():
                param.requires_grad = False

        mp_policy = MixedPrecisionPolicy(param_dtype=fsdp_config.param_dtype, reduce_dtype=fsdp_config.reduce_dtype)
        model.precision.set_default_mp_policy(mp_policy)

        from xtuner.v1.model_core.base import BaseModel as CoreBaseModel

        for module in model.modules():
            if module is not model and isinstance(module, CoreBaseModel):
                module.fully_shard(fsdp_config, materialize_device=materialize_device)

        self.shard_module(
            mesh=model.fsdp_mesh,
            reshard_after_forward=fsdp_config.reshard_after_forward,
            offload_policy=CPUOffloadPolicy() if fsdp_config.cpu_offload else None,
        )
        model._init_load_spec()
        return model

    def shard_module(
        self,
        mesh: DeviceMesh | None = None,
        reshard_after_forward: bool = True,
        offload_policy: CPUOffloadPolicy | None = None,
        module: nn.Module | None = None,
    ) -> None:
        """Shard one FSDP unit (exact legacy ``BaseModel._fully_shard`` signature)."""
        model = self._model
        target = module or model
        resolved_mesh = mesh if mesh is not None else model.fsdp_mesh
        ignored_params: set[nn.Parameter] = set()
        pinned = model.precision.param_names
        world_mesh = self.world_mesh
        if pinned and world_mesh is not None:
            names_by_id: dict[int, list[str]] = {}
            for name, param in model.named_parameters(remove_duplicate=False):
                cleaned = clean_checkpoint_fqn(name.replace("_orig_mod.", ""))
                names_by_id.setdefault(id(param), []).append(cleaned)

            def traverse(mod: nn.Module) -> None:
                for local_name, param in mod.named_parameters(recurse=False):
                    names = names_by_id[id(param)]
                    if not any(name in pinned for name in names):
                        continue
                    dist_param = model.precision.to_world_replicate(names[0], param, world_mesh)
                    if dist_param is not param:
                        mod.register_parameter(local_name, dist_param)
                    ignored_params.add(dist_param)
                for child in mod.children():
                    traverse(child)

            traverse(target)

        ignored_params |= model._fsdp_ignored_params(target)
        fully_shard(
            target,
            mesh=resolved_mesh,
            mp_policy=model.precision.mp_policy(target),
            reshard_after_forward=reshard_after_forward,
            offload_policy=cast(Any, offload_policy),
            ignored_params=ignored_params if ignored_params else None,
        )

    def apply_activation_checkpointing(
        self,
        layer: nn.Module,
        *,
        layer_idx: int | None = None,
        should_recompute: bool = False,
        preserve_rng_state: bool = True,
        policy_fn: Callable[..., Any] | None = None,
    ) -> nn.Module:
        """Apply AC honoring ``layer.activation_checkpoint_override`` and ``policy_fn``."""
        # 预留接缝：Selective AC / 自定义重计算扩展点（当前仅整层 checkpoint；支持按层传入 policy_fn 或通过 activation_checkpoint_override 覆写为 SAC，切勿绕过此入口直接包 checkpoint_wrapper）
        should_ac = should_recompute
        cfg_override = getattr(self._model.config, "activation_checkpoint_override", None)
        if callable(cfg_override) and layer_idx is not None:
            custom = cfg_override(layer_idx, layer)
            if isinstance(custom, nn.Module):
                return custom
            if isinstance(custom, bool):
                should_ac = custom

        raw_layer = unwrap_checkpoint(layer)
        layer_override = getattr(layer, "activation_checkpoint_override", None)
        if layer_override is None:
            layer_override = getattr(raw_layer, "activation_checkpoint_override", None)
        if layer_override is not None:
            should_ac = bool(layer_override)

        if not should_ac or isinstance(layer, CheckpointWrapper):
            return layer

        wrapped = ckpt_utils.apply_activation_checkpointing(
            layer,
            preserve_rng_state=preserve_rng_state,
            policy_fn=policy_fn,
        )
        from xtuner.v1.model_core.compile_resolver import CompileResolver

        CompileResolver.wrap_checkpoint_wrapper_for_compile(wrapped, self._model.compile_cfg)
        return wrapped

    def iter_draft_stages(self, model: Any = None) -> list[nn.Module]:
        # 预留接缝：草稿/MTP 阶段统一 FSDP 分片、重计算、layers[-1] reshard_after_forward=True 保护、layers[-1]->stage[0]->... prefetch 与 MoERuntime 顺序注册入口
        model = model if model is not None else self._model
        mtp_block = getattr(model, "mtp_block", None)
        mtp_cfg = getattr(model.config, "mtp_config", None)
        # Dense 冻结推理用 mtp_block 不参与前向：不作为活跃草稿阶段占用 AC 预算或强制 layers[-1] reshard
        if (
            mtp_block is not None
            and not _is_moe_model(model)
            and mtp_cfg is not None
            and bool(getattr(mtp_cfg, "frozen", False))
        ):
            return []
        get_draft_head = getattr(model, "get_draft_head", None)
        draft_head = get_draft_head() if callable(get_draft_head) else None
        if draft_head is not None and callable(getattr(draft_head, "iter_stages", None)):
            stages = list(draft_head.iter_stages())
            if stages:
                return stages
        if mtp_block is not None:
            return list(mtp_block.layers) if hasattr(mtp_block, "layers") else [mtp_block]
        mtp = getattr(model, "mtp", None)
        if mtp is not None:
            return list(mtp)
        return []

    def setup_device_mesh(self, fsdp_config: FSDPConfig) -> None:
        model = self._model
        model.fsdp_config = fsdp_config
        device = DEVICE
        world_size = dist.get_world_size()
        config = model.config
        expert_tp_size = getattr(config, "expert_tp_size", 1)
        expert_tp_size = expert_tp_size if expert_tp_size > 1 else 1
        mesh_prefix = getattr(config, "mesh_prefix", "default")

        if not _is_moe_model(model):
            if fsdp_config.hsdp_sharding_size is None:
                model_mesh = get_device_mesh(
                    device,
                    (world_size, 1),
                    mesh_dim_names=(f"{mesh_prefix}.fsdp", f"{mesh_prefix}.others"),
                )
                model.fsdp_mesh = model_mesh[f"{mesh_prefix}.fsdp"]
            else:
                model.hsdp_mesh = get_device_mesh(
                    device,
                    (world_size // fsdp_config.hsdp_sharding_size, fsdp_config.hsdp_sharding_size),
                    mesh_dim_names=(f"{mesh_prefix}.hsdp_replicate", f"{mesh_prefix}.hsdp_shard"),
                )
                model.fsdp_mesh = model.hsdp_mesh[f"{mesh_prefix}.hsdp_shard"]
            return

        experts_fsdp_size = world_size // (fsdp_config.ep_size * expert_tp_size)
        if fsdp_config.hsdp_sharding_size is None:
            dim_names = (
                (f"{mesh_prefix}.fsdp", f"{mesh_prefix}.ep", f"{mesh_prefix}.etp")
                if expert_tp_size > 1
                else (f"{mesh_prefix}.fsdp", f"{mesh_prefix}.ep")
            )
            shape = (
                (experts_fsdp_size, fsdp_config.ep_size, expert_tp_size)
                if expert_tp_size > 1
                else (
                    experts_fsdp_size,
                    fsdp_config.ep_size,
                )
            )
            model_mesh = get_device_mesh(device, shape, mesh_dim_names=dim_names)
            self._world_mesh = model_mesh
            if getattr(model, "ep_mesh", None) is not None:
                new_ep = model_mesh[f"{mesh_prefix}.ep"]
                assert new_ep.mesh_dim_names == model.ep_mesh.mesh_dim_names
                assert torch.equal(model.ep_mesh.mesh, new_ep.mesh)
            else:
                model.ep_mesh = model_mesh[f"{mesh_prefix}.ep"]
            if expert_tp_size > 1:
                new_etp = model_mesh[f"{mesh_prefix}.etp"]
                if getattr(model, "expert_tp_mesh", None) is not None:
                    assert new_etp.mesh_dim_names == model.expert_tp_mesh.mesh_dim_names
                    assert torch.equal(model.expert_tp_mesh.mesh, new_etp.mesh)
                else:
                    model.expert_tp_mesh = new_etp
            model.fsdp_mesh = model_mesh[f"{mesh_prefix}.fsdp"]
        else:
            assert fsdp_config.ep_size == 1, "Currently, HSDP requires expert parallel size to be 1"
            ep_mesh = get_device_mesh(device, (world_size, 1), mesh_dim_names=("_", f"{mesh_prefix}.ep"))[
                f"{mesh_prefix}.ep"
            ]
            if getattr(model, "ep_mesh", None) is not None:
                assert model.ep_mesh == ep_mesh
            model.ep_mesh = ep_mesh
            model.hsdp_mesh = get_device_mesh(
                device,
                (experts_fsdp_size // fsdp_config.hsdp_sharding_size, fsdp_config.hsdp_sharding_size),
                mesh_dim_names=(f"{mesh_prefix}.hsdp_replicate", f"{mesh_prefix}.hsdp_shard"),
            )
            model.fsdp_mesh = model.hsdp_mesh[f"{mesh_prefix}.hsdp_shard"]

    def shard_backbone(
        self,
        fsdp_config: FSDPConfig,
        *,
        materialize_device: torch.device | str | None = None,
    ) -> Any:
        """Unified ``fully_shard`` for ``TransformerBackbone`` (Dense, MoE, custom stacks)."""
        model = self._model
        config = model.config
        is_moe = _is_moe_model(model)
        expert_tp_size = getattr(config, "expert_tp_size", 1)
        if is_moe and fsdp_config.hsdp_sharding_size is not None and expert_tp_size > 1:
            raise NotImplementedError("HSDP with ExpertTP is not supported")

        model.fsdp_config = fsdp_config
        model._lock_activation_offload(fsdp_config)
        model._before_fsdp_shard(fsdp_config)
        if isinstance(config, MoEConfig):
            assert fsdp_config.ep_size == config.ep_size
        if config.head_fp32(fsdp_config):
            model.precision.pin_unit(model.lm_head)
            if config.tie_head:
                model.precision.pin_unit(model.embed_tokens)

        self.setup_device_mesh(fsdp_config)

        if config.float8_cfg is not None:
            Float8Handler.pad_for_fsdp(
                model, cast(DeviceMesh, model.fsdp_mesh), callback_after_pad=model._init_load_spec
            )

        assert model.fsdp_mesh is not None

        if fsdp_config.requires_grad:
            self.cast_trainable_params_to_fp32(model)
        else:
            for param in model.parameters():
                param.requires_grad = False

        mp_policy = MixedPrecisionPolicy(param_dtype=fsdp_config.param_dtype, reduce_dtype=fsdp_config.reduce_dtype)
        model.precision.set_default_mp_policy(mp_policy)
        checkpoint_preserve_rng_state = fsdp_config.checkpoint_preserve_rng_state
        dropout = getattr(getattr(config, "attention", None), "dropout", 0.0)
        if not checkpoint_preserve_rng_state and dropout > 0.0:
            checkpoint_preserve_rng_state = True
            log_rank0.warning("When using dropout, checkpoint_preserve_rng_state is set to True to avoid issues.")

        moe_runtime = getattr(model, "moe_runtime", None)
        if moe_runtime is not None:
            moe_blocks = self._ordered_moe_blocks(self.iter_draft_stages())
            moe_runtime.ep_runtime.register_moe_blocks(moe_blocks)
            moe_runtime.ep_runtime.shard_and_attach(model, fsdp_config, moe_blocks=moe_blocks)
        if is_moe and (
            (model.ep_mesh is not None and model.ep_mesh.size() > 1)
            or (getattr(model, "expert_tp_mesh", None) is not None and model.expert_tp_mesh.size() > 1)
        ):
            self._replicate_other_params(model)

        mesh = model.fsdp_mesh if model.hsdp_mesh is None else model.hsdp_mesh
        offload_policy = CPUOffloadPolicy() if fsdp_config.cpu_offload else None
        stages = self.iter_draft_stages()
        num_layers = len(model.layers)

        layer_items = list(model.layers.items())
        if not is_moe:
            generator = torch.Generator()
            generator.manual_seed(dist.get_rank() if dist.is_initialized() else 0)
            perm = torch.randperm(len(layer_items), generator=generator).tolist()
            layer_items = [layer_items[i] for i in perm]

        for key, layer in tqdm(layer_items, desc="[FSDP Sharding]"):
            layer_idx = int(key)
            should_ac = self._should_recompute(layer_idx=layer_idx, mtp_idx=None, stages=stages, is_moe=is_moe)
            layer = self.apply_activation_checkpointing(
                layer,
                layer_idx=layer_idx,
                should_recompute=should_ac,
                preserve_rng_state=checkpoint_preserve_rng_state,
                policy_fn=getattr(model, "activation_checkpoint_policy_fn", None),
            )
            model.layers[key] = layer
            if layer_idx >= num_layers - 1:
                reshard = True if stages else (False if is_moe else fsdp_config.reshard_after_forward)
            else:
                reshard = fsdp_config.reshard_after_forward
            self.shard_module(
                mesh=mesh,
                reshard_after_forward=reshard,
                offload_policy=offload_policy,
                module=layer,
            )

        self._shard_submodules(fsdp_config, fsdp_config.reshard_after_forward, is_moe)
        self._shard_draft_stages(fsdp_config, stages, checkpoint_preserve_rng_state, is_moe)

        self.shard_module(
            mesh=mesh,
            reshard_after_forward=fsdp_config.reshard_after_forward,
            offload_policy=offload_policy,
        )

        self._wire_prefetch(stages, is_moe)
        # 先物化残留 meta 参数并恢复 tie，再建 load_spec：F1 双射校验要求 tie_head 共享同一 Parameter
        self.materialize_meta(materialize_device)
        if config.tie_head:
            model.lm_head.weight = model.embed_tokens.weight
        model._init_load_spec()
        return model

    def _shard_submodules(self, fsdp_config: FSDPConfig, default_reshard: bool, is_moe: bool) -> None:
        model = self._model
        mesh = model.fsdp_mesh if model.hsdp_mesh is None else model.hsdp_mesh
        offload_policy = CPUOffloadPolicy() if fsdp_config.cpu_offload else None
        embed_reshard = (
            getattr(model.config, "embed_reshard_after_forward", default_reshard) if is_moe else default_reshard
        )
        self.shard_module(
            mesh=mesh, reshard_after_forward=embed_reshard, offload_policy=offload_policy, module=model.embed_tokens
        )
        self.shard_module(
            mesh=mesh, reshard_after_forward=default_reshard, offload_policy=offload_policy, module=model.norm
        )
        self.shard_module(
            mesh=mesh,
            reshard_after_forward=False if is_moe else default_reshard,
            offload_policy=offload_policy,
            module=model.lm_head,
        )

    def _ordered_moe_blocks(self, stages: list[nn.Module]) -> list[tuple[str, MoEBlock]]:
        """Return non-deduplicated MoEBlocks ordered by ``layer_schedule()`` then draft stages."""
        model = self._model
        hooks = getattr(model, "stack_hooks", None)
        layer_keys = list(model.layers.keys())
        scheduled = list(hooks.layer_schedule(layer_keys)) if hooks is not None else layer_keys
        fqn_by_id = {id(m): clean_checkpoint_fqn(fqn) for fqn, m in model.named_modules() if isinstance(m, MoEBlock)}
        ordered: list[tuple[str, MoEBlock]] = []

        def collect(module: nn.Module, prefix: str) -> None:
            for sub, m in unwrap_checkpoint(module).named_modules():
                if isinstance(m, MoEBlock):
                    fqn = fqn_by_id.get(id(m)) or (f"{prefix}.{sub}" if sub else prefix)
                    ordered.append((fqn, m))

        for key in scheduled:
            if key in model.layers:
                collect(model.layers[key], f"layers.{key}")
        for idx, stage in enumerate(stages):
            collect(stage, f"draft.{idx}")
        return ordered

    def _shard_draft_stages(
        self,
        fsdp_config: FSDPConfig,
        stages: list[nn.Module],
        preserve_rng: bool,
        is_moe: bool,
    ) -> None:
        model = self._model
        mesh = model.fsdp_mesh if model.hsdp_mesh is None else model.hsdp_mesh
        offload_policy = CPUOffloadPolicy() if fsdp_config.cpu_offload else None
        policy_fn = getattr(model, "activation_checkpoint_policy_fn", None)
        mtp_block = getattr(model, "mtp_block", None)
        mtp = getattr(model, "mtp", None)
        if mtp_block is not None:
            if is_moe and hasattr(mtp_block, "layers"):
                mtp_config = getattr(model.config, "mtp_config", None)
                for mtp_idx, mtp_layer in enumerate(mtp_block.layers):
                    should_ac = self._should_recompute(None, mtp_idx=mtp_idx, stages=stages, is_moe=is_moe) or bool(
                        mtp_config is not None and getattr(mtp_config, "share_weights", False)
                    )
                    wrapped = self.apply_activation_checkpointing(
                        mtp_layer,
                        layer_idx=mtp_idx,
                        should_recompute=should_ac,
                        preserve_rng_state=preserve_rng,
                        policy_fn=policy_fn,
                    )
                    mtp_block.layers[mtp_idx] = wrapped
                    self.shard_module(
                        mesh=mesh,
                        reshard_after_forward=mtp_idx != len(mtp_block.layers) - 1
                        and fsdp_config.reshard_after_forward,
                        offload_policy=offload_policy,
                        module=wrapped,
                    )
            else:
                self.shard_module(
                    mesh=mesh,
                    reshard_after_forward=fsdp_config.reshard_after_forward,
                    offload_policy=offload_policy,
                    module=mtp_block,
                )
        elif mtp is not None and len(mtp) > 0 and stages:
            for stage_idx, stage in enumerate(stages):
                should_ac = self._should_recompute(None, mtp_idx=stage_idx, stages=stages, is_moe=is_moe)
                wrapped = self.apply_activation_checkpointing(
                    stage,
                    layer_idx=len(model.layers) + stage_idx,
                    should_recompute=should_ac,
                    preserve_rng_state=preserve_rng,
                    policy_fn=policy_fn,
                )
                model.mtp[stage_idx] = wrapped
                self.shard_module(
                    mesh=mesh,
                    reshard_after_forward=stage_idx != len(stages) - 1 and fsdp_config.reshard_after_forward,
                    offload_policy=offload_policy,
                    module=wrapped,
                )
        elif stages:
            # 自定义 DraftHead.iter_stages() 返回的任意注册子模块草稿阶段：同样应用 AC 预算与 FSDP 分片
            for stage_idx, stage in enumerate(stages):
                should_ac = self._should_recompute(None, mtp_idx=stage_idx, stages=stages, is_moe=is_moe)
                wrapped = self.apply_activation_checkpointing(
                    stage,
                    layer_idx=len(model.layers) + stage_idx,
                    should_recompute=should_ac,
                    preserve_rng_state=preserve_rng,
                    policy_fn=policy_fn,
                )
                self._replace_submodule_ref(stage, wrapped)
                stages[stage_idx] = wrapped
                self.shard_module(
                    mesh=mesh,
                    reshard_after_forward=stage_idx != len(stages) - 1 and fsdp_config.reshard_after_forward,
                    offload_policy=offload_policy,
                    module=wrapped,
                )

    def _replace_submodule_ref(self, old: nn.Module, new: nn.Module) -> bool:
        model = self._model
        if old is new:
            return True
        for parent in model.modules():
            if isinstance(parent, CheckpointWrapper):
                continue
            for name, child in list(parent._modules.items()):
                if child is old:
                    parent._modules[name] = new
                    return True
        return False

    def _wire_prefetch(self, stages: Sequence[nn.Module] | None = None, is_moe: bool = False) -> None:
        # 预留接缝：支持 StackHooks.layer_schedule() 的共享/循环物理层调度（非单调/重复索引时跳过静态线性 prefetch 连线，防止跨循环边界 prefetch 错位；动态步号供 activation_offload 稠密 0-based 使用）
        model = self._model
        resolved_stages = list(stages) if stages is not None else self.iter_draft_stages()
        layer_keys = list(model.layers.keys())

        def _prefetch(cur: nn.Module, targets: list[nn.Module]) -> None:
            setter = getattr(cur, "set_modules_to_forward_prefetch", None)
            fsdp_targets = [
                t
                for t in targets
                if isinstance(t, FSDPModule) or callable(getattr(t, "set_modules_to_forward_prefetch", None))
            ]
            if callable(setter) and fsdp_targets and all(cur is not t for t in fsdp_targets):
                setter(fsdp_targets)

        hooks = getattr(model, "stack_hooks", None)
        scheduled = list(hooks.layer_schedule(layer_keys)) if hooks is not None else layer_keys
        order_pos = {k: pos for pos, k in enumerate(layer_keys)}
        successors: dict[str, set[str]] = {}
        predecessors: dict[str, set[str]] = {}
        for a, b in zip(scheduled, scheduled[1:]):
            successors.setdefault(a, set()).add(b)
            predecessors.setdefault(b, set()).add(a)
        wired_sources: set[str] = set()
        for a, b in zip(scheduled, scheduled[1:]):
            # 仅当源-目标在全局调度中互为唯一相邻节点且单调前进时才挂静态预取，避免循环/多分支错连
            if (
                a != b
                and a not in wired_sources
                and a in order_pos
                and b in order_pos
                and order_pos[b] > order_pos[a]
                and len(successors[a]) == 1
                and len(predecessors[b]) == 1
            ):
                _prefetch(model.layers[a], [model.layers[b]])
                wired_sources.add(a)

        # Looped 调度末层仍有后继（回绕到首层）时不把末层静态连向草稿阶段
        schedule_ends_cleanly = bool(scheduled) and len(successors.get(scheduled[-1], ())) == 0
        last_key = scheduled[-1] if scheduled else None
        mtp_block = getattr(model, "mtp_block", None)
        is_seq_mtp = mtp_block is not None and (not is_moe or not hasattr(mtp_block, "layers"))
        if resolved_stages and not is_seq_mtp:
            last_layer = model.layers[last_key] if last_key in model.layers else None
            if last_layer is not None and last_key not in wired_sources and schedule_ends_cleanly:
                _prefetch(last_layer, [resolved_stages[0]])
            for cur, nxt in zip(resolved_stages[:-1], resolved_stages[1:]):
                if cur is not nxt:
                    _prefetch(cur, [nxt])
        elif mtp_block is not None and is_moe and hasattr(mtp_block, "layers") and last_key is not None:
            last_layer = model.layers[last_key]
            layers = list(mtp_block.layers)
            if layers and last_key not in wired_sources and schedule_ends_cleanly:
                _prefetch(last_layer, [layers[0]])
            for cur, nxt in zip(layers[:-1], layers[1:]):
                _prefetch(cur, [nxt])

        if layer_keys and callable(getattr(model, "set_modules_to_forward_prefetch", None)):
            model.set_modules_to_forward_prefetch([model.embed_tokens, model.layers[layer_keys[0]]])

    def cal_grad_norm_expert_tp(self, grads: list[DTensor], dtype: torch.dtype = torch.float32) -> Any:
        # Keep the established reduction order (and therefore FP8 training
        # baseline) when Expert TP is disabled. This path is only needed for
        # Expert TP's additional interleaved shard placement.
        model = self._model
        from xtuner.v1.utils.grad_norm import group_tensors_by_device_mesh_and_placements

        grouped_grads = group_tensors_by_device_mesh_and_placements(grads)
        if len(grads) == 0:
            return torch.tensor(0.0, dtype=dtype), grouped_grads

        total_norm_squared = torch.zeros((), dtype=dtype, device=grads[0].device)
        for name, param in model.trainable_parameters():
            del name
            grad = param.grad
            if grad is None:
                continue

            local_grad = grad.to_local() if isinstance(grad, DTensor) else grad
            local_norm_squared = chunked_l2_norm(local_grad, dtype=dtype) ** 2
            if isinstance(grad, DTensor):
                for i, placement in enumerate(grad.placements):
                    if is_sharded_placement(placement):
                        dist.all_reduce(local_norm_squared, group=grad.device_mesh.get_group(i))
                    elif isinstance(placement, Replicate):
                        pass
                    else:
                        raise ValueError(f"Unsupported placement type {placement} in clip_grad_norm")

            total_norm_squared += local_norm_squared

        grad_norm = total_norm_squared**0.5
        grad_norm = grad_norm.to(grads[0].dtype)
        return grad_norm, grouped_grads

    def _replicate_other_params(self, model: nn.Module | None = None) -> None:
        model_ref = self._model
        target = model_ref if model is None else model
        memo: dict[int, nn.Parameter] = {}
        # 已在其他 mesh 上分片的参数（如自定义 mesh 上的分片大表）或 FSDP 忽略参数不能再次 distribute。
        ignored_ids = {id(param) for param in model_ref._fsdp_ignored_params(target)}

        def traverse(module: nn.Module) -> None:
            if isinstance(module, MoEBlock):
                # Expert params are already partitioned by build_grouped_linear.
                return
            for name, param in module.named_parameters(recurse=False):
                if id(param) in memo:
                    module.register_parameter(name, memo[id(param)])
                    continue
                if isinstance(param, DTensor) or id(param) in ignored_ids:
                    memo[id(param)] = param
                    continue
                assert model_ref.ep_mesh is not None
                replicate_mesh = model_ref.ep_mesh
                placements = [Replicate()]
                if model_ref.expert_tp_mesh is not None and model_ref.expert_tp_mesh.size() > 1:
                    assert self._world_mesh is not None
                    # Keep both model-parallel dimensions attached to the FSDP
                    # root mesh. A separately flattened mesh is cached globally
                    # by PyTorch and can lose that parent on a later model build.
                    mesh_prefix = getattr(model_ref.config, "mesh_prefix", "default")
                    replicate_mesh = self._world_mesh[(f"{mesh_prefix}.ep", f"{mesh_prefix}.etp")]
                    placements = [Replicate(), Replicate()]
                dist_param = nn.Parameter(
                    distribute_tensor(param, replicate_mesh, placements),
                    requires_grad=param.requires_grad,
                )
                memo[id(param)] = dist_param
                module.register_parameter(name, dist_param)
            for child in module.children():
                traverse(child)

        traverse(target)

    def _should_recompute(
        self,
        layer_idx: int | None = None,
        mtp_idx: int | None = None,
        *,
        stages: Sequence[nn.Module] | None = None,
        is_moe: bool | None = None,
    ) -> bool:
        """Determine if a layer should use gradient checkpointing (recomputation)."""
        model = self._model
        num_layers = len(model.layers)
        draft_stages = self.iter_draft_stages() if stages is None else list(stages)
        if is_moe is None:
            is_moe = _is_moe_model(model)
        total_layers = num_layers + len(draft_stages)
        recompute_ratio = model.fsdp_config.recompute_ratio if model.fsdp_config is not None else 0.0
        num_recompute_layers = int(total_layers * recompute_ratio)
        if layer_idx is not None:
            global_idx = layer_idx
        else:
            assert mtp_idx is not None, "Either layer_idx or mtp_idx must be provided"
            global_idx = num_layers + mtp_idx
        # MoE 与存在草稿阶段的模型保留末层不重计算语义；纯 Dense 无草稿保持原 recompute_ratio 行为（含 ratio=1.0）
        if (is_moe or draft_stages) and global_idx == total_layers - 1:
            return False
        return global_idx < num_recompute_layers

    @torch.no_grad()
    def scale_and_reduce_grad(self) -> None:
        model = self._model
        is_moe = _is_moe_model(model)
        if not is_moe:
            pinned = model.precision.param_names
            if not pinned:
                return
            reduce_replicated_grads(
                (name, param)
                for name, param in model.trainable_parameters()
                if param.grad is not None and clean_checkpoint_fqn(name.replace("_orig_mod.", "")) in pinned
            )
            return

        expert_parallel_size = (model.ep_mesh.size() if model.ep_mesh is not None else 1) * getattr(
            model.config, "expert_tp_size", 1
        )
        expert_param_ids = {id(p) for blk in model.modules() if isinstance(blk, MoEBlock) for p in blk.parameters()}

        def jobs():
            for name, param in model.trainable_parameters():
                if param.grad is None:
                    continue
                clean_name = clean_checkpoint_fqn(name)
                if expert_parallel_size > 1 and (id(param) in expert_param_ids or ".experts" in clean_name):
                    param.grad.div_(expert_parallel_size)  # type: ignore[union-attr]
                    continue
                yield name, param

        reduce_replicated_grads(jobs(), accumulation_dtype=getattr(model, "replica_reduce_dtype", None))


def materialize_meta_preserving_ties(root: nn.Module, device: torch.device | str) -> None:
    target_device = torch.device(device)
    if target_device.type == "meta":
        return
    param_memo: dict[int, nn.Parameter] = {}
    buf_memo: dict[int, torch.Tensor] = {}
    for module in root.modules():
        meta_params = [(name, p) for name, p in list(module._parameters.items()) if p is not None and p.is_meta]
        meta_buffers = [(name, b) for name, b in list(module._buffers.items()) if b is not None and b.is_meta]
        if not meta_params and not meta_buffers:
            continue
        meta_tensors = [p for _, p in meta_params] + [b for _, b in meta_buffers]
        if isinstance(module, FSDPModule) or any(isinstance(t, DTensor) for t in meta_tensors):
            # FSDP2 分片参数只能经模块内 to_empty 原地同步 FSDPParam.sharded_param
            module.to_empty(device=target_device, recurse=False)
            continue
        for name, p in meta_params:
            if id(p) not in param_memo:
                param_memo[id(p)] = nn.Parameter(
                    torch.empty_like(p, device=target_device), requires_grad=p.requires_grad
                )
            module._parameters[name] = param_memo[id(p)]
        for name, b in meta_buffers:
            if id(b) not in buf_memo:
                buf_memo[id(b)] = torch.empty_like(b, device=target_device)
            module._buffers[name] = buf_memo[id(b)]
    for module in root.modules():
        config = getattr(module, "config", None)
        lm_head = getattr(module, "lm_head", None)
        embed_tokens = getattr(module, "embed_tokens", None)
        if (
            getattr(config, "tie_head", False)
            and isinstance(lm_head, nn.Module)
            and isinstance(embed_tokens, nn.Module)
            and hasattr(lm_head, "weight")
            and hasattr(embed_tokens, "weight")
        ):
            lm_head.weight = embed_tokens.weight
