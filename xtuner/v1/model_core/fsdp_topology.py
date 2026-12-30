"""Zero-backpointer parallel topology, declarative ``FSDPBlockGroup``, and ``FSDPSharder`` service."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from typing import Any, cast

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
from xtuner.v1.model_core.compile_resolver import ModuleCompiler
from xtuner.v1.model_core.precision import (
    PrecisionPolicy,
    cast_trainable_params_to_fp32_preserving_ties,
    reduce_replicated_grads,
)
from xtuner.v1.model_core.types import DEVICE_MODULE
from xtuner.v1.module_core.grouped_linear import MoEBlock
from xtuner.v1.utils import get_device, get_logger, is_sharded_placement
from xtuner.v1.utils.dist_utils import get_device_mesh
from xtuner.v1.utils.dtensor import chunked_l2_norm


logger = get_logger()
DEVICE = get_device()


@dataclass(frozen=True)
class ParallelTopology:
    """Immutable single-source parallel ``DeviceMesh`` slice built via process-cached ``get_device_mesh``."""

    world_mesh: DeviceMesh | None
    fsdp_mesh: DeviceMesh | None
    hsdp_mesh: DeviceMesh | None = None
    ep_mesh: DeviceMesh | None = None
    expert_tp_mesh: DeviceMesh | None = None
    ep_tp_mesh: DeviceMesh | None = None
    ep_size: int = 1
    expert_tp_size: int = 1
    hsdp_sharding_size: int | None = None
    mesh_prefix: str = "default"
    is_moe: bool = False

    @property
    def shard_mesh(self) -> DeviceMesh:
        mesh = self.hsdp_mesh if self.hsdp_mesh is not None else self.fsdp_mesh
        assert mesh is not None, "ParallelTopology has no initialized FSDP/HSDP mesh"
        return mesh

    @property
    def expert_parallel_size(self) -> int:
        return (self.ep_mesh.size() if self.ep_mesh is not None else 1) * max(self.expert_tp_size, 1)

    @property
    def has_model_parallel(self) -> bool:
        return (self.ep_mesh is not None and self.ep_mesh.size() > 1) or (
            self.expert_tp_mesh is not None and self.expert_tp_mesh.size() > 1
        )

    def matches(
        self,
        *,
        is_moe: bool,
        ep_size: int,
        expert_tp_size: int,
        hsdp_sharding_size: int | None,
        mesh_prefix: str,
    ) -> bool:
        return (
            self.is_moe == is_moe
            and self.ep_size == max(int(ep_size or 1), 1)
            and self.expert_tp_size == max(int(expert_tp_size or 1), 1)
            and self.hsdp_sharding_size == hsdp_sharding_size
            and self.mesh_prefix == mesh_prefix
            and self.fsdp_mesh is not None
        )

    @classmethod
    def build(
        cls,
        *,
        is_moe: bool = False,
        ep_size: int = 1,
        expert_tp_size: int = 1,
        hsdp_sharding_size: int | None = None,
        mesh_prefix: str = "default",
        device: str | None = None,
        world_size: int | None = None,
        simple_1d: bool = False,
    ) -> ParallelTopology:
        """Build a canonical parallel mesh topology in a single pass via ``get_device_mesh``."""
        dev = DEVICE if device is None else device
        ws = dist.get_world_size() if world_size is None else world_size
        ep = max(int(ep_size or 1), 1)
        etp = max(int(expert_tp_size or 1), 1)
        if ws <= 0:
            raise ValueError(f"world_size must be positive, got {ws}")
        if hsdp_sharding_size is not None and hsdp_sharding_size <= 0:
            raise ValueError(f"hsdp_sharding_size must be positive, got {hsdp_sharding_size}")

        if simple_1d:
            world = get_device_mesh(dev, (ws,))
            return cls(
                world_mesh=world,
                fsdp_mesh=world,
                hsdp_sharding_size=None,
                mesh_prefix=mesh_prefix,
                is_moe=False,
            )

        if not is_moe:
            if hsdp_sharding_size is not None and ws % hsdp_sharding_size != 0:
                raise ValueError(f"world_size ({ws}) must be divisible by hsdp_sharding_size ({hsdp_sharding_size})")
            world = get_device_mesh(dev, (ws,))
            if hsdp_sharding_size is None:
                model_mesh = get_device_mesh(
                    dev,
                    (ws, 1),
                    mesh_dim_names=(f"{mesh_prefix}.fsdp", f"{mesh_prefix}.others"),
                )
                return cls(
                    world_mesh=world,
                    fsdp_mesh=model_mesh[f"{mesh_prefix}.fsdp"],
                    hsdp_mesh=None,
                    hsdp_sharding_size=None,
                    mesh_prefix=mesh_prefix,
                    is_moe=False,
                )
            hsdp_mesh = get_device_mesh(
                dev,
                (ws // hsdp_sharding_size, hsdp_sharding_size),
                mesh_dim_names=(f"{mesh_prefix}.hsdp_replicate", f"{mesh_prefix}.hsdp_shard"),
            )
            return cls(
                world_mesh=world,
                fsdp_mesh=hsdp_mesh[f"{mesh_prefix}.hsdp_shard"],
                hsdp_mesh=hsdp_mesh,
                hsdp_sharding_size=hsdp_sharding_size,
                mesh_prefix=mesh_prefix,
                is_moe=False,
            )

        if hsdp_sharding_size is not None and etp > 1:
            raise NotImplementedError("HSDP with ExpertTP is not supported")

        if ws % (ep * etp) != 0:
            raise ValueError(
                f"world_size ({ws}) must be divisible by ep_size * expert_tp_size ({ep} * {etp} = {ep * etp})"
            )
        experts_fsdp_size = ws // (ep * etp)
        if hsdp_sharding_size is None:
            dim_names: tuple[str, ...] = (
                (f"{mesh_prefix}.fsdp", f"{mesh_prefix}.ep", f"{mesh_prefix}.etp")
                if etp > 1
                else (f"{mesh_prefix}.fsdp", f"{mesh_prefix}.ep")
            )
            shape: tuple[int, ...] = (experts_fsdp_size, ep, etp) if etp > 1 else (experts_fsdp_size, ep)
            model_mesh = get_device_mesh(dev, shape, mesh_dim_names=dim_names)
            return cls(
                world_mesh=model_mesh,
                fsdp_mesh=model_mesh[f"{mesh_prefix}.fsdp"],
                hsdp_mesh=None,
                ep_mesh=model_mesh[f"{mesh_prefix}.ep"],
                expert_tp_mesh=model_mesh[f"{mesh_prefix}.etp"] if etp > 1 else None,
                ep_tp_mesh=model_mesh[f"{mesh_prefix}.ep", f"{mesh_prefix}.etp"] if etp > 1 else None,
                ep_size=ep,
                expert_tp_size=etp,
                hsdp_sharding_size=None,
                mesh_prefix=mesh_prefix,
                is_moe=True,
            )

        assert ep == 1, "Currently, HSDP requires expert parallel size to be 1"
        if experts_fsdp_size % hsdp_sharding_size != 0:
            raise ValueError(
                f"experts_fsdp_size ({experts_fsdp_size}) must be divisible by hsdp_sharding_size ({hsdp_sharding_size})"
            )
        world = get_device_mesh(dev, (ws,))
        ep_mesh = get_device_mesh(dev, (ws, 1), mesh_dim_names=("_", f"{mesh_prefix}.ep"))[f"{mesh_prefix}.ep"]
        hsdp_mesh = get_device_mesh(
            dev,
            (experts_fsdp_size // hsdp_sharding_size, hsdp_sharding_size),
            mesh_dim_names=(f"{mesh_prefix}.hsdp_replicate", f"{mesh_prefix}.hsdp_shard"),
        )
        return cls(
            world_mesh=world,
            fsdp_mesh=hsdp_mesh[f"{mesh_prefix}.hsdp_shard"],
            hsdp_mesh=hsdp_mesh,
            ep_mesh=ep_mesh,
            ep_size=ep,
            expert_tp_size=etp,
            hsdp_sharding_size=hsdp_sharding_size,
            mesh_prefix=mesh_prefix,
            is_moe=True,
        )


@dataclass(frozen=True)
class FSDPBlockGroup:
    """Declarative FSDP2 block-group sharding, activation checkpointing, and prefetch specification."""

    blocks: nn.ModuleList | nn.ModuleDict | Sequence[nn.Module]
    recompute_ratio: float = 0.0
    shard_each_block: bool = True
    cast_forward_inputs: bool | None = None
    reshard_after_forward: bool | None = None
    last_block_reshard_after_forward: bool | None = None
    prefetch: bool = True
    compile_ac_fullgraph_false: bool = False
    shuffle_shard_order: bool = False
    preserve_rng_state: bool | None = None
    recompute_block_indices: frozenset[int] | None = None
    schedule_keys: tuple[str, ...] | None = None
    layer_idx_offset: int = 0
    replace_in_parent: bool = False
    progress_desc: str | None = None


@dataclass(frozen=True)
class FSDPShardPlan:
    """Immutable sharding plan consumed by ``FSDPSharder.shard(root, plan)``."""

    fsdp_config: FSDPConfig
    topology: ParallelTopology
    precision: PrecisionPolicy
    block_groups: tuple[FSDPBlockGroup, ...] = ()
    extra_units: tuple[tuple[nn.Module, bool], ...] = ()
    ignored_params_fn: Callable[[nn.Module], set[nn.Parameter]] | None = None
    activation_checkpoint_override: Callable[[int, nn.Module], Any] | None = None
    activation_checkpoint_policy_fn: Callable[..., Any] | None = None
    ep_runtime: Any | None = None
    ordered_moe_blocks: tuple[tuple[str, MoEBlock], ...] = ()
    pad_float8: bool = False
    on_pad_callback: Callable[[], None] | None = None
    shard_root: bool = True
    root_reshard_after_forward: bool | None = None
    chain_groups_prefetch: bool = False
    root_prefetch_extra: tuple[nn.Module, ...] = ()
    materialize_device: torch.device | str | None = None
    should_materialize_meta: bool = True
    rebind_tied_head: bool = False
    on_rematerialized: Callable[[], None] | None = None


def iter_block_group_modules(group: FSDPBlockGroup) -> list[nn.Module]:
    """Return the current modules inside ``group.blocks`` in declaration order."""
    if isinstance(group.blocks, nn.ModuleDict):
        return list(group.blocks.values())
    return list(group.blocks)


def ordered_moe_blocks(
    root: nn.Module,
    *,
    layers: nn.ModuleDict | None = None,
    layer_schedule: Sequence[str] | None = None,
    draft_stages: Sequence[nn.Module] = (),
) -> list[tuple[str, MoEBlock]]:
    """Return non-deduplicated ``(fqn, MoEBlock)`` pairs ordered by ``layer_schedule`` then ``draft_stages``."""
    fqn_by_id = {id(m): clean_checkpoint_fqn(fqn) for fqn, m in root.named_modules() if isinstance(m, MoEBlock)}
    if layers is None:
        return [(fqn, m) for fqn, m in root.named_modules() if isinstance(m, MoEBlock)]

    scheduled = list(layer_schedule) if layer_schedule is not None else list(layers.keys())
    ordered: list[tuple[str, MoEBlock]] = []

    def collect(module: nn.Module, prefix: str) -> None:
        for sub, m in unwrap_checkpoint(module).named_modules():
            if isinstance(m, MoEBlock):
                fqn = fqn_by_id.get(id(m)) or (f"{prefix}.{sub}" if sub else prefix)
                ordered.append((fqn, m))

    for key in scheduled:
        if key in layers:
            collect(layers[key], f"layers.{key}")
    for idx, stage in enumerate(draft_stages):
        collect(stage, f"draft.{idx}")
    return ordered


def _wire_prefetch_edge(cur: nn.Module, targets: Sequence[nn.Module]) -> None:
    setter = getattr(cur, "set_modules_to_forward_prefetch", None)
    fsdp_targets = [
        t
        for t in targets
        if isinstance(t, FSDPModule) or callable(getattr(t, "set_modules_to_forward_prefetch", None))
    ]
    if callable(setter) and fsdp_targets and all(cur is not t for t in fsdp_targets):
        setter(fsdp_targets)


def _replace_submodule_ref(root: nn.Module, old: nn.Module, new: nn.Module) -> bool:
    if old is new:
        return True
    for parent in root.modules():
        if isinstance(parent, CheckpointWrapper):
            continue
        for name, child in list(parent._modules.items()):
            if child is old:
                parent._modules[name] = new
                return True
    return False


class FSDPSharder:
    """Stateless, zero-backpointer FSDP2 sharding, AC wrapping, prefetch, and grad reduction service."""

    _cast_trainable_params_to_fp32_preserving_ties = staticmethod(cast_trainable_params_to_fp32_preserving_ties)

    @staticmethod
    def cast_trainable_params_to_fp32(
        root: nn.Module,
        *,
        ignored_params: Iterable[nn.Parameter] = (),
    ) -> None:
        cast_trainable_params_to_fp32_preserving_ties(root, ignored_params=ignored_params)

    @staticmethod
    def materialize_meta(root: nn.Module, device: torch.device | str | None = None) -> None:
        """Materialize remaining meta tensors on ``device`` while preserving tied weights."""
        target = torch.device(device) if device is not None else torch.device(getattr(root, "device", DEVICE))
        if target.type == "meta":
            return
        materialized = materialize_meta_preserving_ties(root, target)
        if materialized and target.type != "cpu" and hasattr(DEVICE_MODULE, "synchronize"):
            DEVICE_MODULE.synchronize()

    @staticmethod
    def apply_activation_checkpointing(
        layer: nn.Module,
        *,
        layer_idx: int | None = None,
        should_recompute: bool = False,
        preserve_rng_state: bool = True,
        policy_fn: Callable[..., Any] | None = None,
        activation_checkpoint_override: Callable[[int, nn.Module], Any] | None = None,
        compile_ac_fullgraph_false: bool = False,
    ) -> nn.Module:
        """Apply AC honoring ``activation_checkpoint_override``, per-layer flag, and ``policy_fn``."""
        # 预留接缝：Selective AC / 自定义重计算扩展点（当前仅整层 checkpoint；支持按层传入 policy_fn 或通过 activation_checkpoint_override 覆写为 SAC，切勿绕过此入口直接包 checkpoint_wrapper）
        should_ac = should_recompute
        if callable(activation_checkpoint_override) and layer_idx is not None:
            custom = activation_checkpoint_override(layer_idx, layer)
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
        if compile_ac_fullgraph_false:
            ModuleCompiler.wrap_checkpoint_wrapper_for_compile(wrapped, True)
        return wrapped

    @staticmethod
    def shard_module(
        root: nn.Module,
        target: nn.Module,
        *,
        mesh: DeviceMesh,
        world_mesh: DeviceMesh | None,
        precision: PrecisionPolicy,
        reshard_after_forward: bool = True,
        offload_policy: CPUOffloadPolicy | None = None,
        ignored_params_fn: Callable[[nn.Module], set[nn.Parameter]] | None = None,
        cast_forward_inputs: bool | None = None,
    ) -> None:
        """Shard one FSDP2 unit, remeshing declared FP32 params to world-wide Replicate outside FSDP."""
        ignored_params: set[nn.Parameter] = set()
        pinned = precision.param_names
        if pinned and world_mesh is not None:
            names_by_id: dict[int, list[str]] = {}
            for name, param in root.named_parameters(remove_duplicate=False):
                cleaned = clean_checkpoint_fqn(name.replace("_orig_mod.", ""))
                names_by_id.setdefault(id(param), []).append(cleaned)

            def traverse(mod: nn.Module) -> None:
                for local_name, param in mod.named_parameters(recurse=False):
                    names = names_by_id.get(id(param))
                    if not names or not any(name in pinned for name in names):
                        continue
                    dist_param = precision.to_world_replicate(names[0], param, world_mesh)
                    if dist_param is not param:
                        mod.register_parameter(local_name, dist_param)
                    ignored_params.add(dist_param)
                for child in mod.children():
                    traverse(child)

            traverse(target)

        if ignored_params_fn is not None:
            ignored_params |= ignored_params_fn(target)
        fully_shard(
            target,
            mesh=mesh,
            mp_policy=precision.mp_policy(target, cast_forward_inputs=cast_forward_inputs),
            reshard_after_forward=reshard_after_forward,
            offload_policy=cast(Any, offload_policy),
            ignored_params=ignored_params if ignored_params else None,
        )

    @staticmethod
    def replicate_other_params(
        root: nn.Module,
        topology: ParallelTopology,
        *,
        ignored_params_fn: Callable[[nn.Module], set[nn.Parameter]] | None = None,
    ) -> None:
        """Replicate non-MoEBlock, non-DTensor, non-ignored parameters across EP(/ETP) dimensions."""
        memo: dict[int, nn.Parameter] = {}
        ignored_ids = {id(p) for p in ignored_params_fn(root)} if ignored_params_fn is not None else set()

        def traverse(module: nn.Module) -> None:
            if isinstance(module, MoEBlock):
                return
            for name, param in module.named_parameters(recurse=False):
                if id(param) in memo:
                    module.register_parameter(name, memo[id(param)])
                    continue
                if isinstance(param, DTensor) or id(param) in ignored_ids:
                    memo[id(param)] = param
                    continue
                assert topology.ep_mesh is not None
                replicate_mesh = topology.ep_mesh
                placements = [Replicate()]
                if topology.expert_tp_mesh is not None and topology.expert_tp_mesh.size() > 1:
                    assert topology.world_mesh is not None
                    replicate_mesh = topology.world_mesh[(f"{topology.mesh_prefix}.ep", f"{topology.mesh_prefix}.etp")]
                    placements = [Replicate(), Replicate()]
                dist_param = nn.Parameter(
                    distribute_tensor(param, replicate_mesh, placements),
                    requires_grad=param.requires_grad,
                )
                memo[id(param)] = dist_param
                module.register_parameter(name, dist_param)
            for child in module.children():
                traverse(child)

        traverse(root)

    def shard(self, root: nn.Module, plan: FSDPShardPlan) -> None:
        """Execute the canonical FSDP2 sharding pipeline on ``root`` according to ``plan``."""
        cfg = plan.fsdp_config
        topo = plan.topology
        precision = plan.precision

        # 严格保持 Commit 3 Engram v2 顺序不变量：
        # before_fsdp_shard (由调用方前置执行) -> ParallelTopology -> Float8Handler.pad_for_fsdp
        # -> cast_trainable_params_to_fp32 (跳过 FP32 与 ignored_params) -> ep_runtime
        # -> replicate_other_params -> AC + fsdp_block_groups + extra_units + root shard
        # -> prefetch -> materialize_meta -> rebind lm_head.weight -> on_rematerialized
        if plan.pad_float8:
            assert topo.fsdp_mesh is not None
            Float8Handler.pad_for_fsdp(root, topo.fsdp_mesh, callback_after_pad=plan.on_pad_callback)

        if cfg.requires_grad:
            root_ignored = plan.ignored_params_fn(root) if plan.ignored_params_fn is not None else ()
            self.cast_trainable_params_to_fp32(root, ignored_params=root_ignored)
        else:
            for param in root.parameters():
                param.requires_grad = False

        mp_policy = MixedPrecisionPolicy(param_dtype=cfg.param_dtype, reduce_dtype=cfg.reduce_dtype)
        precision.set_default_mp_policy(mp_policy)
        precision.scan(root)

        if plan.ep_runtime is not None:
            plan.ep_runtime.register_moe_blocks(plan.ordered_moe_blocks)
            plan.ep_runtime.shard_and_attach(root, cfg, moe_blocks=list(plan.ordered_moe_blocks))

        if topo.is_moe and topo.has_model_parallel:
            self.replicate_other_params(root, topo, ignored_params_fn=plan.ignored_params_fn)

        mesh = topo.shard_mesh
        offload_policy = CPUOffloadPolicy() if cfg.cpu_offload else None
        group_results: list[tuple[FSDPBlockGroup, list[tuple[str, nn.Module]]]] = []
        for group in plan.block_groups:
            entries = self._shard_block_group(
                root,
                group,
                plan=plan,
                mesh=mesh,
                offload_policy=offload_policy,
            )
            group_results.append((group, entries))

        for unit, unit_reshard in plan.extra_units:
            self.shard_module(
                root,
                unit,
                mesh=mesh,
                world_mesh=topo.world_mesh,
                precision=precision,
                reshard_after_forward=unit_reshard,
                offload_policy=offload_policy,
                ignored_params_fn=plan.ignored_params_fn,
            )

        if plan.shard_root:
            root_reshard = (
                cfg.reshard_after_forward
                if plan.root_reshard_after_forward is None
                else plan.root_reshard_after_forward
            )
            self.shard_module(
                root,
                root,
                mesh=mesh,
                world_mesh=topo.world_mesh,
                precision=precision,
                reshard_after_forward=root_reshard,
                offload_policy=offload_policy,
                ignored_params_fn=plan.ignored_params_fn,
            )

        self._wire_group_prefetches(root, group_results, plan)

        if plan.should_materialize_meta:
            self.materialize_meta(root, plan.materialize_device)

        if plan.rebind_tied_head:
            lm_head = getattr(root, "lm_head", None)
            embed_tokens = getattr(root, "embed_tokens", None)
            if isinstance(lm_head, nn.Module) and isinstance(embed_tokens, nn.Module):
                lm_head.weight = embed_tokens.weight  # type: ignore[assignment]

        if plan.on_rematerialized is not None:
            plan.on_rematerialized()

    def _shard_block_group(
        self,
        root: nn.Module,
        group: FSDPBlockGroup,
        *,
        plan: FSDPShardPlan,
        mesh: DeviceMesh,
        offload_policy: CPUOffloadPolicy | None,
    ) -> list[tuple[str, nn.Module]]:
        cfg = plan.fsdp_config
        blocks = group.blocks
        if isinstance(blocks, nn.ModuleDict):
            entries: list[tuple[str, nn.Module]] = list(blocks.items())
            is_mutable_container = True
        elif isinstance(blocks, nn.ModuleList):
            entries = [(str(i), mod) for i, mod in enumerate(blocks)]
            is_mutable_container = True
        else:
            entries = [(str(i), mod) for i, mod in enumerate(blocks)]
            is_mutable_container = False

        n_blocks = len(entries)
        if n_blocks == 0:
            return []

        if group.recompute_block_indices is not None:
            ac_indices = group.recompute_block_indices
        else:
            num_recompute = int(n_blocks * group.recompute_ratio)
            ac_indices = frozenset(range(num_recompute))

        if ac_indices and not is_mutable_container and not group.replace_in_parent:
            raise TypeError(
                f"FSDPBlockGroup requires blocks to be nn.ModuleList or nn.ModuleDict when activation "
                f"checkpointing selects {len(ac_indices)} blocks, got {type(blocks).__name__}; "
                "pass the model's registered block container"
            )

        order = list(range(n_blocks))
        if group.shuffle_shard_order and n_blocks > 1:
            gen = torch.Generator()
            gen.manual_seed(dist.get_rank() if dist.is_initialized() else 0)
            order = torch.randperm(n_blocks, generator=gen).tolist()

        preserve_rng = (
            cfg.checkpoint_preserve_rng_state if group.preserve_rng_state is None else group.preserve_rng_state
        )
        default_reshard = (
            cfg.reshard_after_forward if group.reshard_after_forward is None else group.reshard_after_forward
        )
        last_reshard = (
            default_reshard
            if group.last_block_reshard_after_forward is None
            else group.last_block_reshard_after_forward
        )

        iterator: Iterable[int] = tqdm(order, desc=group.progress_desc) if group.progress_desc else order
        updated: list[tuple[str, nn.Module]] = list(entries)
        for pos in iterator:
            key, layer = entries[pos]
            logical_idx = int(key) if key.isdigit() else pos
            wrapped = self.apply_activation_checkpointing(
                layer,
                layer_idx=group.layer_idx_offset + logical_idx,
                should_recompute=pos in ac_indices,
                preserve_rng_state=preserve_rng,
                policy_fn=plan.activation_checkpoint_policy_fn,
                activation_checkpoint_override=plan.activation_checkpoint_override,
                compile_ac_fullgraph_false=group.compile_ac_fullgraph_false,
            )
            if isinstance(blocks, nn.ModuleDict):
                blocks[key] = wrapped
            elif isinstance(blocks, nn.ModuleList):
                blocks[pos] = wrapped
            elif group.replace_in_parent and wrapped is not layer:
                _replace_submodule_ref(root, layer, wrapped)
            updated[pos] = (key, wrapped)

            if group.shard_each_block:
                reshard = last_reshard if pos >= n_blocks - 1 else default_reshard
                self.shard_module(
                    root,
                    wrapped,
                    mesh=mesh,
                    world_mesh=plan.topology.world_mesh,
                    precision=plan.precision,
                    reshard_after_forward=reshard,
                    offload_policy=offload_policy,
                    ignored_params_fn=plan.ignored_params_fn,
                    cast_forward_inputs=group.cast_forward_inputs,
                )
        return updated

    @staticmethod
    def _wire_group_prefetches(
        root: nn.Module,
        group_results: Sequence[tuple[FSDPBlockGroup, list[tuple[str, nn.Module]]]],
        plan: FSDPShardPlan,
    ) -> None:
        # 记录每个可预取组的首块、末块及调度末节点是否无回绕（用于安全连接下一组草稿阶段）
        group_endpoints: list[tuple[nn.Module, nn.Module, bool]] = []
        for group, entries in group_results:
            if not group.prefetch or not group.shard_each_block or not entries:
                continue
            by_key = dict(entries)
            keys = [k for k, _ in entries]
            scheduled = list(group.schedule_keys) if group.schedule_keys is not None else keys
            order_pos = {k: pos for pos, k in enumerate(keys)}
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
                    _wire_prefetch_edge(by_key[a], [by_key[b]])
                    wired_sources.add(a)
            last_key = scheduled[-1] if scheduled else keys[-1]
            ends_cleanly = bool(scheduled) and len(successors.get(last_key, ())) == 0 and last_key not in wired_sources
            first_mod = by_key[keys[0]]
            last_mod = by_key[last_key] if last_key in by_key else by_key[keys[-1]]
            group_endpoints.append((first_mod, last_mod, ends_cleanly))

        if plan.chain_groups_prefetch:
            for (_, prev_last, prev_clean), (next_first, _, _) in zip(group_endpoints[:-1], group_endpoints[1:]):
                if prev_clean and prev_last is not next_first:
                    _wire_prefetch_edge(prev_last, [next_first])

        if plan.root_prefetch_extra and group_endpoints:
            first_block = group_endpoints[0][0]
            _wire_prefetch_edge(root, [*plan.root_prefetch_extra, first_block])

    @staticmethod
    @torch.no_grad()
    def reduce_gradients(
        root: nn.Module,
        *,
        topology: ParallelTopology | None,
        precision: PrecisionPolicy,
        is_moe: bool = False,
        ep_runtime: Any | None = None,
        replica_reduce_dtype: torch.dtype | None = None,
        ep_size_override: int | None = None,
    ) -> None:
        """Single-hop linear gradient scaling (expert params) and replicated-grad all-reduce."""
        if ep_runtime is not None:
            ep_runtime.scale_and_reduce_grad(root)
        if not is_moe:
            pinned = precision.param_names
            if not pinned:
                return
            reduce_replicated_grads(
                (name, param)
                for name, param in root.named_parameters()
                if param.requires_grad
                and param.grad is not None
                and clean_checkpoint_fqn(name.replace("_orig_mod.", "")) in pinned
            )
            return

        expert_parallel_size = (
            ep_size_override
            if ep_size_override is not None
            else (topology.expert_parallel_size if topology is not None else 1)
        )
        expert_param_ids = {id(p) for blk in root.modules() if isinstance(blk, MoEBlock) for p in blk.parameters()}

        def jobs() -> Iterable[tuple[str, torch.Tensor]]:
            for name, param in root.named_parameters():
                if not param.requires_grad or param.grad is None:
                    continue
                clean_name = clean_checkpoint_fqn(name)
                if expert_parallel_size > 1 and (id(param) in expert_param_ids or ".experts" in clean_name):
                    param.grad.div_(expert_parallel_size)  # type: ignore[union-attr]
                    continue
                yield name, param

        reduce_replicated_grads(jobs(), accumulation_dtype=replica_reduce_dtype)

    @staticmethod
    def cal_grad_norm_expert_tp(root: nn.Module, grads: list[DTensor], dtype: torch.dtype = torch.float32) -> Any:
        """Compute global L2 grad norm when Expert TP interleaved placements are present."""
        from xtuner.v1.utils.grad_norm import group_tensors_by_device_mesh_and_placements

        grouped_grads = group_tensors_by_device_mesh_and_placements(grads)
        if len(grads) == 0:
            return torch.tensor(0.0, dtype=dtype), grouped_grads

        total_norm_squared = torch.zeros((), dtype=dtype, device=grads[0].device)
        for _, param in root.named_parameters():
            if not param.requires_grad or param.grad is None:
                continue
            grad = param.grad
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

        grad_norm = (total_norm_squared**0.5).to(grads[0].dtype)
        return grad_norm, grouped_grads


def materialize_meta_preserving_ties(root: nn.Module, device: torch.device | str) -> bool:
    """Materialize remaining meta parameters/buffers on ``device`` while preserving tied weights."""
    target_device = torch.device(device)
    if target_device.type == "meta":
        return False
    materialized = False
    param_memo: dict[int, nn.Parameter] = {}
    buf_memo: dict[int, torch.Tensor] = {}
    for module in root.modules():
        meta_params = [(name, p) for name, p in list(module._parameters.items()) if p is not None and p.is_meta]
        meta_buffers = [(name, b) for name, b in list(module._buffers.items()) if b is not None and b.is_meta]
        if not meta_params and not meta_buffers:
            continue
        materialized = True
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
    return materialized


def build_backbone_block_groups(
    *,
    layers: nn.ModuleDict,
    stages: Sequence[nn.Module],
    mtp_block: nn.Module | None,
    mtp: nn.ModuleList | None,
    fsdp_config: FSDPConfig,
    is_moe: bool,
    compile_ac: bool,
    share_weights: bool,
    preserve_rng: bool,
    schedule_keys: tuple[str, ...],
) -> tuple[FSDPBlockGroup, ...]:
    """Build declarative FSDPBlockGroup sequence for transformer layers and optional draft/MTP stages."""
    num_layers, total_layers = len(layers), len(layers) + len(stages)
    num_recompute = int(total_layers * fsdp_config.recompute_ratio)
    skip_last = is_moe or bool(stages)

    def _ac_indices(count: int, offset: int) -> frozenset[int]:
        return frozenset(
            i
            for i in range(count)
            if (offset + i) < num_recompute and not (skip_last and offset + i == total_layers - 1)
        )

    default_reshard = fsdp_config.reshard_after_forward
    groups: list[FSDPBlockGroup] = [
        FSDPBlockGroup(
            blocks=layers,
            recompute_block_indices=_ac_indices(num_layers, 0),
            reshard_after_forward=default_reshard,
            last_block_reshard_after_forward=True if stages else (False if is_moe else default_reshard),
            prefetch=True,
            compile_ac_fullgraph_false=compile_ac,
            shuffle_shard_order=not is_moe,
            preserve_rng_state=preserve_rng,
            schedule_keys=schedule_keys,
            progress_desc="[FSDP Sharding]",
        )
    ]

    stage_ac = _ac_indices(len(stages), num_layers)
    if mtp_block is not None and not (is_moe and hasattr(mtp_block, "layers")):
        groups.append(
            FSDPBlockGroup(
                blocks=(mtp_block,),
                recompute_block_indices=frozenset(),
                reshard_after_forward=default_reshard,
                prefetch=False,
            )
        )
        return tuple(groups)

    draft_spec: tuple[nn.ModuleList | Sequence[nn.Module], frozenset[int], int, bool] | None = None
    if mtp_block is not None and is_moe and hasattr(mtp_block, "layers"):
        mtp_layers = cast(nn.ModuleList, mtp_block.layers)
        mtp_ac = frozenset(range(len(mtp_layers))) if share_weights else stage_ac
        draft_spec = (mtp_layers, mtp_ac, 0, False)
    elif mtp is not None and len(mtp) > 0 and stages:
        draft_spec = (mtp, stage_ac, num_layers, False)
    elif stages:
        draft_spec = (tuple(stages), stage_ac, num_layers, True)
    if draft_spec is not None:
        draft_blocks, draft_ac, offset, replace = draft_spec
        groups.append(
            FSDPBlockGroup(
                blocks=draft_blocks,
                recompute_block_indices=draft_ac,
                reshard_after_forward=default_reshard,
                last_block_reshard_after_forward=False,
                prefetch=True,
                compile_ac_fullgraph_false=compile_ac,
                preserve_rng_state=preserve_rng,
                layer_idx_offset=offset,
                replace_in_parent=replace,
            )
        )
    return tuple(groups)


__all__ = [
    "FSDPBlockGroup",
    "FSDPShardPlan",
    "FSDPSharder",
    "ParallelTopology",
    "build_backbone_block_groups",
    "cast_trainable_params_to_fp32_preserving_ties",
    "iter_block_group_modules",
    "materialize_meta_preserving_ties",
    "ordered_moe_blocks",
    "reduce_replicated_grads",
]
