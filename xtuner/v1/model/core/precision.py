"""Zero-backpointer FP32 precision policy service (DEC-3)."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import replace
from typing import ClassVar, Protocol, runtime_checkable

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.fsdp import MixedPrecisionPolicy
from torch.distributed.tensor import DTensor, Replicate, distribute_tensor
from typing_extensions import Self

from xtuner.v1.model.core.runtime_compile import clean_checkpoint_fqn, unwrap_checkpoint


@runtime_checkable
class FSDPCastPolicyModule(Protocol):
    """Explicit class-level contract declaring whether FSDP2 may cast forward
    inputs."""

    fsdp_cast_forward_inputs: ClassVar[bool]


def _clean_runtime_name(name: str) -> str:
    return clean_checkpoint_fqn(name.replace("_orig_mod.", ""))


class PrecisionPolicy:
    """Zero-backpointer owner of one model instance's FP32 declarations.

    A module declares its own precision intent with the instance attributes ``fp32_param_names`` and
    ``fp32_buffer_names``, holding names relative to that module and independent of the HF checkpoint
    namespace. Call ``scan(root)`` or ``PrecisionPolicy.from_module(root)`` to validate and snapshot
    declarations into runtime names without storing a reverse reference to the owning model.

    Three kinds of declaration, each with its own FSDP and save semantics:

    - **fp32 params**: kept as world-wide ``Replicate`` outside FSDP's param groups. They need one
      explicit gradient reduction and are written back to the checkpoint as fp32.
    - **fp32 buffers**: only protected from dtype casts. They are neither sharded nor reduced, and are
      written back as fp32.
    - **fp32 units** (``pin_unit``): an existing FSDP unit that simply computes in fp32. Its weights
      are still sharded and are still saved as bf16.
    """

    def __init__(
        self,
        *,
        cast_forward_inputs: bool = True,
        default_mp_policy: MixedPrecisionPolicy | None = None,
    ) -> None:
        # 预留接缝：FP32 残差流扩展点（cast_forward_inputs=False 时关闭 FSDP2 自动前向输入强转，允许 FP32 残差流/pre_mix 跨层无损传递，由子层 RMSNorm 内部降回 BF16）
        self.cast_forward_inputs = cast_forward_inputs
        self._param_names: frozenset[str] = frozenset()
        self._buffer_names: frozenset[str] = frozenset()
        self._fp32_units: set[nn.Module] = set()
        self._default_mp_policy: MixedPrecisionPolicy | None = default_mp_policy

    @classmethod
    def from_module(
        cls,
        root: nn.Module,
        *,
        cast_forward_inputs: bool = True,
        default_mp_policy: MixedPrecisionPolicy | None = None,
    ) -> Self:
        """Build a ``PrecisionPolicy`` and scan ``root``'s owned module
        declarations."""
        return cls(
            cast_forward_inputs=cast_forward_inputs,
            default_mp_policy=default_mp_policy,
        ).scan(root)

    @staticmethod
    def iter_owned_modules(root: nn.Module) -> Iterable[tuple[str, nn.Module]]:
        """Yield ``(clean_path, unwrapped_module)`` owned by ``root``, stopping
        at nested ``BaseModel`` towers."""
        from xtuner.v1.model.core.base import BaseModel

        def walk(module: nn.Module, path: str) -> Iterable[tuple[str, nn.Module]]:
            raw = unwrap_checkpoint(module)
            clean_path = clean_checkpoint_fqn(path)
            yield clean_path, raw
            for name, child in raw.named_children():
                if isinstance(child, BaseModel):
                    continue
                yield from walk(child, f"{clean_path}.{name}" if clean_path else name)

        yield from walk(root, "")

    def scan(self, root: nn.Module) -> Self:
        """Scan and validate ``fp32_param_names`` / ``fp32_buffer_names``
        declared under ``root``."""
        actual_params: set[str] = set()
        actual_buffers: set[str] = set()
        declared_params: set[str] = set()
        declared_buffers: set[str] = set()
        for path, module in self.iter_owned_modules(root):
            prefix = f"{path}." if path else ""
            actual_params.update(
                _clean_runtime_name(prefix + name) for name, _ in module.named_parameters(recurse=False)
            )
            actual_buffers.update(
                _clean_runtime_name(prefix + name) for name, _ in module.named_buffers(recurse=False)
            )
            declared_params.update(
                _clean_runtime_name(prefix + name) for name in getattr(module, "fp32_param_names", ())
            )
            declared_buffers.update(
                _clean_runtime_name(prefix + name) for name in getattr(module, "fp32_buffer_names", ())
            )

        # Names are declared by hand, so a typo or a rename must fail fast instead of silently
        # leaving the tensor unpinned.
        if missing := declared_params - actual_params:
            raise ValueError(f"FP32 parameter declarations not found in the runtime model: {sorted(missing)}")
        if missing := declared_buffers - actual_buffers:
            raise ValueError(f"FP32 buffer declarations not found in the runtime model: {sorted(missing)}")

        self._param_names = frozenset(declared_params)
        self._buffer_names = frozenset(declared_buffers)
        return self

    @property
    def param_names(self) -> frozenset[str]:
        """Runtime names of the parameters that must stay in fp32 compute."""
        return self._param_names

    @property
    def buffer_names(self) -> frozenset[str]:
        """Runtime names of the buffers protected from dtype casts."""
        return self._buffer_names

    def keeps_buffer(self, name: str) -> bool:
        """Whether ``_to_device_dtype`` must preserve this buffer's dtype."""
        return _clean_runtime_name(name) in self._buffer_names

    def save_dtype(
        self,
        name: str,
        runtime_dtype: torch.dtype,
        *,
        is_buffer: bool,
        default_dtype: torch.dtype = torch.bfloat16,
    ) -> torch.dtype:
        """Checkpoint dtype for one runtime tensor."""
        clean = _clean_runtime_name(name)
        if is_buffer:
            return torch.float32 if clean in self._buffer_names else runtime_dtype
        return torch.float32 if clean in self._param_names else default_dtype

    def pin_unit(self, module: nn.Module) -> None:
        """Mark an existing FSDP unit to compute in fp32."""
        self._fp32_units.add(module)

    def set_default_mp_policy(self, mp_policy: MixedPrecisionPolicy) -> None:
        """Record the mixed precision shared by every unit that is not
        pinned."""
        self._default_mp_policy = mp_policy

    def mp_policy(
        self,
        module: nn.Module,
        *,
        cast_forward_inputs: bool | None = None,
    ) -> MixedPrecisionPolicy:
        """Mixed precision for one FSDP unit.

        Units declaring ``fsdp_cast_forward_inputs = False`` (or groups overriding
        ``cast_forward_inputs=False``) keep mixed-dtype forward inputs (e.g. FP32 RoPE / mHC pre_mix).
        """
        raw = unwrap_checkpoint(module)
        unit_cast_inputs = raw.fsdp_cast_forward_inputs if isinstance(raw, FSDPCastPolicyModule) else True
        group_cast_inputs = True if cast_forward_inputs is None else cast_forward_inputs
        effective_cast_inputs = self.cast_forward_inputs and unit_cast_inputs and group_cast_inputs
        if module in self._fp32_units or raw in self._fp32_units:
            return MixedPrecisionPolicy(
                param_dtype=torch.float32,
                reduce_dtype=torch.float32,
                cast_forward_inputs=effective_cast_inputs,
            )
        assert self._default_mp_policy is not None, (
            "fully_shard must call `precision.set_default_mp_policy` before sharding any unit."
        )
        if not effective_cast_inputs and self._default_mp_policy.cast_forward_inputs:
            return replace(self._default_mp_policy, cast_forward_inputs=False)
        return self._default_mp_policy

    def to_world_replicate(self, name: str, param: nn.Parameter, world_mesh: DeviceMesh) -> nn.Parameter:
        """Rebuild ``param`` as a world-wide ``Replicate`` DTensor (idempotent
        across layer/root shard passes)."""
        if isinstance(param, DTensor):
            if any(not isinstance(placement, Replicate) for placement in param.placements):
                raise ValueError(
                    f"FP32 parameter {name} has non-replicate placements {tuple(param.placements)} on "
                    f"mesh {param.device_mesh}; cannot rematerialize it as a world-wide replica "
                    f"without gathering shards."
                )
            if param.device_mesh == world_mesh:
                return param
            local = param.to_local().detach()
        else:
            local = param
        return nn.Parameter(
            distribute_tensor(local, world_mesh, [Replicate() for _ in range(world_mesh.ndim)]),
            requires_grad=param.requires_grad,
        )


def reduce_replicated_grads(
    params: Iterable[tuple[str, torch.Tensor]], *, accumulation_dtype: torch.dtype | None = None
) -> None:
    """Mean-reduce gradients that FSDP leaves unreduced across Replicate mesh
    dimensions."""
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
            group, replica_size = mesh.get_group(), mesh.size()
        else:
            assert mesh.mesh_dim_names is not None
            dim_names = tuple(mesh.mesh_dim_names[i] for i in replicate_dims)
            flat_mesh = mesh[dim_names]._flatten() if len(dim_names) > 1 else mesh[dim_names[0]]
            group, replica_size = flat_mesh.get_group(), flat_mesh.size()

        grad = param.grad.to_local() if isinstance(param.grad, DTensor) else param.grad
        if accumulation_dtype is not None and grad.dtype != accumulation_dtype:
            work = grad.to(accumulation_dtype)
            restore.append((grad, work))
            grad = work
        grad.div_(replica_size)
        grads_by_group.setdefault(group, []).append(grad)

    # Bucket coalesced all-reduces at 512 MiB: a single ~9.7 GiB coalescing manager holds
    # every replicated gradient at once and collides with the post-backward activation peak.
    max_bucket_bytes = 512 * 1024**2
    for group, grads in grads_by_group.items():
        bucket: list[torch.Tensor] = []
        bucket_bytes = 0
        for grad in grads:
            grad_bytes = grad.numel() * grad.element_size()
            if bucket and bucket_bytes + grad_bytes > max_bucket_bytes:
                with dist._coalescing_manager(group=group):
                    for bucketed in bucket:
                        dist.all_reduce(bucketed, dist.ReduceOp.SUM, group=group)
                bucket = []
                bucket_bytes = 0
            bucket.append(grad)
            bucket_bytes += grad_bytes
        if bucket:
            with dist._coalescing_manager(group=group):
                for bucketed in bucket:
                    dist.all_reduce(bucketed, dist.ReduceOp.SUM, group=group)
    for original, work in restore:
        original.copy_(work)


def cast_trainable_params_to_fp32_preserving_ties(
    root: nn.Module,
    *,
    ignored_params: Iterable[nn.Parameter] = (),
) -> None:
    """Cast trainable parameters to FP32 in place, preserving tied identity and
    skipping FP32 / ignored params."""
    ignored_ids = {id(p) for p in ignored_params}
    memo: dict[int, nn.Parameter] = {}
    for module in root.modules():
        for p_name, param in list(module.named_parameters(recurse=False)):
            if id(param) in ignored_ids:
                continue
            if param.requires_grad and param.dtype != torch.float32:
                if id(param) not in memo:
                    memo[id(param)] = nn.Parameter(param.to(dtype=torch.float32), requires_grad=True)
                setattr(module, p_name, memo[id(param)])


__all__ = [
    "FSDPCastPolicyModule",
    "PrecisionPolicy",
    "cast_trainable_params_to_fp32_preserving_ties",
    "reduce_replicated_grads",
]
