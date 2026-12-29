"""FP32 precision policy service extracted from ``xtuner.v1.model.base``."""

from collections.abc import Iterable
from dataclasses import replace
from typing import TYPE_CHECKING, Any, ClassVar, Protocol, runtime_checkable

import torch
import torch.nn as nn
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.fsdp import MixedPrecisionPolicy
from torch.distributed.tensor import DTensor, Replicate, distribute_tensor

from xtuner.v1.model_core.checkpointing import clean_checkpoint_fqn, unwrap_checkpoint


if TYPE_CHECKING:
    from xtuner.v1.model_core.base import BaseModel


@runtime_checkable
class FSDPCastPolicyModule(Protocol):
    """Explicit class-level contract declaring whether FSDP2 may cast forward inputs."""

    fsdp_cast_forward_inputs: ClassVar[bool]


class PrecisionPolicy:
    """Single owner of one model instance's FP32 declarations.

    A module declares its own precision intent with the instance attributes ``fp32_param_names`` and
    ``fp32_buffer_names``, holding names relative to that module and independent of the HF checkpoint
    namespace. Declarations are resolved into runtime names on first query and cached, because
    ``fully_shard`` rebuilds every ``Parameter`` (fp32 master, DTensor, float8 padding) while the
    runtime names stay stable.

    Three kinds of declaration, each with its own FSDP and save semantics:

    - **fp32 params**: kept as world-wide ``Replicate`` outside FSDP's param groups. They need one
      explicit gradient reduction and are written back to the checkpoint as fp32.
    - **fp32 buffers**: only protected from dtype casts. They are neither sharded nor reduced, and are
      written back as fp32.
    - **fp32 units** (``pin_unit``): an existing FSDP unit that simply computes in fp32. Its weights
      are still sharded and are still saved as bf16.

    Args:
        model (BaseModel): The model instance that owns this policy.
    """

    def __init__(self, model: "BaseModel[Any]", *, cast_forward_inputs: bool = True) -> None:
        self._model = model
        # 预留接缝：FP32 残差流扩展点（cast_forward_inputs=False 时关闭 FSDP2 自动前向输入强转，允许 FP32 残差流/pre_mix 跨层无损传递，由子层 RMSNorm 内部降回 BF16）
        self.cast_forward_inputs = cast_forward_inputs
        self._resolved = False
        self._param_names: frozenset[str] = frozenset()
        self._buffer_names: frozenset[str] = frozenset()
        self._fp32_units: set[nn.Module] = set()
        self._default_mp_policy: MixedPrecisionPolicy | None = None

    @property
    def param_names(self) -> frozenset[str]:
        """Runtime names of the parameters that must stay in fp32 compute."""
        self._resolve()
        return self._param_names

    def keeps_buffer(self, name: str) -> bool:
        """Whether ``_to_device_dtype`` must preserve this buffer's dtype.

        Args:
            name (str): Runtime buffer name.

        Returns:
            bool: ``True`` when the buffer is declared as an fp32 buffer.
        """
        self._resolve()
        return clean_checkpoint_fqn(name) in self._buffer_names

    def save_dtype(
        self,
        name: str,
        runtime_dtype: torch.dtype,
        *,
        is_buffer: bool,
        default_dtype: torch.dtype = torch.bfloat16,
    ) -> torch.dtype:
        """Checkpoint dtype for one runtime tensor.

        Args:
            name (str): Runtime parameter or buffer name.
            runtime_dtype (torch.dtype): The dtype the tensor currently holds.
            is_buffer (bool): Whether ``name`` refers to a buffer.

        Returns:
            torch.dtype: The dtype to write into the HF checkpoint.
        """
        self._resolve()
        if is_buffer:
            return torch.float32 if clean_checkpoint_fqn(name) in self._buffer_names else runtime_dtype
        return torch.float32 if clean_checkpoint_fqn(name) in self.param_names else default_dtype

    def pin_unit(self, module: nn.Module) -> None:
        """Mark an existing FSDP unit to compute in fp32.

        Args:
            module (nn.Module): An ``nn.Module`` that ``fully_shard`` is later called on.
        """
        self._fp32_units.add(module)

    def set_default_mp_policy(self, mp_policy: MixedPrecisionPolicy) -> None:
        """Record the mixed precision shared by every unit that is not pinned.

        Args:
            mp_policy (MixedPrecisionPolicy): The model-wide policy built by ``fully_shard``.
        """
        self._default_mp_policy = mp_policy

    def mp_policy(self, module: nn.Module) -> MixedPrecisionPolicy:
        """Mixed precision for one FSDP unit.

        Args:
            module (nn.Module): The FSDP unit about to be sharded.

        Returns:
            MixedPrecisionPolicy: fp32 in/out for a pinned unit, the model-wide policy otherwise.
                Units with ``fsdp_cast_forward_inputs=False`` keep mixed-dtype forward inputs.
        """
        raw = unwrap_checkpoint(module)
        unit_cast_inputs = raw.fsdp_cast_forward_inputs if isinstance(raw, FSDPCastPolicyModule) else True
        effective_cast_inputs = self.cast_forward_inputs and unit_cast_inputs
        if module in self._fp32_units or raw in self._fp32_units:
            return MixedPrecisionPolicy(
                param_dtype=torch.float32,
                reduce_dtype=torch.float32,
                cast_forward_inputs=effective_cast_inputs,
            )
        assert self._default_mp_policy is not None, (
            f"{type(self._model).__name__}.fully_shard must call `precision.set_default_mp_policy` "
            "before sharding any unit."
        )
        if not effective_cast_inputs:
            return replace(self._default_mp_policy, cast_forward_inputs=False)
        return self._default_mp_policy

    def to_world_replicate(self, name: str, param: nn.Parameter, world_mesh: DeviceMesh) -> nn.Parameter:
        """Rebuild ``param`` as a world-wide ``Replicate`` DTensor.

        Idempotent: a parameter that already matches is returned unchanged, which keeps its identity
        across MoE's layer-then-root ``fully_shard`` calls.

        Args:
            name (str): Runtime parameter name, used in error messages.
            param (nn.Parameter): The parameter as currently registered.
            world_mesh (DeviceMesh): The mesh covering every training replica.

        Returns:
            nn.Parameter: ``param`` itself when it is already world-wide ``Replicate``, otherwise a rebuilt
            parameter.
        """
        if isinstance(param, DTensor):
            if any(not isinstance(placement, Replicate) for placement in param.placements):
                # Gathering shards is outside this path's responsibility.
                raise ValueError(
                    f"FP32 parameter {name} has non-replicate placements {tuple(param.placements)} on "
                    f"mesh {param.device_mesh}; cannot rematerialize it as a world-wide replica "
                    f"without gathering shards."
                )
            if param.device_mesh == world_mesh:
                # MoE shards every layer and then the root; keep the parameter identity on the second pass.
                return param
            # A fully replicated sub-mesh already holds the full value on every rank: never gather.
            local = param.to_local().detach()
        else:
            local = param
        return nn.Parameter(
            distribute_tensor(local, world_mesh, [Replicate() for _ in range(world_mesh.ndim)]),
            requires_grad=param.requires_grad,
        )

    def _resolve(self) -> None:
        if self._resolved:
            return
        clean = self._model._clean_param_name
        actual_params: set[str] = set()
        actual_buffers: set[str] = set()
        declared_params: set[str] = set()
        declared_buffers: set[str] = set()
        for path, module in self._iter_owned_modules():
            prefix = f"{path}." if path else ""
            actual_params.update(clean(prefix + name) for name, _ in module.named_parameters(recurse=False))
            actual_buffers.update(clean(prefix + name) for name, _ in module.named_buffers(recurse=False))
            declared_params.update(clean(prefix + name) for name in getattr(module, "fp32_param_names", ()))
            declared_buffers.update(clean(prefix + name) for name in getattr(module, "fp32_buffer_names", ()))

        # Names are declared by hand, so a typo or a rename must fail on first use instead of silently
        # leaving the tensor unpinned.
        if missing := declared_params - actual_params:
            raise ValueError(f"FP32 parameter declarations not found in the runtime model: {sorted(missing)}")
        if missing := declared_buffers - actual_buffers:
            raise ValueError(f"FP32 buffer declarations not found in the runtime model: {sorted(missing)}")

        self._param_names = frozenset(declared_params)
        self._buffer_names = frozenset(declared_buffers)
        self._resolved = True

    def _iter_owned_modules(self) -> Iterable[tuple[str, nn.Module]]:
        from xtuner.v1.model_core.base import BaseModel

        def walk(module: nn.Module, path: str) -> Iterable[tuple[str, nn.Module]]:
            raw = unwrap_checkpoint(module)
            path = clean_checkpoint_fqn(path)
            yield path, raw
            for name, child in raw.named_children():
                if isinstance(child, BaseModel):
                    continue
                yield from walk(child, f"{path}.{name}" if path else name)

        yield from walk(self._model, "")
