from __future__ import annotations

import importlib
import os
import sys
from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any, ClassVar, Literal

import torch


_TRUTHY = frozenset({"true", "1", "yes", "on"})


def use_hf_oracle() -> bool:
    """Live oracle switch unifying `attn_imp`/`rms_norm` ('true') and `kda`/`gdn` ('1')."""
    return os.getenv("XTUNER_HF_IMPL", "").strip().lower() in _TRUTHY


def resolve_device_type(device: str | torch.device | None = None) -> str:
    """Normalize device specifier; `'auto'` / `None` defers to `xtuner.v1.utils.get_device()`."""
    if device is None or device == "auto":
        from xtuner.v1.utils.device import get_device

        return get_device()
    if isinstance(device, torch.device):
        return device.type
    return device.split(":", 1)[0]


class OptionalDep:
    """Lazy, import-safe wrapper isolating optional third-party extension imports inside leaf op files.

    Dynamo / `torch.compile(fullgraph=True)` contract:
      - Cold `importlib.import_module` inside `fullgraph=True` fails on Dynamo skipping `_gcd_import`.
      - Once warmed (`self._loaded == True`), `is_available()` and `require()` trace cleanly without graph breaks.
    """

    __slots__ = ("module_name", "install_hint", "validator", "_loaded", "_module", "_error")

    def __init__(
        self,
        module_name: str,
        *,
        install_hint: str,
        validator: Callable[[Any], None] | None = None,
    ) -> None:
        self.module_name = module_name
        self.install_hint = install_hint
        self.validator = validator
        self._loaded = False
        self._module: Any = None
        self._error: BaseException | None = None

    def _try_load(self) -> None:
        if self._loaded:
            return
        # 已加载模块直接走 sys.modules 快路径（Dynamo 追踪期间同样安全）
        existing = sys.modules.get(self.module_name)
        if existing is not None:
            if self.validator is not None:
                try:
                    self.validator(existing)
                except Exception as exc:
                    self._loaded = True
                    self._module = None
                    self._error = exc
                    return
            self._loaded = True
            self._module = existing
            return
        if torch.compiler.is_compiling():
            raise RuntimeError(
                f"OptionalDep({self.module_name!r}) was accessed cold inside torch.compile(fullgraph=True). "
                "Resolve the op (e.g. `resolve_*_op(...)` or `op.require_available()`) outside compiled forward."
            )
        self._loaded = True
        try:
            mod = importlib.import_module(self.module_name)
            if self.validator is not None:
                self.validator(mod)
            self._module = mod
        except (ImportError, OSError, RuntimeError, AttributeError) as exc:
            self._error = exc
            self._module = None

    def is_available(self) -> bool:
        self._try_load()
        return self._module is not None

    def require(self) -> Any:
        self._try_load()
        if self._module is None:
            detail = f" ({self._error})" if self._error is not None else ""
            raise RuntimeError(
                f"Optional op dependency {self.module_name!r} is not available{detail}. "
                f"Install via: {self.install_hint}"
            ) from self._error
        return self._module

    def reset_cache(self) -> None:
        """Testing hook to reset cached load state when mocking missing deps."""
        self._loaded = False
        self._module = None
        self._error = None


class OpBackend(ABC):
    """Minimal capability contract shared by every L1 (`xtuner/v1/ops/`) and L2 (`model/<family>/ops/`) op."""

    name: str
    supports_fullgraph_compile: ClassVar[bool] = True
    is_non_differentiable_selection: ClassVar[bool] = False

    def is_available(self, device: str = "cuda") -> bool:
        return True

    def require_available(self, device: str = "cuda") -> None:
        if not self.is_available(device):
            raise RuntimeError(f"{type(self).__name__} ({self.name}) is not available on device={device!r}")

    def warmup(self) -> None:
        return None

    @abstractmethod
    def oracle_op(self) -> OpBackend: ...


AttnBackendName = Literal["auto", "torch", "flash_v2", "flash_v3", "flash_v4", "flex", "npu"]
RoPEStyleName = Literal["split_half", "partial_split_half", "interleaved", "inverse", "fope_sep_head"]
ActFnName = Literal[
    "swiglu",
    "clipped_swiglu",
    "clamped_swiglu",
    "clamped_swiglu_fp32",
    "relu2",
    "situ",
    "silu",
    "gelu",
    "gelu_pytorch_tanh",
]
RMSNormBackendName = Literal["auto", "torch", "zero_centered", "triton", "npu"]
Conv1dBackendName = Literal["auto", "torch", "fla_triton", "dao_cuda"]
MoEPermuteBackendName = Literal["auto", "torch", "cuda_grouped_gemm", "npu"]
GroupGemmBackendName = Literal["auto", "torch", "triton", "cutlass", "npu"]


@dataclass(frozen=True)
class OpBackendConfig:
    """Declarative per-model / per-layer_type op backend selector (YAML/CLI friendly)."""

    attn: AttnBackendName = "auto"
    attn_by_layer_type: Mapping[str, AttnBackendName] = field(default_factory=dict)
    rms_norm: RMSNormBackendName = "auto"
    causal_conv1d: Conv1dBackendName = "auto"
    moe_permute: MoEPermuteBackendName = "auto"
    group_gemm: GroupGemmBackendName = "auto"

    def attn_for(self, layer_type: str | None) -> AttnBackendName:
        if layer_type is None:
            return self.attn
        return self.attn_by_layer_type.get(layer_type, self.attn)
