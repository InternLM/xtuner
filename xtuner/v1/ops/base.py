from __future__ import annotations

import importlib
import os
import sys
from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping
from collections.abc import Set as AbstractSet
from typing import Any, ClassVar, Literal, TypeVar

import torch
from pydantic import BaseModel as PydanticBaseModel
from pydantic import ConfigDict


_TRUTHY = frozenset({"true", "1", "yes", "on"})


def use_hf_oracle() -> bool:
    """Live oracle switch unifying `attn_imp`/`rms_norm` ('true') and
    `kda`/`gdn` ('1')."""
    return os.getenv("XTUNER_HF_IMPL", "").strip().lower() in _TRUTHY


def resolve_device_type(device: str | torch.device | None = None) -> str:
    """Normalize device specifier; `'auto'` / `None` defers to
    `xtuner.v1.utils.get_device()`."""
    if device is None or device == "auto":
        from xtuner.v1.utils.device import get_device

        return get_device()
    if isinstance(device, torch.device):
        return device.type
    return device.split(":", 1)[0]


class OptionalDep:
    """Lazy, import-safe wrapper isolating optional third-party extension
    imports inside leaf op files.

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
        """Testing hook to reset cached load state when mocking missing
        deps."""
        self._loaded = False
        self._module = None
        self._error = None


class OpBackend(ABC):
    """Minimal capability contract shared by every L1 (`xtuner/v1/ops/`) and L2
    (`model/<family>/ops/`) op."""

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
GroupGemmBackendName = Literal["auto", "torch", "triton", "cutlass", "adaptive_gemm", "deep_gemm", "npu"]
SparseMLABackendName = Literal["auto", "torch", "flash_mla", "flash_mla_cudnn", "cudnn_dsa", "tilelang"]
SparseIndexerBackendName = Literal[
    "auto", "torch", "tilelang", "triton", "deep_gemm_fp8", "cute_dsl", "tilelang_deepselect"
]
TopKSelectorBackendName = Literal["auto", "torch", "deep_select", "cute_dsl", "tilelang", "fast_topk"]
MHCBackendName = Literal["auto", "torch", "triton_post", "tile_kernels"]

_T = TypeVar("_T")

_OP_BACKEND_SCALAR_FIELDS = frozenset(
    {
        "attn",
        "rms_norm",
        "causal_conv1d",
        "moe_permute",
        "group_gemm",
        "sparse_mla",
        "sparse_indexer",
        "topk_selector",
        "mhc",
    }
)


class OpBackendConfig(PydanticBaseModel):
    """Tri-state (`None` = unspecified) Pydantic per-model / per-layer_type op
    backend selector."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    attn: AttnBackendName | None = None
    attn_by_layer_type: dict[str, AttnBackendName] | None = None
    rms_norm: RMSNormBackendName | None = None
    causal_conv1d: Conv1dBackendName | None = None
    moe_permute: MoEPermuteBackendName | None = None
    group_gemm: GroupGemmBackendName | None = None
    sparse_mla: SparseMLABackendName | None = None
    sparse_indexer: SparseIndexerBackendName | None = None
    topk_selector: TopKSelectorBackendName | None = None
    mhc: MHCBackendName | None = None

    def attn_for(self, layer_type: str | None) -> AttnBackendName | None:
        if layer_type is not None and self.attn_by_layer_type and layer_type in self.attn_by_layer_type:
            return self.attn_by_layer_type[layer_type]
        return self.attn


def merge_op_choice(
    *,
    op_override: _T | None = None,
    by_layer_type_choice: str | None = None,
    op_cfg_choice: str | None = None,
    module_local_choice: str | None = None,
    fallback: str = "auto",
) -> _T | str:
    """Four-tier static precedence: (1) op_override > (2) layer_type > (3) op_cfg > (4) module_local > fallback."""
    if op_override is not None:
        return op_override
    if by_layer_type_choice is not None:
        return by_layer_type_choice
    if op_cfg_choice is not None:
        return op_cfg_choice
    if module_local_choice is not None:
        return module_local_choice
    return fallback


def resolve_backend_choice(
    op_cfg: OpBackendConfig | None,
    field: str,
    *,
    op_override: Any = None,
    layer_type: str | None = None,
    module_local_choice: str | None = None,
    fallback: str = "auto",
) -> Any:
    """Resolve four-tier backend choice for an `OpBackendConfig` field
    (`'attn'` honors `attn_by_layer_type`)."""
    if field not in _OP_BACKEND_SCALAR_FIELDS:
        raise ValueError(
            f"Unknown OpBackendConfig backend field {field!r}; expected one of {sorted(_OP_BACKEND_SCALAR_FIELDS)}"
        )
    by_layer_type_choice: str | None = None
    op_cfg_choice: str | None = None
    if op_cfg is not None:
        if field == "attn":
            if layer_type is not None and op_cfg.attn_by_layer_type and layer_type in op_cfg.attn_by_layer_type:
                by_layer_type_choice = op_cfg.attn_by_layer_type[layer_type]
            op_cfg_choice = op_cfg.attn
        else:
            op_cfg_choice = getattr(op_cfg, field)
    return merge_op_choice(
        op_override=op_override,
        by_layer_type_choice=by_layer_type_choice,
        op_cfg_choice=op_cfg_choice,
        module_local_choice=module_local_choice,
        fallback=fallback,
    )


# 预留流式 get_tensor 伴生 scale 解量化协议以扩展 MXFP8/NVFP4；当前仅内置默认 FP8-128 解量化器
class WeightDequantizer(ABC):
    """Streaming checkpoint weight dequantizer contract shared by `model.core`
    and L1 quant backends."""

    name: str

    @abstractmethod
    def companion_keys(self, hf_key: str, present_keys: AbstractSet[str]) -> frozenset[str]: ...

    @abstractmethod
    def dequantize(
        self,
        hf_key: str,
        get_tensor: Callable[[str], torch.Tensor | None] | Mapping[str, torch.Tensor],
        *,
        device: torch.device | str = "cpu",
        out_dtype: torch.dtype | None = None,
    ) -> torch.Tensor: ...
