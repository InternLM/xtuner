"""Zero-backpointer instance-scoped ``torch.compile`` resolver supporting method symbols and path aliases (F4/D4/D5)."""

from __future__ import annotations

import pydoc
import re
import types
from collections.abc import Callable, Iterable, Mapping
from typing import TYPE_CHECKING, Any, cast

import torch
import torch.nn as nn
from pydantic import BaseModel as PydanticBaseModel
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import CheckpointWrapper

from xtuner.v1.model_core.checkpointing import unwrap_checkpoint
from xtuner.v1.utils import get_device, get_logger, log_rank0
from xtuner.v1.utils.compile import maybe_compile
from xtuner.v1.utils.misc import FunctionEnum, get_function_type


if TYPE_CHECKING:
    from xtuner.v1.model_core.types import TorchCompileOption


logger = get_logger()
DEVICE = get_device()

_COMPILE_TARGET_MOE_BLOCK = "xtuner.v1.module_core.grouped_linear.moe_block.MoEBlock"

# 仅保留 pre-8A `17fcdf7e6` 已发布的单一编译目标别名；已删除/过渡路径必须 fail fast 抛 KeyError。
LEGACY_COMPILE_TARGET_ALIASES: dict[str, str] = {
    "xtuner.v1.module.decoder_layer.moe_decoder_layer.MoEBlock.forward": f"{_COMPILE_TARGET_MOE_BLOCK}.forward",
}

_COMPILED_METHOD_CACHE: dict[tuple[Callable[..., Any], tuple[Any, ...]], Callable[..., Any]] = {}

_LAYER_ATTN_SENSITIVE_METHODS = frozenset(
    {"forward", "_forward", "_forward_non_moe", "_before_mlp", "_pre_moe_forward"}
)


class ModuleCompiler:
    """Stateless, zero-backpointer compiler binding compiled methods per module instance (never mutating classes)."""

    LEGACY_COMPILE_TARGET_ALIASES = LEGACY_COMPILE_TARGET_ALIASES
    _COMPILED_METHOD_CACHE = _COMPILED_METHOD_CACHE

    @staticmethod
    def normalize_compile_cfg(
        compile_cfg: Mapping[Any, Any] | None,
    ) -> dict[str, TorchCompileOption]:
        """Canonicalize callable keys to dotted strings and options to plain dicts for JSON serialization."""
        if not compile_cfg:
            return {}
        normalized: dict[str, TorchCompileOption] = {}
        for target, opt in compile_cfg.items():
            normalized[_canonical_key(target)] = (
                cast("TorchCompileOption", dict(opt)) if opt is not None else cast("TorchCompileOption", {})
            )
        return normalized

    @classmethod
    def resolve(
        cls,
        config: Any,
        default_compile_cfg: Mapping[Any, Any] | None = None,
    ) -> dict[str, TorchCompileOption]:
        """Resolve effective normalized compile targets from ``config.compile_cfg`` and ``default_compile_cfg``."""
        if not hasattr(config, "compile_cfg"):
            return {}
        custom_cfg = config.compile_cfg
        if custom_cfg is False:
            cls.disable_compile_cfg(config)
            return {}
        if DEVICE == "npu":
            log_rank0.warning("torch.compile is not supported on NPU, disabling torch.compile.")
            cls.disable_compile_cfg(config)
            return {}
        if custom_cfg is True or custom_cfg is None:
            return cls.normalize_compile_cfg(default_compile_cfg)
        return cls.normalize_compile_cfg(custom_cfg)

    @classmethod
    def disable_compile_cfg(cls, obj: Any) -> None:
        """Recursively set ``compile_cfg = False`` across nested Pydantic configs, mappings, and sequences."""
        if isinstance(obj, PydanticBaseModel) and hasattr(obj, "compile_cfg"):
            setattr(obj, "compile_cfg", False)
            for field_name in obj.__class__.model_fields:
                cls.disable_compile_cfg(getattr(obj, field_name))
        elif isinstance(obj, Mapping):
            for value in obj.values():
                cls.disable_compile_cfg(value)
        elif isinstance(obj, Iterable) and not isinstance(obj, (str, bytes)):
            for item in obj:
                cls.disable_compile_cfg(item)

    def apply(self, root: nn.Module, compile_cfg: Mapping[Any, Any] | None) -> None:
        """Apply every target in ``compile_cfg`` onto matching module instances under ``root``."""
        if compile_cfg and DEVICE == "npu":
            log_rank0.warning("torch.compile is not supported on NPU, disabling torch.compile.")
            return
        if compile_cfg:
            torch._dynamo.config.cache_size_limit = 256
        for target, option in (compile_cfg or {}).items():
            self.compile_overwrite(root, target, option)

    def compile_overwrite(
        self,
        root: nn.Module,
        func_name: str | Callable[..., Any],
        compile_options: Mapping[str, Any] | None = None,
    ) -> None:
        """Bind a compiled version of ``func_name`` onto matching module instances under ``root``."""
        located = self._locate_string_target(root, func_name) if isinstance(func_name, str) else func_name
        if located is None:
            raise KeyError(f"Compiling Error! Cannot locate the function: {func_name}")

        opt: dict[str, Any] = dict(compile_options) if compile_options is not None else {}
        if isinstance(located, maybe_compile):
            located.enable_compile(**opt)
        else:
            if not isinstance(located, types.FunctionType):
                raise ValueError(f"Compiling config error! {func_name} is not a function or method: {type(located)}")
            function_type = get_function_type(located)
            if function_type is FunctionEnum.TOP_LEVEL_FUNCTION:
                raise ValueError(
                    f"Compiling config error! {func_name} is a `TOP LEVEL FUNCTION`, it must be wrapped with "
                    "`@maybe_compile` decorator to enable `torch.compile`."
                )
            if function_type is FunctionEnum.LOCAL_FUNCTION:
                raise ValueError(
                    f"Compiling config error! {func_name} is a local function, which is not supported yet."
                )

            method_name = located.__name__
            seen: set[int] = set()
            for mod in root.modules():
                raw_mod = unwrap_checkpoint(mod)
                if id(raw_mod) in seen:
                    continue
                seen.add(id(raw_mod))
                if getattr(type(raw_mod), method_name, None) is not located:
                    continue

                eff_opt = opt
                if opt.get("fullgraph") and method_name in _LAYER_ATTN_SENSITIVE_METHODS:
                    if not _subtree_supports_fullgraph(raw_mod):
                        # 层内子模块声明 supports_fullgraph_compile=False（如 GDN/KDA）时，仅对该层实例降级 fullgraph=False
                        eff_opt = {**opt, "fullgraph": False}
                compiled_unbound = _get_compiled_method(located, eff_opt)
                existing = raw_mod.__dict__.get(method_name)
                if not (
                    isinstance(existing, types.MethodType)
                    and existing.__func__ is compiled_unbound
                    and existing.__self__ is raw_mod
                ):
                    setattr(raw_mod, method_name, types.MethodType(compiled_unbound, raw_mod))

        logger.debug(f"Enabling torch.compile for function {func_name} with options: {opt}")

    @staticmethod
    def wrap_checkpoint_wrapper_for_compile(layer: nn.Module, compile_cfg: Any = None) -> nn.Module:
        """Bind a cached ``fullgraph=False`` compiled ``forward`` on a ``CheckpointWrapper`` instance."""
        if compile_cfg and isinstance(layer, CheckpointWrapper):
            compiled_fwd = _get_compiled_method(type(layer).forward, {"fullgraph": False})
            existing = layer.__dict__.get("forward")
            if not (isinstance(existing, types.MethodType) and existing.__func__ is compiled_fwd):
                layer.forward = types.MethodType(compiled_fwd, layer)  # type: ignore[method-assign]
        return layer

    @staticmethod
    def _normalize_cls_paths(cls_path: str) -> set[str]:
        # 兼容旧 model.{compose,dense,moe}.<family>.modeling_* 到扁平 model.<family>.{vision,projector} 路径迁移
        flat = re.sub(r"^xtuner\.v1\.model\.(?:compose|dense|moe)\.", "xtuner.v1.model.", cls_path)
        variants = {cls_path, flat}
        for base in (cls_path, flat):
            variants.add(base.replace(".modeling_vision", ".vision"))
            variants.add(base.replace(".modeling_projector", ".projector"))
        return variants

    def _locate_string_target(self, root: nn.Module, target: str) -> Any:
        canonical = _canonical_key(target)
        located = pydoc.locate(canonical)
        if located is not None:
            return located
        cls_path, sep, method_name = canonical.rpartition(".")
        if not sep or not cls_path or not method_name:
            return None
        wanted_cls_paths = self._normalize_cls_paths(cls_path)
        for mod in root.modules():
            cls_obj = type(unwrap_checkpoint(mod))
            paths = {
                f"{cls_obj.__module__}.{cls_obj.__qualname__}",
                f"{cls_obj.__module__}.{cls_obj.__name__}",
            }
            norm_mod_paths = set().union(*(self._normalize_cls_paths(p) for p in paths))
            if wanted_cls_paths & (paths | norm_mod_paths) and hasattr(cls_obj, method_name):
                return getattr(cls_obj, method_name)
        return None


def clear_compiled_method_cache() -> None:
    """Clear the per-class compiled method cache (used by tests to isolate torch.compile hooks)."""
    _COMPILED_METHOD_CACHE.clear()


def _callable_dotted_name(fn: Any) -> str:
    raw = getattr(fn, "origin_func", fn)
    module = getattr(raw, "__module__", None)
    qualname = getattr(raw, "__qualname__", None) or getattr(raw, "__name__", None)
    if not module or not qualname or "<locals>" in qualname:
        raise KeyError(f"Compile target callable {fn!r} has no importable module-level dotted name")
    return f"{module}.{qualname}"


def _canonical_key(target: str | Callable[..., Any]) -> str:
    if isinstance(target, str):
        key = target
        for _ in range(8):
            nxt = LEGACY_COMPILE_TARGET_ALIASES.get(key)
            if nxt is None or nxt == key:
                break
            key = nxt
        return key
    return _callable_dotted_name(target)


def _freeze_compile_opt(opt: Mapping[str, Any]) -> tuple[Any, ...]:
    options = opt.get("options")
    frozen_options = tuple(sorted(options.items())) if isinstance(options, Mapping) else options
    return (bool(opt.get("fullgraph", False)), opt.get("dynamic"), opt.get("mode"), frozen_options)


def _subtree_supports_fullgraph(mod: nn.Module) -> bool:
    for sub in mod.modules():
        if getattr(sub, "supports_fullgraph_compile", True) is False:
            return False
    return True


def _get_compiled_method(unbound_fn: Callable[..., Any], opt: Mapping[str, Any]) -> Callable[..., Any]:
    key = (unbound_fn, _freeze_compile_opt(opt))
    compiled = _COMPILED_METHOD_CACHE.get(key)
    if compiled is None:
        compiled = torch.compile(unbound_fn, **dict(opt))
        _COMPILED_METHOD_CACHE[key] = compiled
    return compiled


__all__ = [
    "LEGACY_COMPILE_TARGET_ALIASES",
    "ModuleCompiler",
    "clear_compiled_method_cache",
]
