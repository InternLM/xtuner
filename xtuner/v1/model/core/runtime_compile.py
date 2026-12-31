"""Activation checkpointing and zero-backpointer instance-scoped
``torch.compile`` runtime (F4/D4/D5)."""

from __future__ import annotations

import pydoc
import re
import types
from collections import deque
from collections.abc import Callable, Mapping
from contextvars import ContextVar
from functools import partial
from typing import TYPE_CHECKING, Any, cast

import torch
import torch.nn as nn
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
    CheckpointImpl,
    CheckpointWrapper,
    checkpoint_wrapper,
)
from torch.utils._pytree import TreeSpec, tree_flatten, tree_unflatten
from torch.utils.checkpoint import SAC_IGNORED_OPS, CheckpointPolicy, checkpoint, create_selective_checkpoint_contexts

from xtuner.v1.utils import get_device, get_logger, log_rank0
from xtuner.v1.utils.compile import maybe_compile, reset_all_maybe_compile
from xtuner.v1.utils.misc import FunctionEnum, get_function_type


if TYPE_CHECKING:
    from xtuner.v1.model.core.types import TorchCompileOption


logger = get_logger()
DEVICE = get_device()

_COMPILE_TARGET_MOE_BLOCK = "xtuner.v1.module.grouped_linear.moe_block.MoEBlock"

# 仅保留 pre-8A `17fcdf7e6` 已发布的单一编译目标别名；已删除/过渡路径必须 fail fast 抛 KeyError。
LEGACY_COMPILE_TARGET_ALIASES: dict[str, str] = {
    "xtuner.v1.module.decoder_layer.moe_decoder_layer.MoEBlock.forward": f"{_COMPILE_TARGET_MOE_BLOCK}.forward",
}

_COMPILED_METHOD_CACHE: dict[tuple[Callable[..., Any], tuple[Any, ...]], Callable[..., Any]] = {}

_LAYER_ATTN_SENSITIVE_METHODS = frozenset(
    {"forward", "_forward", "_forward_non_moe", "_before_mlp", "_pre_moe_forward"}
)


class ModuleCompiler:
    """Stateless, zero-backpointer compiler binding compiled methods per module
    instance (never mutating classes)."""

    LEGACY_COMPILE_TARGET_ALIASES = LEGACY_COMPILE_TARGET_ALIASES
    _COMPILED_METHOD_CACHE = _COMPILED_METHOD_CACHE

    @staticmethod
    def normalize_compile_cfg(
        compile_cfg: Mapping[Any, Any] | None,
    ) -> dict[str, TorchCompileOption]:
        """Canonicalize callable keys to dotted strings and options to plain
        dicts for JSON serialization."""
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
        """Resolve effective normalized compile targets from
        ``config.compile_cfg`` and ``default_compile_cfg``."""
        if not hasattr(config, "compile_cfg"):
            return {}
        custom_cfg = config.compile_cfg
        if custom_cfg is False:
            return {}
        if DEVICE == "npu":
            log_rank0.warning("torch.compile is not supported on NPU, disabling torch.compile.")
            return {}
        if custom_cfg is True or custom_cfg is None:
            return cls.normalize_compile_cfg(default_compile_cfg)
        return cls.normalize_compile_cfg(custom_cfg)

    def apply(self, root: nn.Module, compile_cfg: Mapping[Any, Any] | None) -> None:
        """Apply every target in ``compile_cfg`` onto matching module instances
        under ``root``."""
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
        """Bind a compiled version of ``func_name`` onto matching module
        instances under ``root``."""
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
        """Bind a cached ``fullgraph=False`` compiled ``forward`` on a
        ``CheckpointWrapper`` instance."""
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
    """Clear cached compiled methods and restore all enabled ``@maybe_compile``
    functions to their originals."""
    _COMPILED_METHOD_CACHE.clear()
    reset_all_maybe_compile()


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


# --- Activation Checkpointing Primitives ---


def unwrap_checkpoint(module: nn.Module) -> nn.Module:
    """Unwrap nested PyTorch ``CheckpointWrapper`` layers to the underlying
    module, or return ``module`` as-is."""
    while isinstance(module, CheckpointWrapper):
        module = module._checkpoint_wrapped_module
    return module


def clean_checkpoint_fqn(fqn: str) -> str:
    """Strip all PyTorch ``CheckpointWrapper`` internal segments from a
    module/parameter FQN."""
    return ".".join(part for part in fqn.split(".") if part != "_checkpoint_wrapped_module")


def is_checkpoint_replay() -> bool:
    """Return True while activation checkpoint (reentrant or selective) is
    replaying forward."""
    state = _CURRENT_ACTIVATION_CHECKPOINT.get()
    return state is not None and state[1]


class _ActivationCheckpointFrame:
    """Reusable outputs owned by one checkpoint invocation."""

    def __init__(self) -> None:
        self.outputs: dict[Callable[..., Any], deque[Any]] = {}

    def save(self, function: Callable[..., Any], output: Any) -> None:
        self.outputs.setdefault(function, deque()).append(output)

    def replay(self, function: Callable[..., Any]) -> Any:
        queue = self.outputs.get(function)
        if not queue:
            raise RuntimeError("Checkpoint replay has no matching reusable output from the original forward")
        return queue.popleft()

    def assert_consumed(self) -> None:
        if any(self.outputs.values()):
            raise RuntimeError("Checkpoint replay did not consume every reusable output from the original forward")


# The bool is true only while a checkpoint invocation is replaying.
_CURRENT_ACTIVATION_CHECKPOINT: ContextVar[tuple[_ActivationCheckpointFrame, bool] | None] = ContextVar(
    "xtuner_current_activation_checkpoint",
    default=None,
)


# True only while a reuse_during_recompute producer runs on the original forward (excluded from SAC policy/storage).
_IN_REUSE_PRODUCER: ContextVar[bool] = ContextVar("xtuner_in_reuse_producer", default=False)


@torch.compiler.disable(recursive=False)
def reuse_during_recompute(function: Callable[..., Any], /, *args: Any, **kwargs: Any) -> Any:
    """Run a no-grad callable once and reuse its output during checkpoint
    replay.

    Outside :func:`apply_activation_checkpointing`, this is a direct call. Inside a
    checkpoint invocation, the forward call runs under ``torch.no_grad()`` and calls to
    the same stable callable are matched in FIFO order during replay.
    """
    state = _CURRENT_ACTIVATION_CHECKPOINT.get()
    if state is None:
        return function(*args, **kwargs)

    frame, is_replay = state
    if is_replay:
        return frame.replay(function)

    # 非重入 SAC 前向开启 grad：no_grad 防中间量进入 _checkpoint_hook，标记供 policy_fn 跳过 SAC storage 与策略计数。
    token = _IN_REUSE_PRODUCER.set(True)
    try:
        with torch.no_grad():
            output = function(*args, **kwargs)
    finally:
        _IN_REUSE_PRODUCER.reset(token)

    flat_output, _ = tree_flatten(output)
    if any(isinstance(leaf, torch.Tensor) and leaf.requires_grad for leaf in flat_output):
        raise RuntimeError("reuse_during_recompute only supports Tensor outputs that do not require gradients")
    frame.save(function, output)
    return output


_SAC_OPS_INITIALIZED = False


def _ensure_fsdp_and_profiler_ops_sac_ignored() -> None:
    """Exclude FSDP2 unshard and PyTorch 2.13+ profiler ops from SAC op
    counting."""
    global _SAC_OPS_INITIALIZED
    if _SAC_OPS_INITIALIZED:
        return
    for dotted in (
        "fsdp.all_gather_copy_in.default",
        "fsdp.split_with_sizes_copy.default",
        "fsdp.chunk_cat.default",
        "fsdp.copy_.default",
        "c10d._allgather_base_.default",
        "aten.empty.memory_format",
        "aten.empty_like.default",
        "aten.view.default",
        "aten.split.Tensor",
        "aten.cat.out",
    ):
        obj: Any = torch.ops
        for part in dotted.split("."):
            obj = getattr(obj, part, None)
            if obj is None:
                break
        if obj is not None:
            SAC_IGNORED_OPS.add(obj)
    profiler_ns = getattr(torch.ops, "profiler", None)
    if profiler_ns is not None:
        for pkt_name in ("_record_function_enter", "_record_function_enter_new", "_record_function_exit"):
            pkt = getattr(profiler_ns, pkt_name, None)
            if pkt is not None:
                for overload in pkt.overloads():
                    SAC_IGNORED_OPS.add(getattr(pkt, overload))
    _SAC_OPS_INITIALIZED = True


def apply_activation_checkpointing(
    module: nn.Module,
    *,
    preserve_rng_state: bool = True,
    policy_fn: Callable[..., Any] | None = None,
) -> nn.Module:
    """Wrap ``module`` in reentrant AC (default) or PyTorch Selective AC
    (``policy_fn``)."""
    # 预留 policy_fn 接缝：支持未来对可微算子启用 PyTorch Selective AC（use_reentrant=False）；默认 None 走现网重入式 AC
    module_has_trainable_parameters = any(parameter.requires_grad for parameter in module.parameters())

    if policy_fn is not None:
        _ensure_fsdp_and_profiler_ops_sac_ignored()

        def selective_policy_fn(ctx: Any, op: Any, *args: Any, **kwargs: Any) -> Any:
            # producer 算子仅首次前向执行：固定 MUST_RECOMPUTE 且不调用用户策略，避免回放错弹 storage 或推进策略状态。
            if _IN_REUSE_PRODUCER.get():
                return CheckpointPolicy.MUST_RECOMPUTE
            return policy_fn(ctx, op, *args, **kwargs)

        def selective_checkpoint_fn(function: Callable[..., Any], /, *args: Any, **kwargs: Any) -> Any:
            flat_inputs, input_spec = tree_flatten((args, kwargs))
            output_spec: TreeSpec | None = None
            frame = _ActivationCheckpointFrame()

            def flat_call(*replayed_inputs: Any) -> tuple[Any, ...]:
                nonlocal output_spec
                replayed_args, replayed_kwargs = tree_unflatten(list(replayed_inputs), input_spec)
                # 非重入 SAC 前向在 grad enabled 下执行，首次调用后 output_spec 非空即为重算回放。
                is_replay = output_spec is not None
                token = _CURRENT_ACTIVATION_CHECKPOINT.set((frame, is_replay))
                try:
                    output = function(*replayed_args, **replayed_kwargs)
                finally:
                    _CURRENT_ACTIVATION_CHECKPOINT.reset(token)

                flat_outputs, current_spec = tree_flatten(output)
                if output_spec is None:
                    output_spec = current_spec
                elif current_spec != output_spec:
                    raise RuntimeError("Checkpoint replay returned a different output PyTree structure")
                if is_replay:
                    frame.assert_consumed()
                return tuple(flat_outputs)

            flat_outputs = checkpoint(
                flat_call,
                *flat_inputs,
                use_reentrant=False,
                # 关闭 early_stop，确保重算跑完整个 function 并执行上方 PyTree 与 frame.assert_consumed 校验。
                early_stop=False,
                preserve_rng_state=preserve_rng_state,
                context_fn=partial(create_selective_checkpoint_contexts, selective_policy_fn),
            )
            assert output_spec is not None, "XTuner internal error: checkpoint did not run the function"
            if not isinstance(flat_outputs, tuple):
                flat_outputs = (flat_outputs,)
            return tree_unflatten(list(flat_outputs), output_spec)

        return checkpoint_wrapper(
            module,
            checkpoint_impl=CheckpointImpl.NO_REENTRANT,
            checkpoint_fn=selective_checkpoint_fn,
        )

    def checkpoint_fn(function: Callable[..., Any], /, *args: Any, **kwargs: Any) -> Any:
        return _checkpoint_pytree(
            function,
            call_args=args,
            call_kwargs=kwargs,
            preserve_rng_state=preserve_rng_state,
            module_has_trainable_parameters=module_has_trainable_parameters,
        )

    # FSDP must wrap this checkpoint boundary. Its output hook then unshards
    # parameters before replay; wrapping FSDP itself would replay an FSDP forward.
    return checkpoint_wrapper(
        module,
        checkpoint_impl=CheckpointImpl.REENTRANT,
        checkpoint_fn=checkpoint_fn,
    )


@torch.compiler.disable(recursive=False)
def _checkpoint_pytree(
    function: Callable[..., Any],
    /,
    *,
    call_args: tuple[Any, ...],
    call_kwargs: dict[str, Any],
    preserve_rng_state: bool,
    module_has_trainable_parameters: bool,
) -> Any:
    """Adapt a structured module call to reentrant checkpoint's flat
    boundary."""
    flat_inputs, input_spec = tree_flatten((call_args, call_kwargs))
    has_grad_input = any(isinstance(value, torch.Tensor) and value.requires_grad for value in flat_inputs)
    checkpoint_inputs = flat_inputs
    needs_grad_entry = not has_grad_input and module_has_trainable_parameters
    if needs_grad_entry:
        # MTP can detach every model input while keeping trainable parameters. The empty leaf
        # preserves its replay entry, but frozen modules must remain detached and skip replay.
        first_tensor = next(value for value in flat_inputs if isinstance(value, torch.Tensor))
        checkpoint_entry = torch.empty(0, device=first_tensor.device, requires_grad=True)
        checkpoint_inputs = [checkpoint_entry, *flat_inputs]
    output_spec: TreeSpec | None = None
    frame = _ActivationCheckpointFrame()

    @torch.compiler.disable(recursive=False)
    def call_with_original_signature(*replayed_inputs: Any) -> tuple[Any, ...]:
        nonlocal output_spec
        if needs_grad_entry:
            replayed_inputs = replayed_inputs[1:]
        replayed_args, replayed_kwargs = tree_unflatten(list(replayed_inputs), input_spec)
        is_replay = torch.is_grad_enabled()
        token = _CURRENT_ACTIVATION_CHECKPOINT.set((frame, is_replay))
        try:
            output = function(*replayed_args, **replayed_kwargs)
        finally:
            _CURRENT_ACTIVATION_CHECKPOINT.reset(token)

        flat_outputs, current_output_spec = tree_flatten(output)
        if output_spec is None:
            output_spec = current_output_spec
        elif current_output_spec != output_spec:
            raise RuntimeError("Checkpoint replay returned a different output PyTree structure")
        if is_replay:
            frame.assert_consumed()
        return tuple(flat_outputs)

    flat_outputs = checkpoint(
        call_with_original_signature,
        *checkpoint_inputs,
        use_reentrant=True,
        preserve_rng_state=preserve_rng_state,
    )
    assert output_spec is not None, "XTuner internal error: checkpoint did not run the function"
    if not isinstance(flat_outputs, tuple):
        flat_outputs = (flat_outputs,)
    return tree_unflatten(list(flat_outputs), output_spec)


__all__ = [
    "LEGACY_COMPILE_TARGET_ALIASES",
    "ModuleCompiler",
    "apply_activation_checkpointing",
    "clean_checkpoint_fqn",
    "clear_compiled_method_cache",
    "is_checkpoint_replay",
    "reuse_during_recompute",
    "unwrap_checkpoint",
]
