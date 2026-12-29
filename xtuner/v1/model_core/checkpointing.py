"""Activation checkpointing entry points."""

from collections import deque
from contextvars import ContextVar
from functools import partial
from typing import Any, Callable

import torch
import torch.nn as nn
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
    CheckpointImpl,
    CheckpointWrapper,
    checkpoint_wrapper,
)
from torch.utils._pytree import TreeSpec, tree_flatten, tree_unflatten
from torch.utils.checkpoint import SAC_IGNORED_OPS, checkpoint, create_selective_checkpoint_contexts


__all__ = [
    "apply_activation_checkpointing",
    "is_checkpoint_replay",
    "reuse_during_recompute",
    "unwrap_checkpoint",
    "clean_checkpoint_fqn",
]


def unwrap_checkpoint(module: nn.Module) -> nn.Module:
    """Unwrap nested PyTorch ``CheckpointWrapper`` layers to the underlying module, or return ``module`` as-is."""
    while isinstance(module, CheckpointWrapper):
        module = module._checkpoint_wrapped_module
    return module


def clean_checkpoint_fqn(fqn: str) -> str:
    """Strip all PyTorch ``CheckpointWrapper`` internal segments from a module/parameter FQN."""
    return ".".join(part for part in fqn.split(".") if part != "_checkpoint_wrapped_module")


def is_checkpoint_replay() -> bool:
    """Return True while reentrant activation checkpoint is replaying
    forward."""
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


# The bool is true only while a reentrant checkpoint invocation is replaying.
_CURRENT_ACTIVATION_CHECKPOINT: ContextVar[tuple[_ActivationCheckpointFrame, bool] | None] = ContextVar(
    "xtuner_current_activation_checkpoint",
    default=None,
)


@torch.compiler.disable(recursive=False)
def reuse_during_recompute(function: Callable[..., Any], /, *args: Any, **kwargs: Any) -> Any:
    """Run a no-grad callable once and reuse its output during checkpoint
    replay.

    Outside :func:`apply_activation_checkpointing`, this is a direct call. Inside a
    checkpoint invocation, calls to the same stable callable are matched in FIFO order.
    """
    state = _CURRENT_ACTIVATION_CHECKPOINT.get()
    if state is None:
        return function(*args, **kwargs)

    frame, is_replay = state
    if is_replay:
        return frame.replay(function)

    output = function(*args, **kwargs)
    flat_output, _ = tree_flatten(output)
    if any(isinstance(leaf, torch.Tensor) and leaf.requires_grad for leaf in flat_output):
        raise RuntimeError("reuse_during_recompute only supports Tensor outputs that do not require gradients")
    frame.save(function, output)
    return output


_SAC_OPS_INITIALIZED = False


def _ensure_fsdp_and_profiler_ops_sac_ignored() -> None:
    """Exclude FSDP2 unshard and PyTorch 2.13+ profiler ops from SAC op counting."""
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
    """Wrap ``module`` in reentrant AC (default) or PyTorch Selective AC (``policy_fn``)."""
    # 预留 policy_fn 接缝：支持未来对可微算子启用 PyTorch Selective AC（use_reentrant=False）；默认 None 走现网重入式 AC
    module_has_trainable_parameters = any(parameter.requires_grad for parameter in module.parameters())

    if policy_fn is not None:
        _ensure_fsdp_and_profiler_ops_sac_ignored()

        def selective_checkpoint_fn(function: Callable[..., Any], /, *args: Any, **kwargs: Any) -> Any:
            flat_inputs, input_spec = tree_flatten((args, kwargs))
            output_spec: TreeSpec | None = None

            def flat_call(*replayed_inputs: Any) -> tuple[Any, ...]:
                nonlocal output_spec
                replayed_args, replayed_kwargs = tree_unflatten(list(replayed_inputs), input_spec)
                flat_outputs, current_spec = tree_flatten(function(*replayed_args, **replayed_kwargs))
                if output_spec is None:
                    output_spec = current_spec
                elif current_spec != output_spec:
                    raise RuntimeError("Checkpoint replay returned a different output PyTree structure")
                return tuple(flat_outputs)

            flat_outputs = checkpoint(
                flat_call,
                *flat_inputs,
                use_reentrant=False,
                preserve_rng_state=preserve_rng_state,
                context_fn=partial(create_selective_checkpoint_contexts, policy_fn),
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
