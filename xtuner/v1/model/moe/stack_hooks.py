# Copyright (c) OpenMMLab. All rights reserved.
"""Cross-layer ``StackHooks`` protocol (ADR-0003).

Separates non-differentiable **Static Stack Meta** (``MetaT``: plain ``__slots__`` class, never a
``@dataclass`` / PyTree node) from tensor-only **Dynamic Carry** (``CarryT``: ``NamedTuple`` of tensors
so reentrant activation checkpointing keeps autograd edges across layers).
"""

from collections.abc import Sequence
from typing import Any, Generic, TypeVar

import torch

from xtuner.v1.data_proto import SequenceContext
from xtuner.v1.module.decoder_layer.moe_ffn import LayerForwardOutput


MetaT = TypeVar("MetaT")
CarryT = TypeVar("CarryT")


class StackHooks(Generic[MetaT, CarryT]):
    """Declarative cross-layer dataflow hooks driven by the ``MoE`` backbone
    stack loop.

    Subclasses override only the hooks a model needs; the default implementation is a zero-behavior
    passthrough (identity on ``hidden_states`` and ``carry``, ``layer_ctx=None``, no extra offload tensors).
    """

    def before_stack(
        self, hidden_states: torch.Tensor, seq_ctx: SequenceContext
    ) -> tuple[torch.Tensor, MetaT | None, CarryT | None]:
        """Prepare per-forward static metadata, initial dynamic carry, and
        input streams."""
        return hidden_states, None, None

    def layer_schedule(self, layer_keys: Sequence[str]) -> Sequence[str]:
        """Return ``self.layers`` keys in execution order."""
        # 预留执行序列钩子：服务未来 Looped / 共享物理层重复访问同一层；默认按注册顺序逐层执行一次
        return layer_keys

    def build_layer_ctx(self, layer_idx: int, static_meta: MetaT | None, carry: CarryT | None) -> Any:
        """Single typed ``layer_ctx`` object forwarded into ``layer_idx``
        (``None`` omits the kwarg)."""
        return None

    def configure_router_restore(self, *, keep_logits: bool, keep_weights: bool) -> None:
        """Tell the hooks which router outputs the stack loop consumes this
        forward.

        Hooks that map router outputs back to the caller's row layout may skip the restore of
        outputs nobody will read (no ``return_router_results`` and no matching auxiliary loss).
        """
        del keep_logits, keep_weights

    def offload_tensors_for_layer(
        self, layer_idx: int, hidden_states: torch.Tensor, carry: CarryT | None
    ) -> list[torch.Tensor]:
        """Extra tensors offloaded alongside ``hidden_states`` inside this
        layer's offload window.

        LAST-CONSUMER INVARIANT: ``xtuner/v1/utils/activation_offload.py:106`` runs in-place
        ``tensor.storage().resize_(0)`` when the next offload window starts. Therefore a cross-layer
        ``DynamicCarry`` tensor MUST be returned ONLY at its **last consumer layer** (or ``clone()`` it
        first); offloading a tensor that downstream layers still read frees its GPU storage early and
        silently corrupts results. ``layer_idx`` passed here is the logical layer index, while the
        backbone maintains a separate strictly monotonic 0-based ``offload_block_idx`` for the window.
        """
        return []

    def after_layer(
        self,
        layer_idx: int,
        hidden_states: torch.Tensor,
        layer_out: LayerForwardOutput,
        static_meta: MetaT | None,
        carry: CarryT | None,
    ) -> tuple[torch.Tensor, CarryT | None]:
        """Post-process ``hidden_states`` (e.g. DeepStack) and update
        ``DynamicCarry`` after layer ``layer_idx``."""
        return hidden_states, carry

    def after_stack(
        self, hidden_states: torch.Tensor, static_meta: MetaT | None, carry: CarryT | None
    ) -> torch.Tensor:
        """Finalize stack output (e.g. collapse mHC streams); runs BEFORE
        ``mtp_block`` and final ``norm``."""
        return hidden_states
