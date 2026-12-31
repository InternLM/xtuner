# Copyright (c) OpenMMLab. All rights reserved.
"""Cross-layer ``StackHooks`` protocol (ADR-0003).

Separates non-differentiable **Static Stack Meta** (``MetaT``: plain ``__slots__`` class, never a
``@dataclass`` / PyTree node), tensor-only **Dynamic Carry** (``CarryT``: ``NamedTuple`` of tensors
so reentrant activation checkpointing keeps autograd edges across layers), and stack-level side
**Accumulator** (``AccT``: kept strictly outside ``DecoderLayer`` / ``CheckpointWrapper``).
"""

from collections.abc import Sequence
from typing import Any, Generic

import torch
from typing_extensions import TypeVar

from xtuner.v1.data_proto import SequenceContext
from xtuner.v1.module.decoder_layer.contract import LayerForwardOutput


MetaT = TypeVar("MetaT", default=Any)
CarryT = TypeVar("CarryT", default=Any)
AccT = TypeVar("AccT", default=Any)


class StackHooks(Generic[MetaT, CarryT, AccT]):
    """Declarative cross-layer dataflow hooks driven by the
    ``TransformerBackbone`` stack loop.

    Subclasses override only the hooks a model needs; the default implementation is a zero-behavior
    passthrough (identity on ``hidden_states``, ``next_carry`` direct flow, no extra offload tensors).
    """

    def before_stack(
        self, hidden_states: torch.Tensor, seq_ctx: SequenceContext
    ) -> tuple[torch.Tensor, MetaT | None, CarryT | None, AccT | None]:
        """Prepare per-forward static metadata, initial dynamic carry, and side
        stack accumulator."""
        return hidden_states, None, None, None

    def layer_schedule(self, layer_keys: Sequence[str]) -> Sequence[str]:
        """Return ``self.layers`` keys in execution order."""
        # 预留执行序列钩子：服务未来 Looped / 共享物理层重复访问同一层；默认按注册顺序逐层执行一次
        return layer_keys

    def before_layer(
        self,
        layer_idx: int,
        static_meta: MetaT | None,
        carry: CarryT | None,
        stack_acc: AccT | None,
    ) -> CarryT | None:
        """Prepare per-layer ``carry`` outside ``CheckpointWrapper`` (e.g.
        attach hoisted lookups or filter carry)."""
        return carry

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

    def on_layer_end(
        self,
        layer_idx: int,
        hidden_states: torch.Tensor,
        layer_out: LayerForwardOutput,
        static_meta: MetaT | None,
        carry: CarryT | None,
        stack_acc: AccT | None,
    ) -> tuple[torch.Tensor, CarryT | None]:
        """Run outside ``CheckpointWrapper``: collect ``tap_feature`` into
        ``stack_acc``, inject DeepStack, launch prefetch."""
        return hidden_states, layer_out.next_carry

    def after_stack(
        self,
        hidden_states: torch.Tensor,
        static_meta: MetaT | None,
        carry: CarryT | None,
        stack_acc: AccT | None = None,
    ) -> torch.Tensor:
        """Finalize stack output (e.g. collapse mHC streams); runs BEFORE draft
        head and final ``norm``."""
        return hidden_states

    def extract_draft_context(
        self,
        hidden_states: torch.Tensor,
        static_meta: MetaT | None,
        carry: CarryT | None,
        stack_acc: AccT | None = None,
    ) -> Any:
        # 无状态跨层草稿特征交接钩子：从 stack_acc / carry 提取主干多层特征交给 DraftHead（串行 MTP / 并行 DSpark）；默认 None
        return None
