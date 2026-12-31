"""Rank-3 draft head contracts shared by sequential MTPBlock and parallel
DSpark (Rank 4/5)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, NamedTuple

import torch
import torch.nn as nn
from pydantic import BaseModel, ConfigDict

from xtuner.v1.data_proto import SequenceContext

from .contract import PositionEmbeddings


@dataclass(frozen=True)
class DraftFSDPGroupSpec:
    """Rank-3 declarative FSDP2 block-group descriptor returned by
    ``DraftHead.fsdp_block_group``."""

    blocks: nn.ModuleList | nn.ModuleDict | Sequence[nn.Module]
    recompute_block_indices: frozenset[int] = frozenset()
    reshard_after_forward: bool | None = None
    last_block_reshard_after_forward: bool | None = None
    prefetch: bool = True
    compile_ac_fullgraph_false: bool = False
    preserve_rng_state: bool | None = None
    layer_idx_offset: int = 0
    replace_in_parent: bool = False


class DraftHeadOutput(NamedTuple):
    """Uniform output returned by any draft / MTP head attached to the
    backbone."""

    loss: torch.Tensor | None = None
    router_logits: dict[str, torch.Tensor] | None = None
    extra_losses: dict[str, torch.Tensor] | None = None
    extra_log_info: dict[str, torch.Tensor] | None = None


class DraftHead(nn.Module, ABC):
    """Explicit nn.Module base contract for sequential MTPBlock and parallel
    DSpark."""

    @abstractmethod
    def iter_stages(self) -> Sequence[nn.Module]: ...

    def fsdp_block_group(
        self,
        *,
        is_moe: bool,
        num_layers: int,
        stage_ac: frozenset[int],
        default_reshard: bool,
        compile_ac: bool,
        preserve_rng: bool,
    ) -> DraftFSDPGroupSpec | None:
        """Return declarative FSDP block-group spec for this draft head, or
        ``None`` if empty."""
        del is_moe
        stages = tuple(self.iter_stages())
        if not stages:
            return None
        return DraftFSDPGroupSpec(
            blocks=stages,
            recompute_block_indices=stage_ac,
            reshard_after_forward=default_reshard,
            last_block_reshard_after_forward=False,
            prefetch=True,
            compile_ac_fullgraph_false=compile_ac,
            preserve_rng_state=preserve_rng,
            layer_idx_offset=num_layers,
            replace_in_parent=True,
        )

    @abstractmethod
    def forward_draft(
        self,
        *,
        hidden_states: torch.Tensor | list[torch.Tensor],
        seq_ctx: SequenceContext | list[SequenceContext],
        loss_ctx: dict[str, Any] | list[dict[str, Any]] | None,
        draft_context: Any,
        embed_tokens: nn.Module,
        target_norm: nn.Module,
        lm_head: nn.Module,
        rotary_emb: nn.Module | None,
        position_embeddings: PositionEmbeddings | list[PositionEmbeddings] | None,
        aux_loss: Any = None,
        return_router_logits: bool = False,
    ) -> DraftHeadOutput: ...


class DraftHeadConfig(BaseModel, ABC):
    """Pydantic config contract for draft head builders."""

    model_config = ConfigDict(extra="forbid")

    def validate_with_backbone(self, backbone_cfg: Any) -> None:
        """Validate draft head compatibility against the owning backbone config
        (default no-op)."""
        return None

    @abstractmethod
    def build(self, *args: Any, **kwargs: Any) -> DraftHead: ...
