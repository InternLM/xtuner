"""Rank-3 draft head contracts shared by sequential MTPBlock and parallel DSpark (Rank 4/5)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import Any, NamedTuple

import torch
import torch.nn as nn
from pydantic import BaseModel, ConfigDict

from xtuner.v1.data_proto import SequenceContext

from .contract import PositionEmbeddings


class DraftHeadOutput(NamedTuple):
    """Uniform output returned by any draft / MTP head attached to the backbone."""

    loss: torch.Tensor | None = None
    router_logits: dict[str, torch.Tensor] | None = None
    router_weights: dict[str, torch.Tensor] | None = None
    extra_losses: dict[str, torch.Tensor] | None = None
    extra_log_info: dict[str, torch.Tensor] | None = None


class DraftHead(nn.Module, ABC):
    """Explicit nn.Module base contract for sequential MTPBlock and parallel DSpark."""

    @abstractmethod
    def iter_stages(self) -> Sequence[nn.Module]: ...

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
        return_router_weights: bool = False,
    ) -> DraftHeadOutput: ...


class DraftHeadConfig(BaseModel, ABC):
    """Pydantic config contract for draft head builders."""

    model_config = ConfigDict(extra="forbid")

    def validate_with_backbone(self, backbone_cfg: Any) -> None:
        """Validate draft head compatibility against the owning backbone config (default no-op)."""
        return None

    @abstractmethod
    def build(self, *args: Any, **kwargs: Any) -> DraftHead: ...
