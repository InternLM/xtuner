"""Rank-3 contracts for decoder layers, attention outputs, and MoE routers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from typing import Any, ClassVar, NamedTuple, Protocol, runtime_checkable

import torch
import torch.nn as nn
from pydantic import BaseModel, ConfigDict
from typing_extensions import TypedDict

from xtuner.v1.data_proto import SequenceContext
from xtuner.v1.ops.base import OpBackendConfig


PositionEmbeddings = tuple[torch.Tensor, torch.Tensor]


class AttentionOutput(NamedTuple):
    """Narrow attention output consumed by ``StandardDecoderLayer``."""

    projected_output: torch.Tensor
    raw_output: torch.Tensor | None = None
    softmax_lse: torch.Tensor | None = None
    attn_logits: torch.Tensor | None = None
    layer_extra: Any = None


class RouterResults(TypedDict):
    logits: torch.Tensor
    router_weights: torch.Tensor
    topk_weights: torch.Tensor
    topk_ids: torch.Tensor
    tokens_per_expert: torch.Tensor


class LayerForwardOutput(NamedTuple):
    """PyTree-native decoder-layer output (``next_carry`` flows across layers;
    ``tap_feature`` exits AC)."""

    hidden_states: torch.Tensor
    router_results: RouterResults | None = None
    next_carry: Any = None
    tap_feature: torch.Tensor | None = None


class MoEInput(NamedTuple):
    """Optional structured FFN input envelope carrying ``shared_input``,
    ``route_step_idx``, or ``router_kwargs``."""

    ffn_input: torch.Tensor
    shared_input: torch.Tensor | None = None
    route_step_idx: int | None = None
    router_kwargs: Mapping[str, Any] | None = None


@runtime_checkable
class AttentionModule(Protocol):
    """Attention contract: modules consuming cross-layer ``carry`` declare ``accepts_carry = True``."""

    accepts_carry: ClassVar[bool] = False


class AttentionConfig(BaseModel, ABC):
    """Rank-3 contract for all attention configs (self-attention and linear
    attention)."""

    model_config = ConfigDict(extra="forbid")

    @abstractmethod
    def build(
        self,
        *,
        hidden_size: int,
        layer_type: Any = None,
        layer_idx: int = 0,
        rope_scaling_cfg: Any = None,
        generate_config: Any = None,
        float8_cfg: Any = None,
        op_cfg: OpBackendConfig | None = None,
    ) -> nn.Module: ...


class SelfAttentionConfig(AttentionConfig):
    """Attention config contract for Q/K/V self-attention variants."""

    num_attention_heads: int
    head_dim: int


class Router(nn.Module, ABC):
    """Explicit router module contract shared by Greedy/NoAux/custom
    routers."""

    def reset_router_buffers(self) -> None:
        """Hook called by Backbone.init_weights(); NoAuxRouter overrides to
        zero e_score_correction_bias."""

    def update_bias(self, *args: Any, **kwargs: Any) -> None:
        """Optional aux-loss-free router bias update hook."""

    @abstractmethod
    def forward(self, logits: torch.Tensor, rollout_routed_experts: torch.Tensor | None = None) -> RouterResults: ...


class RouterConfig(BaseModel, ABC):
    """Pydantic config contract for router modules."""

    model_config = ConfigDict(extra="forbid")

    supports_bias_update: bool = False

    @abstractmethod
    def build(self, n_routed_experts: int, num_experts_per_tok: int) -> Router: ...


class ResidualConfig(BaseModel, ABC):
    """Pydantic config contract for residual connectors."""

    model_config = ConfigDict(extra="forbid")

    @abstractmethod
    def build(
        self,
        hidden_size: int,
        layer_idx: int = 0,
        *,
        op_cfg: OpBackendConfig | None = None,
    ) -> nn.Module: ...


class DecoderLayerContract(nn.Module):
    """Base contract for decoder layers driven by ``TransformerBackbone``.

    Concrete layers live in ``xtuner.v1.module`` and must never import
    ``xtuner.v1.model`` at module scope.
    """

    layer_idx: int
    layer_type: str = "default"
    # 预留按层覆写 AC（True 强制 / False 禁用）；None 时回退全局 recompute_ratio
    activation_checkpoint_override: bool | None = None
    supports_fullgraph_compile: bool = True
    # 默认与 PyTorch FSDP2 一致启用前向输入自动强转；跨层传 FP32 pre_mix 等混合精度负载的层显式声明为 False
    fsdp_cast_forward_inputs: ClassVar[bool] = True

    @property
    def supports_domino(self) -> bool:
        from .moe_ffn import MoEFFN

        return isinstance(getattr(self, "mlp", None), MoEFFN)

    def forward(
        self,
        hidden_states: torch.Tensor | list[torch.Tensor],
        *,
        seq_ctx: SequenceContext | list[SequenceContext],
        position_embeddings: PositionEmbeddings | list[PositionEmbeddings] | None = None,
        static_meta: Any = None,
        carry: Any = None,
    ) -> LayerForwardOutput | list[LayerForwardOutput]:
        raise NotImplementedError
