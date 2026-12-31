"""Unified post-3B ``BaseMoEDecoderLayer`` and ``StandardDecoderLayer`` built
on ``DecoderLayerContract`` and ``MoEFFN``."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, ClassVar, Generic, TypeVar, cast, overload

import torch
import torch.nn as nn
from pydantic import BaseModel, ConfigDict, Field, model_validator
from typing_extensions import Self

from xtuner.v1.config.generate import GenerateConfig
from xtuner.v1.data_proto import SequenceContext
from xtuner.v1.float8 import Float8Config
from xtuner.v1.ops.base import OpBackendConfig

from ..rms_norm import RMSNormConfig
from .contract import (
    AttentionConfig,
    AttentionModule,
    DecoderLayerContract,
    LayerForwardOutput,
    MoEInput,
    PositionEmbeddings,
    ResidualConfig,
    RouterResults,
)
from .dense_mlp import DenseMLPConfig
from .moe_ffn import DispatchTicket, MoEFFN, MoEFFNConfig, MoEMeshContext
from .residual_connector import PlainResidual, ResidualConnector


MetaT = TypeVar("MetaT")
CarryT = TypeVar("CarryT")
StateT = TypeVar("StateT")


class BaseMoEDecoderLayer(DecoderLayerContract, Generic[MetaT, CarryT, StateT]):
    """L2 DeepClass owning single-batch and callback-free Domino orchestration
    over ``MoEFFN``."""

    mlp: nn.Module | None
    _domino_return_split: ClassVar[bool] = False

    @property
    def is_moe(self) -> bool:
        return isinstance(self.mlp, MoEFFN)

    @property
    def supports_domino(self) -> bool:
        return isinstance(self.mlp, MoEFFN)

    def _before_mlp(
        self,
        hidden_states: torch.Tensor,
        *,
        seq_ctx: SequenceContext,
        pos_emb: PositionEmbeddings | None = None,
        static_meta: MetaT | None = None,
        carry: CarryT | None = None,
    ) -> tuple[torch.Tensor | MoEInput, StateT, CarryT | None, torch.Tensor | None]:
        raise NotImplementedError

    def _after_mlp(
        self,
        mlp_out: Any,
        router_results: RouterResults | None,
        mlp_state: StateT,
        next_carry: CarryT | None,
        tap_feature: torch.Tensor | None,
    ) -> LayerForwardOutput:
        raise NotImplementedError

    def _forward_non_moe(
        self,
        hidden_states: torch.Tensor,
        *,
        seq_ctx: SequenceContext,
        pos_emb: PositionEmbeddings | None = None,
        static_meta: MetaT | None = None,
        carry: CarryT | None = None,
    ) -> LayerForwardOutput:
        raise NotImplementedError

    @staticmethod
    def _unpack_moe_input(
        moe_in: torch.Tensor | MoEInput,
    ) -> tuple[torch.Tensor, torch.Tensor | None, int | None, Mapping[str, Any]]:
        if isinstance(moe_in, MoEInput):
            return moe_in.ffn_input, moe_in.shared_input, moe_in.route_step_idx, moe_in.router_kwargs or {}
        return moe_in, None, None, {}

    @overload
    def forward(
        self,
        hidden_states: torch.Tensor,
        *,
        seq_ctx: SequenceContext,
        position_embeddings: PositionEmbeddings | None = None,
        static_meta: MetaT | None = None,
        carry: CarryT | None = None,
    ) -> LayerForwardOutput: ...

    @overload
    def forward(
        self,
        hidden_states: list[torch.Tensor],
        *,
        seq_ctx: list[SequenceContext],
        position_embeddings: list[PositionEmbeddings] | list[PositionEmbeddings | None] | None = None,
        static_meta: MetaT | list[MetaT | None] | None = None,
        carry: CarryT | list[CarryT | None] | None = None,
    ) -> list[LayerForwardOutput]: ...

    @overload
    def forward(
        self,
        hidden_states: torch.Tensor | list[torch.Tensor],
        *,
        seq_ctx: SequenceContext | list[SequenceContext],
        position_embeddings: PositionEmbeddings
        | list[PositionEmbeddings]
        | list[PositionEmbeddings | None]
        | None = None,
        static_meta: Any = None,
        carry: Any = None,
    ) -> LayerForwardOutput | list[LayerForwardOutput]: ...

    def forward(
        self,
        hidden_states: torch.Tensor | list[torch.Tensor],
        *,
        seq_ctx: SequenceContext | list[SequenceContext],
        position_embeddings: PositionEmbeddings
        | list[PositionEmbeddings]
        | list[PositionEmbeddings | None]
        | None = None,
        static_meta: Any = None,
        carry: Any = None,
    ) -> LayerForwardOutput | list[LayerForwardOutput]:
        if not isinstance(hidden_states, list):
            assert isinstance(seq_ctx, SequenceContext) and not isinstance(position_embeddings, list)
            assert not isinstance(static_meta, list) and not isinstance(carry, list)
            if not isinstance(self.mlp, MoEFFN):
                return self._forward_non_moe(
                    hidden_states,
                    seq_ctx=seq_ctx,
                    pos_emb=position_embeddings,
                    static_meta=static_meta,
                    carry=carry,
                )
            moe_in, mlp_state, next_carry, tap_feature = self._before_mlp(
                hidden_states, seq_ctx=seq_ctx, pos_emb=position_embeddings, static_meta=static_meta, carry=carry
            )
            ffn_in, shared_in, route_step_idx, router_kw = self._unpack_moe_input(moe_in)
            mlp_out, router_res = self.mlp(
                ffn_in,
                seq_ctx,
                shared_input=shared_in,
                route_step_idx=route_step_idx,
                return_split=self._domino_return_split,
                **router_kw,
            )
            return self._after_mlp(mlp_out, router_res, mlp_state, next_carry, tap_feature)

        n = len(hidden_states)
        assert isinstance(seq_ctx, list) and len(seq_ctx) == n
        if position_embeddings is None:
            pos_list: list[PositionEmbeddings | None] = [None] * n
        else:
            assert isinstance(position_embeddings, list) and len(position_embeddings) == n
            pos_list = list(position_embeddings)
        if isinstance(static_meta, list):
            assert len(static_meta) == n
            meta_list: list[Any] = static_meta
        else:
            meta_list = [static_meta] * n
        if isinstance(carry, list):
            assert len(carry) == n
            carry_list: list[Any] = carry
        else:
            carry_list = [carry] * n

        # Dense MLP 或无 ETP 同步 NaiveDispatcher：直调 self.forward 复用单批路径（不经 __call__ 避免重入 FSDP/用户钩子）
        if not isinstance(self.mlp, MoEFFN) or not self.mlp.supports_async_domino:
            return [
                self.forward(h_i, seq_ctx=s_i, position_embeddings=p_i, static_meta=m_i, carry=c_i)
                for h_i, s_i, p_i, m_i, c_i in zip(
                    hidden_states, seq_ctx, pos_list, meta_list, carry_list, strict=True
                )
            ]

        # Loop A：逐微批交错执行 _before_mlp 与 pre_dispatch(async_op=True)，保持反向 Autograd sequence_nr_ 交错重叠
        tickets: list[DispatchTicket] = []
        continuations: list[tuple[StateT, CarryT | None, torch.Tensor | None]] = []
        for h_i, s_i, p_i, m_i, c_i in zip(hidden_states, seq_ctx, pos_list, meta_list, carry_list, strict=True):
            moe_in, mlp_state, next_carry, tap_feature = self._before_mlp(
                h_i, seq_ctx=s_i, pos_emb=p_i, static_meta=m_i, carry=c_i
            )
            ffn_in, shared_in, route_step_idx, router_kw = self._unpack_moe_input(moe_in)
            tickets.append(
                self.mlp.pre_dispatch(
                    ffn_in,
                    s_i,
                    shared_input=shared_in,
                    route_step_idx=route_step_idx,
                    async_op=True,
                    **router_kw,
                )
            )
            continuations.append((mlp_state, next_carry, tap_feature))
        mlp_outs = self.mlp.forward_domino(tickets, return_split=self._domino_return_split)
        return [
            self._after_mlp(out_i, t_i.router_results, st_i, nc_i, tap_i)
            for out_i, t_i, (st_i, nc_i, tap_i) in zip(mlp_outs, tickets, continuations, strict=True)
        ]


class StandardDecoderLayerConfig(BaseModel):
    """Declarative config for :class:`StandardDecoderLayer` (single source of
    layer composition)."""

    model_config = ConfigDict(extra="forbid", arbitrary_types_allowed=True)

    attention: AttentionConfig | None = None
    norm_cfg: RMSNormConfig = Field(default_factory=RMSNormConfig)
    mlp_cfg: DenseMLPConfig | None = None
    moe_ffn_cfg: MoEFFNConfig | None = None
    residual_cfg: ResidualConfig | None = None
    layer_type: str = "default"
    hidden_factor: float = 1.0
    activation_checkpoint_override: bool | None = None
    # 预留 4-Norm Sandwich 的可选分支输出归一化槽位（None 时不注册对应子模块）
    attn_output_norm_cfg: RMSNormConfig | None = None
    mlp_output_norm_cfg: RMSNormConfig | None = None
    attn_kwargs: Mapping[str, Any] | None = None

    @model_validator(mode="after")
    def _check_single_ffn(self) -> Self:
        if self.mlp_cfg is not None and self.moe_ffn_cfg is not None:
            raise ValueError("StandardDecoderLayerConfig accepts at most one of mlp_cfg and moe_ffn_cfg")
        return self

    def build(
        self,
        *,
        hidden_size: int,
        layer_idx: int,
        layer_type: str | None = None,
        float8_cfg: Float8Config | None = None,
        mesh_ctx: MoEMeshContext | None = None,
        generate_config: GenerateConfig | None = None,
        rope_scaling_cfg: Any = None,
        attn_kwargs: Mapping[str, Any] | None = None,
        op_cfg: OpBackendConfig | None = None,
    ) -> StandardDecoderLayer:
        resolved_layer_type = layer_type if layer_type is not None else self.layer_type

        attention: nn.Module | None = None
        if self.attention is not None:
            attention_build_kwargs: dict[str, Any] = {
                "hidden_size": hidden_size,
                "layer_type": None if resolved_layer_type == "linear_attention" else resolved_layer_type,
                "layer_idx": layer_idx,
                "rope_scaling_cfg": rope_scaling_cfg,
                "generate_config": generate_config,
                "float8_cfg": float8_cfg,
                "op_cfg": op_cfg,
            }
            if self.attn_kwargs:
                attention_build_kwargs.update(self.attn_kwargs)
            if attn_kwargs:
                attention_build_kwargs.update(attn_kwargs)
            attention = self.attention.build(**attention_build_kwargs)

        mlp: nn.Module | None = None
        if self.moe_ffn_cfg is not None:
            mlp = self.moe_ffn_cfg.build(
                hidden_size=hidden_size,
                layer_idx=layer_idx,
                mesh_ctx=mesh_ctx,
                float8_cfg=float8_cfg,
                generate_config=generate_config,
                op_cfg=op_cfg,
            )
        elif self.mlp_cfg is not None:
            mlp = self.mlp_cfg.build(hidden_size=hidden_size, float8_cfg=float8_cfg)

        input_layernorm = (
            self.norm_cfg.build(hidden_size=hidden_size, op_cfg=op_cfg) if attention is not None else None
        )
        post_attention_layernorm = (
            self.norm_cfg.build(hidden_size=hidden_size, op_cfg=op_cfg) if mlp is not None else None
        )
        attn_output_norm = (
            self.attn_output_norm_cfg.build(hidden_size=hidden_size, op_cfg=op_cfg)
            if attention is not None and self.attn_output_norm_cfg is not None
            else None
        )
        mlp_output_norm = (
            self.mlp_output_norm_cfg.build(hidden_size=hidden_size, op_cfg=op_cfg)
            if mlp is not None and self.mlp_output_norm_cfg is not None
            else None
        )
        attn_residual = (
            cast(
                ResidualConnector, self.residual_cfg.build(hidden_size=hidden_size, layer_idx=layer_idx, op_cfg=op_cfg)
            )
            if attention is not None and self.residual_cfg is not None
            else None
        )
        mlp_residual = (
            cast(
                ResidualConnector, self.residual_cfg.build(hidden_size=hidden_size, layer_idx=layer_idx, op_cfg=op_cfg)
            )
            if mlp is not None and self.residual_cfg is not None
            else None
        )
        return StandardDecoderLayer(
            layer_idx=layer_idx,
            layer_type=resolved_layer_type,
            attention=attention,
            mlp=mlp,
            input_layernorm=input_layernorm,
            post_attention_layernorm=post_attention_layernorm,
            attn_output_norm=attn_output_norm,
            mlp_output_norm=mlp_output_norm,
            attn_residual=attn_residual,
            mlp_residual=mlp_residual,
            hidden_factor=self.hidden_factor,
            activation_checkpoint_override=self.activation_checkpoint_override,
        )


class StandardDecoderLayer(BaseMoEDecoderLayer[Any, Any, Any]):
    """Unified Layer-1 decoder block composing Norm, Attention,
    ResidualConnector, and DenseMLP/MoEFFN."""

    # 预留 4-Norm Sandwich 槽位与单算子模式（None 时不注册对应子模块与残差，保证 state_dict 无悬空键）
    def __init__(
        self,
        *,
        layer_idx: int,
        attention: nn.Module | None,
        mlp: nn.Module | None,
        input_layernorm: nn.Module | None = None,
        post_attention_layernorm: nn.Module | None = None,
        attn_output_norm: nn.Module | None = None,
        mlp_output_norm: nn.Module | None = None,
        attn_residual: ResidualConnector | None = None,
        mlp_residual: ResidualConnector | None = None,
        hidden_factor: float = 1.0,
        layer_type: str = "default",
        activation_checkpoint_override: bool | None = None,
    ) -> None:
        super().__init__()
        if attention is None and mlp is None:
            raise ValueError("StandardDecoderLayer requires at least one of attention or mlp")
        assert hidden_factor == 1.0 or not isinstance(mlp, MoEFFN), (
            "hidden_factor on StandardDecoderLayer applies to non-MoEFFN mlp only; set MoEFFNConfig.hidden_factor for MoE"
        )
        self.layer_idx = layer_idx
        self.layer_type = layer_type
        # 预留按层覆写 AC（True 强制 / False 禁用）；None 时回退全局 recompute_ratio
        self.activation_checkpoint_override = activation_checkpoint_override
        self.hidden_factor = hidden_factor

        if attention is None:
            self.input_layernorm = None
            self.self_attn = None
            self.attn_output_norm = None
            self.attn_residual = None
            self._attn_takes_carry = False
        else:
            self.input_layernorm = input_layernorm
            self.self_attn = attention
            self.attn_output_norm = attn_output_norm
            self.attn_residual = attn_residual if attn_residual is not None else PlainResidual()
            # 按 AttentionModule 显式协议契约判定是否消费跨层 carry，避免 inspect.signature 反射
            self._attn_takes_carry = isinstance(attention, AttentionModule) and bool(attention.accepts_carry)

        if mlp is None:
            self.post_attention_layernorm = None
            self.mlp = None
            self.mlp_output_norm = None
            self.mlp_residual = None
        else:
            self.post_attention_layernorm = post_attention_layernorm
            self.mlp = mlp
            self.mlp_output_norm = mlp_output_norm
            self.mlp_residual = mlp_residual if mlp_residual is not None else PlainResidual()

    def _run_attn(
        self,
        hidden_states: torch.Tensor,
        seq_ctx: SequenceContext,
        pos_emb: PositionEmbeddings | None,
        carry: Any,
    ) -> tuple[torch.Tensor, Any]:
        if self.self_attn is None:
            return hidden_states, None
        assert self.attn_residual is not None
        x, res_state = self.attn_residual.pre(hidden_states)
        if self.input_layernorm is not None:
            x = self.input_layernorm(x)
        if self._attn_takes_carry:
            attn_outputs = self.self_attn(x, position_embeddings=pos_emb, seq_ctx=seq_ctx, carry=carry)
        else:
            attn_outputs = self.self_attn(x, position_embeddings=pos_emb, seq_ctx=seq_ctx)
        delta = attn_outputs.projected_output
        next_carry = attn_outputs.layer_extra
        if self.attn_output_norm is not None:
            delta = self.attn_output_norm(delta)
        return self.attn_residual.post(delta, res_state), next_carry

    def _before_mlp(
        self,
        hidden_states: torch.Tensor,
        *,
        seq_ctx: SequenceContext,
        pos_emb: PositionEmbeddings | None = None,
        static_meta: Any = None,
        carry: Any = None,
    ) -> tuple[torch.Tensor | MoEInput, Any, Any, torch.Tensor | None]:
        del static_meta
        assert self.mlp_residual is not None
        hidden_states, next_carry = self._run_attn(hidden_states, seq_ctx, pos_emb, carry)
        x, ffn_state = self.mlp_residual.pre(hidden_states)
        if self.post_attention_layernorm is not None:
            x = self.post_attention_layernorm(x)
        return x, ffn_state, next_carry, None

    def _after_mlp(
        self,
        mlp_out: torch.Tensor,
        router_results: RouterResults | None,
        mlp_state: Any,
        next_carry: Any,
        tap_feature: torch.Tensor | None,
    ) -> LayerForwardOutput:
        assert self.mlp_residual is not None
        if self.mlp_output_norm is not None:
            mlp_out = self.mlp_output_norm(mlp_out)
        out = self.mlp_residual.post(mlp_out, mlp_state)
        return LayerForwardOutput(
            hidden_states=out,
            router_results=router_results,
            next_carry=next_carry,
            tap_feature=tap_feature,
        )

    def _forward_non_moe(
        self,
        hidden_states: torch.Tensor,
        *,
        seq_ctx: SequenceContext,
        pos_emb: PositionEmbeddings | None = None,
        static_meta: Any = None,
        carry: Any = None,
    ) -> LayerForwardOutput:
        del static_meta
        hidden_states, next_carry = self._run_attn(hidden_states, seq_ctx, pos_emb, carry)
        if self.mlp is not None:
            assert self.mlp_residual is not None
            x, ffn_state = self.mlp_residual.pre(hidden_states)
            if self.post_attention_layernorm is not None:
                x = self.post_attention_layernorm(x)
            mlp_out = self.mlp(x)
            if self.mlp_output_norm is not None:
                mlp_out = self.mlp_output_norm(mlp_out)
            if self.hidden_factor != 1.0:
                mlp_out = mlp_out * self.hidden_factor
            hidden_states = self.mlp_residual.post(mlp_out, ffn_state)
        return LayerForwardOutput(hidden_states=hidden_states, router_results=None, next_carry=next_carry)
