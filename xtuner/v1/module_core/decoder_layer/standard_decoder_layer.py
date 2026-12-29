"""Unified post-3B standard decoder layer built on ``DecoderLayerContract`` and ``MoEFFN``."""

from __future__ import annotations

import inspect
from collections.abc import Mapping, Sequence
from typing import Any, NamedTuple, cast

import torch
import torch.nn as nn
from pydantic import BaseModel, ConfigDict, Field, model_validator
from typing_extensions import Self

from xtuner.v1.config.generate import GenerateConfig
from xtuner.v1.data_proto import SequenceContext
from xtuner.v1.float8 import Float8Config
from xtuner.v1.ops_core.base import OpBackendConfig

from ..rms_norm import RMSNormConfig
from .contract import AttentionConfig, DecoderLayerContract, PositionEmbeddings, ResidualConfig, RouterResults
from .dense_mlp import DenseMLPConfig
from .moe_ffn import LayerForwardOutput, MoEFFN, MoEFFNConfig, MoEMeshContext, PreMLPStep, forward_domino_moe_layer
from .residual_connector import PlainResidual, ResidualConnector


class StandardDecoderLayerConfig(BaseModel):
    """Declarative config for :class:`StandardDecoderLayer` (single source of layer composition)."""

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

        input_layernorm = self.norm_cfg.build(hidden_size=hidden_size, op_cfg=op_cfg) if attention is not None else None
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
            cast(ResidualConnector, self.residual_cfg.build(hidden_size=hidden_size, layer_idx=layer_idx, op_cfg=op_cfg))
            if attention is not None and self.residual_cfg is not None
            else None
        )
        ffn_residual = (
            cast(ResidualConnector, self.residual_cfg.build(hidden_size=hidden_size, layer_idx=layer_idx, op_cfg=op_cfg))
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
            ffn_residual=ffn_residual,
            hidden_factor=self.hidden_factor,
            activation_checkpoint_override=self.activation_checkpoint_override,
        )


class StandardDecoderLayer(DecoderLayerContract):
    """Unified Layer-1 decoder block composing Norm, Attention, ResidualConnector, and DenseMLP/MoEFFN."""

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
        ffn_residual: ResidualConnector | None = None,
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
            self._attn_takes_layer_ctx = False
        else:
            self.input_layernorm = input_layernorm
            self.self_attn = attention
            self.attn_output_norm = attn_output_norm
            self.attn_residual = attn_residual if attn_residual is not None else PlainResidual()
            params = inspect.signature(attention.forward).parameters
            self._attn_takes_layer_ctx = "layer_ctx" in params or any(
                p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()
            )

        if mlp is None:
            self.post_attention_layernorm = None
            self.mlp = None
            self.mlp_output_norm = None
            self.ffn_residual = None
        else:
            self.post_attention_layernorm = post_attention_layernorm
            self.mlp = mlp
            self.mlp_output_norm = mlp_output_norm
            self.ffn_residual = ffn_residual if ffn_residual is not None else PlainResidual()

    @property
    def is_moe(self) -> bool:
        return isinstance(self.mlp, MoEFFN)

    def _run_attn(
        self,
        hidden_states: torch.Tensor,
        seq_ctx: SequenceContext,
        pos_emb: PositionEmbeddings | None,
        layer_ctx: Any,
    ) -> tuple[torch.Tensor, Any]:
        if self.self_attn is None:
            return hidden_states, None
        assert self.attn_residual is not None
        x, res_state = self.attn_residual.pre(hidden_states)
        if self.input_layernorm is not None:
            x = self.input_layernorm(x)
        if self._attn_takes_layer_ctx:
            attn_outputs = self.self_attn(x, position_embeddings=pos_emb, seq_ctx=seq_ctx, layer_ctx=layer_ctx)
        else:
            attn_outputs = self.self_attn(x, position_embeddings=pos_emb, seq_ctx=seq_ctx)
        if isinstance(attn_outputs, dict):
            delta = attn_outputs["projected_output"]
            layer_extra = attn_outputs.get("layer_extra")
        else:
            delta = attn_outputs.projected_output
            layer_extra = getattr(attn_outputs, "layer_extra", None)
        if self.attn_output_norm is not None:
            delta = self.attn_output_norm(delta)
        return self.attn_residual.post(delta, res_state), layer_extra

    def _before_mlp(
        self,
        hidden_states: torch.Tensor,
        *,
        seq_ctx: SequenceContext,
        pos_emb: PositionEmbeddings | None,
        layer_ctx: Any = None,
    ) -> PreMLPStep[_StandardLayerState]:
        assert self.ffn_residual is not None
        hidden_states, layer_extra = self._run_attn(hidden_states, seq_ctx, pos_emb, layer_ctx)
        x, ffn_state = self.ffn_residual.pre(hidden_states)
        if self.post_attention_layernorm is not None:
            x = self.post_attention_layernorm(x)
        return PreMLPStep(x, _StandardLayerState(ffn_state=ffn_state, layer_extra=layer_extra))

    def _after_mlp(
        self, mlp_out: torch.Tensor, router_res: RouterResults, step: PreMLPStep[_StandardLayerState]
    ) -> LayerForwardOutput:
        assert self.ffn_residual is not None
        if self.mlp_output_norm is not None:
            mlp_out = self.mlp_output_norm(mlp_out)
        out = self.ffn_residual.post(mlp_out, step.state.ffn_state)
        return LayerForwardOutput(hidden_states=out, router_results=router_res, layer_extra=step.state.layer_extra)

    def _forward_non_moe(
        self,
        hidden_states: torch.Tensor,
        *,
        seq_ctx: SequenceContext,
        pos_emb: PositionEmbeddings | None,
        layer_ctx: Any = None,
    ) -> LayerForwardOutput:
        hidden_states, layer_extra = self._run_attn(hidden_states, seq_ctx, pos_emb, layer_ctx)
        if self.mlp is not None:
            assert self.ffn_residual is not None
            x, ffn_state = self.ffn_residual.pre(hidden_states)
            if self.post_attention_layernorm is not None:
                x = self.post_attention_layernorm(x)
            mlp_out = self.mlp(x)
            if self.mlp_output_norm is not None:
                mlp_out = self.mlp_output_norm(mlp_out)
            if self.hidden_factor != 1.0:
                mlp_out = mlp_out * self.hidden_factor
            hidden_states = self.ffn_residual.post(mlp_out, ffn_state)
        return LayerForwardOutput(hidden_states=hidden_states, router_results=None, layer_extra=layer_extra)

    def forward(
        self,
        hidden_states: torch.Tensor | list[torch.Tensor],
        *,
        seq_ctx: SequenceContext | list[SequenceContext],
        position_embeddings: PositionEmbeddings | list[PositionEmbeddings] | None = None,
        layer_ctx: Any = None,
    ) -> LayerForwardOutput | list[LayerForwardOutput]:
        if not isinstance(self.mlp, MoEFFN):
            if isinstance(hidden_states, list):
                assert isinstance(seq_ctx, list) and len(seq_ctx) == len(hidden_states)
                pos_list: Sequence[PositionEmbeddings | None]
                if position_embeddings is None:
                    pos_list = [None] * len(hidden_states)
                else:
                    assert isinstance(position_embeddings, list) and len(position_embeddings) == len(hidden_states)
                    pos_list = position_embeddings
                non_moe_ctx_list = layer_ctx if isinstance(layer_ctx, list) else [layer_ctx] * len(hidden_states)
                return [
                    self._forward_non_moe(h, seq_ctx=s, pos_emb=p, layer_ctx=c)
                    for h, s, p, c in zip(hidden_states, seq_ctx, pos_list, non_moe_ctx_list, strict=True)
                ]
            assert isinstance(seq_ctx, SequenceContext) and not isinstance(position_embeddings, list)
            assert not isinstance(layer_ctx, list)
            return self._forward_non_moe(
                hidden_states, seq_ctx=seq_ctx, pos_emb=position_embeddings, layer_ctx=layer_ctx
            )

        if isinstance(hidden_states, list):
            assert isinstance(seq_ctx, list) and len(seq_ctx) == len(hidden_states)
            if position_embeddings is None:
                pos_list = [None] * len(hidden_states)
            else:
                assert isinstance(position_embeddings, list) and len(position_embeddings) == len(hidden_states)
                pos_list = position_embeddings
            ctx_list = (
                layer_ctx
                if isinstance(layer_ctx, list)
                else ([layer_ctx] * len(hidden_states) if layer_ctx is not None else None)
            )
            return forward_domino_moe_layer(
                self.mlp,
                hidden_states,
                seq_ctx_list=seq_ctx,
                position_embeddings_list=pos_list,
                before_mlp=self._before_mlp,
                after_mlp=self._after_mlp,
                layer_ctx_list=ctx_list,
            )

        assert isinstance(seq_ctx, SequenceContext) and not isinstance(position_embeddings, list)
        assert not isinstance(layer_ctx, list)
        x, l_state = self.mlp.prepare_single_input(hidden_states)
        step = self._before_mlp(x, seq_ctx=seq_ctx, pos_emb=position_embeddings, layer_ctx=layer_ctx)
        mlp_out, router_res = self.mlp(
            step.ffn_input,
            seq_ctx,
            layer_state=l_state,
            shared_input=step.shared_input,
            route_step_idx=step.route_step_idx,
            **step.router_kwargs,
        )
        return self._after_mlp(mlp_out, router_res, step)


class _StandardLayerState(NamedTuple):
    ffn_state: Any
    layer_extra: Any = None
