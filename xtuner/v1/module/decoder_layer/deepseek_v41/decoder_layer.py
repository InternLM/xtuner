# Copyright (c) OpenMMLab. All rights reserved.
"""DeepSeek-V4.1 decoder layer composed from 8A building blocks.

Single-pass mHC 围绕 CSA² 注意力和 MoEFFN 组织：每个子层站点从进入它的流预测一次 ``(pre, post, comb)``，
用 ``post``/``comb`` 写回自己的子层输出，把自己的 ``next_pre`` 交给下一站折叠残差流。跨层通过
``pre_mix``（FP32）和 ``csa2_state``（:class:`CSA2State`）传递状态。

组合而非继承：本层直接 ``nn.Module`` 组合 Layer 1 的 ``MoEFFN``（挂在 ``self.mlp``）、
``SinglePassHC``（``self.attn_hc`` / ``self.ffn_hc``）和 ``CSA2Attention``（``self.self_attn``），
不继承 ``MoEDecoderLayer``，也不依赖类级 attach 参数注入。
"""

from functools import partial
from typing import Any, Literal, NamedTuple, cast

import torch
import torch.nn as nn
from torch.distributed.device_mesh import DeviceMesh

from xtuner.v1.config.generate import GenerateConfig
from xtuner.v1.data_proto import SequenceContext
from xtuner.v1.float8 import Float8Config
from xtuner.v1.module import (
    GatedDeltaNetConfig,
    KDAConfig,
    MHAConfig,
    MLAConfig,
    RMSNorm,
    RouterResults,
)
from xtuner.v1.module.attention.csa2.config import CSA2Config
from xtuner.v1.module.attention.csa2.sequence import AlignedRow, ShardAlignedRow
from xtuner.v1.module.attention.csa2.state import CSA2State
from xtuner.v1.module.decoder_layer.moe_decoder_layer import MoEActFnConfig, MoEBlock, MoEMLP
from xtuner.v1.module.decoder_layer.moe_ffn import (
    LayerForwardOutput,
    MoEFFN,
    MoEFFNConfig,
    PreMLPStep,
    forward_domino_moe_layer,
)
from xtuner.v1.module.decoder_layer.residual_connector import (
    SinglePassHC,
    SinglePassHCConfig,
    _SinglePassHCState,
)
from xtuner.v1.module.rope import RopeScalingConfig
from xtuner.v1.module.router import NoAuxRouterConfig

from . import reference
from .engram import DeepseekV41Engram, EngramConfig
from .router import DeepseekV41Gate, DeepseekV41NoAuxRouterConfig


__all__ = [
    "DeepseekV41DecoderLayer",
    "DeepseekV41LayerCtx",
    "DeepseekV41LayerExtra",
]


class DeepseekV41LayerCtx(NamedTuple):
    """Single typed cross-layer input for ``DeepseekV41DecoderLayer``."""

    pre_mix: torch.Tensor | None = None
    csa2_state: CSA2State | None = None
    capture_dspark_feature: bool = False
    detach_dspark_feature: bool = True
    router_layout: AlignedRow | ShardAlignedRow | None = None
    restore_router_logits: bool = True
    restore_router_weights: bool = True


class DeepseekV41LayerExtra(NamedTuple):
    """PyTree-native cross-layer dynamic outputs stored in
    ``LayerForwardOutput.layer_extra``."""

    pre_mix: torch.Tensor  # FP32 [batch, sequence, hc_mult]: the next site collapses with it
    csa2_state: CSA2State  # main KV, index keys and selection the following layers consume
    dspark_feature: torch.Tensor | None = None  # optional [batch, sequence, hidden_size] pre-attention stream mean


class _V41LayerState(NamedTuple):
    ffn_state: _SinglePassHCState
    csa2_state: CSA2State
    dspark_feature: torch.Tensor | None
    router_layout: AlignedRow | ShardAlignedRow | None = None
    restore_router_logits: bool = True
    restore_router_weights: bool = True


def _restore_router_results(
    router_results: RouterResults,
    layout: AlignedRow | ShardAlignedRow | None,
    *,
    restore_logits: bool = True,
    restore_weights: bool = True,
) -> RouterResults:
    # 仅浅拷贝还原路由三项 token 维布局，topk_weights 等激活内已消费字段保持原引用
    if layout is None:
        return router_results
    restored = router_results.copy()
    if restore_logits:
        restored["logits"] = layout.restore_tokens(router_results["logits"])
    if restore_weights:
        restored["router_weights"] = layout.restore_tokens(router_results["router_weights"])
    restored["topk_ids"] = layout.restore_tokens(router_results["topk_ids"])
    return restored


class DeepseekV41DecoderLayer(nn.Module):
    """One DeepSeek-V4.1 block: optional Engram, CSA² attention site, MoE site.

    Args:
        hidden_size (int): Hidden dimension of one residual stream.
        moe_intermediate_size (int): Intermediate width of one routed/shared expert.
        attention_config: Attention config with the shared ``build`` signature (``CSA2Config``).
        hc_cfg (SinglePassHCConfig | None): Single-pass mHC config; defaults to ``SinglePassHCConfig()``.
        engram_cfg (EngramConfig | None): Engram config; built only when ``layer_idx`` is in ``layer_ids``.
        router_config (NoAuxRouterConfig | None): NoAux router config (or ``DeepseekV41NoAuxRouterConfig``
            carrying ``vision_bias``); defaults to DeepSeek-V4.1's ``sqrtsoftplus`` router.
        moe_act_fn_cfg (MoEActFnConfig | None): Routed expert activation; defaults to
            ``clamped_swiglu_fp32`` with ``clip_limit=swiglu_limit``.
        vision_bias (bool | None): Override ``vision_bias`` of ``router_config`` for the model-private gate.
        reference_numerics (bool): Use ``reference`` FP32 RMSNorm / ``hc_post`` / SwiGLU and expert-order
            combine, plus compacted sparse slots, for numerical comparisons.
    """

    # 主干和 DSpark 都会跨层传递 FP32 的 pre_mix。FSDP 若把它转成 BF16，层内再转回 FP32 也会丢精度。
    fsdp_cast_forward_inputs = False

    def __init__(
        self,
        *,
        hidden_size: int,
        moe_intermediate_size: int,
        attention_config: CSA2Config | MHAConfig | MLAConfig | GatedDeltaNetConfig | KDAConfig,
        hc_cfg: SinglePassHCConfig | None = None,
        engram_cfg: EngramConfig | None = None,
        router_config: DeepseekV41NoAuxRouterConfig | NoAuxRouterConfig | None = None,
        moe_act_fn_cfg: MoEActFnConfig | None = None,
        initializer_range: float = 0.02,
        reference_numerics: bool = False,
        vision_bias: bool | None = None,
        num_experts_per_tok: int = 6,
        n_routed_experts: int = 384,
        n_shared_experts: int = 1,
        with_shared_expert_gate: bool = False,
        swiglu_limit: float | None = 10.0,
        hidden_act: str = "silu",
        hidden_factor: float = 1.0,
        rms_norm_eps: float = 1e-20,
        rms_norm_type: Literal["default", "zero_centered"] = "default",
        act_in_fp32: bool = True,
        router_weight_in_activation: bool = True,
        mlp_bias: bool = False,
        gate_bias: bool = False,
        moe_bias: bool = False,
        layer_idx: int = 0,
        layer_type: Literal["full_attention", "sliding_attention"] | None = None,
        rope_scaling_cfg: RopeScalingConfig | None = None,
        generate_config: GenerateConfig | None = None,
        router_compute_dtype: Literal["float32", "native"] = "float32",
        router_projection_block_size: int = 0,
        float8_cfg: Float8Config | None = None,
        dispatcher: Literal["deepep", "all2all", "agrs"] | None = None,
        ep_mesh: DeviceMesh | None = None,
        expert_tp_mesh: DeviceMesh | None = None,
        ep_tp_mesh: DeviceMesh | None = None,
        intermediate_size: int | None = None,
    ) -> None:
        super().__init__()
        del intermediate_size  # MoE.build_layers 通用签名参数；MoE FFN 只用 moe_intermediate_size
        hc_cfg = hc_cfg or SinglePassHCConfig()
        if router_config is None:
            router_config = DeepseekV41NoAuxRouterConfig(
                n_group=1,
                topk_group=1,
                scoring_func="sqrtsoftplus",
                norm_topk_prob=True,
                router_scaling_factor=1.5,
                router_bias_update_speed=0.0,
            )
        if moe_act_fn_cfg is None:
            moe_act_fn_cfg = MoEActFnConfig(
                act_type="clamped_swiglu_fp32",
                clip_limit=swiglu_limit if swiglu_limit is not None else 10.0,
            )
        clip_limit = moe_act_fn_cfg.clip_limit
        if router_weight_in_activation and not moe_act_fn_cfg.takes_router_weights:
            raise ValueError(
                "router_weight_in_activation requires moe_act_fn_cfg.act_type='clamped_swiglu_fp32', "
                f"got {moe_act_fn_cfg.act_type!r}"
            )

        self.layer_idx = layer_idx
        self.hidden_size = hidden_size
        self.hc_cfg = hc_cfg
        self.hidden_factor = hidden_factor
        self.initializer_range = initializer_range
        self.reference_numerics = reference_numerics
        self.ep_mesh = ep_mesh
        self.router_weight_in_activation = router_weight_in_activation
        self.n_shared_experts = n_shared_experts

        self.engram: DeepseekV41Engram | None = None
        if engram_cfg is not None and layer_idx in engram_cfg.layer_ids:
            self.engram = DeepseekV41Engram(
                hidden_size,
                hc_cfg.hc_mult,
                layer_idx=layer_idx,
                config=engram_cfg,
                rms_norm_eps=rms_norm_eps,
            )

        self.input_layernorm = RMSNorm(hidden_size, eps=rms_norm_eps, type=rms_norm_type)
        self.self_attn: nn.Module = attention_config.build(
            hidden_size=hidden_size,
            layer_idx=layer_idx,
            generate_config=generate_config,
            rope_scaling_cfg=rope_scaling_cfg,
            layer_type=layer_type,
            float8_cfg=float8_cfg,
        )
        self.attn_hc = SinglePassHC(hidden_size, hc_cfg, norm_eps=rms_norm_eps, initializer_range=initializer_range)
        self.post_attention_layernorm = RMSNorm(hidden_size, eps=rms_norm_eps, type=rms_norm_type)
        self.ffn_hc = SinglePassHC(hidden_size, hc_cfg, norm_eps=rms_norm_eps, initializer_range=initializer_range)

        gate = DeepseekV41Gate(
            hidden_size=hidden_size,
            n_routed_experts=n_routed_experts,
            num_experts_per_tok=num_experts_per_tok,
            router_config=router_config,
            gate_bias=gate_bias,
            router_compute_dtype=router_compute_dtype,
            router_projection_block_size=router_projection_block_size,
            vision_bias=vision_bias,
        )
        self.mlp = MoEFFN(
            config=MoEFFNConfig(
                hidden_size=hidden_size,
                moe_intermediate_size=moe_intermediate_size,
                n_routed_experts=n_routed_experts,
                num_experts_per_tok=num_experts_per_tok,
                n_shared_experts=n_shared_experts,
                with_shared_expert_gate=with_shared_expert_gate,
                hidden_act=hidden_act,
                swiglu_limit=swiglu_limit,
                act_in_fp32=act_in_fp32,
                mlp_bias=mlp_bias,
                gate_bias=gate_bias,
                moe_bias=moe_bias,
                hidden_factor=hidden_factor,
                router_config=router_config,
                router_compute_dtype=router_compute_dtype,
                router_projection_block_size=router_projection_block_size,
                moe_act_fn_cfg=moe_act_fn_cfg,
                router_weight_in_activation=router_weight_in_activation,
                dispatcher=dispatcher,
            ),
            layer_idx=layer_idx,
            ep_mesh=ep_mesh,
            expert_tp_mesh=expert_tp_mesh,
            ep_tp_mesh=ep_tp_mesh,
            float8_cfg=float8_cfg,
            generate_config=generate_config,
            gate_override=gate,
        )
        self.mlp.dispatcher.sum_in_expert_order = reference_numerics

        if reference_numerics:
            if clip_limit is None:
                raise ValueError("reference_numerics requires moe_act_fn_cfg.clip_limit")
            for module in self.modules():
                if isinstance(module, RMSNorm) and not module.zero_centered:
                    module.rms_norm_fn = reference.rms_norm
            self.mlp.experts.moe_act = partial(reference.routed_swiglu, limit=clip_limit)
            if self.mlp.shared_experts is not None and swiglu_limit is not None:
                self.mlp.shared_experts.act_fn = partial(reference.shared_swiglu, limit=swiglu_limit)

    @property
    def gate(self) -> nn.Module:
        """Router gate mounted inside ``self.mlp`` (alias for ``MoE`` helpers
        and callers)."""
        return self.mlp.gate

    @property
    def experts(self) -> MoEBlock:
        """Routed ``MoEBlock`` inside ``self.mlp``."""
        return self.mlp.experts

    @property
    def shared_experts(self) -> MoEMLP | None:
        """Shared ``MoEMLP`` inside ``self.mlp`` (or ``None``)."""
        return self.mlp.shared_experts

    @property
    def dispatcher(self) -> Any:
        """Dispatcher inside ``self.mlp``."""
        return self.mlp.dispatcher

    def forward(
        self,
        hidden_states: torch.Tensor | list[torch.Tensor],
        *,
        seq_ctx: SequenceContext | list[SequenceContext],
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | list[tuple[torch.Tensor, torch.Tensor]],
        layer_ctx: DeepseekV41LayerCtx | list[DeepseekV41LayerCtx | None] | None = None,
    ) -> LayerForwardOutput | list[LayerForwardOutput]:
        """Run one block on one tensor or a list of Domino micro-batches.

        Args:
            hidden_states: Residual streams ``[batch, sequence, hc_mult, hidden_size]`` (or per-micro-batch list).
            seq_ctx: Sequence context of the packed row(s).
            position_embeddings: ``(cos, sin)`` of the shared calling convention (unused by CSA² itself).
            layer_ctx: Typed cross-layer input (``pre_mix``, ``csa2_state``, ``capture_dspark_feature``,
                ``detach_dspark_feature``, optional ``router_layout`` mapping router outputs back to the
                caller's token positions), or per-micro-batch list. ``pre_mix=None`` selects the first
                stream only at the first layer.

        Returns:
            ``LayerForwardOutput`` for a single tensor input, or ``list[LayerForwardOutput]`` for a
            ``list[Tensor]`` micro-batch input; cross-layer payloads live in ``layer_extra``
            (:class:`DeepseekV41LayerExtra`).
        """
        if isinstance(hidden_states, list):
            n = len(hidden_states)
            assert isinstance(seq_ctx, list) and len(seq_ctx) == n
            assert isinstance(position_embeddings, list) and len(position_embeddings) == n
            if layer_ctx is not None:
                assert isinstance(layer_ctx, list) and len(layer_ctx) == n
            return forward_domino_moe_layer(
                self.mlp,
                hidden_states,
                seq_ctx_list=seq_ctx,
                position_embeddings_list=position_embeddings,
                before_mlp=self._before_mlp,
                after_mlp=self._after_mlp,
                layer_ctx_list=layer_ctx,
            )

        assert isinstance(seq_ctx, SequenceContext) and isinstance(position_embeddings, tuple)
        assert not isinstance(layer_ctx, list)
        s0, l_state = self.mlp.prepare_single_input(hidden_states)
        step = self._before_mlp(s0, seq_ctx=seq_ctx, pos_emb=position_embeddings, layer_ctx=layer_ctx)
        mlp_out, router_res = self.mlp(step.ffn_input, seq_ctx, layer_state=l_state, **step.router_kwargs)
        return self._after_mlp(mlp_out, router_res, step)

    def _before_mlp(
        self,
        streams_in: torch.Tensor,
        *,
        seq_ctx: SequenceContext,
        pos_emb: tuple[torch.Tensor, torch.Tensor],
        layer_ctx: DeepseekV41LayerCtx | None = None,
    ) -> PreMLPStep[_V41LayerState]:
        """Engram → attention site → FFN HC ``pre`` + norm，返回 ``PreMLPStep`` 交由
        ``self.mlp`` 路由与分发。"""
        l_ctx = layer_ctx if layer_ctx is not None else DeepseekV41LayerCtx()
        csa2_in = l_ctx.csa2_state
        streams = streams_in
        if self.engram is not None:
            if csa2_in is None or csa2_in.engram_hash_ids is None:
                raise ValueError("An Engram block requires the Engram hash rows in the CSA2 state")
            # 图像 span 的 token 不属于任何 n-gram，也不接收 Engram 注入。
            token_mask = csa2_in.token_valid
            if csa2_in.image_mask is not None:
                token_mask = ~csa2_in.image_mask if token_mask is None else token_mask & ~csa2_in.image_mask
            streams = self.engram(
                streams,
                csa2_in.engram_hash_ids[:, :, self.engram.layer_hash_index],
                token_mask=token_mask,
            )

        dspark_feature = None
        if l_ctx.capture_dspark_feature:
            captured = streams.detach() if l_ctx.detach_dspark_feature else streams
            dspark_feature = captured.mean(dim=-2)

        shard = getattr(csa2_in, "shard", None) if csa2_in is not None else None
        projection_rows = shard.maps.length if (self.reference_numerics and shard is not None) else None

        incoming = l_ctx.pre_mix
        if incoming is None:
            incoming = torch.zeros(*streams.shape[:2], self.hc_cfg.hc_mult, dtype=torch.float32, device=streams.device)
            incoming[..., 0] = 1.0
        attn_in, attn_state = self.attn_hc.pre(streams, incoming_pre=incoming, projection_block_size=projection_rows)
        attn_outputs: dict[str, Any] = cast(
            Any,
            self.self_attn(
                hidden_states=self.input_layernorm(attn_in),
                position_embeddings=pos_emb,
                seq_ctx=seq_ctx,
                csa2_state=csa2_in,
                reference_numerics=self.reference_numerics,
            ),
        )
        attn_out = attn_outputs["projected_output"]
        streams_mid = (
            reference.hc_post(attn_out, attn_state.streams, attn_state.post, attn_state.comb)
            if self.reference_numerics
            else self.attn_hc.post(attn_out, attn_state)
        )

        ffn_in, ffn_state = self.ffn_hc.pre(
            streams_mid, incoming_pre=attn_state.next_pre, projection_block_size=projection_rows
        )
        moe_input = self.post_attention_layernorm(ffn_in)
        return PreMLPStep(
            ffn_input=moe_input,
            state=_V41LayerState(
                ffn_state,
                cast(CSA2State, attn_outputs["csa2_state"]),
                dspark_feature,
                l_ctx.router_layout,
                l_ctx.restore_router_logits,
                l_ctx.restore_router_weights,
            ),
            router_kwargs={
                "image_mask": None if csa2_in is None else csa2_in.image_mask,
                "projection_block_size": projection_rows,
            },
        )

    def _after_mlp(
        self, mlp_out: torch.Tensor, router_results: RouterResults, step: PreMLPStep[_V41LayerState]
    ) -> LayerForwardOutput:
        """把 ``MoEFFN`` 合并输出写回单遍 HC 残差流，并封装跨层 ``DeepseekV41LayerExtra``。"""
        st = step.state.ffn_state
        out = (
            reference.hc_post(mlp_out, st.streams, st.post, st.comb)
            if self.reference_numerics
            else self.ffn_hc.post(mlp_out, st)
        )
        return LayerForwardOutput(
            hidden_states=out,
            router_results=_restore_router_results(
                router_results,
                step.state.router_layout,
                restore_logits=step.state.restore_router_logits,
                restore_weights=step.state.restore_router_weights,
            ),
            layer_extra=DeepseekV41LayerExtra(
                pre_mix=st.next_pre,
                csa2_state=step.state.csa2_state,
                dspark_feature=step.state.dspark_feature,
            ),
        )
