# Copyright (c) OpenMMLab. All rights reserved.
"""DeepSeek-V4.1 decoder layer composed from 8A building blocks.

Single-pass mHC 围绕 CSA² 注意力和 MoEFFN 组织：每个子层站点从进入它的流预测一次 ``(pre, post, comb)``，
用 ``post``/``comb`` 写回自己的子层输出，把自己的 ``next_pre`` 交给下一站折叠残差流。跨层通过
``pre_mix``（FP32）与纯张量 ``CSA2Carry`` 传递动态状态，只读元数据放 ``CSA2StaticMeta``。

本层继承 ``DecoderLayerContract`` 并组合 Layer 1 的 ``MoEFFN``（挂在 ``self.mlp``）、
``SinglePassHC``（``self.attn_hc`` / ``self.ffn_hc``）和 ``CSA2Attention``（``self.self_attn``），
继承 ``DecoderLayerContract`` 并组合 MoE/HC 子模块，不依赖类级 attach 参数注入。
"""

from collections.abc import Callable
from typing import Any, NamedTuple, cast

import torch
import torch.nn as nn
from torch.distributed.device_mesh import DeviceMesh

from xtuner.v1.data_proto import SequenceContext
from xtuner.v1.module.residual import SinglePassHC, SinglePassHCConfig
from xtuner.v1.module.residual.hyper_connection import _SinglePassHCState
from xtuner.v1.module.router.noaux_router import NoAuxRouterConfig
from xtuner.v1.module_core.decoder_layer.contract import AttentionOutput, DecoderLayerContract, RouterResults
from xtuner.v1.module_core.decoder_layer.moe_components import MoEActFnConfig, MoEBlock, MoEMLP
from xtuner.v1.module_core.decoder_layer.moe_ffn import (
    LayerForwardOutput,
    MoEFFN,
    MoEFFNConfig,
    PreMLPStep,
    forward_domino_moe_layer,
)
from xtuner.v1.module_core.rms_norm import RMSNorm, RMSNormConfig
from xtuner.v1.ops_core.base import use_hf_oracle

from .csa2.sequence import AlignedRow, CSA2Carry, CSA2StaticMeta, ShardAlignedRow
from .engram import DeepseekV41Engram
from .router import DeepseekV41Gate, DeepseekV41NoAuxRouterConfig


__all__ = [
    "DeepseekV41DecoderLayer",
    "DeepseekV41LayerCtx",
    "DeepseekV41LayerExtra",
]


class DeepseekV41LayerCtx(NamedTuple):
    """Single typed cross-layer input for ``DeepseekV41DecoderLayer``."""

    pre_mix: torch.Tensor | None = None
    static_meta: CSA2StaticMeta | None = None
    carry: CSA2Carry | None = None
    capture_dspark_feature: bool = False
    detach_dspark_feature: bool = True
    engram_embeddings: torch.Tensor | None = None


class DeepseekV41LayerExtra(NamedTuple):
    """PyTree-native cross-layer dynamic outputs stored in ``LayerForwardOutput.layer_extra``."""

    pre_mix: torch.Tensor  # FP32 [batch, sequence, hc_mult]: the next site collapses with it
    csa2_carry: CSA2Carry  # pure-tensor main KV, index keys and selection for the following layers
    dspark_feature: torch.Tensor | None = None  # optional [batch, sequence, hidden_size] pre-attention stream mean


class _V41LayerState(NamedTuple):
    ffn_state: _SinglePassHCState
    csa2_carry: CSA2Carry
    dspark_feature: torch.Tensor | None
    router_layout: AlignedRow | ShardAlignedRow | None = None


def _restore_router_results(
    router_results: RouterResults, layout: AlignedRow | ShardAlignedRow | None
) -> RouterResults:
    # 仅浅拷贝还原路由三项 token 维布局，topk_weights 等激活内已消费字段保持原引用
    if layout is None:
        return router_results
    restored = router_results.copy()
    restored["logits"] = layout.restore_tokens(router_results["logits"])
    restored["router_weights"] = layout.restore_tokens(router_results["router_weights"])
    restored["topk_ids"] = layout.restore_tokens(router_results["topk_ids"])
    return restored


_UNSET = object()


def build_v41_layer_components(
    config: Any,
    layer_idx: int,
    *,
    attention: nn.Module | None = None,
    attention_config: Any | None = None,
    hc_cfg: SinglePassHCConfig | None = None,
    engram_cfg: Any = _UNSET,
    router_config: DeepseekV41NoAuxRouterConfig | NoAuxRouterConfig | None = None,
    moe_act_fn_cfg: MoEActFnConfig | None = None,
    num_experts_per_tok: int | None = None,
    n_routed_experts: int | None = None,
    ep_mesh: DeviceMesh | None = None,
    expert_tp_mesh: DeviceMesh | None = None,
    ep_tp_mesh: DeviceMesh | None = None,
    layer_type: str = "full_attention",
    vision_bias: bool | None = None,
) -> dict[str, Any]:
    """Build the 8 component slots of one DeepSeek-V4.1 decoder layer from model config."""
    hc = hc_cfg or config.hc
    if hasattr(config, "to_moe_ffn_config"):
        moe_cfg = config.to_moe_ffn_config()
        updates: dict[str, Any] = {}
        if n_routed_experts is not None:
            updates["n_routed_experts"] = n_routed_experts
        if num_experts_per_tok is not None:
            updates["num_experts_per_tok"] = num_experts_per_tok
        if router_config is not None:
            updates["router_config"] = router_config
        if moe_act_fn_cfg is not None:
            updates["moe_act_fn_cfg"] = moe_act_fn_cfg
        if updates:
            moe_cfg = moe_cfg.model_copy(update=updates)
    else:
        # 仅兼容无嵌套配置的轻量测试替身（SimpleNamespace）：真实模型配置一律走 to_moe_ffn_config()。
        router_cfg = router_config if router_config is not None else config.router
        act_cfg = moe_act_fn_cfg if moe_act_fn_cfg is not None else config.moe_act_fn_cfg
        n_routed = config.n_routed_experts if n_routed_experts is None else n_routed_experts
        top_k = config.num_experts_per_tok if num_experts_per_tok is None else num_experts_per_tok
        moe_cfg = MoEFFNConfig(
            hidden_size=config.hidden_size,
            moe_intermediate_size=config.moe_intermediate_size,
            n_routed_experts=n_routed,
            num_experts_per_tok=top_k,
            n_shared_experts=config.n_shared_experts,
            with_shared_expert_gate=config.with_shared_expert_gate,
            hidden_act=config.hidden_act,
            swiglu_limit=getattr(config, "swiglu_limit", None),
            act_in_fp32=getattr(config, "act_in_fp32", True),
            mlp_bias=config.mlp_bias,
            gate_bias=config.gate_bias,
            moe_bias=config.moe_bias,
            hidden_factor=config.hidden_factor,
            router_config=router_cfg,
            router_compute_dtype=config.router_compute_dtype,
            router_projection_block_size=config.router_projection_block_size,
            moe_act_fn_cfg=act_cfg,
            router_weight_in_activation=getattr(config, "router_weight_in_activation", True),
            dispatcher=config.dispatcher,
        )
    act_cfg = moe_cfg.moe_act_fn_cfg
    if moe_cfg.router_weight_in_activation and not act_cfg.takes_router_weights:
        raise ValueError(
            "router_weight_in_activation requires moe_act_fn_cfg.act_type='clamped_swiglu_fp32', "
            f"got {act_cfg.act_type!r}"
        )

    op_cfg = getattr(config, "op_cfg", None)
    if attention is None:
        attn_cfg = attention_config if attention_config is not None else config.attention
        attention = attn_cfg.build(
            hidden_size=config.hidden_size,
            layer_idx=layer_idx,
            generate_config=config.generate_config,
            rope_scaling_cfg=config.rope_scaling_cfg,
            layer_type=layer_type if layer_type in ("full_attention", "sliding_attention") else None,
            float8_cfg=config.float8_cfg,
            op_cfg=op_cfg,
        )

    if hasattr(config, "to_rms_norm_config"):
        norm_cfg = config.to_rms_norm_config()
    else:
        norm_cfg = RMSNormConfig(hidden_size=config.hidden_size, eps=config.rms_norm_eps, type=config.rms_norm_type)
    input_layernorm = norm_cfg.build(op_cfg=op_cfg)
    post_attention_layernorm = norm_cfg.build(op_cfg=op_cfg)
    attn_hc = SinglePassHC(
        config.hidden_size,
        hc,
        norm_eps=config.rms_norm_eps,
        initializer_range=config.initializer_range,
        op_cfg=op_cfg,
    )
    ffn_hc = SinglePassHC(
        config.hidden_size,
        hc,
        norm_eps=config.rms_norm_eps,
        initializer_range=config.initializer_range,
        op_cfg=op_cfg,
    )

    engram: DeepseekV41Engram | None = None
    resolved_engram_cfg = config.engram if engram_cfg is _UNSET else engram_cfg
    if resolved_engram_cfg is not None and layer_idx in resolved_engram_cfg.layer_ids:
        engram = DeepseekV41Engram(
            config.hidden_size,
            hc.hc_mult,
            layer_idx=layer_idx,
            config=resolved_engram_cfg,
            rms_norm_eps=config.rms_norm_eps,
        )

    gate = DeepseekV41Gate(
        hidden_size=config.hidden_size,
        n_routed_experts=moe_cfg.n_routed_experts,
        num_experts_per_tok=moe_cfg.num_experts_per_tok,
        router_config=cast(DeepseekV41NoAuxRouterConfig | NoAuxRouterConfig, moe_cfg.router_config),
        gate_bias=moe_cfg.gate_bias,
        router_compute_dtype=moe_cfg.router_compute_dtype,
        router_projection_block_size=moe_cfg.router_projection_block_size,
        vision_bias=vision_bias,
    )
    mlp = moe_cfg.build(
        layer_idx=layer_idx,
        ep_mesh=ep_mesh,
        expert_tp_mesh=expert_tp_mesh,
        ep_tp_mesh=ep_tp_mesh,
        float8_cfg=config.float8_cfg,
        generate_config=config.generate_config,
        gate_override=gate,
        op_cfg=op_cfg,
    )

    return {
        "attention": attention,
        "mlp": mlp,
        "attn_hc": attn_hc,
        "ffn_hc": ffn_hc,
        "input_layernorm": input_layernorm,
        "post_attention_layernorm": post_attention_layernorm,
        "engram": engram,
        "layer_type": layer_type,
        "hidden_factor": config.hidden_factor,
    }


class DeepseekV41DecoderLayer(DecoderLayerContract):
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
    """

    # 主干和 DSpark 都会跨层传递 FP32 的 pre_mix。FSDP 若把它转成 BF16，层内再转回 FP32 也会丢精度。
    fsdp_cast_forward_inputs = False

    def __init__(
        self,
        layer_idx: int,
        *,
        attention: nn.Module,
        mlp: MoEFFN,
        attn_hc: SinglePassHC,
        ffn_hc: SinglePassHC,
        input_layernorm: RMSNorm,
        post_attention_layernorm: RMSNorm,
        engram: DeepseekV41Engram | None = None,
        layer_type: str = "default",
        hidden_factor: float = 1.0,
    ) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.layer_type: str = layer_type or "default"
        self.hidden_size = int(input_layernorm.weight.numel())
        self.hc_cfg = SinglePassHCConfig(
            hc_mult=attn_hc.hc_mult,
            hc_eps=attn_hc.hc_eps,
            hc_sinkhorn_iters=attn_hc.hc_sinkhorn_iters,
            projection_block_size=attn_hc.projection_block_size,
        )
        self.hidden_factor = hidden_factor
        self.initializer_range = attn_hc.initializer_range
        self.engram = engram
        self.input_layernorm = input_layernorm
        self.self_attn = attention
        self.attn_hc = attn_hc
        self.post_attention_layernorm = post_attention_layernorm
        self.ffn_hc = ffn_hc
        self.mlp = mlp

    @property
    def gate(self) -> nn.Module:
        """Router gate mounted inside ``self.mlp`` (alias for ``MoE`` helpers and callers)."""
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
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | list[tuple[torch.Tensor, torch.Tensor]] | None = None,
        layer_ctx: DeepseekV41LayerCtx | list[DeepseekV41LayerCtx | None] | None = None,
    ) -> LayerForwardOutput | list[LayerForwardOutput]:
        """Run one block on one tensor or a list of Domino micro-batches.

        Args:
            hidden_states: Residual streams ``[batch, sequence, hc_mult, hidden_size]`` (or per-micro-batch list).
            seq_ctx: Sequence context of the packed row(s).
            position_embeddings: ``(cos, sin)`` of the shared calling convention (unused by CSA² itself).
            layer_ctx: Typed cross-layer input (``pre_mix``, ``static_meta``, ``carry``,
                ``capture_dspark_feature``, ``detach_dspark_feature``); the read-only
                ``static_meta.plan`` restores router outputs to the caller's token positions, or
                per-micro-batch list. ``pre_mix=None`` selects the first stream only at the first
                layer.

        Returns:
            ``LayerForwardOutput`` for a single tensor input, or ``list[LayerForwardOutput]`` for a
            ``list[Tensor]`` micro-batch input; cross-layer payloads live in ``layer_extra``
            (:class:`DeepseekV41LayerExtra`).
        """
        if isinstance(hidden_states, list):
            n = len(hidden_states)
            assert isinstance(seq_ctx, list) and len(seq_ctx) == n
            assert position_embeddings is None or (
                isinstance(position_embeddings, list) and len(position_embeddings) == n
            )
            if layer_ctx is not None:
                assert isinstance(layer_ctx, list) and len(layer_ctx) == n
            pos_list = cast("list[Any]", position_embeddings) if position_embeddings is not None else [None] * n
            return forward_domino_moe_layer(
                self.mlp,
                hidden_states,
                seq_ctx_list=seq_ctx,
                position_embeddings_list=pos_list,
                before_mlp=self._before_mlp,
                after_mlp=self._after_mlp,
                layer_ctx_list=layer_ctx,
            )

        assert isinstance(seq_ctx, SequenceContext) and (
            position_embeddings is None or isinstance(position_embeddings, tuple)
        )
        assert not isinstance(layer_ctx, list)
        s0, l_state = self.mlp.prepare_single_input(hidden_states)
        step = self._before_mlp(s0, seq_ctx=seq_ctx, pos_emb=position_embeddings, layer_ctx=layer_ctx)
        mlp_out, router_res = self.mlp(
            step.ffn_input,
            seq_ctx,
            shared_input=step.shared_input,
            layer_state=l_state,
            route_step_idx=step.route_step_idx,
            **step.router_kwargs,
        )
        return self._after_mlp(mlp_out, router_res, step)

    def _default_pre_mix(self, streams: torch.Tensor) -> torch.Tensor:
        """默认第 0 流独热折叠权重（主干首层与草稿首段共用）。"""
        incoming = torch.zeros(*streams.shape[:2], self.hc_cfg.hc_mult, dtype=torch.float32, device=streams.device)
        incoming[..., 0] = 1.0
        return incoming

    def _run_attn_and_ffn_pre(
        self,
        streams: torch.Tensor,
        *,
        incoming_pre: torch.Tensor | None,
        projection_rows: int | None,
        run_attn: Callable[[torch.Tensor], tuple[torch.Tensor, Any]],
    ) -> tuple[torch.Tensor, _SinglePassHCState, Any]:
        """执行 attn_hc.pre → input_layernorm → 注意力 → attn_hc.post → ffn_hc.pre → post_attention_layernorm。"""
        pre = self._default_pre_mix(streams) if incoming_pre is None else incoming_pre
        attn_in, attn_state = self.attn_hc.pre(streams, incoming_pre=pre, projection_block_size=projection_rows)
        attn_out, attn_extra = run_attn(self.input_layernorm(attn_in))
        streams_mid = self.attn_hc.post(attn_out, attn_state)
        ffn_in, ffn_state = self.ffn_hc.pre(
            streams_mid, incoming_pre=attn_state.next_pre, projection_block_size=projection_rows
        )
        return self.post_attention_layernorm(ffn_in), ffn_state, attn_extra

    def _run_single_mhc_moe(
        self,
        hidden_states: torch.Tensor,
        *,
        incoming_pre: torch.Tensor | None,
        projection_rows: int | None,
        run_attn: Callable[[torch.Tensor], tuple[torch.Tensor, Any]],
        seq_ctx: SequenceContext | None = None,
        router_kwargs: dict[str, Any] | None = None,
    ) -> tuple[torch.Tensor, _SinglePassHCState, RouterResults, Any]:
        """单批 mHC + 注意力 + MoE + 写回残差流（主干与 DSpark 草稿段共用）。"""
        streams_in, l_state = self.mlp.prepare_single_input(hidden_states)
        moe_input, ffn_state, attn_extra = self._run_attn_and_ffn_pre(
            streams_in,
            incoming_pre=incoming_pre,
            projection_rows=projection_rows,
            run_attn=run_attn,
        )
        mlp_kwargs = {"projection_block_size": projection_rows, **(router_kwargs or {})}
        mlp_out, router_results = self.mlp(moe_input, seq_ctx, layer_state=l_state, **mlp_kwargs)
        return self.ffn_hc.post(mlp_out, ffn_state), ffn_state, router_results, attn_extra

    def _before_mlp(
        self,
        streams_in: torch.Tensor,
        *,
        seq_ctx: SequenceContext,
        pos_emb: tuple[torch.Tensor, torch.Tensor] | None = None,
        layer_ctx: DeepseekV41LayerCtx | None = None,
    ) -> PreMLPStep[_V41LayerState]:
        """Engram → attention site → FFN HC ``pre`` + norm，返回 ``PreMLPStep`` 交由 ``self.mlp`` 路由与分发。"""
        l_ctx = layer_ctx if layer_ctx is not None else DeepseekV41LayerCtx()
        static_meta = l_ctx.static_meta
        streams = streams_in
        if self.engram is not None:
            if static_meta is None or static_meta.engram_hash_ids is None:
                raise ValueError("An Engram block requires the Engram hash rows in the CSA2 static metadata")
            # 图像 span 的 token 不属于任何 n-gram，也不接收 Engram 注入。
            token_mask = static_meta.token_valid
            if static_meta.image_mask is not None:
                token_mask = ~static_meta.image_mask if token_mask is None else token_mask & ~static_meta.image_mask
            streams = self.engram(
                streams,
                static_meta.engram_hash_ids[:, :, self.engram.layer_hash_index],
                token_mask=token_mask,
                precomputed_embeddings=l_ctx.engram_embeddings,
            )

        dspark_feature = None
        if l_ctx.capture_dspark_feature:
            captured = streams.detach() if l_ctx.detach_dspark_feature else streams
            dspark_feature = captured.mean(dim=-2)

        oracle = use_hf_oracle()
        shard = getattr(static_meta, "shard", None) if static_meta is not None else None
        # Oracle 模式下对齐未切分全行宽 GEMM（若配置了固定 projection_block_size，在 Oracle 下自动让位于全行宽或 0）
        projection_rows = shard.maps.length if (oracle and shard is not None) else (0 if oracle else None)

        def _run_csa2(normed: torch.Tensor) -> tuple[torch.Tensor, CSA2Carry]:
            attn_outputs = cast(
                AttentionOutput,
                self.self_attn(
                    hidden_states=normed,
                    position_embeddings=pos_emb,
                    seq_ctx=seq_ctx,
                    static_meta=static_meta,
                    carry=l_ctx.carry,
                ),
            )
            return attn_outputs.projected_output, cast(CSA2Carry, attn_outputs.layer_extra)

        moe_input, ffn_state, csa2_carry = self._run_attn_and_ffn_pre(
            streams,
            incoming_pre=l_ctx.pre_mix,
            projection_rows=projection_rows,
            run_attn=_run_csa2,
        )
        # 布局信息挂在普通 __slots__ static_meta 上，重入 AC tree_flatten 不会展开 plan 静态索引字段。
        router_layout = getattr(static_meta, "plan", None) if static_meta is not None else None
        return PreMLPStep(
            ffn_input=moe_input,
            state=_V41LayerState(ffn_state, csa2_carry, dspark_feature, router_layout),
            router_kwargs={
                "image_mask": None if static_meta is None else static_meta.image_mask,
                "projection_block_size": projection_rows,
            },
        )

    def _after_mlp(
        self, mlp_out: torch.Tensor, router_results: RouterResults, step: PreMLPStep[_V41LayerState]
    ) -> LayerForwardOutput:
        """把 ``MoEFFN`` 合并输出写回单遍 HC 残差流，并封装跨层 ``DeepseekV41LayerExtra``。"""
        st = step.state.ffn_state
        out = self.ffn_hc.post(mlp_out, st)
        return LayerForwardOutput(
            hidden_states=out,
            router_results=_restore_router_results(router_results, step.state.router_layout),
            layer_extra=DeepseekV41LayerExtra(
                pre_mix=st.next_pre,
                csa2_carry=step.state.csa2_carry,
                dspark_feature=step.state.dspark_feature,
            ),
        )
