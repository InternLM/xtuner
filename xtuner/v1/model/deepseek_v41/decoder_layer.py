# Copyright (c) OpenMMLab. All rights reserved.
"""DeepSeek-V4.1 decoder layer composed from 8A building blocks.

Single-pass mHC 围绕 CSA² 注意力和 MoEFFN 组织：每个子层站点从进入它的流预测一次 ``(pre, post, comb)``，
用 ``post``/``comb`` 写回自己的子层输出，把自己的 ``next_pre`` 交给下一站折叠残差流。跨层通过
``pre_mix``（FP32）与纯张量 ``CSA2Carry`` 传递动态状态，只读元数据放 ``CSA2StaticMeta``。

本层继承 ``DecoderLayerContract`` 并组合 Layer 1 的 ``MoEFFN``（挂在 ``self.mlp``）、
``SinglePassHC``（``self.attn_hc`` / ``self.mlp_hc``）和 ``CSA2Attention``（``self.self_attn``），
继承 ``DecoderLayerContract`` 并组合 MoE/HC 子模块，不依赖类级 attach 参数注入。
"""

from typing import Any, ClassVar, NamedTuple, cast

import torch
import torch.nn as nn
from torch.distributed.device_mesh import DeviceMesh

from xtuner.v1.data_proto import SequenceContext
from xtuner.v1.module.decoder_layer.contract import (
    AttentionOutput,
    LayerForwardOutput,
    MoEInput,
    PositionEmbeddings,
    RouterResults,
)
from xtuner.v1.module.decoder_layer.moe_components import MoEActFnConfig, MoEBlock, MoEMLP
from xtuner.v1.module.decoder_layer.moe_ffn import MoEFFN, MoEFFNConfig
from xtuner.v1.module.decoder_layer.standard_decoder_layer import BaseMoEDecoderLayer
from xtuner.v1.module.residual import SinglePassHC, SinglePassHCConfig
from xtuner.v1.module.residual.hyper_connection import _SinglePassHCState
from xtuner.v1.module.rms_norm import RMSNorm, RMSNormConfig
from xtuner.v1.module.router.noaux_router import NoAuxRouterConfig
from xtuner.v1.ops.base import use_hf_oracle

from .csa2.sequence import AlignedRow, CSA2Carry, CSA2StaticMeta, ShardAlignedRow
from .engram import DeepseekV41Engram
from .router import DeepseekV41Gate, DeepseekV41NoAuxRouterConfig


__all__ = [
    "DeepseekV41DecoderLayer",
    "DeepseekV41StaticMeta",
    "V41LayerCarry",
]


class DeepseekV41StaticMeta(CSA2StaticMeta):
    """Plain ``__slots__`` per-forward metadata: never ``@dataclass`` nor a
    PyTree node.

    Extends :class:`CSA2StaticMeta` with the row plan, embedding dtype, and DSpark capture config.
    """

    __slots__ = ("plan", "embed_dtype", "dspark_capture_layers", "detach_dspark_target", "hash_ready_event")

    def __init__(
        self,
        state: CSA2StaticMeta,
        plan: AlignedRow | ShardAlignedRow | None = None,
        *,
        embed_dtype: torch.dtype = torch.bfloat16,
        dspark_capture_layers: frozenset[int] = frozenset(),
        detach_dspark_target: bool = True,
        hash_ready_event: torch.cuda.Event | None = None,
    ) -> None:
        super().__init__(
            token_valid=state.token_valid,
            seq_ids=state.seq_ids,
            image_mask=state.image_mask,
            doc_offsets=state.doc_offsets,
            doc_spans=state.doc_spans,
            engram_hash_ids=state.engram_hash_ids,
            row_token_valid=state.row_token_valid,
            row_seq_ids=state.row_seq_ids,
            query_start=state.query_start,
            shard=state.shard,
            position_ids=state.position_ids,
        )
        self.plan = plan
        self.embed_dtype = embed_dtype
        self.dspark_capture_layers = dspark_capture_layers
        self.detach_dspark_target = detach_dspark_target
        self.hash_ready_event = hash_ready_event


class V41LayerCarry(NamedTuple):
    """Pure-tensor cross-layer dynamic carry tracked by reentrant activation
    checkpointing.

    ``engram_embeddings`` is populated only at Engram layers by ``StackHooks.before_layer`` outside
    ``CheckpointWrapper`` and cleared back to ``None`` in ``next_carry`` so downstream layers hold
    zero stale Engram tensors.
    """

    pre_mix: torch.Tensor | None = None
    csa2: CSA2Carry = CSA2Carry()
    engram_embeddings: torch.Tensor | None = None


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
    """Build the 8 component slots of one DeepSeek-V4.1 decoder layer from
    model config."""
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
    mlp_hc = SinglePassHC(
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
        "mlp_hc": mlp_hc,
        "input_layernorm": input_layernorm,
        "post_attention_layernorm": post_attention_layernorm,
        "engram": engram,
        "layer_type": layer_type,
        "hidden_factor": config.hidden_factor,
    }


class DeepseekV41DecoderLayer(
    BaseMoEDecoderLayer[
        CSA2StaticMeta,
        V41LayerCarry,
        tuple[_SinglePassHCState, AlignedRow | ShardAlignedRow | None],
    ]
):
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
    fsdp_cast_forward_inputs: ClassVar[bool] = False

    def __init__(
        self,
        layer_idx: int,
        *,
        attention: nn.Module,
        mlp: MoEFFN,
        attn_hc: SinglePassHC,
        mlp_hc: SinglePassHC,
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
        self.mlp_hc = mlp_hc
        self.mlp = mlp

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

    mlp: MoEFFN

    def _default_pre_mix(self, streams: torch.Tensor) -> torch.Tensor:
        """默认第 0 流独热折叠权重（主干首层与草稿首段共用）。"""
        incoming = torch.zeros(*streams.shape[:2], self.hc_cfg.hc_mult, dtype=torch.float32, device=streams.device)
        incoming[..., 0] = 1.0
        return incoming

    def _before_mlp(
        self,
        streams_in: torch.Tensor,
        *,
        seq_ctx: SequenceContext,
        pos_emb: PositionEmbeddings | None = None,
        static_meta: CSA2StaticMeta | None = None,
        carry: V41LayerCarry | None = None,
    ) -> tuple[
        MoEInput,
        tuple[_SinglePassHCState, AlignedRow | ShardAlignedRow | None],
        V41LayerCarry,
        torch.Tensor | None,
    ]:
        """Engram → DSpark 特征采样 → CSA² 注意力 → FFN HC ``pre`` + norm，返回扁平四元组供
        ``BaseMoEDecoderLayer`` 编排。"""
        cur_carry = carry if carry is not None else V41LayerCarry()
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
                precomputed_embeddings=cur_carry.engram_embeddings,
            )

        tap_feature: torch.Tensor | None = None
        if isinstance(static_meta, DeepseekV41StaticMeta) and self.layer_idx in static_meta.dspark_capture_layers:
            captured = streams.detach() if static_meta.detach_dspark_target else streams
            tap_feature = captured.mean(dim=-2)

        oracle = use_hf_oracle()
        shard = static_meta.shard if static_meta is not None else None
        # Oracle 模式下对齐未切分全行宽 GEMM（若配置了固定 projection_block_size，在 Oracle 下自动让位于全行宽或 0）
        projection_rows = shard.maps.length if (oracle and shard is not None) else (0 if oracle else None)

        pre = self._default_pre_mix(streams) if cur_carry.pre_mix is None else cur_carry.pre_mix
        attn_in, attn_state = self.attn_hc.pre(streams, incoming_pre=pre, projection_block_size=projection_rows)
        attn_outputs = cast(
            AttentionOutput,
            self.self_attn(
                hidden_states=self.input_layernorm(attn_in),
                position_embeddings=pos_emb,
                seq_ctx=seq_ctx,
                static_meta=static_meta,
                carry=cur_carry.csa2,
            ),
        )
        csa2_carry = cast(CSA2Carry, attn_outputs.layer_extra)
        streams_mid = self.attn_hc.post(attn_outputs.projected_output, attn_state)
        ffn_in, ffn_state = self.mlp_hc.pre(
            streams_mid, incoming_pre=attn_state.next_pre, projection_block_size=projection_rows
        )
        moe_input = self.post_attention_layernorm(ffn_in)
        # 布局信息挂在普通 __slots__ static_meta 上，重入 AC tree_flatten 不会展开 plan 静态索引字段。
        router_layout = static_meta.plan if isinstance(static_meta, DeepseekV41StaticMeta) else None
        # engram_embeddings 已在本层消费完毕，next_carry 立刻清空为 None，确保下游层 0 持有且 AC 帧不保留。
        next_carry = V41LayerCarry(pre_mix=ffn_state.next_pre, csa2=csa2_carry, engram_embeddings=None)
        return (
            MoEInput(
                ffn_input=moe_input,
                router_kwargs={
                    "image_mask": None if static_meta is None else static_meta.image_mask,
                    "projection_block_size": projection_rows,
                },
            ),
            (ffn_state, router_layout),
            next_carry,
            tap_feature,
        )

    def _after_mlp(
        self,
        mlp_out: torch.Tensor,
        router_results: RouterResults | None,
        mlp_state: tuple[_SinglePassHCState, AlignedRow | ShardAlignedRow | None],
        next_carry: V41LayerCarry | None,
        tap_feature: torch.Tensor | None,
    ) -> LayerForwardOutput:
        """把 ``MoEFFN`` 合并输出写回单遍 HC 残差流，并直出 ``next_carry`` 与
        ``tap_feature``。"""
        ffn_state, router_layout = mlp_state
        out = self.mlp_hc.post(mlp_out, ffn_state)
        restored_rr = _restore_router_results(router_results, router_layout) if router_results is not None else None
        return LayerForwardOutput(
            hidden_states=out,
            router_results=restored_rr,
            next_carry=next_carry,
            tap_feature=tap_feature,
        )
