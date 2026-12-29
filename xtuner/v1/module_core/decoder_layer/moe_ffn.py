# Copyright (c) OpenMMLab. All rights reserved.
"""Standalone ``MoEFFN`` module (ADR-0002, Option 3B, Stage 1 PR 1.2).

``MoEFFN`` is a true ``nn.Module`` mounted at ``layer.mlp`` (symmetric with dense ``mlp``) owning
``gate``, ``experts`` (``MoEBlock``), ``shared_experts``, ``shared_expert_gate`` and ``dispatcher``.
Single-batch forward calls standard ``self.mlp(ffn_input, seq_ctx)`` inline in the decoder layer;
micro-batch Domino delegates to ``forward_domino_moe_layer`` without callback inversion.

Import boundary: lives in ``xtuner/v1/module_core/`` and never imports ``xtuner/v1/module/`` or ``xtuner/v1/model/``.
"""

from collections.abc import Callable, Mapping, Sequence
from typing import Any, Generic, Literal, NamedTuple, TypeVar, cast, overload

import torch
import torch.nn as nn
from pydantic import BaseModel, ConfigDict, Field
from torch.distributed.device_mesh import DeviceMesh

from xtuner.v1.config.generate import GenerateConfig
from xtuner.v1.data_proto import SequenceContext
from xtuner.v1.float8 import Float8Config
from xtuner.v1.module_core.decoder_layer.contract import RouterConfig, RouterResults
from xtuner.v1.module_core.decoder_layer.moe_components import (
    MoEActFnConfig,
    MoEBlock,
    MoEGate,
    MoEMLP,
    _prepare_rollout_routed_experts_for_router,
)
from xtuner.v1.module_core.dispatcher import build_dispatcher
from xtuner.v1.module_core.dispatcher.base import NaiveDispatcher
from xtuner.v1.module_core.linear import build_linear
from xtuner.v1.ops_core.base import OpBackendConfig, resolve_backend_choice


StateT = TypeVar("StateT")


class LayerForwardOutput(NamedTuple):
    """Explicit PyTree-native decoder-layer output (zero dict key guessing or collision)."""

    hidden_states: torch.Tensor
    router_results: RouterResults | None = None
    layer_extra: Any = None


class PreMLPStep(Generic[StateT]):
    """Explicit typed handoff between ``_before_mlp``, ``MoEFFN``, and ``_after_mlp`` (zero ``getattr`` reflection)."""

    __slots__ = ("ffn_input", "state", "shared_input", "route_step_idx", "router_kwargs")

    def __init__(
        self,
        ffn_input: torch.Tensor,
        state: StateT,
        *,
        shared_input: torch.Tensor | None = None,
        route_step_idx: int | None = None,
        router_kwargs: Mapping[str, Any] | None = None,
    ) -> None:
        self.ffn_input = ffn_input
        self.state = state
        # 预留给 Latent MoE 等 routed/shared 输入不同的模型在 Domino Loop 3 异步重叠；None 时默认复用 ffn_input
        self.shared_input = shared_input
        # 预留 route_step_idx：服务未来 Looped 层按执行步做 RL 路由回放；None 时默认沿用物理 layer_idx
        self.route_step_idx = route_step_idx
        self.router_kwargs: Mapping[str, Any] = router_kwargs if router_kwargs is not None else {}


class DispatchTicket(NamedTuple):
    """Per-micro-batch pre-dispatch handle preserving Autograd ``sequence_nr_`` interleaving in Domino."""

    ffn_input: torch.Tensor
    router_results: RouterResults
    pre_dispatched: Any
    shared_input: torch.Tensor | None = None  # None -> 默认复用 ffn_input


class MoEMeshContext:
    """Plain ``__slots__`` container of MoE EP/ETP meshes passed at ``build`` time."""

    __slots__ = ("ep_mesh", "expert_tp_mesh", "ep_tp_mesh", "ep_runtime")

    def __init__(
        self,
        ep_mesh: DeviceMesh | None = None,
        expert_tp_mesh: DeviceMesh | None = None,
        ep_tp_mesh: DeviceMesh | None = None,
        ep_runtime: Any = None,
    ) -> None:
        self.ep_mesh = ep_mesh
        self.expert_tp_mesh = expert_tp_mesh
        self.ep_tp_mesh = ep_tp_mesh
        self.ep_runtime = ep_runtime


class MoEFFNConfig(BaseModel):
    """Declarative configuration of :class:`MoEFFN` static hyperparameters."""

    model_config = ConfigDict(extra="forbid", arbitrary_types_allowed=True)

    hidden_size: int | None = None
    moe_intermediate_size: int
    n_routed_experts: int
    num_experts_per_tok: int = 2
    n_shared_experts: int = 0
    with_shared_expert_gate: bool = False
    hidden_act: str = "silu"
    swiglu_limit: float | None = None
    act_in_fp32: bool = False
    mlp_bias: bool = False
    gate_bias: bool = False
    moe_bias: bool = False
    hidden_factor: float = 1.0
    router_config: RouterConfig | None = None
    router_compute_dtype: Literal["float32", "native"] = "float32"
    router_projection_block_size: int = 0
    moe_act_fn_cfg: MoEActFnConfig = Field(default_factory=MoEActFnConfig)
    # 预留非门控 2-proj MoE（False 切单投影 fused_w1）与开放激活 act_fn；默认 True + SwiGLU
    is_gated: bool = True
    act_fn: Callable[..., torch.Tensor] | None = None
    router_weight_in_activation: bool = False
    dispatcher: Literal["deepep", "all2all", "agrs"] | None = None

    def build(
        self,
        *,
        hidden_size: int | None = None,
        layer_idx: int = 0,
        mesh_ctx: MoEMeshContext | None = None,
        ep_mesh: DeviceMesh | None = None,
        expert_tp_mesh: DeviceMesh | None = None,
        ep_tp_mesh: DeviceMesh | None = None,
        float8_cfg: Float8Config | None = None,
        generate_config: GenerateConfig | None = None,
        gate_override: nn.Module | None = None,
        layer_fqn: str | None = None,
        op_cfg: OpBackendConfig | None = None,
    ) -> "MoEFFN":
        """Build a :class:`MoEFFN` with runtime mesh and layer context.

        Args:
            hidden_size (int | None): Optional hidden size overriding ``self.hidden_size``.
            layer_idx (int): Physical layer index used for default route replay lookup.
            mesh_ctx (MoEMeshContext | None): Optional mesh bundle; explicit mesh kwargs win.
            ep_mesh (DeviceMesh | None): Expert-parallel mesh.
            expert_tp_mesh (DeviceMesh | None): Expert tensor-parallel mesh.
            ep_tp_mesh (DeviceMesh | None): Flattened ``(ep, expert_tp)`` mesh for grouped weights.
            float8_cfg (Float8Config | None): Optional FP8 linear configuration.
            generate_config (GenerateConfig | None): Optional generate dtype configuration.
            gate_override (nn.Module | None): Custom gate (e.g. vision-bias gate) replacing ``MoEGate``.
            layer_fqn (str | None): Optional fully qualified module path recorded on the module.

        Returns:
            MoEFFN: Constructed module instance.
        """
        resolved_hidden_size = hidden_size if hidden_size is not None else self.hidden_size
        if resolved_hidden_size is None:
            raise ValueError("MoEFFNConfig.build requires hidden_size")
        config = (
            self
            if self.hidden_size == resolved_hidden_size
            else self.model_copy(update={"hidden_size": resolved_hidden_size})
        )
        return MoEFFN(
            config=config,
            layer_idx=layer_idx,
            mesh_ctx=mesh_ctx,
            ep_mesh=ep_mesh,
            expert_tp_mesh=expert_tp_mesh,
            ep_tp_mesh=ep_tp_mesh,
            float8_cfg=float8_cfg,
            generate_config=generate_config,
            gate_override=gate_override,
            layer_fqn=layer_fqn,
            op_cfg=op_cfg,
        )


class MoEFFN(nn.Module):
    """Self-contained MoE FFN mounted at ``layer.mlp`` (owns gate, experts, shared experts, dispatcher)."""

    def __init__(
        self,
        config: MoEFFNConfig,
        *,
        layer_idx: int = 0,
        mesh_ctx: MoEMeshContext | None = None,
        ep_mesh: DeviceMesh | None = None,
        expert_tp_mesh: DeviceMesh | None = None,
        ep_tp_mesh: DeviceMesh | None = None,
        float8_cfg: Float8Config | None = None,
        generate_config: GenerateConfig | None = None,
        gate_override: nn.Module | None = None,
        layer_fqn: str | None = None,
        op_cfg: OpBackendConfig | None = None,
    ) -> None:
        super().__init__()
        resolved_cfg = config
        if resolved_cfg.hidden_size is None:
            raise ValueError("MoEFFN requires config.hidden_size or build(hidden_size=...)")
        hidden_size = resolved_cfg.hidden_size

        if mesh_ctx is not None:
            ep_mesh = ep_mesh if ep_mesh is not None else mesh_ctx.ep_mesh
            expert_tp_mesh = expert_tp_mesh if expert_tp_mesh is not None else mesh_ctx.expert_tp_mesh
            ep_tp_mesh = ep_tp_mesh if ep_tp_mesh is not None else mesh_ctx.ep_tp_mesh

        self.layer_idx = layer_idx
        self.layer_fqn = layer_fqn
        self.ep_mesh = ep_mesh
        self.expert_tp_mesh = expert_tp_mesh
        self.ep_tp_mesh = ep_tp_mesh
        # EP/ETP 下每步路由到本卡的 token 行数动态波动；进 fullgraph MoEBlock 前需对 dim 0 标 mark_dynamic
        self._is_ep_or_etp = (ep_mesh is not None and ep_mesh.size() > 1) or (
            expert_tp_mesh is not None and expert_tp_mesh.size() > 1
        )
        self.hidden_factor = resolved_cfg.hidden_factor
        self.n_shared_experts = resolved_cfg.n_shared_experts
        self.with_shared_expert_gate = resolved_cfg.with_shared_expert_gate
        self.router_weight_in_activation = resolved_cfg.router_weight_in_activation
        self.recv_tokens_hook: Callable[[int], None] | None = None

        self.gate: nn.Module = gate_override or MoEGate(
            hidden_size=hidden_size,
            n_routed_experts=resolved_cfg.n_routed_experts,
            num_experts_per_tok=resolved_cfg.num_experts_per_tok,
            router_config=resolved_cfg.router_config,
            gate_bias=resolved_cfg.gate_bias,
            router_compute_dtype=resolved_cfg.router_compute_dtype,
            router_projection_block_size=resolved_cfg.router_projection_block_size,
        )
        self.experts = MoEBlock(
            hidden_size=hidden_size,
            moe_intermediate_size=resolved_cfg.moe_intermediate_size,
            n_routed_experts=resolved_cfg.n_routed_experts,
            moe_bias=resolved_cfg.moe_bias,
            ep_mesh=ep_mesh,
            expert_tp_mesh=expert_tp_mesh,
            float8_cfg=float8_cfg,
            moe_act_fn_cfg=resolved_cfg.moe_act_fn_cfg,
            ep_tp_mesh=ep_tp_mesh,
            is_gated=resolved_cfg.is_gated,
            act_fn=resolved_cfg.act_fn,
            act_takes_router_weights=resolved_cfg.moe_act_fn_cfg.takes_router_weights,
            op_cfg=op_cfg,
        )
        self.shared_experts: MoEMLP | None = None
        self.shared_expert_gate: nn.Module | None = None
        if resolved_cfg.n_shared_experts > 0:
            self.shared_experts = MoEMLP(
                hidden_size=hidden_size,
                n_shared_experts=resolved_cfg.n_shared_experts,
                moe_intermediate_size=resolved_cfg.moe_intermediate_size,
                hidden_act=resolved_cfg.hidden_act,
                mlp_bias=resolved_cfg.mlp_bias,
                swiglu_limit=resolved_cfg.swiglu_limit,
                act_in_fp32=resolved_cfg.act_in_fp32,
                float8_cfg=float8_cfg,
            )
            if resolved_cfg.with_shared_expert_gate:
                self.shared_expert_gate = build_linear(hidden_size, 1, bias=False)

        process_group = ep_mesh.get_group() if ep_mesh is not None else None
        tp_group = expert_tp_mesh.get_group() if expert_tp_mesh is not None else None
        ep_tp_group = ep_tp_mesh._flatten().get_group() if ep_tp_mesh is not None else None
        moe_permute_backend = resolve_backend_choice(op_cfg, "moe_permute")
        # 多态 dispatcher 具体签名略有差异（base.py 未遵循 LSP），这里按 GenericDispatcher 协议关键字调用
        self.dispatcher: Any = build_dispatcher(
            dispatcher=resolved_cfg.dispatcher,
            n_routed_experts=resolved_cfg.n_routed_experts,
            ep_group=process_group,
            tp_group=tp_group,
            ep_tp_group=ep_tp_group,
            training_dtype="fp8" if float8_cfg is not None else "bf16",
            generate_dtype=generate_config.dtype if generate_config is not None else "bf16",
            router_weight_in_activation=resolved_cfg.router_weight_in_activation,
            moe_permute_backend=moe_permute_backend,
        )

    def route(
        self,
        x: torch.Tensor,
        seq_ctx: SequenceContext | None = None,
        *,
        route_step_idx: int | None = None,
        **router_kwargs: Any,
    ) -> RouterResults:
        """Compute router results for ``x``, replaying rollout routes when ``seq_ctx`` provides them.

        Args:
            x (torch.Tensor): Normalized MoE input hidden states.
            seq_ctx (SequenceContext | None): Sequence context carrying optional ``rollout_routed_experts``;
                ``None`` skips rollout replay (e.g. draft-model stages without a SequenceContext).
            route_step_idx (int | None): Optional execution step for route replay lookup.
            **router_kwargs (Any): Extra keyword arguments forwarded to a custom gate.

        Returns:
            RouterResults: Router logits, full-expert probabilities, selected top-k ids and weights.
        """
        # 预留 route_step_idx：服务未来 Looped 层按执行步做 RL 路由回放；None 时默认沿用物理 layer_idx
        step = self.layer_idx if route_step_idx is None else route_step_idx
        rollout_routed_experts: torch.Tensor | None = None
        if (
            seq_ctx is not None
            and seq_ctx.rollout_routed_experts is not None
            and step < seq_ctx.rollout_routed_experts.shape[1]
        ):
            rollout_routed_experts = seq_ctx.rollout_routed_experts[:, step, :]
            rollout_routed_experts = _prepare_rollout_routed_experts_for_router(
                rollout_routed_experts,
                x,
                offload_rollout_routed_experts=seq_ctx.offload_rollout_routed_experts,
            )
        return cast(RouterResults, self.gate(x, rollout_routed_experts, **router_kwargs))

    def prepare_layer_inputs(self, hidden_states_list: list[torch.Tensor]) -> tuple[list[torch.Tensor], list[Any]]:
        """Run MoonEP ``prepare_layer_inputs`` when the dispatcher provides it, else pass through.

        Args:
            hidden_states_list (list[torch.Tensor]): Per-micro-batch hidden states.

        Returns:
            tuple[list[torch.Tensor], list[Any]]: Prepared inputs and per-micro-batch layer states.
        """
        prepare_fn = getattr(self.dispatcher, "prepare_layer_inputs", None)
        if prepare_fn is None:
            return hidden_states_list, [None] * len(hidden_states_list)
        return prepare_fn(hidden_states_list)

    def prepare_single_input(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, Any]:
        """Run ``prepare_layer_inputs`` for one sequence and unwrap the single input and layer state."""
        inputs, states = self.prepare_layer_inputs([hidden_states])
        return inputs[0], states[0]

    def shared_experts_forward(self, hidden_states: torch.Tensor) -> torch.Tensor | None:
        """Run the shared-experts branch (with optional sigmoid gate), or return ``None``."""
        if self.shared_experts is None:
            return None
        shared_experts_out = self.shared_experts(hidden_states)
        if self.with_shared_expert_gate:
            assert self.shared_expert_gate is not None
            shared_experts_out = torch.sigmoid(self.shared_expert_gate(hidden_states)) * shared_experts_out
        return shared_experts_out

    def _combine_epilogue(self, routed: torch.Tensor, shared: torch.Tensor | None) -> torch.Tensor:
        """Fusable post-combine epilogue (compiled with ``fullgraph=True`` under EP; zero-op when factor==1 & no shared)."""
        if shared is None and self.hidden_factor == 1.0:
            return routed
        combined = routed + shared if shared is not None else routed
        return combined * self.hidden_factor if self.hidden_factor != 1.0 else combined

    def pre_dispatch(
        self,
        ffn_input: torch.Tensor,
        seq_ctx: SequenceContext | None = None,
        *,
        shared_input: torch.Tensor | None = None,
        layer_state: Any = None,
        route_step_idx: int | None = None,
        async_op: bool = True,
        **router_kwargs: Any,
    ) -> DispatchTicket:
        """Route and run ``dispatch_preprocess`` for one micro-batch (interleaved with attention in Loop A)."""
        router_results = self.route(ffn_input, seq_ctx, route_step_idx=route_step_idx, **router_kwargs)
        pre_dispatched = self.dispatcher.dispatch_preprocess(
            hidden_states=ffn_input.reshape(-1, ffn_input.shape[-1]),
            topk_ids=router_results["topk_ids"],
            topk_weights=router_results["topk_weights"],
            async_op=async_op,
        )
        return DispatchTicket(
            ffn_input=ffn_input,
            router_results=router_results,
            pre_dispatched=pre_dispatched,
            shared_input=shared_input,
        )

    def _run_tickets(
        self,
        tickets: list[DispatchTicket],
        *,
        async_op: bool,
        return_split: bool = False,
    ) -> list[Any]:
        """Run Loop B (dispatch + experts + pre-combine) and Loop C/D combine + shared experts for ``tickets``."""
        pre_disps = [t.pre_dispatched for t in tickets]
        disp_list: list[Any] = []
        post_list: list[Any] = []
        pre_comb_list: list[Any] = []
        for t, pre_disp in zip(tickets, pre_disps, strict=True):
            disp = self.dispatcher.dispatch(
                pre_dispatched=pre_disp,
                topk_weights=t.router_results["topk_weights"],
                async_op=async_op,
                decoding=False,
            )
            post = self.dispatcher.dispatch_postprocess(
                pre_dispatched=pre_disp,
                dispatched=disp,
                async_op=async_op,
            )
            if self.recv_tokens_hook is not None:
                self.recv_tokens_hook(int(post["hidden_states"].shape[0]))
            if self._is_ep_or_etp:
                # EP/ETP 下进 fullgraph MoEBlock 前标弱动态 dim 0，防重编译风暴并确保前向与重入 AC 重算共用同一 AOTAutograd save plan
                torch._dynamo.maybe_mark_dynamic(post["hidden_states"], 0)
                if post["permuted_weights"] is not None:
                    torch._dynamo.maybe_mark_dynamic(post["permuted_weights"], 0)
            experts_out = self.experts(
                post["hidden_states"],
                post["tokens_per_expert"],
                decoding=False,
                permuted_weights=post["permuted_weights"],
            )
            pre_comb = self.dispatcher.combine_preprocess(
                hidden_states=experts_out,
                pre_dispatched=pre_disp,
                dispatched=disp,
                post_dispatched=post,
                async_op=async_op,
                decoding=False,
            )
            disp_list.append(disp)
            post_list.append(post)
            pre_comb_list.append(pre_comb)

        results: list[Any] = []
        if not async_op:
            for i, t in enumerate(tickets):
                combined = self.dispatcher.combine(
                    pre_dispatched=pre_disps[i],
                    dispatched=disp_list[i],
                    post_dispatched=post_list[i],
                    pre_combined=pre_comb_list[i],
                    async_op=False,
                    decoding=False,
                )
                post_combined = self.dispatcher.combine_postprocess(
                    pre_dispatched=pre_disps[i],
                    dispatched=disp_list[i],
                    post_dispatched=post_list[i],
                    pre_combined=pre_comb_list[i],
                    combined=combined,
                    async_op=False,
                )
                # 同步 combine 无通信重叠收益，先 postprocess 释放 [N*topk, H] 预反置换缓冲再跑 shared_experts，避免反向峰值显存膨胀
                del combined
                routed = post_combined["hidden_states"].view(*t.ffn_input.shape)
                shared = self.shared_experts_forward(t.shared_input if t.shared_input is not None else t.ffn_input)
                if return_split:
                    results.append((routed, shared))
                else:
                    results.append(self._combine_epilogue(routed, shared))
            return results

        # Loop C：异步发射全部 combine，在通信流上重叠全部 shared_experts（输入取 shared_input 或 ffn_input）
        combs = [
            self.dispatcher.combine(
                pre_dispatched=pre_disps[i],
                dispatched=disp_list[i],
                post_dispatched=post_list[i],
                pre_combined=pre_comb_list[i],
                async_op=True,
                decoding=False,
            )
            for i in range(len(tickets))
        ]
        shareds = [
            self.shared_experts_forward(t.shared_input if t.shared_input is not None else t.ffn_input) for t in tickets
        ]
        # Loop D：等待 combine 完成并做 combine_postprocess
        for i, t in enumerate(tickets):
            post_comb = self.dispatcher.combine_postprocess(
                pre_dispatched=pre_disps[i],
                dispatched=disp_list[i],
                post_dispatched=post_list[i],
                pre_combined=pre_comb_list[i],
                combined=combs[i],
                async_op=True,
            )
            routed = post_comb["hidden_states"].view(*t.ffn_input.shape)
            shared = shareds[i]
            if return_split:
                results.append((routed, shared))
            else:
                results.append(self._combine_epilogue(routed, shared))
        return results

    @overload
    def forward(
        self,
        ffn_input: torch.Tensor,
        seq_ctx: SequenceContext | None = None,
        *,
        shared_input: torch.Tensor | None = None,
        layer_state: Any = None,
        route_step_idx: int | None = None,
        return_split: Literal[False] = False,
        **router_kwargs: Any,
    ) -> tuple[torch.Tensor, RouterResults]: ...

    @overload
    def forward(
        self,
        ffn_input: torch.Tensor,
        seq_ctx: SequenceContext | None = None,
        *,
        shared_input: torch.Tensor | None = None,
        layer_state: Any = None,
        route_step_idx: int | None = None,
        return_split: Literal[True],
        **router_kwargs: Any,
    ) -> tuple[tuple[torch.Tensor, torch.Tensor | None], RouterResults]: ...

    @overload
    def forward(
        self,
        ffn_input: torch.Tensor,
        seq_ctx: SequenceContext | None = None,
        *,
        shared_input: torch.Tensor | None = None,
        layer_state: Any = None,
        route_step_idx: int | None = None,
        return_split: bool,
        **router_kwargs: Any,
    ) -> tuple[Any, RouterResults]: ...

    def forward(
        self,
        ffn_input: torch.Tensor,
        seq_ctx: SequenceContext | None = None,
        *,
        shared_input: torch.Tensor | None = None,
        layer_state: Any = None,
        route_step_idx: int | None = None,
        return_split: bool = False,
        **router_kwargs: Any,
    ) -> tuple[Any, RouterResults]:
        """Standard PyTorch single-batch ``forward`` (called directly as ``self.mlp(ffn_in, seq_ctx)``).

        ``reuse_during_recompute`` stays outside ``fullgraph=True`` regions with a stable callable.
        Under EP/ETP (``ep_size > 1 or expert_tp_size > 1``), dim-0 ``mark_dynamic`` is applied to dispatched
        ``hidden_states``/``permuted_weights`` before ``self.experts``; ``route`` and ``_combine_epilogue`` stay
        ``fullgraph=True`` compilable targets.
        """
        ticket = self.pre_dispatch(
            ffn_input,
            seq_ctx,
            shared_input=shared_input,
            layer_state=layer_state,
            route_step_idx=route_step_idx,
            async_op=False,
            **router_kwargs,
        )
        out = self._run_tickets([ticket], async_op=False, return_split=return_split)[0]
        return out, ticket.router_results

    def forward_domino(self, tickets: list[DispatchTicket], *, return_split: bool = False) -> list[Any]:
        """Run async Domino overlap over pre-dispatched tickets (Loops B, C, D)."""
        return self._run_tickets(tickets, async_op=True, return_split=return_split)


def forward_domino_moe_layer(
    mlp: MoEFFN,
    hidden_states_list: list[torch.Tensor],
    *,
    seq_ctx_list: list[SequenceContext],
    position_embeddings_list: Sequence[Any],
    before_mlp: Callable[..., PreMLPStep[StateT]],
    after_mlp: Callable[[Any, RouterResults, PreMLPStep[StateT]], LayerForwardOutput],
    layer_ctx_list: Sequence[Any] | None = None,
    return_split: bool = False,
) -> list[LayerForwardOutput]:
    """Layer-level Domino orchestrator (single-batch forward stays inline in each DecoderLayer).

    When ``NaiveDispatcher`` runs without ETP (``_expert_tp is None``), ``async_op=True`` is unsupported,
    so each micro-batch falls back to synchronous ``mlp(...)``. Other dispatchers (e.g. ``TorchAll2All``
    with ``router_weight_in_activation=True``) keep their explicit ``async_op=True`` fail-fast contract.
    """
    hs_list, l_states = mlp.prepare_layer_inputs(hidden_states_list)
    ctxs = layer_ctx_list if layer_ctx_list is not None else [None] * len(hs_list)
    if isinstance(mlp.dispatcher, NaiveDispatcher) and mlp.dispatcher._expert_tp is None:
        fallback_outs: list[LayerForwardOutput] = []
        for h_i, ls_i, s_ctx_i, pos_i, l_ctx_i in zip(
            hs_list, l_states, seq_ctx_list, position_embeddings_list, ctxs, strict=True
        ):
            step_i = before_mlp(h_i, seq_ctx=s_ctx_i, pos_emb=pos_i, layer_ctx=l_ctx_i)
            out_i, rr_i = mlp(
                step_i.ffn_input,
                s_ctx_i,
                shared_input=step_i.shared_input,
                layer_state=ls_i,
                route_step_idx=step_i.route_step_idx,
                return_split=return_split,
                **step_i.router_kwargs,
            )
            fallback_outs.append(after_mlp(out_i, rr_i, step_i))
        return fallback_outs

    # Loop A：逐微批交错执行 before_mlp 与 pre_dispatch(async_op=True)，保持反向 Autograd sequence_nr_ 交错重叠
    steps: list[PreMLPStep[StateT]] = []
    tickets: list[DispatchTicket] = []
    for h_i, ls_i, s_ctx_i, pos_i, l_ctx_i in zip(
        hs_list, l_states, seq_ctx_list, position_embeddings_list, ctxs, strict=True
    ):
        step_i = before_mlp(h_i, seq_ctx=s_ctx_i, pos_emb=pos_i, layer_ctx=l_ctx_i)
        tickets.append(
            mlp.pre_dispatch(
                step_i.ffn_input,
                s_ctx_i,
                shared_input=step_i.shared_input,
                layer_state=ls_i,
                route_step_idx=step_i.route_step_idx,
                async_op=True,
                **step_i.router_kwargs,
            )
        )
        steps.append(step_i)
    mlp_outs = mlp.forward_domino(tickets, return_split=return_split)
    return [
        after_mlp(out_i, t_i.router_results, step_i)
        for out_i, t_i, step_i in zip(mlp_outs, tickets, steps, strict=True)
    ]
