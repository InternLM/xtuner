# Copyright (c) OpenMMLab. All rights reserved.
"""Standalone ``MoEFFN`` module (ADR-0002, Option 3B, Stage 1 PR 1.2).

``MoEFFN`` is a true ``nn.Module`` mounted at ``layer.mlp`` (symmetric with dense ``mlp``) owning
``gate``, ``experts`` (``MoEBlock``), ``shared_experts``, ``shared_expert_gate`` and ``dispatcher``.
Its single ``execute`` entry point handles both single ``Tensor`` input and ``list[Tensor]`` Domino
micro-batches without subclassing ``MoEDecoderLayer``.

Import boundary: lives in ``xtuner/v1/module/`` and never imports ``xtuner/v1/model/``.
"""

from collections.abc import Callable
from typing import Any, Generic, Literal, TypeVar, cast, overload

import torch
import torch.nn as nn
from pydantic import BaseModel, ConfigDict, Field
from torch.distributed.device_mesh import DeviceMesh

from xtuner.v1.config.generate import GenerateConfig
from xtuner.v1.data_proto import SequenceContext
from xtuner.v1.float8 import Float8Config
from xtuner.v1.module.decoder_layer.moe_decoder_layer import (
    MoEActFnConfig,
    MoEBlock,
    MoEGate,
    MoEMLP,
    _prepare_rollout_routed_experts_for_router,
)
from xtuner.v1.module.dispatcher import build_dispatcher
from xtuner.v1.module.linear import build_linear
from xtuner.v1.module.router import GreedyRouterConfig, NoAuxRouterConfig, RouterResults


CarryT = TypeVar("CarryT")
OutT = TypeVar("OutT")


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

    hidden_size: int
    moe_intermediate_size: int
    n_routed_experts: int
    num_experts_per_tok: int = 2
    n_shared_experts: int = 0
    with_shared_expert_gate: bool = False
    hidden_act: str = "silu"
    swiglu_limit: float | None = None
    mlp_bias: bool = False
    gate_bias: bool = False
    moe_bias: bool = False
    hidden_factor: float = 1.0
    router_config: GreedyRouterConfig | NoAuxRouterConfig = Field(
        default_factory=lambda: GreedyRouterConfig(
            scoring_func="softmax", router_scaling_factor=1.0, norm_topk_prob=True
        )
    )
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
        layer_idx: int = 0,
        mesh_ctx: MoEMeshContext | None = None,
        ep_mesh: DeviceMesh | None = None,
        expert_tp_mesh: DeviceMesh | None = None,
        ep_tp_mesh: DeviceMesh | None = None,
        float8_cfg: Float8Config | None = None,
        generate_config: GenerateConfig | None = None,
        gate_override: nn.Module | None = None,
        layer_fqn: str | None = None,
    ) -> "MoEFFN":
        """Build a :class:`MoEFFN` with runtime mesh and layer context.

        Args:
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
        return MoEFFN(
            config=self,
            layer_idx=layer_idx,
            mesh_ctx=mesh_ctx,
            ep_mesh=ep_mesh,
            expert_tp_mesh=expert_tp_mesh,
            ep_tp_mesh=ep_tp_mesh,
            float8_cfg=float8_cfg,
            generate_config=generate_config,
            gate_override=gate_override,
            layer_fqn=layer_fqn,
        )


class PreMoEOutput(Generic[CarryT]):
    """Typed handoff from ``pre_fn`` into ``MoEFFN.execute`` (plain ``__slots__``, never ``@dataclass``)."""

    __slots__ = ("ffn_input", "router_results", "carry", "shared_input")

    def __init__(
        self,
        ffn_input: torch.Tensor,
        router_results: RouterResults,
        carry: CarryT,
        shared_input: torch.Tensor | None = None,
    ) -> None:
        self.ffn_input = ffn_input
        self.router_results = router_results
        self.carry = carry
        # 预留给 Latent MoE 等 routed/shared 输入不同的模型在 Domino Loop 3 异步重叠；None 时默认复用 ffn_input
        self.shared_input = shared_input


class MoEFFN(nn.Module):
    """Self-contained MoE FFN mounted at ``layer.mlp`` (owns gate, experts, shared experts, dispatcher)."""

    def __init__(
        self,
        config: MoEFFNConfig | None = None,
        *,
        cfg: MoEFFNConfig | None = None,
        layer_idx: int = 0,
        mesh_ctx: MoEMeshContext | None = None,
        ep_mesh: DeviceMesh | None = None,
        expert_tp_mesh: DeviceMesh | None = None,
        ep_tp_mesh: DeviceMesh | None = None,
        float8_cfg: Float8Config | None = None,
        generate_config: GenerateConfig | None = None,
        gate_override: nn.Module | None = None,
        layer_fqn: str | None = None,
        **overrides: Any,
    ) -> None:
        super().__init__()
        base_cfg = config or cfg
        if base_cfg is None:
            resolved_cfg = MoEFFNConfig.model_validate(overrides)
        elif overrides:
            resolved_cfg = MoEFFNConfig.model_validate({**base_cfg.model_dump(), **overrides})
        else:
            resolved_cfg = base_cfg

        if mesh_ctx is not None:
            ep_mesh = ep_mesh if ep_mesh is not None else mesh_ctx.ep_mesh
            expert_tp_mesh = expert_tp_mesh if expert_tp_mesh is not None else mesh_ctx.expert_tp_mesh
            ep_tp_mesh = ep_tp_mesh if ep_tp_mesh is not None else mesh_ctx.ep_tp_mesh

        self.layer_idx = layer_idx
        self.layer_fqn = layer_fqn
        self.ep_mesh = ep_mesh
        self.expert_tp_mesh = expert_tp_mesh
        self.ep_tp_mesh = ep_tp_mesh
        self.hidden_factor = resolved_cfg.hidden_factor
        self.n_shared_experts = resolved_cfg.n_shared_experts
        self.with_shared_expert_gate = resolved_cfg.with_shared_expert_gate
        self.router_weight_in_activation = resolved_cfg.router_weight_in_activation
        self.recv_tokens_hook: Callable[[int], None] | None = None

        self.gate: nn.Module = gate_override or MoEGate(
            hidden_size=resolved_cfg.hidden_size,
            n_routed_experts=resolved_cfg.n_routed_experts,
            num_experts_per_tok=resolved_cfg.num_experts_per_tok,
            router_config=resolved_cfg.router_config,
            gate_bias=resolved_cfg.gate_bias,
            router_compute_dtype=resolved_cfg.router_compute_dtype,
            router_projection_block_size=resolved_cfg.router_projection_block_size,
        )
        self.experts = MoEBlock(
            hidden_size=resolved_cfg.hidden_size,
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
        )
        self.shared_experts: MoEMLP | None = None
        self.shared_expert_gate: nn.Module | None = None
        if resolved_cfg.n_shared_experts > 0:
            self.shared_experts = MoEMLP(
                hidden_size=resolved_cfg.hidden_size,
                n_shared_experts=resolved_cfg.n_shared_experts,
                moe_intermediate_size=resolved_cfg.moe_intermediate_size,
                hidden_act=resolved_cfg.hidden_act,
                mlp_bias=resolved_cfg.mlp_bias,
                swiglu_limit=resolved_cfg.swiglu_limit,
                float8_cfg=float8_cfg,
            )
            if resolved_cfg.with_shared_expert_gate:
                self.shared_expert_gate = build_linear(resolved_cfg.hidden_size, 1, bias=False)

        process_group = ep_mesh.get_group() if ep_mesh is not None else None
        tp_group = expert_tp_mesh.get_group() if expert_tp_mesh is not None else None
        ep_tp_group = ep_tp_mesh._flatten().get_group() if ep_tp_mesh is not None else None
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
        )

    def route(
        self,
        x: torch.Tensor,
        seq_ctx: SequenceContext,
        *,
        route_step_idx: int | None = None,
        **router_kwargs: Any,
    ) -> RouterResults:
        """Compute router results for ``x``, replaying rollout routes when available.

        Args:
            x (torch.Tensor): Normalized MoE input hidden states.
            seq_ctx (SequenceContext): Sequence context carrying optional ``rollout_routed_experts``.
            route_step_idx (int | None): Optional execution step for route replay lookup.
            **router_kwargs (Any): Extra keyword arguments forwarded to a custom gate.

        Returns:
            RouterResults: Router logits, selected top-k ids and weights.
        """
        # 预留 route_step_idx：服务未来 Looped 层按执行步做 RL 路由回放；None 时默认沿用物理 layer_idx
        step = self.layer_idx if route_step_idx is None else route_step_idx
        rollout_routed_experts: torch.Tensor | None = None
        if seq_ctx.rollout_routed_experts is not None and step < seq_ctx.rollout_routed_experts.shape[1]:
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

    def shared_experts_forward(self, hidden_states: torch.Tensor) -> torch.Tensor | None:
        """Run the shared-experts branch (with optional sigmoid gate), or return ``None``."""
        if self.shared_experts is None:
            return None
        shared_experts_out = self.shared_experts(hidden_states)
        if self.with_shared_expert_gate:
            assert self.shared_expert_gate is not None
            shared_experts_out = torch.sigmoid(self.shared_expert_gate(hidden_states)) * shared_experts_out
        return shared_experts_out

    def forward(
        self,
        ffn_input: torch.Tensor,
        router_results: RouterResults,
        *,
        shared_input: torch.Tensor | None = None,
        layer_state: Any = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Single-batch routed + shared execution.

        Args:
            ffn_input (torch.Tensor): MoE input hidden states of shape ``[..., hidden_size]``.
            router_results (RouterResults): Router output for ``ffn_input``.
            shared_input (torch.Tensor | None): Input to shared experts; defaults to ``ffn_input``.
            layer_state (Any): Reserved layer state from ``prepare_layer_inputs``.

        Returns:
            tuple[torch.Tensor, torch.Tensor | None]: ``(routed_out, shared_out)``.
        """
        origin_shape = ffn_input.shape
        pre_dispatched = self.dispatcher.dispatch_preprocess(
            hidden_states=ffn_input.reshape(-1, origin_shape[-1]),
            topk_ids=router_results["topk_ids"],
            topk_weights=router_results["topk_weights"],
            async_op=False,
        )
        dispatched = self.dispatcher.dispatch(
            pre_dispatched=pre_dispatched,
            topk_weights=router_results["topk_weights"],
            async_op=False,
            decoding=False,
        )
        post_dispatched = self.dispatcher.dispatch_postprocess(
            pre_dispatched=pre_dispatched,
            dispatched=dispatched,
            async_op=False,
        )
        if self.recv_tokens_hook is not None:
            self.recv_tokens_hook(int(post_dispatched["hidden_states"].shape[0]))
        if self.ep_mesh is not None:
            torch._dynamo.mark_dynamic(post_dispatched["hidden_states"], 0)
            if post_dispatched["permuted_weights"] is not None:
                torch._dynamo.mark_dynamic(post_dispatched["permuted_weights"], 0)
        experts_out = self.experts(
            post_dispatched["hidden_states"],
            post_dispatched["tokens_per_expert"],
            decoding=False,
            permuted_weights=post_dispatched["permuted_weights"],
        )
        pre_combined = self.dispatcher.combine_preprocess(
            hidden_states=experts_out,
            pre_dispatched=pre_dispatched,
            dispatched=dispatched,
            post_dispatched=post_dispatched,
            async_op=False,
            decoding=False,
        )
        combined = self.dispatcher.combine(
            pre_dispatched=pre_dispatched,
            dispatched=dispatched,
            post_dispatched=post_dispatched,
            pre_combined=pre_combined,
            async_op=False,
            decoding=False,
        )
        post_combined = self.dispatcher.combine_postprocess(
            pre_dispatched=pre_dispatched,
            dispatched=dispatched,
            post_dispatched=post_dispatched,
            pre_combined=pre_combined,
            combined=combined,
            async_op=False,
        )
        # 同步 combine 无通信重叠收益，先 postprocess 释放 [N*topk, H] 预反置换缓冲再跑 shared_experts，避免反向峰值显存膨胀（对齐 MoEDecoderLayer）
        del combined
        routed_out = post_combined["hidden_states"].view(*origin_shape)
        shared_out = self.shared_experts_forward(shared_input if shared_input is not None else ffn_input)
        return routed_out, shared_out

    def run_domino(
        self,
        hidden_states_list: list[torch.Tensor],
        *,
        pre_fn: Callable[[int, torch.Tensor], PreMoEOutput[CarryT]],
        post_fn: Callable[[int, torch.Tensor, torch.Tensor | None, CarryT], torch.Tensor],
    ) -> tuple[list[torch.Tensor], list[RouterResults], list[CarryT]]:
        """Run the 4-loop Domino micro-batch overlap with typed ``CarryT``.

        Args:
            hidden_states_list (list[torch.Tensor]): Per-micro-batch hidden states.
            pre_fn (Callable[[int, torch.Tensor], PreMoEOutput[CarryT]]): Per-micro-batch pre-MoE callback.
            post_fn (Callable[[int, torch.Tensor, torch.Tensor | None, CarryT], torch.Tensor]): Post-MoE callback.

        Returns:
            tuple[list[torch.Tensor], list[RouterResults], list[CarryT]]: Outputs, router results, and carries.
        """
        n = len(hidden_states_list)
        layer_inputs, _layer_states = self.prepare_layer_inputs(hidden_states_list)

        # Loop A：attention + gate + pre-dispatch（由各层 pre_fn 完成 attention，dispatch_preprocess 入通信流）
        pre_outs: list[PreMoEOutput[CarryT]] = []
        pre_disps: list[Any] = []
        for i in range(n):
            pre_out = pre_fn(i, layer_inputs[i])
            ffn_in = pre_out.ffn_input
            pre_disps.append(
                self.dispatcher.dispatch_preprocess(
                    hidden_states=ffn_in.reshape(-1, ffn_in.shape[-1]),
                    topk_ids=pre_out.router_results["topk_ids"],
                    topk_weights=pre_out.router_results["topk_weights"],
                    async_op=True,
                )
            )
            pre_outs.append(pre_out)

        # Loop B：dispatch + experts + pre-combine
        disp_list: list[Any] = []
        post_list: list[Any] = []
        pre_comb_list: list[Any] = []
        for i in range(n):
            router_results = pre_outs[i].router_results
            pre_disp = pre_disps[i]
            disp = self.dispatcher.dispatch(
                pre_dispatched=pre_disp,
                topk_weights=router_results["topk_weights"],
                async_op=True,
                decoding=False,
            )
            post = self.dispatcher.dispatch_postprocess(
                pre_dispatched=pre_disp,
                dispatched=disp,
                async_op=True,
            )
            if self.recv_tokens_hook is not None:
                self.recv_tokens_hook(int(post["hidden_states"].shape[0]))
            if self.ep_mesh is not None:
                torch._dynamo.mark_dynamic(post["hidden_states"], 0)
                if post["permuted_weights"] is not None:
                    torch._dynamo.mark_dynamic(post["permuted_weights"], 0)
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
                async_op=True,
                decoding=False,
            )
            disp_list.append(disp)
            post_list.append(post)
            pre_comb_list.append(pre_comb)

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
            for i in range(n)
        ]
        shareds = [
            self.shared_experts_forward(p.shared_input if p.shared_input is not None else p.ffn_input)
            for p in pre_outs
        ]

        # Loop D：等待 combine 完成并执行 post_fn（residual / HC 写回）
        outputs: list[torch.Tensor] = []
        for i in range(n):
            post_comb = self.dispatcher.combine_postprocess(
                pre_dispatched=pre_disps[i],
                dispatched=disp_list[i],
                post_dispatched=post_list[i],
                pre_combined=pre_comb_list[i],
                combined=combs[i],
                async_op=True,
            )
            routed = post_comb["hidden_states"].view(*pre_outs[i].ffn_input.shape)
            outputs.append(post_fn(i, routed, shareds[i], pre_outs[i].carry))
        return outputs, [p.router_results for p in pre_outs], [p.carry for p in pre_outs]

    @overload
    def execute(
        self,
        hidden_states: torch.Tensor,
        *,
        pre_fn: Callable[[int, torch.Tensor], PreMoEOutput[CarryT]],
        post_fn: Callable[[int, torch.Tensor, torch.Tensor | None, CarryT], torch.Tensor],
        pack_fn: Callable[[torch.Tensor, RouterResults, CarryT], OutT],
    ) -> OutT: ...

    @overload
    def execute(
        self,
        hidden_states: list[torch.Tensor],
        *,
        pre_fn: Callable[[int, torch.Tensor], PreMoEOutput[CarryT]],
        post_fn: Callable[[int, torch.Tensor, torch.Tensor | None, CarryT], torch.Tensor],
        pack_fn: Callable[[torch.Tensor, RouterResults, CarryT], OutT],
    ) -> list[OutT]: ...

    def execute(
        self,
        hidden_states: torch.Tensor | list[torch.Tensor],
        *,
        pre_fn: Callable[[int, torch.Tensor], PreMoEOutput[CarryT]],
        post_fn: Callable[[int, torch.Tensor, torch.Tensor | None, CarryT], torch.Tensor],
        pack_fn: Callable[[torch.Tensor, RouterResults, CarryT], Any],
    ) -> Any:
        """Unified single-batch and Domino micro-batch entry point.

        Kept outside ``fullgraph=True`` compilation so callers may safely wrap frozen router
        outputs with ``reuse_during_recompute`` (which carries ``@torch.compiler.disable``) using a
        stable callable inside ``pre_fn``.

        Args:
            hidden_states (torch.Tensor | list[torch.Tensor]): Single tensor or micro-batch list.
            pre_fn (Callable[[int, torch.Tensor], PreMoEOutput[CarryT]]): Pre-MoE callback per micro-batch.
            post_fn (Callable[[int, torch.Tensor, torch.Tensor | None, CarryT], torch.Tensor]): Post-MoE callback.
            pack_fn (Callable[[torch.Tensor, RouterResults, CarryT], Any]): Output packer per micro-batch.

        Returns:
            Any: ``pack_fn`` result for a single tensor, or list of results for micro-batches.
        """
        if not isinstance(hidden_states, list):
            inputs, states = self.prepare_layer_inputs([hidden_states])
            pre = pre_fn(0, inputs[0])
            routed, shared = self.forward(
                pre.ffn_input,
                pre.router_results,
                shared_input=pre.shared_input,
                layer_state=states[0],
            )
            out = post_fn(0, routed, shared, pre.carry)
            return pack_fn(out, pre.router_results, pre.carry)

        outs, routers, carries = self.run_domino(hidden_states, pre_fn=pre_fn, post_fn=post_fn)
        return [pack_fn(h, rt, c) for h, rt, c in zip(outs, routers, carries, strict=True)]
