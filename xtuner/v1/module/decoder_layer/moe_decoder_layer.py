from functools import partial
from typing import TYPE_CHECKING, Callable, Literal, Protocol, TypeAlias, TypedDict, cast

import torch
import torch.nn as nn
from pydantic import BaseModel, ConfigDict, model_validator
from torch.autograd.function import Function
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.tensor import DTensor
from torch.nn import functional as F

from xtuner.v1.config.generate import GenerateConfig
from xtuner.v1.data_proto import SequenceContext
from xtuner.v1.float8 import Float8Config
from xtuner.v1.module import (
    AttnOutputs,
    GatedDeltaNet,
    GatedDeltaNetConfig,
    GreedyRouterConfig,
    KDAConfig,
    KimiDeltaAttention,
    MHAConfig,
    MLAConfig,
    MultiHeadAttention,
    MultiLatentAttention,
    NoAuxRouterConfig,
    RMSNorm,
    RouterResults,
)
from xtuner.v1.module.attention.csa2.config import CSA2Config
from xtuner.v1.module.dispatcher import (
    CombineResult,
    DispatchResult,
    PostDispatchResult,
    PreCombineResult,
    PreDispatchResult,
    build_dispatcher,
)
from xtuner.v1.module.grouped_linear.moe_group_linear import build_grouped_linear
from xtuner.v1.module.rope import RopeScalingConfig
from xtuner.v1.ops.act_fn import get_act_fn, get_gated_act_fn
from xtuner.v1.ops.fp32_linear import fp32_linear
from xtuner.v1.utils import ForwardState

from ..linear import build_linear


if TYPE_CHECKING:
    from xtuner.v1.module.attention.csa2.attention import CSA2Attention


RouterLogits: TypeAlias = torch.Tensor
RouterWeights: TypeAlias = torch.Tensor
RouterTopKIds: TypeAlias = torch.Tensor
HiddenStates: TypeAlias = torch.Tensor


def _prepare_rollout_routed_experts_for_router(
    rollout_routed_experts: torch.Tensor,
    hidden_states: torch.Tensor,
    *,
    offload_rollout_routed_experts: bool,
) -> torch.Tensor:
    """Move one layer's routed-expert IDs to the router index dtype."""
    if offload_rollout_routed_experts and rollout_routed_experts.device != hidden_states.device:
        rollout_routed_experts = rollout_routed_experts.contiguous()
    return rollout_routed_experts.to(device=hidden_states.device, dtype=torch.long)


class MoEDecoderLayerOutput(TypedDict):
    """Per-micro-batch outputs of one :class:`MoEDecoderLayer` forward."""

    hidden_states: HiddenStates
    router_logits: RouterLogits
    router_weights: RouterWeights
    router_topk_ids: RouterTopKIds


class MoEDecoderLayerMicroBatchOutput(TypedDict):
    """Outputs of one :class:`MoEDecoderLayer` forward over several micro-
    batches (domino EP).

    Each field holds one entry per micro-batch, in input order.
    """

    hidden_states: list[HiddenStates]
    router_logits: list[RouterLogits]
    router_weights: list[RouterWeights]
    router_topk_ids: list[RouterTopKIds]


class MoEActFnProtocol(Protocol):
    def __call__(
        self, fused_x: torch.Tensor, split_dim: int = -1, router_weights: torch.Tensor | None = None
    ) -> torch.Tensor: ...


class MoEActFnConfig(BaseModel):
    """Activation of the routed experts, applied to the fused gate-up output.

    Args:
        act_type (Literal["clipped_swiglu", "clamped_swiglu", "clamped_swiglu_fp32", "swiglu"]): The
            formula; ``clamped_swiglu_fp32`` is ``clamped_swiglu`` computed in float32 and rounded
            once, the arithmetic of DeepSeek-V4's reference ``Expert.forward``. It alone takes the
            routing weight of every row (``router_weights``) into the activation.
        clip_alpha (float | None): Slope of GPT-OSS's clipped SwiGLU.
        clip_limit (float | None): The clamp of every clipped or clamped variant.
    """

    model_config = ConfigDict(extra="forbid")
    act_type: Literal["clipped_swiglu", "clamped_swiglu", "clamped_swiglu_fp32", "swiglu"] = "swiglu"

    clip_alpha: float | None = None
    clip_limit: float | None = None

    @property
    def takes_router_weights(self) -> bool:
        """Whether the activation takes the routing weight of every row, to
        multiply it in float32."""
        return self.act_type == "clamped_swiglu_fp32"

    @model_validator(mode="after")
    def _check_clip_limit(self) -> "MoEActFnConfig":
        # Without it the activation reaches `clamp(max=None)`, whose RuntimeError says nothing
        # about the misconfiguration; fail where the mistake was made.
        if self.act_type in ("clipped_swiglu", "clamped_swiglu", "clamped_swiglu_fp32") and self.clip_limit is None:
            raise ValueError(f"act_type={self.act_type!r} requires clip_limit")
        return self

    def build(self) -> MoEActFnProtocol:
        """Build the activation.

        Returns:
            MoEActFnProtocol: ``(fused_x, split_dim) -> activated``, with the clamp bound in; it
            also takes ``router_weights`` when :attr:`takes_router_weights`.
        """
        act_fn = get_act_fn(self.act_type)

        if self.act_type == "clipped_swiglu":
            act_fn = partial(act_fn, alpha=self.clip_alpha, limit=self.clip_limit)
        elif self.act_type in ("clamped_swiglu", "clamped_swiglu_fp32"):
            act_fn = partial(act_fn, limit=self.clip_limit)
        return act_fn


class MoEMLP(nn.Module):
    """The shared experts: ``n_shared_experts`` gated MLPs as one.

    Args:
        hidden_size (int): Width of the block.
        n_shared_experts (int): How many experts are stacked into the one MLP.
        moe_intermediate_size (int): Intermediate width of one expert.
        hidden_act (str): Elementwise activation applied to the gate.
        mlp_bias (bool): Whether the projections carry a bias.
        swiglu_limit (float | None): Clamp of the SwiGLU; ``None`` leaves it unclamped.
        act_in_fp32 (bool): With a limit, clamp, activate and multiply in float32 and round once,
            as DeepSeek-V4's reference does.
        float8_cfg (Float8Config | None): FP8 recipe of the projections.
    """

    def __init__(
        self,
        *,
        hidden_size: int,
        n_shared_experts: int,
        moe_intermediate_size: int,
        hidden_act: str,
        mlp_bias: bool = False,
        swiglu_limit: float | None = None,
        act_in_fp32: bool = False,
        float8_cfg: Float8Config | None = None,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.intermediate_size = moe_intermediate_size * n_shared_experts
        self.gate_proj = build_linear(self.hidden_size, self.intermediate_size, bias=mlp_bias, float8_cfg=float8_cfg)
        self.up_proj = build_linear(self.hidden_size, self.intermediate_size, bias=mlp_bias, float8_cfg=float8_cfg)
        self.down_proj = build_linear(self.intermediate_size, self.hidden_size, bias=mlp_bias, float8_cfg=float8_cfg)
        self.act_fn = get_gated_act_fn(hidden_act, swiglu_limit, act_in_fp32)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(self.act_fn(self.gate_proj(x), self.up_proj(x)))


class MoEGate(nn.Module):
    def __init__(
        self,
        *,
        hidden_size: int,
        n_routed_experts: int,
        num_experts_per_tok: int,
        router_config: GreedyRouterConfig | NoAuxRouterConfig,
        gate_bias: bool = False,
        router_compute_dtype: Literal["float32", "native"] = "float32",
        router_projection_block_size: int = 0,
    ):
        super().__init__()
        self.n_routed_experts = n_routed_experts
        self.router_compute_dtype = router_compute_dtype
        self.router_projection_block_size = router_projection_block_size
        if router_projection_block_size and router_compute_dtype != "float32":
            raise ValueError("Fixed router projections require router_compute_dtype='float32'")

        self.gating_dim = hidden_size
        self.weight = nn.Parameter(torch.empty((self.n_routed_experts, self.gating_dim)))

        self.router = router_config.build(
            n_routed_experts=self.n_routed_experts,
            num_experts_per_tok=num_experts_per_tok,
        )

        self.gate_bias = gate_bias
        if self.gate_bias:
            self.bias = nn.Parameter(torch.zeros(self.n_routed_experts))

    def forward(
        self,
        hidden_states: torch.Tensor,
        rollout_routed_experts: torch.Tensor | None = None,
        image_mask: torch.Tensor | None = None,
        *,
        projection_block_size: int | None = None,
    ) -> RouterResults:
        _, _, h = hidden_states.shape
        ### compute gating score
        hidden_states = hidden_states.view(-1, h)

        if isinstance(self.weight, DTensor):
            weight = self.weight.to_local()
        else:
            weight = self.weight

        bias = None
        if self.gate_bias:
            bias = self.bias.to_local() if isinstance(self.bias, DTensor) else self.bias

        if self.router_compute_dtype == "native":
            logits = F.linear(hidden_states, weight, bias)
        else:
            bias = bias.float() if bias is not None else None
            block_size = self.router_projection_block_size if projection_block_size is None else projection_block_size
            logits = fp32_linear(hidden_states, weight, bias, block_size=block_size)
        if image_mask is None:
            return self.router(logits, rollout_routed_experts)
        return self.router(logits, rollout_routed_experts, image_mask=image_mask.reshape(-1))

        # Debug for aligning with hf implementation.
        # logits = F.linear(hidden_states, weight, bias)
        # gate = self.router(logits, rollout_routed_experts)
        # gate['topk_weights'] = gate['topk_weights'].float()
        # return gate


class MoEBlock(nn.Module):
    def __init__(
        self,
        *,
        hidden_size: int,
        moe_intermediate_size: int,
        n_routed_experts: int,
        moe_bias: bool = False,
        ep_mesh: DeviceMesh | None = None,
        expert_tp_mesh: DeviceMesh | None = None,
        float8_cfg: Float8Config | None = None,
        moe_act_fn_cfg: MoEActFnConfig,
        ep_tp_mesh: DeviceMesh | None = None,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.intermediate_size = moe_intermediate_size
        self.num_routed_experts = n_routed_experts
        self.ep_mesh = ep_mesh
        # self.fused_w1 = GroupedLinear(self.hidden_size, self.intermediate_size, self.num_routed_experts, ep_mesh)
        # self.fused_w3 = GroupedLinear(self.hidden_size, self.intermediate_size, self.num_routed_experts, ep_mesh)
        self.fused_w1w3 = build_grouped_linear(
            self.hidden_size,
            2 * self.intermediate_size,
            self.num_routed_experts,
            moe_bias=moe_bias,
            ep_mesh=self.ep_mesh,
            expert_tp_mesh=expert_tp_mesh,
            parallel_style="column",
            float8_cfg=float8_cfg,
            ep_tp_mesh=ep_tp_mesh,
            num_fused_projections=2,
        )
        self.fused_w2 = build_grouped_linear(
            self.intermediate_size,
            self.hidden_size,
            self.num_routed_experts,
            moe_bias=moe_bias,
            ep_mesh=self.ep_mesh,
            expert_tp_mesh=expert_tp_mesh,
            parallel_style="row",
            float8_cfg=float8_cfg,
            ep_tp_mesh=ep_tp_mesh,
        )
        self.moe_act = moe_act_fn_cfg.build()

    def forward(self, x, tokens_per_expert, decoding, router_weights: torch.Tensor | None = None):
        gate_up_out = self.fused_w1w3(x, tokens_per_expert, decoding)
        if router_weights is None:
            out = self.moe_act(gate_up_out, split_dim=-1)
        else:
            # One routing weight per row: the dispatcher hands them over to have them applied here,
            # before the down projection, instead of when the experts' outputs are combined.
            out = self.moe_act(gate_up_out, split_dim=-1, router_weights=router_weights)
        res = self.fused_w2(out, tokens_per_expert, decoding)
        return res


class MoEDecoderLayer(nn.Module):
    """MoE decoder layer."""

    def __init__(
        self,
        *,
        hidden_size: int,
        intermediate_size: int,
        moe_intermediate_size: int,
        mlp_bias: bool = False,
        gate_bias: bool = False,
        moe_bias: bool = False,
        hidden_act: str,
        swiglu_limit: float | None = None,
        act_in_fp32: bool = False,
        router_weight_in_activation: bool = False,
        rms_norm_eps: float = 1e-6,
        rms_norm_type: Literal["default", "zero_centered"] = "default",
        num_experts_per_tok: int,
        n_routed_experts: int,
        n_shared_experts: int,
        with_shared_expert_gate: bool = False,
        hidden_factor: float = 1.0,
        attention_config: MHAConfig | MLAConfig | GatedDeltaNetConfig | KDAConfig | CSA2Config,
        rope_scaling_cfg: RopeScalingConfig | None = None,
        layer_type: Literal["full_attention", "sliding_attention"] | None = None,
        generate_config: GenerateConfig | None = None,
        router_config: GreedyRouterConfig | NoAuxRouterConfig,
        router_compute_dtype: Literal["float32", "native"] = "float32",
        router_projection_block_size: int = 0,
        moe_act_fn_cfg: MoEActFnConfig,
        float8_cfg: Float8Config | None = None,
        layer_idx: int = 0,
        dispatcher: Literal["deepep", "all2all", "agrs"] | None,
        ep_mesh: DeviceMesh | None = None,
        expert_tp_mesh: DeviceMesh | None = None,
        ep_tp_mesh: DeviceMesh | None = None,
    ):
        super().__init__()
        self.ep_mesh = ep_mesh
        self.ep_tp_mesh = ep_tp_mesh
        self.hidden_size = hidden_size
        self.n_routed_experts = n_routed_experts
        self.n_shared_experts = n_shared_experts
        self.hidden_factor = hidden_factor
        # The routing weights go with the tokens to the experts and into the activation there
        # (float32), and the experts' outputs are added in float32 when they come back.
        self.router_weight_in_activation = router_weight_in_activation
        if router_weight_in_activation and not moe_act_fn_cfg.takes_router_weights:
            # The layers multiply the routing weight into the experts' activation, which only this
            # activation takes; any other one would fail inside the experts' forward, with a TypeError.
            raise ValueError(
                "router_weight_in_activation multiplies the routing weight inside the experts' activation, "
                f"which only act_type='clamped_swiglu_fp32' takes; "
                f"got moe_act_fn_cfg.act_type={moe_act_fn_cfg.act_type!r}"
            )

        self.self_attn: (
            MultiHeadAttention | MultiLatentAttention | GatedDeltaNet | KimiDeltaAttention | "CSA2Attention"
        ) = attention_config.build(
            hidden_size=hidden_size,
            layer_idx=layer_idx,
            generate_config=generate_config,
            rope_scaling_cfg=rope_scaling_cfg,
            layer_type=layer_type,
            float8_cfg=float8_cfg,
        )
        self.input_layernorm = RMSNorm(hidden_size, eps=rms_norm_eps, type=rms_norm_type)
        self.layer_idx = layer_idx

        self.with_shared_expert_gate = with_shared_expert_gate
        self.shared_expert_gate: nn.Module | None
        self.shared_experts: MoEMLP | None

        if n_shared_experts > 0:
            self.shared_experts = MoEMLP(
                hidden_size=hidden_size,
                n_shared_experts=n_shared_experts,
                moe_intermediate_size=moe_intermediate_size,
                hidden_act=hidden_act,
                mlp_bias=mlp_bias,
                swiglu_limit=swiglu_limit,
                act_in_fp32=act_in_fp32,
                float8_cfg=float8_cfg,
            )
            if with_shared_expert_gate:
                self.shared_expert_gate = build_linear(hidden_size, 1, bias=False)
        else:
            self.shared_experts = None
            self.shared_expert_gate = None

        self.post_attention_layernorm = RMSNorm(hidden_size, eps=rms_norm_eps, type=rms_norm_type)

        self.gate = MoEGate(
            hidden_size=hidden_size,
            n_routed_experts=n_routed_experts,
            num_experts_per_tok=num_experts_per_tok,
            router_config=router_config,
            gate_bias=gate_bias,
            router_compute_dtype=router_compute_dtype,
            router_projection_block_size=router_projection_block_size,
        )
        self.experts = MoEBlock(
            hidden_size=hidden_size,
            moe_intermediate_size=moe_intermediate_size,
            n_routed_experts=n_routed_experts,
            moe_bias=moe_bias,
            ep_mesh=ep_mesh,
            expert_tp_mesh=expert_tp_mesh,
            float8_cfg=float8_cfg,
            moe_act_fn_cfg=moe_act_fn_cfg,
            ep_tp_mesh=ep_tp_mesh,
        )
        # TODO: (yehaochen) Maybe should be replaced by build_dispatcher
        process_group = ep_mesh.get_group() if ep_mesh is not None else None
        tp_group = expert_tp_mesh.get_group() if expert_tp_mesh is not None else None
        ep_tp_group = ep_tp_mesh._flatten().get_group() if ep_tp_mesh is not None else None
        self.dispatcher = build_dispatcher(
            dispatcher=dispatcher,
            n_routed_experts=n_routed_experts,
            ep_group=process_group,
            tp_group=tp_group,
            ep_tp_group=ep_tp_group,
            training_dtype="fp8" if float8_cfg is not None else "bf16",
            generate_dtype=generate_config.dtype if generate_config is not None else "bf16",
            router_weight_in_activation=router_weight_in_activation,
        )
        # Set by the owning model for the duration of a train step; receives this rank's grouped-GEMM row count
        # (routed token copies landing on its local experts) after every dispatch.
        self.recv_tokens_hook: Callable[[int], None] | None = None

    def forward(
        self,
        hidden_states: torch.Tensor | list[torch.Tensor],
        *,
        seq_ctx: SequenceContext | list[SequenceContext],
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | list[tuple[torch.Tensor, torch.Tensor]],
    ) -> MoEDecoderLayerOutput | MoEDecoderLayerMicroBatchOutput:
        """Forward pass of the MoE decoder layer.

        Passing lists runs several equal-shaped micro-batches in one layer invocation (domino EP),
        so that the expert dispatch/combine communication of one micro-batch overlaps the expert
        compute of another.

        Args:
            hidden_states (torch.Tensor | list[torch.Tensor]): Input hidden states, one tensor per
                micro-batch.
            seq_ctx (SequenceContext | list[SequenceContext]): Sequence context, aligned with
                ``hidden_states``.
            position_embeddings (tuple[torch.Tensor, torch.Tensor] | list[tuple[torch.Tensor, torch.Tensor]]):
                Rotary position embeddings ``(cos, sin)``, aligned with ``hidden_states``.

        Returns:
            MoEDecoderLayerOutput | MoEDecoderLayerMicroBatchOutput: Hidden states and router
            results. Scalar fields for a single ``hidden_states`` tensor, per-micro-batch lists for
            a list of them.
        """
        if not isinstance(hidden_states, list):
            assert isinstance(seq_ctx, SequenceContext), (
                f"seq_ctx should be a SequenceContext instance but got {seq_ctx}"
            )
            assert isinstance(position_embeddings, tuple) and len(position_embeddings) == 2, (
                "position_embeddings should be a tuple of two tensors (position_ids, position_embeds)"
            )
            return self._forward(
                hidden_states=hidden_states,
                seq_ctx=seq_ctx,
                position_embeddings=position_embeddings,
            )

        assert isinstance(seq_ctx, list) and len(seq_ctx) == len(hidden_states), (
            "seq_ctx should be a list of SequenceContext instances with the same length as hidden_states"
        )
        assert isinstance(position_embeddings, list) and len(position_embeddings) == len(hidden_states), (
            "position_embeddings should be a list of tuples with the same length as hidden_states"
        )

        if self.router_weight_in_activation:
            raise NotImplementedError("router_weight_in_activation is not implemented for a list of hidden states")
        return self._micro_batch_forward(
            hidden_states_list=hidden_states,
            seq_ctx_list=seq_ctx,
            position_embeddings_list=position_embeddings,
        )

    def _hf_expert_forward_for_debug(self, hidden_states: torch.Tensor, router_results: RouterResults, origin_shape):
        # xtuner: num_experts * 2 * expert_dim, hidden_size
        # hf: num_experts, 2 * expert_dim, hidden_size
        origin_gate_up_proj = self.experts.fused_w1w3.weight
        gate_up_proj = origin_gate_up_proj.view(
            self.n_routed_experts, 2 * self.experts.intermediate_size, self.hidden_size
        )

        # xtuner: num_experts * hidden_size, expert_dim
        # hf: num_experts, hidden_size, expert_dim
        origin_down_proj = self.experts.fused_w2.weight
        down_proj = origin_down_proj.view(self.n_routed_experts, self.hidden_size, self.experts.intermediate_size)

        from transformers.activations import ACT2FN

        act_fn = ACT2FN["silu"]

        hidden_states_reshaped = hidden_states.view(-1, hidden_states.size(-1))
        combined_hidden_states = torch.zeros_like(hidden_states_reshaped)
        with torch.no_grad():
            expert_mask = torch.nn.functional.one_hot(router_results["topk_ids"], num_classes=self.n_routed_experts)
            expert_mask = expert_mask.permute(2, 1, 0)
            expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()
        for expert_idx in expert_hit:
            expert_idx = expert_idx[0]
            if expert_idx == self.n_routed_experts:
                continue
            top_k_pos, token_idx = torch.where(expert_mask[expert_idx])
            current_state = hidden_states_reshaped[token_idx]
            gate, up = nn.functional.linear(current_state, gate_up_proj[expert_idx]).chunk(2, dim=-1)
            current_hidden_states = act_fn(gate) * up
            current_hidden_states = nn.functional.linear(current_hidden_states, down_proj[expert_idx])
            current_hidden_states = current_hidden_states * router_results["topk_weights"][token_idx, top_k_pos, None]
            combined_hidden_states.index_add_(0, token_idx, current_hidden_states.to(combined_hidden_states.dtype))

        combined_hidden_states = combined_hidden_states.view(*origin_shape)
        return combined_hidden_states

    def _forward(
        self,
        hidden_states: torch.Tensor,
        seq_ctx: SequenceContext,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_kwargs: dict[str, object] | None = None,
    ) -> MoEDecoderLayerOutput:
        residual, hidden_states, router_results, attn_outputs = self._pre_moe_forward(
            hidden_states=hidden_states,
            seq_ctx=seq_ctx,
            position_embeddings=position_embeddings,
            state=ForwardState.TRAINING,
            attention_kwargs=attention_kwargs,
        )

        combined_hidden_states = self._routed_experts(hidden_states, router_results)

        # debug for aligning with hf implementation.
        # combined_hidden_states = self._hf_expert_forward_for_debug(
        #     hidden_states, router_results, hidden_states.shape
        # )

        # ProberList.after_combine(self.layer_idx, combined_hidden_states)

        if self.n_shared_experts > 0:
            shared_experts_out = self._shared_experts_forward(hidden_states=hidden_states)
        else:
            shared_experts_out = None

        hidden_states = self._post_moe_forward(
            combined_hidden_states=combined_hidden_states,
            residual=residual,
            shared_experts_out=shared_experts_out,
        )
        return self._build_output(
            hidden_states=hidden_states,
            router_results=router_results,
            attn_outputs=attn_outputs,
        )

    def _routed_experts(self, hidden_states: torch.Tensor, router_results: RouterResults) -> torch.Tensor:
        """The routed experts of every token: dispatch, experts, combine.

        A method of its own so that a test can stand in for the dispatch and the experts, the
        parts that have CUDA kernels and no CPU implementation, and still run the rest of the
        layer as production code.

        Args:
            hidden_states (torch.Tensor): Inputs of the router, of shape ``[batch, sequence,
                hidden_size]``.
            router_results (dict): Router results with ``topk_ids`` and ``topk_weights``.

        Returns:
            torch.Tensor: Combined expert outputs, of the shape of ``hidden_states``.
        """
        origin_shape = hidden_states.shape

        # reshape hidden_states to (batch_size * seq_len, hidden_size)
        # ProberList.before_dispatch(
        #     self.layer_idx, hidden_states, router_results["topk_ids"], router_results["topk_weights"]
        # )
        pre_dispatched = self.dispatcher.dispatch_preprocess(
            hidden_states=hidden_states.view(-1, hidden_states.shape[-1]),
            topk_ids=router_results["topk_ids"],
            topk_weights=router_results["topk_weights"],
        )
        dispatched = self.dispatcher.dispatch(
            pre_dispatched=pre_dispatched,
            topk_weights=router_results["topk_weights"],
            decoding=False,
        )  # type: ignore[call-overload]
        post_dispatched = self.dispatcher.dispatch_postprocess(
            pre_dispatched=pre_dispatched,
            dispatched=dispatched,
        )
        if self.recv_tokens_hook is not None:
            self.recv_tokens_hook(post_dispatched["hidden_states"].shape[0])
        # ProberList.after_dispatch(
        #     self.layer_idx,
        #     post_dispatched["hidden_states"],
        #     post_dispatched["tokens_per_expert"],
        #     post_dispatched.get("row_ids_map"),  # type: ignore[arg-type]
        #     dispatched["topk_weights"],
        # )
        if self.ep_mesh is not None:
            # MoEBlock is fullgraph-compiled and shared by all decoder layers. Only the routed-token
            # dimension varies, so make it dynamic before entering the compile boundary to keep one
            # AOT Autograd save plan across the original forward and checkpoint replay.
            torch._dynamo.mark_dynamic(post_dispatched["hidden_states"], 0)
        experts_out = self.experts(
            post_dispatched["hidden_states"],
            post_dispatched["tokens_per_expert"],
            decoding=False,
            router_weights=post_dispatched.get("router_weights"),
        )
        # ProberList.before_combine(
        #     self.layer_idx,
        #     experts_out,
        #     post_dispatched.get("row_ids_map"),  # type: ignore[arg-type]
        #     dispatched["topk_weights"],
        # )
        pre_combined = self.dispatcher.combine_preprocess(
            hidden_states=experts_out,
            pre_dispatched=pre_dispatched,
            dispatched=dispatched,
            post_dispatched=post_dispatched,
            decoding=False,
        )

        combined = self.dispatcher.combine(
            pre_dispatched=pre_dispatched,
            dispatched=dispatched,
            post_dispatched=post_dispatched,
            pre_combined=pre_combined,
            decoding=False,
        )
        post_combined = self.dispatcher.combine_postprocess(
            pre_dispatched=pre_dispatched,
            dispatched=dispatched,
            post_dispatched=post_dispatched,
            pre_combined=pre_combined,
            combined=combined,
        )
        routed = post_combined["hidden_states"]
        return routed.view(*origin_shape)

    def _build_output(
        self,
        *,
        hidden_states: torch.Tensor,
        router_results: RouterResults,
        attn_outputs: AttnOutputs,
    ) -> MoEDecoderLayerOutput:
        """Build the public output; model-specific decoders may extend it."""
        return {
            "hidden_states": hidden_states,
            "router_logits": router_results["logits"],
            "router_weights": router_results["router_weights"],
            "router_topk_ids": router_results["topk_ids"],
        }

    def _micro_batch_forward(
        self,
        hidden_states_list: list[torch.Tensor],
        seq_ctx_list: list[SequenceContext],
        position_embeddings_list: list[tuple[torch.Tensor, torch.Tensor]],
        attention_kwargs_list: list[dict[str, object]] | None = None,
    ) -> MoEDecoderLayerMicroBatchOutput:
        origin_shape = hidden_states_list[0].shape
        assert all(hidden_states.shape == origin_shape for hidden_states in hidden_states_list), (
            "All hidden states should have the same shape"
        )
        intra_layer_micro_batch = len(hidden_states_list)
        residual_list: list[torch.Tensor] = []
        router_results_list: list[RouterResults] = []
        attn_outputs_list: list[AttnOutputs] = []
        if attention_kwargs_list is None:
            attention_kwargs_list = [{} for _ in hidden_states_list]
        assert len(attention_kwargs_list) == intra_layer_micro_batch

        pre_dispatched_list: list[PreDispatchResult] = []
        dispatched_list: list[DispatchResult] = []
        pre_moe_forward_out_list: list[torch.Tensor] = []

        # Attention + gate + pre-dispatch
        for (
            hidden_states,
            attention_kwargs,
            seq_ctx,
            position_embeddings,
        ) in zip(
            hidden_states_list,
            attention_kwargs_list,
            seq_ctx_list,
            position_embeddings_list,
        ):
            residual, hidden_states, router_results, attn_outputs = self._pre_moe_forward(
                hidden_states=hidden_states,
                seq_ctx=seq_ctx,
                position_embeddings=position_embeddings,
                state=ForwardState.TRAINING,
                attention_kwargs=attention_kwargs,
            )
            pre_moe_forward_out_list.append(hidden_states)
            hidden_states = hidden_states.view(-1, hidden_states.shape[-1])
            pre_dispatched = self.dispatcher.dispatch_preprocess(
                hidden_states=hidden_states,
                topk_ids=router_results["topk_ids"],
                topk_weights=router_results["topk_weights"],
                async_op=True,
            )
            pre_dispatched_list.append(pre_dispatched)
            residual_list.append(residual)
            router_results_list.append(router_results)
            attn_outputs_list.append(attn_outputs)

        post_dispatched_list: list[PostDispatchResult] = []
        experts_out_list: list[torch.Tensor] = []
        pre_combined_list: list[PreCombineResult] = []
        combined_list: list[CombineResult] = []

        # dispatch + experts + pre-combine
        for router_results, pre_dispatched in zip(
            router_results_list,
            pre_dispatched_list,
        ):
            dispatched = self.dispatcher.dispatch(
                pre_dispatched=pre_dispatched,
                topk_weights=router_results["topk_weights"],
                async_op=True,
            )
            # wait for pre-dispatch event
            post_dispatched = self.dispatcher.dispatch_postprocess(
                pre_dispatched=pre_dispatched,
                dispatched=dispatched,
                async_op=True,
            )
            if self.recv_tokens_hook is not None:
                self.recv_tokens_hook(post_dispatched["hidden_states"].shape[0])
            if self.ep_mesh is not None:
                # Preserve the same dynamic-token compile contract for every in-layer micro-batch.
                torch._dynamo.mark_dynamic(post_dispatched["hidden_states"], 0)
            experts_out = self.experts(
                post_dispatched["hidden_states"],
                post_dispatched["tokens_per_expert"],
                decoding=False,
            )

            pre_combined = self.dispatcher.combine_preprocess(
                hidden_states=experts_out,
                pre_dispatched=pre_dispatched,
                dispatched=dispatched,
                post_dispatched=post_dispatched,
                async_op=True,
            )

            post_dispatched_list.append(post_dispatched)
            experts_out_list.append(experts_out)
            dispatched_list.append(dispatched)
            pre_combined_list.append(pre_combined)

        for pre_combined, pre_dispatched, dispatched, post_dispatched in zip(
            pre_combined_list,
            pre_dispatched_list,
            dispatched_list,
            post_dispatched_list,
        ):
            combined = self.dispatcher.combine(
                pre_combined=pre_combined,
                pre_dispatched=pre_dispatched,
                dispatched=dispatched,
                post_dispatched=post_dispatched,
                async_op=True,
            )
            combined_list.append(combined)

        shared_experts_out_list: list[torch.Tensor | None]

        if self.n_shared_experts > 0:
            shared_experts_out_list = []
            for pre_moe_forward_out in pre_moe_forward_out_list:
                shared_experts_out = self._shared_experts_forward(
                    hidden_states=pre_moe_forward_out,
                )
                shared_experts_out_list.append(shared_experts_out)
        else:
            shared_experts_out_list = [None] * intra_layer_micro_batch

        hidden_states_out_list: list[torch.Tensor] = []
        for i in range(intra_layer_micro_batch):
            post_combined = self.dispatcher.combine_postprocess(
                pre_dispatched=pre_dispatched_list[i],
                dispatched=dispatched_list[i],
                post_dispatched=post_dispatched_list[i],
                pre_combined=pre_combined_list[i],
                combined=combined_list[i],
                async_op=True,
            )
            hidden_states = self._post_moe_forward(
                # hidden_states=pre_moe_forward_out_list[i],
                combined_hidden_states=post_combined["hidden_states"].view(*pre_moe_forward_out_list[i].shape),
                residual=residual_list[i],
                shared_experts_out=shared_experts_out_list[i],
            )
            hidden_states_out_list.append(hidden_states)

        return self._build_micro_batch_output(
            hidden_states_list=hidden_states_out_list,
            router_results_list=router_results_list,
            attn_outputs_list=attn_outputs_list,
        )

    def _build_micro_batch_output(
        self,
        *,
        hidden_states_list: list[torch.Tensor],
        router_results_list: list[RouterResults],
        attn_outputs_list: list[AttnOutputs],
    ) -> MoEDecoderLayerMicroBatchOutput:
        """Build the public micro-batch output; model-specific decoders may
        extend it."""
        return {
            "hidden_states": hidden_states_list,
            "router_logits": [router_results["logits"] for router_results in router_results_list],
            "router_weights": [router_results["router_weights"] for router_results in router_results_list],
            "router_topk_ids": [router_results["topk_ids"] for router_results in router_results_list],
        }

    def _pre_moe_forward(
        self,
        hidden_states: torch.Tensor,
        seq_ctx: SequenceContext,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        state: ForwardState,
        past_key_values: list[list[torch.Tensor]] | None = None,
        attention_kwargs: dict[str, object] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, RouterResults, AttnOutputs]:
        # NOTE: In order to allow `torch.compile` to compile the ops before and after attention as much as possible,
        # attention, post-layernorm and gate are implemented in one function
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)

        # Self Attention
        if state == ForwardState.TRAINING:
            attention_forward = cast(Callable[..., AttnOutputs], self.self_attn)
            attn_outputs = attention_forward(
                hidden_states=hidden_states,
                position_embeddings=position_embeddings,
                seq_ctx=seq_ctx,
                **(attention_kwargs or {}),
            )
            hidden_states = attn_outputs["projected_output"]
        elif state == ForwardState.PREFILLING:
            attn_outputs = {}
            assert past_key_values is not None, "past_key_values should be provided in pre-filling state"
            hidden_states = self.self_attn.prefilling(  # type: ignore
                hidden_states=hidden_states,
                position_embeddings=position_embeddings,
                seq_ctx=seq_ctx,
                past_key_values=past_key_values,
            )
        elif state == ForwardState.DECODING:
            attn_outputs = {}
            assert past_key_values is not None, "past_key_values should be provided in decoding state"
            hidden_states = self.self_attn.decoding(  # type: ignore
                hidden_states=hidden_states,
                position_embeddings=position_embeddings,
                seq_ctx=seq_ctx,
                past_key_values=past_key_values,
            )
        hidden_states = residual + hidden_states

        # Fully Connected
        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)

        if seq_ctx.rollout_routed_experts is not None and self.layer_idx < seq_ctx.rollout_routed_experts.shape[1]:
            rollout_routed_experts = seq_ctx.rollout_routed_experts[:, self.layer_idx, :]  # seq_l, expert
            # TODO: pin_memory() + to(device, non_blocking=True) on a CUDA stream would allow overlapping the transfer
            # with prior-layer compute
            rollout_routed_experts = _prepare_rollout_routed_experts_for_router(
                rollout_routed_experts,
                hidden_states,
                offload_rollout_routed_experts=seq_ctx.offload_rollout_routed_experts,
            )
        else:
            rollout_routed_experts = None
        router_results: RouterResults = self.gate(hidden_states, rollout_routed_experts)
        return residual, hidden_states, router_results, attn_outputs

    def _shared_experts_forward(
        self,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        assert self.shared_experts is not None, "Shared experts should be initialized when n_shared_experts > 0"
        shared_experts_out = self.shared_experts(hidden_states)

        if self.with_shared_expert_gate:
            assert self.shared_expert_gate is not None, (
                "Shared expert gate should be initialized when with_shared_expert_gate is True"
            )
            shared_experts_out = torch.sigmoid(self.shared_expert_gate(hidden_states)) * shared_experts_out

        return shared_experts_out

    def _post_moe_forward(
        self,
        combined_hidden_states: torch.Tensor,
        residual: torch.Tensor,
        shared_experts_out: torch.Tensor | None,
    ) -> torch.Tensor:
        if self.n_shared_experts > 0:
            shared_experts_out = cast(torch.Tensor, shared_experts_out)
            combined_hidden_states = combined_hidden_states + shared_experts_out
        return combined_hidden_states * self.hidden_factor + residual

    def build_kv_cache(
        self, max_batch_size: int | None = None, max_length: int | None = None, block_size: int | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self.self_attn.build_kv_cache(  # type: ignore
            max_batch_size=max_batch_size,
            max_length=max_length,
            block_size=block_size,
        )


class _BackwardSync(Function):
    @staticmethod
    def forward(
        ctx,
        input_tensor: torch.Tensor,
        previous_backward_event: torch.cuda.Event | None = None,
        finished_backward_event: torch.cuda.Event | None = None,
        name=None,
    ) -> torch.Tensor:
        ctx.previous_backward_event = previous_backward_event
        ctx.finished_backward_event = finished_backward_event
        ctx.name = name
        return input_tensor

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        current_stream = torch.cuda.current_stream()

        if ctx.previous_backward_event is not None:
            current_stream.wait_event(ctx.previous_backward_event)
        if ctx.finished_backward_event is not None:
            current_stream.record_event(ctx.finished_backward_event)

        return grad_output, None, None, None


backward_sync = _BackwardSync.apply
