import os
from typing import Annotated, Any, Literal

import torch
from cyclopts import Parameter
from pydantic import ConfigDict

from xtuner.v1.module_core.decoder_layer.contract import Router, RouterConfig, RouterResults
from xtuner.v1.utils.device import get_device


class NoAuxRouterConfig(RouterConfig):
    model_config = ConfigDict(extra="forbid")
    scoring_func: Annotated[Literal["sigmoid", "softmax", "sqrtsoftplus"], Parameter(group="router")]
    router_scaling_factor: Annotated[float, Parameter(group="router")]
    norm_topk_prob: Annotated[bool, Parameter(group="router")]
    n_group: int
    topk_group: int
    router_bias_update_speed: float = 0.001
    use_grouped_router: bool = False
    router_n_groups: int | None = None
    supports_bias_update: bool = True

    def build(
        self,
        n_routed_experts: int,
        num_experts_per_tok: int,
    ) -> "NoAuxRouter":
        cfg = self.model_dump()
        use_grouped_router = cfg.pop("use_grouped_router")
        router_n_groups = cfg.pop("router_n_groups")
        cfg.pop("supports_bias_update", None)
        if use_grouped_router:
            print("Using NoAuxGroupedRouter")
            assert router_n_groups is not None, "router_n_groups must be specified for NoAuxGroupedRouter"
            return NoAuxGroupedRouter(
                **cfg,
                n_routed_experts=n_routed_experts,
                num_experts_per_tok=num_experts_per_tok,
                router_n_groups=router_n_groups,
            )
        else:
            return NoAuxRouter(
                **cfg,
                n_routed_experts=n_routed_experts,
                num_experts_per_tok=num_experts_per_tok,
            )


class NoAuxRouter(Router):
    e_score_correction_bias: torch.FloatTensor

    def __init__(
        self,
        *,
        n_routed_experts: int,
        num_experts_per_tok: int,
        router_scaling_factor: float,
        scoring_func: Literal["sigmoid", "softmax", "sqrtsoftplus"],
        n_group: int,
        topk_group: int,
        norm_topk_prob: bool = True,
        router_bias_update_speed: float = 0.001,
    ):
        del router_bias_update_speed
        super().__init__()
        self.top_k = num_experts_per_tok
        self.n_routed_experts = n_routed_experts
        self.router_scaling_factor = router_scaling_factor
        self.scoring_func = scoring_func
        self.n_group = n_group
        self.topk_group = topk_group

        self.norm_topk_prob = norm_topk_prob
        self.register_buffer(
            "e_score_correction_bias", torch.empty((self.n_routed_experts), device=get_device(), dtype=torch.float32)
        )
        # The bias is accumulated after every optimizer step, so bf16 would eat the update; read by
        # `BaseModel.precision` to keep it out of dtype casts and write it back as fp32.
        self.fp32_buffer_names = ("e_score_correction_bias",)

    def reset_router_buffers(self) -> None:
        self.e_score_correction_bias.zero_()
        bias_vl = getattr(self, "e_score_correction_bias_vl", None)
        if bias_vl is not None:
            bias_vl.zero_()

    @torch.no_grad()
    def update_bias(self, *args: Any, **kwargs: Any) -> None:
        """Apply one auxiliary-loss-free correction-bias step.

        Accepts either precomputed ``updates`` from ``MoERuntime`` or ``(load_diff, speed)`` so the
        sign update can live on the router itself.
        """
        if "updates" in kwargs:
            self.e_score_correction_bias.add_(kwargs["updates"])
            return
        speed = kwargs.get("bias_update_speed", kwargs.get("speed", kwargs.get("router_bias_update_speed")))
        if "load_diff" in kwargs:
            load_diff = kwargs["load_diff"]
        elif len(args) == 1 and speed is None:
            self.e_score_correction_bias.add_(args[0])
            return
        elif args:
            load_diff = args[0]
            if len(args) >= 2 and speed is None:
                speed = args[1]
        else:
            raise TypeError("NoAuxRouter.update_bias requires updates or load_diff")
        assert speed is not None, "bias_update_speed is required when computing updates from load_diff"
        update_mask = load_diff != 0
        updates = torch.where(load_diff > 0, -speed, speed) * update_mask.float()
        self.e_score_correction_bias.add_(updates)

    def forward(self, logits, rollout_routed_experts: torch.Tensor | None = None) -> RouterResults:
        if self.scoring_func == "sigmoid":
            scores = logits.sigmoid()
        elif self.scoring_func == "sqrtsoftplus":
            scores = _sqrt_softplus(logits)
        else:
            # TODO: (yehaochen)support softmax
            raise NotImplementedError(f"insupportable scoring function for MoE gating: {self.scoring_func}")

        scores_for_choice = scores + self.e_score_correction_bias.unsqueeze(0)

        if os.getenv("XTUNER_ROUTER_DEBUG") == "true":
            noise = torch.randn_like(scores) * 50
            scores_for_choice = scores + noise

        if self.n_group != self.topk_group:
            assert len(logits.shape) == 2, (
                f"XTuner Internal bug, invalid logits shape: {logits.shape}, expected shape with "
                "`(seq_len, hidden_states)`"
            )
            bsz = 1
            seq_len, _ = logits.shape
            group_scores = (
                scores_for_choice.view(bsz * seq_len, self.n_group, -1).topk(2, dim=-1)[0].sum(dim=-1)
            )  # [n, n_group]
            group_idx = torch.topk(group_scores, k=self.topk_group, dim=-1, sorted=False)[1]  # [n, top_k_group]
            group_mask = torch.zeros_like(group_scores)  # [n, n_group]
            group_mask.scatter_(1, group_idx, 1)  # [n, n_group]
            score_mask = (
                group_mask.unsqueeze(-1)
                .expand(
                    bsz * seq_len,
                    self.n_group,
                    self.n_routed_experts // self.n_group,
                )
                .reshape(bsz * seq_len, -1)
            )  # [n, e]
            scores_for_choice = scores_for_choice.masked_fill(~score_mask.bool(), 0.0)  # [n, e]

        # select top-k experts
        # (only applicable when ep_size >= 64. when ep_size=32 (4 nodes), there is no need to employ this strategy)
        _, topk_idx = torch.topk(scores_for_choice, k=self.top_k, dim=-1)

        if rollout_routed_experts is not None:
            # seq_l, expert
            topk_ids = rollout_routed_experts
        else:
            topk_ids = topk_idx
        # seq_l, expert
        topk_weight = scores.gather(dim=1, index=topk_ids)

        # The returned `router_weights` is only used for computing balance loss
        # It should be normalized
        scores_for_choice = scores_for_choice / torch.sum(scores_for_choice, dim=-1, keepdim=True)

        if self.top_k > 1 and self.norm_topk_prob:
            denominator = topk_weight.sum(dim=-1, keepdim=True) + 1e-20
            topk_weight = topk_weight / denominator
        topk_weight = topk_weight * self.router_scaling_factor  # must multiply the scaling factor

        # TODO: (yehaochen) `Dispatcher` calculate the distribution duplicatedly
        tokens_per_expert = torch.histc(
            topk_ids.float(),
            bins=self.n_routed_experts,
            min=0,
            max=self.n_routed_experts,
        )  # .view(self.ep_mesh.size(), -1)

        return {
            "logits": logits,
            "router_weights": scores_for_choice,
            "topk_weights": topk_weight,
            "topk_ids": topk_ids,
            "tokens_per_expert": tokens_per_expert,
        }


class NoAuxGroupedRouter(NoAuxRouter):
    """Only works for ep_size == topk."""

    def __init__(
        self,
        *,
        n_routed_experts: int,
        num_experts_per_tok: int,
        router_scaling_factor: float,
        router_n_groups: int,
        scoring_func: Literal["sigmoid", "softmax", "sqrtsoftplus"],
        n_group: int,
        topk_group: int,
        norm_topk_prob: bool = True,
        router_bias_update_speed: float = 0.001,
    ):
        super().__init__(
            n_routed_experts=n_routed_experts,
            num_experts_per_tok=num_experts_per_tok,
            router_scaling_factor=router_scaling_factor,
            scoring_func=scoring_func,
            n_group=n_group,
            topk_group=topk_group,
            norm_topk_prob=norm_topk_prob,
            router_bias_update_speed=router_bias_update_speed,
        )
        self.router_n_groups = router_n_groups

    def forward(self, logits, rollout_routed_experts: torch.Tensor | None = None) -> RouterResults:
        seq, ne = logits.shape
        if self.scoring_func == "sigmoid":
            scores = logits.sigmoid()
        elif self.scoring_func == "sqrtsoftplus":
            scores = _sqrt_softplus(logits)
        else:
            # TODO: (yehaochen)support softmax
            raise NotImplementedError(f"insupportable scoring function for MoE gating: {self.scoring_func}")

        scores_for_choice = scores + self.e_score_correction_bias.unsqueeze(0)

        if os.getenv("XTUNER_ROUTER_DEBUG") == "true":
            noise = torch.randn_like(scores) * 50
            scores_for_choice = scores + noise

        # group-based selection (group size = n_routed_experts // 8) ---
        n_groups = self.router_n_groups
        assert self.n_routed_experts % n_groups == 0, f"n_routed_experts must be divisible by {n_groups}"
        assert self.top_k == 8, "top_k must be 8 for NoAuxRouterOpt"
        group_size = max(1, self.n_routed_experts // n_groups)

        scores_for_choice = scores_for_choice.view(seq, n_groups, group_size)
        group_local_max_idx = torch.topk(scores_for_choice, k=self.top_k // n_groups, dim=2)[
            1
        ]  # [seq, n_groups, top_k_per_group]
        group_offsets = (torch.arange(n_groups, device=scores_for_choice.device) * group_size).view(
            1, -1, 1
        )  # [1, n_groups, 1]
        topk_idx = (group_local_max_idx + group_offsets).to(torch.long)  # [seq, n_groups, top_k_per_group]
        scores_for_choice = scores_for_choice.view(seq, self.n_routed_experts)
        if rollout_routed_experts is not None:
            # seq_l, expert
            topk_ids = rollout_routed_experts
        else:
            topk_ids = topk_idx.view(seq, -1)  # [seq, top_k]
        # seq_l, expert
        topk_weight = scores.gather(dim=1, index=topk_ids)
        scores_for_choice = scores_for_choice.view(seq, self.n_routed_experts)

        # The returned `router_weights` is only used for computing balance loss
        # It should be normalized
        scores_for_choice = scores_for_choice / torch.sum(scores_for_choice, dim=-1, keepdim=True)

        if self.top_k > 1 and self.norm_topk_prob:
            denominator = topk_weight.sum(dim=-1, keepdim=True) + 1e-20
            topk_weight = topk_weight / denominator
        topk_weight = topk_weight * self.router_scaling_factor  # must multiply the scaling factor

        tokens_per_expert = torch.histc(
            topk_ids.float(),
            bins=self.n_routed_experts,
            min=0,
            max=self.n_routed_experts,
        )  # .view(self.ep_mesh.size(), -1)

        return {
            "logits": logits,
            "router_weights": scores_for_choice,
            "topk_weights": topk_weight,
            "topk_ids": topk_ids,
            "tokens_per_expert": tokens_per_expert,
        }


# Below this logit the sqrt branch is swapped for its asymptote exp(x / 2) (see _sqrt_softplus).
_SQRT_SOFTPLUS_STABLE_BELOW = -20.0


def _sqrt_softplus(logits: torch.Tensor) -> torch.Tensor:
    """DeepSeek-V4's router scoring, stable for very negative logits.

    For ``x < -20`` the softplus underflows towards zero (from about ``-104`` on it is exactly zero
    in float32), and the backward of ``sqrt`` then divides by zero; the asymptote ``exp(x / 2)``
    agrees with ``sqrt(softplus(x))`` to about 1e-9 relative there and has the clean gradient
    ``exp(x / 2) / 2``. Both branches are bounded before evaluation — the sqrt branch below, the
    asymptote above at the threshold — so an unselected ``torch.where`` branch cannot introduce a
    singular backward: ``exp`` overflows, and its gradient turns into NaN, above a logit of 177.
    """
    is_tail = logits < _SQRT_SOFTPLUS_STABLE_BELOW
    plain = torch.nn.functional.softplus(torch.where(is_tail, _SQRT_SOFTPLUS_STABLE_BELOW, logits)).sqrt()
    tail = torch.exp(torch.where(is_tail, logits, _SQRT_SOFTPLUS_STABLE_BELOW) * 0.5)
    return torch.where(is_tail, tail, plain)
