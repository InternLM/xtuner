import os
from typing import Annotated, Literal

import torch
import torch.nn as nn
from cyclopts import Parameter
from pydantic import BaseModel, ConfigDict

from xtuner.v1.utils.device import get_device

from .protocol import RouterProtocol, RouterResults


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
    threshold = torch.full_like(logits, _SQRT_SOFTPLUS_STABLE_BELOW)
    plain = torch.nn.functional.softplus(torch.where(is_tail, threshold, logits)).sqrt()
    tail = torch.exp(torch.where(is_tail, logits, threshold) * 0.5)
    return torch.where(is_tail, tail, plain)


class NoAuxRouterConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    scoring_func: Annotated[Literal["sigmoid", "softmax", "sqrtsoftplus"], Parameter(group="router")]
    router_scaling_factor: Annotated[float, Parameter(group="router")]
    norm_topk_prob: Annotated[bool, Parameter(group="router")]
    n_group: int
    topk_group: int
    router_bias_update_speed: float = 0.001
    use_grouped_router: bool = False
    router_n_groups: int | None = None
    vision_bias: bool = False

    def build(
        self,
        n_routed_experts: int,
        num_experts_per_tok: int,
    ):
        cfg = self.model_dump()
        use_grouped_router = cfg.pop("use_grouped_router")
        router_n_groups = cfg.pop("router_n_groups")
        if use_grouped_router:
            if self.vision_bias:
                raise NotImplementedError("The bias of the image tokens needs the router without groups")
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


class NoAuxRouter(nn.Module, RouterProtocol):
    """The aux-loss-free router: the scores pick the weights, the correction bias only picks the
    experts.

    Args:
        n_routed_experts (int): Experts to choose among.
        num_experts_per_tok (int): Experts every token goes to.
        router_scaling_factor (float): Scale applied to the routing weights.
        scoring_func (str): ``sigmoid``, ``softmax`` or ``sqrtsoftplus``.
        n_group (int): Groups the experts are cut into for the group selection.
        topk_group (int): Groups kept by the group selection.
        norm_topk_prob (bool): Normalize the routing weights of a token to sum to one.
        router_bias_update_speed (float): Speed of the update of the correction bias.
        vision_bias (bool): Also carry the bias of the tokens inside an image span, read where
            ``forward`` gets an ``image_mask``.
    """

    e_score_correction_bias: torch.FloatTensor
    e_score_correction_bias_vl: torch.FloatTensor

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
        vision_bias: bool = False,
    ):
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
        self.fp32_buffer_names: tuple[str, ...] = ("e_score_correction_bias",)
        if vision_bias:
            self.register_buffer(
                "e_score_correction_bias_vl",
                torch.empty((self.n_routed_experts,), device=get_device(), dtype=torch.float32),
            )
            self.fp32_buffer_names = ("e_score_correction_bias", "e_score_correction_bias_vl")

    def forward(
        self,
        logits: torch.Tensor,
        rollout_routed_experts: torch.Tensor | None = None,
        image_mask: torch.Tensor | None = None,
    ) -> RouterResults:
        """Pick the experts of every token.

        Args:
            logits (torch.Tensor): Router logits, ``[tokens, experts]``.
            rollout_routed_experts (torch.Tensor | None): Experts chosen elsewhere, ``[tokens,
                experts_per_token]``; given, they replace the selection.
            image_mask (torch.Tensor | None): Bool tensor, ``True`` at the tokens inside an image
                span; they pick their experts with ``e_score_correction_bias_vl``.

        Returns:
            RouterResults: The logits, the normalized scores, the weights and the IDs of the chosen
            experts, and the number of tokens per expert.
        """
        if self.scoring_func == "sigmoid":
            scores = logits.sigmoid()
        elif self.scoring_func == "sqrtsoftplus":
            scores = _sqrt_softplus(logits)
        else:
            # TODO: (yehaochen)support softmax
            raise NotImplementedError(f"insupportable scoring function for MoE gating: {self.scoring_func}")

        if image_mask is None:
            scores_for_choice = scores + self.e_score_correction_bias.unsqueeze(0)
        else:
            assert image_mask.shape == logits.shape[:1], (
                f"image_mask shape {image_mask.shape} does not match the {logits.shape[0]} routed tokens"
            )
            # The bias picks the experts but does not scale them: the weights come from the scores.
            scores_for_choice = scores + torch.where(
                image_mask.unsqueeze(-1), self.e_score_correction_bias_vl, self.e_score_correction_bias
            )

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
            "topkens_per_expert": tokens_per_expert,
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
        vision_bias: bool = False,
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
            vision_bias=vision_bias,
        )
        self.router_n_groups = router_n_groups

    def forward(
        self, logits, rollout_routed_experts: torch.Tensor | None = None, image_mask: torch.Tensor | None = None
    ) -> RouterResults:
        if image_mask is not None:
            raise NotImplementedError("The grouped router has no bias for the image tokens")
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
            "topkens_per_expert": tokens_per_expert,
        }
