# Copyright (c) OpenMMLab. All rights reserved.
from typing import Any, cast

import torch
import torch.distributed as dist
import torch.nn.functional as F

from xtuner.v1.rl.tool_protocol import ProtocolTokenClass
from xtuner.v1.utils import get_logger

from ..utils import gather_logprobs
from .base_loss import (
    BaseRLLossConfig,
    BaseRLLossContext,
    BaseRLLossKwargs,
)
from .loss_fn import get_policy_loss_fn, kl_penalty


logger = get_logger()


class GRPOLossConfig(BaseRLLossConfig):
    """Configuration for GRPO loss computation in XTuner RL.

    ``GRPOLossConfig`` implements the loss configuration used by Group Relative
    Policy Optimization. It consumes advantages computed for each rollout group
    and supports optional KL regularization through ``BaseRLLossConfig``.

    Args:
        policy_loss_cfg (dict[str, Any]): Configuration parameters for the main policy loss.
            Contains algorithm-specific parameters for policy optimization.
        loss_reduction (str): Average over supervised tokens ("token", default) or
            average per-trial means ("sample"). Trial lengths are measured before rollout IS.
        use_kl_loss (bool): Whether to include KL divergence penalty in the loss.
            When True, requires a reference model for KL computation. Defaults to False.
        kl_loss_coef (float): Coefficient for weighting the KL divergence penalty.
            Controls the strength of regularization against the reference policy. Defaults to 0.001.
        kl_loss_type (Literal["kl", "k1", "abs", "mse", "k2", "low_var_kl", "k3"] | None):
            Type of KL penalty computation method. Different types provide various
            regularization behaviors and numerical stability properties. Defaults to None.
        rollout_is (RolloutImportanceSampling): Rollout importance sampling
            configuration. Defaults to ``RolloutImportanceSampling()``.

    **Examples:**

    Example GRPO loss configuration::

        config = GRPOLossConfig(
            policy_loss_cfg={
                "loss_type": "vanilla",
                "cliprange_low": 0.2,
                "cliprange_high": 0.2,
            },
            use_kl_loss=True,
            kl_loss_coef=0.001,
            kl_loss_type="low_var_kl",
        )
    """

    _supported_reductions = ("token", "sample")

    kl_pre_is_mask: bool = True
    proto_skeleton_pg_scale: float = 1.0
    proto_floor_coef: float = 0.0
    proto_floor_logprob: float = -0.01
    proto_floor_delta: float = 0.05
    forbid_malformed_proto_pos_adv: bool = False
    balance_proto_boundary_adv: bool = False

    @property
    def _protocol_regularization_enabled(self) -> bool:
        return (
            self.proto_floor_coef > 0.0
            or self.proto_skeleton_pg_scale < 1.0
            or self.forbid_malformed_proto_pos_adv
            or self.balance_proto_boundary_adv
        )

    def model_post_init(self, _context: Any) -> None:
        super().model_post_init(_context)
        if not 0.0 <= self.proto_skeleton_pg_scale <= 1.0:
            raise ValueError(f"proto_skeleton_pg_scale must be in [0, 1], got {self.proto_skeleton_pg_scale}")
        if self.proto_floor_coef < 0.0:
            raise ValueError(f"proto_floor_coef must be nonnegative, got {self.proto_floor_coef}")
        if self.proto_floor_logprob >= 0.0:
            raise ValueError(f"proto_floor_logprob must be negative, got {self.proto_floor_logprob}")
        if self.proto_floor_delta <= 0.0:
            raise ValueError(f"proto_floor_delta must be positive, got {self.proto_floor_delta}")
        has_kl_anchor = self.use_kl_loss and self.kl_loss_coef > 0.0
        has_floor_anchor = self.proto_floor_coef > 0.0
        if self.proto_skeleton_pg_scale < 1.0 and not (has_kl_anchor or has_floor_anchor):
            raise ValueError(
                "proto_skeleton_pg_scale < 1.0 requires proto_floor_coef > 0 or a KL anchor "
                "(use_kl_loss=True with kl_loss_coef > 0) to prevent ParaVT / Masked-KL format drift."
            )

    @property
    def loss_ctx_cls(self) -> type["GRPOLossContext"]:
        return GRPOLossContext

    @property
    def _loss_kwargs_cls(self) -> type["GRPOLossKwargs"]:
        return GRPOLossKwargs


class GRPOLossKwargs(BaseRLLossKwargs):
    """Keyword arguments for GRPO loss computation.

    Args:
        shifted_labels (torch.Tensor): The shifted labels for the input sequences.
        old_logprobs (torch.Tensor): Log probabilities from the old policy.
        advantages (torch.Tensor): Advantage estimates for the actions taken.
        policy_loss_weight (torch.Tensor): Weights for each token in the policy loss computation.
        ref_logprobs (torch.Tensor | None): Reference log probabilities for KL penalty, if used.
        kl_loss_weight (torch.Tensor | None): Weights for each token in the KL loss computation, if used.
    """

    pass


class GRPOLossContext(BaseRLLossContext):
    """GRPO loss context for reinforcement learning.

    Args:
        loss_cfg (GRPOLossConfig): Configuration for GRPO loss computation.
        loss_kwargs (GRPOLossKwargs): Keyword arguments required for loss calculation.
    """

    loss_cfg: GRPOLossConfig
    loss_kwargs: GRPOLossKwargs

    def __init__(self, loss_cfg: GRPOLossConfig, loss_kwargs: GRPOLossKwargs):
        super().__init__(loss_cfg, loss_kwargs)
        self.policy_loss_fn = get_policy_loss_fn(self.loss_cfg.policy_loss_cfg.get("loss_type", "vanilla"))

    @staticmethod
    def build_batches(loss_ctx_list: list["GRPOLossContext"]) -> list["GRPOLossContext"]:  # type: ignore[override]
        assert len(loss_ctx_list) > 0, "loss_ctx_list can not be empty"

        loss_cfg = loss_ctx_list[0].loss_cfg

        if loss_cfg.loss_reduction == "sample":
            return GRPOLossContext._build_sample_mean_batches(loss_ctx_list)

        shifted_labels_list = [loss_ctx.loss_kwargs.shifted_labels for loss_ctx in loss_ctx_list]

        # Compute the denominator used in the global calibration of the loss
        rank_grad_tokens = sum((labels != loss_cfg.ignore_idx).sum() for labels in shifted_labels_list)
        rank_grad_tokens = cast(torch.Tensor, rank_grad_tokens)
        global_grad_tokens = rank_grad_tokens
        if dist.is_initialized():
            dist.all_reduce(global_grad_tokens, op=dist.ReduceOp.SUM)

        if global_grad_tokens == 0:
            logger.warning(
                "Global gradient tokens is 0, which may lead to division by zero in loss weight calculation."
            )
            global_grad_tokens.add_(1)  # Avoid division by zero

        for loss_ctx in loss_ctx_list:
            loss_kwargs = loss_ctx.loss_kwargs

            shifted_labels = loss_kwargs.shifted_labels
            assert loss_kwargs.old_logprobs is not None, "old_logprobs can not be None"
            # compute loss weight
            policy_loss_weight = torch.ones_like(shifted_labels, dtype=torch.float32) / global_grad_tokens
            policy_loss_weight[shifted_labels == loss_cfg.ignore_idx] = 0.0
            if loss_kwargs.is_weights is not None:
                policy_loss_weight = policy_loss_weight * loss_kwargs.is_weights
            if loss_cfg.use_kl_loss:
                assert loss_kwargs.ref_logprobs is not None, "ref_logprobs can not be None"
                kl_mask = (
                    loss_kwargs.pre_is_valid_mask
                    if loss_cfg._use_pre_is_kl_mask and loss_kwargs.pre_is_valid_mask is not None
                    else (shifted_labels != loss_cfg.ignore_idx)
                )
                kl_loss_weight = (kl_mask.float() * loss_cfg.kl_loss_coef) / global_grad_tokens
            else:
                kl_loss_weight = None
            loss_kwargs.policy_loss_weight = policy_loss_weight
            loss_kwargs.kl_loss_weight = kl_loss_weight
            loss_kwargs.global_grad_tokens = global_grad_tokens
        return loss_ctx_list

    @staticmethod
    def _build_sample_mean_batches(contexts: list["GRPOLossContext"]) -> list["GRPOLossContext"]:
        cfg = contexts[0].loss_cfg
        # 每条非空 Trial 的权重跨 pack、跨 rank 加起来为 1。IS 拒绝不改变这个分母。
        weights = []
        for ctx in contexts:
            weight = ctx.loss_kwargs.loss_weight
            assert weight is not None, "sample reduction requires pre-IS trial weights"
            weights.append(weight)
        denominator = cast(torch.Tensor, sum(weight.sum() for weight in weights))
        if dist.is_initialized():
            dist.all_reduce(denominator, op=dist.ReduceOp.SUM)
        denominator.clamp_min_(1)  # 全空时所有权重均为零。

        for ctx, weight in zip(contexts, weights, strict=True):
            kwargs = ctx.loss_kwargs
            assert kwargs.old_logprobs is not None, "old_logprobs can not be None"
            ignored = kwargs.shifted_labels.eq(cfg.ignore_idx)
            pre_is_weight = (weight / denominator).float()
            # 保留 pre-IS Trial 归一化权重供 Huber floor 使用；严禁原地 masked_fill_ 污染 pre_is_weight。
            kwargs.loss_weight = pre_is_weight
            base = pre_is_weight.masked_fill(ignored, 0.0)
            kwargs.policy_loss_weight = base
            if kwargs.is_weights is not None:
                kwargs.policy_loss_weight = (base * kwargs.is_weights).masked_fill(ignored, 0.0)
            if cfg.use_kl_loss:
                assert kwargs.ref_logprobs is not None, "ref_logprobs can not be None"
                kl_mask = (
                    kwargs.pre_is_valid_mask
                    if cfg._use_pre_is_kl_mask and kwargs.pre_is_valid_mask is not None
                    else ~ignored
                )
                kwargs.kl_loss_weight = pre_is_weight * kl_mask.float() * cfg.kl_loss_coef
        return contexts

    def loss_fn(
        self,
        hidden_states: torch.Tensor,
        head_weight: torch.Tensor,
        head_bias: torch.Tensor | None,
        loss_kwargs: GRPOLossKwargs,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor | None, dict[str, Any]]]:
        """Step 2.a and 2.b in the loss calculation in
        xtuner/v1/loss/base_loss_ctx.py."""
        # We do linear forward here to simplify the implementation of chunk loss (saving memory).
        logits = F.linear(hidden_states, head_weight, head_bias)
        logits = logits.float()

        shifted_labels = loss_kwargs.shifted_labels
        old_logprobs = loss_kwargs.old_logprobs
        advantages = loss_kwargs.advantages
        policy_loss_weight = loss_kwargs.policy_loss_weight
        proto_token_class = loss_kwargs.proto_token_class
        is_valid_proto = (
            proto_token_class.eq(int(ProtocolTokenClass.VALID_PROTO)) if proto_token_class is not None else None
        )
        pg_advantages = advantages
        if proto_token_class is not None:
            assert is_valid_proto is not None
            if self.loss_cfg.proto_skeleton_pg_scale != 1.0:
                pg_advantages = torch.where(
                    is_valid_proto, pg_advantages * self.loss_cfg.proto_skeleton_pg_scale, pg_advantages
                )
            if self.loss_cfg.forbid_malformed_proto_pos_adv:
                is_malformed_proto = proto_token_class.eq(int(ProtocolTokenClass.MALFORMED_PROTO))
                pg_advantages = torch.where(
                    is_malformed_proto, torch.minimum(pg_advantages, torch.zeros_like(pg_advantages)), pg_advantages
                )
            if loss_kwargs.proto_boundary_adv_scale is not None:
                is_boundary_proto = proto_token_class.eq(int(ProtocolTokenClass.VALID_PROTO_BOUNDARY))
                pg_advantages = torch.where(
                    is_boundary_proto, pg_advantages * loss_kwargs.proto_boundary_adv_scale, pg_advantages
                )

        # _use_pre_is_kl_mask 下 KPop 掩码位仍需真实协议 token 的 logprob，不能退回 clip(min=0) 误取 token 0。
        gather_labels = (
            loss_kwargs.pre_is_shifted_labels
            if self.loss_cfg._use_pre_is_kl_mask and loss_kwargs.pre_is_shifted_labels is not None
            else shifted_labels
        )
        logprobs = gather_logprobs(logits, gather_labels)
        loss = self.policy_loss_fn(
            logprobs,
            old_logprobs,
            pg_advantages,
            policy_loss_weight,
            self.loss_cfg.policy_loss_cfg,
        )

        assert old_logprobs is not None
        valid_mask = shifted_labels != self.loss_cfg.ignore_idx
        valid_float = valid_mask.float()
        cliprange_low = self.loss_cfg.policy_loss_cfg.get("cliprange_low")
        cliprange_high = self.loss_cfg.policy_loss_cfg.get("cliprange_high")

        log_ratio = logprobs.detach() - old_logprobs.detach()
        log_ratio_safe = torch.clamp(log_ratio, min=-20.0, max=20.0)
        ratio = torch.exp(log_ratio_safe)
        kl1 = -log_ratio
        kl3 = ratio - 1.0 - log_ratio_safe
        ratio_abs_dev = (ratio - 1.0).abs()
        ratio_max = ratio.masked_fill(~valid_mask, 0.0).max()
        ratio_min = ratio.masked_fill(~valid_mask, float("inf")).min()
        extra_info = {
            "max_ratio": ratio_max,
            "reduced_train_policy_ratio_abs_dev_sum": (ratio_abs_dev * valid_float).sum(),
            "reduced_train_policy_kl1_sum": (kl1 * valid_float).sum(),
            "reduced_train_policy_kl3_sum": (kl3 * valid_float).sum(),
            "reduced_train_policy_valid_count": valid_float.sum(),
            "reduced_train_policy_ratio_max": ratio_max,
            "reduced_train_policy_ratio_min": ratio_min,
        }
        if cliprange_low is not None and cliprange_high is not None:
            clip_low_mask = ratio < 1 - cliprange_low
            clip_high_mask = ratio > 1 + cliprange_high
            extra_info["reduced_train_policy_clip_low_count"] = (clip_low_mask & valid_mask).float().sum()
            extra_info["reduced_train_policy_clip_high_count"] = (clip_high_mask & valid_mask).float().sum()

        if self.loss_cfg.use_kl_loss:
            ref_logprobs = loss_kwargs.ref_logprobs
            kl_loss_weight = loss_kwargs.kl_loss_weight
            assert ref_logprobs is not None and kl_loss_weight is not None, (
                "loss_kwargs.ref_logprobs and loss_kwargs.kl_loss_weight can not be None when use_kl_loss=True"
            )
            kl_loss = kl_penalty(logprobs, ref_logprobs, kl_loss_weight, self.loss_cfg.kl_loss_type)
            loss = loss + kl_loss

        if self.loss_cfg.proto_floor_coef > 0.0 and is_valid_proto is not None:
            # 单侧光滑 Huber 概率下界：仅作用于干净轨确定性骨架（VALID_PROTO），健康区 (logp >= tau) 梯度严格为 0。
            floor_valid_mask = (
                loss_kwargs.pre_is_valid_mask
                if self.loss_cfg._use_pre_is_kl_mask and loss_kwargs.pre_is_valid_mask is not None
                else valid_mask
            )
            is_clean = (
                loss_kwargs.proto_clean_mask
                if loss_kwargs.proto_clean_mask is not None
                else torch.ones_like(is_valid_proto, dtype=torch.bool)
            )
            floor_mask = is_valid_proto & is_clean & floor_valid_mask
            tau = self.loss_cfg.proto_floor_logprob
            delta = self.loss_cfg.proto_floor_delta
            deficit = torch.clamp(tau - logprobs, min=0.0)
            huber = torch.where(
                deficit <= delta,
                0.5 * deficit * deficit / delta,
                deficit - 0.5 * delta,
            )
            masked_huber = huber * floor_mask.float()
            if self.loss_cfg.loss_reduction == "sample":
                floor_weight = loss_kwargs.loss_weight
                assert floor_weight is not None, "sample reduction requires pre-IS loss_weight"
                proto_floor_loss = (masked_huber * floor_weight).sum() * self.loss_cfg.proto_floor_coef
            else:
                global_grad_tokens = loss_kwargs.global_grad_tokens
                assert global_grad_tokens is not None, "global_grad_tokens can not be None"
                proto_floor_loss = masked_huber.sum() * (self.loss_cfg.proto_floor_coef / global_grad_tokens)
            loss = loss + proto_floor_loss

        return loss, (logits, extra_info)
