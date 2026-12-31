"""Stage-1 4-class ref-free tool protocol accumulator and WORLD reducer."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.distributed as dist

from xtuner.v1.rl.loss import BaseRLLossConfig, BaseRLLossContext
from xtuner.v1.rl.tool_protocol import ProtocolTokenClass


@dataclass
class _ProtoAccum:
    """Device-resident Stage-1 accumulators allocated once protocol tokens
    appear."""

    vp_skel_lp_sum: torch.Tensor
    vp_skel_count: torch.Tensor
    vp_skel_min_lp: torch.Tensor
    vp_dropped: torch.Tensor
    mal_tokens: torch.Tensor
    mal_dropped: torch.Tensor
    vp_bnd_lp_sum: torch.Tensor
    vp_bnd_count: torch.Tensor
    vp_bnd_raw_net_adv_sum: torch.Tensor
    vp_bnd_pg_net_adv_sum: torch.Tensor
    floor_active_count: torch.Tensor
    floor_total_count: torch.Tensor
    floor_numerator: torch.Tensor

    @classmethod
    def zeros(cls, device: torch.device | str) -> _ProtoAccum:
        def _zero() -> torch.Tensor:
            return torch.zeros((), dtype=torch.float64, device=device)

        return cls(
            vp_skel_lp_sum=_zero(),
            vp_skel_count=_zero(),
            vp_skel_min_lp=torch.full((), torch.inf, dtype=torch.float64, device=device),
            vp_dropped=_zero(),
            mal_tokens=_zero(),
            mal_dropped=_zero(),
            vp_bnd_lp_sum=_zero(),
            vp_bnd_count=_zero(),
            vp_bnd_raw_net_adv_sum=_zero(),
            vp_bnd_pg_net_adv_sum=_zero(),
            floor_active_count=_zero(),
            floor_total_count=_zero(),
            floor_numerator=_zero(),
        )


class ProtoPolicyStats:
    """Independent Stage-1 4-class tool protocol stats accumulator and WORLD
    reducer."""

    def __init__(self) -> None:
        self._has_proto_tokens: bool = False
        self._floor_denominator: torch.Tensor | None = None
        self._accum: _ProtoAccum | None = None

    def _ensure_accum(self, device: torch.device | str) -> _ProtoAccum:
        if self._accum is None:
            self._accum = _ProtoAccum.zeros(device)
        return self._accum

    def accumulate(self, ctx: BaseRLLossContext, *, loss_cfg: BaseRLLossConfig) -> None:
        """Accumulate Stage-1 4-class tool protocol stats after rollout IS."""
        loss_reduction = loss_cfg.loss_reduction
        post_valid = ctx.loss_kwargs.shifted_labels.ne(loss_cfg.ignore_idx)
        weight_f64: torch.Tensor | None = None
        if loss_reduction == "sample":
            weight = ctx.loss_kwargs.loss_weight
            if weight is not None:
                weight_f64 = weight.to(dtype=torch.float64)
                denom = weight_f64.sum()
                self._floor_denominator = denom if self._floor_denominator is None else self._floor_denominator + denom
        else:
            denom = post_valid.sum().double()
            self._floor_denominator = denom if self._floor_denominator is None else self._floor_denominator + denom

        proto_class = ctx.loss_kwargs.proto_token_class
        if proto_class is None:
            return

        self._has_proto_tokens = True
        acc = self._ensure_accum(ctx.loss_kwargs.shifted_labels.device)
        old_logprobs = ctx.loss_kwargs.old_logprobs
        pre_mask = ctx.loss_kwargs.pre_is_valid_mask
        assert old_logprobs is not None and pre_mask is not None
        old_lp_f64 = old_logprobs.double()
        advantages = ctx.loss_kwargs.advantages

        is_valid_proto = proto_class.eq(int(ProtocolTokenClass.VALID_PROTO)) & pre_mask
        is_boundary_proto = proto_class.eq(int(ProtocolTokenClass.VALID_PROTO_BOUNDARY)) & pre_mask
        is_malformed_proto = proto_class.eq(int(ProtocolTokenClass.MALFORMED_PROTO)) & pre_mask
        dropped = pre_mask & ~post_valid

        skel_lps = old_lp_f64[is_valid_proto]
        if skel_lps.numel() > 0:
            acc.vp_skel_lp_sum = acc.vp_skel_lp_sum + skel_lps.sum()
            acc.vp_skel_count = acc.vp_skel_count + skel_lps.numel()
            acc.vp_skel_min_lp = torch.minimum(acc.vp_skel_min_lp, skel_lps.min())
        acc.vp_dropped = acc.vp_dropped + (is_valid_proto & dropped).sum().double()
        acc.mal_tokens = acc.mal_tokens + is_malformed_proto.sum().double()
        acc.mal_dropped = acc.mal_dropped + (is_malformed_proto & dropped).sum().double()

        bnd_lps = old_lp_f64[is_boundary_proto]
        if bnd_lps.numel() > 0:
            acc.vp_bnd_lp_sum = acc.vp_bnd_lp_sum + bnd_lps.sum()
            acc.vp_bnd_count = acc.vp_bnd_count + bnd_lps.numel()
        bnd_scale = ctx.loss_kwargs.proto_boundary_adv_scale
        bnd_pg_adv = advantages if bnd_scale is None else advantages * bnd_scale
        acc.vp_bnd_raw_net_adv_sum = acc.vp_bnd_raw_net_adv_sum + advantages[is_boundary_proto].double().sum()
        acc.vp_bnd_pg_net_adv_sum = acc.vp_bnd_pg_net_adv_sum + bnd_pg_adv[is_boundary_proto].double().sum()

        anchor_valid_mask = pre_mask if loss_cfg._use_pre_is_kl_mask else post_valid
        clean_mask = ctx.loss_kwargs.proto_clean_mask
        if clean_mask is None:
            clean_mask = torch.ones_like(is_valid_proto, dtype=torch.bool)
        floor_mask = is_valid_proto & clean_mask & anchor_valid_mask
        proto_floor_logprob = float(loss_cfg.proto_floor_logprob)
        proto_floor_delta = float(loss_cfg.proto_floor_delta)
        proto_floor_coef = float(loss_cfg.proto_floor_coef)

        acc.floor_total_count = acc.floor_total_count + floor_mask.sum().double()
        acc.floor_active_count = (
            acc.floor_active_count + ((old_lp_f64 < proto_floor_logprob) & floor_mask).sum().double()
        )
        if proto_floor_coef > 0.0:
            deficit = torch.clamp(proto_floor_logprob - old_lp_f64, min=0.0)
            huber = torch.where(
                deficit <= proto_floor_delta,
                0.5 * deficit * deficit / proto_floor_delta,
                deficit - 0.5 * proto_floor_delta,
            )
            masked_huber = huber * floor_mask.double()
            if loss_reduction == "sample":
                if weight_f64 is not None:
                    acc.floor_numerator = acc.floor_numerator + (masked_huber * weight_f64).sum()
            else:
                acc.floor_numerator = acc.floor_numerator + masked_huber.sum()

    def finalize(
        self,
        *,
        device: torch.device | str,
        loss_cfg: BaseRLLossConfig,
    ) -> dict[str, float] | None:
        """Reduce Stage-1 4-class tool protocol stats across all ranks."""
        # 跨 rank 先对齐是否存在协议数据；无协议数据时直接返回 None，零额外集合通信。
        proto_present = self._has_proto_tokens
        if dist.is_initialized():
            present_tensor = torch.tensor(float(proto_present), dtype=torch.float32, device=device)
            dist.all_reduce(present_tensor, op=dist.ReduceOp.MAX)
            proto_present = bool(present_tensor.item() > 0)
        if not proto_present:
            return None

        acc = self._ensure_accum(device)
        floor_denom_t = (
            self._floor_denominator
            if self._floor_denominator is not None
            else torch.zeros((), dtype=torch.float64, device=device)
        )
        sums = torch.stack(
            (
                acc.vp_skel_lp_sum,
                acc.vp_skel_count,
                acc.vp_dropped,
                acc.mal_tokens,
                acc.mal_dropped,
                acc.vp_bnd_lp_sum,
                acc.vp_bnd_count,
                acc.vp_bnd_raw_net_adv_sum,
                acc.vp_bnd_pg_net_adv_sum,
                acc.floor_active_count,
                acc.floor_total_count,
                acc.floor_numerator,
                floor_denom_t,
            )
        )
        vp_skel_min_lp = acc.vp_skel_min_lp.clone()
        if dist.is_initialized():
            dist.all_reduce(sums, op=dist.ReduceOp.SUM)
            dist.all_reduce(vp_skel_min_lp, op=dist.ReduceOp.MIN)

        (
            vp_skel_lp_sum,
            vp_skel_count,
            vp_dropped,
            mal_tokens,
            mal_dropped,
            vp_bnd_lp_sum,
            vp_bnd_count,
            vp_bnd_raw_net_adv_sum,
            vp_bnd_pg_net_adv_sum,
            floor_active_count,
            floor_total_count,
            floor_numerator,
            floor_denominator,
        ) = sums.tolist()
        min_lp = float(vp_skel_min_lp.item())
        proto_floor_coef = float(loss_cfg.proto_floor_coef)
        return {
            "tool_protocol/vp_skeleton_mlp": vp_skel_lp_sum / vp_skel_count if vp_skel_count > 0.0 else 0.0,
            "tool_protocol/valid_proto_min_logprob": min_lp if math.isfinite(min_lp) else 0.0,
            "tool_protocol/vp_boundary_mlp": vp_bnd_lp_sum / vp_bnd_count if vp_bnd_count > 0.0 else 0.0,
            "tool_protocol/vp_boundary_raw_net_adv_sum": vp_bnd_raw_net_adv_sum,
            "tool_protocol/vp_boundary_pg_net_adv_sum": vp_bnd_pg_net_adv_sum,
            "tool_protocol/vp_skeleton_floor_active_ratio": (
                floor_active_count / floor_total_count if floor_total_count > 0.0 else 0.0
            ),
            "tool_protocol/vp_skeleton_floor_loss": (
                floor_numerator * proto_floor_coef / floor_denominator
                if proto_floor_coef > 0.0 and floor_denominator > 0.0
                else 0.0
            ),
            "tool_protocol/kpop_dropped_ratio_valid_proto": (
                vp_dropped / vp_skel_count if vp_skel_count > 0.0 else 0.0
            ),
            "tool_protocol/kpop_dropped_ratio_malformed_proto": (
                mal_dropped / mal_tokens if mal_tokens > 0.0 else 0.0
            ),
        }


__all__ = ["ProtoPolicyStats"]
