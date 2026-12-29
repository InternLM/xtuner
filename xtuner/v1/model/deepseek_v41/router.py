# Copyright (c) OpenMMLab. All rights reserved.
"""DeepSeek-V4.1 私有的 NoAux 路由器与门控（vision bias 与分块投影）。

只挂在 DeepSeek-V4.1 模型目录下，不改动共享的 ``noaux_router.py`` 与 ``moe_components.py``：
- ``vision_bias=True`` 时额外持有 ``e_score_correction_bias_vl``，图像 span 内的 token 用它选专家，
  但路由权重仍来自不加偏置的分数（aux-loss-free 约定）；
- ``DeepseekV41Gate`` 与 ``MoEGate`` 调用约定一致，可通过 ``MoEFFN`` 的 ``gate_override`` 插入。
"""

import os
from functools import partial
from typing import Any, Literal

import torch
import torch.nn as nn
import torch.nn.functional as F
from pydantic import ConfigDict
from torch.distributed.tensor import DTensor
from typing_extensions import override

from xtuner.v1.module.router.noaux_router import NoAuxRouter, NoAuxRouterConfig, _sqrt_softplus
from xtuner.v1.module_core.decoder_layer.contract import RouterResults
from xtuner.v1.ops.fp32_linear import fp32_linear
from xtuner.v1.utils.device import get_device
from xtuner.v1.utils.init_weight import init_params


class DeepseekV41NoAuxRouterConfig(NoAuxRouterConfig):
    """DeepSeek-V4.1 NoAux 路由配置，额外支持图像 token 专属纠正偏置 ``vision_bias``。"""

    model_config = ConfigDict(extra="forbid")

    vision_bias: bool = False

    def build(self, n_routed_experts: int, num_experts_per_tok: int) -> NoAuxRouter:
        if self.use_grouped_router:
            if self.vision_bias:
                raise NotImplementedError("The bias of the image tokens needs the router without groups")
            # NoAuxGroupedRouter 不接受 vision_bias，剥离后用基类配置构造。
            base_fields = {k: v for k, v in self.model_dump().items() if k != "vision_bias"}
            return NoAuxRouterConfig(**base_fields).build(n_routed_experts, num_experts_per_tok)
        return DeepseekV41NoAuxRouter(
            scoring_func=self.scoring_func,
            router_scaling_factor=self.router_scaling_factor,
            norm_topk_prob=self.norm_topk_prob,
            n_group=self.n_group,
            topk_group=self.topk_group,
            router_bias_update_speed=self.router_bias_update_speed,
            n_routed_experts=n_routed_experts,
            num_experts_per_tok=num_experts_per_tok,
            vision_bias=self.vision_bias,
        )


class DeepseekV41NoAuxRouter(NoAuxRouter):
    """DeepSeek-V4.1 NoAux 路由器：分数决定权重，纠正偏置只决定选哪些专家。"""

    e_score_correction_bias: torch.FloatTensor
    e_score_correction_bias_vl: torch.FloatTensor
    fp32_buffer_names: Any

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
    ) -> None:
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
        self.vision_bias = vision_bias
        self.fp32_buffer_names = ("e_score_correction_bias",)
        if vision_bias:
            self.register_buffer(
                "e_score_correction_bias_vl",
                torch.zeros((self.n_routed_experts,), device=get_device(), dtype=torch.float32),
            )
            self.fp32_buffer_names = ("e_score_correction_bias", "e_score_correction_bias_vl")

    def init_weights(self) -> None:
        self.reset_router_buffers()

    @override
    def reset_router_buffers(self) -> None:
        # 文本与图像两套纠正偏置都要在从零初始化时清零，供 Backbone.init_weights 直接调用。
        super().reset_router_buffers()
        if self.vision_bias:
            self.e_score_correction_bias_vl.zero_()

    @torch.compiler.disable
    def forward(
        self,
        logits: torch.Tensor,
        rollout_routed_experts: torch.Tensor | None = None,
        image_mask: torch.Tensor | None = None,
    ) -> RouterResults:
        if image_mask is None:
            return super().forward(logits, rollout_routed_experts)
        if not self.vision_bias:
            raise ValueError("image_mask routing requires vision_bias=True")
        assert image_mask.shape == logits.shape[:1], (
            f"image_mask shape {image_mask.shape} does not match the {logits.shape[0]} routed tokens"
        )

        if self.scoring_func == "sigmoid":
            scores = logits.sigmoid()
        elif self.scoring_func == "sqrtsoftplus":
            scores = _sqrt_softplus(logits)
        else:
            raise NotImplementedError(f"insupportable scoring function for MoE gating: {self.scoring_func}")

        # 偏置只参与选专家，不进入 topk_weight；文本与图像 token 分别用各自的偏置。
        scores_for_choice = scores + torch.where(
            image_mask.unsqueeze(-1), self.e_score_correction_bias_vl, self.e_score_correction_bias
        )

        if os.getenv("XTUNER_ROUTER_DEBUG") == "true":
            noise = torch.randn_like(scores) * 50
            scores_for_choice = scores + noise

        if self.n_group != self.topk_group:
            assert len(logits.shape) == 2, f"expected 2D logits [tokens, experts], got {logits.shape}"
            bsz = 1
            seq_len, _ = logits.shape
            group_scores = scores_for_choice.view(bsz * seq_len, self.n_group, -1).topk(2, dim=-1)[0].sum(dim=-1)
            group_idx = torch.topk(group_scores, k=self.topk_group, dim=-1, sorted=False)[1]
            group_mask = torch.zeros_like(group_scores)
            group_mask.scatter_(1, group_idx, 1)
            score_mask = (
                group_mask.unsqueeze(-1)
                .expand(bsz * seq_len, self.n_group, self.n_routed_experts // self.n_group)
                .reshape(bsz * seq_len, -1)
            )
            scores_for_choice = scores_for_choice.masked_fill(~score_mask.bool(), 0.0)

        _, topk_idx = torch.topk(scores_for_choice, k=self.top_k, dim=-1)
        topk_ids = rollout_routed_experts if rollout_routed_experts is not None else topk_idx
        topk_weight = scores.gather(dim=1, index=topk_ids)

        scores_for_choice = scores_for_choice / torch.sum(scores_for_choice, dim=-1, keepdim=True)
        if self.top_k > 1 and self.norm_topk_prob:
            denominator = topk_weight.sum(dim=-1, keepdim=True) + 1e-20
            topk_weight = topk_weight / denominator
        topk_weight = topk_weight * self.router_scaling_factor

        tokens_per_expert = torch.histc(
            topk_ids.float(),
            bins=self.n_routed_experts,
            min=0,
            max=self.n_routed_experts,
        )
        return {
            "logits": logits,
            "router_weights": scores_for_choice,
            "topk_weights": topk_weight,
            "topk_ids": topk_ids,
            "tokens_per_expert": tokens_per_expert,
        }


class DeepseekV41Gate(nn.Module):
    """DeepSeek-V4.1 门控：``MoEGate`` 的 FP32 投影 + 模型私有 ``DeepseekV41NoAuxRouter``。

    可直接作为 ``MoEFFN(..., gate_override=...)`` 的门控；``forward`` 接受可选的
    ``image_mask``（``[batch, sequence]`` 或 ``[tokens]``）和单次 ``projection_block_size`` 覆盖。
    """

    def __init__(
        self,
        *,
        hidden_size: int,
        n_routed_experts: int,
        num_experts_per_tok: int,
        router_config: NoAuxRouterConfig,
        gate_bias: bool = False,
        router_compute_dtype: Literal["float32", "native"] = "float32",
        router_projection_block_size: int = 0,
        vision_bias: bool | None = None,
    ) -> None:
        super().__init__()
        self.n_routed_experts = n_routed_experts
        self.router_compute_dtype = router_compute_dtype
        self.router_projection_block_size = router_projection_block_size
        if router_projection_block_size and router_compute_dtype != "float32":
            raise ValueError("Fixed router projections require router_compute_dtype='float32'")

        self.gating_dim = hidden_size
        self.weight = nn.Parameter(torch.empty((self.n_routed_experts, self.gating_dim)))

        data = router_config.model_dump()
        inherited_vl = bool(data.pop("vision_bias", getattr(router_config, "vision_bias", False)))
        vl_flag = inherited_vl if vision_bias is None else vision_bias
        vision_cfg = DeepseekV41NoAuxRouterConfig(**data, vision_bias=vl_flag)
        self.router: nn.Module = vision_cfg.build(
            n_routed_experts=n_routed_experts, num_experts_per_tok=num_experts_per_tok
        )

        self.gate_bias = gate_bias
        if self.gate_bias:
            self.bias = nn.Parameter(torch.zeros(self.n_routed_experts))

    def init_weights(self) -> None:
        init_params(self.weight, partial(torch.nn.init.normal_, mean=0.0, std=0.02))
        if self.gate_bias:
            init_params(self.bias, nn.init.zeros_)
        if isinstance(self.router, DeepseekV41NoAuxRouter):
            self.router.init_weights()

    def forward(
        self,
        hidden_states: torch.Tensor,
        rollout_routed_experts: torch.Tensor | None = None,
        *,
        image_mask: torch.Tensor | None = None,
        projection_block_size: int | None = None,
    ) -> RouterResults:
        h = hidden_states.shape[-1]
        flat = hidden_states.reshape(-1, h)

        weight = self.weight.to_local() if isinstance(self.weight, DTensor) else self.weight
        bias = None
        if self.gate_bias:
            bias = self.bias.to_local() if isinstance(self.bias, DTensor) else self.bias

        if self.router_compute_dtype == "native":
            logits = F.linear(flat, weight, bias)
        else:
            bias = bias.float() if bias is not None else None
            block_size = self.router_projection_block_size if projection_block_size is None else projection_block_size
            logits = fp32_linear(flat, weight, bias, block_size=block_size)
        if image_mask is None:
            return self.router(logits, rollout_routed_experts)
        if not isinstance(self.router, DeepseekV41NoAuxRouter):
            raise NotImplementedError("The grouped router has no bias for the image tokens")
        return self.router(logits, rollout_routed_experts, image_mask=image_mask.reshape(-1))
