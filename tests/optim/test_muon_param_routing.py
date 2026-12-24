# Copyright (c) OpenMMLab. All rights reserved.
"""MuonConfig 的参数路由（真实的 ``build``，纯 CPU）。

``TestMuonParamRouting`` 覆盖 ``MuonConfig.build`` 的分组规则：

- ``test_2d_matrix_routes_to_muon_regular``：2D 矩阵进 Muon regular 组。
- ``test_conv1d_weight_routes_to_adamw``：3D depthwise conv1d 权重进 AdamW 组。
- ``test_1d_params_route_to_adamw``：1D 参数（norm、bias）进 AdamW 组。
- ``test_fused_expert_weights_keep_num_experts``：2D fused expert 权重仍按 ``num_experts`` 分组。
- ``test_gate_and_up_can_be_one_matrix_per_expert``：``moe_gate_up_joint`` 时 fused_w1w3 每个专家一张矩阵。
- ``test_fused_projections_can_be_taken_whole``：``split_fused_projections=False`` 时不收集模块的拆分声明。
- ``test_declared_2d_non_matrix_params_route_to_adamw``：模块声明为"非矩阵"的 2D 参数走 AdamW。
- ``test_param_roles_override_shape_and_embedding_rules``：模块声明的 ``get_muon_param_roles`` 覆盖形状与词表默认规则。
- ``test_per_module_num_routed_experts_groups_experts_separately``：不同模块声明各自的 ``num_routed_experts`` 时按专家数分组。
"""

from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import torch
import torch.nn as nn
from torch import Tensor

from xtuner.v1.config.optim import MuonConfig


class _MuonRoutingProbe(nn.Module):
    """Minimal stand-in exposing the interfaces MuonConfig.build() relies
    on."""

    def __init__(self) -> None:
        super().__init__()
        self.config = SimpleNamespace(n_routed_experts=2)
        self.proj = nn.Linear(8, 8, bias=False)
        self.self_attn_conv1d = nn.Conv1d(8, 8, kernel_size=4, groups=8, bias=False)
        self.norm = nn.LayerNorm(8)
        self.fused_w1w3 = nn.Linear(8, 2 * 2 * 4, bias=False)
        self.fused_w2 = nn.Linear(4, 2 * 8, bias=False)

    def trainable_parameters(self) -> list[tuple[str, nn.Parameter]]:
        return [(name, p) for name, p in self.named_parameters()]


class _MuonExcludedProbe(nn.Module):
    """Declares parameters that are stored in two dimensions but are not one
    matrix."""

    def __init__(self) -> None:
        super().__init__()
        self.table = nn.Embedding(16, 8)
        self.scale = nn.Parameter(torch.ones(2, 8))
        self.matrix = nn.Linear(8, 8, bias=False)

    def get_muon_excluded_params(self) -> tuple[Tensor, ...]:
        return self.table.weight, self.scale


class _MuonSplitProbe(nn.Module):
    """Declares the row blocks of a fused projection to Muon."""

    def __init__(self) -> None:
        super().__init__()
        self.config = SimpleNamespace(n_routed_experts=1)
        self.fused = nn.Linear(8, 8, bias=False)

    def get_muon_split_sizes(self) -> dict[Tensor, tuple[int, ...]]:
        return {self.fused.weight: (4, 4)}

    def trainable_parameters(self) -> list[tuple[str, nn.Parameter]]:
        return [(name, p) for name, p in self.named_parameters()]


class TestMuonParamRouting:
    """路由规则：按 ndim == 2 与名字模式把参数分进 Muon / AdamW 组。"""

    def _build_param_groups(self, model: nn.Module) -> dict[int, dict[str, Any]]:
        # MuonConfig.build 的路由契约是它组装的 param_groups；真实 Muon 构造要求 DTensor 参数和
        # 分布式运行时（__init__ 会按 mesh 分组并建子通信组），对纯路由单测属于过重协作者，故在此
        # 拦截；dist 是项目外依赖，一并 patch 掉以便脱离分布式环境运行
        with patch("xtuner.v1.config.optim.Muon") as muon_cls, patch("xtuner.v1.config.optim.dist"):
            MuonConfig().build(model)
        assert muon_cls.call_args is not None, "MuonConfig.build() must construct the Muon optimizer"
        param_groups = muon_cls.call_args.args[0]
        return {id(p): group for group in param_groups for p in group["params"]}

    def test_2d_matrix_routes_to_muon_regular(self) -> None:
        # 普通 2D 权重应进 Muon regular 组，不带 num_experts
        model = _MuonRoutingProbe()
        group = self._build_param_groups(model)[id(model.proj.weight)]
        assert "algorithm" not in group
        assert "num_experts" not in group

    def test_conv1d_weight_routes_to_adamw(self) -> None:
        # 3D depthwise conv1d 权重 [C, 1, K] 应进 AdamW 组，不走 Muon
        model = _MuonRoutingProbe()
        group = self._build_param_groups(model)[id(model.self_attn_conv1d.weight)]
        assert group.get("algorithm") == "adamw"

    def test_1d_params_route_to_adamw(self) -> None:
        # 1D 参数（norm 的 weight/bias）应进 AdamW 组
        model = _MuonRoutingProbe()
        groups = self._build_param_groups(model)
        assert groups[id(model.norm.weight)].get("algorithm") == "adamw"
        assert groups[id(model.norm.bias)].get("algorithm") == "adamw"

    def test_fused_expert_weights_keep_num_experts(self) -> None:
        # 2D fused expert 权重应留在 Muon MoE 组并保留 num_experts（fused_w1w3 翻倍）
        model = _MuonRoutingProbe()
        groups = self._build_param_groups(model)
        assert groups[id(model.fused_w1w3.weight)]["num_experts"] == 4
        assert groups[id(model.fused_w2.weight)]["num_experts"] == 2

    def test_gate_and_up_can_be_one_matrix_per_expert(self) -> None:
        # moe_gate_up_joint：fused_w1w3 每个专家当成一张矩阵（AutoModel 的做法），fused_w2 不变
        model = _MuonRoutingProbe()
        with patch("xtuner.v1.config.optim.Muon") as muon_cls, patch("xtuner.v1.config.optim.dist"):
            MuonConfig(moe_gate_up_joint=True).build(model)
        groups = {id(p): group for group in muon_cls.call_args.args[0] for p in group["params"]}
        assert groups[id(model.fused_w1w3.weight)]["num_experts"] == 2
        assert groups[id(model.fused_w2.weight)]["num_experts"] == 2

    def test_fused_projections_can_be_taken_whole(self) -> None:
        # split_fused_projections=False：不收集模块的拆分声明，每个融合投影当成一张矩阵（AutoModel 的做法）
        model = _MuonSplitProbe()
        with patch("xtuner.v1.config.optim.Muon") as muon_cls, patch("xtuner.v1.config.optim.dist"):
            MuonConfig().build(model)
            assert muon_cls.call_args.kwargs["muon_split_sizes"] == {model.fused.weight: (4, 4)}
        with patch("xtuner.v1.config.optim.Muon") as muon_cls, patch("xtuner.v1.config.optim.dist"):
            MuonConfig(split_fused_projections=False).build(model)
            assert muon_cls.call_args.kwargs["muon_split_sizes"] == {}

    def test_declared_2d_non_matrix_params_route_to_adamw(self) -> None:
        # 查表和逐通道增益也存成 2D：模块用 get_muon_excluded_params 声明它们，走 AdamW；
        # 同一模块里没被声明的矩阵照常进 Muon
        model = _MuonRoutingProbe()
        model.lookup = _MuonExcludedProbe()
        groups = self._build_param_groups(model)
        assert groups[id(model.lookup.table.weight)].get("algorithm") == "adamw"
        assert groups[id(model.lookup.scale)].get("algorithm") == "adamw"
        assert "algorithm" not in groups[id(model.lookup.matrix.weight)]

    def test_param_roles_override_shape_and_embedding_rules(self) -> None:
        # 声明为 embedding 的普通 2D 矩阵走 AdamW 词表组；声明为 matrix 的 [1, D] 参数进 Muon regular
        class _RoleProbe(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.config = SimpleNamespace(n_routed_experts=1)
                self.lookup = nn.Linear(8, 8, bias=False)
                self.gain = nn.Parameter(torch.ones(1, 8))

            def get_muon_param_roles(self) -> dict[Tensor, Any]:
                return {self.lookup.weight: "embedding", self.gain: "matrix"}

            def trainable_parameters(self) -> list[tuple[str, nn.Parameter]]:
                return [(name, p) for name, p in self.named_parameters()]

        model = _RoleProbe()
        groups = self._build_param_groups(model)
        assert groups[id(model.lookup.weight)].get("algorithm") == "adamw"
        assert groups[id(model.lookup.weight)].get("lr") is not None
        assert "num_experts" not in groups[id(model.gain)]
        assert groups[id(model.gain)].get("algorithm") != "adamw"

    def test_per_module_num_routed_experts_groups_experts_separately(self) -> None:
        # GroupedLinear 各自声明 num_routed_experts（主干 4、子模块 6），专家权重按所属模块专家数分组
        class _GroupedLinearProbe(nn.Module):
            def __init__(self, num_routed_experts: int) -> None:
                super().__init__()
                self.num_routed_experts = num_routed_experts
                self.weight = nn.Parameter(torch.ones(16, 8))

        class _StageProbe(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.fused_w1w3 = _GroupedLinearProbe(6)
                self.fused_w2 = _GroupedLinearProbe(6)

        class _ModelProbe(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.config = SimpleNamespace(n_routed_experts=4)
                self.fused_w1w3 = _GroupedLinearProbe(4)
                self.mtp_stage = _StageProbe()

            def trainable_parameters(self) -> list[tuple[str, nn.Parameter]]:
                return [(name, p) for name, p in self.named_parameters()]

        model = _ModelProbe()
        groups = self._build_param_groups(model)
        assert groups[id(model.fused_w1w3.weight)]["num_experts"] == 8
        assert groups[id(model.mtp_stage.fused_w1w3.weight)]["num_experts"] == 12
        assert groups[id(model.mtp_stage.fused_w2.weight)]["num_experts"] == 6
        assert groups[id(model.fused_w1w3.weight)] is not groups[id(model.mtp_stage.fused_w1w3.weight)]
