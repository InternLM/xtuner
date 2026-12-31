"""F5 ``MuonConfig.build`` 消费 ``collect_optim_param_roles`` 的 CPU 真实优化器行为测试（零内部 mock）。

TestMuonRoleGroupingF5
    test_compose_3lr_roles_with_ac_wrapped_towers      多塔 AC 包装下 embedding/lm_head/adamw/muon_matrix 进入各自参数组
    test_tied_weights_never_duplicated_across_groups   跨槽位与跨塔 tied 权重去重且真实 Muon 优化器不报重复参数
    test_tied_embedding_priority_independent_of_order  tied embed/lm_head 无论注册先后与塔顺序均优先走 embed_lr
    test_tied_dedup_when_named_parameters_yields_dups  named_parameters 显式产出重复别名时仍去重
    test_orig_mod_segment_stripped_in_role_lookup      含 _orig_mod. 段参数名匹配清洗后的 adamw 与 muon_matrix 角色
"""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any, cast

import torch
import torch.distributed as dist
import torch.nn as nn

from xtuner.v1.config.optim import MuonConfig
from xtuner.v1.model.core import BaseComposeConfig, BaseComposeModel, BaseModel, XTunerBaseModelConfig
from xtuner.v1.model.core.runtime_compile import apply_activation_checkpointing, unwrap_checkpoint


class _MatrixBlock(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.randn(8, 8))

    def get_muon_param_roles(self) -> dict[nn.Parameter, str]:
        return {self.weight: "muon_matrix"}


class _RoleTowerConfig(XTunerBaseModelConfig):
    def build(self) -> "_RoleTower":
        return _RoleTower(self)


class _RoleTower(BaseModel):
    non_matrix_param_names = ("lookup.weight",)
    embed_tokens: nn.Embedding
    lm_head: nn.Linear
    norm: nn.LayerNorm
    lookup: nn.Linear
    ac_block: nn.Module

    def __init__(self, config: XTunerBaseModelConfig) -> None:
        super().__init__(config)
        self.embed_tokens = nn.Embedding(16, 8)
        self.lm_head = nn.Linear(8, 16, bias=False)
        self.norm = nn.LayerNorm(8)
        self.lookup = nn.Linear(8, 8, bias=False)
        self.ac_block = apply_activation_checkpointing(_MatrixBlock())


def _build_compose() -> BaseComposeModel:
    return BaseComposeModel(
        BaseComposeConfig(
            vision_config=_RoleTowerConfig(compile_cfg=False),
            projector_config=_RoleTowerConfig(compile_cfg=False),
            text_config=_RoleTowerConfig(compile_cfg=False),
            compile_cfg=False,
        )
    )


def _real_param_groups(model: Any, cfg: MuonConfig) -> list[dict[str, Any]]:
    # 单卡 CPU 真实 Gloo 进程组供 MuonConfig.build 内部 dist.get_rank() 与 Muon 构造使用，不 mock 任何项目内模块。
    cfg_cpu = cfg.model_copy(update={"use_triton": False})
    if dist.is_initialized():
        return cfg_cpu.build(model).param_groups
    with tempfile.TemporaryDirectory() as tmp:
        dist.init_process_group("gloo", init_method=f"file://{Path(tmp) / 'pg_init'}", rank=0, world_size=1)
        try:
            return cfg_cpu.build(model).param_groups
        finally:
            dist.destroy_process_group()


def _group_of(groups: list[dict[str, Any]], param: torch.Tensor) -> dict[str, Any]:
    matched = [g for g in groups if any(p is param for p in g["params"])]
    assert len(matched) == 1, f"expected exactly 1 group for param, got {len(matched)}"
    return matched[0]


class TestMuonRoleGroupingF5:
    """F5 多塔角色分组与 tied 参数去重真实 Muon 参数组行为。"""

    def test_compose_3lr_roles_with_ac_wrapped_towers(self) -> None:
        # 多塔 + AC 包装层下，四类角色分别进入对应参数组（muon 组 algorithm='muon'，adamw 各组各自 LR）且 FQN 清洗正确
        compose = _build_compose()
        roles = compose.collect_optim_param_roles()
        assert all("_checkpoint_wrapped_module" not in k for k in roles)

        cfg = MuonConfig(
            lr=0.02,
            embed_lr=0.001,
            embed_weight_decay=0.0,
            lm_head_lr=0.003,
            lm_head_weight_decay=0.01,
            adamw_params_lr=0.005,
            adamw_params_weight_decay=0.02,
        )
        groups = _real_param_groups(compose, cfg)

        for tower_name in ("language_model", "vision_tower", "multi_modal_projector"):
            tower = getattr(compose, tower_name)
            assert isinstance(tower, _RoleTower)
            prefix = f"{tower_name}."
            assert roles[f"{prefix}embed_tokens.weight"] == "embedding"
            assert roles[f"{prefix}lm_head.weight"] == "lm_head"
            assert roles[f"{prefix}lookup.weight"] == "adamw"
            assert roles[f"{prefix}ac_block.weight"] == "muon_matrix"

            embed_group = _group_of(groups, tower.embed_tokens.weight)
            assert embed_group["algorithm"] == "adamw"
            assert embed_group["lr"] == 0.001 and embed_group["weight_decay"] == 0.0

            head_group = _group_of(groups, tower.lm_head.weight)
            assert head_group["algorithm"] == "adamw"
            assert head_group["lr"] == 0.003 and head_group["weight_decay"] == 0.01

            adamw_group = _group_of(groups, tower.lookup.weight)
            assert adamw_group["algorithm"] == "adamw"
            assert adamw_group["lr"] == 0.005 and adamw_group["weight_decay"] == 0.02
            assert _group_of(groups, tower.norm.weight) is adamw_group

            matrix_param = cast(torch.Tensor, unwrap_checkpoint(tower.ac_block).weight)
            muon_group = _group_of(groups, matrix_param)
            assert muon_group["algorithm"] == "muon" and muon_group["lr"] == cfg.lr

        muon_param_ids = {id(p) for g in groups if g.get("algorithm") == "muon" for p in g["params"]}
        adamw_param_ids = {id(p) for g in groups if g.get("algorithm") == "adamw" for p in g["params"]}
        all_param_ids = {id(p) for p in compose.parameters()}
        assert muon_param_ids and muon_param_ids.isdisjoint(adamw_param_ids)
        assert muon_param_ids | adamw_param_ids == all_param_ids

    def test_tied_weights_never_duplicated_across_groups(self) -> None:
        # embed_tokens 与 lm_head 跨槽位、跨塔共享同一 Parameter 时只进入一个组，真实 Muon 构建不抛重复参数错误
        compose = _build_compose()
        lang = cast(_RoleTower, compose.language_model)
        vis = cast(_RoleTower, compose.vision_tower)
        tied = lang.embed_tokens.weight
        lang.lm_head.weight = tied
        vis.lm_head.weight = tied

        cfg = MuonConfig(lr=0.02, embed_lr=0.001, lm_head_lr=0.003, adamw_params_lr=0.005)
        groups = _real_param_groups(compose, cfg)
        param_ids = [id(p) for g in groups for p in g["params"]]
        assert len(param_ids) == len(set(param_ids))
        assert param_ids.count(id(tied)) == 1

        # 单模型内 tied 权重同样满足唯一分组约束且按 embed_lr 优先
        single = _RoleTower(_RoleTowerConfig(compile_cfg=False))
        single.lm_head.weight = single.embed_tokens.weight
        single_groups = _real_param_groups(single, MuonConfig(embed_lr=0.001, lm_head_lr=0.003))
        single_ids = [id(p) for g in single_groups for p in g["params"]]
        assert len(single_ids) == len(set(single_ids))
        assert _group_of(single_groups, single.embed_tokens.weight)["lr"] == 0.001

    def test_tied_embedding_priority_independent_of_order(self) -> None:
        # lm_head 先于 embed_tokens 注册或跨塔顺序互换时，tied 权重仍优先走 embed_lr
        class _HeadFirstModel(BaseModel):
            def __init__(self, embed_first: bool) -> None:
                super().__init__(XTunerBaseModelConfig(compile_cfg=False))
                if embed_first:
                    self.embed_tokens = nn.Embedding(16, 8)
                    self.lm_head = nn.Linear(8, 16, bias=False)
                else:
                    self.lm_head = nn.Linear(8, 16, bias=False)
                    self.embed_tokens = nn.Embedding(16, 8)
                self.lm_head.weight = self.embed_tokens.weight

        cfg = MuonConfig(lr=0.02, embed_lr=0.001, lm_head_lr=0.003)
        for embed_first in (False, True):
            model = _HeadFirstModel(embed_first=embed_first)
            assert list(dict(model.named_parameters()).keys())[0] == (
                "embed_tokens.weight" if embed_first else "lm_head.weight"
            )
            groups = _real_param_groups(model, cfg)
            g = _group_of(groups, model.lm_head.weight)
            assert g["lr"] == 0.001 and g["algorithm"] == "adamw"

        compose = _build_compose()
        lang = cast(_RoleTower, compose.language_model)
        vis = cast(_RoleTower, compose.vision_tower)
        vis.lm_head.weight = lang.embed_tokens.weight
        first_name = next(n for n, p in compose.named_parameters() if p is lang.embed_tokens.weight)
        assert first_name == "vision_tower.lm_head.weight"
        groups = _real_param_groups(compose, cfg)
        assert _group_of(groups, lang.embed_tokens.weight)["lr"] == 0.001

    def test_tied_dedup_when_named_parameters_yields_dups(self) -> None:
        # 模型 named_parameters 显式重复产出别名且不接受 remove_duplicate 关键字时，仍去重并走 embed_lr
        class _DupAliasModel(BaseModel):
            def __init__(self) -> None:
                super().__init__(XTunerBaseModelConfig(compile_cfg=False))
                self.lm_head = nn.Linear(8, 16, bias=False)
                self.embed_tokens = nn.Embedding(16, 8)
                self.lm_head.weight = self.embed_tokens.weight

            def named_parameters(self, prefix: str = "", recurse: bool = True):  # type: ignore[override]
                for name, p in super().named_parameters(prefix=prefix, recurse=recurse, remove_duplicate=False):
                    yield name, p
                    yield f"extra_alias.{name}", p

        model = _DupAliasModel()
        tied = model.embed_tokens.weight
        groups = _real_param_groups(model, MuonConfig(lr=0.02, embed_lr=0.001, lm_head_lr=0.003))
        all_ids = [id(p) for g in groups for p in g["params"]]
        assert len(all_ids) == len(set(all_ids)) == len({id(p) for p in model.parameters()})
        assert all_ids.count(id(tied)) == 1
        assert _group_of(groups, tied)["lr"] == 0.001

    def test_orig_mod_segment_stripped_in_role_lookup(self) -> None:
        # 参数 FQN 含 _orig_mod. 段时仍能匹配 collect_optim_param_roles 清洗后的 adamw / muon_matrix 角色
        class _InnerOrigMod(nn.Module):
            def __init__(self, shape: tuple[int, int]) -> None:
                super().__init__()
                self.weight = nn.Parameter(torch.ones(*shape))

        class _CompiledAdamw(nn.Module):
            non_matrix_param_names = ("_orig_mod.weight",)

            def __init__(self) -> None:
                super().__init__()
                self.add_module("_orig_mod", _InnerOrigMod((8, 8)))

        class _CompiledRowMatrix(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.add_module("_orig_mod", _InnerOrigMod((1, 8)))

            def get_muon_param_roles(self) -> dict[nn.Parameter, str]:
                return {next(self.parameters()): "muon_matrix"}

        class _OrigModModel(BaseModel):
            def __init__(self) -> None:
                super().__init__(XTunerBaseModelConfig(compile_cfg=False))
                self.compiled_adamw = _CompiledAdamw()
                self.compiled_muon = _CompiledRowMatrix()

        model = _OrigModModel()
        assert "compiled_adamw._orig_mod.weight" in dict(model.named_parameters())
        assert model.collect_optim_param_roles()["compiled_adamw.weight"] == "adamw"

        groups = _real_param_groups(model, MuonConfig(adamw_params_lr=0.005))
        adamw_param = dict(model.named_parameters())["compiled_adamw._orig_mod.weight"]
        muon_param = dict(model.named_parameters())["compiled_muon._orig_mod.weight"]
        adamw_group = _group_of(groups, adamw_param)
        assert adamw_group["algorithm"] == "adamw" and adamw_group["lr"] == 0.005
        assert _group_of(groups, muon_param)["algorithm"] == "muon"
