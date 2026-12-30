"""F5 ``MuonConfig.build`` 消费 ``collect_optim_param_roles`` 的 CPU 行为测试。

TestMuonRoleGroupingF5
    test_compose_3lr_roles_with_ac_wrapped_towers      多塔 AC 包装下 embedding/lm_head/adamw/muon_matrix 进入各自 3-LR 参数组
    test_tied_weights_never_duplicated_across_groups   跨槽位与跨塔 tied 权重去重且真实优化器不报重复参数
    test_tied_embedding_priority_independent_of_order  tied embed/lm_head 无论注册先后与塔顺序均优先走 embed_lr
    test_tied_dedup_when_named_parameters_yields_dups  named_parameters 显式产出重复别名或无 remove_duplicate 参数时仍去重
    test_orig_mod_segment_stripped_in_role_lookup      含 _orig_mod. 段参数名匹配清洗后的 adamw 与 muon_matrix 角色
TestDeepseekV41DSparkParamRoles
    test_markov_and_confidence_heads_route_to_lm_head_and_adamw  DSpark 词表头与标量置信投影路由到 lm_head_lr/adamw_params_lr 而非 Muon
"""

from typing import Any, cast
from unittest.mock import patch

import torch
import torch.nn as nn

from xtuner.v1.config.optim import MuonConfig
from xtuner.v1.model.core import BaseComposeConfig, BaseComposeModel, BaseModel, XTunerBaseModelConfig
from xtuner.v1.model.core.runtime_compile import apply_activation_checkpointing, unwrap_checkpoint
from xtuner.v1.model.deepseek_v41 import DeepseekV41Config, DeepseekV41MTPConfig
from xtuner.v1.model.deepseek_v41.csa2.config import CSA2Config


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


def _captured_param_groups(model: Any, cfg: MuonConfig) -> list[dict[str, Any]]:
    with (
        patch("xtuner.v1.config.optim.Muon") as muon_cls,
        patch("xtuner.v1.config.optim.dist.get_rank", return_value=0),
    ):
        cfg.build(model)
    assert muon_cls.call_args is not None
    return muon_cls.call_args.args[0]


def _group_of(groups: list[dict[str, Any]], param: torch.Tensor) -> dict[str, Any]:
    matched = [g for g in groups if any(p is param for p in g["params"])]
    assert len(matched) == 1, f"expected exactly 1 group for param, got {len(matched)}"
    return matched[0]


class TestMuonRoleGroupingF5:
    """F5 多塔角色分组与 tied 参数去重行为。"""

    def test_compose_3lr_roles_with_ac_wrapped_towers(self) -> None:
        # 多塔 + AC 包装层下，四类角色分别进入 3-LR 对应组且清洗后的 FQN 能匹配回带 AC 段的参数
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
        groups = _captured_param_groups(compose, cfg)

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
            assert "algorithm" not in muon_group and "lr" not in muon_group

        muon_param_ids = {id(p) for g in groups if "algorithm" not in g for p in g["params"]}
        adamw_param_ids = {id(p) for g in groups if g.get("algorithm") == "adamw" for p in g["params"]}
        assert muon_param_ids and muon_param_ids.isdisjoint(adamw_param_ids)

    def test_tied_weights_never_duplicated_across_groups(self) -> None:
        # embed_tokens 与 lm_head 跨槽位、跨塔共享同一 Parameter 时只进入一个组，真实 AdamW 不抛重复参数 ValueError
        compose = _build_compose()
        lang = cast(_RoleTower, compose.language_model)
        vis = cast(_RoleTower, compose.vision_tower)
        tied = lang.embed_tokens.weight
        lang.lm_head.weight = tied
        vis.lm_head.weight = tied

        cfg = MuonConfig(lr=0.02, embed_lr=0.001, lm_head_lr=0.003, adamw_params_lr=0.005)
        groups = _captured_param_groups(compose, cfg)
        param_ids = [id(p) for g in groups for p in g["params"]]
        assert len(param_ids) == len(set(param_ids))
        assert param_ids.count(id(tied)) == 1

        adamw_groups = [{"params": list(g["params"]), "lr": g.get("lr", cfg.lr)} for g in groups]
        optimizer = torch.optim.AdamW(adamw_groups)
        assert sum(len(g["params"]) for g in optimizer.param_groups) == len(param_ids)

        # 单模型内 tied 权重同样满足内部 total_assigned 校验与唯一分组约束
        single = _RoleTower(_RoleTowerConfig(compile_cfg=False))
        single.lm_head.weight = single.embed_tokens.weight
        single_groups = _captured_param_groups(single, MuonConfig(embed_lr=0.001, lm_head_lr=0.003))
        single_ids = [id(p) for g in single_groups for p in g["params"]]
        assert len(single_ids) == len(set(single_ids))
        assert _group_of(single_groups, single.embed_tokens.weight)["lr"] == 0.001

    def test_tied_embedding_priority_independent_of_order(self) -> None:
        # (a) lm_head 先于 embed_tokens 注册（TransformerBackbone 真实顺序）时 tied 权重仍走 embed_lr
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
            groups = _captured_param_groups(model, cfg)
            g = _group_of(groups, model.lm_head.weight)
            assert g["lr"] == 0.001 and g.get("algorithm") == "adamw"

        # (c) 跨塔 tied：vision_tower 注册先于 language_model，首个别名为 lm_head 也仍按优先级走 embed_lr
        compose = _build_compose()
        lang = cast(_RoleTower, compose.language_model)
        vis = cast(_RoleTower, compose.vision_tower)
        vis.lm_head.weight = lang.embed_tokens.weight
        first_name = next(n for n, p in compose.named_parameters() if p is lang.embed_tokens.weight)
        assert first_name == "vision_tower.lm_head.weight"
        groups = _captured_param_groups(compose, cfg)
        assert _group_of(groups, lang.embed_tokens.weight)["lr"] == 0.001

    def test_tied_dedup_when_named_parameters_yields_dups(self) -> None:
        # (d) 模型 named_parameters 显式重复产出别名且不接受 remove_duplicate 关键字时，仍去重并走 embed_lr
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
        groups = _captured_param_groups(model, MuonConfig(lr=0.02, embed_lr=0.001, lm_head_lr=0.003))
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

        groups = _captured_param_groups(model, MuonConfig(adamw_params_lr=0.005))
        adamw_param = dict(model.named_parameters())["compiled_adamw._orig_mod.weight"]
        muon_param = dict(model.named_parameters())["compiled_muon._orig_mod.weight"]
        adamw_group = _group_of(groups, adamw_param)
        assert adamw_group.get("algorithm") == "adamw" and adamw_group["lr"] == 0.005
        assert "algorithm" not in _group_of(groups, muon_param)


class TestDeepseekV41DSparkParamRoles:
    """DeepSeek-V4.1 DSpark 词表头与置信度投影的 Muon 角色分组行为。"""

    def test_markov_and_confidence_heads_route_to_lm_head_and_adamw(self) -> None:
        # markov embed/head 与 confidence proj 分别归入 embedding/lm_head/adamw，且优化器分组落到对应 LR 而非 muon_matrix
        attention = CSA2Config(
            num_attention_heads=2,
            head_dim=8,
            qk_rope_head_dim=4,
            q_lora_rank=8,
            o_lora_rank=8,
            o_groups=1,
            sliding_window=4,
            rms_norm_eps=1e-20,
            rope_theta=10000.0,
            rope_scaling=None,
            compress_ratios=[0, 0, 0],
            compress_rope_theta=160000.0,
            kv_source_layer_ids=[],
            index_source_layer_ids=[],
            index_n_heads=2,
            index_head_dim=8,
            index_topk=2,
            candidate_source_layer_id=-1,
            candidate_topk_blocks=1,
            candidate_block_size=2,
        )
        model = DeepseekV41Config(
            vocab_size=32,
            max_position_embeddings=64,
            num_hidden_layers=2,
            hidden_size=16,
            intermediate_size=16,
            moe_intermediate_size=16,
            rms_norm_eps=1e-20,
            attention=attention,
            n_routed_experts=2,
            n_shared_experts=0,
            num_experts_per_tok=1,
            engram=None,
            dspark=DeepseekV41MTPConfig(
                num_layers=1,
                block_size=5,
                noise_token_id=31,
                target_layer_ids=[0, 1],
                markov_rank=4,
                n_routed_experts=2,
                num_experts_per_tok=2,
                num_anchors=2,
                attn_backend="eager",
                anchor_seed=7,
            ),
            compile_cfg=False,
        ).build()
        assert model.mtp is not None
        stage = cast(Any, model.mtp[-1])
        assert stage.markov_head is not None and stage.confidence_head is not None

        roles = model.collect_optim_param_roles()
        assert roles["mtp.0.markov_head.embed.weight"] == "embedding"
        assert roles["mtp.0.markov_head.head.weight"] == "lm_head"
        assert roles["mtp.0.confidence_head.proj.weight"] == "adamw"

        cfg = MuonConfig(lr=0.02, embed_lr=0.001, lm_head_lr=0.003, adamw_params_lr=0.005)
        groups = _captured_param_groups(model, cfg)
        markov_embed = stage.markov_head.embed.weight
        markov_head = cast(torch.Tensor, stage.markov_head.head.weight)
        confidence_proj = stage.confidence_head.proj.weight
        embed_group = _group_of(groups, markov_embed)
        head_group = _group_of(groups, markov_head)
        confidence_group = _group_of(groups, confidence_proj)
        assert embed_group.get("algorithm") == "adamw" and embed_group["lr"] == 0.001
        assert head_group.get("algorithm") == "adamw" and head_group["lr"] == 0.003
        assert confidence_group.get("algorithm") == "adamw" and confidence_group["lr"] == 0.005
