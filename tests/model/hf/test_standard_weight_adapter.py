"""``StandardHFWeightAdapter`` 专家布局、MTP 键规则与 F6 model_hf 契约修复测试。

- TestStandardHFWeightAdapter
  - test_per_expert_split_roundtrip per_expert_split 真实 MoEFFN(moe_bias=True) 键展开、专家槽位顺序与往返
  - test_stacked_3d_layouts_roundtrip stacked_3d_gate_up_down / stacked_3d_in_out 真实往返
  - test_custom_proj_names_and_non_gated w1/w3/w2 自定义投影名及 is_gated=False 单投影 fused_w1 键映射与往返
  - test_heterogeneous_n_routed_experts n_routed_experts 元组与 Callable 按层返回不同专家数并往返一致
  - test_stacked_bias_on_split_weights per_expert_split 权重 + stacked_gate_up_down 偏置在真实 2D fused_w2.bias 下往返
  - test_all_bias_layouts_real_moe_ffn_roundtrip 穷举门控/非门控 MoEFFN 在 3 种布局与 2 种 bias_layout 下真实往返
  - test_rewrites_and_tie_word_embeddings literal/regex/per_layer 重写与 tie_word_embeddings、共享专家命名转换互不影响
  - test_per_layer_rewrites_mtp_guard_and_append_callable_index per_layer_rewrites 不作用于 MTP 键，专家数索引用相对层号
  - test_mtp_append_after_backbone append_after_backbone 键映射与真实 MoEFFN 专家参数在 LoadSpec/CheckpointIO 下往返
  - test_mtp_prefix_shared_keys mtp_prefix 顶层共享 fc/norm 映射、unprefixed_roots 免前缀及 mtp_expert_layout 覆盖往返
  - test_mtp_direct_mtp_stages direct_mtp_stages 的 mtp.{k}.* 直传与 mtp_n_routed_experts=128 在真实参数上往返
  - test_compose_strict_load_exempts_unbuilt_mtp_keys Compose 严格加载豁免未构建 MTP 的合法 MTP 键，无关键仍报错
- TestF6ModelHFContractFixes
  - test_compose_cross_tower_hf_key_collision_raises Compose 在 load-spec init/load/save 检测跨塔 HF 键碰撞并报告双塔名与冲突键
  - test_export_hf_config_dict_lazy_init_and_hf_config_fallback 首次 init_load_spec 前导出 config 触发懒初始化并回退 model.config.hf_config
  - test_stacked_3d_in_out_uses_custom_down_proj_name 3D 专家映射读取 expert_proj_names 的 down 名并完成真实往返
  - test_checkpoint_service_and_adapter_abc_contracts CheckpointService/ComposeCheckpointService/HFWeightAdapter/CheckpointExtension ABC 契约
- TestAdditiveCheckpointExtensionE2E
  - test_four_additive_hooks_roundtrip_save_and_strict_load 4 个增量钩子端到端流式保存、伴生键豁免、自定义加载与反量化解码，及 engram_io 零私有回调
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest
import torch
import torch.nn as nn
from pydantic import ConfigDict
from test_hf_bindings_and_bijection import (
    _build_compose,
    _ScopedComposeModel,
    _TinyBackbone,
    _TinyComposeConfig,
    _TinyTowerConfig,
    _write_hf_ckpt,
)
from test_hf_export_reports import _ConfigHookCompose
from test_hf_raw_config_and_dcp import _make_moe_ffn

from xtuner.v1.model.core.base import BaseModel as CoreBaseModel
from xtuner.v1.model.core.types import HeadConfig, XTunerBaseModelConfig
from xtuner.v1.model.hf import (
    CheckpointExtension,
    CheckpointIO,
    CheckpointService,
    ComposeCheckpointIO,
    ComposeCheckpointService,
    HFWeightAdapter,
    HFWeightStreamService,
    StandardHFWeightAdapter,
    bind_compose_checkpoint_io,
    bind_hf_checkpoint_io,
)
from xtuner.v1.model.hf.adapter import MTPKeyRule
from xtuner.v1.module.decoder_layer import (
    MoEBlock,
    MoEFFN,
)
from xtuner.v1.utils.load_spec import LoadSpec


ROOT = Path(__file__).resolve().parents[3]


def _make_bias_mlp(*, is_gated: bool = True, n_experts: int = 4, hidden_size: int = 16, moe_inter: int = 8) -> MoEFFN:
    torch.manual_seed(7)
    mlp = _make_moe_ffn(
        hidden_size=hidden_size,
        n_experts=n_experts,
        moe_bias=True,
        is_gated=is_gated,
        moe_intermediate_size=moe_inter,
        n_shared_experts=0,
    )
    return mlp


def _real_param_roundtrip(
    adapter: StandardHFWeightAdapter,
    mlp: MoEFFN,
    local_name: str,
    *,
    runtime_prefix: str = "layers.0.mlp.experts",
) -> dict[str, torch.Tensor]:
    """用真实 MoEFFN(moe_bias=True) 参数 + LoadSpec +
    CheckpointIO._split_hf_tensors_for_save 做双向无损往返。"""
    param = dict(mlp.experts.named_parameters())[local_name]
    canon_name = f"{runtime_prefix}.{local_name}"
    hf_keys = adapter.to_hf_key_list(canon_name)
    assert hf_keys, f"Empty hf_keys for {canon_name}"
    spec = LoadSpec.from_tensor(name=canon_name, hf_keys=hf_keys, tensor=param)
    load_plan = spec.plan_hf_load()
    save_plan = spec.plan_hf_save()

    ckpt_io = CheckpointIO(model=cast(CoreBaseModel, SimpleNamespace()), hf_weight_adapter=adapter)
    hf_names, hf_tensors = ckpt_io._split_hf_tensors_for_save(param.detach(), save_plan)
    assert len(hf_names) == len(hf_keys) and set(hf_names) == set(hf_keys)
    by_key = dict(zip(hf_names, hf_tensors, strict=True))

    # LoadSpec.load_into 内部执行 torch.cat(fused_dim) + hf_tensor_to_canonical + canonical_source_shape 断言 + copy_into
    dst = torch.full_like(param.detach(), -999.0)
    load_plan.load_into([by_key[k] for k in load_plan.hf_keys], dst, adapter.hf_tensor_to_canonical)
    assert torch.equal(dst, param.detach()), f"roundtrip mismatch for {canon_name}"
    return by_key


@pytest.fixture
def cpu_moe_kernels(monkeypatch: pytest.MonkeyPatch) -> None:
    """仅在系统内核边界替换 CPU 未实现的
    permute/unpermute/group_gemm/histc，MoEFFN/NaiveDispatcher/MoEBlock
    全走真实路径。"""
    orig_histc = torch.histc

    def _histc_cpu(input: torch.Tensor, bins: int = 100, min: float = 0, max: float = 0) -> torch.Tensor:
        if input.device.type == "cpu" and not input.is_floating_point():
            return torch.bincount(input.reshape(-1).long(), minlength=bins).to(torch.float32)[:bins]
        return orig_histc(input, bins=bins, min=min, max=max)

    monkeypatch.setattr(torch, "histc", _histc_cpu)


class TestStandardHFWeightAdapter:
    """StandardHFWeightAdapter 三种专家布局、异构专家数与三类 MTP 键规则的真实 LoadSpec/CheckpointIO
    测试。"""

    def test_per_expert_split_roundtrip(self) -> None:
        # 验证 per_expert_split 在真实 MoEFFN(moe_bias=True) 参数上的键展开、专家槽位顺序与往返（含 2D fused_w2.bias）
        e_cnt, h_dim, i_dim = 4, 16, 8
        adapter = StandardHFWeightAdapter(n_routed_experts=e_cnt)
        mlp = _make_bias_mlp()
        by_key = _real_param_roundtrip(adapter, mlp, "fused_w1w3.weight")
        keys = list(by_key.keys())
        assert keys[:4] == [
            "model.layers.0.mlp.experts.0.gate_proj.weight",
            "model.layers.0.mlp.experts.0.up_proj.weight",
            "model.layers.0.mlp.experts.1.gate_proj.weight",
            "model.layers.0.mlp.experts.1.up_proj.weight",
        ]
        moe_block = mlp.experts
        assert isinstance(moe_block, MoEBlock) and moe_block.fused_w1w3 is not None
        w13 = moe_block.fused_w1w3.weight.detach()
        assert torch.equal(by_key[keys[0]], w13[0:i_dim])
        assert torch.equal(by_key[keys[1]], w13[i_dim : 2 * i_dim])
        assert torch.equal(by_key[keys[2]], w13[2 * i_dim : 3 * i_dim])

        _real_param_roundtrip(adapter, mlp, "fused_w2.weight")
        b13 = _real_param_roundtrip(adapter, mlp, "fused_w1w3.bias")
        b2 = _real_param_roundtrip(adapter, mlp, "fused_w2.bias")
        # fused_w2.bias 在磁盘上按 per-expert 落盘为 1D (H,)，往返后恢复运行时 2D (E, H)
        assert all(tuple(t.shape) == (h_dim,) for t in b2.values()), [tuple(t.shape) for t in b2.values()]
        assert all(tuple(t.shape) == (i_dim,) for t in b13.values())

        assert adapter.to_hf_key_list("lm_head.weight") == ["lm_head.weight"]
        assert adapter.to_hf_key_list("norm.weight") == ["model.norm.weight"]
        assert adapter.to_hf_key_list("embed_tokens.weight") == ["model.embed_tokens.weight"]
        assert adapter.to_hf_key_list("layers.0.mlp.gate.weight") == ["model.layers.0.mlp.gate.weight"]
        assert adapter.to_hf_key_list("layers.0.mlp.shared_experts.gate_proj.weight") == [
            "model.layers.0.mlp.shared_experts.gate_proj.weight"
        ]

    def test_stacked_3d_layouts_roundtrip(self) -> None:
        # 验证 stacked_3d_gate_up_down / stacked_3d_in_out 真实往返，已移除的 stacked_3d_separate 构造期立即抛 ValueError
        adapter = StandardHFWeightAdapter(expert_layout="stacked_3d_gate_up_down", n_routed_experts=4)
        mlp = _make_bias_mlp()
        assert adapter.to_hf_key_list("layers.0.mlp.experts.fused_w1w3.weight") == [
            "model.layers.0.mlp.experts.gate_up_proj"
        ]
        _real_param_roundtrip(adapter, mlp, "fused_w1w3.weight")
        _real_param_roundtrip(adapter, mlp, "fused_w2.weight")
        _real_param_roundtrip(adapter, mlp, "fused_w1w3.bias")
        _real_param_roundtrip(adapter, mlp, "fused_w2.bias")

        # stacked_3d_separate 已彻底移除，构造适配器立即报错而非静默 no-op
        with pytest.raises(ValueError, match="stacked_3d_separate"):
            StandardHFWeightAdapter(expert_layout="stacked_3d_separate", n_routed_experts=4)  # type: ignore[arg-type]

        # stacked_3d_in_out 门控与非门控真实往返
        in_out = StandardHFWeightAdapter(expert_layout="stacked_3d_in_out", n_routed_experts=4)
        assert in_out.to_hf_key_list("layers.0.mlp.experts.fused_w1w3.weight") == [
            "model.layers.0.mlp.experts.gate_up_proj"
        ]
        _real_param_roundtrip(in_out, mlp, "fused_w1w3.weight")
        _real_param_roundtrip(in_out, mlp, "fused_w2.weight")
        _real_param_roundtrip(in_out, mlp, "fused_w1w3.bias")
        _real_param_roundtrip(in_out, mlp, "fused_w2.bias")

        in_out_ng = StandardHFWeightAdapter(expert_layout="stacked_3d_in_out", is_gated=False, n_routed_experts=4)
        mlp_ng = _make_bias_mlp(is_gated=False)
        _real_param_roundtrip(in_out_ng, mlp_ng, "fused_w1.weight")
        _real_param_roundtrip(in_out_ng, mlp_ng, "fused_w1.bias")
        _real_param_roundtrip(in_out_ng, mlp_ng, "fused_w2.weight")
        _real_param_roundtrip(in_out_ng, mlp_ng, "fused_w2.bias")

    def test_custom_proj_names_and_non_gated(self) -> None:
        # 验证 w1/w3/w2 自定义投影名及 is_gated=False 单投影 fused_w1 键映射与真实往返
        adapter = StandardHFWeightAdapter(
            expert_proj_names=("w1", "w3", "w2"),
            is_gated=False,
            n_routed_experts=4,
        )
        mlp_ng = _make_bias_mlp(is_gated=False)
        keys = list(_real_param_roundtrip(adapter, mlp_ng, "fused_w1.weight").keys())
        assert keys[0] == "model.layers.0.mlp.experts.0.w3.weight" and len(keys) == 4
        k2 = list(_real_param_roundtrip(adapter, mlp_ng, "fused_w2.weight").keys())
        assert k2[0] == "model.layers.0.mlp.experts.0.w2.weight"
        _real_param_roundtrip(adapter, mlp_ng, "fused_w1.bias")
        _real_param_roundtrip(adapter, mlp_ng, "fused_w2.bias")

        gate_default = StandardHFWeightAdapter(expert_proj_names=("w1", "w3", "w2"), n_routed_experts=4)
        assert gate_default.to_hf_key_list("layers.0.mlp.experts.fused_w1w3.weight")[:2] == [
            "model.layers.0.mlp.experts.0.w1.weight",
            "model.layers.0.mlp.experts.0.w3.weight",
        ]

    def test_heterogeneous_n_routed_experts(self) -> None:
        # 验证 n_routed_experts 元组与 Callable 按层返回不同专家数并在真实 LoadSpec/CheckpointIO 往返中一致
        tup = StandardHFWeightAdapter(n_routed_experts=(2, 5))
        assert len(tup.to_hf_key_list("layers.0.mlp.experts.fused_w1w3.weight")) == 4
        assert len(tup.to_hf_key_list("layers.1.mlp.experts.fused_w1w3.weight")) == 10
        _real_param_roundtrip(
            tup, _make_bias_mlp(n_experts=2), "fused_w2.weight", runtime_prefix="layers.0.mlp.experts"
        )
        _real_param_roundtrip(
            tup, _make_bias_mlp(n_experts=5), "fused_w2.weight", runtime_prefix="layers.1.mlp.experts"
        )

        fn = StandardHFWeightAdapter(n_routed_experts=lambda layer_idx: 3 * (layer_idx + 1))
        _real_param_roundtrip(
            fn, _make_bias_mlp(n_experts=6), "fused_w2.weight", runtime_prefix="layers.1.mlp.experts"
        )
        keys = fn.to_hf_key_list("layers.1.mlp.experts.fused_w2.weight")
        assert len(keys) == 6 and keys[-1].endswith("5.down_proj.weight")

    def test_stacked_bias_on_split_weights(self) -> None:
        # 验证 D9：per_expert_split 权重 + stacked_gate_up_down 偏置在真实 2D fused_w2.bias 下键映射与往返
        adapter = StandardHFWeightAdapter(
            expert_layout="per_expert_split",
            expert_bias_layout="stacked_gate_up_down",
            n_routed_experts=4,
        )
        mlp = _make_bias_mlp()
        w_keys = adapter.to_hf_key_list("layers.0.mlp.experts.fused_w1w3.weight")
        assert len(w_keys) == 8 and w_keys[0].endswith("0.gate_proj.weight")
        assert adapter.to_hf_key_list("layers.0.mlp.experts.fused_w1w3.bias") == [
            "model.layers.0.mlp.experts.gate_up_proj_bias"
        ]
        assert adapter.to_hf_key_list("layers.0.mlp.experts.fused_w2.bias") == [
            "model.layers.0.mlp.experts.down_proj_bias"
        ]
        _real_param_roundtrip(adapter, mlp, "fused_w1w3.bias")
        _real_param_roundtrip(adapter, mlp, "fused_w2.bias")
        _real_param_roundtrip(adapter, mlp, "fused_w1w3.weight")

    def test_all_bias_layouts_real_moe_ffn_roundtrip(self) -> None:
        # 穷举门控/非门控 MoEFFN(moe_bias=True) 在 3 种布局与 2 种 bias_layout 下全部专家权重/bias 真实往返
        for is_gated in (True, False):
            mlp = _make_bias_mlp(is_gated=is_gated)
            local_names = (
                ["fused_w1w3.weight", "fused_w2.weight", "fused_w1w3.bias", "fused_w2.bias"]
                if is_gated
                else ["fused_w1.weight", "fused_w2.weight", "fused_w1.bias", "fused_w2.bias"]
            )
            for layout in ("per_expert_split", "stacked_3d_gate_up_down", "stacked_3d_in_out"):
                for bias_layout in ("match_weight", "stacked_gate_up_down"):
                    adapter = StandardHFWeightAdapter(
                        expert_layout=layout, expert_bias_layout=bias_layout, is_gated=is_gated, n_routed_experts=4
                    )
                    for ln in local_names:
                        _real_param_roundtrip(adapter, mlp, ln)

    def test_rewrites_and_tie_word_embeddings(self) -> None:
        # 验证 literal/regex/per_layer 重写与 tie_word_embeddings、共享专家命名转换互不影响
        def plr(layer_idx: int, key: str) -> str:
            if layer_idx % 2 == 0 and ".self_attn." in key:
                return key.replace(".self_attn.", ".linear_attn.")
            return key

        adapter = StandardHFWeightAdapter(
            tie_word_embeddings=True,
            literal_rewrites=((".mlp.shared_experts.", ".mlp.shared_expert."), (".attn_residual.", ".hc_attn_")),
            regex_rewrites=((r"attn_res\.(\d+)", r"attn_\1"),),
            per_layer_rewrites=plr,
        )
        assert adapter.to_hf_key_list("lm_head.weight") == ["model.embed_tokens.weight"]
        assert adapter.to_hf_key_list("layers.0.self_attn.q_proj.weight") == [
            "model.layers.0.linear_attn.q_proj.weight"
        ]
        assert adapter.to_hf_key_list("layers.1.self_attn.q_proj.weight") == ["model.layers.1.self_attn.q_proj.weight"]
        assert adapter.to_hf_key_list("layers.2.attn_residual.base") == ["model.layers.2.hc_attn_base"]
        assert adapter.to_hf_key_list("layers.0.mlp.shared_experts.down_proj.weight") == [
            "model.layers.0.mlp.shared_expert.down_proj.weight"
        ]
        assert adapter.to_hf_key_list("attn_res.3.weight") == ["model.attn_3.weight"]

    def test_per_layer_rewrites_mtp_guard_and_append_callable_index(self) -> None:
        # 验证 per_layer_rewrites 不作用于 MTP 键，且 append_after_backbone 的 callable/tuple 专家数索引统一按相对层号
        calls: list[tuple[int, str]] = []

        def plr(li: int, key: str) -> str:
            calls.append((li, key))
            return key.replace(".self_attn.", ".linear_attn.")

        qwen_adapter = StandardHFWeightAdapter(
            n_routed_experts=4, per_layer_rewrites=plr, mtp_rule=MTPKeyRule("mtp_prefix")
        )
        assert qwen_adapter.to_hf_key_list("mtp_block.layers.0.decoder_layer.self_attn.q_proj.weight") == [
            "mtp.layers.0.self_attn.q_proj.weight"
        ]
        assert qwen_adapter.to_hf_key_list("mtp_block.layers.0.enorm.weight") == ["mtp.pre_fc_norm_embedding.weight"]
        assert calls == []
        assert qwen_adapter.to_hf_key_list("layers.0.self_attn.q_proj.weight") == [
            "model.layers.0.linear_attn.q_proj.weight"
        ]
        assert len(calls) == 1

        app_adapter = StandardHFWeightAdapter(
            n_routed_experts=4,
            per_layer_rewrites=plr,
            mtp_rule=MTPKeyRule("append_after_backbone", num_backbone_layers=4),
        )
        calls.clear()
        assert app_adapter.to_hf_key_list("mtp_block.layers.0.decoder_layer.self_attn.q_proj.weight") == [
            "model.layers.4.self_attn.q_proj.weight"
        ]
        assert calls == []  # model.layers.4.* 不会以 backbone idx=0 调 per_layer_rewrites

        cb_rule = MTPKeyRule(
            "append_after_backbone",
            num_backbone_layers=4,
            mtp_n_routed_experts=lambda idx: 8 if idx == 0 else 16,
            mtp_expert_layout="stacked_3d_gate_up_down",
        )
        cb_adapter = StandardHFWeightAdapter(expert_layout="per_expert_split", n_routed_experts=4, mtp_rule=cb_rule)
        _real_param_roundtrip(
            cb_adapter,
            _make_bias_mlp(n_experts=8),
            "fused_w1w3.weight",
            runtime_prefix="mtp_block.layers.0.decoder_layer.mlp.experts",
        )
        _real_param_roundtrip(
            cb_adapter,
            _make_bias_mlp(n_experts=8),
            "fused_w1w3.bias",
            runtime_prefix="mtp_block.layers.0.decoder_layer.mlp.experts",
        )
        tpl_rule = MTPKeyRule(
            "append_after_backbone",
            num_backbone_layers=4,
            mtp_n_routed_experts=(8, 16),
            mtp_expert_layout="stacked_3d_gate_up_down",
        )
        tpl_adapter = StandardHFWeightAdapter(expert_layout="per_expert_split", n_routed_experts=4, mtp_rule=tpl_rule)
        _real_param_roundtrip(
            tpl_adapter,
            _make_bias_mlp(n_experts=16),
            "fused_w1w3.weight",
            runtime_prefix="mtp_block.layers.1.decoder_layer.mlp.experts",
        )

    def test_mtp_append_after_backbone(self) -> None:
        # 验证 append_after_backbone 键映射与真实 MoEFFN 专家参数在 LoadSpec/CheckpointIO 下往返
        rule = MTPKeyRule("append_after_backbone", num_backbone_layers=4)
        adapter = StandardHFWeightAdapter(n_routed_experts=4, mtp_rule=rule)
        assert adapter.to_hf_key_list("mtp_block.layers.0.decoder_layer.self_attn.q_proj.weight") == [
            "model.layers.4.self_attn.q_proj.weight"
        ]
        assert adapter.to_hf_key_list("mtp_block.layers.1.decoder_layer.mlp.gate.weight") == [
            "model.layers.5.mlp.gate.weight"
        ]
        assert adapter.to_hf_key_list("mtp_block.layers.0.enorm.weight") == ["model.layers.4.enorm.weight"]
        assert adapter.to_hf_key_list("mtp_block.layers.0.final_layernorm.weight") == [
            "model.layers.4.shared_head.norm.weight"
        ]
        keep_wrap = StandardHFWeightAdapter(
            mtp_rule=MTPKeyRule("append_after_backbone", num_backbone_layers=4, unwrap_decoder_layer=False)
        )
        assert keep_wrap.to_hf_key_list("mtp_block.layers.0.decoder_layer.self_attn.q_proj.weight") == [
            "model.layers.4.decoder_layer.self_attn.q_proj.weight"
        ]
        _real_param_roundtrip(
            adapter,
            _make_bias_mlp(n_experts=4),
            "fused_w1w3.weight",
            runtime_prefix="mtp_block.layers.0.decoder_layer.mlp.experts",
        )

    def test_mtp_prefix_shared_keys(self) -> None:
        # 验证 mtp_prefix 顶层共享 fc/norm 映射、unprefixed_roots 免前缀及 mtp_expert_layout 覆盖真实往返
        adapter = StandardHFWeightAdapter(
            prefix="model.language_model.",
            expert_layout="stacked_3d_gate_up_down",
            n_routed_experts=4,
            literal_rewrites=((".mlp.shared_experts.", ".mlp.shared_expert."),),
            mtp_rule=MTPKeyRule("mtp_prefix", mtp_expert_layout="per_expert_split"),
        )
        assert adapter.to_hf_key_list("mtp_block.layers.0.enorm.weight") == ["mtp.pre_fc_norm_embedding.weight"]
        assert adapter.to_hf_key_list("mtp_block.layers.0.hnorm.weight") == ["mtp.pre_fc_norm_hidden.weight"]
        assert adapter.to_hf_key_list("mtp_block.layers.0.final_layernorm.weight") == ["mtp.norm.weight"]
        assert adapter.to_hf_key_list("mtp_block.layers.0.eh_proj.weight") == ["mtp.fc.weight"]
        assert adapter.to_hf_key_list("mtp_block.layers.0.decoder_layer.self_attn.q_proj.weight") == [
            "mtp.layers.0.self_attn.q_proj.weight"
        ]
        mtp_w = _real_param_roundtrip(
            adapter,
            _make_bias_mlp(n_experts=4),
            "fused_w1w3.weight",
            runtime_prefix="mtp_block.layers.0.decoder_layer.mlp.experts",
        )
        assert len(mtp_w) == 8 and next(iter(mtp_w)) == "mtp.layers.0.mlp.experts.0.gate_proj.weight"
        assert adapter.to_hf_key_list("layers.0.mlp.experts.fused_w1w3.weight") == [
            "model.language_model.layers.0.mlp.experts.gate_up_proj"
        ]

    def test_mtp_direct_mtp_stages(self) -> None:
        # 验证 direct_mtp_stages 的 mtp.{k}.* 直传与 mtp_n_routed_experts=128 在真实 128 专家 MoEFFN 参数上往返
        adapter = StandardHFWeightAdapter(
            n_routed_experts=384,
            mtp_rule=MTPKeyRule("direct_mtp_stages", mtp_n_routed_experts=128),
            literal_rewrites=(("router.e_score_correction_bias", "ffn.gate.bias"),),
        )
        w_keys = adapter.to_hf_key_list("mtp.2.mlp.experts.fused_w1w3.weight")
        assert len(w_keys) == 256
        assert (
            w_keys[0] == "mtp.2.mlp.experts.0.gate_proj.weight"
            and w_keys[-1] == "mtp.2.mlp.experts.127.up_proj.weight"
        )
        mlp128 = _make_bias_mlp(n_experts=128, hidden_size=16, moe_inter=4)
        _real_param_roundtrip(adapter, mlp128, "fused_w1w3.weight", runtime_prefix="mtp.0.mlp.experts")
        _real_param_roundtrip(adapter, mlp128, "fused_w1w3.bias", runtime_prefix="mtp.0.mlp.experts")
        assert adapter.to_hf_key_list("mtp.1.mlp.gate.weight") == ["mtp.1.mlp.gate.weight"]

        stage_tuple = StandardHFWeightAdapter(
            n_routed_experts=4,
            mtp_rule=MTPKeyRule(
                "direct_mtp_stages", mtp_n_routed_experts=(8, 16), mtp_expert_layout="stacked_3d_gate_up_down"
            ),
        )
        _real_param_roundtrip(
            stage_tuple, _make_bias_mlp(n_experts=8), "fused_w1w3.weight", runtime_prefix="mtp.0.mlp.experts"
        )
        _real_param_roundtrip(
            stage_tuple, _make_bias_mlp(n_experts=16), "fused_w1w3.weight", runtime_prefix="mtp.1.mlp.experts"
        )

    def test_compose_strict_load_exempts_unbuilt_mtp_keys(self, tmp_path: Path) -> None:
        # 验证 Compose 严格加载豁免未构建 MTP 的合法 MTP 键（mtp.* 与主干后追加层），Critic/无关键/已构建 MTP/越界层仍正确校验
        tower_weights = {
            "model.language_model.proj.weight": torch.randn(8, 8),
            "model.language_model.embed_tokens.weight": torch.randn(16, 8),
            "model.language_model.lm_head.weight": torch.randn(16, 8),
        }
        append_rule = MTPKeyRule("append_after_backbone", num_backbone_layers=2)
        assert append_rule.is_mtp_hf_key(
            "model.language_model.layers.2.self_attn.q_proj.weight", prefix="model.language_model."
        )
        assert not append_rule.is_mtp_hf_key("rogue.layers.99.weight", prefix="model.language_model.")
        assert not append_rule.is_mtp_hf_key("model.visual.layers.40.weight", prefix="model.language_model.")
        mtp_prefix_rule = MTPKeyRule("mtp_prefix")
        assert mtp_prefix_rule.is_mtp_hf_key("mtp.layers.0.self_attn.q_proj.weight", prefix="model.language_model.")
        assert mtp_prefix_rule.is_mtp_hf_key(
            "model.language_model.mtp.layers.0.self_attn.q_proj.weight", prefix="model.language_model."
        )

        def _make_compose(
            rule: MTPKeyRule,
            *,
            head_config: HeadConfig | None = None,
            built_mtp: bool = False,
        ) -> _ConfigHookCompose:
            tower = _TinyBackbone(hf_prefix="model.language_model.")
            if head_config is not None:
                tower.config.head_config = head_config
            setattr(tower, "mtp_block", nn.Identity() if built_mtp else None)
            cio = bind_hf_checkpoint_io(
                tower,
                adapter=StandardHFWeightAdapter(prefix="model.language_model.", unprefixed_roots=(), mtp_rule=rule),
            )
            cio.init_load_spec()
            cfg = _TinyComposeConfig(
                compile_cfg=False,
                text_config=_TinyTowerConfig(hf_prefix="model.language_model."),
                vision_config=_TinyTowerConfig(hf_prefix="model.visual."),
                projector_config=_TinyTowerConfig(hf_prefix="model.aligner."),
            )
            compose = _ConfigHookCompose(cfg, cast(Any, tower))
            bind_compose_checkpoint_io(compose)
            return compose

        cases = (
            (
                "mtp_prefix",
                MTPKeyRule("mtp_prefix"),
                {
                    "mtp.layers.0.self_attn.q_proj.weight": torch.randn(4, 4),
                    "mtp.fc.weight": torch.randn(8, 8),
                },
            ),
            (
                "append_after_backbone",
                append_rule,
                {
                    "model.language_model.layers.2.self_attn.q_proj.weight": torch.randn(4, 4),
                    "model.language_model.layers.3.mlp.gate.weight": torch.randn(4, 4),
                },
            ),
        )
        for label, rule, mtp_weights in cases:
            ckpt = tmp_path / label
            _write_hf_ckpt(ckpt, {**tower_weights, **mtp_weights})
            loaded, unloaded, missing = _make_compose(rule).from_hf(ckpt, strict=True, load_device="cpu")
            expected_loaded = {
                "language_model.proj.weight",
                "language_model.embed_tokens.weight",
                "language_model.lm_head.weight",
            }
            assert loaded == expected_loaded and unloaded == set() and missing == set()

            for rogue_key in ("rogue.unexpected.weight", "rogue.layers.99.weight", "model.visual.layers.40.weight"):
                rogue_ckpt = tmp_path / f"{label}_rogue_{rogue_key.replace('.', '_')}"
                _write_hf_ckpt(
                    rogue_ckpt,
                    {**tower_weights, **mtp_weights, rogue_key: torch.randn(2, 2)},
                )
                with pytest.raises(RuntimeError, match="Unexpected keys") as exc_info:
                    _make_compose(rule).from_hf(rogue_ckpt, strict=True, load_device="cpu")
                assert rogue_key in str(exc_info.value)

        # Critic value_head + MTP：actor checkpoint（无 value_head 权重）仍豁免未构建 mtp.* 并初始化 value head
        critic_mtp = {"mtp.layers.0.self_attn.q_proj.weight": torch.randn(4, 4)}
        critic_ckpt = tmp_path / "critic_value_head_mtp_prefix"
        _write_hf_ckpt(critic_ckpt, {**tower_weights, **critic_mtp})
        critic = _make_compose(mtp_prefix_rule, head_config=HeadConfig(type="value_head"))
        loaded, unloaded, missing = critic.from_hf(critic_ckpt, strict=True, load_device="cpu")
        assert loaded == {"language_model.proj.weight", "language_model.embed_tokens.weight"}
        assert unloaded == set() and missing == set()
        critic_tower = cast(_TinyBackbone, cast(Any, critic)._tower)
        assert torch.isfinite(critic_tower.lm_head.weight).all()
        assert critic_tower.lm_head.weight.abs().sum().item() > 0

        # 已构建 MTP 时 mtp.* 不再作为额外键豁免，strict 仍拒绝
        built_ckpt = tmp_path / "built_mtp_unexpected"
        _write_hf_ckpt(built_ckpt, {**tower_weights, **critic_mtp})
        with pytest.raises(RuntimeError, match="Unexpected keys") as built_exc:
            _make_compose(mtp_prefix_rule, built_mtp=True).from_hf(built_ckpt, strict=True, load_device="cpu")
        assert "mtp.layers.0.self_attn.q_proj.weight" in str(built_exc.value)

        # append_after_backbone 未设置 num_backbone_layers 时不得把普通主干层误判为 MTP 键豁免
        zero_layer_ckpt = tmp_path / "append_zero_backbone"
        _write_hf_ckpt(zero_layer_ckpt, {**tower_weights, "model.language_model.layers.0.weight": torch.randn(4, 4)})
        with pytest.raises(RuntimeError, match="Unexpected keys.*layers.0.weight"):
            _make_compose(MTPKeyRule("append_after_backbone")).from_hf(zero_layer_ckpt, strict=True, load_device="cpu")


class TestF6ModelHFContractFixes:
    """F6 跨塔碰撞、导出 config 懒初始化与 hf_config 回退、3D 自定义 down 投影名及 D5/F9 ABC 契约。"""

    def test_compose_cross_tower_hf_key_collision_raises(self, tmp_path: Path) -> None:
        # Compose 在 load-spec init/load/save 检测跨塔 HF 键碰撞并报告双塔名与冲突键
        for trigger in ("init", "load", "save"):
            compose = _build_compose(vision_prefix="model.language_model.")
            cio = cast(ComposeCheckpointIO, compose._checkpoint_io)
            with pytest.raises(ValueError) as exc_info:
                if trigger == "init":
                    cio.init_load_spec()
                elif trigger == "load":
                    cio.from_hf(tmp_path)
                else:
                    cio.save_hf(tmp_path / f"collision_{trigger}")
            message = str(exc_info.value)
            assert "Cross-tower HF key collision" in message
            assert "language_model" in message and "vision_tower" in message
            assert "model.language_model.proj.weight" in message

    def test_export_hf_config_dict_lazy_init_and_hf_config_fallback(self, tmp_path: Path) -> None:
        # 首次 init_load_spec 前导出 config 触发懒初始化并以 model.config.hf_config 回退基础配置
        class _FallbackConfig(XTunerBaseModelConfig):
            model_config = ConfigDict(extra="forbid")

            @property
            def hf_config(self) -> dict[str, Any]:
                return {"model_type": "tiny_fallback", "num_hidden_layers": 2}

            def patch_hf_config_for_export(self, raw_cfg: dict[str, Any], report: Any) -> None:
                raw_cfg["exported_keys"] = sorted(report.weight_map)

        class _FallbackModel(CoreBaseModel):
            def __init__(self) -> None:
                super().__init__(_FallbackConfig(compile_cfg=False))
                self.proj = nn.Linear(4, 4, bias=False)

        model = _FallbackModel()
        cio = bind_hf_checkpoint_io(model, adapter=StandardHFWeightAdapter(prefix="model."))
        assert cio.load_spec_mapping == {}
        exported = cio.export_hf_config_dict()
        assert exported["model_type"] == "tiny_fallback" and exported["num_hidden_layers"] == 2
        assert exported["exported_keys"] == ["model.proj.weight"]
        assert set(cio.load_spec_mapping) == {"proj.weight"}

        class _FallbackComposeConfig(_TinyComposeConfig):
            model_config = ConfigDict(extra="forbid")

            @property
            def hf_config(self) -> dict[str, Any]:
                return {"model_type": "tiny_compose_fallback"}

        compose = _ScopedComposeModel(
            _FallbackComposeConfig(
                compile_cfg=False,
                text_config=_TinyTowerConfig(hf_prefix="model.language_model."),
                vision_config=_TinyTowerConfig(hf_prefix="model.visual."),
                projector_config=_TinyTowerConfig(hf_prefix="model.aligner."),
            )
        )
        compose_cio = bind_compose_checkpoint_io(compose)
        for spec in compose.named_towers():
            assert spec.module is not None
            tower_cio = cast(CheckpointIO, spec.module._checkpoint_io)
            tower_cio.raw_hf_config = None
        language_cio = cast(CheckpointIO, compose.language_model._checkpoint_io)
        language_cio.load_spec_mapping = {}
        language_cio._load_spec_initialized = False
        exported_compose = compose_cio.export_hf_config_dict()
        assert exported_compose["model_type"] == "tiny_compose_fallback"
        assert "proj.weight" in language_cio.load_spec_mapping

    def test_stacked_3d_in_out_uses_custom_down_proj_name(self) -> None:
        # 3D 专家映射读取 expert_proj_names 的 down 名并完成真实往返
        adapter = StandardHFWeightAdapter(
            expert_layout="stacked_3d_in_out",
            expert_proj_names=("w1", "w3", "w2"),
            n_routed_experts=2,
        )
        assert adapter.to_hf_key_list("layers.0.mlp.experts.fused_w2.weight") == ["model.layers.0.mlp.experts.w2"]
        assert adapter.to_hf_key_list("layers.0.mlp.experts.fused_w2.bias") == ["model.layers.0.mlp.experts.w2_bias"]
        mlp = _make_bias_mlp(n_experts=2)
        saved_weight = _real_param_roundtrip(adapter, mlp, "fused_w2.weight")
        assert list(saved_weight) == ["model.layers.0.mlp.experts.w2"]
        saved_bias = _real_param_roundtrip(adapter, mlp, "fused_w2.bias")
        assert list(saved_bias) == ["model.layers.0.mlp.experts.w2_bias"]

    def test_checkpoint_service_and_adapter_abc_contracts(self) -> None:
        # CheckpointService/ComposeCheckpointService/HFWeightAdapter/CheckpointExtension 显式 ABC 契约与扩展分发
        from abc import ABC

        assert issubclass(CheckpointService, ABC)
        assert issubclass(ComposeCheckpointService, CheckpointService)
        assert {"iter_hf_buckets", "iter_layer_hf_batches"} <= HFWeightStreamService.__abstractmethods__
        stream_methods = {
            "export_hf_config_dict",
            "iter_hf_buckets",
            "iter_layer_hf_batches",
            "exported_hf_keys",
            "has_fused_specs",
        }
        assert stream_methods.isdisjoint(CheckpointService.__abstractmethods__)
        with pytest.raises(TypeError):
            CheckpointService()  # type: ignore[abstract]
        with pytest.raises(TypeError):
            ComposeCheckpointService()  # type: ignore[abstract]
        model = _TinyBackbone()
        io = bind_hf_checkpoint_io(model, adapter=StandardHFWeightAdapter(prefix="model."))
        assert isinstance(io, CheckpointService)
        compose = _build_compose()
        compose_cio = cast(ComposeCheckpointIO, compose._checkpoint_io)
        assert isinstance(compose_cio, ComposeCheckpointService)

        assert issubclass(HFWeightAdapter, ABC)
        assert issubclass(StandardHFWeightAdapter, HFWeightAdapter)
        with pytest.raises(TypeError):
            HFWeightAdapter()  # type: ignore[abstract]

        class _IncompleteAdapter(HFWeightAdapter):
            pass

        with pytest.raises(TypeError):
            _IncompleteAdapter()  # type: ignore[abstract]

        assert issubclass(CheckpointExtension, ABC)
        extension_base = CheckpointExtension()
        probe_tensor = torch.ones(2, 2)
        assert (
            extension_base.save_custom_param(
                probe_tensor, cast(Any, None), hf_dir=Path("."), safetensors_prefix="model", save_dtype=torch.bfloat16
            )
            is None
        )
        assert (
            extension_base.extra_tolerated_keys(cast(Any, object()), frozenset({"model.proj.weight"})) == frozenset()
        )
        assert extension_base.load_custom_param(probe_tensor, cast(Any, None), cast(Any, None)) is None
        assert extension_base.decode_loaded_tensor("k", probe_tensor, cast(Any, object())) is probe_tensor

        class _RecordingExtension(CheckpointExtension):
            def __init__(self) -> None:
                self.keys: list[str] = []

            def decode_loaded_tensor(
                self,
                hf_key: str,
                tensor: torch.Tensor,
                checkpoint_loader: Any,
                *,
                rows: tuple[int, int] | None = None,
            ) -> torch.Tensor:
                del checkpoint_loader, rows
                self.keys.append(hf_key)
                return tensor * 7.0

        extension = _RecordingExtension()
        ext_model = _TinyBackbone()
        ext_io = bind_hf_checkpoint_io(
            ext_model, adapter=StandardHFWeightAdapter(prefix="model."), extension=extension
        )
        loader = SimpleNamespace(
            weight_map={"model.proj.weight": "model.safetensors"},
            is_key_exist=lambda key: key == "model.proj.weight",
            load=lambda key: torch.ones(2, 2) if key == "model.proj.weight" else None,
        )
        tensors, missing = ext_io.read_hf_tensors(["model.proj.weight"], cast(Any, loader), device=torch.device("cpu"))
        assert extension.keys == ["model.proj.weight"]
        assert missing == [] and len(tensors) == 1 and torch.equal(tensors[0], torch.full((2, 2), 7.0))


class TestAdditiveCheckpointExtensionE2E:
    """CheckpointExtension 4 个正交增量钩子端到端保存/严格加载/反量化与零私有回调契约。"""

    def test_four_additive_hooks_roundtrip_save_and_strict_load(self, tmp_path: Path) -> None:
        # 验证 save_custom_param / extra_tolerated_keys / load_custom_param / decode_loaded_tensor 端到端协作且 engram_io 零 cast(CheckpointIO)._*
        # 示例:
        #   custom_table.weight -> save_custom_param 单独写 model-custom.safetensors 并入 weight_map/dtypes；load_custom_param 按行加载
        #   proj.weight -> 走默认桶保存，加载时由 decode_loaded_tensor 乘伴生 .scale 解码；extra_tolerated_keys 豁免 .scale 与未构建键
        import json

        from safetensors import safe_open
        from safetensors.torch import save_file

        class _TwoParamModel(CoreBaseModel):
            def __init__(self, extension: CheckpointExtension) -> None:
                super().__init__(XTunerBaseModelConfig(compile_cfg=False))
                self.proj = nn.Linear(4, 4, bias=False)
                self.custom_table = nn.Embedding(6, 4)
                bind_hf_checkpoint_io(
                    self,
                    adapter=StandardHFWeightAdapter(prefix="model."),
                    raw_hf_config={"model_type": "toy"},
                    extension=extension,
                )
                self._notify_weights_rematerialized()

        class _AdditiveExt(CheckpointExtension):
            def __init__(self) -> None:
                self.saved_custom: list[str] = []
                self.loaded_custom: list[str] = []
                self.decoded: list[str] = []

            def save_custom_param(
                self,
                param: torch.Tensor,
                spec: Any,
                *,
                hf_dir: Path,
                safetensors_prefix: str,
                save_dtype: torch.dtype,
            ) -> str | None:
                if spec.name != "custom_table.weight":
                    return None
                (hf_key,) = spec.global_hf_keys
                filename = f"{safetensors_prefix}-custom.safetensors"
                save_file({hf_key: param.detach().to(save_dtype).cpu()}, str(hf_dir / filename))
                self.saved_custom.append(hf_key)
                return filename

            def extra_tolerated_keys(self, checkpoint_loader: Any, expected_keys: Any) -> set[str]:
                extra = {
                    k.removesuffix(".weight") + ".scale"
                    for k in expected_keys
                    if k.endswith(".weight") and (k.removesuffix(".weight") + ".scale") in checkpoint_loader.weight_map
                }
                extra |= {k for k in checkpoint_loader.weight_map if k.startswith("unbuilt.")}
                return extra

            def load_custom_param(
                self, param: torch.Tensor, load_spec: Any, checkpoint_loader: Any
            ) -> list[str] | None:
                if load_spec.name != "custom_table.weight":
                    return None
                (hf_key,) = load_spec.global_hf_keys
                raw = checkpoint_loader.load_rows(hf_key, 0, param.shape[0])
                if raw is None:
                    return [hf_key]
                with torch.no_grad():
                    param.copy_(self.decode_loaded_tensor(hf_key, raw, checkpoint_loader, rows=(0, param.shape[0])))
                self.loaded_custom.append(hf_key)
                return []

            def decode_loaded_tensor(
                self,
                hf_key: str,
                tensor: torch.Tensor,
                checkpoint_loader: Any,
                *,
                rows: tuple[int, int] | None = None,
            ) -> torch.Tensor:
                self.decoded.append(hf_key)
                scale_key = hf_key.removesuffix(".weight") + ".scale"
                if hf_key.endswith(".weight") and checkpoint_loader.is_key_exist(scale_key):
                    scale = (
                        checkpoint_loader.load(scale_key)
                        if rows is None
                        else checkpoint_loader.load_rows(scale_key, *rows)
                    )
                    assert scale is not None
                    return tensor.float() * scale.float()
                return tensor

        torch.manual_seed(42)
        src_ext = _AdditiveExt()
        src = _TwoParamModel(src_ext)
        with torch.no_grad():
            src.proj.weight.copy_(torch.arange(16, dtype=torch.float32).view(4, 4))
            src.custom_table.weight.copy_(torch.arange(24, dtype=torch.float32).view(6, 4))

        out_dir = tmp_path / "ckpt"
        report = src.save_hf(out_dir, save_dtype=torch.bfloat16, safetensors_prefix="model")
        assert src_ext.saved_custom == ["model.custom_table.weight"]
        assert report.weight_map["model.custom_table.weight"] == "model-custom.safetensors"
        assert report.weight_map["model.proj.weight"].startswith("model-")
        assert report.weight_map["model.proj.weight"] != "model-custom.safetensors"
        assert report.dtypes["model.custom_table.weight"] == "torch.bfloat16"
        assert report.dtypes["model.proj.weight"] == "torch.bfloat16"
        with safe_open(str(out_dir / "model-custom.safetensors"), framework="pt") as f:
            assert list(f.keys()) == ["model.custom_table.weight"]

        # 往 checkpoint 注入合法伴生 .scale 与 unbuilt.* 键，验证 strict=True 豁免并执行 decode_loaded_tensor
        extra_shard = "model-extra.safetensors"
        save_file(
            {"model.proj.scale": torch.full((4, 4), 2.0), "unbuilt.vision.weight": torch.ones(2, 2)},
            str(out_dir / extra_shard),
        )
        index_path = out_dir / "model.safetensors.index.json"
        index = json.loads(index_path.read_text(encoding="utf-8"))
        index["weight_map"]["model.proj.scale"] = extra_shard
        index["weight_map"]["unbuilt.vision.weight"] = extra_shard
        index_path.write_text(json.dumps(index), encoding="utf-8")

        dst_ext = _AdditiveExt()
        dst = _TwoParamModel(dst_ext)
        loaded, unloaded, missing = dst.from_hf(out_dir, strict=True, load_device="cpu")
        assert loaded == {"proj.weight", "custom_table.weight"} and not unloaded and not missing
        assert dst_ext.loaded_custom == ["model.custom_table.weight"]
        assert set(dst_ext.decoded) == {"model.proj.weight", "model.custom_table.weight"}
        torch.testing.assert_close(dst.proj.weight, src.proj.weight.bfloat16().float() * 2.0)
        torch.testing.assert_close(dst.custom_table.weight, src.custom_table.weight.bfloat16().float())

        # 未豁免的 rogue 键仍触发 strict=True 失败
        index["weight_map"]["rogue.weight"] = extra_shard
        index_path.write_text(json.dumps(index), encoding="utf-8")
        with pytest.raises(RuntimeError, match="rogue.weight"):
            _TwoParamModel(_AdditiveExt()).from_hf(out_dir, strict=True, load_device="cpu")

        # 静态确认 engram_io.py 彻底清零 cast(CheckpointIO, ...)._* 私有回调
        engram_io_src = (
            Path(__file__).resolve().parents[3] / "xtuner" / "v1" / "model" / "deepseek_v41" / "engram_io.py"
        ).read_text(encoding="utf-8")
        assert "CheckpointIO" not in engram_io_src
        assert "_require_checkpoint_io" not in engram_io_src
