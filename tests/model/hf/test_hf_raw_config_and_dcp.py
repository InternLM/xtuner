"""``model_hf`` raw HF config 读取、HFHeadPolicy、pre-3B DCP 守卫与 MTP 双字段契约测试。

- TestF4LoadRawHFConfigAndHeadPolicyAndDCP
  - test_load_raw_hf_config_pathlike Path 目录/文件、str 目录/文件、JSON 文本与 Mapping 均一次解析
  - test_hf_head_policy_value_head_lifecycle HFHeadPolicy 派生 value_head 键映射、检查校验与缺失头初始化
  - test_head_load_hf_key_mapping_and_compose_set_hf head_load actor 键应用 hf_key_mapping 且 compose.set_hf 下发各塔
  - test_non_lm_tower_allows_value_head_checkpoint 非语言塔对含 value_head 权重 checkpoint 返回空 HeadLoadPlan 并正常加载
  - test_actor_lm_rejects_value_head_checkpoint actor LM 遇到含 value_head 权重 checkpoint 仍抛 RuntimeError
  - test_critic_lm_loads_and_initializes_value_head critic LM 从 critic/actor checkpoint 映射加载或初始化 value_head
  - test_collect_merged_hf_keys_applies_hf_key_mapping collect_merged_hf_keys 与含 hf_key_mapping 的 load_spec 导出键一致
  - test_pre_3b_dcp_fail_fast_from_model_hf 从 xtuner.v1.model.hf 导入的 pre-3B DCP 键与目录守卫一致拦截
- TestDCPPre3BGuardAndMTPDualField
  - test_assert_dcp_keys_post3b_pass_and_legacy_raise post-3B 键通过，pre-3B 扁平 MoE 与 HC 键触发 RuntimeError
  - test_assert_dcp_dir_metadata_scan 真实 DCP 目录元数据读取能拦截 pre-3B 目录并放行 post-3B 目录
  - test_mtp_layer_and_block_with_standard_layer MTPLayer/MTPBlock 消费 StandardDecoderLayer 返回的 LayerForwardOutput
  - test_mtp_nope_position_embeddings_none_and_micro_router_none MTPLayer/MTPBlock 在 NoPE 下前向通过，Dense 微批路由字段归一化为 None
  - test_roll_sequence_context_skips_id_gather inputs_embeds 已存在时 roll_sequence_context 与 MTPBlock 不访问 raw_input_ids
- TestModelCoreTypesAndMTPKeyContracts
  - test_model_core_types_star_import_and_all_strings model_core/types.py __all__ 全为 str 且 star import 正常
  - test_mtp_prefix_key_mapping MTPKeyRule mtp_prefix 生成正确的 MTP HF 键与前缀识别
- TestF7ExplicitDraftAndCarryContracts
  - test_draft_head_contract_custom_attr_name_and_no_mtp_sniffing 自定义 drafter 属性经 get_draft_head 判定豁免 MTP 键且忽略 mtp 同名模块属性
  - test_csa2_attention_declares_accepts_carry CSA2Attention 显式声明 accepts_carry=True 且协议默认 False
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, cast

import pytest
import torch
import torch.distributed.checkpoint as dcp
import torch.nn as nn
from pydantic import ConfigDict
from test_hf_bindings_and_bijection import (
    _build_compose,
    _ScopedComposeModel,
    _TinyBackbone,
    _TinyBackboneConfig,
    _TinyComposeConfig,
    _TinyTowerConfig,
    _write_hf_ckpt,
)

from xtuner.v1.data_proto import SequenceContext
from xtuner.v1.model.core.base import BaseModel as CoreBaseModel
from xtuner.v1.model.core.types import HeadConfig, XTunerBaseModelConfig
from xtuner.v1.model.hf import (
    CheckpointIO,
    HeadLoadPlan,
    HFHeadPolicy,
    StandardHFWeightAdapter,
    assert_dcp_dir_not_pre_3b_legacy,
    assert_dcp_not_pre_3b_legacy,
    bind_compose_checkpoint_io,
    bind_hf_checkpoint_io,
    load_raw_hf_config,
)
from xtuner.v1.module.attention.mha import MHAConfig, MultiHeadAttention
from xtuner.v1.module.decoder_layer import (
    DenseMLPConfig,
    LayerForwardOutput,
    MoEFFN,
    MoEFFNConfig,
    StandardDecoderLayer,
)
from xtuner.v1.module.mtp import MTPBlock, MTPConfig, MTPLayer, roll_sequence_context
from xtuner.v1.module.rms_norm import RMSNorm
from xtuner.v1.module.router import NoAuxRouterConfig
from xtuner.v1.ops.base import OpBackendConfig
from xtuner.v1.utils.load_spec import LoadSpec
from xtuner.v1.utils.loader import HFCheckpointLoader


ROOT = Path(__file__).resolve().parents[3]


def _make_seq_ctx(seq_len: int, device: torch.device | str = "cpu") -> SequenceContext:
    cu = cast(torch.IntTensor, torch.tensor([0, seq_len], dtype=torch.int32, device=device))
    return SequenceContext(
        input_ids=cast(torch.LongTensor, torch.zeros(1, seq_len, dtype=torch.long, device=device)),
        cu_seq_lens_q=cu,
        cu_seq_lens_k=cu,
        max_length_q=seq_len,
        max_length_k=seq_len,
    )


def _make_mha(
    hidden_size: int, *, head_dim: int = 8, num_heads: int = 4, num_kv_heads: int = 4, **kwargs: Any
) -> MultiHeadAttention:
    build_keys = (
        "float8_cfg",
        "query_scale_op",
        "attn_op_override",
        "rope_op_override",
        "op_cfg",
        "rope_scaling_cfg",
        "layer_type",
        "layer_idx",
    )
    build_kwargs = {k: kwargs.pop(k) for k in build_keys if k in kwargs}
    return MHAConfig(
        num_attention_heads=num_heads,
        num_key_value_heads=num_kv_heads,
        head_dim=head_dim,
        attn_impl=kwargs.pop("attn_impl", "torch"),
        rope_style=kwargs.pop("rope_style", "split_half"),
        **kwargs,
    ).build(hidden_size=hidden_size, **build_kwargs)


def _make_moe_ffn(
    hidden_size: int = 32,
    n_experts: int = 8,
    layer_idx: int = 0,
    *,
    moe_bias: bool = False,
    is_gated: bool = True,
    moe_intermediate_size: int = 16,
    n_shared_experts: int = 1,
) -> MoEFFN:
    cfg = MoEFFNConfig(
        hidden_size=hidden_size,
        moe_intermediate_size=moe_intermediate_size,
        n_routed_experts=n_experts,
        num_experts_per_tok=2,
        moe_bias=moe_bias,
        is_gated=is_gated,
        n_shared_experts=n_shared_experts,
        hidden_act="silu",
        router_config=NoAuxRouterConfig(
            scoring_func="sigmoid",
            router_scaling_factor=1.0,
            norm_topk_prob=True,
            n_group=1,
            topk_group=1,
        ),
    )
    mlp = MoEFFN(
        config=cfg,
        layer_idx=layer_idx,
        op_cfg=OpBackendConfig(group_gemm="torch", moe_permute="torch"),
    ).to(device="cpu", dtype=torch.float32)
    for p in mlp.parameters():
        nn.init.normal_(p, std=0.05)
    for b in mlp.buffers():
        if b.is_floating_point():
            b.zero_()
    return mlp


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


class TestF4LoadRawHFConfigAndHeadPolicyAndDCP:
    """F4 PathLike config 读取、D3 HFHeadPolicy 与 pre-3B DCP 守卫。"""

    def test_load_raw_hf_config_pathlike(self, tmp_path: Path) -> None:
        # 验证 Path 目录、Path 文件、str 目录、str 文件、JSON 字符串和 dict 六种入口一次解析且深拷贝隔离
        payload: dict[str, Any] = {"model_type": "qwen3_moe", "nested": {"num_layers": 2}}
        (tmp_path / "config.json").write_text(json.dumps(payload), encoding="utf-8")
        direct_file = tmp_path / "config.json"

        for src in (
            tmp_path,
            direct_file,
            str(tmp_path),
            str(direct_file),
            json.dumps(payload),
            payload,
            json.dumps(payload).encode("utf-8"),
        ):
            assert CheckpointIO.load_raw_hf_config(src) == payload
            assert load_raw_hf_config(src) == payload

        copied = CheckpointIO.load_raw_hf_config(payload)
        copied["nested"]["num_layers"] = 99
        assert payload["nested"]["num_layers"] == 2

        # 非法类型抛 TypeError；非 dict JSON（bytes / 文件 / 文本）抛 ValueError
        with pytest.raises(TypeError):
            CheckpointIO.load_raw_hf_config(123)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            CheckpointIO.load_raw_hf_config(b"[1, 2]")
        arr_file = tmp_path / "arr.json"
        arr_file.write_text("[1, 2]", encoding="utf-8")
        with pytest.raises(ValueError):
            CheckpointIO.load_raw_hf_config(arr_file)

    def test_hf_head_policy_value_head_lifecycle(self) -> None:
        # 验证 HFHeadPolicy 从 HeadConfig(type='value_head') 派生键映射、非法 checkpoint 拒绝与缺失头初始化
        policy = HFHeadPolicy(HeadConfig(type="value_head"))
        assert policy.map_hf_keys("lm_head.weight", ["model.lm_head.weight"]) == ["model.value_head.weight"]
        assert policy.map_hf_keys("body.weight", ["model.body.weight"]) == ["model.body.weight"]
        policy.validate_checkpoint({"model.body.weight"})

        spec_model = _TinyBackbone()

        spec = LoadSpec.from_tensor(
            name="lm_head.weight",
            hf_keys=["model.value_head.weight"],
            tensor=spec_model.lm_head.weight,
        )
        plan = policy.load_exceptions(spec, {"model.body.weight"}, ["model.lm_head.weight"])
        assert isinstance(plan, HeadLoadPlan)
        assert "model.value_head.weight" in plan.allowed_missing
        assert "model.lm_head.weight" in plan.allowed_extra

        # lm_head 策略遇到 value_head 权重直接拒绝
        with pytest.raises(RuntimeError, match="value_head"):
            HFHeadPolicy(HeadConfig(type="lm_head")).validate_checkpoint({"model.value_head.weight"})

        # 完全缺失 value_head 时 _finish_head_load 自动初始化 critic 头并从 missing/unloaded 中移除
        spec_model.config.head_config = HeadConfig(type="value_head")
        cio = CheckpointIO(spec_model)
        spec_model.bind_checkpoint_io(cio)
        cio.init_load_spec()
        loaded, unloaded, missing = cio._finish_head_load(plan, set(), {"lm_head.weight"}, set(plan.allowed_missing))
        assert "lm_head.weight" not in unloaded and not missing
        assert torch.isfinite(spec_model.lm_head.weight).all()

    def test_head_load_hf_key_mapping_and_compose_set_hf(self, tmp_path: Path) -> None:
        # 验证 value_head 策略对 actor_hf_keys 应用 hf_key_mapping 后严格加载 actor checkpoint 成功，且 compose.set_hf 下发所有非空塔
        from safetensors.torch import save_file as st_save_file

        class _CriticModel(CoreBaseModel):
            def __init__(self) -> None:
                super().__init__(
                    _TinyBackboneConfig(
                        compile_cfg=False,
                        head_config=HeadConfig(type="value_head"),
                        hf_key_mapping={r"^lm_head\.": "model.language_model.lm_head."},
                    ),
                    checkpoint_io=None,
                )
                self.proj = nn.Linear(8, 8, bias=False)
                self.lm_head = nn.Linear(8, 1, bias=False)

        critic = _CriticModel()
        cio_critic = bind_hf_checkpoint_io(critic, adapter=StandardHFWeightAdapter(prefix="model."))
        cio_critic.init_load_spec()
        head_load = cio_critic._prepare_head_load(type("L", (), {"weight_map": {}})())
        assert head_load.allowed_extra == {"model.language_model.lm_head.weight"}

        # 真实 actor checkpoint（含未映射前会误报 unexpected 的 model.language_model.lm_head.weight）严格加载成功
        ckpt = tmp_path / "actor_ckpt"
        ckpt.mkdir()
        actor_tensors = {
            "model.proj.weight": torch.randn(8, 8),
            "model.language_model.lm_head.weight": torch.randn(16, 8),
        }
        st_save_file(actor_tensors, str(ckpt / "model.safetensors"))
        (ckpt / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": {k: "model.safetensors" for k in actor_tensors}}), encoding="utf-8"
        )
        loaded, unloaded, missing = critic.from_hf(ckpt, strict=True, load_device="cpu")
        assert "proj.weight" in loaded and not missing and "lm_head.weight" not in unloaded

        compose = _build_compose()
        compose.set_hf(tmp_path / "fake_hf_dir")
        root_cio = cast(CheckpointIO, compose._checkpoint_io)
        assert root_cio.hf_path == tmp_path / "fake_hf_dir"
        for spec in compose.named_towers():
            assert spec.module is not None
            tower_cio = cast(CheckpointIO, spec.module._checkpoint_io)
            assert tower_cio.hf_path == tmp_path / "fake_hf_dir"

    def test_non_lm_tower_allows_value_head_checkpoint(self, tmp_path: Path) -> None:
        # 验证非语言塔（config 无 head_config 字段或显式 head_config=None）对含 value_head 权重 checkpoint 返回空 HeadLoadPlan 且正常加载

        class _ExplicitNoneHeadCfg(XTunerBaseModelConfig):
            model_config = ConfigDict(extra="forbid")
            head_config: HeadConfig | None = None

        class _NonLMTower(CoreBaseModel):
            def __init__(self, cfg: XTunerBaseModelConfig) -> None:
                super().__init__(cfg, checkpoint_io=None)
                self.body = nn.Linear(8, 8, bias=False)

        body_w = torch.randn(8, 8)
        ckpt = tmp_path / "vlm_critic_ckpt"
        _write_hf_ckpt(
            ckpt,
            {
                "model.body.weight": body_w,
                "model.value_head.weight": torch.randn(1, 8),
            },
        )
        loader = HFCheckpointLoader(str(ckpt))

        for cfg in (XTunerBaseModelConfig(compile_cfg=False), _ExplicitNoneHeadCfg(compile_cfg=False)):
            assert getattr(getattr(cfg, "head_config", None), "type", None) is None
            tower = _NonLMTower(cfg)
            cio = bind_hf_checkpoint_io(tower, adapter=StandardHFWeightAdapter(prefix="model.", unprefixed_roots=()))
            plan = cio._prepare_head_load(loader)
            assert plan == HeadLoadPlan(set(), set())
            assert cio.to_hf_key_list("body.weight") == ["model.body.weight"]

            # 与 ComposeCheckpointIO.from_hf 一致按塔从整份 checkpoint 以 strict=False 加载自身权重
            loaded, unloaded, missing = tower.from_hf(ckpt, strict=False, load_device="cpu")
            assert "body.weight" in loaded and not missing
            assert torch.isfinite(tower.body.weight).all()
            torch.testing.assert_close(tower.body.weight.detach(), body_w, rtol=0, atol=0)
            assert unloaded == set()

    def test_actor_lm_rejects_value_head_checkpoint(self, tmp_path: Path) -> None:
        # 验证 actor LM（head_config.type='lm_head'）对含 value_head 权重的 critic checkpoint 在 _prepare_head_load 与 from_hf 均抛 RuntimeError
        actor = _TinyBackbone()
        actor.config.head_config = HeadConfig(type="lm_head")
        cio = bind_hf_checkpoint_io(actor, adapter=StandardHFWeightAdapter(prefix="model.", unprefixed_roots=()))
        cio.init_load_spec()

        ckpt = tmp_path / "actor_vs_critic_ckpt"
        _write_hf_ckpt(
            ckpt,
            {
                "model.proj.weight": torch.randn(8, 8),
                "model.embed_tokens.weight": torch.randn(16, 8),
                "model.lm_head.weight": torch.randn(16, 8),
                "model.value_head.weight": torch.randn(1, 8),
            },
        )
        with pytest.raises(RuntimeError, match="value_head"):
            cio._prepare_head_load(HFCheckpointLoader(str(ckpt)))
        with pytest.raises(RuntimeError, match="value_head"):
            actor.from_hf(ckpt, strict=False, load_device="cpu")

    def test_critic_lm_loads_and_initializes_value_head(self, tmp_path: Path) -> None:
        # 验证 critic LM（head_config.type='value_head'）既能把 checkpoint 中 value_head 映射加载到 lm_head，也能在缺失时初始化并放行 actor 头键

        class _CriticLM(CoreBaseModel):
            config: _TinyBackboneConfig

            def __init__(self) -> None:
                super().__init__(
                    _TinyBackboneConfig(compile_cfg=False, head_config=HeadConfig(type="value_head")),
                    checkpoint_io=None,
                )
                self.proj = nn.Linear(8, 8, bias=False)
                self.lm_head = nn.Linear(8, 1, bias=False)

        proj_w = torch.randn(8, 8)
        value_w = torch.randn(1, 8)

        critic_ckpt = tmp_path / "critic_ckpt"
        _write_hf_ckpt(
            critic_ckpt,
            {"model.proj.weight": proj_w, "model.value_head.weight": value_w},
        )
        critic = _CriticLM()
        cio = bind_hf_checkpoint_io(critic, adapter=StandardHFWeightAdapter(prefix="model.", unprefixed_roots=()))
        cio.init_load_spec()
        assert cio.load_spec_mapping["lm_head.weight"].global_hf_keys == ["model.value_head.weight"]
        assert cio._prepare_head_load(HFCheckpointLoader(str(critic_ckpt))) == HeadLoadPlan(set(), set())
        loaded, _, missing = critic.from_hf(critic_ckpt, strict=True, load_device="cpu")
        assert "lm_head.weight" in loaded and not missing
        torch.testing.assert_close(critic.lm_head.weight.detach(), value_w, rtol=0, atol=0)
        torch.testing.assert_close(critic.proj.weight.detach(), proj_w, rtol=0, atol=0)

        # actor checkpoint（只有 lm_head 没有 value_head）：豁免缺失 value_head 并初始化，豁免多余 actor lm_head 键
        actor_ckpt = tmp_path / "actor_ckpt"
        _write_hf_ckpt(
            actor_ckpt,
            {"model.proj.weight": proj_w, "model.lm_head.weight": torch.randn(16, 8)},
        )
        plan = cio._prepare_head_load(HFCheckpointLoader(str(actor_ckpt)))
        assert plan.allowed_missing == {"model.value_head.weight"}
        assert plan.allowed_extra == {"model.lm_head.weight"}
        with torch.no_grad():
            critic.lm_head.weight.zero_()
        loaded, unloaded, missing = critic.from_hf(actor_ckpt, strict=True, load_device="cpu")
        assert "proj.weight" in loaded and "lm_head.weight" not in unloaded and not missing
        assert critic.lm_head.weight.shape == (1, 8) and torch.isfinite(critic.lm_head.weight).all()
        assert critic.lm_head.weight.abs().sum().item() > 0

    def test_collect_merged_hf_keys_applies_hf_key_mapping(self) -> None:
        # 验证 collect_merged_hf_keys 优先采用含 hf_key_mapping 的 load_spec_mapping 键集合，与真实导出完全一致
        compose = _ScopedComposeModel(
            _TinyComposeConfig(
                compile_cfg=False,
                text_config=_TinyTowerConfig(hf_prefix="model."),
                vision_config=_TinyTowerConfig(hf_prefix="model.visual."),
                projector_config=_TinyTowerConfig(hf_prefix="model.aligner."),
            )
        )
        bind_compose_checkpoint_io(compose)
        # 为语言塔设置 hf_key_mapping 并重建各塔 load_spec
        lang_cio = cast(CheckpointIO, compose.language_model._require_checkpoint_io())
        lang_cio.hf_key_mapping = {r"^model\.": "model.language_model."}
        for spec in compose.named_towers():
            assert spec.module is not None
            spec.module._notify_weights_rematerialized()
        merged = compose.collect_merged_hf_keys()
        expected_from_specs: set[str] = set()
        for spec in compose.named_towers():
            if spec.module is not None:
                cio = spec.module.checkpoint_io
                assert cio is not None
                for mspec in cio.load_spec_mapping.values():
                    expected_from_specs.update(mspec.global_hf_keys)
        assert set(merged.keys()) == expected_from_specs
        assert "model.language_model.blocks.0.weight" in merged

    def test_pre_3b_dcp_fail_fast_from_model_hf(self, tmp_path: Path) -> None:
        # 验证 model_hf 顶层导出的 pre-3B DCP 键扫描与目录元数据扫描行为与原实现一致
        assert_dcp_not_pre_3b_legacy(["model.layers.0.mlp.experts.0.gate_proj.weight"])
        with pytest.raises(RuntimeError, match="from_hf"):
            assert_dcp_not_pre_3b_legacy(["model.layers.0.experts.0.weight"])

        legacy_dir = tmp_path / "legacy_dcp"
        modern_dir = tmp_path / "modern_dcp"
        dcp.save({"model.layers.0.experts.fused_w1w3.weight": torch.zeros(4, 4)}, checkpoint_id=legacy_dir)
        dcp.save({"model.layers.0.mlp.experts.0.gate_proj.weight": torch.zeros(4, 4)}, checkpoint_id=modern_dir)

        with pytest.raises(RuntimeError, match="from_hf"):
            assert_dcp_dir_not_pre_3b_legacy(legacy_dir)
        assert_dcp_dir_not_pre_3b_legacy(str(modern_dir))


class TestDCPPre3BGuardAndMTPDualField:
    """DCP pre-3B 防呆门禁与 MTP 对 LayerForwardOutput/旧 dict 双格式兼容及通信精简测试。"""

    def test_assert_dcp_keys_post3b_pass_and_legacy_raise(self) -> None:
        # 验证 post-3B 键（.mlp.experts/.attn_residual）通过，而 pre-3B 扁平 MoE 与 HC 键触发含 from_hf 的 RuntimeError
        assert_dcp_not_pre_3b_legacy(
            [
                "model.layers.0.mlp.experts.fused_w1w3.weight",
                "layers.0.mlp.gate.weight",
                "layers.0.mlp.shared_experts.gate_proj.weight",
                "layers.0.attn_residual.base",
                "model.layers.0.attn_residual.fn",
                "layers.0.mlp_residual.scale",
            ]
        )
        for bad in (
            "model.layers.0.experts.fused_w1w3.weight",
            "layers.0.gate.weight",
            "model.layers.1.shared_experts.down_proj.weight",
            "model.layers.0.hc_attn_base",
            "layers.3.hc_ffn_fn.weight",
            "decoder_layer.experts.fused_w2.weight",
        ):
            with pytest.raises(RuntimeError, match="from_hf"):
                assert_dcp_not_pre_3b_legacy([bad])

    def test_assert_dcp_dir_metadata_scan(self, tmp_path: Path) -> None:
        # 验证真实 DCP 目录元数据读取能拦截 pre-3B 目录并放行 post-3B 目录
        import torch.distributed.checkpoint as dcp

        legacy_dir = tmp_path / "legacy_dcp"
        modern_dir = tmp_path / "modern_dcp"
        dcp.save({"model.layers.0.experts.fused_w1w3.weight": torch.zeros(4, 4)}, checkpoint_id=str(legacy_dir))
        dcp.save(
            {
                "model.layers.0.mlp.experts.fused_w1w3.weight": torch.zeros(4, 4),
                "model.layers.0.attn_residual.base": torch.zeros(4),
            },
            checkpoint_id=str(modern_dir),
        )
        with pytest.raises(RuntimeError, match="from_hf"):
            assert_dcp_dir_not_pre_3b_legacy(legacy_dir)
        assert_dcp_dir_not_pre_3b_legacy(modern_dir)
        assert_dcp_dir_not_pre_3b_legacy(str(modern_dir))

    def test_mtp_layer_and_block_with_standard_layer(self, cpu_moe_kernels: None) -> None:
        # 验证 MTPLayer/MTPBlock 消费 StandardDecoderLayer（Dense 与 MoE）返回的 LayerForwardOutput
        torch.manual_seed(41)
        h_dim, seq_len = 32, 10
        ids = cast(torch.LongTensor, torch.arange(seq_len, dtype=torch.long).unsqueeze(0))
        cu = cast(torch.IntTensor, torch.tensor([0, seq_len], dtype=torch.int32))
        ctx = SequenceContext(
            input_ids=ids, cu_seq_lens_q=cu, cu_seq_lens_k=cu, max_length_q=seq_len, max_length_k=seq_len
        )
        pos = (torch.randn(1, seq_len, 8), torch.randn(1, seq_len, 8))
        embed_fn = nn.Embedding(seq_len + 8, h_dim)

        dense_mtp = MTPLayer(
            hidden_size=h_dim,
            rms_norm_eps=1e-6,
            rms_norm_type="default",
            decoder_layer=StandardDecoderLayer(
                layer_idx=0,
                attention=_make_mha(h_dim),
                mlp=DenseMLPConfig(hidden_size=h_dim, intermediate_size=64, hidden_act="silu").build(),
                input_layernorm=RMSNorm(h_dim),
                post_attention_layernorm=RMSNorm(h_dim),
            ),
        )
        single_out = dense_mtp(
            torch.randn(1, seq_len, h_dim),
            future_embeddings=torch.randn(1, seq_len, h_dim),
            position_embeddings=pos,
            seq_ctx=ctx,
        )
        assert single_out["hidden_states"].shape == (1, seq_len, h_dim)
        assert single_out["router_logits"] is None  # Dense LayerForwardOutput.router_results=None 映射为 None

        moe_layer = StandardDecoderLayer(
            layer_idx=1,
            attention=_make_mha(h_dim),
            mlp=_make_moe_ffn(h_dim),
            input_layernorm=RMSNorm(h_dim),
            post_attention_layernorm=RMSNorm(h_dim),
        ).to(device="cpu", dtype=torch.float32)
        block = MTPBlock(
            mtp_config=MTPConfig(num_layers=1, share_weights=False, use_local_future_embeddings=False),
            mtp_layers=[
                MTPLayer(hidden_size=h_dim, rms_norm_eps=1e-6, rms_norm_type="default", decoder_layer=moe_layer)
            ],
        )
        mtp_out = block(torch.randn(1, seq_len, h_dim), embed_tokens_fn=embed_fn, position_embeddings=pos, seq_ctx=ctx)
        assert len(mtp_out) == 1 and mtp_out[0]["hidden_states"].shape == (1, seq_len, h_dim)
        assert mtp_out[0]["router_logits"] is not None and mtp_out[0]["router_logits"].shape[-1] == 8
        mtp_out[0]["hidden_states"].sum().backward()

        # 微批模式同样支持 StandardDecoderLayer 的 list[LayerForwardOutput]
        mb_out = block(
            [torch.randn(1, seq_len, h_dim), torch.randn(1, seq_len, h_dim)],
            embed_tokens_fn=embed_fn,
            position_embeddings=[pos, pos],
            seq_ctx=[ctx, ctx],
        )
        assert len(mb_out) == 2 and mb_out[0][0]["router_logits"] is not None

    def test_mtp_nope_position_embeddings_none_and_micro_router_none(self) -> None:
        # 验证 MTPLayer/MTPBlock 在 position_embeddings=None（NoPE）下前向通过，且 Dense 微批无路由结果时字段归一化为 None
        torch.manual_seed(42)
        h_dim, seq_len = 16, 6
        dense_layer = StandardDecoderLayer(
            layer_idx=0,
            attention=_make_mha(h_dim, head_dim=8, num_heads=4, num_kv_heads=4, rope_style=None),
            mlp=DenseMLPConfig(hidden_size=h_dim, intermediate_size=32, hidden_act="silu").build(),
            input_layernorm=RMSNorm(h_dim),
            post_attention_layernorm=RMSNorm(h_dim),
        ).to("cpu")
        mtp_layer = MTPLayer(hidden_size=h_dim, rms_norm_eps=1e-6, rms_norm_type="default", decoder_layer=dense_layer)
        h = torch.randn(1, seq_len, h_dim)
        e = torch.randn(1, seq_len, h_dim)
        ctx = _make_seq_ctx(seq_len)
        out_s = mtp_layer(h, future_embeddings=e, position_embeddings=None, seq_ctx=ctx)
        assert out_s["hidden_states"].shape == (1, seq_len, h_dim)

        out_mb = mtp_layer._micro_batch_forward(
            hidden_states_list=[h, h.clone()],
            future_embeddings_list=[e, e.clone()],
            position_embeddings_list=None,
            seq_ctx_list=[ctx, ctx],
        )
        assert (
            out_mb["router_logits"] is None and out_mb["router_weights"] is None and out_mb["router_topk_ids"] is None
        )

        mb_via_forward = mtp_layer(
            [h, h.clone()], future_embeddings=[e, e.clone()], position_embeddings=None, seq_ctx=[ctx, ctx]
        )
        assert mb_via_forward["router_logits"] is None

        block = MTPBlock(
            mtp_config=MTPConfig(num_layers=1, share_weights=False, use_local_future_embeddings=False),
            mtp_layers=[mtp_layer],
        )
        embed_fn = nn.Embedding(seq_len + 4, h_dim)
        outs = block(h, embed_tokens_fn=embed_fn, position_embeddings=None, seq_ctx=ctx)
        assert len(outs) == 1 and outs[0]["hidden_states"].shape == (1, seq_len, h_dim)
        outs_mb = block([h, h.clone()], embed_tokens_fn=embed_fn, position_embeddings=None, seq_ctx=[ctx, ctx])
        assert len(outs_mb) == 2 and outs_mb[0][0]["router_logits"] is None

    def test_roll_sequence_context_skips_id_gather(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # 验证 inputs_embeds 已存在时 roll_sequence_context 与 MTPBlock(use_local_future_embeddings=False) 不访问 raw_input_ids
        from xtuner.v1.data_proto import SequenceContext as _SC

        seq_len, h_dim = 6, 8
        ids = cast(torch.LongTensor, torch.arange(seq_len, dtype=torch.long).unsqueeze(0))
        cu = cast(torch.IntTensor, torch.tensor([0, seq_len], dtype=torch.int32))
        embeds = cast(torch.FloatTensor, torch.randn(1, seq_len, h_dim))
        ctx = SequenceContext(
            input_ids=ids,
            inputs_embeds=embeds,
            cu_seq_lens_q=cu,
            cu_seq_lens_k=cu,
            max_length_q=seq_len,
            max_length_k=seq_len,
            num_padding=0,
        )
        orig_raw_input_ids = _SC.raw_input_ids
        access_count = 0

        def _counting_raw_input_ids(self: Any) -> Any:
            nonlocal access_count
            access_count += 1
            return orig_raw_input_ids.__get__(self, type(self))

        monkeypatch.setattr(_SC, "raw_input_ids", property(_counting_raw_input_ids))

        rolled = roll_sequence_context(ctx, shifts=-1)
        assert access_count == 0 and rolled.input_ids is ctx.input_ids
        assert rolled.inputs_embeds is not None
        assert torch.all(rolled.inputs_embeds[0, 0] == embeds[0, 1])
        assert torch.all(rolled.inputs_embeds[0, -1] == 0)

        class _LinearLayer(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.lin = nn.Linear(h_dim, h_dim, bias=False)

            def forward(self, h: torch.Tensor, *, position_embeddings: Any, seq_ctx: Any) -> LayerForwardOutput:
                return LayerForwardOutput(self.lin(h))

        block = MTPBlock(
            mtp_config=MTPConfig(num_layers=1, share_weights=False, use_local_future_embeddings=False),
            mtp_layers=[
                MTPLayer(
                    hidden_size=h_dim,
                    rms_norm_eps=1e-6,
                    rms_norm_type="default",
                    decoder_layer=_LinearLayer(),
                )
            ],
        )
        pos_zero = (torch.zeros(1, seq_len, h_dim), torch.zeros(1, seq_len, h_dim))
        out = block(
            torch.randn(1, seq_len, h_dim),
            embed_tokens_fn=lambda x: embeds[:, :1].expand(-1, seq_len, -1),
            position_embeddings=pos_zero,
            seq_ctx=ctx,
        )
        assert access_count == 0 and len(out) == 1
        # 纯文本上下文未提供 inputs_embeds 时仍会正常读取 raw_input_ids
        text_ctx = ctx.copy(inputs_embeds=None)
        text_rolled = roll_sequence_context(text_ctx, shifts=-1)
        assert text_rolled.input_ids is not None and text_rolled.input_ids[0, 0].item() == 1


class TestModelCoreTypesAndMTPKeyContracts:
    """model_core/types.py 导出集与 MTPKeyRule mtp_prefix 公开契约测试。"""

    def test_model_core_types_star_import_and_all_strings(self) -> None:
        # 验证 model_core/types.py __all__ 全为 str 且 from xtuner.v1.model.core.types import * 正常执行导出符号
        import xtuner.v1.model.core.types as types_mod

        assert all(isinstance(name, str) for name in types_mod.__all__)
        ns: dict[str, Any] = {}
        exec("from xtuner.v1.model.core.types import *", ns)
        for name in types_mod.__all__:
            assert name in ns

    def test_mtp_prefix_key_mapping(self) -> None:
        # 验证 MTPKeyRule(mode='mtp_prefix') 映射 decoder_layer 到 mtp.layers.{idx}、共享头到 mtp.{hf_name} 并识别 mtp. 前缀
        from xtuner.v1.model.hf import MTPKeyRule

        canon = StandardHFWeightAdapter(prefix="model.", mtp_rule=MTPKeyRule(mode="mtp_prefix", num_backbone_layers=2))
        key = "mtp_block.layers.0.decoder_layer.self_attn.q_proj.weight"
        assert canon.to_hf_key_list(key) == ["mtp.layers.0.self_attn.q_proj.weight"]
        assert canon.to_hf_key_list("mtp_block.layers.0.enorm.weight") == ["mtp.pre_fc_norm_embedding.weight"]
        assert canon.mtp_rule is not None
        assert canon.mtp_rule.is_mtp_hf_key("model.mtp.layers.0.self_attn.q_proj.weight")
        assert not canon.mtp_rule.is_mtp_hf_key("model.layers.0.self_attn.q_proj.weight")


class TestF7ExplicitDraftAndCarryContracts:
    """F7 DraftHead get_draft_head 显式契约与 CSA2Attention accepts_carry 显式声明测试。"""

    def test_draft_head_contract_custom_attr_name_and_no_mtp_sniffing(self, tmp_path: Path) -> None:
        # 验证自定义 drafter 属性经 get_draft_head() 判定草稿头有无：未构建时豁免 MTP 键且忽略同名 mtp 模块属性，已构建时不豁免
        from safetensors.torch import load_file

        from xtuner.v1.model.hf import MTPKeyRule

        rule = MTPKeyRule(mode="mtp_prefix")
        mtp_key = "mtp.fc.weight"
        assert rule.is_mtp_hf_key(mtp_key, prefix="model.")

        class _CustomDraftModel(CoreBaseModel):
            def __init__(self) -> None:
                super().__init__(_TinyBackboneConfig(compile_cfg=False), checkpoint_io=None)
                self.proj = nn.Linear(8, 8, bias=False)
                self.embed_tokens = nn.Embedding(16, 8)
                self.lm_head = nn.Linear(8, 16, bias=False)
                self.drafter: nn.Module | None = None
                self.mtp: nn.Module | None = None

            def get_draft_head(self) -> nn.Module | None:
                return self.drafter

        def make_model() -> _CustomDraftModel:
            model = _CustomDraftModel()
            bind_hf_checkpoint_io(
                model,
                adapter=StandardHFWeightAdapter(prefix="model.", mtp_rule=rule),
                raw_hf_config={"model_type": "tiny"},
            )
            return model

        src = make_model()
        src.save_hf(tmp_path / "src")
        base_index = json.loads((tmp_path / "src/model.safetensors.index.json").read_text(encoding="utf-8"))[
            "weight_map"
        ]
        tensors = {
            k: t for shard in set(base_index.values()) for k, t in load_file(str(tmp_path / "src" / shard)).items()
        }
        assert mtp_key not in tensors
        ckpt = tmp_path / "ckpt_with_mtp"
        _write_hf_ckpt(ckpt, {**tensors, mtp_key: torch.randn(4, 4)})

        # drafter 未构建但存在同名 mtp 模块属性：get_draft_head() 为 None，仍豁免 MTP 键严格加载成功
        unbuilt = make_model()
        unbuilt.mtp = nn.ReLU()
        loaded, unloaded, missing = unbuilt.from_hf(ckpt, strict=True, load_device="cpu")
        assert "proj.weight" in loaded and not unloaded and not missing

        # drafter 已构建（get_draft_head() 返回模块）：不再豁免 MTP 键，strict=True 报 Unexpected keys
        built = make_model()
        built.drafter = nn.ReLU()
        with pytest.raises(RuntimeError, match="Unexpected keys") as exc_info:
            built.from_hf(ckpt, strict=True, load_device="cpu")
        assert mtp_key in str(exc_info.value)

    def test_csa2_attention_declares_accepts_carry(self) -> None:
        # 验证 CSA2Attention 显式声明 accepts_carry=True 且 AttentionModule 协议默认 accepts_carry=False
        from xtuner.v1.model.deepseek_v41.csa2.attention import CSA2Attention
        from xtuner.v1.module.decoder_layer.contract import AttentionModule

        assert CSA2Attention.accepts_carry is True
        assert AttentionModule.accepts_carry is False
