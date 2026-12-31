# Copyright (c) OpenMMLab. All rights reserved.
"""DeepseekV41DecoderLayer 组合式公开行为测试（MoEFFN + SinglePassHC + CSA² + Engram）。

TestDeepseekV41DecoderLayerStructure:
  - test_eight_slot_signature_and_state_dict_match: 8 槽紧凑 __init__ 关键字签名与 build_v41_layer_components/模型层 state_dict 键一致
  - test_decoder_and_dspark_fsdp_cast_forward_inputs_false: DeepseekV41DecoderLayer 与 DeepseekV41MTPStage 声明 fsdp_cast_forward_inputs=False
  - test_composition_and_default_contract: 直接继承 nn.Module 并组合 mlp/attn_hc/mlp_hc/self_attn，默认配置与 NamedTuple 契约类型正确
  - test_init_weights_and_precision_policy_discovery: init_weights 初始化全部参数且 PrecisionPolicy 发现 FP32 声明
  - test_child_init_weights_run_exactly_once: 层自身无 init_weights，递归初始化下每个直接子模块 init_weights 恰好执行一次
  - test_engram_missing_hash_rows_raises: Engram 层缺少 engram_hash_ids 时明确报 ValueError
  - test_forward_argument_type_and_length_guards: static_meta/carry/seq_ctx/position_embeddings 类型或 list 长度不符时明确断言失败
  - test_single_batch_forward_hook_scope: 单批前向 self_attn 完成 hook 先于 mlp pre/post hook 触发（零回调反转）
TestDeepseekV41DecoderLayerForward:
  - test_single_layer_forward_backward_and_dspark_capture: 单层前反向所有子模块梯度非零且 pre_mix 为 FP32、tap_feature 捕获可选 detach、next_carry.engram_embeddings 恒清空
  - test_two_layer_pre_mix_handoff_and_state_chain: 两层 pre_mix 与 csa2 carry 交接，loss 跨层回传到前层 HC 与 Engram
  - test_vision_bias_engram_mask_and_router_bias: vision_bias 下图像 token 不参与 Engram 注入且用 e_score_correction_bias_vl 选专家
  - test_hf_oracle_matches_explicit_math: XTUNER_HF_IMPL=true 与显式 FP32 公式及纯 PyTorch 专家循环对齐
  - test_domino_list_input_forward_and_backward: list[Tensor] 微批输入返回 list[LayerForwardOutput] 且逐微批 static_meta 与逐批结果一致
  - test_micro_batch_decoder_stack_integration: 接入真实 MoE._micro_batch_decoder_stack 消费 LayerForwardOutput、逐微批 dspark 开关与跨层状态交接
  - test_moe_backbone_helpers_find_layer_mlp: MoE 的 iter_moe_ffns/blocks、freeze_routers、update_bias 正确发现 layer.mlp
"""

import inspect
from contextlib import ExitStack
from dataclasses import is_dataclass
from typing import Any, cast
from unittest.mock import patch

import pytest
import torch
import torch.nn as nn
from torch.nn import functional as F

from xtuner.v1.data_proto import SequenceContext
from xtuner.v1.model.core.backbone import MoE, MoEConfig, iter_moe_blocks, iter_moe_ffns
from xtuner.v1.model.core.base import BaseModel, TransformerConfig
from xtuner.v1.model.core.stack_hooks import StackHooks
from xtuner.v1.model.deepseek_v41.csa2.attention import CSA2Attention
from xtuner.v1.model.deepseek_v41.csa2.config import DEFAULT_ROPE_SCALING, CSA2Config
from xtuner.v1.model.deepseek_v41.csa2.sequence import CSA2Carry, CSA2StaticMeta
from xtuner.v1.model.deepseek_v41.decoder_layer import (
    DeepseekV41DecoderLayer,
    DeepseekV41StaticMeta,
    V41LayerCarry,
    build_v41_layer_components,
)
from xtuner.v1.model.deepseek_v41.engram import EngramConfig, EngramNgramHash
from xtuner.v1.model.deepseek_v41.router import (
    DeepseekV41Gate,
    DeepseekV41NoAuxRouter,
    DeepseekV41NoAuxRouterConfig,
)
from xtuner.v1.module.attention import MHAConfig
from xtuner.v1.module.decoder_layer import (
    BaseMoEDecoderLayer,
    DecoderLayerContract,
    LayerForwardOutput,
    MoEActFnConfig,
    MoEFFN,
)
from xtuner.v1.module.residual.hyper_connection import SinglePassHC, SinglePassHCConfig, hc_coefficients
from xtuner.v1.module.rms_norm import RMSNorm
from xtuner.v1.module.rope import RopeParametersConfig
from xtuner.v1.ops.act_fn import ClampedSwiGLUFP32Op
from xtuner.v1.utils.init_weight import default_init_weights


HIDDEN = 32
HC_MULT = 4
N_EXPERTS = 8
TOKEN_MAP = [i % 6 for i in range(64)]


def _attn_cfg(compressed=True, num_layers=2) -> CSA2Config:
    return CSA2Config(
        num_attention_heads=2,
        head_dim=8,
        qk_rope_head_dim=4,
        q_lora_rank=8,
        o_lora_rank=8,
        o_groups=1,
        sliding_window=8,
        rms_norm_eps=1e-5,
        rope_theta=10000.0,
        rope_scaling=RopeParametersConfig(**DEFAULT_ROPE_SCALING),
        compress_ratios=([2] * num_layers) if compressed else ([0] * num_layers),
        compress_rope_theta=160000.0,
        kv_source_layer_ids=[0] if compressed else [],
        index_source_layer_ids=[0] if compressed else [],
        index_n_heads=2,
        index_head_dim=8,
        index_topk=2,
        candidate_source_layer_id=-1,
        candidate_topk_blocks=2,
        candidate_block_size=2,
    )


def _engram_cfg(layer_ids=(0, 1)) -> EngramConfig:
    return EngramConfig(
        layer_ids=list(layer_ids),
        num_embeddings=[113, 253][: len(layer_ids)],
        max_ngram_size=4,
        vocab_size=11,
        n_heads=2,
        head_dim=4,
        pad_token_id=2,
        compressed_vocab_size=6,
        token_map=TOKEN_MAP,
    )


def _router_cfg(vision_bias=False, speed=0.0) -> DeepseekV41NoAuxRouterConfig:
    return DeepseekV41NoAuxRouterConfig(
        n_group=1,
        topk_group=1,
        scoring_func="sqrtsoftplus",
        norm_topk_prob=True,
        router_scaling_factor=1.5,
        router_bias_update_speed=speed,
        vision_bias=vision_bias,
    )


def _build_layer(
    layer_idx=0,
    *,
    compressed=True,
    engram=True,
    vision_bias=False,
    attn_cfg=None,
    initialize=True,
):
    from types import SimpleNamespace

    cfg = attn_cfg or _attn_cfg(compressed=compressed)
    model_cfg = SimpleNamespace(
        hidden_size=HIDDEN,
        intermediate_size=16,
        moe_intermediate_size=16,
        attention=cfg,
        hc=SinglePassHCConfig(hc_mult=HC_MULT),
        engram=_engram_cfg() if engram else None,
        router=_router_cfg(vision_bias=vision_bias),
        moe_act_fn_cfg=MoEActFnConfig(act_type="clamped_swiglu_fp32", clip_limit=10.0),
        swiglu_limit=10.0,
        rms_norm_eps=1e-5,
        rms_norm_type="default",
        num_experts_per_tok=2,
        n_routed_experts=N_EXPERTS,
        n_shared_experts=1,
        with_shared_expert_gate=False,
        hidden_act="silu",
        hidden_factor=1.0,
        mlp_bias=False,
        gate_bias=False,
        moe_bias=False,
        initializer_range=0.02,
        router_compute_dtype="float32",
        router_projection_block_size=0,
        dispatcher=None,
        float8_cfg=None,
        generate_config=None,
        rope_scaling_cfg=None,
    )
    components = build_v41_layer_components(
        model_cfg,
        layer_idx,
        engram_cfg=model_cfg.engram,
        layer_type="full_attention",
    )
    layer = DeepseekV41DecoderLayer(layer_idx, **components)
    if initialize:
        default_init_weights(layer)
    return layer


def _seq_and_hash(layer, seq_len=16, image_spans=(), device="cuda", seed=0):
    gen = torch.Generator(device="cpu").manual_seed(seed)
    ids = torch.randint(0, 64, (1, seq_len), generator=gen).to(device)
    ctx = SequenceContext.from_input_ids((ids,), device=device)
    im = torch.zeros(1, seq_len, dtype=torch.bool, device=device)
    for start, stop in image_spans:
        im[:, start:stop] = True
    state = None
    if layer.engram is not None:
        hash_mod = EngramNgramHash(_engram_cfg(), tuple(TOKEN_MAP)).to(device)
        hash_ids = hash_mod(ids, token_mask=ctx.mask & ~im, sequence_ids=None)
        state = CSA2StaticMeta(token_valid=ctx.mask, image_mask=im if image_spans else None, engram_hash_ids=hash_ids)
    elif image_spans:
        state = CSA2StaticMeta(image_mask=im)
    pos = (torch.zeros(1, seq_len, 4, device=device), torch.zeros(1, seq_len, 4, device=device))
    return ctx, pos, state, im


def _tiny_base_model(layer: DeepseekV41DecoderLayer) -> BaseModel:
    cfg = TransformerConfig(
        vocab_size=64,
        max_position_embeddings=64,
        eos_token_id=1,
        num_hidden_layers=1,
        hidden_size=HIDDEN,
        intermediate_size=64,
        rms_norm_eps=1e-5,
        hidden_act="silu",
        attention=MHAConfig(num_attention_heads=2, num_key_value_heads=2, head_dim=16, attn_impl="eager_attention"),
    )
    model = BaseModel(cfg)
    model.layers = nn.ModuleDict({"0": layer})
    return model


def _apply_cpu_moe_shims(monkeypatch: pytest.MonkeyPatch) -> None:
    """仅在 CPU 下替换系统内核边界的 permute/unpermute/group_gemm/histc 及未启用的 CUDA
    stream，项目模块全走真实路径。"""
    if torch.cuda.is_available():
        return

    orig_histc = torch.histc

    def _histc_cpu(input: torch.Tensor, bins: int = 100, min: float = 0, max: float = 0) -> torch.Tensor:
        if input.device.type == "cpu" and not input.is_floating_point():
            return torch.bincount(input.reshape(-1).long(), minlength=bins).to(torch.float32)[:bins]
        return orig_histc(input, bins=bins, min=min, max=max)

    monkeypatch.setattr(torch, "histc", _histc_cpu)
    # MoE.__init__ 无条件创建 offload_stream，但仅 activation/router offload 开启时才使用（本测试均关闭）
    monkeypatch.setattr(torch.cuda, "Stream", lambda *args, **kwargs: object())


def _device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


class _DSV41StackHooks(StackHooks[DeepseekV41StaticMeta, V41LayerCarry, int]):
    """测试用跨层 hooks：逐微批交接 pre_mix/csa2 carry，并按微批下发 dspark 捕获与 detach 开关。"""

    def __init__(self, init_metas: list[CSA2StaticMeta], capture: list[bool], detach: list[bool]) -> None:
        self.init_metas = init_metas
        self.capture = capture
        self.detach = detach
        self._next_mb = 0
        self.layer_outs: list[tuple[int, int, LayerForwardOutput]] = []

    def before_stack(
        self, hidden_states: torch.Tensor, seq_ctx: SequenceContext
    ) -> tuple[torch.Tensor, DeepseekV41StaticMeta, V41LayerCarry, int]:
        mb = self._next_mb
        self._next_mb += 1
        meta = DeepseekV41StaticMeta(
            self.init_metas[mb],
            None,
            dspark_capture_layers=frozenset({0, 1}) if self.capture[mb] else frozenset(),
            detach_dspark_target=self.detach[mb],
        )
        return hidden_states, meta, V41LayerCarry(), mb

    def on_layer_end(
        self,
        layer_idx: int,
        hidden_states: torch.Tensor,
        layer_out: LayerForwardOutput,
        static_meta: DeepseekV41StaticMeta | None,
        carry: V41LayerCarry | None,
        stack_acc: int | None = None,
    ) -> tuple[torch.Tensor, V41LayerCarry]:
        assert static_meta is not None and stack_acc is not None and isinstance(layer_out.next_carry, V41LayerCarry)
        self.layer_outs.append((layer_idx, stack_acc, layer_out))
        return hidden_states, layer_out.next_carry

    def after_stack(
        self,
        hidden_states: torch.Tensor,
        static_meta: DeepseekV41StaticMeta | None,
        carry: V41LayerCarry | None,
        stack_acc: int | None = None,
    ) -> torch.Tensor:
        return hidden_states


class TestDeepseekV41DecoderLayerStructure:
    """组合结构、初始化、精度声明、入参校验与单批 hook 作用域（纯 CPU）。"""

    def test_eight_slot_signature_and_state_dict_match(self):
        # 验证 DeepseekV41DecoderLayer 8 槽紧凑签名、helper 构造键一致且独立构造层与整模型第 0 层 state_dict 键完全一致
        from xtuner.v1.model.deepseek_v41 import DeepseekV41Config
        from xtuner.v1.module.router import NoAuxRouterConfig

        params = inspect.signature(DeepseekV41DecoderLayer.__init__).parameters
        assert list(params) == [
            "self",
            "layer_idx",
            "attention",
            "mlp",
            "attn_hc",
            "mlp_hc",
            "input_layernorm",
            "post_attention_layernorm",
            "engram",
            "layer_type",
            "hidden_factor",
        ]
        for name in (
            "attention",
            "mlp",
            "attn_hc",
            "mlp_hc",
            "input_layernorm",
            "post_attention_layernorm",
            "engram",
            "layer_type",
            "hidden_factor",
        ):
            assert params[name].kind is inspect.Parameter.KEYWORD_ONLY

        cfg_csa2 = CSA2Config(
            num_attention_heads=2,
            head_dim=8,
            qk_rope_head_dim=4,
            q_lora_rank=8,
            o_lora_rank=8,
            o_groups=1,
            sliding_window=4,
            rms_norm_eps=1e-20,
            rope_theta=10000.0,
            rope_scaling=RopeParametersConfig(**DEFAULT_ROPE_SCALING),
            compress_ratios=[0, 0, 0],
            compress_rope_theta=160000.0,
            kv_source_layer_ids=[],
            index_source_layer_ids=[],
            index_n_heads=2,
            index_head_dim=8,
            index_topk=2,
            candidate_source_layer_id=-1,
            candidate_topk_blocks=2,
            candidate_block_size=2,
        )
        cfg = DeepseekV41Config(
            vocab_size=64,
            max_position_embeddings=64,
            pad_token_id=0,
            eos_token_id=1,
            num_hidden_layers=2,
            hidden_size=16,
            intermediate_size=16,
            moe_intermediate_size=16,
            rms_norm_eps=1e-20,
            hidden_act="silu",
            swiglu_limit=10.0,
            attention=cfg_csa2,
            n_routed_experts=4,
            n_shared_experts=1,
            num_experts_per_tok=2,
            hidden_factor=1.0,
            router=NoAuxRouterConfig(
                n_group=1, topk_group=1, scoring_func="sqrtsoftplus", norm_topk_prob=True, router_scaling_factor=1.5
            ),
            engram=None,
            compile_cfg=False,
            mtp_config=None,
        )
        components = build_v41_layer_components(cfg, 0)
        assert set(components) == {
            "attention",
            "mlp",
            "attn_hc",
            "mlp_hc",
            "input_layernorm",
            "post_attention_layernorm",
            "engram",
            "layer_type",
            "hidden_factor",
        }
        layer = DeepseekV41DecoderLayer(0, **components)
        with patch("torch.cuda.Stream"), torch.device("meta"):
            model = cfg.build()
        model_layer_keys = {k.removeprefix("layers.0.") for k in model.state_dict() if k.startswith("layers.0.")}
        assert set(layer.state_dict().keys()) == model_layer_keys

    def test_decoder_and_dspark_fsdp_cast_forward_inputs_false(self):
        # 验证 DeepseekV41DecoderLayer 与 DSpark DeepseekV41MTPStage 显式声明 fsdp_cast_forward_inputs=False 保护 FP32 pre_mix
        from xtuner.v1.model.deepseek_v41.dspark import DeepseekV41MTPStage

        assert DeepseekV41DecoderLayer.fsdp_cast_forward_inputs is False
        assert DeepseekV41MTPStage.fsdp_cast_forward_inputs is False

    def test_composition_and_default_contract(self):
        # 验证层是 DecoderLayerContract 上的 nn.Module 组合，mlp/HC/attention 挂载位置、默认配置与 NamedTuple 契约符合约定
        layer = _build_layer(0)
        assert isinstance(layer, DecoderLayerContract) and isinstance(layer, BaseMoEDecoderLayer)
        assert layer.fsdp_cast_forward_inputs is False
        assert isinstance(layer.mlp, MoEFFN) and isinstance(layer.self_attn, CSA2Attention)
        assert isinstance(layer.attn_hc, SinglePassHC) and isinstance(layer.mlp_hc, SinglePassHC)
        assert isinstance(layer.input_layernorm, RMSNorm) and isinstance(layer.post_attention_layernorm, RMSNorm)
        assert isinstance(layer.mlp.gate, DeepseekV41Gate)
        assert isinstance(layer.mlp.gate.router, DeepseekV41NoAuxRouter)
        assert layer.gate is layer.mlp.gate and layer.experts is layer.mlp.experts
        assert layer.shared_experts is layer.mlp.shared_experts and layer.dispatcher is layer.mlp.dispatcher
        assert layer.mlp.router_weight_in_activation is True
        assert layer.mlp.experts.moe_act is not None and layer.mlp.experts.act_takes_router_weights is True
        assert issubclass(V41LayerCarry, tuple) and not is_dataclass(V41LayerCarry)
        assert not is_dataclass(DeepseekV41StaticMeta) and hasattr(DeepseekV41StaticMeta, "__slots__")
        assert V41LayerCarry._fields == ("pre_mix", "csa2", "engram_embeddings")
        assert LayerForwardOutput._fields == ("hidden_states", "router_results", "next_carry", "tap_feature")
        assert not hasattr(layer, "init_weights")
        assert "mlp.gate.weight" in layer.state_dict() and "gate.weight" not in layer.state_dict()

    def test_init_weights_and_precision_policy_discovery(self):
        # 验证 init_weights 经 BaseModel.init_weights 覆盖全部参数，且 PrecisionPolicy 自动收集 HC FP32 参数与门控 FP32 buffer
        layer = _build_layer(0, vision_bias=True, initialize=False)
        model = _tiny_base_model(layer)
        model.init_weights()  # BaseModel.init_weights 会对漏初始化参数抛 RuntimeError

        names = model.precision.param_names
        for site in ("attn_hc", "mlp_hc"):
            for p in ("fn", "base", "scale"):
                full = f"layers.0.{site}.{p}"
                assert full in names
                assert model.precision.save_dtype(full, torch.bfloat16, is_buffer=False) == torch.float32
        for buf in ("e_score_correction_bias", "e_score_correction_bias_vl"):
            full = f"layers.0.mlp.gate.router.{buf}"
            assert model.precision.keeps_buffer(full)
            assert model.precision.save_dtype(full, torch.bfloat16, is_buffer=True) == torch.float32
        assert layer.mlp.gate.router.e_score_correction_bias.abs().sum().item() == 0
        assert layer.mlp.gate.router.e_score_correction_bias_vl.abs().sum().item() == 0
        with torch.no_grad():
            layer.mlp.gate.router.e_score_correction_bias.fill_(1.0)
            layer.mlp.gate.router.e_score_correction_bias_vl.fill_(2.0)
        layer.mlp.gate.router.reset_router_buffers()
        assert layer.mlp.gate.router.e_score_correction_bias.abs().sum().item() == 0
        assert layer.mlp.gate.router.e_score_correction_bias_vl.abs().sum().item() == 0

    def test_child_init_weights_run_exactly_once(self):
        # 验证层不自带 init_weights，default_init_weights 与 BaseModel.init_weights 下每个直接子模块 init_weights 各执行一次
        layer = _build_layer(0, initialize=False)
        children = [
            (name, child) for name, child in layer.named_children() if callable(getattr(child, "init_weights", None))
        ]
        assert {name for name, _ in children} >= {
            "engram",
            "attn_hc",
            "mlp_hc",
            "input_layernorm",
            "post_attention_layernorm",
            "self_attn",
        }

        with ExitStack() as stack:
            spies = {
                name: stack.enter_context(patch.object(child, "init_weights", wraps=child.init_weights))
                for name, child in children
            }
            default_init_weights(layer)
        assert {name: spy.call_count for name, spy in spies.items() if spy.call_count != 1} == {}

        model = _tiny_base_model(layer)
        with ExitStack() as stack:
            spies = {
                name: stack.enter_context(patch.object(child, "init_weights", wraps=child.init_weights))
                for name, child in children
            }
            model.init_weights()
        assert {name: spy.call_count for name, spy in spies.items() if spy.call_count != 1} == {}

    def test_engram_missing_hash_rows_raises(self):
        # 验证 Engram 层在未提供 engram_hash_ids 时明确报 ValueError 而不是静默跳过
        layer = _build_layer(0, engram=True)
        ctx = SequenceContext.from_input_ids((torch.arange(16).view(1, 16),), device="cpu")
        pos = (torch.zeros(1, 16, 4), torch.zeros(1, 16, 4))
        x = torch.randn(1, 16, HC_MULT, HIDDEN)
        with pytest.raises(ValueError, match="Engram hash rows"):
            layer(x, seq_ctx=ctx, position_embeddings=pos, static_meta=None)
        with pytest.raises(ValueError, match="Engram hash rows"):
            layer(
                x,
                seq_ctx=ctx,
                position_embeddings=pos,
                static_meta=CSA2StaticMeta(token_valid=ctx.mask),
            )

    def test_forward_argument_type_and_length_guards(self):
        # 验证微批路径 seq_ctx/position_embeddings/static_meta/carry 类型与长度断言，单张量路径拒绝 list 参数
        layer = _build_layer(0, engram=False)
        ctx = SequenceContext.from_input_ids((torch.arange(16).view(1, 16),), device="cpu")
        pos = (torch.zeros(1, 16, 4), torch.zeros(1, 16, 4))
        x = torch.randn(1, 16, HC_MULT, HIDDEN)
        xs, ctxs, poss = [x, x], [ctx, ctx], [pos, pos]

        for bad_kwargs in (
            {"seq_ctx": [ctx]},
            {"seq_ctx": ctx},
            {"position_embeddings": [pos]},
            {"position_embeddings": pos},
            {"static_meta": [CSA2StaticMeta()]},
            {"carry": [V41LayerCarry()]},
        ):
            mb_kwargs: dict[str, Any] = {"seq_ctx": ctxs, "position_embeddings": poss, **bad_kwargs}
            with pytest.raises(AssertionError):
                layer(xs, **mb_kwargs)

        for bad_kwargs in (
            {"seq_ctx": ctxs},
            {"position_embeddings": poss},
            {"static_meta": [CSA2StaticMeta()]},
            {"carry": [V41LayerCarry()]},
        ):
            single_kwargs: dict[str, Any] = {"seq_ctx": ctx, "position_embeddings": pos, **bad_kwargs}
            with pytest.raises(AssertionError):
                layer(x, **single_kwargs)

    def test_single_batch_forward_hook_scope(self, monkeypatch: pytest.MonkeyPatch):
        # 验证单批内联 self.mlp(...) 下 self_attn forward hook 先于 mlp pre-hook 触发（mlp hook 不卷入 self_attn）
        _apply_cpu_moe_shims(monkeypatch)
        dev = _device()
        torch.manual_seed(0)
        layer = _build_layer(0, compressed=False, engram=False, initialize=False).to(device=dev, dtype=torch.bfloat16)
        default_init_weights(layer)
        ctx, pos, state, _ = _seq_and_hash(layer, device=dev)
        x = torch.randn(1, 16, HC_MULT, HIDDEN, device=dev, dtype=torch.bfloat16, requires_grad=True)

        hook_order: list[str] = []
        handles = [
            layer.self_attn.register_forward_hook(lambda m, args, out: hook_order.append("attn_done")),
            layer.mlp.register_forward_pre_hook(lambda m, args: hook_order.append("mlp_start")),
            layer.mlp.register_forward_hook(lambda m, args, out: hook_order.append("mlp_done")),
        ]
        try:
            out = layer(
                x,
                seq_ctx=ctx,
                position_embeddings=pos,
                static_meta=state,
            )
            assert isinstance(out, LayerForwardOutput)
            out.hidden_states.float().square().mean().backward()
        finally:
            for h in handles:
                h.remove()

        assert hook_order == ["attn_done", "mlp_start", "mlp_done"], hook_order
        assert layer.mlp.gate.weight.grad is not None


class TestDeepseekV41DecoderLayerForward:
    """单层/双层真实前反向、vision bias、参考数值路径与 MoE 骨架集成（CUDA 原生；CPU 仅替换系统内核与未使用的 CUDA
    stream）。"""

    def test_single_layer_forward_backward_and_dspark_capture(self, monkeypatch: pytest.MonkeyPatch):
        # 验证单层前反向：hidden_states/pre_mix 形状与精度正确，所有子模块与输入梯度非零，dspark 捕获可 detach
        _apply_cpu_moe_shims(monkeypatch)
        dev = _device()
        torch.manual_seed(0)
        layer = _build_layer(0, initialize=False).to(device=dev, dtype=torch.bfloat16)
        default_init_weights(layer)
        ctx, pos, state, _ = _seq_and_hash(layer, device=dev)
        x = torch.randn(1, 16, HC_MULT, HIDDEN, device=dev, dtype=torch.bfloat16, requires_grad=True)

        assert state is not None
        meta_det = DeepseekV41StaticMeta(state, None, dspark_capture_layers=frozenset({0}), detach_dspark_target=True)
        out = layer(
            x,
            seq_ctx=ctx,
            position_embeddings=pos,
            static_meta=meta_det,
        )
        assert isinstance(out, LayerForwardOutput) and isinstance(out.next_carry, V41LayerCarry)
        assert out.next_carry.engram_embeddings is None
        assert out.router_results is not None
        assert out.hidden_states.shape == (1, 16, HC_MULT, HIDDEN)
        assert out.next_carry.pre_mix is not None
        assert out.next_carry.pre_mix.dtype == torch.float32 and out.next_carry.pre_mix.shape == (1, 16, HC_MULT)
        assert isinstance(out.next_carry.csa2, CSA2Carry) and out.next_carry.csa2.compressed_kv is not None
        assert out.router_results["logits"].shape == (16, N_EXPERTS)
        assert out.router_results["topk_ids"].shape == (16, 2)
        assert out.tap_feature is not None and out.tap_feature.shape == (1, 16, HIDDEN)
        assert not out.tap_feature.requires_grad

        loss = out.hidden_states.float().square().mean() + out.next_carry.pre_mix.mean() * 0.01
        loss.backward()
        assert x.grad is not None and torch.isfinite(x.grad).all() and x.grad.abs().sum() > 0
        for prefix in (
            "engram.embed",
            "engram.wkv",
            "engram.q_weight",
            "self_attn",
            "attn_hc.fn",
            "attn_hc.base",
            "attn_hc.scale",
            "mlp_hc.fn",
            "mlp_hc.base",
            "mlp_hc.scale",
            "mlp.gate.weight",
            "mlp.experts.fused_w1w3",
            "mlp.experts.fused_w2",
            "mlp.shared_experts",
        ):
            grads = [p.grad for n, p in layer.named_parameters() if n.startswith(prefix) and p.grad is not None]
            assert grads and any(g.abs().sum() > 0 for g in grads), f"missing non-zero grad for {prefix}"

        meta_att = DeepseekV41StaticMeta(state, None, dspark_capture_layers=frozenset({0}), detach_dspark_target=False)
        # 传入预计算 engram_embeddings 时，本层消费完毕后 next_carry.engram_embeddings 必须立刻清空为 None
        assert layer.engram is not None and state.engram_hash_ids is not None
        pre_emb = layer.engram.embed(state.engram_hash_ids[:, :, layer.engram.layer_hash_index], dtype=x.dtype)
        out_att = layer(
            x.detach(),
            seq_ctx=ctx,
            position_embeddings=pos,
            static_meta=meta_att,
            carry=V41LayerCarry(engram_embeddings=pre_emb),
        )
        assert isinstance(out_att, LayerForwardOutput) and isinstance(out_att.next_carry, V41LayerCarry)
        assert out_att.next_carry.engram_embeddings is None
        assert out_att.tap_feature is not None and out_att.tap_feature.requires_grad
        out_none = layer(x.detach(), seq_ctx=ctx, position_embeddings=pos, static_meta=state)
        assert isinstance(out_none, LayerForwardOutput) and isinstance(out_none.next_carry, V41LayerCarry)
        assert out_none.tap_feature is None

    def test_two_layer_pre_mix_handoff_and_state_chain(self, monkeypatch: pytest.MonkeyPatch):
        # 验证两层 Full->Reuse 状态共享与 pre_mix 跨层交接，最终 loss 能回传到第 0 层 HC/Engram/专家
        _apply_cpu_moe_shims(monkeypatch)
        dev = _device()
        torch.manual_seed(2)
        l0 = _build_layer(0, initialize=False).to(device=dev, dtype=torch.bfloat16)
        l1 = _build_layer(1, initialize=False).to(device=dev, dtype=torch.bfloat16)
        default_init_weights(l0)
        default_init_weights(l1)
        ctx, pos, state, _ = _seq_and_hash(l0, device=dev)
        x = torch.randn(1, 16, HC_MULT, HIDDEN, device=dev, dtype=torch.bfloat16, requires_grad=True)

        o0 = l0(x, seq_ctx=ctx, position_embeddings=pos, static_meta=state)
        assert isinstance(o0, LayerForwardOutput) and isinstance(o0.next_carry, V41LayerCarry)
        o1 = l1(
            o0.hidden_states,
            seq_ctx=ctx,
            position_embeddings=pos,
            static_meta=state,
            carry=o0.next_carry,
        )
        assert isinstance(o1, LayerForwardOutput) and isinstance(o1.next_carry, V41LayerCarry)
        # 第 1 层为纯 Reuse 层：主 KV 与选择按身份复用第 0 层结果
        assert o1.next_carry.csa2.compressed_kv is o0.next_carry.csa2.compressed_kv
        assert o1.next_carry.csa2.topk_indices is o0.next_carry.csa2.topk_indices
        assert o0.next_carry.csa2.compressed_kv is not None

        o1_default = l1(
            o0.hidden_states.detach(),
            seq_ctx=ctx,
            position_embeddings=pos,
            static_meta=state,
            carry=V41LayerCarry(pre_mix=None, csa2=o0.next_carry.csa2),
        )
        assert isinstance(o1_default, LayerForwardOutput)
        assert not torch.allclose(o1.hidden_states, o1_default.hidden_states, atol=1e-3)

        assert o1.next_carry.pre_mix is not None
        (o1.hidden_states.float().square().mean() + o1.next_carry.pre_mix.mean() * 0.01).backward()
        for l in (l0, l1):
            assert l.attn_hc.fn.grad is not None and l.attn_hc.fn.grad.abs().sum() > 0
            assert l.mlp_hc.fn.grad is not None and l.mlp_hc.fn.grad.abs().sum() > 0
            assert (
                l.mlp.experts.fused_w2.weight.grad is not None and l.mlp.experts.fused_w2.weight.grad.abs().sum() > 0
            )
        assert l0.engram is not None and l0.engram.embed.weight.grad is not None
        assert l0.engram.embed.weight.grad.abs().sum() > 0

    def test_vision_bias_engram_mask_and_router_bias(self, monkeypatch: pytest.MonkeyPatch):
        # 验证图像 token 的 Engram 门控在 layer 内被屏蔽，且 router 用 e_score_correction_bias_vl 为图像 token 选专家
        _apply_cpu_moe_shims(monkeypatch)
        dev = _device()
        torch.manual_seed(4)
        layer = _build_layer(0, vision_bias=True, initialize=False).to(device=dev, dtype=torch.bfloat16)
        default_init_weights(layer)
        ctx, pos, state, im = _seq_and_hash(layer, image_spans=((4, 8),), device=dev)
        assert state is not None and state.engram_hash_ids is not None
        x = torch.randn(1, 16, HC_MULT, HIDDEN, device=dev, dtype=torch.bfloat16)

        router = layer.mlp.gate.router
        assert isinstance(router, DeepseekV41NoAuxRouter)
        with torch.no_grad():
            router.e_score_correction_bias.zero_()
            router.e_score_correction_bias_vl.zero_()

        # pre_mix=None 时进入 input_layernorm 的是塌缩后的 stream 0；在 router 偏置全相同时隔离 Engram 门控效果
        captured = []

        def _capture(mod, args):
            captured.append(args[0].detach())

        handle = layer.input_layernorm.register_forward_pre_hook(_capture)
        try:
            layer(x, seq_ctx=ctx, position_embeddings=pos, static_meta=state)
            st_open = CSA2StaticMeta(
                token_valid=state.token_valid, image_mask=None, engram_hash_ids=state.engram_hash_ids
            )
            layer(x, seq_ctx=ctx, position_embeddings=pos, static_meta=st_open)
        finally:
            handle.remove()

        assert not torch.allclose(captured[0][:, 4:8], captured[1][:, 4:8], atol=1e-4)
        torch.testing.assert_close(captured[0][:, :4], captured[1][:, :4], rtol=0, atol=0)

        with torch.no_grad():
            bias_vl = torch.full((N_EXPERTS,), -10.0, device=dev)
            bias_vl[6] = 10.0
            bias_vl[7] = 9.0
            router.e_score_correction_bias_vl.copy_(bias_vl)
        out_vl = layer(x, seq_ctx=ctx, position_embeddings=pos, static_meta=state)
        assert isinstance(out_vl, LayerForwardOutput) and out_vl.router_results is not None
        topk = out_vl.router_results["topk_ids"]
        assert set(topk[4:8].flatten().tolist()) == {6, 7}
        assert set(topk[:4].flatten().tolist()) != {6, 7}
        assert im[:, 4:8].all() and not im[:, :4].any()

    def test_hf_oracle_matches_explicit_math(self, monkeypatch: pytest.MonkeyPatch):
        # 验证 XTUNER_HF_IMPL=true 与显式 FP32 公式及纯 torch 专家循环一致，并走通路由激活反向
        monkeypatch.setenv("XTUNER_HF_IMPL", "true")
        _apply_cpu_moe_shims(monkeypatch)
        dev = _device()
        torch.manual_seed(9)
        layer = _build_layer(0, vision_bias=True, initialize=False).to(device=dev, dtype=torch.bfloat16)
        default_init_weights(layer)
        ctx, pos, state, _ = _seq_and_hash(layer, image_spans=((2, 5),), device=dev)
        x = torch.randn(1, 16, HC_MULT, HIDDEN, device=dev, dtype=torch.bfloat16, requires_grad=True)

        def _oracle_rms_norm(tensor: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
            xf = tensor.float()
            normed = xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps)
            return (weight.float() * normed).to(tensor.dtype)

        def _oracle_hc_post(
            delta: torch.Tensor, residual: torch.Tensor, post: torch.Tensor, comb: torch.Tensor
        ) -> torch.Tensor:
            mixed = (comb.float().unsqueeze(-1) * residual.float().unsqueeze(-2)).sum(dim=-3)
            return (post.float().unsqueeze(-1) * delta.float().unsqueeze(-2) + mixed).to(residual.dtype)

        out = layer(x, seq_ctx=ctx, position_embeddings=pos, static_meta=state)
        assert isinstance(out, LayerForwardOutput) and isinstance(out.next_carry, V41LayerCarry)
        assert out.router_results is not None
        out.hidden_states.float().square().mean().backward()
        assert layer.mlp.experts.fused_w1w3.weight.grad is not None
        assert torch.isfinite(layer.mlp.experts.fused_w1w3.weight.grad).all()

        with torch.no_grad():
            assert layer.engram is not None and state is not None and state.engram_hash_ids is not None
            assert state.image_mask is not None
            streams0 = layer.engram(
                x,
                state.engram_hash_ids[:, :, layer.engram.layer_hash_index],
                token_mask=ctx.mask & ~state.image_mask,
            )
            hc = layer.hc_cfg
            attn_mix = hc_coefficients(
                streams0,
                layer.attn_hc.fn,
                layer.attn_hc.scale,
                layer.attn_hc.base,
                hc_mult=hc.hc_mult,
                norm_eps=layer.attn_hc.norm_eps,
                iters=hc.hc_sinkhorn_iters,
                eps=hc.hc_eps,
                projection_block_size=hc.projection_block_size,
            )
            pre0 = torch.zeros(1, 16, HC_MULT, device=dev, dtype=torch.float32)
            pre0[..., 0] = 1.0
            collapsed = (pre0.unsqueeze(-1) * streams0.float()).sum(2).to(streams0.dtype)
            q_in = _oracle_rms_norm(collapsed, layer.input_layernorm.weight, layer.input_layernorm.variance_epsilon)
            attn_res = layer.self_attn(q_in, position_embeddings=pos, seq_ctx=ctx, static_meta=state, carry=None)
            streams1 = _oracle_hc_post(attn_res.projected_output, streams0, attn_mix.post, attn_mix.comb)
            ffn_mix = hc_coefficients(
                streams1,
                layer.mlp_hc.fn,
                layer.mlp_hc.scale,
                layer.mlp_hc.base,
                hc_mult=hc.hc_mult,
                norm_eps=layer.mlp_hc.norm_eps,
                iters=hc.hc_sinkhorn_iters,
                eps=hc.hc_eps,
                projection_block_size=hc.projection_block_size,
            )
            moe_in = _oracle_rms_norm(
                (attn_mix.pre.unsqueeze(-1) * streams1.float()).sum(2).to(streams1.dtype),
                layer.post_attention_layernorm.weight,
                layer.post_attention_layernorm.variance_epsilon,
            )
            rr = layer.mlp.gate(moe_in, None, image_mask=state.image_mask)

            experts = layer.mlp.experts
            inter, hid = experts.intermediate_size, experts.hidden_size
            flat_in = moe_in.reshape(-1, HIDDEN)
            topk_ids, topk_w = rr["topk_ids"], rr["topk_weights"]
            routed_ref = torch.zeros(flat_in.shape, dtype=torch.float32, device=dev)
            for e in range(N_EXPERTS):
                tok_idx, slot = (topk_ids == e).nonzero(as_tuple=True)
                if tok_idx.numel() == 0:
                    continue
                w13 = experts.fused_w1w3.weight[e * 2 * inter : (e + 1) * 2 * inter]
                w2 = experts.fused_w2.weight[e * hid : (e + 1) * hid]
                gate_up = F.linear(flat_in[tok_idx], w13)
                act = ClampedSwiGLUFP32Op(limit=10.0)(gate_up, split_dim=-1, router_weights=topk_w[tok_idx, slot])
                routed_ref.index_add_(0, tok_idx, F.linear(act, w2).float())
            routed_ref = routed_ref.to(moe_in.dtype).view_as(moe_in)

            (mlp_routed, _), _ = layer.mlp(moe_in, ctx, return_split=True, image_mask=state.image_mask)
            torch.testing.assert_close(mlp_routed.float(), routed_ref.float(), rtol=2e-2, atol=2e-2)
            torch.testing.assert_close(out.next_carry.pre_mix, ffn_mix.pre, rtol=1e-5, atol=1e-6)
            assert torch.equal(out.router_results["topk_ids"], topk_ids)

    def test_domino_list_input_forward_and_backward(self, monkeypatch: pytest.MonkeyPatch):
        # 验证 list[Tensor] 微批输入返回 list[LayerForwardOutput]、逐微批 static_meta 捕获开关正确且数值与逐批一致
        _apply_cpu_moe_shims(monkeypatch)
        dev = _device()
        torch.manual_seed(11)
        layer = _build_layer(0, compressed=False, engram=False, initialize=False).to(device=dev, dtype=torch.bfloat16)
        default_init_weights(layer)
        ctx0, pos, _, _ = _seq_and_hash(layer, seed=1, device=dev)
        ids1 = cast(torch.LongTensor, torch.randint(0, 64, (1, 16), device=dev))
        ctx1 = SequenceContext.from_input_ids((ids1,), device=dev)
        x0 = torch.randn(1, 16, HC_MULT, HIDDEN, device=dev, dtype=torch.bfloat16, requires_grad=True)
        x1 = torch.randn(1, 16, HC_MULT, HIDDEN, device=dev, dtype=torch.bfloat16, requires_grad=True)

        outs = layer(
            [x0, x1],
            seq_ctx=[ctx0, ctx1],
            position_embeddings=[pos, pos],
            static_meta=[
                DeepseekV41StaticMeta(
                    CSA2StaticMeta(), None, dspark_capture_layers=frozenset(), detach_dspark_target=True
                ),
                DeepseekV41StaticMeta(
                    CSA2StaticMeta(), None, dspark_capture_layers=frozenset({0}), detach_dspark_target=False
                ),
            ],
        )
        assert isinstance(outs, list) and len(outs) == 2 and all(isinstance(o, LayerForwardOutput) for o in outs)
        assert all(isinstance(o.next_carry, V41LayerCarry) for o in outs)
        assert outs[0].tap_feature is None
        assert isinstance(outs[1].tap_feature, torch.Tensor)
        assert outs[1].tap_feature.requires_grad
        for i in (0, 1):
            assert outs[i].hidden_states.shape == (1, 16, HC_MULT, HIDDEN)
            assert outs[i].router_results is not None
            assert outs[i].next_carry.pre_mix.dtype == torch.float32
            assert isinstance(outs[i].next_carry.csa2, CSA2Carry)
        (outs[0].hidden_states.float().square().mean() + outs[1].hidden_states.float().square().mean()).backward()
        assert layer.mlp.gate.weight.grad is not None and layer.mlp.gate.weight.grad.abs().sum() > 0
        assert layer.attn_hc.fn.grad is not None and layer.attn_hc.fn.grad.abs().sum() > 0

        outs_ff = layer([x0.detach(), x1.detach()], seq_ctx=[ctx0, ctx1], position_embeddings=[pos, pos])
        assert isinstance(outs_ff, list)
        assert [o.tap_feature for o in outs_ff] == [None, None]

        with torch.no_grad():
            s0_out = layer(x0.detach(), seq_ctx=ctx0, position_embeddings=pos)
            s1_out = layer(x1.detach(), seq_ctx=ctx1, position_embeddings=pos)
        assert isinstance(s0_out, LayerForwardOutput) and isinstance(s1_out, LayerForwardOutput)
        torch.testing.assert_close(
            outs_ff[0].hidden_states.float(), s0_out.hidden_states.float(), rtol=5e-2, atol=5e-2
        )
        torch.testing.assert_close(
            outs_ff[1].hidden_states.float(), s1_out.hidden_states.float(), rtol=5e-2, atol=5e-2
        )

    def test_micro_batch_decoder_stack_integration(self, monkeypatch: pytest.MonkeyPatch):
        # 验证真实 MoE._micro_batch_decoder_stack 消费 list[LayerForwardOutput]，逐微批捕获与跨层 pre_mix/csa2 carry 交接正确
        _apply_cpu_moe_shims(monkeypatch)
        dev = _device()
        torch.manual_seed(21)
        moe_cfg = MoEConfig(
            vocab_size=64,
            max_position_embeddings=64,
            pad_token_id=0,
            eos_token_id=1,
            num_hidden_layers=2,
            hidden_size=HIDDEN,
            intermediate_size=64,
            moe_intermediate_size=16,
            rms_norm_eps=1e-5,
            hidden_act="silu",
            attention=MHAConfig(
                num_attention_heads=2, num_key_value_heads=2, head_dim=16, attn_impl="eager_attention"
            ),
            n_routed_experts=N_EXPERTS,
            n_shared_experts=1,
            num_experts_per_tok=2,
            first_k_dense_replace=0,
            router=_router_cfg(False),
            balancing_loss_cfg=None,
            compile_cfg=False,
            mtp_config=None,
        )
        model = MoE(moe_cfg).to(device=dev, dtype=torch.bfloat16)
        l0 = _build_layer(0, compressed=True, engram=False, initialize=False).to(device=dev, dtype=torch.bfloat16)
        l1 = _build_layer(1, compressed=True, engram=False, initialize=False).to(device=dev, dtype=torch.bfloat16)
        default_init_weights(l0)
        default_init_weights(l1)
        model.layers = nn.ModuleDict({"0": l0, "1": l1})

        ctx0, pos, _, _ = _seq_and_hash(l0, seed=3, device=dev)
        ids1 = cast(torch.LongTensor, torch.randint(0, 64, (1, 16), device=dev))
        ctx1 = SequenceContext.from_input_ids((ids1,), device=dev)
        x0 = torch.randn(1, 16, HC_MULT, HIDDEN, device=dev, dtype=torch.bfloat16, requires_grad=True)
        x1 = torch.randn(1, 16, HC_MULT, HIDDEN, device=dev, dtype=torch.bfloat16, requires_grad=True)
        st_init = [CSA2StaticMeta(token_valid=ctx0.mask), CSA2StaticMeta(token_valid=ctx1.mask)]

        refs = []
        with torch.no_grad():
            for x, ctx, st in ((x0, ctx0, st_init[0]), (x1, ctx1, st_init[1])):
                o0 = l0(x, seq_ctx=ctx, position_embeddings=pos, static_meta=st)
                assert isinstance(o0, LayerForwardOutput) and isinstance(o0.next_carry, V41LayerCarry)
                o1 = l1(
                    o0.hidden_states,
                    seq_ctx=ctx,
                    position_embeddings=pos,
                    static_meta=st,
                    carry=o0.next_carry,
                )
                assert isinstance(o1, LayerForwardOutput)
                refs.append(o1.hidden_states)

        for capture, detach in (([False, False], [True, True]), ([False, True], [True, False])):
            hooks = _DSV41StackHooks(list(st_init), capture, detach)
            model.stack_hooks = hooks
            router_logits_list: list[dict[str, torch.Tensor]] = [{}, {}]
            out, _, _, _ = model._micro_batch_decoder_stack(
                hidden_states_list=[x0, x1],
                position_embeddings_list=[pos, pos],
                seq_ctx_list=[ctx0, ctx1],
                router_logits_list=router_logits_list,
                keep_router=True,
                balancing_ctx=None,
                z_ctx=None,
                nonpad_indices=torch.arange(32, device=dev),
                non_pad_token=32,
                num_tokens_global=None,
                z_world_size=1,
            )
            assert len(out) == 2 and set(router_logits_list[0]) == {"layer0", "layer1"}
            for mb in (0, 1):
                torch.testing.assert_close(out[mb].float(), refs[mb].float(), rtol=1e-4, atol=1e-5)
            x_by_mb = [x0, x1]
            assert len(hooks.layer_outs) == 4
            for lidx, mb, lo in hooks.layer_outs:
                assert isinstance(lo.next_carry, V41LayerCarry)
                assert isinstance(lo.next_carry.pre_mix, torch.Tensor)
                assert isinstance(lo.next_carry.csa2, CSA2Carry)
                if capture[mb]:
                    assert isinstance(lo.tap_feature, torch.Tensor)
                    assert lo.tap_feature.requires_grad is (not detach[mb])
                    if lidx == 0:
                        torch.testing.assert_close(
                            lo.tap_feature.float(),
                            x_by_mb[mb].mean(dim=-2).float(),
                            rtol=0,
                            atol=0,
                        )
                else:
                    assert lo.tap_feature is None

    def test_moe_backbone_helpers_find_layer_mlp(self, monkeypatch: pytest.MonkeyPatch):
        # 验证真实 MoE 骨架的 iter_moe_ffns/blocks、freeze_routers、update_bias 都能定位并作用于 layer.mlp
        _apply_cpu_moe_shims(monkeypatch)
        moe_cfg = MoEConfig(
            vocab_size=64,
            max_position_embeddings=64,
            pad_token_id=0,
            eos_token_id=1,
            num_hidden_layers=2,
            hidden_size=HIDDEN,
            intermediate_size=64,
            moe_intermediate_size=16,
            rms_norm_eps=1e-5,
            hidden_act="silu",
            attention=MHAConfig(
                num_attention_heads=2, num_key_value_heads=2, head_dim=16, attn_impl="eager_attention"
            ),
            n_routed_experts=N_EXPERTS,
            n_shared_experts=1,
            num_experts_per_tok=2,
            first_k_dense_replace=1,
            router=_router_cfg(False, speed=0.25),
            balancing_loss_cfg=None,
            compile_cfg=False,
            mtp_config=None,
            freeze_routers=False,
        )
        model = MoE(moe_cfg)
        layer = _build_layer(1, compressed=False, engram=False, vision_bias=True)
        model.layers["1"] = layer

        ffns = dict(iter_moe_ffns(model))
        blocks = dict(iter_moe_blocks(model))
        assert "layers.1.mlp" in ffns and ffns["layers.1.mlp"] is layer.mlp
        assert "layers.1.mlp.experts" in blocks and blocks["layers.1.mlp.experts"] is layer.mlp.experts
        assert dict(model.iter_moe_ffns())["layers.1.mlp"] is layer.mlp
        assert dict(model.iter_moe_blocks())["layers.1.mlp.experts"] is layer.mlp.experts

        model.freeze_routers(True)
        assert not layer.mlp.gate.weight.requires_grad and not layer.mlp.gate.training
        model.freeze_routers(False)
        assert layer.mlp.gate.weight.requires_grad

        bias_dev = layer.mlp.gate.router.e_score_correction_bias.device
        counts = torch.ones((1, N_EXPERTS), dtype=torch.float32, device=bias_dev)
        expected = torch.ones((1, N_EXPERTS), dtype=torch.float32, device=bias_dev)
        counts[0, 0] = 10.0
        vl_before = layer.mlp.gate.router.e_score_correction_bias_vl.detach().clone()
        model.update_bias(counts, expected)
        bias = layer.mlp.gate.router.e_score_correction_bias
        torch.testing.assert_close(bias[0], torch.tensor(-0.25, device=bias_dev), rtol=1e-6, atol=1e-6)
        torch.testing.assert_close(bias[1:], torch.zeros(N_EXPERTS - 1, device=bias_dev), rtol=0, atol=1e-7)
        assert torch.equal(layer.mlp.gate.router.e_score_correction_bias_vl, vl_before)
