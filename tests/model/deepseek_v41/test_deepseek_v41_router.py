# Copyright (c) OpenMMLab. All rights reserved.
"""DeepSeek-V4.1 模型私有路由器与门控公开行为测试。

TestDeepseekV41Router:
  - test_vision_bias_separates_text_and_image_choice: vision_bias 下图像/文本用各自偏置选专家但权重不含偏置
  - test_text_only_matches_base_router_and_vision_mask_off: 无 image_mask 或全 False 时与共享 NoAuxRouter 一致
  - test_vision_bias_buffer_discovery_and_group_guard: fp32_buffer_names 声明、PrecisionPolicy 发现与分组限制
  - test_grouped_router_without_vision_bias_builds_and_runs: use_grouped_router=True 且 vision_bias=False 时剥离 vision_bias 正常构建并前向
  - test_forward_uses_cached_router_debug_without_getenv: DeepseekV41NoAuxRouter.forward 复用构造期缓存的 _router_debug 不再热路径读 env
TestDeepseekV41Gate:
  - test_gate_projection_block_size_parity: gate 的 FP32 分块投影与单次 projection_block_size 覆盖数值一致
  - test_gate_grouped_router_without_vision_bias_and_image_mask_guard: DeepseekV41Gate 分组路由无 vision_bias 可前向且 image_mask 抛 NotImplementedError
  - test_gate_plugs_into_moeffn_route_and_forward: DeepseekV41Gate 通过 gate_override 接入 MoEFFN，return_split 与 combined 模式逐位一致且前反向正确
"""

from typing import cast

import pytest
import torch

from xtuner.v1.data_proto import SequenceContext
from xtuner.v1.model.core.base import BaseModel, TransformerConfig
from xtuner.v1.model.deepseek_v41.router import (
    DeepseekV41Gate,
    DeepseekV41NoAuxRouter,
    DeepseekV41NoAuxRouterConfig,
)
from xtuner.v1.module.attention import MHAConfig
from xtuner.v1.module.decoder_layer.moe_components import MoEActFnConfig
from xtuner.v1.module.decoder_layer.moe_ffn import MoEFFN, MoEFFNConfig
from xtuner.v1.module.router.noaux_router import NoAuxGroupedRouter, NoAuxRouterConfig
from xtuner.v1.ops.fp32_linear import fp32_linear


def _apply_cpu_moe_shims(monkeypatch: pytest.MonkeyPatch) -> None:
    """仅在 CPU 下替换系统内核边界的
    permute/unpermute/group_gemm/histc，MoEFFN/NaiveDispatcher/MoEBlock
    走真实路径。"""
    if torch.cuda.is_available():
        return

    orig_histc = torch.histc

    def _histc_cpu(input: torch.Tensor, bins: int = 100, min: float = 0, max: float = 0) -> torch.Tensor:
        if input.device.type == "cpu" and not input.is_floating_point():
            return torch.bincount(input.reshape(-1).long(), minlength=bins).to(torch.float32)[:bins]
        return orig_histc(input, bins=bins, min=min, max=max)

    monkeypatch.setattr(torch, "histc", _histc_cpu)


def _router_cfg(vision_bias=True, **overrides):
    values = dict(
        n_group=1,
        topk_group=1,
        scoring_func="sqrtsoftplus",
        router_scaling_factor=1.5,
        norm_topk_prob=True,
        router_bias_update_speed=0.0,
        vision_bias=vision_bias,
    )
    values.update(overrides)
    return DeepseekV41NoAuxRouterConfig(**values)


class TestDeepseekV41Router:
    """DeepseekV41NoAuxRouter 的图像偏置数学与 FP32 buffer 契约。"""

    def test_vision_bias_separates_text_and_image_choice(self):
        # 验证文本 token 用 e_score_correction_bias 选专家、图像 token 用 e_score_correction_bias_vl 选专家，权重只来自 scores
        router = _router_cfg(vision_bias=True).build(n_routed_experts=4, num_experts_per_tok=2).cpu()
        assert isinstance(router, DeepseekV41NoAuxRouter)
        with torch.no_grad():
            router.e_score_correction_bias.copy_(torch.tensor([0.0, 5.0, 0.0, 0.0]))
            router.e_score_correction_bias_vl.copy_(torch.tensor([0.0, 0.0, 5.0, 0.0]))

        logits = torch.tensor([[1.0, -2.0, -1.0, -3.0], [1.0, -1.0, -2.0, -3.0]])
        image_mask = torch.tensor([False, True])
        out = router(logits, image_mask=image_mask)
        scores = torch.sqrt(torch.nn.functional.softplus(logits))
        assert out["topk_ids"][0].tolist() == [1, 0]
        assert out["topk_ids"][1].tolist() == [2, 0]

        expected_w0 = scores[0].gather(0, out["topk_ids"][0])
        expected_w0 = expected_w0 / expected_w0.sum() * 1.5
        torch.testing.assert_close(out["topk_weights"][0], expected_w0, rtol=1e-6, atol=1e-6)
        assert torch.allclose(out["router_weights"].sum(dim=-1), torch.ones(2), atol=1e-6)

    def test_text_only_matches_base_router_and_vision_mask_off(self):
        # 验证不传 image_mask 时直接复用基类逻辑（与全 False image_mask 结果一致），vision_bias=False 拒绝 image_mask
        torch.manual_seed(0)
        logits = torch.randn(7, 4)
        vl_router = _router_cfg(vision_bias=True).build(n_routed_experts=4, num_experts_per_tok=2).cpu()
        assert isinstance(vl_router, DeepseekV41NoAuxRouter)
        vl_router.init_weights()
        text_only = vl_router(logits)
        all_text = vl_router(logits, image_mask=torch.zeros(7, dtype=torch.bool))
        for key in ("topk_ids", "topk_weights", "router_weights"):
            assert torch.equal(text_only[key], all_text[key])

        no_vl = _router_cfg(vision_bias=False).build(n_routed_experts=4, num_experts_per_tok=2).cpu()
        assert isinstance(no_vl, DeepseekV41NoAuxRouter)
        no_vl.init_weights()
        assert torch.equal(no_vl(logits)["topk_ids"], text_only["topk_ids"])
        with pytest.raises(ValueError, match="vision_bias=True"):
            no_vl(logits, image_mask=torch.ones(7, dtype=torch.bool))

    def test_vision_bias_buffer_discovery_and_group_guard(self):
        # 验证 fp32_buffer_names 元组与 PrecisionPolicy 对两个 FP32 buffer 的递归发现和存盘 dtype 保护
        vl_router = _router_cfg(vision_bias=True).build(n_routed_experts=4, num_experts_per_tok=2).cpu()
        assert vl_router.fp32_buffer_names == ("e_score_correction_bias", "e_score_correction_bias_vl")
        no_vl = _router_cfg(vision_bias=False).build(n_routed_experts=4, num_experts_per_tok=2).cpu()
        assert no_vl.fp32_buffer_names == ("e_score_correction_bias",)
        assert not hasattr(no_vl, "e_score_correction_bias_vl")

        cfg = TransformerConfig(
            vocab_size=32,
            max_position_embeddings=32,
            eos_token_id=1,
            num_hidden_layers=1,
            hidden_size=16,
            intermediate_size=32,
            rms_norm_eps=1e-5,
            hidden_act="silu",
            attention=MHAConfig(num_attention_heads=2, num_key_value_heads=2, head_dim=8, attn_impl="eager_attention"),
        )
        model = BaseModel(cfg)
        model.gate = DeepseekV41Gate(
            hidden_size=16, n_routed_experts=4, num_experts_per_tok=2, router_config=_router_cfg(True)
        ).cpu()
        model.sync_precision()
        assert model.precision.keeps_buffer("gate.router.e_score_correction_bias")
        assert model.precision.keeps_buffer("gate.router.e_score_correction_bias_vl")
        assert model.precision.save_dtype(
            "gate.router.e_score_correction_bias_vl", torch.bfloat16, is_buffer=True
        ) == (torch.float32)

        with pytest.raises(NotImplementedError, match="without groups"):
            _router_cfg(True, use_grouped_router=True, router_n_groups=2).build(8, 2)

    def test_grouped_router_without_vision_bias_builds_and_runs(self):
        # 验证 use_grouped_router=True 且 vision_bias=False 时剥离 vision_bias，成功构造并前向 NoAuxGroupedRouter
        cfg = _router_cfg(vision_bias=False, use_grouped_router=True, router_n_groups=2, n_group=1, topk_group=1)
        router = cfg.build(n_routed_experts=16, num_experts_per_tok=8).cpu()
        assert isinstance(router, NoAuxGroupedRouter)
        router.e_score_correction_bias.zero_()
        out = router(torch.randn(6, 16))
        assert out["topk_ids"].shape == (6, 8) and out["topk_weights"].shape == (6, 8)
        assert torch.isfinite(out["topk_weights"]).all()

    def test_forward_uses_cached_router_debug_without_getenv(self, monkeypatch: pytest.MonkeyPatch):
        # 回归 F10.2：DeepseekV41NoAuxRouter 在构造期继承缓存 _router_debug，forward 热路径不调用 os.getenv。
        monkeypatch.delenv("XTUNER_ROUTER_DEBUG", raising=False)
        router = _router_cfg(vision_bias=True).build(n_routed_experts=4, num_experts_per_tok=2).cpu()
        assert isinstance(router, DeepseekV41NoAuxRouter)
        router.init_weights()
        logits = torch.randn(4, 4)
        image_mask = torch.tensor([False, True, False, True])
        monkeypatch.setattr(
            "os.getenv", lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("hot-path os.getenv"))
        )
        out = router(logits, image_mask=image_mask)
        assert out["topk_ids"].shape == (4, 2) and torch.isfinite(out["topk_weights"]).all()


class TestDeepseekV41Gate:
    """DeepseekV41Gate 的投影分块与 MoEFFN 插接行为。"""

    def test_gate_projection_block_size_parity(self):
        # 验证 DeepseekV41Gate 默认分块与调用期 projection_block_size 覆盖产生一致的分块 GEMM 结果
        torch.manual_seed(3)
        gate = DeepseekV41Gate(
            hidden_size=16,
            n_routed_experts=8,
            num_experts_per_tok=2,
            router_config=NoAuxRouterConfig(
                n_group=1,
                topk_group=1,
                scoring_func="sqrtsoftplus",
                router_scaling_factor=1.0,
                norm_topk_prob=True,
            ),
            vision_bias=True,
            router_projection_block_size=64,
        ).cpu()
        gate.init_weights()
        x = torch.randn(1, 131, 16)
        im = torch.zeros(1, 131, dtype=torch.bool)
        im[:, ::3] = True

        blocked = gate(x, image_mask=im)
        plain = gate(x, image_mask=im, projection_block_size=0)
        assert blocked["topk_ids"].shape == (131, 2)
        assert torch.isfinite(plain["logits"]).all()
        torch.testing.assert_close(blocked["logits"], plain["logits"], rtol=2e-5, atol=2e-5)

        # 固定 64 行分块下，同一批 token 无论整行投影还是截取一段投影，logits 逐位一致
        stretch = gate(x[:, 40:100], image_mask=im[:, 40:100])
        torch.testing.assert_close(stretch["logits"], blocked["logits"][40:100], rtol=0, atol=0)
        ref_logits = fp32_linear(x[0], gate.weight, None, block_size=0)
        torch.testing.assert_close(plain["logits"], ref_logits, rtol=2e-5, atol=2e-5)

    def test_gate_grouped_router_without_vision_bias_and_image_mask_guard(self):
        # 验证 DeepseekV41Gate 在分组路由 vision_bias=False 下正常构建与文本前向，传 image_mask 抛 NotImplementedError
        configs = [
            _router_cfg(vision_bias=False, use_grouped_router=True, router_n_groups=2),
            NoAuxRouterConfig(
                n_group=1,
                topk_group=1,
                scoring_func="sqrtsoftplus",
                router_scaling_factor=1.5,
                norm_topk_prob=True,
                use_grouped_router=True,
                router_n_groups=2,
            ),
        ]
        for cfg in configs:
            gate = DeepseekV41Gate(
                hidden_size=16,
                n_routed_experts=16,
                num_experts_per_tok=8,
                router_config=cfg,
            ).cpu()
            assert isinstance(gate.router, NoAuxGroupedRouter)
            gate.init_weights()
            gate.router.e_score_correction_bias.zero_()
            x = torch.randn(1, 6, 16)
            out = gate(x)
            assert out["topk_ids"].shape == (6, 8) and torch.isfinite(out["topk_weights"]).all()
            with pytest.raises(NotImplementedError, match="grouped router has no bias for the image tokens"):
                gate(x, image_mask=torch.zeros(1, 6, dtype=torch.bool))

    def test_gate_plugs_into_moeffn_route_and_forward(self, monkeypatch: pytest.MonkeyPatch):
        # 验证 DeepseekV41Gate 作为 gate_override 接入 MoEFFN 后 return_split 与 combined 逐位一致且前反向正常
        _apply_cpu_moe_shims(monkeypatch)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        torch.manual_seed(5)
        gate = DeepseekV41Gate(
            hidden_size=32,
            n_routed_experts=8,
            num_experts_per_tok=2,
            router_config=_router_cfg(True, router_bias_update_speed=0.1),
            router_projection_block_size=0,
        )
        cfg = MoEFFNConfig(
            hidden_size=32,
            moe_intermediate_size=16,
            n_routed_experts=8,
            num_experts_per_tok=2,
            n_shared_experts=1,
            hidden_act="silu",
            swiglu_limit=10.0,
            act_in_fp32=True,
            router_weight_in_activation=True,
            moe_act_fn_cfg=MoEActFnConfig(act_type="clamped_swiglu_fp32", clip_limit=10.0),
        )
        mlp = MoEFFN(config=cfg, layer_idx=0, gate_override=gate).to(device=device, dtype=torch.bfloat16)
        from xtuner.v1.utils import default_init_weights

        default_init_weights(mlp)
        assert mlp.gate is gate

        x = torch.randn(1, 8, 32, device=device, dtype=torch.bfloat16, requires_grad=True)
        ids = cast(torch.LongTensor, torch.arange(8, device=device).view(1, 8))
        ctx = SequenceContext.from_input_ids((ids,), device=device)
        im = torch.tensor([[False, False, True, True, False, True, False, False]], device=device)
        (routed, shared), rr = mlp(x, ctx, return_split=True, image_mask=im, projection_block_size=64)
        assert rr["topk_ids"].shape == (8, 2)
        assert shared is not None
        combined, rr2 = mlp(x, ctx, image_mask=im, projection_block_size=64)
        assert torch.equal(combined, routed + shared)
        assert torch.equal(rr2["topk_ids"], rr["topk_ids"])
        (routed.float().mean() + shared.float().mean()).backward()
        assert gate.weight.grad is not None and gate.weight.grad.abs().sum() > 0
        assert mlp.experts.fused_w1w3 is not None and mlp.experts.fused_w1w3.weight.grad is not None
