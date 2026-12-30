# Copyright (c) OpenMMLab. All rights reserved.
"""DeepSeek-V4.1 单遍 mHC 公开行为测试（复用共享 mhc.py 与 residual_connector.py）。

TestSinglePassHCPrimitives:
  - test_sinkhorn_first_round_and_convergence: sinkhorn_normalize 首轮公式与多轮双随机收敛
  - test_hc_split_sinkhorn_shares_sinkhorn_normalize: hc_split_sinkhorn 与共享 sinkhorn_normalize 结果一致
  - test_hc_coefficients_match_projection_then_rms_formula: hc_coefficients 对齐先投影后 RMS 公式
  - test_collapse_and_post_match_handwritten_formulas: hc_collapse 加权求和与 hc_post 写回公式
TestSinglePassHCConnector:
  - test_default_pre_collapses_with_next_pre: 1 参 pre(x) 用本站 next_pre 折叠并携带状态
  - test_incoming_pre_handoff_between_sites: 两站 incoming_pre 交接时下一站在上游 pre 折叠且传出自己的 next_pre
  - test_projection_block_size_matches_plain_and_stretch: projection_block_size 分块投影数值与跨 stretch 不变性
  - test_pre_projection_block_size_zero_overrides_nonzero_default: pre(projection_block_size=0) 显式覆盖非零默认分块
  - test_precision_policy_and_muon_routing: PrecisionPolicy 发现 fn/base/scale，fn 走 Muon 而 base/scale 走 AdamW
"""

from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.nn as nn

from xtuner.v1.config.optim import MuonConfig
from xtuner.v1.model.core.base import BaseModel, TransformerConfig
from xtuner.v1.module.attention import MHAConfig
from xtuner.v1.module.residual.hyper_connection import (
    HCMix,
    SinglePassHC,
    SinglePassHCConfig,
    hc_coefficients,
    hc_collapse,
)
from xtuner.v1.module.residual.mhc import hc_post, hc_split_sinkhorn, sinkhorn_normalize
from xtuner.v1.ops.fp32_linear import fp32_linear


BF16_RTOL = 2**-7


def _params(hc_mult: int, hidden: int, seed: int = 0):
    generator = torch.Generator().manual_seed(seed)
    fn = torch.randn((2 + hc_mult) * hc_mult, hc_mult * hidden, generator=generator) * 0.1
    base = torch.randn((2 + hc_mult) * hc_mult, generator=generator) * 0.1
    scale = torch.rand(3, generator=generator) + 0.5
    return fn, base, scale


def _sinkhorn_naive(logits, iters, eps):
    value = torch.softmax(logits, dim=-1) + eps
    value = value / (value.sum(dim=-2, keepdim=True) + eps)
    for _ in range(iters - 1):
        value = value / (value.sum(dim=-1, keepdim=True) + eps)
        value = value / (value.sum(dim=-2, keepdim=True) + eps)
    return value


class _HCProbe(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.config = SimpleNamespace(n_routed_experts=1)
        self.hc = SinglePassHC(16, SinglePassHCConfig(hc_mult=4))

    def trainable_parameters(self):
        return [(n, p) for n, p in self.named_parameters()]


class TestSinglePassHCPrimitives:
    """单遍 mHC 纯函数原语（共享 sinkhorn_normalize + 系数与折叠/写回公式）。"""

    def test_sinkhorn_first_round_and_convergence(self):
        # 验证 Sinkhorn 首轮是行 softmax + 列归一化，且轮数增加时更接近双随机矩阵
        torch.manual_seed(0)
        logits = torch.randn(2, 9, 4, 4) * 3
        once = sinkhorn_normalize(logits[0, :3], iters=1, eps=1e-6)
        expected = torch.softmax(logits[0, :3], dim=-1) + 1e-6
        expected = expected / (expected.sum(dim=-2, keepdim=True) + 1e-6)
        torch.testing.assert_close(once, expected, rtol=1e-6, atol=0)

        def deviation(iters):
            comb = sinkhorn_normalize(logits, iters=iters, eps=1e-6)
            torch.testing.assert_close(comb.sum(dim=-2), torch.ones(2, 9, 4), rtol=0, atol=1e-5)
            return float((comb.sum(dim=-1) - 1).abs().max()) + float((comb.sum(dim=-2) - 1).abs().max())

        assert deviation(20) < deviation(5) < deviation(2)

    def test_hc_split_sinkhorn_shares_sinkhorn_normalize(self):
        # 验证 GLM-5.3 的 hc_split_sinkhorn 与单遍路径共用同一个 sinkhorn_normalize 实现
        torch.manual_seed(1)
        hc_mult = 4
        mixes = torch.randn(2, 5, (2 + hc_mult) * hc_mult) * 0.5
        scale = torch.tensor([1.0, 1.0, 1.0])
        base = torch.zeros((2 + hc_mult) * hc_mult)
        pre, post, comb = hc_split_sinkhorn(mixes, scale, base, hc_mult, 20, 1e-6)
        comb_ref = sinkhorn_normalize(
            (mixes[..., 2 * hc_mult :] * scale[2] + base[2 * hc_mult :]).unflatten(-1, (hc_mult, hc_mult)), 20, 1e-6
        )
        assert torch.equal(comb, comb_ref)
        assert pre.dtype == post.dtype == torch.float32

    def test_hc_coefficients_match_projection_then_rms_formula(self):
        # 验证 hc_coefficients 的 pre/post/comb 数值与手写“投影→RMS 缩放→addcmul→Sinkhorn”公式一致且为 FP32
        torch.manual_seed(0)
        streams = torch.randn(1, 7, 4, 16)
        fn, base, scale = _params(4, 16, seed=1)
        mix = hc_coefficients(streams, fn, scale, base, hc_mult=4, norm_eps=1e-20, iters=20, eps=1e-6)
        assert isinstance(mix, HCMix)
        flat = streams.flatten(2)
        logits = base + (flat @ fn.T) * torch.rsqrt(flat.square().mean(-1, keepdim=True) + 1e-20) * torch.cat(
            [scale[0].expand(4), scale[1].expand(4), scale[2].expand(16)]
        )
        assert mix.pre.dtype == mix.post.dtype == mix.comb.dtype == torch.float32
        assert mix.pre.shape == (1, 7, 4) and mix.post.shape == (1, 7, 4) and mix.comb.shape == (1, 7, 4, 4)
        torch.testing.assert_close(mix.pre, torch.sigmoid(logits[..., :4]) + 1e-6, rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(mix.post, 2 * torch.sigmoid(logits[..., 4:8]), rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(
            mix.comb, _sinkhorn_naive(logits[..., 8:].unflatten(-1, (4, 4)), 20, 1e-6), rtol=1e-5, atol=1e-6
        )
        assert SinglePassHCConfig().hc_mult == 4 and SinglePassHCConfig().projection_block_size == 0

    def test_collapse_and_post_match_handwritten_formulas(self):
        # 验证 hc_collapse 是 pre 加权流求和、one-hot 选流精确，hc_post 与循环写回公式一致
        torch.manual_seed(0)
        streams = torch.randn(1, 5, 4, 16).bfloat16()
        pre = torch.rand(1, 5, 4)
        collapsed = hc_collapse(streams, pre)
        assert collapsed.shape == (1, 5, 16) and collapsed.dtype == torch.bfloat16
        expected = sum(pre[..., s, None] * streams[..., s, :].float() for s in range(4))
        torch.testing.assert_close(collapsed.float(), expected, rtol=BF16_RTOL, atol=1e-6)

        one_hot = torch.zeros(1, 5, 4)
        one_hot[..., 2] = 1.0
        assert torch.equal(hc_collapse(streams, one_hot), streams[..., 2, :])

        output = torch.randn(1, 5, 16).bfloat16()
        post, comb = torch.rand(1, 5, 4) * 2, torch.rand(1, 5, 4, 4)
        written = hc_post(output, streams, post, comb)
        loop_ref = torch.zeros(1, 5, 4, 16)
        for h in range(4):
            loop_ref[..., h, :] = post[..., h, None] * output.float()
            for s in range(4):
                loop_ref[..., h, :] += comb[..., s, h, None] * streams[..., s, :].float()
        torch.testing.assert_close(written.float(), loop_ref, rtol=BF16_RTOL, atol=1e-6)


class TestSinglePassHCConnector:
    """SinglePassHC 连接器公开 pre/post 行为、跨站交接与精度/优化器契约。"""

    def test_default_pre_collapses_with_next_pre(self):
        # 验证 Layer 1 兼容路径：1 参 pre(x) 用本站 next_pre 折叠，post 写回原 streams，梯度非零
        sp = SinglePassHC(
            16, SinglePassHCConfig(hc_mult=4, hc_sinkhorn_iters=5), norm_eps=1e-5, initializer_range=0.05
        )
        sp.init_weights()
        x = torch.randn(2, 6, 4, 16, requires_grad=True)
        delta = torch.randn(2, 6, 16, requires_grad=True)
        y, state = sp.pre(x)
        out = sp.post(delta, state)
        assert y.shape == (2, 6, 16) and out.shape == (2, 6, 4, 16)
        assert state.next_pre.dtype == torch.float32
        torch.testing.assert_close(y, hc_collapse(x, state.next_pre), rtol=1e-6, atol=1e-6)

        ref = hc_coefficients(x.detach(), sp.fn, sp.scale, sp.base, hc_mult=4, norm_eps=1e-5, iters=5, eps=sp.hc_eps)
        torch.testing.assert_close(state.next_pre, ref.pre, rtol=1e-6, atol=1e-6)
        (y.square().mean() + out.square().mean()).backward()
        for p in (sp.fn, sp.base, sp.scale):
            assert p.grad is not None and p.grad.abs().sum() > 0

    def test_incoming_pre_handoff_between_sites(self):
        # 验证单遍交接：attn 站用传入 pre_mix 折叠、ffn 站用 attn_state.next_pre 折叠，且互不覆盖 next_pre
        torch.manual_seed(7)
        attn_hc = SinglePassHC(16, SinglePassHCConfig(hc_mult=4), norm_eps=1e-5, initializer_range=0.05)
        mlp_hc = SinglePassHC(16, SinglePassHCConfig(hc_mult=4), norm_eps=1e-5, initializer_range=0.05)
        attn_hc.init_weights()
        mlp_hc.init_weights()
        streams = torch.randn(1, 8, 4, 16)
        incoming = torch.rand(1, 8, 4)
        incoming = incoming / incoming.sum(-1, keepdim=True)

        attn_in, attn_state = attn_hc.pre(streams, incoming_pre=incoming)
        torch.testing.assert_close(attn_in, hc_collapse(streams, incoming), rtol=1e-6, atol=1e-6)
        assert not torch.allclose(attn_in, hc_collapse(streams, attn_state.next_pre), atol=1e-3)
        streams_mid = attn_hc.post(torch.randn(1, 8, 16), attn_state)

        mlp_in, mlp_state = mlp_hc.pre(streams_mid, incoming_pre=attn_state.next_pre)
        torch.testing.assert_close(mlp_in, hc_collapse(streams_mid, attn_state.next_pre), rtol=1e-6, atol=1e-6)
        assert mlp_state.next_pre.shape == (1, 8, 4) and mlp_state.next_pre.dtype == torch.float32
        assert torch.isfinite(mlp_hc.post(torch.randn(1, 8, 16), mlp_state)).all()

    def test_projection_block_size_matches_plain_and_stretch(self):
        # 验证 projection_block_size（含 pre 单次覆盖）与不分块数值一致，且分块内同一 token 跨 stretch 逐位相同
        torch.manual_seed(0)
        streams = torch.randn(1, 131, 4, 16)
        fn, base, scale = _params(4, 16, seed=1)
        plain = hc_coefficients(streams, fn, scale, base, hc_mult=4, norm_eps=1e-20, iters=20, eps=1e-6)
        blocked = hc_coefficients(
            streams, fn, scale, base, hc_mult=4, norm_eps=1e-20, iters=20, eps=1e-6, projection_block_size=64
        )
        for name in ("pre", "post", "comb"):
            torch.testing.assert_close(getattr(blocked, name), getattr(plain, name), rtol=2e-5, atol=2e-5)

        hc = SinglePassHC(16, SinglePassHCConfig(hc_mult=4, projection_block_size=64), norm_eps=1e-20)
        with torch.no_grad():
            hc.fn.copy_(fn)
            hc.base.copy_(base)
            hc.scale.copy_(scale)
        y_full, st_full = hc.pre(streams)
        y_mid, st_mid = hc.pre(streams[:, 40:100])
        torch.testing.assert_close(st_mid.next_pre, st_full.next_pre[:, 40:100], rtol=0, atol=0)
        torch.testing.assert_close(st_mid.comb, st_full.comb[:, 40:100], rtol=0, atol=0)
        torch.testing.assert_close(y_mid, y_full[:, 40:100], rtol=0, atol=0)
        _, st_override = hc.pre(streams, projection_block_size=64)
        torch.testing.assert_close(st_override.next_pre, plain.pre, rtol=2e-5, atol=2e-5)

    def test_pre_projection_block_size_zero_overrides_nonzero_default(self):
        # 验证默认分块为 64 时，显式 projection_block_size=0 覆盖为不分块（只有 None 才回退默认 64）
        torch.manual_seed(0)
        hc = SinglePassHC(16, SinglePassHCConfig(hc_mult=4, projection_block_size=64), norm_eps=1e-20)
        hc.init_weights()
        streams = torch.randn(1, 37, 4, 16)

        with patch("xtuner.v1.module.residual.hyper_connection.fp32_linear", wraps=fp32_linear) as spy:
            _, st_zero = hc.pre(streams, projection_block_size=0)
            assert spy.call_args.kwargs["block_size"] == 0
            _, _ = hc.pre(streams, projection_block_size=None)
            assert spy.call_args.kwargs["block_size"] == 64
            _, _ = hc.pre(streams, projection_block_size=32)
            assert spy.call_args.kwargs["block_size"] == 32

        ref_zero = hc_coefficients(
            streams,
            hc.fn,
            hc.scale,
            hc.base,
            hc_mult=4,
            norm_eps=hc.norm_eps,
            iters=hc.hc_sinkhorn_iters,
            eps=hc.hc_eps,
            projection_block_size=0,
        )
        torch.testing.assert_close(st_zero.next_pre, ref_zero.pre, rtol=0, atol=0)

    def test_precision_policy_and_muon_routing(self):
        # 验证 PrecisionPolicy 收集 SinglePassHC 的 fp32_param_names，且 Muon 把 fn 当 2D 矩阵路由、base/scale 走 AdamW
        cfg = TransformerConfig(
            vocab_size=32,
            max_position_embeddings=32,
            eos_token_id=1,
            num_hidden_layers=2,
            hidden_size=16,
            intermediate_size=32,
            rms_norm_eps=1e-5,
            hidden_act="silu",
            attention=MHAConfig(num_attention_heads=2, num_key_value_heads=2, head_dim=8, attn_impl="eager_attention"),
        )
        model = BaseModel(cfg)
        model.hc = SinglePassHC(16, SinglePassHCConfig(hc_mult=4), norm_eps=1e-5)
        model.sync_precision()
        names = model.precision.param_names
        assert {"hc.fn", "hc.base", "hc.scale"} <= names
        assert model.precision.save_dtype("hc.fn", torch.bfloat16, is_buffer=False) == torch.float32

        probe = _HCProbe()
        # 仅替换项目外的优化器构造与分布式句柄，走真实 MuonConfig.build 分组代码路径
        with patch("xtuner.v1.config.optim.Muon") as muon_cls, patch("xtuner.v1.config.optim.dist"):
            MuonConfig().build(probe)
        groups = {id(p): group for group in muon_cls.call_args.args[0] for p in group["params"]}
        assert "algorithm" not in groups[id(probe.hc.fn)]
        assert groups[id(probe.hc.base)].get("algorithm") == "adamw"
        assert groups[id(probe.hc.scale)].get("algorithm") == "adamw"
