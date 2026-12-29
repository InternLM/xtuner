"""``StandardDecoderLayer`` 公开前向、残差、跨层负载与编译契约测试。
- TestStandardDecoderLayer
  - test_dense_forward_and_micro_batch_parity 验证 Dense StandardDecoderLayer 单批返回 LayerForwardOutput 且微批 list 与逐微批单批一致
  - test_moe_single_batch_inline_self_mlp_call 验证 MoE 单批通过 prepare_single_input 后内联直调 self.mlp 模块 forward 并返回 router_results
  - test_moe_domino_parity_and_pure_moe 验证普通 MoE 与 attention=None 纯 MoE 单算子层在 Domino 微批路径与逐微批单批前向结果一致
  - test_four_norm_sandwich_slots 验证 attn_output_norm 与 mlp_output_norm 仅作用于分支输出 delta 且参数键注册正确
  - test_single_operator_mode_no_dangling_keys 验证 attention=None / mlp=None 时强制清空传入的对应 norm/残差，state_dict 无悬空键且前向走通
  - test_hyperconnection_residual_math_parity 验证 HyperConnection 作为 attn_residual/ffn_residual 时与 GLM-5.3 mHC hc_pre/hc_post 参考流程数值一致
  - test_layer_ctx_forwarding_and_layer_extra 验证声明 accepts_layer_ctx=True 的 self_attn 收到跨层负载且 layer_extra 进入 LayerForwardOutput，未声明者不传该形参
  - test_compile_fullgraph_and_resolver_downgrade 验证三个编译目标 fullgraph=True 可追踪执行，且 CompileResolver 对含 GDN/KDA 子树实例自动降级 fullgraph=False
  - test_true_async_domino_hyperconnection_parity 验证绕过 NaiveDispatcher 同步回退的真实异步 Domino（pre_dispatch async_op=True + forward_domino）与 HyperConnection 前反向一致
  - test_domino_shared_non_list_layer_ctx 验证 MoE Domino 路径对非 list 共享 layer_ctx 广播到每个微批并逐微批回传 layer_extra
  - test_init_guards_and_dense_hidden_factor 验证空层与 MoE hidden_factor 非法组合 fail-fast，以及 Dense hidden_factor 缩放分支输出
"""

from __future__ import annotations

from collections.abc import Sequence
from types import MethodType
from typing import Any, cast

import pytest
import torch
from test_moe_and_router_contracts import _apply_cpu_moe_kernel_shims
from torch import nn

from xtuner.v1.data_proto import SequenceContext
from xtuner.v1.model_core.compile_resolver import CompileResolver
from xtuner.v1.module.attention.gated_deltanet import GatedDeltaNet
from xtuner.v1.module.attention.kda import KimiDeltaAttention
from xtuner.v1.module.attention.mha import MHAConfig, MultiHeadAttention
from xtuner.v1.module.residual import HyperConnection
from xtuner.v1.module.residual.mhc import hc_post, hc_pre
from xtuner.v1.module.router import NoAuxRouterConfig
from xtuner.v1.module_core.decoder_layer import (
    AttentionOutput,
    DenseMLPConfig,
    LayerForwardOutput,
    MoEFFN,
    MoEFFNConfig,
    PlainResidual,
    RouterResults,
    StandardDecoderLayer,
)
from xtuner.v1.module_core.rms_norm import RMSNorm
from xtuner.v1.ops_core.base import OpBackendConfig


def _g(grad: torch.Tensor | None) -> torch.Tensor:
    assert grad is not None
    return grad.detach()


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


# fmt: off
def _make_moe_ffn(hidden_size: int = 32, n_experts: int = 8, layer_idx: int = 0, *, moe_bias: bool = False,
                  is_gated: bool = True, moe_intermediate_size: int = 16, n_shared_experts: int = 1) -> MoEFFN:
    cfg = MoEFFNConfig(hidden_size=hidden_size, moe_intermediate_size=moe_intermediate_size, n_routed_experts=n_experts,
        num_experts_per_tok=2, moe_bias=moe_bias, is_gated=is_gated, n_shared_experts=n_shared_experts, hidden_act="silu",
        router_config=NoAuxRouterConfig(scoring_func="sigmoid", router_scaling_factor=1.0, norm_topk_prob=True,
            n_group=1, topk_group=1))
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
# fmt: on


@pytest.fixture
def cpu_moe_kernels(monkeypatch: pytest.MonkeyPatch) -> None:
    """仅在系统内核边界替换 CPU 未实现的 histc，MoEFFN/NaiveDispatcher/MoEBlock 全走真实路径。"""
    _apply_cpu_moe_kernel_shims(monkeypatch)


class _LayerCtxAttention(nn.Module):
    accepts_layer_ctx = True

    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.seen_layer_ctx: list[Any] = []

    def forward(
        self,
        hidden_states: torch.Tensor,
        *,
        position_embeddings: Any = None,
        seq_ctx: Any = None,
        layer_ctx: Any = None,
    ) -> AttentionOutput:
        self.seen_layer_ctx.append(layer_ctx)
        tag = layer_ctx.get("tag") if isinstance(layer_ctx, dict) else None
        return AttentionOutput(projected_output=self.proj(hidden_states), layer_extra=tag)


class _CpuAsyncDispatcher:
    """非 NaiveDispatcher 类型的异步代理：将 async_op 落到同步内核边界，让 MoEFFN 走真实 Loop A-D。"""

    def __init__(self, inner: Any) -> None:
        self._inner = inner

    def __getattr__(self, name: str) -> Any:
        fn = getattr(self._inner, name)

        def _wrap(*args: Any, **kwargs: Any) -> Any:
            kwargs["async_op"] = False
            return fn(*args, **kwargs)

        return _wrap


class TestStandardDecoderLayer:
    """StandardDecoderLayer 的公开前向、残差、跨层负载与编译契约测试。"""

    def test_dense_forward_and_micro_batch_parity(self) -> None:
        # 验证 Dense StandardDecoderLayer 单批返回 LayerForwardOutput 且微批 list 与逐微批单批一致
        torch.manual_seed(11)
        h_dim = 32
        layer = StandardDecoderLayer(
            layer_idx=3,
            attention=_make_mha(h_dim),
            mlp=DenseMLPConfig(hidden_size=h_dim, intermediate_size=64, hidden_act="silu").build(),
            input_layernorm=RMSNorm(h_dim),
            post_attention_layernorm=RMSNorm(h_dim),
        )
        assert layer.layer_idx == 3 and layer.layer_type == "default"
        assert isinstance(layer.attn_residual, PlainResidual) and isinstance(layer.ffn_residual, PlainResidual)
        assert not layer.supports_domino and not layer.is_moe

        h0 = torch.randn(1, 8, h_dim)
        h1 = torch.randn(1, 8, h_dim)
        sc0, sc1 = _make_seq_ctx(8), _make_seq_ctx(8)
        pos = (torch.randn(1, 8, 8), torch.randn(1, 8, 8))
        single0 = layer(h0, seq_ctx=sc0, position_embeddings=pos)
        assert isinstance(single0, LayerForwardOutput) and single0.router_results is None
        mb_out = layer([h0, h1], seq_ctx=[sc0, sc1], position_embeddings=[pos, pos])
        single1 = layer(h1, seq_ctx=sc1, position_embeddings=pos)
        assert isinstance(mb_out, list) and len(mb_out) == 2
        torch.testing.assert_close(mb_out[0].hidden_states, single0.hidden_states)
        torch.testing.assert_close(mb_out[1].hidden_states, single1.hidden_states)

    def test_moe_single_batch_inline_self_mlp_call(
        self, cpu_moe_kernels: None, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # 验证 MoE 单批通过 prepare_single_input 后内联直调 self.mlp 模块 forward 并返回 router_results
        torch.manual_seed(12)
        layer = StandardDecoderLayer(
            layer_idx=2,
            attention=_make_mha(32),
            mlp=_make_moe_ffn(32),
            input_layernorm=RMSNorm(32),
            post_attention_layernorm=RMSNorm(32),
        ).to(device="cpu", dtype=torch.float32)
        assert layer.supports_domino and layer.is_moe
        mlp = layer.mlp
        assert isinstance(mlp, MoEFFN)
        calls: list[str] = []
        handle = mlp.register_forward_hook(lambda mod, args, out: calls.append("mlp_forward"))
        prepare_calls: list[str] = []
        orig_prepare = mlp.prepare_single_input

        def _spy_prepare(h: torch.Tensor) -> Any:
            prepare_calls.append("prepare")
            return orig_prepare(h)

        monkeypatch.setattr(mlp, "prepare_single_input", _spy_prepare)
        try:
            h = torch.randn(1, 10, 32, requires_grad=True)
            out = layer(h, seq_ctx=_make_seq_ctx(10), position_embeddings=None)
        finally:
            handle.remove()
        assert calls == ["mlp_forward"] and prepare_calls == ["prepare"]
        assert isinstance(out, LayerForwardOutput) and isinstance(out.hidden_states, torch.Tensor)
        assert out.router_results is not None
        assert out.router_results["router_weights"].shape[-1] == 8
        assert out.hidden_states.shape == (1, 10, 32)
        out.hidden_states.sum().backward()
        assert h.grad is not None

    def test_moe_domino_parity_and_pure_moe(self, cpu_moe_kernels: None) -> None:
        # 验证普通 MoE 与 attention=None 纯 MoE 单算子层在 Domino 微批路径与逐微批单批前向结果一致
        torch.manual_seed(13)
        pos = (torch.randn(1, 6, 8), torch.randn(1, 6, 8))
        for attn in (_make_mha(32), None):
            layer = StandardDecoderLayer(
                layer_idx=0,
                attention=attn,
                mlp=_make_moe_ffn(32),
                input_layernorm=RMSNorm(32) if attn is not None else None,
                post_attention_layernorm=RMSNorm(32),
            ).to(device="cpu", dtype=torch.float32)
            h0, h1 = torch.randn(1, 6, 32), torch.randn(1, 6, 32)
            s0, s1 = _make_seq_ctx(6), _make_seq_ctx(6)
            r0 = layer(h0, seq_ctx=s0, position_embeddings=pos)
            r1 = layer(h1, seq_ctx=s1, position_embeddings=pos)
            mb = layer([h0, h1], seq_ctx=[s0, s1], position_embeddings=[pos, pos])
            assert isinstance(mb, list) and len(mb) == 2 and all(isinstance(o, LayerForwardOutput) for o in mb)
            torch.testing.assert_close(mb[0].hidden_states, r0.hidden_states)
            torch.testing.assert_close(mb[1].hidden_states, r1.hidden_states)
            assert mb[0].router_results is not None and r0.router_results is not None
            torch.testing.assert_close(mb[0].router_results["logits"], r0.router_results["logits"])

    def test_four_norm_sandwich_slots(self) -> None:
        # 验证 attn_output_norm 与 mlp_output_norm 仅作用于分支输出 delta 且参数键注册正确
        torch.manual_seed(14)
        h_dim = 16

        class _DummyAttn(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.lin = nn.Linear(h_dim, h_dim, bias=False)

            def forward(
                self, x: torch.Tensor, *, position_embeddings: Any = None, seq_ctx: Any = None
            ) -> AttentionOutput:
                return AttentionOutput(projected_output=self.lin(x))

        attn = _DummyAttn()
        mlp = nn.Linear(h_dim, h_dim, bias=False)

        class _FixedNorm(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.weight = nn.Parameter(torch.tensor(0.5))

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return x * self.weight + 0.25

        layer = StandardDecoderLayer(
            layer_idx=0,
            attention=attn,
            mlp=mlp,
            input_layernorm=nn.Identity(),
            post_attention_layernorm=nn.Identity(),
            attn_output_norm=_FixedNorm(),
            mlp_output_norm=_FixedNorm(),
        )
        keys = set(layer.state_dict().keys())
        assert {"attn_output_norm.weight", "mlp_output_norm.weight"} <= keys
        assert not any(k.startswith("attn_residual.") for k in keys)  # PlainResidual 零参数
        x = torch.randn(1, 5, h_dim)
        out = layer(x, seq_ctx=_make_seq_ctx(5), position_embeddings=None).hidden_states
        a_delta = attn(x).projected_output * 0.5 + 0.25
        f_delta = (mlp(x + a_delta)) * 0.5 + 0.25
        expected = x + a_delta + f_delta
        torch.testing.assert_close(out, expected)

    def test_single_operator_mode_no_dangling_keys(self) -> None:
        # 验证 attention=None / mlp=None 时强制清空传入的对应 norm/残差，state_dict 无悬空键且前向走通
        h_dim = 16
        ffn_only = StandardDecoderLayer(
            layer_idx=0,
            attention=None,
            mlp=DenseMLPConfig(hidden_size=h_dim, intermediate_size=32, hidden_act="silu").build(),
            input_layernorm=RMSNorm(h_dim),
            post_attention_layernorm=RMSNorm(h_dim),
            attn_output_norm=RMSNorm(h_dim),
            attn_residual=HyperConnection(h_dim),
        )
        assert ffn_only.self_attn is None and ffn_only.input_layernorm is None
        assert ffn_only.attn_output_norm is None and ffn_only.attn_residual is None
        keys = list(ffn_only.state_dict().keys())
        assert keys and all(k.startswith(("mlp.", "post_attention_layernorm.")) for k in keys)
        out = ffn_only(torch.randn(1, 4, h_dim), seq_ctx=_make_seq_ctx(4), position_embeddings=None)
        assert out.hidden_states.shape == (1, 4, h_dim)

        attn_only = StandardDecoderLayer(
            layer_idx=0,
            attention=_make_mha(h_dim),
            mlp=None,
            input_layernorm=RMSNorm(h_dim),
            post_attention_layernorm=RMSNorm(h_dim),
            mlp_output_norm=RMSNorm(h_dim),
            ffn_residual=HyperConnection(h_dim),
        )
        assert attn_only.mlp is None and attn_only.post_attention_layernorm is None
        assert attn_only.mlp_output_norm is None and attn_only.ffn_residual is None
        assert attn_only.self_attn is not None
        keys_a = list(attn_only.state_dict().keys())
        assert keys_a and all(not k.startswith(("mlp.", "ffn_residual.", "post_attention_layernorm.")) for k in keys_a)
        out_a = attn_only(torch.randn(1, 4, h_dim), seq_ctx=_make_seq_ctx(4), position_embeddings=None)
        assert out_a.hidden_states.shape == (1, 4, h_dim)

    def test_hyperconnection_residual_math_parity(self) -> None:
        # 验证 HyperConnection 作为 attn_residual/ffn_residual 时与 GLM-5.3 mHC hc_pre/hc_post 参考流程数值一致
        torch.manual_seed(15)
        h_dim, hc_mult, eps = 32, 4, 1e-6
        hc_a = HyperConnection(h_dim, hc_mult=hc_mult, norm_eps=eps)
        hc_f = HyperConnection(h_dim, hc_mult=hc_mult, norm_eps=eps)
        for p in list(hc_a.parameters()) + list(hc_f.parameters()):
            nn.init.normal_(p, std=0.05)
        ln1, ln2 = RMSNorm(h_dim, eps=eps), RMSNorm(h_dim, eps=eps)
        mlp = DenseMLPConfig(hidden_size=h_dim, intermediate_size=64, hidden_act="silu").build()
        attn = _make_mha(h_dim, rope_style=None)

        layer = StandardDecoderLayer(
            layer_idx=0,
            attention=attn,
            mlp=mlp,
            input_layernorm=ln1,
            post_attention_layernorm=ln2,
            attn_residual=hc_a,
            ffn_residual=hc_f,
        )
        assert layer.state_dict().keys() >= {"attn_residual.fn", "attn_residual.base", "attn_residual.scale"}
        streams = torch.randn(1, 6, hc_mult, h_dim, requires_grad=True)
        got = layer(streams, seq_ctx=_make_seq_ctx(6), position_embeddings=None).hidden_states

        ref_a = streams.clone().detach().requires_grad_(True)
        s_in = ref_a
        y_a, post_a, comb_a = hc_pre(
            s_in, hc_a.fn, hc_a.scale, hc_a.base, hc_mult, hc_a.hc_sinkhorn_iters, hc_a.hc_eps, norm_eps=hc_a.norm_eps
        )
        a_out = attn(ln1(y_a), None, _make_seq_ctx(6)).projected_output
        mid = hc_post(a_out, s_in, post_a, comb_a)

        y_f, post_f, comb_f = hc_pre(
            mid, hc_f.fn, hc_f.scale, hc_f.base, hc_mult, hc_f.hc_sinkhorn_iters, hc_f.hc_eps, norm_eps=hc_f.norm_eps
        )
        f_out = mlp(ln2(y_f))
        ref = hc_post(f_out, mid, post_f, comb_f)
        torch.testing.assert_close(got, ref, rtol=1e-5, atol=1e-6)
        grad_out = torch.randn_like(got)
        got.backward(grad_out)
        ref.backward(grad_out)
        torch.testing.assert_close(streams.grad, ref_a.grad, rtol=1e-4, atol=1e-5)
        assert hc_a.fp32_param_names == ("base", "scale")

    def test_layer_ctx_forwarding_and_layer_extra(self) -> None:
        # 验证声明 accepts_layer_ctx=True 的 self_attn 收到跨层负载且 layer_extra 进入 LayerForwardOutput，未声明者不传该形参
        h_dim = 16
        ctx_attn = _LayerCtxAttention(h_dim)
        layer = StandardDecoderLayer(
            layer_idx=0,
            attention=ctx_attn,
            mlp=nn.Linear(h_dim, h_dim, bias=False),
            input_layernorm=RMSNorm(h_dim),
            post_attention_layernorm=RMSNorm(h_dim),
        )
        lc0, lc1 = {"tag": "first"}, {"tag": "second"}
        outs = layer(
            [torch.randn(1, 4, h_dim), torch.randn(1, 4, h_dim)],
            seq_ctx=[_make_seq_ctx(4), _make_seq_ctx(4)],
            position_embeddings=[None, None],
            layer_ctx=[lc0, lc1],
        )
        assert ctx_attn.seen_layer_ctx == [lc0, lc1]
        assert [o.layer_extra for o in outs] == ["first", "second"]

        # 仅在 forward 签名中带 layer_ctx 但未声明 accepts_layer_ctx=True 的注意力不接收 layer_ctx（零 inspect 反射）
        class _UndeclaredCtxAttn(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.proj = nn.Linear(h_dim, h_dim, bias=False)
                self.seen: list[Any] = []

            def forward(
                self, hidden_states: torch.Tensor, *, position_embeddings: Any = None, seq_ctx: Any = None, layer_ctx: Any = "UNSET"
            ) -> AttentionOutput:
                self.seen.append(layer_ctx)
                return AttentionOutput(projected_output=self.proj(hidden_states))

        undeclared = _UndeclaredCtxAttn()
        undeclared_layer = StandardDecoderLayer(
            layer_idx=0,
            attention=undeclared,
            mlp=nn.Linear(h_dim, h_dim, bias=False),
        )
        undeclared_layer(torch.randn(1, 4, h_dim), seq_ctx=_make_seq_ctx(4), position_embeddings=None, layer_ctx=lc0)
        assert undeclared.seen == ["UNSET"]

        # 不支持 layer_ctx 的 self_attn（标准 MHA）收到外部 layer_ctx 时不触发 TypeError
        mha_layer = StandardDecoderLayer(
            layer_idx=0,
            attention=_make_mha(h_dim),
            mlp=DenseMLPConfig(hidden_size=h_dim, intermediate_size=32, hidden_act="silu").build(),
            input_layernorm=RMSNorm(h_dim),
            post_attention_layernorm=RMSNorm(h_dim),
        )
        res = mha_layer(torch.randn(1, 4, h_dim), seq_ctx=_make_seq_ctx(4), position_embeddings=None, layer_ctx=lc0)
        assert res.hidden_states.shape == (1, 4, h_dim)

    def test_compile_fullgraph_and_resolver_downgrade(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # 验证三个编译目标 fullgraph=True 可追踪执行，且 CompileResolver 对含 GDN/KDA 子树实例自动降级 fullgraph=False
        torch.manual_seed(16)
        h_dim = 32
        plain = StandardDecoderLayer(
            layer_idx=0,
            attention=_make_mha(h_dim, head_dim=8),
            mlp=DenseMLPConfig(hidden_size=h_dim, intermediate_size=64, hidden_act="silu").build(),
            input_layernorm=RMSNorm(h_dim),
            post_attention_layernorm=RMSNorm(h_dim),
        )
        h = torch.randn(1, 8, h_dim)
        sc = _make_seq_ctx(8)
        pos = (torch.randn(1, 8, 8), torch.randn(1, 8, 8))

        c_non_moe = torch.compile(plain._forward_non_moe, fullgraph=True)
        torch.testing.assert_close(
            c_non_moe(h, seq_ctx=sc, pos_emb=pos).hidden_states,
            plain._forward_non_moe(h, seq_ctx=sc, pos_emb=pos).hidden_states,
            rtol=1e-4,
            atol=1e-5,
        )
        b_eager = plain._before_mlp(h, seq_ctx=sc, pos_emb=pos)
        b_comp = torch.compile(plain._before_mlp, fullgraph=True)(h, seq_ctx=sc, pos_emb=pos)
        torch.testing.assert_close(b_comp.ffn_input, b_eager.ffn_input, rtol=1e-4, atol=1e-5)
        mlp_out = torch.randn(1, 8, h_dim)
        rr_none = cast(RouterResults, None)
        a_eager = plain._after_mlp(mlp_out, rr_none, b_eager)
        a_comp = torch.compile(plain._after_mlp, fullgraph=True)(mlp_out, rr_none, b_eager)
        torch.testing.assert_close(a_comp.hidden_states, a_eager.hidden_states, rtol=1e-4, atol=1e-5)

        gdn = GatedDeltaNet(
            hidden_size=h_dim,
            num_value_heads=2,
            num_key_heads=2,
            key_head_dim=16,
            value_head_dim=16,
            conv_kernel_dim=4,
            hidden_act="silu",
            rms_norm_eps=1e-6,
        )
        kda = KimiDeltaAttention(hidden_size=h_dim, num_heads=2, head_dim=16)
        assert gdn.supports_fullgraph_compile is False and kda.supports_fullgraph_compile is False
        l_gdn = StandardDecoderLayer(
            layer_idx=1,
            attention=gdn,
            mlp=DenseMLPConfig(hidden_size=h_dim, intermediate_size=64, hidden_act="silu").build(),
            input_layernorm=RMSNorm(h_dim),
            post_attention_layernorm=RMSNorm(h_dim),
        )
        l_kda = StandardDecoderLayer(
            layer_idx=2,
            attention=kda,
            mlp=DenseMLPConfig(hidden_size=h_dim, intermediate_size=64, hidden_act="silu").build(),
            input_layernorm=RMSNorm(h_dim),
            post_attention_layernorm=RMSNorm(h_dim),
        )

        class _Holder(nn.Module):
            def __init__(self, mods: Sequence[nn.Module]) -> None:
                super().__init__()
                self.layers = nn.ModuleList(mods)

        holder = _Holder([plain, l_gdn, l_kda])
        resolver = CompileResolver(holder)
        unbound = StandardDecoderLayer._forward_non_moe
        compiled_by_fullgraph: dict[bool, Any] = {}

        def spy_compile(fn: Any, **kwargs: Any) -> Any:
            fg = bool(kwargs.get("fullgraph", False))

            def wrapped(*args: Any, **kw: Any) -> Any:
                return fn(*args, **kw)

            wrapped.get_compiler_config = lambda: {}  # type: ignore[attr-defined]
            compiled_by_fullgraph[fg] = wrapped
            return wrapped

        from xtuner.v1.model_core.compile_resolver import clear_compiled_method_cache

        clear_compiled_method_cache()
        monkeypatch.setattr(torch, "compile", spy_compile)
        canonical = f"{StandardDecoderLayer.__module__}.{StandardDecoderLayer.__qualname__}._forward_non_moe"
        resolver.compile_overwrite(canonical, {"fullgraph": True})
        assert StandardDecoderLayer.__dict__["_forward_non_moe"] is unbound  # 类属性未被污染
        for inst in (plain, l_gdn, l_kda):
            bound = inst.__dict__["_forward_non_moe"]
            assert isinstance(bound, MethodType) and bound.__self__ is inst
        assert plain.__dict__["_forward_non_moe"].__func__ is compiled_by_fullgraph[True]
        assert l_gdn.__dict__["_forward_non_moe"].__func__ is compiled_by_fullgraph[False]
        assert l_kda.__dict__["_forward_non_moe"].__func__ is compiled_by_fullgraph[False]

    def test_true_async_domino_hyperconnection_parity(
        self, cpu_moe_kernels: None, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # 验证绕过 NaiveDispatcher 同步回退的真实异步 Domino（pre_dispatch async_op=True + forward_domino）与 HyperConnection 前反向一致
        torch.manual_seed(17)
        h_dim = 32
        mlp = _make_moe_ffn(h_dim)
        monkeypatch.setattr(mlp, "dispatcher", _CpuAsyncDispatcher(mlp.dispatcher))
        layer = StandardDecoderLayer(
            layer_idx=0,
            attention=None,
            mlp=mlp,
            post_attention_layernorm=RMSNorm(h_dim),
            ffn_residual=HyperConnection(h_dim, hc_mult=4),
        ).to(device="cpu", dtype=torch.float32)

        pd_flags: list[bool] = []
        orig_pd = mlp.pre_dispatch
        orig_fd = mlp.forward_domino
        fd_calls: list[int] = []

        def _pd_spy(*args: Any, **kwargs: Any) -> Any:
            pd_flags.append(bool(kwargs.get("async_op")))
            return orig_pd(*args, **kwargs)

        def _fd_spy(*args: Any, **kwargs: Any) -> Any:
            fd_calls.append(1)
            return orig_fd(*args, **kwargs)

        monkeypatch.setattr(mlp, "pre_dispatch", _pd_spy)
        monkeypatch.setattr(mlp, "forward_domino", _fd_spy)

        x1 = torch.randn(1, 5, 4, h_dim, requires_grad=True)
        x2 = torch.randn(1, 5, 4, h_dim, requires_grad=True)
        s1, s2 = _make_seq_ctx(5), _make_seq_ctx(5)
        dom = layer([x1, x2], seq_ctx=[s1, s2], position_embeddings=None)
        assert isinstance(dom, list) and pd_flags == [True, True] and fd_calls == [1]

        loss_dom = (dom[0].hidden_states.square().mean() + dom[1].hidden_states.square().mean()) / 2
        loss_dom.backward()
        assert x1.grad is not None and x2.grad is not None
        dom_param_grads = [_g(p.grad) for p in layer.parameters()]

        layer.zero_grad(set_to_none=True)
        x1r = x1.detach().clone().requires_grad_(True)
        x2r = x2.detach().clone().requires_grad_(True)
        r1 = layer(x1r, seq_ctx=s1, position_embeddings=None).hidden_states
        r2 = layer(x2r, seq_ctx=s2, position_embeddings=None).hidden_states
        torch.testing.assert_close(dom[0].hidden_states.detach(), r1.detach(), rtol=0, atol=0)
        torch.testing.assert_close(dom[1].hidden_states.detach(), r2.detach(), rtol=0, atol=0)
        loss_ref = (r1.square().mean() + r2.square().mean()) / 2
        loss_ref.backward()
        assert x1.grad is not None and x2.grad is not None
        torch.testing.assert_close(x1.grad, x1r.grad, rtol=0, atol=0)
        torch.testing.assert_close(x2.grad, x2r.grad, rtol=0, atol=0)
        for g_dom, g_ref in zip(dom_param_grads, [p.grad for p in layer.parameters()], strict=True):
            assert g_ref is not None
            torch.testing.assert_close(g_dom, g_ref, rtol=1e-4, atol=1e-6)

    def test_domino_shared_non_list_layer_ctx(self, cpu_moe_kernels: None) -> None:
        # 验证 MoE Domino 路径对非 list 共享 layer_ctx 广播到每个微批并逐微批回传 layer_extra
        torch.manual_seed(18)
        h_dim = 16
        ctx_attn = _LayerCtxAttention(h_dim)
        layer = StandardDecoderLayer(
            layer_idx=0,
            attention=ctx_attn,
            mlp=_make_moe_ffn(h_dim, n_experts=4),
            input_layernorm=RMSNorm(h_dim),
            post_attention_layernorm=RMSNorm(h_dim),
        ).to(device="cpu", dtype=torch.float32)
        shared_ctx = {"tag": "shared_tag"}
        outs = layer(
            [torch.randn(1, 4, h_dim), torch.randn(1, 4, h_dim)],
            seq_ctx=[_make_seq_ctx(4), _make_seq_ctx(4)],
            position_embeddings=None,
            layer_ctx=shared_ctx,
        )
        assert isinstance(outs, list) and len(outs) == 2
        assert ctx_attn.seen_layer_ctx == [shared_ctx, shared_ctx]
        assert [o.layer_extra for o in outs] == ["shared_tag", "shared_tag"]

    def test_init_guards_and_dense_hidden_factor(self) -> None:
        # 验证空层与 MoE hidden_factor 非法组合 fail-fast，以及 Dense hidden_factor 缩放分支输出
        with pytest.raises(ValueError, match="at least one"):
            StandardDecoderLayer(layer_idx=0, attention=None, mlp=None)
        with pytest.raises(AssertionError):
            StandardDecoderLayer(
                layer_idx=0,
                attention=None,
                mlp=_make_moe_ffn(16, n_experts=4),
                hidden_factor=2.0,
            )
        torch.manual_seed(19)
        mlp = DenseMLPConfig(hidden_size=16, intermediate_size=32, hidden_act="silu").build()
        l1 = StandardDecoderLayer(layer_idx=0, attention=None, mlp=mlp, hidden_factor=1.0).to("cpu")
        l2 = StandardDecoderLayer(layer_idx=0, attention=None, mlp=mlp, hidden_factor=2.5).to("cpu")
        x = torch.randn(1, 4, 16)
        o1 = l1(x, seq_ctx=_make_seq_ctx(4), position_embeddings=None).hidden_states
        o2 = l2(x, seq_ctx=_make_seq_ctx(4), position_embeddings=None).hidden_states
        torch.testing.assert_close(o2, x + 2.5 * (o1 - x), rtol=1e-5, atol=1e-6)
