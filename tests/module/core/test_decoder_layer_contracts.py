"""``StandardDecoderLayer`` 公开前向、残差、跨层负载与编译契约测试。

- TestStandardDecoderLayer
  - test_dense_forward_and_micro_batch_parity 验证 Dense StandardDecoderLayer 单批返回 LayerForwardOutput 且微批 list 与逐微批单批一致
  - test_moe_single_batch_inline_self_mlp_call 验证 MoE 单批内联直调 self.mlp 模块 forward 并返回 router_results
  - test_moe_domino_parity_and_pure_moe 验证普通 MoE 与 attention=None 纯 MoE 单算子层在 Domino 微批路径与逐微批单批前向结果一致
  - test_four_norm_sandwich_slots 验证 attn_output_norm 与 mlp_output_norm 仅作用于分支输出 delta 且参数键注册正确
  - test_single_operator_mode_no_dangling_keys 验证 attention=None / mlp=None 时强制清空传入的对应 norm/残差，state_dict 无悬空键且前向走通
  - test_hyperconnection_residual_math_parity 验证 HyperConnection 作为 attn_residual/mlp_residual 时与 GLM-5.3 mHC hc_pre/hc_post 参考流程数值一致
  - test_carry_forwarding_and_next_carry 验证声明 accepts_carry=True 的 self_attn 收到 carry 且 layer_extra 进入 LayerForwardOutput.next_carry，未声明者不传该形参
  - test_attention_module_explicit_carry_contract 验证 AttentionModule 协议默认 False，仅显式声明 accepts_carry=True 的注意力经 StandardDecoderLayer 路由 carry
  - test_compile_fullgraph_and_resolver_downgrade 验证公开层 forward 编译路径 fullgraph=True 可追踪执行，且 ModuleCompiler 对含 GDN/KDA 子树实例自动降级 fullgraph=False
  - test_true_async_domino_hyperconnection_parity 验证绕过 NaiveDispatcher 同步回退的真实异步 Domino（pre_dispatch async_op=True + forward_domino）与 HyperConnection 前反向一致
  - test_domino_shared_non_list_carry 验证 MoE Domino 路径对非 list 共享 carry 广播到每个微批并逐微批回传 next_carry
  - test_init_guards_and_dense_hidden_factor 验证空层与 MoE hidden_factor 非法组合 fail-fast，以及 Dense hidden_factor 缩放分支输出
"""

from __future__ import annotations

from collections.abc import Sequence
from types import MethodType
from typing import Any, ClassVar, cast

import pytest
import torch
from torch import nn

from xtuner.v1.data_proto import SequenceContext
from xtuner.v1.model.core.runtime_compile import ModuleCompiler
from xtuner.v1.module.attention.gated_deltanet import GatedDeltaNet
from xtuner.v1.module.attention.kda import KimiDeltaAttention
from xtuner.v1.module.attention.mha import MHAConfig, MultiHeadAttention
from xtuner.v1.module.decoder_layer import (
    AttentionOutput,
    DenseMLPConfig,
    LayerForwardOutput,
    MoEFFN,
    MoEFFNConfig,
    PlainResidual,
    StandardDecoderLayer,
)
from xtuner.v1.module.decoder_layer.contract import AttentionModule
from xtuner.v1.module.residual import HyperConnection
from xtuner.v1.module.residual.mhc import hc_post, hc_pre
from xtuner.v1.module.rms_norm import RMSNorm
from xtuner.v1.module.router import NoAuxRouterConfig
from xtuner.v1.ops.base import OpBackendConfig
from xtuner.v1.utils.init_weight import default_init_weights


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


class _CarryAttention(nn.Module):
    accepts_carry = True

    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.seen_carry: list[Any] = []

    def forward(
        self,
        hidden_states: torch.Tensor,
        *,
        position_embeddings: Any = None,
        seq_ctx: Any = None,
        carry: Any = None,
    ) -> AttentionOutput:
        self.seen_carry.append(carry)
        tag = carry.get("tag") if isinstance(carry, dict) else None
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
        assert isinstance(layer.attn_residual, PlainResidual) and isinstance(layer.mlp_residual, PlainResidual)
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

    def test_moe_single_batch_inline_self_mlp_call(self) -> None:
        # 验证 MoE 单批内联直调 self.mlp 模块 forward 并返回 router_results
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
        try:
            h = torch.randn(1, 10, 32, requires_grad=True)
            out = layer(h, seq_ctx=_make_seq_ctx(10), position_embeddings=None)
        finally:
            handle.remove()
        assert calls == ["mlp_forward"]
        assert isinstance(out, LayerForwardOutput) and isinstance(out.hidden_states, torch.Tensor)
        assert out.router_results is not None
        assert out.router_results["router_weights"].shape[-1] == 8
        assert out.hidden_states.shape == (1, 10, 32)
        out.hidden_states.sum().backward()
        assert h.grad is not None

    def test_moe_domino_parity_and_pure_moe(self) -> None:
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
            mlp_residual=HyperConnection(h_dim),
        )
        assert attn_only.mlp is None and attn_only.post_attention_layernorm is None
        assert attn_only.mlp_output_norm is None and attn_only.mlp_residual is None
        assert attn_only.self_attn is not None
        keys_a = list(attn_only.state_dict().keys())
        assert keys_a and all(not k.startswith(("mlp.", "mlp_residual.", "post_attention_layernorm.")) for k in keys_a)
        out_a = attn_only(torch.randn(1, 4, h_dim), seq_ctx=_make_seq_ctx(4), position_embeddings=None)
        assert out_a.hidden_states.shape == (1, 4, h_dim)

    def test_hyperconnection_residual_math_parity(self) -> None:
        # 验证 HyperConnection 作为 attn_residual/mlp_residual 时与 GLM-5.3 mHC hc_pre/hc_post 参考流程数值一致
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
            mlp_residual=hc_f,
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
        assert streams.grad is not None and ref_a.grad is not None
        assert ref_a.grad.norm().item() > 0
        torch.testing.assert_close(streams.grad, ref_a.grad, rtol=1e-4, atol=1e-5)
        assert hc_a.fp32_param_names == ("base", "scale")

    def test_carry_forwarding_and_next_carry(self) -> None:
        # 验证声明 accepts_carry=True 的 self_attn 收到 carry 且 layer_extra 进入 LayerForwardOutput.next_carry，未声明者不传该形参
        h_dim = 16
        ctx_attn = _CarryAttention(h_dim)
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
            carry=[lc0, lc1],
        )
        assert ctx_attn.seen_carry == [lc0, lc1]
        assert [o.next_carry for o in outs] == ["first", "second"]

        # 仅在 forward 签名中带 carry 但未声明 accepts_carry=True 的注意力不接收 carry（零 inspect 反射）
        class _UndeclaredCarryAttn(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.proj = nn.Linear(h_dim, h_dim, bias=False)
                self.seen: list[Any] = []

            def forward(
                self,
                hidden_states: torch.Tensor,
                *,
                position_embeddings: Any = None,
                seq_ctx: Any = None,
                carry: Any = "UNSET",
            ) -> AttentionOutput:
                self.seen.append(carry)
                return AttentionOutput(projected_output=self.proj(hidden_states))

        undeclared = _UndeclaredCarryAttn()
        undeclared_layer = StandardDecoderLayer(
            layer_idx=0,
            attention=undeclared,
            mlp=nn.Linear(h_dim, h_dim, bias=False),
        )
        undeclared_layer(torch.randn(1, 4, h_dim), seq_ctx=_make_seq_ctx(4), position_embeddings=None, carry=lc0)
        assert undeclared.seen == ["UNSET"]

        # 不支持 carry 的 self_attn（标准 MHA）收到外部 carry 时不触发 TypeError
        mha_layer = StandardDecoderLayer(
            layer_idx=0,
            attention=_make_mha(h_dim),
            mlp=DenseMLPConfig(hidden_size=h_dim, intermediate_size=32, hidden_act="silu").build(),
            input_layernorm=RMSNorm(h_dim),
            post_attention_layernorm=RMSNorm(h_dim),
        )
        res = mha_layer(torch.randn(1, 4, h_dim), seq_ctx=_make_seq_ctx(4), position_embeddings=None, carry=lc0)
        assert res.hidden_states.shape == (1, 4, h_dim)

    def test_attention_module_explicit_carry_contract(self) -> None:
        # 验证 AttentionModule 协议默认 accepts_carry=False 不路由 carry，子类显式声明 True 时经 StandardDecoderLayer 路由 carry
        assert AttentionModule.accepts_carry is False

        class _DefaultCarryAttn(nn.Module, AttentionModule):
            def __init__(self) -> None:
                super().__init__()
                self.proj = nn.Linear(16, 16, bias=False)
                self.seen: list[Any] = []

            def forward(
                self,
                hidden_states: torch.Tensor,
                *,
                position_embeddings: Any = None,
                seq_ctx: Any = None,
                carry: Any = "UNSET",
            ) -> AttentionOutput:
                self.seen.append(carry)
                return AttentionOutput(projected_output=self.proj(hidden_states), layer_extra=carry)

        class _ExplicitCarryAttn(_DefaultCarryAttn):
            accepts_carry: ClassVar[bool] = True

        default_attn = _DefaultCarryAttn()
        assert isinstance(default_attn, AttentionModule)
        default_layer = StandardDecoderLayer(layer_idx=0, attention=default_attn, mlp=None)
        default_out = default_layer(
            torch.randn(1, 4, 16), seq_ctx=_make_seq_ctx(4), position_embeddings=None, carry={"tag": "ignored"}
        )
        assert default_attn.seen == ["UNSET"] and default_out.next_carry == "UNSET"

        explicit_attn = _ExplicitCarryAttn()
        assert isinstance(explicit_attn, AttentionModule) and explicit_attn.accepts_carry is True
        explicit_layer = StandardDecoderLayer(layer_idx=0, attention=explicit_attn, mlp=None)
        explicit_out = explicit_layer(
            torch.randn(1, 4, 16), seq_ctx=_make_seq_ctx(4), position_embeddings=None, carry={"tag": "routed"}
        )
        assert explicit_attn.seen == [{"tag": "routed"}]
        assert explicit_out.next_carry == {"tag": "routed"}

    def test_compile_fullgraph_and_resolver_downgrade(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # 验证公开层 forward 编译路径 fullgraph=True 可追踪执行，且 ModuleCompiler 对含 GDN/KDA 子树实例自动降级 fullgraph=False
        torch.manual_seed(16)
        h_dim = 32
        plain = StandardDecoderLayer(
            layer_idx=0,
            attention=_make_mha(h_dim, head_dim=8),
            mlp=DenseMLPConfig(hidden_size=h_dim, intermediate_size=64, hidden_act="silu").build(),
            input_layernorm=RMSNorm(h_dim),
            post_attention_layernorm=RMSNorm(h_dim),
        )
        moe_layer = StandardDecoderLayer(
            layer_idx=0,
            attention=_make_mha(h_dim, head_dim=8),
            mlp=_make_moe_ffn(h_dim, n_experts=4),
            input_layernorm=RMSNorm(h_dim),
            post_attention_layernorm=RMSNorm(h_dim),
        )
        h = torch.randn(1, 8, h_dim)
        sc = _make_seq_ctx(8)
        pos = (torch.randn(1, 8, 8), torch.randn(1, 8, 8))

        c_dense = torch.compile(plain.forward, fullgraph=True)
        torch.testing.assert_close(
            c_dense(h, seq_ctx=sc, position_embeddings=pos).hidden_states,
            plain(h, seq_ctx=sc, position_embeddings=pos).hidden_states,
            rtol=1e-4,
            atol=1e-5,
        )
        # MoE 侧验证公开编译目标 MoEFFN.route 与 MoEFFN.shared_experts_forward 的 fullgraph 可追踪性
        # （不直接编译含 CPU group_gemm .tolist() 分发的 MoEFFN.forward 整体）
        moe_ffn = cast(MoEFFN, moe_layer.mlp)
        c_route = torch.compile(moe_ffn.route, fullgraph=True)
        route_eager = moe_ffn.route(h, sc)
        route_comp = c_route(h, sc)
        torch.testing.assert_close(route_comp["logits"], route_eager["logits"], rtol=1e-4, atol=1e-5)
        torch.testing.assert_close(route_comp["topk_weights"], route_eager["topk_weights"], rtol=1e-4, atol=1e-5)
        c_shared = torch.compile(moe_ffn.shared_experts_forward, fullgraph=True)
        shared_eager = moe_ffn.shared_experts_forward(h)
        shared_comp = c_shared(h)
        assert shared_eager is not None and shared_comp is not None
        torch.testing.assert_close(shared_comp, shared_eager, rtol=1e-4, atol=1e-5)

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
        compiler = ModuleCompiler()
        compiled_by_fullgraph: dict[bool, Any] = {}

        def spy_compile(fn: Any, **kwargs: Any) -> Any:
            fg = bool(kwargs.get("fullgraph", False))

            def wrapped(*args: Any, **kw: Any) -> Any:
                return fn(*args, **kw)

            wrapped.get_compiler_config = lambda: {}  # type: ignore[attr-defined]
            compiled_by_fullgraph[fg] = wrapped
            return wrapped

        from xtuner.v1.model.core.runtime_compile import clear_compiled_method_cache

        clear_compiled_method_cache()
        monkeypatch.setattr(torch, "compile", spy_compile)
        unbound = StandardDecoderLayer.forward
        canonical = f"{StandardDecoderLayer.__module__}.{StandardDecoderLayer.__qualname__}.forward"
        compiler.compile_overwrite(holder, canonical, {"fullgraph": True})
        assert StandardDecoderLayer.forward is unbound  # 类属性未被污染
        for inst in (plain, l_gdn, l_kda):
            bound = inst.__dict__["forward"]
            assert isinstance(bound, MethodType) and bound.__self__ is inst
        assert plain.__dict__["forward"].__func__ is compiled_by_fullgraph[True]
        assert l_gdn.__dict__["forward"].__func__ is compiled_by_fullgraph[False]
        assert l_kda.__dict__["forward"].__func__ is compiled_by_fullgraph[False]
        # 公开 __call__ 派发实例绑定后的 forward，验证降级绑定真实可执行且输出形状正确
        assert plain(h, seq_ctx=sc, position_embeddings=pos).hidden_states.shape == (1, 8, h_dim)

    def test_true_async_domino_hyperconnection_parity(self, monkeypatch: pytest.MonkeyPatch) -> None:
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
            mlp_residual=HyperConnection(h_dim, hc_mult=4),
        ).to(device="cpu", dtype=torch.float32)
        # HyperConnection 构造时 fn=0 占位（init_weights 才按 normal_ 初始化）；显式初始化后所有参数梯度非零非平凡
        default_init_weights(layer)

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
        assert x1r.grad is not None and x2r.grad is not None
        assert x1r.grad.norm().item() > 0 and x2r.grad.norm().item() > 0
        torch.testing.assert_close(x1.grad, x1r.grad, rtol=0, atol=0)
        torch.testing.assert_close(x2.grad, x2r.grad, rtol=0, atol=0)
        for g_dom, g_ref in zip(dom_param_grads, [p.grad for p in layer.parameters()], strict=True):
            assert g_ref is not None
            assert g_ref.norm().item() > 0
            torch.testing.assert_close(g_dom, g_ref, rtol=1e-4, atol=1e-6)

    def test_domino_shared_non_list_carry(self) -> None:
        # 验证 MoE Domino 路径对非 list 共享 carry 广播到每个微批并逐微批回传 next_carry
        torch.manual_seed(18)
        h_dim = 16
        ctx_attn = _CarryAttention(h_dim)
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
            carry=shared_ctx,
        )
        assert isinstance(outs, list) and len(outs) == 2
        assert ctx_attn.seen_carry == [shared_ctx, shared_ctx]
        assert [o.next_carry for o in outs] == ["shared_tag", "shared_tag"]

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
