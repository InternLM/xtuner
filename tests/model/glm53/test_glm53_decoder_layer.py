"""GLM-5.3 的 StandardDecoderLayer + HyperConnection / PlainResidual 行为测试（替代已删除的 GLM5.3 私有层类）。

TestGlm53StandardDenseLayer
    test_forward_finite_and_shape_preserving  mHC 四流前向保持形状且数值有限
    test_plain_residual_matches_pre_norm_math  PlainResidual 等价标准 pre-norm 残差公式
    test_grad_flows_through_hc_params         梯度到达 attn_residual/ffn_residual 参数
TestGlm53StandardMoELayer
    test_mhc_moe_forward_and_grad             mHC MoE 前向与 hc/expert 梯度
    test_plain_residual_moe_forward_and_grad  PlainResidual MoE（MTP 形态）前向与梯度
TestGlm53DecoderLayerNormEpsilon
    test_configured_epsilon_matches_hf_residual_mix  两个 mHC 入口的 norm_eps 与 HF 混合参考一致
TestGlm53DecoderLayerCompile
    test_dense_layer_forward_compiles_with_dynamic_cu_seqlens  动态 cu_seqlens 下 _forward_non_moe 可编译
"""

import pytest
import torch

from xtuner.v1.data_proto import SequenceContext
from xtuner.v1.module import KDAConfig, RMSNorm
from xtuner.v1.module.residual.hyper_connection import HyperConnection
from xtuner.v1.module.residual.mhc import MHCConfig
from xtuner.v1.module.router.noaux_router import NoAuxRouterConfig
from xtuner.v1.module_core.decoder_layer.dense_mlp import DenseMLPConfig
from xtuner.v1.module_core.decoder_layer.moe_components import MoEActFnConfig
from xtuner.v1.module_core.decoder_layer.moe_ffn import MoEFFNConfig
from xtuner.v1.module_core.decoder_layer.residual_connector import PlainResidual, ResidualConnector
from xtuner.v1.module_core.decoder_layer.standard_decoder_layer import StandardDecoderLayer


HIDDEN = 256
HC_MULT = 4


def _seq_ctx(seq_len: int, device: str) -> SequenceContext:
    return SequenceContext.from_input_ids((torch.zeros(1, seq_len, dtype=torch.long),), device=device)


def _residuals(mhc_cfg: MHCConfig | None, rms_norm_eps: float) -> tuple[ResidualConnector, ResidualConnector]:
    if mhc_cfg is None:
        return PlainResidual(), PlainResidual()
    return (
        HyperConnection(HIDDEN, mhc_cfg=mhc_cfg, norm_eps=rms_norm_eps),
        HyperConnection(HIDDEN, mhc_cfg=mhc_cfg, norm_eps=rms_norm_eps),
    )


def _make_dense_layer(mhc_cfg: MHCConfig | None, rms_norm_eps: float = 1e-6) -> StandardDecoderLayer:
    attn_res, ffn_res = _residuals(mhc_cfg, rms_norm_eps)
    return StandardDecoderLayer(
        layer_idx=0,
        attention=KDAConfig(num_heads=8, head_dim=32, conv_kernel_size=4, gate_lower_bound=-5.0).build(
            hidden_size=HIDDEN, layer_idx=0
        ),
        mlp=DenseMLPConfig(hidden_size=HIDDEN, intermediate_size=512, hidden_act="silu").build(),
        input_layernorm=RMSNorm(HIDDEN, eps=rms_norm_eps),
        post_attention_layernorm=RMSNorm(HIDDEN, eps=rms_norm_eps),
        attn_residual=attn_res,
        ffn_residual=ffn_res,
    )


def _make_moe_layer(mhc_cfg: MHCConfig | None, rms_norm_eps: float = 1e-6) -> StandardDecoderLayer:
    attn_res, ffn_res = _residuals(mhc_cfg, rms_norm_eps)
    return StandardDecoderLayer(
        layer_idx=0,
        attention=KDAConfig(num_heads=8, head_dim=32, conv_kernel_size=4, gate_lower_bound=-5.0).build(
            hidden_size=HIDDEN, layer_idx=0
        ),
        mlp=MoEFFNConfig(
            hidden_size=HIDDEN,
            moe_intermediate_size=128,
            n_routed_experts=4,
            num_experts_per_tok=2,
            n_shared_experts=1,
            hidden_act="silu",
            router_config=NoAuxRouterConfig(
                scoring_func="sigmoid", router_scaling_factor=1.0, norm_topk_prob=True, n_group=1, topk_group=1
            ),
            moe_act_fn_cfg=MoEActFnConfig(act_type="swiglu"),
            dispatcher=None,
        ).build(layer_idx=0),
        input_layernorm=RMSNorm(HIDDEN, eps=rms_norm_eps),
        post_attention_layernorm=RMSNorm(HIDDEN, eps=rms_norm_eps),
        attn_residual=attn_res,
        ffn_residual=ffn_res,
    )


def _init_layer(layer: StandardDecoderLayer, seed: int = 0) -> StandardDecoderLayer:
    torch.manual_seed(seed)
    with torch.no_grad():
        for name, param in layer.named_parameters():
            if name.endswith("base"):
                param.zero_()
            elif param.ndim == 1 and ("norm" in name or name.endswith("scale")):
                param.fill_(1.0)
            else:
                param.normal_(mean=0.0, std=0.02)
    return layer


@pytest.mark.gpu
class TestGlm53StandardDenseLayer:
    """StandardDecoderLayer + HyperConnection / PlainResidual 的稠密层公开行为。"""

    def test_forward_finite_and_shape_preserving(self):
        # mHC 四流输入经 StandardDecoderLayer 前向后保持四流形状且有限
        layer = _init_layer(_make_dense_layer(MHCConfig(hc_mult=HC_MULT, hc_eps=1e-6, hc_sinkhorn_iters=20))).cuda()
        streams = torch.randn(1, 16, HC_MULT, HIDDEN, device="cuda", dtype=torch.float32) * 0.1
        out = layer(streams, position_embeddings=None, seq_ctx=_seq_ctx(16, "cuda"))
        assert out.hidden_states.shape == streams.shape
        assert torch.isfinite(out.hidden_states).all()

    def test_plain_residual_matches_pre_norm_math(self):
        # PlainResidual 路径严格等价于 x + attn(norm(x)) -> + mlp(norm(...))
        layer = _init_layer(_make_dense_layer(None)).cuda()
        layer.train()
        streams = torch.randn(1, 16, HIDDEN, device="cuda", dtype=torch.float32)
        seq_ctx = _seq_ctx(16, "cuda")
        pos = (torch.zeros(1, 16, 32, device="cuda"), torch.ones(1, 16, 32, device="cuda"))
        out = layer(streams, position_embeddings=pos, seq_ctx=seq_ctx).hidden_states

        attn_out = layer.self_attn(
            layer.input_layernorm(streams), position_embeddings=pos, seq_ctx=seq_ctx
        ).projected_output
        h = streams + attn_out
        expected = h + layer.mlp(layer.post_attention_layernorm(h))
        torch.testing.assert_close(out, expected, rtol=1e-5, atol=1e-6)

    def test_grad_flows_through_hc_params(self):
        # 反向梯度可到达 attn_residual / ffn_residual 的 fn/base/scale
        layer = _init_layer(_make_dense_layer(MHCConfig(hc_mult=HC_MULT))).cuda()
        layer.train()
        streams = (torch.randn(1, 16, HC_MULT, HIDDEN, device="cuda") * 0.1).requires_grad_(True)
        out = layer(streams, position_embeddings=None, seq_ctx=_seq_ctx(16, "cuda")).hidden_states
        out.float().square().mean().backward()
        for site in ("attn_residual", "ffn_residual"):
            res = getattr(layer, site)
            for p in (res.fn, res.base, res.scale):
                assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0
        assert streams.grad is not None and torch.isfinite(streams.grad).all()


@pytest.mark.gpu
class TestGlm53StandardMoELayer:
    """StandardDecoderLayer + MoEFFN 在 mHC 与 PlainResidual 两种形态下的行为。"""

    def test_mhc_moe_forward_and_grad(self):
        # mHC MoE 层前向有限，梯度到达 mHC 参数与 routed expert 权重
        layer = _init_layer(_make_moe_layer(MHCConfig(hc_mult=HC_MULT))).cuda().to(torch.bfloat16)
        layer.train()
        streams = torch.randn(1, 16, HC_MULT, HIDDEN, device="cuda", dtype=torch.bfloat16) * 0.1
        out = layer(streams, position_embeddings=None, seq_ctx=_seq_ctx(16, "cuda")).hidden_states
        assert out.shape == streams.shape and torch.isfinite(out).all()
        out.float().square().mean().backward()
        assert layer.attn_residual.fn.grad is not None and torch.isfinite(layer.attn_residual.fn.grad).all()
        assert layer.ffn_residual.fn.grad is not None and torch.isfinite(layer.ffn_residual.fn.grad).all()
        assert layer.mlp.experts.fused_w1w3.weight.grad is not None

    def test_plain_residual_moe_forward_and_grad(self):
        # PlainResidual MoE 层（与 MTP 物理层同构）不含 mHC 参数且梯度正常
        layer = _init_layer(_make_moe_layer(None)).cuda().to(torch.bfloat16)
        layer.train()
        assert isinstance(layer.attn_residual, PlainResidual) and isinstance(layer.ffn_residual, PlainResidual)
        assert not any(
            name.endswith((".base", ".scale")) or ".fn" in name for name, _ in layer.attn_residual.named_parameters()
        )
        x = torch.randn(1, 16, HIDDEN, device="cuda", dtype=torch.bfloat16)
        out = layer(x, position_embeddings=None, seq_ctx=_seq_ctx(16, "cuda")).hidden_states
        out.float().square().mean().backward()
        assert layer.mlp.experts.fused_w1w3.weight.grad is not None
        assert layer.mlp.experts.fused_w2.weight.grad is not None


@pytest.mark.gpu
class TestGlm53DecoderLayerNormEpsilon:
    """对照 HF HyperConnection 参考验证两个 mHC 入口的 epsilon 接线。"""

    @pytest.mark.parametrize("kind", ["dense", "moe"])
    @pytest.mark.parametrize("active_site", ["attn", "ffn"])
    @torch.no_grad()
    def test_configured_epsilon_matches_hf_residual_mix(self, kind: str, active_site: str) -> None:
        # 将真实子模块输出置零，单独观测 mHC 残差；另一站点置近似恒等混合，避免抹去误差
        from transformers.models.glm5_next.configuration_glm5_next import Glm5NextTextConfig
        from transformers.models.glm5_next.modeling_glm5_next import Glm5NextTextHyperConnection

        torch.manual_seed(17)
        norm_eps = 1e-5
        mhc_cfg = MHCConfig(hc_mult=HC_MULT)
        if kind == "dense":
            layer = _make_dense_layer(mhc_cfg, rms_norm_eps=norm_eps).cuda()
            layer.mlp.down_proj.weight.zero_()  # type: ignore[operator, union-attr]
        else:
            layer = _make_moe_layer(mhc_cfg, rms_norm_eps=norm_eps).cuda().to(torch.bfloat16)
            _init_layer(layer, seed=0)
            for p in layer.mlp.experts.fused_w2.parameters():  # type: ignore[union-attr]
                p.zero_()
            layer.mlp.shared_experts.down_proj.weight.zero_()  # type: ignore[operator, union-attr]
        layer.self_attn.o_proj.weight.zero_()  # type: ignore[operator, union-attr]
        references = []
        for site in ("attn_residual", "ffn_residual"):
            res = getattr(layer, site)
            res.scale.fill_(1.0)
            if site == f"{active_site}_residual":
                res.fn.normal_(std=0.1)
                res.base.normal_(std=0.1)
            else:
                res.fn.zero_()
                res.base.zero_()
                res.base[2 * HC_MULT :].view(HC_MULT, HC_MULT).fill_(-10.0).fill_diagonal_(10.0)
            reference = Glm5NextTextHyperConnection(
                Glm5NextTextConfig(
                    hidden_size=HIDDEN,
                    hc_mult=HC_MULT,
                    hc_eps=mhc_cfg.hc_eps,
                    hc_sinkhorn_iters=mhc_cfg.hc_sinkhorn_iters,
                    rms_norm_eps=norm_eps,
                )
            ).cuda()
            reference.fn.copy_(res.fn)
            reference.base.copy_(res.base)
            reference.scale.copy_(res.scale)
            references.append(reference)

        dtype = layer.self_attn.o_proj.weight.dtype  # type: ignore[union-attr]
        streams = torch.randn(1, 9, HC_MULT, HIDDEN, device="cuda", dtype=dtype) * 0.001  # type: ignore[arg-type]
        actual = layer(streams, position_embeddings=None, seq_ctx=_seq_ctx(9, "cuda")).hidden_states
        expected = streams
        for reference in references:
            _, combination, _ = reference(expected.float())
            expected = torch.matmul(combination.transpose(-1, -2), expected.float()).to(dtype)  # type: ignore[arg-type]
        atol = torch.finfo(dtype).eps * streams.abs().max().item() if kind == "moe" else 1e-8  # type: ignore[arg-type]
        torch.testing.assert_close(actual, expected, atol=atol, rtol=0)


@pytest.mark.gpu
class TestGlm53DecoderLayerCompile:
    """torch.compile 下含 KDA 的 StandardDecoderLayer。"""

    def test_dense_layer_forward_compiles_with_dynamic_cu_seqlens(self):
        # 动态 cu_seqlens 下 StandardDecoderLayer._forward_non_moe 以 fullgraph=False 编译前向一致
        layer = (
            _init_layer(_make_dense_layer(MHCConfig(hc_mult=HC_MULT, hc_sinkhorn_iters=2))).cuda().to(torch.bfloat16)
        )
        layer.train()
        seq_len = 128
        streams = torch.randn(1, seq_len, HC_MULT, HIDDEN, device="cuda", dtype=torch.bfloat16)
        seq_ctx = _seq_ctx(seq_len, "cuda")
        torch._dynamo.mark_dynamic(seq_ctx.cu_seq_lens_q, 0)
        torch._dynamo.mark_dynamic(seq_ctx.cu_seq_lens_k, 0)
        assert seq_ctx.cu_seq_lens_q_cpu is not None
        torch._dynamo.mark_dynamic(seq_ctx.cu_seq_lens_q_cpu, 0)

        compiled = torch.compile(StandardDecoderLayer._forward_non_moe, fullgraph=False)
        out = compiled(layer, streams, seq_ctx=seq_ctx, pos_emb=None).hidden_states
        eager = layer(streams, position_embeddings=None, seq_ctx=seq_ctx).hidden_states

        assert out.shape == streams.shape
        assert torch.isfinite(out).all()
        torch.testing.assert_close(out, eager, rtol=1e-2, atol=1e-2)
