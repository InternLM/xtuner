"""自包含 ResidualConnector 公开行为测试索引。

TestResidualConnectors:
  - test_plain_residual_pre_post_contract: PlainResidual 单参 pre 与 post 残差加和及空 fp32_param_names
  - test_hyper_connection_matches_mhc_math: HyperConnection 复用 mhc.py 数学且绑定 norm_eps、无实例状态走私
  - test_single_pass_hc_forward_backward_and_init: SinglePassHC 流折叠/写回形状、参数梯度非零与 init_weights
  - test_precision_policy_discovers_local_fp32_params: PrecisionPolicy 递归发现局部 fp32_param_names 并决定存盘 dtype
  - test_hc_materializes_replicate_dtensor_params: HyperConnection/SinglePassHC 在编译边界外解开 Replicate DTensor
"""

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.tensor import DTensor, Replicate, distribute_tensor

from xtuner.v1.model_core.base import BaseModel, TransformerConfig
from xtuner.v1.module.attention import MHAConfig
from xtuner.v1.module.residual.hyper_connection import HyperConnection, SinglePassHC
from xtuner.v1.module.residual.mhc import MHCConfig, hc_post, hc_pre
from xtuner.v1.module_core.decoder_layer.residual_connector import PlainResidual, ResidualConnector


def _tiny_transformer_config() -> TransformerConfig:
    return TransformerConfig(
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


class TestResidualConnectors:
    """ResidualConnector 契约与精度策略集成测试。"""

    def test_plain_residual_pre_post_contract(self):
        # 验证 PlainResidual pre(x) 单参返回 (x, x)、post(delta, state) 返回 state + delta 且无参数
        r = PlainResidual()
        assert isinstance(r, ResidualConnector)
        x = torch.randn(2, 3, 8)
        y, state = r.pre(x)
        delta = torch.randn(2, 3, 8)
        out = r.post(delta, state)
        assert torch.equal(y, x)
        assert torch.equal(out, x + delta)
        assert list(r.parameters()) == []
        assert r.fp32_param_names == ()

    def test_hyper_connection_matches_mhc_math(self):
        # 验证 HyperConnection 与 mhc.py hc_pre/hc_post 数值一致、norm_eps 构造期绑定且 forward 不改实例状态
        torch.manual_seed(11)
        mhc_cfg = MHCConfig(hc_mult=4, hc_eps=1e-6, hc_sinkhorn_iters=3)
        hc = HyperConnection(16, mhc_cfg=mhc_cfg, norm_eps=1e-5)
        hc.init_weights()
        x = torch.randn(2, 5, 4, 16, requires_grad=True)
        delta = torch.randn(2, 5, 16)

        keys_before = set(hc.__dict__.keys())
        y, state = hc.pre(x)
        out = hc.post(delta, state)
        assert set(hc.__dict__.keys()) == keys_before

        y_ref, post_ref, comb_ref = hc_pre(
            x, hc.fn, hc.scale, hc.base, 4, 3, mhc_cfg.hc_eps, norm_eps=1e-5, projection_block_size=0
        )
        out_ref = hc_post(delta, x, post_ref, comb_ref)
        torch.testing.assert_close(y, y_ref, rtol=1e-6, atol=1e-6)
        torch.testing.assert_close(out, out_ref, rtol=1e-6, atol=1e-6)
        assert hc.norm_eps == 1e-5
        assert hc.fp32_param_names == ("base", "scale")

    def test_single_pass_hc_forward_backward_and_init(self):
        # 验证 SinglePassHC 4 流折叠回单流再写回 4 流的形状、fn/base/scale 梯度非零与初始化生效
        sp = SinglePassHC(16, hc_mult=4, norm_eps=1e-5, initializer_range=0.05)
        # meta 初始化前全零，init_weights 后非零
        assert torch.all(sp.fn == 0)
        sp.init_weights()
        assert torch.isfinite(sp.fn).all() and sp.fn.abs().sum() > 0
        assert torch.all(sp.base == 0) and torch.all(sp.scale == 1)

        x = torch.randn(2, 6, 4, 16, requires_grad=True)
        delta = torch.randn(2, 6, 16, requires_grad=True)
        keys_before = set(sp.__dict__.keys())
        y, state = sp.pre(x)
        out = sp.post(delta, state)
        assert set(sp.__dict__.keys()) == keys_before
        assert y.shape == (2, 6, 16) and out.shape == (2, 6, 4, 16)

        (y.square().mean() + out.square().mean()).backward()
        for p in (sp.fn, sp.base, sp.scale):
            assert p.grad is not None and p.grad.abs().sum() > 0
        assert x.grad is not None and x.grad.abs().sum() > 0
        assert sp.fp32_param_names == ("fn", "base", "scale")

    def test_precision_policy_discovers_local_fp32_params(self):
        # 验证真实 BaseModel.precision 递归收集连接器局部 fp32_param_names 且无需 attach_params 注入
        model = BaseModel(_tiny_transformer_config())
        model.r_plain = PlainResidual()
        model.r_mhc = HyperConnection(16, norm_eps=1e-5)
        model.r_single = SinglePassHC(16, norm_eps=1e-5)
        model.sync_precision()

        names = model.precision.param_names
        assert {"r_mhc.base", "r_mhc.scale"} <= names
        assert "r_mhc.fn" not in names
        assert {"r_single.fn", "r_single.base", "r_single.scale"} <= names
        assert all(not n.startswith("r_plain.") for n in names)

        assert model.precision.save_dtype("r_mhc.base", torch.bfloat16, is_buffer=False) == torch.float32
        assert model.precision.save_dtype("r_mhc.fn", torch.bfloat16, is_buffer=False) == torch.bfloat16
        assert model.precision.save_dtype("r_single.fn", torch.bfloat16, is_buffer=False) == torch.float32

    def test_hc_materializes_replicate_dtensor_params(self, tmp_path):
        # 验证参数为 Replicate DTensor 时连接器在编译边界外 materialize_full 正常前反向
        store_file = tmp_path / "gloo_init"
        own_pg = not dist.is_initialized()
        if own_pg:
            dist.init_process_group("gloo", rank=0, world_size=1, init_method=f"file://{store_file}")
        try:
            mesh = DeviceMesh("cpu", [0])
            hc = HyperConnection(8, hc_mult=4, norm_eps=1e-5)
            sp = SinglePassHC(8, hc_mult=4, norm_eps=1e-5)
            for m in (hc, sp):
                m.init_weights()
                for name in ("fn", "base", "scale"):
                    p = getattr(m, name)
                    m.register_parameter(
                        name, nn.Parameter(distribute_tensor(p.detach(), mesh, [Replicate()]), requires_grad=True)
                    )
            for m in (hc, sp):
                x = torch.randn(2, 3, 4, 8, requires_grad=True)
                y, state = m.pre(x)
                out = m.post(y * 0.5, state)
                assert not isinstance(out, DTensor)
                assert out.shape == (2, 3, 4, 8)
                assert torch.isfinite(out).all()
        finally:
            if own_pg and dist.is_initialized():
                dist.destroy_process_group()
