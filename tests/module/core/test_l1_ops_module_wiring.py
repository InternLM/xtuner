"""Slice 2B（D4-Part1）L1 算子回接公共模块与 SP halo exchange Good Tests。

- TestActFnModuleWiring
  - test_dense_mlp_moemlp_and_moe_block_use_resolved_act_op  DenseMLP/MoEMLP/MoEBlock 在默认与 XTUNER_HF_IMPL=true 下走 resolve_act_op 且保留门控/非门控语义
  - test_moe_block_live_hf_oracle_toggle  MoEBlock/MoEMLP 构造期保留生产后端，forward 按 XTUNER_HF_IMPL 实时切回 oracle_op
  - test_act_fn_modules_compile_fullgraph  DenseMLP/MoEMLP 在 fullgraph=True 下无断图
- TestRoPEModuleWiring
  - test_mla_and_rope_apply_use_resolved_rope_op  MLA 构造解析 RoPEOp、mla_apply_rotary_pos_emb 布局逐位不变且 rope.apply_rotary_pos_emb 可全图编译
  - test_mla_forward_exercises_rope_op_under_oracle  MLA 公开 forward 在默认与 XTUNER_HF_IMPL=true 下均走解析后的 RoPE
- TestGroupGemmModuleWiring
  - test_grouped_linear_uses_group_gemm_op_and_bias  GroupedLinear 走解析 GroupGemmOp，bias 与梯度保持正确
- TestCausalConvModuleWiring
  - test_kda_gated_deltanet_resolve_causal_conv_op   KDA/GatedDeltaNet 构造解析 CausalConv1dOp 且在默认与 XTUNER_HF_IMPL=true 下公开 forward 可运行
  - test_kda_gated_deltanet_sp_halo_matches_single_rank  2 进程 gloo 上 KDA(fla SP)/GDN SP 卷积含 halo exchange 前反向与单卡一致
- TestDispatcherPermuteWiring
  - test_dispatcher_resolves_moe_permute_op  NaiveDispatcher 走 resolve_moe_permute_op 并在默认与 XTUNER_HF_IMPL=true 下前反向等价
  - test_dispatcher_expert_order_live_toggle  NaiveDispatcher 按 XTUNER_HF_IMPL 实时切换专家序合并且与显式 sum_in_expert_order 逐位一致
- TestChunkOpModuleWiring
  - test_kda_and_gdn_cpu_forward_backward_with_fla_blocked  fla 被屏蔽时 KDA/GDN 在 CPU 解析 TORCH_CHUNK_* 并完成前反向且梯度非零
  - test_kda_and_gdn_cpu_input_falls_back_from_fla_op  chunk_*_op 为 FLA 算子时 CPU 输入自动走 oracle_op 回退且不报错
  - test_kda_and_gdn_default_device_fla_dep_unavailable_fallback  默认 device=None 且 OptionalDep 缓存重置/fla 不可用时回退 TORCH_CHUNK_*
  - test_torch_fused_kda_gate_without_fla_subprocess  纯 PyTorch torch_fused_kda_gate 在无 fla 新子进程中可导入、前反向且不初始化 CUDA
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from xtuner.v1.data_proto import SequenceContext
from xtuner.v1.module.attention import mla as mla_mod
from xtuner.v1.module.attention.gated_deltanet import GatedDeltaNet, GatedDeltaNetConfig
from xtuner.v1.module.attention.kda import KDAConfig, KimiDeltaAttention
from xtuner.v1.module.attention.mla import MLAConfig, mla_apply_rotary_pos_emb
from xtuner.v1.module.decoder_layer.dense_mlp import DenseMLPConfig
from xtuner.v1.module.decoder_layer.moe_components import MoEActFnConfig, MoEBlock, MoEMLP
from xtuner.v1.module.dispatcher.base import NaiveDispatcher
from xtuner.v1.module.grouped_linear.moe_group_linear import GroupedLinear
from xtuner.v1.module.rope.rope import apply_rotary_pos_emb
from xtuner.v1.ops import (
    ActFnOp,
    CausalConv1dOp,
    GroupGemmOp,
    MoEPermuteOp,
    OpBackendConfig,
    RoPEOp,
    resolve_causal_conv1d_op,
    resolve_group_gemm_op,
)
from xtuner.v1.ops.causal_conv1d import TORCH_CAUSAL_CONV1D
from xtuner.v1.ops.gated_deltanet import FLA_CHUNK_GATED_DELTA_RULE, TORCH_CHUNK_GATED_DELTA_RULE
from xtuner.v1.ops.kda import FLA_CHUNK_KDA, TORCH_CHUNK_KDA
from xtuner.v1.ops.moe import TORCH_GROUP_GEMM, TORCH_MOE_PERMUTE
from xtuner.v1.ops.rotary_emb import INTERLEAVED_ROPE


_REPO_ROOT = Path(__file__).resolve().parents[3]


def _set_env(monkeypatch, value: str | None) -> None:
    if value is None:
        monkeypatch.delenv("XTUNER_HF_IMPL", raising=False)
    else:
        monkeypatch.setenv("XTUNER_HF_IMPL", value)


def _init_params(module: nn.Module, seed: int = 0) -> None:
    torch.manual_seed(seed)
    for p in module.parameters():
        if p.requires_grad:
            nn.init.normal_(p, std=0.15)


class TestActFnModuleWiring:
    """验证 ActFnOp 经公共 MLP/MoE 模块的真实调用路径。"""

    def test_dense_mlp_moemlp_and_moe_block_use_resolved_act_op(self, monkeypatch) -> None:
        # 验证默认与 XTUNER_HF_IMPL=true 下 DenseMLP/MoEMLP/MoEBlock 使用 resolve_act_op 并保留原数学语义
        for env_value in (None, "true"):
            _set_env(monkeypatch, env_value)
            torch.manual_seed(1)
            x = torch.randn(3, 4)

            mlp = DenseMLPConfig(hidden_size=4, intermediate_size=6, hidden_act="silu", swiglu_limit=2.0).build()
            _init_params(mlp, 2)
            assert isinstance(mlp.act_op, ActFnOp) and mlp.gate_proj is not None
            expected = mlp.down_proj(F.silu(mlp.gate_proj(x).clamp(max=2.0)) * mlp.up_proj(x).clamp(min=-2.0, max=2.0))
            torch.testing.assert_close(mlp(x), expected, atol=0, rtol=0)

            ungated = DenseMLPConfig(hidden_size=4, intermediate_size=6, is_gated=False, hidden_act="gelu").build()
            _init_params(ungated, 3)
            assert ungated.gate_proj is None and isinstance(ungated.act_op, ActFnOp)
            torch.testing.assert_close(ungated(x), ungated.down_proj(F.gelu(ungated.up_proj(x))), atol=0, rtol=0)

            shared = MoEMLP(
                hidden_size=4,
                n_shared_experts=1,
                moe_intermediate_size=6,
                hidden_act="silu",
                swiglu_limit=2.0,
                act_in_fp32=True,
            )
            _init_params(shared, 4)
            assert isinstance(shared.act_op, ActFnOp)
            expected_shared = shared.down_proj(
                (
                    F.silu(shared.gate_proj(x).float().clamp(max=2.0))
                    * shared.up_proj(x).float().clamp(min=-2.0, max=2.0)
                ).to(x.dtype)
            )
            torch.testing.assert_close(shared(x), expected_shared, atol=0, rtol=0)
            # 自定义二参 callable seam 仍可替换 MoEMLP.act_fn
            shared.act_fn = lambda gate, up: gate * up
            torch.testing.assert_close(shared(x), shared.down_proj(shared.gate_proj(x) * shared.up_proj(x)))

            act_cfg = MoEActFnConfig(act_type="clamped_swiglu_fp32", clip_limit=2.0)
            act_op = act_cfg.build(device="cpu")
            assert isinstance(act_op, ActFnOp) and act_op.takes_router_weights
            fused = (torch.randn(6, 8) * 4).requires_grad_(True)
            rw = torch.rand(6, requires_grad=True)
            out = act_op(fused, split_dim=-1, router_weights=rw)
            gate, up = fused.chunk(2, dim=-1)
            ref = (
                (F.silu(gate.float().clamp(max=2.0)) * up.float().clamp(min=-2.0, max=2.0)) * rw.float().unsqueeze(-1)
            ).to(fused.dtype)
            torch.testing.assert_close(out, ref, atol=0, rtol=0)
            out.float().sum().backward()
            assert fused.grad is not None and rw.grad is not None

            block = MoEBlock(
                hidden_size=4,
                moe_intermediate_size=4,
                n_routed_experts=2,
                moe_act_fn_cfg=MoEActFnConfig(act_type="clamped_swiglu_fp32", clip_limit=2.0),
                op_cfg=OpBackendConfig(group_gemm="torch"),
                device="cpu",
            )
            _init_params(block, 5)
            assert isinstance(block.moe_act, ActFnOp)
            pw = torch.rand(6)
            out_plain = block(torch.randn(6, 4), torch.tensor([3, 3]))
            out_weighted = block(torch.randn(6, 4), torch.tensor([3, 3]), permuted_weights=pw)
            assert out_plain.shape == (6, 4) and out_weighted.shape == (6, 4)
            assert block.non_gated_act is None and block.fused_w1 is None

            ungated_block = MoEBlock(
                hidden_size=4,
                moe_intermediate_size=4,
                n_routed_experts=2,
                is_gated=False,
                op_cfg=OpBackendConfig(group_gemm="torch"),
                device="cpu",
            )
            _init_params(ungated_block, 6)
            assert isinstance(ungated_block.non_gated_act, ActFnOp) and ungated_block.fused_w1 is not None
            xb = torch.randn(6, 4)
            tpe = torch.tensor([3, 3])
            out = ungated_block(xb, tpe)
            w1 = ungated_block.fused_w1.weight.view(2, 4, 4)
            w2 = ungated_block.fused_w2.weight.view(2, 4, 4)
            ref_out = torch.cat(
                [
                    F.linear(F.relu(F.linear(xb[:3], w1[0])).square(), w2[0]),
                    F.linear(F.relu(F.linear(xb[3:], w1[1])).square(), w2[1]),
                ],
                dim=0,
            )
            torch.testing.assert_close(out, ref_out, atol=0, rtol=0)

    def test_moe_block_live_hf_oracle_toggle(self, monkeypatch) -> None:
        # 验证 MoEBlock/MoEMLP 构造期忽略瞬时 XTUNER_HF_IMPL 保留生产后端，forward 按开关实时切回 oracle_op
        _set_env(monkeypatch, "true")
        cfg = MoEActFnConfig(act_type="clamped_swiglu_fp32", clip_limit=2.0)
        oracle_built = MoEBlock(
            hidden_size=4,
            moe_intermediate_size=4,
            n_routed_experts=2,
            moe_act_fn_cfg=cfg,
            op_cfg=OpBackendConfig(group_gemm="torch"),
            device="cpu",
        )
        shared_oracle_built = MoEMLP(
            hidden_size=4,
            n_shared_experts=1,
            moe_intermediate_size=4,
            hidden_act="silu",
            swiglu_limit=2.0,
            act_in_fp32=True,
        )
        _set_env(monkeypatch, None)
        prod_built = MoEBlock(
            hidden_size=4,
            moe_intermediate_size=4,
            n_routed_experts=2,
            moe_act_fn_cfg=cfg,
            op_cfg=OpBackendConfig(group_gemm="torch"),
            device="cpu",
        )
        shared_prod_built = MoEMLP(
            hidden_size=4,
            n_shared_experts=1,
            moe_intermediate_size=4,
            hidden_act="silu",
            swiglu_limit=2.0,
            act_in_fp32=True,
        )
        assert type(oracle_built.moe_act) is type(prod_built.moe_act)
        assert type(shared_oracle_built.act_op) is type(shared_prod_built.act_op)

        _init_params(prod_built, 8)
        oracle_calls: list[int] = []
        orig_oracle_op = prod_built.moe_act.oracle_op

        def spy_oracle_op():
            oracle_calls.append(1)
            return orig_oracle_op()

        monkeypatch.setattr(prod_built.moe_act, "oracle_op", spy_oracle_op)
        x = torch.randn(6, 4)
        tpe = torch.tensor([3, 3])
        pw = torch.rand(6)
        _set_env(monkeypatch, None)
        out_prod = prod_built(x, tpe, permuted_weights=pw)
        assert oracle_calls == []
        _set_env(monkeypatch, "true")
        out_oracle = prod_built(x, tpe, permuted_weights=pw)
        assert oracle_calls == [1]
        torch.testing.assert_close(out_oracle, out_prod, atol=0, rtol=0)

        if torch.cuda.is_available():
            # GPU 上默认解析为 TritonClampedSwiGLUFP32Op 且构造期不烘焙 XTUNER_HF_IMPL；对 CPU 张量不静默回退
            _set_env(monkeypatch, "true")
            cuda_oracle_built = MoEBlock(
                hidden_size=4,
                moe_intermediate_size=4,
                n_routed_experts=2,
                moe_act_fn_cfg=cfg,
                op_cfg=OpBackendConfig(group_gemm="torch"),
            )
            _set_env(monkeypatch, None)
            cuda_prod_built = MoEBlock(
                hidden_size=4,
                moe_intermediate_size=4,
                n_routed_experts=2,
                moe_act_fn_cfg=cfg,
                op_cfg=OpBackendConfig(group_gemm="torch"),
            )
            assert type(cuda_oracle_built.moe_act) is type(cuda_prod_built.moe_act)
            assert cuda_prod_built.moe_act.name == "triton_clamped_swiglu_fp32"
            _init_params(cuda_prod_built, 9)
            with pytest.raises((RuntimeError, ValueError)):
                cuda_prod_built(x, tpe, permuted_weights=pw)
            cuda_prod_built = cuda_prod_built.cuda()
            x_cu, tpe_cu, pw_cu = x.cuda(), tpe.cuda(), pw.cuda()
            out_cu_prod = cuda_prod_built(x_cu, tpe_cu, permuted_weights=pw_cu)
            _set_env(monkeypatch, "true")
            out_cu_oracle = cuda_prod_built(x_cu, tpe_cu, permuted_weights=pw_cu)
            torch.testing.assert_close(out_cu_oracle, out_cu_prod, atol=1e-5, rtol=1e-5)

    def test_act_fn_modules_compile_fullgraph(self, monkeypatch) -> None:
        # 验证 DenseMLP/MoEMLP 在 torch.compile(fullgraph=True) 下无断图且与 eager 输出一致
        _set_env(monkeypatch, None)
        mlp = DenseMLPConfig(hidden_size=4, intermediate_size=8, hidden_act="silu", swiglu_limit=2.0).build()
        shared = MoEMLP(
            hidden_size=4,
            n_shared_experts=1,
            moe_intermediate_size=8,
            hidden_act="silu",
            swiglu_limit=2.0,
            act_in_fp32=True,
        )
        x = torch.randn(2, 4)
        torch.testing.assert_close(torch.compile(mlp, fullgraph=True)(x), mlp(x), atol=1e-6, rtol=1e-5)
        torch.testing.assert_close(torch.compile(shared, fullgraph=True)(x), shared(x), atol=1e-6, rtol=1e-5)


class TestRoPEModuleWiring:
    """验证 RoPEOp 回接 MLA 与 rope.py apply helper。"""

    def test_mla_and_rope_apply_use_resolved_rope_op(self, monkeypatch) -> None:
        # 验证 MLA 解析 RoPEOp、HF 交织布局逐位保持，且 rope.apply_rotary_pos_emb 走解析器并可全图编译
        for env_value in (None, "true"):
            _set_env(monkeypatch, env_value)
            b, h, s, d = 1, 3, 5, 8
            q = torch.randn(b, h, s, d)
            k = torch.randn(b, s, 1, d).transpose(1, 2)
            pos = torch.arange(s, dtype=torch.float32).view(1, s, 1)
            ang = pos * torch.linspace(0.1, 0.9, d // 2).view(1, 1, -1)
            cos = torch.cat([ang.cos(), ang.cos()], dim=-1)
            sin = torch.cat([ang.sin(), ang.sin()], dim=-1)
            q_out, k_out = mla_apply_rotary_pos_emb(q, k, cos, sin)
            q_perm = q.view(b, h, s, d // 2, 2).transpose(4, 3).reshape(b, h, s, d)
            k_perm = k.view(b, 1, s, d // 2, 2).transpose(4, 3).reshape(b, 1, s, d)
            c, sn = cos.unsqueeze(1), sin.unsqueeze(1)
            rot = lambda t: torch.cat((-t[..., d // 2 :], t[..., : d // 2]), dim=-1)  # noqa: E731
            torch.testing.assert_close(q_out, q_perm * c + rot(q_perm) * sn, atol=0, rtol=0)
            torch.testing.assert_close(k_out, k_perm * c + rot(k_perm) * sn, atol=0, rtol=0)

            mla = MLAConfig(
                num_attention_heads=2,
                head_dim=4,
                kv_lora_rank=4,
                q_lora_rank=None,
                qk_rope_head_dim=2,
                qk_nope_head_dim=2,
                v_head_dim=2,
            ).build(hidden_size=8)
            assert isinstance(mla.rope_op, RoPEOp)
            assert mla.rope_op.name == "split_half"

            q_i = torch.randn(1, 2, 4, 8)
            k_i = torch.randn(1, 2, 4, 8)
            c_i = torch.randn(1, 4, 8).cos()
            s_i = torch.randn(1, 4, 8).sin()
            q_ref, k_ref = INTERLEAVED_ROPE(q_i, k_i, c_i, s_i)
            q_act, k_act = apply_rotary_pos_emb(q_i, k_i, c_i, s_i, rope_style="interleaved")
            assert k_ref is not None and k_act is not None
            torch.testing.assert_close(q_act, q_ref, atol=0, rtol=0)
            torch.testing.assert_close(k_act, k_ref, atol=0, rtol=0)

            eager_applied = apply_rotary_pos_emb(q_i, k_i, c_i, s_i)[0]
            compiled = torch.compile(lambda a, b_, c_, s_: apply_rotary_pos_emb(a, b_, c_, s_)[0], fullgraph=True)
            torch.testing.assert_close(compiled(q_i, k_i, c_i, s_i), eager_applied, atol=0, rtol=0)

    def test_mla_forward_exercises_rope_op_under_oracle(self, monkeypatch) -> None:
        # 验证 MLA 公开 forward 在默认与 XTUNER_HF_IMPL=true 下返回 AttentionOutput 且不再使用旧内联函数
        for env_value in (None, "true"):
            _set_env(monkeypatch, env_value)
            monkeypatch.setattr(
                mla_mod,
                "flash_attn_varlen_func",
                lambda q, k, v, **kw: (q, torch.ones(q.shape[1], q.shape[0])),
            )
            mla = MLAConfig(
                num_attention_heads=2,
                head_dim=4,
                kv_lora_rank=4,
                q_lora_rank=None,
                qk_rope_head_dim=2,
                qk_nope_head_dim=2,
                v_head_dim=2,
            ).build(hidden_size=8, op_cfg=OpBackendConfig(attn="torch"))
            seq_ctx = SequenceContext.from_input_ids((torch.ones(1, 4, dtype=torch.long),), device="cpu")
            out = mla(torch.randn(1, 4, 8), (torch.randn(1, 4, 2), torch.randn(1, 4, 2)), seq_ctx)
            assert out.projected_output.shape == (1, 4, 8) and out.softmax_lse is not None

        # 移除热路径动态设备回退后：CUDA 宿主机默认解析的 CUDA AttnOp 遇到 CPU 张量不再静默回退
        _set_env(monkeypatch, None)
        mla_auto = MLAConfig(
            num_attention_heads=2,
            head_dim=4,
            kv_lora_rank=4,
            q_lora_rank=None,
            qk_rope_head_dim=2,
            qk_nope_head_dim=2,
            v_head_dim=2,
        ).build(hidden_size=8)
        if not mla_auto.attn_op.is_available("cpu"):
            seq_ctx_cpu = SequenceContext.from_input_ids((torch.ones(1, 4, dtype=torch.long),), device="cpu")
            with pytest.raises((RuntimeError, AssertionError)):
                mla_auto(torch.randn(1, 4, 8), (torch.randn(1, 4, 2), torch.randn(1, 4, 2)), seq_ctx_cpu)


class TestGroupGemmModuleWiring:
    """验证 GroupGemmOp 回接 GroupedLinear 并保留 bias/梯度。"""

    def test_grouped_linear_uses_group_gemm_op_and_bias(self, monkeypatch) -> None:
        # 验证默认与 XTUNER_HF_IMPL=true 下 GroupedLinear 走解析 GroupGemmOp，无热路径设备静默回退且 bias 梯度正确
        for env_value in (None, "true"):
            _set_env(monkeypatch, env_value)
            auto_layer = GroupedLinear(in_features=4, out_features=6, num_routed_experts=2, moe_bias=True)
            assert isinstance(auto_layer.group_gemm_op, GroupGemmOp)
            assert auto_layer.group_gemm_op is resolve_group_gemm_op("auto", respect_hf_oracle=False)
            if env_value is None and not auto_layer.group_gemm_op.is_available("cpu"):
                with pytest.raises(RuntimeError):
                    auto_layer(torch.randn(5, 4), torch.tensor([2, 3]))

            layer = GroupedLinear(
                in_features=4,
                out_features=6,
                num_routed_experts=2,
                moe_bias=True,
                device="cpu",
            )
            _init_params(layer, 7)
            assert layer.group_gemm_op is TORCH_GROUP_GEMM
            x = torch.randn(5, 4, requires_grad=True)
            tpe = torch.tensor([2, 3])
            out = layer(x, tpe)
            weight = layer.weight.view(2, 6, 4)
            bias = layer.bias.view(2, 6)
            expected = torch.cat(
                [
                    F.linear(x[:2], weight[0], bias[0]),
                    F.linear(x[2:], weight[1], bias[1]),
                ],
                dim=0,
            )
            torch.testing.assert_close(out, expected, atol=1e-6, rtol=1e-6)
            out.square().sum().backward()
            assert x.grad is not None and layer.weight.grad is not None
            assert layer.bias.grad is not None and layer.bias.grad.abs().sum() > 0


class TestCausalConvModuleWiring:
    """验证 CausalConv1dOp 与 causal_halo_exchange 回接 KDA/GatedDeltaNet。"""

    def test_kda_gated_deltanet_resolve_causal_conv_op(self, monkeypatch) -> None:
        # 验证 KDA/GDN 构造解析 CausalConv1dOp、无热路径设备静默回退，显式 torch 后端可在 CPU 完成公开 forward
        for env_value in (None, "true"):
            _set_env(monkeypatch, env_value)
            kda_auto = KimiDeltaAttention(hidden_size=8, num_heads=2, head_dim=4, conv_kernel_size=4)
            assert isinstance(kda_auto.causal_conv1d_op, CausalConv1dOp)
            gdn_auto = GatedDeltaNet(
                hidden_size=8,
                num_value_heads=2,
                num_key_heads=2,
                key_head_dim=2,
                value_head_dim=2,
                conv_kernel_dim=4,
                hidden_act="silu",
                rms_norm_eps=1e-6,
            )
            assert isinstance(gdn_auto.causal_conv1d_op, CausalConv1dOp)
            assert kda_auto.causal_conv1d_op is resolve_causal_conv1d_op(
                "auto", kernel_size=4, respect_hf_oracle=False
            )
            assert gdn_auto.causal_conv1d_op is resolve_causal_conv1d_op(
                "auto", kernel_size=4, respect_hf_oracle=False
            )
            if env_value == "true":
                assert TORCH_CAUSAL_CONV1D.is_available("cpu")

            x = torch.randn(1, 5, 8, requires_grad=True)
            cu = torch.tensor([0, 2, 5], dtype=torch.int32)
            weight = torch.randn(8, 4)
            if env_value is None and not gdn_auto.causal_conv1d_op.is_available("cpu"):
                with pytest.raises(RuntimeError):
                    gdn_auto.causal_conv1d_fn(x=x, weight=weight, activation="silu", cu_seqlens=cu)

            gdn = GatedDeltaNet(
                hidden_size=8,
                num_value_heads=2,
                num_key_heads=2,
                key_head_dim=2,
                value_head_dim=2,
                conv_kernel_dim=4,
                hidden_act="silu",
                rms_norm_eps=1e-6,
                op_cfg=OpBackendConfig(causal_conv1d="torch"),
            )
            assert gdn.causal_conv1d_op is TORCH_CAUSAL_CONV1D
            y = gdn.causal_conv1d_fn(x=x, weight=weight, activation="silu", cu_seqlens=cu)
            ref = TORCH_CAUSAL_CONV1D(x, weight, cu_seqlens=cu, activation="silu")
            torch.testing.assert_close(y, ref, atol=0, rtol=0)

            # KDA 公开 forward：仅替换 GPU 专属 recurrence/gate/norm 内核边界
            import xtuner.v1.module.attention.kda as kda_mod

            monkeypatch.setattr(kda_mod, "fused_kda_gate", lambda g, a_log, **kw: g)
            monkeypatch.setattr(kda_mod, "chunk_kda", lambda **kw: (kw["q"], None))
            monkeypatch.setattr(
                "xtuner.v1.ops.gated_deltanet._rms_norm_gated.rms_norm_gated",
                lambda x_, g_, w_, b_, act, **kw: x_ * torch.sigmoid(g_),
            )
            kda = KimiDeltaAttention(
                hidden_size=8,
                num_heads=2,
                head_dim=4,
                conv_kernel_size=4,
                op_cfg=OpBackendConfig(causal_conv1d="torch"),
            )
            seq_ctx = SequenceContext.from_input_ids((torch.ones(1, 5, dtype=torch.long),), device="cpu")
            out = kda(x, seq_ctx)
            assert out.projected_output.shape == (1, 5, 8)

            # GDN 公开 forward：仅替换 recurrence 内核与 gated norm 内核边界
            gdn.chunk_gated_delta_rule = lambda q, k, v, **kw: (v, None)
            out_gdn = gdn(x, seq_ctx)
            assert out_gdn.projected_output.shape == (1, 5, 8)

    def test_kda_gated_deltanet_sp_halo_matches_single_rank(self, tmp_path) -> None:
        # 2 rank gloo 子进程验证 KDA(fla SP) 与 GatedDeltaNet SP 卷积（含 halo exchange）前反向与单卡一致
        script = r"""
import copy
import socket

import torch
import torch.nn as nn
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.distributed.device_mesh import init_device_mesh


def worker(rank, port):
    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=2)
    try:
        mesh = init_device_mesh("cpu", (2,))
        import xtuner.v1.ops.gated_deltanet._rms_norm_gated as rng

        def fake_norm(x, g, weight, bias=None, activation=None, residual=None, eps=1e-5, prenorm=False, residual_in_fp32=False):
            return x * torch.sigmoid(g) * weight

        rng.rms_norm_gated = fake_norm

        from xtuner.v1.data_proto import SequenceContext
        import xtuner.v1.module.attention.kda as kda_mod
        import xtuner.v1.module.attention.gated_deltanet as gdn_mod
        import xtuner.v1.ops.kda._sequence_parallel as kda_sp

        def fake_kernel(q, k, v, **kw):
            return q * 0.5 + k * 0.25 + v * 0.75

        kda_mod.chunk_kda = lambda q, k, v, **kw: (fake_kernel(q, k, v), None)
        kda_mod.fused_kda_gate = lambda g, a_log, **kw: g
        kda_sp.sequence_chunk_kda = lambda q, k, v, **kw: fake_kernel(q, k, v)

        torch.manual_seed(11)
        kda = kda_mod.KimiDeltaAttention(hidden_size=8, num_heads=2, head_dim=4, conv_kernel_size=4, sp_impl="fla")
        for p in kda.parameters():
            nn.init.normal_(p, std=0.1)
        kda_ref = copy.deepcopy(kda)

        torch.manual_seed(12)
        gdn = gdn_mod.GatedDeltaNet(
            hidden_size=8,
            num_value_heads=2,
            num_key_heads=2,
            key_head_dim=2,
            value_head_dim=2,
            conv_kernel_dim=4,
            hidden_act="silu",
            rms_norm_eps=1e-6,
        )
        for p in gdn.parameters():
            nn.init.normal_(p, std=0.1)
        gdn.chunk_gated_delta_rule = lambda q, k, v, **kw: (fake_kernel(q, k, v), None)
        gdn_ref = copy.deepcopy(gdn)

        lengths = [3, 5]
        total = sum(lengths)
        full_ctx = SequenceContext.from_input_ids(
            tuple(torch.zeros(1, n, dtype=torch.long) for n in lengths), device="cpu"
        )
        local_ctx = full_ctx.copy().split(mesh)
        torch.manual_seed(13)
        full_hidden = torch.randn(1, total, 8)
        upstream = torch.randn(1, total, 8)
        errors = []
        for name, mod, ref in (("kda", kda, kda_ref), ("gdn", gdn, gdn_ref)):
            mod.zero_grad(set_to_none=True)
            ref.zero_grad(set_to_none=True)
            h_ref = full_hidden.clone().requires_grad_(True)
            h_loc = full_hidden[:, rank * 4 : (rank + 1) * 4].clone().requires_grad_(True)
            out_ref = ref(h_ref, full_ctx).projected_output
            out_loc = mod(h_loc, local_ctx).projected_output
            errors.append((name + "_out", (out_loc - out_ref[:, rank * 4 : (rank + 1) * 4]).abs().max().detach()))
            out_ref.backward(upstream)
            out_loc.backward(upstream[:, rank * 4 : (rank + 1) * 4].contiguous())
            assert h_ref.grad is not None and h_loc.grad is not None
            errors.append(
                (name + "_dx", (h_loc.grad - h_ref.grad[:, rank * 4 : (rank + 1) * 4]).abs().max().detach())
            )
            for (pn, p), (_, rp) in zip(mod.named_parameters(), ref.named_parameters()):
                assert pn == _
                rg = rp.grad
                if rg is None:
                    if p.grad is not None:
                        errors.append((name + "_" + pn + "_extra", p.grad.abs().max().detach()))
                    continue
                g = p.grad
                if g is None:
                    g = torch.zeros_like(p)
                else:
                    dist.all_reduce(g, group=mesh.get_group())
                errors.append((name + "_" + pn, (g - rg).abs().max().detach()))
        all_err = torch.stack([e for _, e in errors])
        dist.all_reduce(all_err, op=dist.ReduceOp.MAX)
        max_e = all_err.max().item()
        assert max_e < 1e-5, (max_e, [(n, e.item()) for n, e in errors if e.item() >= 1e-5])
        dist.barrier()
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    mp.spawn(worker, args=(port,), nprocs=2, join=True)
"""
        script_path = tmp_path / "sp_conv_parity.py"
        script_path.write_text(script, encoding="utf-8")
        env = dict(os.environ, PYTHONPATH=str(_REPO_ROOT), CUDA_VISIBLE_DEVICES="")
        proc = subprocess.run(
            [sys.executable, str(script_path)],
            capture_output=True,
            text=True,
            timeout=120,
            env=env,
            cwd=str(_REPO_ROOT),
        )
        assert proc.returncode == 0, f"sp parity failed:\n{proc.stdout}\n{proc.stderr}"


class TestDispatcherPermuteWiring:
    """验证 Dispatcher 经 resolve_moe_permute_op 调用 MoEPermuteOp。"""

    def test_dispatcher_resolves_moe_permute_op(self, monkeypatch) -> None:
        # 验证 NaiveDispatcher 使用解析 MoEPermuteOp、无热路径设备静默回退，默认与 XTUNER_HF_IMPL=true 下前反向结果一致
        _set_env(monkeypatch, None)
        d_auto = NaiveDispatcher(n_routed_experts=4, router_weight_in_activation=True)
        assert isinstance(d_auto.moe_permute_op, MoEPermuteOp)
        if not d_auto.moe_permute_op.is_available("cpu"):
            x_probe = torch.randn(5, 8)
            ids_probe = torch.tensor([[0, 1], [2, 3], [1, 0], [3, 2], [0, 3]], dtype=torch.float32)
            w_probe = torch.softmax(torch.randn(5, 2), dim=-1)
            pre_p = d_auto.dispatch_preprocess(hidden_states=x_probe, topk_ids=ids_probe, topk_weights=w_probe)
            disp_p = d_auto.dispatch(pre_dispatched=pre_p, topk_weights=w_probe)
            with pytest.raises(RuntimeError):
                d_auto.dispatch_postprocess(pre_dispatched=pre_p, dispatched=disp_p)

        results = []
        for env_value in (None, "true"):
            _set_env(monkeypatch, env_value)
            d = NaiveDispatcher(n_routed_experts=4, router_weight_in_activation=True, device="cpu")
            d.sum_in_expert_order = True
            assert d.moe_permute_op is TORCH_MOE_PERMUTE and d._moe_permute_op is TORCH_MOE_PERMUTE
            torch.manual_seed(21)
            x = torch.randn(5, 8, requires_grad=True)
            topk_ids = torch.tensor([[0, 1], [2, 3], [1, 0], [3, 2], [0, 3]], dtype=torch.float32)
            topk_w = torch.softmax(torch.randn(5, 2), dim=-1).requires_grad_(True)
            pre = d.dispatch_preprocess(hidden_states=x, topk_ids=topk_ids, topk_weights=topk_w)
            disp = d.dispatch(pre_dispatched=pre, topk_weights=topk_w)
            post = d.dispatch_postprocess(pre_dispatched=pre, dispatched=disp)
            assert post["row_ids_map"] is not None and post["permuted_weights"] is not None
            experts_out = (post["hidden_states"] * 1.25).to(x.dtype) * post["permuted_weights"].unsqueeze(-1).to(
                x.dtype
            )
            pre_c = d.combine_preprocess(
                hidden_states=experts_out, pre_dispatched=pre, dispatched=disp, post_dispatched=post
            )
            comb = d.combine(pre_dispatched=pre, dispatched=disp, post_dispatched=post, pre_combined=pre_c)
            out = d.combine_postprocess(
                pre_dispatched=pre,
                dispatched=disp,
                post_dispatched=post,
                pre_combined=pre_c,
                combined=comb,
            )["hidden_states"]
            assert out.shape == (5, 8) and torch.isfinite(out).all()
            out.sum().backward()
            assert x.grad is not None and topk_w.grad is not None
            results.append((out.detach(), x.grad.detach(), topk_w.grad.detach()))
        torch.testing.assert_close(results[0][0], results[1][0], atol=0, rtol=0)
        torch.testing.assert_close(results[0][1], results[1][1], atol=0, rtol=0)
        torch.testing.assert_close(results[0][2], results[1][2], atol=0, rtol=0)

    def test_dispatcher_expert_order_live_toggle(self, monkeypatch) -> None:
        # 验证 NaiveDispatcher 在 XTUNER_HF_IMPL=true 时实时启用专家序合并，结果与显式 sum_in_expert_order=True 逐位一致
        _set_env(monkeypatch, None)
        live = NaiveDispatcher(n_routed_experts=4, router_weight_in_activation=True, device="cpu")
        assert live.sum_in_expert_order is False and live._use_expert_order() is False
        _set_env(monkeypatch, "true")
        assert live._use_expert_order() is True
        live.sum_in_expert_order = True
        _set_env(monkeypatch, "false")
        assert live._use_expert_order() is True
        live.sum_in_expert_order = False
        assert live._use_expert_order() is False

        def run(dispatcher: NaiveDispatcher, env_value: str | None):
            _set_env(monkeypatch, env_value)
            torch.manual_seed(31)
            x = torch.randn(6, 8, requires_grad=True)
            topk_ids = torch.tensor(
                [[3, 1, 0, 2], [2, 3, 1, 0], [0, 2, 3, 1], [1, 0, 2, 3], [3, 2, 0, 1], [1, 3, 2, 0]],
                dtype=torch.float32,
            )
            topk_w = torch.softmax(torch.randn(6, 4), dim=-1).requires_grad_(True)
            pre = dispatcher.dispatch_preprocess(hidden_states=x, topk_ids=topk_ids, topk_weights=topk_w)
            disp = dispatcher.dispatch(pre_dispatched=pre, topk_weights=topk_w)
            post = dispatcher.dispatch_postprocess(pre_dispatched=pre, dispatched=disp)
            permuted_weights = post["permuted_weights"]
            assert permuted_weights is not None
            expert_out = (post["hidden_states"] * 1.25).to(x.dtype) * permuted_weights.unsqueeze(-1).to(x.dtype)
            pre_c = dispatcher.combine_preprocess(
                hidden_states=expert_out, pre_dispatched=pre, dispatched=disp, post_dispatched=post
            )
            comb = dispatcher.combine(pre_dispatched=pre, dispatched=disp, post_dispatched=post, pre_combined=pre_c)
            out = dispatcher.combine_postprocess(
                pre_dispatched=pre,
                dispatched=disp,
                post_dispatched=post,
                pre_combined=pre_c,
                combined=comb,
            )["hidden_states"]
            out.sum().backward()
            assert x.grad is not None and topk_w.grad is not None
            return out.detach(), x.grad.detach(), topk_w.grad.detach()

        live_out = run(live, "true")
        forced = NaiveDispatcher(n_routed_experts=4, router_weight_in_activation=True, device="cpu")
        forced.sum_in_expert_order = True
        forced_out = run(forced, "false")
        for a, b in zip(live_out, forced_out, strict=True):
            torch.testing.assert_close(a, b, atol=0, rtol=0)


class TestChunkOpModuleWiring:
    """F3 验证 ChunkKDAOp / ChunkGatedDeltaRuleOp 真实接入 KDA / GatedDeltaNet 且兼容无
    fla CPU 路径。"""

    def test_kda_and_gdn_cpu_forward_backward_with_fla_blocked(self, monkeypatch) -> None:
        # 验证 sys.modules 屏蔽 fla 时 KDA/GDN 在 CPU 解析 TORCH_CHUNK_* 并在默认与 HF oracle 模式下前反向且梯度非零
        for mod_name in [m for m in list(sys.modules) if m == "fla" or m.startswith("fla.")]:
            monkeypatch.setitem(sys.modules, mod_name, None)
        monkeypatch.setitem(sys.modules, "fla", None)
        seq_ctx = SequenceContext.from_input_ids((torch.ones(1, 10, dtype=torch.long),), device="cpu")

        for env_value in (None, "true"):
            _set_env(monkeypatch, env_value)
            kda = KimiDeltaAttention(
                hidden_size=16,
                num_heads=2,
                head_dim=8,
                conv_kernel_size=4,
                device="cpu",
                op_cfg=OpBackendConfig(causal_conv1d="torch"),
            )
            gdn = GatedDeltaNet(
                hidden_size=16,
                num_value_heads=2,
                num_key_heads=2,
                key_head_dim=8,
                value_head_dim=8,
                conv_kernel_dim=4,
                hidden_act="silu",
                rms_norm_eps=1e-6,
                device="cpu",
                op_cfg=OpBackendConfig(causal_conv1d="torch"),
            )
            assert kda.chunk_kda_op is TORCH_CHUNK_KDA
            assert gdn.chunk_gated_delta_rule_op is TORCH_CHUNK_GATED_DELTA_RULE

            for mod in (kda, gdn):
                mod.zero_grad(set_to_none=True)
                x = torch.randn(1, 10, 16, requires_grad=True)
                out = mod(x, seq_ctx).projected_output
                assert out.shape == (1, 10, 16) and torch.isfinite(out).all()
                out.sum().backward()
                assert x.grad is not None and torch.isfinite(x.grad).all()
                trainable = [p for p in mod.parameters() if p.requires_grad]
                assert trainable
                for p in trainable:
                    assert p.grad is not None and torch.isfinite(p.grad).all()
                    assert p.grad.norm().item() > 0

            if env_value == "true":
                # HF oracle 在 CPU 上也先舍入 x_norm 到输入 dtype 再乘 weight，逐位匹配 HF BF16 舍入顺序
                xb = torch.randn(4, 8, dtype=torch.bfloat16)
                gb = torch.randn(4, 8, dtype=torch.bfloat16)
                got = gdn.norm(xb, gb)
                w = gdn.norm.weight
                assert w is not None
                xf = xb.float()
                xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + gdn.norm.eps)
                expected = ((w * xf.to(torch.bfloat16)) * F.silu(gb.float())).to(torch.bfloat16)
                torch.testing.assert_close(got, expected, rtol=0, atol=0)

    def test_kda_and_gdn_default_device_fla_dep_unavailable_fallback(self, monkeypatch) -> None:
        # 验证默认 device=None 经 KDAConfig/GatedDeltaNetConfig 构建时 OptionalDep 缓存重置且 fla 不可用，回退 TORCH_CHUNK_*
        from xtuner.v1.ops.gated_deltanet.backend import _FLA_GDN_DEP
        from xtuner.v1.ops.kda.backend import _FLA_KDA_DEP

        for mod_name in [m for m in list(sys.modules) if m == "fla" or m.startswith("fla.")]:
            monkeypatch.setitem(sys.modules, mod_name, None)
        monkeypatch.setitem(sys.modules, "fla", None)
        monkeypatch.delenv("XTUNER_HF_IMPL", raising=False)
        _FLA_KDA_DEP.reset_cache()
        _FLA_GDN_DEP.reset_cache()
        try:
            assert _FLA_KDA_DEP.is_available() is False
            assert _FLA_GDN_DEP.is_available() is False
            kda = KDAConfig(num_heads=2, head_dim=8, conv_kernel_size=4).build(
                hidden_size=16, op_cfg=OpBackendConfig(causal_conv1d="torch")
            )
            gdn = GatedDeltaNetConfig(
                num_value_heads=2,
                num_key_heads=2,
                key_head_dim=8,
                value_head_dim=8,
                conv_kernel_dim=4,
                hidden_act="silu",
                rms_norm_eps=1e-6,
            ).build(hidden_size=16, op_cfg=OpBackendConfig(causal_conv1d="torch"))
            assert kda.chunk_kda_op is TORCH_CHUNK_KDA
            assert gdn.chunk_gated_delta_rule_op is TORCH_CHUNK_GATED_DELTA_RULE
            seq_ctx = SequenceContext.from_input_ids((torch.ones(1, 10, dtype=torch.long),), device="cpu")
            for mod in (kda, gdn):
                x = torch.randn(1, 10, 16, requires_grad=True)
                mod(x, seq_ctx).projected_output.sum().backward()
                assert x.grad is not None and x.grad.norm() > 0
        finally:
            _FLA_KDA_DEP.reset_cache()
            _FLA_GDN_DEP.reset_cache()

    def test_kda_and_gdn_cpu_input_falls_back_from_fla_op(self, monkeypatch) -> None:
        # 验证实例 chunk_*_op 为 FLA 算子时 CPU 张量自动切 oracle_op 完成前反向，且模块级 monkeypatch 接缝优先
        _set_env(monkeypatch, None)
        kda = KimiDeltaAttention(
            hidden_size=16,
            num_heads=2,
            head_dim=8,
            conv_kernel_size=4,
            device="cpu",
            op_cfg=OpBackendConfig(causal_conv1d="torch"),
        )
        gdn = GatedDeltaNet(
            hidden_size=16,
            num_value_heads=2,
            num_key_heads=2,
            key_head_dim=8,
            value_head_dim=8,
            conv_kernel_dim=4,
            hidden_act="silu",
            rms_norm_eps=1e-6,
            device="cpu",
            op_cfg=OpBackendConfig(causal_conv1d="torch"),
        )
        kda.chunk_kda_op = FLA_CHUNK_KDA
        gdn.chunk_gated_delta_rule_op = FLA_CHUNK_GATED_DELTA_RULE
        seq_ctx = SequenceContext.from_input_ids((torch.ones(1, 10, dtype=torch.long),), device="cpu")
        for mod in (kda, gdn):
            x = torch.randn(1, 10, 16, requires_grad=True)
            mod(x, seq_ctx).projected_output.sum().backward()
            assert x.grad is not None and x.grad.norm() > 0

        import xtuner.v1.module.attention.kda as kda_mod

        called: list[str] = []

        def _patched_chunk(**kw):
            called.append("chunk")
            return kw["v"], None

        monkeypatch.setattr(kda_mod, "chunk_kda", _patched_chunk)
        monkeypatch.setattr(kda_mod, "fused_kda_gate", lambda g, a_log, **kw: torch.full_like(g, -0.2))
        kda(torch.randn(1, 10, 16), seq_ctx)
        assert called == ["chunk"]

    def test_torch_fused_kda_gate_without_fla_subprocess(self) -> None:
        # 验证新子进程预置 sys.modules['fla']=None 后仅从公共入口导入 torch_fused_kda_gate 即可前反向且不加载 fla
        script = r"""
import sys
sys.modules["fla"] = None
import torch
import torch.nn.functional as F
from xtuner.v1.ops.kda import torch_fused_kda_gate

g = torch.randn(2, 5, 4, 8, requires_grad=True)
a_log = torch.randn(4, requires_grad=True)
dt_bias = torch.randn(32, requires_grad=True)
y = torch_fused_kda_gate(g, a_log, dt_bias=dt_bias, lower_bound=-5.0)
y.sum().backward()
ref = -5.0 * torch.sigmoid(a_log.detach().float().exp().view(-1, 1) * (g.detach().float() + dt_bias.detach().float().view(4, 8)))
torch.testing.assert_close(y.detach(), ref)
for t in (g, a_log, dt_bias):
    assert t.grad is not None and t.grad.norm().item() > 0
assert not any(name == "fla" or name.startswith("fla.") for name, m in list(sys.modules.items()) if m is not None)
assert not torch.cuda.is_initialized()
print("PURE_GATE_OK")
"""
        env = dict(os.environ, PYTHONPATH=str(_REPO_ROOT))
        proc = subprocess.run(
            [sys.executable, "-c", script],
            cwd=str(_REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            timeout=120,
        )
        assert proc.returncode == 0, f"torch_fused_kda_gate subprocess failed:\n{proc.stdout}\n{proc.stderr}"
        assert "PURE_GATE_OK" in proc.stdout
