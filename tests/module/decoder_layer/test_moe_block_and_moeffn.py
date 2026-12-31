"""MoEBlock 扩展接缝与 MoEFFN 公开行为测试索引。

TestMoEBlockSeams:
  - test_is_gated_false_single_projection_and_default_relu_square: 非门控切 fused_w1 单投影且默认 ReLU² 与参考实现一致
  - test_act_fn_custom_open_protocol: 开放 act_fn 自定义激活在门控与非门控块均生效
  - test_moe_block_default_state_dict_backward_compatible: 默认门控 MoEBlock 的 state_dict 键保持兼容
TestMoEFFNSeams:
  - test_moe_input_namedtuple_and_supports_async_domino: MoEInput 为 NamedTuple 非 dataclass 且 MoEFFN.supports_async_domino 正确封装分发能力
  - test_layer_forward_output_and_dispatch_ticket_namedtuple_pytree: LayerForwardOutput 与 DispatchTicket 为 NamedTuple 原生 PyTree
  - test_moeffn_owns_expected_children_and_hf_state_keys: MoEFFN 拥有 gate/experts/shared_experts/dispatcher 且键含 mlp.
  - test_route_step_idx_selects_rollout_step: route 的 route_step_idx 覆盖默认 layer_idx 做路由回放且 seq_ctx=None 跳过回放
  - test_single_batch_combine_postprocess_before_shared_experts: 单批 forward 先完成 combine_postprocess 再执行 shared_experts 且输出梯度不变
  - test_single_batch_forward_hook_scope_excludes_self_attn: 单批标准 mlp forward 的 hook 作用域只包 MoEFFN 不卷入 self_attn
  - test_shared_input_routing_and_hidden_factor: shared_input、return_split 与 hidden_factor 守卫行为正确
  - test_base_moe_decoder_layer_domino_naive_fallback_and_async_fail_fast: BaseMoEDecoderLayer 对无 ETP Naive 走同步回退且不吞其他 dispatcher 的 async NotImplementedError
  - test_reuse_during_recompute_outside_fullgraph_with_ac_and_compile: reuse_during_recompute 在 AC 与 compile 边界外配合标准 mlp(normed, seq_ctx) 正常复用
  - test_combine_epilogue_zero_op_and_factor_scaling: _combine_epilogue 零分配直通/因子缩放正确且在单批、同步 Domino 与异步 Loop D 中于 shared_experts 后调用
  - test_moeffn_compile_targets_fullgraph_and_ep_etp_mark_dynamic: 实例级 fullgraph=True 编译前反向与重入 AC 对齐 eager 且不污染类方法，EP/ETP mark_dynamic 矩阵正确
TestMoEFFNDominoDistributed:
  - test_domino_shared_input_and_carry_pack: 2-GPU Domino 经 BaseMoEDecoderLayer 使用 shared_input 重叠并保持 state/router_results 对齐
"""

import dataclasses
import types
import unittest
from typing import Any, cast

import pytest
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.distributed.device_mesh import DeviceMesh, init_device_mesh
from torch.distributed.tensor import DTensor
from torch.utils._pytree import tree_flatten

from xtuner._testing import DeterministicDDPTestCase
from xtuner.v1.data_proto import SequenceContext
from xtuner.v1.model.core.runtime_compile import apply_activation_checkpointing, reuse_during_recompute
from xtuner.v1.module.decoder_layer import (
    BaseMoEDecoderLayer,
    DispatchTicket,
    LayerForwardOutput,
    MoEFFN,
    MoEFFNConfig,
    MoEInput,
)
from xtuner.v1.module.decoder_layer.moe_components import MoEBlock
from xtuner.v1.module.dispatcher.base import NaiveDispatcher
from xtuner.v1.module.router import GreedyRouterConfig, NoAuxRouterConfig, RouterResults
from xtuner.v1.ops.base import OpBackendConfig
from xtuner.v1.utils.compile import is_compiled_function


_CPU_MOE_OP_CFG = OpBackendConfig(moe_permute="torch", group_gemm="torch")


def _apply_cpu_moe_shims(monkeypatch: pytest.MonkeyPatch) -> None:
    """仅在系统内核边界替换 CPU 未实现的
    permute/unpermute/group_gemm/histc，MoEFFN/NaiveDispatcher/MoEBlock
    全走真实路径。"""
    orig_histc = torch.histc

    def _histc_cpu(input: torch.Tensor, bins: int = 100, min: float = 0, max: float = 0) -> torch.Tensor:
        if input.device.type == "cpu":
            # 路由 top-k 计数为整数 id；用静态 bins 形状的 scatter_add 保持 fullgraph 可追踪
            idx = input.reshape(-1).long().clamp(0, bins - 1)
            counts = torch.zeros(bins, dtype=torch.float32, device=input.device)
            counts.scatter_add_(0, idx, torch.ones_like(idx, dtype=torch.float32))
            return counts
        return orig_histc(input, bins=bins, min=min, max=max)

    monkeypatch.setattr(torch, "histc", _histc_cpu)


class TestMoEBlockSeams:
    """MoEBlock 非门控与开放激活接缝测试。"""

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
    def test_is_gated_false_single_projection_and_default_relu_square(self):
        # 验证 is_gated=False 仅注册单投影 fused_w1（num_fused_projections=1 宽度）且默认 ReLU² 数值正确
        hidden, inter, n_exp = 32, 64, 4
        block = MoEBlock(hidden_size=hidden, moe_intermediate_size=inter, n_routed_experts=n_exp, is_gated=False)
        assert block.fused_w1 is not None and block.fused_w1w3 is None
        assert block.fused_w1.weight.shape == (n_exp * inter, hidden)
        assert block.fused_w2.weight.shape == (n_exp * hidden, inter)
        keys = set(block.state_dict().keys())
        assert "fused_w1.weight" in keys and "fused_w1w3.weight" not in keys

        block = block.cuda().to(torch.bfloat16)
        for p in block.parameters():
            torch.nn.init.normal_(p, std=0.05)
        tpe = torch.tensor([3, 5, 2, 4], device="cuda", dtype=torch.long)
        x = torch.randn(14, hidden, device="cuda", dtype=torch.bfloat16)
        pw = torch.linspace(0.2, 1.5, 14, device="cuda", dtype=torch.float32)

        out = block(x, tpe, False)
        out_w = block(x, tpe, False, permuted_weights=pw)

        w1 = block.fused_w1.weight.view(n_exp, inter, hidden)
        w2 = block.fused_w2.weight.view(n_exp, hidden, inter)
        ref_parts, ref_w_parts = [], []
        off = 0
        for e, cnt_t in enumerate(tpe.tolist()):
            xe = x[off : off + cnt_t]
            act = torch.nn.functional.relu(torch.nn.functional.linear(xe, w1[e])).square()
            ref_parts.append(torch.nn.functional.linear(act, w2[e]))
            ref_w_parts.append(
                torch.nn.functional.linear(act * pw[off : off + cnt_t].unsqueeze(-1).to(act.dtype), w2[e])
            )
            off += cnt_t
        torch.testing.assert_close(out.float(), torch.cat(ref_parts).float(), atol=1e-2, rtol=1e-2)
        torch.testing.assert_close(out_w.float(), torch.cat(ref_w_parts).float(), atol=1e-2, rtol=1e-2)

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
    def test_act_fn_custom_open_protocol(self):
        # 验证传入单参自定义 act_fn（如 tanh 缩放）时不走枚举激活且参数梯度可回传
        hidden, inter, n_exp = 32, 64, 2
        block = (
            MoEBlock(
                hidden_size=hidden,
                moe_intermediate_size=inter,
                n_routed_experts=n_exp,
                is_gated=False,
                act_fn=lambda x: torch.tanh(x) * 1.5,
            )
            .cuda()
            .to(torch.bfloat16)
        )
        for p in block.parameters():
            torch.nn.init.normal_(p, std=0.05)
        tpe = torch.tensor([4, 4], device="cuda", dtype=torch.long)
        x = torch.randn(8, hidden, device="cuda", dtype=torch.bfloat16)
        out = block(x, tpe, False)
        w1 = block.fused_w1.weight.view(n_exp, inter, hidden)
        w2 = block.fused_w2.weight.view(n_exp, hidden, inter)
        ref0 = torch.nn.functional.linear(torch.tanh(torch.nn.functional.linear(x[:4], w1[0])) * 1.5, w2[0])
        ref1 = torch.nn.functional.linear(torch.tanh(torch.nn.functional.linear(x[4:], w1[1])) * 1.5, w2[1])
        torch.testing.assert_close(out.float(), torch.cat([ref0, ref1]).float(), atol=1e-2, rtol=1e-2)
        out.float().sum().backward()
        assert block.fused_w2.weight.grad is not None

    def test_moe_block_default_state_dict_backward_compatible(self):
        # 验证默认门控 MoEBlock 的 state_dict 键与 fused_w1w3/fused_w2 结构完全不变
        block = MoEBlock(hidden_size=32, moe_intermediate_size=64, n_routed_experts=4)
        assert block.is_gated is True and block.fused_w1 is None and block.fused_w1w3 is not None
        assert set(block.state_dict().keys()) == {"fused_w1w3.weight", "fused_w2.weight"}


class TestMoEFFNSeams:
    """MoEFFN 结构、线性 forward/pre_dispatch/forward_domino 与编译边界接缝测试。"""

    def test_moe_input_namedtuple_and_supports_async_domino(self):
        # 验证 MoEInput 为 NamedTuple 非 dataclass、拼错关键字抛 TypeError，且 supports_async_domino 正确反映 dispatcher 异步能力
        assert issubclass(MoEInput, tuple) and not dataclasses.is_dataclass(MoEInput)
        assert MoEInput._fields == ("ffn_input", "shared_input", "route_step_idx", "router_kwargs")
        x = torch.randn(2, 4)
        inp = MoEInput(x)
        assert (
            inp.ffn_input is x
            and inp.shared_input is None
            and inp.route_step_idx is None
            and inp.router_kwargs is None
        )
        leaves, _ = tree_flatten(inp)
        assert any(l is x for l in leaves)

        shared = torch.randn(2, 4)
        inp2 = MoEInput(x, shared_input=shared, route_step_idx=3, router_kwargs={"flag": True})
        assert inp2.shared_input is shared and inp2.route_step_idx == 3 and inp2.router_kwargs == {"flag": True}

        with pytest.raises(TypeError):
            MoEInput(x, route_kwargs={})  # type: ignore[call-arg]

        cfg = MoEFFNConfig(hidden_size=16, moe_intermediate_size=16, n_routed_experts=4, num_experts_per_tok=2)
        m = MoEFFN(config=cfg, layer_idx=0)
        assert m.supports_async_domino is False
        m.dispatcher = object()
        assert m.supports_async_domino is True

    def test_layer_forward_output_and_dispatch_ticket_namedtuple_pytree(self):
        # 验证 LayerForwardOutput 与 DispatchTicket 均为 NamedTuple（原生 PyTree 暴露张量叶子且非 dataclass）
        assert issubclass(LayerForwardOutput, tuple) and issubclass(DispatchTicket, tuple)
        assert not dataclasses.is_dataclass(LayerForwardOutput) and not dataclasses.is_dataclass(DispatchTicket)
        assert LayerForwardOutput._fields == ("hidden_states", "router_results", "next_carry", "tap_feature")
        h = torch.randn(1, 4, 8)
        rr: RouterResults = {
            "logits": torch.randn(4, 4),
            "router_weights": torch.randn(4, 4),
            "topk_weights": torch.randn(4, 2),
            "topk_ids": torch.zeros(4, 2, dtype=torch.long),
            "tokens_per_expert": torch.zeros(4, dtype=torch.long),
        }
        carry = torch.randn(1, 4, 8)
        tap = torch.randn(1, 4, 8)
        out = LayerForwardOutput(h, rr, carry, tap)
        bare = LayerForwardOutput(h)
        assert bare.router_results is None and bare.next_carry is None and bare.tap_feature is None
        leaves, _ = tree_flatten(out)
        assert any(l is h for l in leaves) and any(l is carry for l in leaves) and any(l is tap for l in leaves)

        ticket = DispatchTicket(ffn_input=h, router_results=rr, pre_dispatched={"p": 1})
        assert ticket.shared_input is None
        t_leaves, _ = tree_flatten(ticket)
        assert any(l is h for l in t_leaves) and any(l is rr["topk_ids"] for l in t_leaves)

    def test_moeffn_owns_expected_children_and_hf_state_keys(self):
        # 验证 MoEFFN 作为 layer.mlp 拥有完整子模块且 state_dict 键与 HF layers.{i}.mlp.* 布局一致
        cfg = MoEFFNConfig(
            hidden_size=32,
            moe_intermediate_size=32,
            n_routed_experts=4,
            num_experts_per_tok=2,
            n_shared_experts=1,
            with_shared_expert_gate=True,
        )
        mlp = MoEFFN(config=cfg, layer_idx=0)
        assert mlp.gate is not None and isinstance(mlp.experts, MoEBlock)
        assert mlp.shared_experts is not None and mlp.shared_expert_gate is not None
        assert mlp.dispatcher is not None

        layer = nn.Module()
        layer.mlp = mlp
        keys = set(layer.state_dict().keys())
        assert "mlp.gate.weight" in keys
        assert "mlp.experts.fused_w1w3.weight" in keys
        assert "mlp.experts.fused_w2.weight" in keys
        assert "mlp.shared_experts.gate_proj.weight" in keys
        assert "mlp.shared_expert_gate.weight" in keys

    def test_route_step_idx_selects_rollout_step(self, monkeypatch: pytest.MonkeyPatch):
        # 验证 route(route_step_idx=...) 优先按指定步做路由回放，None 时默认用物理 layer_idx，seq_ctx=None 时跳过回放
        _apply_cpu_moe_shims(monkeypatch)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        cfg = MoEFFNConfig(hidden_size=32, moe_intermediate_size=32, n_routed_experts=8, num_experts_per_tok=2)
        m = MoEFFN(config=cfg, layer_idx=1).to(device=device, dtype=torch.float32)
        nn.init.normal_(cast(torch.Tensor, m.gate.weight), mean=0.0, std=0.1)
        seq_ctx = SequenceContext.from_input_ids(
            (cast(torch.LongTensor, torch.randint(0, 10, (1, 6), device=device)),), device=device
        )
        seq_ctx.rollout_routed_experts = torch.tensor([[[0, 1], [2, 3], [4, 5], [6, 7]]], device=device)
        x = torch.randn(1, 6, 32, device=device, dtype=torch.float32)

        default_res = m.route(x, seq_ctx)
        step3_res = m.route(x, seq_ctx, route_step_idx=3)
        step0_res = m.route(x, seq_ctx, route_step_idx=0)
        assert torch.equal(default_res["topk_ids"], seq_ctx.rollout_routed_experts[:, 1].long())
        assert torch.equal(step3_res["topk_ids"], seq_ctx.rollout_routed_experts[:, 3].long())
        assert torch.equal(step0_res["topk_ids"], seq_ctx.rollout_routed_experts[:, 0].long())

        # 超出回放层数时回退到实时路由而不崩溃
        fallback = m.route(x, seq_ctx, route_step_idx=99)
        assert fallback["topk_ids"].shape == (6, 2)

        # seq_ctx=None（无 SequenceContext 的草稿阶段）直接实时路由不报错
        live = m.route(x, None)
        assert torch.equal(live["topk_ids"], fallback["topk_ids"])

    def test_single_batch_combine_postprocess_before_shared_experts(self, monkeypatch: pytest.MonkeyPatch):
        # 验证单批 forward 先完成同步 combine_postprocess 释放预反置换缓冲再跑 shared_experts，且输出与梯度同旧顺序 0 误差
        _apply_cpu_moe_shims(monkeypatch)
        events: list[str] = []

        class _RecordingDispatcher(NaiveDispatcher):
            def combine_postprocess(self, *args: Any, **kwargs: Any) -> Any:
                out = super().combine_postprocess(*args, **kwargs)
                events.append("combine_postprocess_done")
                return out

        torch.manual_seed(0)
        hidden, inter, n_exp = 32, 64, 4
        cfg = MoEFFNConfig(
            hidden_size=hidden,
            moe_intermediate_size=inter,
            n_routed_experts=n_exp,
            num_experts_per_tok=2,
            n_shared_experts=1,
            with_shared_expert_gate=True,
        )
        mlp = MoEFFN(config=cfg, layer_idx=0, op_cfg=_CPU_MOE_OP_CFG)
        for p in mlp.parameters():
            torch.nn.init.normal_(p, std=0.05)

        mlp.dispatcher = _RecordingDispatcher(n_routed_experts=n_exp, moe_permute_backend="torch")
        assert mlp.shared_experts is not None

        def _on_shared_pre(mod: nn.Module, args: tuple[Any, ...]) -> None:
            events.append("shared_experts_start")

        mlp.shared_experts.register_forward_pre_hook(_on_shared_pre)
        seq_ctx = SequenceContext.from_input_ids((cast(torch.LongTensor, torch.arange(12).view(1, 12)),), device="cpu")

        def _run_previous_order(x_in: torch.Tensor, rr: RouterResults) -> tuple[torch.Tensor, torch.Tensor | None]:
            # 基线：复刻修改前顺序（shared_experts_forward 在 combine_postprocess 之前，combined 横跨 shared_experts）
            origin_shape = x_in.shape
            tw_in = rr["topk_weights"]
            pre_d = mlp.dispatcher.dispatch_preprocess(
                hidden_states=x_in.reshape(-1, origin_shape[-1]),
                topk_ids=rr["topk_ids"],
                topk_weights=tw_in,
                async_op=False,
            )
            disp = mlp.dispatcher.dispatch(pre_dispatched=pre_d, topk_weights=tw_in, async_op=False, decoding=False)
            post_d = mlp.dispatcher.dispatch_postprocess(pre_dispatched=pre_d, dispatched=disp, async_op=False)
            experts_out = mlp.experts(
                post_d["hidden_states"],
                post_d["tokens_per_expert"],
                decoding=False,
                permuted_weights=post_d["permuted_weights"],
            )
            pre_c = mlp.dispatcher.combine_preprocess(
                hidden_states=experts_out,
                pre_dispatched=pre_d,
                dispatched=disp,
                post_dispatched=post_d,
                async_op=False,
                decoding=False,
            )
            comb = mlp.dispatcher.combine(
                pre_dispatched=pre_d,
                dispatched=disp,
                post_dispatched=post_d,
                pre_combined=pre_c,
                async_op=False,
                decoding=False,
            )
            shared = mlp.shared_experts_forward(x_in)
            post_c = mlp.dispatcher.combine_postprocess(
                pre_dispatched=pre_d,
                dispatched=disp,
                post_dispatched=post_d,
                pre_combined=pre_c,
                combined=comb,
                async_op=False,
            )
            return post_c["hidden_states"].view(*origin_shape), shared

        def _backward_and_grads(
            routed: torch.Tensor, shared: torch.Tensor | None
        ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
            assert shared is not None
            (routed.float().square().sum() + shared.float().square().sum()).backward()
            grads = {name: p.grad.detach().clone() for name, p in mlp.named_parameters() if p.grad is not None}
            return routed.detach(), shared.detach(), grads

        x0 = torch.randn(2, 6, hidden)

        mlp.zero_grad(set_to_none=True)
        x_ref = x0.clone().requires_grad_()
        rr_ref = mlp.route(x_ref, seq_ctx)
        r_ref, s_ref = _run_previous_order(x_ref, rr_ref)
        r_ref_d, s_ref_d, grads_ref = _backward_and_grads(r_ref, s_ref)
        assert x_ref.grad is not None
        x_ref_grad = x_ref.grad.detach().clone()
        events.clear()

        mlp.zero_grad(set_to_none=True)
        x_new = x0.clone().requires_grad_()
        (r_new, s_new), _ = mlp(x_new, seq_ctx, return_split=True)
        r_new_d, s_new_d, grads_new = _backward_and_grads(r_new, s_new)

        # combine_postprocess 完成后 shared_experts 才开始执行
        assert events == ["combine_postprocess_done", "shared_experts_start"], events

        # 输出、输入梯度及所有参数梯度与旧顺序严格 0 误差（0-ULP）
        assert torch.equal(r_new_d, r_ref_d)
        assert torch.equal(s_new_d, s_ref_d)
        assert x_new.grad is not None and torch.equal(x_new.grad, x_ref_grad)
        assert grads_new.keys() == grads_ref.keys()
        for name in grads_new:
            assert torch.equal(grads_new[name], grads_ref[name]), name

    def test_single_batch_forward_hook_scope_excludes_self_attn(self, monkeypatch: pytest.MonkeyPatch):
        # 验证单批内联 self.mlp(normed, seq_ctx) 时 mlp 的 forward hook 只包裹 MoEFFN 自身，不卷入 self_attn
        _apply_cpu_moe_shims(monkeypatch)
        hidden = 32
        cfg = MoEFFNConfig(
            hidden_size=hidden,
            moe_intermediate_size=32,
            n_routed_experts=4,
            num_experts_per_tok=2,
            n_shared_experts=1,
        )
        torch.manual_seed(3)

        class _TinyLayer(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.self_attn = nn.Linear(hidden, hidden, bias=False)
                self.norm = nn.RMSNorm(hidden)
                self.mlp = MoEFFN(config=cfg, layer_idx=0, op_cfg=_CPU_MOE_OP_CFG)
                for p in self.parameters():
                    torch.nn.init.normal_(p, std=0.05)

            def forward(self, x: torch.Tensor, seq_ctx: SequenceContext) -> torch.Tensor:
                h_post = x + self.self_attn(x)
                mlp_out, _ = self.mlp(self.norm(h_post), seq_ctx)
                return h_post + mlp_out

        layer = _TinyLayer()
        hook_order: list[str] = []
        layer.self_attn.register_forward_hook(lambda m, args, out: hook_order.append("attn_done"))
        layer.mlp.register_forward_pre_hook(lambda m, args: hook_order.append("mlp_start"))
        layer.mlp.register_forward_hook(lambda m, args, out: hook_order.append("mlp_done"))

        x = torch.randn(1, 6, hidden, requires_grad=True)
        seq_ctx = SequenceContext.from_input_ids((cast(torch.LongTensor, torch.arange(6).view(1, 6)),), device="cpu")
        out = layer(x, seq_ctx)
        out.float().square().mean().backward()

        assert hook_order == ["attn_done", "mlp_start", "mlp_done"], hook_order
        assert layer.mlp.gate.weight.grad is not None

    def test_shared_input_routing_and_hidden_factor(self, monkeypatch: pytest.MonkeyPatch):
        # 验证 shared_input 分支路由、return_split 与 hidden_factor!=1 守卫行为正确
        _apply_cpu_moe_shims(monkeypatch)
        hidden = 32

        torch.manual_seed(11)
        m1 = MoEFFN(
            config=MoEFFNConfig(
                hidden_size=hidden,
                moe_intermediate_size=32,
                n_routed_experts=4,
                num_experts_per_tok=2,
                n_shared_experts=1,
                hidden_factor=1.0,
            ),
            layer_idx=0,
            op_cfg=_CPU_MOE_OP_CFG,
        )
        m2 = MoEFFN(
            config=MoEFFNConfig(
                hidden_size=hidden,
                moe_intermediate_size=32,
                n_routed_experts=4,
                num_experts_per_tok=2,
                n_shared_experts=1,
                hidden_factor=2.5,
            ),
            layer_idx=0,
            op_cfg=_CPU_MOE_OP_CFG,
        )
        for m in (m1, m2):
            for p in m.parameters():
                torch.nn.init.normal_(p, std=0.05)
        m2.load_state_dict(m1.state_dict())

        x = torch.randn(1, 8, hidden)
        shared_in = x + 5.0
        ffn_in = torch.nn.functional.rms_norm(x, (hidden,))
        seq_ctx = SequenceContext.from_input_ids(
            (cast(torch.LongTensor, torch.ones(1, 8, dtype=torch.long)),), device="cpu"
        )

        # seq_ctx=None + 显式 shared_input + return_split=True：shared 分支用 shared_in 而非 ffn_in
        (r_s, s_s), rr = m1(ffn_in, None, shared_input=shared_in, return_split=True)
        exp_shared_s = m1.shared_experts_forward(shared_in)
        exp_shared_default = m1.shared_experts_forward(ffn_in)
        assert exp_shared_s is not None and exp_shared_default is not None and s_s is not None
        torch.testing.assert_close(s_s, exp_shared_s, atol=1e-5, rtol=1e-5)
        assert not torch.allclose(s_s, exp_shared_default, atol=1e-2)
        assert r_s.shape == ffn_in.shape and rr["topk_ids"].shape == (8, 2)

        # shared_input=None 回退使用 ffn_input；hidden_factor==1.0 时 return_split=False 与 routed+shared 逐位一致
        (r_d, s_d), _ = m1(ffn_in, seq_ctx, return_split=True)
        assert s_d is not None
        torch.testing.assert_close(s_d, exp_shared_default, atol=1e-5, rtol=1e-5)
        out_hf1, _ = m1(ffn_in, seq_ctx, return_split=False)
        assert torch.equal(out_hf1, r_d + s_d)

        # hidden_factor != 1.0 时按 hidden_factor 缩放合并输出
        out_hf2, _ = m2(ffn_in, None, shared_input=shared_in, return_split=False)
        assert torch.equal(out_hf2, (r_s + s_s) * 2.5)

    def test_base_moe_decoder_layer_domino_naive_fallback_and_async_fail_fast(self, monkeypatch: pytest.MonkeyPatch):
        # 验证无 ETP NaiveDispatcher 在 BaseMoEDecoderLayer Domino 下走同步回退，非 Naive dispatcher 的 async NotImplementedError 不被吞
        _apply_cpu_moe_shims(monkeypatch)
        hidden = 32
        cfg = MoEFFNConfig(
            hidden_size=hidden,
            moe_intermediate_size=32,
            n_routed_experts=4,
            num_experts_per_tok=2,
            n_shared_experts=1,
        )
        torch.manual_seed(17)
        m = MoEFFN(config=cfg, layer_idx=0, op_cfg=_CPU_MOE_OP_CFG)
        for p in m.parameters():
            torch.nn.init.normal_(p, std=0.05)
        assert isinstance(m.dispatcher, NaiveDispatcher) and m.dispatcher._expert_tp is None
        assert m.supports_async_domino is False

        class _SplitDominoLayer(BaseMoEDecoderLayer[Any, Any, str]):
            _domino_return_split = True

            def __init__(self, mlp: MoEFFN) -> None:
                super().__init__()
                self.mlp = mlp

            def _before_mlp(
                self,
                hidden_states: torch.Tensor,
                *,
                seq_ctx: SequenceContext,
                pos_emb: Any = None,
                static_meta: Any = None,
                carry: Any = None,
            ) -> tuple[torch.Tensor | MoEInput, str, Any, torch.Tensor | None]:
                assert pos_emb is None and carry == "ctx_tag"
                in_ids = seq_ctx.input_ids
                assert in_ids is not None
                return (
                    torch.nn.functional.rms_norm(hidden_states, (hidden,)),
                    f"state-{in_ids[0, 0].item()}",
                    None,
                    None,
                )

            def _after_mlp(
                self,
                mlp_out: Any,
                router_results: RouterResults | None,
                mlp_state: str,
                next_carry: Any,
                tap_feature: torch.Tensor | None,
            ) -> LayerForwardOutput:
                routed, shared = mlp_out
                return LayerForwardOutput(
                    hidden_states=routed + (shared if shared is not None else 0.0),
                    router_results=router_results,
                    next_carry=mlp_state,
                    tap_feature=tap_feature,
                )

        layer = _SplitDominoLayer(m)
        xs = [torch.randn(1, 6, hidden) for _ in range(2)]
        seq_ctxs = [
            SequenceContext.from_input_ids((cast(torch.LongTensor, torch.arange(6).view(1, 6) + i),), device="cpu")
            for i in range(2)
        ]
        pos_list: list[Any] = [None, None]

        outs = layer(xs, seq_ctx=seq_ctxs, position_embeddings=pos_list, carry=["ctx_tag", "ctx_tag"])
        assert [o.next_carry for o in outs] == ["state-0", "state-1"]
        for i, o in enumerate(outs):
            ffn_in = torch.nn.functional.rms_norm(xs[i], (hidden,))
            (r_ref, s_ref), _ = m(ffn_in, seq_ctxs[i], return_split=True)
            assert s_ref is not None
            torch.testing.assert_close(o.hidden_states, r_ref + s_ref, atol=1e-5, rtol=1e-5)

        class _AsyncFailFastDispatcher:
            """模拟 TorchAll2All RWA 等非 Naive dispatcher 在 async_op=True 下的显式
            fail-fast（系统通信边界）。"""

            def dispatch_preprocess(self, *, hidden_states: torch.Tensor, **kwargs: Any) -> Any:
                assert kwargs.get("async_op") is True
                raise NotImplementedError("router_weight_in_activation is not implemented with async_op")

        m.dispatcher = _AsyncFailFastDispatcher()
        assert m.supports_async_domino is True
        with pytest.raises(NotImplementedError, match="async_op"):
            layer(xs, seq_ctx=seq_ctxs, position_embeddings=pos_list, carry=["ctx_tag", "ctx_tag"])

    def test_reuse_during_recompute_outside_fullgraph_with_ac_and_compile(self, monkeypatch: pytest.MonkeyPatch):
        # 验证稳定 callable 的 reuse_during_recompute 放在标准 self.mlp(normed, seq_ctx) 外层，在重入 AC 与 fullgraph=False 编译下正常工作
        _apply_cpu_moe_shims(monkeypatch)
        is_cuda = torch.cuda.is_available()
        device = "cuda" if is_cuda else "cpu"
        # CUDA TMA group_gemm (m_grouped_gemm/k_grouped_gemm) 仅支持 BF16/FP16；CPU eager 保持 FP32
        dtype = torch.bfloat16 if is_cuda else torch.float32
        cfg = MoEFFNConfig(hidden_size=32, moe_intermediate_size=32, n_routed_experts=4, num_experts_per_tok=2)
        mlp = MoEFFN(config=cfg, layer_idx=0, op_cfg=None if is_cuda else _CPU_MOE_OP_CFG).to(
            device=device, dtype=dtype
        )
        for p in mlp.parameters():
            torch.nn.init.normal_(p, std=0.05)
        seq_ctx = SequenceContext.from_input_ids(
            (cast(torch.LongTensor, torch.ones(1, 8, dtype=torch.long, device=device)),), device=device
        )

        class _FrozenScaleLayer(nn.Module):
            def __init__(self, mlp: MoEFFN) -> None:
                super().__init__()
                self.mlp = mlp
                self.scale_calls = 0
                # 稳定 callable：在 __init__ 固定引用，避免每次访问生成新临时 lambda/闭包
                self._frozen_scale_fn = self._frozen_scale

            def _frozen_scale(self, h: torch.Tensor) -> torch.Tensor:
                self.scale_calls += 1
                with torch.no_grad():
                    return h.detach().float().mean(dim=-1, keepdim=True) * 0.1 + 1.0

            def forward(self, h: torch.Tensor) -> torch.Tensor:
                frozen = reuse_during_recompute(self._frozen_scale_fn, h)
                normed = torch.nn.functional.rms_norm(h, (32,))
                mlp_out, _ = self.mlp(normed, seq_ctx)
                return h + mlp_out * frozen.to(h.dtype)

        layer = _FrozenScaleLayer(mlp)
        ckpt_layer = apply_activation_checkpointing(layer, preserve_rng_state=True)
        h = torch.randn(1, 8, 32, device=device, dtype=dtype, requires_grad=True)
        out = ckpt_layer(h)
        out.float().square().mean().backward()
        assert layer.scale_calls == 1, f"expected frozen scale computed once and replayed, got {layer.scale_calls}"
        assert layer.mlp.experts.fused_w2.weight.grad is not None

        # 编译边界检查：外层 torch.compile(fullgraph=False) 不会因 reuse_during_recompute 的 compiler.disable 报错
        route_cache: dict[str, Any] = {}

        def stable_cached_route(h: torch.Tensor) -> torch.Tensor:
            if "ids" not in route_cache:
                with torch.no_grad():
                    route_cache["ids"] = mlp.route(torch.nn.functional.rms_norm(h, (32,)), seq_ctx)["topk_ids"]
            return route_cache["ids"]

        def outer(h: torch.Tensor) -> torch.Tensor:
            ids = reuse_during_recompute(stable_cached_route, h)
            return h + ids.float().unsqueeze(-1).mean() * 0.0

        out_eager = outer(h.detach())
        out_compiled = torch.compile(outer, fullgraph=False)(h.detach())
        torch.testing.assert_close(out_compiled, out_eager)

    def test_combine_epilogue_zero_op_and_factor_scaling(self, monkeypatch: pytest.MonkeyPatch):
        # 验证 _combine_epilogue 零分配直通与因子缩放语义，且单批 mlp 与 BaseMoEDecoderLayer Domino 均在 shared_experts 后调用它合并
        _apply_cpu_moe_shims(monkeypatch)
        hidden = 32
        routed = torch.randn(2, 5, hidden)
        shared = torch.randn(2, 5, hidden)

        def _cfg(n_shared: int, factor: float) -> MoEFFNConfig:
            return MoEFFNConfig(
                hidden_size=hidden,
                moe_intermediate_size=32,
                n_routed_experts=4,
                num_experts_per_tok=2,
                n_shared_experts=n_shared,
                hidden_factor=factor,
                router_config=NoAuxRouterConfig(
                    scoring_func="sigmoid",
                    router_scaling_factor=1.0,
                    norm_topk_prob=True,
                    n_group=1,
                    topk_group=1,
                ),
            )

        # shared=None 且 factor==1.0 严格返回原张量对象；shared 非 None 且 factor==1.0 与 routed+shared 逐位一致
        m_plain = MoEFFN(config=_cfg(0, 1.0), layer_idx=0, op_cfg=_CPU_MOE_OP_CFG).to("cpu")
        assert m_plain._combine_epilogue(routed, None) is routed
        assert torch.equal(m_plain._combine_epilogue(routed, shared), routed + shared)

        # factor!=1.0 时有/无 shared 均正确缩放
        m_scaled = MoEFFN(config=_cfg(1, 2.5), layer_idx=0, op_cfg=_CPU_MOE_OP_CFG).to("cpu")
        assert torch.equal(m_scaled._combine_epilogue(routed, None), routed * 2.5)
        assert torch.equal(m_scaled._combine_epilogue(routed, shared), (routed + shared) * 2.5)

        events: list[str] = []
        epilogue_rets: list[torch.Tensor] = []

        class _RecordingMoEFFN(MoEFFN):
            def _combine_epilogue(self, r: torch.Tensor, s: torch.Tensor | None) -> torch.Tensor:
                out = super()._combine_epilogue(r, s)
                events.append("epilogue")
                epilogue_rets.append(out)
                return out

        class _RecordingDispatcher(NaiveDispatcher):
            def combine_postprocess(self, *args: Any, **kwargs: Any) -> Any:
                out = super().combine_postprocess(*args, **kwargs)
                events.append("combine_postprocess_done")
                return out

        # e_score_correction_bias 在 __init__ 中按 get_device() 分配且未初始化：先显式落到 CPU 并清零 buffer、初始化参数
        m = _RecordingMoEFFN(config=_cfg(1, 1.0), layer_idx=0, op_cfg=_CPU_MOE_OP_CFG).to("cpu")
        for b in m.buffers():
            b.zero_()
        for p in m.parameters():
            nn.init.normal_(p, std=0.05)
        m.dispatcher = _RecordingDispatcher(n_routed_experts=4, moe_permute_backend="torch")
        assert m.shared_experts is not None
        m.shared_experts.register_forward_pre_hook(lambda mod, args: events.append("shared_experts_start"))

        seq_ctx = SequenceContext.from_input_ids((cast(torch.LongTensor, torch.arange(6).view(1, 6)),), device="cpu")
        x = torch.randn(1, 6, hidden)

        # 单批 forward：combine_postprocess 与 shared_experts 之后调用 _combine_epilogue，且返回值直接作为 forward 输出
        out, _ = m(x, seq_ctx, return_split=False)
        assert events == ["combine_postprocess_done", "shared_experts_start", "epilogue"]
        assert len(epilogue_rets) == 1 and epilogue_rets[0] is out

        # BaseMoEDecoderLayer Domino（同步回退）：每个微批同样经 _combine_epilogue 合并输出
        events.clear()
        epilogue_rets.clear()
        xs = [torch.randn(1, 6, hidden) for _ in range(2)]
        seq_ctxs = [
            SequenceContext.from_input_ids((cast(torch.LongTensor, torch.arange(6).view(1, 6)),), device="cpu")
            for _ in range(2)
        ]

        class _PlainDominoLayer(BaseMoEDecoderLayer[Any, Any, None]):
            def __init__(self, mlp: MoEFFN) -> None:
                super().__init__()
                self.mlp = mlp

            def _before_mlp(
                self,
                hidden_states: torch.Tensor,
                *,
                seq_ctx: SequenceContext,
                pos_emb: Any = None,
                static_meta: Any = None,
                carry: Any = None,
            ) -> tuple[torch.Tensor | MoEInput, None, Any, torch.Tensor | None]:
                return torch.nn.functional.rms_norm(hidden_states, (hidden,)), None, None, None

            def _after_mlp(
                self,
                mlp_out: Any,
                router_results: RouterResults | None,
                mlp_state: None,
                next_carry: Any,
                tap_feature: torch.Tensor | None,
            ) -> LayerForwardOutput:
                assert isinstance(mlp_out, torch.Tensor)
                return LayerForwardOutput(hidden_states=mlp_out, router_results=router_results)

        domino_outs = _PlainDominoLayer(m)(xs, seq_ctx=seq_ctxs, position_embeddings=[None, None])
        assert events == ["combine_postprocess_done", "shared_experts_start", "epilogue"] * 2
        assert len(epilogue_rets) == 2
        for o, ret in zip(domino_outs, epilogue_rets, strict=True):
            assert o.hidden_states is ret

        # 异步 Domino Loop C/D（_run_tickets async_op=True, return_split=False）：Loop C 先算 shared_experts，Loop D 于 combine_postprocess 后调 _combine_epilogue
        class _CpuAsyncDispatcher:
            """仅把外部 dispatcher 的 async_op=True 落到同步 NaiveDispatcher（隔离 CUDA
            Event/流边界），Loop B/C/D 仍走真实 MoEFFN。"""

            def __init__(self, inner: NaiveDispatcher) -> None:
                self._inner = inner

            def __getattr__(self, name: str) -> Any:
                fn = getattr(self._inner, name)

                def _wrapped(*args: Any, **kwargs: Any) -> Any:
                    kwargs["async_op"] = False
                    return fn(*args, **kwargs)

                return _wrapped

        events.clear()
        epilogue_rets.clear()
        m.dispatcher = _CpuAsyncDispatcher(_RecordingDispatcher(n_routed_experts=4, moe_permute_backend="torch"))
        async_tickets = [
            m.pre_dispatch(torch.nn.functional.rms_norm(h, (hidden,)), s_ctx, async_op=True)
            for h, s_ctx in zip(xs, seq_ctxs, strict=True)
        ]
        async_outs = m._run_tickets(async_tickets, async_op=True, return_split=False)
        assert events == ["shared_experts_start"] * 2 + ["combine_postprocess_done", "epilogue"] * 2
        assert len(epilogue_rets) == 2 and len(async_outs) == 2
        for out_i, ret in zip(async_outs, epilogue_rets, strict=True):
            assert out_i is ret

    def test_moeffn_compile_targets_fullgraph_and_ep_etp_mark_dynamic(self, monkeypatch: pytest.MonkeyPatch):
        # 验证实例级 fullgraph=True 编译（CPU eager 后端 / CUDA inductor 后端）前反向与重入 AC 跨变长序列对齐 eager、
        # 不污染 MoEFFN/MoEBlock 类方法，并验证 4 路 (ep_mesh, expert_tp_mesh) 的 mark_dynamic 触发矩阵
        hidden, inter = 64, 64
        is_cuda = torch.cuda.is_available()
        device = "cuda" if is_cuda else "cpu"
        # CUDA TMA group_gemm (m_grouped_gemm/k_grouped_gemm) 仅支持 BF16/FP16；CPU eager 保持 FP32
        dtype = torch.bfloat16 if is_cuda else torch.float32
        backend = "inductor" if is_cuda else "eager"
        noaux_cfg = NoAuxRouterConfig(
            scoring_func="sigmoid",
            router_scaling_factor=1.0,
            norm_topk_prob=True,
            n_group=1,
            topk_group=1,
        )
        router_cfgs: list[GreedyRouterConfig | NoAuxRouterConfig] = [noaux_cfg]
        if is_cuda:
            # CPU 上 GreedyRouter 的 int64 torch.histc 不支持 meta_histc；CUDA Inductor 下真实覆盖 Greedy 与 NoAux
            router_cfgs.append(
                GreedyRouterConfig(scoring_func="softmax", router_scaling_factor=1.0, norm_topk_prob=True)
            )
            monkeypatch.setattr(torch.backends.cuda.matmul, "allow_tf32", False)
        else:
            _apply_cpu_moe_shims(monkeypatch)

        class _TinyMoELayer(nn.Module):
            def __init__(self, mlp: MoEFFN) -> None:
                super().__init__()
                self.mlp = mlp

            def forward(self, x: torch.Tensor, seq_ctx: SequenceContext) -> torch.Tensor:
                out, _ = self.mlp(torch.nn.functional.rms_norm(x, (hidden,)), seq_ctx)
                return x + out

        for router_cfg in router_cfgs:
            torch.manual_seed(7)
            cfg = MoEFFNConfig(
                hidden_size=hidden,
                moe_intermediate_size=inter,
                n_routed_experts=4,
                num_experts_per_tok=2,
                n_shared_experts=1,
                with_shared_expert_gate=True,
                router_config=router_cfg,
            )
            # 先清零 buffer（含 torch.empty 分配的 e_score_correction_bias）并初始化参数，再 load_state_dict 同步给 comp_mlp
            eager_mlp = MoEFFN(config=cfg).to(device=device, dtype=dtype)
            for b in eager_mlp.buffers():
                b.zero_()
            for p in eager_mlp.parameters():
                nn.init.normal_(p, std=0.05)
            comp_mlp = MoEFFN(config=cfg).to(device=device, dtype=dtype)
            comp_mlp.load_state_dict(eager_mlp.state_dict())

            # 仅以 types.MethodType 绑定到实例 __dict__，类方法保持未编译
            for name in ("route", "shared_experts_forward", "_combine_epilogue"):
                compiled_fn = torch.compile(getattr(MoEFFN, name), fullgraph=True, backend=backend)
                setattr(comp_mlp, name, types.MethodType(compiled_fn, comp_mlp))
            if is_cuda:
                compiled_block = torch.compile(MoEBlock.forward, fullgraph=True, backend=backend)
                setattr(comp_mlp.experts, "forward", types.MethodType(compiled_block, comp_mlp.experts))

            assert not is_compiled_function(MoEFFN.route)
            assert not is_compiled_function(MoEFFN._combine_epilogue)
            assert not is_compiled_function(MoEFFN.shared_experts_forward)
            assert not is_compiled_function(MoEBlock.forward)

            tol = 2e-2 if is_cuda else 1e-4
            eager_layer = apply_activation_checkpointing(_TinyMoELayer(eager_mlp))
            comp_layer = apply_activation_checkpointing(_TinyMoELayer(comp_mlp))

            # 非 AC 真实 seq_ctx 前反向对齐（含 gate.weight 与 shared_experts 梯度），损失统一在 FP32 计算
            seq_ctx10 = SequenceContext.from_input_ids(
                (cast(torch.LongTensor, torch.arange(10).view(1, 10).to(device)),), device=device
            )
            x0 = torch.randn(1, 10, hidden, device=device, dtype=dtype)
            xe = x0.clone().requires_grad_(True)
            xc = x0.clone().requires_grad_(True)
            oe = _TinyMoELayer(eager_mlp)(xe, seq_ctx10)
            oc = _TinyMoELayer(comp_mlp)(xc, seq_ctx10)
            oe.float().square().mean().backward()
            oc.float().square().mean().backward()
            torch.testing.assert_close(oc, oe, atol=tol, rtol=tol)
            assert xc.grad is not None and xe.grad is not None
            torch.testing.assert_close(xc.grad, xe.grad, atol=tol, rtol=tol)
            assert eager_mlp.gate.weight.grad is not None and comp_mlp.gate.weight.grad is not None
            torch.testing.assert_close(comp_mlp.gate.weight.grad, eager_mlp.gate.weight.grad, atol=tol, rtol=tol)

            # 重入 AC 跨变长序列 (6, 8)：首次前向 no_grad 与重算 enable_grad 下编译图均正常反传
            for seq_len in (6, 8):
                eager_mlp.zero_grad(set_to_none=True)
                comp_mlp.zero_grad(set_to_none=True)
                seq_ctx = SequenceContext.from_input_ids(
                    (cast(torch.LongTensor, torch.arange(seq_len).view(1, seq_len).to(device)),), device=device
                )
                x_in = torch.randn(1, seq_len, hidden, device=device, dtype=dtype)
                xe = x_in.clone().requires_grad_(True)
                xc = x_in.clone().requires_grad_(True)
                oe = eager_layer(xe, seq_ctx)
                oc = comp_layer(xc, seq_ctx)
                oe.float().square().mean().backward()
                oc.float().square().mean().backward()
                torch.testing.assert_close(oc, oe, atol=tol, rtol=tol)
                assert xc.grad is not None and xe.grad is not None
                torch.testing.assert_close(xc.grad, xe.grad, atol=tol, rtol=tol)
                eager_params = dict(eager_mlp.named_parameters())
                comp_params = dict(comp_mlp.named_parameters())
                assert eager_params.keys() == comp_params.keys()
                for name, pe in eager_params.items():
                    pc = comp_params[name]
                    assert pe.grad is not None and pc.grad is not None, name
                    torch.testing.assert_close(pc.grad, pe.grad, atol=tol, rtol=tol)

            assert not is_compiled_function(MoEFFN.route)
            assert not is_compiled_function(MoEFFN._combine_epilogue)
            assert not is_compiled_function(MoEFFN.shared_experts_forward)

        # 4 路 (ep_mesh, expert_tp_mesh) mark_dynamic 矩阵（CPU eager 走真实 _run_tickets，仅在系统分布式边界补 mesh/distribute_tensor）
        _apply_cpu_moe_shims(monkeypatch)

        class _MeshStub:
            def __init__(self, n: int) -> None:
                self._n = n

            def size(self) -> int:
                return self._n

            def get_local_rank(self) -> int:
                return 0

            def get_group(self) -> None:
                return None

        monkeypatch.setattr(
            "xtuner.v1.module.grouped_linear.moe_group_linear.distribute_tensor",
            lambda weight, *args, **kwargs: weight,
        )
        md_calls: list[tuple[tuple[int, ...], int]] = []

        def _record_md(t: torch.Tensor, dim: int, **kwargs: Any) -> None:
            md_calls.append((tuple(t.shape), dim))

        monkeypatch.setattr(torch._dynamo, "maybe_mark_dynamic", _record_md)
        seq_ctx6 = SequenceContext.from_input_ids((cast(torch.LongTensor, torch.arange(6).view(1, 6)),), device="cpu")
        matrix_cases = [
            (None, None, False),
            (1, None, False),
            (2, None, True),
            (None, 2, True),
        ]
        for ep_size, etp_size, expected_ep_or_etp in matrix_cases:
            for rwa in (True, False):
                md_calls.clear()
                ep_mesh = cast(DeviceMesh, _MeshStub(ep_size)) if ep_size is not None else None
                etp_mesh = cast(DeviceMesh, _MeshStub(etp_size)) if etp_size is not None else None
                m = MoEFFN(
                    config=MoEFFNConfig(
                        hidden_size=hidden,
                        moe_intermediate_size=inter,
                        n_routed_experts=4,
                        num_experts_per_tok=2,
                        router_weight_in_activation=rwa,
                        router_config=noaux_cfg,
                    ),
                    layer_idx=0,
                    ep_mesh=ep_mesh,
                    expert_tp_mesh=etp_mesh,
                    op_cfg=_CPU_MOE_OP_CFG,
                ).to("cpu", dtype=torch.float32)
                for b in m.buffers():
                    b.zero_()
                for p in m.parameters():
                    nn.init.normal_(p, std=0.05)
                assert m._is_ep_or_etp is expected_ep_or_etp

                x = torch.randn(1, 6, hidden)
                m(x, seq_ctx6)
                if not expected_ep_or_etp:
                    assert md_calls == []
                elif rwa:
                    # hidden_states 为 [6*topk, hidden]，permuted_weights 为 [6*topk]，两者 dim 0 均标动态
                    assert sorted(md_calls) == [((12,), 0), ((12, hidden), 0)], md_calls
                else:
                    # permuted_weights 为 None 时只对 hidden_states 标动态 dim 0
                    assert md_calls == [((12, hidden), 0)], md_calls


@unittest.skipUnless(torch.cuda.is_available(), "requires CUDA/NCCL")
class TestMoEFFNDominoDistributed(DeterministicDDPTestCase):
    """MoEFFN Domino 微批多卡测试。"""

    @property
    def world_size(self) -> int:
        import os

        return int(os.getenv("XTUNER_TEST_WORLD_SIZE", "2"))

    def test_domino_shared_input_and_carry_pack(self):
        # 验证 Domino 经 BaseMoEDecoderLayer + MoEInput 在 Loop C 使用 shared_input 重叠并将 router_results/state 交给 _after_mlp
        pg = self.create_pg("cuda")
        rank = dist.get_rank()
        torch.cuda.set_device(rank % torch.cuda.device_count())
        world_size = dist.get_world_size(pg)
        mesh = init_device_mesh("cuda", (1, 1, world_size), mesh_dim_names=("dm_dp", "dm_ep", "dm_etp"))
        ep_mesh = mesh["dm_ep"]
        etp_mesh = mesh["dm_etp"]
        ep_tp_mesh = mesh["dm_ep", "dm_etp"]

        cfg = MoEFFNConfig(
            hidden_size=32,
            moe_intermediate_size=32,
            n_routed_experts=4,
            num_experts_per_tok=2,
            n_shared_experts=1,
        )
        m = MoEFFN(config=cfg, ep_mesh=ep_mesh, expert_tp_mesh=etp_mesh, ep_tp_mesh=ep_tp_mesh).to(
            device="cuda", dtype=torch.bfloat16
        )
        assert m._is_ep_or_etp is True
        torch.manual_seed(42)
        with torch.no_grad():
            for p in m.parameters():
                local = p.to_local() if isinstance(p, DTensor) else p
                torch.nn.init.normal_(local, std=0.05)

        torch.manual_seed(100 + rank)
        xs = [torch.randn(1, 16, 32, device="cuda", dtype=torch.bfloat16) for _ in range(3)]
        shareds = [torch.randn(1, 16, 32, device="cuda", dtype=torch.bfloat16) for _ in range(3)]
        seq_ctxs = [
            SequenceContext.from_input_ids((torch.ones(1, 16, dtype=torch.long, device="cuda"),), device="cuda")
            for _ in range(3)
        ]
        carries = [torch.randn(1, 16, 32, device="cuda", dtype=torch.bfloat16) for _ in range(3)]
        idx_of_ctx = {id(sc): i for i, sc in enumerate(seq_ctxs)}
        expected_ffn_inputs: list[torch.Tensor] = [torch.empty(0)] * 3

        class _SharedInputDominoLayer(BaseMoEDecoderLayer[Any, Any, torch.Tensor]):
            _domino_return_split = True

            def __init__(self, mlp: MoEFFN) -> None:
                super().__init__()
                self.mlp = mlp

            def _before_mlp(
                self,
                hidden_states: torch.Tensor,
                *,
                seq_ctx: SequenceContext,
                pos_emb: Any = None,
                static_meta: Any = None,
                carry: Any = None,
            ) -> tuple[torch.Tensor | MoEInput, torch.Tensor, Any, torch.Tensor | None]:
                i = idx_of_ctx[id(seq_ctx)]
                normed = torch.nn.functional.rms_norm(hidden_states, (32,))
                expected_ffn_inputs[i] = normed
                # 微批 0/1 使用独立 shared_input，微批 2 设 None 验证回退 ffn_input
                si = None if i == 2 else shareds[i]
                return MoEInput(ffn_input=normed, shared_input=si), carries[i], None, None

            def _after_mlp(
                self,
                mlp_out: Any,
                router_results: RouterResults | None,
                mlp_state: torch.Tensor,
                next_carry: Any,
                tap_feature: torch.Tensor | None,
            ) -> LayerForwardOutput:
                routed, shared = mlp_out
                return LayerForwardOutput(
                    hidden_states=routed + (shared if shared is not None else 0.0),
                    router_results=router_results,
                    next_carry=(mlp_state, routed, shared),
                )

        packed = _SharedInputDominoLayer(m)(xs, seq_ctx=seq_ctxs, position_embeddings=[None, None, None])
        assert len(packed) == 3
        for i, out in enumerate(packed):
            assert out.router_results is not None
            packed_carry, packed_routed, packed_shared = out.next_carry
            assert packed_carry is carries[i]
            assert packed_shared is not None and isinstance(packed_routed, torch.Tensor)
            exp_shared = m.shared_experts_forward(shareds[i] if i < 2 else expected_ffn_inputs[i])
            assert exp_shared is not None
            torch.testing.assert_close(packed_shared.float(), exp_shared.float(), atol=1e-3, rtol=1e-3)
            # 输出应等于 routed + shared（由 Loop 3 重叠产出）
            torch.testing.assert_close(
                out.hidden_states.float(), (packed_routed + exp_shared).float(), atol=1e-3, rtol=1e-3
            )

        dist.barrier()
        dist.destroy_process_group(pg)
