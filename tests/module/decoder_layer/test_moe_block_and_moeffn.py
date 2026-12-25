"""MoEBlock 扩展接缝与 MoEFFN 公开行为测试索引。

TestMoEBlockSeams:
  - test_is_gated_false_single_projection_and_default_relu_square: 非门控切 fused_w1 单投影且默认 ReLU² 与参考实现一致
  - test_act_fn_custom_open_protocol: 开放 act_fn 自定义激活在门控与非门控块均生效
  - test_moe_block_default_state_dict_backward_compatible: 默认门控 MoEBlock 的 state_dict 键保持兼容
TestMoEFFNSeams:
  - test_pre_moe_output_plain_slots_not_dataclass: PreMoEOutput 为纯 __slots__ 非 dataclass 且含 shared_input
  - test_moeffn_owns_expected_children_and_hf_state_keys: MoEFFN 拥有 gate/experts/shared_experts/dispatcher 且键含 mlp.
  - test_route_step_idx_selects_rollout_step: route 的 route_step_idx 覆盖默认 layer_idx 做路由回放
  - test_single_batch_combine_postprocess_before_shared_experts: 单批 forward 先完成 combine_postprocess 再执行 shared_experts 且输出梯度不变
  - test_execute_single_calls_prepare_and_shared_input: execute 单批调用 prepare_layer_inputs 并按 shared_input 路由共享分支
  - test_reuse_during_recompute_outside_fullgraph_with_ac_and_compile: reuse_during_recompute 在 AC 与 compile 边界外安全复用
TestMoEFFNDominoDistributed:
  - test_domino_shared_input_and_carry_pack: 2-GPU Domino 4 循环使用 shared_input 重叠并保持 carry/router_results 对齐
"""

import dataclasses
import unittest
from typing import Any

import pytest
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import DTensor
from torch.utils._pytree import tree_flatten

from xtuner._testing import DeterministicDDPTestCase
from xtuner.v1.data_proto import SequenceContext
from xtuner.v1.model.utils import apply_activation_checkpointing, reuse_during_recompute
from xtuner.v1.module.decoder_layer.moe_decoder_layer import MoEBlock
from xtuner.v1.module.decoder_layer.moe_ffn import MoEFFN, MoEFFNConfig, PreMoEOutput
from xtuner.v1.module.dispatcher.base import NaiveDispatcher
from xtuner.v1.module.router import RouterResults
from xtuner.v1.ops.moe.cuda.permute_unpermute import cuda_token_permute_torch, cuda_token_unpermute_torch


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
    """MoEFFN 结构、route、execute 与编译边界接缝测试。"""

    def test_pre_moe_output_plain_slots_not_dataclass(self):
        # 验证 PreMoEOutput 不是 dataclass、无 __dict__、__slots__ 含 shared_input 且不作为 PyTree 节点展开
        assert not dataclasses.is_dataclass(PreMoEOutput)
        assert set(PreMoEOutput.__slots__) == {"ffn_input", "router_results", "carry", "shared_input"}
        x = torch.randn(2, 4)
        rr: RouterResults = {
            "logits": torch.randn(2, 4),
            "router_weights": torch.randn(2, 4),
            "topk_weights": torch.randn(2, 2),
            "topk_ids": torch.zeros(2, 2, dtype=torch.long),
            "topkens_per_expert": torch.zeros(4, dtype=torch.long),
        }
        p0 = PreMoEOutput(x, rr, "c0")
        assert p0.shared_input is None and p0.carry == "c0"
        assert not hasattr(p0, "__dict__")
        shared = torch.randn(2, 4)
        p1 = PreMoEOutput(x, rr, "c1", shared_input=shared)
        assert p1.shared_input is shared
        flat, _ = tree_flatten(p1)
        assert flat == [p1]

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

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
    def test_route_step_idx_selects_rollout_step(self):
        # 验证 route(route_step_idx=...) 优先按指定步做路由回放，None 时默认用物理 layer_idx
        cfg = MoEFFNConfig(hidden_size=32, moe_intermediate_size=32, n_routed_experts=8, num_experts_per_tok=2)
        m = MoEFFN(config=cfg, layer_idx=1).cuda().to(torch.bfloat16)
        m.gate.weight.data.normal_(0, 0.1)
        seq_ctx = SequenceContext.from_input_ids((torch.randint(0, 10, (1, 6), device="cuda"),), device="cuda")
        seq_ctx.rollout_routed_experts = torch.tensor([[[0, 1], [2, 3], [4, 5], [6, 7]]], device="cuda")
        x = torch.randn(1, 6, 32, device="cuda", dtype=torch.bfloat16)

        default_res = m.route(x, seq_ctx)
        step3_res = m.route(x, seq_ctx, route_step_idx=3)
        step0_res = m.route(x, seq_ctx, route_step_idx=0)
        assert torch.equal(default_res["topk_ids"], seq_ctx.rollout_routed_experts[:, 1].long())
        assert torch.equal(step3_res["topk_ids"], seq_ctx.rollout_routed_experts[:, 3].long())
        assert torch.equal(step0_res["topk_ids"], seq_ctx.rollout_routed_experts[:, 0].long())

        # 超出回放层数时回退到实时路由而不崩溃
        fallback = m.route(x, seq_ctx, route_step_idx=99)
        assert fallback["topk_ids"].shape == (6, 2)

    def test_single_batch_combine_postprocess_before_shared_experts(self, monkeypatch: pytest.MonkeyPatch):
        # 验证单批 forward 先完成同步 combine_postprocess 释放预反置换缓冲再跑 shared_experts，且输出与梯度同旧顺序 0 误差
        # 示例:
        #   旧顺序: combine(async_op=False) -> shared_experts -> combine_postprocess（combined 缓冲横跨 shared_experts）
        #   新顺序: combine(async_op=False) -> combine_postprocess -> del combined -> shared_experts（输出/梯度 diff == 0.0）
        # 仅在系统内核边界替换 CPU 未实现的 permute/unpermute/group_gemm/histc，MoEFFN/NaiveDispatcher/MoEBlock 全走真实路径
        def _group_gemm_cpu(x: torch.Tensor, weight: torch.Tensor, split_sizes: torch.Tensor) -> torch.Tensor:
            outs = []
            offset = 0
            for i, count in enumerate(split_sizes.to(torch.long).tolist()):
                if count > 0:
                    outs.append(torch.nn.functional.linear(x[offset : offset + count], weight[i]))
                offset += count
            return torch.cat(outs, dim=0) if outs else x.new_empty((0, weight.shape[1]))

        orig_histc = torch.histc

        def _histc_cpu(input: torch.Tensor, bins: int = 100, min: float = 0, max: float = 0) -> torch.Tensor:
            if input.device.type == "cpu" and not input.is_floating_point():
                return torch.bincount(input.reshape(-1), minlength=bins).to(torch.float32)[:bins]
            return orig_histc(input, bins=bins, min=min, max=max)

        monkeypatch.setattr("xtuner.v1.module.dispatcher.base.permute", cuda_token_permute_torch)
        monkeypatch.setattr("xtuner.v1.module.dispatcher.base.unpermute", cuda_token_unpermute_torch)
        monkeypatch.setattr("xtuner.v1.module.grouped_linear.moe_group_linear.group_gemm", _group_gemm_cpu)
        monkeypatch.setattr(torch, "histc", _histc_cpu)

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
        mlp = MoEFFN(config=cfg, layer_idx=0)
        for p in mlp.parameters():
            torch.nn.init.normal_(p, std=0.05)

        mlp.dispatcher = _RecordingDispatcher(n_routed_experts=n_exp)
        assert mlp.shared_experts is not None

        def _on_shared_pre(mod: nn.Module, args: tuple[Any, ...]) -> None:
            events.append("shared_experts_start")

        mlp.shared_experts.register_forward_pre_hook(_on_shared_pre)

        topk_ids = torch.tensor(
            [[0, 2], [3, 1], [2, 0], [1, 3], [0, 3], [2, 1], [3, 0], [1, 2], [0, 1], [2, 3], [1, 0], [3, 2]],
            dtype=torch.long,
        )
        x0 = torch.randn(2, 6, hidden)
        tw0 = torch.softmax(torch.randn(12, 2), dim=-1)
        logits0 = torch.randn(12, n_exp)

        def _run_previous_order(x_in: torch.Tensor, tw_in: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
            # 基线：复刻修改前顺序（shared_experts_forward 在 combine_postprocess 之前）
            origin_shape = x_in.shape
            pre_d = mlp.dispatcher.dispatch_preprocess(
                hidden_states=x_in.reshape(-1, origin_shape[-1]),
                topk_ids=topk_ids,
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
            routed: torch.Tensor, shared: torch.Tensor | None, x_in: torch.Tensor, tw_in: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None, dict[str, torch.Tensor]]:
            assert shared is not None
            (routed.float().square().sum() + shared.float().square().sum()).backward()
            grads = {name: p.grad.detach().clone() for name, p in mlp.named_parameters() if p.grad is not None}
            return routed.detach(), shared.detach(), x_in.grad, tw_in.grad, grads

        mlp.zero_grad(set_to_none=True)
        x_ref = x0.clone().requires_grad_()
        tw_ref = tw0.clone().requires_grad_()
        r_ref, s_ref = _run_previous_order(x_ref, tw_ref)
        ref_out = _backward_and_grads(r_ref, s_ref, x_ref, tw_ref)
        events.clear()

        mlp.zero_grad(set_to_none=True)
        x_new = x0.clone().requires_grad_()
        tw_new = tw0.clone().requires_grad_()
        rr: RouterResults = {
            "logits": logits0,
            "router_weights": torch.softmax(logits0, dim=-1),
            "topk_weights": tw_new,
            "topk_ids": topk_ids,
            "topkens_per_expert": torch.zeros(n_exp, dtype=torch.long),
        }
        r_new, s_new = mlp(x_new, rr)
        new_out = _backward_and_grads(r_new, s_new, x_new, tw_new)

        # combine_postprocess 完成后 shared_experts 才开始执行
        assert events == ["combine_postprocess_done", "shared_experts_start"], events

        # 输出、输入/topk_weights 梯度及所有参数梯度与旧顺序严格 0 误差
        assert torch.equal(new_out[0], ref_out[0])
        assert torch.equal(new_out[1], ref_out[1])
        assert new_out[2] is not None and ref_out[2] is not None and torch.equal(new_out[2], ref_out[2])
        assert new_out[3] is not None and ref_out[3] is not None and torch.equal(new_out[3], ref_out[3])
        assert new_out[4].keys() == ref_out[4].keys()
        for name in new_out[4]:
            assert torch.equal(new_out[4][name], ref_out[4][name]), name

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
    def test_execute_single_calls_prepare_and_shared_input(self):
        # 验证单批 execute 调用 dispatcher.prepare_layer_inputs 且 shared_input 非空时替代 ffn_input 进入共享分支
        cfg = MoEFFNConfig(
            hidden_size=32,
            moe_intermediate_size=32,
            n_routed_experts=4,
            num_experts_per_tok=2,
            n_shared_experts=1,
            with_shared_expert_gate=True,
        )
        m = MoEFFN(config=cfg, layer_idx=0).cuda().to(torch.bfloat16)
        for p in m.parameters():
            torch.nn.init.normal_(p, std=0.05)

        class _PrepareDispatcher(NaiveDispatcher):
            def __init__(self) -> None:
                super().__init__(n_routed_experts=4)
                self.seen_inputs: list[list[torch.Tensor]] = []

            def prepare_layer_inputs(self, xs: list[torch.Tensor]):
                self.seen_inputs.append(list(xs))
                return [x * 2.0 for x in xs], ["moon_state_0"]

        m.dispatcher = _PrepareDispatcher()
        x = torch.randn(1, 8, 32, device="cuda", dtype=torch.bfloat16)
        shared_in = torch.randn(1, 8, 32, device="cuda", dtype=torch.bfloat16)
        seq_ctx = SequenceContext.from_input_ids((torch.ones(1, 8, dtype=torch.long, device="cuda"),), device="cuda")
        seen_pre_inputs = []
        seen_shares: list[torch.Tensor] = []
        carry_obj = torch.randn(1, 8, 32, device="cuda", dtype=torch.bfloat16)

        def pre_fn(i: int, h: torch.Tensor) -> PreMoEOutput[torch.Tensor]:
            seen_pre_inputs.append(h.detach().clone())
            normed = torch.nn.functional.rms_norm(h, (32,))
            return PreMoEOutput(
                ffn_input=normed, router_results=m.route(normed, seq_ctx), carry=carry_obj, shared_input=shared_in
            )

        def post_fn(i: int, routed: torch.Tensor, shared: torch.Tensor | None, carry: torch.Tensor) -> torch.Tensor:
            assert shared is not None and carry is carry_obj
            seen_shares.append(shared)
            return carry + routed + shared

        packed = m.execute(
            x,
            pre_fn=pre_fn,
            post_fn=post_fn,
            pack_fn=lambda h, rr, c: (h, rr["topk_ids"], c),
        )
        assert len(m.dispatcher.seen_inputs) == 1
        torch.testing.assert_close(seen_pre_inputs[0], x * 2.0)
        # pre_fn 的 ffn_input 是 normed(2x)，而 shared_input 是原始 shared_in（未乘 2）——区分二者即可验证分支输入
        expected_shared = m.shared_experts_forward(shared_in)
        assert expected_shared is not None
        torch.testing.assert_close(seen_shares[0], expected_shared)
        assert packed[2] is carry_obj

        # shared_input=None 时回退使用 pre.ffn_input
        default_shares: list[torch.Tensor] = []

        def pre_fn_default(i: int, h: torch.Tensor) -> PreMoEOutput[torch.Tensor]:
            normed = torch.nn.functional.rms_norm(h, (32,))
            return PreMoEOutput(ffn_input=normed, router_results=m.route(normed, seq_ctx), carry=h)

        def post_fn_default(
            i: int, routed: torch.Tensor, shared: torch.Tensor | None, carry: torch.Tensor
        ) -> torch.Tensor:
            assert shared is not None
            default_shares.append(shared)
            return carry + routed + shared

        m.execute(x, pre_fn=pre_fn_default, post_fn=post_fn_default, pack_fn=lambda h, rr, c: h)
        normed_expected = m.shared_experts_forward(torch.nn.functional.rms_norm(x * 2.0, (32,)))
        assert normed_expected is not None
        torch.testing.assert_close(default_shares[0], normed_expected)

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
    def test_reuse_during_recompute_outside_fullgraph_with_ac_and_compile(self):
        # 验证稳定 callable 的 reuse_during_recompute 放在 MoEFFN 外层，在重入 AC 与 fullgraph=False 编译下正常工作
        cfg = MoEFFNConfig(hidden_size=32, moe_intermediate_size=32, n_routed_experts=4, num_experts_per_tok=2)
        mlp = MoEFFN(config=cfg, layer_idx=0).cuda().to(torch.bfloat16)
        for p in mlp.parameters():
            torch.nn.init.normal_(p, std=0.05)
        seq_ctx = SequenceContext.from_input_ids((torch.ones(1, 8, dtype=torch.long, device="cuda"),), device="cuda")

        class _FrozenRouteLayer(nn.Module):
            def __init__(self, mlp: MoEFFN) -> None:
                super().__init__()
                self.mlp = mlp
                self.route_calls = 0
                # 稳定 callable：在 __init__ 固定引用，避免每次访问生成新临时 lambda/闭包
                self._frozen_route_fn = self._frozen_route

            def _frozen_route(self, h: torch.Tensor) -> dict[str, Any]:
                with torch.no_grad():
                    rr = self.mlp.route(torch.nn.functional.rms_norm(h, (32,)), seq_ctx)
                self.route_calls += 1
                return dict(rr)

            def forward(self, h: torch.Tensor) -> torch.Tensor:
                frozen = reuse_during_recompute(self._frozen_route_fn, h)
                normed = torch.nn.functional.rms_norm(h, (32,))
                rr: RouterResults = {
                    "logits": frozen["logits"],
                    "router_weights": frozen["router_weights"],
                    "topk_weights": frozen["topk_weights"],
                    "topk_ids": frozen["topk_ids"],
                    "topkens_per_expert": frozen["topkens_per_expert"],
                }
                routed, shared = self.mlp(normed, rr)
                out = h + routed + (shared if shared is not None else 0.0)
                return out

        layer = _FrozenRouteLayer(mlp)
        ckpt_layer = apply_activation_checkpointing(layer, preserve_rng_state=True)
        h = torch.randn(1, 8, 32, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        out = ckpt_layer(h)
        out.float().square().mean().backward()
        assert layer.route_calls == 1, f"expected frozen route computed once and replayed, got {layer.route_calls}"
        assert layer.mlp.experts.fused_w2.weight.grad is not None

        # 编译边界检查：外层 torch.compile(fullgraph=False) 不会因 reuse_during_recompute 的 compiler.disable 报错
        mlp_compile = MoEFFN(config=cfg, layer_idx=0).cuda().to(torch.bfloat16)
        for p in mlp_compile.parameters():
            torch.nn.init.normal_(p, std=0.05)
        route_cache: dict[str, Any] = {}

        def stable_cached_route(h: torch.Tensor) -> torch.Tensor:
            if "ids" not in route_cache:
                with torch.no_grad():
                    route_cache["ids"] = mlp_compile.route(torch.nn.functional.rms_norm(h, (32,)), seq_ctx)["topk_ids"]
            return route_cache["ids"]

        def outer(h: torch.Tensor) -> torch.Tensor:
            ids = reuse_during_recompute(stable_cached_route, h)
            return h + ids.float().unsqueeze(-1).mean() * 0.0

        out_eager = outer(h.detach())
        out_compiled = torch.compile(outer, fullgraph=False)(h.detach())
        torch.testing.assert_close(out_compiled, out_eager)


@unittest.skipUnless(torch.cuda.is_available(), "requires CUDA/NCCL")
class TestMoEFFNDominoDistributed(DeterministicDDPTestCase):
    """MoEFFN Domino 微批多卡测试。"""

    @property
    def world_size(self) -> int:
        import os

        return int(os.getenv("XTUNER_TEST_WORLD_SIZE", "2"))

    def test_domino_shared_input_and_carry_pack(self):
        # 验证 Domino execute 在 Loop 3 使用 PreMoEOutput.shared_input 并将 router_results/carry 原样交给 pack_fn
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
        expected_ffn_inputs: list[torch.Tensor] = []

        def pre_fn(i: int, h: torch.Tensor) -> PreMoEOutput[torch.Tensor]:
            normed = torch.nn.functional.rms_norm(h, (32,))
            expected_ffn_inputs.append(normed)
            rr = m.route(normed, seq_ctxs[i])
            # 微批 0/1 使用独立 shared_input，微批 2 设 None 验证回退 ffn_input
            si = None if i == 2 else shareds[i]
            return PreMoEOutput(ffn_input=normed, router_results=rr, carry=carries[i], shared_input=si)

        captured_shared: list[torch.Tensor | None] = [None] * 3
        captured_routed: list[torch.Tensor] = [torch.empty(0)] * 3

        def post_fn(i: int, routed: torch.Tensor, shared: torch.Tensor | None, carry: torch.Tensor) -> torch.Tensor:
            captured_shared[i] = shared
            captured_routed[i] = routed
            assert carry is carries[i]
            return routed + (shared if shared is not None else 0.0)

        packed = m.execute(
            xs,
            pre_fn=pre_fn,
            post_fn=post_fn,
            pack_fn=lambda h, rr, c: (h, rr["logits"], c),
        )
        assert len(packed) == 3
        for i in range(3):
            _, packed_logits, packed_carry = packed[i]
            assert packed_carry is carries[i]
            exp_shared = m.shared_experts_forward(shareds[i] if i < 2 else expected_ffn_inputs[i])
            assert exp_shared is not None and captured_shared[i] is not None
            torch.testing.assert_close(captured_shared[i].float(), exp_shared.float(), atol=1e-3, rtol=1e-3)
            # 输出应等于 routed + shared（由 Loop 3 重叠产出）
            torch.testing.assert_close(
                packed[i][0].float(), (captured_routed[i] + exp_shared).float(), atol=1e-3, rtol=1e-3
            )

        dist.barrier()
        dist.destroy_process_group(pg)
