"""共享 Dispatcher ``router_weight_in_activation`` 公开行为测试索引。

TestPostDispatchResultContract:
  - test_permuted_weights_key_is_required_non_optional: PostDispatchResult 及各子类均含必填非 optional 键 permuted_weights 且无 optional-key
TestNaiveCPUAndGPUActivationWeights:
  - test_naive_cpu_forward_and_router_grad_parity: CPU 上 Naive 前向与 router 梯度在 True/False 间等价
  - test_naive_gpu_moeffn_forward_and_gate_grad_parity: GPU 上真实 MoEBlock + MoEFFN 前向与 gate.weight.grad 等价
  - test_moe_block_weight_in_activation_fullgraph_compile: MoEBlock.forward 在 fullgraph=True 与动态形状下兼容 permuted_weights
  - test_zero_token_permuted_weights_autograd_edge: 0-token 时 permuted_weights 仍保留 autograd 连接且梯度可回传
  - test_permute_topk_weights_dropped_slots_zero_bit_and_nosync: _permute_topk_weights 含 -1 丢弃/无丢弃/全 -1/空张量在 BF16/FP32 下前反向 0-bit 对齐且无 aten::nonzero 同步
TestDistributedRouterWeightInActivation:
  - test_naive_etp_sync_and_domino_parity: 2-GPU Naive+ETP 同步单批与 Domino 异步微批前向及 gate 梯度等价
  - test_agrs_sync_and_domino_router_grad_nonzero_and_parity: 2-GPU AGRS 同步与 Domino 的 router 梯度非零且 True/False 等价
  - test_deepep_sync_and_async_parity: 2-GPU DeepEP 同步、异步与 2 微批 Domino 前向及梯度等价且 backward 内部无同步 current_stream_wait
  - test_torch_all2all_unsupported_submodes_fail_fast: TorchAll2AllDispatcher RWA 拒绝 tp_size>1 与 async_op=True
  - test_torch_all2all_rwa_parity_with_naive: 2-GPU TorchAll2All RWA（含 sum_in_expert_order=True）与 Naive 前向及 gate.weight.grad 一致
  - test_fp32_combine_precision_witness_dispatchers: Naive/TorchAll2All/DeepEP/AGRS 在 RWA 下 FP32 本地 combine 得 130.0 而非 BF16 截断的 128.0
TestClampedSwigluFP32InActivation:
  - test_moe_block_clamped_swiglu_fp32_single_rounding_and_compile: MoEBlock 在激活内 FP32 乘入路由权重且只舍入一次并兼容 fullgraph 编译
  - test_naive_fp32_combine_sum_matches_reference_order: Naive combine 在 FP32 求和并按 row_ids_map 逆映射正确对齐专家序（逐位匹配参考）
  - test_moeffn_clamped_swiglu_fp32_single_rounding_parity: MoEFFN + MoEBlock 端到端与纯 torch FP32 单次舍入专家循环数值及梯度一致
"""

import inspect
import unittest
from typing import Any
from unittest import mock

import pytest
import torch
import torch.distributed as dist
import torch.nn as nn
from mmengine.utils import is_installed
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import DTensor

from xtuner._testing import DeterministicDDPTestCase
from xtuner.v1.data_proto import SequenceContext
from xtuner.v1.module.decoder_layer.moe_decoder_layer import MoEActFnConfig, MoEBlock
from xtuner.v1.module.decoder_layer.moe_ffn import (
    LayerForwardOutput,
    MoEFFN,
    MoEFFNConfig,
    PreMLPStep,
    forward_domino_moe_layer,
)
from xtuner.v1.module.dispatcher import (
    PostDispatchResult,
    build_dispatcher,
)
from xtuner.v1.module.dispatcher import base as dispatcher_base
from xtuner.v1.module.dispatcher.agrs import (
    MoEAGRSCombineResult,
    MoEAGRSDispatcher,
    MoEAGRSDispatchResult,
    MoEAGRSPostDispatchResult,
    MoEAGRSPreCombineResult,
    MoEAGRSPreDispatchResult,
)
from xtuner.v1.module.dispatcher.base import NaiveDispatcher, NaivePostDispatchResult, _permute_topk_weights
from xtuner.v1.module.dispatcher.deepep import DeepEPPostDispatchResult
from xtuner.v1.module.dispatcher.torch_all2all import (
    TorchAll2AllDispatcher,
    TorchAll2AllDispatchResult,
    TorchAll2AllPostDispatchResult,
    TorchAll2AllPreDispatchResult,
)
from xtuner.v1.module.router import NoAuxRouterConfig, RouterResults
from xtuner.v1.ops.act_fn import native_clamped_swiglu_fp32
from xtuner.v1.ops.moe.cuda.permute_unpermute import cuda_token_permute_torch, cuda_token_unpermute_torch


class TestPostDispatchResultContract:
    """TypedDict 契约与 fail-fast 边界测试。"""

    def test_permuted_weights_key_is_required_non_optional(self):
        # 验证所有 PostDispatchResult 变体的 permuted_weights 均为必填键，且各结果 TypedDict 无 optional-key
        for cls in (
            PostDispatchResult,
            NaivePostDispatchResult,
            MoEAGRSPostDispatchResult,
            DeepEPPostDispatchResult,
            TorchAll2AllPostDispatchResult,
        ):
            assert "permuted_weights" in cls.__required_keys__, cls.__name__
            assert "permuted_weights" not in cls.__optional_keys__, cls.__name__
        for cls in (
            TorchAll2AllPreDispatchResult,
            TorchAll2AllDispatchResult,
            TorchAll2AllPostDispatchResult,
            MoEAGRSPreDispatchResult,
            MoEAGRSDispatchResult,
            MoEAGRSPostDispatchResult,
            MoEAGRSPreCombineResult,
            MoEAGRSCombineResult,
        ):
            assert not cls.__optional_keys__, (cls.__name__, cls.__optional_keys__)
        for key in ("router_weights", "row_of_slot"):
            assert key in TorchAll2AllPreDispatchResult.__required_keys__
        assert "router_weights" in TorchAll2AllDispatchResult.__required_keys__


def _make_ffn_for_naive(rwa: bool) -> MoEFFN:
    cfg = MoEFFNConfig(
        hidden_size=64,
        moe_intermediate_size=64,
        n_routed_experts=8,
        num_experts_per_tok=2,
        n_shared_experts=1,
        with_shared_expert_gate=True,
        router_weight_in_activation=rwa,
    )
    torch.manual_seed(123)
    m = MoEFFN(config=cfg, layer_idx=0)
    for p in m.parameters():
        torch.nn.init.normal_(p, std=0.05)
    return m.cuda().to(torch.bfloat16)


def _execute_moeffn_once(
    m: MoEFFN, x: torch.Tensor | list[torch.Tensor], seq_ctx: SequenceContext | list[SequenceContext]
) -> tuple[Any, Any]:
    if not isinstance(x, list):
        assert isinstance(seq_ctx, SequenceContext)
        h0, l_state = m.prepare_single_input(x)
        normed = torch.nn.functional.rms_norm(h0, (h0.shape[-1],))
        out, rr = m(normed, seq_ctx, layer_state=l_state)
        return h0 + out, rr["logits"]

    assert isinstance(seq_ctx, list)

    def before_mlp(h: torch.Tensor, *, seq_ctx: SequenceContext, **_kwargs: Any) -> PreMLPStep[torch.Tensor]:
        return PreMLPStep(torch.nn.functional.rms_norm(h, (h.shape[-1],)), h)

    def after_mlp(out: Any, rr: RouterResults, step: PreMLPStep[torch.Tensor]) -> LayerForwardOutput:
        return LayerForwardOutput(hidden_states=step.state + out, router_results=rr)

    outs = forward_domino_moe_layer(
        m,
        x,
        seq_ctx_list=seq_ctx,
        position_embeddings_list=[None] * len(x),
        before_mlp=before_mlp,
        after_mlp=after_mlp,
    )
    return [o.hidden_states for o in outs], [o.router_results["logits"] for o in outs if o.router_results is not None]


class TestNaiveCPUAndGPUActivationWeights:
    """Naive CPU/GPU 端到端数值与 router 梯度奇偶测试。"""

    def test_naive_cpu_forward_and_router_grad_parity(self):
        # 验证 CPU 上 Naive（外部 CUDA grouped_gemm 边界替换为纯 torch permute）True/False 前向与 gate 梯度一致
        torch.manual_seed(0)
        seq_len, hidden_size, n_experts, topk = 12, 32, 4, 2
        x0 = torch.randn(seq_len, hidden_size, dtype=torch.float32)
        w_exp = torch.randn(n_experts, hidden_size, hidden_size, dtype=torch.float32) * 0.1

        def run_once(rwa: bool):
            torch.manual_seed(7)
            gate = nn.Linear(hidden_size, n_experts, bias=False)
            x = x0.clone().requires_grad_(True)
            logits = gate(x)
            probs = torch.softmax(logits, dim=-1)
            topk_w, topk_ids = probs.topk(topk, dim=-1)
            # CPU torch.histc 仅支持浮点输入；dispatcher 内部 permute 前会转回 int32
            topk_ids = topk_ids.to(torch.float32)
            d = NaiveDispatcher(n_routed_experts=n_experts, router_weight_in_activation=rwa)
            pre = d.dispatch_preprocess(hidden_states=x, topk_ids=topk_ids, topk_weights=topk_w)
            disp = d.dispatch(pre_dispatched=pre, topk_weights=topk_w, decoding=False)
            post = d.dispatch_postprocess(pre_dispatched=pre, dispatched=disp)
            assert "permuted_weights" in post
            assert (post["permuted_weights"] is not None) == rwa
            xp = post["hidden_states"]
            tpe = [int(v) for v in post["tokens_per_expert"].tolist()]
            slices = []
            offset = 0
            for e, cnt in enumerate(tpe):
                if cnt:
                    part = torch.nn.functional.linear(xp[offset : offset + cnt], w_exp[e])
                    slices.append(part)
                    offset += cnt
            experts_out = torch.cat(slices, dim=0)
            if post["permuted_weights"] is not None:
                # 与 MoEBlock.forward 一致：在专家 down-proj 之前把路由权重乘入激活
                experts_out = experts_out * post["permuted_weights"].unsqueeze(-1)
            pre_c = d.combine_preprocess(
                hidden_states=experts_out,
                pre_dispatched=pre,
                dispatched=disp,
                post_dispatched=post,
            )
            comb = d.combine(
                pre_dispatched=pre,
                dispatched=disp,
                post_dispatched=post,
                pre_combined=pre_c,
                decoding=False,
            )
            out = d.combine_postprocess(
                pre_dispatched=pre,
                dispatched=disp,
                post_dispatched=post,
                pre_combined=pre_c,
                combined=comb,
            )["hidden_states"]
            out.square().mean().backward()
            assert gate.weight.grad is not None and gate.weight.grad.abs().sum() > 0
            return out, gate.weight.grad, x.grad

        with (
            mock.patch("xtuner.v1.module.dispatcher.base.permute", side_effect=cuda_token_permute_torch),
            mock.patch("xtuner.v1.module.dispatcher.base.unpermute", side_effect=cuda_token_unpermute_torch),
        ):
            out_f, gw_f, xg_f = run_once(False)
            out_t, gw_t, xg_t = run_once(True)

        torch.testing.assert_close(out_t, out_f, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(gw_t, gw_f, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(xg_t, xg_f, atol=1e-5, rtol=1e-5)

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_naive_gpu_moeffn_forward_and_gate_grad_parity(self):
        # 验证 GPU 上真实 MoEFFN + MoEBlock 在激活加权前后前向与 gate.weight.grad 非零且一致
        m_false = _make_ffn_for_naive(False)
        m_true = _make_ffn_for_naive(True)
        m_true.load_state_dict(m_false.state_dict())
        torch.manual_seed(99)
        x0 = torch.randn(1, 16, 64, device="cuda", dtype=torch.bfloat16)
        input_ids = torch.randint(0, 100, (1, 16), device="cuda")
        seq_ctx = SequenceContext.from_input_ids((input_ids,), device="cuda")

        results = []
        for m in (m_false, m_true):
            out, _ = _execute_moeffn_once(m, x0.clone(), seq_ctx)
            out.float().square().mean().backward()
            assert m.gate.weight.grad is not None and m.gate.weight.grad.abs().sum() > 0
            results.append((out, m.gate.weight.grad))

        out_f, gw_f = results[0]
        out_t, gw_t = results[1]
        torch.testing.assert_close(out_t.float(), out_f.float(), atol=0.02, rtol=0.02)
        rel_g = (gw_t.float() - gw_f.float()).norm() / gw_f.float().norm()
        assert rel_g < 0.03, f"gate grad relative diff too large: {rel_g}"

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_moe_block_weight_in_activation_fullgraph_compile(self):
        # 验证 MoEBlock.forward 在 fullgraph=True 编译下对 permuted_weights 做纯元素乘无 graph break
        block = (
            MoEBlock(
                hidden_size=64,
                moe_intermediate_size=64,
                n_routed_experts=4,
                is_gated=True,
            )
            .cuda()
            .to(torch.bfloat16)
        )
        for p in block.parameters():
            torch.nn.init.normal_(p, std=0.05)
        x = torch.randn(32, 64, device="cuda", dtype=torch.bfloat16)
        tpe = torch.tensor([8, 8, 8, 8], device="cuda", dtype=torch.long)
        w = torch.rand(32, device="cuda", dtype=torch.float32) + 0.5

        eager_out = block(x, tpe, False, permuted_weights=w)
        compiled = torch.compile(block, fullgraph=True)
        compiled_out = compiled(x, tpe, False, permuted_weights=w)
        torch.testing.assert_close(compiled_out.float(), eager_out.float(), atol=1e-2, rtol=1e-2)

        # 动态形状回归：hidden_states 与 permuted_weights 同时 mark_dynamic 后跨 token 行数调用不触发约束冲突
        dynamic_compiled = torch.compile(block, fullgraph=True)
        for n in (16, 24, 1, 32):
            x_dyn = torch.randn(n, 64, device="cuda", dtype=torch.bfloat16)
            w_dyn = torch.rand(n, device="cuda", dtype=torch.float32) + 0.5
            torch._dynamo.mark_dynamic(x_dyn, 0)
            torch._dynamo.mark_dynamic(w_dyn, 0)
            # 0 行输入不在 Triton group_gemm 支持范围内（内核内部 max 归约），0-token 权重路径由下一用例单独覆盖
            tpe_dyn = torch.tensor([n // 4] * 3 + [n - (n // 4) * 3], device="cuda", dtype=torch.long)
            eager_dyn = block(x_dyn, tpe_dyn, False, permuted_weights=w_dyn)
            out_dyn = dynamic_compiled(x_dyn, tpe_dyn, False, permuted_weights=w_dyn)
            torch.testing.assert_close(out_dyn.float(), eager_dyn.float(), atol=1e-2, rtol=1e-2)
        torch.cuda.synchronize()

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_zero_token_permuted_weights_autograd_edge(self):
        # 验证 0-token 输入经公开 Naive dispatch_postprocess 返回的 permuted_weights 保持 autograd 连通并回传空梯度
        d = NaiveDispatcher(n_routed_experts=4, router_weight_in_activation=True)
        x0 = torch.empty(0, 64, device="cuda", dtype=torch.bfloat16)
        ids = torch.empty(0, 2, device="cuda", dtype=torch.int32)
        w0 = torch.empty(0, 2, device="cuda", dtype=torch.float32, requires_grad=True)
        pre = d.dispatch_preprocess(hidden_states=x0, topk_ids=ids, topk_weights=w0)
        disp = d.dispatch(pre_dispatched=pre, topk_weights=w0)
        post = d.dispatch_postprocess(pre_dispatched=pre, dispatched=disp)
        pw = post["permuted_weights"]
        assert pw is not None and pw.shape == (0,)
        assert pw.grad_fn is not None
        pw.sum().backward()
        assert w0.grad is not None and w0.grad.shape == w0.shape

    def test_permute_topk_weights_dropped_slots_zero_bit_and_nosync(self):
        # 覆盖 cuda_token_permute 的 k-major 映射：含 -1 丢弃槽位、无丢弃槽位、全 -1、空张量与 1D 权重，
        # 验证 BF16/FP32 前反向与旧布尔掩码参考 0-bit 一致、NaN/Inf 丢弃槽不泄漏，且不触发 aten::nonzero 同步。
        def cuda_token_permute(*args, **kwargs):
            raise AssertionError("should not be called")

        def _ref_permute_topk_weights(
            topk_weights: torch.Tensor, row_ids_map: torch.Tensor, num_out_tokens: int
        ) -> torch.Tensor:
            w_km = topk_weights.t().reshape(-1) if topk_weights.dim() == 2 else topk_weights.reshape(-1)
            if row_ids_map.numel() != num_out_tokens:
                valid = row_ids_map >= 0
                row_ids_map = row_ids_map[valid]
                w_km = w_km[valid]
            return torch.index_copy(w_km.new_zeros(num_out_tokens), 0, row_ids_map.to(torch.int64), w_km)

        with mock.patch.object(dispatcher_base, "permute", cuda_token_permute):
            torch.manual_seed(7)
            for dtype in (torch.float32, torch.bfloat16):
                # 1) 含 -1 丢弃槽位（k-major [topk=3, tokens=4] -> 7 有效行 + 5 个 -1）
                row_ids_map = torch.tensor([0, -1, 2, 5, -1, 1, -1, 4, 3, -1, 6, -1], dtype=torch.int32)
                w_base = torch.randn(4, 3, dtype=dtype)
                w_ref = w_base.clone().requires_grad_(True)
                w_got = w_base.clone().requires_grad_(True)
                out_ref = _ref_permute_topk_weights(w_ref, row_ids_map, 7)
                out_got = _permute_topk_weights(w_got, row_ids_map, 7)
                assert torch.equal(out_got, out_ref)
                grad_out = torch.randn_like(out_ref)
                out_ref.backward(grad_out)
                out_got.backward(grad_out)
                assert w_ref.grad is not None and w_got.grad is not None
                assert torch.equal(w_got.grad, w_ref.grad)

                # 2) 无丢弃槽位（row_ids_map.numel() == num_out_tokens）
                full_map = torch.randperm(12, dtype=torch.int32)
                w_full_ref = w_base.clone().requires_grad_(True)
                w_full_got = w_base.clone().requires_grad_(True)
                out_full_ref = _ref_permute_topk_weights(w_full_ref, full_map, 12)
                out_full_got = _permute_topk_weights(w_full_got, full_map, 12)
                assert torch.equal(out_full_got, out_full_ref)
                g_full = torch.randn_like(out_full_ref)
                out_full_ref.backward(g_full)
                out_full_got.backward(g_full)
                assert w_full_ref.grad is not None and w_full_got.grad is not None
                assert torch.equal(w_full_got.grad, w_full_ref.grad)

                # 3) 全 -1（num_out_tokens == 0）与空张量 / row_ids_map=None 均保持 autograd 连接
                w_all_drop = w_base.clone().requires_grad_(True)
                out_all_drop = _permute_topk_weights(w_all_drop, torch.full((12,), -1, dtype=torch.int32), 0)
                assert out_all_drop.shape == (0,) and out_all_drop.dtype == dtype and out_all_drop.grad_fn is not None
                out_all_drop.sum().backward()
                assert w_all_drop.grad is not None and torch.equal(w_all_drop.grad, torch.zeros_like(w_all_drop))

                w_empty = torch.empty(0, 3, dtype=dtype, requires_grad=True)
                out_empty = _permute_topk_weights(w_empty, torch.empty(0, dtype=torch.int32), 0)
                assert out_empty.shape == (0,) and out_empty.dtype == dtype and out_empty.grad_fn is not None
                out_empty.sum().backward()
                assert w_empty.grad is not None and w_empty.grad.shape == w_empty.shape

                w_none = w_base.clone().requires_grad_(True)
                out_none = _permute_topk_weights(w_none, None, 7)
                assert out_none.shape == (0,) and out_none.grad_fn is not None
                out_none.sum().backward()
                assert w_none.grad is not None and torch.equal(w_none.grad, torch.zeros_like(w_none))

                # 4) 1D topk_weights 与丢弃槽含 NaN/Inf 不泄漏到有效输出或梯度
                w_bad = torch.tensor([1.5, float("nan"), float("inf"), -2.0], dtype=dtype, requires_grad=True)
                bad_map = torch.tensor([1, -1, -1, 0], dtype=torch.int32)
                out_bad = _permute_topk_weights(w_bad, bad_map, 2)
                assert torch.equal(out_bad, torch.tensor([-2.0, 1.5], dtype=dtype))
                out_bad.backward(torch.tensor([3.0, -4.0], dtype=dtype))
                assert w_bad.grad is not None
                assert torch.equal(w_bad.grad, torch.tensor([-4.0, 0.0, 0.0, 3.0], dtype=dtype))

            # 5) Profiler 确认前反向均不触发 aten::nonzero 或 IndexBackward0，且兼容 fullgraph=True
            w_prof = torch.randn(4, 3, dtype=torch.bfloat16, requires_grad=True)
            drop_map = torch.tensor([0, -1, 2, 5, -1, 1, -1, 4, 3, -1, 6, -1], dtype=torch.int32)
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof:
                out_prof = _permute_topk_weights(w_prof, drop_map, 7)
                out_prof.backward(torch.randn_like(out_prof))
            op_names = {evt.key for evt in prof.key_averages()}
            assert "aten::nonzero" not in op_names
            assert "IndexBackward0" not in op_names

            compiled = torch.compile(_permute_topk_weights, fullgraph=True)
            w_c = torch.randn(4, 3, dtype=torch.bfloat16, requires_grad=True)
            out_c = compiled(w_c, drop_map, 7)
            assert torch.equal(out_c, _permute_topk_weights(w_c.detach(), drop_map, 7))
            out_c.backward(torch.ones_like(out_c))
            assert w_c.grad is not None


class _GroupAlignedGate(nn.Module):
    """Two-group router producing expert ids from disjoint expert groups per top-k column (AGRS layout)."""

    def __init__(self, hidden_size: int, n_routed_experts: int) -> None:
        super().__init__()
        self.n_routed_experts = n_routed_experts
        self.weight = nn.Parameter(torch.randn(n_routed_experts, hidden_size) * 0.2)
        self.group_size = n_routed_experts // 2

    def forward(
        self, hidden_states: torch.Tensor, rollout_routed_experts: torch.Tensor | None = None
    ) -> RouterResults:
        h = hidden_states.reshape(-1, hidden_states.shape[-1]).float()
        logits = torch.nn.functional.linear(h, self.weight.float())
        probs = torch.softmax(logits, dim=-1)
        if rollout_routed_experts is not None:
            topk_ids = rollout_routed_experts.to(device=h.device, dtype=torch.long)
        else:
            g0 = probs[:, : self.group_size].topk(1, dim=-1).indices
            g1 = probs[:, self.group_size :].topk(1, dim=-1).indices + self.group_size
            topk_ids = torch.cat((g0, g1), dim=-1)
        topk_w = probs.gather(1, topk_ids)
        return {
            "logits": logits,
            "router_weights": probs,
            "topk_weights": topk_w,
            "topk_ids": topk_ids,
            "topkens_per_expert": torch.histc(
                topk_ids.float(), bins=self.n_routed_experts, min=0, max=self.n_routed_experts
            ),
        }


@unittest.skipUnless(torch.cuda.is_available(), "requires CUDA/NCCL")
class TestDistributedRouterWeightInActivation(DeterministicDDPTestCase):
    """多卡 EP/ETP 下共享 Dispatcher 激活加权前向与反向梯度等价测试。"""

    @property
    def world_size(self) -> int:
        import os

        return int(os.getenv("XTUNER_TEST_WORLD_SIZE", "2"))

    def _compare_runs(self, fn, label: str, grad_rtol_norm: float = 0.05, out_atol: float = 0.03) -> None:
        ref = fn(False)
        act = fn(True)
        torch.cuda.synchronize()
        for a, b in zip(ref[0], act[0]):
            torch.testing.assert_close(b.float(), a.float(), atol=out_atol, rtol=0.03)
        g_ref, g_act = ref[1], act[1]
        assert g_ref is not None and g_ref.abs().sum() > 0, f"{label}: reference gate grad is zero/None"
        assert g_act is not None and g_act.abs().sum() > 0, f"{label}: activation-weight gate grad is zero/None"
        rel = (g_act.float() - g_ref.float()).norm() / g_ref.float().norm().clamp_min(1e-8)
        assert rel < grad_rtol_norm, f"{label}: gate grad rel L2 diff {rel.item():.4f} >= {grad_rtol_norm}"

    def test_naive_etp_sync_and_domino_parity(self):
        # 验证 2-GPU Naive+ETP（含异步事件路径）同步单批与 Domino 微批的 True/False 前向与 gate 梯度等价
        pg = self.create_pg("cuda")
        rank = dist.get_rank()
        torch.cuda.set_device(rank % torch.cuda.device_count())
        world_size = dist.get_world_size(pg)
        mesh = init_device_mesh("cuda", (1, 1, world_size), mesh_dim_names=("etp_dp", "etp_ep", "etp_etp"))
        ep_mesh = mesh["etp_ep"]
        etp_mesh = mesh["etp_etp"]
        ep_tp_mesh = mesh["etp_ep", "etp_etp"]

        def make(rwa: bool) -> MoEFFN:
            cfg = MoEFFNConfig(
                hidden_size=64,
                moe_intermediate_size=64,
                n_routed_experts=8,
                num_experts_per_tok=2,
                n_shared_experts=0,
                router_weight_in_activation=rwa,
            )
            m = MoEFFN(config=cfg, ep_mesh=ep_mesh, expert_tp_mesh=etp_mesh, ep_tp_mesh=ep_tp_mesh).to(
                device="cuda", dtype=torch.bfloat16
            )
            torch.manual_seed(4321)
            with torch.no_grad():
                for p in m.parameters():
                    local = p.to_local() if isinstance(p, DTensor) else p
                    torch.nn.init.normal_(local, std=0.05)
            m.gate.weight.grad = None
            return m

        torch.manual_seed(77)
        x = torch.randn(1, 16, 64, device="cuda", dtype=torch.bfloat16)
        x_list = [torch.randn(1, 16, 64, device="cuda", dtype=torch.bfloat16) for _ in range(2)]
        seq_ctx = SequenceContext.from_input_ids((torch.ones(1, 16, dtype=torch.long, device="cuda"),), device="cuda")
        seq_list = [
            SequenceContext.from_input_ids((torch.ones(1, 16, dtype=torch.long, device="cuda"),), device="cuda")
            for _ in range(2)
        ]

        def run_sync(rwa: bool):
            m = make(rwa)
            out, _ = _execute_moeffn_once(m, x.clone(), seq_ctx)
            out.float().square().mean().backward()
            return [out], m.gate.weight.grad

        def run_domino(rwa: bool):
            m = make(rwa)
            outs, _ = _execute_moeffn_once(m, [h.clone() for h in x_list], seq_list)
            sum(o.float().square().mean() for o in outs).backward()
            return list(outs), m.gate.weight.grad

        self._compare_runs(run_sync, "Naive+ETP sync")
        self._compare_runs(run_domino, "Naive+ETP domino")

        # 激活加权关闭时 post['permuted_weights'] 为 None，开启时为非空 Tensor
        d_off = NaiveDispatcher(n_routed_experts=8, tp_group=pg, router_weight_in_activation=False)
        local_x = torch.randn(8, 64, device="cuda", dtype=torch.bfloat16)
        ids = torch.randint(0, 8, (8, 2), device="cuda")
        w = torch.softmax(torch.randn(8, 8, device="cuda"), dim=-1).gather(1, ids).contiguous()
        pre = d_off.dispatch_preprocess(hidden_states=local_x, topk_ids=ids, topk_weights=w)
        disp = d_off.dispatch(pre_dispatched=pre, topk_weights=w)
        post_off = d_off.dispatch_postprocess(pre_dispatched=pre, dispatched=disp)
        assert post_off["permuted_weights"] is None

        dist.barrier()
        dist.destroy_process_group(pg)

    def test_torch_all2all_unsupported_submodes_fail_fast(self):
        # 验证 TorchAll2All RWA 对 tp_size>1 与 async_op=True 子模式显式 fail-fast 抛 NotImplementedError
        pg = self.create_pg("cuda")
        rank = dist.get_rank()
        torch.cuda.set_device(rank % torch.cuda.device_count())

        with pytest.raises(NotImplementedError, match="tp_group"):
            TorchAll2AllDispatcher(
                n_routed_experts=8,
                process_group=pg,
                tp_group=pg,
                router_weight_in_activation=True,
            )

        d = TorchAll2AllDispatcher(n_routed_experts=8, process_group=pg, router_weight_in_activation=True)
        x = torch.randn(8, 64, device="cuda", dtype=torch.bfloat16)
        ids = torch.randint(0, 8, (8, 2), device="cuda", dtype=torch.int32)
        w = torch.ones(8, 2, device="cuda", dtype=torch.float32)

        with pytest.raises(NotImplementedError, match="async_op"):
            d.dispatch_preprocess(hidden_states=x, topk_ids=ids, topk_weights=w, async_op=True)

        pre = d.dispatch_preprocess(hidden_states=x, topk_ids=ids, topk_weights=w)
        disp = d.dispatch(pre_dispatched=pre, topk_weights=w)
        post = d.dispatch_postprocess(pre_dispatched=pre, dispatched=disp)
        ex = post["hidden_states"] * post["permuted_weights"].unsqueeze(-1).to(torch.bfloat16)
        pre_c = d.combine_preprocess(hidden_states=ex, pre_dispatched=pre, dispatched=disp, post_dispatched=post)
        comb = d.combine(pre_dispatched=pre, dispatched=disp, post_dispatched=post, pre_combined=pre_c)
        with pytest.raises(NotImplementedError, match="async_op"):
            d.combine_postprocess(
                pre_dispatched=pre,
                dispatched=disp,
                post_dispatched=post,
                pre_combined=pre_c,
                combined=comb,
                async_op=True,
            )

        dist.barrier()
        dist.destroy_process_group(pg)

    def test_torch_all2all_rwa_parity_with_naive(self):
        # 验证 2-GPU TorchAll2All RWA（含 sum_in_expert_order=True）与 Naive 的前向、gate.weight.grad 及输入梯度一致
        pg = self.create_pg("cuda")
        rank = dist.get_rank()
        ep_size = dist.get_world_size(pg)
        torch.cuda.set_device(rank % torch.cuda.device_count())

        seq_len, hidden, n_experts, topk = 16, 64, 16, 2
        local_experts = n_experts // ep_size

        def make_inputs():
            with torch.random.fork_rng(devices=["cuda"]):
                torch.manual_seed(1234)
                gate = torch.nn.Linear(hidden, n_experts, bias=False, device="cuda", dtype=torch.float32)
                w_exp = torch.randn(n_experts, hidden, hidden, device="cuda", dtype=torch.float32) * 0.05
                loss_w = torch.randn(seq_len, hidden, device="cuda", dtype=torch.float32)
            torch.manual_seed(999 + rank)
            x = torch.randn(seq_len, hidden, device="cuda", dtype=torch.float32, requires_grad=True)
            return gate, w_exp, x, loss_w

        def run_once(cls: Any, rwa: bool, sum_in_order: bool):
            gate, w_exp, x, loss_w = make_inputs()
            d: Any
            if cls is NaiveDispatcher:
                d = NaiveDispatcher(n_routed_experts=n_experts, router_weight_in_activation=rwa)
            else:
                d = cls(n_routed_experts=n_experts, process_group=pg, router_weight_in_activation=rwa)
            d.sum_in_expert_order = sum_in_order
            tw, tid = gate(x).softmax(dim=-1).topk(topk, dim=-1)
            tw = tw.float()
            pre = d.dispatch_preprocess(hidden_states=x, topk_ids=tid.to(torch.int32), topk_weights=tw)
            disp = d.dispatch(pre_dispatched=pre, topk_weights=tw)
            post = d.dispatch_postprocess(pre_dispatched=pre, dispatched=disp)
            xp = post["hidden_states"]
            tpe = post["tokens_per_expert"].tolist()
            w_local = w_exp if cls is NaiveDispatcher else w_exp[rank * local_experts : (rank + 1) * local_experts]
            parts, off = [], 0
            for e, cnt in enumerate(tpe):
                if cnt:
                    parts.append(torch.nn.functional.linear(xp[off : off + cnt], w_local[e]))
                    off += cnt
            ex = torch.cat(parts, dim=0).to(x.dtype)
            if post["permuted_weights"] is not None:
                ex = ex * post["permuted_weights"].unsqueeze(-1)
            pre_c = d.combine_preprocess(hidden_states=ex, pre_dispatched=pre, dispatched=disp, post_dispatched=post)
            comb = d.combine(pre_dispatched=pre, dispatched=disp, post_dispatched=post, pre_combined=pre_c)
            out = d.combine_postprocess(
                pre_dispatched=pre, dispatched=disp, post_dispatched=post, pre_combined=pre_c, combined=comb
            )["hidden_states"]
            (out * loss_w).sum().backward()
            assert gate.weight.grad is not None and gate.weight.grad.abs().sum() > 0
            assert x.grad is not None
            return out.detach(), gate.weight.grad.detach(), x.grad.detach()

        ref_off = run_once(NaiveDispatcher, False, False)
        act_off = run_once(TorchAll2AllDispatcher, False, False)
        for a, b in zip(act_off, ref_off):
            torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-5)

        ref_rwa = run_once(NaiveDispatcher, True, True)
        for sum_in_order in (False, True):
            act_rwa = run_once(TorchAll2AllDispatcher, True, sum_in_order)
            for a, b in zip(act_rwa, ref_rwa):
                torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-5)

        dist.barrier()
        dist.destroy_process_group(pg)

    def test_fp32_combine_precision_witness_dispatchers(self):
        # 验证 Naive/TorchAll2All/DeepEP/AGRS 在 RWA 下本地 combine 以 FP32 累加得 130.0，而非 BF16 逐次舍入的 128.0
        from xtuner.v1.module.dispatcher.deepep import DeepEPDispatcher

        pg = self.create_pg("cuda")
        rank = dist.get_rank()
        torch.cuda.set_device(rank % torch.cuda.device_count())

        vals5 = torch.tensor([128.0, 0.5, 0.5, 0.5, 0.5], device="cuda", dtype=torch.bfloat16)

        def assert_all_130(out: torch.Tensor, label: str):
            assert out.dtype == torch.bfloat16, f"{label} expected bfloat16 output, got {out.dtype}"
            torch.testing.assert_close(
                out[:, :1].float(),
                torch.full((out.shape[0], 1), 130.0, device="cuda", dtype=torch.float32),
                atol=0,
                rtol=0,
                msg=f"{label} FP32 combine witness expected 130.0, got {out[:, 0].float().tolist()}",
            )

        def expert_outputs_by_tpe(tpe: list[int], expert_vals: torch.Tensor, hidden: int) -> torch.Tensor:
            # 按置换后的专家分段构造 BF16 专家输出，每个专家段值固定，不依赖 row_ids_map 的具体布局
            parts = [expert_vals[e].expand(cnt, hidden) for e, cnt in enumerate(tpe) if cnt > 0]
            return torch.cat(parts, dim=0).to(torch.bfloat16) if parts else expert_vals.new_zeros((0, hidden))

        expert_vals5 = torch.zeros(16, device="cuda", dtype=torch.bfloat16)
        expert_vals5[:5] = vals5

        # 1) Naive：覆盖 sum_in_expert_order=False/True（后者同时走 torch_permuted 路径）
        ids_n = torch.tensor([[0, 1, 2, 3, 4]] * 4, device="cuda", dtype=torch.int32)
        tw_n = torch.ones(4, 5, device="cuda", dtype=torch.float32)
        for sio in (False, True):
            d_n = NaiveDispatcher(n_routed_experts=8, router_weight_in_activation=True)
            d_n.sum_in_expert_order = sio
            xin = torch.randn(4, 64, device="cuda", dtype=torch.bfloat16, requires_grad=sio)
            pre = d_n.dispatch_preprocess(hidden_states=xin, topk_ids=ids_n, topk_weights=tw_n)
            disp = d_n.dispatch(pre_dispatched=pre, topk_weights=tw_n)
            post = d_n.dispatch_postprocess(pre_dispatched=pre, dispatched=disp)
            ex = expert_outputs_by_tpe(post["tokens_per_expert"].tolist(), expert_vals5[:8], 64)
            ex = ex * post["permuted_weights"].unsqueeze(-1).to(torch.bfloat16)
            pre_c = d_n.combine_preprocess(hidden_states=ex, pre_dispatched=pre, dispatched=disp, post_dispatched=post)
            comb = d_n.combine(pre_dispatched=pre, dispatched=disp, post_dispatched=post, pre_combined=pre_c)
            out = d_n.combine_postprocess(
                pre_dispatched=pre, dispatched=disp, post_dispatched=post, pre_combined=pre_c, combined=comb
            )["hidden_states"]
            assert_all_130(out, f"Naive(sio={sio})")

        # 2) TorchAll2All：5 个非零槽都在 rank 0 本地专家 0..4，跨卡 all-to-all 回来后按 row_of_slot FP32 求和
        n_exp_a2a, n_tok_a2a = 16, 4
        ids_a = torch.tensor([[0, 1, 2, 3, 4]] * n_tok_a2a, device="cuda", dtype=torch.int32)
        tw_a = torch.ones(n_tok_a2a, 5, device="cuda", dtype=torch.float32)
        for sio in (False, True):
            d_a = TorchAll2AllDispatcher(
                n_routed_experts=n_exp_a2a, process_group=pg, router_weight_in_activation=True
            )
            d_a.sum_in_expert_order = sio
            xin_a = torch.randn(n_tok_a2a, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
            pre = d_a.dispatch_preprocess(hidden_states=xin_a, topk_ids=ids_a, topk_weights=tw_a)
            disp = d_a.dispatch(pre_dispatched=pre, topk_weights=tw_a)
            post = d_a.dispatch_postprocess(pre_dispatched=pre, dispatched=disp)
            local_vals_a = expert_vals5[rank * 8 : rank * 8 + 8]
            ex_a2a = expert_outputs_by_tpe(post["tokens_per_expert"].tolist(), local_vals_a, 64)
            ex_a2a = ex_a2a * post["permuted_weights"].unsqueeze(-1).to(torch.bfloat16)
            pre_c = d_a.combine_preprocess(
                hidden_states=ex_a2a, pre_dispatched=pre, dispatched=disp, post_dispatched=post
            )
            comb = d_a.combine(pre_dispatched=pre, dispatched=disp, post_dispatched=post, pre_combined=pre_c)
            out_a = d_a.combine_postprocess(
                pre_dispatched=pre, dispatched=disp, post_dispatched=post, pre_combined=pre_c, combined=comb
            )["hidden_states"]
            assert_all_130(out_a, f"TorchAll2All(sio={sio})")

        # 3) DeepEP：真实 k-major row_ids_map（rank 1 含 -1 非本地槽位）；5 个槽在 rank 0 本地，第 6 槽在 rank 1 贡献 0.0
        if is_installed("deep_ep"):
            n_exp_d, topk_d, n_tok_d = 16, 6, 4
            ids_d = torch.tensor([[0, 1, 2, 3, 4, 8]] * n_tok_d, device="cuda", dtype=torch.int32)
            tw_d = torch.ones(n_tok_d, topk_d, device="cuda", dtype=torch.float32)
            d_d = DeepEPDispatcher(n_routed_experts=n_exp_d, process_group=pg, router_weight_in_activation=True)
            xin_d = torch.randn(n_tok_d, 64, device="cuda", dtype=torch.bfloat16)
            pre = d_d.dispatch_preprocess(hidden_states=xin_d, topk_ids=ids_d, topk_weights=tw_d)
            disp = d_d.dispatch(pre_dispatched=pre, topk_weights=tw_d)
            post = d_d.dispatch_postprocess(pre_dispatched=pre, dispatched=disp)
            local_vals_d = expert_vals5[rank * 8 : rank * 8 + 8]
            ex_d = expert_outputs_by_tpe(post["tokens_per_expert"].tolist(), local_vals_d, 64)
            ex_d = ex_d * post["permuted_weights"].unsqueeze(-1).to(torch.bfloat16)
            pre_c = d_d.combine_preprocess(
                hidden_states=ex_d, pre_dispatched=pre, dispatched=disp, post_dispatched=post
            )
            comb = d_d.combine(pre_dispatched=pre, dispatched=disp, post_dispatched=post, pre_combined=pre_c)
            out_d = d_d.combine_postprocess(
                pre_dispatched=pre, dispatched=disp, post_dispatched=post, pre_combined=pre_c, combined=comb
            )["hidden_states"]
            assert_all_130(out_d, "DeepEP")

        # 4) AGRS：直接调用公开 combine_preprocess 验证 RWA 分支 FP32 求和（AGRS 全链路要求 K==ep_size，K=2 时 BF16 单加与 FP32 等价）
        d_g = MoEAGRSDispatcher(n_routed_experts=8, process_group=pg, router_weight_in_activation=True)
        ex_g = torch.zeros(5, 64, device="cuda", dtype=torch.bfloat16)
        ex_g[:, 0] = vals5
        # 负对照：旧 grouped_gemm unpermute(probs=ones) 对同一输入给出 BF16 截断的 128.0
        from xtuner.v1.ops.moe.cuda.permute_unpermute import cuda_token_unpermute

        old_bf16 = cuda_token_unpermute(
            ex_g,
            torch.arange(5, device="cuda", dtype=torch.int32),
            torch.ones(1, 5, device="cuda", dtype=torch.float32),
        )
        torch.testing.assert_close(old_bf16[:, 0].float(), torch.tensor([128.0], device="cuda"), atol=0, rtol=0)

        pre_c_g = d_g.combine_preprocess(
            hidden_states=ex_g,
            pre_dispatched=MoEAGRSPreDispatchResult(
                hidden_states=ex_g,
                topk_ids=ids_n[:1],
                forward_finished_event=None,
                backward_previous_event=None,
            ),
            dispatched=MoEAGRSDispatchResult(
                hidden_states=ex_g,
                topk_weights=torch.ones(1, 5, device="cuda", dtype=torch.float32),
                topk_ids=ids_n[:1],
                forward_finished_event=None,
                backward_previous_event=None,
            ),
            post_dispatched=MoEAGRSPostDispatchResult(
                hidden_states=ex_g,
                tokens_per_expert=torch.tensor([5], device="cuda"),
                row_ids_map=torch.arange(5, device="cuda", dtype=torch.int32),
                permuted_weights=ex_g.new_ones(5),
            ),
        )
        assert_all_130(pre_c_g["hidden_states"], "AGRS")

        dist.barrier()
        dist.destroy_process_group(pg)

    def test_agrs_sync_and_domino_router_grad_nonzero_and_parity(self):
        # 验证 2-GPU AGRS 同步与 Domino 异步微批在 True/False 下 router 梯度均非零且数值一致
        pg = self.create_pg("cuda")
        rank = dist.get_rank()
        torch.cuda.set_device(rank % torch.cuda.device_count())
        world_size = dist.get_world_size(pg)
        mesh = init_device_mesh("cuda", (1, world_size), mesh_dim_names=("ag_fsdp", "ag_ep"))
        ep_mesh = mesh["ag_ep"]

        def make(rwa: bool) -> MoEFFN:
            cfg = MoEFFNConfig(
                hidden_size=64,
                moe_intermediate_size=64,
                n_routed_experts=8,
                num_experts_per_tok=2,
                n_shared_experts=1,
                router_weight_in_activation=rwa,
                dispatcher="agrs",
            )
            gate = _GroupAlignedGate(64, 8).to(device="cuda", dtype=torch.bfloat16)
            m = MoEFFN(config=cfg, ep_mesh=ep_mesh, gate_override=gate).to(device="cuda", dtype=torch.bfloat16)
            torch.manual_seed(888 + rank)
            with torch.no_grad():
                for p in m.parameters():
                    local = p.to_local() if isinstance(p, DTensor) else p
                    torch.nn.init.normal_(local, std=0.05)
            with torch.no_grad():
                gate.weight.copy_(torch.randn_like(gate.weight) * 0.2)
            m.gate.weight.grad = None
            return m

        # 让所有 AGRS 比较共用完全相同的初始权重
        def make_pair(rwa: bool, ref_state: dict[str, Any] | None) -> tuple[MoEFFN, dict[str, Any]]:
            m = make(rwa)
            if ref_state is None:
                ref_state = {k: v.detach().clone() for k, v in m.state_dict().items()}
            m.load_state_dict(ref_state)
            return m, ref_state

        state_holder: list[dict[str, Any] | None] = [None]
        x = torch.randn(1, 16, 64, device="cuda", dtype=torch.bfloat16)
        x_list = [torch.randn(1, 16, 64, device="cuda", dtype=torch.bfloat16) for _ in range(2)]
        seq_ctx = SequenceContext.from_input_ids((torch.ones(1, 16, dtype=torch.long, device="cuda"),), device="cuda")
        seq_list = [
            SequenceContext.from_input_ids((torch.ones(1, 16, dtype=torch.long, device="cuda"),), device="cuda")
            for _ in range(2)
        ]

        def run_sync(rwa: bool):
            m, st = make_pair(rwa, state_holder[0])
            state_holder[0] = st
            out, _ = _execute_moeffn_once(m, x.clone(), seq_ctx)
            out.float().square().mean().backward()
            return [out], m.gate.weight.grad

        self._compare_runs(run_sync, "AGRS sync")

        # 额外确认 Domino 异步路径在默认 False 与 True 下 router 梯度都非零且互相对齐（连续 3 轮压测跨流事件同步）
        for _round in range(3):
            async_grads: list[torch.Tensor] = []
            for rwa in (False, True):
                m, st = make_pair(rwa, state_holder[0])
                outs, _ = _execute_moeffn_once(m, [h.clone() for h in x_list], seq_list)
                torch.stack([o.float().square().mean() for o in outs]).sum().backward()
                torch.cuda.synchronize()
                assert m.gate.weight.grad is not None and m.gate.weight.grad.abs().sum() > 0
                async_grads.append(m.gate.weight.grad.detach().clone())
            rel_async = (async_grads[1].float() - async_grads[0].float()).norm() / async_grads[0].float().norm()
            assert rel_async < 0.05, f"AGRS domino round {_round} gate grad rel diff {rel_async}"

        d_a2a = build_dispatcher(
            dispatcher="all2all",
            n_routed_experts=8,
            ep_group=pg,
            router_weight_in_activation=True,
        )
        assert isinstance(d_a2a, TorchAll2AllDispatcher)

        dist.barrier()
        dist.destroy_process_group(pg)

    @unittest.skipUnless(is_installed("deep_ep"), "deep_ep is not installed")
    def test_deepep_sync_and_async_parity(self):
        # 验证 2-GPU DeepEP（recv_topk_weights 已可微）同步与异步微批前向及 router 梯度等价
        from xtuner.v1.module.dispatcher.deepep import DeepEPDispatcher

        pg = self.create_pg("cuda")
        rank = dist.get_rank()
        torch.cuda.set_device(rank % torch.cuda.device_count())
        world_size = dist.get_world_size(pg)
        mesh = init_device_mesh("cuda", (1, world_size), mesh_dim_names=("de_fsdp", "de_ep"))
        ep_mesh = mesh["de_ep"]

        # 先直接验证 dispatcher 层 permuted_weights 非空且 combine 对齐
        d_check = DeepEPDispatcher(n_routed_experts=4, process_group=pg, router_weight_in_activation=True)
        bx = torch.randn(16, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        bw = (
            torch.softmax(torch.randn(16, 4, device="cuda"), dim=-1)
            .topk(2, dim=-1)
            .values.contiguous()
            .requires_grad_(True)
        )
        bids = torch.softmax(torch.randn(16, 4, device="cuda"), dim=-1).topk(2, dim=-1).indices.int().contiguous()
        pre_c = d_check.dispatch_preprocess(hidden_states=bx, topk_ids=bids, topk_weights=bw)
        disp_c = d_check.dispatch(pre_dispatched=pre_c, topk_weights=bw)
        post_c = d_check.dispatch_postprocess(pre_dispatched=pre_c, dispatched=disp_c)
        assert post_c["permuted_weights"] is not None
        assert post_c["permuted_weights"].shape[0] == post_c["hidden_states"].shape[0]
        post_c["permuted_weights"].sum().backward()
        assert bw.grad is not None and bw.grad.abs().sum() > 0

        def make(rwa: bool) -> MoEFFN:
            cfg = MoEFFNConfig(
                hidden_size=64,
                moe_intermediate_size=64,
                n_routed_experts=4,
                num_experts_per_tok=2,
                n_shared_experts=0,
                router_weight_in_activation=rwa,
                dispatcher="deepep",
            )
            m = MoEFFN(config=cfg, ep_mesh=ep_mesh).to(device="cuda", dtype=torch.bfloat16)
            torch.manual_seed(555)
            with torch.no_grad():
                for p in m.parameters():
                    local = p.to_local() if isinstance(p, DTensor) else p
                    torch.nn.init.normal_(local, std=0.05)
            return m

        torch.manual_seed(31)
        x = torch.randn(1, 16, 64, device="cuda", dtype=torch.bfloat16)
        seq_ctx = SequenceContext.from_input_ids((torch.ones(1, 16, dtype=torch.long, device="cuda"),), device="cuda")

        def run_sync(rwa: bool):
            m = make(rwa)
            out, _ = _execute_moeffn_once(m, x.clone(), seq_ctx)
            out.float().square().mean().backward()
            return [out], m.gate.weight.grad

        self._compare_runs(run_sync, "DeepEP sync", grad_rtol_norm=0.06)

        # DeepEP 异步通信使用自旋 kernel，与 Triton group_gemm 首次 autotune 同步存在已知竞争；
        # 异步路径用线性专家验证 DeepEPDispatcher 自身的 permuted_weights 与反向梯度契约。
        def run_deepep_async_grad(rwa: bool):
            torch.manual_seed(77)
            # 用可微 softmax gather 构造非平凡可微权重
            logits_leaf = torch.randn(16, 4, device="cuda", requires_grad=True)
            probs = torch.softmax(logits_leaf, dim=-1)
            tid = probs.topk(2, dim=-1).indices.int().contiguous()
            tw = probs.gather(1, tid.long()).contiguous()
            d = DeepEPDispatcher(n_routed_experts=4, process_group=pg, router_weight_in_activation=rwa)
            xi = torch.randn(16, 64, device="cuda", dtype=torch.bfloat16)
            pre = d.dispatch_preprocess(hidden_states=xi, topk_ids=tid, topk_weights=tw, async_op=True)
            disp = d.dispatch(pre_dispatched=pre, topk_weights=tw, async_op=True)
            post = d.dispatch_postprocess(pre_dispatched=pre, dispatched=disp, async_op=True)
            ex = post["hidden_states"] * 1.5
            if post["permuted_weights"] is not None:
                ex = ex * post["permuted_weights"].to(ex.dtype).unsqueeze(-1)
            pre_c = d.combine_preprocess(
                hidden_states=ex, pre_dispatched=pre, dispatched=disp, post_dispatched=post, async_op=True
            )
            comb = d.combine(
                pre_dispatched=pre, dispatched=disp, post_dispatched=post, pre_combined=pre_c, async_op=True
            )
            pc = d.combine_postprocess(
                pre_dispatched=pre,
                dispatched=disp,
                post_dispatched=post,
                pre_combined=pre_c,
                combined=comb,
                async_op=True,
            )
            pc["hidden_states"].float().square().mean().backward()
            assert logits_leaf.grad is not None and logits_leaf.grad.abs().sum() > 0
            return pc["hidden_states"], logits_leaf.grad

        af, gf = run_deepep_async_grad(False)
        at, gt = run_deepep_async_grad(True)
        torch.cuda.synchronize()
        torch.testing.assert_close(at.float(), af.float(), atol=0.03, rtol=0.03)
        torch.testing.assert_close(gt, gf, atol=0.02, rtol=0.05)

        # 2 微批异步 Domino 奇偶：hidden_states 不设 requires_grad，专门检验 tp_size=1 下 topk_weights 的 prehook 等待；
        # 同时断言 DeepEPDispatch/DeepEPCombine.backward 内部不直接调用 current_stream_wait，等待都在消费方 prehook 中
        from deep_ep import EventOverlap

        def run_domino_async(rwa: bool) -> tuple[list[torch.Tensor], torch.Tensor]:
            torch.manual_seed(88)
            gate_w = nn.Parameter(torch.randn(4, 64, device="cuda", dtype=torch.float32) * 0.3)
            w_exp = torch.randn(4, 64, 64, device="cuda", dtype=torch.float32) * 0.05
            d = DeepEPDispatcher(n_routed_experts=4, process_group=pg, router_weight_in_activation=rwa)
            xs = [torch.randn(16, 64, device="cuda", dtype=torch.bfloat16) for _ in range(2)]

            pre_list, tw_list = [], []
            for xi in xs:
                probs = torch.softmax(torch.nn.functional.linear(xi.float(), gate_w), dim=-1)
                tw, tid = probs.topk(2, dim=-1)
                tw = tw.contiguous()
                pre = d.dispatch_preprocess(hidden_states=xi, topk_ids=tid, topk_weights=tw, async_op=True)
                pre_list.append(pre)
                tw_list.append(tw)

            disp_list, post_list, pre_c_list = [], [], []
            for i in range(2):
                pre = pre_list[i]
                disp = d.dispatch(pre_dispatched=pre, topk_weights=tw_list[i], async_op=True)
                post = d.dispatch_postprocess(pre_dispatched=pre, dispatched=disp, async_op=True)
                xp = post["hidden_states"]
                tpe = [int(v) for v in post["tokens_per_expert"].tolist()]
                parts = []
                off = 0
                local_start = rank * 2
                for local_e, cnt in enumerate(tpe):
                    if cnt:
                        parts.append(
                            torch.nn.functional.linear(xp[off : off + cnt].float(), w_exp[local_start + local_e])
                        )
                        off += cnt
                ex = torch.cat(parts, dim=0).to(torch.bfloat16)
                if post["permuted_weights"] is not None:
                    ex = ex * post["permuted_weights"].unsqueeze(-1).to(ex.dtype)
                pre_c = d.combine_preprocess(
                    hidden_states=ex, pre_dispatched=pre, dispatched=disp, post_dispatched=post, async_op=True
                )
                disp_list.append(disp)
                post_list.append(post)
                pre_c_list.append(pre_c)

            combs = [
                d.combine(
                    pre_dispatched=pre_list[i],
                    dispatched=disp_list[i],
                    post_dispatched=post_list[i],
                    pre_combined=pre_c_list[i],
                    async_op=True,
                )
                for i in range(2)
            ]
            outs = [
                d.combine_postprocess(
                    pre_dispatched=pre_list[i],
                    dispatched=disp_list[i],
                    post_dispatched=post_list[i],
                    pre_combined=pre_c_list[i],
                    combined=combs[i],
                    async_op=True,
                )["hidden_states"]
                for i in range(2)
            ]

            orig_wait = EventOverlap.current_stream_wait
            wait_callers: list[str] = []

            def _spy_wait(self: EventOverlap) -> None:
                frame = inspect.currentframe()
                assert frame is not None and frame.f_back is not None
                wait_callers.append(frame.f_back.f_code.co_qualname)
                orig_wait(self)

            with mock.patch.object(EventOverlap, "current_stream_wait", _spy_wait):
                torch.stack([o.float().square().mean() for o in outs]).sum().backward()

            forbidden = [c for c in wait_callers if "DeepEPDispatch.backward" in c or "DeepEPCombine.backward" in c]
            assert not forbidden, f"backward called current_stream_wait synchronously: {forbidden}"
            prehook_waits = [c for c in wait_callers if "_backward_pre_hook" in c]
            assert prehook_waits, f"expected consumer prehooks to call current_stream_wait, got {wait_callers}"
            assert gate_w.grad is not None and gate_w.grad.abs().sum() > 0
            torch.cuda.synchronize()
            return outs, gate_w.grad.detach().clone()

        outs_ref, gw_ref = run_domino_async(False)
        outs_act, gw_act = run_domino_async(True)
        for a, b in zip(outs_ref, outs_act):
            torch.testing.assert_close(b.float(), a.float(), atol=0.03, rtol=0.03)
        torch.testing.assert_close(gw_act, gw_ref, atol=0.03, rtol=0.08)

        dist.barrier()
        dist.destroy_process_group(pg)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
class TestClampedSwigluFP32InActivation:
    """clamped_swiglu_fp32 激活内路由加权与 FP32 combine 求和的精确对齐测试。"""

    def test_moe_block_clamped_swiglu_fp32_single_rounding_and_compile(self):
        # 验证 MoEBlock 自动派生 act_takes_router_weights，激活内 FP32 乘权重舍入一次且 fullgraph 编译一致
        torch.manual_seed(11)
        hidden, inter, n_exp = 64, 64, 4
        block = (
            MoEBlock(
                hidden_size=hidden,
                moe_intermediate_size=inter,
                n_routed_experts=n_exp,
                moe_act_fn_cfg=MoEActFnConfig(act_type="clamped_swiglu_fp32", clip_limit=10.0),
            )
            .cuda()
            .to(torch.bfloat16)
        )
        assert block.act_takes_router_weights
        for p in block.parameters():
            torch.nn.init.normal_(p, std=0.05)
        x = torch.randn(32, hidden, device="cuda", dtype=torch.bfloat16)
        tpe = torch.tensor([8, 8, 8, 8], device="cuda", dtype=torch.long)
        w = (torch.rand(32, device="cuda", dtype=torch.float32) + 0.5).requires_grad_(True)

        out = block(x, tpe, False, permuted_weights=w)
        w1w3 = block.fused_w1w3.weight.view(n_exp, 2 * inter, hidden)
        w2 = block.fused_w2.weight.view(n_exp, hidden, inter)
        ref_parts = []
        off = 0
        for e, cnt in enumerate(tpe.tolist()):
            gu = torch.nn.functional.linear(x[off : off + cnt], w1w3[e])
            act = native_clamped_swiglu_fp32(gu, split_dim=-1, limit=10.0, router_weights=w[off : off + cnt])
            ref_parts.append(torch.nn.functional.linear(act, w2[e]))
            off += cnt
        ref = torch.cat(ref_parts, dim=0)
        torch.testing.assert_close(out.float(), ref.float(), atol=1e-2, rtol=1e-2)

        compiled = torch.compile(block, fullgraph=True)
        out_c = compiled(x, tpe, False, permuted_weights=w)
        torch.testing.assert_close(out_c.float(), out.float(), atol=1e-2, rtol=1e-2)

        out.float().sum().backward()
        assert w.grad is not None and w.grad.abs().sum() > 0

    def test_naive_fp32_combine_sum_matches_reference_order(self):
        # 覆盖 grouped_gemm row_ids_map 逆映射与 torch_permuted 两条路径，expert_order=True 下与专家序参考逐位相同
        tokens, topk, hidden, n_exp = 16, 3, 32, 8
        for expert_order in (False, True):
            for requires_grad in (False, True):
                torch.manual_seed(5)
                x = torch.randn(tokens, hidden, device="cuda", dtype=torch.bfloat16, requires_grad=requires_grad)
                topk_ids = torch.stack([torch.randperm(n_exp, device="cuda")[:topk] for _ in range(tokens)]).to(
                    torch.int32
                )
                topk_w = torch.softmax(torch.randn(tokens, topk, device="cuda"), dim=-1).requires_grad_(True)

                d = NaiveDispatcher(n_routed_experts=n_exp, router_weight_in_activation=True)
                d.sum_in_expert_order = expert_order
                pre = d.dispatch_preprocess(hidden_states=x, topk_ids=topk_ids, topk_weights=topk_w)
                disp = d.dispatch(pre_dispatched=pre, topk_weights=topk_w, decoding=False)
                post = d.dispatch_postprocess(pre_dispatched=pre, dispatched=disp)
                pw = post["permuted_weights"]
                assert pw is not None

                # 逐元素模拟专家变换并在激活内乘入路由权重，避免 GEMM 分块舍入差异干扰 combine 对齐校验
                experts_out = (post["hidden_states"].float() * 1.25 * pw.unsqueeze(-1)).to(torch.bfloat16)
                pre_c = d.combine_preprocess(
                    hidden_states=experts_out, pre_dispatched=pre, dispatched=disp, post_dispatched=post
                )
                comb = d.combine(
                    pre_dispatched=pre, dispatched=disp, post_dispatched=post, pre_combined=pre_c, decoding=False
                )
                out = d.combine_postprocess(
                    pre_dispatched=pre,
                    dispatched=disp,
                    post_dispatched=post,
                    pre_combined=pre_c,
                    combined=comb,
                )["hidden_states"]

                ref_rows = []
                for t in range(tokens):
                    order = sorted(range(topk), key=lambda k: int(topk_ids[t, k])) if expert_order else range(topk)
                    terms = [(x[t].float() * 1.25 * topk_w[t, k].float()).to(torch.bfloat16).float() for k in order]
                    total = terms[0]
                    for term in terms[1:]:
                        total = total + term
                    ref_rows.append(total.to(torch.bfloat16))
                ref = torch.stack(ref_rows, dim=0)
                if expert_order:
                    torch.testing.assert_close(out, ref, rtol=0, atol=0)
                else:
                    torch.testing.assert_close(out.float(), ref.float(), atol=0.02, rtol=1e-2)
                (out.float().sum()).backward()
                assert topk_w.grad is not None and topk_w.grad.abs().sum() > 0
                if requires_grad:
                    assert x.grad is not None and x.grad.abs().sum() > 0

    def test_moeffn_clamped_swiglu_fp32_single_rounding_parity(self):
        # 端到端验证 MoEFFN（sqrtsoftplus 路由 + clamped_swiglu_fp32 + FP32 combine）对齐纯 torch 参考专家循环
        torch.manual_seed(21)
        hidden, inter, n_exp, topk = 64, 64, 8, 2
        limit = 10.0
        cfg = MoEFFNConfig(
            hidden_size=hidden,
            moe_intermediate_size=inter,
            n_routed_experts=n_exp,
            num_experts_per_tok=topk,
            n_shared_experts=1,
            hidden_act="silu",
            swiglu_limit=limit,
            act_in_fp32=True,
            moe_act_fn_cfg=MoEActFnConfig(act_type="clamped_swiglu_fp32", clip_limit=limit),
            router_config=NoAuxRouterConfig(
                n_group=1,
                topk_group=1,
                scoring_func="sqrtsoftplus",
                router_scaling_factor=1.0,
                norm_topk_prob=True,
                router_bias_update_speed=0.0,
            ),
            router_weight_in_activation=True,
            dispatcher=None,
        )
        m = MoEFFN(config=cfg, layer_idx=0).cuda().to(torch.bfloat16)
        m.dispatcher.sum_in_expert_order = True
        for p in m.parameters():
            torch.nn.init.normal_(p, std=0.05)
        input_ids = torch.randint(0, 100, (1, 16), device="cuda")
        seq_ctx = SequenceContext.from_input_ids((input_ids,), device="cuda")
        x = torch.randn(1, 16, hidden, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        (routed, shared), rr = m(x, seq_ctx, return_split=True)
        assert m.experts.act_takes_router_weights

        tokens = x.detach().reshape(-1, hidden)
        topk_ids, topk_w = rr["topk_ids"].detach(), rr["topk_weights"].detach()
        w1w3 = m.experts.fused_w1w3.weight.view(n_exp, 2 * inter, hidden)
        w2 = m.experts.fused_w2.weight.view(n_exp, hidden, inter)
        combined = torch.zeros(tokens.shape, dtype=torch.float32, device="cuda")
        for e in range(n_exp):
            ti, slot = (topk_ids == e).nonzero(as_tuple=True)
            if ti.numel() == 0:
                continue
            gu = torch.nn.functional.linear(tokens[ti], w1w3[e])
            act = native_clamped_swiglu_fp32(gu, split_dim=-1, limit=limit, router_weights=topk_w[ti, slot])
            combined.index_add_(0, ti, torch.nn.functional.linear(act, w2[e]).float())
        ref_routed = combined.to(tokens.dtype).reshape_as(routed)
        torch.testing.assert_close(routed.float(), ref_routed.float(), atol=2e-2, rtol=2e-2)

        (routed.float().square().mean() + shared.float().square().mean()).backward()
        assert x.grad is not None and x.grad.abs().sum() > 0
        assert m.gate.weight.grad is not None and m.gate.weight.grad.abs().sum() > 0
