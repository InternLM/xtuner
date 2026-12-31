"""L2 模型私有算子（GPT-OSS ``ops/`` GptOssFlashSinkAttnOp）``OpConformanceSuite`` 外部
Gold 锚定与 Gate 1~7 Good Tests。

- TestGptOssFlashSinkAttnGpuConformance
  - 继承 OpConformanceSuite 全部 9 个测试（GPU 上验证 GptOssFlashSinkAttnOp 相对 HF GPT-OSS sink Gold 锚定 Oracle 的前反向/编译/SP 契约，零 skipif）
- TestGptOssFlashSinkOracleCpuConformance
  - 继承 OpConformanceSuite 全部 9 个测试（CPU 上验证 GptOssFlashSinkAttnOp 的 oracle_op 与 HF sink Gold 逐位锚定及 Gate 6/7 契约）
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
import torch

from xtuner._testing.op_conformance import OpConformanceSpec, OpConformanceSuite
from xtuner.v1.model.gpt_oss.ops import GPT_OSS_FLASH_SINK_ATTN
from xtuner.v1.ops.attn import TORCH_EAGER_ATTN, resolve_attn_op, slice_sinks_for_sp


def _hf_gpt_oss_sink_gold(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, cu: torch.Tensor, s_aux: torch.Tensor
) -> torch.Tensor:
    """官方 HF ``transformers.models.gpt_oss`` eager_attention_forward sink 注意力外部
    Gold。"""
    from transformers.models.gpt_oss.modeling_gpt_oss import eager_attention_forward

    seq_q = q.size(2)
    pos = torch.arange(seq_q, device=q.device, dtype=cu.dtype)
    doc = torch.searchsorted(cu.to(q.device), pos, right=True) - 1
    mask_bool = (doc.unsqueeze(1) == doc.unsqueeze(0)) & (pos.unsqueeze(1) >= pos.unsqueeze(0))
    mask = torch.where(mask_bool, 0.0, float("-inf")).to(q.dtype).view(1, 1, seq_q, seq_q)
    mod: Any = SimpleNamespace(num_key_value_groups=q.size(1) // k.size(1), sinks=s_aux, training=False)
    out, _ = eager_attention_forward(mod, q, k, v, mask, q.shape[-1] ** -0.5, dropout=0.0)
    return out


def _gpt_oss_sink_inputs(dtype: torch.dtype, device: str) -> tuple[torch.Tensor, ...]:
    torch.manual_seed(31)
    q = torch.randn(1, 8, 16, 16, device=device, dtype=dtype, requires_grad=True)
    k = torch.randn(1, 4, 16, 16, device=device, dtype=dtype, requires_grad=True)
    v = torch.randn(1, 4, 16, 16, device=device, dtype=dtype, requires_grad=True)
    cu = torch.tensor([0, 6, 16], device=device, dtype=torch.int32)
    s_aux = torch.randn(8, device=device, dtype=torch.float32, requires_grad=True)
    return q, k, v, cu, s_aux


def _gpt_oss_sink_call(op, ins: tuple[torch.Tensor, ...]) -> torch.Tensor:
    q, k, v, cu, s_aux = ins
    return op(
        q,
        k,
        v,
        cu_seqlens_q=cu,
        cu_seqlens_k=cu,
        max_seqlen_q=0,
        max_seqlen_k=0,
        softmax_scale=q.shape[-1] ** -0.5,
        causal=True,
        s_aux=s_aux,
    )["raw_output"]


def _gpt_oss_sink_packed_fn(op):
    def packed(x: torch.Tensor, cu: torch.Tensor) -> torch.Tensor:
        q = x.view(1, x.shape[1], 4, 16).transpose(1, 2).contiguous()
        k, v = q[:, :2].contiguous(), q[:, :2].contiguous()
        sinks = torch.zeros(4, device=x.device, dtype=torch.float32)
        return op(
            q,
            k,
            v,
            cu_seqlens_q=cu.to(torch.int32),
            cu_seqlens_k=cu.to(torch.int32),
            max_seqlen_q=16,
            max_seqlen_k=16,
            softmax_scale=16**-0.5,
            s_aux=sinks,
        )["raw_output"]

    return packed


def _gpt_oss_sp_sink_check(spec: OpConformanceSpec) -> None:
    # SP=2 按本地 Q 头与 slice_sinks_for_sp 切片 sinks 后拼接，必须与 SP=1 完整头计算一致
    op = spec.op if spec.op.is_available(spec.device) else spec.op.oracle_op()
    dev = spec.device
    dt = torch.bfloat16 if dev == "cuda" else torch.float32
    q = torch.randn(1, 8, 12, 16, device=dev, dtype=dt, requires_grad=True)
    k = torch.randn(1, 4, 12, 16, device=dev, dtype=dt, requires_grad=True)
    v = torch.randn(1, 4, 12, 16, device=dev, dtype=dt, requires_grad=True)
    cu = torch.tensor([0, 5, 12], device=dev, dtype=torch.int32)
    sinks = torch.randn(8, device=dev, dtype=torch.float32, requires_grad=True)
    full = _gpt_oss_sink_call(op, (q, k, v, cu, sinks))
    grad_out = torch.randn_like(full)
    full.backward(grad_out)

    sp_inputs = []
    parts = []
    for r in range(2):
        h0, h1 = r * 4, (r + 1) * 4
        q_r = q[:, h0:h1].detach().clone().requires_grad_(True)
        k_r = k[:, h0 // 2 : h1 // 2].detach().clone().requires_grad_(True)
        v_r = v[:, h0 // 2 : h1 // 2].detach().clone().requires_grad_(True)
        s_loc = slice_sinks_for_sp(sinks.detach(), sp_rank=r, sp_size=2).clone().requires_grad_(True)
        sp_inputs.append((q_r, k_r, v_r, s_loc))
        parts.append(_gpt_oss_sink_call(op, (q_r, k_r, v_r, cu, s_loc)))
    torch.testing.assert_close(torch.cat(parts, dim=2), full.detach(), atol=2e-2, rtol=2e-2)
    for r, (q_r, k_r, v_r, s_loc) in enumerate(sp_inputs):
        h0, h1 = r * 4, (r + 1) * 4
        parts[r].backward(grad_out[:, :, h0:h1])
    assert sinks.grad is not None and q.grad is not None
    s_grads = [s_loc.grad for _, _, _, s_loc in sp_inputs]
    q_grads = [q_r.grad for q_r, _, _, _ in sp_inputs]
    assert all(g is not None for g in s_grads) and all(g is not None for g in q_grads)
    sp_sinks_grad = torch.cat([g for g in s_grads if g is not None])
    sp_q_grad = torch.cat([g for g in q_grads if g is not None], dim=1)
    assert sp_sinks_grad.shape == sinks.grad.shape and sp_sinks_grad.numel() == 8
    torch.testing.assert_close(sp_sinks_grad, sinks.grad, atol=3e-2, rtol=3e-2)
    torch.testing.assert_close(sp_q_grad, q.grad, atol=3e-2, rtol=3e-2)


@pytest.mark.gpu
class TestGptOssFlashSinkAttnGpuConformance(OpConformanceSuite):
    """GPU 上验证 L2 GptOssFlashSinkAttnOp 相对 HF sink Gold 锚定 Oracle 的 O1~O3 与
    Gate 1~7 契约。"""

    SPEC = OpConformanceSpec(
        name="gpt_oss_flash_sink_gpu",
        op=GPT_OSS_FLASH_SINK_ATTN,
        make_inputs=_gpt_oss_sink_inputs,
        call_op=_gpt_oss_sink_call,
        hf_submodule_gold_fn=_hf_gpt_oss_sink_gold,
        hf_atol=0.0,
        hf_rtol=0.0,
        dtypes=(torch.bfloat16,),
        device="cuda",
        oracle_atol=3e-2,
        oracle_rtol=3e-2,
        inference_engine_gold_fn=lambda *ins: _gpt_oss_sink_call(TORCH_EAGER_ATTN, ins),
        packed_op_fn=_gpt_oss_sink_packed_fn(GPT_OSS_FLASH_SINK_ATTN),
        packed_dim=64,
        make_edge_inputs=lambda dev: [
            ("ragged_sink", tuple(t.to(dev) for t in _gpt_oss_sink_inputs(torch.bfloat16, dev)))
        ],
        resolve_with_env_fn=lambda: resolve_attn_op(GPT_OSS_FLASH_SINK_ATTN),
        run_determinism=False,
        sp_check_fn=_gpt_oss_sp_sink_check,
    )


class TestGptOssFlashSinkOracleCpuConformance(OpConformanceSuite):
    """CPU 环境下验证 GptOssFlashSinkAttnOp 的 oracle_op 与 HF sink Gold 逐位锚定及 Gate
    6/7 契约。"""

    SPEC = OpConformanceSpec(
        name="gpt_oss_flash_sink_oracle_cpu",
        op=GPT_OSS_FLASH_SINK_ATTN,
        make_inputs=_gpt_oss_sink_inputs,
        call_op=_gpt_oss_sink_call,
        hf_submodule_gold_fn=_hf_gpt_oss_sink_gold,
        hf_atol=0.0,
        hf_rtol=0.0,
        dtypes=(torch.float32,),
        device="cpu",
        oracle_atol=1e-5,
        oracle_rtol=1e-5,
        resolve_with_env_fn=lambda: resolve_attn_op(GPT_OSS_FLASH_SINK_ATTN),
        sp_check_fn=_gpt_oss_sp_sink_check,
    )
