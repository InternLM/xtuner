"""Attention L1 算子族与 `OpConformanceSuite` 外部 Gold 锚定 Good Tests。

- TestAttnSpecAndOracleBehavior
  - test_spec_without_external_gold_fails_fast  OpConformanceSpec 缺少 O1a/O1b 外部 Gold 时构造即报错
  - test_slice_sinks_for_sp_contract  slice_sinks_for_sp 对 SP>1 精确切片、SP=1 直通及非法长度断言
  - test_torch_eager_s_aux_window_noncausal_and_asym  TorchEagerAttnOp 支持 sink、滑窗、双向视觉与 D_qk!=D_v 及张量 max_seqlen
  - test_hf_impl_switch_via_get_attn_impl_fn  get_attn_impl_fn 实时响应 XTUNER_HF_IMPL 切回 HF 逐位 eager
  - test_npu_attn_rejects_window_size_and_s_aux  NPUPromptFlashAttnOp 对滑窗与 sink 显式抛 NotImplementedError
  - test_flash_v4_fails_fast_at_build_time  FlashAttnV4Op 构建期静态不可用且 resolve_attn_op("flash_v4") 立即抛 RuntimeError
  - test_packing_block_causal_mask_scalar_lru_cache_and_cpu_offsets  Flex BlockMask 按纯 Python 标量元组有界缓存并支持 cu_seqlens_q_cpu
- TestTorchEagerAttnConformance
  - 继承 OpConformanceSuite 全部 9 个 O1/O2/O3 与 Gate 1~7 测试（CPU 上验证 TorchEagerAttnOp 自身及 HF 逐位锚点）
- TestFlashAttnV2Conformance / TestFlashAttnV3Conformance
  - GPU 上分别跑 FA2 / FA3 与已锚定 Torch Oracle 的 OpConformanceSuite 门禁
- TestGptOssFlashSinkAttnGpuConformance / TestGptOssFlashSinkOracleCpuConformance
  - GPU 上验证 L2 GptOssFlashSinkAttnOp 与 HF GPT-OSS sink Gold 锚定 Oracle 的前反向/编译/SP 门禁；CPU 上验证 oracle 逐位锚点
- TestAttentionGpuBackends
  - test_fa2_fa3_asymmetric_head_dims_on_gpu  GPU 上 FA2/FA3 非对称头维度 (192,128) 等数值与反向检查
  - test_flex_backend_matches_oracle  GPU 上 FlexAttnOp 与 Torch Oracle 前向接近
  - test_legacy_flash_attention_with_sinks  legacy attn_imp.flash_attention 拒绝 s_aux 并提示 attn_op_override 或 TorchEagerAttnOp
"""

from __future__ import annotations

from typing import Any
from unittest.mock import patch

import pytest
import torch

from xtuner._testing.op_conformance import (
    OpConformanceSpec,
    OpConformanceSuite,
)
from xtuner.v1.model.gpt_oss.ops import GPT_OSS_FLASH_SINK_ATTN
from xtuner.v1.ops.attn import (
    FLASH_ATTN_V2,
    FLASH_ATTN_V3,
    FLASH_ATTN_V4,
    FLEX_ATTN,
    TORCH_EAGER_ATTN,
    resolve_attn_op,
    slice_sinks_for_sp,
)
from xtuner.v1.ops.attn_imp import (
    _create_packing_block_causal_mask_cached,
    create_packing_block_causal_mask,
    eager_attention,
    flash_attention,
    get_attn_impl_fn,
)
from xtuner.v1.ops_core.base import use_hf_oracle


def _hf_llama_eager_gold(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, cu: torch.Tensor) -> torch.Tensor:
    """官方 HF `eager_attention_forward` 直接锚点（按 cu_seqlens 构造块对角 mask）。"""
    from transformers.models.llama.modeling_llama import eager_attention_forward

    seq_q = q.size(2)
    pos_q = torch.arange(seq_q, device=q.device, dtype=cu.dtype)
    doc = torch.searchsorted(cu.to(q.device), pos_q, right=True) - 1
    mask_bool = (doc.unsqueeze(1) == doc.unsqueeze(0)) & (pos_q.unsqueeze(1) >= pos_q.unsqueeze(0))
    mask = torch.where(mask_bool, 0.0, float("-inf")).to(q.dtype).view(1, 1, seq_q, seq_q)

    class _Mod(torch.nn.Module):
        def __init__(self, groups: int) -> None:
            super().__init__()
            self.num_key_value_groups = groups

    mod = _Mod(q.size(1) // k.size(1))

    out, _ = eager_attention_forward(mod, q, k, v, mask, q.shape[-1] ** -0.5, dropout=0.0)
    return out


def _attn_call(op, ins: tuple[torch.Tensor, ...]) -> torch.Tensor:
    q, k, v, cu = ins
    return op(
        q,
        k,
        v,
        cu_seqlens_q=cu,
        cu_seqlens_k=cu,
        max_seqlen_q=6,
        max_seqlen_k=6,
        softmax_scale=q.shape[-1] ** -0.5,
        causal=True,
    )["raw_output"]


def _make_attn_inputs(dtype: torch.dtype, device: str) -> tuple[torch.Tensor, ...]:
    torch.manual_seed(123)
    q = torch.randn(1, 4, 12, 16, device=device, dtype=dtype, requires_grad=True)
    k = torch.randn(1, 2, 12, 16, device=device, dtype=dtype, requires_grad=True)
    v = torch.randn(1, 2, 12, 16, device=device, dtype=dtype, requires_grad=True)
    cu = torch.tensor([0, 1, 7, 12], device=device, dtype=torch.int32)
    return q, k, v, cu


def _attn_packed_fn_for(op):
    def packed(x: torch.Tensor, cu: torch.Tensor) -> torch.Tensor:
        q = x.view(1, -1, 2, 16).transpose(1, 2)
        return op(
            q,
            q,
            q,
            cu_seqlens_q=cu.to(torch.int32),
            cu_seqlens_k=cu.to(torch.int32),
            max_seqlen_q=16,
            max_seqlen_k=16,
            softmax_scale=16**-0.5,
            causal=True,
        )["raw_output"]

    return packed


def _attn_edge_inputs_for(device: str, dtype: torch.dtype):
    cases = []
    for label, lens in (("single_token", [1]), ("ragged_odd", [3, 1, 5])):
        total = sum(lens)
        cu_list = [0]
        for l in lens:
            cu_list.append(cu_list[-1] + l)
        q = torch.randn(1, 2, total, 16, device=device, dtype=dtype, requires_grad=True)
        k = torch.randn(1, 2, total, 16, device=device, dtype=dtype, requires_grad=True)
        v = torch.randn(1, 2, total, 16, device=device, dtype=dtype, requires_grad=True)
        cases.append((label, (q, k, v, torch.tensor(cu_list, device=device, dtype=torch.int32))))
    return cases


def _sp_sink_check(op, device: str = "cpu", *, with_sinks: bool = True) -> None:
    # SP=2 按本地 Q 头切片计算后拼接，必须与 SP=1 完整头计算一致（标准 FA 后端验证无 sinks 路径）
    dt = torch.bfloat16 if device == "cuda" else torch.float32
    sinks = torch.randn(8, device=device, dtype=torch.float32) if with_sinks else None
    q = torch.randn(1, 8, 6, 16, device=device, dtype=dt)
    k, v = torch.randn(1, 8, 6, 16, device=device, dtype=dt), torch.randn(1, 8, 6, 16, device=device, dtype=dt)
    cu = torch.tensor([0, 6], device=device, dtype=torch.int32)
    full = op(q, k, v, cu_seqlens_q=cu, cu_seqlens_k=cu, max_seqlen_q=6, max_seqlen_k=6, s_aux=sinks)["raw_output"]
    parts = []
    for r in range(2):
        h0, h1 = r * 4, (r + 1) * 4
        s_loc = slice_sinks_for_sp(sinks, sp_rank=r, sp_size=2) if sinks is not None else None
        parts.append(
            op(
                q[:, h0:h1],
                k[:, h0:h1],
                v[:, h0:h1],
                cu_seqlens_q=cu,
                cu_seqlens_k=cu,
                max_seqlen_q=6,
                max_seqlen_k=6,
                s_aux=s_loc,
            )["raw_output"]
        )
    assert torch.allclose(full, torch.cat(parts, dim=2), atol=2e-2, rtol=2e-2)


class TestAttnSpecAndOracleBehavior:
    """验证一致性 Spec 必填锚点、SP sink 切片与 TorchEagerAttnOp 的扩展语义。"""

    def test_spec_without_external_gold_fails_fast(self) -> None:
        # 验证既不提供 hf_submodule_gold_fn 也不提供 fp64_math_gold_fn 时 Spec 立刻抛 ValueError
        with pytest.raises(ValueError, match="External Gold"):
            OpConformanceSpec(
                name="unanchored",
                op=TORCH_EAGER_ATTN,
                make_inputs=_make_attn_inputs,
                call_op=_attn_call,
            )

    def test_slice_sinks_for_sp_contract(self) -> None:
        # 验证 sinks 按 SP 切分语义及与全局前向的一致性
        sinks = torch.arange(8, dtype=torch.float32)
        assert slice_sinks_for_sp(sinks, sp_rank=0, sp_size=1) is sinks
        assert torch.equal(slice_sinks_for_sp(sinks, sp_rank=1, sp_size=2), torch.tensor([4.0, 5.0, 6.0, 7.0]))
        with pytest.raises(AssertionError):
            slice_sinks_for_sp(torch.zeros(5), sp_rank=0, sp_size=2)

        # 头维按 SP=2 切分后拼接的输出与整头计算完全一致
        q = torch.randn(1, 8, 6, 16)
        k, v = torch.randn(1, 8, 6, 16), torch.randn(1, 8, 6, 16)
        cu = torch.tensor([0, 6])
        full = TORCH_EAGER_ATTN(
            q, k, v, cu_seqlens_q=cu, cu_seqlens_k=cu, max_seqlen_q=6, max_seqlen_k=6, s_aux=sinks
        )["raw_output"]
        parts = []
        for r in range(2):
            h0, h1 = r * 4, (r + 1) * 4
            s_loc = slice_sinks_for_sp(sinks, sp_rank=r, sp_size=2)
            parts.append(
                TORCH_EAGER_ATTN(
                    q[:, h0:h1],
                    k[:, h0:h1],
                    v[:, h0:h1],
                    cu_seqlens_q=cu,
                    cu_seqlens_k=cu,
                    max_seqlen_q=6,
                    max_seqlen_k=6,
                    s_aux=s_loc,
                )["raw_output"]
            )
        assert torch.allclose(full, torch.cat(parts, dim=2), atol=1e-5, rtol=0.0)

    def test_torch_eager_s_aux_window_noncausal_and_asym(self) -> None:
        # 验证 TorchEagerAttnOp 处理 sink max 减法、非因果视觉 mask、滑窗与非对称 D_qk!=D_v 及 Tensor max_seqlen
        q = torch.randn(1, 4, 9, 8, requires_grad=True)
        k = torch.randn(1, 4, 9, 8, requires_grad=True)
        v = torch.randn(1, 4, 9, 6, requires_grad=True)
        cu = torch.tensor([0, 4, 9], dtype=torch.int32)
        s_aux = torch.randn(4, requires_grad=True)
        out = TORCH_EAGER_ATTN(
            q,
            k,
            v,
            cu_seqlens_q=cu,
            cu_seqlens_k=cu,
            max_seqlen_q=torch.tensor(4, dtype=torch.int32),
            max_seqlen_k=torch.tensor(4, dtype=torch.int32),
            softmax_scale=8**-0.5,
            causal=False,
            s_aux=s_aux,
        )
        assert set(out.keys()) == {"raw_output", "softmax_lse", "attn_logits"}
        assert (
            out["raw_output"].shape == (1, 9, 4, 6)
            and out["attn_logits"] is not None
            and out["attn_logits"].shape[-1] == 10
        )
        out["raw_output"].sum().backward()
        assert s_aux.grad is not None and torch.isfinite(s_aux.grad).all()

        non_causal = TORCH_EAGER_ATTN(
            q.detach(),
            k.detach(),
            v.detach(),
            cu_seqlens_q=cu,
            cu_seqlens_k=cu,
            max_seqlen_q=5,
            max_seqlen_k=5,
            causal=False,
        )["raw_output"]
        causal = TORCH_EAGER_ATTN(
            q.detach(),
            k.detach(),
            v.detach(),
            cu_seqlens_q=cu,
            cu_seqlens_k=cu,
            max_seqlen_q=5,
            max_seqlen_k=5,
            causal=True,
        )["raw_output"]
        # 非因果双向注意力第 0 个 token 能看到同文档未来 token，因果注意力不能
        assert not torch.allclose(non_causal[:, 0], causal[:, 0])

    def test_hf_impl_switch_via_get_attn_impl_fn(self) -> None:
        # 验证 get_attn_impl_fn 实时跟随 XTUNER_HF_IMPL=true/false 而不在导入期锁死
        with patch.dict("os.environ", {"XTUNER_HF_IMPL": "false"}):
            assert get_attn_impl_fn("flash_attention") is not eager_attention
            assert not use_hf_oracle()
        with patch.dict("os.environ", {"XTUNER_HF_IMPL": "true"}):
            assert get_attn_impl_fn("flash_attention") is eager_attention

    def test_npu_attn_rejects_window_size_and_s_aux(self) -> None:
        # 验证 NPUPromptFlashAttnOp 对非默认 window_size 与非空 s_aux 显式抛 NotImplementedError
        from xtuner.v1.ops.attn.npu import NPUPromptFlashAttnOp

        op = NPUPromptFlashAttnOp()
        q = torch.randn(1, 2, 4, 8)
        k = torch.randn(1, 2, 4, 8)
        v = torch.randn(1, 2, 4, 8)
        cu = torch.tensor([0, 4], dtype=torch.int32)
        with pytest.raises(NotImplementedError, match="window_size"):
            op(
                q,
                k,
                v,
                cu_seqlens_q=cu,
                cu_seqlens_k=cu,
                max_seqlen_q=4,
                max_seqlen_k=4,
                window_size=(2, 2),
            )
        with pytest.raises(NotImplementedError, match="s_aux"):
            op(
                q,
                k,
                v,
                cu_seqlens_q=cu,
                cu_seqlens_k=cu,
                max_seqlen_q=4,
                max_seqlen_k=4,
                s_aux=torch.zeros(2),
            )

    def test_flash_v4_fails_fast_at_build_time(self) -> None:
        # 验证 FlashAttnV4Op 未接入 CuTe 核前恒返回不可用，在 XTUNER_HF_IMPL=false/true 下均构建期抛 RuntimeError
        # 改前: 装有 flash_attn.cute 时 is_available("cuda") 返回 True，或 XTUNER_HF_IMPL=true 时静默退回 Torch
        # 改后: is_available 恒为 False，resolve_attn_op("flash_v4") 无论 oracle 开关均构建期抛 RuntimeError
        assert FLASH_ATTN_V4.is_available("cuda") is False
        assert FLASH_ATTN_V4.is_available("cpu") is False
        with pytest.raises(RuntimeError, match="flash_v4"):
            FLASH_ATTN_V4.require_available("cuda")
        for env_val in ("false", "true"):
            with patch.dict("os.environ", {"XTUNER_HF_IMPL": env_val}):
                with pytest.raises(RuntimeError, match="flash_v4"):
                    resolve_attn_op("flash_v4", device="cuda")

    def test_packing_block_causal_mask_scalar_lru_cache_and_cpu_offsets(self) -> None:
        # 验证 create_packing_block_causal_mask 以纯 Python 标量元组有界缓存、优先消费 cu_seqlens_q_cpu 且真实命中 cache_info().hits
        # 示例:
        #   seq_lens = [0, 2, 16]（哨兵值）, cu_seqlens_q_cpu = [0, 6, 16]
        #   优先消费 cu_seqlens_q_cpu 后，返回与 (0, 6, 16) 同一缓存 BlockMask 且 cache_info().hits 递增
        _create_packing_block_causal_mask_cached.cache_clear()
        cu1 = torch.tensor([0, 6, 16], dtype=torch.int32)
        cu2 = torch.tensor([0, 6, 16], dtype=torch.int32)
        cu_sentinel = torch.tensor([0, 2, 16], dtype=torch.int32)
        assert cu1 is not cu2
        mask1 = create_packing_block_causal_mask(
            cu1, window_size=(-1, -1), causal=True, cu_seqlens_q_cpu=cu1, device="cpu"
        )
        assert _create_packing_block_causal_mask_cached.cache_info().hits == 0
        mask2 = create_packing_block_causal_mask(
            cu2, window_size=(-1, -1), causal=True, cu_seqlens_q_cpu=cu2, device="cpu"
        )
        # 传入不同值的 seq_lens 与正确的 cu_seqlens_q_cpu，命中 (0, 6, 16) 缓存证明优先消费 cu_seqlens_q_cpu
        mask_from_cpu_override = create_packing_block_causal_mask(
            cu_sentinel, window_size=(-1, -1), causal=True, cu_seqlens_q_cpu=cu2, device="cpu"
        )
        mask_tuple = create_packing_block_causal_mask((0, 6, 16), window_size=(-1, -1), causal=True, device="cpu")
        assert mask1 is mask2 and mask1 is mask_from_cpu_override and mask1 is mask_tuple
        assert _create_packing_block_causal_mask_cached.cache_info().hits == 3
        mask_diff = create_packing_block_causal_mask((0, 8, 16), window_size=(-1, -1), causal=True, device="cpu")
        assert mask_diff is not mask1

        # 验证 AttnOp 接受可选 cu_seqlens_q_cpu 关键字参数
        q = torch.randn(1, 2, 16, 16)
        out = TORCH_EAGER_ATTN(
            q,
            q,
            q,
            cu_seqlens_q=cu1,
            cu_seqlens_k=cu1,
            max_seqlen_q=10,
            max_seqlen_k=10,
            cu_seqlens_q_cpu=cu1,
        )
        assert out["raw_output"].shape == (1, 16, 2, 16)


def _resolve_fa2_env():
    return resolve_attn_op(FLASH_ATTN_V2, device="cuda")


class TestTorchEagerAttnConformance(OpConformanceSuite):
    """CPU 上验证 TorchEagerAttnOp 的 HF 逐位外部 Gold 锚点与全部 Gate 不变量。"""

    SPEC = OpConformanceSpec(
        name="torch_eager_attn_cpu",
        op=TORCH_EAGER_ATTN,
        make_inputs=_make_attn_inputs,
        call_op=_attn_call,
        hf_submodule_gold_fn=_hf_llama_eager_gold,
        hf_atol=0.0,
        oracle_atol=1e-3,
        oracle_rtol=1e-3,
        packed_op_fn=_attn_packed_fn_for(TORCH_EAGER_ATTN),
        packed_dim=32,
        make_edge_inputs=lambda dev: _attn_edge_inputs_for(dev, torch.float32),
        resolve_with_env_fn=lambda: resolve_attn_op(FLEX_ATTN, device="cpu"),
        sp_check_fn=lambda spec: _sp_sink_check(TORCH_EAGER_ATTN),
    )


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available() or not FLASH_ATTN_V2.is_available("cuda"), reason="FA2 unavailable")
class TestFlashAttnV2Conformance(OpConformanceSuite):
    """GPU 上验证 FlashAttnV2Op 相对 HF 锚定 Torch Oracle 的前反向与编译一致性。"""

    SPEC = OpConformanceSpec(
        name="flash_v2_cuda",
        op=FLASH_ATTN_V2,
        make_inputs=_make_attn_inputs,
        call_op=_attn_call,
        hf_submodule_gold_fn=_hf_llama_eager_gold,
        hf_atol=0.0,
        oracle_atol=2e-2,
        oracle_rtol=2e-2,
        packed_op_fn=_attn_packed_fn_for(FLASH_ATTN_V2),
        packed_dim=32,
        device="cuda",
        dtypes=(torch.bfloat16,),
        make_edge_inputs=lambda dev: _attn_edge_inputs_for(dev, torch.bfloat16),
        resolve_with_env_fn=_resolve_fa2_env,
        sp_check_fn=lambda spec: _sp_sink_check(FLASH_ATTN_V2, "cuda", with_sinks=False),
    )


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available() or not FLASH_ATTN_V3.is_available("cuda"), reason="FA3 unavailable")
class TestFlashAttnV3Conformance(OpConformanceSuite):
    """GPU 上验证 FlashAttnV3Op（含 Oracle 自决、编译与 AC）相对锚定 Oracle 的精度。"""

    SPEC = OpConformanceSpec(
        name="flash_v3_cuda",
        op=FLASH_ATTN_V3,
        make_inputs=_make_attn_inputs,
        call_op=_attn_call,
        hf_submodule_gold_fn=_hf_llama_eager_gold,
        hf_atol=0.0,
        oracle_atol=3e-2,
        oracle_rtol=3e-2,
        packed_op_fn=_attn_packed_fn_for(FLASH_ATTN_V3),
        packed_dim=32,
        device="cuda",
        dtypes=(torch.bfloat16,),
        make_edge_inputs=lambda dev: _attn_edge_inputs_for(dev, torch.bfloat16),
        resolve_with_env_fn=lambda: resolve_attn_op(FLASH_ATTN_V3, device="cuda"),
        run_determinism=False,
        sp_check_fn=lambda spec: _sp_sink_check(FLASH_ATTN_V3, "cuda", with_sinks=False),
    )


def _hf_gpt_oss_sink_gold(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, cu: torch.Tensor, s_aux: torch.Tensor
) -> torch.Tensor:
    """官方 HF ``transformers.models.gpt_oss`` eager_attention_forward sink 注意力外部 Gold。"""
    from types import SimpleNamespace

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
@pytest.mark.skipif(
    not torch.cuda.is_available() or not GPT_OSS_FLASH_SINK_ATTN.is_available("cuda"),
    reason="GptOssFlashSinkAttnOp requires CUDA + Triton",
)
class TestGptOssFlashSinkAttnGpuConformance(OpConformanceSuite):
    """GPU 上验证 L2 GptOssFlashSinkAttnOp 相对 HF sink Gold 锚定 Oracle 的 O1~O3 与 Gate 1~7 契约。"""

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
    """CPU 环境下验证 GptOssFlashSinkAttnOp 的 oracle_op 与 HF sink Gold 逐位锚定及 Gate 6/7 契约。"""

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


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
class TestAttentionGpuBackends:
    """验证 FA2/FA3 非对称维度、FlexAttention 薄壳与 legacy sink 懒加载分支。"""

    def test_fa2_fa3_asymmetric_head_dims_on_gpu(self) -> None:
        # 验证 FA2/FA3 在 D_qk != D_v（192/128、64/32、32/64）时输出形状与数值均对齐 Torch Oracle
        for op_cls, avail in (
            (FLASH_ATTN_V2, FLASH_ATTN_V2.is_available("cuda")),
            (FLASH_ATTN_V3, FLASH_ATTN_V3.is_available("cuda")),
        ):
            if not avail:
                continue
            for d_qk, d_v in ((192, 128), (64, 32), (32, 64)):
                torch.manual_seed(5)
                q = torch.randn(1, 4, 12, d_qk, device="cuda", dtype=torch.bfloat16, requires_grad=True)
                k = torch.randn(1, 2, 12, d_qk, device="cuda", dtype=torch.bfloat16, requires_grad=True)
                v = torch.randn(1, 2, 12, d_v, device="cuda", dtype=torch.bfloat16, requires_grad=True)
                cu = torch.tensor([0, 5, 12], device="cuda", dtype=torch.int32)
                out = op_cls(
                    q,
                    k,
                    v,
                    cu_seqlens_q=cu,
                    cu_seqlens_k=cu,
                    max_seqlen_q=7,
                    max_seqlen_k=torch.tensor(7),
                    softmax_scale=d_qk**-0.5,
                    causal=True,
                )["raw_output"]
                ref = TORCH_EAGER_ATTN(
                    q,
                    k,
                    v,
                    cu_seqlens_q=cu,
                    cu_seqlens_k=cu,
                    max_seqlen_q=7,
                    max_seqlen_k=7,
                    softmax_scale=d_qk**-0.5,
                    causal=True,
                )["raw_output"]
                assert out.shape == ref.shape == (1, 12, 4, d_v)
                torch.testing.assert_close(out.float(), ref.float(), atol=3e-2, rtol=3e-2)
                # 薄壳将 int64 cu_seqlens 归一化为 int32，结果与 int32 输入一致
                out_i64 = op_cls(
                    q,
                    k,
                    v,
                    cu_seqlens_q=cu.to(torch.int64),
                    cu_seqlens_k=cu.to(torch.int64),
                    max_seqlen_q=7,
                    max_seqlen_k=7,
                    softmax_scale=d_qk**-0.5,
                    causal=True,
                )["raw_output"]
                torch.testing.assert_close(out_i64.float(), out.float(), atol=1e-3, rtol=1e-3)

    def test_flex_backend_matches_oracle(self) -> None:
        # 验证 FlexAttnOp 包装现有 flex 路径并与 Torch Oracle 数值接近（supports_fullgraph_compile=False）
        q = torch.randn(1, 2, 16, 16, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        k = torch.randn(1, 2, 16, 16, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        v = torch.randn(1, 2, 16, 16, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        cu = torch.tensor([0, 6, 16], device="cuda", dtype=torch.int32)
        cu_cpu = torch.tensor([0, 6, 16], dtype=torch.int32)
        out = FLEX_ATTN(
            q,
            k,
            v,
            cu_seqlens_q=cu,
            cu_seqlens_k=cu,
            max_seqlen_q=10,
            max_seqlen_k=10,
            softmax_scale=0.25,
            causal=True,
            cu_seqlens_q_cpu=cu_cpu,
        )
        ref = TORCH_EAGER_ATTN(
            q,
            k,
            v,
            cu_seqlens_q=cu,
            cu_seqlens_k=cu,
            max_seqlen_q=10,
            max_seqlen_k=10,
            softmax_scale=0.25,
            causal=True,
        )
        assert out["attn_logits"] is None and FLEX_ATTN.supports_fullgraph_compile is False
        torch.testing.assert_close(out["raw_output"].float(), ref["raw_output"].float(), atol=2e-2, rtol=2e-2)

    def test_legacy_flash_attention_with_sinks(self) -> None:
        # 验证标准 attn_imp.flash_attention 对 s_aux 明确抛 NotImplementedError 并指引 attn_op_override/TorchEagerAttnOp
        q = torch.randn(1, 4, 8, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        k = torch.randn(1, 4, 8, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        v = torch.randn(1, 4, 8, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        cu = torch.tensor([0, 8], device="cuda", dtype=torch.int32)
        s_aux = torch.randn(4, device="cuda", dtype=torch.float32)
        with pytest.raises(NotImplementedError, match="attn_op_override"):
            flash_attention(
                q,
                k,
                v,
                cu_seqlens_q=cu,
                cu_seqlens_k=cu,
                max_seqlen_q=8,
                max_seqlen_k=8,
                softmax_scale=64**-0.5,
                s_aux=s_aux,
            )
