"""``MultiHeadAttention`` 扩展接缝、SP sink 切片与 ``RMSNorm`` oracle/CPU 回退契约测试。

- TestMHASeamsAndSPSink
  - test_v_head_dim_projection_sizing v_head_dim != head_dim 时 v_proj 输出与 o_proj 输入按 eff_v_dim 尺寸化并前反向一致
  - test_mha_raw_output_matches_post_gate_and_sp_layout MHA raw_output 返回 post-gate/post-Ulysses-gather 布局且 o_proj(raw_output)==projected_output
  - test_gate_mode_sync_and_per_head_fp8_guard with_gate=True <-> elementwise 双向同步、elementwise 切分布局与 per_head 低维门控禁 FP8
  - test_ssmax_query_scale_op_applied SSMaxQueryScaleOp 在 RoPE 后对 Q 做按包内位置对数缩放并与手工参考一致
  - test_attn_op_override_oracle_switch attn_op_override 对象被 1 跳直传、supports_fullgraph_compile 透出且 XTUNER_HF_IMPL=true 调用自决 oracle_op
  - test_mha_init_under_oracle_env_and_rope_live_switch 在 XTUNER_HF_IMPL=true 下构造 MHA 仍保留生产 attn_op/rope_op，并在 env 切换时实时调用各自 oracle_op
  - test_sink_op_cfg_torch_and_cpu_bridge_disabled 临时 legacy sink 桥属性已删除；with_sink=True 在 torch eager 或 HF oracle 路径正常前向
  - test_slice_sinks_for_sp_unit slice_sinks_for_sp 在 SP=1 直通、SP=2 按 rank 精确切片及不可整除时报错
  - test_sp_sink_cpu_gloo_parity 在 CPU 2 进程 Gloo SP=2 下验证 with_sink=True 输出、sinks.grad 与输入梯度与 SP=1 一致
  - test_sp_sink_nccl_gpu_parity 在 2 卡 NCCL SP=2 下验证 with_sink=True 输出、sinks.grad 与输入梯度与 SP=1 一致
- TestRMSNormOracleAndCpuFallback
  - test_live_oracle_toggle_and_init_preserves_op 验证在 XTUNER_HF_IMPL=true 下构造 RMSNorm 不丢失自定义 op_backend，且 forward 实时响应后续开关切换
  - test_cpu_tensor_triton_fallback_fullgraph 验证 Triton 后端在 CPU 张量上回退 Torch 且 XTUNER_USE_NATIVE_RMSNORM=0 auto 解析与 fullgraph=True 编译均通过
"""

from __future__ import annotations

import os
import socket
from datetime import timedelta
from pathlib import Path
from typing import Any, cast

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn
from torch.distributed.device_mesh import init_device_mesh

from xtuner.v1.data_proto import SequenceContext
from xtuner.v1.float8.config import Float8Config, ScalingGranularity
from xtuner.v1.float8.float8_linear_tile_wise import TileWiseFloat8Linear
from xtuner.v1.module.attention.mha import MHAConfig, MultiHeadAttention
from xtuner.v1.module.rms_norm import RMSNorm
from xtuner.v1.ops import AttnOpOutputs, OpBackendConfig
from xtuner.v1.ops.attn import TORCH_EAGER_ATTN, SSMaxQueryScaleOp, slice_sinks_for_sp
from xtuner.v1.ops.rms_norm import TORCH_RMS_NORM, TritonRMSNormOp


ROOT = Path(__file__).resolve().parents[3]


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


class _OracleAttnOp:
    name = "l2_custom"
    supports_fullgraph_compile = False
    is_non_differentiable_selection = False

    def __init__(self) -> None:
        self.impl_calls = 0
        self.oracle_calls = 0
        self._oracle = _OracleInner(self)

    def is_available(self, device: str = "cuda") -> bool:
        return True

    def require_available(self, device: str = "cuda") -> None:
        return

    def oracle_op(self) -> _OracleInner:
        return self._oracle

    def __call__(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, **kwargs: Any) -> AttnOpOutputs:
        self.impl_calls += 1
        return {"raw_output": v.transpose(1, 2) * 3.0, "softmax_lse": None, "attn_logits": None}


class _OracleInner:
    supports_fullgraph_compile = True

    def __init__(self, outer: _OracleAttnOp) -> None:
        self.outer = outer

    def __call__(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, **kwargs: Any) -> AttnOpOutputs:
        self.outer.oracle_calls += 1
        return {"raw_output": v.transpose(1, 2) * 7.0, "softmax_lse": None, "attn_logits": None}


def _free_port() -> int:
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.bind(("127.0.0.1", 0))
    port = int(s.getsockname()[1])
    s.close()
    return port


def _sp_sink_parity_worker(rank: int, ws: int, port: int, backend: str) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    is_cuda = backend == "nccl"
    torch.set_num_threads(1)
    if is_cuda:
        torch.cuda.set_device(rank)
        dev = torch.device("cuda", rank)
    else:
        dev = torch.device("cpu")

    dist.init_process_group(
        backend, init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=ws, timeout=timedelta(seconds=120)
    )
    try:
        h_model, n_heads, n_kv, d_head, seq_len = 64, 8, 4, 16, 16
        torch.manual_seed(2026)
        mha = _make_mha(h_model, head_dim=d_head, num_heads=n_heads, num_kv_heads=n_kv, with_sink=True)
        mha.to(device=dev, dtype=torch.float32)
        with torch.no_grad():
            nn.init.normal_(mha.sinks, std=0.5)

        full_x = torch.randn(1, seq_len, h_model, device=dev, dtype=torch.float32)
        pos_vec = torch.arange(seq_len, device=dev, dtype=torch.float32)
        cos = torch.cos(pos_vec[None, :, None] * torch.ones(1, 1, d_head, device=dev) * 0.01)
        sin = torch.sin(pos_vec[None, :, None] * torch.ones(1, 1, d_head, device=dev) * 0.01)

        # SP=1 整序列参考
        x_ref = full_x.clone().requires_grad_(True)
        out_ref = mha(x_ref, (cos, sin), _make_seq_ctx(seq_len, dev)).projected_output
        weights_pos = torch.arange(1, seq_len + 1, device=dev, dtype=torch.float32).view(1, seq_len, 1)
        loss_ref = (out_ref * weights_pos).sum()
        loss_ref.backward()
        grad_sinks_ref = _g(mha.sinks.grad).clone()
        grad_x_ref = _g(x_ref.grad).clone()

        # SP=ws Ulysses 路径（同一实例清零梯度后运行）
        mesh = init_device_mesh("cuda" if is_cuda else "cpu", (ws,), mesh_dim_names=("sp",))
        s_local = seq_len // ws
        st, en = rank * s_local, (rank + 1) * s_local
        cu_full = cast(torch.IntTensor, torch.tensor([0, seq_len], dtype=torch.int32, device=dev))
        ctx_sp = SequenceContext(
            input_ids=cast(torch.LongTensor, torch.zeros(1, s_local, dtype=torch.long, device=dev)),
            cu_seq_lens_q=cu_full,
            cu_seq_lens_k=cu_full,
            max_length_q=seq_len,
            max_length_k=seq_len,
            sequence_parallel_mesh=mesh,
            shard_start=st,
            shard_size=s_local,
        )
        mha.zero_grad(set_to_none=True)
        x_sp = full_x[:, st:en].clone().requires_grad_(True)
        attn_out_sp = mha(x_sp, (cos[:, st:en], sin[:, st:en]), ctx_sp)
        out_sp = attn_out_sp.projected_output
        assert attn_out_sp.raw_output is not None
        assert attn_out_sp.raw_output.shape == (1, en - st, n_heads * d_head)
        torch.testing.assert_close(mha.o_proj(attn_out_sp.raw_output), out_sp, rtol=1e-5, atol=1e-6)
        loss_sp = (out_sp * weights_pos[:, st:en]).sum()
        loss_sp.backward()

        heads_per_rank = n_heads // ws
        hs = slice(rank * heads_per_rank, (rank + 1) * heads_per_rank)
        torch.testing.assert_close(out_sp, out_ref[:, st:en], rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(_g(mha.sinks.grad)[hs], grad_sinks_ref[hs], rtol=1e-5, atol=1e-5)
        assert _g(mha.sinks.grad)[: hs.start].abs().sum() == 0
        assert _g(mha.sinks.grad)[hs.stop :].abs().sum() == 0
        torch.testing.assert_close(_g(x_sp.grad), grad_x_ref[:, st:en], rtol=1e-5, atol=1e-5)
    finally:
        dist.destroy_process_group()


def _manual_gated_mha(mha: MultiHeadAttention, x: torch.Tensor, q: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    k = mha.k_proj(x).view(1, 6, 4, 16).transpose(1, 2)
    v = mha.v_proj(x).view(1, 6, 4, 16).transpose(1, 2)
    cu = torch.tensor([0, 6], dtype=torch.int32)
    raw = TORCH_EAGER_ATTN(q.transpose(1, 2), k, v, cu_seqlens_q=cu, cu_seqlens_k=cu, causal=True)["raw_output"]
    out = raw.reshape(1, 6, -1) * torch.sigmoid(gate.reshape(1, 6, -1))
    return mha.o_proj(out)


class _CountingRMSInner:
    def __init__(self, outer: _CountingRMSOp) -> None:
        self.outer = outer

    def is_available(self, device: str = "cuda") -> bool:
        return True

    def __call__(
        self, x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6, *, out_dtype: torch.dtype | None = None
    ) -> torch.Tensor:
        self.outer.oracle_calls += 1
        return TORCH_RMS_NORM(x, weight, eps, out_dtype=out_dtype)


class _CountingRMSOp:
    name = "counting_rms"
    supports_fullgraph_compile = True
    is_non_differentiable_selection = False

    def __init__(self) -> None:
        self.fast_calls = 0
        self.oracle_calls = 0
        self._inner = _CountingRMSInner(self)

    def is_available(self, device: str = "cuda") -> bool:
        return True

    def require_available(self, device: str = "cuda") -> None:
        return

    def oracle_op(self) -> _CountingRMSInner:
        return self._inner

    def __call__(
        self, x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6, *, out_dtype: torch.dtype | None = None
    ) -> torch.Tensor:
        self.fast_calls += 1
        return TORCH_RMS_NORM(x, weight, eps, out_dtype=out_dtype)


class TestMHASeamsAndSPSink:
    """MultiHeadAttention 轻量扩展接缝、算子解析切换与 SP sink 切片修复测试。"""

    def test_v_head_dim_projection_sizing(self) -> None:
        # 验证 v_head_dim != head_dim 时 v_proj 输出与 o_proj 输入按 eff_v_dim 尺寸化并前反向一致
        torch.manual_seed(31)
        h_dim, head_dim, v_dim, n_heads = 64, 16, 32, 4
        mha = _make_mha(h_dim, head_dim=head_dim, num_heads=n_heads, num_kv_heads=n_heads, v_head_dim=v_dim)
        assert mha.q_proj.out_features == n_heads * head_dim
        assert mha.k_proj.out_features == n_heads * head_dim
        assert mha.v_proj.out_features == n_heads * v_dim
        assert mha.o_proj.in_features == n_heads * v_dim
        x = torch.randn(1, 6, h_dim, requires_grad=True)
        cos, sin = torch.randn(1, 6, head_dim), torch.randn(1, 6, head_dim)
        out = mha(x, (cos, sin), _make_seq_ctx(6)).projected_output
        assert out.shape == (1, 6, h_dim)
        out.square().sum().backward()
        assert mha.v_proj.weight.grad is not None and mha.o_proj.weight.grad is not None
        assert x.grad is not None

    @pytest.mark.parametrize("gate_mode", ["none", "elementwise", "per_head"])
    def test_mha_raw_output_matches_post_gate_and_sp_layout(self, gate_mode: str) -> None:
        # 验证 F5.3：MHA 返回的 raw_output 处于 post-gate [B, S, H * v_head_dim] 布局且经 o_proj 精确还原 projected_output
        torch.manual_seed(34)
        mha = _make_mha(
            64,
            head_dim=16,
            num_heads=4,
            num_kv_heads=4,
            v_head_dim=24,
            gate_mode=gate_mode,
            rope_style=None,
            attn_impl="torch",
        )
        mha.eval()
        x = torch.randn(1, 6, 64)
        attn_out = mha(x, None, _make_seq_ctx(6))
        assert attn_out.raw_output is not None
        assert attn_out.raw_output.shape == (1, 6, 4 * 24)
        torch.testing.assert_close(mha.o_proj(attn_out.raw_output), attn_out.projected_output, rtol=1e-5, atol=1e-6)

    def test_gate_mode_sync_and_per_head_fp8_guard(self) -> None:
        # 验证 with_gate=True <-> elementwise 双向同步、elementwise 切分布局与 per_head 低维门控禁 FP8
        c1 = MHAConfig(num_attention_heads=4, num_key_value_heads=2, head_dim=16, with_gate=True)
        assert c1.gate_mode == "elementwise"
        c2 = MHAConfig(num_attention_heads=4, num_key_value_heads=2, head_dim=16, gate_mode="elementwise")
        assert c2.with_gate is True
        c3 = MHAConfig(num_attention_heads=4, num_key_value_heads=2, head_dim=16)
        assert c3.gate_mode == "none" and c3.with_gate is False

        # elementwise 当 v_head_dim == head_dim 时 q_proj 布局与旧版 chunk(..., 2, dim=-1) 完全一致
        torch.manual_seed(32)
        mha = _make_mha(64, head_dim=16, num_heads=4, num_kv_heads=4, with_gate=True, rope_style=None)
        mha.eval()
        x = torch.randn(1, 6, 64)
        out = mha(x, None, _make_seq_ctx(6)).projected_output
        q_raw = mha.q_proj(x).view(1, 6, 4, 32)
        q_legacy, gate_legacy = torch.chunk(q_raw, 2, dim=-1)
        torch.testing.assert_close(out, _manual_gated_mha(mha, x, q_legacy, gate_legacy), rtol=1e-5, atol=1e-6)

        # per_head 门控标量数 = num_heads，非 128 对齐时 o_gate_proj 不注册 FP8 linear
        fp8_cfg = Float8Config(scaling_granularity_gemm=ScalingGranularity.TILEWISE)
        m_ph = _make_mha(128, head_dim=32, num_heads=4, num_kv_heads=4, gate_mode="per_head", float8_cfg=fp8_cfg)
        assert m_ph.o_gate_proj is not None and isinstance(m_ph.o_gate_proj, nn.Linear)
        assert not isinstance(m_ph.o_gate_proj, TileWiseFloat8Linear)
        assert isinstance(m_ph.q_proj, TileWiseFloat8Linear)
        assert m_ph.o_gate_proj.weight.shape == (4, 128)

    def test_ssmax_query_scale_op_applied(self) -> None:
        # 验证 SSMaxQueryScaleOp 在 RoPE 后对 Q 做按包内位置对数缩放并与手工参考一致
        torch.manual_seed(33)
        mha = _make_mha(32, head_dim=8, num_heads=4, num_kv_heads=4, rope_style=None, attn_impl="torch")
        mha_qs = _make_mha(32, head_dim=8, num_heads=4, num_kv_heads=4, rope_style=None, attn_impl="torch")
        mha_qs.load_state_dict(mha.state_dict())
        # 注入同一 query_scale_op 通过 build 传入
        mha_qs = MHAConfig(
            num_attention_heads=4, num_key_value_heads=4, head_dim=8, attn_impl="torch", rope_style=None
        ).build(hidden_size=32, query_scale_op=SSMaxQueryScaleOp(scale=1.0))
        mha_qs.load_state_dict(mha.state_dict())
        seq_len = 6
        cu = cast(torch.IntTensor, torch.tensor([0, seq_len], dtype=torch.int32))
        ctx = SequenceContext(
            input_ids=cast(torch.LongTensor, torch.zeros(1, seq_len, dtype=torch.long)),
            cu_seq_lens_q=cu,
            cu_seq_lens_k=cu,
            max_length_q=seq_len,
            max_length_k=seq_len,
        )
        x = torch.randn(1, seq_len, 32)
        base = mha(x, None, ctx).projected_output
        scaled = mha_qs(x, None, ctx).projected_output
        assert not torch.allclose(base, scaled)

        # 手工参考：q 乘以 log(pos + 2)
        q = mha_qs.q_proj(x).view(1, seq_len, 4, 8).transpose(1, 2)
        k = mha_qs.k_proj(x).view(1, seq_len, 4, 8).transpose(1, 2)
        v = mha_qs.v_proj(x).view(1, seq_len, 4, 8).transpose(1, 2)
        factor = torch.log(torch.arange(2, seq_len + 2, dtype=torch.float32)).view(1, 1, seq_len, 1)
        ref_out = TORCH_EAGER_ATTN(q * factor, k, v, cu_seqlens_q=cu, cu_seqlens_k=cu)["raw_output"].reshape(
            1, seq_len, -1
        )
        torch.testing.assert_close(scaled, mha_qs.o_proj(ref_out), rtol=1e-5, atol=1e-6)

    def test_attn_op_override_oracle_switch(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # 验证 attn_op_override 对象被 1 跳直传、supports_fullgraph_compile 透出且 XTUNER_HF_IMPL=true 调用自决 oracle_op
        custom = _OracleAttnOp()
        mha = MHAConfig(num_attention_heads=4, num_key_value_heads=4, head_dim=8, attn_impl="torch").build(
            hidden_size=32,
            attn_op_override=custom,  # type: ignore[arg-type]
        )
        assert mha.supports_fullgraph_compile is False
        x = torch.randn(1, 4, 32)
        out1 = mha(x, None, _make_seq_ctx(4)).projected_output
        v_t = mha.v_proj(x)
        torch.testing.assert_close(out1, mha.o_proj(v_t * 3.0), rtol=1e-5, atol=1e-6)
        assert custom.impl_calls == 1 and custom.oracle_calls == 0

        monkeypatch.setenv("XTUNER_HF_IMPL", "true")
        out2 = mha(x, None, _make_seq_ctx(4)).projected_output
        assert custom.impl_calls == 1 and custom.oracle_calls == 1
        torch.testing.assert_close(out2, mha.o_proj(v_t * 7.0), rtol=1e-5, atol=1e-6)

        # FlexAttnOp 默认 supports_fullgraph_compile=False 亦会透传到 MHA 实例
        monkeypatch.delenv("XTUNER_HF_IMPL", raising=False)
        from xtuner.v1.ops.attn import FLEX_ATTN

        m_flex = _make_mha(32, attn_impl="flex")
        assert m_flex.attn_op is FLEX_ATTN and m_flex.supports_fullgraph_compile is False

    def test_mha_init_under_oracle_env_and_rope_live_switch(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # 验证在 XTUNER_HF_IMPL=true 下构造 MHA 仍保留生产 attn_op/rope_op，并在 env 切换时实时调用各自 oracle_op
        custom = _OracleAttnOp()
        monkeypatch.setenv("XTUNER_HF_IMPL", "true")
        mha = MHAConfig(num_attention_heads=4, num_key_value_heads=4, head_dim=8, attn_impl="torch").build(
            hidden_size=32,
            attn_op_override=custom,  # type: ignore[arg-type]
        )
        assert mha.attn_op is custom and mha.supports_fullgraph_compile is False
        x = torch.randn(1, 4, 32)
        out_oracle = mha(x, None, _make_seq_ctx(4)).projected_output
        assert custom.oracle_calls == 1 and custom.impl_calls == 0

        monkeypatch.delenv("XTUNER_HF_IMPL", raising=False)
        out_prod = mha(x, None, _make_seq_ctx(4)).projected_output
        assert custom.impl_calls == 1 and custom.oracle_calls == 1
        assert not torch.allclose(out_oracle, out_prod)

        # 字符串后端在 XTUNER_HF_IMPL=true 下构造亦保存生产后端而非被永久替换
        mha_t2 = _make_mha(32, attn_impl="torch")
        assert mha_t2.attn_op is TORCH_EAGER_ATTN

        # 自定义 rope_op_override 在 forward 中按 XTUNER_HF_IMPL 实时切换 oracle_op
        class _InnerRope:
            def __init__(self, outer: Any) -> None:
                self.outer = outer

            def __call__(
                self, q: torch.Tensor, k: torch.Tensor | None, cos: torch.Tensor, sin: torch.Tensor
            ) -> tuple[torch.Tensor, torch.Tensor | None]:
                self.outer.oracle_calls += 1
                return q, k

        class _RopeOverride:
            name = "custom_rope"
            supports_fullgraph_compile = True
            is_non_differentiable_selection = False

            def __init__(self) -> None:
                self.impl_calls = 0
                self.oracle_calls = 0
                self._inner = _InnerRope(self)

            def is_available(self, device: str = "cuda") -> bool:
                return True

            def require_available(self, device: str = "cuda") -> None:
                return

            def oracle_op(self) -> _InnerRope:
                return self._inner

            def __call__(
                self, q: torch.Tensor, k: torch.Tensor | None, cos: torch.Tensor, sin: torch.Tensor
            ) -> tuple[torch.Tensor, torch.Tensor | None]:
                self.impl_calls += 1
                return q * 2.0, (k * 2.0) if k is not None else None

        rope_override = _RopeOverride()
        monkeypatch.delenv("XTUNER_HF_IMPL", raising=False)
        m_rope = _make_mha(32, attn_impl="torch", rope_style="split_half", rope_op_override=rope_override)
        assert m_rope.rope_op is rope_override
        pos = (torch.ones(1, 4, 8), torch.ones(1, 4, 8))
        m_rope(x, pos, _make_seq_ctx(4))
        assert rope_override.impl_calls == 1 and rope_override.oracle_calls == 0
        monkeypatch.setenv("XTUNER_HF_IMPL", "true")
        m_rope(x, pos, _make_seq_ctx(4))
        assert rope_override.impl_calls == 1 and rope_override.oracle_calls == 1

    def test_sink_op_cfg_torch_and_cpu_bridge_disabled(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # 验证临时 legacy sink 桥属性已删除；with_sink=True 在 torch eager 或 HF oracle 路径正常前向
        x = torch.randn(1, 6, 32)
        ctx = _make_seq_ctx(6)
        m_cfg = MHAConfig(
            num_attention_heads=4, num_key_value_heads=4, head_dim=8, with_sink=True, attn_impl="flash_attention"
        ).build(hidden_size=32, op_cfg=OpBackendConfig(attn="torch"))
        assert not hasattr(m_cfg, "_use_legacy_sink_bridge") and m_cfg.attn_op is TORCH_EAGER_ATTN
        out_cfg = m_cfg(x, None, ctx).projected_output
        assert out_cfg.shape == (1, 6, 32) and torch.isfinite(out_cfg).all()

        m_default = MHAConfig(
            num_attention_heads=4, num_key_value_heads=4, head_dim=8, with_sink=True, attn_impl="flash_attention"
        ).build(hidden_size=32)
        assert not hasattr(m_default, "_use_legacy_sink_bridge")
        monkeypatch.setenv("XTUNER_HF_IMPL", "true")
        out_def = m_default(x, None, ctx).projected_output
        assert out_def.shape == (1, 6, 32) and torch.isfinite(out_def).all()

    def test_slice_sinks_for_sp_unit(self) -> None:
        # 验证 slice_sinks_for_sp 在 SP=1 直通、SP=2 按 rank 精确切片及不可整除时报错
        sinks = torch.arange(8, dtype=torch.float32)
        assert slice_sinks_for_sp(sinks, sp_rank=0, sp_size=1) is sinks
        assert torch.equal(slice_sinks_for_sp(sinks, sp_rank=0, sp_size=2), torch.tensor([0.0, 1.0, 2.0, 3.0]))
        assert torch.equal(slice_sinks_for_sp(sinks, sp_rank=1, sp_size=2), torch.tensor([4.0, 5.0, 6.0, 7.0]))
        with pytest.raises(AssertionError):
            slice_sinks_for_sp(torch.zeros(5), sp_rank=0, sp_size=2)

    def test_sp_sink_cpu_gloo_parity(self) -> None:
        # 在 CPU 2 进程 Gloo SP=2 下验证 with_sink=True 输出、sinks.grad 与输入梯度与 SP=1 一致
        mp.spawn(_sp_sink_parity_worker, args=(2, _free_port(), "gloo"), nprocs=2, join=True)

    @pytest.mark.skipif(
        not torch.cuda.is_available() or torch.cuda.device_count() < 2, reason="requires 2 CUDA devices"
    )
    def test_sp_sink_nccl_gpu_parity(self) -> None:
        # 在 2 卡 NCCL SP=2 下验证 with_sink=True 输出、sinks.grad 与输入梯度与 SP=1 一致
        mp.spawn(_sp_sink_parity_worker, args=(2, _free_port(), "nccl"), nprocs=2, join=True)


class TestRMSNormOracleAndCpuFallback:
    """RMSNorm 实时 XTUNER_HF_IMPL 切换、构造期生产后端保留与 CPU 张量后端回退测试。"""

    def test_live_oracle_toggle_and_init_preserves_op(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # 验证在 XTUNER_HF_IMPL=true 下构造 RMSNorm 不丢失自定义 op_backend，且 forward 实时响应后续开关切换
        custom = _CountingRMSOp()
        monkeypatch.setenv("XTUNER_HF_IMPL", "true")
        norm = RMSNorm(16, op_backend=custom)  # type: ignore[arg-type]
        assert norm.rms_norm_op is custom

        x = torch.randn(1, 4, 16)
        norm(x)
        assert custom.oracle_calls == 1 and custom.fast_calls == 0

        monkeypatch.delenv("XTUNER_HF_IMPL", raising=False)
        norm(x)
        assert custom.fast_calls == 1 and custom.oracle_calls == 1

        monkeypatch.setenv("XTUNER_HF_IMPL", "true")
        out_oracle = norm(x)
        monkeypatch.delenv("XTUNER_HF_IMPL", raising=False)
        out_prod = norm(x)
        assert custom.oracle_calls == 2 and custom.fast_calls == 2
        torch.testing.assert_close(out_oracle, out_prod, rtol=0, atol=0)

    def test_cpu_tensor_triton_fallback_fullgraph(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # 验证移除热路径设备回退后：显式 torch/device='cpu' 构造的 RMSNorm 支持 CPU 与 fullgraph=True，CUDA 专属算子在 CPU 输入下不静默回退
        from xtuner.v1.utils import get_device

        monkeypatch.delenv("XTUNER_HF_IMPL", raising=False)
        monkeypatch.setenv("XTUNER_USE_NATIVE_RMSNORM", "0")
        x = torch.randn(1, 4, 16)

        # 显式以 op_cfg(rms_norm="torch") 与 device="cpu" 构造 CPU RMSNorm，不受宿主机 CUDA/XTUNER_USE_NATIVE_RMSNORM=0 影响
        norm_torch = RMSNorm(16, op_cfg=OpBackendConfig(rms_norm="torch"))
        norm_cpu = RMSNorm(16, device="cpu")
        assert norm_torch.rms_norm_op is TORCH_RMS_NORM and norm_cpu.rms_norm_op is TORCH_RMS_NORM
        ref = TORCH_RMS_NORM(x, norm_torch.weight.detach(), norm_torch.variance_epsilon)
        torch.testing.assert_close(norm_torch(x), ref, rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(torch.compile(norm_torch, fullgraph=True)(x), ref, rtol=1e-5, atol=1e-6)

        # CUDA 专属算子遇到 CPU 张量不再做热路径静默回退，仅在显式 XTUNER_HF_IMPL=true 时切回 oracle
        if get_device() == "cuda":
            cuda_norm = RMSNorm(16)
            assert isinstance(cuda_norm.rms_norm_op, TritonRMSNormOp)
        else:

            class _CudaOnlyRMS:
                name = "cuda_only"
                supports_fullgraph_compile = True
                is_non_differentiable_selection = False

                def is_available(self, device: str = "cuda") -> bool:
                    return device == "cuda"

                def require_available(self, device: str = "cuda") -> None:
                    return

                def oracle_op(self) -> Any:
                    return TORCH_RMS_NORM

                def __call__(
                    self,
                    x_in: torch.Tensor,
                    weight: torch.Tensor,
                    eps: float = 1e-6,
                    *,
                    out_dtype: torch.dtype | None = None,
                ) -> torch.Tensor:
                    raise RuntimeError("CUDA-only RMSNorm op requires cuda")

            cuda_norm = RMSNorm(16, op_backend=_CudaOnlyRMS())  # type: ignore[arg-type]

        with pytest.raises(RuntimeError):
            cuda_norm(x)

        monkeypatch.setenv("XTUNER_HF_IMPL", "true")
        ref_cuda_norm = TORCH_RMS_NORM(x, cuda_norm.weight.detach(), cuda_norm.variance_epsilon)
        out_oracle_c = torch.compile(cuda_norm, fullgraph=True)(x)
        torch.testing.assert_close(out_oracle_c, ref_cuda_norm, rtol=1e-5, atol=1e-6)
