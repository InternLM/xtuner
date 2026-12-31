# Copyright (c) OpenMMLab. All rights reserved.
"""flash_mla_cudnn SparseMLA 后端（FlashMLA 前向 + cuDNN 反向），见设计文档 F5.b。

TestFlashMlaCudnnSparseMLA
    test_forward_backward_matches_torch_reference         前反向与 torch 参考一致
    test_rejects_576_head_dim_without_matching_value_dim  维度白名单不接受错配的 value_dim
    test_accepts_512_head_dim_whitelist_entry             NoPE 的 (512, 512) 在白名单内
TestFlashMlaCudnnSparseMLASink
    test_forward_and_backward_with_a_sink_match_torch_reference   带 sink 的前反向与 torch 参考一致（含空行）
    test_a_sink_of_minus_inf_is_the_path_without_a_sink            sink 为 -inf 时与不带 sink 的路径逐位相同
    test_rows_without_a_valid_slot_get_zero_gradients               全部为空行时梯度为零且不卡死
    test_replay_rejects_repeated_keys                         同一查询的重复有效索引在反向内核启动前报错
    test_replay_sink_gradients_repeat                            重复反向的 dQ、dKV 和 dSink 逐位相同
    test_deterministic_mode_rejects_a_sink                          确定性模式下的反向不支持 sink，明确报错
    test_rejects_a_sink_of_the_wrong_shape                          sink 的形状或类型不对时报错
TestFlashMlaCudnnSinkContract
    test_fake_tensors_trace_with_and_without_a_sink          不带 sink 的调用在 FakeTensorMode 里也追得进去
    test_the_kernel_takes_the_sink_only_when_there_is_one     没有 sink 时不给 flash_mla 传 attn_sink
    test_replay_requires_frontend_support                    旧版 cuDNN 不支持指定参数时提前报错
    test_replay_options                                         确定性反向和长 KV 阈值
    test_the_runtime_check_asks_for_a_kernel_with_the_sink    要 sink 时装的 flash_mla 不认 attn_sink 就报错
TestDeterministicSparseMLABackward
    test_deterministic_mode_backward_bitwise_repeatable   确定性模式下反向逐位可重复
    test_deterministic_mode_multilaunch_bitwise_repeatable 多 launch（含整 chunk 与尾块边界）逐位可重复
    test_deterministic_multilaunch_duplicates_and_holes_bitwise 空洞+重复索引、512/576 维逐位可重复
    test_deterministic_backward_matches_torch_reference   确定性参考反向与 torch 参考一致
    test_deterministic_rejects_multi_head_tile            多 head-tile 形状被拒绝而非静默失确定性
    test_deterministic_rejects_launch_with_more_ctas_than_slices 单 launch CTA 数超分片数被拒绝
    test_deterministic_workspace_oom_gives_clear_error    分片工作区放不下时清晰报错而非静默 OOM
    test_deterministic_workspace_uses_cached_memory       显存判断计入可复用的分配器缓存
    test_deterministic_multilaunch_uses_four_aligned_splits 最小 4 分片保证 topk_length 自然对齐
"""

import importlib.util
import sys
import types

import pytest
import torch

from xtuner.v1.ops.sparse_mla import ensure_flash_mla_cudnn_runtime_available, sparse_mla
from xtuner.v1.ops.sparse_mla.flash_mla_cudnn import flash_mla_cudnn_sparse_mla


BF16_ATOL = 1e-2
BF16_RTOL = 1.6e-2
# dKV accumulates gradient contributions from every query that selected a given compressed-KV
# position; at topk=512 >= seq_len=64 (near-full attention density) every position is selected
# by every later query, so this is a dense ~64-term reduction whose accumulation order differs
# between the fp32 torch reference and cuDNN's internal bf16 accumulation. GLM-5.2's own
# tilelang-vs-cudnn backward test (tests/module/attention/test_dsa_mla.py) already tolerates
# 1e-1/1e-1 for the same kernel pairing at a sparser density; this NoPE shape (head_dim=512 vs
# GLM-5.2's 576) needs a bit more headroom for the same reason, not a different bug class --
# forward, softmax_lse, and dQ all match at the tight BF16_ATOL/RTOL above.
DKV_ATOL = 3e-1
DKV_RTOL = 3e-1
# Declared before the first comparison with a sink: the gradient of the sink is a sum over the queries
# of the same BF16-rounded products as the other gradients, about 4e-3 per element, so it gets a
# relative L2 limit an order of magnitude above that.
DSINK_MAX_RELATIVE_L2 = 5e-2
DKV_REPEATABILITY_MAX_RELATIVE_L2 = 1e-3


def _flash_mla_cudnn_available() -> bool:
    try:
        from xtuner.v1.ops.sparse_mla import ensure_flash_mla_cudnn_runtime_available

        ensure_flash_mla_cudnn_runtime_available()
        return True
    except Exception:
        return False


def _sparse_indices(seq_len: int, topk: int) -> torch.Tensor:
    indices = torch.full((seq_len, 1, topk), -1, device="cuda", dtype=torch.int64)
    for token_idx in range(seq_len):
        valid = min(token_idx + 1, topk)
        indices[token_idx, 0, :valid] = torch.arange(token_idx + 1 - valid, token_idx + 1, device="cuda")
    return indices


def _nope_sparse_mla_inputs(seq_len: int = 64):
    torch.manual_seed(0)
    # NoPE absorbed latent: head_dim == value_dim == 512 (qk_rope_head_dim=0, no rope tail).
    # num_heads=64 matches FlashMLA's _FLASH_MLA_HEAD_ALIGNMENT.
    q = torch.randn(seq_len, 64, 512, device="cuda", dtype=torch.bfloat16)
    kv = torch.randn(seq_len, 1, 512, device="cuda", dtype=torch.bfloat16)
    return q, kv, _sparse_indices(seq_len, topk=512)


class TestFlashMlaCudnnSparseMLA:
    # conftest 默认 XTUNER_DETERMINISTIC=true；反向 dispatch 在调用时读模块级常量，
    # 必须显式参数化两条路径，否则 stock 反向在 pytest 下失去回归覆盖。
    @pytest.mark.parametrize("deterministic", [False, True])
    @pytest.mark.skipif(not _flash_mla_cudnn_available(), reason="requires FlashMLA + cuDNN DSA runtimes")
    def test_forward_backward_matches_torch_reference(self, monkeypatch, deterministic):
        # FlashMLA 前向 + cuDNN 反向的组合必须与纯 torch 参考在 bf16 容差内一致。
        from xtuner.v1.ops.sparse_mla import cudnn_dsa

        monkeypatch.setattr(cudnn_dsa, "XTUNER_DETERMINISTIC", deterministic)
        q, kv, indices = _nope_sparse_mla_inputs()
        scaling = 1 / (q.shape[-1] ** 0.5)
        q_ref = q.detach().clone().requires_grad_()
        kv_ref = kv.detach().clone().requires_grad_()
        q_actual = q.detach().clone().requires_grad_()
        kv_actual = kv.detach().clone().requires_grad_()

        expected = sparse_mla(q_ref, kv_ref, indices, scaling=scaling, value_dim=512, backend="torch")
        actual = sparse_mla(
            q_actual, kv_actual, indices.to(torch.int32), scaling=scaling, value_dim=512, backend="flash_mla_cudnn"
        )

        grad_output = torch.randn_like(expected.raw_output)
        expected.raw_output.backward(grad_output)
        actual.raw_output.backward(grad_output)

        torch.testing.assert_close(actual.raw_output, expected.raw_output, atol=BF16_ATOL, rtol=BF16_RTOL)
        torch.testing.assert_close(actual.softmax_lse, expected.softmax_lse, atol=BF16_ATOL, rtol=BF16_RTOL)
        torch.testing.assert_close(q_actual.grad, q_ref.grad, atol=BF16_ATOL, rtol=BF16_RTOL)
        torch.testing.assert_close(kv_actual.grad, kv_ref.grad, atol=DKV_ATOL, rtol=DKV_RTOL)

    def test_rejects_576_head_dim_without_matching_value_dim(self):
        """(576, 512) is GLM-5.2's whitelist entry; a mismatched value_dim must
        still fail -- widening the whitelist must not silently accept arbitrary
        shapes."""
        # 放宽维度白名单不能顺带接受任意形状，错配的 value_dim 仍要报错。
        from xtuner.v1.ops.sparse_mla.tilelang import validate_sparse_mla_inputs

        q = torch.randn(4, 8, 576, device="cuda" if torch.cuda.is_available() else "cpu", dtype=torch.bfloat16)
        kv = torch.randn(4, 1, 576, device=q.device, dtype=torch.bfloat16)
        indices = torch.zeros(4, 1, 64, device=q.device, dtype=torch.int32)
        if not q.is_cuda:
            pytest.skip("validation short-circuits on the CUDA check before reaching the shape check")
        with pytest.raises(RuntimeError, match="head_dim, value_dim"):
            validate_sparse_mla_inputs(q, kv, indices, value_dim=256)

    def test_accepts_512_head_dim_whitelist_entry(self):
        # NoPE 的 (512, 512) 必须在白名单内，否则 GLM-5.3 走不通。
        from xtuner.v1.ops.sparse_mla.tilelang import validate_sparse_mla_inputs

        if not torch.cuda.is_available() or importlib.util.find_spec("triton") is None:
            pytest.skip("requires CUDA")
        q = torch.randn(4, 8, 512, device="cuda", dtype=torch.bfloat16)
        kv = torch.randn(4, 1, 512, device="cuda", dtype=torch.bfloat16)
        indices = torch.zeros(4, 1, 64, device="cuda", dtype=torch.int32)
        validate_sparse_mla_inputs(q, kv, indices, value_dim=512)  # must not raise


def _relative_l2(actual, expected):
    return float((actual.float() - expected.float()).norm() / expected.float().norm().clamp_min(1e-12))


def _sink_reference(q, kv, indices, sink, scaling):
    """FP32 torch reference with one more logit per head in the softmax and a
    zero value vector."""
    flat = indices[:, 0, :]
    gathered = kv[:, 0][flat.clamp_min(0).long()]
    logits = torch.einsum("shd,skd->shk", q.float(), gathered.float()) * scaling
    logits = logits.masked_fill(~(flat != -1)[:, None], float("-inf"))
    sink_column = sink.float().view(1, -1, 1).expand(logits.shape[0], -1, 1)
    extended = torch.cat((logits, sink_column), dim=-1)
    lse = extended.logsumexp(dim=-1)
    output = torch.einsum("shk,skd->shd", (extended - lse[..., None]).softmax(-1)[..., :-1], gathered.float())
    return output.to(q.dtype), lse


def _window_inputs(seq_len=256, empty_rows=3):
    """A window of 128 keys followed by absent slots up to 640: the layout of DeepSeek-V4.1."""
    torch.manual_seed(0)
    q = torch.randn(seq_len, 64, 512, device="cuda", dtype=torch.bfloat16)
    kv = torch.randn(seq_len + 64, 1, 512, device="cuda", dtype=torch.bfloat16)
    indices = torch.full((seq_len, 1, 640), -1, device="cuda", dtype=torch.int32)
    for token in range(seq_len):
        first = max(0, token - 127)
        indices[token, 0, : token - first + 1] = torch.arange(first, token + 1, device="cuda", dtype=torch.int32)
    indices[:empty_rows] = -1
    sink = torch.randn(64, device="cuda", dtype=torch.float32) * 2
    return q, kv, indices, sink


class TestFlashMlaCudnnSparseMLASink:
    """The attention sink of DeepSeek-V4.1 on the FlashMLA forward + cuDNN
    backward pair."""

    @pytest.fixture(autouse=True)
    def stock_backward(self, monkeypatch):
        # The conftest default is deterministic mode, whose backward does not take a sink.
        from xtuner.v1.ops.sparse_mla import cudnn_dsa

        monkeypatch.setattr(cudnn_dsa, "XTUNER_DETERMINISTIC", False)
        monkeypatch.delenv("DCP_DETERMINISTIC_SINK", raising=False)
        monkeypatch.delenv("DCP_LONG_KV", raising=False)

    @pytest.mark.gpu
    @pytest.mark.skipif(not _flash_mla_cudnn_available(), reason="requires FlashMLA + cuDNN DSA runtimes")
    def test_replay_rejects_repeated_keys(self, monkeypatch):
        # 一个查询内重复的有效 KV 与跨查询共享 KV、重复的 -1 填充含义不同。
        monkeypatch.setenv("DCP_DETERMINISTIC_SINK", "1")
        q, kv, indices, sink = _window_inputs()
        indices[-1, 0, 129] = indices[-1, 0, 0]
        out = flash_mla_cudnn_sparse_mla(
            q.requires_grad_(), kv, indices, scaling=512**-0.5, value_dim=512, attn_sink=sink
        )
        with pytest.raises(ValueError, match="distinct valid KV indices"):
            out.raw_output.backward(torch.randn_like(out.raw_output))

    @pytest.mark.gpu
    @pytest.mark.skipif(not _flash_mla_cudnn_available(), reason="requires FlashMLA + cuDNN DSA runtimes")
    def test_replay_sink_gradients_repeat(self, monkeypatch):
        # 同一前向重复反传，检查带空查询的三个梯度。
        import inspect

        from cudnn.deepseek_sparse_attention.sparse_attention_backward import sparse_attention_backward_wrapper

        if "deterministic" not in inspect.signature(sparse_attention_backward_wrapper).parameters:
            pytest.skip("cuDNN frontend lacks deterministic sink backward")
        monkeypatch.setenv("DCP_DETERMINISTIC_SINK", "1")
        q, kv, indices, sink = _window_inputs()
        inputs = tuple(t.requires_grad_() for t in (q, kv, sink))
        out = flash_mla_cudnn_sparse_mla(q, kv, indices, scaling=512**-0.5, value_dim=512, attn_sink=sink)
        grad = torch.randn_like(out.raw_output)
        first = torch.autograd.grad(out.raw_output, inputs, grad, retain_graph=True)
        second = torch.autograd.grad(out.raw_output, inputs, grad)
        for a, b in zip(first, second, strict=True):
            assert torch.isfinite(a).all() and torch.equal(a, b)
        assert not first[0][:3].count_nonzero()

    @pytest.mark.gpu
    @pytest.mark.skipif(not _flash_mla_cudnn_available(), reason="requires FlashMLA + cuDNN DSA runtimes")
    def test_forward_and_backward_with_a_sink_match_torch_reference(self):
        q, kv, indices, sink = _window_inputs()
        scaling = 512**-0.5
        actual_q, actual_kv, actual_sink = (t.detach().clone().requires_grad_() for t in (q, kv, sink))
        expected_q, expected_kv, expected_sink = (t.detach().clone().requires_grad_() for t in (q, kv, sink))

        expected_output, expected_lse = _sink_reference(expected_q, expected_kv, indices, expected_sink, scaling)
        actual = flash_mla_cudnn_sparse_mla(
            actual_q, actual_kv, indices, scaling=scaling, value_dim=512, attn_sink=actual_sink
        )

        torch.testing.assert_close(actual.raw_output, expected_output, atol=BF16_ATOL, rtol=BF16_RTOL)
        torch.testing.assert_close(actual.softmax_lse, expected_lse, atol=BF16_ATOL, rtol=BF16_RTOL)
        # A query without a single valid slot has nothing but the sink: zero output, LSE equal to the sink.
        assert torch.equal(actual.raw_output[:3], torch.zeros_like(actual.raw_output[:3]))
        torch.testing.assert_close(actual.softmax_lse[:3], sink.view(1, -1).expand(3, -1), rtol=0, atol=0)

        grad_output = torch.randn_like(expected_output)
        expected_output.backward(grad_output)
        actual.raw_output.backward(grad_output)
        torch.testing.assert_close(actual_q.grad, expected_q.grad, atol=BF16_ATOL, rtol=BF16_RTOL)
        torch.testing.assert_close(actual_kv.grad, expected_kv.grad, atol=DKV_ATOL, rtol=DKV_RTOL)
        sink_error = _relative_l2(actual_sink.grad, expected_sink.grad)
        assert sink_error <= DSINK_MAX_RELATIVE_L2, sink_error
        assert torch.equal(actual_q.grad[:3], torch.zeros_like(actual_q.grad[:3]))

    @pytest.mark.gpu
    @pytest.mark.skipif(not _flash_mla_cudnn_available(), reason="requires FlashMLA + cuDNN DSA runtimes")
    def test_a_sink_of_minus_inf_is_the_path_without_a_sink(self):
        # The path without a sink takes every row to the backward kernel, so this row has no empty one.
        q, kv, indices, sink = _window_inputs(empty_rows=0)
        scaling = 512**-0.5
        without_q, without_kv = q.detach().clone().requires_grad_(), kv.detach().clone().requires_grad_()
        without = flash_mla_cudnn_sparse_mla(without_q, without_kv, indices, scaling=scaling, value_dim=512)
        minus_inf = torch.full((64,), float("-inf"), device="cuda", dtype=torch.float32)
        with_q, with_kv, with_sink = (t.detach().clone().requires_grad_() for t in (q, kv, minus_inf))
        with_sink_out = flash_mla_cudnn_sparse_mla(
            with_q, with_kv, indices, scaling=scaling, value_dim=512, attn_sink=with_sink
        )
        grad_output = torch.randn_like(without.raw_output)
        without.raw_output.backward(grad_output)
        with_sink_out.raw_output.backward(grad_output)
        assert torch.equal(with_sink_out.raw_output, without.raw_output)
        assert torch.equal(with_sink_out.softmax_lse, without.softmax_lse)
        assert torch.equal(with_q.grad, without_q.grad)
        # cuDNN accumulates dkv with atomics: a second run of the path without a sink differs from the
        # first by about 2e-5 in relative L2. The limit leaves that two orders of magnitude of room.
        dkv_error = _relative_l2(with_kv.grad, without_kv.grad)
        assert dkv_error <= DKV_REPEATABILITY_MAX_RELATIVE_L2, dkv_error
        assert torch.equal(with_sink.grad, torch.zeros_like(with_sink.grad))

    @pytest.mark.gpu
    @pytest.mark.skipif(not _flash_mla_cudnn_available(), reason="requires FlashMLA + cuDNN DSA runtimes")
    def test_rows_without_a_valid_slot_get_zero_gradients(self):
        q, kv, _, sink = _window_inputs(seq_len=64)
        indices = torch.full((64, 1, 640), -1, device="cuda", dtype=torch.int32)
        q, kv, sink = (t.detach().clone().requires_grad_() for t in (q, kv, sink))
        out = flash_mla_cudnn_sparse_mla(q, kv, indices, scaling=512**-0.5, value_dim=512, attn_sink=sink)
        assert torch.equal(out.raw_output, torch.zeros_like(out.raw_output))
        out.raw_output.backward(torch.randn_like(out.raw_output))
        assert torch.equal(q.grad, torch.zeros_like(q.grad))
        assert torch.equal(kv.grad, torch.zeros_like(kv.grad))
        assert torch.equal(sink.grad, torch.zeros_like(sink.grad))

    @pytest.mark.gpu
    @pytest.mark.skipif(not _flash_mla_cudnn_available(), reason="requires FlashMLA + cuDNN DSA runtimes")
    def test_deterministic_mode_rejects_a_sink(self, monkeypatch):
        from xtuner.v1.ops.sparse_mla import cudnn_dsa

        monkeypatch.setattr(cudnn_dsa, "XTUNER_DETERMINISTIC", True)
        q, kv, indices, sink = _window_inputs(seq_len=64)
        out = flash_mla_cudnn_sparse_mla(
            q, kv, indices, scaling=512**-0.5, value_dim=512, attn_sink=sink.detach().requires_grad_()
        )
        with pytest.raises(RuntimeError, match="does not support an attention sink"):
            out.raw_output.backward(torch.randn_like(out.raw_output))

    @pytest.mark.gpu
    def test_rejects_a_sink_of_the_wrong_shape(self):
        if not torch.cuda.is_available():
            pytest.skip("requires CUDA")
        q = torch.randn(64, 64, 512, device="cuda", dtype=torch.bfloat16)
        kv = torch.randn(64, 1, 512, device="cuda", dtype=torch.bfloat16)
        indices = torch.zeros(64, 1, 64, device="cuda", dtype=torch.int32)
        with pytest.raises(RuntimeError, match="attn_sink must be an FP32 tensor"):
            flash_mla_cudnn_sparse_mla(
                q, kv, indices, scaling=1.0, value_dim=512, attn_sink=torch.zeros(32, device="cuda")
            )
        with pytest.raises(RuntimeError, match="attn_sink must be an FP32 tensor"):
            flash_mla_cudnn_sparse_mla(
                q,
                kv,
                indices,
                scaling=1.0,
                value_dim=512,
                attn_sink=torch.zeros(64, device="cuda", dtype=torch.bfloat16),
            )

    @pytest.mark.gpu
    def test_rejects_a_slot_count_the_kernel_cannot_read(self):
        """FlashMLA reads the slots of a query in pairs of 64: a multiple of 64
        alone does not reach the kernel."""
        if not torch.cuda.is_available():
            pytest.skip("requires CUDA")
        q = torch.randn(64, 64, 512, device="cuda", dtype=torch.bfloat16)
        kv = torch.randn(64, 1, 512, device="cuda", dtype=torch.bfloat16)
        indices = torch.zeros(64, 1, 64, device="cuda", dtype=torch.int32)
        with pytest.raises(RuntimeError, match="divisible by 128"):
            flash_mla_cudnn_sparse_mla(
                q, kv, indices, scaling=1.0, value_dim=512, attn_sink=torch.zeros(64, device="cuda")
            )


class TestFlashMlaCudnnSinkContract:
    """加进 attention sink 之后，不带 sink 的调用（GLM 的路径）什么都不该变。"""

    def test_fake_tensors_trace_with_and_without_a_sink(self):
        # 编译和导出走 FakeTensorMode：fake 函数的 sink 参数要有默认值，不带 sink 的调用才追得进去。
        from torch._subclasses.fake_tensor import FakeTensor, FakeTensorMode

        from xtuner.v1.ops.sparse_mla.flash_mla_cudnn import _flash_mla_cudnn_forward

        def traced(sink):
            with FakeTensorMode():
                q = torch.zeros(64, 64, 512, dtype=torch.bfloat16, device="cuda")
                kv = torch.zeros(64, 1, 512, dtype=torch.bfloat16, device="cuda")
                indices = torch.zeros(64, 1, 512, dtype=torch.int32, device="cuda")
                if sink:
                    return _flash_mla_cudnn_forward(q, kv, indices, 0.044, 512, torch.zeros(64, device="cuda"))
                return _flash_mla_cudnn_forward(q, kv, indices, 0.044, 512)

        out, lse, _ = traced(sink=False)
        assert isinstance(out, FakeTensor) and out.shape == (64, 64, 512) and lse.shape == (64, 64)
        out, lse, _ = traced(sink=True)
        assert isinstance(out, FakeTensor) and out.shape == (64, 64, 512) and lse.shape == (64, 64)

    @pytest.mark.gpu
    @pytest.mark.skipif(not _flash_mla_cudnn_available(), reason="requires FlashMLA + cuDNN DSA runtimes")
    def test_the_kernel_takes_the_sink_only_when_there_is_one(self, monkeypatch):
        # 没有 sink 时不给 flash_mla_sparse_fwd 传 attn_sink：旧版的 flash_mla 没有这个参数。
        import flash_mla

        from xtuner.v1.ops.sparse_mla.flash_mla_cudnn import _flash_mla_cudnn_forward

        calls = []
        kernel = flash_mla.flash_mla_sparse_fwd

        def recording_kernel(*args, **kwargs):
            calls.append(kwargs)
            return kernel(*args, **kwargs)

        monkeypatch.setattr(flash_mla, "flash_mla_sparse_fwd", recording_kernel)
        q = torch.zeros(64, 64, 512, dtype=torch.bfloat16, device="cuda")
        kv = torch.zeros(64, 1, 512, dtype=torch.bfloat16, device="cuda")
        indices = _sparse_indices(64, topk=512)
        _flash_mla_cudnn_forward(q, kv, indices, 0.044, 512)
        _flash_mla_cudnn_forward(q, kv, indices, 0.044, 512, torch.zeros(64, device="cuda"))
        assert [sorted(call) for call in calls] == [["d_v"], ["attn_sink", "d_v"]]

    def test_replay_options(self, monkeypatch):
        # 短 KV 和默认路径保留前端默认值，长 KV 按实际行数启用 relay 64。
        from xtuner.v1.ops.sparse_mla.cudnn_dsa import _sink_backward_options

        monkeypatch.delenv("DCP_DETERMINISTIC_SINK", raising=False)
        monkeypatch.delenv("DCP_LONG_KV", raising=False)
        assert _sink_backward_options(524288) == {}
        monkeypatch.setenv("DCP_LONG_KV", "1")
        with pytest.raises(ValueError, match="DCP_DETERMINISTIC_SINK"):
            _sink_backward_options(524288)
        monkeypatch.setenv("DCP_DETERMINISTIC_SINK", "1")
        assert _sink_backward_options(524287) == {"deterministic": True}
        assert _sink_backward_options(524288) == {"deterministic": True, "deterministic_relay_cluster_size": 64}
        monkeypatch.setenv("DCP_LONG_KV", "0")
        assert _sink_backward_options(1048576) == {"deterministic": True}

    def test_replay_requires_frontend_support(self, monkeypatch):
        # 只要求带 sink 的路径检查 cuDNN 参数，默认路径和短序列配置仍兼容。
        monkeypatch.setitem(
            sys.modules, "flash_mla", types.SimpleNamespace(flash_mla_sparse_fwd=lambda attn_sink: None)
        )
        monkeypatch.setitem(sys.modules, "cudnn", types.ModuleType("cudnn"))
        frontend = types.SimpleNamespace(sparse_attention_backward_wrapper=lambda deterministic: None)
        monkeypatch.setitem(sys.modules, "cudnn.deepseek_sparse_attention.sparse_attention_backward", frontend)
        monkeypatch.setenv("DCP_DETERMINISTIC_SINK", "1")
        monkeypatch.setenv("DCP_LONG_KV", "0")
        ensure_flash_mla_cudnn_runtime_available(attn_sink=True)
        monkeypatch.setenv("DCP_LONG_KV", "1")
        ensure_flash_mla_cudnn_runtime_available(attn_sink=False)
        with pytest.raises(RuntimeError, match="deterministic_relay_cluster_size"):
            ensure_flash_mla_cudnn_runtime_available(attn_sink=True)

    def test_the_runtime_check_asks_for_a_kernel_with_the_sink(self, monkeypatch):
        # 要 sink 时，装的 flash_mla 不认 attn_sink 就在建配置时报错，不是训到第一步才炸。
        from xtuner.v1.ops.sparse_mla import flash_mla_cudnn

        def without_a_sink(q, kv, indices, scaling, **kwargs):
            return q, None, q

        monkeypatch.setitem(sys.modules, "flash_mla", types.SimpleNamespace(flash_mla_sparse_fwd=without_a_sink))
        monkeypatch.setattr(flash_mla_cudnn, "ensure_cudnn_dsa_runtime_available", lambda: None)
        ensure_flash_mla_cudnn_runtime_available()
        with pytest.raises(RuntimeError, match="attn_sink"):
            ensure_flash_mla_cudnn_runtime_available(attn_sink=True)


class TestDeterministicSparseMLABackward:
    """XTUNER_DETERMINISTIC 下 flash_mla_cudnn 的 fork 分片归约确定性反向。

    cuDNN 稀疏注意力反向的 dkv 是无序原子累加，同输入两次反向不逐位一致，CI 双跑 grad_norm 因此抖动；确定性模式改走 fork 分片归约（cudnn_dsa_det.py： 每 CTA 写自己的 FP32
    分片、按固定顺序归约，零跨 CTA 原子竞争）。
    """

    @pytest.fixture
    def deterministic_mode(self, monkeypatch):
        from xtuner.v1.ops.sparse_mla import cudnn_dsa

        # 反向分支在调用时读模块级常量，monkeypatch 即可覆盖 import 期绑定。
        monkeypatch.setattr(cudnn_dsa, "XTUNER_DETERMINISTIC", True)
        previous = torch.are_deterministic_algorithms_enabled()
        torch.use_deterministic_algorithms(True, warn_only=True)
        yield
        torch.use_deterministic_algorithms(previous)

    def _run_backward(self, q0, kv0, indices, grad_output):
        q = q0.detach().clone().requires_grad_()
        kv = kv0.detach().clone().requires_grad_()
        out = sparse_mla(
            q, kv, indices.to(torch.int32), scaling=q0.shape[-1] ** -0.5, value_dim=512, backend="flash_mla_cudnn"
        )
        out.raw_output.backward(grad_output)
        return q.grad, kv.grad

    @pytest.mark.skipif(not _flash_mla_cudnn_available(), reason="requires FlashMLA + cuDNN DSA runtimes")
    def test_deterministic_mode_backward_bitwise_repeatable(self, deterministic_mode):
        # 同输入两次反向必须逐位一致——cuDNN 反向在此会因 dkv 原子序不同而失败。
        q0, kv0, indices = _nope_sparse_mla_inputs()
        grad_output = torch.randn(64, 64, 512, device="cuda", dtype=torch.bfloat16)

        dq1, dkv1 = self._run_backward(q0, kv0, indices, grad_output)
        dq2, dkv2 = self._run_backward(q0, kv0, indices, grad_output)

        assert torch.equal(dq1, dq2)
        assert torch.equal(dkv1, dkv2)

    @pytest.mark.skipif(not _flash_mla_cudnn_available(), reason="requires FlashMLA + cuDNN DSA runtimes")
    @pytest.mark.parametrize("seq_len", [128, 129, 257])
    def test_deterministic_mode_multilaunch_bitwise_repeatable(self, deterministic_mode, seq_len):
        # 128=恰好一个完整 chunk，129=整块+1 条尾块，257=两块+1 条尾块；
        # 覆盖分片跨 launch 复用这一核心机制；topk=512 > seq_len 同时制造 -1 空洞。
        q0, kv0, indices = _nope_sparse_mla_inputs(seq_len=seq_len)
        grad_output = torch.randn(seq_len, 64, 512, device="cuda", dtype=torch.bfloat16)

        dq1, dkv1 = self._run_backward(q0, kv0, indices, grad_output)
        dq2, dkv2 = self._run_backward(q0, kv0, indices, grad_output)

        assert torch.equal(dq1, dq2)
        assert torch.equal(dkv1, dkv2)

    @pytest.mark.skipif(not _flash_mla_cudnn_available(), reason="requires FlashMLA + cuDNN DSA runtimes")
    @pytest.mark.parametrize("head_dim", [512, 576])
    def test_deterministic_multilaunch_duplicates_and_holes_bitwise(self, head_dim):
        # 直接驱动 multi-launch driver：topk 索引含 -1 空洞与重复合法索引；
        # 576 维（GLM-5.2 形状）额外覆盖 hdim_chunk=64 的 postprocess 路径。
        # 两次运行 dq/dkv 必须逐位一致。
        from xtuner.v1.ops.sparse_mla._cudnn_dsa_det import flash_attn_bwd_sm90_multilaunch

        torch.manual_seed(0)
        seq_len, num_head, topk = 129, 64, 64
        head_dim_v = 512 if head_dim == 576 else head_dim
        q = torch.randn(seq_len, num_head, head_dim, device="cuda", dtype=torch.bfloat16)
        kv = torch.randn(seq_len, head_dim, device="cuda", dtype=torch.bfloat16)
        out = torch.randn(seq_len, num_head, head_dim_v, device="cuda", dtype=torch.bfloat16)
        dout = torch.randn(seq_len, num_head, head_dim_v, device="cuda", dtype=torch.bfloat16)
        lse = torch.randn(seq_len, num_head, device="cuda", dtype=torch.float32)
        topk_idxs = torch.randint(0, seq_len, (seq_len, topk), device="cuda", dtype=torch.int32)
        topk_idxs[:, ::3] = -1  # 每三个位置留一个空洞，其余位置允许重复

        dq1, dkv1 = flash_attn_bwd_sm90_multilaunch(q, kv, out, dout, lse, topk_idxs)
        dq2, dkv2 = flash_attn_bwd_sm90_multilaunch(q, kv, out, dout, lse, topk_idxs)

        assert torch.equal(dq1, dq2)
        assert torch.equal(dkv1, dkv2)

    @pytest.mark.skipif(not _flash_mla_cudnn_available(), reason="requires FlashMLA + cuDNN DSA runtimes")
    def test_deterministic_rejects_multi_head_tile(self):
        # 128 个 query head/kv head > tile_m=64 时 scheduler 会用 blockIdx.y 区分
        # head-tile，仅靠 blockIdx.x 的分片偏移会让两个 CTA 共享分片、静默失去
        # 逐位可重复性——必须拒绝而不是回退到 stock。
        from xtuner.v1.ops.sparse_mla._cudnn_dsa_det import flash_attn_bwd_sm90_multilaunch

        seq_len, num_head, head_dim, topk = 64, 128, 512, 64
        q = torch.randn(seq_len, num_head, head_dim, device="cuda", dtype=torch.bfloat16)
        kv = torch.randn(seq_len, head_dim, device="cuda", dtype=torch.bfloat16)
        out = torch.randn(seq_len, num_head, head_dim, device="cuda", dtype=torch.bfloat16)
        dout = torch.randn(seq_len, num_head, head_dim, device="cuda", dtype=torch.bfloat16)
        lse = torch.randn(seq_len, num_head, device="cuda", dtype=torch.float32)
        topk_idxs = torch.arange(seq_len, device="cuda", dtype=torch.int32)[:, None].expand(seq_len, topk).contiguous()

        with pytest.raises(RuntimeError, match="qhead_per_kvhead"):
            flash_attn_bwd_sm90_multilaunch(q, kv, out, dout, lse, topk_idxs)

    @pytest.mark.skipif(not _flash_mla_cudnn_available(), reason="requires FlashMLA + cuDNN DSA runtimes")
    def test_deterministic_rejects_launch_with_more_ctas_than_slices(self):
        # 单次 launch 的 CTA 数（=seqlen_q，每 query 一个 CTA）超过分片数时，
        # blockIdx.x % n_splits 会让多个 CTA 共享分片——必须拒绝，引导走
        # multi-launch driver。
        from xtuner.v1.ops.sparse_mla._cudnn_dsa_det import flash_attn_bwd_sm90

        sm_count = torch.cuda.get_device_properties(0).multi_processor_count
        seq_len = sm_count + 64
        num_head, head_dim, topk = 64, 512, 64
        q = torch.randn(seq_len, num_head, head_dim, device="cuda", dtype=torch.bfloat16)
        kv = torch.randn(seq_len, head_dim, device="cuda", dtype=torch.bfloat16)
        out = torch.randn(seq_len, num_head, head_dim, device="cuda", dtype=torch.bfloat16)
        dout = torch.randn(seq_len, num_head, head_dim, device="cuda", dtype=torch.bfloat16)
        lse = torch.randn(seq_len, num_head, device="cuda", dtype=torch.float32)
        topk_idxs = torch.arange(seq_len, device="cuda", dtype=torch.int32)[:, None].expand(seq_len, topk).contiguous()

        with pytest.raises(RuntimeError, match="one accumulator slice per CTA"):
            flash_attn_bwd_sm90(q, kv, out, dout, lse, topk_idxs=topk_idxs)

    @pytest.mark.skipif(not _flash_mla_cudnn_available(), reason="requires FlashMLA + cuDNN DSA runtimes")
    def test_deterministic_workspace_oom_gives_clear_error(self, monkeypatch):
        # 分片工作区为 n_splits × full KV × head_dim 的 FP32，随 S_k 线性增长
        # （16K/512 维约 4 GiB，512K/576 维约 144 GiB）；放不下的形状必须清晰
        # 报错并给出 chunk 建议，而不是静默 CUDA OOM。
        from xtuner.v1.ops.sparse_mla import _cudnn_dsa_det as cudnn_dsa_det

        monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (1024, 1024))
        monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device: 0)
        monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device: 0)

        seq_len, num_head, head_dim, topk = 64, 64, 512, 64
        q = torch.randn(seq_len, num_head, head_dim, device="cuda", dtype=torch.bfloat16)
        kv = torch.randn(seq_len, head_dim, device="cuda", dtype=torch.bfloat16)
        out = torch.randn(seq_len, num_head, head_dim, device="cuda", dtype=torch.bfloat16)
        dout = torch.randn(seq_len, num_head, head_dim, device="cuda", dtype=torch.bfloat16)
        lse = torch.randn(seq_len, num_head, device="cuda", dtype=torch.float32)
        topk_idxs = torch.arange(seq_len, device="cuda", dtype=torch.int32)[:, None].expand(seq_len, topk).contiguous()

        with pytest.raises(RuntimeError, match="minimum of 4 per-CTA slices"):
            cudnn_dsa_det.flash_attn_bwd_sm90_multilaunch(q, kv, out, dout, lse, topk_idxs)

    @pytest.mark.skipif(not _flash_mla_cudnn_available(), reason="requires FlashMLA + cuDNN DSA runtimes")
    def test_deterministic_workspace_uses_cached_memory(self, monkeypatch):
        # 物理空闲显存不足时，分配器已预留但未使用的缓存仍可直接满足分配，不能误报 OOM。
        from xtuner.v1.ops.sparse_mla import _cudnn_dsa_det as cudnn_dsa_det

        seq_len, num_head, head_dim, topk = 64, 64, 512, 64
        q = torch.randn(seq_len, num_head, head_dim, device="cuda", dtype=torch.bfloat16)
        kv = torch.randn(seq_len, head_dim, device="cuda", dtype=torch.bfloat16)
        out = torch.randn(seq_len, num_head, head_dim, device="cuda", dtype=torch.bfloat16)
        dout = torch.randn(seq_len, num_head, head_dim, device="cuda", dtype=torch.bfloat16)
        lse = torch.randn(seq_len, num_head, device="cuda", dtype=torch.float32)
        topk_idxs = torch.arange(seq_len, device="cuda", dtype=torch.int32)[:, None].expand(seq_len, topk).contiguous()

        workspace_bytes = 4 * seq_len * head_dim * 4  # 最低 4 个分片
        monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (1024, 1024))
        monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device: workspace_bytes)
        monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device: 0)

        cudnn_dsa_det.flash_attn_bwd_sm90_multilaunch(q, kv, out, dout, lse, topk_idxs)

    @pytest.mark.skipif(not _flash_mla_cudnn_available(), reason="requires FlashMLA + cuDNN DSA runtimes")
    def test_deterministic_multilaunch_shrinks_chunk_to_fit_workspace(self, monkeypatch):
        # 空闲显存只够 4 个分片时，driver 必须把每次 launch 的 query 数自动收缩到
        # 4（launch 次数等比增多）而不是直接报错；收缩后两次运行仍须逐位一致，
        # 且 dq 与正常分片数逐位相同、dkv 数值一致（仅归约分组不同，容差对齐参考测试）。
        from xtuner.v1.ops.sparse_mla import _cudnn_dsa_det as cudnn_dsa_det

        seq_len, num_head, head_dim, topk = 256, 64, 512, 64
        q = torch.randn(seq_len, num_head, head_dim, device="cuda", dtype=torch.bfloat16)
        kv = torch.randn(seq_len, head_dim, device="cuda", dtype=torch.bfloat16)
        out = torch.randn(seq_len, num_head, head_dim, device="cuda", dtype=torch.bfloat16)
        dout = torch.randn(seq_len, num_head, head_dim, device="cuda", dtype=torch.bfloat16)
        lse = torch.randn(seq_len, num_head, device="cuda", dtype=torch.float32)
        topk_idxs = torch.randint(0, seq_len, (seq_len, topk), device="cuda", dtype=torch.int32)

        dq_ref, dkv_ref = cudnn_dsa_det.flash_attn_bwd_sm90_multilaunch(q, kv, out, dout, lse, topk_idxs)

        # 每片 4*256(round64(seq_len))*512 = 0.5 MiB；2.5 MiB 空闲的 80% 预算只够 4 片，
        # 默认 n_splits=128 会按 4 的倍数收缩到 4（2 个 launch 变成 64 个）。
        free_bytes = 5 * 1024**2 // 2
        monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (free_bytes, free_bytes))
        monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device: 0)
        monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device: 0)

        dq1, dkv1 = cudnn_dsa_det.flash_attn_bwd_sm90_multilaunch(q, kv, out, dout, lse, topk_idxs)
        dq2, dkv2 = cudnn_dsa_det.flash_attn_bwd_sm90_multilaunch(q, kv, out, dout, lse, topk_idxs)

        assert torch.equal(dq1, dq2)
        assert torch.equal(dkv1, dkv2)
        assert torch.equal(dq1, dq_ref)  # dq 路径与分片几何无关
        assert torch.allclose(dkv1, dkv_ref, rtol=1e-2, atol=1e-2)

    @pytest.mark.skipif(not _flash_mla_cudnn_available(), reason="requires FlashMLA + cuDNN DSA runtimes")
    def test_deterministic_multilaunch_uses_four_aligned_splits(self, monkeypatch):
        # 最小 4 分片的第二个 launch 从 query 4 开始，topk_length 偏移 16 字节，无需 clone 即可对齐。
        from xtuner.v1.ops.sparse_mla import _cudnn_dsa_det as cudnn_dsa_det

        seq_len, num_head, head_dim, topk = 8, 64, 512, 64
        q = torch.randn(seq_len, num_head, head_dim, device="cuda", dtype=torch.bfloat16)
        kv = torch.randn(seq_len, head_dim, device="cuda", dtype=torch.bfloat16)
        out = torch.randn(seq_len, num_head, head_dim, device="cuda", dtype=torch.bfloat16)
        dout = torch.randn(seq_len, num_head, head_dim, device="cuda", dtype=torch.bfloat16)
        lse = torch.randn(seq_len, num_head, device="cuda", dtype=torch.float32)
        topk_idxs = torch.arange(seq_len, device="cuda", dtype=torch.int32)[:, None].expand(seq_len, topk).contiguous()
        topk_length = torch.full((seq_len,), topk, device="cuda", dtype=torch.int32)

        free_bytes = 4 * 64 * head_dim * 5
        monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (free_bytes, free_bytes))
        monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device: 0)
        monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device: 0)

        dq1, dkv1 = cudnn_dsa_det.flash_attn_bwd_sm90_multilaunch(
            q, kv, out, dout, lse, topk_idxs, topk_length, chunk=6
        )
        dq2, dkv2 = cudnn_dsa_det.flash_attn_bwd_sm90_multilaunch(
            q, kv, out, dout, lse, topk_idxs, topk_length, chunk=6
        )

        assert torch.equal(dq1, dq2)
        assert torch.equal(dkv1, dkv2)

    @pytest.mark.skipif(not _flash_mla_cudnn_available(), reason="requires FlashMLA + cuDNN DSA runtimes")
    def test_deterministic_backward_matches_torch_reference(self, deterministic_mode):
        # 参考反向只是换累加方式，数值语义必须保持与 torch 参考一致（容差同主测试）。
        q0, kv0, indices = _nope_sparse_mla_inputs()
        scaling = 1 / (q0.shape[-1] ** 0.5)
        q_ref = q0.detach().clone().requires_grad_()
        kv_ref = kv0.detach().clone().requires_grad_()
        expected = sparse_mla(q_ref, kv_ref, indices, scaling=scaling, value_dim=512, backend="torch")
        grad_output = torch.randn_like(expected.raw_output)
        expected.raw_output.backward(grad_output)

        dq, dkv = self._run_backward(q0, kv0, indices, grad_output)

        torch.testing.assert_close(dq, q_ref.grad, atol=BF16_ATOL, rtol=BF16_RTOL)
        torch.testing.assert_close(dkv, kv_ref.grad, atol=DKV_ATOL, rtol=DKV_RTOL)
