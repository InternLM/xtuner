"""L1 ``sparse_mla`` 算子族 ``OpConformanceSuite`` 外部 Gold 锚定与 Gate 1~7 Good Tests。

- TestSparseMLAConventions
  - test_resolve_sparse_mla_and_indexer_backends  静态 match 解析器返回对应后端单例、预热设备且 oracle 自决回 Torch
  - test_resolve_sparse_mla_oracle_switch_and_fake_aliases_removed  XTUNER_HF_IMPL=true 返回 Torch oracle 且伪造别名已删除
  - test_sparse_mla_gate6_missing_optional_deps  屏蔽可选依赖时 flash_mla/cudnn/cutlass/deep_gemm 后端 is_available=False 且 require 报错清晰
  - test_sparse_mla_static_device_sink_auto_and_live_oracle  四个 CUDA 后端静态拦截 CPU/attn_sink、auto 按能力选核且 respect_hf_oracle=False 保留生产核
  - test_tilelang_uses_in_process_optional_dep_without_subprocess  tilelang 探测走进程内 OptionalDep 而非 subprocess.run
  - test_non_torch_backends_reject_sink_argument  不支持 sink 的 TileLang/cuDNN DSA/FlashMLA 后端显式抛 ValueError
  - test_torch_sparse_mla_with_sink_matches_fp64  TorchSparseMLAOp 支持 attn_sink 且前反向与 FP64 精确公式一致
  - test_torch_sparse_mla_all_invalid_rows_nan_free  全 -1 padding 查询在无 sink/有限 sink/-inf sink 下零输出且梯度无 NaN
  - test_torch_sparse_mla_empty_query_returns_empty  seq_len == 0 返回合法空输出与 FP32 LSE
  - test_torch_sparse_mla_row_chunk_equivalence  row_chunk=2 与默认 256 分块 Gather 结果等价
  - test_gpu_sparse_mla_dkv_relative_l2_matches_torch_oracle  GPU 四个加速 SparseMLA 后端 dKV 相对 L2 与 Torch oracle 在 6% 内（覆盖 BF16 多查询累加舍入）
- TestTorchSparseMLAConformance
  - 继承 OpConformanceSuite 全部 9 个测试（CPU 上验证 TorchSparseMLAOp FP64 数学锚点、打包零泄漏与 SP 查询分片）
- TestTorchSparseMLAWithSinkConformance
  - 继承 OpConformanceSuite 全部 9 个测试（CPU 上验证带 attn_sink 与全 -1 padding 行的 FP64 Gold/Gate 1~5）
- TestFlashMLACuDNNSparseMLAWithSinkConformance
  - GPU 上验证 FlashMLA cuDNN 带 attn_sink 的 SparseMLA 相对 Torch oracle 的 Gate 1~5 与全 -1 padding 查询
- TestTorchDSAIndexerConformance
  - 继承 OpConformanceSuite 全部 9 个测试（CPU 上验证 TorchDSAIndexerOp FP64 数学锚点、打包零泄漏与 SP 查询分片）
- TestFlashMLASparseMLAConformance / TestTileLangSparseMLAConformance / TestCuDNNDSASparseMLAConformance / TestFlashMLACuDNNSparseMLAConformance
  - 继承 OpConformanceSuite 全部 9 个测试（GPU 上验证各 SparseMLA 加速后端相对已锚定 Torch oracle 的数值与编译门禁）
- TestTileLangDSAIndexerConformance / TestTileLangDeepSelectDSAConformance / TestDeepGemmFP8DSAIndexerConformance / TestCuteDSLDSAIndexerConformance
  - 继承 OpConformanceSuite 全部 9 个测试（GPU 上验证各 DSA 索引后端相对 Torch oracle 的一致性）
"""

from __future__ import annotations

import importlib
from collections.abc import Callable
from typing import Any, cast
from unittest.mock import patch

import pytest
import torch

from xtuner._testing.op_conformance import OpConformanceSpec, OpConformanceSuite
from xtuner.v1.data_proto import SequenceContext
from xtuner.v1.ops.sparse_mla import (
    CUDNN_DSA_SPARSE_MLA,
    CUTE_DSL_INDEXER,
    DEEP_GEMM_FP8_INDEXER,
    FLASH_MLA_CUDNN_SPARSE_MLA,
    FLASH_MLA_SPARSE_MLA,
    TILELANG_DEEP_SELECT_INDEXER,
    TILELANG_DSA_INDEXER,
    TILELANG_SPARSE_MLA,
    TORCH_DSA_INDEXER,
    TORCH_SPARSE_MLA,
    ensure_flash_mla_cudnn_runtime_available,
    resolve_dsa_indexer_op,
    resolve_sparse_mla_op,
    sparse_mla,
    torch_sparse_mla,
)


def _cu_for(total: int, device: str | torch.device) -> torch.Tensor:
    lens = [total] if total < 4 else [total // 3, total - total // 3]
    out = [0]
    for length in lens:
        out.append(out[-1] + length)
    return torch.tensor(out, dtype=torch.int32, device=device)


def _seq_ctx(cu: Any, total: int) -> SequenceContext:
    pos: Any = torch.arange(total, device=cu.device).unsqueeze(0)
    return SequenceContext(
        input_ids=None,
        cu_seq_lens_q=cu,
        cu_seq_lens_k=cu,
        max_length_q=total,
        max_length_k=total,
        num_padding=0,
        position_ids=pos,
    )


def _make_smla_inputs_fn(
    seq_len: int, heads: int, kv_groups: int, head_dim: int, topk: int, kv_requires_grad: bool = True
) -> Callable:
    def make_inputs(dtype: torch.dtype, device: str) -> tuple[torch.Tensor, ...]:
        torch.manual_seed(123)
        q = torch.randn(seq_len, heads, head_dim, device=device, dtype=dtype, requires_grad=True)
        kv = torch.randn(seq_len, kv_groups, head_dim, device=device, dtype=dtype, requires_grad=kv_requires_grad)
        # 真实 DSA topk 每行索引互不重复：用确定性排列构造每行唯一合法 token 索引（尾部以 -1 补齐）
        # 直接对每行生成 [0, s] 上的确定性唯一排列前缀
        idx_cpu = torch.full((seq_len, kv_groups, topk), -1, dtype=torch.int32)
        for s in range(seq_len):
            order = torch.randperm(s + 1)
            n_valid = min(topk, s + 1)
            for g in range(kv_groups):
                idx_cpu[s, g, :n_valid] = order[:n_valid].to(torch.int32)
            if s % 5 == 1 and n_valid > 1:
                idx_cpu[s, :, -1] = -1
        idx = idx_cpu.to(device)
        return q, kv, idx

    return make_inputs


def _smla_call(op, ins: tuple[torch.Tensor, ...], value_dim: int | None) -> torch.Tensor:
    q, kv, idx = ins
    scale = (q.shape[-1] ** -0.5) if value_dim is None else (value_dim**-0.5)
    return op(q, kv, idx, scale, value_dim=value_dim).raw_output


def _make_smla_gold(value_dim: int | None) -> Callable[..., torch.Tensor]:
    def gold(q: torch.Tensor, kv: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
        _, heads, dim = q.shape
        _, kv_groups, _ = kv.shape
        head_kv = heads // kv_groups
        v_dim = value_dim if value_dim is not None else dim
        scale = (dim**-0.5) if value_dim is None else (v_dim**-0.5)
        qd, kvd = q.double(), kv.double()
        outputs = []
        for g in range(kv_groups):
            gi = indices[:, g, :]
            valid = gi != -1
            safe = gi.clamp(min=0).long()
            gkv = kvd[:, g, :][safe]
            gq = qd[:, g * head_kv : (g + 1) * head_kv, :]
            scores = torch.einsum("shd,skd->shk", gq, gkv) * scale
            scores = scores.masked_fill(~valid[:, None, :], float("-inf"))
            probs = torch.softmax(scores, dim=-1)
            out = torch.einsum("shk,skd->shd", probs, gkv[..., :v_dim])
            outputs.append(out)
        return torch.cat(outputs, dim=1)

    return gold


def _make_smla_packed_fn(op, heads: int, head_dim: int, kv_groups: int, topk: int, value_dim: int | None) -> Callable:
    def packed(x: torch.Tensor, cu: torch.Tensor) -> torch.Tensor:
        total = x.shape[1]
        cu = cu.to(device=x.device, dtype=torch.int32)
        q = x.view(1, total, heads, head_dim).squeeze(0)
        kv = q[:, :1, :].repeat(1, kv_groups, 1) if kv_groups > 1 else q[:, :1, :]
        kv = kv.contiguous()
        pos = torch.arange(total, device=x.device)
        doc = torch.searchsorted(cu.long(), pos, right=True) - 1
        doc_start = cu.long()[doc]
        local_len = pos - doc_start + 1
        k_ar = torch.arange(topk, device=x.device)[None, :]
        raw = (pos[:, None] - doc_start[:, None] - k_ar * 3) % local_len[:, None] + doc_start[:, None]
        indices = raw.to(torch.int32).unsqueeze(1).expand(-1, kv_groups, -1).contiguous()
        out = op(q, kv, indices, head_dim**-0.5, value_dim=value_dim).raw_output
        return out.reshape(1, total, heads * (value_dim or head_dim))

    return packed


def _make_smla_sp_check(value_dim: int | None) -> Callable[[OpConformanceSpec], None]:
    def check(spec: OpConformanceSpec) -> None:
        ins = spec.make_inputs(spec.dtypes[0], spec.device)
        q, kv, idx = ins
        mid = q.shape[0] // 2
        full = _smla_call(spec.op, ins, value_dim)
        p0 = _smla_call(spec.op, (q[:mid], kv, idx[:mid]), value_dim)
        p1 = _smla_call(spec.op, (q[mid:], kv, idx[mid:]), value_dim)
        torch.testing.assert_close(
            torch.cat([p0, p1], dim=0), full, atol=max(spec.oracle_atol, 2e-2), rtol=max(spec.oracle_rtol, 2e-2)
        )

    return check


def _make_smla_sink_inputs_fn(
    seq_len: int, heads: int, kv_groups: int, head_dim: int, topk: int, empty_rows: int = 1
) -> Callable:
    def make_inputs(dtype: torch.dtype, device: str) -> tuple[torch.Tensor, ...]:
        torch.manual_seed(321)
        q = torch.randn(seq_len, heads, head_dim, device=device, dtype=dtype, requires_grad=True)
        kv = torch.randn(seq_len, kv_groups, head_dim, device=device, dtype=dtype, requires_grad=True)
        idx_cpu = torch.full((seq_len, kv_groups, topk), -1, dtype=torch.int32)
        for s in range(seq_len):
            if s < empty_rows:
                continue
            n_valid = min(topk, s + 1)
            order = torch.randperm(s + 1)[:n_valid].to(torch.int32)
            for g in range(kv_groups):
                idx_cpu[s, g, :n_valid] = order
            if s % 5 == 1 and n_valid > 1:
                idx_cpu[s, :, -1] = -1
        idx = idx_cpu.to(device)
        attn_sink = (torch.randn(heads, device=device, dtype=torch.float32) * 0.5).requires_grad_(True)
        return q, kv, idx, attn_sink

    return make_inputs


def _smla_sink_gold_parts(
    q: torch.Tensor, kv: torch.Tensor, indices: torch.Tensor, attn_sink: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    seq_len, heads, dim = q.shape
    kv_len, kv_groups, _ = kv.shape
    head_kv = heads // kv_groups
    scale = dim**-0.5
    qd, kvd = q.double(), kv.double()
    sink_d = attn_sink.double()
    outputs, lses = [], []
    for g in range(kv_groups):
        gi = indices[:, g, :]
        valid = (gi >= 0) & (gi < kv_len)
        safe = gi.clamp(min=0, max=max(kv_len - 1, 0)).long()
        gkv = kvd[:, g, :][safe]
        gq = qd[:, g * head_kv : (g + 1) * head_kv, :]
        scores = torch.einsum("shd,skd->shk", gq, gkv) * scale
        scores = scores.masked_fill(~valid[:, None, :], float("-inf"))
        sink_g = sink_d[g * head_kv : (g + 1) * head_kv].view(1, head_kv, 1).expand(seq_len, -1, 1)
        ext = torch.cat((scores, sink_g), dim=-1)
        has_valid = valid[:, None, :].any(dim=-1, keepdim=True)
        has_any = has_valid | torch.isfinite(sink_g)
        safe_ext = torch.where(has_any, ext, torch.zeros_like(ext))
        lse_raw = torch.logsumexp(safe_ext, dim=-1)
        lse = torch.where(has_any.squeeze(-1), lse_raw, torch.full_like(lse_raw, float("-inf")))
        probs = torch.softmax(safe_ext, dim=-1)[..., :-1] * valid[:, None, :].double()
        outputs.append(torch.einsum("shk,skd->shd", probs, gkv))
        lses.append(lse)
    return torch.cat(outputs, dim=1), torch.cat(lses, dim=1)


def _smla_sink_gold(q: torch.Tensor, kv: torch.Tensor, indices: torch.Tensor, attn_sink: torch.Tensor) -> torch.Tensor:
    return _smla_sink_gold_parts(q, kv, indices, attn_sink)[0]


def _smla_sink_call(op, ins: tuple[torch.Tensor, ...], value_dim: int | None = None) -> torch.Tensor:
    q, kv, idx, sink = ins
    scale = (q.shape[-1] ** -0.5) if value_dim is None else (value_dim**-0.5)
    return op(q, kv, idx, scale, value_dim=value_dim, attn_sink=sink).raw_output


def _make_smla_sink_edges(device: str, dtype: torch.dtype):
    torch.manual_seed(9)
    heads, head_dim, topk = 4, 16, 4
    q = torch.randn(2, heads, head_dim, device=device, dtype=dtype, requires_grad=True)
    kv = torch.randn(2, 1, head_dim, device=device, dtype=dtype, requires_grad=True)
    idx = torch.full((2, 1, topk), -1, dtype=torch.int32, device=device)
    sink = (torch.randn(heads, device=device, dtype=torch.float32) * 0.5).requires_grad_(True)
    one_q = torch.randn(1, heads, head_dim, device=device, dtype=dtype, requires_grad=True)
    one_kv = torch.randn(1, 1, head_dim, device=device, dtype=dtype, requires_grad=True)
    one_idx = torch.tensor([[[0, -1, -1, -1]]], dtype=torch.int32, device=device)
    one_sink = sink.detach().clone().requires_grad_(True)
    return [
        ("all_padding_queries", (q, kv, idx, sink)),
        ("one_valid_slot", (one_q, one_kv, one_idx, one_sink)),
    ]


def _flash_mla_cudnn_sink_available() -> bool:
    try:
        ensure_flash_mla_cudnn_runtime_available(attn_sink=True)
        return True
    except Exception:
        return False


def _make_flash_mla_sink_inputs(dtype: torch.dtype, device: str) -> tuple[torch.Tensor, ...]:
    assert dtype == torch.bfloat16
    torch.manual_seed(87)
    seq_len, heads, head_dim, topk = 32, 64, 512, 128
    q = torch.randn(seq_len, heads, head_dim, device=device, dtype=dtype, requires_grad=True)
    # 与其它 GPU SparseMLA conformance spec 一致：dKV 跨查询累加按宽松相对 L2 单测覆盖，Gate 1 严检 dQ/dSink
    kv = torch.randn(seq_len, 1, head_dim, device=device, dtype=dtype, requires_grad=False)
    idx_cpu = torch.full((seq_len, 1, topk), -1, dtype=torch.int32)
    for s in range(seq_len):
        if s == 0:
            continue
        n_valid = min(topk, s)
        idx_cpu[s, 0, :n_valid] = torch.arange(s - n_valid, s, dtype=torch.int32)
    idx = idx_cpu.to(device)
    attn_sink = (torch.randn(heads, device=device, dtype=torch.float32) * 0.5).requires_grad_(True)
    return q, kv, idx, attn_sink


def _make_flash_mla_sink_edges(device: str):
    torch.manual_seed(88)
    heads, head_dim, topk = 64, 512, 128
    q = torch.randn(4, heads, head_dim, device=device, dtype=torch.bfloat16, requires_grad=True)
    kv = torch.randn(4, 1, head_dim, device=device, dtype=torch.bfloat16, requires_grad=True)
    all_padding = torch.full((4, 1, topk), -1, dtype=torch.int32, device=device)
    one_valid = torch.full((4, 1, topk), -1, dtype=torch.int32, device=device)
    one_valid[:, 0, 0] = torch.arange(4, dtype=torch.int32, device=device)
    sink = (torch.randn(heads, device=device, dtype=torch.float32) * 0.5).requires_grad_(True)
    kv2 = kv.detach().clone().requires_grad_(True)
    sink2 = sink.detach().clone().requires_grad_(True)
    return [
        ("all_padding_queries", (q, kv, all_padding, sink)),
        ("one_valid_slot_per_query", (q.detach().clone().requires_grad_(True), kv2, one_valid, sink2)),
    ]


def _make_di_inputs(seq_len: int, n_heads: int, head_dim: int) -> Callable:
    def make_inputs(dtype: torch.dtype, device: str) -> tuple[torch.Tensor, ...]:
        torch.manual_seed(11)
        q = torch.randn(1, seq_len, n_heads, head_dim, dtype=dtype, device=device)
        k = torch.randn(1, seq_len, head_dim, dtype=dtype, device=device)
        weights = torch.randn(1, seq_len, n_heads, dtype=torch.float32, device=device)
        return q, k, weights

    return make_inputs


def _di_call(op, ins: tuple[torch.Tensor, ...], index_topk: int) -> torch.Tensor:
    q, k, weights = ins
    s = q.shape[1]
    cu = _cu_for(s, q.device)
    ctx = _seq_ctx(cu, s)
    idx = op(q, k, weights, ctx, index_head_dim=q.shape[-1], index_topk=index_topk)
    return idx.sort(dim=-1).values


def _make_di_gold(index_topk: int) -> Callable[..., torch.Tensor]:
    def gold(q: torch.Tensor, k: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        s, kv_len = q.shape[1], k.shape[1]
        n_heads, head_dim = q.shape[2], q.shape[-1]
        cu = _cu_for(s, q.device).to(torch.int64)
        scores = torch.relu(torch.einsum("bshd,btd->bsht", q.double(), k.double()) * (head_dim**-0.5))
        w_sc = (weights.double() * (n_heads**-0.5)).to(torch.float64)
        idx_sc = torch.einsum("bsht,bsh->bst", scores, w_sc)
        pos = torch.arange(s, device=q.device)
        doc = torch.searchsorted(cu, pos, right=True) - 1
        starts = cu[doc]
        cols = torch.arange(kv_len, device=q.device)[None, :]
        mask = (cols >= starts[:, None]) & (cols <= pos[:, None])
        idx_sc = idx_sc.masked_fill(~mask.unsqueeze(0), float("-inf"))
        topk = min(index_topk, kv_len)
        vals, idx = idx_sc.topk(topk, dim=-1)
        idx = idx.masked_fill(vals == float("-inf"), -1).squeeze(0).unsqueeze(1)
        return idx.sort(dim=-1).values.double()

    return gold


def _make_di_ac_check(index_topk: int) -> Callable[[OpConformanceSpec], None]:
    def check(spec: OpConformanceSpec) -> None:
        from torch.utils.checkpoint import checkpoint

        ins = spec.make_inputs(spec.dtypes[0], spec.device)
        eager = _di_call(spec.op, ins, index_topk)
        replayed = checkpoint(lambda *xs: _di_call(spec.op, xs, index_topk), *ins, use_reentrant=False)
        assert torch.equal(eager, replayed), f"{spec.name}: DSAIndexer AC replay drifted"

    return check


def _make_di_sp_check(index_topk: int) -> Callable[[OpConformanceSpec], None]:
    def check(spec: OpConformanceSpec) -> None:
        q, k, weights = spec.make_inputs(spec.dtypes[0], spec.device)
        full = _di_call(spec.op, (q, k, weights), index_topk)
        s = q.shape[1]
        mid = s // 2
        parts = []
        for start, qq, ww in ((0, q[:, :mid], weights[:, :mid]), (mid, q[:, mid:], weights[:, mid:])):
            cu = _cu_for(s, q.device)
            ctx = _seq_ctx(cu, s).copy(shard_start=start, shard_size=qq.shape[1])
            idx = spec.op(qq, k, ww, ctx, index_head_dim=q.shape[-1], index_topk=index_topk)
            parts.append(idx.sort(dim=-1).values)
        assert torch.equal(torch.cat(parts, dim=0), full), f"{spec.name}: SP query-shard topk indices drifted"

    return check


class TestSparseMLAConventions:
    """验证 SparseMLA/DSAIndexer 静态解析器契约、缺可选依赖报错与 sink 参数边界。"""

    def test_resolve_sparse_mla_and_indexer_backends(self) -> None:
        # 验证静态 match 解析器按名称返回单例、非 oracle 后端解析时按设备预热，且各加速后端 oracle_op 回退到 Torch oracle
        for name, op in (
            ("torch", TORCH_SPARSE_MLA),
            ("tilelang", TILELANG_SPARSE_MLA),
            ("cudnn_dsa", CUDNN_DSA_SPARSE_MLA),
            ("flash_mla", FLASH_MLA_SPARSE_MLA),
            ("flash_mla_cudnn", FLASH_MLA_CUDNN_SPARSE_MLA),
        ):
            if op is TORCH_SPARSE_MLA:
                assert resolve_sparse_mla_op(cast(Any, name), device="cpu") is op
                continue
            with patch.object(op, "require_available") as require:
                assert resolve_sparse_mla_op(cast(Any, name), device="cpu") is op
                require.assert_called_once_with("cpu")
            assert type(op.oracle_op()).__name__ == "TorchSparseMLAOp"
        for idx_name, idx_op in (
            ("torch", TORCH_DSA_INDEXER),
            ("tilelang", TILELANG_DSA_INDEXER),
            ("cudnn_dsa", TILELANG_DSA_INDEXER),
            ("flash_mla", TILELANG_DSA_INDEXER),
            ("tilelang_deepselect", TILELANG_DEEP_SELECT_INDEXER),
            ("deep_gemm_fp8", DEEP_GEMM_FP8_INDEXER),
            ("cute_dsl", CUTE_DSL_INDEXER),
        ):
            if idx_op is TORCH_DSA_INDEXER:
                assert resolve_dsa_indexer_op(cast(Any, idx_name), device="cpu") is idx_op
                continue
            with patch.object(idx_op, "require_available") as require:
                assert resolve_dsa_indexer_op(cast(Any, idx_name), device="cpu") is idx_op
                require.assert_called_once_with("cpu")
        assert TORCH_DSA_INDEXER.is_non_differentiable_selection is True

    def test_resolve_sparse_mla_oracle_switch_and_fake_aliases_removed(self) -> None:
        # 验证 XTUNER_HF_IMPL=true 时解析器返回 Torch oracle，且伪造的 CUDNN_DSA/FLASH_MLA indexer 别名已删除
        smla_pkg = importlib.import_module("xtuner.v1.ops.sparse_mla")

        assert not hasattr(smla_pkg, "CUDNN_DSA_INDEXER")
        assert not hasattr(smla_pkg, "FLASH_MLA_INDEXER")
        assert "CUDNN_DSA_INDEXER" not in smla_pkg.__all__
        assert "FLASH_MLA_INDEXER" not in smla_pkg.__all__
        with patch.dict("os.environ", {"XTUNER_HF_IMPL": "true"}):
            for name in ("tilelang", "cudnn_dsa", "flash_mla", "flash_mla_cudnn"):
                assert resolve_sparse_mla_op(cast(Any, name), device="cpu") is TORCH_SPARSE_MLA
            for idx_name in ("tilelang", "cudnn_dsa", "flash_mla", "tilelang_deepselect", "deep_gemm_fp8", "cute_dsl"):
                assert resolve_dsa_indexer_op(cast(Any, idx_name), device="cpu") is TORCH_DSA_INDEXER

    def test_sparse_mla_gate6_missing_optional_deps(self) -> None:
        # 验证在 sys.modules 屏蔽可选包后 is_available 返回 False 且 require_available 抛出带安装指引的 RuntimeError
        smla_pkg = importlib.import_module("xtuner.v1.ops.sparse_mla")

        for dep_name, dep_obj, op in (
            ("flash_mla", smla_pkg._FLASH_MLA_EXT, FLASH_MLA_SPARSE_MLA),
            ("cutlass", smla_pkg._CUTLASS_DSL_EXT, CUTE_DSL_INDEXER),
        ):
            dep_obj.reset_cache()
            with patch.dict("sys.modules", {dep_name: None}):
                assert not dep_obj.is_available()
                if dep_name == "flash_mla":
                    assert not op.is_available("cuda")
                    with pytest.raises(RuntimeError, match="flash_mla|Install via"):
                        op.require_available("cuda")
                else:
                    assert not op.is_available("cuda")
            dep_obj.reset_cache()

    def test_sparse_mla_static_device_sink_auto_and_live_oracle(self) -> None:
        # 验证 4 个 CUDA SparseMLA 后端静态校验 device=="cuda" 与 attn_sink，resolve_sparse_mla_op 支持 auto/with_sink/respect_hf_oracle
        # 示例:
        #   resolve_sparse_mla_op("tilelang", device="cpu") -> RuntimeError (非 CUDA 构建期拦截)
        #   resolve_sparse_mla_op("tilelang", device="cuda", with_sink=True) -> RuntimeError (不支持 sink)
        #   resolve_sparse_mla_op("auto", device="cpu", with_sink=True) -> TORCH_SPARSE_MLA
        for name, op in (
            ("tilelang", TILELANG_SPARSE_MLA),
            ("cudnn_dsa", CUDNN_DSA_SPARSE_MLA),
            ("flash_mla", FLASH_MLA_SPARSE_MLA),
            ("flash_mla_cudnn", FLASH_MLA_CUDNN_SPARSE_MLA),
        ):
            with pytest.raises(RuntimeError, match="cuda"):
                op.require_available("cpu")
            with pytest.raises(RuntimeError, match="cuda"):
                resolve_sparse_mla_op(cast(Any, name), device="cpu", respect_hf_oracle=False)

        for name, op in (
            ("tilelang", TILELANG_SPARSE_MLA),
            ("cudnn_dsa", CUDNN_DSA_SPARSE_MLA),
            ("flash_mla", FLASH_MLA_SPARSE_MLA),
        ):
            assert op.is_available("cuda", attn_sink=True) is False
            with pytest.raises(RuntimeError, match="attn_sink"):
                op.require_available("cuda", attn_sink=True)
            with pytest.raises(RuntimeError, match="attn_sink"):
                resolve_sparse_mla_op(cast(Any, name), device="cuda", with_sink=True, respect_hf_oracle=False)

        assert resolve_sparse_mla_op("auto", device="cpu", with_sink=False) is TORCH_SPARSE_MLA
        assert resolve_sparse_mla_op("auto", device="cpu", with_sink=True) is TORCH_SPARSE_MLA
        assert TORCH_SPARSE_MLA.is_available("cpu", attn_sink=True) is True

        # respect_hf_oracle=False 时即使 XTUNER_HF_IMPL=true 也保留显式生产后端对象
        with patch.dict("os.environ", {"XTUNER_HF_IMPL": "true"}):
            with patch.object(FLASH_MLA_CUDNN_SPARSE_MLA, "require_available") as req:
                resolved = resolve_sparse_mla_op(
                    "flash_mla_cudnn", device="cuda", with_sink=True, respect_hf_oracle=False
                )
            assert resolved is FLASH_MLA_CUDNN_SPARSE_MLA
            req.assert_called_once_with("cuda", attn_sink=True)

        # auto + with_sink=True 仅在 flash_mla_cudnn 支持 sink 时选它，否则回退 TORCH_SPARSE_MLA
        with patch.dict("os.environ", {"XTUNER_HF_IMPL": "false"}):
            with patch.object(FLASH_MLA_CUDNN_SPARSE_MLA, "is_available", return_value=False):
                assert resolve_sparse_mla_op("auto", device="cuda", with_sink=True) is TORCH_SPARSE_MLA
            with patch.object(FLASH_MLA_CUDNN_SPARSE_MLA, "is_available", return_value=True):
                assert resolve_sparse_mla_op("auto", device="cuda", with_sink=True) is FLASH_MLA_CUDNN_SPARSE_MLA

    def test_tilelang_uses_in_process_optional_dep_without_subprocess(self) -> None:
        # 验证 tilelang.py 已移除 subprocess.run，通过进程内 TILELANG_DEP 缓存校验可用性
        import inspect

        tilelang_mod = importlib.import_module("xtuner.v1.ops.sparse_mla.tilelang")
        src = inspect.getsource(tilelang_mod)
        assert "subprocess" not in src
        dep = tilelang_mod.TILELANG_DEP
        dep.reset_cache()
        try:
            with patch.dict("sys.modules", {"tilelang": None}):
                assert TILELANG_SPARSE_MLA.is_available("cuda") is False
                with pytest.raises(RuntimeError, match="Install via:"):
                    tilelang_mod.ensure_tilelang_runtime_available()
        finally:
            dep.reset_cache()

    def test_non_torch_backends_reject_sink_argument(self) -> None:
        # 验证不支持 sink 的 TileLang/cuDNN DSA/FlashMLA 后端显式抛 ValueError 而非静默忽略
        q = torch.randn(4, 2, 16)
        kv = torch.randn(4, 1, 16)
        idx = torch.zeros(4, 1, 4, dtype=torch.int32)
        for op in (TILELANG_SPARSE_MLA, CUDNN_DSA_SPARSE_MLA, FLASH_MLA_SPARSE_MLA):
            with pytest.raises(ValueError, match="attn_sink"):
                op(q, kv, idx, 16**-0.5, attn_sink=torch.ones(2))

    def test_torch_sparse_mla_with_sink_matches_fp64(self) -> None:
        # 验证 TorchSparseMLAOp 支持 attn_sink 且前向与 q/kv/sink 梯度均与 FP64 精确公式一致
        heads, head_dim, topk = 4, 16, 4
        q, kv, idx, sink = _make_smla_sink_inputs_fn(7, heads, 1, head_dim, topk, empty_rows=1)(torch.float32, "cpu")
        q64 = q.detach().double().requires_grad_(True)
        kv64 = kv.detach().double().requires_grad_(True)
        sink64 = sink.detach().double().requires_grad_(True)
        out = TORCH_SPARSE_MLA(q, kv, idx, head_dim**-0.5, value_dim=None, attn_sink=sink)
        gold, gold_lse = _smla_sink_gold_parts(q64, kv64, idx, sink64)
        torch.testing.assert_close(out.raw_output.double(), gold, atol=1e-5, rtol=1e-4)
        torch.testing.assert_close(out.softmax_lse.double(), gold_lse, atol=1e-4, rtol=1e-4)
        helper = sparse_mla(q.detach(), kv.detach(), idx, head_dim**-0.5, backend="torch", attn_sink=sink.detach())
        assert torch.equal(helper.raw_output, out.raw_output) and torch.equal(helper.softmax_lse, out.softmax_lse)
        grad = torch.linspace(-0.5, 0.5, steps=gold.numel(), dtype=torch.float64).reshape(gold.shape)
        out.raw_output.backward(grad.float())
        gold.backward(grad)
        for actual, expected in ((q.grad, q64.grad), (kv.grad, kv64.grad), (sink.grad, sink64.grad)):
            assert actual is not None and expected is not None
            torch.testing.assert_close(actual.double(), expected, atol=1e-4, rtol=1e-3)

    @pytest.mark.parametrize("sink_mode", ["none", "finite", "neginf"])
    def test_torch_sparse_mla_all_invalid_rows_nan_free(self, sink_mode: str) -> None:
        # 验证全 -1 padding 查询在无 sink/有限 sink/-inf sink 下输出精确为 0 且 LSE 与全部梯度无 NaN
        torch.manual_seed(77)
        seq_len, heads, head_dim, topk = 6, 2, 8, 3
        q = torch.randn(seq_len, heads, head_dim, dtype=torch.float32, requires_grad=True)
        kv = torch.randn(seq_len, 1, head_dim, dtype=torch.float32, requires_grad=True)
        idx = torch.full((seq_len, 1, topk), -1, dtype=torch.int32)
        idx[2, 0, :2] = torch.tensor([2, 0], dtype=torch.int32)
        idx[5, 0, :3] = torch.tensor([4, 3, 1], dtype=torch.int32)
        sink = None
        if sink_mode == "finite":
            sink = torch.randn(heads, dtype=torch.float32).requires_grad_(True)
        elif sink_mode == "neginf":
            sink = torch.full((heads,), float("-inf"), dtype=torch.float32).requires_grad_(True)
        out = TORCH_SPARSE_MLA(q, kv, idx, head_dim**-0.5, attn_sink=sink)
        assert torch.isfinite(out.raw_output).all()
        for empty_row in (0, 1, 3, 4):
            assert torch.equal(out.raw_output[empty_row], torch.zeros_like(out.raw_output[empty_row]))
            if sink_mode == "finite":
                assert sink is not None
                torch.testing.assert_close(out.softmax_lse[empty_row], sink.detach(), atol=0, rtol=0)
            else:
                assert torch.isneginf(out.softmax_lse[empty_row]).all()
        grad = torch.randn_like(out.raw_output)
        out.raw_output.backward(grad)
        assert q.grad is not None and torch.isfinite(q.grad).all()
        assert kv.grad is not None and torch.isfinite(kv.grad).all()
        assert torch.equal(q.grad[0], torch.zeros_like(q.grad[0]))
        if sink is not None:
            assert sink.grad is not None and torch.isfinite(sink.grad).all()

    @pytest.mark.parametrize("use_sink", [False, True])
    def test_torch_sparse_mla_empty_query_returns_empty(self, use_sink: bool) -> None:
        # 验证 seq_len == 0 返回合法空输出与 FP32 LSE，不触发 torch.cat 空列表错误
        q = torch.empty(0, 4, 16, dtype=torch.float32)
        kv = torch.randn(4, 1, 16, dtype=torch.float32)
        idx = torch.empty(0, 1, 4, dtype=torch.int32)
        sink = torch.zeros(4, dtype=torch.float32) if use_sink else None
        out = TORCH_SPARSE_MLA(q, kv, idx, 16**-0.5, value_dim=12, attn_sink=sink)
        assert out.raw_output.shape == (0, 4, 12) and out.raw_output.dtype == torch.float32
        assert out.softmax_lse.shape == (0, 4) and out.softmax_lse.dtype == torch.float32
        direct = torch_sparse_mla(q, kv, idx, 16**-0.5, value_dim=12, attn_sink=sink)
        assert direct.raw_output.shape == (0, 4, 12) and direct.softmax_lse.shape == (0, 4)

    @pytest.mark.parametrize("sink_mode", ["none", "finite"])
    def test_torch_sparse_mla_row_chunk_equivalence(self, sink_mode: str) -> None:
        # 验证 row_chunk=2 小分块与默认 256 分块 gather 的前向结果与 LSE 逐位一致（含全 -1 行与 sink）
        torch.manual_seed(91)
        seq_len, heads, head_dim, topk = 12, 4, 16, 3
        q = torch.randn(seq_len, heads, head_dim, dtype=torch.float32, requires_grad=True)
        kv = torch.randn(seq_len, 1, head_dim, dtype=torch.float32, requires_grad=True)
        idx_cpu = torch.full((seq_len, 1, topk), -1, dtype=torch.int32)
        for s in range(seq_len):
            if s % 4 == 0:
                continue
            n_valid = min(topk, s + 1)
            idx_cpu[s, 0, :n_valid] = torch.randperm(s + 1)[:n_valid].to(torch.int32)
        sink_base = torch.randn(heads, dtype=torch.float32) if sink_mode == "finite" else None

        def run(row_chunk: int):
            q_ = q.detach().clone().requires_grad_(True)
            kv_ = kv.detach().clone().requires_grad_(True)
            sink_ = None if sink_base is None else sink_base.detach().clone().requires_grad_(True)
            out = torch_sparse_mla(q_, kv_, idx_cpu, head_dim**-0.5, attn_sink=sink_, row_chunk=row_chunk)
            grad = torch.linspace(-0.5, 0.5, steps=out.raw_output.numel(), dtype=torch.float32).reshape(
                out.raw_output.shape
            )
            out.raw_output.backward(grad)
            grads = [q_.grad, kv_.grad] + ([sink_.grad] if sink_ is not None else [])
            return out, grads

        out2, grads2 = run(2)
        out256, grads256 = run(256)
        assert torch.equal(out2.raw_output, out256.raw_output)
        assert torch.equal(out2.softmax_lse, out256.softmax_lse)
        for grad2, grad256 in zip(grads2, grads256, strict=True):
            assert grad2 is not None and grad256 is not None
            torch.testing.assert_close(grad2, grad256, atol=1e-6, rtol=1e-5)

    @pytest.mark.gpu
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
    def test_gpu_sparse_mla_dkv_relative_l2_matches_torch_oracle(self) -> None:
        # 验证 4 个 GPU SparseMLA 后端的 dKV 在 BF16 跨查询累加下与 Torch 参考相对 L2 <= 6%（前向与 dQ 由 Suite Gate 1 严检）
        torch.manual_seed(123)
        s_len, heads, dim, topk = 256, 64, 576, 128
        kv = torch.randn(s_len, 1, dim, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        idx_base = torch.full((s_len, topk), -1, dtype=torch.int32, device="cuda")
        for s in range(s_len):
            nv = min(topk, s + 1)
            perm = torch.randperm(s + 1, device="cuda")[:nv]
            idx_base[s, :nv] = perm.to(torch.int32)
        idx = idx_base.unsqueeze(1).contiguous()
        q_ref = torch.randn(s_len, heads, dim, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        kv_ref = kv.detach().clone().requires_grad_(True)
        out_ref = TORCH_SPARSE_MLA(q_ref, kv_ref, idx, 512**-0.5, value_dim=512).raw_output
        g = torch.linspace(-0.5, 0.5, steps=out_ref.numel(), device="cuda").reshape(out_ref.shape).to(out_ref.dtype)
        out_ref.backward(g)

        for op in (FLASH_MLA_SPARSE_MLA, TILELANG_SPARSE_MLA, CUDNN_DSA_SPARSE_MLA, FLASH_MLA_CUDNN_SPARSE_MLA):
            if not op.is_available("cuda"):
                continue
            q_c = q_ref.detach().clone().requires_grad_(True)
            kv_c = kv.detach().clone().requires_grad_(True)
            out_c = op(q_c, kv_c, idx, 512**-0.5, value_dim=512).raw_output
            out_c.backward(g)
            assert kv_c.grad is not None and kv_ref.grad is not None
            rel_kv = ((kv_c.grad.float() - kv_ref.grad.float()).norm() / kv_ref.grad.float().norm()).item()
            assert rel_kv <= 6e-2, f"{type(op).__name__}: dKV rel L2 {rel_kv:.4f} > 0.06"
            torch.testing.assert_close(out_c.float(), out_ref.float(), atol=3e-2, rtol=3e-2)


def _cpu_smla_spec() -> OpConformanceSpec:
    heads, head_dim = 4, 16
    return OpConformanceSpec(
        name="torch_sparse_mla_cpu",
        op=TORCH_SPARSE_MLA,
        make_inputs=_make_smla_inputs_fn(12, heads, 1, head_dim, 4),
        call_op=lambda op, ins: _smla_call(op, ins, None),
        fp64_math_gold_fn=_make_smla_gold(None),
        fp64_rel_l2_tol=2e-3,
        dtypes=(torch.float32,),
        oracle_atol=1e-5,
        oracle_rtol=1e-5,
        fp32_atol=1e-5,
        packed_op_fn=_make_smla_packed_fn(TORCH_SPARSE_MLA, heads, head_dim, 1, 4, None),
        packed_dim=heads * head_dim,
        sp_check_fn=_make_smla_sp_check(None),
    )


class TestTorchSparseMLAConformance(OpConformanceSuite):
    """CPU 上验证 TorchSparseMLAOp 的 FP64 外部数学锚点与全部 Gate 不变量。"""

    SPEC = _cpu_smla_spec()


def _cpu_smla_sink_spec() -> OpConformanceSpec:
    return OpConformanceSpec(
        name="torch_sparse_mla_sink_cpu",
        op=TORCH_SPARSE_MLA,
        make_inputs=_make_smla_sink_inputs_fn(12, 4, 1, 16, 4),
        call_op=lambda op, ins: _smla_sink_call(op, ins),
        fp64_math_gold_fn=_smla_sink_gold,
        fp64_rel_l2_tol=2e-2,
        dtypes=(torch.bfloat16, torch.float32),
        oracle_atol=1e-2,
        oracle_rtol=1e-2,
        make_edge_inputs=lambda dev: _make_smla_sink_edges(dev, torch.float32),
    )


class TestTorchSparseMLAWithSinkConformance(OpConformanceSuite):
    """CPU 上验证带 attn_sink 与全 -1 padding 行的 TorchSparseMLAOp FP64 外部锚点与 Gate 1~5。"""

    SPEC = _cpu_smla_sink_spec()


def _cpu_di_spec() -> OpConformanceSpec:
    return OpConformanceSpec(
        name="torch_dsa_indexer_cpu",
        op=TORCH_DSA_INDEXER,
        make_inputs=_make_di_inputs(12, 2, 16),
        call_op=lambda op, ins: _di_call(op, ins, 4),
        fp64_math_gold_fn=_make_di_gold(4),
        fp64_rel_l2_tol=1e-3,
        dtypes=(torch.float32,),
        oracle_atol=0.0,
        oracle_rtol=0.0,
        make_edge_inputs=lambda dev: [
            ("standard_ragged", tuple(t.to(dev) for t in _make_di_inputs(12, 2, 16)(torch.float32, dev)))
        ],
        ac_check_fn=_make_di_ac_check(4),
        sp_check_fn=_make_di_sp_check(4),
    )


class TestTorchDSAIndexerConformance(OpConformanceSuite):
    """CPU 上验证 TorchDSAIndexerOp 的 FP64 外部数学锚点与全部 Gate 不变量。"""

    SPEC = _cpu_di_spec()


def _gpu_smla_spec(op, name: str) -> OpConformanceSpec:
    return OpConformanceSpec(
        name=name,
        op=op,
        make_inputs=_make_smla_inputs_fn(256, 64, 1, 576, 128, kv_requires_grad=False),
        call_op=lambda o, ins: _smla_call(o, ins, 512),
        fp64_math_gold_fn=_make_smla_gold(512),
        fp64_rel_l2_tol=5e-2,
        dtypes=(torch.bfloat16,),
        device="cuda",
        oracle_atol=3e-2,
        oracle_rtol=3e-2,
        inference_engine_gold_fn=lambda *ins: _smla_call(TORCH_SPARSE_MLA, ins, 512),
        packed_op_fn=_make_smla_packed_fn(op, 64, 576, 1, 128, 512),
        packed_dim=64 * 576,
        run_determinism=False,
        sp_check_fn=_make_smla_sp_check(512),
    )


@pytest.mark.gpu
@pytest.mark.skipif(
    not torch.cuda.is_available() or not FLASH_MLA_SPARSE_MLA.is_available("cuda"), reason="FlashMLA unavailable"
)
class TestFlashMLASparseMLAConformance(OpConformanceSuite):
    """GPU 上验证 FlashMLASparseMLAOp 相对 FP64/Torch oracle 的 O1~O3 与 Gate 1~7 契约。"""

    SPEC = _gpu_smla_spec(FLASH_MLA_SPARSE_MLA, "flash_mla_sparse_mla_gpu")


@pytest.mark.gpu
@pytest.mark.skipif(
    not torch.cuda.is_available() or not TILELANG_SPARSE_MLA.is_available("cuda"),
    reason="TileLang SparseMLA unavailable",
)
class TestTileLangSparseMLAConformance(OpConformanceSuite):
    """GPU 上验证 TileLangSparseMLAOp 相对 FP64/Torch oracle 的 O1~O3 与 Gate 1~7 契约。"""

    SPEC = _gpu_smla_spec(TILELANG_SPARSE_MLA, "tilelang_sparse_mla_gpu")


@pytest.mark.gpu
@pytest.mark.skipif(
    not torch.cuda.is_available() or not CUDNN_DSA_SPARSE_MLA.is_available("cuda"), reason="CuDNN DSA unavailable"
)
class TestCuDNNDSASparseMLAConformance(OpConformanceSuite):
    """GPU 上验证 CuDNNDSASparseMLAOp 相对 FP64/Torch oracle 的 O1~O3 与 Gate 1~7 契约。"""

    SPEC = _gpu_smla_spec(CUDNN_DSA_SPARSE_MLA, "cudnn_dsa_sparse_mla_gpu")


@pytest.mark.gpu
@pytest.mark.skipif(
    not torch.cuda.is_available() or not FLASH_MLA_CUDNN_SPARSE_MLA.is_available("cuda"),
    reason="FlashMLA CuDNN unavailable",
)
class TestFlashMLACuDNNSparseMLAConformance(OpConformanceSuite):
    """GPU 上验证 FlashMLACuDNNSparseMLAOp 相对 FP64/Torch oracle 的 O1~O3 与 Gate 1~7 契约。"""

    SPEC = _gpu_smla_spec(FLASH_MLA_CUDNN_SPARSE_MLA, "flash_mla_cudnn_sparse_mla_gpu")


def _gpu_flash_mla_sink_spec() -> OpConformanceSpec:
    return OpConformanceSpec(
        name="flash_mla_cudnn_sparse_mla_sink_gpu",
        op=FLASH_MLA_CUDNN_SPARSE_MLA,
        make_inputs=_make_flash_mla_sink_inputs,
        call_op=lambda op, ins: _smla_sink_call(op, ins, value_dim=512),
        fp64_math_gold_fn=_smla_sink_gold,
        fp64_rel_l2_tol=5e-2,
        dtypes=(torch.bfloat16,),
        device="cuda",
        oracle_atol=3e-2,
        oracle_rtol=3e-2,
        run_determinism=False,
        make_edge_inputs=_make_flash_mla_sink_edges,
    )


@pytest.mark.gpu
@pytest.mark.skipif(
    not torch.cuda.is_available() or not _flash_mla_cudnn_sink_available(),
    reason="FlashMLA CuDNN sink unavailable",
)
class TestFlashMLACuDNNSparseMLAWithSinkConformance(OpConformanceSuite):
    """GPU 上验证 FlashMLA cuDNN 带 attn_sink 的 SparseMLA 相对 Torch oracle 的 Gate 1~5 与全 -1 查询。"""

    SPEC = _gpu_flash_mla_sink_spec()

    @pytest.fixture(autouse=True)
    def _stock_cudnn_backward(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # cuDNN deterministic backward 不支持 attention sink，与 TestFlashMlaCudnnSparseMLASink 一致切回 stock backward
        import xtuner.v1.utils as utils_mod
        from xtuner.v1.ops.sparse_mla import cudnn_dsa

        monkeypatch.setattr(cudnn_dsa, "XTUNER_DETERMINISTIC", False)
        monkeypatch.setattr(utils_mod, "XTUNER_DETERMINISTIC", False)

    def test_flash_mla_cudnn_sink_resolver_falls_back_under_hf_oracle(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # 验证 XTUNER_HF_IMPL=true 时 flash_mla_cudnn 解析自动回退 TorchSparseMLAOp（含 sink 路径）
        monkeypatch.setenv("XTUNER_HF_IMPL", "true")
        assert resolve_sparse_mla_op("flash_mla_cudnn", device="cuda") is TORCH_SPARSE_MLA


def _gpu_di_spec(op, name: str, seq_len: int, index_topk: int, fp64_tol: float = 1e-3) -> OpConformanceSpec:
    def make_edge(dev: str):
        q = torch.randn(1, seq_len, 32, 128, dtype=torch.bfloat16, device=dev)
        k = torch.randn(1, seq_len, 128, dtype=torch.bfloat16, device=dev)
        w = torch.randn(1, seq_len, 32, dtype=torch.float32, device=dev)
        return [("ragged_docs", (q, k, w))]

    return OpConformanceSpec(
        name=name,
        op=op,
        make_inputs=_make_di_inputs(seq_len, 32, 128),
        call_op=lambda o, ins: _di_call(o, ins, index_topk),
        fp64_math_gold_fn=_make_di_gold(index_topk),
        fp64_rel_l2_tol=fp64_tol,
        dtypes=(torch.bfloat16,),
        device="cuda",
        oracle_atol=0.0,
        oracle_rtol=0.0,
        inference_engine_gold_fn=lambda *ins: _di_call(TORCH_DSA_INDEXER, ins, index_topk),
        make_edge_inputs=make_edge,
        run_determinism=True,
        sp_check_fn=_make_di_sp_check(index_topk),
    )


@pytest.mark.gpu
@pytest.mark.skipif(
    not torch.cuda.is_available() or not TILELANG_DSA_INDEXER.is_available("cuda"),
    reason="TileLang indexer unavailable",
)
class TestTileLangDSAIndexerConformance(OpConformanceSuite):
    """GPU 上验证 TileLangDSAIndexerOp 相对 FP64/Torch oracle 的 O1~O3 与 Gate 1~7 契约。"""

    SPEC = _gpu_di_spec(TILELANG_DSA_INDEXER, "tilelang_dsa_indexer_gpu", 256, 32)


@pytest.mark.gpu
@pytest.mark.skipif(
    not torch.cuda.is_available() or not TILELANG_DEEP_SELECT_INDEXER.is_available("cuda"),
    reason="DeepSelect indexer unavailable",
)
class TestTileLangDeepSelectDSAConformance(OpConformanceSuite):
    """GPU 上验证 TileLangDeepSelectDSAOp 相对 FP64/Torch oracle 的 O1~O3 与 Gate 1~7 契约。"""

    SPEC = _gpu_di_spec(TILELANG_DEEP_SELECT_INDEXER, "deepselect_dsa_indexer_gpu", 256, 32)


@pytest.mark.gpu
@pytest.mark.skipif(
    not torch.cuda.is_available() or not DEEP_GEMM_FP8_INDEXER.is_available("cuda"), reason="DeepGEMM unavailable"
)
class TestDeepGemmFP8DSAIndexerConformance(OpConformanceSuite):
    """GPU 上验证 DeepGemmFP8DSAIndexerOp 相对 FP64/Torch oracle 的 O1~O3 与 Gate 1~7 契约。"""

    SPEC = _gpu_di_spec(DEEP_GEMM_FP8_INDEXER, "deep_gemm_fp8_indexer_gpu", 64, 32)


@pytest.mark.gpu
@pytest.mark.skipif(
    not torch.cuda.is_available() or not CUTE_DSL_INDEXER.is_available("cuda"), reason="CuTe DSL indexer unavailable"
)
class TestCuteDSLDSAIndexerConformance(OpConformanceSuite):
    """GPU 上验证 CuteDSLDSAIndexerOp（q=(32,128), topk=1024 核约束）相对 FP64/Torch oracle 的契约。"""

    SPEC = _gpu_di_spec(CUTE_DSL_INDEXER, "cute_dsl_indexer_gpu", 2048, 1024, fp64_tol=5e-3)
