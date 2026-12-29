"""L2 模型私有算子（GLM-5.3 ``ops/`` KPool）``OpConformanceSuite`` 外部 Gold 锚定与 Gate 1~7 Good Tests。

- TestKPoolConventions
  - test_resolve_kpool_static_backends_and_oracle  get_kpool_topk_indices 覆盖全部 6 后端，resolve_kpool_op 静态匹配且加速后端 oracle 回退 TorchKPoolOp
  - test_kpool_gate6_missing_tilelang_dep  屏蔽 tilelang 后 TileLang KPool is_available=False 且 require_available 报错含安装指引
  - test_torch_kpool_matches_fp64_reference_on_ragged_docs  CPU FP32 下 TorchKPoolOp 在多文档 ragged 边界与独立 FP64 参考逐位一致
- TestTorchKPoolConformance
  - 继承 OpConformanceSuite 全部 9 个测试（CPU 上验证 TorchKPoolOp 独立 FP64 参考锚点、边界形状与 SP 查询分片一致性）
- TestTileLangKPoolConformance / TestTileLangDeepSelectKPoolConformance / TestTileLangCooperativeKPoolConformance
  - 继承 OpConformanceSuite 全部 9 个测试（GPU 上验证三个 TileLang KPool 后端相对独立 FP64/Torch oracle 的一致性）
- TestDeepSeekV41CacheQuantConformance
  - 继承 OpConformanceSuite 全部 9 个测试（CPU 上验证 DeepSeek-V4.1 KV 缓存量化相对独立 FP64 参考锚点及 Gate 1~6 契约）
"""

from __future__ import annotations

from typing import Any, cast
from unittest.mock import patch

import pytest
import torch

from xtuner._testing.op_conformance import OpConformanceSpec, OpConformanceSuite
from xtuner.v1.data_proto import SequenceContext
from xtuner.v1.model.deepseek_v41.ops import KV_CACHE_QUANT
from xtuner.v1.model.glm53.ops import (
    LMDEPLOY_BF16_KPOOL,
    LMDEPLOY_FP8_KPOOL,
    TILELANG_COOPERATIVE_KPOOL,
    TILELANG_DEEP_SELECT_KPOOL,
    TILELANG_KPOOL,
    TORCH_KPOOL,
    get_kpool_topk_indices,
    resolve_kpool_op,
)
from xtuner.v1.model.glm53.ops.kpool import kpool_output_width


def _kp_cu(total: int, device: str | torch.device) -> Any:
    lens = [total] if total < 6 else [total // 3, total - total // 3]
    out = [0]
    for length in lens:
        out.append(out[-1] + length)
    return torch.tensor(out, dtype=torch.int32, device=device)


def _kp_ctx(cu: Any, total: int, shard_start: int = 0, shard_size: int = 0) -> SequenceContext:
    pos: Any = torch.arange(total, device=cu.device).unsqueeze(0)
    return SequenceContext(
        input_ids=None,
        cu_seq_lens_q=cu,
        cu_seq_lens_k=cu,
        max_length_q=total,
        max_length_k=total,
        num_padding=0,
        position_ids=pos,
        shard_start=shard_start,
        shard_size=shard_size,
    )


def _make_kp_inputs(seq_len: int, n_heads: int, head_dim: int, kpool: int):
    def make_inputs(dtype: torch.dtype, device: str) -> tuple[torch.Tensor, ...]:
        torch.manual_seed(13)
        q = torch.randn(1, seq_len, n_heads, head_dim, dtype=dtype, device=device)
        k = torch.randn(1, seq_len, head_dim, dtype=dtype, device=device)
        gate = torch.randn(1, seq_len, head_dim, dtype=dtype, device=device)
        weights = torch.randn(1, seq_len, n_heads, dtype=torch.float32, device=device)
        ape = (torch.randn(kpool, head_dim, dtype=torch.float32, device=device) * 0.1).detach()
        return q, k, gate, weights, ape

    return make_inputs


def _kp_call(
    op, ins: tuple[torch.Tensor, ...], *, head_dim: int, topk: int, kpool: int, alignment: int
) -> torch.Tensor:
    q, k, gate, weights, ape = ins
    s = q.shape[1]
    ctx = _kp_ctx(_kp_cu(s, q.device), s)
    return op(
        q,
        k,
        gate,
        weights,
        ape,
        ctx,
        index_head_dim=head_dim,
        index_topk=topk,
        index_kpool=kpool,
        alignment=alignment,
    )


def _make_kp_fp64_gold(topk: int, kpool: int, alignment: int):
    """Independent pure-Python/FP64 reference computing KPool pooling, weighted scoring, and tail expansion."""

    def gold(
        q: torch.Tensor, k: torch.Tensor, gate: torch.Tensor, weights: torch.Tensor, ape: torch.Tensor
    ) -> torch.Tensor:
        device = q.device
        qc, kc, gc, wc, ac = (t.detach().to(device="cpu", dtype=torch.float64) for t in (q, k, gate, weights, ape))
        s = qc.shape[1]
        n_heads, head_dim = qc.shape[2], qc.shape[3]
        cu = _kp_cu(s, "cpu").tolist()
        doc_lens = [cu[i + 1] - cu[i] for i in range(len(cu) - 1)]
        pool_doc_starts = []
        acc = 0
        for dl in doc_lens:
            pool_doc_starts.append(acc)
            acc += -(-dl // kpool)
        max_pools = (s + kpool - 1) // kpool + len(doc_lens) - 1

        pools: list[tuple[int, list[int], torch.Tensor]] = []
        for d, (d0, d1) in enumerate(zip(cu[:-1], cu[1:], strict=True)):
            for p0 in range(d0, d1, kpool):
                toks = list(range(p0, min(p0 + kpool, d1)))
                logits = torch.stack([gc[0, t] + ac[i] for i, t in enumerate(toks)], dim=0)
                probs = torch.softmax(logits, dim=0)
                pkey = (probs * torch.stack([kc[0, t] for t in toks], dim=0)).sum(dim=0)
                pools.append((d, toks, pkey))

        width = kpool_output_width(topk, kpool, alignment)
        rows: list[list[float]] = []
        for qi in range(s):
            d_idx = next(d for d in range(len(cu) - 1) if cu[d] <= qi < cu[d + 1])
            local_pos = qi - cu[d_idx]
            n_visible = (local_pos + 1) // kpool
            scores = torch.full((max_pools,), float("-inf"), dtype=torch.float64)
            for pi in range(pool_doc_starts[d_idx], pool_doc_starts[d_idx] + n_visible):
                pk = pools[pi][2]
                sc = torch.relu((qc[0, qi] @ pk) * (head_dim**-0.5))
                scores[pi] = (sc * (wc[0, qi] * (n_heads**-0.5))).sum()
            k_select = min(topk // kpool, max_pools)
            topv, topi = scores.topk(k_select)
            sel = sorted(int(i) if float(v) != float("-inf") else -1 for v, i in zip(topv.tolist(), topi.tolist()))
            flat: list[int] = []
            for pid in sel:
                if pid < 0:
                    flat.extend([-1] * kpool)
                else:
                    toks = pools[pid][1]
                    flat.extend(toks + [-1] * (kpool - len(toks)))
            row = [-1] * width
            row[: len(flat)] = flat
            tail_count = (local_pos + 1) % kpool
            tail = [qi - tail_count + 1 + j for j in range(tail_count)] + [-1] * ((kpool - 1) - tail_count)
            row[topk : topk + kpool - 1] = tail
            rows.append([float(v) for v in row])
        return torch.tensor(rows, dtype=torch.float64).unsqueeze(1).to(device)

    return gold


def _make_kp_ac_check(*, head_dim: int, topk: int, kpool: int, alignment: int):
    def check(spec: OpConformanceSpec) -> None:
        from torch.utils.checkpoint import checkpoint

        ins = spec.make_inputs(spec.dtypes[0], spec.device)
        eager = _kp_call(spec.op, ins, head_dim=head_dim, topk=topk, kpool=kpool, alignment=alignment)
        replayed = checkpoint(
            lambda *xs: _kp_call(spec.op, xs, head_dim=head_dim, topk=topk, kpool=kpool, alignment=alignment),
            *ins,
            use_reentrant=False,
        )
        assert torch.equal(eager, replayed), f"{spec.name}: KPool AC replay drifted from eager"

    return check


def _make_kp_sp_check(*, head_dim: int, topk: int, kpool: int, alignment: int):
    def check(spec: OpConformanceSpec) -> None:
        ins = spec.make_inputs(spec.dtypes[0], spec.device)
        q, k, gate, weights, ape = ins
        full = _kp_call(spec.op, ins, head_dim=head_dim, topk=topk, kpool=kpool, alignment=alignment)
        s = q.shape[1]
        mid = s // 2
        cu = _kp_cu(s, q.device)
        parts = []
        for start, qq, ww in ((0, q[:, :mid], weights[:, :mid]), (mid, q[:, mid:], weights[:, mid:])):
            ctx = _kp_ctx(cu, s, shard_start=start, shard_size=qq.shape[1])
            parts.append(
                spec.op(
                    qq,
                    k,
                    gate,
                    ww,
                    ape,
                    ctx,
                    index_head_dim=head_dim,
                    index_topk=topk,
                    index_kpool=kpool,
                    alignment=alignment,
                )
            )
        assert torch.equal(torch.cat(parts, dim=0), full), f"{spec.name}: KPool SP query-shard output drifted"

    return check


class TestKPoolConventions:
    """验证 KPool 静态后端解析、缺 TileLang 依赖报错及多文档 FP64 参考锚点。"""

    def test_resolve_kpool_static_backends_and_oracle(self) -> None:
        # 验证 resolve_kpool_op 返回对应静态后端实例，且加速后端 oracle_op 为 TorchKPoolOp
        for name, op in (
            ("torch", TORCH_KPOOL),
            ("tilelang", TILELANG_KPOOL),
            ("tilelang_deepselect", TILELANG_DEEP_SELECT_KPOOL),
            ("tilelang_cooperative", TILELANG_COOPERATIVE_KPOOL),
            ("lmdeploy_fp8", LMDEPLOY_FP8_KPOOL),
            ("lmdeploy_bf16", LMDEPLOY_BF16_KPOOL),
        ):
            assert get_kpool_topk_indices(cast(Any, name)) is op
            resolved = resolve_kpool_op(cast(Any, name), device="cpu") if name == "torch" else None
            if resolved is not None:
                assert resolved is op
            if name != "torch":
                assert isinstance(op.oracle_op(), type(TORCH_KPOOL))

    def test_kpool_gate6_missing_tilelang_dep(self) -> None:
        # 验证屏蔽 tilelang 导入时 TILELANG_KPOOL.is_available 返回 False 且 require_available 抛 RuntimeError
        from xtuner.v1.model.glm53.ops import kpool as kpool_mod

        kpool_mod._TILELANG_DEP.reset_cache()
        try:
            with patch.dict("sys.modules", {"tilelang": None}):
                assert not kpool_mod._TILELANG_DEP.is_available()
                with pytest.raises(RuntimeError, match="tilelang|Install via"):
                    kpool_mod._TILELANG_DEP.require()
        finally:
            kpool_mod._TILELANG_DEP.reset_cache()

    def test_torch_kpool_matches_fp64_reference_on_ragged_docs(self) -> None:
        # CPU FP32 下 TorchKPoolOp 在多文档 ragged 输入上与独立 Python FP64 参考输出严格逐位相等
        ins = _make_kp_inputs(12, 2, 16, 2)(torch.float32, "cpu")
        ref = _kp_call(TORCH_KPOOL, ins, head_dim=16, topk=4, kpool=2, alignment=8)
        gold = _make_kp_fp64_gold(topk=4, kpool=2, alignment=8)(*ins)
        assert torch.equal(ref.float(), gold.float())


def _cpu_kpool_spec() -> OpConformanceSpec:
    return OpConformanceSpec(
        name="torch_kpool_cpu",
        op=TORCH_KPOOL,
        make_inputs=_make_kp_inputs(12, 2, 16, 2),
        call_op=lambda op, ins: _kp_call(op, ins, head_dim=16, topk=4, kpool=2, alignment=8),
        fp64_math_gold_fn=_make_kp_fp64_gold(topk=4, kpool=2, alignment=8),
        fp64_rel_l2_tol=1e-4,
        dtypes=(torch.float32,),
        oracle_atol=0.0,
        oracle_rtol=0.0,
        make_edge_inputs=lambda dev: [
            ("ragged_12", _make_kp_inputs(12, 2, 16, 2)(torch.float32, dev)),
            ("short_4", _make_kp_inputs(4, 2, 16, 2)(torch.float32, dev)),
        ],
        ac_check_fn=_make_kp_ac_check(head_dim=16, topk=4, kpool=2, alignment=8),
        sp_check_fn=_make_kp_sp_check(head_dim=16, topk=4, kpool=2, alignment=8),
    )


class TestTorchKPoolConformance(OpConformanceSuite):
    """CPU 上验证 TorchKPoolOp 相对独立 FP64 参考锚点及全部适用 Gate 契约。"""

    SPEC = _cpu_kpool_spec()


def _gpu_kpool_spec(op, name: str) -> OpConformanceSpec:
    return OpConformanceSpec(
        name=name,
        op=op,
        make_inputs=_make_kp_inputs(64, 32, 128, 4),
        call_op=lambda o, ins: _kp_call(o, ins, head_dim=128, topk=32, kpool=4, alignment=64),
        fp64_math_gold_fn=_make_kp_fp64_gold(topk=32, kpool=4, alignment=64),
        fp64_rel_l2_tol=2e-2,
        dtypes=(torch.bfloat16,),
        device="cuda",
        oracle_atol=0.0,
        oracle_rtol=0.0,
        inference_engine_gold_fn=lambda *ins: _kp_call(TORCH_KPOOL, ins, head_dim=128, topk=32, kpool=4, alignment=64),
        make_edge_inputs=lambda dev: [("packed_64", _make_kp_inputs(64, 32, 128, 4)(torch.bfloat16, dev))],
        ac_check_fn=_make_kp_ac_check(head_dim=128, topk=32, kpool=4, alignment=64),
        sp_check_fn=_make_kp_sp_check(head_dim=128, topk=32, kpool=4, alignment=64),
    )


@pytest.mark.gpu
@pytest.mark.skipif(
    not torch.cuda.is_available() or not TILELANG_KPOOL.is_available("cuda"), reason="TileLang KPool unavailable"
)
class TestTileLangKPoolConformance(OpConformanceSuite):
    """GPU 上验证 TileLangKPoolOp 相对独立 FP64/Torch oracle 的 O1~O3 与 Gate 1~7 契约。"""

    SPEC = _gpu_kpool_spec(TILELANG_KPOOL, "tilelang_kpool_gpu")


@pytest.mark.gpu
@pytest.mark.skipif(
    not torch.cuda.is_available() or not TILELANG_DEEP_SELECT_KPOOL.is_available("cuda"),
    reason="TileLang DeepSelect KPool unavailable",
)
class TestTileLangDeepSelectKPoolConformance(OpConformanceSuite):
    """GPU 上验证 TileLangDeepSelect KPool 相对独立 FP64/Torch oracle 的 O1~O3 与 Gate 1~7 契约。"""

    SPEC = _gpu_kpool_spec(TILELANG_DEEP_SELECT_KPOOL, "tilelang_deepselect_kpool_gpu")


@pytest.mark.gpu
@pytest.mark.skipif(
    not torch.cuda.is_available() or not TILELANG_COOPERATIVE_KPOOL.is_available("cuda"),
    reason="TileLang Cooperative KPool unavailable",
)
class TestTileLangCooperativeKPoolConformance(OpConformanceSuite):
    """GPU 上验证 TileLang Cooperative KPool 相对独立 FP64/Torch oracle 的 O1~O3 与 Gate 1~7 契约。"""

    SPEC = _gpu_kpool_spec(TILELANG_COOPERATIVE_KPOOL, "tilelang_cooperative_kpool_gpu")


# --------------------------------------------------------------------------- DeepSeek-V4.1 KV cache quantization


def _make_kv_quant_inputs(dtype: torch.dtype, device: str) -> tuple[torch.Tensor, ...]:
    torch.manual_seed(17)
    values = (torch.randn(2, 64, device=device, dtype=torch.float32) * torch.logspace(-3, 2, 64, device=device)).to(
        dtype
    )
    return (values.requires_grad_(True),)


def _kv_quant_call(op, ins: tuple[torch.Tensor, ...]) -> torch.Tensor:
    return op(ins[0], format="mxfp4", block_size=32)


def _kv_quant_fp64_gold(values: torch.Tensor) -> torch.Tensor:
    """Independent FP64 FP4-E2M1 block rounder with straight-through gradient."""
    import math

    fp4_levels = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
    magnitude = values.detach().to(device="cpu", dtype=torch.float64)
    channels = magnitude.shape[-1]
    rows = magnitude.reshape(-1, channels)
    rounded = torch.empty_like(rows)
    for row_idx in range(rows.shape[0]):
        for block_start in range(0, channels, 32):
            block = rows[row_idx, block_start : min(block_start + 32, channels)]
            amax = float(block.abs().max().item())
            mantissa, exponent = math.frexp(max(amax, 6 * 2.0**-126) / 6.0)
            below = math.ldexp(1.0, exponent - 1)
            scale = below if max(amax, 6 * 2.0**-126) / 6.0 == below else math.ldexp(1.0, exponent)
            for offset, raw in enumerate(block.tolist()):
                normalized = min(max(raw / scale, -6.0), 6.0)
                distances = [abs(abs(normalized) - level) for level in fp4_levels]
                closest = min(distances)
                candidates = [i for i, d in enumerate(distances) if d == closest]
                if len(candidates) > 1:
                    candidates = [i for i in candidates if i % 2 == 0]
                rounded[row_idx, block_start + offset] = math.copysign(fp4_levels[candidates[0]], normalized) * scale
    quantized = rounded.reshape(values.shape).to(device=values.device)
    return values + (quantized - values.detach())


def _kv_quant_edge_inputs(device: str) -> list[tuple[str, tuple[torch.Tensor, ...]]]:
    cases: list[tuple[str, tuple[torch.Tensor, ...]]] = []
    for label, shape in (("partial_8", (1, 8)), ("exact_32", (1, 32)), ("two_blocks", (2, 70))):
        values = torch.randn(*shape, device=device, dtype=torch.float32, requires_grad=True)
        cases.append((label, (values,)))
    return cases


def _deepseek_v41_cache_quant_spec() -> OpConformanceSpec:
    return OpConformanceSpec(
        name="deepseek_v41_kv_cache_quant_cpu",
        op=KV_CACHE_QUANT,
        make_inputs=_make_kv_quant_inputs,
        call_op=_kv_quant_call,
        fp64_math_gold_fn=_kv_quant_fp64_gold,
        fp64_rel_l2_tol=1e-6,
        dtypes=(torch.float32,),
        oracle_atol=0.0,
        oracle_rtol=0.0,
        make_edge_inputs=_kv_quant_edge_inputs,
    )


class TestDeepSeekV41CacheQuantConformance(OpConformanceSuite):
    """CPU 上验证 DeepSeek-V4.1 KV/索引缓存量化的 FP64 参考锚点与 Gate 1~6 契约。"""

    SPEC = _deepseek_v41_cache_quant_spec()
