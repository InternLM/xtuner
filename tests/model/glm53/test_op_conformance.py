"""L2 模型私有算子（GLM-5.3 ``ops/`` KPool）``OpConformanceSuite`` 外部 Gold 锚定与 Gate 1~7
Good Tests。

- TestKPoolConventions
  - test_resolve_kpool_static_backends_and_oracle  get_kpool_topk_indices 覆盖全部 6 后端，resolve_kpool_op 静态匹配且加速后端 oracle 回退 TorchKPoolOp
  - test_kpool_gate6_missing_tilelang_dep  屏蔽 tilelang 后 TileLang KPool is_available=False 且 require_available 报错含安装指引
  - test_torch_kpool_matches_fp64_reference_on_ragged_docs  CPU FP32 下 TorchKPoolOp 在多文档 ragged 边界与独立 FP64 参考逐位一致
- TestKPoolProtocolContracts
  - test_kpool_op_abc_and_concrete_backends  KPoolOp ABC 契约与 TileLang/LMDeploy/Torch 具体后端继承关系
  - test_kpool_topk_indices_protocol_stays_protocol  KPoolTopKIndicesProtocol 保持裸 Protocol 而非 OpBackend ABC
- TestTorchKPoolConformance
  - 继承 OpConformanceSuite 全部 9 个测试（CPU 上验证 TorchKPoolOp 独立 FP64 参考锚点、边界形状与 SP 查询分片一致性）
- TestTileLangKPoolConformance / TestTileLangDeepSelectKPoolConformance / TestTileLangCooperativeKPoolConformance
  - 继承 OpConformanceSuite 全部 9 个测试（GPU 上验证三个 TileLang KPool 后端相对独立 FP64/Torch oracle 的一致性，零 skipif）
- TestLMDeployBF16KPoolConformance / TestLMDeployFP8KPoolConformance
  - 继承 OpConformanceSuite 全部 9 个测试（GPU 上验证 LMDeployBF16KPoolOp / LMDeployFP8KPoolOp 锚点与缺失可选依赖 Gate 6 契约，零 skipif）
"""

from __future__ import annotations

from typing import Any, cast
from unittest.mock import patch

import pytest
import torch

from xtuner._testing.op_conformance import OpConformanceSpec, OpConformanceSuite
from xtuner.v1.data_proto import SequenceContext
from xtuner.v1.model.glm53.ops import (
    LMDEPLOY_BF16_KPOOL,
    LMDEPLOY_FP8_KPOOL,
    TILELANG_COOPERATIVE_KPOOL,
    TILELANG_DEEP_SELECT_KPOOL,
    TILELANG_KPOOL,
    TORCH_KPOOL,
    LMDeployBF16KPoolOp,
    LMDeployFP8KPoolOp,
    TileLangKPoolOp,
    TorchKPoolOp,
    get_kpool_topk_indices,
    resolve_kpool_op,
)
from xtuner.v1.model.glm53.ops.kpool import kpool_output_width
from xtuner.v1.model.glm53.ops.protocol import KPoolOp, KPoolTopKIndicesProtocol
from xtuner.v1.ops import OpBackend


class TestKPoolProtocolContracts:
    """GLM-5.3 私有 L2 KPool ABC 与裸 Protocol 契约（零硬件依赖，CPU 可跑）。"""

    def test_kpool_op_abc_and_concrete_backends(self) -> None:
        # 验证 KPoolOp 为不可实例化 ABC 且 Torch/TileLang/LMDeploy 具体后端类与全部单例均显式继承 KPoolOp
        import inspect

        assert issubclass(KPoolOp, OpBackend)
        assert not getattr(KPoolOp, "_is_protocol", False)
        assert inspect.isabstract(KPoolOp)
        with pytest.raises(TypeError):
            KPoolOp()  # type: ignore[abstract]
        classes = (TorchKPoolOp, TileLangKPoolOp, LMDeployBF16KPoolOp, LMDeployFP8KPoolOp)
        instances = (
            TORCH_KPOOL,
            TILELANG_KPOOL,
            TILELANG_DEEP_SELECT_KPOOL,
            TILELANG_COOPERATIVE_KPOOL,
            LMDEPLOY_BF16_KPOOL,
            LMDEPLOY_FP8_KPOOL,
        )
        for cls in classes:
            assert issubclass(cls, KPoolOp), cls
        for instance in instances:
            assert isinstance(instance, KPoolOp), instance

    def test_kpool_topk_indices_protocol_stays_protocol(self) -> None:
        # 验证 KPoolTopKIndicesProtocol 保持 typing.Protocol 且未升级为 OpBackend ABC
        assert getattr(KPoolTopKIndicesProtocol, "_is_protocol", False) is True
        assert not issubclass(KPoolTopKIndicesProtocol, OpBackend)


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
    op,
    ins: tuple[torch.Tensor, ...],
    *,
    head_dim: int,
    topk: int,
    kpool: int,
    alignment: int,
    sort_rows: bool = False,
) -> torch.Tensor:
    q, k, gate, weights, ape = ins
    s = q.shape[1]
    ctx = _kp_ctx(_kp_cu(s, q.device), s)
    out = op(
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
    return out.sort(dim=-1).values if sort_rows else out


def _make_kp_fp64_gold(topk: int, kpool: int, alignment: int, *, sort_rows: bool = False):
    """Independent pure-Python/FP64 reference computing KPool pooling, weighted
    scoring, and tail expansion."""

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
        out = torch.tensor(rows, dtype=torch.float64).unsqueeze(1).to(device)
        return out.sort(dim=-1).values if sort_rows else out

    return gold


def _make_kp_ac_check(*, head_dim: int, topk: int, kpool: int, alignment: int, sort_rows: bool = False):
    def check(spec: OpConformanceSpec) -> None:
        from torch.utils.checkpoint import checkpoint

        ins = spec.make_inputs(spec.dtypes[0], spec.device)
        eager = _kp_call(
            spec.op, ins, head_dim=head_dim, topk=topk, kpool=kpool, alignment=alignment, sort_rows=sort_rows
        )
        replayed = checkpoint(
            lambda *xs: _kp_call(
                spec.op, xs, head_dim=head_dim, topk=topk, kpool=kpool, alignment=alignment, sort_rows=sort_rows
            ),
            *ins,
            use_reentrant=False,
        )
        assert torch.equal(eager, replayed), f"{spec.name}: KPool AC replay drifted from eager"

    return check


def _make_kp_sp_check(*, head_dim: int, topk: int, kpool: int, alignment: int, sort_rows: bool = False):
    def check(spec: OpConformanceSpec) -> None:
        ins = spec.make_inputs(spec.dtypes[0], spec.device)
        q, k, gate, weights, ape = ins
        full = _kp_call(
            spec.op, ins, head_dim=head_dim, topk=topk, kpool=kpool, alignment=alignment, sort_rows=sort_rows
        )
        s = q.shape[1]
        mid = s // 2
        cu = _kp_cu(s, q.device)
        parts = []
        for start, qq, ww in ((0, q[:, :mid], weights[:, :mid]), (mid, q[:, mid:], weights[:, mid:])):
            ctx = _kp_ctx(cu, s, shard_start=start, shard_size=qq.shape[1])
            part = spec.op(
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
            parts.append(part.sort(dim=-1).values if sort_rows else part)
        assert torch.equal(torch.cat(parts, dim=0), full), f"{spec.name}: KPool SP query-shard output drifted"

    return check


class TestKPoolConventions:
    """验证 KPool 静态后端解析、缺 TileLang 依赖报错及多文档 FP64 参考锚点。"""

    def test_resolve_kpool_static_backends_and_oracle(self) -> None:
        # 验证 resolve_kpool_op 返回对应静态后端实例，且加速后端 oracle_op 为 TorchKPoolOp
        for name, op, expected_cls in (
            ("torch", TORCH_KPOOL, TorchKPoolOp),
            ("tilelang", TILELANG_KPOOL, TileLangKPoolOp),
            ("tilelang_deepselect", TILELANG_DEEP_SELECT_KPOOL, TileLangKPoolOp),
            ("tilelang_cooperative", TILELANG_COOPERATIVE_KPOOL, TileLangKPoolOp),
            ("lmdeploy_fp8", LMDEPLOY_FP8_KPOOL, LMDeployFP8KPoolOp),
            ("lmdeploy_bf16", LMDEPLOY_BF16_KPOOL, LMDeployBF16KPoolOp),
        ):
            assert isinstance(op, expected_cls)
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


def _gpu_kpool_spec(
    op,
    name: str,
    *,
    topk: int = 32,
    alignment: int = 64,
    sort_rows: bool = False,
) -> OpConformanceSpec:
    return OpConformanceSpec(
        name=name,
        op=op,
        make_inputs=_make_kp_inputs(64, 32, 128, 4),
        call_op=lambda o, ins: _kp_call(
            o, ins, head_dim=128, topk=topk, kpool=4, alignment=alignment, sort_rows=sort_rows
        ),
        fp64_math_gold_fn=_make_kp_fp64_gold(topk=topk, kpool=4, alignment=alignment, sort_rows=sort_rows),
        fp64_rel_l2_tol=2e-2,
        dtypes=(torch.bfloat16,),
        device="cuda",
        oracle_atol=0.0,
        oracle_rtol=0.0,
        inference_engine_gold_fn=lambda *ins: _kp_call(
            TORCH_KPOOL, ins, head_dim=128, topk=topk, kpool=4, alignment=alignment, sort_rows=sort_rows
        ),
        make_edge_inputs=lambda dev: [("packed_64", _make_kp_inputs(64, 32, 128, 4)(torch.bfloat16, dev))],
        ac_check_fn=_make_kp_ac_check(head_dim=128, topk=topk, kpool=4, alignment=alignment, sort_rows=sort_rows),
        sp_check_fn=_make_kp_sp_check(head_dim=128, topk=topk, kpool=4, alignment=alignment, sort_rows=sort_rows),
    )


@pytest.mark.gpu
class TestTileLangKPoolConformance(OpConformanceSuite):
    """GPU 上验证 TileLangKPoolOp 相对独立 FP64/Torch oracle 的 O1~O3 与 Gate 1~7 契约。"""

    SPEC = _gpu_kpool_spec(TILELANG_KPOOL, "tilelang_kpool_gpu")


@pytest.mark.gpu
class TestTileLangDeepSelectKPoolConformance(OpConformanceSuite):
    """GPU 上验证 TileLangDeepSelect KPool 相对独立 FP64/Torch oracle 的 O1~O3 与 Gate
    1~7 契约。"""

    SPEC = _gpu_kpool_spec(TILELANG_DEEP_SELECT_KPOOL, "tilelang_deepselect_kpool_gpu")


@pytest.mark.gpu
class TestTileLangCooperativeKPoolConformance(OpConformanceSuite):
    """GPU 上验证 TileLang Cooperative KPool 相对独立 FP64/Torch oracle 的 O1~O3 与 Gate
    1~7 契约。"""

    SPEC = _gpu_kpool_spec(TILELANG_COOPERATIVE_KPOOL, "tilelang_cooperative_kpool_gpu")


@pytest.mark.gpu
class TestLMDeployBF16KPoolConformance(OpConformanceSuite):
    """GPU 上验证 LMDeployBF16KPoolOp（head_dim=128, kpool=4, topk=2048）的 O1~O3 与
    Gate 1~7 契约。"""

    SPEC = _gpu_kpool_spec(LMDEPLOY_BF16_KPOOL, "lmdeploy_bf16_kpool_gpu", topk=2048, alignment=512)


@pytest.mark.gpu
class TestLMDeployFP8KPoolConformance(OpConformanceSuite):
    """GPU 上验证 LMDeployFP8KPoolOp（head_dim=128, kpool=4, topk=2048）的 O1~O3 与
    Gate 1~7 契约。"""

    SPEC = _gpu_kpool_spec(LMDEPLOY_FP8_KPOOL, "lmdeploy_fp8_kpool_gpu", topk=2048, alignment=512, sort_rows=True)
