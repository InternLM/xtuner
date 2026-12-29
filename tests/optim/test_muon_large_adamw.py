"""超大张量下 Muon 内置 AdamW 串行分块更新的行为测试。

TestMuonLargeAdamW
    test_create_adamw_tasks_switches_to_serial_above_limit      元素数超 SAFE_FOREACH_NUMEL 时自动切到 adamw_update_serial_async。
    test_serial_chunked_adamw_bitwise_matches_foreach_dtypes    分块串行更新与 foreach 路径逐位一致（含 BF16 grad + FP32 moments 与 host 拷回）。
    test_muon_step_end_to_end_chunked_matches_foreach           真实 Muon.step() 在超限分块路径与常规 foreach 路径逐位一致。
"""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from xtuner.v1.optim import muon as muon_mod
from xtuner.v1.optim.muon import (
    Muon,
    adamw_update_foreach_async,
    adamw_update_serial_async,
)
from xtuner.v1.utils import dtensor as dtensor_mod


def _drain_generator(gen) -> None:
    for _ in gen:
        pass


class TestMuonLargeAdamW:
    """Muon 内置 AdamW 超 SAFE_FOREACH_NUMEL 分块回退与逐位等价测试。"""

    def test_create_adamw_tasks_switches_to_serial_above_limit(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # 缩小 SAFE_FOREACH_NUMEL 后，单张量超限或批次总元素超限时 Muon.step() 切至 serial_async。
        # 示例 (limit=32):
        #   [(4, 4)] (16 <= 32)           -> adamw_update_foreach_async
        #   [(8, 8)] (64 > 32)            -> adamw_update_serial_async
        #   [(4, 5), (4, 5)] (总和 40>32) -> adamw_update_serial_async
        dispatched: list[str] = []
        orig_foreach = muon_mod.adamw_update_foreach_async
        orig_serial = muon_mod.adamw_update_serial_async

        def _record_foreach(*args, **kwargs):
            dispatched.append("foreach")
            return orig_foreach(*args, **kwargs)

        def _record_serial(*args, **kwargs):
            dispatched.append("serial")
            return orig_serial(*args, **kwargs)

        monkeypatch.setattr(muon_mod, "adamw_update_foreach_async", _record_foreach)
        monkeypatch.setattr(muon_mod, "adamw_update_serial_async", _record_serial)
        monkeypatch.setattr(dtensor_mod, "SAFE_FOREACH_NUMEL", 32)

        small = nn.Parameter(torch.randn(4, 4))
        small.grad = torch.randn_like(small)
        opt_small = Muon([{"params": [small], "algorithm": "adamw", "lr": 1e-3}], use_triton=False)
        opt_small.step()
        assert dispatched == ["foreach"]

        dispatched.clear()
        big = nn.Parameter(torch.randn(8, 8))
        big.grad = torch.randn_like(big)
        opt_big = Muon([{"params": [big], "algorithm": "adamw", "lr": 1e-3}], use_triton=False)
        opt_big.step()
        assert dispatched == ["serial"]

        # Two individually small tensors whose combined numel exceeds limit also switch to serial.
        dispatched.clear()
        p1 = nn.Parameter(torch.randn(4, 5))
        p2 = nn.Parameter(torch.randn(4, 5))
        p1.grad = torch.randn_like(p1)
        p2.grad = torch.randn_like(p2)
        opt_sum = Muon([{"params": [p1, p2], "algorithm": "adamw", "lr": 1e-3}], use_triton=False)
        opt_sum.step()
        assert dispatched == ["serial"]

        # Monkeypatching muon.SAFE_FOREACH_NUMEL directly also takes effect.
        dispatched.clear()
        monkeypatch.setattr(dtensor_mod, "SAFE_FOREACH_NUMEL", 1 << 30)
        monkeypatch.setattr(muon_mod, "SAFE_FOREACH_NUMEL", 12)
        small.grad = torch.randn_like(small)
        opt_small.step()
        assert dispatched == ["serial"]

    @pytest.mark.parametrize(
        ("x_dtype", "g_dtype", "m_dtype", "v_dtype"),
        [
            (torch.float32, torch.bfloat16, torch.float32, torch.float32),
            (torch.bfloat16, torch.bfloat16, torch.float32, torch.float32),
            (torch.float32, torch.float32, torch.float32, torch.float32),
        ],
    )
    def test_serial_chunked_adamw_bitwise_matches_foreach_dtypes(
        self,
        monkeypatch: pytest.MonkeyPatch,
        x_dtype: torch.dtype,
        g_dtype: torch.dtype,
        m_dtype: torch.dtype,
        v_dtype: torch.dtype,
    ) -> None:
        # 缩小阈值强制按行分块与宽行递归分块后，adamw_update_serial_async（含 host 拷回与空分片）
        # 与 adamw_update_foreach_async 在 X/M/V/M_host/V_host 上逐位一致。
        monkeypatch.setattr(dtensor_mod, "SAFE_FOREACH_NUMEL", 24)
        torch.manual_seed(42)

        # Cover non-divisible row-chunked (15, 7), wide single-row (2, 32), and empty (0, 8) shards.
        shapes = [(15, 7), (2, 32), (0, 8)]
        lr = torch.tensor(2e-3)
        beta1 = torch.tensor(0.9)
        beta2 = torch.tensor(0.95)
        wd = torch.tensor(0.01)

        X0 = [torch.randn(s, dtype=x_dtype) for s in shapes]
        G0 = [torch.randn(s, dtype=g_dtype) for s in shapes]
        M0 = [torch.randn(s, dtype=m_dtype) for s in shapes]
        V0 = [torch.rand(s, dtype=v_dtype) for s in shapes]

        Xf, Mf, Vf = [t.clone() for t in X0], [t.clone() for t in M0], [t.clone() for t in V0]
        Mf_host, Vf_host = [torch.zeros_like(t) for t in M0], [torch.zeros_like(t) for t in V0]

        Xs, Ms, Vs = [t.clone() for t in X0], [t.clone() for t in M0], [t.clone() for t in V0]
        Ms_host, Vs_host = [torch.zeros_like(t) for t in M0], [torch.zeros_like(t) for t in V0]

        for step in (1, 2, 5):
            _drain_generator(
                adamw_update_foreach_async(
                    Xf, G0, Mf, Vf, lr, beta1, beta2, wd, step, 1e-8, M_host=Mf_host, V_host=Vf_host
                )
            )
            _drain_generator(
                adamw_update_serial_async(
                    Xs, G0, Ms, Vs, lr, beta1, beta2, wd, step, 1e-8, M_host=Ms_host, V_host=Vs_host
                )
            )
            for idx in range(len(shapes)):
                assert torch.equal(Xs[idx], Xf[idx])
                assert torch.equal(Ms[idx], Mf[idx])
                assert torch.equal(Vs[idx], Vf[idx])
                assert torch.equal(Ms_host[idx], Mf_host[idx])
                assert torch.equal(Vs_host[idx], Vf_host[idx])

    def test_muon_step_end_to_end_chunked_matches_foreach(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # 端到端调用 Muon.step() 执行多步更新：超限分块路径与常规 foreach 路径权重及动量逐位一致。
        torch.manual_seed(7)
        w_init = torch.randn(17, 6, dtype=torch.float32)
        grads = [torch.randn(17, 6, dtype=torch.bfloat16) for _ in range(3)]

        # Reference run via normal foreach path.
        p_ref = nn.Parameter(w_init.clone())
        opt_ref = Muon([{"params": [p_ref], "algorithm": "adamw", "lr": 1e-2, "weight_decay": 0.05}], use_triton=False)
        for g in grads:
            p_ref.grad = g.to(p_ref.dtype)
            opt_ref.step()

        # Chunked serial run via shrunk SAFE_FOREACH_NUMEL.
        monkeypatch.setattr(dtensor_mod, "SAFE_FOREACH_NUMEL", 18)
        p_chunked = nn.Parameter(w_init.clone())
        opt_chunked = Muon(
            [{"params": [p_chunked], "algorithm": "adamw", "lr": 1e-2, "weight_decay": 0.05}],
            use_triton=False,
        )
        for g in grads:
            p_chunked.grad = g.to(p_chunked.dtype)
            opt_chunked.step()

        assert torch.equal(p_chunked, p_ref)
        assert torch.equal(opt_chunked.state[p_chunked]["momentum"], opt_ref.state[p_ref]["momentum"])
        assert torch.equal(opt_chunked.state[p_chunked]["variance"], opt_ref.state[p_ref]["variance"])
