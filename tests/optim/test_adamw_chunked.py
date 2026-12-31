"""超大张量下 AdamW 与 SwapAdamW 按 SAFE_FOREACH_NUMEL 分块更新的公开行为测试。

TestAdamWChunked
    test_adamw_chunked_multi_tensor_and_giant_tensor_matches_reference   缩小 SAFE_FOREACH_NUMEL 后，多张量累计超限、单张量超限与非连续张量多步更新与参考逐位一致。
TestSwapAdamWChunked
    test_swap_adamw_chunked_bounds_transfer_and_matches_reference        缩小 SAFE_FOREACH_NUMEL 后，SwapAdamW 分块 H2D/D2H 单次元素数严格受限、pinned host 状态原地保留且多步更新逐位一致。
"""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from xtuner.v1.optim import adamw as adamw_mod
from xtuner.v1.optim import swap_adamw as swap_adamw_mod
from xtuner.v1.optim.adamw import AdamW
from xtuner.v1.optim.swap_adamw import SwapAdamW
from xtuner.v1.utils import dtensor as dtensor_mod


class TestAdamWChunked:
    """AdamW 超 SAFE_FOREACH_NUMEL 分块执行与逐位等价性测试。"""

    @pytest.mark.parametrize("amsgrad", [False, True])
    def test_adamw_chunked_multi_tensor_and_giant_tensor_matches_reference(
        self,
        monkeypatch: pytest.MonkeyPatch,
        amsgrad: bool,
    ) -> None:
        # 覆盖单张量超限 (17,6)=102 > 24、多小张量累计超限 (4,5)+(4,5)=40 > 24 及非连续视图，多步后与未分块参考逐位一致且 step 精确递增
        torch.manual_seed(11)
        device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
        w_giant = torch.randn(17, 6, device=device, dtype=torch.float32)
        w_small1 = torch.randn(4, 5, device=device, dtype=torch.float32)
        w_small2 = torch.randn(4, 5, device=device, dtype=torch.float32)
        w_strided_base = torch.randn(6, 10, device=device, dtype=torch.float32)

        grads_steps = [
            (
                torch.randn_like(w_giant),
                torch.randn_like(w_small1),
                torch.randn_like(w_small2),
                torch.randn(10, 6, device=device, dtype=torch.float32),
            )
            for _ in range(3)
        ]

        def _make_params() -> list[nn.Parameter]:
            strided = nn.Parameter(w_strided_base.clone().t())
            assert not strided.is_contiguous()
            return [
                nn.Parameter(w_giant.clone()),
                nn.Parameter(w_small1.clone()),
                nn.Parameter(w_small2.clone()),
                strided,
            ]

        params_ref = _make_params()
        opt_ref = AdamW(params_ref, lr=1e-2, betas=(0.9, 0.95), weight_decay=0.05, amsgrad=amsgrad)
        for gs in grads_steps:
            for p, g in zip(params_ref, gs):
                p.grad = g.clone()
            opt_ref.step()

        # 缩小阈值并监测每次 torch_adam 调用的总元素上限 <= 24
        max_call_numel = 0
        orig_torch_adam = adamw_mod.torch_adam

        def _spy_torch_adam(params: list[torch.Tensor], *args, **kwargs):
            nonlocal max_call_numel
            max_call_numel = max(max_call_numel, sum(t.numel() for t in params))
            return orig_torch_adam(params, *args, **kwargs)

        monkeypatch.setattr(adamw_mod, "torch_adam", _spy_torch_adam)
        monkeypatch.setattr(dtensor_mod, "SAFE_FOREACH_NUMEL", 24)

        params_chunked = _make_params()
        opt_chunked = AdamW(params_chunked, lr=1e-2, betas=(0.9, 0.95), weight_decay=0.05, amsgrad=amsgrad)
        for gs in grads_steps:
            for p, g in zip(params_chunked, gs):
                p.grad = g.clone()
            opt_chunked.step()

        assert max_call_numel <= 24, f"chunked AdamW exceeded SAFE_FOREACH_NUMEL: {max_call_numel}"
        for p_c, p_r in zip(params_chunked, params_ref):
            assert torch.equal(p_c, p_r)
            assert opt_chunked.state[p_c]["step"].item() == 3.0
            assert torch.equal(opt_chunked.state[p_c]["exp_avg"], opt_ref.state[p_r]["exp_avg"])
            assert torch.equal(opt_chunked.state[p_c]["exp_avg_sq"], opt_ref.state[p_r]["exp_avg_sq"])
            if amsgrad:
                assert torch.equal(opt_chunked.state[p_c]["max_exp_avg_sq"], opt_ref.state[p_r]["max_exp_avg_sq"])

        # 直接 monkeypatch adamw_mod.SAFE_FOREACH_NUMEL 同样生效
        monkeypatch.setattr(dtensor_mod, "SAFE_FOREACH_NUMEL", 1 << 30)
        monkeypatch.setattr(adamw_mod, "SAFE_FOREACH_NUMEL", 16)
        max_call_numel = 0
        for p, g in zip(params_chunked, grads_steps[0]):
            p.grad = g.clone()
        opt_chunked.step()
        assert 0 < max_call_numel <= 16


class TestSwapAdamWChunked:
    """SwapAdamW 超限张量分块 H2D/D2H 与逐位等价性测试。"""

    @pytest.mark.parametrize("amsgrad", [False, True])
    def test_swap_adamw_chunked_bounds_transfer_and_matches_reference(
        self,
        monkeypatch: pytest.MonkeyPatch,
        amsgrad: bool,
    ) -> None:
        # 缩小阈值后，SwapAdamW 单次 H2D->torch_adam->D2H 严格不超过阈值、保留原 pinned CPU 缓冲区且多步结果与未分块逐位一致
        torch.manual_seed(23)
        device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
        w_init = torch.randn(19, 5, device=device, dtype=torch.float32)
        grads = [torch.randn_like(w_init) for _ in range(3)]

        p_ref = nn.Parameter(w_init.clone())
        opt_ref = SwapAdamW([p_ref], lr=5e-3, betas=(0.9, 0.98), weight_decay=0.02, amsgrad=amsgrad)
        for g in grads:
            p_ref.grad = g.clone()
            opt_ref.step()

        max_chunk_numel = 0
        call_count = 0
        orig_torch_adam = swap_adamw_mod.torch_adam

        def _spy_swap_adam(params: list[torch.Tensor], *args, **kwargs):
            nonlocal max_chunk_numel, call_count
            call_count += 1
            max_chunk_numel = max(max_chunk_numel, sum(t.numel() for t in params))
            return orig_torch_adam(params, *args, **kwargs)

        monkeypatch.setattr(swap_adamw_mod, "torch_adam", _spy_swap_adam)
        monkeypatch.setattr(dtensor_mod, "SAFE_FOREACH_NUMEL", 20)

        p_chunked = nn.Parameter(w_init.clone())
        opt_chunked = SwapAdamW([p_chunked], lr=5e-3, betas=(0.9, 0.98), weight_decay=0.02, amsgrad=amsgrad)
        orig_m = opt_chunked.state[p_chunked]["exp_avg"]
        orig_v = opt_chunked.state[p_chunked]["exp_avg_sq"]
        for g in grads:
            p_chunked.grad = g.clone()
            opt_chunked.step()

        # 95 elements with limit=20 -> 5 chunks per step x 3 steps = 15 calls
        assert call_count == 15
        assert max_chunk_numel <= 20
        assert opt_chunked.state[p_chunked]["exp_avg"] is orig_m and orig_m.device.type == "cpu"
        assert opt_chunked.state[p_chunked]["exp_avg_sq"] is orig_v and orig_v.device.type == "cpu"
        assert opt_chunked.state[p_chunked]["step"].item() == 3.0
        assert torch.equal(p_chunked, p_ref)
        assert torch.equal(opt_chunked.state[p_chunked]["exp_avg"], opt_ref.state[p_ref]["exp_avg"])
        assert torch.equal(opt_chunked.state[p_chunked]["exp_avg_sq"], opt_ref.state[p_ref]["exp_avg_sq"])
        if amsgrad:
            assert torch.equal(opt_chunked.state[p_chunked]["max_exp_avg_sq"], opt_ref.state[p_ref]["max_exp_avg_sq"])
