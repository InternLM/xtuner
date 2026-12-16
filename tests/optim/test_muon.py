# Copyright (c) OpenMMLab. All rights reserved.
"""Muon optimizer tests.

1. TestNewtonSchulz     — Triton vs PyTorch Newton-Schulz precision.
    test_triton_vs_pytorch                    两种 NS 实现在 2D/3D 布局下结果一致
    test_muonsplit_matches_independent_blocks MuonSplit 逐块独立正交化并按块缩放
2. TestMuonSingleGPU   — Single-GPU correctness: production Muon must match the
                          reference within tight tolerances (fp32, no comms).
    test_swapped_local_expert_step  分批更新完整专家，检查末批、动量和每步显存峰值
3. TestMuonFSDP        — End-to-end correctness: one Muon step on a fully-sharded
                          model must match a single-process reference for every
                          parameter, covering all four communication strategies
                          (all_to_all, agrs, local, subgroup_allgather).
4. TestMuonConfigBackend — CPU optimizer construction.
    test_muon_nesterov_build                 默认开启或显式关闭 Nesterov 时，各参数组继承配置

TestMuonHostLoad:
    test_large_adamw_swap_step  分块更新与常驻状态逐值一致，额外显存低于两份完整状态
    test_prepare_swapped_state_without_a_step  准备 DCP 目标缓冲区时跳过冻结参数且不推进步数
    test_external_state_hooks_and_retry  普通状态字典保留加载钩子，失败后可以重试
    test_disabled_or_zero_budget_keeps_torch_loading  禁用或零预算时保留原有加载行为

"""

import copy
import importlib
import math
import tempfile
from pathlib import Path
from typing import Callable, Literal, overload
from unittest.mock import patch

import parametrize
import pytest
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import distribute_tensor
from torch.distributed.tensor.placement_types import Shard

from xtuner._testing.testcase import DeterministicDDPTestCase
from xtuner.v1.config import FSDPConfig
from xtuner.v1.config.optim import AdamWConfig, MuonConfig
from xtuner.v1.engine.train_engine import TrainEngine
from xtuner.v1.model.base import BaseModel, XTunerBaseModelConfig
from xtuner.v1.module.decoder_layer.dense_decoder_layer import DenseMLP
from xtuner.v1.optim import AdamW, SwapAdamW
from xtuner.v1.optim.muon import (
    Muon,
    _muonsplit_newton_schulz,
    adamw_update_foreach,
    muon_state_bytes,
    zeropower_via_newtonschulz5,
)


# ─── Test: Newton-Schulz functions ───────────────────────────────────────────


class TestNewtonSchulz(DeterministicDDPTestCase):
    @property
    def world_size(self) -> int:
        return 1

    def test_triton_vs_pytorch(self):
        """Triton and PyTorch NS implementations should produce similar
        results."""
        # 行为：同一输入（2D 单矩阵 / 3D expert batch）下，triton 与 torch 实现的 NS 结果一致
        self.create_pg("cuda")
        from xtuner.v1.optim.newton_schulz_triton import newton_schulz_triton

        # Use a single representative shape per category to limit autotune overhead.
        # Autotune results are cached on disk, so subsequent runs are fast.
        test_cases = [
            (1, 512, 1536),  # regular matrix (M < N)
            (4, 256, 256),  # MoE experts (square)
        ]

        for num_experts, M, N in test_cases:
            # num_experts==1 uses a plain 2D matrix; MoE uses an explicit 3D batch.
            G = (
                torch.randn(M, N, device="cuda", dtype=torch.float32)
                if num_experts == 1
                else torch.randn(num_experts, M, N, device="cuda", dtype=torch.float32)
            )

            result1 = zeropower_via_newtonschulz5(G, epsilon=1e-7)
            result2 = newton_schulz_triton(G, epsilon=1e-7)

            assert not torch.isnan(result1).any()
            assert not torch.isnan(result2).any()
            torch.testing.assert_close(result1, result2, atol=3e-2, rtol=3e-2)

    @pytest.mark.gpu
    def test_pytorch_iteration_is_its_formulas(self):
        """The iteration writes its buffers in place; the result is that of the
        formulas it stands for, bit for bit."""
        self.create_pg("cuda")
        constants = [
            (4.0848, -6.8946, 2.9270),
            (3.9505, -6.3029, 2.6377),
            (3.7418, -5.5913, 2.3037),
            (2.8769, -3.1427, 1.2046),
            (2.8366, -3.0525, 1.2012),
        ]

        def formulas(gradient, epsilon):
            x = gradient.to(dtype=torch.bfloat16)
            transposed = x.size(-2) > x.size(-1)
            if transposed:
                x = x.mT
            x = x / (x.norm(dim=(-2, -1), keepdim=True) + epsilon)
            for a, b, c in constants:
                gram = x @ x.mT
                scaled = b * gram + c * (gram @ gram)
                x = a * x + scaled @ x
            return x.mT if transposed else x

        torch.manual_seed(0)
        # A wide matrix, a tall one, a batch of square ones and a batch of wide ones.
        for shape in ((64, 128), (128, 64), (3, 96, 96), (2, 64, 128)):
            gradient = torch.randn(*shape, device="cuda", dtype=torch.float32)
            result = zeropower_via_newtonschulz5(gradient, epsilon=1e-7)
            assert torch.equal(result, formulas(gradient, 1e-7)), shape

    @pytest.mark.gpu
    def test_adamw_step_is_its_formulas(self):
        """The step releases its intermediates early and reuses the
        denominator's buffers; weights, momentum and variance are those of the
        formulas it stands for, bit for bit."""
        self.create_pg("cuda")

        def formulas(weights, gradients, momentum, variance, lr, beta1, beta2, weight_decay, step, epsilon):
            weights = [weight.clone() for weight in weights]
            momentum = [buffer.clone() for buffer in momentum]
            variance = [buffer.clone() for buffer in variance]
            size = len(weights)
            cast = [gradient.to(dtype=momentum[0].dtype) for gradient in gradients]
            torch._foreach_lerp_(momentum, cast, [1 - beta1] * size)
            squares = torch._foreach_mul(cast, cast)
            squares = [square.to(dtype=variance[0].dtype) for square in squares]
            torch._foreach_lerp_(variance, squares, [1 - beta2] * size)
            denominator = torch._foreach_sqrt(variance)
            torch._foreach_div_(denominator, (1 - beta2**step).sqrt())
            torch._foreach_add_(denominator, [epsilon] * size)
            torch._foreach_mul_(weights, 1 - lr * weight_decay)
            update = torch._foreach_div(momentum, denominator)
            torch._foreach_mul_(update, lr / (1 - beta1**step))
            torch._foreach_sub_(weights, update)
            return weights, momentum, variance

        lr, beta1, beta2, decay = (torch.tensor(value, device="cuda") for value in (1e-3, 0.9, 0.95, 0.01))
        torch.manual_seed(0)
        shapes = [(1024, 512), (512, 1024), (777, 333), (4096,)]
        # Gradients in the parameters' dtype, and gradients in bfloat16 for float32 parameters.
        for gradient_dtype in (torch.float32, torch.bfloat16):
            weights = [torch.randn(*shape, device="cuda") for shape in shapes]
            momentum = [torch.randn(*shape, device="cuda") * 0.1 for shape in shapes]
            variance = [torch.rand(*shape, device="cuda") for shape in shapes]
            expected = (
                [weight.clone() for weight in weights],
                [buffer.clone() for buffer in momentum],
                [buffer.clone() for buffer in variance],
            )
            for step in (1, 2, 3):
                gradients = [torch.randn(*shape, device="cuda", dtype=gradient_dtype) for shape in shapes]
                copies = [gradient.clone() for gradient in gradients]
                adamw_update_foreach(weights, gradients, momentum, variance, lr, beta1, beta2, decay, step, 1e-8)
                expected = formulas(
                    expected[0], gradients, expected[1], expected[2], lr, beta1, beta2, decay, step, 1e-8
                )
                for actual, reference in zip(weights + momentum + variance, expected[0] + expected[1] + expected[2]):
                    assert torch.equal(actual, reference), (gradient_dtype, step)
                # The gradients are read, not written.
                for gradient, copy in zip(gradients, copies):
                    assert torch.equal(gradient, copy)

    def test_muonsplit_matches_independent_blocks(self):
        # 行为：MuonSplit 必须逐逻辑块独立正交化、按块施加 lr 缩放，尾部多余行保持为零
        self.create_pg("cuda")
        split_sizes = (6, 2, 6, 2)
        logical_rows = sum(split_sizes)
        G = torch.randn(logical_rows + 2, 4, device="cuda", dtype=torch.float32)

        result = _muonsplit_newton_schulz(
            G,
            epsilon=1e-7,
            newton_schulz_func=zeropower_via_newtonschulz5,
            split_sizes=split_sizes,
            adjust_lr="rms_norm",
        )

        expected_chunks = []
        offset = 0
        for size in split_sizes:
            chunk = G.narrow(0, offset, size)
            chunk = zeropower_via_newtonschulz5(chunk, epsilon=1e-7)
            chunk.mul_(0.2 * math.sqrt(max(size, G.size(1))))
            expected_chunks.append(chunk)
            offset += size
        expected_chunks.append(torch.zeros_like(G[logical_rows:]))
        expected = torch.cat(expected_chunks)

        torch.testing.assert_close(result, expected)


# ─── Model for end-to-end tests ──────────────────────────────────────────────


class ToyMoEModelConfig(XTunerBaseModelConfig):
    vocab_size: int = 64
    hidden_size: int = 32
    intermediate_size: int = 64
    n_routed_experts: int = 2
    moe_intermediate_size: int = 16

    def build(self) -> "ToyMoEModel":
        return ToyMoEModel(self)


class ToyMoEModel(BaseModel):
    """Minimal model exercising all Muon param categories and comm strategies.

    Forward skips top-k routing for simplicity — all experts are applied
    unconditionally, guaranteeing every expert weight receives non-zero
    gradients so the optimizer update is exercised on all of them.

    With world_size=4 and n_routed_experts=2, the comm strategy coverage is:
      all_to_all          — fcs (4 same-shape params fill a full batch)
      agrs                — mlp params (remainder batches, grouped by shape)
      local               — fused_w1w3 (ns_experts=4, 4%4==0, 1 expert/rank)
      subgroup_allgather  — fused_w2 (ns_experts=2, 4%2==0, sg_size=2)

    Parameter layout:
      embed_tokens.weight       (64, 32)  — AdamW (name-matched)
      fcs.{0,1,2,3}.weight      (32, 32)  — Muon regular
      mlp.gate_proj.weight      (64, 32)  — Muon regular
      mlp.up_proj.weight        (64, 32)  — Muon regular
      mlp.down_proj.weight      (32, 64)  — Muon regular
      norm.weight               (32,)     — AdamW (1D)
      norm.bias                 (32,)     — AdamW (1D)
      fused_w1w3.weight         (64, 32)  — Muon MoE, num_experts = 2 * 2 = 4
      fused_w2.weight           (64, 16)  — Muon MoE, num_experts = 2
      lm_head.weight            (64, 32)  — AdamW (name-matched)
    """

    config: ToyMoEModelConfig  # type: ignore

    def __init__(self, config: ToyMoEModelConfig):
        super().__init__(config)
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        # 4 linear layers to fill a full batch (Muon regular, all_to_all)
        self.fcs = nn.ModuleList([nn.Linear(config.hidden_size, config.hidden_size, bias=False) for _ in range(4)])
        # DenseMLP — 3 more Muon regular params (remainder batch, agrs)
        self.mlp = DenseMLP(
            hidden_size=config.hidden_size, intermediate_size=config.intermediate_size, hidden_act="silu"
        )
        self.norm = nn.LayerNorm(config.hidden_size)
        # fused_w1w3: (n_routed_experts * 2 * moe_intermediate_size, hidden_size)
        self.fused_w1w3 = nn.Linear(
            config.hidden_size, config.n_routed_experts * 2 * config.moe_intermediate_size, bias=False
        )
        # fused_w2: (n_routed_experts * hidden_size, moe_intermediate_size)
        self.fused_w2 = nn.Linear(
            config.moe_intermediate_size, config.n_routed_experts * config.hidden_size, bias=False
        )
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Trivial forward that touches all params and returns a scalar
        loss."""
        h = self.embed_tokens(input_ids)
        h = h + sum(fc(h) for fc in self.fcs)
        h = self.norm(h)
        h = h + self.mlp(h)
        # Simplified MoE: split → SiLU gate → w2 (no routing, all experts applied)
        w1w3_out = self.fused_w1w3(h)
        gate, up = w1w3_out.chunk(2, dim=-1)
        hidden = F.silu(gate) * up
        # Per-expert w2: reshape to (*, n_experts, intermediate) then batch matmul
        hidden = hidden.view(*hidden.shape[:-1], self.config.n_routed_experts, self.config.moe_intermediate_size)
        w2 = self.fused_w2.weight.view(
            self.config.n_routed_experts, self.config.hidden_size, self.config.moe_intermediate_size
        )
        expert_out = torch.einsum("...ei,ehi->...eh", hidden, w2).sum(-2)
        h = h + expert_out
        logits = self.lm_head(h)
        return logits.sum()

    @overload  # type:ignore
    def __call__(self, input_ids: torch.Tensor) -> torch.Tensor: ...  # type:ignore

    __call__ = nn.Module.__call__


# ─── Reference optimizer ─────────────────────────────────────────────────────


class ReferenceMuon(torch.optim.Optimizer):
    """Self-contained single-process reference for Muon + AdamW.

    Classifies parameters using the same rules as MuonConfig.build():
    - 2D tensors (excluding embed_tokens, lm_head, effectively-1D) → Muon
    - Conv/3D tensors and everything else → AdamW
    """

    FUSED_W1W3_PATTERNS = ("fused_w1w3",)
    OTHER_EXPERT_PATTERNS = ("fused_w2", "fused_w1", "fused_w3")

    NS_CONSTS = [
        (4.0848, -6.8946, 2.9270),
        (3.9505, -6.3029, 2.6377),
        (3.7418, -5.5913, 2.3037),
        (2.8769, -3.1427, 1.2046),
        (2.8366, -3.0525, 1.2012),
    ]

    def __init__(
        self,
        model: ToyMoEModel,
        lr: float,
        mu: float,
        weight_decay: float,
        epsilon: float,
        betas: tuple[float, float] = (0.9, 0.95),
        *,
        newton_schulz_func: Callable | None = None,
    ):
        self._newton_schulz_func = newton_schulz_func
        n_routed_experts = model.config.n_routed_experts
        muon_groups: list[dict] = []
        adamw_params: list[nn.Parameter] = []

        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            is_muon = p.ndim == 2 and "embed_tokens" not in name and "lm_head" not in name and p.numel() not in p.shape
            if is_muon:
                ne = self._get_num_experts(name, n_routed_experts)
                muon_groups.append(
                    {
                        "params": [p],
                        "type": "muon",
                        "num_experts": ne,
                        "base_lr": lr,
                        "lr": lr * self._rms_lr_ratio(p, ne),
                    }
                )
            else:
                adamw_params.append(p)

        super().__init__(
            muon_groups + [{"params": adamw_params, "type": "adamw", "base_lr": lr, "lr": lr}],
            {"mu": mu, "weight_decay": weight_decay, "epsilon": epsilon, "betas": betas},
        )

    @staticmethod
    def _rms_lr_ratio(p: nn.Parameter, num_experts: int) -> float:
        A = p.shape[-2] // num_experts
        B = p.shape[-1]
        return 0.2 * math.sqrt(max(A, B))

    @classmethod
    def _get_num_experts(cls, name: str, n_routed_experts: int) -> int:
        if any(pat in name for pat in cls.FUSED_W1W3_PATTERNS):
            return 2 * n_routed_experts
        elif any(pat in name for pat in cls.OTHER_EXPERT_PATTERNS):
            return n_routed_experts
        return 1

    @overload
    def step(self, closure: None = None) -> None: ...

    @overload
    def step(self, closure: Callable[[], float]) -> float: ...

    @torch.no_grad()
    def step(self, closure: Callable[[], float] | None = None) -> float | None:
        for group in self.param_groups:
            lr = group["lr"]
            mu = group["mu"]
            wd = group["weight_decay"]
            eps = group["epsilon"]
            beta1, beta2 = group["betas"]

            for p in group["params"]:
                if p.grad is None:
                    continue

                state = self.state[p]
                if group["type"] == "muon":
                    if len(state) == 0:
                        state["momentum"] = torch.zeros_like(p.data, dtype=torch.float32)

                    mom = state["momentum"]
                    num_experts = group["num_experts"]
                    g = p.grad.to(dtype=torch.float32)

                    # Momentum + Nesterov
                    mom.mul_(mu).add_(g)
                    U = mom * mu + g

                    # Newton-Schulz orthogonalization
                    X = U.to(dtype=torch.bfloat16)
                    N = X.size(-1)
                    X = X.view(num_experts, -1, N)
                    if self._newton_schulz_func is not None:
                        # Keep per-parameter grouping/momentum/decay independent of production;
                        # share only the selected mathematical kernel for integration checks.
                        X = self._newton_schulz_func(X, epsilon=eps)
                    else:
                        need_transpose = X.size(-2) > X.size(-1)
                        if need_transpose:
                            X = X.mT
                        X = X / (X.norm(dim=(-2, -1), keepdim=True) + eps)
                        for a, b, c in self.NS_CONSTS:
                            A = X @ X.mT
                            B = b * A + c * (A @ A)
                            X = a * X + B @ X
                        if need_transpose:
                            X = X.mT
                    X = X.reshape(U.shape)

                    # Weight decay (uses base_lr, not adjusted_lr)
                    base_lr = group["base_lr"]
                    p.data.mul_(1 - base_lr * wd)
                    # Update: multiply in bf16 (matches production _foreach_mul_ on bf16)
                    X.mul_(lr)
                    p.data.sub_(X)

                else:  # AdamW
                    if len(state) == 0:
                        state["exp_avg"] = torch.zeros_like(p.data, dtype=torch.float32)
                        state["exp_avg_sq"] = torch.zeros_like(p.data, dtype=torch.float32)
                        state["step"] = 0

                    state["step"] += 1
                    m, v = state["exp_avg"], state["exp_avg_sq"]
                    g = p.grad.float()

                    m.mul_(beta1).add_(g, alpha=1 - beta1)
                    v.mul_(beta2).addcmul_(g, g, value=1 - beta2)

                    bc1 = 1 - beta1 ** state["step"]
                    bc2 = 1 - beta2 ** state["step"]
                    m_hat = m / bc1
                    v_hat = v / bc2

                    # Decoupled weight decay
                    p.data.mul_(1 - lr * wd)
                    p.data.addcdiv_(m_hat, v_hat.sqrt() + eps, value=-lr)


# ─── Test: single-GPU correctness ───────────────────────────────────────────


def test_muon_clip_grad_mode_defaults_to_adamw_only():
    assert MuonConfig().clip_grad_mode == "adamw_only"


class TestMuonConfigBackend:
    """Muon 配置到优化器的参数传递。"""

    def test_muon_nesterov_build(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # 默认开启 Nesterov，显式关闭时优化器默认值和各参数组应一起切换。
        monkeypatch.setattr(dist, "get_rank", lambda: 0)
        model = ToyMoEModelConfig(compile_cfg=False, n_routed_experts=1).build()
        for config, expected in ((MuonConfig(), True), (MuonConfig(nesterov=False), False)):
            optimizer = config.build(model)
            assert optimizer.defaults["nesterov"] is expected
            assert all(group["nesterov"] is expected for group in optimizer.param_groups)

    def test_muon_use_triton_defaults_to_false(self) -> None:
        assert MuonConfig().use_triton is False

    @pytest.mark.parametrize("use_triton", [False, True])
    def test_muon_use_triton_build(self, use_triton: bool, monkeypatch: pytest.MonkeyPatch) -> None:
        # A single expert avoids DTensor subgroup setup in this CPU construction test.
        # Real sharded MoE updates are covered by test_triton_optimizer_step below.
        monkeypatch.setattr(dist, "get_rank", lambda: 0)
        model = ToyMoEModelConfig(compile_cfg=False, n_routed_experts=1).build()
        optimizer = MuonConfig(use_triton=use_triton).build(model)
        expected = zeropower_via_newtonschulz5
        if use_triton:
            from xtuner.v1.optim.newton_schulz_triton import newton_schulz_triton

            expected = newton_schulz_triton
        assert optimizer._newton_schulz_func is expected
        assert {p for group in optimizer.param_groups for p in group["params"]} == set(model.parameters())


def test_muon_remainder_strategy_validation():
    param = nn.Parameter(torch.empty(2, 2))

    with pytest.raises(ValueError, match="Invalid remainder_strategy"):
        Muon([param], remainder_strategy="invalid")  # type: ignore[arg-type]


def test_muon_remainder_strategy_defaults_to_pad_all2all():
    param = nn.Parameter(torch.empty(2, 2))

    assert MuonConfig().remainder_strategy == "pad_all2all"
    assert Muon([param])._remainder_strategy == "pad_all2all"
    # Without all-to-all, AGRS is the only remainder path available.
    assert Muon([param], enable_all2all=False)._remainder_strategy == "agrs"


class TestMuonHostLoad:
    """Restore moments on the host while preserving optimizer state and hooks."""

    @pytest.mark.gpu
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
    def test_large_adamw_swap_step(self) -> None:
        # 大矩阵末块不满，连续两步核对更新、锁页状态、常驻小参数和显存峰值。
        large = nn.Parameter(torch.randn(8193, 8192, device="cuda"))
        small = nn.Parameter(torch.randn(13, device="cuda"))
        params = [small, large]
        reference = [nn.Parameter(p.detach().clone()) for p in params]
        optimizer = Muon(
            [{"params": params, "algorithm": "adamw"}],
            swap_optimizer=True,
            swap_optimizer_bytes=large.nbytes,
        )
        resident = Muon([{"params": reference, "algorithm": "adamw"}])
        for _ in range(2):
            for param, expected in zip(params, reference):
                param.grad = torch.randn_like(param)
                expected.grad = param.grad
            resident.step()
            torch.cuda.reset_peak_memory_stats()
            baseline = torch.cuda.memory_allocated()
            optimizer.step()
            peak = torch.cuda.max_memory_allocated() - baseline
            assert peak < 2 * large.nbytes, (peak, large.nbytes)
            for param, expected in zip(params, reference):
                assert torch.equal(param, expected)
                for key in ("momentum", "variance"):
                    actual = optimizer.state[param][key]
                    if param is large:
                        assert actual.is_pinned()
                    else:
                        assert actual.is_cuda
                    assert torch.equal(actual.to(expected.device), resident.state[expected][key])

    def test_prepare_swapped_state_without_a_step(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # 准备 DCP 目标缓冲区时跳过冻结参数且不推进步数。
        monkeypatch.setattr("xtuner.v1.optim.muon._empty_host_moment", torch.empty_like)
        x = nn.Parameter(torch.randn(4, 5))
        y = nn.Parameter(torch.randn(3))
        frozen = nn.Parameter(torch.empty(1), requires_grad=False)
        opt = Muon(
            [{"params": [x], "algorithm": "muon"}, {"params": [y, frozen], "algorithm": "adamw"}],
            swap_optimizer=True,
            swap_optimizer_bytes=1,
        )
        assert not opt.state
        assert opt.prepare_for_dcp_load()
        assert opt.keeps_state_on_host(x) and not opt.keeps_state_on_host(y)
        assert set(opt.state[x]) == {"momentum", "lr_ratio"}
        assert set(opt.state[y]) == {"momentum", "variance"}
        assert frozen not in opt.state
        assert x.grad is None and y.grad is None
        assert all(group["step"] == 0 for group in opt.param_groups)
        moment = opt.state[x]["momentum"]
        moment.fill_(3)
        assert opt.prepare_for_dcp_load()
        assert opt.state[x]["momentum"] is moment
        assert torch.equal(moment, torch.full_like(x, 3))

    def test_external_state_hooks_and_retry(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # 普通状态字典保留加载钩子，失败后可以重试。
        # Pinning and real device placement are checked by the FSDP round trip below.
        monkeypatch.setattr("xtuner.v1.optim.muon._empty_host_moment", torch.empty_like)
        x = nn.Parameter(torch.empty(5, 3))
        y = nn.Parameter(torch.empty(2))
        optimizer = Muon(
            [
                {"params": [x], "algorithm": "muon", "clip_grad": True},
                {"params": [y], "algorithm": "adamw"},
            ],
            swap_optimizer=True,
        )
        saved = optimizer.state_dict()
        saved["param_groups"][0].update(lr=0.25, step=5, params=["weight"])
        saved["param_groups"][1].update(step=5, params=["bias"])
        saved["state"] = {
            "weight": {"momentum": torch.ones_like(x, dtype=torch.float64), "lr_ratio": 0.5},
            "bias": {"momentum": torch.full_like(y, 2), "variance": torch.full_like(y, 3)},
        }
        events = []

        def before(_optim, payload):
            events.append("before")
            assert "momentum" in payload["state"]["weight"]
            return payload.copy()

        def after(optim):
            events.append("after")
            assert torch.equal(optim.state[y]["variance"], saved["state"]["bias"]["variance"])

        with optimizer.register_load_state_dict_pre_hook(before), optimizer.register_load_state_dict_post_hook(after):
            optimizer.load_state_dict(saved)
            assert optimizer.param_groups[0]["lr"] == 0.25
            assert optimizer.param_groups[0]["step"] == 5
            assert optimizer.param_groups[0]["clip_grad"]
            assert optimizer.state[x]["lr_ratio"] == 0.5
            original = optimizer.state[x]["momentum"]
            assert original.dtype == x.dtype and torch.equal(original, torch.ones_like(x))

            # A malformed late entry must leave earlier host buffers and the input dict untouched.
            saved["state"]["weight"]["momentum"].fill_(4)
            broken = copy.deepcopy(saved)
            broken["state"]["bias"]["variance"] = torch.ones(1)
            with pytest.raises(ValueError, match="variance"):
                optimizer.load_state_dict(broken)
            assert torch.equal(original, torch.ones_like(x))
            saved["state"]["bias"]["variance"].fill_(6)
            optimizer.load_state_dict(saved)
            assert optimizer.state[x]["momentum"] is original
            assert torch.equal(original, torch.full_like(x, 4))
        assert events == ["before", "after", "before", "before", "after"]
        assert saved["state"]["weight"]["momentum"].dtype == torch.float64
        assert "clip_grad" not in saved["param_groups"][0]
        optimizer.load_state_dict({**saved, "state": {}})
        assert not optimizer.state

    def test_disabled_or_zero_budget_keeps_torch_loading(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # 禁用或零预算时保留原有加载行为。
        def unexpected(_):
            pytest.fail("allocated a host moment for a device state")

        monkeypatch.setattr("xtuner.v1.optim.muon._empty_host_moment", unexpected)
        for swap, budget in ((False, None), (True, 0)):
            param = nn.Parameter(torch.empty(3, 3))
            optimizer = Muon([param], swap_optimizer=swap, swap_optimizer_bytes=budget)
            assert not optimizer.prepare_for_dcp_load() and not optimizer.state
            saved = optimizer.state_dict()
            saved["state"][0] = {"momentum": torch.ones_like(param, dtype=torch.float64)}
            optimizer.load_state_dict(saved)
            assert optimizer.state[param]["momentum"].dtype == param.dtype
            assert torch.equal(optimizer.state[param]["momentum"], torch.ones_like(param))


class TestMuonSingleGPU(DeterministicDDPTestCase):
    @property
    def world_size(self) -> int:
        return 1

    def test_swapped_local_expert_step(self) -> None:
        # 本卡独占的专家数无法均分，逐步检查参数和动量与常驻版本一致。
        self.create_pg("cuda")
        mesh = init_device_mesh("cuda", (1,), mesh_dim_names=("fsdp",))
        experts = 33
        data = torch.randn(experts * 1024, 4096, device="cuda")
        param = nn.Parameter(distribute_tensor(data, mesh, [Shard(0)]))
        expected = nn.Parameter(param.detach().clone())
        optimizer = Muon([{"params": [param], "num_experts": experts}], nesterov=True, swap_optimizer=True)
        resident = Muon([{"params": [expected], "num_experts": experts}], nesterov=True)
        for _ in range(2):
            param.grad = torch.randn_like(param)
            expected.grad = param.grad
            resident.step()
            torch.cuda.reset_peak_memory_stats()
            baseline = torch.cuda.memory_allocated()
            optimizer.step()
            extra = torch.cuda.max_memory_allocated() - baseline
            assert extra < 2 * data.nbytes, (extra, data.nbytes)
            assert torch.equal(param.to_local(), expected.to_local())
            momentum = optimizer.state[param]["momentum"].to_local()
            assert momentum.is_pinned()
            assert torch.equal(momentum.cuda(), resident.state[expected]["momentum"].to_local())

    def test_triton_optimizer_step(self) -> None:
        """Compare three sharded updates from identical gradients with an
        independent reference."""
        from xtuner.v1.optim.newton_schulz_triton import newton_schulz_triton

        self.create_pg("cuda")
        fsdp = FSDPConfig(param_dtype=torch.float32, reduce_dtype=torch.float32, torch_compile=False)
        for swap in (False, True):
            torch.manual_seed(42)
            model = ToyMoEModelConfig(compile_cfg=False).build().to("cuda")
            reference = copy.deepcopy(model)
            model.fully_shard(fsdp)
            expected_optimizer = ReferenceMuon(
                reference,
                lr=0.01,
                mu=0.95,
                weight_decay=0.1,
                epsilon=1e-8,
                newton_schulz_func=newton_schulz_triton,
            )
            optimizer = MuonConfig(lr=0.01, use_triton=True, swap_optimizer=swap).build(model)
            for step in range(3):
                # A known, changing gradient stream isolates optimizer state from
                # forward/reduction rounding; keep both optimizers alive for all steps.
                torch.manual_seed(1200 + step)
                for name, parameter in model.named_parameters():
                    full_gradient = torch.randn_like(reference.get_parameter(name))
                    reference.get_parameter(name).grad = full_gradient.clone()
                    parameter.grad = distribute_tensor(full_gradient, parameter.device_mesh, parameter.placements)
                expected_optimizer.step()
                optimizer.step()
                for name, parameter in model.named_parameters():
                    torch.testing.assert_close(
                        parameter.full_tensor(),
                        reference.get_parameter(name),
                        atol=1e-6,
                        rtol=1e-5,
                        msg=lambda message: f"step={step} {name}: {message}",
                    )
                for group in optimizer.param_groups:
                    if group["algorithm"] == "muon":
                        for parameter in group["params"]:
                            momentum = optimizer.state[parameter]["momentum"].to_local()
                            assert torch.count_nonzero(momentum) > 0
                            if swap:
                                assert momentum.device.type == "cpu" and momentum.is_pinned()
                optimizer.zero_grad()
                expected_optimizer.zero_grad()

    def test_muon_single_gpu_matches_reference(self):
        """On a single GPU, production Muon must match the reference for every
        parameter within tight tolerances (everything is fp32, no comms).

        fully_shard() is required even here: the production Muon optimizer assumes that parameters are DTensors and
        will fail on plain tensors. With world_size=1 it is a no-op sharding-wise.
        """
        self.create_pg("cuda")
        device = "cuda"

        LR = 0.01
        MU = 0.95
        WD = 0.01
        EPSILON = 1e-8
        BETAS = (0.9, 0.95)

        # ── Build two identical models ───────────────────────────────────────
        torch.manual_seed(42)
        config = ToyMoEModelConfig(compile_cfg=False)
        model = config.build().to(device)
        ref_model = copy.deepcopy(model)
        input_ids = torch.randint(0, config.vocab_size, (2, 8), device=device)

        # ── Reference path ───────────────────────────────────────────────────
        ref_loss = ref_model(input_ids)
        ref_loss.backward()
        ref_optim = ReferenceMuon(ref_model, lr=LR, mu=MU, weight_decay=WD, epsilon=EPSILON, betas=BETAS)
        ref_optim.step()

        # ── Production path ──────────────────────────────────────────────────
        fsdp_config = FSDPConfig(
            param_dtype=torch.float32,
            reduce_dtype=torch.float32,
            torch_compile=False,
        )
        model.fully_shard(fsdp_config)

        loss = model(input_ids)
        loss.backward()
        muon_config = MuonConfig(lr=LR, momentum=MU, weight_decay=WD, eps=EPSILON, betas=BETAS)
        optim = muon_config.build(model)
        optim.step()

        # ── Compare all parameters ───────────────────────────────────────────
        for (name, ref_p), (_, prod_p) in zip(ref_model.named_parameters(), model.named_parameters()):
            full = prod_p.data.full_tensor()  # type: ignore[attr-defined]
            abs_diff = (full - ref_p.data).abs()
            rel_diff = abs_diff / (ref_p.data.abs().clamp(min=1e-12))
            torch.testing.assert_close(
                full,
                ref_p.data,
                atol=1e-6,
                rtol=1e-5,
                msg=f"mismatch on '{name}': max_abs={abs_diff.max().item():.2e}, max_rel={rel_diff.max().item():.2e}",
            )

    @parametrize.parametrize("use_triton", [False, True])
    @parametrize.parametrize("swap_bytes", [None, "part"])
    @pytest.mark.gpu
    def test_swap_optimizer_matches_device_state_and_loads_pinned(self, use_triton: bool, swap_bytes) -> None:
        """Keep nonzero momentum and identical next updates across swap and DCP
        resume, with all of the state on the host or with only the largest part
        of it there."""
        self.create_pg("cuda")
        config = ToyMoEModelConfig(compile_cfg=False)
        fsdp = FSDPConfig(param_dtype=torch.float32, reduce_dtype=torch.float32, torch_compile=False)

        def build(seed: int, swap: bool, swap_bytes: int | None = None) -> tuple[ToyMoEModel, Muon]:
            torch.manual_seed(seed)
            model = config.build().to("cuda")
            model.fully_shard(fsdp)
            optimizer = MuonConfig(
                lr=0.01,
                weight_decay=0.01,
                swap_optimizer=swap,
                swap_optimizer_bytes=swap_bytes,
                use_triton=use_triton,
                offload_non_blocking=False,
            ).build(model)
            return model, optimizer

        model, optimizer = build(42, False)
        budget = None
        if swap_bytes is not None:
            # A budget that ends inside the batch of the four same-shape ``fcs`` matrices: everything
            # larger, then three of them, so that batch is updated partly from copies, partly in place.
            names = dict(model.named_parameters())
            sizes = {
                param: muon_state_bytes(param, group["algorithm"])
                for group in optimizer.param_groups
                for param in group["params"]
            }
            smallest = sizes[names["fcs.0.weight"]]
            budget = sum(size for size in sizes.values() if size > smallest) + 3 * smallest

        def on_host(current_optimizer: Muon) -> set[torch.Tensor]:
            """The parameters the budget keeps on the host: the largest first,
            until their state fills it; every parameter without a budget."""
            sized = sorted(
                (
                    (param, muon_state_bytes(param, group["algorithm"]))
                    for group in current_optimizer.param_groups
                    for param in group["params"]
                ),
                key=lambda item: -item[1],
            )
            chosen, kept = set(), 0
            for param, size in sized:
                if budget is not None and kept >= budget:
                    break
                chosen.add(param)
                kept += size
            return chosen

        def state_on(current_optimizer: Muon, parameter: torch.Tensor, key: str) -> torch.Tensor:
            """The parameter's optimizer state, on the host and pinned when the
            budget keeps it there, on the device otherwise."""
            actual = current_optimizer.state[parameter][key].to_local()
            host = parameter in on_host(current_optimizer)
            assert actual.device.type == ("cpu" if host else "cuda")
            assert actual.is_pinned() == host
            assert torch.count_nonzero(actual) > 0, key
            return actual

        swap_model, swap_optimizer = build(42, True, budget)
        if budget is not None:
            names = {param: name for name, param in swap_model.named_parameters()}
            on_host_names = {names[param] for param in on_host(swap_optimizer)}
            # The embedding and the head have two moments each and come first; the norms are last.
            assert {"embed_tokens.weight", "lm_head.weight"} <= on_host_names
            assert not {"norm.weight", "norm.bias"} & on_host_names
            assert sum(name.startswith("fcs.") for name in on_host_names) in (2, 3)
        for step in range(3):
            torch.manual_seed(step)
            input_ids = torch.randint(0, config.vocab_size, (1, 8), device="cuda")
            for current_model, current_optimizer in ((model, optimizer), (swap_model, swap_optimizer)):
                current_model(input_ids).backward()
                current_optimizer.step()
                current_optimizer.zero_grad()
            for p, q in zip(model.parameters(), swap_model.parameters()):
                assert torch.equal(p.to_local(), q.to_local())

        engine = object.__new__(TrainEngine)
        engine.optimizer = optimizer
        assert engine.put_optimizer_to_device("cpu") is True
        assert all(
            value.to_local().device.type == "cpu" and not value.to_local().is_pinned()
            for state in optimizer.state.values()
            for value in state.values()
            if isinstance(value, torch.Tensor)
        )
        assert engine.put_optimizer_to_device("cuda") is True
        assert engine.put_optimizer_to_device("cuda") is False
        engine.optimizer = swap_optimizer
        assert engine.put_optimizer_to_device("cpu") is False
        assert engine.put_optimizer_to_device("cuda") is False

        for group, swap_group in zip(optimizer.param_groups, swap_optimizer.param_groups):
            assert group["algorithm"] == swap_group["algorithm"]
            for p, q in zip(group["params"], swap_group["params"]):
                for key in ("momentum", "variance") if group["algorithm"] == "adamw" else ("momentum",):
                    actual = state_on(swap_optimizer, q, key)
                    assert torch.equal(optimizer.state[p][key].to_local().cpu(), actual.cpu())
            assert group["step"] == swap_group["step"] == 3

        loaded_model, loaded_optimizer = build(0, True, budget)
        assert not loaded_optimizer.state
        with tempfile.TemporaryDirectory() as directory:
            saved_engine = object.__new__(TrainEngine)
            saved_engine.model = swap_model
            saved_engine.model_cfg = swap_model.config
            saved_engine.optimizer = swap_optimizer
            saved_engine.save_dcp(Path(directory) / "checkpoint")

            loaded_engine = object.__new__(TrainEngine)
            loaded_engine.model = loaded_model
            loaded_engine.model_cfg = loaded_model.config
            loaded_engine.optimizer = loaded_optimizer
            loaded_engine.has_freeze_params = False
            # DCP writes the swapped moments into the optimizer's pinned buffers.
            # Loading hyperparameters must not allocate a second set of these buffers.
            pinned = {}

            def capture_pinned(optim, _state):
                for param in on_host(optim):
                    for key, value in optim.state[param].items():
                        if key in ("momentum", "variance"):
                            pinned[param, key] = value

            with (
                loaded_optimizer.register_load_state_dict_pre_hook(capture_pinned),
                patch.object(loaded_optimizer, "step", side_effect=AssertionError("unexpected optimizer step")),
            ):
                loaded_engine.load_dcp(Path(directory) / "checkpoint")
            assert pinned
            for (param, key), previous in pinned.items():
                assert loaded_optimizer.state[param][key] is previous

        for p, q in zip(swap_model.parameters(), loaded_model.parameters()):
            assert torch.equal(p.to_local(), q.to_local())
        for group, loaded_group in zip(optimizer.param_groups, loaded_optimizer.param_groups):
            assert loaded_group["step"] == group["step"] == 3
            for p, q in zip(group["params"], loaded_group["params"]):
                for key in ("momentum", "variance") if group["algorithm"] == "adamw" else ("momentum",):
                    actual = state_on(loaded_optimizer, q, key)
                    assert torch.equal(optimizer.state[p][key].to_local().cpu(), actual.cpu())

        before_resume = [p.to_local().detach().clone() for p in loaded_model.parameters()]
        input_ids = torch.randint(0, config.vocab_size, (1, 8), device="cuda")
        for current_model, current_optimizer in (
            (model, optimizer),
            (swap_model, swap_optimizer),
            (loaded_model, loaded_optimizer),
        ):
            current_model(input_ids).backward()
            current_optimizer.step()
            current_optimizer.zero_grad()
        assert any(not torch.equal(p.to_local(), old) for p, old in zip(loaded_model.parameters(), before_resume))
        for p, q, restored in zip(model.parameters(), swap_model.parameters(), loaded_model.parameters()):
            assert torch.equal(p.to_local(), q.to_local())
            assert torch.equal(q.to_local(), restored.to_local())
        for group, swap_group, loaded_group in zip(
            optimizer.param_groups, swap_optimizer.param_groups, loaded_optimizer.param_groups
        ):
            assert group["step"] == swap_group["step"] == loaded_group["step"] == 4
            for p, q, restored in zip(group["params"], swap_group["params"], loaded_group["params"]):
                for key in ("momentum", "variance") if group["algorithm"] == "adamw" else ("momentum",):
                    expected = optimizer.state[p][key].to_local().cpu()
                    for current_optimizer, parameter in ((swap_optimizer, q), (loaded_optimizer, restored)):
                        assert torch.equal(state_on(current_optimizer, parameter, key).cpu(), expected), key

    @parametrize.parametrize("policy", ["default", "pageable", "swap"])
    def test_adamw_state_device_policy(self, policy: str):
        """AdamW moves existing state; SwapAdamW keeps its pinned state on the
        host."""
        self.create_pg("cuda")
        model = ToyMoEModelConfig(compile_cfg=False).build().to("cuda")
        swap = policy == "swap"
        config = AdamWConfig(lr=0.01, swap_optimizer=swap)
        if policy == "pageable":
            config.offload_non_blocking = False
        optimizer = config.build(model)
        assert isinstance(optimizer, SwapAdamW if swap else AdamW)
        for group in optimizer.param_groups:
            for param in group["params"]:
                param.grad = torch.ones_like(param)
        optimizer.step()

        engine = object.__new__(TrainEngine)
        engine.optimizer = optimizer
        values = {
            (param, key): value.detach().cpu().clone()
            for param, state in optimizer.state.items()
            for key, value in state.items()
            if isinstance(value, torch.Tensor)
        }
        assert engine.put_optimizer_to_device("cpu") is not swap
        assert all(
            value.device.type == "cpu"
            for state in optimizer.state.values()
            for value in state.values()
            if isinstance(value, torch.Tensor)
        )
        assert engine.put_optimizer_to_device("cpu") is False
        for state in optimizer.state.values():
            assert state["exp_avg"].is_pinned() == (policy != "pageable")
        assert engine.put_optimizer_to_device("cuda") is not swap
        assert engine.put_optimizer_to_device("cuda") is False
        for (param, key), expected in values.items():
            actual = optimizer.state[param][key]
            assert actual.device.type == ("cpu" if swap else "cuda")
            assert torch.equal(actual.cpu(), expected)

        for group in optimizer.param_groups:
            for param in group["params"]:
                param.grad = torch.ones_like(param)
        optimizer.step()

    @parametrize.parametrize("clip_grad_mode", ["all", "adamw_only"])
    def test_clip_grad_norm_respects_config(self, clip_grad_mode: Literal["all", "adamw_only"]):
        self.create_pg("cuda")
        device = "cuda"
        model = ToyMoEModelConfig(compile_cfg=False).build().to(device)
        model.fully_shard(
            FSDPConfig(
                param_dtype=torch.float32,
                reduce_dtype=torch.float32,
                torch_compile=False,
            )
        )

        optim_config = MuonConfig(max_grad_norm=1.0, clip_grad_mode=clip_grad_mode)
        optimizer = optim_config.build(model)
        total_squared = 0
        clipped_squared = 0
        initial_grad_values = {}
        for group in optimizer.param_groups:
            is_muon = group["algorithm"] == "muon"
            expected_clip_grad = clip_grad_mode == "all" or not is_muon
            assert group["clip_grad"] is expected_clip_grad
            grad_value = 2.0 if is_muon else 1.0
            for param in group["params"]:
                param.grad = torch.full_like(param, grad_value)
                initial_grad_values[id(param)] = grad_value
                total_squared += param.numel() * grad_value**2
                if expected_clip_grad:
                    clipped_squared += param.numel() * grad_value**2
            # The engine must consume only the generic policy, not optimizer-specific metadata.
            group["algorithm"] = "test"

        engine = object.__new__(TrainEngine)
        engine.model = model
        engine.optimizer = optimizer
        engine.optim_cfg = optim_config
        grad_norm = engine.clip_grad_norm()

        torch.testing.assert_close(grad_norm, torch.tensor(math.sqrt(total_squared), device=device))
        clip_coef = min(1.0, optim_config.max_grad_norm / (math.sqrt(clipped_squared) + 1e-6))
        for group in optimizer.param_groups:
            for param in group["params"]:
                grad_value = initial_grad_values[id(param)]
                expected = grad_value * clip_coef if group["clip_grad"] else grad_value
                torch.testing.assert_close(param.grad.to_local(), torch.full_like(param.grad.to_local(), expected))

    @parametrize.parametrize("muon_clip_grad", [True, False])
    def test_clip_grad_policy_is_preserved_on_load(self, muon_clip_grad: bool):
        muon_param = nn.Parameter(torch.empty(4, 4))
        adamw_param = nn.Parameter(torch.empty(4))
        optimizer = Muon(
            [
                {"params": [muon_param], "clip_grad": muon_clip_grad},
                {"params": [adamw_param], "algorithm": "adamw"},
            ]
        )
        expected_policy = [muon_clip_grad, True]
        assert [group["clip_grad"] for group in optimizer.param_groups] == expected_policy

        state_dict = optimizer.state_dict()
        assert all("clip_grad" not in group for group in state_dict["param_groups"])

        loaded_muon_clip_grad = not muon_clip_grad
        state_dict["param_groups"][0]["clip_grad"] = loaded_muon_clip_grad
        state_dict["param_groups"][1]["clip_grad"] = False
        optimizer.load_state_dict(state_dict)
        assert [group["clip_grad"] for group in optimizer.param_groups] == expected_policy
        assert [group["clip_grad"] for group in state_dict["param_groups"]] == [loaded_muon_clip_grad, False]

        optimizer.add_param_group({"params": [nn.Parameter(torch.empty(4, 4))]})
        assert optimizer.param_groups[-1]["clip_grad"] is False


# ─── Test: end-to-end FSDP ───────────────────────────────────────────────────


class TestMuonFSDP(DeterministicDDPTestCase):
    @property
    def world_size(self) -> int:
        return 4

    @parametrize.parametrize("use_triton", [False, True])
    @parametrize.parametrize(
        "enable_all2all,remainder_strategy",
        [(True, "agrs"), (False, "agrs"), (True, "pad_all2all"), (True, "ragged_all_to_all")],
    )
    def test_muon_fsdp_matches_reference(
        self,
        enable_all2all: bool,
        remainder_strategy: Literal["agrs", "pad_all2all", "ragged_all_to_all"],
        use_triton: bool,
    ) -> None:
        """One Muon step on a fully-sharded model must match the single-process
        reference for every parameter, across all param categories.

        Each rank processes a different sample (as in real DDP/FSDP training). The reference processes all samples and
        averages the loss to produce equivalent gradients.
        """
        self.create_pg("cuda")
        device = "cuda"
        rank = dist.get_rank()
        ws = dist.get_world_size()

        LR = 0.01
        MU = 0.95
        WD = 0.01
        EPSILON = 1e-8
        BETAS = (0.9, 0.95)
        PARITY_ATOL = 2e-4
        PARITY_RTOL = 1e-5

        # ── Build model on every rank, then broadcast rank-0 weights ─────────
        torch.manual_seed(42)
        config = ToyMoEModelConfig(compile_cfg=False)
        model = config.build().to(device)
        for p in model.parameters():
            dist.broadcast(p.data, src=0)

        ref_model = copy.deepcopy(model)

        # ── Generate input data on rank 0 and scatter ────────────────────────
        if rank == 0:
            torch.manual_seed(7)
            all_input_ids = torch.randint(0, config.vocab_size, (ws, 8), device=device)
        else:
            all_input_ids = torch.empty(ws, 8, dtype=torch.long, device=device)
        dist.broadcast(all_input_ids, src=0)

        # Each rank gets its own sample
        local_input_ids = all_input_ids[rank : rank + 1]

        # ── Reference: forward all samples, average loss ─────────────────────
        ref_loss = ref_model(all_input_ids) / ws
        ref_loss.backward()

        ns_kernel = None
        if use_triton:
            from xtuner.v1.optim.newton_schulz_triton import newton_schulz_triton

            ns_kernel = newton_schulz_triton
        ref_optim = ReferenceMuon(
            ref_model,
            lr=LR,
            mu=MU,
            weight_decay=WD,
            epsilon=EPSILON,
            betas=BETAS,
            newton_schulz_func=ns_kernel,
        )
        ref_optim.step()

        # ── Fully shard the test model (production path) ─────────────────────
        fsdp_config = FSDPConfig(
            param_dtype=torch.float32,
            reduce_dtype=torch.float32,
            torch_compile=False,
        )
        model.fully_shard(fsdp_config)

        # ── Forward + backward on sharded model (each rank sees its sample) ──
        fsdp_loss = model(local_input_ids)
        fsdp_loss.backward()

        # ── Production Muon optimizer step ────────────────────────────────────
        muon_config = MuonConfig(
            lr=LR,
            momentum=MU,
            weight_decay=WD,
            eps=EPSILON,
            betas=BETAS,
            enable_all2all=enable_all2all,
            remainder_strategy=remainder_strategy,
            use_triton=use_triton,
        )
        optim = muon_config.build(model)
        assert optim._newton_schulz_func is (ns_kernel if use_triton else zeropower_via_newtonschulz5)
        muon_module = importlib.import_module("xtuner.v1.optim.muon")
        with patch.object(muon_module, "muon_update_batch_async", wraps=muon_module.muon_update_batch_async) as tasks:
            optim.step()
            observed = {call.kwargs["comm_strategy"] for call in tasks.call_args_list}
        expected_strategies = {"local", "subgroup_allgather"}
        if enable_all2all:
            expected_strategies.add("all_to_all")
            if remainder_strategy != "pad_all2all":
                expected_strategies.add(remainder_strategy)
        else:
            expected_strategies.add("agrs")
        assert observed == expected_strategies

        # ── Compare all parameters ───────────────────────────────────────────
        for (name, ref_p), (_, fsdp_p) in zip(ref_model.named_parameters(), model.named_parameters()):
            full = fsdp_p.data.full_tensor()  # type: ignore[attr-defined]
            abs_diff = (full - ref_p.data).abs()
            rel_diff = abs_diff / (ref_p.data.abs().clamp(min=1e-12))
            torch.testing.assert_close(
                full,
                ref_p.data,
                # FSDP reduction and the single-process reference use different
                # FP32 reduction orders, then Muon rounds the update to bf16.
                atol=PARITY_ATOL,
                rtol=PARITY_RTOL,
                msg=f"mismatch on '{name}': max_abs={abs_diff.max().item():.2e}, max_rel={rel_diff.max().item():.2e}",
            )

    @parametrize.parametrize("use_triton", [False, True])
    @parametrize.parametrize("rows", [8, 6])
    def test_muon_remainder_batch_skips_idle_ranks(self, rows: int, use_triton: bool) -> None:
        """A remainder batch exchanges only its real matrices: the ranks that assemble one
        orthogonalize it, the rest stay idle instead of running Newton-Schulz on zero padding.

        rows=8 shards evenly over 4 ranks; rows=6 shards as 2/2/2/0, so the split sizes carry
        both a short batch and a rank with no shard at all.
        """
        self.create_pg("cuda")
        rank = dist.get_rank()
        device = torch.device("cuda", rank % torch.cuda.device_count())
        ns_kernel = zeropower_via_newtonschulz5
        if use_triton:
            from xtuner.v1.optim.newton_schulz_triton import newton_schulz_triton

            ns_kernel = newton_schulz_triton
        mesh = init_device_mesh("cuda", (4,), mesh_dim_names=("muon_ragged.fsdp",))

        world_size = mesh.size(0)
        cols = 4
        remainder = 2  # fewer params than ranks -> a remainder batch
        # DTensor chunks dim 0 into ceil(rows / world_size) pieces.
        chunk = -(-rows // world_size)
        start = min(rank * chunk, rows)
        stop = min(start + chunk, rows)

        params = []
        expected_params = []
        for index in range(remainder):
            values = torch.arange(rows * cols, dtype=torch.float32, device=device).reshape(rows, cols)
            initial = (values / (rows * cols) + index * 0.25).to(torch.bfloat16)
            gradient = torch.sin(values * 0.17 + index).to(torch.bfloat16)

            param = nn.Parameter(distribute_tensor(initial, mesh, (Shard(0),)))
            param.grad = distribute_tensor(gradient, mesh, (Shard(0),))
            params.append(param)
            expected_params.append(initial - ns_kernel(gradient, epsilon=1e-7) * 0.01)

        ns_calls: list[tuple[int, ...]] = []

        def track_newton_schulz(x: torch.Tensor, epsilon: torch.Tensor) -> torch.Tensor:
            """Record real kernel calls without replacing the selected backend.

            Args:
                x (torch.Tensor): Reconstructed matrix [rows, cols] on this rank.
                epsilon (torch.Tensor): Scalar normalization epsilon.

            Returns:
                torch.Tensor: Orthogonalized matrix with the same shape as x.
            """
            ns_calls.append(tuple(x.shape))
            return ns_kernel(x, epsilon=epsilon)

        optimizer = Muon(
            params,
            lr=0.01,
            weight_decay=0.0,
            epsilon=1e-7,
            adjust_lr="none",
            use_triton=use_triton,
            remainder_strategy="ragged_all_to_all",
        )
        assert optimizer._newton_schulz_func is ns_kernel
        with patch.object(optimizer, "_newton_schulz_func", side_effect=track_newton_schulz):
            optimizer.step()

        # One whole matrix per assembling rank; the padded exchange would instead have every
        # rank orthogonalize one, two of them all zeros.
        assert ns_calls == ([(rows, cols)] if rank < remainder else [])

        for param, expected in zip(params, expected_params):
            torch.testing.assert_close(
                param.data.to_local(),  # type: ignore[attr-defined]
                expected[start:stop],
                atol=1e-2,
                rtol=1e-2,
            )

    @parametrize.parametrize("use_triton", [False, True])
    def test_muon_moe_uses_subgroup_allgather_when_params_fill_a_batch(self, use_triton: bool) -> None:
        """MoE params whose experts span an FSDP sub-group must take the sub-
        group all-gather path even when there are enough of them to fill a full
        batch.

        Regression: the sub-group path used to be gated on ``len(params) < fsdp_size``, so a
        deep MoE model (many layers -> many same-shape expert params) fell back to the
        full-group all-to-all, which reconstructs the whole multi-expert matrix on one rank.
        """
        self.create_pg("cuda")
        rank = dist.get_rank()
        device = torch.device("cuda", rank % torch.cuda.device_count())
        ns_kernel = zeropower_via_newtonschulz5
        if use_triton:
            from xtuner.v1.optim.newton_schulz_triton import newton_schulz_triton

            ns_kernel = newton_schulz_triton
        mesh = init_device_mesh("cuda", (4,), mesh_dim_names=("muon_subgroup.fsdp",))

        fsdp_size = mesh.size(0)
        num_experts, rows, cols = 2, 8, 4  # 2 experts over 4 ranks -> sub-groups of 2 ranks

        # As many params as ranks: exactly one full batch, which used to force all-to-all.
        params = []
        expected_params = []
        for index in range(fsdp_size):
            values = torch.arange(rows * cols, dtype=torch.float32, device=device).reshape(rows, cols)
            initial = (values / (rows * cols) + index * 0.25).to(torch.bfloat16)
            gradient = torch.sin(values * 0.17 + index).to(torch.bfloat16)

            param = nn.Parameter(distribute_tensor(initial, mesh, (Shard(0),)))
            param.grad = distribute_tensor(gradient, mesh, (Shard(0),))
            params.append(param)

            # Independent expert slicing, not the production layout helper.
            update = torch.cat([ns_kernel(expert, epsilon=1e-7) for expert in gradient.chunk(num_experts)])
            expected_params.append(initial - update * 0.01)

        ns_calls: list[tuple[int, ...]] = []

        def track_newton_schulz(x: torch.Tensor, epsilon: torch.Tensor) -> torch.Tensor:
            """Record real kernel calls without replacing the selected backend.

            Args:
                x (torch.Tensor): Reconstructed matrix [rows, cols] on this rank.
                epsilon (torch.Tensor): Scalar normalization epsilon.

            Returns:
                torch.Tensor: Orthogonalized matrix with the same shape as x.
            """
            ns_calls.append(tuple(x.shape))
            return ns_kernel(x, epsilon=epsilon)

        optimizer = Muon(
            [{"params": params, "num_experts": num_experts}],
            lr=0.01,
            weight_decay=0.0,
            epsilon=1e-7,
            adjust_lr="none",
            use_triton=use_triton,
        )
        assert optimizer._newton_schulz_func is ns_kernel
        with patch.object(optimizer, "_newton_schulz_func", side_effect=track_newton_schulz):
            optimizer.step()

        # Sub-group all-gather reconstructs one complete expert per param on every rank;
        # all-to-all would instead hand a single rank the whole (rows, cols) matrix.
        # Sub-group path reconstructs one expert matrix per param (2D, not a batch).
        assert ns_calls == [(rows // num_experts, cols)] * len(params)

        local_rows = rows // fsdp_size
        for param, expected in zip(params, expected_params):
            torch.testing.assert_close(
                param.data.to_local(),  # type: ignore[attr-defined]
                expected[rank * local_rows : (rank + 1) * local_rows],
                atol=1e-2,
                rtol=1e-2,
            )

    @parametrize.parametrize("use_triton", [False, True])
    @parametrize.parametrize("remainder_strategy", ["agrs", "pad_all2all", "ragged_all_to_all"])
    def test_muon_ep_fsdp_uses_batch_specific_fsdp_global_dimension(
        self, remainder_strategy: Literal["agrs", "pad_all2all", "ragged_all_to_all"], use_triton: bool
    ) -> None:
        """EP+FSDP must use each batch's FSDP-visible global dimension."""
        self.create_pg("cuda")
        rank = dist.get_rank()
        device = torch.device("cuda", rank % torch.cuda.device_count())
        ns_kernel = zeropower_via_newtonschulz5
        if use_triton:
            from xtuner.v1.optim.newton_schulz_triton import newton_schulz_triton

            ns_kernel = newton_schulz_triton
        mesh = init_device_mesh(
            "cuda",
            (2, 2),
            mesh_dim_names=("muon_regression.fsdp", "muon_regression.ep"),
        )

        fsdp_size, ep_size = mesh.size(0), mesh.size(1)
        cols, num_experts = 4, 6
        params = []
        expected_params = []
        ns_shapes: list[tuple[int, ...]] = []
        coordinate = mesh.get_coordinate()
        assert coordinate is not None
        fsdp_rank, ep_rank = coordinate

        for index, global_rows in enumerate((12, 24)):
            local_rows = global_rows // (fsdp_size * ep_size)
            values = torch.arange(global_rows * cols, dtype=torch.float32, device=device).reshape(global_rows, cols)
            initial = (values / (global_rows * cols) + index * 0.25).to(torch.bfloat16)
            gradient = torch.sin(values * 0.17 + index).to(torch.bfloat16)

            param = nn.Parameter(distribute_tensor(initial, mesh, (Shard(0), Shard(0))))
            param.grad = distribute_tensor(gradient, mesh, (Shard(0), Shard(0)))
            params.append(param)

            expected = initial.clone()
            gradient_by_mesh = gradient.view(fsdp_size, ep_size, local_rows, cols)
            expected_by_mesh = expected.view(fsdp_size, ep_size, local_rows, cols)
            for reference_ep_rank in range(ep_size):
                ep_gradient = gradient_by_mesh[:, reference_ep_rank].reshape(fsdp_size * local_rows, cols)
                ep_update = torch.cat(
                    [ns_kernel(expert, epsilon=1e-7) for expert in ep_gradient.chunk(num_experts // ep_size)]
                )
                expected_by_mesh[:, reference_ep_rank].sub_(ep_update.reshape(fsdp_size, local_rows, cols) * 0.01)
            expected_params.append(expected)

        def track_newton_schulz(x: torch.Tensor, epsilon: torch.Tensor) -> torch.Tensor:
            """Record the real expert-batch call on the assembling rank.

            Args:
                x (torch.Tensor): Reconstructed local expert batch [experts, rows, cols].
                epsilon (torch.Tensor): Scalar normalization epsilon.

            Returns:
                torch.Tensor: Orthogonalized batch with the same layout as x.
            """
            ns_shapes.append(tuple(x.shape))
            return ns_kernel(x, epsilon=epsilon)

        optimizer = Muon(
            [{"params": params, "num_experts": num_experts}],
            lr=0.01,
            weight_decay=0.0,
            epsilon=1e-7,
            adjust_lr="none",
            use_triton=use_triton,
            enable_all2all=True,
            remainder_strategy=remainder_strategy,
        )
        assert optimizer._newton_schulz_func is ns_kernel
        with patch.object(optimizer, "_newton_schulz_func", side_effect=track_newton_schulz):
            optimizer.step()

        # AGRS (selective Newton-Schulz) and the ragged exchange (nothing sent to the idle rank)
        # leave the batch to the rank that assembles it; padding hands every rank a matrix.
        if remainder_strategy == "pad_all2all" or fsdp_rank == 0:
            assert sorted(ns_shapes) == [(3, 2, cols), (3, 4, cols)]
        else:
            assert not ns_shapes

        for param, expected in zip(params, expected_params):
            global_rows = expected.size(0)
            local_rows = global_rows // (fsdp_size * ep_size)
            expected_local = expected.view(fsdp_size, ep_size, local_rows, cols)[fsdp_rank, ep_rank]
            torch.testing.assert_close(
                param.data.to_local(),  # type: ignore[attr-defined]
                expected_local,
                atol=1e-2,
                rtol=1e-2,
            )
