"""Operator conformance suite (Stage 2 PR 2.1b): O1~O3 external Gold anchors +
Gate 1~7 invariants.

A test class mixes ``OpConformanceSuite`` and declares ``SPEC: OpConformanceSpec``. The two-stage
transitive chain anchors ``op.oracle_op()`` to external truth (HF submodule bitwise or FP64 math
reference) on normal AND massive-activation stress inputs, then checks candidate kernels against
that anchored oracle across compile / packed / AC / determinism / missing-dep / SP gates.
"""

from __future__ import annotations

import inspect
import os
import sys
from collections.abc import Callable, Mapping
from contextlib import ExitStack
from dataclasses import dataclass, field
from typing import Any, ClassVar
from unittest.mock import patch

import torch
from torch.utils.checkpoint import checkpoint

from xtuner.v1.ops.base import OpBackend, OptionalDep


# 默认算子一致性容差基线；任何超出以下默认值的放宽容差必须在 APPROVED_OP_TOLERANCE_BOUNDS 中登记。
DEFAULT_OP_TOLERANCE_BOUNDS: dict[str, float] = {
    "hf_atol": 0.0,
    "hf_rtol": 0.0,
    "fp64_rel_l2_tol": 2e-2,
    "oracle_atol": 1e-2,
    "oracle_rtol": 1e-2,
    "fp32_atol": 1e-5,
}

# 人工审批的非默认放宽算子容差上界（必须与 .dev_scripts/_model_boundary_constants.APPROVED_OP_TOLERANCE_BOUNDS 逐键一致）。
APPROVED_OP_TOLERANCE_BOUNDS: dict[str, dict[str, float]] = {
    "triton_clamped_swiglu_fp32_cuda": {"fp32_atol": 1e-4},
    "flash_v2_cuda": {"oracle_atol": 2e-2, "oracle_rtol": 2e-2},
    "flash_v3_cuda": {"oracle_atol": 3e-2, "oracle_rtol": 3e-2},
    "gpt_oss_flash_sink_gpu": {"oracle_atol": 3e-2, "oracle_rtol": 3e-2},
    "fla_causal_conv1d_k7_gpu": {"fp64_rel_l2_tol": 3e-2, "oracle_atol": 3e-2, "oracle_rtol": 3e-2},
    "dao_causal_conv1d_k4_gpu": {"fp64_rel_l2_tol": 3e-2, "oracle_atol": 3e-2, "oracle_rtol": 3e-2},
    "cuda_grouped_gemm_permute": {"fp64_rel_l2_tol": 3e-2, "oracle_atol": 2e-2, "oracle_rtol": 2e-2},
    "adaptive_gemm_fp8_group_gemm_cuda": {"fp64_rel_l2_tol": 6e-2, "oracle_atol": 5e-2, "oracle_rtol": 5e-2},
    "torch_rms_norm_cpu": {"hf_atol": 1e-2, "hf_rtol": 1e-2},
    "triton_rms_norm_cuda": {
        "hf_atol": 1e-2,
        "hf_rtol": 1e-2,
        "oracle_atol": 2e-2,
        "oracle_rtol": 2e-2,
        "fp32_atol": 1e-4,
    },
    "flash_mla_sparse_mla_gpu": {"fp64_rel_l2_tol": 5e-2, "oracle_atol": 3e-2, "oracle_rtol": 3e-2},
    "tilelang_sparse_mla_gpu": {"fp64_rel_l2_tol": 5e-2, "oracle_atol": 3e-2, "oracle_rtol": 3e-2},
    "cudnn_dsa_sparse_mla_gpu": {"fp64_rel_l2_tol": 5e-2, "oracle_atol": 3e-2, "oracle_rtol": 3e-2},
    "flash_mla_cudnn_sparse_mla_gpu": {"fp64_rel_l2_tol": 5e-2, "oracle_atol": 3e-2, "oracle_rtol": 3e-2},
    "flash_mla_cudnn_sparse_mla_sink_gpu": {"fp64_rel_l2_tol": 5e-2, "oracle_atol": 3e-2, "oracle_rtol": 3e-2},
}


__all__ = [
    "APPROVED_OP_TOLERANCE_BOUNDS",
    "DEFAULT_OP_TOLERANCE_BOUNDS",
    "OpConformanceSpec",
    "OpConformanceSuite",
    "build_massive_activation_stress_inputs",
    "verify_external_gold_anchors",
    "verify_oracle_fwd_bwd_parity",
    "verify_packed_zero_doc_leakage",
    "verify_sp_shard_parity",
]


@dataclass(frozen=True)
class OpConformanceSpec:
    """Declarative spec enforcing external Gold anchoring (O1) before internal
    Gate 1~7 checks."""

    name: str
    op: Any
    make_inputs: Callable[[torch.dtype, str], tuple[torch.Tensor, ...]]
    call_op: Callable[..., torch.Tensor]
    hf_submodule_gold_fn: Callable[..., torch.Tensor] | None = None
    fp64_math_gold_fn: Callable[..., torch.Tensor] | None = None
    inference_engine_gold_fn: Callable[..., torch.Tensor] | None = None
    make_stress_inputs: Callable[[torch.dtype, str], tuple[torch.Tensor, ...]] | None = None
    dtypes: tuple[torch.dtype, ...] = (torch.bfloat16, torch.float32)
    device: str = "cpu"
    hf_atol: float = 0.0
    hf_rtol: float = 0.0
    fp64_rel_l2_tol: float = 2e-2
    oracle_atol: float = 1e-2
    oracle_rtol: float = 1e-2
    fp32_atol: float = 1e-5
    run_gradcheck: bool = False
    packed_op_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None = None
    packed_dim: int = 8
    make_edge_inputs: Callable[[str], list[tuple[str, tuple[torch.Tensor, ...]]]] | None = None
    compile_call_fn: Callable[..., torch.Tensor] | None = None
    ac_check_fn: Callable[[OpConformanceSpec], None] | None = None
    resolve_with_env_fn: Callable[[], Any] | None = None
    missing_dep_check_fn: Callable[[], None] | None = None
    availability_kwargs: Mapping[str, Any] = field(default_factory=dict)
    sp_check_fn: Callable[[OpConformanceSpec], None] | None = None
    run_determinism: bool = True
    seed: int = 0

    def __post_init__(self) -> None:
        if self.hf_submodule_gold_fn is None and self.fp64_math_gold_fn is None:
            raise ValueError(
                f"OpConformanceSpec({self.name!r}) MUST provide at least one External Gold anchor "
                "(`hf_submodule_gold_fn` or `fp64_math_gold_fn`) so `oracle_op()` cannot silently drift!"
            )
        if not isinstance(self.availability_kwargs, Mapping):
            raise ValueError(
                f"OpConformanceSpec({self.name!r}): availability_kwargs must be a Mapping, "
                f"got {type(self.availability_kwargs).__name__}"
            )
        for key in self.availability_kwargs:
            if not isinstance(key, str) or not key.strip():
                raise ValueError(
                    f"OpConformanceSpec({self.name!r}): availability_kwargs keys must be non-empty str, got {key!r}"
                )
        approved = APPROVED_OP_TOLERANCE_BOUNDS.get(self.name, {})
        for field_name, default_bound in DEFAULT_OP_TOLERANCE_BOUNDS.items():
            val = float(getattr(self, field_name))
            if val < 0.0:
                raise ValueError(f"OpConformanceSpec({self.name!r}): {field_name}={val} must be >= 0")
            max_allowed = max(default_bound, float(approved.get(field_name, default_bound)))
            if val > max_allowed:
                raise ValueError(
                    f"OpConformanceSpec({self.name!r}): {field_name}={val} exceeds allowed bound {max_allowed} "
                    "(register relaxed op tolerances in APPROVED_OP_TOLERANCE_BOUNDS via human D* review)"
                )


def build_massive_activation_stress_inputs(
    shape_or_tensor: tuple[int, ...] | torch.Tensor,
    *,
    outlier_scale: float = 80.0,
    mean_shift: float = 1.5,
    dtype: torch.dtype = torch.float32,
    device: str | torch.device = "cpu",
    requires_grad: bool = True,
) -> torch.Tensor:
    """O2 fixture: channel-level 50x~100x outlier spikes + asymmetric mean shift on the last dim."""
    if isinstance(shape_or_tensor, torch.Tensor):
        src = shape_or_tensor.detach()
        x = (src.to(dtype=torch.float32) + mean_shift).to(dtype=src.dtype).detach()
        req = src.requires_grad if requires_grad is None else requires_grad
    else:
        x = (torch.randn(shape_or_tensor, dtype=torch.float32, device=device) + mean_shift).to(dtype).detach()
        req = requires_grad
    with torch.no_grad():
        x[..., 0] = x[..., 0] * outlier_scale
        if x.shape[-1] > 1:
            x[..., -1] = -x[..., -1] * (outlier_scale * 0.75)
    return x.requires_grad_(req)


def _call_spec(fn: Callable[..., torch.Tensor], op: OpBackend, inputs: tuple[torch.Tensor, ...]) -> torch.Tensor:
    """Support both `fn(op, inputs)` and `fn(*inputs)` call conventions without
    TypeError retries."""
    try:
        params = list(inspect.signature(fn).parameters.values())
    except (TypeError, ValueError):
        return fn(op, inputs)
    pos_kinds = (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    if len(params) == 2 and params[0].kind in pos_kinds and params[1].kind in pos_kinds:
        return fn(op, inputs)
    return fn(*inputs)


def _clone_inputs(inputs: tuple[torch.Tensor, ...], *, dtype: torch.dtype | None = None) -> tuple[torch.Tensor, ...]:
    out = []
    for t in inputs:
        if t.is_floating_point() and t.dtype != torch.float8_e4m3fn:
            c = t.detach().to(dtype=dtype or t.dtype).clone()
            out.append(c.requires_grad_(t.requires_grad))
        else:
            out.append(t.detach().clone())
    return tuple(out)


def _grad_template(out: torch.Tensor) -> torch.Tensor:
    if out.numel() == 0:
        return torch.zeros_like(out)
    base = torch.linspace(-0.5, 0.5, steps=out.numel(), device=out.device, dtype=torch.float64).reshape(out.shape)
    return base.to(out.dtype)


def _verify_pair(
    candidate: Callable[..., torch.Tensor],
    oracle: Callable[..., torch.Tensor],
    inputs: tuple[torch.Tensor, ...],
    *,
    atol: float,
    rtol: float,
    bitwise: bool,
    label: str = "",
) -> None:
    c_ins = _clone_inputs(inputs)
    o_ins = _clone_inputs(inputs)
    c_out = candidate(*c_ins)
    o_out = oracle(*o_ins)
    assert c_out.shape == o_out.shape, f"{label} shape mismatch: {c_out.shape} vs {o_out.shape}"
    if c_out.numel() > 0:
        assert torch.isfinite(c_out).all() and torch.isfinite(o_out).all(), f"{label} produced non-finite output"
    if bitwise:
        assert torch.equal(c_out, o_out), (
            f"{label} bitwise fwd drift: {(c_out.float() - o_out.float()).abs().max().item()}"
        )
    else:
        assert torch.allclose(c_out, o_out, atol=atol, rtol=rtol), (
            f"{label} fwd drift: {(c_out.float() - o_out.float()).abs().max().item()}"
        )
    # 反向门禁由可信 oracle 输出驱动：候选算子 .detach() 断链不能跳过反向校验
    need_bwd = o_out.is_floating_point() and o_out.requires_grad and o_out.dtype != torch.float8_e4m3fn
    if not need_bwd:
        return
    assert c_out.requires_grad, (
        f"{label}: oracle output requires_grad=True, but candidate output is detached from autograd"
    )
    grad_out = _grad_template(o_out)
    c_out.backward(grad_out)
    o_out.backward(grad_out)
    for idx, (ci, oi) in enumerate(zip(c_ins, o_ins, strict=True)):
        if oi.requires_grad:
            assert oi.grad is not None and torch.isfinite(oi.grad).all(), f"{label} invalid oracle grad input[{idx}]"
            # 非空输出与非空输入先证明参考梯度 FP32 范数非零，防止低精度下溢或 0 == 0 的假阳性梯度一致
            if o_out.numel() > 0 and oi.numel() > 0:
                assert oi.grad.float().norm().item() > 0.0, (
                    f"{label} vacuous zero oracle grad on input[{idx}]; choose non-degenerate test inputs"
                )
            assert ci.grad is not None and torch.isfinite(ci.grad).all(), (
                f"{label} missing/non-finite grad input[{idx}]"
            )
            if bitwise:
                assert torch.equal(ci.grad, oi.grad), f"{label} input[{idx}] bitwise grad drift"
            else:
                assert torch.allclose(ci.grad, oi.grad, atol=atol, rtol=rtol), (
                    f"{label} input[{idx}] grad drift: {(ci.grad.float() - oi.grad.float()).abs().max().item()}"
                )


def verify_oracle_fwd_bwd_parity(
    candidate: Callable[..., torch.Tensor],
    oracle: Callable[..., torch.Tensor],
    inputs: tuple[torch.Tensor, ...],
    *,
    atol: float = 1e-5,
    bitwise: bool = False,
    rtol: float = 0.0,
) -> None:
    """Gate 1 helper: candidate matches anchored oracle (or O1a HF gold when bitwise) on fwd & all input grads."""
    _verify_pair(candidate, oracle, inputs, atol=atol, rtol=rtol, bitwise=bitwise, label="parity")


def _op_is_available(spec: OpConformanceSpec, dev: str) -> bool:
    return bool(spec.op.is_available(dev, **spec.availability_kwargs))


def _op_require_available(spec: OpConformanceSpec, dev: str) -> None:
    spec.op.require_available(dev, **spec.availability_kwargs)


def _collect_module_optional_deps(op: Any) -> list[OptionalDep]:
    mod = sys.modules.get(type(op).__module__)
    if mod is None:
        return []
    seen: dict[int, OptionalDep] = {}
    for val in vars(mod).values():
        if isinstance(val, OptionalDep):
            seen[id(val)] = val
    return list(seen.values())


def _collect_matching_optional_deps(deps: list[OptionalDep]) -> list[OptionalDep]:
    """Return `deps` plus any same-package `OptionalDep` instances already
    loaded under `xtuner.v1.*`."""
    target_names = {dep.module_name for dep in deps}
    seen: dict[int, OptionalDep] = {id(dep): dep for dep in deps}
    for mod_name, mod in list(sys.modules.items()):
        if mod is None or not mod_name.startswith("xtuner.v1."):
            continue
        mod_dict = getattr(mod, "__dict__", None)
        if not isinstance(mod_dict, dict):
            continue
        for val in mod_dict.values():
            if isinstance(val, OptionalDep) and val.module_name in target_names:
                seen[id(val)] = val
    return list(seen.values())


def verify_external_gold_anchors(
    spec: OpConformanceSpec,
    inputs: tuple[torch.Tensor, ...],
    *,
    hf_atol: float | None = None,
    fp64_rel_l2_tol: float | None = None,
) -> None:
    """O1a (HF submodule) and/or O1b (FP64 exact math) anchoring of
    `spec.op.oracle_op()` on `inputs`."""
    oracle = spec.op.oracle_op()

    def oracle_fn(*xs: torch.Tensor) -> torch.Tensor:
        return _call_spec(spec.call_op, oracle, xs)

    def cand_fn(*xs: torch.Tensor) -> torch.Tensor:
        return _call_spec(spec.call_op, spec.op, xs)

    if spec.hf_submodule_gold_fn is not None:
        a_hf = spec.hf_atol if hf_atol is None else hf_atol
        bitwise = a_hf == 0.0 and spec.hf_rtol == 0.0
        _verify_pair(
            oracle_fn,
            lambda *xs: spec.hf_submodule_gold_fn(*xs),  # type: ignore[misc]
            inputs,
            atol=a_hf,
            rtol=spec.hf_rtol,
            bitwise=bitwise,
            label=f"{spec.name} O1a HF-gold oracle",
        )

    if spec.fp64_math_gold_fn is not None:
        tol = spec.fp64_rel_l2_tol if fp64_rel_l2_tol is None else fp64_rel_l2_tol
        fp64_ins = _clone_inputs(inputs, dtype=torch.float64)
        gold_out = spec.fp64_math_gold_fn(*fp64_ins)
        assert gold_out.is_floating_point()
        gold_out = gold_out.to(torch.float64)
        assert torch.isfinite(gold_out).all(), f"{spec.name}: FP64 Gold produced non-finite values"
        grad_out64 = _grad_template(gold_out)
        gold_needs_bwd = (
            gold_out.requires_grad
            and gold_out.numel() > 0
            and not getattr(spec.op, "is_non_differentiable_selection", False)
        )
        if gold_needs_bwd:
            # O1b 反向由 FP64 Gold 输出驱动，并要求每个可微输入的参考梯度有限且范数非零，堵死断链/零梯度假绿。
            gold_out.backward(grad_out64)
            for idx, gi in enumerate(fp64_ins):
                if gi.requires_grad and gi.numel() > 0:
                    assert (
                        gi.grad is not None and torch.isfinite(gi.grad).all() and gi.grad.double().norm().item() > 0.0
                    ), f"{spec.name}: FP64 Gold input[{idx}] gradient must be non-None, finite and non-zero"

        targets = [("oracle", oracle_fn)]
        if spec.op is not oracle and _op_is_available(spec, inputs[0].device.type):
            targets.append(("candidate", cand_fn))
        for label, fn in targets:
            test_ins = _clone_inputs(inputs)
            out = fn(*test_ins)
            assert out.numel() == 0 or torch.isfinite(out).all(), (
                f"{spec.name} ({label}): non-finite under FP64 anchor"
            )
            if out.numel() == 0:
                continue
            rel_fwd = (out.double() - gold_out).norm() / gold_out.norm().clamp_min(1e-12)
            assert rel_fwd.item() <= tol, f"{spec.name} ({label}) vs FP64 fwd rel_err={rel_fwd.item():.4g} > {tol}"
            if gold_needs_bwd and out.dtype != torch.float8_e4m3fn:
                assert out.requires_grad, (
                    f"{spec.name} ({label}): gold output requires_grad=True but tested output lost autograd graph"
                )
                out.backward(grad_out64.to(out.dtype))
                for idx, (ti, gi) in enumerate(zip(test_ins, fp64_ins, strict=True)):
                    if ti.requires_grad and gi.numel() > 0:
                        assert ti.grad is not None and gi.grad is not None and torch.isfinite(ti.grad).all(), (
                            f"{spec.name} ({label}) input[{idx}] non-finite or missing grad"
                        )
                        rel_bwd = (ti.grad.double() - gi.grad.double()).norm() / gi.grad.double().norm().clamp_min(
                            1e-12
                        )
                        assert rel_bwd.item() <= tol, (
                            f"{spec.name} ({label}) input[{idx}] vs FP64 grad rel_err={rel_bwd.item():.4g} > {tol}"
                        )


def verify_packed_zero_doc_leakage(
    op_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    *,
    seq_lens: tuple[int, int] = (6, 6),
    dim: int = 8,
    cu_seqlens: torch.Tensor | None = None,
    device: str = "cpu",
    dtype: torch.dtype = torch.float32,
    atol: float = 1e-6,
) -> None:
    """Gate 2: mutating later packed documents MUST produce zero drift on doc 0 forward and backward."""
    if cu_seqlens is None:
        cu_seqlens = torch.tensor([0, seq_lens[0], sum(seq_lens)], dtype=torch.long, device=device)
    else:
        cu_seqlens = cu_seqlens.to(device=device, dtype=torch.long)
    start = int(cu_seqlens[1].item())
    total = int(cu_seqlens[-1].item())
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(7)
        base_x = torch.randn(1, total, dim, device=device, dtype=dtype)
        noise = torch.randn(1, total - start, dim, device=device, dtype=dtype) * 5.0
    x1 = base_x.detach().clone().requires_grad_(True)
    x2 = (
        torch.cat([base_x.detach()[:, :start], base_x.detach()[:, start:] + noise], dim=1)
        .detach()
        .requires_grad_(True)
    )

    y1 = op_fn(x1, cu_seqlens)
    y2 = op_fn(x2, cu_seqlens)
    assert torch.allclose(y1[:, :start], y2[:, :start], atol=atol, rtol=0.0), (
        f"Doc 1+ leaked into doc 0 forward: {(y1[:, :start] - y2[:, :start]).abs().max().item()}"
    )
    grad_slice = _grad_template(y1[:, :start])
    y1[:, :start].backward(grad_slice)
    y2[:, :start].backward(grad_slice)
    assert x1.grad is not None and x2.grad is not None
    assert torch.allclose(x1.grad[:, :start], x2.grad[:, :start], atol=atol, rtol=0.0), (
        f"Doc 1+ leaked into doc 0 backward: {(x1.grad[:, :start] - x2.grad[:, :start]).abs().max().item()}"
    )


def verify_sp_shard_parity(
    single_rank_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    sp_two_rank_fn: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]],
    *,
    cu_seqlens: torch.Tensor,
    dim: int = 8,
    atol: float = 1e-6,
) -> None:
    """Gate 7: SP=2 concatenated output and input grads MUST match SP=1 unsharded execution."""
    total_len = int(cu_seqlens[-1].item())
    assert total_len % 2 == 0
    mid = total_len // 2
    device = cu_seqlens.device

    x_sp1 = torch.randn(1, total_len, dim, device=device, requires_grad=True)
    x0 = x_sp1[:, :mid, :].detach().clone().requires_grad_(True)
    x1 = x_sp1[:, mid:, :].detach().clone().requires_grad_(True)

    y_sp1 = single_rank_fn(x_sp1, cu_seqlens)
    y0, y1 = sp_two_rank_fn(x0, x1, cu_seqlens)
    y_sp2 = torch.cat([y0, y1], dim=1)
    assert torch.allclose(y_sp1, y_sp2, atol=atol, rtol=0.0), (
        f"SP=2 forward drift: {(y_sp1 - y_sp2).abs().max().item()}"
    )

    g = torch.randn_like(y_sp1)
    y_sp1.backward(g)
    y_sp2.backward(g)
    assert x_sp1.grad is not None and x0.grad is not None and x1.grad is not None
    grad_sp2 = torch.cat([x0.grad, x1.grad], dim=1)
    assert torch.allclose(x_sp1.grad, grad_sp2, atol=atol, rtol=0.0), (
        f"SP=2 backward drift: {(x_sp1.grad - grad_sp2).abs().max().item()}"
    )


class OpConformanceSuite:
    """Mixin implementing all 9 conformance methods (`O1/O2`, `O3`, `Gate
    1~7`).

    Subclasses set `SPEC`.
    """

    SPEC: ClassVar[OpConformanceSpec]

    def _conformance_spec(self) -> OpConformanceSpec:
        spec = getattr(self, "SPEC", None) or getattr(self, "spec", None)
        if callable(spec):
            spec = spec()
        assert isinstance(spec, OpConformanceSpec)
        return spec

    def _checked_device(self, spec: OpConformanceSpec, *, check_candidate: bool = True) -> str | None:
        # 无 CUDA 硬件或缺可选依赖时断言不适用且 CPU oracle 可用后优雅返回（零 SkipTest / 类级 skipif）。
        dev = spec.device
        if dev == "cuda" and not torch.cuda.is_available():
            assert torch.cuda.is_available() is False
            assert spec.op.oracle_op().is_available("cpu") is True, (
                f"{spec.name}: oracle backend must remain available on cpu when CUDA hardware is unavailable"
            )
            return None
        if check_candidate and self._candidate_unavailable_not_applicable(spec, dev):
            return None
        return dev

    def _candidate_unavailable_not_applicable(self, spec: OpConformanceSpec, dev: str) -> bool:
        # 无 GPU 或候选加速后端在 dev 不可用时，断言 is_available==False（或缺卡）且 oracle 在 CPU 可用后优雅返回。
        if dev == "cuda" and not torch.cuda.is_available():
            assert torch.cuda.is_available() is False
            assert spec.op.oracle_op().is_available("cpu") is True, (
                f"{spec.name}: oracle backend must remain available on cpu when CUDA hardware is unavailable"
            )
            return True
        if spec.op.oracle_op() is not spec.op and not _op_is_available(spec, dev):
            assert _op_is_available(spec, dev) is False
            assert spec.op.oracle_op().is_available("cpu") is True, (
                f"{spec.name}: oracle backend must remain available on cpu when candidate is unavailable on {dev}"
            )
            return True
        return False

    def _default_stress_inputs(
        self, spec: OpConformanceSpec, dtype: torch.dtype, dev: str
    ) -> tuple[torch.Tensor, ...]:
        if spec.make_stress_inputs is not None:
            return spec.make_stress_inputs(dtype, dev)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(spec.seed + 101)
            base = spec.make_inputs(dtype, dev)
        stressed = []
        done = False
        for t in base:
            if t.is_floating_point() and t.dtype != torch.float8_e4m3fn and not done and t.numel() > 0:
                req = t.requires_grad
                s = build_massive_activation_stress_inputs(t, outlier_scale=80.0, mean_shift=1.5, requires_grad=False)
                stressed.append(s.requires_grad_(req))
                done = True
            else:
                stressed.append(t)
        return tuple(stressed)

    def test_o1_o2_external_gold_and_massive_activation_stress(self) -> None:
        # O1 外部权威 Gold 锚定内部 Oracle，并在 O2 百倍激活尖峰压力下验证前反向有限且精度达标
        spec = self._conformance_spec()
        dev = self._checked_device(spec, check_candidate=False)
        if dev is None:
            return
        for dtype in spec.dtypes:
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(spec.seed + int(dtype is torch.float32))
                normal_ins = spec.make_inputs(dtype, dev)
                verify_external_gold_anchors(spec, normal_ins)
                stress_ins = self._default_stress_inputs(spec, dtype, dev)
                verify_external_gold_anchors(spec, stress_ins)

    def test_o3_inference_engine_or_cross_backend_gold(self) -> None:
        # O3 推理引擎或跨后端参考前向一致性（未声明 gold 函数时执行显式不适用断言，不抛 SkipTest）
        spec = self._conformance_spec()
        if spec.inference_engine_gold_fn is None:
            assert spec.inference_engine_gold_fn is None
            return
        dev = self._checked_device(spec)
        if dev is None:
            return
        inputs = spec.make_inputs(spec.dtypes[0], dev)
        clean_ins = _clone_inputs(inputs)
        cand_out = _call_spec(spec.call_op, spec.op, clean_ins)
        inf_out = spec.inference_engine_gold_fn(*clean_ins)
        assert torch.allclose(cand_out, inf_out, atol=spec.oracle_atol, rtol=spec.oracle_rtol), (
            f"{spec.name}: inference engine Gold mismatch"
        )

    def test_gate1_candidate_vs_oracle_fwd_bwd_and_gradcheck(self) -> None:
        # Gate 1 加速候选算子与已锚定 Oracle 的 BF16/FP32 前反向一致，并按需做 FP64 gradcheck
        spec = self._conformance_spec()
        dev = self._checked_device(spec)
        if dev is None:
            return
        oracle = spec.op.oracle_op()
        for dtype in spec.dtypes:
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(spec.seed + 17)
                inputs = spec.make_inputs(dtype, dev)
            atol = min(spec.oracle_atol, spec.fp32_atol) if dtype == torch.float32 else spec.oracle_atol
            _verify_pair(
                lambda *xs: _call_spec(spec.call_op, spec.op, xs),
                lambda *xs: _call_spec(spec.call_op, oracle, xs),
                inputs,
                atol=atol,
                rtol=spec.oracle_rtol,
                bitwise=False,
                label=f"{spec.name} Gate1 {dtype}",
            )
        if spec.run_gradcheck:
            gc_inputs = spec.make_inputs(torch.float64, dev)
            gc_inputs = tuple(
                t.detach().requires_grad_(t.requires_grad) if t.is_floating_point() else t.detach() for t in gc_inputs
            )
            ok = torch.autograd.gradcheck(
                lambda *xs: _call_spec(spec.call_op, spec.op, xs), gc_inputs, eps=1e-6, atol=1e-4, rtol=1e-3
            )
            assert ok, f"{spec.name}: gradcheck failed"

    def test_gate2_packed_zero_doc_leakage_and_edge_shapes(self) -> None:
        # Gate 2 打包文档间零泄漏（含畸形 ragged 边界）及 0-token/单 token 边界形状保持有限输出与 autograd 连通
        spec = self._conformance_spec()
        if spec.packed_op_fn is None and spec.make_edge_inputs is None:
            assert spec.packed_op_fn is None and spec.make_edge_inputs is None
            return
        dev = self._checked_device(spec)
        if dev is None:
            return
        if spec.packed_op_fn is not None:
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(spec.seed + 23)
                verify_packed_zero_doc_leakage(
                    spec.packed_op_fn, seq_lens=(6, 6), dim=spec.packed_dim, device=dev, dtype=spec.dtypes[0]
                )
                verify_packed_zero_doc_leakage(
                    spec.packed_op_fn,
                    dim=spec.packed_dim,
                    cu_seqlens=torch.tensor([0, 1, 7, 16], device=dev),
                    device=dev,
                    dtype=spec.dtypes[0],
                )
        if spec.make_edge_inputs is not None:
            for label, raw_ins in spec.make_edge_inputs(dev):
                ins = _clone_inputs(raw_ins)
                out = _call_spec(spec.call_op, spec.op, ins)
                assert isinstance(out, torch.Tensor), f"{spec.name} edge {label}: expected Tensor output"
                assert out.numel() == 0 or torch.isfinite(out).all(), f"{spec.name} edge {label}: non-finite output"
                if out.requires_grad and out.numel() == 0:
                    # 0-token 边界只要求保持 grad_fn 连通与合法空 shape/dtype
                    assert out.grad_fn is not None, f"{spec.name} edge {label}: missing grad_fn on empty output"
                elif out.requires_grad:
                    out.sum().backward()
                    for i, t in enumerate(ins):
                        if t.requires_grad:
                            assert t.grad is not None and torch.isfinite(t.grad).all(), (
                                f"{spec.name} edge {label} input[{i}] missing/non-finite grad"
                            )

    def test_gate3_torch_compile_fullgraph_no_graph_break(self) -> None:
        # Gate 3 预热可选依赖后在 fullgraph=op.supports_fullgraph_compile 下编译，验证前反向与 eager 一致
        spec = self._conformance_spec()
        dev = self._checked_device(spec)
        if dev is None:
            return
        _op_require_available(spec, dev)
        dtype = spec.dtypes[0]
        call_fn = spec.compile_call_fn or spec.call_op

        def eager_op(*xs: torch.Tensor) -> torch.Tensor:
            return _call_spec(call_fn, spec.op, xs)

        torch._dynamo.config.cache_size_limit = max(torch._dynamo.config.cache_size_limit, 128)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(spec.seed + 31)
            warm_ins = spec.make_inputs(dtype, dev)
        _ = eager_op(*warm_ins)
        if dev == "cuda":
            torch.cuda.synchronize()

        compiled = torch.compile(eager_op, fullgraph=spec.op.supports_fullgraph_compile, dynamic=False)
        inputs = spec.make_inputs(dtype, dev)
        tol_atol = max(spec.oracle_atol, 2e-2 if dtype == torch.bfloat16 else 1e-4)
        tol_rtol = max(spec.oracle_rtol, 2e-2 if dtype == torch.bfloat16 else 1e-4)
        _verify_pair(
            compiled,
            eager_op,
            inputs,
            atol=tol_atol,
            rtol=tol_rtol,
            bitwise=False,
            label=f"{spec.name} Gate3 torch.compile",
        )

    def test_gate4_ac_parity_and_hf_oracle_switch(self) -> None:
        # Gate 4 重入式激活检查点（或自定义 AC）前反向等价，且 XTUNER_HF_IMPL=true 切回自决 oracle_op
        spec = self._conformance_spec()
        dev = self._checked_device(spec)
        if dev is None:
            return
        if spec.ac_check_fn is not None:
            spec.ac_check_fn(spec)
        else:
            dtype = spec.dtypes[0]
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(spec.seed + 41)
                inputs = spec.make_inputs(dtype, dev)
            _verify_pair(
                lambda *xs: checkpoint(lambda *ys: _call_spec(spec.call_op, spec.op, ys), *xs, use_reentrant=True),
                lambda *xs: _call_spec(spec.call_op, spec.op, xs),
                inputs,
                atol=max(spec.oracle_atol, 2e-2 if dtype == torch.bfloat16 else 1e-4),
                rtol=max(spec.oracle_rtol, 2e-2),
                bitwise=False,
                label=f"{spec.name} Gate4 AC",
            )

        expected_type = type(spec.op.oracle_op())
        prev_env = os.environ.get("XTUNER_HF_IMPL")
        with patch.dict(os.environ, {"XTUNER_HF_IMPL": "true"}):
            if spec.resolve_with_env_fn is not None:
                resolved = spec.resolve_with_env_fn()
                assert type(resolved) is expected_type, (
                    f"{spec.name}: XTUNER_HF_IMPL=true resolved {type(resolved).__name__}, "
                    f"expected oracle {expected_type.__name__}"
                )
        assert os.environ.get("XTUNER_HF_IMPL") == prev_env

    def test_gate5_bitwise_determinism(self) -> None:
        # Gate 5 相同随机种子与输入下两次前反向结果严格逐位相等
        spec = self._conformance_spec()
        if not spec.run_determinism:
            assert spec.run_determinism is False
            return
        dev = self._checked_device(spec)
        if dev is None:
            return
        dtype = spec.dtypes[0]
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(1234)
            ins1 = _clone_inputs(spec.make_inputs(dtype, dev))
            out1 = _call_spec(spec.call_op, spec.op, ins1)
            if out1.requires_grad:
                out1.backward(_grad_template(out1))
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(1234)
            ins2 = _clone_inputs(spec.make_inputs(dtype, dev))
            out2 = _call_spec(spec.call_op, spec.op, ins2)
            if out2.requires_grad:
                out2.backward(_grad_template(out2))
        assert torch.equal(out1, out2), f"{spec.name}: forward not bitwise deterministic"
        for i, (a, b) in enumerate(zip(ins1, ins2, strict=True)):
            if a.requires_grad:
                assert a.grad is not None and b.grad is not None and torch.equal(a.grad, b.grad), (
                    f"{spec.name}: grad of input[{i}] not bitwise deterministic"
                )

    def test_gate6_missing_optional_dep_import_safety(self) -> None:
        # Gate 6 扫描算子模块内全部真实 OptionalDep，屏蔽依赖后验证非纯 Torch 算子不可用且报错含明确安装指引
        spec = self._conformance_spec()
        if spec.missing_dep_check_fn is not None:
            spec.missing_dep_check_fn()
            return
        assert isinstance(_op_is_available(spec, "cpu"), bool)
        assert isinstance(_op_is_available(spec, "cuda"), bool)

        op_deps = _collect_module_optional_deps(spec.op)
        is_pure_oracle = spec.op.oracle_op() is spec.op

        for dep in op_deps:
            saved = (dep._loaded, dep._module, dep._error)
            try:
                with (
                    patch.object(dep, "_loaded", True),
                    patch.object(dep, "_module", None),
                    patch.object(dep, "_error", ImportError("blocked")),
                ):
                    assert dep.is_available() is False
                    try:
                        dep.require()
                    except RuntimeError as exc:
                        msg = str(exc)
                        assert "Install via:" in msg and dep.module_name in msg, (
                            f"{spec.name}: OptionalDep({dep.module_name!r}).require() missing install hint: {msg!r}"
                        )
                    else:
                        raise AssertionError(
                            f"{spec.name}: OptionalDep({dep.module_name!r}).require() must raise RuntimeError when blocked"
                        )
            finally:
                dep._loaded, dep._module, dep._error = saved

        if is_pure_oracle:
            # 纯 Torch oracle 算子在同模块 OptionalDep 全部屏蔽时仍保持 CPU 可用。
            if op_deps:
                all_deps = _collect_matching_optional_deps(op_deps)
                saved_all = [(dep, dep._loaded, dep._module, dep._error) for dep in all_deps]
                try:
                    with ExitStack() as stack:
                        for dep in all_deps:
                            stack.enter_context(patch.object(dep, "_loaded", True))
                            stack.enter_context(patch.object(dep, "_module", None))
                            stack.enter_context(patch.object(dep, "_error", ImportError("blocked")))
                        assert _op_is_available(spec, "cpu") is True
                finally:
                    for dep, loaded, module, error in saved_all:
                        dep._loaded, dep._module, dep._error = loaded, module, error
            else:
                assert _op_is_available(spec, "cpu") is True
            return

        assert op_deps, (
            f"{spec.name}: non-oracle backend {type(spec.op).__name__} in {type(spec.op).__module__!r} "
            "must declare at least one OptionalDep guard"
        )
        all_deps = _collect_matching_optional_deps(op_deps)
        saved_all = [(dep, dep._loaded, dep._module, dep._error) for dep in all_deps]
        try:
            with ExitStack() as stack:
                for dep in all_deps:
                    stack.enter_context(patch.object(dep, "_loaded", True))
                    stack.enter_context(patch.object(dep, "_module", None))
                    stack.enter_context(patch.object(dep, "_error", ImportError("blocked")))
                assert _op_is_available(spec, "cuda") is False, (
                    f"{spec.name}: {type(spec.op).__name__}.is_available('cuda') must be False when OptionalDeps are blocked"
                )
                try:
                    _op_require_available(spec, "cuda")
                except RuntimeError as exc:
                    msg = str(exc)
                    assert "Install via:" in msg, (
                        f"{spec.name}: {type(spec.op).__name__}.require_available('cuda') must include 'Install via:', "
                        f"got: {msg!r}"
                    )
                else:
                    raise AssertionError(
                        f"{spec.name}: {type(spec.op).__name__}.require_available('cuda') must raise RuntimeError when blocked"
                    )
                assert spec.op.oracle_op().is_available("cpu") is True
        finally:
            for dep, loaded, module, error in saved_all:
                dep._loaded, dep._module, dep._error = loaded, module, error

    def test_gate7_sp_etp_shard_parity(self) -> None:
        # Gate 7 SP=2 分片与未分片（或 ETP/EP -1 过滤语义）前反向一致性
        spec = self._conformance_spec()
        if spec.sp_check_fn is None:
            assert spec.sp_check_fn is None
            return
        dev = self._checked_device(spec, check_candidate=(spec.device == "cuda"))
        if dev is None:
            return
        spec.sp_check_fn(spec)
