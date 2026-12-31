"""FP64 / numeric comparison helpers and non-distributed
M1/M2/Compile/AC/Domino/DCP primitives.

Split out of ``model_conformance.py``; all symbols are re-exported there for backward compatibility.
Pure helper module with zero ``pytest.skip`` / ``unittest.SkipTest`` (enforced by R14).
"""

from __future__ import annotations

import copy
import inspect
import json
import math
import os
import tempfile
from collections.abc import (
    Iterator,
    Mapping,
)
from contextlib import contextmanager
from datetime import timedelta
from pathlib import Path
from typing import (
    TYPE_CHECKING,
    Any,
    cast,
)

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from torch.distributed.tensor import DTensor

from xtuner.v1.data_proto import SequenceContext
from xtuner.v1.model.core.base import BaseModel
from xtuner.v1.model.core.compose import BaseComposeModel
from xtuner.v1.model.hf.checkpoint_io import (
    assert_dcp_dir_not_pre_3b_legacy,
    bind_compose_checkpoint_io,
    bind_hf_checkpoint_io,
)


if TYPE_CHECKING:
    from xtuner._testing.model_conformance import ModelConformanceSpec


# FP32 conformance comparisons require IEEE f32 Triton dots and deterministic cuBLAS workspaces
# (FLA/TileLang default TF32 and heuristic cuBLAS reduction order add ~1e-3/1e-5 noise, breaking the
# locked FP32 M2 1e-5 oracle and FP32 internal algebraic gates).
os.environ.setdefault("TRITON_F32_DEFAULT", "ieee")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":16:8")

# F3 硬锁定容差（人工校准版）：M1 往返严格 0.0；M2 FP32 元素级 5e-5、loss 1e-5、全局 rel_l2 1e-5；BF16 1e-2。
M1_RTOL = 0.0
M1_ATOL = 0.0
M2_FP32_RTOL = 5e-5
M2_FP32_ATOL = 5e-5
M2_FP32_LOSS_RTOL = 1e-5
M2_FP32_LOSS_ATOL = 1e-5
M2_FP32_REL_L2_TOL = 1e-5
M2_BF16_RTOL = 1e-2
M2_BF16_ATOL = 1e-2

# 内部开关不变量门禁（XTuner 自比）：FP32 严格 1e-4/1e-5；仅 internal_dtype=BF16 的模型在 BF16 固有舍入下使用
# 同量级 BF16 容差（避免把 FP32 全局常量放宽）。
I_GATE_RTOL = 1e-4
I_GATE_ATOL = 1e-5
I_GATE_BF16_RTOL = 2e-2
I_GATE_BF16_ATOL = 1e-3
DOMINO_GRAD_REL_L2_TOL = 1e-4
DOMINO_PARAM_GRAD_REL_L2_TOL = 5e-4
AC_RTOL = 1e-5
AC_ATOL = 1e-6
COMPILE_RTOL = 1e-3
COMPILE_ATOL = 1e-3
COMPILE_GRAD_REL_L2_TOL = 1e-3
COMPILE_PARAM_GRAD_REL_L2_TOL = 1e-2
COMPILE_BF16_GRAD_REL_L2_TOL = 2e-2
COMPILE_BF16_PARAM_GRAD_REL_L2_TOL = 5e-2
HF_LAYER_RTOL = 0.0
HF_LAYER_ATOL = 0.0


def verify_hf_checkpoint_dir(hf_dir: Path) -> Path:
    """Verify a mounted HF checkpoint directory has ``config.json`` and every
    referenced shard on disk.

    Checks ``model.safetensors.index.json`` ``weight_map`` shard files when an index is present, otherwise
    requires ``model.safetensors``. Raises ``FileNotFoundError`` on any missing directory, config or shard,
    and ``ValueError`` when an index exists but ``weight_map`` is missing or empty.
    """
    hf_dir = Path(hf_dir)
    if not hf_dir.is_dir():
        raise FileNotFoundError(f"HF checkpoint directory does not exist on disk: {hf_dir}")
    config_path = hf_dir / "config.json"
    if not config_path.is_file():
        raise FileNotFoundError(f"HF checkpoint missing config.json: {config_path}")

    index_path = hf_dir / "model.safetensors.index.json"
    if index_path.is_file():
        index = json.loads(index_path.read_text(encoding="utf-8"))
        weight_map = index.get("weight_map")
        if not isinstance(weight_map, dict) or not weight_map:
            raise ValueError(f"Invalid or empty weight_map in {index_path}")
        shard_names = sorted({str(name) for name in weight_map.values()})
    else:
        shard_names = ["model.safetensors"]

    for shard_name in shard_names:
        shard_path = hf_dir / shard_name
        if not shard_path.is_file():
            raise FileNotFoundError(f"HF checkpoint shard referenced on disk is missing: {shard_path}")
    return hf_dir


def resolve_hf_checkpoint_dir(spec: ModelConformanceSpec) -> Path:
    """Resolve ``spec.hf_checkpoint_env_var`` to a verified mounted checkpoint
    dir, failing RED when absent."""
    env_name = spec.hf_checkpoint_env_var
    raw = os.environ.get(env_name)
    if not raw or not raw.strip():
        raise RuntimeError(
            f"{spec.name}: mounted HF checkpoint env var {env_name!r} is unset or empty; "
            "strict F3 conformance requires a mounted checkpoint on disk"
        )
    return verify_hf_checkpoint_dir(Path(raw.strip()))


def _load_safetensors_dir(hf_dir: Path) -> dict[str, torch.Tensor]:
    index_path = hf_dir / "model.safetensors.index.json"
    out: dict[str, torch.Tensor] = {}
    if index_path.is_file():
        with open(index_path) as f:
            weight_map: dict[str, str] = json.load(f)["weight_map"]
        by_file: dict[str, list[str]] = {}
        for key, fname in weight_map.items():
            by_file.setdefault(fname, []).append(key)
        for fname, keys in by_file.items():
            with safe_open(str(hf_dir / fname), framework="pt") as handle:
                for key in keys:
                    out[key] = handle.get_tensor(key)
        return out
    with safe_open(str(hf_dir / "model.safetensors"), framework="pt") as handle:
        for key in handle.keys():
            out[key] = handle.get_tensor(key)
    return out


def assert_nonzero_media_grad(grad: torch.Tensor | None, label: str = "pixel_values") -> None:
    """Assert ``pixel_values.grad`` exists, is finite and has strictly positive
    L2 norm (F3 VLM gate)."""
    if not isinstance(grad, torch.Tensor):
        raise AssertionError(f"{label}: expected non-None pixel_values.grad tensor, got {type(grad).__name__}")
    norm = float(grad.detach().float().norm().item())
    if not math.isfinite(norm) or norm <= 0.0:
        raise AssertionError(f"{label}: pixel_values.grad.norm() must be > 0 and finite, got {norm}")


def default_dcp_roundtrip_check(spec: ModelConformanceSpec, hf_dir: Path | None = None) -> None:
    """共享 I6 门禁：post-3B DCP 保存/扰动重载逐位恢复，且 pre-3B 扁平遗留键目录被显式拒绝（兼容两级 SPEC）。"""
    from torch.distributed.checkpoint import FileSystemReader, FileSystemWriter
    from torch.distributed.checkpoint import load as dcp_load
    from torch.distributed.checkpoint import save as dcp_save

    created_pg = not (dist.is_available() and dist.is_initialized())
    if created_pg:
        # 单 rank Gloo 用进程内 HashStore，避免临时 TCP 端口在多租户机器上被抢占。
        dist.init_process_group(
            "gloo",
            store=dist.HashStore(),
            rank=0,
            world_size=1,
            timeout=timedelta(seconds=60),
        )
    try:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(spec.seed)
            model_src = _build_dcp_model(spec, hf_dir).to("cpu")
        _fill_asymmetric_weights(model_src, spec.seed)

        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(spec.seed + 1)
            model_tgt = _build_dcp_model(spec, hf_dir).to("cpu")
        with torch.no_grad():
            for p in model_tgt.parameters():
                if p.is_floating_point():
                    p.fill_(777.0)

        src_params = {n: p.detach().clone() for n, p in model_src.named_parameters()}
        tgt_params_before = {n: p.detach().clone() for n, p in model_tgt.named_parameters()}
        assert src_params and set(src_params) == set(tgt_params_before), f"{spec.name}: parameter set mismatch"
        assert any(not torch.equal(src_params[n], tgt_params_before[n]) for n in src_params), (
            f"{spec.name}: perturbation did not change any parameter (DCP load check would be vacuous)"
        )

        with tempfile.TemporaryDirectory() as tmp:
            ckpt_dir = Path(tmp) / "post_3b_dcp"
            dcp_save(model_src.state_dict(), storage_writer=FileSystemWriter(str(ckpt_dir)))
            assert_dcp_dir_not_pre_3b_legacy(ckpt_dir)

            tgt_sd = model_tgt.state_dict()
            dcp_load(tgt_sd, storage_reader=FileSystemReader(str(ckpt_dir)))
            model_tgt.load_state_dict(tgt_sd, strict=True)

            compared = 0
            for name, p_tgt in model_tgt.named_parameters():
                torch.testing.assert_close(
                    p_tgt.detach(), src_params[name], rtol=0.0, atol=0.0, msg=f"DCP param mismatch: {name}"
                )
                compared += 1
            assert compared > 0

            legacy_payloads = [
                {"layers.0.experts.fused_w1w3.weight": torch.ones(4, 4), "layers.0.gate.weight": torch.ones(4)},
                {"layers.0.hc_attn_fn": torch.ones(4, 4)},
            ]
            for idx, payload in enumerate(legacy_payloads):
                legacy_dir = Path(tmp) / f"legacy_dcp_{idx}"
                dcp_save(payload, storage_writer=FileSystemWriter(str(legacy_dir)))
                try:
                    assert_dcp_dir_not_pre_3b_legacy(legacy_dir)
                except (RuntimeError, ValueError) as exc:
                    assert "from_hf" in str(exc), f"{spec.name}: error message missing from_hf hint: {exc}"
                else:
                    raise AssertionError(f"{spec.name}: pre-3B legacy DCP dir was not rejected: {legacy_dir}")
    finally:
        if created_pg and dist.is_initialized():
            dist.destroy_process_group()


def _build_internal_model(spec: ModelConformanceSpec, hf_dir: Path | None = None, *, ep_size: int = 1) -> Any:
    tiny_builder = spec.build_tiny_config
    built = tiny_builder() if tiny_builder is not None else None
    if built is None:
        assert spec.build_model_from_hf is not None, f"{spec.name}: requires build_tiny_config or build_model_from_hf"
        resolved_hf = hf_dir if hf_dir is not None else resolve_hf_checkpoint_dir(spec)
        builder: Any = spec.build_model_from_hf
        if ep_size > 1 and "ep_size" in inspect.signature(builder).parameters:
            model = builder(resolved_hf, ep_size=ep_size)
        else:
            model = builder(resolved_hf)
    else:
        model = built if isinstance(built, nn.Module) else built.build()
    if isinstance(model, BaseModel) and getattr(model, "_checkpoint_io", None) is None:
        if isinstance(model, BaseComposeModel):
            bind_compose_checkpoint_io(model)
        else:
            bind_hf_checkpoint_io(model)
    if spec.device is not None and hasattr(model, "to"):
        model = model.to(spec.device)
    # Internal algebraic gates default to FP32 arithmetic equivalence; models whose attention
    # kernel only supports BF16 (e.g. DeepSeek-V3 MLA FlashAttention) can opt into BF16.
    if isinstance(model, nn.Module):
        model = model.to(dtype=getattr(spec, "internal_dtype", torch.float32))
    return model


def _build_mounted_model(spec: ModelConformanceSpec, hf_dir: Path) -> Any:
    if spec.build_model_from_hf is not None:
        model = spec.build_model_from_hf(hf_dir)
        if spec.device is not None and hasattr(model, "to"):
            model = model.to(spec.device)
        return model
    return _build_internal_model(spec, hf_dir)


def _build_dcp_model(spec: ModelConformanceSpec, hf_dir: Path | None = None) -> nn.Module:
    tiny_builder = spec.build_tiny_config
    if tiny_builder is not None:
        built = tiny_builder()
        model = built if isinstance(built, nn.Module) else built.build()
    else:
        assert spec.build_model_from_hf is not None
        resolved = hf_dir if hf_dir is not None else resolve_hf_checkpoint_dir(spec)
        model = spec.build_model_from_hf(resolved)
    assert isinstance(model, nn.Module)
    out = model.to("cpu")
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return out


def _assert_no_ep_claimed(spec: ModelConformanceSpec, hf_dir: Path, capability: str) -> None:
    """显式不适用断言：关闭 EP/dp2ep 时模型配置与运行时确实未声明 EP（config.ep_size=1 且 MoE 运行时未开
    EP）。"""
    model = _build_internal_model(spec, hf_dir)
    root_cfg = getattr(model, "config", None)
    cfgs = [root_cfg, getattr(root_cfg, "text_config", None)]
    for cfg in cfgs:
        if cfg is None:
            continue
        ep_size = int(getattr(cfg, "ep_size", 1) or 1)
        assert ep_size == 1, f"{spec.name}: {capability}=False is not applicable when config claims ep_size={ep_size}"
        assert not getattr(cfg, "enable_dp2ep", False) and not getattr(cfg, "dp2ep", False), (
            f"{spec.name}: {capability}=False but config enables dp2ep"
        )
    for mod in model.modules():
        if hasattr(mod, "moe_runtime") and getattr(mod, "moe_runtime") is not None:
            assert int(getattr(mod.moe_runtime, "ep_size", 1) or 1) == 1, f"{spec.name}: MoE runtime has ep_size > 1"


def _twin_logits(out: Any) -> torch.Tensor:
    if isinstance(out, Mapping) and isinstance(out.get("logits"), torch.Tensor):
        return cast(torch.Tensor, out["logits"])
    logits = getattr(out, "logits", None)
    if isinstance(logits, torch.Tensor):
        return logits
    return _first_tensor(out)


def _xt_input_grad_tensors(sample_in: Any) -> dict[str, torch.Tensor]:
    candidates: dict[str, torch.Tensor] = {}
    if isinstance(sample_in, torch.Tensor):
        candidates["inputs_embeds"] = sample_in
    elif isinstance(sample_in, Mapping):
        for key in ("inputs_embeds", "pixel_values", "pixel_values_videos"):
            val = sample_in.get(key)
            if isinstance(val, torch.Tensor):
                candidates[key] = val
    else:
        for key in ("inputs_embeds", "pixel_values", "pixel_values_videos"):
            val = getattr(sample_in, key, None)
            if isinstance(val, torch.Tensor):
                candidates[key] = val
    for t in candidates.values():
        if not t.is_leaf:
            t.retain_grad()
        if not t.requires_grad:
            t.requires_grad_(True)
        t.grad = None
    return candidates


def _hf_input_grad(hf_out: Mapping[str, Any], key: str) -> torch.Tensor | None:
    explicit = hf_out.get(f"{key}_grad")
    if isinstance(explicit, torch.Tensor):
        return explicit.detach()
    t = hf_out.get(key)
    if isinstance(t, torch.Tensor) and t.grad is not None:
        return t.grad.detach()
    return None


def _assert_both_sides_media_grad(
    xt_input_tensors: Mapping[str, torch.Tensor], hf_out: Mapping[str, Any], label: str
) -> None:
    # 支持纯视频样本：pixel_values 缺席时同样强制核验 pixel_values_videos 双侧非零梯度。
    for key in ("pixel_values", "pixel_values_videos"):
        xt_media = xt_input_tensors.get(key)
        hf_media_grad = _hf_input_grad(hf_out, key)
        has_media = xt_media is not None or hf_media_grad is not None or hf_out.get(key) is not None
        if not has_media:
            continue
        assert xt_media is not None, f"{label}: sample inputs carry {key} but XT side has no differentiable {key}"
        # 先核验双侧媒体梯度非 None 且 norm > 0，再允许上层比对 logits / loss / 梯度。
        assert_nonzero_media_grad(xt_media.grad, f"{label} XT {key}")
        assert_nonzero_media_grad(hf_media_grad, f"{label} HF {key}")


def _rel_l2(actual: torch.Tensor, expected: torch.Tensor) -> float:
    a = actual.detach().float()
    b = expected.detach().float()
    return float(((a - b).norm() / b.norm().clamp_min(1e-5)).item())


def _internal_gate_tols(spec: ModelConformanceSpec, default_rtol: float, default_atol: float) -> tuple[float, float]:
    """Use explicit BF16 elementwise tolerances only for specs whose internal
    arithmetic must stay BF16."""
    if getattr(spec, "internal_dtype", torch.float32) == torch.bfloat16:
        return I_GATE_BF16_RTOL, I_GATE_BF16_ATOL
    return default_rtol, default_atol


def compile_grad_tols(spec: ModelConformanceSpec) -> tuple[float, float]:
    """Return (global concatenated grad rel_l2, per-param grad rel_l2) for the
    compile gate."""
    if getattr(spec, "internal_dtype", torch.float32) == torch.bfloat16:
        return COMPILE_BF16_GRAD_REL_L2_TOL, COMPILE_BF16_PARAM_GRAD_REL_L2_TOL
    return COMPILE_GRAD_REL_L2_TOL, COMPILE_PARAM_GRAD_REL_L2_TOL


def domino_grad_tols(spec: ModelConformanceSpec) -> tuple[float, float]:
    """Return (global concatenated grad rel_l2, per-param grad rel_l2) for the
    Domino gate."""
    if getattr(spec, "internal_dtype", torch.float32) == torch.bfloat16:
        return I_GATE_BF16_RTOL, I_GATE_BF16_RTOL
    return DOMINO_GRAD_REL_L2_TOL, DOMINO_PARAM_GRAD_REL_L2_TOL


def _assert_rel_l2_close(
    actual: torch.Tensor, expected: torch.Tensor, tol: float, label: str, *, atol: float = 0.0
) -> None:
    if atol > 0.0:
        diff_norm = float((actual.detach().float() - expected.detach().float()).norm().item())
        if math.isfinite(diff_norm) and diff_norm <= atol:
            return
    rel = _rel_l2(actual, expected)
    assert math.isfinite(rel) and rel <= tol, (
        f"{label}: rel_l2 {rel:.4g} > tol {tol:.4g} (actual_norm {actual.detach().float().norm():.4g}, "
        f"expected_norm {expected.detach().float().norm():.4g})"
    )


_ORIG_F_LINEAR = F.linear


class _Float64Linear(torch.autograd.Function):
    """High-precision linear used only by internal split-invariance gates."""

    @staticmethod
    def forward(ctx: Any, input: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None) -> torch.Tensor:
        ctx.save_for_backward(input, weight, bias)
        out = _ORIG_F_LINEAR(input.double(), weight.double(), None if bias is None else bias.double())
        return out.to(input.dtype)

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        input, weight, bias = ctx.saved_tensors
        grad = grad_output.double()
        x = input.double()
        w = weight.double()
        grad_flat = grad.reshape(-1, grad.shape[-1])
        x_flat = x.reshape(-1, x.shape[-1])
        grad_input = grad.matmul(w).to(input.dtype)
        grad_weight = grad_flat.t().matmul(x_flat).to(weight.dtype)
        grad_bias = None if bias is None else grad_flat.sum(0).to(bias.dtype)
        return grad_input, grad_weight, grad_bias


def _fp64_linear(input: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:
    if input.dtype == torch.float32 and weight.dtype == torch.float32:
        return _Float64Linear.apply(input, weight, bias)
    return _ORIG_F_LINEAR(input, weight, bias)


def _fp64_zero_centered_rms_norm(
    self: Any, x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6, *, out_dtype: torch.dtype | None = None
) -> torch.Tensor:
    target_dtype = out_dtype or x.dtype
    xf = x.double()
    normed = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (normed * (1.0 + weight.double())).to(target_dtype)


def _fp64_gated_rms_norm_hf_order(
    self: Any,
    x: torch.Tensor,
    g: torch.Tensor,
    residual: torch.Tensor | None = None,
    prenorm: bool = False,
    residual_in_fp32: bool = False,
) -> torch.Tensor:
    # 只在内部 split 不变量门禁中将 GatedDeltaNet HF 顺序 gated-RMSNorm 提到 FP64，
    # 隔离按 token 求和顺序差异；生产 kernel 由 M2/M3 与 compiled/eager 门禁单独覆盖。
    if (
        self.activation not in ("silu", "swish")
        or self.bias is not None
        or residual is not None
        or prenorm
        or residual_in_fp32
    ):
        return self._fp64_prev_forward(x, g, residual=residual, prenorm=prenorm, residual_in_fp32=residual_in_fp32)
    weight = self.weight
    if hasattr(weight, "to_local"):
        weight = weight.to_local()
    xf = x.double()
    normed = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
    return ((weight.double() * normed) * F.silu(g.double())).to(x.dtype)


@contextmanager
def _internal_fp64_numerics(spec: ModelConformanceSpec) -> Iterator[None]:
    """Isolate shape-dependent FP32 reduction noise in FP32 internal split
    gates.

    cuBLAS selects different K-reduction orders for packed vs micro-batch/SP-local shapes, and PyTorch's row-count-
    dependent FP32 mean reduction in zero-centered RMSNorm moves the last ULP. Qwen3.5's large-magnitude gate heads
    amplify that ~1e-7 forward noise through softplus/exp cancellation. Running those reductions in FP64 for the
    algebraic split-invariance gates keeps the strict FP32 tolerances meaningful without loosening them; production
    kernels remain covered by M2/M3 and compiled/eager gates.
    """
    if getattr(spec, "internal_dtype", torch.float32) != torch.float32:
        yield
        return
    from xtuner.v1.module.attention.gated_deltanet import FusedRMSNormGated
    from xtuner.v1.ops.rms_norm.torch import ZeroCenteredRMSNormOp

    prev_linear = F.linear
    prev_zero_norm = ZeroCenteredRMSNormOp.__call__
    prev_gated_norm = FusedRMSNormGated.forward
    F.linear = _fp64_linear
    ZeroCenteredRMSNormOp.__call__ = _fp64_zero_centered_rms_norm  # type: ignore[method-assign]
    FusedRMSNormGated._fp64_prev_forward = prev_gated_norm  # type: ignore[attr-defined]
    FusedRMSNormGated.forward = _fp64_gated_rms_norm_hf_order  # type: ignore[method-assign]
    try:
        yield
    finally:
        F.linear = prev_linear
        ZeroCenteredRMSNormOp.__call__ = prev_zero_norm  # type: ignore[method-assign]
        FusedRMSNormGated.forward = prev_gated_norm  # type: ignore[method-assign]
        del FusedRMSNormGated._fp64_prev_forward  # type: ignore[attr-defined]


@contextmanager
def _internal_tf32_guard() -> Iterator[None]:
    """Disable TF32 in single-process internal gates to keep FP32 parity
    deterministic."""
    prev_matmul = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        with torch.backends.cudnn.flags(
            enabled=torch.backends.cudnn.enabled,
            benchmark=torch.backends.cudnn.benchmark,
            deterministic=torch.backends.cudnn.deterministic,
            allow_tf32=False,
        ):
            yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_matmul


def _m2_locked_tols(dtype: torch.dtype) -> tuple[float, float]:
    if dtype == torch.float32:
        return M2_FP32_RTOL, M2_FP32_ATOL
    return M2_BF16_RTOL, M2_BF16_ATOL


def _m2_twin_default_check(
    spec: ModelConformanceSpec,
    hf_dir: Path | None = None,
    *,
    atol_override: float | None = None,
    rtol_override: float | None = None,
) -> None:
    prev_matmul_tf32 = torch.backends.cuda.matmul.allow_tf32
    prev_deterministic = torch.are_deterministic_algorithms_enabled()
    prev_warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.use_deterministic_algorithms(True, warn_only=True)
    try:
        with torch.backends.cudnn.flags(
            enabled=torch.backends.cudnn.enabled,
            benchmark=torch.backends.cudnn.benchmark,
            deterministic=torch.backends.cudnn.deterministic,
            allow_tf32=False,
        ):
            assert spec.build_reduced_hf_twin is not None
            twin_builder: Any = spec.build_reduced_hf_twin
            if hf_dir is not None:
                hf_twin_runner, xt_model, make_samples = twin_builder(hf_dir)
            else:
                hf_twin_runner, xt_model, make_samples = twin_builder()
            xt_samples = make_samples()
            hf_samples = make_samples()
            if not xt_samples or len(xt_samples) != len(hf_samples):
                raise AssertionError(f"{spec.name}: M2 make_samples() must return matching non-empty sample lists")

            for sample_idx, ((xt_sample_in, xt_target), (hf_sample_in, hf_target)) in enumerate(
                zip(xt_samples, hf_samples, strict=True)
            ):
                # 每条样本独立清零 XT 参数梯度并重新前反向，避免只验 sample 0 或跨样本梯度累加造成假绿
                if hasattr(xt_model, "zero_grad"):
                    xt_model.zero_grad(set_to_none=True)
                xt_input_tensors = _xt_input_grad_tensors(xt_sample_in)
                xt_out = (
                    xt_model(xt_sample_in, xt_target)
                    if spec.forward_fn is None
                    else spec.forward_fn(xt_model, xt_sample_in, xt_target)
                )
                xt_loss = _scalar_loss(xt_out)
                xt_logits = _twin_logits(xt_out)
                xt_loss.backward()

                hf_out = hf_twin_runner(hf_sample_in, hf_target)
                hf_logits = hf_out.get("logits")
                hf_loss = hf_out.get("loss")
                if not isinstance(hf_logits, torch.Tensor) or not isinstance(hf_loss, torch.Tensor):
                    raise AssertionError(f"{spec.name}: hf_twin_runner must return tensors under 'logits' and 'loss'")

                for tname, tensor in (
                    ("XT loss", xt_loss),
                    ("XT logits", xt_logits),
                    ("HF loss", hf_loss),
                    ("HF logits", hf_logits),
                ):
                    assert torch.isfinite(tensor.detach().float()).all(), (
                        f"{spec.name}: M2 {tname} (sample {sample_idx}) contains non-finite values"
                    )

                # F3 顺序契约：任何 VLM 样本先过双侧非零视觉梯度门禁，再开始比对 logits / loss / 梯度（豁免数值也按紧上界全量比对）。
                _assert_both_sides_media_grad(xt_input_tensors, hf_out, f"{spec.name} M2 sample {sample_idx}")

                # XT CELoss 会对 logits 做 .float() 后返回，BF16 计算下 xt_logits 也是 FP32；结合 HF 原始 logits dtype 判定真实计算精度，
                # 仅当双侧 logits 均为 FP32 时锁 1e-5，否则锁 BF16 1e-2（不依赖 next(model.parameters()) 的参数遍历顺序）。
                is_fp32_compute = xt_logits.dtype == torch.float32 and hf_logits.dtype == torch.float32
                m2_rtol, m2_atol = _m2_locked_tols(torch.float32 if is_fp32_compute else torch.bfloat16)
                m2_rtol = m2_rtol if rtol_override is None else rtol_override
                m2_atol = m2_atol if atol_override is None else atol_override
                loss_rtol, loss_atol = (
                    (M2_FP32_LOSS_RTOL, M2_FP32_LOSS_ATOL) if is_fp32_compute else (m2_rtol, m2_atol)
                )
                rel_l2_tol: float | None = None
                if is_fp32_compute:
                    rel_l2_tol = M2_FP32_REL_L2_TOL
                    if atol_override is not None or rtol_override is not None:
                        rel_l2_tol = max(rel_l2_tol, atol_override or 0.0, rtol_override or 0.0)
                xt_l_flat = _full_tensor(xt_logits).detach().float().reshape(-1, xt_logits.shape[-1])
                hf_l_flat = hf_logits.detach().float().reshape(-1, hf_logits.shape[-1])
                assert xt_l_flat.shape == hf_l_flat.shape, (
                    f"{spec.name}: M2 logits shape {xt_l_flat.shape} != HF {hf_l_flat.shape} (sample {sample_idx})"
                )
                torch.testing.assert_close(xt_l_flat, hf_l_flat, rtol=m2_rtol, atol=m2_atol)
                if rel_l2_tol is not None:
                    _assert_rel_l2_close(
                        xt_l_flat, hf_l_flat, rel_l2_tol, f"{spec.name}: M2 logits global rel_l2 mismatch"
                    )
                torch.testing.assert_close(
                    _full_tensor(xt_loss).detach().float(),
                    hf_loss.detach().float(),
                    rtol=loss_rtol,
                    atol=loss_atol,
                )

                compared_inputs = 0
                for key, xt_tensor in xt_input_tensors.items():
                    hf_grad = _hf_input_grad(hf_out, key)
                    if hf_grad is None:
                        continue
                    assert xt_tensor.grad is not None, (
                        f"{spec.name}: XT {key} (sample {sample_idx}) received no gradient in M2"
                    )
                    xt_grad_flat = _full_tensor(xt_tensor.grad).float()
                    hf_grad_flat = hf_grad.detach().float()
                    # 通用输入梯度同样先验非零有限参考梯度与有限候选梯度，杜绝双侧 0 == 0 或 NaN 假通过
                    assert torch.isfinite(hf_grad_flat).all() and hf_grad_flat.norm().item() > 0.0, (
                        f"{spec.name}: M2 reference {key} grad on sample {sample_idx} must be finite and non-zero"
                    )
                    assert torch.isfinite(xt_grad_flat).all(), (
                        f"{spec.name}: M2 XT {key} grad on sample {sample_idx} must be finite"
                    )
                    torch.testing.assert_close(xt_grad_flat, hf_grad_flat, rtol=m2_rtol, atol=m2_atol)
                    if rel_l2_tol is not None:
                        _assert_rel_l2_close(
                            xt_grad_flat,
                            hf_grad_flat,
                            rel_l2_tol,
                            f"{spec.name}: M2 {key} global rel_l2 mismatch",
                        )
                    compared_inputs += 1
                if compared_inputs == 0:
                    raise AssertionError(
                        f"{spec.name}: M2 default gate compared 0 input gradients on sample {sample_idx}; "
                        "expose inputs_embeds/pixel_values on sample_in and hf_twin_runner result"
                    )
    finally:
        torch.use_deterministic_algorithms(prev_deterministic, warn_only=prev_warn_only)
        torch.backends.cuda.matmul.allow_tf32 = prev_matmul_tf32


def _torch_compile_default_check(spec: ModelConformanceSpec, hf_dir: Path) -> None:
    """Default I5 gate: compiled loss + global/per-param grads must match eager within locked tiers."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(spec.seed)
        model_eager = _build_internal_model(spec, hf_dir)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(spec.seed)
        model_comp = _build_internal_model(spec, hf_dir)
    model_comp.load_state_dict(copy.deepcopy(model_eager.state_dict()))

    seq_e, loss_e = _sample_inputs_with_seed(spec, model_eager, spec.seed + 7)
    seq_c, loss_c = _sample_inputs_with_seed(spec, model_comp, spec.seed + 7)

    def _compiled_entry(seq_ctx: Any, loss_ctx: Any) -> Any:
        return _run_model(spec, model_comp, seq_ctx, loss_ctx)

    from torch._inductor import config as inductor_config

    prev_precision_casts = inductor_config.emulate_precision_casts
    inductor_config.emulate_precision_casts = True
    try:
        with _internal_tf32_guard():
            out_e = _run_model(spec, model_eager, seq_e, loss_e)
            loss_t_e = _scalar_loss(out_e)
            loss_t_e.backward()
            compiled_fwd = torch.compile(_compiled_entry, fullgraph=False, dynamic=False)
            out_c = compiled_fwd(seq_c, loss_c)
            loss_t_c = _scalar_loss(out_c)
            compile_rtol, compile_atol = _internal_gate_tols(spec, COMPILE_RTOL, COMPILE_ATOL)
            torch.testing.assert_close(loss_t_c, loss_t_e, rtol=compile_rtol, atol=compile_atol)
            loss_t_c.backward()
    finally:
        inductor_config.emulate_precision_casts = prev_precision_casts

    global_grad_tol, param_grad_tol = compile_grad_tols(spec)
    params_c = dict(model_comp.named_parameters())
    grads_e: list[torch.Tensor] = []
    grads_c: list[torch.Tensor] = []
    compared = 0
    ref_sq_norm = 0.0
    for name, pe in model_eager.named_parameters():
        if not pe.requires_grad:
            continue
        pc = params_c[name]
        if pe.grad is None:
            assert pc.grad is None, f"{spec.name}: eager grad None but compiled grad present on {name}"
            continue
        assert pc.grad is not None, f"Compiled model missing grad for {name}"
        ge = _full_tensor(pe.grad).float()
        gc = _full_tensor(pc.grad).float()
        assert torch.isfinite(ge).all() and torch.isfinite(gc).all(), f"{spec.name}: compile grad non-finite on {name}"
        # softmax 不变参数的解析梯度恒为 0，编译与 eager 仅差 ~1e-7 FP32 累加残差；非零梯度仍受严格 rel_l2 约束。
        _assert_rel_l2_close(gc, ge, param_grad_tol, f"{spec.name}: compile grad mismatch on {name}", atol=1e-6)
        grads_e.append(ge.reshape(-1))
        grads_c.append(gc.reshape(-1))
        compared += 1
        ref_sq_norm += float(ge.double().square().sum().item())
    # 与 Domino/AC/EP/DP2EP 门禁一致：先证明参考全局梯度非零，拒绝 0 == 0 的假阳性通过。
    assert compared > 0 and ref_sq_norm > 0.0, (
        f"{spec.name}: compile gate produced no non-zero reference gradients (compared={compared})"
    )
    _assert_rel_l2_close(
        torch.cat(grads_c),
        torch.cat(grads_e),
        global_grad_tol,
        f"{spec.name}: compile global grad rel_l2 mismatch",
    )


def _run_model(spec: ModelConformanceSpec, model: Any, seq_ctx: Any, loss_ctx: Any) -> Any:
    if spec.forward_fn is not None:
        return spec.forward_fn(model, seq_ctx, loss_ctx)
    return model(seq_ctx, loss_ctx)


def _sample_inputs_with_seed(spec: ModelConformanceSpec, model: Any, seed: int) -> tuple[Any, Any]:
    assert spec.build_sample_inputs is not None
    with torch.random.fork_rng(devices=list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []):
        torch.manual_seed(seed)
        seq_ctx, loss_ctx = spec.build_sample_inputs(model)
    return _move_to_model_device(seq_ctx, spec, model), _move_to_model_device(loss_ctx, spec, model)


def _move_to_model_device(obj: Any, spec: ModelConformanceSpec, model: Any) -> Any:
    try:
        device: Any = next(model.parameters()).device
    except StopIteration:
        device = spec.device
    if device is None or obj is None:
        return obj
    if isinstance(obj, (list, tuple)):
        return type(obj)(_move_to_model_device(x, spec, model) for x in obj)
    if isinstance(obj, dict):
        return {k: _move_to_model_device(v, spec, model) for k, v in obj.items()}
    if isinstance(obj, SequenceContext):
        # SequenceContext.to 刻意把 pixel_values 留在 CPU；保持其内置语义，仅同步张量/元数据字段。
        return obj.to(device)
    kw = getattr(obj, "loss_kwargs", None)
    if kw is not None:
        for k, v in list(vars(kw).items()):
            if isinstance(v, torch.Tensor):
                setattr(kw, k, v.to(device))
        return obj
    if hasattr(obj, "to"):
        return obj.to(device)
    return obj


def _fill_asymmetric_weights(model: nn.Module, seed: int) -> None:
    seen: set[int] = set()
    with torch.no_grad():
        for idx, (_, p) in enumerate(model.named_parameters(remove_duplicate=False)):
            if id(p) in seen or not p.is_floating_point():
                continue
            seen.add(id(p))
            positions = torch.arange(p.numel(), dtype=torch.float32).reshape(p.shape)
            vals = torch.sin(positions * 0.137 + (idx + 1) * (0.917 + seed * 0.0001)) * 1.5 + 0.31
            p.copy_(vals.to(dtype=p.dtype, device=p.device))
        seen_buf: set[int] = set()
        for b_idx, (name, buf) in enumerate(model.named_buffers()):
            if id(buf) in seen_buf or not buf.is_floating_point():
                continue
            seen_buf.add(id(buf))
            if name.endswith("e_score_correction_bias") or not torch.isfinite(buf).all():
                positions = torch.arange(buf.numel(), dtype=torch.float32).reshape(buf.shape)
                vals = torch.sin(positions * 0.073 + (b_idx + 1) * 0.41 + seed * 0.0001) * 0.02
                buf.copy_(vals.to(dtype=buf.dtype, device=buf.device))


def _loss_dict(outputs: Any) -> dict[str, torch.Tensor]:
    losses: dict[str, torch.Tensor] = {}
    if isinstance(outputs, dict):
        raw = outputs
    elif hasattr(type(outputs), "model_fields"):
        raw = {name: getattr(outputs, name) for name in type(outputs).model_fields}
    else:
        raw = {"loss": getattr(outputs, "loss", None), "extra_info": getattr(outputs, "extra_info", None)}
    if isinstance(raw.get("loss"), torch.Tensor):
        losses["loss"] = raw["loss"]
    for key in ("balancing_loss", "z_loss", "mtp_loss", "aux_loss"):
        if isinstance(raw.get(key), torch.Tensor):
            losses[key] = raw[key]
    extra = raw.get("extra_info")
    if isinstance(extra, dict):
        for key in ("balancing_loss", "z_loss", "mtp_loss", "aux_loss"):
            val = dict.get(extra, key)
            if key not in losses and isinstance(val, torch.Tensor):
                losses[key] = val
    return losses


def _scalar_loss(outputs: Any) -> torch.Tensor:
    losses = _loss_dict(outputs)
    if "loss" in losses:
        return losses["loss"]
    logits = _first_tensor(outputs)
    return logits.square().mean()


def _default_merge_micro_batches(seq_ctxs: list[Any], loss_ctxs: list[Any]) -> tuple[Any, Any]:
    s0, l0 = seq_ctxs[0], loss_ctxs[0]
    if isinstance(s0, SequenceContext):
        seq_cat: Any = SequenceContext.cat(seq_ctxs)
    elif isinstance(s0, torch.Tensor):
        seq_cat = torch.cat(seq_ctxs, dim=-1)
    else:
        seq_cat = list(seq_ctxs)

    if isinstance(l0, dict):
        loss_cat: Any = {}
        for k, v in l0.items():
            items = [lc[k] for lc in loss_ctxs]
            if hasattr(type(v), "cat"):
                loss_cat[k] = type(v).cat(items)
            else:
                loss_cat[k] = items
    elif isinstance(l0, torch.Tensor):
        loss_cat = torch.cat(loss_ctxs, dim=-1)
    else:
        loss_cat = list(loss_ctxs)
    return seq_cat, loss_cat


def _first_tensor(obj: Any) -> torch.Tensor:
    if isinstance(obj, torch.Tensor):
        return obj
    if isinstance(obj, dict):
        if "logits" in obj and isinstance(obj["logits"], torch.Tensor):
            return obj["logits"]
        for v in obj.values():
            if isinstance(v, torch.Tensor):
                return v
    if isinstance(obj, (tuple, list)):
        for v in obj:
            if isinstance(v, torch.Tensor):
                return v
    if hasattr(obj, "logits") and isinstance(obj.logits, torch.Tensor):
        return obj.logits
    raise AssertionError(f"Cannot extract tensor output from {type(obj)}")


def _full_tensor(t: torch.Tensor) -> torch.Tensor:
    if isinstance(t, DTensor):
        return t.full_tensor()
    return t.detach()


def _assert_m1_source_parity(
    spec: ModelConformanceSpec, source_tensors: Mapping[str, torch.Tensor], saved_a: Mapping[str, torch.Tensor]
) -> None:
    """M1 源盘逐键核对：普通键严格字节一致；显式转换豁免键也必须在源/落盘均存在且非空、shape 一致。"""
    exempt = set(spec.m1_source_conversion_exempt_keys)
    src_keys = set(source_tensors) - exempt
    out_keys = set(saved_a) - exempt
    missing = sorted(src_keys - out_keys)
    extra = sorted(out_keys - src_keys)
    assert not missing, f"{spec.name}: M1 saved_hf missing source keys: {missing[:5]}"
    assert not extra, f"{spec.name}: M1 saved_hf has extra keys not in source: {extra[:5]}"
    for key in sorted(src_keys):
        ts, to = source_tensors[key], saved_a[key]
        assert ts.shape == to.shape, f"{spec.name}: M1 source shape mismatch on {key}: {ts.shape} vs {to.shape}"
        assert ts.dtype == to.dtype, f"{spec.name}: M1 source dtype mismatch on {key}: {ts.dtype} vs {to.dtype}"
        if ts.numel() > 0:
            assert torch.equal(ts.contiguous().view(torch.uint8), to.contiguous().view(torch.uint8)), (
                f"{spec.name}: M1 source byte mismatch on {key}"
            )
    for key in sorted(exempt):
        assert key in source_tensors, f"{spec.name}: M1 conversion-exempt key {key!r} missing from source checkpoint"
        assert key in saved_a, f"{spec.name}: M1 conversion-exempt source key {key!r} silently dropped from saved_hf"
        ts, to = source_tensors[key], saved_a[key]
        assert ts.numel() > 0 and to.numel() > 0, (
            f"{spec.name}: M1 conversion-exempt key {key!r} must be non-empty in source and saved_hf"
        )
        assert ts.shape == to.shape, (
            f"{spec.name}: M1 conversion-exempt shape mismatch on {key}: {ts.shape} vs {to.shape}"
        )
        assert torch.isfinite(to.float()).all(), f"{spec.name}: M1 exempt {key} non-finite"
        assert torch.allclose(ts.float(), to.float(), atol=1e-2, rtol=1e-2), f"{spec.name}: exempt {key} value drift"
