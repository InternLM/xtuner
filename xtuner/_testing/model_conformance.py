"""Strict mounted-disk F3 Tier-2 model conformance suite.

- ``hf_checkpoint_env_var`` mandatory; gates verify checkpoint dir + shards on disk.
- Zero ``pytest.skip`` / ``unittest.SkipTest``; unsupported capabilities assert not-applicable.
- M1 byte/source parity; M2 native HF twin (FP32 elem 5e-5 / loss 1e-5 / global rel_l2 1e-5,
  BF16 1e-2; waivers enforce ``APPROVED_M2_BOUNDS``); M3 real 2-rank FSDP2 + non-zero media grads.
- Audited waiver rationales required; CI enforces ``APPROVED_D_WAIVERS``.
- Tier-1 synthetic suite lives in ``synthetic_conformance.py``.
"""

from __future__ import annotations

import copy
import dataclasses
import gc
import inspect
import json
import math
import os
import socket
import tempfile
import warnings
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import patch

import cloudpickle
import torch
import torch.distributed as dist
import torch.distributed.nn.functional as distF
import torch.multiprocessing as mp
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import FSDPModule
from torch.distributed.fsdp._runtime_utils import _apply_to_tensors
from torch.distributed.tensor import DTensor
from torch.utils._pytree import tree_flatten

from xtuner.v1.config import FSDPConfig
from xtuner.v1.data_proto import SequenceContext
from xtuner.v1.model.core.base import BaseModel
from xtuner.v1.model.core.compose import BaseComposeModel
from xtuner.v1.model.core.runtime_compile import apply_activation_checkpointing, clean_checkpoint_fqn
from xtuner.v1.model.hf.checkpoint_io import (
    assert_dcp_dir_not_pre_3b_legacy,
    bind_compose_checkpoint_io,
    bind_hf_checkpoint_io,
)
from xtuner.v1.rl.weight_update.data import RolloutWeightUpdateInfo, RolloutWeightUpdateTarget
from xtuner.v1.rl.weight_update.weight_iterator import WeightIterator
from xtuner.v1.utils import IGNORE_INDEX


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
# M3 compares BF16 production kernels against native HF; locked F3 relative-L2 bounds.
M3_LOSS_RTOL = 3e-2
M3_LOGITS_REL_L2_TOL = 8e-2
M3_GRAD_REL_L2_TOL = 1e-1

# 人工审批的 M2 豁免紧误差上界 (atol, rtol)；命中 M2 waiver 时仍按该上界执行全量数值断言。
APPROVED_M2_BOUNDS: dict[str, tuple[float, float]] = {
    "deepseek_v3": (5e-4, 5e-4),
}

# 人工审批的 M1 源盘 dtype 转换豁免键（仅 deepseek_v41 视觉塔 65 个 FP32 norm 权重 + L1 compressor.wkv FP32 权重，共 66 键）；未登记立即失败。
APPROVED_M1_EXEMPT_KEYS: dict[str, frozenset[str]] = {
    "deepseek_v41": frozenset(
        [f"vision.blocks.{i}.{norm}.weight" for i in range(32) for norm in ("norm1", "norm2")]
        + ["vision.norm.weight", "layers.1.attn.compressor.wkv.weight"]
    ),
}


# 允许审计豁免的门禁白名单：M1（磁盘字节往返）、DCP（权重往返）与 FSDP2_HYGIENE（结构卫生）不可豁免，且禁止同时豁免 M2+M3。
WAIVABLE_GATES = frozenset({"RL_WEIGHT_SYNC", "HF_LAYER", "DOMINO", "AC", "SP", "EP", "DP2EP", "COMPILE", "M2", "M3"})


__all__ = [
    "APPROVED_M1_EXEMPT_KEYS",
    "APPROVED_M2_BOUNDS",
    "M1_RTOL",
    "M1_ATOL",
    "M2_FP32_RTOL",
    "M2_FP32_ATOL",
    "M2_FP32_LOSS_RTOL",
    "M2_FP32_LOSS_ATOL",
    "M2_FP32_REL_L2_TOL",
    "M2_BF16_RTOL",
    "M2_BF16_ATOL",
    "I_GATE_RTOL",
    "I_GATE_ATOL",
    "DOMINO_GRAD_REL_L2_TOL",
    "DOMINO_PARAM_GRAD_REL_L2_TOL",
    "COMPILE_RTOL",
    "COMPILE_ATOL",
    "COMPILE_GRAD_REL_L2_TOL",
    "COMPILE_PARAM_GRAD_REL_L2_TOL",
    "COMPILE_BF16_GRAD_REL_L2_TOL",
    "COMPILE_BF16_PARAM_GRAD_REL_L2_TOL",
    "M3_LOSS_RTOL",
    "M3_LOGITS_REL_L2_TOL",
    "M3_GRAD_REL_L2_TOL",
    "WAIVABLE_GATES",
    "ModelConformanceSpec",
    "ModelConformanceSuite",
    "assert_nonzero_media_grad",
    "default_dcp_roundtrip_check",
    "resolve_hf_checkpoint_dir",
    "verify_hf_checkpoint_dir",
]


@dataclass(frozen=True)
class ModelConformanceSpec:
    """Declarative strict F3 spec for ``tests/model/<family>/test_conformance.py``.

    Args:
        name: Model family label for error/waiver messages.
        hf_checkpoint_env_var: Mandatory non-empty env var naming the mounted HF checkpoint directory.
        build_model_from_hf: ``(hf_dir) -> BaseModel`` factory that independently loads XTuner weights from
            verified disk shards under ``hf_dir`` (used by M1 mounted round-trip and I-gate fallback).
        build_tiny_config: Optional zero-arg factory for tiny/small internal-gate model (config with ``.build()``
            or ``nn.Module``); internal switch-invariance gates prefer it when set for speed, else use
            ``build_model_from_hf(hf_dir)``.
        internal_dtype: Dtype for the internal algebraic gates (default FP32; use BF16 for models whose
            attention kernel only supports BF16, e.g. DeepSeek-V3 MLA FlashAttention), which also selects
            the BF16 tolerance tier.
        build_sample_inputs: ``(model) -> (seq_ctx, loss_ctx)`` fresh sample inputs for internal I-gates.
        build_hf_reference_layer: Optional ``(hf_dir, layer_idx) -> (hf_layer, xt_layer, make_args_kwargs)``
            single-layer oracle factory; when None, the single-layer gate runs an explicit not-applicable check.
        build_reduced_hf_twin: Optional ``(hf_dir) -> (hf_twin_runner, xt_model, make_samples)`` factory for
            default M2/M3 gates. Both HF and XTuner models must load independently from disk shards of ``hf_dir``
            (or a verified on-disk reduced checkpoint materialized from those shards). ``make_samples()`` returns
            ``>= 2`` fresh ``(sample_in, sample_target)`` pairs per call; XT runs ``xt_model(sample_in, sample_target)``
            and HF runs ``hf_twin_runner(sample_in, sample_target)`` returning ``"logits"``, ``"loss"``, optionally
            ``"pixel_values"``/``"pixel_values_grad"`` and ``"params"`` (HF name -> Parameter/grad mapping).
        waivers: Optional ``{gate_id: non_empty_rationale}`` map restricted to ``WAIVABLE_GATES`` (never ``M1``/
            ``DCP``/``FSDP2_HYGIENE``/unknown keys, and ``M2``+``M3`` cannot both be waived). Waived M2 still runs
            two-sided disk loading, finite fwd/bwd, mandatory media-grad checks, and full numeric assertions
            against ``APPROVED_M2_BOUNDS`` (resolved by explicit ``family`` or unambiguous ``name``); unapproved
            waivers fail RED. Printed/warned, never skipped.
        family: Optional approved family key (e.g. ``"deepseek_v3"``/``"deepseek_v41"``) used to resolve
            ``APPROVED_M2_BOUNDS`` for a waived M2 gate.
    """

    name: str
    hf_checkpoint_env_var: str
    family: str | None = None
    build_model_from_hf: Callable[[Path], Any] | None = None
    build_tiny_config: Callable[[], Any] | None = None
    build_sample_inputs: Callable[[Any], tuple[Any, Any]] | None = None
    build_hf_reference_layer: Callable[[Path, int], Any] | None = None
    forward_fn: Callable[[Any, Any, Any], Any] | None = None
    merge_micro_batches: Callable[[list[Any], list[Any]], tuple[Any, Any]] | None = None
    domino_forward_fn: Callable[[Any, list[Any], list[Any]], Any] | None = None
    domino_loss_scale: float = 1.0
    domino_aux_loss_scale: float | None = None
    num_micro_batches: int = 2
    sp_check_fn: Callable[[ModelConformanceSpec], None] | None = None
    ep_check_fn: Callable[[ModelConformanceSpec], None] | None = None
    dp2ep_check_fn: Callable[[ModelConformanceSpec], None] | None = None
    compile_check_fn: Callable[[ModelConformanceSpec], None] | None = None
    ac_carry_check_fn: Callable[[ModelConformanceSpec], None] | None = None
    build_extra_hygiene_samples: Callable[[], Sequence[Any]] | None = None
    build_fsdp_config: Callable[[int], FSDPConfig] | None = None
    supports_ep: bool = False
    supports_sp: bool = True
    supports_domino: bool = False
    supports_dp2ep: bool = False
    supports_compile: bool = True
    supports_rl_weight_sync: bool = True
    supports_ac_carry: bool = True
    hf_strict: bool = True
    check_runtime_param_equality: bool = True
    save_dtype: torch.dtype = torch.bfloat16
    internal_dtype: torch.dtype = torch.float32
    device: str | None = None
    world_size: int = 2
    seed: int = 2026
    build_reduced_hf_twin: Callable[[Path], tuple[Any, Any, Callable[[], list[tuple[Any, Any]]]]] | None = None
    key_grad_probe_names: tuple[str | tuple[str, str], ...] = ()
    m1_source_conversion_exempt_keys: frozenset[str] = field(default_factory=frozenset)
    waivers: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.hf_checkpoint_env_var, str) or not self.hf_checkpoint_env_var.strip():
            raise ValueError(
                f"{self.name}: ModelConformanceSpec.hf_checkpoint_env_var must be a non-empty env var name "
                "(strict F3 forbids diskless fallback)"
            )
        exempt = self.m1_source_conversion_exempt_keys
        if not isinstance(exempt, frozenset):
            if isinstance(exempt, str) or not isinstance(exempt, (set, tuple, list)):
                raise ValueError(
                    f"{self.name}: m1_source_conversion_exempt_keys must be a collection of HF key strings"
                )
            object.__setattr__(self, "m1_source_conversion_exempt_keys", frozenset(exempt))
        if any(not isinstance(k, str) or not k.strip() for k in self.m1_source_conversion_exempt_keys):
            raise ValueError(f"{self.name}: m1_source_conversion_exempt_keys entries must be non-empty strings")
        if self.m1_source_conversion_exempt_keys:
            approved_m1 = APPROVED_M1_EXEMPT_KEYS.get(self.family or "", frozenset())
            unapproved_keys = sorted(self.m1_source_conversion_exempt_keys - approved_m1)
            if unapproved_keys:
                raise ValueError(
                    f"{self.name}: unapproved m1_source_conversion_exempt_keys {unapproved_keys[:3]} "
                    f"for family {self.family!r}; register in APPROVED_M1_EXEMPT_KEYS via human D* review"
                )
        if not isinstance(self.waivers, Mapping):
            raise ValueError(f"{self.name}: waivers must be a dict mapping gate id to non-empty rationale string")
        for gate, reason in self.waivers.items():
            if not isinstance(gate, str) or not gate.strip():
                raise ValueError(f"{self.name}: waiver gate keys must be non-empty strings")
            if not isinstance(reason, str) or not reason.strip():
                raise ValueError(f"{self.name}: waiver {gate!r} must carry a non-empty rationale string")
        invalid_gates = set(self.waivers) - WAIVABLE_GATES
        if invalid_gates:
            raise ValueError(
                f"{self.name}: non-waivable or unknown waiver gate(s) {sorted(invalid_gates)}; "
                f"allowed waivable gates are {sorted(WAIVABLE_GATES)} (M1/DCP/FSDP2_HYGIENE are never waivable)"
            )
        if "M2" in self.waivers and "M3" in self.waivers:
            raise ValueError(f"{self.name}: waiving both M2 and M3 on the same ModelConformanceSpec is forbidden")


class ModelConformanceSuite:
    """Strict Tier 2 F3 mixin: subclass declares ``SPEC`` and inherits all 13 gates with zero skips."""

    SPEC: ModelConformanceSpec

    def teardown_method(self) -> None:
        # Release per-test CUDA allocator cache so consecutive 13-gate runs stay within 2-GPU memory.
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def test_hf_save_load_byte_equal_roundtrip(self) -> None:
        """M1：挂载盘真实权重加载 -> save_hf -> 独立扰动新实例 from_hf -> save_hf 字节级一致，并逐键对齐源盘。"""
        spec = self.SPEC
        hf_dir = resolve_hf_checkpoint_dir(spec)

        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(spec.seed)
            model_a = _build_mounted_model(spec, hf_dir)
        assert isinstance(model_a, BaseModel), (
            f"{spec.name}: M1 requires build_model_from_hf/build_tiny_config to return a BaseModel"
        )
        source_hf = model_a.checkpoint_io.hf_path if model_a.checkpoint_io is not None else None
        source_dir = Path(source_hf) if source_hf is not None else None
        if spec.build_model_from_hf is None:
            _fill_asymmetric_weights(model_a, spec.seed)
        has_asym = any(
            p.ndim >= 2 and (p.shape[-2] != p.shape[-1] or not torch.equal(p.detach(), p.detach().transpose(-2, -1)))
            for p in model_a.parameters()
        )
        assert has_asym, (
            f"{spec.name}: expected at least one non-square or non-symmetric weight for M1 round-trip gate"
        )

        with _hf_save_device_compat(), tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            if source_dir is None or not (source_dir / "config.json").is_file():
                src_dir = root / "src_meta"
                src_dir.mkdir()
                model_a.set_hf(src_dir)
            hf_dir_1 = root / "save_a"
            model_a.save_hf(hf_dir_1, save_dtype=spec.save_dtype)
            verify_hf_checkpoint_dir(hf_dir_1)
            saved_a = _load_safetensors_dir(hf_dir_1)
            assert saved_a, f"{spec.name}: save_hf produced no tensors"

            if spec.build_model_from_hf is not None:
                assert source_dir is not None and source_dir.is_dir() and any(source_dir.glob("*.safetensors")), (
                    f"{spec.name}: M1 requires build_model_from_hf to load from an on-disk source checkpoint"
                )
                source_tensors = _load_safetensors_dir(source_dir)
                _assert_m1_source_parity(spec, source_tensors, saved_a)

            pinned_runtime_names, pinned_hf_keys = _collect_fp32_pinned_params(model_a)
            if spec.save_dtype != torch.float32:
                for hf_key in sorted(pinned_hf_keys):
                    assert hf_key in saved_a, f"{spec.name}: pinned FP32 HF key {hf_key!r} missing from save_hf"
                    assert saved_a[hf_key].dtype == torch.float32, (
                        f"{spec.name}: pinned FP32 param {hf_key!r} saved with dtype {saved_a[hf_key].dtype}, "
                        "expected torch.float32"
                    )

            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(spec.seed + 1)
                model_b = _build_mounted_model(spec, hf_dir)
            assert isinstance(model_b, BaseModel)
            if model_b is model_a:
                raise AssertionError(f"{spec.name}: M1 requires two independent model instances, got the same object")
            with torch.no_grad():
                for p in model_b.parameters():
                    if p.is_floating_point():
                        p.fill_(123.0)
            model_b.from_hf(hf_dir_1, strict=spec.hf_strict)

            if spec.check_runtime_param_equality:
                params_a = dict(model_a.named_parameters())
                params_b = dict(model_b.named_parameters())
                assert set(params_a) == set(params_b), "Parameter names changed across from_hf"
                for name in params_a:
                    pa, pb = params_a[name].detach(), params_b[name].detach()
                    expected_dtype = (
                        pa.dtype
                        if (name in pinned_runtime_names and spec.save_dtype != torch.float32)
                        else spec.save_dtype
                    )
                    pa_cpu = _full_tensor(pa).cpu().to(expected_dtype)
                    pb_cpu = _full_tensor(pb).cpu().to(expected_dtype)
                    torch.testing.assert_close(pb_cpu, pa_cpu, rtol=M1_RTOL, atol=M1_ATOL)
                    assert torch.equal(pa_cpu, pb_cpu), f"Runtime param mismatch after from_hf: {name}"

            hf_dir_2 = root / "save_b"
            model_b.save_hf(hf_dir_2, save_dtype=spec.save_dtype)
            verify_hf_checkpoint_dir(hf_dir_2)
            saved_b = _load_safetensors_dir(hf_dir_2)

        assert set(saved_a) == set(saved_b), (
            f"HF key set changed after round-trip: only_a={sorted(set(saved_a) - set(saved_b))[:5]}, "
            f"only_b={sorted(set(saved_b) - set(saved_a))[:5]}"
        )
        for key in saved_a:
            ta, tb = saved_a[key].contiguous(), saved_b[key].contiguous()
            assert ta.shape == tb.shape and ta.dtype == tb.dtype, (
                f"Shape/dtype mismatch on {key}: {ta.shape} vs {tb.shape}"
            )
            if ta.numel() > 0:
                assert torch.equal(ta.view(torch.uint8), tb.view(torch.uint8)), (
                    f"Byte mismatch after HF round-trip: {key}"
                )
                torch.testing.assert_close(ta.float(), tb.float(), rtol=M1_RTOL, atol=M1_ATOL)

    def test_rl_weight_iterator_hf_parity(self) -> None:
        """I2（RL 权重同步）：WeightIterator HF-bucket 导出的 key/shape/dtype/数值与 save_hf 完全一致。"""
        spec = self.SPEC
        hf_dir = resolve_hf_checkpoint_dir(spec)
        if _waived(spec, "RL_WEIGHT_SYNC"):
            return
        if not spec.supports_rl_weight_sync:
            assert spec.supports_rl_weight_sync is False
            return

        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(spec.seed)
            model = _build_internal_model(spec, hf_dir)
        assert isinstance(model, BaseModel), f"{spec.name}: RL WeightIterator gate requires a BaseModel"
        if spec.build_model_from_hf is None:
            _fill_asymmetric_weights(model, spec.seed + 3)
        if isinstance(model, BaseComposeModel):
            for _, tower_mod in model.iter_weight_sync_towers(language_only=False):
                tower_mod._notify_weights_rematerialized()
        else:
            model._notify_weights_rematerialized()

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src_dir = root / "src_meta"
            src_dir.mkdir()
            model.set_hf(src_dir)
            ref_dir = root / "ref_hf"
            with _hf_save_device_compat():
                model.save_hf(ref_dir, save_dtype=torch.bfloat16)
            ref_tensors = _load_safetensors_dir(ref_dir)
        assert ref_tensors, "Reference save_hf produced no tensors"

        for transport_type, backend in (("ipc", "pytorch"), ("nccl", "pytorch"), ("checkpoint_engine", "sglang")):
            iterator = _make_weight_iterator(model, transport_type, backend)
            with _hf_save_device_compat():
                groups = [list(group) for group in iterator.iter_batch_groups()]
            if isinstance(model, BaseComposeModel):
                towers = model.iter_weight_sync_towers(language_only=False)
                assert len(groups) == len(towers), f"Expected {len(towers)} tower groups, got {len(groups)}"
                for group, (tower_name, tower_mod) in zip(groups, towers):
                    group_keys = {k for b in group for k in b.state_dict}
                    expected_tower_keys = _expected_hf_keys(tower_mod)
                    assert group_keys == expected_tower_keys, f"Tower {tower_name} group keys mismatch"

            batches = [b for group in groups for b in group]
            exported = _merge_batches(batches)
            assert set(exported) == set(ref_tensors), (
                f"[{transport_type}] exported HF keys != save_hf keys: "
                f"missing={sorted(set(ref_tensors) - set(exported))[:5]}, extra={sorted(set(exported) - set(ref_tensors))[:5]}"
            )
            for key, ref_t in ref_tensors.items():
                got = exported[key]
                assert got.shape == ref_t.shape and got.dtype == ref_t.dtype
                assert torch.equal(got.detach().cpu(), ref_t.cpu()), f"[{transport_type}] {key} value mismatch"
            if backend in ("pytorch", "vllm"):
                assert batches[-1].finished and batches[-1].state_dict == {}, "Missing single final marker"

        if isinstance(model, BaseComposeModel):
            lang_iterator = _make_weight_iterator(
                model,
                "ipc",
                "pytorch",
                rollout_config=SimpleNamespace(
                    extra_rollout_config={"lmdeploy_language_model_only": True},
                    expert_parallel_size=1,
                    tensor_parallel_size=1,
                ),
            )
            with _hf_save_device_compat():
                lang_groups = [list(group) for group in lang_iterator.iter_batch_groups()]
            lang_towers = model.iter_weight_sync_towers(language_only=True)
            assert len(lang_groups) == len(lang_towers), "language_only should export only language towers"
            expected_lang_keys = set().union(*(_expected_hf_keys(t) for _, t in lang_towers)) if lang_towers else set()
            assert _merge_batches([b for g in lang_groups for b in g]).keys() == expected_lang_keys
            lang_batches = [b for g in lang_groups for b in g]
            assert lang_batches[-1].finished and lang_batches[-1].state_dict == {}

    def test_decoder_layer_fwd_bwd_bitwise_parity_with_hf(self) -> None:
        """单层 oracle 二分门禁：配置 build_hf_reference_layer 时逐位比对，未配置时显式不适用通过（零 SkipTest）。"""
        spec = self.SPEC
        hf_dir = resolve_hf_checkpoint_dir(spec)
        if _waived(spec, "HF_LAYER"):
            return
        if spec.build_hf_reference_layer is None:
            assert spec.build_hf_reference_layer is None
            return

        hf_layer, xt_layer, make_args_kwargs = spec.build_hf_reference_layer(hf_dir, 0)
        assert isinstance(hf_layer, nn.Module) and isinstance(xt_layer, nn.Module)
        xt_params = list(xt_layer.parameters())
        if xt_params:
            hf_layer.to(xt_params[0].device)
        hf_layer.train()
        xt_layer.train()

        args_h, kwargs_h = make_args_kwargs()
        args_x, kwargs_x = make_args_kwargs()
        out_h = _first_tensor(hf_layer(*args_h, **kwargs_h))
        out_x = _first_tensor(xt_layer(*args_x, **kwargs_x))
        torch.testing.assert_close(out_x, out_h, rtol=HF_LAYER_RTOL, atol=HF_LAYER_ATOL)
        out_x.sum().backward()
        out_h.sum().backward()

        hf_params = dict(hf_layer.named_parameters())
        for name, xp in xt_layer.named_parameters():
            assert name in hf_params, f"XT layer param {name} missing on HF reference layer"
            hp = hf_params[name]
            assert xp.grad is not None and hp.grad is not None
            torch.testing.assert_close(xp.grad, hp.grad, rtol=HF_LAYER_RTOL, atol=HF_LAYER_ATOL)

    def test_domino_micro_batch_loss_and_grad_parity(self) -> None:
        """I3：Domino 微批与单批拼接前向的 loss、AuxLoss 与全部可训练参数梯度等价；关闭时显式不适用。"""
        spec = self.SPEC
        hf_dir = resolve_hf_checkpoint_dir(spec)
        if _waived(spec, "DOMINO"):
            return
        if not spec.supports_domino:
            assert spec.supports_domino is False
            return
        assert spec.build_sample_inputs is not None, f"{spec.name}: Domino gate requires build_sample_inputs"

        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(spec.seed)
            model_ref = _build_internal_model(spec, hf_dir)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(spec.seed)
            model_mb = _build_internal_model(spec, hf_dir)
        model_mb.load_state_dict(copy.deepcopy(model_ref.state_dict()))

        seq_ctxs: list[Any] = []
        loss_ctxs: list[Any] = []
        for i in range(spec.num_micro_batches):
            s_i, l_i = _sample_inputs_with_seed(spec, model_ref, spec.seed + 100 + i)
            seq_ctxs.append(s_i)
            loss_ctxs.append(l_i)

        if spec.merge_micro_batches is not None:
            seq_cat, loss_cat = spec.merge_micro_batches(seq_ctxs, loss_ctxs)
        else:
            seq_cat, loss_cat = _default_merge_micro_batches(seq_ctxs, loss_ctxs)

        with _internal_tf32_guard(), _internal_fp64_numerics(spec):
            out_ref = _run_model(spec, model_ref, copy.deepcopy(seq_cat), copy.deepcopy(loss_cat))
            losses_ref = _loss_dict(out_ref)
            assert "loss" in losses_ref, f"{spec.name}: model output must expose 'loss' for Domino gate"
            losses_ref["loss"].backward()

            seqs_mb = copy.deepcopy(seq_ctxs)
            lctxs_mb = copy.deepcopy(loss_ctxs)
            if spec.domino_forward_fn is not None:
                out_mb = spec.domino_forward_fn(model_mb, seqs_mb, lctxs_mb)
            elif spec.forward_fn is not None:
                out_mb = _run_model(spec, model_mb, seqs_mb, lctxs_mb)
            elif hasattr(model_mb, "_micro_batch_forward"):
                out_mb = model_mb._micro_batch_forward(seqs_mb, lctxs_mb)
            else:
                out_mb = _run_model(spec, model_mb, seqs_mb, lctxs_mb)

            losses_mb = _loss_dict(out_mb)
            assert "loss" in losses_mb, f"{spec.name}: Domino output must expose 'loss'"
            mb_main = losses_mb["loss"] * spec.domino_loss_scale
            gate_rtol, gate_atol = internal_gate_tols(spec, I_GATE_RTOL, I_GATE_ATOL)
            torch.testing.assert_close(mb_main, losses_ref["loss"], rtol=gate_rtol, atol=gate_atol)

            aux_scale = spec.domino_loss_scale if spec.domino_aux_loss_scale is None else spec.domino_aux_loss_scale
            for aux_name in ("balancing_loss", "z_loss", "mtp_loss", "aux_loss"):
                if aux_name in losses_ref:
                    assert aux_name in losses_mb, f"{spec.name}: Domino output missing auxiliary loss {aux_name}"
                    torch.testing.assert_close(
                        losses_mb[aux_name] * aux_scale, losses_ref[aux_name], rtol=gate_rtol, atol=gate_atol
                    )
            mb_main.backward()

        ref_params = dict(model_ref.named_parameters())
        mb_params = dict(model_mb.named_parameters())
        assert set(ref_params) == set(mb_params)
        global_grad_tol, param_grad_tol = domino_grad_tols(spec)
        grads_ref: list[torch.Tensor] = []
        grads_mb: list[torch.Tensor] = []
        nonzero_grad = False
        for name, p_ref in ref_params.items():
            p_mb = mb_params[name]
            if p_ref.grad is None and p_mb.grad is None:
                continue
            assert p_ref.grad is not None and p_mb.grad is not None, f"Grad None mismatch on {name}"
            g_ref = _full_tensor(p_ref.grad).float()
            g_mb = _full_tensor(p_mb.grad).float()
            assert torch.isfinite(g_ref).all() and torch.isfinite(g_mb).all(), (
                f"{spec.name}: Domino grad non-finite on {name}"
            )
            _assert_rel_l2_close(g_mb, g_ref, param_grad_tol, f"{spec.name}: Domino grad mismatch on {name}")
            grads_ref.append(g_ref.reshape(-1))
            grads_mb.append(g_mb.reshape(-1))
            nonzero_grad = nonzero_grad or bool(g_ref.abs().sum().item() > 0)
        assert grads_ref and nonzero_grad, f"{spec.name}: Domino gate produced no non-zero gradients"
        _assert_rel_l2_close(
            torch.cat(grads_mb),
            torch.cat(grads_ref),
            global_grad_tol,
            f"{spec.name}: Domino global grad rel_l2 mismatch",
        )

    def test_activation_checkpointing_preserves_cross_layer_carry_grads(self) -> None:
        """I1：SPEC 模型真实层栈包重入 AC 后 loss 与全部可训练梯度与 eager 一致；关闭时显式不适用。"""
        spec = self.SPEC
        hf_dir = resolve_hf_checkpoint_dir(spec)
        if _waived(spec, "AC"):
            return
        if not spec.supports_ac_carry:
            assert spec.supports_ac_carry is False
            return
        if spec.ac_carry_check_fn is not None:
            spec.ac_carry_check_fn(spec)
            return
        assert spec.build_sample_inputs is not None, (
            f"{spec.name}: AC gate requires build_sample_inputs or ac_carry_check_fn"
        )

        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(spec.seed)
            model_eager = _build_internal_model(spec, hf_dir)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(spec.seed)
            model_ac = _build_internal_model(spec, hf_dir)
        model_ac.load_state_dict(copy.deepcopy(model_eager.state_dict()))

        layers_ac = getattr(model_ac, "layers", None)
        if layers_ac is None:
            lang = getattr(model_ac, "language_model", None)
            layers_ac = getattr(lang, "layers", None) if lang is not None else None
        if not isinstance(layers_ac, (nn.ModuleDict, nn.ModuleList)) or len(layers_ac) == 0:
            raise AssertionError(
                f"{spec.name}: model has no non-empty .layers (or language_model.layers) ModuleDict/ModuleList; "
                "provide ac_carry_check_fn for custom cross-layer Carry stacks"
            )
        keys: list[Any] = (
            list(layers_ac.keys()) if isinstance(layers_ac, nn.ModuleDict) else list(range(len(layers_ac)))
        )
        for k in keys:
            layers_ac[k] = apply_activation_checkpointing(layers_ac[k], preserve_rng_state=True)

        seq_e, loss_e = _sample_inputs_with_seed(spec, model_eager, spec.seed + 31)
        seq_a, loss_a = _sample_inputs_with_seed(spec, model_ac, spec.seed + 31)
        with _internal_tf32_guard():
            out_e = _run_model(spec, model_eager, seq_e, loss_e)
            out_a = _run_model(spec, model_ac, seq_a, loss_a)
            loss_t_e = _scalar_loss(out_e)
            loss_t_a = _scalar_loss(out_a)
            ac_rtol, ac_atol = internal_gate_tols(spec, AC_RTOL, AC_ATOL)
            torch.testing.assert_close(loss_t_a, loss_t_e, rtol=ac_rtol, atol=ac_atol)
            loss_t_e.backward()
            loss_t_a.backward()

        params_e = {clean_checkpoint_fqn(n): p for n, p in model_eager.named_parameters() if p.requires_grad}
        params_a = {clean_checkpoint_fqn(n): p for n, p in model_ac.named_parameters() if p.requires_grad}
        assert set(params_e) == set(params_a)
        compared = 0
        nonzero = False
        for name, pe in params_e.items():
            pa = params_a[name]
            if pe.grad is None and pa.grad is None:
                continue
            assert pe.grad is not None and pa.grad is not None, f"AC grad None mismatch on {name}"
            ge, ga = _full_tensor(pe.grad), _full_tensor(pa.grad)
            _assert_rel_l2_close(ga, ge, ac_rtol, f"{spec.name}: AC grad mismatch on {name}")
            compared += 1
            nonzero = nonzero or bool(ge.abs().sum().item() > 0)
        assert compared > 0 and nonzero, f"{spec.name}: AC gate produced no non-zero gradients"

    def test_fsdp2_non_dataclass_hygiene(self) -> None:
        """FSDP2 卫生：SequenceContext 与普通 StaticMeta 非 dataclass 普通 __dict__，Carry 为含 Tensor 的 NamedTuple。"""
        spec = self.SPEC
        hf_dir = resolve_hf_checkpoint_dir(spec)

        model = _build_internal_model(spec, hf_dir)
        if spec.build_sample_inputs is not None:
            seq_ctx, _ = _sample_inputs_with_seed(spec, model, spec.seed)
            ctx0 = seq_ctx[0] if isinstance(seq_ctx, list) else seq_ctx
        else:
            ctx0 = SequenceContext.from_input_ids(
                (cast(torch.LongTensor, torch.tensor([[1, 2, 3]], dtype=torch.long)),), device="cpu"
            )
        assert not dataclasses.is_dataclass(ctx0), "SequenceContext must not be @dataclass (FSDP2 dataclasses.replace)"
        assert hasattr(ctx0, "__dict__"), "SequenceContext must keep plain __dict__ for sp_batch_broadcast vars()"
        assert _apply_to_tensors(lambda t: t * 2.0, ctx0) is ctx0

        extra_samples = list(spec.build_extra_hygiene_samples()) if spec.build_extra_hygiene_samples else []
        for sample in extra_samples:
            if isinstance(sample, tuple) and hasattr(sample, "_fields"):
                leaves, _ = tree_flatten(sample)
                assert any(isinstance(leaf, torch.Tensor) for leaf in leaves), (
                    f"DynamicCarry {type(sample)} must expose Tensor pytree leaves"
                )
                mapped = _apply_to_tensors(lambda t: t * 1, sample)
                assert isinstance(mapped, type(sample)), f"NamedTuple carry type changed: {type(mapped)}"
                continue
            assert not dataclasses.is_dataclass(sample), f"StaticMeta sample {type(sample)} must not be @dataclass"
            assert _apply_to_tensors(lambda t: t, sample) is sample

    def test_sequence_parallel_matches_single_rank(self) -> None:
        """I2（SP）：默认校验 SP 切分前向 logits 汇总与单卡一致且聚合梯度一致；关闭时显式不适用（零 SkipTest）。"""
        spec = self.SPEC
        _ = resolve_hf_checkpoint_dir(spec)
        if _waived(spec, "SP"):
            return
        if not spec.supports_sp:
            assert spec.supports_sp is False
            return
        if spec.sp_check_fn is not None:
            spec.sp_check_fn(spec)
            return
        _run_distributed_gate(spec, "sp")

    def test_moe_ep_parity(self) -> None:
        """I4（EP）：开启时跑 EP hook/默认门禁；关闭时断言模型 config 与运行时均未声明 EP（零 SkipTest）。"""
        spec = self.SPEC
        hf_dir = resolve_hf_checkpoint_dir(spec)
        if _waived(spec, "EP"):
            return
        if not spec.supports_ep:
            _assert_no_ep_claimed(spec, hf_dir, capability="ep")
            return
        if spec.ep_check_fn is not None:
            spec.ep_check_fn(spec)
            return
        _run_distributed_gate(spec, "ep")

    def test_dp2ep_parity(self) -> None:
        """I4（dp2ep）：开启时跑 hook/默认 DP×EP 门禁；关闭时断言模型无 EP/dp2ep 声明或 EP MoE 运行时（零 SkipTest）。"""
        spec = self.SPEC
        hf_dir = resolve_hf_checkpoint_dir(spec)
        if _waived(spec, "DP2EP"):
            return
        if not spec.supports_dp2ep:
            _assert_no_ep_claimed(spec, hf_dir, capability="dp2ep")
            return
        if spec.dp2ep_check_fn is not None:
            spec.dp2ep_check_fn(spec)
            return
        _run_distributed_gate(spec, "dp2ep")

    def test_torch_compile_matches_eager(self) -> None:
        """I5：torch.compile 前向 loss 与反向梯度与 eager 一致；关闭时显式不适用（零 SkipTest）。"""
        spec = self.SPEC
        hf_dir = resolve_hf_checkpoint_dir(spec)
        if _waived(spec, "COMPILE"):
            return
        if not spec.supports_compile:
            assert spec.supports_compile is False
            return
        if spec.compile_check_fn is not None:
            spec.compile_check_fn(spec)
            return
        _torch_compile_default_check(spec, hf_dir)

    def test_m2_reduced_hf_twin_e2e_oracle_bitwise_fwd_bwd(self) -> None:
        """M2：XTUNER_HF_IMPL=true 下双侧独立磁盘加载 HF Twin 与 XT 裁层 Twin，锁定容差对齐且 VLM 媒体梯度非零。"""
        spec = self.SPEC
        hf_dir = resolve_hf_checkpoint_dir(spec)
        m2_waived = _waived(spec, "M2")
        prev = os.environ.get("XTUNER_HF_IMPL")
        os.environ["XTUNER_HF_IMPL"] = "true"
        try:
            if m2_waived:
                # M2 豁免仍强制双侧独立磁盘加载、有限前反向、VLM 视频/图像梯度门禁与审批紧上界全量数值比对。
                if spec.build_reduced_hf_twin is None:
                    raise AssertionError(
                        f"{spec.name}: waived M2 still requires build_reduced_hf_twin for "
                        "two-sided disk loading and VLM media-grad verification"
                    )
                family_key = _resolve_m2_waiver_family(spec)
                waived_atol, waived_rtol = APPROVED_M2_BOUNDS[family_key]
                _m2_twin_default_check(spec, hf_dir, atol_override=waived_atol, rtol_override=waived_rtol)
            elif spec.build_reduced_hf_twin is not None:
                _m2_twin_default_check(spec, hf_dir)
            else:
                raise AssertionError(f"{spec.name}: strict F3 M2 requires build_reduced_hf_twin (no skip)")
        finally:
            if prev is None:
                os.environ.pop("XTUNER_HF_IMPL", None)
            else:
                os.environ["XTUNER_HF_IMPL"] = prev

    def test_m3_fsdp2_prod_loss_logits_and_key_param_grads_vs_hf(self) -> None:
        """M3：2-rank FSDP2 + train() + XTUNER_HF_IMPL=false 生产路径多样本 token 加权 loss/logits/探针梯度对齐 HF Twin。"""
        spec = self.SPEC
        hf_dir = resolve_hf_checkpoint_dir(spec)
        if _waived(spec, "M3"):
            return
        if spec.build_reduced_hf_twin is None:
            raise AssertionError(f"{spec.name}: strict F3 M3 requires build_reduced_hf_twin (no skip)")
        prev = os.environ.get("XTUNER_HF_IMPL")
        os.environ["XTUNER_HF_IMPL"] = "false"
        try:
            _m3_twin_default_check(spec, hf_dir)
        finally:
            if prev is None:
                os.environ.pop("XTUNER_HF_IMPL", None)
            else:
                os.environ["XTUNER_HF_IMPL"] = prev

    def test_dcp_save_load_roundtrip(self) -> None:
        """I6：post-3B DCP 保存/加载逐位恢复 + pre-3B 扁平遗留目录拒绝；始终执行，零 SkipTest。"""
        spec = self.SPEC
        _ = resolve_hf_checkpoint_dir(spec)
        default_dcp_roundtrip_check(spec)


def _resolve_m2_waiver_family(spec: ModelConformanceSpec) -> str:
    """Resolve the approved M2 bounds family key (explicit ``family`` first, unambiguous ``name`` fallback)."""
    if spec.family is not None:
        if spec.family not in APPROVED_M2_BOUNDS:
            raise AssertionError(f"{spec.name}: waived M2 family {spec.family!r} missing from APPROVED_M2_BOUNDS")
        return spec.family
    normalized_name = "".join(ch for ch in spec.name.lower() if ch.isalnum())
    matches = [fam for fam in APPROVED_M2_BOUNDS if fam.replace("_", "") in normalized_name]
    if len(matches) == 1:
        return matches[0]
    raise AssertionError(f"{spec.name}: waived M2 requires APPROVED_M2_BOUNDS entry; set family")


# =============================================================================
# Module-level helpers & distributed workers (shared low-level primitives, no skips)
# =============================================================================


def verify_hf_checkpoint_dir(hf_dir: Path) -> Path:
    """Verify a mounted HF checkpoint directory has ``config.json`` and every referenced shard on disk.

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
    """Resolve ``spec.hf_checkpoint_env_var`` to a verified mounted checkpoint dir, failing RED when absent."""
    env_name = spec.hf_checkpoint_env_var
    raw = os.environ.get(env_name)
    if not raw or not raw.strip():
        raise RuntimeError(
            f"{spec.name}: mounted HF checkpoint env var {env_name!r} is unset or empty; "
            "strict F3 conformance requires a mounted checkpoint on disk"
        )
    return verify_hf_checkpoint_dir(Path(raw.strip()))


def assert_nonzero_media_grad(grad: torch.Tensor | None, label: str = "pixel_values") -> None:
    """Assert ``pixel_values.grad`` exists, is finite and has strictly positive L2 norm (F3 VLM gate)."""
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
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.bind(("127.0.0.1", 0))
            port = int(sock.getsockname()[1])
        dist.init_process_group(
            "gloo",
            init_method=f"tcp://127.0.0.1:{port}",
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


# =============================================================================
# Module-level helpers & distributed workers (shared low-level primitives, no skips)
# =============================================================================


def _waived(spec: ModelConformanceSpec, gate_id: str) -> bool:
    reason = spec.waivers.get(gate_id)
    if reason is None:
        return False
    msg = f"F3 audited waiver [{gate_id}] for {spec.name}: {reason}"
    print(f"[F3 WAIVER] {msg}", flush=True)
    warnings.warn(msg, UserWarning, stacklevel=3)
    return True


@contextmanager
def _hf_save_device_compat() -> Iterator[None]:
    """CPU 上 save_hf / WeightIterator 仍调用加速器显存统计与清缓存接口；无 CUDA 时给 torch.cpu 补空操作钩子。"""
    if torch.cuda.is_available():
        with nullcontext():
            yield
        return
    with patch.multiple(
        torch.cpu,
        create=True,
        empty_cache=lambda *args, **kwargs: None,
        reset_peak_memory_stats=lambda: None,
        max_memory_allocated=lambda: 0,
    ):
        yield


def _build_internal_model(spec: ModelConformanceSpec, hf_dir: Path | None = None, *, ep_size: int = 1) -> Any:
    built = spec.build_tiny_config() if getattr(spec, "build_tiny_config", None) is not None else None
    if built is None:
        assert spec.build_model_from_hf is not None, f"{spec.name}: requires build_tiny_config or build_model_from_hf"
        resolved_hf = hf_dir if hf_dir is not None else resolve_hf_checkpoint_dir(spec)
        builder = spec.build_model_from_hf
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
    if getattr(spec, "build_tiny_config", None) is not None:
        built = spec.build_tiny_config()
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
    """显式不适用断言：关闭 EP/dp2ep 时模型配置与运行时确实未声明 EP（config.ep_size=1 且 MoE 运行时未开 EP）。"""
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


def _collect_fp32_pinned_params(model: BaseModel) -> tuple[set[str], set[str]]:
    owners: list[tuple[str, BaseModel]] = [("", model)]
    if isinstance(model, BaseComposeModel):
        owners.extend(
            (ts.name, ts.module) for ts in model.named_towers() if ts.module is not None and ts.module is not model
        )

    pinned_runtime_names: set[str] = set()
    pinned_hf_keys: set[str] = set()
    for prefix, owner in owners:
        owner._notify_weights_rematerialized()
        pinned_names = owner.precision.param_names
        if not pinned_names:
            continue
        cio = owner.checkpoint_io
        assert cio is not None
        for pname in pinned_names:
            load_spec = cio.load_spec_mapping.get(pname)
            hf_keys = load_spec.global_hf_keys if load_spec is not None else cio.to_hf_key_list(pname)
            pinned_hf_keys.update(hf_keys)
        for pname, _param in owner.named_parameters():
            if owner._clean_param_name(pname) in pinned_names:
                pinned_runtime_names.add(f"{prefix}.{pname}" if prefix else pname)
    return pinned_runtime_names, pinned_hf_keys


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


def _param_grad_map(source: Any) -> dict[str, torch.Tensor]:
    if source is None:
        return {}
    raw: Any = source
    if isinstance(source, nn.Module):
        raw = dict(source.named_parameters())
    elif isinstance(source, Mapping):
        raw = source
    elif hasattr(source, "named_parameters") and not isinstance(source, Mapping):
        raw = dict(source.named_parameters())
    elif callable(source):
        raw = dict(source())
    else:
        raw = dict(source)
    out: dict[str, torch.Tensor] = {}
    for name, val in raw.items():
        if isinstance(val, nn.Parameter):
            if val.grad is not None:
                out[str(name)] = _full_tensor(val.grad).detach().float().cpu()
        elif isinstance(val, torch.Tensor):
            grad = val.grad if val.grad is not None else val
            out[str(name)] = _full_tensor(grad).detach().float().cpu()
    return out


def _hf_param_grads(hf_out: Mapping[str, Any], hf_twin_runner: Any) -> dict[str, torch.Tensor]:
    grads = _param_grad_map(hf_out.get("params"))
    if grads:
        return grads
    for attr in ("params", "named_parameters"):
        candidate = getattr(hf_twin_runner, attr, None)
        if candidate is not None:
            return _param_grad_map(candidate)
    return {}


def _target_token_count(target: Any) -> int:
    if target is None:
        return 1
    if isinstance(target, Mapping) and "lm" in target:
        return _target_token_count(target["lm"])
    labels: Any = target
    if isinstance(target, Mapping):
        labels = target.get("shifted_labels", target.get("labels"))
    if isinstance(labels, torch.Tensor):
        return int((labels != IGNORE_INDEX).sum().item())
    kw = getattr(target, "loss_kwargs", None)
    if kw is not None and isinstance(getattr(kw, "loss_weight", None), torch.Tensor):
        return max(1, int((kw.loss_weight > 0).sum().item()))
    return 1


def _rel_l2(actual: torch.Tensor, expected: torch.Tensor) -> float:
    a = actual.detach().float()
    b = expected.detach().float()
    return float(((a - b).norm() / b.norm().clamp_min(1e-5)).item())


def internal_gate_tols(spec: ModelConformanceSpec, default_rtol: float, default_atol: float) -> tuple[float, float]:
    """Use explicit BF16 elementwise tolerances only for specs whose internal arithmetic must stay BF16."""
    if getattr(spec, "internal_dtype", torch.float32) == torch.bfloat16:
        return I_GATE_BF16_RTOL, I_GATE_BF16_ATOL
    return default_rtol, default_atol


def compile_grad_tols(spec: ModelConformanceSpec) -> tuple[float, float]:
    """Return (global concatenated grad rel_l2, per-param grad rel_l2) for the compile gate."""
    if getattr(spec, "internal_dtype", torch.float32) == torch.bfloat16:
        return COMPILE_BF16_GRAD_REL_L2_TOL, COMPILE_BF16_PARAM_GRAD_REL_L2_TOL
    return COMPILE_GRAD_REL_L2_TOL, COMPILE_PARAM_GRAD_REL_L2_TOL


def domino_grad_tols(spec: ModelConformanceSpec) -> tuple[float, float]:
    """Return (global concatenated grad rel_l2, per-param grad rel_l2) for the Domino gate."""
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
    """Isolate shape-dependent FP32 reduction noise in FP32 internal split gates.

    cuBLAS selects different K-reduction orders for packed vs micro-batch/SP-local shapes, and PyTorch's
    row-count-dependent FP32 mean reduction in zero-centered RMSNorm moves the last ULP. Qwen3.5's
    large-magnitude gate heads amplify that ~1e-7 forward noise through softplus/exp cancellation. Running
    those reductions in FP64 for the algebraic split-invariance gates keeps the strict FP32 tolerances
    meaningful without loosening them; production kernels remain covered by M2/M3 and compiled/eager gates.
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
    """Disable TF32 in single-process internal gates to keep FP32 parity deterministic."""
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
            if hf_dir is not None:
                hf_twin_runner, xt_model, make_samples = spec.build_reduced_hf_twin(hf_dir)
            else:
                hf_twin_runner, xt_model, make_samples = spec.build_reduced_hf_twin()  # type: ignore[call-arg]
            xt_samples = make_samples()
            hf_samples = make_samples()
            if not xt_samples or len(xt_samples) != len(hf_samples):
                raise AssertionError(f"{spec.name}: M2 make_samples() must return matching non-empty sample lists")

            xt_sample_in, xt_target = xt_samples[0]
            hf_sample_in, hf_target = hf_samples[0]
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
                    f"{spec.name}: M2 {tname} contains non-finite values"
                )

            # F3 顺序契约：任何 VLM 样本先过双侧非零视觉梯度门禁，再开始比对 logits / loss / 梯度（豁免数值也按紧上界全量比对）。
            _assert_both_sides_media_grad(xt_input_tensors, hf_out, f"{spec.name} M2")

            # XT CELoss 会对 logits 做 .float() 后返回，BF16 计算下 xt_logits 也是 FP32；结合 HF 原始 logits dtype 判定真实计算精度，
            # 仅当双侧 logits 均为 FP32 时锁 1e-5，否则锁 BF16 1e-2（不依赖 next(model.parameters()) 的参数遍历顺序）。
            is_fp32_compute = xt_logits.dtype == torch.float32 and hf_logits.dtype == torch.float32
            m2_rtol, m2_atol = _m2_locked_tols(torch.float32 if is_fp32_compute else torch.bfloat16)
            m2_rtol = m2_rtol if rtol_override is None else rtol_override
            m2_atol = m2_atol if atol_override is None else atol_override
            loss_rtol, loss_atol = (M2_FP32_LOSS_RTOL, M2_FP32_LOSS_ATOL) if is_fp32_compute else (m2_rtol, m2_atol)
            rel_l2_tol: float | None = None
            if is_fp32_compute:
                rel_l2_tol = M2_FP32_REL_L2_TOL
                if atol_override is not None or rtol_override is not None:
                    rel_l2_tol = max(rel_l2_tol, atol_override or 0.0, rtol_override or 0.0)
            xt_l_flat = _full_tensor(xt_logits).detach().float().reshape(-1, xt_logits.shape[-1])
            hf_l_flat = hf_logits.detach().float().reshape(-1, hf_logits.shape[-1])
            assert xt_l_flat.shape == hf_l_flat.shape, (
                f"{spec.name}: M2 logits shape {xt_l_flat.shape} != HF {hf_l_flat.shape}"
            )
            torch.testing.assert_close(xt_l_flat, hf_l_flat, rtol=m2_rtol, atol=m2_atol)
            if rel_l2_tol is not None:
                _assert_rel_l2_close(
                    xt_l_flat, hf_l_flat, rel_l2_tol, f"{spec.name}: M2 logits global rel_l2 mismatch"
                )
            torch.testing.assert_close(
                _full_tensor(xt_loss).detach().float(), hf_loss.detach().float(), rtol=loss_rtol, atol=loss_atol
            )

            compared_inputs = 0
            for key, xt_tensor in xt_input_tensors.items():
                hf_grad = _hf_input_grad(hf_out, key)
                if hf_grad is None:
                    continue
                assert xt_tensor.grad is not None, f"{spec.name}: XT {key} received no gradient in M2"
                xt_grad_flat = _full_tensor(xt_tensor.grad).float()
                hf_grad_flat = hf_grad.detach().float()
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
                    f"{spec.name}: M2 default gate compared 0 input gradients; expose inputs_embeds/pixel_values "
                    "on sample_in and hf_twin_runner result"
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
            compile_rtol, compile_atol = internal_gate_tols(spec, COMPILE_RTOL, COMPILE_ATOL)
            torch.testing.assert_close(loss_t_c, loss_t_e, rtol=compile_rtol, atol=compile_atol)
            loss_t_c.backward()
    finally:
        inductor_config.emulate_precision_casts = prev_precision_casts

    global_grad_tol, param_grad_tol = compile_grad_tols(spec)
    params_c = dict(model_comp.named_parameters())
    grads_e: list[torch.Tensor] = []
    grads_c: list[torch.Tensor] = []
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
    assert grads_e and grads_c, f"{spec.name}: compile gate compared no trainable gradients"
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


def _expected_hf_keys(tower: nn.Module) -> set[str]:
    assert isinstance(tower, BaseModel)
    tower._notify_weights_rematerialized()
    cio = tower.checkpoint_io
    assert cio is not None
    return {k for s in cio.load_spec_mapping.values() for k in s.global_hf_keys}


def _make_weight_iterator(
    model: BaseModel,
    transport_type: str,
    backend: str,
    *,
    rollout_config: Any = None,
) -> WeightIterator:
    rc = rollout_config or SimpleNamespace(extra_rollout_config={}, expert_parallel_size=1, tensor_parallel_size=1)
    rollout_info = RolloutWeightUpdateInfo(
        rollout_config=cast(Any, rc),
        weight_update_targets=(
            RolloutWeightUpdateTarget(
                endpoint_rank=0,
                update_ranks=(0,),
                inference_engine_ranks=(0,),
                server_url="http://rollout",
                lifecycle_state="active",
            ),
        ),
        train_rank=0,
        transport_type=cast(Any, transport_type),
        backend=cast(Any, backend),
    )
    return WeightIterator(
        config=SimpleNamespace(update_weight_bucket_size_in_gb=1, model_cfg=model.config),
        engine=SimpleNamespace(model=model),
        rollout_info=rollout_info,
        global_hf_keys_mapping_cache={},
    )


def _merge_batches(batches: Sequence[Any]) -> dict[str, torch.Tensor]:
    merged: dict[str, torch.Tensor] = {}
    for b in batches:
        sd = b.state_dict
        if sd:
            assert len({t.dtype for t in sd.values()}) == 1, "HF-bucket batch mixes dtypes in one payload"
            for k, v in sd.items():
                assert k not in merged, f"Duplicate HF key across batches: {k}"
                merged[k] = v
    return merged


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
    from torch.distributed.tensor import DTensor

    if isinstance(t, DTensor):
        return t.full_tensor()
    return t.detach()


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


def _resolve_hf_grad_key(hf_name: str, hf_grads: Mapping[str, torch.Tensor]) -> str | None:
    """在 HF 参数梯度表中解析对应键（兼容 named_parameters 多一层 model. 包装或 safetensors 键命名）。"""
    if hf_name in hf_grads:
        return hf_name
    stripped = hf_name.removeprefix("model.")
    if stripped in hf_grads:
        return stripped
    hits = [k for k in hf_grads if k.endswith("." + hf_name) or hf_name.endswith("." + k)]
    return hits[0] if len(hits) == 1 else None


def _auto_key_probes(xt_model: Any, hf_grads: Mapping[str, torch.Tensor]) -> tuple[tuple[str, str], ...]:
    """按 load_spec_mapping 一对一且形状相同的 HF 键挑选探针（首尾层、embed/lm_head 优先）。"""
    root = xt_model
    raw_pairs: list[tuple[str, str]] = []
    named = dict(root.named_parameters())
    if isinstance(root, BaseComposeModel):
        for ts in root.named_towers():
            tower = ts.module
            if tower is None or tower is root or tower.checkpoint_io is None:
                continue
            tower._notify_weights_rematerialized()
            prefix = f"{ts.name}."
            for local_name, load_spec in tower.checkpoint_io.load_spec_mapping.items():
                full = prefix + local_name
                if full in named and len(load_spec.global_hf_keys) == 1:
                    raw_pairs.append((full, load_spec.global_hf_keys[0]))
    else:
        root._notify_weights_rematerialized()
        assert root.checkpoint_io is not None
        for local_name, load_spec in root.checkpoint_io.load_spec_mapping.items():
            if local_name in named and len(load_spec.global_hf_keys) == 1:
                raw_pairs.append((local_name, load_spec.global_hf_keys[0]))

    hf_counts: dict[str, int] = {}
    for _xt_name, hf_key in raw_pairs:
        resolved = _resolve_hf_grad_key(hf_key, hf_grads)
        if resolved is not None:
            hf_counts[resolved] = hf_counts.get(resolved, 0) + 1

    candidates: dict[str, tuple[str, str]] = {}
    for xt_name, hf_key in raw_pairs:
        resolved = _resolve_hf_grad_key(hf_key, hf_grads)
        if resolved is None or hf_counts.get(resolved, 0) != 1:
            continue
        if "pos_embed" in xt_name or ".gate.weight" in xt_name or "router" in xt_name:
            continue
        p_shape = tuple(named[xt_name].shape)
        g_shape = tuple(hf_grads[resolved].shape)
        if p_shape != g_shape or len(p_shape) < 2:
            continue
        candidates[xt_name] = (xt_name, resolved)

    names = sorted(n for n in candidates if not n.startswith("vision_tower."))
    if not names:
        names = sorted(candidates)
    linear_names = [
        n
        for n in names
        if any(
            tag in n
            for tag in (
                "q_proj",
                "k_proj",
                "v_proj",
                "o_proj",
                "gate_proj",
                "up_proj",
                "down_proj",
                "embed_tokens",
                "lm_head",
            )
        )
        and "shared_expert_gate" not in n
    ]
    if linear_names:
        names = linear_names
    assert names, "M3 auto-probe found no 1:1 mapped XT/HF parameters via load_spec_mapping"
    preferred = [n for n in names if any(tag in n for tag in ("layers.0.", "embed_tokens"))][:3]
    tail = [n for n in reversed(names) if n not in preferred][:3]
    chosen = list(dict.fromkeys(preferred + tail)) or names[:1]
    return tuple(candidates[n] for n in chosen)


def _assert_m3_model_state(spec: ModelConformanceSpec, xt_model: nn.Module) -> None:
    """M3 硬断言：真分布式 >=2 进程 + 真 FSDP2 分片 + train 模式（堵死未分片/eval 假绿）。"""
    assert dist.is_available() and dist.is_initialized() and dist.get_world_size() >= 2, (
        f"{spec.name}: M3 requires an initialized distributed process group with world_size >= 2"
    )
    assert isinstance(xt_model, FSDPModule) or any(isinstance(p, DTensor) for p in xt_model.parameters()), (
        f"{spec.name}: M3 requires a real FSDP2 sharded model (FSDPModule or DTensor parameters)"
    )
    assert xt_model.training is True, f"{spec.name}: M3 requires train() mode (eval() model rejected)"


def _m3_twin_default_check(spec: ModelConformanceSpec, hf_dir: Path | None = None) -> None:
    """M3: 2-rank FSDP2 + train() + XTUNER_HF_IMPL=false + finite non-zero probe grads on both sides."""
    prev = os.environ.get("XTUNER_HF_IMPL")
    os.environ["XTUNER_HF_IMPL"] = "false"
    try:
        if hf_dir is None:
            hf_dir = resolve_hf_checkpoint_dir(spec)
        if dist.is_available() and dist.is_initialized():
            if dist.get_world_size() < 2:
                raise RuntimeError(f"{spec.name}: M3 requires world_size >= 2, got {dist.get_world_size()}")
            _m3_default_worker(spec, hf_dir)
            return
        gpu_count = torch.cuda.device_count() if torch.cuda.is_available() else 0
        if gpu_count < 2:
            raise RuntimeError(f"{spec.name}: M3 requires >= 2 CUDA GPUs, found {gpu_count}")
        _run_distributed_gate(spec, "m3", hf_dir=hf_dir)
    finally:
        if prev is None:
            os.environ.pop("XTUNER_HF_IMPL", None)
        else:
            os.environ["XTUNER_HF_IMPL"] = prev


def _m3_default_worker(spec: ModelConformanceSpec, hf_dir: Path | None = None) -> None:
    assert dist.is_available() and dist.is_initialized() and dist.get_world_size() >= 2
    assert os.environ.get("XTUNER_HF_IMPL") == "false", "M3 must run production kernels with XTUNER_HF_IMPL=false"
    if torch.cuda.is_available():
        torch.cuda.set_device(dist.get_rank() % torch.cuda.device_count())
    if hf_dir is None:
        hf_dir = resolve_hf_checkpoint_dir(spec)
    assert spec.build_reduced_hf_twin is not None
    hf_twin_runner, xt_model, make_samples = spec.build_reduced_hf_twin(hf_dir)
    assert callable(getattr(xt_model, "fully_shard", None)), f"{spec.name}: M3 requires xt_model.fully_shard(fsdp_cfg)"
    fsdp_cfg = (
        spec.build_fsdp_config(1)
        if getattr(spec, "build_fsdp_config", None) is not None
        else FSDPConfig(ep_size=1, recompute_ratio=0.0, torch_compile=False)
    )
    sharded = xt_model.fully_shard(fsdp_cfg)
    if sharded is not None:
        xt_model = sharded
    xt_model.train()
    _assert_m3_model_state(spec, xt_model)

    xt_samples = make_samples()
    hf_samples = make_samples()
    if len(xt_samples) < 2 or len(hf_samples) != len(xt_samples):
        raise AssertionError(
            f"{spec.name}: M3 make_samples() must return >= 2 samples per call, got {len(xt_samples)} "
            f"and {len(hf_samples)}"
        )

    xt_named = {clean_checkpoint_fqn(n): p for n, p in xt_model.named_parameters()}
    raw_probes: tuple[Any, ...] = tuple(spec.key_grad_probe_names)
    probes: list[tuple[str, str]] = []
    if raw_probes:
        probes = [(p, p) if isinstance(p, str) else (p[0], p[1]) for p in raw_probes]
    for xt_name, _hf_name in probes:
        if xt_name not in xt_named:
            raise AssertionError(f"{spec.name}: M3 probe {xt_name!r} missing on xt_model parameters")

    token_counts = [_target_token_count(target) for _s_in, target in xt_samples]
    assert sum(token_counts) > 0, "M3 samples must have at least one supervised token"
    total_tokens = sum(token_counts)

    xt_grad_acc: dict[str, torch.Tensor] = {}
    hf_grad_acc: dict[str, torch.Tensor] = {}
    xt_logits_all: list[torch.Tensor] = []
    hf_logits_all: list[torch.Tensor] = []
    xt_loss_weighted = torch.zeros((), dtype=torch.float64)
    hf_loss_weighted = torch.zeros((), dtype=torch.float64)
    xt_free_samples: list[tuple[Any, Any]] | None = None
    xt_free_logits_all: list[torch.Tensor] = []
    xt_free_loss_weighted = torch.zeros((), dtype=torch.float64)
    used_route_replay = False
    resolved_probes = False

    for idx in range(len(xt_samples)):
        weight = token_counts[idx] / total_tokens
        hf_out = hf_twin_runner(hf_samples[idx][0], hf_samples[idx][1])
        hf_loss = hf_out.get("loss")
        hf_logits = hf_out.get("logits")
        if not isinstance(hf_loss, torch.Tensor) or not isinstance(hf_logits, torch.Tensor):
            raise AssertionError(f"{spec.name}: hf_twin_runner must return tensors under 'logits' and 'loss'")
        hf_loss_weighted += hf_loss.detach().float().cpu().to(torch.float64) * weight
        hf_logits_all.append(hf_logits.detach().float().cpu().reshape(-1))
        hf_grads = _hf_param_grads(hf_out, hf_twin_runner)
        hf_routed = hf_out.get("routed_experts")

        xt_sample_in, xt_target = xt_samples[idx]
        if hasattr(xt_model, "zero_grad"):
            # FSDP2 必须在进入任意前向（含 Pass 1 no_grad）前清空上一微批残留梯度，避免下一次反向复用旧 grad 缓冲。
            xt_model.zero_grad(set_to_none=True)
        replay_this_sample = isinstance(hf_routed, torch.Tensor) and isinstance(xt_sample_in, SequenceContext)
        if replay_this_sample:
            # Pass 1：独立无回放样本验证真实自由路由前向 loss/logits，严守原 M3 锁定容差。
            used_route_replay = True
            if xt_free_samples is None:
                xt_free_samples = make_samples()
                if len(xt_free_samples) != len(xt_samples):
                    raise AssertionError(
                        f"{spec.name}: M3 free-routing make_samples() returned {len(xt_free_samples)} "
                        f"samples, expected {len(xt_samples)}"
                    )
            xt_free_in, xt_free_target = xt_free_samples[idx]
            assert getattr(xt_free_in, "rollout_routed_experts", None) is None, (
                f"{spec.name}: M3 free-routing sample must keep rollout_routed_experts=None"
            )
            with torch.no_grad():
                xt_free_out = xt_model(xt_free_in, xt_free_target)
            xt_free_loss = _scalar_loss(xt_free_out)
            xt_free_loss_weighted += xt_free_loss.detach().float().cpu().to(torch.float64) * weight
            xt_free_logits_all.append(_full_tensor(_twin_logits(xt_free_out)).detach().float().cpu().reshape(-1))

        xt_input_tensors = _xt_input_grad_tensors(xt_sample_in) if not isinstance(xt_sample_in, torch.Tensor) else {}
        # M3 生产路径直接调用模型，不经 spec.forward_fn 的测试替换（禁用 configure_eager_backends / torch_moe_path）。
        if replay_this_sample:
            assert isinstance(hf_routed, torch.Tensor) and isinstance(xt_sample_in, SequenceContext)
            # Pass 2：回放 HF top-k 专家路由索引后跑真实 FSDP2 前反向，剥离离散平局翻转噪声检验梯度。
            routed_dev = (
                xt_sample_in.input_ids.device
                if xt_sample_in.input_ids is not None
                else (
                    xt_sample_in.inputs_embeds.device
                    if xt_sample_in.inputs_embeds is not None
                    else next(xt_model.parameters()).device
                )
            )
            prev_routed = xt_sample_in.rollout_routed_experts
            xt_sample_in.rollout_routed_experts = hf_routed.to(device=routed_dev, dtype=torch.long)
            try:
                xt_out = xt_model(xt_sample_in, xt_target)
                xt_loss = _scalar_loss(xt_out)
                xt_loss.backward()
            finally:
                xt_sample_in.rollout_routed_experts = prev_routed
        else:
            xt_out = xt_model(xt_sample_in, xt_target)
            xt_loss = _scalar_loss(xt_out)
            xt_loss.backward()
        if callable(getattr(xt_model, "scale_and_reduce_grad", None)):
            xt_model.scale_and_reduce_grad()
        xt_loss_weighted += xt_loss.detach().float().cpu().to(torch.float64) * weight
        xt_logits_all.append(_full_tensor(_twin_logits(xt_out)).detach().float().cpu().reshape(-1))
        if xt_input_tensors:
            _assert_both_sides_media_grad(xt_input_tensors, hf_out, f"{spec.name} M3 sample {idx}")

        if not resolved_probes and not probes:
            probes = list(_auto_key_probes(xt_model, hf_grads))
            for xt_name, _hf_name in probes:
                assert xt_name in xt_named, f"{spec.name}: auto M3 probe {xt_name!r} missing on xt_model parameters"
            resolved_probes = True
        for xt_name, hf_name in probes:
            p_grad = xt_named[xt_name].grad
            assert p_grad is not None, f"{spec.name}: XT probe {xt_name!r} got None grad in sample {idx}"
            resolved_hf = _resolve_hf_grad_key(hf_name, hf_grads)
            if resolved_hf is None:
                raise AssertionError(f"{spec.name}: HF probe {hf_name!r} grad missing in hf_twin_runner")
            x_contrib = _full_tensor(p_grad).detach().float().cpu() * weight
            xt_grad_acc[xt_name] = x_contrib if xt_name not in xt_grad_acc else xt_grad_acc[xt_name] + x_contrib
            h_contrib = hf_grads[resolved_hf] * weight
            hf_grad_acc[hf_name] = h_contrib if hf_name not in hf_grad_acc else hf_grad_acc[hf_name] + h_contrib

    assert probes, f"{spec.name}: M3 could not resolve any parameter probes"
    for xt_name, hf_name in probes:
        xg, hg = xt_grad_acc[xt_name], hf_grad_acc[hf_name]
        assert torch.isfinite(xg).all() and float(xg.norm()) > 0, (
            f"{spec.name}: M3 XT probe {xt_name!r} gradient must be finite and strictly non-zero"
        )
        assert torch.isfinite(hg).all() and float(hg.norm()) > 0, (
            f"{spec.name}: M3 HF probe {hf_name!r} gradient must be finite and strictly non-zero"
        )

    if used_route_replay:
        assert len(xt_free_logits_all) == len(xt_samples), (
            f"{spec.name}: M3 routed_experts must be returned consistently across all samples"
        )
        free_loss_rel_err = float(
            ((xt_free_loss_weighted - hf_loss_weighted).abs() / hf_loss_weighted.abs().clamp_min(1e-12)).item()
        )
        assert free_loss_rel_err <= M3_LOSS_RTOL, (
            f"{spec.name}: M3 free-routing token-weighted loss mismatch: xt={xt_free_loss_weighted.item():.6g} "
            f"hf={hf_loss_weighted.item():.6g} rel_err={free_loss_rel_err:.4g} > {M3_LOSS_RTOL}"
        )
        free_logits_rel_l2 = _rel_l2(torch.cat(xt_free_logits_all), torch.cat(hf_logits_all))
        assert free_logits_rel_l2 <= M3_LOGITS_REL_L2_TOL, (
            f"{spec.name}: M3 free-routing logits relative L2 {free_logits_rel_l2:.4g} > tol {M3_LOGITS_REL_L2_TOL}"
        )

    loss_rel_err = float(
        ((xt_loss_weighted - hf_loss_weighted).abs() / hf_loss_weighted.abs().clamp_min(1e-12)).item()
    )
    assert loss_rel_err <= M3_LOSS_RTOL, (
        f"{spec.name}: M3 token-weighted loss mismatch: xt={xt_loss_weighted.item():.6g} "
        f"hf={hf_loss_weighted.item():.6g} rel_err={loss_rel_err:.4g} > {M3_LOSS_RTOL}"
    )

    logits_rel_l2 = _rel_l2(torch.cat(xt_logits_all), torch.cat(hf_logits_all))
    assert logits_rel_l2 <= M3_LOGITS_REL_L2_TOL, (
        f"{spec.name}: M3 logits relative L2 {logits_rel_l2:.4g} > tol {M3_LOGITS_REL_L2_TOL}"
    )

    grad_rels = [
        (_rel_l2(xt_grad_acc[xt_name], hf_grad_acc[hf_name]), xt_name, hf_name) for xt_name, hf_name in probes
    ]
    worst_rel, worst_xt, worst_hf = max(grad_rels, key=lambda item: item[0])
    assert worst_rel <= M3_GRAD_REL_L2_TOL, (
        f"{spec.name}: M3 probe grad {worst_xt!r} vs {worst_hf!r} relative L2 "
        f"{worst_rel:.4g} > tol {M3_GRAD_REL_L2_TOL}; all={[(n, round(r, 4)) for r, n, _ in grad_rels]}"
    )


def _run_distributed_gate(spec: ModelConformanceSpec, gate: str, *, hf_dir: Path | None = None) -> None:
    world_size = max(2, int(spec.world_size)) if gate in ("m3", "dp2ep") else int(spec.world_size)
    if not torch.cuda.is_available():
        raise RuntimeError(f"{spec.name}: {gate} gate requires CUDA, but torch.cuda.is_available() is False")
    if torch.cuda.device_count() < world_size:
        raise RuntimeError(
            f"{spec.name}: {gate} gate requires {world_size} CUDA devices, found {torch.cuda.device_count()}"
        )
    if dist.is_initialized():
        _DIST_GATE_WORKERS[gate](spec, hf_dir)
        return
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        port = int(sock.getsockname()[1])
    payload = cloudpickle.dumps(spec)
    hf_dir_str = str(hf_dir) if hf_dir is not None else None
    mp.spawn(_dist_worker_entry, args=(payload, gate, world_size, port, hf_dir_str), nprocs=world_size, join=True)


def _dist_worker_entry(
    rank: int, payload: bytes, gate: str, world_size: int, port: int, hf_dir_str: str | None = None
) -> None:
    # 挂载盘 Tier-2 分布式门禁禁止静默退回 CPU Gloo：无 CUDA 立即失败，避免假绿。
    if not torch.cuda.is_available():
        raise RuntimeError(f"Tier-2 distributed gate {gate!r} requires CUDA, but torch.cuda.is_available() is False")
    if torch.cuda.device_count() < world_size:
        raise RuntimeError(
            f"Tier-2 distributed gate {gate!r} requires {world_size} CUDA devices, found {torch.cuda.device_count()}"
        )
    # Parent M2 locks cuBLAS workspace for deterministic oracle comparison; distributed SP/EP/M3
    # workers keep default cuBLAS selection so BF16 SP shards match single-rank numerics.
    os.environ.pop("CUBLAS_WORKSPACE_CONFIG", None)
    spec = cloudpickle.loads(payload)
    torch.cuda.set_device(rank % torch.cuda.device_count())
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group(
        "nccl",
        rank=rank,
        world_size=world_size,
        init_method=f"tcp://127.0.0.1:{port}",
        timeout=timedelta(seconds=300),
    )
    tf32_guard = torch.backends.cudnn.flags(
        enabled=torch.backends.cudnn.enabled,
        benchmark=torch.backends.cudnn.benchmark,
        deterministic=torch.backends.cudnn.deterministic,
        allow_tf32=False,
    )
    try:
        with tf32_guard:
            torch.backends.cuda.matmul.allow_tf32 = False
            _DIST_GATE_WORKERS[gate](spec, Path(hf_dir_str) if hf_dir_str is not None else None)
    finally:
        dist.destroy_process_group()


def _sp_default_worker(spec: ModelConformanceSpec, hf_dir: Path | None = None) -> None:
    has_cuda = torch.cuda.is_available()
    ws = dist.get_world_size()
    device = torch.device("cuda", torch.cuda.current_device()) if has_cuda else torch.device("cpu")
    sp_mesh = init_device_mesh("cuda" if has_cuda else "cpu", (ws,))
    sp_group = sp_mesh.get_group()

    with torch.random.fork_rng(devices=list(range(torch.cuda.device_count())) if has_cuda else []):
        torch.manual_seed(spec.seed)
        model_ref = _build_internal_model(spec).to(device)
    with torch.random.fork_rng(devices=list(range(torch.cuda.device_count())) if has_cuda else []):
        torch.manual_seed(spec.seed)
        model_sp = _build_internal_model(spec).to(device)
    model_sp.load_state_dict(copy.deepcopy(model_ref.state_dict()))

    with _internal_fp64_numerics(spec):
        seq_ref, _ = _sample_inputs_with_seed(spec, model_ref, spec.seed + 11)
        out_ref = _run_model(spec, model_ref, seq_ref, None)
        logits_ref_t = _first_tensor(out_ref)
        logits_ref = logits_ref_t.detach()
        assert logits_ref.ndim >= 2, "SP default gate expects logits with a sequence dimension"
        seq_dim = logits_ref.ndim - 2

        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(spec.seed + 12)
            weight = torch.randn(logits_ref.shape, dtype=torch.float32).to(device=device, dtype=logits_ref.dtype)
        (logits_ref_t * weight).sum().backward()

        seq_sp, _ = _sample_inputs_with_seed(spec, model_sp, spec.seed + 11)
        assert isinstance(seq_sp, SequenceContext), (
            "Default SP gate expects SequenceContext input; provide sp_check_fn otherwise"
        )
        seq_local = copy.deepcopy(seq_sp).split(sp_mesh)
        out_sp = _run_model(spec, model_sp, seq_local, None)
        local_logits = _first_tensor(out_sp)
        gathered = torch.cat(list(distF.all_gather(local_logits.contiguous(), group=sp_group)), dim=seq_dim)
        slice_idx = [slice(None)] * gathered.ndim
        slice_idx[seq_dim] = slice(0, logits_ref.shape[seq_dim])
        gathered = gathered[tuple(slice_idx)]
        gate_rtol, _ = internal_gate_tols(spec, I_GATE_RTOL, I_GATE_ATOL)
        _assert_rel_l2_close(gathered, logits_ref, gate_rtol, "SP logits mismatch")

        (gathered * weight).sum().div_(ws).backward()
    params_ref = dict(model_ref.named_parameters())
    for name, p in model_sp.named_parameters():
        pr = params_ref[name].grad
        if p.grad is None and pr is None:
            continue
        assert p.grad is not None and pr is not None, f"SP grad None mismatch on {name}"
        grad_sum = _full_tensor(p.grad).clone().contiguous()
        dist.all_reduce(grad_sum, op=dist.ReduceOp.SUM, group=sp_group)
        ref_g = _full_tensor(pr)
        _assert_rel_l2_close(grad_sum, ref_g, gate_rtol, f"SP grad mismatch on {name}")


def _ep_default_worker(spec: ModelConformanceSpec, hf_dir: Path | None = None) -> None:
    ws = dist.get_world_size()
    device = torch.device("cuda", torch.cuda.current_device()) if torch.cuda.is_available() else torch.device("cpu")

    with torch.random.fork_rng(devices=list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []):
        torch.manual_seed(spec.seed)
        model_ref = _build_internal_model(spec).to(device)
    with _internal_fp64_numerics(spec):
        seq_ref, loss_ref = _sample_inputs_with_seed(spec, model_ref, spec.seed + 21)
        ref_loss_t = _scalar_loss(_run_model(spec, model_ref, seq_ref, loss_ref))
        ref_loss = ref_loss_t.detach()
        ref_loss_t.backward()

        with torch.random.fork_rng(
            devices=list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []
        ):
            torch.manual_seed(spec.seed)
            model_ep = _build_internal_model(spec, ep_size=ws).to(device)
        fsdp_cfg = (
            spec.build_fsdp_config(ws)
            if spec.build_fsdp_config is not None
            else FSDPConfig(
                ep_size=ws,
                recompute_ratio=0.0,
                torch_compile=False,
                param_dtype=getattr(spec, "internal_dtype", torch.float32),
                reduce_dtype=getattr(spec, "internal_dtype", torch.float32),
            )
        )
        model_ep.fully_shard(fsdp_cfg)
        seq_ep, loss_ep = _sample_inputs_with_seed(spec, model_ep, spec.seed + 21)
        loss_ep_t = _scalar_loss(_run_model(spec, model_ep, seq_ep, loss_ep))
        gate_rtol, _ = internal_gate_tols(spec, I_GATE_RTOL, I_GATE_ATOL)
        _assert_rel_l2_close(loss_ep_t, ref_loss, gate_rtol, "EP loss mismatch")
        loss_ep_t.backward()
        model_ep.scale_and_reduce_grad()

    params_ref = {clean_checkpoint_fqn(n): p for n, p in model_ref.named_parameters()}
    params_ep = {clean_checkpoint_fqn(n): p for n, p in model_ep.named_parameters()}
    if set(params_ref) != set(params_ep):
        missing = sorted(set(params_ref) - set(params_ep))
        extra = sorted(set(params_ep) - set(params_ref))
        raise AssertionError(f"Parameter names changed after fully_shard: missing={missing[:5]} extra={extra[:5]}")
    grads_ep: list[torch.Tensor] = []
    compared = 0
    for name, p_ep in params_ep.items():
        g_ep, g_ref = p_ep.grad, params_ref[name].grad
        if g_ep is None and g_ref is None:
            continue
        assert g_ep is not None and g_ref is not None, f"EP grad None mismatch on {name}"
        full_g_ep, full_g_ref = _full_tensor(g_ep), _full_tensor(g_ref)
        grads_ep.append(full_g_ep)
        _assert_rel_l2_close(full_g_ep, full_g_ref, gate_rtol, f"EP grad mismatch on {name}")
        compared += 1
    assert grads_ep and all(bool(torch.isfinite(g).all()) for g in grads_ep), "EP gate produced non-finite grads"
    assert compared > 0 and any(bool(g.abs().sum() > 0) for g in grads_ep), "EP gate produced no non-zero gradients"


def _dp2ep_default_worker(spec: ModelConformanceSpec, hf_dir: Path | None = None) -> None:
    """2-rank DP×EP parity: every rank feeds its own distinct sample through EP-sharded FSDP2.

    Ranks form DP replicas over the EP mesh (``ep_size=world_size``, FSDP size 1), so each rank sees a
    distinct micro-batch while tokens route across all ranks' experts. The single-rank reference averages
    the same per-rank losses and grads; DP × EP must reproduce both through FSDP2 + ``scale_and_reduce_grad``.
    """
    ws = dist.get_world_size()
    rank = dist.get_rank()
    device = torch.device("cuda", torch.cuda.current_device()) if torch.cuda.is_available() else torch.device("cpu")
    cuda_devices = list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []

    with torch.random.fork_rng(devices=cuda_devices):
        torch.manual_seed(spec.seed)
        model_ref = _build_internal_model(spec, hf_dir).to(device)
    with _internal_fp64_numerics(spec):
        ref_samples = [_sample_inputs_with_seed(spec, model_ref, spec.seed + 31 + r) for r in range(ws)]
        ref_losses: list[torch.Tensor] = []
        for seq_ref, loss_ref in ref_samples:
            ref_loss_t = _run_model(spec, model_ref, seq_ref, loss_ref)
            ref_loss = _scalar_loss(ref_loss_t)
            ref_losses.append(ref_loss.detach())
            (ref_loss / ws).backward()
        ref_loss_mean = torch.stack(ref_losses).mean()

        with torch.random.fork_rng(devices=cuda_devices):
            torch.manual_seed(spec.seed)
            model_dp2ep = _build_internal_model(spec, hf_dir, ep_size=ws).to(device)
        fsdp_cfg = (
            spec.build_fsdp_config(ws)
            if spec.build_fsdp_config is not None
            else FSDPConfig(
                ep_size=ws,
                recompute_ratio=0.0,
                torch_compile=False,
                param_dtype=getattr(spec, "internal_dtype", torch.float32),
                reduce_dtype=getattr(spec, "internal_dtype", torch.float32),
            )
        )
        model_dp2ep.fully_shard(fsdp_cfg)
        seq_local, loss_local_ctx = _sample_inputs_with_seed(spec, model_dp2ep, spec.seed + 31 + rank)
        local_loss_t = _scalar_loss(_run_model(spec, model_dp2ep, seq_local, loss_local_ctx))
        loss_mean = local_loss_t.detach().clone().float()
        dist.all_reduce(loss_mean, op=dist.ReduceOp.SUM)
        loss_mean.div_(ws)
        gate_rtol, _ = internal_gate_tols(spec, I_GATE_RTOL, I_GATE_ATOL)
        _assert_rel_l2_close(loss_mean, ref_loss_mean, gate_rtol, "DP2EP loss mismatch")
        local_loss_t.backward()
        model_dp2ep.scale_and_reduce_grad()

    params_ref = {clean_checkpoint_fqn(n): p for n, p in model_ref.named_parameters()}
    params_dp2ep = {clean_checkpoint_fqn(n): p for n, p in model_dp2ep.named_parameters()}
    if set(params_ref) != set(params_dp2ep):
        missing = sorted(set(params_ref) - set(params_dp2ep))
        extra = sorted(set(params_dp2ep) - set(params_ref))
        raise AssertionError(f"Parameter names changed after fully_shard: missing={missing[:5]} extra={extra[:5]}")
    grads_dp2ep: list[torch.Tensor] = []
    compared = 0
    for name, p_dp2ep in params_dp2ep.items():
        g_dp2ep, g_ref = p_dp2ep.grad, params_ref[name].grad
        if g_dp2ep is None and g_ref is None:
            continue
        assert g_dp2ep is not None and g_ref is not None, f"DP2EP grad None mismatch on {name}"
        full_g_dp2ep, full_g_ref = _full_tensor(g_dp2ep), _full_tensor(g_ref)
        grads_dp2ep.append(full_g_dp2ep)
        _assert_rel_l2_close(full_g_dp2ep, full_g_ref, gate_rtol, f"DP2EP grad mismatch on {name}")
        compared += 1
    assert grads_dp2ep and all(bool(torch.isfinite(g).all()) for g in grads_dp2ep), (
        "DP2EP gate produced non-finite grads"
    )
    assert compared > 0 and any(bool(g.abs().sum() > 0) for g in grads_dp2ep), (
        "DP2EP gate produced no non-zero gradients"
    )


_DIST_GATE_WORKERS: dict[str, Callable[[Any, Path | None], None]] = {
    "sp": _sp_default_worker,
    "ep": _ep_default_worker,
    "dp2ep": _dp2ep_default_worker,
    "m3": _m3_default_worker,
}
