"""Strict mounted-disk F3 Tier-2 model conformance suite.

- ``hf_checkpoint_env_var`` mandatory; gates verify checkpoint dir + shards on disk.
- Zero ``pytest.skip`` / ``unittest.SkipTest``; unsupported capabilities assert not-applicable.
- M1 byte/source parity; M2 native HF twin (FP32 elem 5e-5 / loss 1e-5 / global rel_l2 1e-5,
  BF16 1e-2; waivers enforce ``APPROVED_M2_BOUNDS``); M3 real 2-rank FSDP2 + non-zero media grads.
- Audited waiver rationales required; CI enforces ``APPROVED_D_WAIVERS``.
- Tier-1 synthetic suite lives in ``synthetic_conformance.py``. Numeric comparison and distributed
  worker helpers live in ``_conformance_numerics.py`` and ``_conformance_dist_workers.py`` and are
  re-exported here so all ``model_conformance`` imports stay unchanged.
"""

from __future__ import annotations

import copy
import dataclasses
import gc
import os
import tempfile
import warnings
from collections.abc import (
    Callable,
    Iterator,
    Mapping,
    Sequence,
)
from contextlib import (
    contextmanager,
    nullcontext,
)
from dataclasses import (
    dataclass,
    field,
)
from pathlib import Path
from types import SimpleNamespace
from typing import (
    Any,
    cast,
)
from unittest.mock import patch

import torch
import torch.multiprocessing as mp  # noqa: F401  # re-exported for mp.spawn monkeypatching
import torch.nn as nn
from torch.distributed.fsdp._runtime_utils import _apply_to_tensors
from torch.utils._pytree import tree_flatten

from xtuner._testing._conformance_dist_workers import _DIST_GATE_WORKERS as _DIST_GATE_WORKERS
from xtuner._testing._conformance_dist_workers import (
    M3_GRAD_REL_L2_TOL,
    M3_LOGITS_REL_L2_TOL,
    M3_LOSS_RTOL,
    _collect_fp32_pinned_params,
    _expected_hf_keys,
    _m3_twin_default_check,
    _make_weight_iterator,
    _merge_batches,
    _run_distributed_gate,
)
from xtuner._testing._conformance_dist_workers import _assert_m3_model_state as _assert_m3_model_state
from xtuner._testing._conformance_dist_workers import _auto_key_probes as _auto_key_probes
from xtuner._testing._conformance_dist_workers import _dist_worker_entry as _dist_worker_entry
from xtuner._testing._conformance_dist_workers import _dp2ep_default_worker as _dp2ep_default_worker
from xtuner._testing._conformance_dist_workers import _ep_default_worker as _ep_default_worker
from xtuner._testing._conformance_dist_workers import _hf_param_grads as _hf_param_grads
from xtuner._testing._conformance_dist_workers import _is_eaddrinuse as _is_eaddrinuse
from xtuner._testing._conformance_dist_workers import _m3_default_worker as _m3_default_worker
from xtuner._testing._conformance_dist_workers import _param_grad_map as _param_grad_map
from xtuner._testing._conformance_dist_workers import _resolve_hf_grad_key as _resolve_hf_grad_key
from xtuner._testing._conformance_dist_workers import _sp_default_worker as _sp_default_worker
from xtuner._testing._conformance_dist_workers import _target_token_count as _target_token_count
from xtuner._testing._conformance_numerics import _ORIG_F_LINEAR as _ORIG_F_LINEAR
from xtuner._testing._conformance_numerics import (
    AC_ATOL,
    AC_RTOL,
    COMPILE_ATOL,
    COMPILE_BF16_GRAD_REL_L2_TOL,
    COMPILE_BF16_PARAM_GRAD_REL_L2_TOL,
    COMPILE_GRAD_REL_L2_TOL,
    COMPILE_PARAM_GRAD_REL_L2_TOL,
    COMPILE_RTOL,
    DOMINO_GRAD_REL_L2_TOL,
    DOMINO_PARAM_GRAD_REL_L2_TOL,
    HF_LAYER_ATOL,
    HF_LAYER_RTOL,
    I_GATE_ATOL,
    I_GATE_RTOL,
    M1_ATOL,
    M1_RTOL,
    M2_BF16_ATOL,
    M2_BF16_RTOL,
    M2_FP32_ATOL,
    M2_FP32_LOSS_ATOL,
    M2_FP32_LOSS_RTOL,
    M2_FP32_REL_L2_TOL,
    M2_FP32_RTOL,
    _assert_m1_source_parity,
    _assert_no_ep_claimed,
    _assert_rel_l2_close,
    _build_internal_model,
    _build_mounted_model,
    _default_merge_micro_batches,
    _fill_asymmetric_weights,
    _first_tensor,
    _full_tensor,
    _internal_fp64_numerics,
    _internal_gate_tols,
    _internal_tf32_guard,
    _load_safetensors_dir,
    _loss_dict,
    _m2_twin_default_check,
    _run_model,
    _sample_inputs_with_seed,
    _scalar_loss,
    _torch_compile_default_check,
    assert_nonzero_media_grad,
    default_dcp_roundtrip_check,
    domino_grad_tols,
    resolve_hf_checkpoint_dir,
    verify_hf_checkpoint_dir,
)
from xtuner._testing._conformance_numerics import I_GATE_BF16_ATOL as I_GATE_BF16_ATOL
from xtuner._testing._conformance_numerics import I_GATE_BF16_RTOL as I_GATE_BF16_RTOL
from xtuner._testing._conformance_numerics import _assert_both_sides_media_grad as _assert_both_sides_media_grad
from xtuner._testing._conformance_numerics import _build_dcp_model as _build_dcp_model
from xtuner._testing._conformance_numerics import _Float64Linear as _Float64Linear
from xtuner._testing._conformance_numerics import _fp64_gated_rms_norm_hf_order as _fp64_gated_rms_norm_hf_order
from xtuner._testing._conformance_numerics import _fp64_linear as _fp64_linear
from xtuner._testing._conformance_numerics import _fp64_zero_centered_rms_norm as _fp64_zero_centered_rms_norm
from xtuner._testing._conformance_numerics import _hf_input_grad as _hf_input_grad
from xtuner._testing._conformance_numerics import _m2_locked_tols as _m2_locked_tols
from xtuner._testing._conformance_numerics import _move_to_model_device as _move_to_model_device
from xtuner._testing._conformance_numerics import _rel_l2 as _rel_l2
from xtuner._testing._conformance_numerics import _twin_logits as _twin_logits
from xtuner._testing._conformance_numerics import _xt_input_grad_tensors as _xt_input_grad_tensors
from xtuner._testing._conformance_numerics import compile_grad_tols as compile_grad_tols
from xtuner.v1.config import FSDPConfig
from xtuner.v1.data_proto import SequenceContext
from xtuner.v1.model.core.base import BaseModel
from xtuner.v1.model.core.compose import BaseComposeModel
from xtuner.v1.model.core.runtime_compile import apply_activation_checkpointing, clean_checkpoint_fqn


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
    """Declarative strict F3 spec for
    ``tests/model/<family>/test_conformance.py``.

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
        """M1：挂载盘真实权重加载 -> save_hf -> 独立扰动新实例 from_hf -> save_hf
        字节级一致，并逐键对齐源盘。"""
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
        """I2（RL 权重同步）：WeightIterator HF-bucket 导出的 key/shape/dtype/数值与 save_hf
        完全一致。"""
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
        """单层 oracle 二分门禁：配置 build_hf_reference_layer 时逐位比对，未配置时显式不适用通过（零
        SkipTest）。"""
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
            gate_rtol, gate_atol = _internal_gate_tols(spec, I_GATE_RTOL, I_GATE_ATOL)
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
            ac_rtol, ac_atol = _internal_gate_tols(spec, AC_RTOL, AC_ATOL)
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
        """FSDP2 卫生：SequenceContext 与普通 StaticMeta 非 dataclass 普通
        __dict__，Carry 为含 Tensor 的 NamedTuple。"""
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
        """I4（dp2ep）：开启时跑 hook/默认 DP×EP 门禁；关闭时断言模型无 EP/dp2ep 声明或 EP MoE 运行时（零
        SkipTest）。"""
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
        """M2：XTUNER_HF_IMPL=true 下双侧独立磁盘加载 HF Twin 与 XT 裁层 Twin，锁定容差对齐且 VLM
        媒体梯度非零。"""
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
        """M3：2-rank FSDP2 + train() + XTUNER_HF_IMPL=false 生产路径多样本 token 加权
        loss/logits/探针梯度对齐 HF Twin。"""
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


def _waived(spec: ModelConformanceSpec, gate_id: str) -> bool:
    reason = spec.waivers.get(gate_id)
    if reason is None:
        return False
    msg = f"F3 audited waiver [{gate_id}] for {spec.name}: {reason}"
    print(f"[F3 WAIVER] {msg}", flush=True)
    warnings.warn(msg, UserWarning, stacklevel=3)
    return True


def _resolve_m2_waiver_family(spec: ModelConformanceSpec) -> str:
    """Resolve the approved M2 bounds family key (explicit ``family`` first,
    unambiguous ``name`` fallback)."""
    if spec.family is not None:
        if spec.family not in APPROVED_M2_BOUNDS:
            raise AssertionError(f"{spec.name}: waived M2 family {spec.family!r} missing from APPROVED_M2_BOUNDS")
        return spec.family
    normalized_name = "".join(ch for ch in spec.name.lower() if ch.isalnum())
    matches = [fam for fam in APPROVED_M2_BOUNDS if fam.replace("_", "") in normalized_name]
    if len(matches) == 1:
        return matches[0]
    raise AssertionError(f"{spec.name}: waived M2 requires APPROVED_M2_BOUNDS entry; set family")


@contextmanager
def _hf_save_device_compat() -> Iterator[None]:
    """CPU 上 save_hf / WeightIterator 仍调用加速器显存统计与清缓存接口；无 CUDA 时给 torch.cpu
    补空操作钩子。"""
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
