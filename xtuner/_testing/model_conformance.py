"""Reusable model onboarding conformance suite (PR 1.4 harness, Option 7A).

A model declares one frozen ``ModelConformanceSpec`` and mixes ``ModelConformanceSuite`` into a
pytest ``Test*`` class (or a ``DeterministicDDPTestCase``). Capability flags toggle gates; optional
``*_fn`` hooks customize model-specific call conventions without rewriting assertions.

Gates implemented here:
  1. HF ``save_hf`` -> ``from_hf`` -> ``save_hf`` byte-equal round-trip on non-symmetric weights, plus
     ``fp32_param_names`` checkpoint persistence in ``torch.float32`` even when ``save_dtype`` is BF16.
  2. RL ``WeightIterator`` HF-bucket export key/shape/dtype parity (IPC / NCCL / checkpoint_engine,
     compose tower groups and ``language_only`` included; Turbomind ``iter_layer_batches`` out of scope).
  3. Single-batch vs Domino micro-batch loss / AuxLoss / gradient equivalence.
  4. Reentrant AC cross-layer ``NamedTuple`` Carry gradient equivalence and non-dataclass FSDP2 hygiene.
  5. SP, EP, dp2ep and ``torch.compile`` contract hooks configurable per spec (with built-in defaults
     for SP, FSDP/EP loss parity and ``torch.compile``).
  6. External HF Gold gates ``M2`` (reduced HF Twin E2E oracle parity under ``XTUNER_HF_IMPL=true``) and
     ``M3`` (production-path multi-sample loss / logits / key probe grads vs HF Twin under ``XTUNER_HF_IMPL=false``).
  7. ``I6`` post-3B DCP save/load round-trip hook (disabled by default).
"""

from __future__ import annotations

import copy
import dataclasses
import json
import os
import socket
import tempfile
import unittest
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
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
from safetensors import safe_open
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp._runtime_utils import _apply_to_tensors
from torch.utils._pytree import tree_flatten

from xtuner.v1.config import FSDPConfig
from xtuner.v1.data_proto import SequenceContext
from xtuner.v1.model.base import BaseModel
from xtuner.v1.model.compose.base import BaseComposeModel
from xtuner.v1.model.utils.checkpointing import apply_activation_checkpointing
from xtuner.v1.rl.weight_update.data import (
    RolloutWeightUpdateInfo,
    RolloutWeightUpdateTarget,
)
from xtuner.v1.rl.weight_update.weight_iterator import WeightIterator
from xtuner.v1.utils import IGNORE_INDEX


__all__ = ["ModelConformanceSpec", "ModelConformanceSuite"]


@dataclass(frozen=True)
class ModelConformanceSpec:
    """Declarative spec unlocking all standard conformance gates for one model family.

    Args:
        name (str): Model family label for skip/error messages.
        build_tiny_config (Callable[[], Any]): Zero-arg factory returning a tiny model config
            (with ``.build()``) or a materialized ``nn.Module`` directly.
        build_sample_inputs (Callable[[Any], tuple[Any, Any]]): ``(model) -> (seq_ctx, loss_ctx)``
            returning fresh sample inputs per call; ``loss_ctx`` may also be labels tensor or None.
        build_hf_reference_layer (Callable | None): Optional ``(hf_dir, layer_idx) ->
            (hf_layer, xt_layer, make_args_kwargs)`` oracle factory for decoder-layer parity.
        hf_checkpoint_env_var (str | None): Optional env var naming the reference HF checkpoint dir.
        forward_fn (Callable | None): Custom ``(model, seq_ctx, loss_ctx) -> outputs``; defaults to
            ``model(seq_ctx, loss_ctx)``.
        merge_micro_batches (Callable | None): Custom ``(seq_ctxs, loss_ctxs) -> (seq, loss_ctx)``
            merger for single-batch reference; defaults to ``SequenceContext.cat`` + loss ``.cat``.
        domino_forward_fn (Callable | None): Custom ``(model, seq_ctxs, loss_ctxs) -> outputs``
            micro-batch forward; defaults to ``model._micro_batch_forward`` when present else ``model``.
        domino_loss_scale (float): Multiplier applied to Domino ``loss`` so it matches single-batch
            reduction before comparing values and gradients (e.g. ``1 / num_micro_batches``).
        domino_aux_loss_scale (float | None): Multiplier for Domino auxiliary losses; defaults to
            ``domino_loss_scale`` when None.
        num_micro_batches (int): Number of micro-batches used in the Domino gate.
        sp_check_fn (Callable | None): Custom SP gate ``(spec) -> None`` overriding built-in SP check.
        ep_check_fn (Callable | None): Custom EP gate ``(spec) -> None`` overriding built-in EP check.
        dp2ep_check_fn (Callable | None): Required hook for dp2ep gate when ``supports_dp2ep=True``.
        compile_check_fn (Callable | None): Custom compile gate ``(spec) -> None`` overriding default.
        ac_carry_check_fn (Callable | None): Custom AC cross-layer carry gate ``(spec) -> None`` overriding
            the default gate which wraps the SPEC model's ``.layers`` (or ``language_model.layers``).
        build_extra_hygiene_samples (Callable | None): Extra ``StaticMeta`` / ``DynamicCarry`` instances
            to check for non-dataclass FSDP2 hygiene.
        build_fsdp_config (Callable | None): ``(ep_size) -> FSDPConfig`` for default EP gate.
        supports_hf_roundtrip (bool): Enable HF byte-equal save/load round-trip gate.
        supports_ep (bool): Enable EP parity gate.
        supports_sp (bool): Enable SP parity gate.
        supports_domino (bool): Enable Domino micro-batch equivalence gate.
        supports_dp2ep (bool): Enable dp2ep parity gate (requires ``dp2ep_check_fn``).
        supports_compile (bool): Enable ``torch.compile`` parity gate.
        supports_rl_weight_sync (bool): Enable RL ``WeightIterator`` HF-bucket gate.
        supports_ac_carry (bool): Enable reentrant AC Carry gradient & FSDP2 hygiene gates.
        hf_strict (bool): Pass ``strict`` to ``from_hf`` during round-trip.
        check_runtime_param_equality (bool): Also compare canonical runtime params after load (disable
            for lossy-quantized FP8 exports where safetensors byte equality is authoritative).
        save_dtype (torch.dtype): ``save_hf`` dtype (``torch.bfloat16`` default, matching BaseModel).
        device (str | None): Optional device override for models built by ``build_tiny_config``.
        world_size (int): Process group size for spawned distributed gates.
        seed (int): Base seed for deterministic weight/input generation.
        rtol (float): Relative tolerance for loss/gradient parity checks.
        atol (float): Absolute tolerance for loss/gradient parity checks.
        hf_rtol (float): Relative tolerance for HF oracle layer parity (0.0 = bitwise).
        hf_atol (float): Absolute tolerance for HF oracle layer parity (0.0 = bitwise).
        ac_rtol (float): Relative tolerance for AC Carry gradient parity (0.0 = bitwise).
        ac_atol (float): Absolute tolerance for AC Carry gradient parity (0.0 = bitwise).
        compile_rtol (float | None): Compile loss tolerance override (defaults to ``rtol``).
        compile_atol (float | None): Compile loss tolerance override (defaults to ``atol``).
        compile_fullgraph (bool): ``fullgraph`` passed to ``torch.compile`` in default compile gate.
        build_reduced_hf_twin (Callable | None): Optional ``() -> (hf_twin_runner, xt_cropped_model, make_samples)``
            factory for default ``M2`` / ``M3`` gates:
            - ``make_samples()`` returns ``>= 2`` independent ``(sample_in, sample_target)`` pairs with identical
              values and fresh storage on each call (so XT and HF never share autograd graphs or ``.grad``).
            - XT side runs ``xt_cropped_model(sample_in, sample_target) -> dict/obj`` exposing ``"logits"`` and
              ``"loss"``; ``sample_in`` exposes differentiable ``inputs_embeds`` and/or ``pixel_values``
              (attribute, dict entry, or a bare Tensor for ``inputs_embeds``) for ``M2`` input-grad parity.
            - ``hf_twin_runner(sample_in, sample_target)`` runs fresh HF forward + backward (zeroing grads per
              call) and returns a dict
              with ``"logits"``, ``"loss"``, optionally the backwarded ``"inputs_embeds"`` / ``"pixel_values"``
              (with ``.grad`` populated, or explicit ``"inputs_embeds_grad"`` / ``"pixel_values_grad"``), and
              ``"params"`` (HF parameter table mapping HF names to Parameters or grads; also read from
              ``hf_twin_runner`` itself when omitted).
        key_grad_probe_names (tuple[str | tuple[str, str], ...]): ``M3`` parameter grad probes; each entry is
            ``(xt_param_name, hf_param_name)`` or a single name shared by both models.
        m2_check_fn (Callable | None): Custom ``M2`` gate ``(spec) -> None`` overriding default Twin check.
        m3_check_fn (Callable | None): Custom ``M3`` gate ``(spec) -> None`` (e.g. multi-GPU FSDP2 + EP + ``scale_and_reduce_grad``).
        m2_rtol (float): ``M2`` ``logits`` / ``loss`` / input-grad relative tolerance (0.0 = bitwise).
        m2_atol (float): ``M2`` ``logits`` / ``loss`` / input-grad absolute tolerance (0.0 = bitwise).
        m3_loss_rtol (float): ``M3`` token-weighted multi-sample ``loss`` relative tolerance.
        m3_logits_rel_l2_tol (float): ``M3`` ``logits`` relative L2 tolerance vs HF Twin.
        m3_grad_rel_l2_tol (float): ``M3`` key parameter gradient relative L2 tolerance vs HF Twin.
        supports_dcp_roundtrip (bool): Enable ``I6`` DCP save/load round-trip gate (requires ``dcp_check_fn``).
        dcp_check_fn (Callable | None): ``I6`` hook ``(spec) -> None`` implementing post-3B DCP round-trip check.
    """

    name: str
    build_tiny_config: Callable[[], Any]
    build_sample_inputs: Callable[[Any], tuple[Any, Any]]
    build_hf_reference_layer: Callable[[Path, int], Any] | None = None
    hf_checkpoint_env_var: str | None = None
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
    supports_hf_roundtrip: bool = True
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
    device: str | None = None
    world_size: int = 2
    seed: int = 2026
    rtol: float = 1e-4
    atol: float = 1e-5
    hf_rtol: float = 0.0
    hf_atol: float = 0.0
    ac_rtol: float = 0.0
    ac_atol: float = 0.0
    compile_rtol: float | None = None
    compile_atol: float | None = None
    compile_fullgraph: bool = False
    # --- Stage A: 外部 HF Gold 锚点（M2 / M3，默认 None 保持存量 SPEC 零破坏兼容）---
    build_reduced_hf_twin: Callable[[], tuple[Any, Any, Callable[[], list[tuple[Any, Any]]]]] | None = None
    key_grad_probe_names: tuple[str | tuple[str, str], ...] = ()
    m2_check_fn: Callable[[ModelConformanceSpec], None] | None = None
    m3_check_fn: Callable[[ModelConformanceSpec], None] | None = None
    m2_rtol: float = 0.0
    m2_atol: float = 0.0
    m3_loss_rtol: float = 3e-2
    m3_logits_rel_l2_tol: float = 5e-2
    m3_grad_rel_l2_tol: float = 6e-2
    # --- Stage B: I6 DCP round-trip 门禁钩子 ---
    supports_dcp_roundtrip: bool = False
    dcp_check_fn: Callable[[ModelConformanceSpec], None] | None = None


class ModelConformanceSuite:
    """Mixin test class: subclass declares ``SPEC`` and inherits all standard contract gates.

    Works both on plain pytest ``Test*`` classes and on ``unittest.TestCase`` /
    ``DeterministicDDPTestCase`` subclasses (uses ``unittest.SkipTest`` and internal temp dirs).
    """

    SPEC: ModelConformanceSpec

    def test_hf_save_load_byte_equal_roundtrip(self) -> None:
        """HF save/load 字节级 round-trip：非对称权重经 save->from_hf->save 后字节与运行时值完全一致。"""
        # 验证非对称权重经 save_hf->from_hf->save_hf 后字节与运行时参数一致
        spec = self.SPEC
        if not spec.supports_hf_roundtrip:
            raise unittest.SkipTest(f"{spec.name}: HF round-trip disabled by spec")

        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(spec.seed)
            model_a = _build_model(spec)
        if not isinstance(model_a, BaseModel):
            raise unittest.SkipTest(f"{spec.name}: HF round-trip gate requires a BaseModel")
        _fill_asymmetric_weights(model_a, spec.seed)
        has_asym = any(
            p.ndim >= 2 and (p.shape[-2] != p.shape[-1] or not torch.equal(p.detach(), p.detach().transpose(-2, -1)))
            for p in model_a.parameters()
        )
        assert has_asym, f"{spec.name}: expected at least one non-square or non-symmetric weight for round-trip gate"

        with _hf_save_device_compat(), tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src_dir = root / "src_meta"
            src_dir.mkdir()
            model_a.set_hf(src_dir)
            hf_dir_1 = root / "save_a"
            model_a.save_hf(hf_dir_1, save_dtype=spec.save_dtype)
            saved_a = _load_safetensors_dir(hf_dir_1)
            assert saved_a, f"{spec.name}: save_hf produced no tensors"

            # 收集模型与各塔的 fp32_param_names（precision.param_names）映射到 HF key，校验 FP32 落盘不被 save_dtype 覆盖。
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
                model_b = _build_model(spec)
            assert isinstance(model_b, BaseModel)
            # 先扰动全部参数再加载，防止 from_hf 静默不覆盖权重时假通过
            with torch.no_grad():
                for p in model_b.parameters():
                    p.fill_(123.0)
            model_b.from_hf(hf_dir_1, strict=spec.hf_strict)

            if spec.check_runtime_param_equality:
                params_a = dict(model_a.named_parameters())
                params_b = dict(model_b.named_parameters())
                assert set(params_a) == set(params_b), "Parameter names changed across from_hf"
                for name in params_a:
                    pa, pb = params_a[name].detach(), params_b[name].detach()
                    if name in pinned_runtime_names and spec.save_dtype != torch.float32:
                        assert pb.dtype == pa.dtype, (
                            f"Pinned FP32 runtime dtype changed after from_hf on {name}: {pa.dtype} -> {pb.dtype}"
                        )
                        expected_dtype = pa.dtype
                    else:
                        expected_dtype = spec.save_dtype
                    pa_cpu = _full_tensor(pa).cpu().to(expected_dtype)
                    pb_cpu = _full_tensor(pb).cpu().to(expected_dtype)
                    assert torch.equal(pa_cpu, pb_cpu), f"Runtime param mismatch after from_hf: {name}"

            # model_b.from_hf 已把 _hf_path 指到 hf_dir_1；另存到 hf_dir_2 对比二次导出是否字节一致
            hf_dir_2 = root / "save_b"
            model_b.save_hf(hf_dir_2, save_dtype=spec.save_dtype)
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

    def test_rl_weight_iterator_hf_parity(self) -> None:
        """RL WeightIterator HF-bucket 导出的 key/shape/dtype（及数值）与 save_hf 完全一致（覆盖 IPC/NCCL/CE）。"""
        # 验证 WeightIterator HF-bucket 导出键/形状/dtype 与 save_hf 完全一致
        spec = self.SPEC
        if not spec.supports_rl_weight_sync:
            raise unittest.SkipTest(f"{spec.name}: RL weight sync disabled by spec")

        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(spec.seed)
            model = _build_model(spec)
        if not isinstance(model, BaseModel):
            raise unittest.SkipTest(f"{spec.name}: RL WeightIterator gate requires a BaseModel")
        _fill_asymmetric_weights(model, spec.seed + 3)
        if isinstance(model, BaseComposeModel):
            for _, tower_mod in model.iter_weight_sync_towers(language_only=False):
                tower_mod._init_load_spec()
        else:
            model._init_load_spec()

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src_dir = root / "src_meta"
            src_dir.mkdir()
            model.set_hf(src_dir)
            ref_dir = root / "ref_hf"
            model.save_hf(ref_dir, save_dtype=torch.bfloat16)
            ref_tensors = _load_safetensors_dir(ref_dir)
        assert ref_tensors, "Reference save_hf produced no tensors"

        for transport_type, backend in (
            ("ipc", "pytorch"),
            ("nccl", "pytorch"),
            ("checkpoint_engine", "sglang"),
        ):
            iterator = _make_weight_iterator(model, transport_type, backend)
            groups = [list(group) for group in iterator.iter_batch_groups()]
            if isinstance(model, BaseComposeModel):
                towers = model.iter_weight_sync_towers(language_only=False)
                assert len(groups) == len(towers), f"Expected {len(towers)} tower groups, got {len(groups)}"
                for group, (tower_name, tower_mod) in zip(groups, towers):
                    group_keys = {k for b in group for k in b.state_dict}
                    expected_tower_keys = _expected_hf_keys(tower_mod)
                    assert group_keys == expected_tower_keys, (
                        f"Tower {tower_name} group keys mismatch: "
                        f"missing={sorted(expected_tower_keys - group_keys)[:5]}, "
                        f"extra={sorted(group_keys - expected_tower_keys)[:5]}"
                    )

            batches = [b for group in groups for b in group]
            exported = _merge_batches(batches)
            assert set(exported) == set(ref_tensors), (
                f"[{transport_type}] exported HF keys != save_hf keys: "
                f"missing={sorted(set(ref_tensors) - set(exported))[:5]}, "
                f"extra={sorted(set(exported) - set(ref_tensors))[:5]}"
            )
            for key, ref_t in ref_tensors.items():
                got = exported[key]
                assert got.shape == ref_t.shape, f"[{transport_type}] {key} shape {got.shape} != {ref_t.shape}"
                assert got.dtype == ref_t.dtype, f"[{transport_type}] {key} dtype {got.dtype} != {ref_t.dtype}"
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
            lang_groups = [list(group) for group in lang_iterator.iter_batch_groups()]
            lang_towers = model.iter_weight_sync_towers(language_only=True)
            assert len(lang_groups) == len(lang_towers), "language_only should export only language towers"
            expected_lang_keys = set().union(*(_expected_hf_keys(t) for _, t in lang_towers)) if lang_towers else set()
            assert _merge_batches([b for g in lang_groups for b in g]).keys() == expected_lang_keys
            lang_batches = [b for g in lang_groups for b in g]
            assert lang_batches[-1].finished and lang_batches[-1].state_dict == {}

    def test_decoder_layer_fwd_bwd_bitwise_parity_with_hf(self) -> None:
        """可选 oracle 门禁：单层 decoder 与 HF 参考层前向/反向对齐（未配置 build_hf_reference_layer 时跳过）。"""
        # 配置了 HF 参考层工厂时逐位比对单层前反向数值与梯度
        spec = self.SPEC
        if spec.build_hf_reference_layer is None:
            raise unittest.SkipTest(f"{spec.name}: build_hf_reference_layer not configured")

        if spec.hf_checkpoint_env_var:
            env_dir = os.environ.get(spec.hf_checkpoint_env_var)
            if not env_dir:
                raise unittest.SkipTest(f"{spec.name}: env var {spec.hf_checkpoint_env_var} is unset or empty")
            hf_dir = Path(env_dir)
        else:
            hf_dir = Path()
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
        torch.testing.assert_close(out_x, out_h, rtol=spec.hf_rtol, atol=spec.hf_atol)
        out_x.sum().backward()
        out_h.sum().backward()

        hf_params = dict(hf_layer.named_parameters())
        for name, xp in xt_layer.named_parameters():
            assert name in hf_params, f"XT layer param {name} missing on HF reference layer"
            hp = hf_params[name]
            assert xp.grad is not None and hp.grad is not None
            torch.testing.assert_close(xp.grad, hp.grad, rtol=spec.hf_rtol, atol=spec.hf_atol)

    def test_domino_micro_batch_loss_and_grad_parity(self) -> None:
        """Domino 微批与单批拼接前向的 loss、AuxLoss 与全部可训练参数梯度等价。"""
        # 验证单批与 Domino 微批 loss、AuxLoss 及参数梯度等价
        spec = self.SPEC
        if not spec.supports_domino:
            raise unittest.SkipTest(f"{spec.name}: Domino micro-batch disabled by spec")

        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(spec.seed)
            model_ref = _build_model(spec)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(spec.seed)
            model_mb = _build_model(spec)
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

        out_ref = _run_model(spec, model_ref, copy.deepcopy(seq_cat), copy.deepcopy(loss_cat))
        losses_ref = _loss_dict(out_ref)
        assert "loss" in losses_ref, f"{spec.name}: model output must expose 'loss' for Domino gate"
        losses_ref["loss"].backward()

        seqs_mb = copy.deepcopy(seq_ctxs)
        lctxs_mb = copy.deepcopy(loss_ctxs)
        if spec.domino_forward_fn is not None:
            out_mb = spec.domino_forward_fn(model_mb, seqs_mb, lctxs_mb)
        elif hasattr(model_mb, "_micro_batch_forward"):
            out_mb = model_mb._micro_batch_forward(seqs_mb, lctxs_mb)
        else:
            out_mb = _run_model(spec, model_mb, seqs_mb, lctxs_mb)

        losses_mb = _loss_dict(out_mb)
        assert "loss" in losses_mb, f"{spec.name}: Domino output must expose 'loss'"
        mb_main = losses_mb["loss"] * spec.domino_loss_scale
        torch.testing.assert_close(mb_main, losses_ref["loss"], rtol=spec.rtol, atol=spec.atol)

        aux_scale = spec.domino_loss_scale if spec.domino_aux_loss_scale is None else spec.domino_aux_loss_scale
        for aux_name in ("balancing_loss", "z_loss", "mtp_loss", "aux_loss"):
            if aux_name in losses_ref:
                assert aux_name in losses_mb, f"{spec.name}: Domino output missing auxiliary loss {aux_name}"
                torch.testing.assert_close(
                    losses_mb[aux_name] * aux_scale, losses_ref[aux_name], rtol=spec.rtol, atol=spec.atol
                )
        # 若模型将 AuxLoss 挂在 hidden_states 梯度载体上（XTuner MoE），backward(loss) 已含 AuxLoss 梯度
        mb_main.backward()

        ref_params = dict(model_ref.named_parameters())
        mb_params = dict(model_mb.named_parameters())
        assert set(ref_params) == set(mb_params)
        compared = 0
        nonzero_grad = False
        for name, p_ref in ref_params.items():
            p_mb = mb_params[name]
            if p_ref.grad is None and p_mb.grad is None:
                continue
            assert p_ref.grad is not None and p_mb.grad is not None, f"Grad None mismatch on {name}"
            g_ref, g_mb = _full_tensor(p_ref.grad), _full_tensor(p_mb.grad)
            torch.testing.assert_close(g_mb, g_ref, rtol=spec.rtol, atol=spec.atol)
            compared += 1
            nonzero_grad = nonzero_grad or bool(g_ref.abs().sum().item() > 0)
        assert compared > 0 and nonzero_grad, f"{spec.name}: Domino gate produced no non-zero gradients"

    def test_activation_checkpointing_preserves_cross_layer_carry_grads(self) -> None:
        """在 SPEC 真实模型的层栈（model.layers 或 language_model.layers）上包重入 AC，校验 loss 与全部可训练梯度等价。"""
        # 用被测模型自身真实层栈跑 eager vs 重入式 AC 的前向 loss 与参数梯度一致性（自定义跨层拓扑走 ac_carry_check_fn）
        spec = self.SPEC
        if not spec.supports_ac_carry:
            raise unittest.SkipTest(f"{spec.name}: AC Carry gate disabled by spec")
        if spec.ac_carry_check_fn is not None:
            spec.ac_carry_check_fn(spec)
            return

        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(spec.seed)
            model_eager = _build_model(spec)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(spec.seed)
            model_ac = _build_model(spec)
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
        out_e = _run_model(spec, model_eager, seq_e, loss_e)
        out_a = _run_model(spec, model_ac, seq_a, loss_a)
        loss_t_e = _scalar_loss(out_e)
        loss_t_a = _scalar_loss(out_a)
        torch.testing.assert_close(loss_t_a, loss_t_e, rtol=spec.ac_rtol, atol=spec.ac_atol)
        loss_t_e.backward()
        loss_t_a.backward()

        params_e = {
            n.replace("_checkpoint_wrapped_module.", ""): p
            for n, p in model_eager.named_parameters()
            if p.requires_grad
        }
        params_a = {
            n.replace("_checkpoint_wrapped_module.", ""): p for n, p in model_ac.named_parameters() if p.requires_grad
        }
        assert set(params_e) == set(params_a)
        compared = 0
        nonzero = False
        for name, pe in params_e.items():
            pa = params_a[name]
            if pe.grad is None and pa.grad is None:
                continue
            assert pe.grad is not None and pa.grad is not None, f"AC grad None mismatch on {name}"
            ge, ga = _full_tensor(pe.grad), _full_tensor(pa.grad)
            torch.testing.assert_close(ga, ge, rtol=spec.ac_rtol, atol=spec.ac_atol)
            compared += 1
            nonzero = nonzero or bool(ge.abs().sum().item() > 0)
        assert compared > 0 and nonzero, f"{spec.name}: AC gate produced no non-zero gradients"

    def test_fsdp2_non_dataclass_hygiene(self) -> None:
        """SequenceContext 与普通 StaticMeta 保持非 dataclass 普通 __dict__，不被 FSDP2 replace；Carry 为 PyTree。"""
        # 验证 SequenceContext / StaticMeta 非 dataclass 且不被 FSDP2 replace
        spec = self.SPEC
        if not spec.supports_ac_carry:
            raise unittest.SkipTest(f"{spec.name}: FSDP2 hygiene gate disabled by spec")

        model = _build_model(spec)
        seq_ctx, _ = _sample_inputs_with_seed(spec, model, spec.seed)
        ctx0 = seq_ctx[0] if isinstance(seq_ctx, list) else seq_ctx
        assert not dataclasses.is_dataclass(ctx0), "SequenceContext must not be @dataclass (FSDP2 dataclasses.replace)"
        assert hasattr(ctx0, "__dict__"), "SequenceContext must keep plain __dict__ for sp_batch_broadcast vars()"
        assert _apply_to_tensors(lambda t: t * 2.0, ctx0) is ctx0, (
            "FSDP2 _apply_to_tensors must treat SequenceContext as opaque object (identity preserved)"
        )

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
            assert _apply_to_tensors(lambda t: t, sample) is sample, (
                f"StaticMeta sample {type(sample)} should be opaque to FSDP2 _apply_to_tensors"
            )

    def test_sequence_parallel_matches_single_rank(self) -> None:
        """SP 契约门禁：默认校验 SP 切分前向 logits 汇总与单卡一致，且聚合参数梯度与单卡一致；可 hook 覆写。"""
        # 验证 SP 分片前向与梯度汇聚后和单卡参考一致
        spec = self.SPEC
        if not spec.supports_sp:
            raise unittest.SkipTest(f"{spec.name}: SP disabled by spec")
        if spec.sp_check_fn is not None:
            spec.sp_check_fn(spec)
            return
        _run_distributed_gate(spec, "sp")

    def test_moe_ep_parity(self) -> None:
        """EP 契约门禁：优先执行 ep_check_fn hook；缺省校验 FSDP(EP config) 分片前向 loss 与 eager 一致。"""
        # 验证 EP 配置下分片前向 loss 与 eager 参考一致
        spec = self.SPEC
        if not spec.supports_ep:
            raise unittest.SkipTest(f"{spec.name}: EP disabled by spec")
        if spec.ep_check_fn is not None:
            spec.ep_check_fn(spec)
            return
        _run_distributed_gate(spec, "ep")

    def test_dp2ep_parity(self) -> None:
        """dp2ep 契约门禁：由 spec.dp2ep_check_fn 显式提供模型拓扑配置下的 dp2ep 前反向校验。"""
        # 验证 dp2ep 开启时由专用 hook 完成前反向校验
        spec = self.SPEC
        if not spec.supports_dp2ep:
            raise unittest.SkipTest(f"{spec.name}: dp2ep disabled by spec")
        if spec.dp2ep_check_fn is None:
            raise AssertionError(f"{spec.name}: supports_dp2ep=True requires dp2ep_check_fn hook")
        spec.dp2ep_check_fn(spec)

    def test_torch_compile_matches_eager(self) -> None:
        """torch.compile 契约门禁：编译前向的 loss 与反向梯度与 eager 数值一致（可 hook 覆写）。"""
        # 验证 torch.compile 编译前向的 loss 与梯度与 eager 一致
        spec = self.SPEC
        if not spec.supports_compile:
            raise unittest.SkipTest(f"{spec.name}: torch.compile disabled by spec")
        if spec.compile_check_fn is not None:
            spec.compile_check_fn(spec)
            return

        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(spec.seed)
            model_eager = _build_model(spec)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(spec.seed)
            model_comp = _build_model(spec)
        model_comp.load_state_dict(copy.deepcopy(model_eager.state_dict()))

        seq_e, loss_e = _sample_inputs_with_seed(spec, model_eager, spec.seed + 7)
        seq_c, loss_c = _sample_inputs_with_seed(spec, model_comp, spec.seed + 7)
        out_e = _run_model(spec, model_eager, seq_e, loss_e)
        loss_t_e = _scalar_loss(out_e)
        loss_t_e.backward()

        def _compiled_entry(seq_ctx: Any, loss_ctx: Any) -> Any:
            return _run_model(spec, model_comp, seq_ctx, loss_ctx)

        compiled_fwd = torch.compile(_compiled_entry, fullgraph=spec.compile_fullgraph, dynamic=False)
        out_c = compiled_fwd(seq_c, loss_c)
        loss_t_c = _scalar_loss(out_c)
        rtol = spec.rtol if spec.compile_rtol is None else spec.compile_rtol
        atol = spec.atol if spec.compile_atol is None else spec.compile_atol
        torch.testing.assert_close(loss_t_c, loss_t_e, rtol=rtol, atol=atol)
        loss_t_c.backward()

        params_c = dict(model_comp.named_parameters())
        for name, pe in model_eager.named_parameters():
            if not pe.requires_grad:
                continue
            pc = params_c[name]
            if pe.grad is None:
                assert pc.grad is None
                continue
            assert pc.grad is not None, f"Compiled model missing grad for {name}"
            torch.testing.assert_close(_full_tensor(pc.grad), _full_tensor(pe.grad), rtol=rtol, atol=atol)

    def test_m2_reduced_hf_twin_e2e_oracle_bitwise_fwd_bwd(self) -> None:
        """M2：XTUNER_HF_IMPL=true 下裁层 HF Twin 端到端 logits、loss 与输入梯度和官方 HF 逐位/容差对齐。"""
        # 优先走 m2_check_fn；未配置 build_reduced_hf_twin 时干净 SkipTest，环境变量在 finally 中恢复
        spec = self.SPEC
        if spec.m2_check_fn is None and spec.build_reduced_hf_twin is None:
            raise unittest.SkipTest(f"{spec.name}: neither m2_check_fn nor build_reduced_hf_twin configured")
        prev = os.environ.get("XTUNER_HF_IMPL")
        os.environ["XTUNER_HF_IMPL"] = "true"
        try:
            if spec.m2_check_fn is not None:
                spec.m2_check_fn(spec)
            else:
                _m2_twin_default_check(spec)
        finally:
            if prev is None:
                os.environ.pop("XTUNER_HF_IMPL", None)
            else:
                os.environ["XTUNER_HF_IMPL"] = prev

    def test_m3_fsdp2_prod_loss_logits_and_key_param_grads_vs_hf(self) -> None:
        """M3：XTUNER_HF_IMPL=false 生产路径多样本 token 加权 loss、logits 与关键参数梯度相对 L2 对齐 HF Twin。"""
        # 优先走 m3_check_fn（承载多卡 FSDP2/EP 等拓扑）；未配置 build_reduced_hf_twin 时干净 SkipTest
        spec = self.SPEC
        if spec.m3_check_fn is None and spec.build_reduced_hf_twin is None:
            raise unittest.SkipTest(f"{spec.name}: neither m3_check_fn nor build_reduced_hf_twin configured")
        prev = os.environ.get("XTUNER_HF_IMPL")
        os.environ["XTUNER_HF_IMPL"] = "false"
        try:
            if spec.m3_check_fn is not None:
                spec.m3_check_fn(spec)
            else:
                _m3_twin_default_check(spec)
        finally:
            if prev is None:
                os.environ.pop("XTUNER_HF_IMPL", None)
            else:
                os.environ["XTUNER_HF_IMPL"] = prev

    def test_dcp_save_load_roundtrip(self) -> None:
        """I6：post-3B DCP 保存/加载 round-trip（默认 supports_dcp_roundtrip=False 跳过，启用须配 dcp_check_fn）。"""
        # 能力开关关闭时 SkipTest；开启但未配 hook 属假接缝，显式 AssertionError
        spec = self.SPEC
        if not spec.supports_dcp_roundtrip:
            raise unittest.SkipTest(f"{spec.name}: DCP round-trip disabled by spec")
        if spec.dcp_check_fn is None:
            raise AssertionError(f"{spec.name}: supports_dcp_roundtrip=True requires dcp_check_fn hook")
        spec.dcp_check_fn(spec)


# =============================================================================
# Module-level helpers & distributed workers (kept private, below public API)
# =============================================================================


@contextmanager
def _hf_save_device_compat() -> Iterator[None]:
    """CPU 上 save_hf 仍会调用加速器显存统计/清缓存接口；仅在无 CUDA 环境为外部 torch.cpu 补齐空操作钩子。"""
    if torch.cuda.is_available():
        with nullcontext():
            yield
        return
    with patch.multiple(
        torch.cpu,
        create=True,
        empty_cache=lambda: None,
        reset_peak_memory_stats=lambda: None,
        max_memory_allocated=lambda: 0,
    ):
        yield


def _collect_fp32_pinned_params(model: BaseModel) -> tuple[set[str], set[str]]:
    """Collect root-qualified pinned runtime parameter names and their exported HF keys."""
    owners: list[tuple[str, BaseModel]] = [("", model)]
    if isinstance(model, BaseComposeModel):
        owners.extend(
            (ts.name, ts.module) for ts in model.named_towers() if ts.module is not None and ts.module is not model
        )

    pinned_runtime_names: set[str] = set()
    pinned_hf_keys: set[str] = set()
    for prefix, owner in owners:
        owner._init_load_spec()
        pinned_names = owner.precision.param_names
        if not pinned_names:
            continue
        for pname in pinned_names:
            load_spec = owner.load_spec_mapping.get(pname)
            hf_keys = load_spec.global_hf_keys if load_spec is not None else owner.to_hf_key_list(pname)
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
        for key in ("inputs_embeds", "pixel_values"):
            val = sample_in.get(key)
            if isinstance(val, torch.Tensor):
                candidates[key] = val
    else:
        for key in ("inputs_embeds", "pixel_values"):
            val = getattr(sample_in, key, None)
            if isinstance(val, torch.Tensor):
                candidates[key] = val
    for t in candidates.values():
        if not t.requires_grad:
            t.requires_grad_(True)
        if not t.is_leaf:
            t.retain_grad()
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
            # nn.Parameter 只收真实反向梯度；grad 缺失时跳过交由上层报缺失，严禁拿权重本身冒充梯度
            if val.grad is not None:
                out[str(name)] = _full_tensor(val.grad).detach().float().cpu()
        elif isinstance(val, torch.Tensor):
            # 普通 Tensor 允许调用方直接传梯度张量（此时 val.grad 为 None，取 val 本身）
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
    labels = target
    if isinstance(target, Mapping):
        labels = target.get("shifted_labels", target.get("labels"))
    if isinstance(labels, torch.Tensor):
        return int((labels != IGNORE_INDEX).sum().item())
    return 1


def _rel_l2(actual: torch.Tensor, expected: torch.Tensor) -> float:
    a = actual.detach().float().cpu()
    b = expected.detach().float().cpu()
    return float(((a - b).norm() / b.norm().clamp_min(1e-12)).item())


def _m2_twin_default_check(spec: ModelConformanceSpec) -> None:
    assert spec.build_reduced_hf_twin is not None
    hf_twin_runner, xt_model, make_samples = spec.build_reduced_hf_twin()
    xt_samples = make_samples()
    hf_samples = make_samples()
    if not xt_samples or len(xt_samples) != len(hf_samples):
        raise AssertionError(f"{spec.name}: M2 make_samples() must return matching non-empty sample lists")

    xt_sample_in, xt_target = xt_samples[0]
    hf_sample_in, hf_target = hf_samples[0]
    if hasattr(xt_model, "zero_grad"):
        xt_model.zero_grad(set_to_none=True)
    xt_input_tensors = _xt_input_grad_tensors(xt_sample_in)
    xt_out = xt_model(xt_sample_in, xt_target)
    xt_loss = _scalar_loss(xt_out)
    xt_logits = _twin_logits(xt_out)
    xt_loss.backward()

    hf_out = hf_twin_runner(hf_sample_in, hf_target)
    hf_logits = hf_out.get("logits")
    hf_loss = hf_out.get("loss")
    if not isinstance(hf_logits, torch.Tensor) or not isinstance(hf_loss, torch.Tensor):
        raise AssertionError(f"{spec.name}: hf_twin_runner must return tensors under 'logits' and 'loss'")

    torch.testing.assert_close(
        _full_tensor(xt_logits).detach(), hf_logits.detach(), rtol=spec.m2_rtol, atol=spec.m2_atol
    )
    torch.testing.assert_close(_full_tensor(xt_loss).detach(), hf_loss.detach(), rtol=spec.m2_rtol, atol=spec.m2_atol)

    compared_inputs = 0
    for key, xt_tensor in xt_input_tensors.items():
        hf_grad = _hf_input_grad(hf_out, key)
        if hf_grad is None:
            continue
        assert xt_tensor.grad is not None, f"{spec.name}: XT {key} received no gradient in M2"
        torch.testing.assert_close(_full_tensor(xt_tensor.grad), hf_grad, rtol=spec.m2_rtol, atol=spec.m2_atol)
        compared_inputs += 1
    if compared_inputs == 0:
        raise AssertionError(
            f"{spec.name}: M2 default gate compared 0 input gradients; expose inputs_embeds/pixel_values "
            "on sample_in and hf_twin_runner result, or provide m2_check_fn"
        )


def _m3_twin_default_check(spec: ModelConformanceSpec) -> None:
    assert spec.build_reduced_hf_twin is not None
    if not spec.key_grad_probe_names:
        raise AssertionError(f"{spec.name}: M3 default gate requires non-empty key_grad_probe_names")

    probes: list[tuple[str, str]] = [(p, p) if isinstance(p, str) else (p[0], p[1]) for p in spec.key_grad_probe_names]
    hf_twin_runner, xt_model, make_samples = spec.build_reduced_hf_twin()
    xt_samples = make_samples()
    hf_samples = make_samples()
    if len(xt_samples) < 2 or len(hf_samples) != len(xt_samples):
        raise AssertionError(
            f"{spec.name}: M3 make_samples() must return >= 2 samples per call, got {len(xt_samples)} and {len(hf_samples)}"
        )

    xt_named = {n.replace("_checkpoint_wrapped_module.", ""): p for n, p in xt_model.named_parameters()}
    for xt_name, _hf_name in probes:
        if xt_name not in xt_named:
            raise AssertionError(f"{spec.name}: M3 probe {xt_name!r} missing on xt_cropped_model parameters")

    token_counts = [_target_token_count(target) for _s_in, target in xt_samples]
    assert sum(token_counts) > 0, "M3 samples must have at least one supervised token"
    total_tokens = sum(token_counts)

    xt_grad_acc: dict[str, torch.Tensor] = {}
    hf_grad_acc: dict[str, torch.Tensor] = {}
    xt_logits_all: list[torch.Tensor] = []
    hf_logits_all: list[torch.Tensor] = []
    xt_loss_weighted = torch.zeros((), dtype=torch.float64)
    hf_loss_weighted = torch.zeros((), dtype=torch.float64)

    # 逐样本独立前反向并按监督 token 占比加权梯度与 loss，等价于 token 加权合并目标的前反向。
    for idx in range(len(xt_samples)):
        weight = token_counts[idx] / total_tokens
        xt_sample_in, xt_target = xt_samples[idx]
        if hasattr(xt_model, "zero_grad"):
            xt_model.zero_grad(set_to_none=True)
        xt_out = xt_model(xt_sample_in, xt_target)
        xt_loss = _scalar_loss(xt_out)
        xt_loss.backward()
        xt_loss_weighted += xt_loss.detach().float().cpu().to(torch.float64) * weight
        xt_logits_all.append(_full_tensor(_twin_logits(xt_out)).detach().float().cpu().reshape(-1))

        for xt_name, hf_name in probes:
            p_grad = xt_named[xt_name].grad
            assert p_grad is not None, f"{spec.name}: XT probe {xt_name!r} got None grad in sample {idx}"
            contrib = _full_tensor(p_grad).detach().float().cpu() * weight
            xt_grad_acc[xt_name] = contrib if xt_name not in xt_grad_acc else xt_grad_acc[xt_name] + contrib

        hf_out = hf_twin_runner(hf_samples[idx][0], hf_samples[idx][1])
        hf_loss = hf_out.get("loss")
        hf_logits = hf_out.get("logits")
        if not isinstance(hf_loss, torch.Tensor) or not isinstance(hf_logits, torch.Tensor):
            raise AssertionError(f"{spec.name}: hf_twin_runner must return tensors under 'logits' and 'loss'")
        hf_loss_weighted += hf_loss.detach().float().cpu().to(torch.float64) * weight
        hf_logits_all.append(hf_logits.detach().float().cpu().reshape(-1))

        hf_grads = _hf_param_grads(hf_out, hf_twin_runner)
        for _xt_name, hf_name in probes:
            if hf_name not in hf_grads:
                raise AssertionError(f"{spec.name}: HF probe {hf_name!r} grad missing in hf_twin_runner")
            contrib = hf_grads[hf_name] * weight
            hf_grad_acc[hf_name] = contrib if hf_name not in hf_grad_acc else hf_grad_acc[hf_name] + contrib

    loss_rel_err = float(
        ((xt_loss_weighted - hf_loss_weighted).abs() / hf_loss_weighted.abs().clamp_min(1e-12)).item()
    )
    assert loss_rel_err <= spec.m3_loss_rtol, (
        f"{spec.name}: M3 token-weighted loss mismatch: xt={xt_loss_weighted.item():.6g} "
        f"hf={hf_loss_weighted.item():.6g} rel_err={loss_rel_err:.4g} > {spec.m3_loss_rtol}"
    )

    logits_rel_l2 = _rel_l2(torch.cat(xt_logits_all), torch.cat(hf_logits_all))
    assert logits_rel_l2 <= spec.m3_logits_rel_l2_tol, (
        f"{spec.name}: M3 logits relative L2 {logits_rel_l2:.4g} > tol {spec.m3_logits_rel_l2_tol}"
    )

    for xt_name, hf_name in probes:
        rel_l2 = _rel_l2(xt_grad_acc[xt_name], hf_grad_acc[hf_name])
        assert rel_l2 <= spec.m3_grad_rel_l2_tol, (
            f"{spec.name}: M3 probe grad {xt_name!r} vs {hf_name!r} relative L2 {rel_l2:.4g} "
            f"> tol {spec.m3_grad_rel_l2_tol}"
        )


def _build_model(spec: ModelConformanceSpec) -> Any:
    built = spec.build_tiny_config()
    model = built if isinstance(built, nn.Module) else built.build()
    if spec.device is not None and hasattr(model, "to"):
        model = model.to(spec.device)
    return model


def _run_model(spec: ModelConformanceSpec, model: Any, seq_ctx: Any, loss_ctx: Any) -> Any:
    if spec.forward_fn is not None:
        return spec.forward_fn(model, seq_ctx, loss_ctx)
    return model(seq_ctx, loss_ctx)


def _sample_inputs_with_seed(spec: ModelConformanceSpec, model: Any, seed: int) -> tuple[Any, Any]:
    with torch.random.fork_rng(devices=list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []):
        torch.manual_seed(seed)
        seq_ctx, loss_ctx = spec.build_sample_inputs(model)
    return _move_to_model_device(seq_ctx, spec, model), _move_to_model_device(loss_ctx, spec, model)


def _move_to_model_device(obj: Any, spec: ModelConformanceSpec, model: Any) -> Any:
    # 优先跟随模型参数当前所在设备（如 fully_shard 后已搬到 CUDA 而 spec.device 仍为 cpu），避免输入与参数跨设备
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
            p.copy_(vals.to(dtype=p.dtype))


def _load_safetensors_dir(hf_dir: Path) -> dict[str, torch.Tensor]:
    index_path = hf_dir / "model.safetensors.index.json"
    with open(index_path) as f:
        weight_map: dict[str, str] = json.load(f)["weight_map"]
    by_file: dict[str, list[str]] = {}
    for key, fname in weight_map.items():
        by_file.setdefault(fname, []).append(key)
    out: dict[str, torch.Tensor] = {}
    for fname, keys in by_file.items():
        with safe_open(str(hf_dir / fname), framework="pt") as handle:
            for key in keys:
                out[key] = handle.get_tensor(key)
    return out


def _expected_hf_keys(tower: nn.Module) -> set[str]:
    assert isinstance(tower, BaseModel)
    tower._init_load_spec()
    return {k for s in tower.load_spec_mapping.values() for k in s.global_hf_keys}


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
    elif hasattr(outputs, "model_fields"):
        raw = {name: getattr(outputs, name) for name in type(outputs).model_fields}
    else:
        raw = {"loss": getattr(outputs, "loss", None)}
    if isinstance(raw.get("loss"), torch.Tensor):
        losses["loss"] = raw["loss"]
    for key in ("balancing_loss", "z_loss", "mtp_loss", "aux_loss"):
        if isinstance(raw.get(key), torch.Tensor):
            losses[key] = raw[key]
    extra = raw.get("extra_info")
    if isinstance(extra, dict):
        for key in ("balancing_loss", "z_loss", "mtp_loss", "aux_loss"):
            if key not in losses and isinstance(extra.get(key), torch.Tensor):
                losses[key] = extra[key]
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


def _run_distributed_gate(spec: ModelConformanceSpec, gate: str) -> None:
    if dist.is_initialized():
        _DIST_GATE_WORKERS[gate](spec)
        return
    world_size = spec.world_size
    if torch.cuda.is_available() and torch.cuda.device_count() < world_size:
        raise unittest.SkipTest(f"Need {world_size} CUDA devices for {gate} gate, found {torch.cuda.device_count()}")
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        port = int(sock.getsockname()[1])
    payload = cloudpickle.dumps(spec)
    mp.spawn(_dist_worker_entry, args=(payload, gate, world_size, port), nprocs=world_size, join=True)


def _dist_worker_entry(rank: int, payload: bytes, gate: str, world_size: int, port: int) -> None:
    spec = cast(ModelConformanceSpec, cloudpickle.loads(payload))
    has_cuda = torch.cuda.is_available()
    backend = "nccl" if has_cuda else "gloo"
    if has_cuda:
        torch.cuda.set_device(rank % torch.cuda.device_count())
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group(
        backend,
        rank=rank,
        world_size=world_size,
        init_method=f"tcp://127.0.0.1:{port}",
        timeout=timedelta(seconds=120),
    )
    # common_utils 导入后冻结了 cudnn 裸赋值；用 flags() 上下文仅关闭 TF32 并保留其余 cudnn 开关，退出时还原
    tf32_guard = (
        torch.backends.cudnn.flags(
            enabled=torch.backends.cudnn.enabled,
            benchmark=torch.backends.cudnn.benchmark,
            deterministic=torch.backends.cudnn.deterministic,
            allow_tf32=False,
        )
        if has_cuda
        else nullcontext()
    )
    try:
        with tf32_guard:
            if has_cuda:
                torch.backends.cuda.matmul.allow_tf32 = False
            _DIST_GATE_WORKERS[gate](spec)
    finally:
        dist.destroy_process_group()


def _sp_default_worker(spec: ModelConformanceSpec) -> None:
    has_cuda = torch.cuda.is_available()
    ws = dist.get_world_size()
    device = torch.device("cuda", torch.cuda.current_device()) if has_cuda else torch.device("cpu")
    sp_mesh = init_device_mesh("cuda" if has_cuda else "cpu", (ws,))
    sp_group = sp_mesh.get_group()

    with torch.random.fork_rng(devices=list(range(torch.cuda.device_count())) if has_cuda else []):
        torch.manual_seed(spec.seed)
        model_ref = _build_model(spec).to(device)
    with torch.random.fork_rng(devices=list(range(torch.cuda.device_count())) if has_cuda else []):
        torch.manual_seed(spec.seed)
        model_sp = _build_model(spec).to(device)
    model_sp.load_state_dict(copy.deepcopy(model_ref.state_dict()))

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
        "Default SP gate expects SequenceContext input; use sp_check_fn otherwise"
    )
    seq_local = copy.deepcopy(seq_sp).split(sp_mesh)
    out_sp = _run_model(spec, model_sp, seq_local, None)
    local_logits = _first_tensor(out_sp)
    gathered = torch.cat(list(distF.all_gather(local_logits.contiguous(), group=sp_group)), dim=seq_dim)
    slice_idx = [slice(None)] * gathered.ndim
    slice_idx[seq_dim] = slice(0, logits_ref.shape[seq_dim])
    gathered = gathered[tuple(slice_idx)]
    torch.testing.assert_close(gathered, logits_ref, rtol=spec.rtol, atol=spec.atol)

    (gathered * weight).sum().div_(ws).backward()
    params_ref = dict(model_ref.named_parameters())
    for name, p in model_sp.named_parameters():
        pr = params_ref[name].grad
        if p.grad is None and pr is None:
            continue
        assert p.grad is not None and pr is not None, f"SP grad None mismatch on {name}"
        grad_sum = _full_tensor(p.grad).clone().contiguous()
        dist.all_reduce(grad_sum, op=dist.ReduceOp.SUM, group=sp_group)
        torch.testing.assert_close(
            grad_sum, _full_tensor(pr), rtol=spec.rtol, atol=spec.atol, msg=f"SP grad mismatch on {name}"
        )


def _ep_default_worker(spec: ModelConformanceSpec) -> None:
    ws = dist.get_world_size()
    device = torch.device("cuda", torch.cuda.current_device()) if torch.cuda.is_available() else torch.device("cpu")

    with torch.random.fork_rng(devices=list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []):
        torch.manual_seed(spec.seed)
        model_ref = _build_model(spec).to(device)
    seq_ref, loss_ref = _sample_inputs_with_seed(spec, model_ref, spec.seed + 21)
    ref_loss_t = _scalar_loss(_run_model(spec, model_ref, seq_ref, loss_ref))
    ref_loss = ref_loss_t.detach()
    ref_loss_t.backward()

    with torch.random.fork_rng(devices=list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []):
        torch.manual_seed(spec.seed)
        model_ep = _build_model(spec).to(device)
    fsdp_cfg = (
        spec.build_fsdp_config(ws)
        if spec.build_fsdp_config is not None
        else FSDPConfig(ep_size=ws, recompute_ratio=0.0, torch_compile=False)
    )
    model_ep.fully_shard(fsdp_cfg)
    seq_ep, loss_ep = _sample_inputs_with_seed(spec, model_ep, spec.seed + 21)
    loss_ep_t = _scalar_loss(_run_model(spec, model_ep, seq_ep, loss_ep))
    torch.testing.assert_close(loss_ep_t, ref_loss, rtol=spec.rtol, atol=spec.atol)
    loss_ep_t.backward()
    model_ep.scale_and_reduce_grad()

    params_ref = dict(model_ref.named_parameters())
    params_ep = dict(model_ep.named_parameters())
    assert set(params_ref) == set(params_ep), "Parameter names changed after fully_shard"
    grads_ep: list[torch.Tensor] = []
    compared = 0
    for name, p_ep in params_ep.items():
        g_ep, g_ref = p_ep.grad, params_ref[name].grad
        if g_ep is None and g_ref is None:
            continue
        assert g_ep is not None and g_ref is not None, f"EP grad None mismatch on {name}"
        full_g_ep, full_g_ref = _full_tensor(g_ep), _full_tensor(g_ref)
        grads_ep.append(full_g_ep)
        torch.testing.assert_close(full_g_ep, full_g_ref, rtol=spec.rtol, atol=spec.atol)
        compared += 1
    assert grads_ep and all(bool(torch.isfinite(g).all()) for g in grads_ep), "EP gate produced non-finite grads"
    assert compared > 0 and any(bool(g.abs().sum() > 0) for g in grads_ep), "EP gate produced no non-zero gradients"


_DIST_GATE_WORKERS: dict[str, Callable[[ModelConformanceSpec], None]] = {
    "sp": _sp_default_worker,
    "ep": _ep_default_worker,
}
