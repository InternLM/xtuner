"""Tier 1 fast synthetic model conformance suite (diskless CPU / 2-GPU tests).

Internal algebraic equivalence only: self save/load round-trip, RL WeightIterator bucket parity,
Domino vs single-batch, AC vs Eager, FSDP2 hygiene, SP, EP, torch.compile and DCP round-trip.
External HF oracle comparison belongs exclusively to Tier 2 ``model_conformance.py``.

Disabled capability flags run explicit not-applicable assertions and return cleanly (zero
``pytest.skip`` / ``unittest.SkipTest`` references).
"""

from __future__ import annotations

import copy
import dataclasses
import os
import socket
import tempfile
from collections.abc import Callable, Sequence
from contextlib import nullcontext
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import cloudpickle
import torch
import torch.distributed as dist
import torch.distributed.nn.functional as distF
import torch.multiprocessing as mp
import torch.nn as nn
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp._runtime_utils import _apply_to_tensors
from torch.utils._pytree import tree_flatten

from xtuner._testing.model_conformance import (
    _collect_fp32_pinned_params,
    _default_merge_micro_batches,
    _expected_hf_keys,
    _fill_asymmetric_weights,
    _first_tensor,
    _full_tensor,
    _hf_save_device_compat,
    _is_eaddrinuse,
    _load_safetensors_dir,
    _loss_dict,
    _make_weight_iterator,
    _merge_batches,
    _scalar_loss,
    default_dcp_roundtrip_check,
)
from xtuner.v1.config import FSDPConfig
from xtuner.v1.data_proto import SequenceContext
from xtuner.v1.model.core.base import BaseModel
from xtuner.v1.model.core.compose import BaseComposeModel
from xtuner.v1.model.core.runtime_compile import apply_activation_checkpointing, clean_checkpoint_fqn
from xtuner.v1.model.hf.checkpoint_io import bind_compose_checkpoint_io, bind_hf_checkpoint_io


__all__ = [
    "SyntheticModelConformanceSpec",
    "SyntheticModelConformanceSuite",
    "default_dcp_roundtrip_check",
    "_collect_fp32_pinned_params",
    "_move_to_model_device",
]


@dataclass(frozen=True)
class SyntheticModelConformanceSpec:
    """Declarative spec for the Tier 1 synthetic suite.

    ``build_tiny_config`` returns a config (with ``.build()``) or a materialized ``nn.Module``;
    ``build_sample_inputs(model)`` returns fresh ``(seq_ctx, loss_ctx)`` per call. Optional
    ``sp/ep/dp2ep/compile/ac_carry_check_fn`` hooks override the default gates; ``supports_*``
    flags toggle internal equivalence gates; tolerances are ``rtol/atol/ac_rtol/ac_atol`` and
    ``compile_rtol/compile_atol``. ``supports_dcp_roundtrip`` requires ``dcp_check_fn``.
    """

    name: str
    build_tiny_config: Callable[[], Any]
    build_sample_inputs: Callable[[Any], tuple[Any, Any]]
    forward_fn: Callable[[Any, Any, Any], Any] | None = None
    merge_micro_batches: Callable[[list[Any], list[Any]], tuple[Any, Any]] | None = None
    domino_forward_fn: Callable[[Any, list[Any], list[Any]], Any] | None = None
    domino_loss_scale: float = 1.0
    domino_aux_loss_scale: float | None = None
    num_micro_batches: int = 2
    sp_check_fn: Callable[[SyntheticModelConformanceSpec], None] | None = None
    ep_check_fn: Callable[[SyntheticModelConformanceSpec], None] | None = None
    dp2ep_check_fn: Callable[[SyntheticModelConformanceSpec], None] | None = None
    compile_check_fn: Callable[[SyntheticModelConformanceSpec], None] | None = None
    ac_carry_check_fn: Callable[[SyntheticModelConformanceSpec], None] | None = None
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
    ac_rtol: float = 0.0
    ac_atol: float = 0.0
    compile_rtol: float | None = None
    compile_atol: float | None = None
    compile_fullgraph: bool = False
    supports_dcp_roundtrip: bool = False
    dcp_check_fn: Callable[[SyntheticModelConformanceSpec], None] | None = None


class SyntheticModelConformanceSuite:
    """Mixin test class: subclasses declare ``SPEC`` and inherit the internal algebraic gates."""

    SPEC: SyntheticModelConformanceSpec

    def test_hf_save_load_byte_equal_roundtrip(self) -> None:
        """HF save/load 字节级 round-trip：非对称权重经 save->from_hf->save
        后字节与运行时值完全一致。"""
        spec = self.SPEC
        if not spec.supports_hf_roundtrip:
            assert spec.supports_hf_roundtrip is False
            return

        model_a = _seeded_model(spec, spec.seed)
        assert isinstance(model_a, BaseModel), f"{spec.name}: HF round-trip gate requires a BaseModel"
        _fill_asymmetric_weights(model_a, spec.seed)
        has_asym = any(
            p.ndim >= 2 and (p.shape[-2] != p.shape[-1] or not torch.equal(p.detach(), p.detach().transpose(-2, -1)))
            for p in model_a.parameters()
        )
        assert has_asym, f"{spec.name}: expected a non-square or non-symmetric weight for round-trip"

        with _hf_save_device_compat(), tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src_dir = root / "src_meta"
            src_dir.mkdir()
            model_a.set_hf(src_dir)
            hf_dir_1 = root / "save_a"
            model_a.save_hf(hf_dir_1, save_dtype=spec.save_dtype)
            saved_a = _load_safetensors_dir(hf_dir_1)
            assert saved_a, f"{spec.name}: save_hf produced no tensors"

            pinned_runtime_names, pinned_hf_keys = _collect_fp32_pinned_params(model_a)
            if spec.save_dtype != torch.float32:
                for hf_key in sorted(pinned_hf_keys):
                    assert hf_key in saved_a, f"{spec.name}: pinned FP32 HF key {hf_key!r} missing"
                    assert saved_a[hf_key].dtype == torch.float32, (
                        f"{spec.name}: pinned FP32 param {hf_key!r} saved as {saved_a[hf_key].dtype}"
                    )

            model_b = _seeded_model(spec, spec.seed + 1)
            assert isinstance(model_b, BaseModel)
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
                    pinned = name in pinned_runtime_names and spec.save_dtype != torch.float32
                    if pinned:
                        assert pb.dtype == pa.dtype, f"Pinned FP32 runtime dtype changed on {name}"
                    expected_dtype = pa.dtype if pinned else spec.save_dtype
                    pa_cpu, pb_cpu = (
                        _full_tensor(pa).cpu().to(expected_dtype),
                        _full_tensor(pb).cpu().to(expected_dtype),
                    )
                    assert torch.equal(pa_cpu, pb_cpu), f"Runtime param mismatch after from_hf: {name}"

            hf_dir_2 = root / "save_b"
            model_b.save_hf(hf_dir_2, save_dtype=spec.save_dtype)
            saved_b = _load_safetensors_dir(hf_dir_2)

        assert set(saved_a) == set(saved_b), f"HF key set changed after round-trip: {set(saved_a) ^ set(saved_b)}"
        for key in saved_a:
            ta, tb = saved_a[key].contiguous(), saved_b[key].contiguous()
            assert ta.shape == tb.shape and ta.dtype == tb.dtype, f"Shape/dtype mismatch on {key}"
            if ta.numel() > 0:
                assert torch.equal(ta.view(torch.uint8), tb.view(torch.uint8)), f"Byte mismatch: {key}"

    def test_rl_weight_iterator_hf_parity(self) -> None:
        spec = self.SPEC
        if not spec.supports_rl_weight_sync:
            assert spec.supports_rl_weight_sync is False
            return

        model = _seeded_model(spec, spec.seed)
        assert isinstance(model, BaseModel), f"{spec.name}: RL WeightIterator gate requires a BaseModel"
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
            assert set(exported) == set(ref_tensors), f"[{transport_type}] exported HF keys != save_hf keys"
            for key, ref_t in ref_tensors.items():
                got = exported[key]
                assert got.shape == ref_t.shape and got.dtype == ref_t.dtype, f"[{transport_type}] {key} meta"
                assert torch.equal(got.detach().cpu(), ref_t.cpu()), f"[{transport_type}] {key} value mismatch"
            if backend in ("pytorch", "vllm"):
                assert batches[-1].finished and batches[-1].state_dict == {}, "Missing single final marker"

        if isinstance(model, BaseComposeModel):
            rc = SimpleNamespace(
                extra_rollout_config={"lmdeploy_language_model_only": True},
                expert_parallel_size=1,
                tensor_parallel_size=1,
            )
            lang_iterator = _make_weight_iterator(model, "ipc", "pytorch", rollout_config=rc)
            with _hf_save_device_compat():
                lang_groups = [list(group) for group in lang_iterator.iter_batch_groups()]
            lang_towers = model.iter_weight_sync_towers(language_only=True)
            assert len(lang_groups) == len(lang_towers), "language_only should export only language towers"
            expected_lang_keys = set().union(*(_expected_hf_keys(t) for _, t in lang_towers)) if lang_towers else set()
            assert _merge_batches([b for g in lang_groups for b in g]).keys() == expected_lang_keys
            lang_batches = [b for g in lang_groups for b in g]
            assert lang_batches[-1].finished and lang_batches[-1].state_dict == {}

    def test_domino_micro_batch_loss_and_grad_parity(self) -> None:
        spec = self.SPEC
        if not spec.supports_domino:
            assert spec.supports_domino is False
            return

        model_ref = _seeded_model(spec, spec.seed)
        model_mb = _seeded_model(spec, spec.seed)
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

        seqs_mb, lctxs_mb = copy.deepcopy(seq_ctxs), copy.deepcopy(loss_ctxs)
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
        torch.testing.assert_close(mb_main, losses_ref["loss"], rtol=spec.rtol, atol=spec.atol)

        aux_scale = spec.domino_loss_scale if spec.domino_aux_loss_scale is None else spec.domino_aux_loss_scale
        for aux_name in ("balancing_loss", "z_loss", "mtp_loss", "aux_loss"):
            if aux_name in losses_ref:
                assert aux_name in losses_mb, f"{spec.name}: Domino output missing auxiliary loss {aux_name}"
                torch.testing.assert_close(
                    losses_mb[aux_name] * aux_scale, losses_ref[aux_name], rtol=spec.rtol, atol=spec.atol
                )
        mb_main.backward()

        ref_params, mb_params = dict(model_ref.named_parameters()), dict(model_mb.named_parameters())
        assert set(ref_params) == set(mb_params)
        compared, nonzero_grad = 0, False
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
        spec = self.SPEC
        if not spec.supports_ac_carry:
            assert spec.supports_ac_carry is False
            return
        if spec.ac_carry_check_fn is not None:
            spec.ac_carry_check_fn(spec)
            return

        model_eager = _seeded_model(spec, spec.seed)
        model_ac = _seeded_model(spec, spec.seed)
        model_ac.load_state_dict(copy.deepcopy(model_eager.state_dict()))

        layers_ac = getattr(model_ac, "layers", None)
        if layers_ac is None:
            lang = getattr(model_ac, "language_model", None)
            layers_ac = getattr(lang, "layers", None) if lang is not None else None
        if not isinstance(layers_ac, (nn.ModuleDict, nn.ModuleList)) or len(layers_ac) == 0:
            raise AssertionError(
                f"{spec.name}: model has no non-empty .layers / language_model.layers; provide ac_carry_check_fn"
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
        loss_t_e, loss_t_a = _scalar_loss(out_e), _scalar_loss(out_a)
        torch.testing.assert_close(loss_t_a, loss_t_e, rtol=spec.ac_rtol, atol=spec.ac_atol)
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
            torch.testing.assert_close(ga, ge, rtol=spec.ac_rtol, atol=spec.ac_atol)
            compared += 1
            nonzero = nonzero or bool(ge.abs().sum().item() > 0)
        assert compared > 0 and nonzero, f"{spec.name}: AC gate produced no non-zero gradients"

    def test_fsdp2_non_dataclass_hygiene(self) -> None:
        spec = self.SPEC
        if not spec.supports_ac_carry:
            assert spec.supports_ac_carry is False
            return

        model = _build_model(spec)
        seq_ctx, _ = _sample_inputs_with_seed(spec, model, spec.seed)
        ctx0 = seq_ctx[0] if isinstance(seq_ctx, list) else seq_ctx
        assert not dataclasses.is_dataclass(ctx0), "SequenceContext must not be @dataclass (FSDP2 dataclasses.replace)"
        assert hasattr(ctx0, "__dict__"), "SequenceContext must keep plain __dict__ for sp_batch_broadcast vars()"
        assert _apply_to_tensors(lambda t: t * 2.0, ctx0) is ctx0, "FSDP2 must treat SequenceContext as opaque"

        extra_samples = list(spec.build_extra_hygiene_samples()) if spec.build_extra_hygiene_samples else []
        for sample in extra_samples:
            if isinstance(sample, tuple) and hasattr(sample, "_fields"):
                leaves, _ = tree_flatten(sample)
                assert any(isinstance(leaf, torch.Tensor) for leaf in leaves), f"{type(sample)}: no Tensor leaves"
                mapped = _apply_to_tensors(lambda t: t * 1, sample)
                assert isinstance(mapped, type(sample)), f"NamedTuple carry type changed: {type(mapped)}"
                continue
            assert not dataclasses.is_dataclass(sample), f"StaticMeta sample {type(sample)} must not be @dataclass"
            assert _apply_to_tensors(lambda t: t, sample) is sample, f"StaticMeta {type(sample)} not opaque"

    def test_sequence_parallel_matches_single_rank(self) -> None:
        spec = self.SPEC
        if not spec.supports_sp:
            assert spec.supports_sp is False
            return
        if spec.sp_check_fn is not None:
            spec.sp_check_fn(spec)
            return
        _run_distributed_gate(spec, "sp")

    def test_moe_ep_parity(self) -> None:
        spec = self.SPEC
        if not spec.supports_ep:
            assert spec.supports_ep is False
            return
        if spec.ep_check_fn is not None:
            spec.ep_check_fn(spec)
            return
        _run_distributed_gate(spec, "ep")

    def test_dp2ep_parity(self) -> None:
        spec = self.SPEC
        if not spec.supports_dp2ep:
            assert spec.supports_dp2ep is False
            return
        if spec.dp2ep_check_fn is not None:
            spec.dp2ep_check_fn(spec)
            return
        _run_distributed_gate(spec, "dp2ep")

    def test_torch_compile_matches_eager(self) -> None:
        spec = self.SPEC
        if not spec.supports_compile:
            assert spec.supports_compile is False
            return
        if spec.compile_check_fn is not None:
            spec.compile_check_fn(spec)
            return

        model_eager = _seeded_model(spec, spec.seed)
        model_comp = _seeded_model(spec, spec.seed)
        model_comp.load_state_dict(copy.deepcopy(model_eager.state_dict()))

        seq_e, loss_e = _sample_inputs_with_seed(spec, model_eager, spec.seed + 7)
        seq_c, loss_c = _sample_inputs_with_seed(spec, model_comp, spec.seed + 7)
        out_e = _run_model(spec, model_eager, seq_e, loss_e)
        loss_t_e = _scalar_loss(out_e)
        loss_t_e.backward()

        def _compiled_entry(seq_ctx: Any, loss_ctx: Any) -> Any:
            return _run_model(spec, model_comp, seq_ctx, loss_ctx)

        compiled_fwd = torch.compile(_compiled_entry, fullgraph=spec.compile_fullgraph, dynamic=False)
        loss_t_c = _scalar_loss(compiled_fwd(seq_c, loss_c))
        rtol = spec.rtol if spec.compile_rtol is None else spec.compile_rtol
        atol = spec.atol if spec.compile_atol is None else spec.compile_atol
        torch.testing.assert_close(loss_t_c, loss_t_e, rtol=rtol, atol=atol)
        loss_t_c.backward()

        params_c = dict(model_comp.named_parameters())
        compared = 0
        ref_sq_norm = 0.0
        for name, pe in model_eager.named_parameters():
            if not pe.requires_grad:
                continue
            pc = params_c[name]
            if pe.grad is None:
                assert pc.grad is None
                continue
            assert pc.grad is not None, f"Compiled model missing grad for {name}"
            ge = _full_tensor(pe.grad)
            torch.testing.assert_close(_full_tensor(pc.grad), ge, rtol=rtol, atol=atol)
            compared += 1
            ref_sq_norm += float(ge.double().square().sum().item())
        assert compared > 0 and ref_sq_norm > 0.0, (
            f"{spec.name}: compile gate produced no non-zero reference gradients (compared={compared})"
        )

    def test_dcp_save_load_roundtrip(self) -> None:
        spec = self.SPEC
        if not spec.supports_dcp_roundtrip:
            assert spec.supports_dcp_roundtrip is False
            return
        if spec.dcp_check_fn is None:
            raise AssertionError(f"{spec.name}: supports_dcp_roundtrip=True requires dcp_check_fn hook")
        spec.dcp_check_fn(spec)


def _seeded_model(spec: SyntheticModelConformanceSpec, seed: int) -> Any:
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        return _build_model(spec)


def _build_model(spec: SyntheticModelConformanceSpec) -> Any:
    built = spec.build_tiny_config()
    model = built if isinstance(built, nn.Module) else built.build()
    if isinstance(model, BaseModel) and getattr(model, "_checkpoint_io", None) is None:
        if isinstance(model, BaseComposeModel):
            bind_compose_checkpoint_io(model)
        else:
            bind_hf_checkpoint_io(model)
    if spec.device is not None and hasattr(model, "to"):
        model = model.to(spec.device)
    return model


def _run_model(spec: SyntheticModelConformanceSpec, model: Any, seq_ctx: Any, loss_ctx: Any) -> Any:
    return spec.forward_fn(model, seq_ctx, loss_ctx) if spec.forward_fn is not None else model(seq_ctx, loss_ctx)


def _sample_inputs_with_seed(spec: SyntheticModelConformanceSpec, model: Any, seed: int) -> tuple[Any, Any]:
    with torch.random.fork_rng(devices=list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []):
        torch.manual_seed(seed)
        seq_ctx, loss_ctx = spec.build_sample_inputs(model)
    return _move_to_model_device(seq_ctx, spec, model), _move_to_model_device(loss_ctx, spec, model)


def _move_to_model_device(obj: Any, spec: SyntheticModelConformanceSpec, model: Any) -> Any:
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
    return obj.to(device) if hasattr(obj, "to") else obj


def _run_distributed_gate(spec: SyntheticModelConformanceSpec, gate: str) -> None:
    if dist.is_initialized():
        _DIST_GATE_WORKERS[gate](spec)
        return
    world_size = spec.world_size
    if torch.cuda.is_available() and torch.cuda.device_count() < world_size:
        raise RuntimeError(f"Need {world_size} CUDA devices for {gate} gate, found {torch.cuda.device_count()}")
    payload = cloudpickle.dumps(spec)
    # bind(0) 关 socket 到子进程监听存在 TOCTOU 窗口；仅 EADDRINUSE 换端口重试，其余异常立即上抛。
    for attempt in range(5):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.bind(("127.0.0.1", 0))
            port = int(sock.getsockname()[1])
        try:
            mp.spawn(_dist_worker_entry, args=(payload, gate, world_size, port), nprocs=world_size, join=True)
        except mp.ProcessRaisedException as exc:
            if attempt == 4 or not _is_eaddrinuse(exc):
                raise
        else:
            return


def _dist_worker_entry(rank: int, payload: bytes, gate: str, world_size: int, port: int) -> None:
    spec = cast(SyntheticModelConformanceSpec, cloudpickle.loads(payload))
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


def _sp_default_worker(spec: SyntheticModelConformanceSpec) -> None:
    has_cuda = torch.cuda.is_available()
    ws = dist.get_world_size()
    device = torch.device("cuda", torch.cuda.current_device()) if has_cuda else torch.device("cpu")
    sp_mesh = init_device_mesh("cuda" if has_cuda else "cpu", (ws,))
    sp_group = sp_mesh.get_group()

    cuda_devices = list(range(torch.cuda.device_count())) if has_cuda else []
    with torch.random.fork_rng(devices=cuda_devices):
        torch.manual_seed(spec.seed)
        model_ref = _build_model(spec).to(device)
    with torch.random.fork_rng(devices=cuda_devices):
        torch.manual_seed(spec.seed)
        model_sp = _build_model(spec).to(device)
    model_sp.load_state_dict(copy.deepcopy(model_ref.state_dict()))

    seq_ref, _ = _sample_inputs_with_seed(spec, model_ref, spec.seed + 11)
    logits_ref_t = _first_tensor(_run_model(spec, model_ref, seq_ref, None))
    logits_ref = logits_ref_t.detach()
    assert logits_ref.ndim >= 2, "SP default gate expects logits with a sequence dimension"
    seq_dim = logits_ref.ndim - 2

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(spec.seed + 12)
        weight = torch.randn(logits_ref.shape, dtype=torch.float32).to(device=device, dtype=logits_ref.dtype)
    (logits_ref_t * weight).sum().backward()

    seq_sp, _ = _sample_inputs_with_seed(spec, model_sp, spec.seed + 11)
    assert isinstance(seq_sp, SequenceContext), "Default SP gate expects SequenceContext input"
    seq_local = copy.deepcopy(seq_sp).split(sp_mesh)
    local_logits = _first_tensor(_run_model(spec, model_sp, seq_local, None))
    gathered = torch.cat(list(distF.all_gather(local_logits.contiguous(), group=sp_group)), dim=seq_dim)
    slice_idx = [slice(None)] * gathered.ndim
    slice_idx[seq_dim] = slice(0, logits_ref.shape[seq_dim])
    gathered = gathered[tuple(slice_idx)]
    torch.testing.assert_close(gathered, logits_ref, rtol=spec.rtol, atol=spec.atol)

    (gathered * weight).sum().div_(ws).backward()
    params_ref = dict(model_ref.named_parameters())
    compared = 0
    ref_sq_norm = 0.0
    for name, p in model_sp.named_parameters():
        pr = params_ref[name].grad
        if p.grad is None and pr is None:
            continue
        assert p.grad is not None and pr is not None, f"SP grad None mismatch on {name}"
        grad_sum = _full_tensor(p.grad).clone().contiguous()
        dist.all_reduce(grad_sum, op=dist.ReduceOp.SUM, group=sp_group)
        ref_g = _full_tensor(pr)
        torch.testing.assert_close(grad_sum, ref_g, rtol=spec.rtol, atol=spec.atol)
        compared += 1
        ref_sq_norm += float(ref_g.double().square().sum().item())
    assert compared > 0 and ref_sq_norm > 0.0, (
        f"{spec.name}: SP gate produced no non-zero reference gradients (compared={compared})"
    )


def _ep_default_worker(spec: SyntheticModelConformanceSpec) -> None:
    ws = dist.get_world_size()
    cuda_devices = list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []
    device = torch.device("cuda", torch.cuda.current_device()) if torch.cuda.is_available() else torch.device("cpu")

    with torch.random.fork_rng(devices=cuda_devices):
        torch.manual_seed(spec.seed)
        model_ref = _build_model(spec).to(device)
    seq_ref, loss_ref = _sample_inputs_with_seed(spec, model_ref, spec.seed + 21)
    ref_loss_t = _scalar_loss(_run_model(spec, model_ref, seq_ref, loss_ref))
    ref_loss = ref_loss_t.detach()
    ref_loss_t.backward()

    with torch.random.fork_rng(devices=cuda_devices):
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

    params_ref, params_ep = dict(model_ref.named_parameters()), dict(model_ep.named_parameters())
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


def _dp2ep_default_worker(spec: SyntheticModelConformanceSpec) -> None:
    ws = dist.get_world_size()
    rank = dist.get_rank()
    cuda_devices = list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []
    device = torch.device("cuda", torch.cuda.current_device()) if torch.cuda.is_available() else torch.device("cpu")

    with torch.random.fork_rng(devices=cuda_devices):
        torch.manual_seed(spec.seed)
        model_ref = _build_model(spec).to(device)
    ref_samples = [_sample_inputs_with_seed(spec, model_ref, spec.seed + 31 + r) for r in range(ws)]
    ref_losses: list[torch.Tensor] = []
    for seq_ref, loss_ref in ref_samples:
        ref_loss_t = _scalar_loss(_run_model(spec, model_ref, seq_ref, loss_ref))
        ref_losses.append(ref_loss_t.detach())
        (ref_loss_t / ws).backward()
    ref_loss_mean = torch.stack(ref_losses).mean()

    with torch.random.fork_rng(devices=cuda_devices):
        torch.manual_seed(spec.seed)
        model_dp2ep = _build_model(spec).to(device)
    fsdp_cfg = (
        spec.build_fsdp_config(ws)
        if spec.build_fsdp_config is not None
        else FSDPConfig(ep_size=ws, recompute_ratio=0.0, torch_compile=False)
    )
    model_dp2ep.fully_shard(fsdp_cfg)
    seq_local, loss_local = _sample_inputs_with_seed(spec, model_dp2ep, spec.seed + 31 + rank)
    local_loss_t = _scalar_loss(_run_model(spec, model_dp2ep, seq_local, loss_local))
    loss_mean = local_loss_t.detach().clone().float()
    dist.all_reduce(loss_mean, op=dist.ReduceOp.SUM)
    loss_mean.div_(ws)
    torch.testing.assert_close(loss_mean, ref_loss_mean, rtol=spec.rtol, atol=spec.atol)
    local_loss_t.backward()
    model_dp2ep.scale_and_reduce_grad()

    params_ref, params_dp2ep = dict(model_ref.named_parameters()), dict(model_dp2ep.named_parameters())
    assert set(params_ref) == set(params_dp2ep), "Parameter names changed after fully_shard"
    grads_dp2ep: list[torch.Tensor] = []
    compared = 0
    for name, p in params_dp2ep.items():
        g, g_ref = p.grad, params_ref[name].grad
        if g is None and g_ref is None:
            continue
        assert g is not None and g_ref is not None, f"DP2EP grad None mismatch on {name}"
        full_g, full_g_ref = _full_tensor(g), _full_tensor(g_ref)
        grads_dp2ep.append(full_g)
        torch.testing.assert_close(full_g, full_g_ref, rtol=spec.rtol, atol=spec.atol)
        compared += 1
    assert grads_dp2ep and all(bool(torch.isfinite(g).all()) for g in grads_dp2ep), (
        "DP2EP gate produced non-finite grads"
    )
    assert compared > 0 and any(bool(g.abs().sum() > 0) for g in grads_dp2ep), (
        "DP2EP gate produced no non-zero gradients"
    )


_DIST_GATE_WORKERS: dict[str, Callable[[SyntheticModelConformanceSpec], None]] = {
    "sp": _sp_default_worker,
    "ep": _ep_default_worker,
    "dp2ep": _dp2ep_default_worker,
}
