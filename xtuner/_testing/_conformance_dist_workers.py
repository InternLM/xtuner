"""Distributed M3 / SP / EP / DP2EP multi-GPU workers and spawn / weight-sync
helpers.

Split out of ``model_conformance.py``; worker entry points are top-level functions in this module so
``torch.multiprocessing.spawn`` can pickle them by qualified module reference.
"""

from __future__ import annotations

import copy
import os
import socket
from collections.abc import (
    Callable,
    Mapping,
    Sequence,
)
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import (
    TYPE_CHECKING,
    Any,
    cast,
)

import cloudpickle
import torch
import torch.distributed as dist
import torch.distributed.nn.functional as distF
import torch.multiprocessing as mp
import torch.nn as nn
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import FSDPModule
from torch.distributed.tensor import DTensor

from xtuner._testing._conformance_numerics import (
    I_GATE_ATOL,
    I_GATE_RTOL,
    _assert_both_sides_media_grad,
    _assert_rel_l2_close,
    _build_internal_model,
    _first_tensor,
    _full_tensor,
    _internal_fp64_numerics,
    _internal_gate_tols,
    _rel_l2,
    _run_model,
    _sample_inputs_with_seed,
    _scalar_loss,
    _twin_logits,
    _xt_input_grad_tensors,
    resolve_hf_checkpoint_dir,
)
from xtuner.v1.config import FSDPConfig
from xtuner.v1.data_proto import SequenceContext
from xtuner.v1.model.core.base import BaseModel
from xtuner.v1.model.core.compose import BaseComposeModel
from xtuner.v1.model.core.runtime_compile import clean_checkpoint_fqn
from xtuner.v1.model.hf.checkpoint_io import CheckpointIO
from xtuner.v1.rl.weight_update.data import (
    RolloutWeightUpdateInfo,
    RolloutWeightUpdateTarget,
)
from xtuner.v1.rl.weight_update.weight_iterator import WeightIterator
from xtuner.v1.utils import IGNORE_INDEX


if TYPE_CHECKING:
    from xtuner._testing.model_conformance import ModelConformanceSpec


# M3 compares BF16 production kernels against native HF; locked F3 relative-L2 bounds.
M3_LOSS_RTOL = 3e-2
M3_LOGITS_REL_L2_TOL = 8e-2
M3_GRAD_REL_L2_TOL = 1e-1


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
    fsdp_builder = spec.build_fsdp_config
    fsdp_cfg = (
        fsdp_builder(1)
        if fsdp_builder is not None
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


def _assert_m3_model_state(spec: ModelConformanceSpec, xt_model: nn.Module) -> None:
    """M3 硬断言：真分布式 >=2 进程 + 真 FSDP2 分片 + train 模式（堵死未分片/eval 假绿）。"""
    assert dist.is_available() and dist.is_initialized() and dist.get_world_size() >= 2, (
        f"{spec.name}: M3 requires an initialized distributed process group with world_size >= 2"
    )
    assert isinstance(xt_model, FSDPModule) or any(isinstance(p, DTensor) for p in xt_model.parameters()), (
        f"{spec.name}: M3 requires a real FSDP2 sharded model (FSDPModule or DTensor parameters)"
    )
    assert xt_model.training is True, f"{spec.name}: M3 requires train() mode (eval() model rejected)"


def _hf_param_grads(hf_out: Mapping[str, Any], hf_twin_runner: Any) -> dict[str, torch.Tensor]:
    grads = _param_grad_map(hf_out.get("params"))
    if grads:
        return grads
    for attr in ("params", "named_parameters"):
        candidate = getattr(hf_twin_runner, attr, None)
        if candidate is not None:
            return _param_grad_map(candidate)
    return {}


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
            for local_name, load_spec in cast("CheckpointIO", tower.checkpoint_io).load_spec_mapping.items():
                full = prefix + local_name
                if full in named and len(load_spec.global_hf_keys) == 1:
                    raw_pairs.append((full, load_spec.global_hf_keys[0]))
    else:
        root._notify_weights_rematerialized()
        assert root.checkpoint_io is not None
        for local_name, load_spec in cast("CheckpointIO", root.checkpoint_io).load_spec_mapping.items():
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


def _resolve_hf_grad_key(hf_name: str, hf_grads: Mapping[str, torch.Tensor]) -> str | None:
    """在 HF 参数梯度表中解析对应键（兼容 named_parameters 多一层 model.

    包装或 safetensors 键命名）。
    """
    if hf_name in hf_grads:
        return hf_name
    stripped = hf_name.removeprefix("model.")
    if stripped in hf_grads:
        return stripped
    hits = [k for k in hf_grads if k.endswith("." + hf_name) or hf_name.endswith("." + k)]
    return hits[0] if len(hits) == 1 else None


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
    payload = cloudpickle.dumps(spec)
    hf_dir_str = str(hf_dir) if hf_dir is not None else None
    # bind(0) 关 socket 到子进程 TCPStore 监听存在 TOCTOU 窗口；仅 EADDRINUSE 换端口重试，其余异常立即上抛。
    for attempt in range(5):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.bind(("127.0.0.1", 0))
            port = int(sock.getsockname()[1])
        try:
            mp.spawn(
                _dist_worker_entry, args=(payload, gate, world_size, port, hf_dir_str), nprocs=world_size, join=True
            )
        except mp.ProcessRaisedException as exc:
            if attempt == 4 or not _is_eaddrinuse(exc):
                raise
        else:
            return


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


def _is_eaddrinuse(exc: BaseException) -> bool:
    msg = str(exc)
    return "EADDRINUSE" in msg or "address already in use" in msg.lower()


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
        gate_rtol, _ = _internal_gate_tols(spec, I_GATE_RTOL, I_GATE_ATOL)
        _assert_rel_l2_close(gathered, logits_ref, gate_rtol, "SP logits mismatch")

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
        _assert_rel_l2_close(grad_sum, ref_g, gate_rtol, f"SP grad mismatch on {name}")
        compared += 1
        ref_sq_norm += float(ref_g.double().square().sum().item())
    # 与 Domino/AC/EP/DP2EP 门禁一致：先证明参考全局梯度非零，拒绝 0 == 0 的假阳性通过。
    assert compared > 0 and ref_sq_norm > 0.0, (
        f"{spec.name}: SP gate produced no non-zero reference gradients (compared={compared})"
    )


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
        gate_rtol, _ = _internal_gate_tols(spec, I_GATE_RTOL, I_GATE_ATOL)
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
    """2-rank DP×EP parity: every rank feeds its own distinct sample through
    EP-sharded FSDP2.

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
        gate_rtol, _ = _internal_gate_tols(spec, I_GATE_RTOL, I_GATE_ATOL)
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
        cio = cast(CheckpointIO, owner.checkpoint_io)
        assert cio is not None
        for pname in pinned_names:
            load_spec = cio.load_spec_mapping.get(pname)
            hf_keys = load_spec.global_hf_keys if load_spec is not None else cio.to_hf_key_list(pname)
            pinned_hf_keys.update(hf_keys)
        for pname, _param in owner.named_parameters():
            if owner._clean_param_name(pname) in pinned_names:
                pinned_runtime_names.add(f"{prefix}.{pname}" if prefix else pname)
    return pinned_runtime_names, pinned_hf_keys


def _expected_hf_keys(tower: nn.Module) -> set[str]:
    assert isinstance(tower, BaseModel)
    tower._notify_weights_rematerialized()
    cio = cast(CheckpointIO, tower.checkpoint_io)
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


_DIST_GATE_WORKERS: dict[str, Callable[[Any, Path | None], None]] = {
    "sp": _sp_default_worker,
    "ep": _ep_default_worker,
    "dp2ep": _dp2ep_default_worker,
    "m3": _m3_default_worker,
}
