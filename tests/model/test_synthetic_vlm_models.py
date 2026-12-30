"""Tier 1 ``SyntheticModelConformanceSuite`` VLM/compose 合成模型冒烟与模型专属契约门禁测试。
- TestQwen3VLTextDenseConformance / TestQwen3VLTextMoEConformance / TestQwen3VLComposeConformance
  - test_deepstack_extra_cat_and_broadcast_roundtrip DeepStackExtra ContextExtra 协议、cat 合并与 2 进程 gloo 广播恢复
- TestGlm53ComposeConformance 继承合成门禁（Compose 三塔 I2 + language_only）
"""

from __future__ import annotations

import contextlib
import copy
import os
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

import pytest
import torch
import torch.distributed as dist
import torch.nn as nn
from model._synthetic_smoke_builders import (
    _CFG_BY_KEY,
    _HAS_CUDA,
    _MODEL_DEVICE,
    _REPO_ROOT,
    _align_loss_ctx,
    _build_model_for_spec,
    _build_model_from_cfg_fn,
    _cpu_kernel_shims,
    _export_ep_hf,
    _fill_deterministic,
    _fla_gdn_bwd_blocked,
    _forward_fn,
    _glm53_text_cfg,
    _gpt_oss_sp_cfg,
    _is_fla_guard_error,
    _make_compile_check,
    _make_text_builder,
    _q3vl_dense_cfg,
    _sample_pair,
    _scalar_loss,
    _text_sample,
    timedelta_s,
)
from torch.distributed.device_mesh import init_device_mesh

from xtuner._testing.synthetic_conformance import (
    SyntheticModelConformanceSpec,
    SyntheticModelConformanceSuite,
    default_dcp_roundtrip_check,
)
from xtuner.v1.config import FSDPConfig
from xtuner.v1.data_proto import ContextExtra, DeepStackExtra, ModalityId, SequenceContext
from xtuner.v1.model.core.runtime_compile import apply_activation_checkpointing, clean_checkpoint_fqn
from xtuner.v1.model.glm53 import Glm53BaseConfig, Glm53ProjectorConfig, Glm53VisionConfig
from xtuner.v1.model.qwen3_vl.config import Qwen3VLBaseConfig, Qwen3VLProjectorConfig, Qwen3VLVisionConfig
from xtuner.v1.train.sp_batch_broadcast import broadcast_batch


@pytest.fixture(autouse=True)
def _cpu_kernel_shims_fixture():
    # torch.histc(Long) 与浮点 repeats 的 Tensor.repeat_interleave 在 CPU 未实现，仅在 CPU 张量上补齐等价语义
    with _cpu_kernel_shims():
        yield


# fmt: off
def _q3vl_comp_cfg() -> Qwen3VLBaseConfig:
    return Qwen3VLBaseConfig(
        vision_config=Qwen3VLVisionConfig(depth=2, hidden_size=32, intermediate_size=64, num_attention_heads=2,
            deepstack_visual_indexes=[0, 1], patch_size=16, spatial_merge_size=2, attn_impl="eager_attention",
            fully_shard=False),
        projector_config=Qwen3VLProjectorConfig(vision_hidden_size=32, text_hidden_size=32, spatial_merge_size=2,
            deepstack_visual_indexes=[0, 1], fully_shard=False),
        text_config=_q3vl_dense_cfg(), freeze_vision=False, freeze_projector=False, image_token_id=60,
        video_token_id=61, vision_start_token_id=62, vision_end_token_id=63)


def _glm53_comp_cfg() -> Glm53BaseConfig:
    return Glm53BaseConfig(
        vision_config=Glm53VisionConfig(depth=2, hidden_size=32, num_heads=4, intermediate_size=64, patch_size=4,
            temporal_patch_size=2, spatial_merge_size=2, rms_norm_eps=1e-6, attn_impl="eager_attention",
            fully_shard=False),
        projector_config=Glm53ProjectorConfig(vision_hidden_size=32, out_hidden_size=32, spatial_merge_size=2,
            projection_intermediate_size=48, fully_shard=False),
        text_config=_glm53_text_cfg(vocab_size=200), image_token_id=190, video_token_id=191,
        video_start_token_id=192, video_end_token_id=193)
# fmt: on


def _comp_sample(
    model: Any, hi: int, pe: int, id_seed: int, label_seed: int, set_image_token: bool
) -> tuple[Any, Any]:
    dev = next(model.parameters()).device
    r, c = 4, 4
    grid = torch.tensor([[1, r, c]], dtype=torch.long)
    px = torch.randn(r * c, pe, dtype=torch.float32)
    ids = torch.randint(2, hi, (1, 12), generator=torch.Generator().manual_seed(id_seed)).to(dev)
    if set_image_token:
        ids[0, 4:8] = model.config.image_token_id
    ctx: Any = SequenceContext.from_input_ids((cast("torch.LongTensor", ids.cpu()),), device="cpu")
    ctx.position_ids = torch.arange(12).unsqueeze(0)
    ctx.pixel_values = px
    ctx.image_grid_thw = grid
    mm_type = torch.zeros(1, 12, dtype=torch.long)
    mm_type[0, 4:8] = int(ModalityId.IMAGE)
    ctx.mm_token_type_ids = mm_type
    ctx = ctx.to(dev)
    labels = torch.randint(2, hi, (1, 12), generator=torch.Generator().manual_seed(label_seed)).to(dev)
    lc = model.build_loss_ctx_batch([{"seq_ctx": ctx, "shifted_labels": labels}], sp_mesh=None)[0]
    return ctx, _align_loss_ctx(lc, dev)


def _q3vl_comp_sample(model: Any) -> tuple[Any, Any]:
    return _comp_sample(model, 50, 3 * 2 * 16 * 16, 12, 13, True)


def _glm53_comp_sample(model: Any) -> tuple[Any, Any]:
    return _comp_sample(model, 180, 3 * 2 * 4 * 4, 15, 16, False)


def _make_ac_check(cuda_only: bool) -> Callable[[SyntheticModelConformanceSpec], None]:
    def check(spec: SyntheticModelConformanceSpec) -> None:
        if cuda_only and not _HAS_CUDA:
            raise unittest.SkipTest(f"{spec.name}: CUDA-only kernel forward is not supported on CPU")

        model_eager: Any = _build_model_for_spec(spec, spec.seed)
        model_ac: Any = _build_model_for_spec(spec, spec.seed)
        model_ac.load_state_dict(copy.deepcopy(model_eager.state_dict()))

        layers_ac: Any = getattr(model_ac, "layers", None)
        if layers_ac is None:
            layers_ac = getattr(getattr(model_ac, "language_model", None), "layers", None)
        assert isinstance(layers_ac, (nn.ModuleDict, nn.ModuleList)) and len(layers_ac) > 0
        keys: list[Any] = (
            list(layers_ac.keys()) if isinstance(layers_ac, nn.ModuleDict) else list(range(len(layers_ac)))
        )
        for k in keys:
            layers_ac[k] = apply_activation_checkpointing(layers_ac[k], preserve_rng_state=True)

        seq_e, loss_e = _sample_pair(spec, model_eager, spec.seed + 31)
        seq_a, loss_a = _sample_pair(spec, model_ac, spec.seed + 31)
        try:
            out_e = spec.forward_fn(model_eager, seq_e, loss_e) if spec.forward_fn else model_eager(seq_e, loss_e)
            out_a = spec.forward_fn(model_ac, seq_a, loss_a) if spec.forward_fn else model_ac(seq_a, loss_a)
            loss_t_e, loss_t_a = _scalar_loss(out_e), _scalar_loss(out_a)
            loss_t_e.backward()
            loss_t_a.backward()
        except RuntimeError as exc:
            if _is_fla_guard_error(exc):
                raise unittest.SkipTest(
                    f"{spec.name}: external FLA guard on this Triton version: {str(exc)[:120]}"
                ) from exc
            raise
        torch.testing.assert_close(loss_t_a, loss_t_e, rtol=spec.ac_rtol, atol=spec.ac_atol)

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
            torch.testing.assert_close(pa.grad, pe.grad, rtol=spec.ac_rtol, atol=spec.ac_atol)
            compared += 1
            nonzero = nonzero or bool(pe.grad.abs().sum().item() > 0)
        assert compared > 0 and nonzero

    return check


def _make_domino_forward(cuda_only: bool) -> Callable[[Any, list[Any], list[Any]], Any]:
    def fwd(m: Any, seqs: list[Any], losses: list[Any]) -> Any:
        if cuda_only and not _HAS_CUDA:
            raise unittest.SkipTest("CUDA-only micro-batch forward is not supported on CPU")
        try:
            return m._micro_batch_forward(seqs, losses)
        except RuntimeError as exc:
            if _is_fla_guard_error(exc):
                raise unittest.SkipTest(f"external FLA guard on this Triton version: {str(exc)[:100]}") from exc
            raise

    return fwd


def _run_2gpu_subprocess(args: list[str], timeout: float = 240) -> None:
    if not _HAS_CUDA or torch.cuda.device_count() < 2:
        raise unittest.SkipTest(f"2-GPU gate requires >=2 CUDA devices, found {torch.cuda.device_count()}")
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        port = int(sock.getsockname()[1])
    script_path = str(Path(__file__).resolve())
    with tempfile.TemporaryDirectory() as tmp:
        env = {
            **os.environ,
            "PYTHONPATH": f"{_REPO_ROOT}:{_REPO_ROOT / 'tests'}:{os.environ.get('PYTHONPATH', '')}".rstrip(":"),
            "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES") or "0,1",
            "MASTER_PORT": str(port),
            "PYTHONDONTWRITEBYTECODE": "1",
            "XTUNER_HF_IMPL": "false",
            "XTUNER_DETERMINISTIC": "false",
        }
        procs: list[subprocess.Popen[str]] = []
        with contextlib.ExitStack() as stack:
            try:
                for rank in range(2):
                    out_f = stack.enter_context(open(Path(tmp) / f"rank_{rank}.out", "w"))
                    err_f = stack.enter_context(open(Path(tmp) / f"rank_{rank}.err", "w"))
                    procs.append(
                        subprocess.Popen(
                            [sys.executable, script_path, "--worker", *args, str(rank), str(port), tmp],
                            stdout=out_f,
                            stderr=err_f,
                            text=True,
                            env=env,
                        )
                    )
                deadline = time.monotonic() + timeout
                fail_deadline: float | None = None
                while True:
                    rcs = [p.poll() for p in procs]
                    now = time.monotonic()
                    if all(rc is not None for rc in rcs):
                        break
                    if fail_deadline is None and any(rc is not None and rc != 0 for rc in rcs):
                        fail_deadline = now + 5
                    if now >= deadline or (fail_deadline is not None and now >= fail_deadline):
                        break
                    time.sleep(0.2)
            finally:
                for p in procs:
                    if p.poll() is None:
                        p.terminate()
                for p in procs:
                    try:
                        p.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        p.kill()
                        p.wait()
        ok = (Path(tmp) / "ok").exists() and all(p.returncode == 0 for p in procs)
        if not ok:
            parts = []
            for r in range(2):
                out = (Path(tmp) / f"rank_{r}.out").read_text(errors="replace")
                err = (Path(tmp) / f"rank_{r}.err").read_text(errors="replace")
                parts.append(f"rank {r} rc={procs[r].returncode}:\n{out[-1000:]}\n{err[:2500]}\n{err[-1500:]}")
            raise AssertionError(f"Distributed worker {' '.join(args)} failed:\n" + "\n---\n".join(parts))


def _make_sp_check(sp_key: str) -> Callable[[SyntheticModelConformanceSpec], None]:
    def check(spec: SyntheticModelConformanceSpec) -> None:
        _run_2gpu_subprocess(["sp", sp_key], timeout=120)

    return check


def _make_ep_check(ep_key: str, cfg_fn: Callable[[], Any]) -> Callable[[SyntheticModelConformanceSpec], None]:
    def check(spec: SyntheticModelConformanceSpec) -> None:
        if not _HAS_CUDA or torch.cuda.device_count() < 2:
            raise unittest.SkipTest("EP=2 gate requires >=2 CUDA devices")
        with tempfile.TemporaryDirectory() as tmp:
            hf_dir = _export_ep_hf(cfg_fn(), Path(tmp))
            _run_2gpu_subprocess(["ep", ep_key, str(hf_dir)], timeout=150)

    return check


def _worker_sp(key: str, rank: int, port: int, work: Path) -> None:
    torch.cuda.set_device(rank)
    dist.init_process_group(
        "nccl", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=2, timeout=timedelta_s(120)
    )
    try:
        cfg = _gpt_oss_sp_cfg() if key == "gpt_oss_sink" else _CFG_BY_KEY[key]()
        torch.manual_seed(2026)
        m_ref: Any = _fill_deterministic(cfg.build()).to("cuda", torch.bfloat16).train()
        m_sp: Any = _fill_deterministic(cfg.build()).to("cuda", torch.bfloat16).train()
        m_sp.load_state_dict(m_ref.state_dict())

        ids = torch.randint(2, 58, (1, 24), generator=torch.Generator().manual_seed(5))
        ctx_cpu: Any = SequenceContext.from_input_ids((cast("torch.LongTensor", ids),), device="cpu")
        ctx_cpu.position_ids = torch.arange(24).unsqueeze(0)
        labels = torch.randint(2, 58, (1, 24), generator=torch.Generator().manual_seed(6))
        lc_ref = m_ref.build_loss_ctx_batch([{"seq_ctx": ctx_cpu, "shifted_labels": labels}], sp_mesh=None)[0]
        out_ref = m_ref(ctx_cpu.to("cuda"), lc_ref)
        out_ref.loss.backward()

        sp_mesh = init_device_mesh("cuda", (2,))
        lc_sp = m_sp.build_loss_ctx_batch([{"seq_ctx": ctx_cpu, "shifted_labels": labels}], sp_mesh=sp_mesh)[0]
        out_sp = m_sp(ctx_cpu.to("cuda").split(sp_mesh), lc_sp)
        out_sp.loss.backward()

        tpe = getattr(out_sp, "tokens_per_expert_global", None)
        wait_fn = getattr(tpe, "wait", None)
        if callable(wait_fn):
            wait_fn()
        dist.barrier()

        assert out_sp.loss is not None and out_ref.loss is not None
        torch.testing.assert_close(out_sp.loss.detach().float(), out_ref.loss.detach().float(), rtol=2e-2, atol=2e-2)
        for name, p_sp in m_sp.named_parameters():
            p_ref = dict(m_ref.named_parameters())[name]
            assert p_sp.grad is not None and p_ref.grad is not None, f"missing grad {name}"
            g_sp = p_sp.grad.detach().float().clone()
            dist.all_reduce(g_sp, op=dist.ReduceOp.SUM)
            g_ref_sum = p_ref.grad.detach().float().clone()
            dist.all_reduce(g_ref_sum, op=dist.ReduceOp.SUM)
            torch.testing.assert_close(g_sp / 2, g_ref_sum / 2, rtol=5e-2, atol=5e-2, msg=name)
        if key == "gpt_oss_sink":
            sinks_checked = False
            for name, p in m_sp.named_parameters():
                if name.endswith("self_attn.sinks"):
                    sinks_checked = True
                    ref_g = dict(m_ref.named_parameters())[name].grad
                    assert ref_g is not None and p.grad is not None
                    assert float(ref_g.norm()) > 0 and float(p.grad.norm()) > 0
            assert sinks_checked
        dist.barrier()
        if rank == 0:
            (work / "ok").write_text("ok")
    finally:
        dist.destroy_process_group()


def _worker_ep(key: str, hf_dir: str, rank: int, port: int, work: Path) -> None:
    from torch.distributed.tensor import DTensor

    torch.cuda.set_device(rank)
    dist.init_process_group(
        "nccl", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=2, timeout=timedelta_s(120)
    )
    try:
        base_cfg = _CFG_BY_KEY[key]()
        cfg_ref = base_cfg.model_copy(deep=True)
        cfg_ep = base_cfg.model_copy(update={"ep_size": 2, "dispatcher": None})
        torch.manual_seed(2026)
        m_ref: Any = cfg_ref.build().to("cuda", torch.bfloat16)
        m_ref.from_hf(hf_dir, strict=True)
        torch.manual_seed(2026)
        m_ep: Any = cfg_ep.build().to("cuda", torch.bfloat16)
        m_ep.fully_shard(FSDPConfig(ep_size=2, recompute_ratio=0.0, torch_compile=False))
        m_ep.from_hf(hf_dir, strict=True)
        m_ep.zero_grad(set_to_none=True)

        ids = torch.randint(2, 60, (1, 16), generator=torch.Generator().manual_seed(7))
        labels = torch.randint(2, 60, (1, 16), generator=torch.Generator().manual_seed(8))
        ctx_cpu: Any = SequenceContext.from_input_ids((cast("torch.LongTensor", ids),), device="cpu")
        ctx_cpu.position_ids = torch.arange(16).unsqueeze(0)
        lc_ref = m_ref.build_loss_ctx_batch([{"seq_ctx": ctx_cpu, "shifted_labels": labels}], sp_mesh=None)[0]
        out_ref = m_ref(ctx_cpu.to("cuda"), lc_ref)
        out_ref.loss.backward()
        lc_ep = m_ep.build_loss_ctx_batch([{"seq_ctx": ctx_cpu, "shifted_labels": labels}], sp_mesh=None)[0]
        out_ep = m_ep(ctx_cpu.to("cuda"), lc_ep)
        out_ep.loss.backward()
        m_ep.scale_and_reduce_grad()

        tpe = getattr(out_ep, "tokens_per_expert_global", None)
        wait_fn = getattr(tpe, "wait", None)
        if callable(wait_fn):
            wait_fn()
        dist.barrier()

        torch.testing.assert_close(out_ep.loss.detach().float(), out_ref.loss.detach().float(), rtol=3e-2, atol=3e-2)
        if out_ep.logits is not None and out_ref.logits is not None:
            torch.testing.assert_close(
                out_ep.logits.detach().float(), out_ref.logits.detach().float(), rtol=4e-2, atol=4e-2
            )
        # 校验至少一个路由专家参数分片还原梯度非零且有限
        expert_grad_checked = False
        for name, p in m_ep.named_parameters():
            if "experts." in name and "fused_w1w3" in name:
                g = p.grad.full_tensor() if isinstance(p.grad, DTensor) else p.grad
                assert g is not None and torch.isfinite(g.float()).all() and float(g.float().abs().sum()) > 0, name
                expert_grad_checked = True
        assert expert_grad_checked
        dist.barrier()
        if rank == 0:
            (work / "ok").write_text("ok")
    finally:
        dist.destroy_process_group()


def _compose_forward_fn(m: nn.Module, s: Any, l: Any) -> Any:
    # pixel_values 在 SequenceContext.to() 中刻意留 CPU；Compose 前向统一搬到参数所在设备
    dev = next(m.parameters()).device
    if isinstance(s, SequenceContext) and s.pixel_values is not None and s.pixel_values.device != dev:
        s = s.copy(pixel_values=s.pixel_values.to(dev))
    return m(s, l)


def _make_spec(
    *,
    key: str,
    name: str,
    supports_domino: bool = False,
    supports_sp: bool = False,
    supports_ep: bool = False,
    sp_key: str | None = None,
    ep_key: str | None = None,
    cuda_only_forward: bool = False,
    with_stream_patch: bool = False,
    sample_fn: Callable[[Any], tuple[Any, Any]] | None = None,
    forward_fn: Callable | None = None,
    full_default_cfg_on_gpu: bool = False,
    builder_override: Callable[[], nn.Module] | None = None,
    uses_gdn: bool = False,
) -> SyntheticModelConformanceSpec:
    domino_enabled = supports_domino and (not uses_gdn or not _fla_gdn_bwd_blocked())
    ep_enabled = supports_ep and (not uses_gdn or not _fla_gdn_bwd_blocked())
    builder = builder_override or _make_text_builder(key, with_stream_patch=with_stream_patch)
    ac_rtol = 2e-2 if _HAS_CUDA else 0.0
    ac_atol = 2e-2 if _HAS_CUDA else 0.0
    return SyntheticModelConformanceSpec(
        name=name,
        build_tiny_config=builder,
        build_sample_inputs=sample_fn or _text_sample(32 if key == "glm52" else 64),
        forward_fn=forward_fn or _forward_fn,
        domino_forward_fn=_make_domino_forward(cuda_only_forward) if supports_domino else None,
        domino_loss_scale=1.0,
        supports_hf_roundtrip=True,
        supports_rl_weight_sync=True,
        supports_domino=domino_enabled and (not cuda_only_forward or _HAS_CUDA),
        supports_ac_carry=True,
        ac_carry_check_fn=_make_ac_check(cuda_only_forward),
        supports_sp=supports_sp,
        sp_check_fn=_make_sp_check(sp_key) if sp_key else None,
        supports_ep=ep_enabled,
        ep_check_fn=_make_ep_check(ep_key, _CFG_BY_KEY[ep_key]) if ep_enabled and ep_key else None,
        supports_compile=True,
        compile_check_fn=_make_compile_check(cuda_only_forward, full_default_cfg_on_gpu),
        compile_fullgraph=True,
        supports_dcp_roundtrip=True,
        dcp_check_fn=default_dcp_roundtrip_check,
        device=_MODEL_DEVICE,
        rtol=3e-2 if _HAS_CUDA else 2e-3,
        atol=3e-2 if _HAS_CUDA else 1e-4,
        ac_rtol=ac_rtol,
        ac_atol=ac_atol,
        compile_rtol=3e-2 if _HAS_CUDA else 2e-3,
        compile_atol=3e-2 if _HAS_CUDA else 1e-4,
    )


def _q3vl_comp_builder() -> nn.Module:
    return _build_model_from_cfg_fn(_q3vl_comp_cfg, with_stream_patch=True)


def _glm53_comp_builder() -> nn.Module:
    return _build_model_from_cfg_fn(_glm53_comp_cfg, with_stream_patch=True)


def _run_gloo_broadcast_subprocess() -> None:
    # 以两个独立 CPU gloo 子进程测试 leader -> follower 的 DeepStackExtra 广播（不经对象 pickle 传 Tensor）
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        port = int(sock.getsockname()[1])
    with tempfile.TemporaryDirectory() as tmp:
        env = {
            **os.environ,
            "CUDA_VISIBLE_DEVICES": "",
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONPATH": f"{_REPO_ROOT}:{_REPO_ROOT / 'tests'}:{os.environ.get('PYTHONPATH', '')}".rstrip(":"),
        }
        procs = []
        with contextlib.ExitStack() as stack:
            try:
                for rank in range(2):
                    ef = stack.enter_context(open(Path(tmp) / f"err_{rank}.log", "w"))
                    procs.append(
                        subprocess.Popen(
                            [
                                sys.executable,
                                str(Path(__file__).resolve()),
                                "--worker",
                                "broadcast",
                                str(rank),
                                str(port),
                                tmp,
                            ],
                            stdout=ef,
                            stderr=ef,
                            env=env,
                        )
                    )
                deadline = time.monotonic() + 60
                while time.monotonic() < deadline and any(p.poll() is None for p in procs):
                    time.sleep(0.2)
            finally:
                for p in procs:
                    if p.poll() is None:
                        p.terminate()
                for p in procs:
                    p.wait(timeout=10)
        ok = (Path(tmp) / "ok").exists() and all(p.returncode == 0 for p in procs)
        assert ok, "\n".join((Path(tmp) / f"err_{r}.log").read_text()[-2000:] for r in range(2))


def _worker_gloo_broadcast(rank: int, port: int, work: Path) -> None:
    dist.init_process_group(
        "gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=2, timeout=timedelta_s(60)
    )
    try:
        ds = DeepStackExtra(
            [torch.arange(8, dtype=torch.float32).reshape(2, 4), torch.ones(2, 4)], torch.tensor([[True, False, True]])
        )
        ids: Any = torch.tensor([[1, 2, 3]]) if rank == 0 else None
        ctx: Any = (
            SequenceContext(
                input_ids=ids,
                cu_seq_lens_q=cast("torch.IntTensor", torch.tensor([0, 3], dtype=torch.int32)),
                cu_seq_lens_k=cast("torch.IntTensor", torch.tensor([0, 3], dtype=torch.int32)),
                max_length_q=3,
                max_length_k=3,
                extras={"deepstack": ds},
            )
            if rank == 0
            else None
        )
        batch, _, _ = broadcast_batch({"ctx": ctx}, dist.group.WORLD)
        if rank == 1:
            got = batch["ctx"].get_extra("deepstack", DeepStackExtra)
            assert isinstance(got, DeepStackExtra)
            assert len(got.visual_embeds) == 2 and torch.equal(got.visual_embeds[0], ds.visual_embeds[0])
            assert torch.equal(got.visual_pos_masks, ds.visual_pos_masks)
            (work / "ok").write_text("ok")
        dist.barrier()
    finally:
        dist.destroy_process_group()


class TestQwen3VLTextDenseConformance(SyntheticModelConformanceSuite):
    """Qwen3-VL Dense 文本模型：M1、I2、I4、I5 编译+SP、I6。"""

    SPEC = _make_spec(key="qwen3vl_dense", name="Qwen3VLTextDense", supports_sp=True, sp_key="qwen3vl_dense")


class TestQwen3VLTextMoEConformance(SyntheticModelConformanceSuite):
    """Qwen3-VL MoE 文本模型：M1、I2、I3 Domino、I4、I5 编译+SP+EP、I6。"""

    SPEC = _make_spec(
        key="qwen3vl_moe",
        name="Qwen3VLTextMoE",
        supports_domino=True,
        supports_sp=True,
        supports_ep=True,
        sp_key="qwen3vl_moe",
        ep_key="qwen3vl_moe",
    )


class TestQwen3VLComposeConformance(SyntheticModelConformanceSuite):
    """Qwen3-VL Compose：M1、I2 三塔+language_only、I4、I6 与 DeepStackExtra + SP 广播门禁。"""

    SPEC = _make_spec(
        key="qwen3vl_dense",
        name="Qwen3VLCompose",
        builder_override=_q3vl_comp_builder,
        sample_fn=_q3vl_comp_sample,
        forward_fn=_compose_forward_fn,
    )

    def test_deepstack_extra_cat_and_broadcast_roundtrip(self) -> None:
        # 验证 DeepStackExtra 实现 ContextExtra 协议、cat 合并以及 2 进程 gloo broadcast_batch 广播恢复
        e1 = DeepStackExtra([torch.ones(2, 4), torch.full((2, 4), 2.0)], torch.tensor([[True, False]]))
        e2 = DeepStackExtra([torch.full((2, 4), 3.0), torch.full((2, 4), 4.0)], torch.tensor([[False, True]]))
        assert isinstance(e1, ContextExtra)
        assert e1.is_visual is True
        ctxs = [
            SequenceContext.from_input_ids(
                (cast("torch.LongTensor", torch.ones(1, 2, dtype=torch.long)),), device="cpu"
            )
        ] * 2
        merged = DeepStackExtra.cat([e1, e2], ctxs)
        assert len(merged.visual_embeds) == 2 and merged.visual_embeds[0].shape == (4, 4)
        assert merged.visual_pos_masks.shape == (1, 4)

        restored_extra = DeepStackExtra.from_broadcast_payload(e1.to_broadcast_payload())
        assert all(torch.equal(a, b) for a, b in zip(restored_extra.visual_embeds, e1.visual_embeds))
        _run_gloo_broadcast_subprocess()


class TestGlm53ComposeConformance(SyntheticModelConformanceSuite):
    """GLM-5.3 Compose：M1、I2 三塔+language_only、I4 AC、I6 DCP。"""

    SPEC = _make_spec(
        key="glm53_text",
        name="Glm53Compose",
        builder_override=_glm53_comp_builder,
        sample_fn=_glm53_comp_sample,
        forward_fn=_compose_forward_fn,
    )


def _dispatch_worker() -> None:
    args = sys.argv[2:]
    mode = args[0]
    if mode == "sp":
        _worker_sp(args[1], int(args[-3]), int(args[-2]), Path(args[-1]))
    elif mode == "ep":
        _worker_ep(args[1], args[2], int(args[-3]), int(args[-2]), Path(args[-1]))
    elif mode == "broadcast":
        _worker_gloo_broadcast(int(args[-3]), int(args[-2]), Path(args[-1]))
    else:
        raise SystemExit(f"unknown worker mode {mode}")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--worker":
        _dispatch_worker()
    else:
        raise SystemExit("unexpected worker invocation")
