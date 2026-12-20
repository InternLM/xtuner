"""Opt-in, same-process NCP forward/backward compile warmup.

The independent real-pack dataset never touches the training loader. Optimizer, scheduler, hooks and trainer step
counters are not advanced. Kernel/graph caches stay alive. Cold warmup time is reported separately, not erased from run
cost.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import random
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any


if TYPE_CHECKING:
    from xtuner.v1.train.trainer import Trainer


def read_plan(path: str | Path) -> tuple[dict[str, Any], str]:
    """Read a warmup plan and verify its independent dataset manifest.

    Args:
        path (str | Path): Warmup plan JSON path.

    Returns:
        tuple[dict[str, Any], str]: Validated plan and its SHA256 digest.
    """
    path = Path(path)
    raw = path.read_bytes()
    plan = json.loads(raw)
    if plan.get("schema") != "ncp_compile_warmup_v1":
        raise ValueError("Unknown compile warmup plan")
    if not isinstance(plan.get("rows"), list) or not plan["rows"]:
        raise ValueError("Warmup needs explicit real source rows")
    if any(type(row) is not int or row < 0 for row in plan["rows"]):
        raise ValueError("Warmup rows must be nonnegative integers")
    repeats = plan.get("repetitions", 2)
    if type(repeats) is not int or not 2 <= repeats <= 4:
        raise ValueError("Warmup requires two to four complete replays")
    data = Path(plan["data"])
    if hashlib.sha256((data / "manifest.json").read_bytes()).hexdigest() != plan["manifest_sha256"]:
        raise ValueError("Warmup data manifest changed")
    return plan, hashlib.sha256(raw).hexdigest()


def run(trainer: Trainer) -> None:
    """Warm known forward/backward paths without advancing training state.

    Args:
        trainer (Trainer): Active trainer with clean gradients and its real mesh.
    """
    plan_path = os.environ.get("XTUNER_COMPILE_WARMUP_PLAN")
    if not plan_path:
        return
    try:
        plan, plan_sha = read_plan(plan_path)
    except (ValueError, OSError) as e:
        # Warmup is a pure optimization: a missing file or a plan whose
        # dataset manifest no longer matches must not kill the run.
        print(f"[XTuner] compile warmup skipped: {e}", flush=True)
        return
    import numpy as np
    import torch
    import torch.distributed as dist

    from xtuner.v1.datasets.ncp_packed import NCPPackedDataset, ncp_packed_collator

    model, engine = trainer._engine.model, trainer._engine
    if type(model).__name__ not in {"ConceptLMNCPDense9B", "FSDPConceptLMNCPDense9B"}:
        raise ValueError("Compile warmup is currently scoped to NCP Dense 9B")
    if trainer.sp_mesh.size() != plan["sp_size"]:
        raise ValueError("Warmup SP differs from the active training mesh")
    if any(p.grad is not None for p in model.parameters()):
        raise ValueError("Warmup must start at a clean gradient boundary")
    count = trainer.micro_batch_size
    if count < 1 or engine.intra_layer_micro_batch != 1:
        raise ValueError("Warmup needs positive real GAS and intra-layer MBS1")
    dataset = NCPPackedDataset(plan["data"], sequence_length=plan["sequence_length"])
    if any(row >= len(dataset) for row in plan["rows"]):
        raise ValueError("Warmup row outside independent dataset")
    # No optimizer/scheduler state_dict() tensor copies or parameter copies.
    scheduler_before = copy.deepcopy(trainer._lr_scheduler.state_dict())
    optimizer_keys = tuple(engine.optimizer.state.keys())
    lrs_before = [group["lr"] for group in engine.optimizer.param_groups]
    counters = (trainer.cur_step, trainer._cur_epoch, trainer._local_total_consumed_tokens)
    python_rng, numpy_rng = random.getstate(), np.random.get_state()
    torch_rng = torch.get_rng_state().clone()
    cuda_rng = torch.cuda.get_rng_state().clone()
    # NCP uses fixed YaRN here. Preserve existing buffers and RoPE bookkeeping;
    # leave compiler, FSDP lazy initialization and autotuner caches intact.
    buffer_state = [
        (module, name, value, value.detach().clone() if value is not None else None)
        for module in model.modules()
        for name, value in module._buffers.items()
    ]
    buffer_names = {id(module): set(module._buffers) for module in model.modules()}
    rope_state = [
        (module, module.max_seq_len_cached) for module in model.modules() if hasattr(module, "max_seq_len_cached")
    ]
    engine_count = getattr(engine, "_count", None)
    root = trainer.work_dir / "compile_warmup"
    root.mkdir(parents=True, exist_ok=True)
    path = root / f"warmup-rank{dist.get_rank():05d}.json"
    records: list[dict[str, Any]] = []
    started, completed = time.perf_counter(), False

    def progress() -> None:
        _write_receipt(
            path,
            {
                "schema": "ncp_compile_warmup_receipt_v1",
                "plan_sha256": plan_sha,
                "status": "RUNNING",
                "success": False,
                "elapsed_s": time.perf_counter() - started,
                "expected_passes": len(plan["rows"]) * plan.get("repetitions", 2),
                "records": records,
            },
        )

    progress()
    try:
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            for row in plan["rows"]:
                for replay in range(plan.get("repetitions", 2)):
                    raw = ncp_packed_collator(
                        [dataset[row] for _ in range(count)], pack_max_length=plan["sequence_length"]
                    )
                    inputs = type(trainer)._prepare_model_input(trainer, raw)
                    torch.cuda.synchronize()
                    begin = time.perf_counter()
                    info = engine.train_step(inputs)
                    torch.cuda.synchronize()
                    elapsed = time.perf_counter() - begin
                    if not math.isfinite(float(info["total_loss"])):
                        raise RuntimeError("Non-finite warmup loss")
                    records.append(
                        {
                            "row": row,
                            "replay": replay + 1,
                            "elapsed_s": elapsed,
                            "gas": engine.grad_accumulation_steps(len(inputs)),
                            "loss": float(info["total_loss"]),
                        }
                    )
                    engine.optimizer.zero_grad(set_to_none=True)
                    del inputs, raw, info
                    progress()
        completed = True
    finally:
        engine.optimizer.zero_grad(set_to_none=True)
        random.setstate(python_rng)
        np.random.set_state(numpy_rng)
        with torch.no_grad():
            for module in model.modules():
                for name in set(module._buffers) - buffer_names[id(module)]:
                    del module._buffers[name]
            for module, name, original, saved in buffer_state:
                module._buffers[name] = original
                if original is not None:
                    original.copy_(saved)
        for module, value in rope_state:
            module.max_seq_len_cached = value
        # Drop the restored snapshot clones before releasing unused CUDA
        # blocks; loop variables otherwise keep the last clone alive.
        buffer_state.clear()
        saved = None
        if engine_count is not None:
            engine._count = engine_count
        receipt: dict[str, Any] = {
            "schema": "ncp_compile_warmup_receipt_v1",
            "plan_sha256": plan_sha,
            "status": "PENDING_STATE_VERIFICATION" if completed else "FAILED",
            "success": False,
            "elapsed_s": time.perf_counter() - started,
            "records": records,
            "optimizer_step_called": False,
            "scheduler_step_called": False,
            "training_loader_iterated": False,
            "compiler_caches_reset": False,
            "buffer_values_restored": True,
        }
        _write_receipt(path, receipt)
    if trainer._lr_scheduler.state_dict() != scheduler_before:
        raise RuntimeError("Warmup changed scheduler state")
    if (
        tuple(engine.optimizer.state.keys()) != optimizer_keys
        or [g["lr"] for g in engine.optimizer.param_groups] != lrs_before
    ):
        raise RuntimeError("Warmup changed optimizer state")
    if (trainer.cur_step, trainer._cur_epoch, trainer._local_total_consumed_tokens) != counters:
        raise RuntimeError("Warmup advanced training counters")
    if any(p.grad is not None for p in model.parameters()):
        raise RuntimeError("Warmup left parameter gradients")
    numpy_after = np.random.get_state()
    if (
        random.getstate() != python_rng
        or not (
            numpy_after[0] == numpy_rng[0]
            and np.array_equal(numpy_after[1], numpy_rng[1])
            and numpy_after[2:] == numpy_rng[2:]
        )
        or not torch.equal(torch.get_rng_state(), torch_rng)
        or not torch.equal(torch.cuda.get_rng_state(), cuda_rng)
    ):
        raise RuntimeError("Warmup did not restore rank-local RNG state")
    if os.environ.get("XTUNER_COMPILE_WARMUP_GC_COLLECT", "0") == "1":
        # Release unreachable CUDA temporaries while retaining reusable allocator blocks.
        import gc

        torch.cuda.synchronize()
        before = torch.cuda.memory_stats()
        collect_started = time.perf_counter()
        collected = gc.collect()
        torch.cuda.synchronize()
        after = torch.cuda.memory_stats()
        receipt["python_gc"] = {
            "elapsed_s": time.perf_counter() - collect_started,
            "collected_objects": collected,
            "allocated_bytes_before": int(before.get("allocated_bytes.all.current", 0)),
            "allocated_bytes_after": int(after.get("allocated_bytes.all.current", 0)),
            "reserved_bytes_before": int(before.get("reserved_bytes.all.current", 0)),
            "reserved_bytes_after": int(after.get("reserved_bytes.all.current", 0)),
        }
    if os.environ.get("XTUNER_COMPILE_WARMUP_RELEASE_CUDA_CACHE", "0") == "1":
        # Free unused allocator blocks from the cross-profile warmup before
        # optimizer state is first allocated. This keeps Dynamo/Triton caches.
        torch.cuda.synchronize()
        before = torch.cuda.memory_stats()
        release_started = time.perf_counter()
        torch.cuda.empty_cache()
        after = torch.cuda.memory_stats()
        receipt["allocator_release"] = {
            "elapsed_s": time.perf_counter() - release_started,
            "allocated_bytes_before": int(before.get("allocated_bytes.all.current", 0)),
            "allocated_bytes_after": int(after.get("allocated_bytes.all.current", 0)),
            "reserved_bytes_before": int(before.get("reserved_bytes.all.current", 0)),
            "reserved_bytes_after": int(after.get("reserved_bytes.all.current", 0)),
            "compiler_caches_reset": False,
        }
    dist.barrier()
    receipt.update(
        status="WARMUP_SUCCEEDED",
        success=True,
        rng_verified=True,
        scheduler_verified=True,
        optimizer_keys_and_lrs_verified=True,
        trainer_counters_verified=True,
        gradients_cleared=True,
        elapsed_s=time.perf_counter() - started,
    )
    _write_receipt(path, receipt)


def _write_receipt(path: Path, receipt: dict[str, Any]) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(receipt, indent=2) + "\n")
    temporary.replace(path)
