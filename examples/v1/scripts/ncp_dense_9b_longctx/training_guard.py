"""Validate training sources, optimizer assignments, and completed stage checkpoints."""

import argparse
import hashlib
import json
import math
import os
import re
import tempfile
import time
from itertools import product
from pathlib import Path
from typing import TYPE_CHECKING, Any


if TYPE_CHECKING:
    from torch.optim import Optimizer

    from xtuner.v1.engine.train_engine import TrainStepInfo
    from xtuner.v1.model.base import BaseModel
    from xtuner.v1.train.trainer import Trainer


def load_optimizer_contract(path: str | Path | None = None) -> dict[str, Any]:
    """Expand fixed parameter rules without consulting the live model.

    Args:
        path (str | Path | None): Contract override; defaults to the adjacent JSON.

    Returns:
        dict[str, Any]: Independent expected parameters, counts, and reference provenance.
    """
    contract = json.loads((Path(path) if path is not None else _optimizer_contract_path()).read_text(encoding="utf-8"))
    if contract.get("schema") != "ncp_dense_9b_optimizer_contract_v1":
        raise ValueError("Unknown optimizer parameter contract")
    parameters: dict[str, dict[str, Any]] = {}
    for rule in contract["parameter_rules"]:
        for domain in contract["instances"][rule["instances"]]:
            for values in product(*domain.values()):
                variables = dict(zip(domain, values, strict=True))
                row = {
                    **contract["defaults"],
                    **contract["policies"][rule["policy"]],
                    **{key: rule[key] for key in ("shape", "split_sizes", "adamw_range") if key in rule},
                    "name": rule["name"].format(**variables),
                    "hf_key": rule["hf_key"].format(**variables),
                    "numel": math.prod(rule["shape"]),
                }
                if isinstance(row["split_sizes"], dict):
                    row["split_sizes"] = row["split_sizes"]["pattern"] * row["split_sizes"]["repeat"]
                if row["hf_key"] in parameters:
                    raise ValueError(f"Duplicate optimizer contract parameter: {row['hf_key']}")
                parameters[row["hf_key"]] = row
    rows = sorted(parameters.values(), key=lambda row: row["hf_key"])
    counts = {
        "parameters": len(rows),
        "muon": sum(row["algorithm"] == "muon" for row in rows),
        "adamw": sum(row["algorithm"] == "adamw" for row in rows),
        "mixed_gdn_weights": sum(row["adamw_range"] is not None for row in rows),
    }
    if counts != contract["counts"]:
        raise ValueError("Optimizer contract rules do not match the recorded parameter counts")
    return {"parameters": rows, "counts": counts, "pretraining_reference": contract.get("pretraining_reference", "(not set)")}


class MuonAuditHook:
    """Check instantiated optimizer assignments and finite training losses."""

    def connect_trainer(self, trainer: "Trainer") -> None:
        """Validate the active recipe and optimizer before the first training step.

        Args:
            trainer (Trainer): Initialized trainer, including any resumed state.
        """
        import torch
        import torch.distributed as dist

        if os.environ.get("NCP_DENSE_9B_STRICT_GUARD", "0").lower() not in {"1", "true", "yes", "on"}:
            return
        if not os.environ.get("MUON_CPU_PREFLIGHT"):
            check(trainer.work_dir, recipe())
        rows = _optimizer_parameters(trainer._engine.model, trainer._engine.optimizer)
        contract = load_optimizer_contract()
        if rows != contract["parameters"]:
            raise ValueError("Runtime Muon/Adam assignment differs from the parameter contract")
        optimizer = trainer._engine.optimizer
        assert trainer._engine.optim_cfg.concept_muon
        assert optimizer._optim_state_dtype == torch.float32
        assert optimizer._newton_schulz_func.__name__ == "quintic_newton_schulz"
        assert optimizer._pre_orthogonalize_fn.__name__ == "ema_momentum"
        assert trainer._engine.optim_cfg.clip_grad_mode == "all"
        assert trainer._engine.optim_cfg.max_grad_norm == 1.0
        convolutions = [row for row in rows if row["hf_key"].endswith(".attention.conv1d.weight")]
        assert len(convolutions) == 24
        assert all(row["algorithm"] == "adamw" and row["weight_decay"] == 0.1 for row in convolutions)
        assert trainer._engine.model.concept_vq_pred_norm._type == "default"
        if dist.get_rank() == 0:
            directory = Path(trainer.work_dir)
            directory.mkdir(parents=True, exist_ok=True)
            receipt = {
                "passed": True,
                "optimizer_class": type(optimizer).__name__,
                "parameters": len(rows),
                "muon_parameters": contract["counts"]["muon"],
                "adam_parameters": contract["counts"]["adamw"],
                "contract_sha256": _sha256(_optimizer_contract_path()),
                "resumed_from_step": trainer.cur_step,
                "stage": int(os.environ["NCP_STAGE"]),
                "gdn_convolutions_AdamW": 24,
                "HLM_prediction_norm": "gamma",
                "optimizer_state_dtype": "float32",
            }
            (directory / f"optimizer-runtime-step{trainer.cur_step}.json").write_text(
                json.dumps(receipt, indent=2) + "\n", encoding="utf-8"
            )
            print("MUON_RUNTIME_GROUP_AUDIT", json.dumps(receipt), flush=True)

    def __call__(
        self, train_step_info: "TrainStepInfo", step: int, epoch: int, total_step: int, total_epoch: int
    ) -> None:
        import torch

        loss = train_step_info["logs_info"]["reduced_llm_loss"]
        assert torch.isfinite(torch.as_tensor(loss)).all(), "Nonfinite training loss"


def recipe() -> dict[str, Any]:
    """Return the effective training contract without temporary phase limits."""
    stage = int(os.environ["NCP_STAGE"])
    if stage not in (1, 2):
        raise ValueError("NCP_STAGE must be 1 or 2")
    nodes = int(os.environ.get("NNODES", os.environ.get("NODE_COUNT", "0")))
    nproc = int(os.environ.get("NPROC_PER_NODE", "8"))
    world = nodes * nproc
    sp = int(os.environ["SP_SIZE"])
    gbs = int(os.environ["GLOBAL_BATCH_SIZE"])
    sequence = int(os.environ["SEQUENCE_LENGTH"])
    if nodes <= 0 or sp <= 0 or gbs <= 0 or world % sp or gbs % (world // sp):
        raise ValueError("NNODES/SP_SIZE/GBS must define an integer gradient accumulation")
    raw_mbs = os.environ.get("MICRO_BATCH_SIZE", "1")
    if not re.fullmatch(r"[1-9][0-9]*", raw_mbs):
        raise ValueError("MICRO_BATCH_SIZE must be a positive integer")
    mbs = int(raw_mbs)
    if (gbs // (world // sp)) % mbs:
        raise ValueError("MICRO_BATCH_SIZE must divide packs per DP replica (GBS / DP)")
    if sequence != (65536 if stage == 1 else 262144):
        raise ValueError("NCP_STAGE and SEQUENCE_LENGTH disagree")
    if "WORLD_SIZE" in os.environ and int(os.environ["WORLD_SIZE"]) != world:
        raise ValueError("WORLD_SIZE differs from NNODES * 8")
    shard = int(os.environ.get("HSDP_SHARDING_SIZE") or world)
    if shard <= 0 or world % shard:
        raise ValueError("HSDP_SHARDING_SIZE must divide WORLD_SIZE")
    horizon = int(os.environ["TOTAL_STEP"])
    if horizon <= 0:
        raise ValueError("TOTAL_STEP must be positive")
    return {
        "format": "ncp-concept-muon-two-stage-v1",
        **({"performance_only": True} if os.environ.get("PERF_ONLY") == "1" else {}),
        "world_size": world,
        "stage": stage,
        "sequence_length": sequence,
        "sp_size": sp,
        "fsdp_shard_size": shard,
        "fsdp_replica_size": world // shard,
        "gbs": gbs,
        "mbs": mbs,
        "optimizer": "ConceptMuon",
        "optimizer_offload": False,
        "muon_enable_all2all": os.environ.get("MUON_ENABLE_ALL2ALL", "true" if stage == 2 else "false").lower() in {"1", "true", "yes", "on"},
        "lr_peak": 6e-5,
        "lr_type": "linear",
        "lr_min": 2e-5,
        "warmup_steps": 100,
        "horizon": horizon,
        "no_sync": os.environ.get("GRADIENT_ACCUMULATION_NO_SYNC", "false").lower() in {"1", "true", "yes", "on"},
        "recompute_ratio": float(os.environ.get("RECOMPUTE_RATIO", "1.0")),
        "compile": os.environ.get("NCP_MODEL_COMPILE", "true").lower() in {"1", "true", "yes", "on"},
        "profile": os.environ.get("NCP_OPT_PROFILE", "infra"),
        "kernel_cache_profile": {
            "gdn_l2norm_stable_bucket": os.environ.get("XTUNER_GDN_L2NORM_STABLE_BUCKET", "1").strip().lower() not in {"0", "false", "no", "off"},
            "mudd_source_scale_dynamic_rows": os.environ.get("XTUNER_MUDD_SOURCE_SCALE_DYNAMIC_ROWS", "1").strip().lower() not in {"0", "false", "no", "off"},
            "fla_cache_mode": os.environ.get("FLA_CACHE_MODE", "disabled"),
            "ncp_dense_9b_dynamic_sequence": os.environ.get("XTUNER_NCP_DENSE_9B_DYNAMIC_SEQUENCE", "0").strip().lower() not in {"0", "false", "no", "off"},
            "compile_warmup_gc_collect": os.environ.get("XTUNER_COMPILE_WARMUP_GC_COLLECT", "0") == "1",
            "compile_warmup_release_cuda_cache": os.environ.get("XTUNER_COMPILE_WARMUP_RELEASE_CUDA_CACHE", "0") == "1",
            "compile_warmup_plan_sha256": _sha256(Path(os.environ["XTUNER_COMPILE_WARMUP_PLAN"])) if os.environ.get("XTUNER_COMPILE_WARMUP_PLAN") else None,

        },
        "reshard_after_forward": os.environ.get("RESHARD_AFTER_FORWARD", "false" if stage == 2 else "true").lower() in {"1", "true", "yes", "on"},
        "loss_chunk_size": int(os.environ.get("LOSS_CHUNK_SIZE", "512")),
        "yarn_beta_fast": float(os.environ.get("YARN_BETA_FAST", "32")),
        "yarn_beta_slow": float(os.environ.get("YARN_BETA_SLOW", "1")),
        "yarn_mscale": float(os.environ.get("YARN_MSCALE", "1")),
        "yarn_mscale_all_dim": float(os.environ.get("YARN_MSCALE_ALL_DIM", "0")),
        "dp_attention_balance": True,
        "round_up": stage == 2,
        "seed": 42,
        "data": str(Path(os.environ["NCP_PACK_PATH"]).resolve()),
        "shuffle": os.environ.get("NCP_SHUFFLE", "false").lower() in {"1", "true", "yes"},
        "initial_weights": str(Path(os.environ["NCP_MODEL_PATH"]).resolve()),
        "source_sha256": os.environ.get("SOURCE_SHA256") or verify_source(),
    }


def check(directory: str | Path, expected: dict[str, Any]) -> None:
    """Read and validate a contract already published by the worker."""
    root = Path(directory)
    stamp = root / "LONGCTX_RECIPE.json"
    if not stamp.is_file():
        if (root / ".xtuner").exists():
            raise ValueError("Existing native training state has no recipe stamp; legacy resume is refused")
        raise FileNotFoundError("Worker must publish LONGCTX_RECIPE.json before initializing Trainer")
    recorded = json.loads(stamp.read_text(encoding="utf-8"))
    if recorded != expected:
        changed = sorted(key for key in recorded.keys() | expected.keys() if recorded.get(key) != expected.get(key))
        raise ValueError(
            "Native resume recipe changed (" + ", ".join(changed)
            + "); use the same scale and recipe, or a new output directory with explicit HF initialization"
        )


def verify_source() -> str:
    """Verify a frozen manifest, or fingerprint the training sources in place."""
    source = Path(os.environ["CODE_DIR"]).resolve()
    manifest = source / "SOURCE_MANIFEST.json"
    if manifest.is_file():
        payload = manifest.read_bytes()
        entries = json.loads(payload)
        if not isinstance(entries, dict) or not entries:
            raise ValueError("SOURCE_MANIFEST.json must contain a nonempty file/hash mapping")
        for name, expected in entries.items():
            path = (source / name).resolve()
            if not path.is_relative_to(source) or not path.is_file():
                raise ValueError(f"Missing or invalid frozen source path: {name}")
            if _sha256(path) != expected:
                raise ValueError(f"Frozen training source changed: {name}")
        digest = hashlib.sha256(payload).hexdigest()
    else:
        if os.environ.get("NCP_DENSE_9B_IGNORE_SOURCE_HASH", "0").lower() in {"1", "true", "yes", "on"}:
            return "unpinned"
        paths: set[Path] = set()
        tracked = (
            "xtuner/v1/model/dense/conceptlm_ncp_dense_9b.py",
            "xtuner/v1/model/dense/ncp_dense_9b_text.py",
            "xtuner/v1/model/ncp_dense_9b_hf_export.py",
            "xtuner/v1/module/concept/ncp_dense_9b",
            "xtuner/v1/module/attention/concept_ncp_dense_9b.py",
            "xtuner/v1/module/rms_norm/concept_ncp_dense_9b.py",
            "xtuner/v1/ops/rms_norm/native_backward.py",
            "xtuner/v1/ops/mudd",
            "xtuner/v1/ops/gated_deltanet",
            "xtuner/v1/optim/concept_ncp_dense_9b_muon.py",
            "xtuner/v1/datasets/ncp_packed.py",
            "xtuner/v1/datasets/collator.py",
            "xtuner/v1/train/trainer.py",
            "xtuner/v1/train/compile_warmup.py",
            "examples/v1/config/ncp_dense_9b_muon_s1s2.py",
            "examples/v1/scripts/ncp_dense_9b_longctx",
        )
        for relative in tracked:
            target = source / relative
            if target.is_file():
                paths.add(target)
            elif target.is_dir():
                paths.update(
                    path for path in target.rglob("*")
                    if path.is_file() and "__pycache__" not in path.parts and path.suffix not in {".pyc", ".pyo"}
                )
        if not paths:
            raise ValueError(f"No training sources found under {source}")
        entries = {path.relative_to(source).as_posix(): _sha256(path) for path in sorted(paths)}
        digest = hashlib.sha256(json.dumps(entries, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    expected = os.environ.get("SOURCE_SHA256")
    if expected and digest != expected:
        raise ValueError("Training source fingerprint differs from SOURCE_SHA256")
    return digest


def prepare(directory: str | Path, expected: dict[str, Any], timeout: float = 60.0) -> None:
    """Publish once on node zero; wait for the complete stamp on other nodes."""
    root = Path(directory)
    stamp = root / "LONGCTX_RECIPE.json"
    if stamp.exists():
        check(root, expected)
        return
    if (root / ".xtuner").exists():
        raise ValueError("Existing native training state has no recipe stamp; legacy resume is refused")
    node_rank = int(os.environ.get("NODE_RANK", os.environ.get("REPLICA_IDX", "0")))
    if node_rank == 0:
        root.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(expected, indent=2, sort_keys=True) + "\n"
        temporary: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w", encoding="utf-8", dir=root, prefix=".recipe-", delete=False
            ) as stream:
                temporary = Path(stream.name)
                stream.write(payload)
                stream.flush()
                os.fsync(stream.fileno())
            try:
                os.link(temporary, stamp)
            except FileExistsError:
                # Another invocation published first; compare rather than overwrite.
                pass
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
    else:
        deadline = time.monotonic() + timeout
        while not stamp.exists():
            if time.monotonic() >= deadline:
                raise TimeoutError("Timed out waiting for node zero to publish LONGCTX_RECIPE.json")
            time.sleep(min(0.2, max(0.0, deadline - time.monotonic())))
    check(root, expected)


def _optimizer_contract_path() -> Path:
    return Path(os.environ.get("MUON_GROUP_CONTRACT") or Path(__file__).with_name("optimizer_group_contract.json"))


def _optimizer_parameters(model: "BaseModel", optimizer: "Optimizer") -> list[dict[str, Any]]:
    assert type(optimizer).__name__ == "ConceptMuon", type(optimizer).__name__
    groups = {id(parameter): group for group in optimizer.param_groups for parameter in group["params"]}
    metadata = model.get_muon_metadata()
    split, gates = metadata["split_sizes"], metadata["adamw_ranges"]
    rows = []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        name = model._clean_param_name(name)
        group = groups[id(parameter)]
        rows.append(
            {
                "name": name,
                "hf_key": model.to_hf_key_list(name)[0],
                "shape": list(parameter.shape),
                "numel": parameter.numel(),
                "algorithm": group["algorithm"],
                "weight_decay": float(group["weight_decay"]),
                "clip_grad": bool(group["clip_grad"]),
                "split_sizes": list(split[parameter]) if parameter in split else None,
                "adamw_range": list(gates[parameter]) if parameter in gates else None,
            }
        )
    return sorted(rows, key=lambda row: row["hf_key"])


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def current_step(root: str | Path) -> int:
    """Return the step that Trainer can actually restore, ignoring newer HF/log progress."""
    exp = _latest_exp(Path(root))
    if exp is None:
        return 0
    candidates = [Path(exp[name][-1]) for name in ("checkpoint_list", "snap_checkpoint_list") if exp.get(name)]
    if not candidates:
        return 0
    latest = max(candidates, key=lambda path: int(path.name.rsplit("-", 1)[-1]))
    return _check_native(latest)


def verify(root: str | Path, target: int) -> Path:
    """Require a saved native checkpoint and complete HF export at the requested phase end."""
    root = Path(root)
    if target <= 0 or target != int(os.environ["PHASE_STEPS"]):
        raise ValueError("Target must equal the positive PHASE_STEPS completion target")
    if current_step(root) < target:
        raise ValueError(f"Stage has not reached a recoverable checkpoint at step {target}")
    exp = _latest_exp(root)
    if exp is None:
        raise ValueError("Stage has no published experiment metadata")
    checkpoint = Path(exp["exp_dir"]) / "checkpoints" / f"ckpt-step-{target}"
    if _check_native(checkpoint) != target:
        raise ValueError(f"Native checkpoint train_state.cur_step does not equal {target}")
    hf = Path(exp["exp_dir"]) / f"hf-{target}"
    _check_hf(hf)
    return hf


def _latest_exp(root: Path) -> dict[str, Any] | None:
    meta = root / ".xtuner"
    if not meta.is_file():
        return None
    exps = json.loads(meta.read_text(encoding="utf-8")).get("exps", [])
    return exps[-1] if exps else None


def _require_file(path: Path) -> None:
    if not path.is_file() or path.stat().st_size == 0:
        raise ValueError(f"Missing or empty checkpoint file: {path}")


def _check_native(checkpoint: Path) -> int:
    for name in ("weights/.metadata", "trainer_config.json", "train_state.json", "dataloader", "lr_scheduler"):
        _require_file(checkpoint / name)
    shards = list((checkpoint / "weights").glob("*.distcp"))
    if not shards:
        raise ValueError(f"No native DCP weight shards in {checkpoint}")
    for path in shards:
        _require_file(path)
    state = json.loads((checkpoint / "train_state.json").read_text(encoding="utf-8"))
    step = state.get("cur_step")
    if not isinstance(step, int) or step < 0:
        raise ValueError(f"Invalid native checkpoint step in {checkpoint}")
    if step != int(checkpoint.name.rsplit("-", 1)[-1]):
        raise ValueError(f"Native checkpoint name and train_state.cur_step disagree: {checkpoint}")
    return step


def _check_hf(hf: Path) -> None:
    for name in ("model.safetensors.index.json", "config.json", "tokenizer_config.json", "modeling_ncp_dense_9b_v2.py"):
        _require_file(hf / name)
    index = json.loads((hf / "model.safetensors.index.json").read_text(encoding="utf-8"))
    weights = index.get("weight_map")
    if not isinstance(weights, dict) or not weights:
        raise ValueError(f"Invalid HF weight map in {hf}")
    expected = {row["hf_key"] for row in load_optimizer_contract()["parameters"]}
    if set(weights) != expected:
        raise ValueError("HF weight keys differ from the model/optimizer parameter contract")
    for name in set(weights.values()):
        path = (hf / name).resolve()
        if not path.is_relative_to(hf.resolve()):
            raise ValueError(f"HF weight map escapes its export directory: {name}")
        _require_file(path)
    stage = int(os.environ["NCP_STAGE"])
    if stage not in (1, 2):
        raise ValueError("NCP_STAGE must be 1 or 2")
    sequence, factor = (65536, 8) if stage == 1 else (262144, 32)
    config = json.loads((hf / "config.json").read_text(encoding="utf-8"))
    rope = config.get("rope_parameters") or config.get("rope_scaling") or {}
    if config.get("max_position_embeddings") != sequence or rope.get("factor") != factor:
        raise ValueError(f"HF export does not match Stage{stage} sequence length and YaRN factor")
    tokenizer = json.loads((hf / "tokenizer_config.json").read_text(encoding="utf-8"))
    if tokenizer.get("model_max_length") != sequence:
        raise ValueError("HF tokenizer model_max_length differs from the completed stage")
    if "NCP_YARN_EXPORT_V1" not in (hf / "modeling_ncp_dense_9b_v2.py").read_text(encoding="utf-8"):
        raise ValueError("HF export is missing the effective YaRN implementation")


def make_warmup_plan(
    data_dir: str | Path,
    output: str | Path,
    *,
    sequence_length: int,
    sp_size: int,
    rows: list[int] | None = None,
    repetitions: int = 2,
) -> dict[str, Any]:
    """Create a compile-warmup plan bound to a packed dataset manifest."""
    data = Path(data_dir).resolve()
    manifest_path = data / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Packed dataset manifest not found: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if int(manifest.get("sequence_length", -1)) != int(sequence_length):
        raise ValueError(
            f"Manifest sequence_length={manifest.get('sequence_length')} does not match {sequence_length}"
        )
    manifest_rows = int(manifest.get("rows", 0))
    if manifest_rows <= 0:
        raise ValueError(f"Packed dataset has no rows: {manifest_path}")
    rows = [0] if rows is None else list(rows)
    if not rows or any(int(row) < 0 or int(row) >= manifest_rows for row in rows):
        raise ValueError(f"Warmup rows must be within [0, {manifest_rows})")
    if not 2 <= int(repetitions) <= 4:
        raise ValueError("Warmup requires two to four complete replays")
    digest = _sha256(manifest_path)
    plan = {
        "schema": "ncp_compile_warmup_v1",
        "data": str(data),
        "manifest_sha256": digest,
        "rows": [int(row) for row in rows],
        "repetitions": int(repetitions),
        "sequence_length": int(sequence_length),
        "sp_size": int(sp_size),
    }
    out = Path(output)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    tmp.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, out)
    return plan


def main() -> None:
    """Run source, recipe, or checkpoint validation for the worker."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("source-sha", help="Print the verified training source fingerprint")
    commands.add_parser("prepare", help="Publish or validate the effective recipe")
    commands.add_parser("current-step", help="Print the recoverable native checkpoint step")
    verify_parser = commands.add_parser("verify", help="Validate a phase end and print its HF export path")
    verify_parser.add_argument("step", type=int)
    plan_parser = commands.add_parser("make-warmup-plan", help="Create a compile-warmup plan for a packed dataset")
    plan_parser.add_argument("--data", required=True, type=Path)
    plan_parser.add_argument("--output", required=True, type=Path)
    plan_parser.add_argument("--sequence-length", required=True, type=int)
    plan_parser.add_argument("--sp-size", required=True, type=int)
    plan_parser.add_argument("--rows", default="0")
    plan_parser.add_argument("--repetitions", type=int, default=2)
    args = parser.parse_args()
    if args.command in {"source-sha", "prepare"}:
        digest = verify_source()
        if args.command == "source-sha":
            print(digest)
        else:
            os.environ["SOURCE_SHA256"] = digest
            prepare(os.environ["WORK_DIR"], recipe())
    elif args.command == "current-step":
        print(current_step(os.environ["WORK_DIR"]))
    elif args.command == "make-warmup-plan":
        rows = [int(item) for item in args.rows.split(",") if item.strip()]
        make_warmup_plan(
            args.data,
            args.output,
            sequence_length=args.sequence_length,
            sp_size=args.sp_size,
            rows=rows,
            repetitions=args.repetitions,
        )
    else:
        print(verify(os.environ["WORK_DIR"], args.step))


if __name__ == "__main__":
    main()
