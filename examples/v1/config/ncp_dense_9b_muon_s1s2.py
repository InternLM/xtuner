"""Two-stage NCP Dense 9B Muon training with 64K/256K YaRN.

NCP_STAGE selects one stage; worker.sh runs the stages in order. Stage1 starts
from INIT_CHECKPOINT. Stage2 loads the completed Stage1 HF export with fresh
optimizer/LR states. Native resume within a stage restores its training states.

TOTAL_STEP fixes the stage LR horizon. PHASE_STEPS can stop a save/resume probe
earlier without changing that horizon. worker.sh supplies input paths/topology.
"""

import json
import os
import re
from pathlib import Path

import torch

from xtuner.v1.config import FSDPConfig, LRConfig, MuonConfig
from xtuner.v1.datasets import PretrainTokenizeFunctionConfig
from xtuner.v1.datasets.config import DataloaderConfig, DatasetConfig
from xtuner.v1.loss import CELossConfig
from xtuner.v1.loss.conceptlm_loss import ConceptLMLossConfig
from xtuner.v1.model import ConceptLMNCPDense9BConfig
from xtuner.v1.module.rope import RopeParametersConfig
from xtuner.v1.train import TrainerConfig
from xtuner.v1.train.trainer import HooksConfig

from examples.v1.scripts.ncp_dense_9b_longctx.training_guard import MuonAuditHook


def _launch_bool(name: str, default: bool) -> bool:
    value = os.environ.get(name, str(default)).lower()
    if value not in {"1", "true", "yes", "on", "0", "false", "no", "off"}:
        raise ValueError(f"{name} must be a boolean")
    return value in {"1", "true", "yes", "on"}


def _required_env(name: str) -> str:
    value = os.environ.get(name)
    if not value:
        raise ValueError(f"{name} must be set explicitly")
    return value


def _profile_steps() -> list[int] | None:
    value = os.environ.get("PROFILE_STEP", "").strip()
    return [int(item) for item in value.split(",") if item.strip()] if value else None



def _validate_training_output(work_dir: Path, backend: str, world_size: int) -> None:
    del world_size
    if backend == "local":
        if not work_dir.is_absolute() or ".." in work_dir.parts or work_dir == Path("/"):
            raise ValueError("Local training requires an absolute non-root output directory")


stage = int(os.environ["NCP_STAGE"])
if stage not in (1, 2):
    raise ValueError("NCP_STAGE must be 1 or 2")
sequence_length = 65_536 if stage == 1 else 262_144
if int(os.environ.get("SEQUENCE_LENGTH", str(sequence_length))) != sequence_length:
    raise ValueError("SEQUENCE_LENGTH conflicts with NCP_STAGE")
os.environ["SEQUENCE_LENGTH"] = str(sequence_length)
os.environ.setdefault("TOTAL_STEP", "4768" if stage == 1 else "1414")
os.environ.setdefault("SP_SIZE", "8" if stage == 1 else "16")

SEQUENCE_LENGTH = sequence_length
ORIGINAL_MAX_POSITION = 8_192
YARN_FACTOR = SEQUENCE_LENGTH / ORIGINAL_MAX_POSITION
SP_SIZE = int(os.environ["SP_SIZE"])
if SP_SIZE not in (8, 16, 32):
    raise ValueError(f"Unsupported SP_SIZE={SP_SIZE} for SEQUENCE_LENGTH={SEQUENCE_LENGTH}")

rope_parameters_cfg = RopeParametersConfig(
    rope_theta=10_000_000.0,
    rope_type="yarn",
    factor=YARN_FACTOR,
    original_max_position_embeddings=ORIGINAL_MAX_POSITION,
    beta_fast=float(os.environ.get("YARN_BETA_FAST", "32")),
    beta_slow=float(os.environ.get("YARN_BETA_SLOW", "1")),
    mscale=float(os.environ.get("YARN_MSCALE", "1")),
    mscale_all_dim=float(os.environ.get("YARN_MSCALE_ALL_DIM", "0")),
    truncate=True,
    partial_rotary_factor=0.25,
)

# The worker selects the stage initialization; checkpoint guards below validate it.
MODEL_PATH = Path(_required_env("NCP_MODEL_PATH"))
PACK_PATH = Path(_required_env("NCP_PACK_PATH"))
if SEQUENCE_LENGTH == 65_536 and not os.environ.get("NCP_PACK_PATH"):
    raise ValueError("64K requires an explicit NCP_PACK_PATH")
WORK_DIR = Path(_required_env("WORK_DIR"))

model_cfg = ConceptLMNCPDense9BConfig(
    compile_cfg=_launch_bool("NCP_MODEL_COMPILE", True),
    concept_merge_mode="raw_logits",
    concept_hlm_learnable_target_norm=True,
    concept_loss_cfg=ConceptLMLossConfig(
        concept_chunk_size=4,
        commitment_cost=0.25,
        vq_weight=1.0,
        hlm_weight=1.0,
        norm_eps=1e-6,
    ),
    rope_parameters_cfg=rope_parameters_cfg,
    max_position_embeddings=SEQUENCE_LENGTH,
)
model_cfg.mudd_route_kernel = False
model_cfg.mudd_compile = False
model_cfg.mudd_route_scatter = False

lm_loss_cfg = CELossConfig(
    mode="chunk",
    chunk_size=int(os.environ.get("LOSS_CHUNK_SIZE", "512")),
    loss_reduction="token",
)
dataset_config = [
    {
        "dataset": DatasetConfig(
            name=f"ncp-dense-9b-stage{stage}-{SEQUENCE_LENGTH // 1024}k-yarn{YARN_FACTOR:g}",
            anno_path=PACK_PATH,
            class_name="NCPPackedDataset",
            sequence_length=SEQUENCE_LENGTH,
            enable_sequential_sampler=True,
            disable_filter=True,
        ),
        "tokenize_fn": PretrainTokenizeFunctionConfig(
            add_eos_token=False,
            add_bos_token=False,
        ),
    }
]
dataloader_cfg = DataloaderConfig(
    dataset_config_list=dataset_config,
    collator="ncp_packed_collator",
    pack_level="none",
    pack_max_length=SEQUENCE_LENGTH,
    pack_to_max_length=True,
    group_by_length=False,
    dp_attention_balance=True,
    num_workers=int(os.environ.get("DATALOADER_WORKERS", "0")),
    pad_token_id=248_044,
    shuffle=os.environ.get("NCP_SHUFFLE", "false").lower() in {"1", "true", "yes"},
    round_up=stage == 2,
)

horizon = int(os.environ["TOTAL_STEP"])
phase_steps = int(os.environ.get("PHASE_STEPS", str(horizon)))
if not 0 < phase_steps <= horizon:
    raise ValueError("PHASE_STEPS must be within the fixed stage horizon")

world = int(os.environ.get("WORLD_SIZE", "64"))
global_batch_size = int(os.environ.get("GLOBAL_BATCH_SIZE", "64"))
if (
    world <= 0
    or SP_SIZE <= 0
    or global_batch_size <= 0
    or world % SP_SIZE
    or global_batch_size % (world // SP_SIZE)
):
    raise ValueError("WORLD_SIZE/SP_SIZE/GBS must give a positive integer gradient accumulation")
# Opt-in input packing is independent of MUDD's layer-list micro-batching.
# The default retains the original one-pack forward/backward path.
micro_batch = os.environ.get("MICRO_BATCH_SIZE", "1")
if not re.fullmatch(r"[1-9][0-9]*", micro_batch):
    raise ValueError("MICRO_BATCH_SIZE must be a positive integer")
packed_micro_batch_size = int(micro_batch)
packs_per_dp = global_batch_size // (world // SP_SIZE)
if packs_per_dp % packed_micro_batch_size:
    raise ValueError("MICRO_BATCH_SIZE must divide the number of packs per DP replica (GBS / DP)")
interval = int(os.environ.get("CHECKPOINT_INTERVAL", "1000" if stage == 1 else "200"))
if interval <= 0:
    raise ValueError("CHECKPOINT_INTERVAL must be positive")
performance_only = _launch_bool("PERF_ONLY", False)
hsdp_sharding_size_text = os.environ.get("HSDP_SHARDING_SIZE", "").strip()
hsdp_sharding_size = int(hsdp_sharding_size_text) if hsdp_sharding_size_text else None
optim_cfg = MuonConfig(
    concept_muon=True,
    swap_optimizer=False,
    lr=float(os.environ.get("LR", "6e-5")),
    weight_decay=0.1,
    momentum=0.95,
    nesterov=True,
    betas=(0.9, 0.95),
    eps=1e-8,
    adjust_lr="rms_norm",
    extra_scale_factor=0.2,
    max_grad_norm=1.0,
    clip_grad_mode="all",
    embedding_weight_decay=0.1,
    one_d_weight_decay=0.0,
    adamw_foreach=False,
    enable_all2all=_launch_bool("MUON_ENABLE_ALL2ALL", stage == 2),
)
trainer = TrainerConfig(
    model_cfg=model_cfg,
    load_from=MODEL_PATH,
    tokenizer_path=MODEL_PATH,
    dataloader_cfg=dataloader_cfg,
    optim_cfg=optim_cfg,
    lr_cfg=LRConfig(
        lr_type="linear",
        lr_min=float(os.environ.get("LR_MIN", "2e-5")),
        warmup_steps=int(os.environ.get("WARMUP_STEPS", "100")),
        warmup_ratio=0.0,
        decay_steps=horizon,
    ),
    loss_cfg=lm_loss_cfg,
    fsdp_cfg=FSDPConfig(
        tp_size=1,
        ep_size=1,
        hsdp_sharding_size=hsdp_sharding_size,
        cpu_offload=False,
        reshard_after_forward=_launch_bool("RESHARD_AFTER_FORWARD", stage != 2),
        gradient_accumulation_no_sync=_launch_bool("GRADIENT_ACCUMULATION_NO_SYNC", False),
        recompute_ratio=float(os.environ.get("RECOMPUTE_RATIO", "1.0")),
        checkpoint_preserve_rng_state=False,
        torch_compile=True,
        requires_grad=True,
        param_dtype=torch.bfloat16,
        reduce_dtype=torch.float32,
        fp32_lm_head=False,
    ),
    sp_size=SP_SIZE,
    global_batch_size=global_batch_size,
    micro_batch_size=packed_micro_batch_size,
    intra_layer_micro_batch=1,
    total_step=phase_steps,
    auto_resume=_launch_bool("AUTO_RESUME", not performance_only),
    checkpoint_interval=interval,
    checkpoint_maxkeep=1,
    hf_interval=int(os.environ.get("HF_INTERVAL", str(horizon))),
    work_dir=WORK_DIR,
    log_dir=WORK_DIR / "logs",
    strict_load=True,
    profile_memory=os.environ.get("PROFILE_MEMORY", "false").lower() in {"1", "true", "yes", "on"},
    profile_time=os.environ.get("PROFILE_TIME", "true").lower() in {"1", "true", "yes", "on"},
    profile_step=_profile_steps(),
    debug_skip_save=_launch_bool("DEBUG_SKIP_SAVE", performance_only),
    seed=42,
    hooks_config=(
        HooksConfig(after_train_step=MuonAuditHook())
        if _launch_bool("NCP_DENSE_9B_STRICT_GUARD", False)
        else HooksConfig()
    ),
)

_validate_training_output(Path(trainer.work_dir), os.environ.get("SUBMIT_BACKEND", "local"), world)

if not os.environ.get("MUON_CPU_PREFLIGHT"):
    path = Path(trainer.load_from)
    if stage == 1:
        expected_init = os.environ.get("INIT_CHECKPOINT") or os.environ["NCP_MODEL_PATH"]
        if path.resolve() != Path(expected_init).resolve():
            raise ValueError("Stage1 must start from the explicitly recorded initialization")
    elif os.environ.get("DIRECT_STAGE2", "0") != "1":
        parent = json.loads((path / "config.json").read_text())
        rope = parent.get("rope_parameters") or parent.get("rope_scaling")
        if parent.get("max_position_embeddings") != 65_536 or not rope or rope.get("factor") != 8:
            raise ValueError("Stage2 requires its completed 64K/YaRN8 Stage1 HF; direct Stage2 needs DIRECT_STAGE2=1")
