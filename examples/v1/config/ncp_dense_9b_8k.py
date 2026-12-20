"""NCP Dense 9B 8K recipe (from-scratch pretraining or 8K SFT).

Data must be an NCP packed dataset (see ``xtuner.v1.datasets.ncp_pack``) with
``sequence_length=8192``. Each packed row may contain multiple documents; the
``ncp_packed_collator`` preserves their boundaries and loss mask. For 8K SFT,
pack pre-tokenized samples with ``ncp_pack.py`` (the packer masks cross-document
targets) and point ``DATA_PATH`` at the resulting directory.

Environment:
  DATA_PATH             packed dataset dir containing manifest.json (required)
  INIT_CHECKPOINT       optional HF checkpoint dir; omitted means from scratch
  TOKENIZER_PATH        tokenizer dir (defaults to INIT_CHECKPOINT)
  WORK_DIR              output directory (default work_dirs/ncp_dense_9b_8k)
  SP_SIZE               sequence parallel size, 1/2/4/8 (default 1)
  GLOBAL_BATCH_SIZE     packs per optimizer step (default 8)
  TOTAL_STEP            optimizer steps (default 100)
  LR / MIN_LR / WARMUP_STEPS / SEED / RECOMPUTE_RATIO / LOSS_CHUNK_SIZE
"""

import math
import os
from pathlib import Path

import torch

from xtuner.v1.config import FSDPConfig, LRConfig, MuonConfig
from xtuner.v1.datasets import PretrainTokenizeFunctionConfig
from xtuner.v1.datasets.config import DataloaderConfig, DatasetConfig
from xtuner.v1.loss import CELossConfig
from xtuner.v1.loss.conceptlm_loss import ConceptLMLossConfig
from xtuner.v1.model import ConceptLMNCPDense9BConfig
from xtuner.v1.train import TrainerConfig


def _env_bool(name: str, default: bool) -> bool:
    value = os.environ.get(name, str(default)).lower()
    if value not in {"1", "true", "yes", "on", "0", "false", "no", "off"}:
        raise ValueError(f"{name} must be a boolean")
    return value in {"1", "true", "yes", "on"}


SEQUENCE_LENGTH = 8192
SP_SIZE = int(os.environ.get("SP_SIZE", "1"))
if SP_SIZE not in (1, 2, 4, 8):
    raise ValueError("SP_SIZE must be one of 1, 2, 4, 8 for the 8K recipe")
GLOBAL_BATCH_SIZE = int(os.environ.get("GLOBAL_BATCH_SIZE", "8"))
TOTAL_STEP = int(os.environ.get("TOTAL_STEP", "100"))
SEED = int(os.environ.get("SEED", "42"))
MODEL_COMPILE = _env_bool("NCP_MODEL_COMPILE", True)
RESHARD_AFTER_FORWARD = _env_bool("RESHARD_AFTER_FORWARD", False)
NO_SYNC = _env_bool("GRADIENT_ACCUMULATION_NO_SYNC", True)
RECOMPUTE_RATIO = float(os.environ.get("RECOMPUTE_RATIO", "0.0"))
if not math.isfinite(RECOMPUTE_RATIO) or not 0.0 <= RECOMPUTE_RATIO <= 1.0:
    raise ValueError("RECOMPUTE_RATIO must be finite and in [0, 1]")

DATA_PATH = Path(os.environ["DATA_PATH"])
INIT_CHECKPOINT = os.environ.get("INIT_CHECKPOINT") or None
TOKENIZER_PATH = os.environ.get("TOKENIZER_PATH") or INIT_CHECKPOINT
if TOKENIZER_PATH is None:
    raise ValueError("Set INIT_CHECKPOINT or TOKENIZER_PATH for tokenizer loading")
WORK_DIR = Path(os.environ.get("WORK_DIR", "work_dirs/ncp_dense_9b_8k"))

lm_loss_cfg = CELossConfig(
    mode="chunk",
    chunk_size=int(os.environ.get("LOSS_CHUNK_SIZE", "512")),
    loss_reduction="token",
)
model_cfg = ConceptLMNCPDense9BConfig(
    compile_cfg=MODEL_COMPILE,
    concept_merge_mode="raw_logits",
    concept_hlm_learnable_target_norm=True,
    concept_loss_cfg=ConceptLMLossConfig(
        concept_chunk_size=4,
        commitment_cost=0.25,
        vq_weight=1.0,
        hlm_weight=1.0,
        norm_eps=1e-6,
    ),
    max_position_embeddings=SEQUENCE_LENGTH,
)
model_cfg.mudd_route_kernel = False
model_cfg.mudd_compile = False
model_cfg.mudd_route_scatter = False

dataset_config = [
    {
        "dataset": DatasetConfig(
            name="ncp-dense-9b-8k",
            anno_path=DATA_PATH,
            class_name="NCPPackedDataset",
            sequence_length=SEQUENCE_LENGTH,
            enable_sequential_sampler=True,
            disable_filter=True,
        ),
        "tokenize_fn": PretrainTokenizeFunctionConfig(add_eos_token=False, add_bos_token=False),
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
    round_up=True,
)

optim_cfg = MuonConfig(
    concept_muon=True,
    swap_optimizer=False,
    lr=float(os.environ.get("LR", "8e-4")),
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
    enable_all2all=_env_bool("MUON_ENABLE_ALL2ALL", False),
)

trainer = TrainerConfig(
    model_cfg=model_cfg,
    load_from=INIT_CHECKPOINT,
    tokenizer_path=TOKENIZER_PATH,
    dataloader_cfg=dataloader_cfg,
    optim_cfg=optim_cfg,
    lr_cfg=LRConfig(
        lr_type="linear",
        lr_min=float(os.environ.get("MIN_LR", "8e-5")),
        warmup_steps=int(os.environ.get("WARMUP_STEPS", "50")),
        warmup_ratio=0.0,
        decay_steps=TOTAL_STEP,
    ),
    loss_cfg=lm_loss_cfg,
    fsdp_cfg=FSDPConfig(
        tp_size=1,
        ep_size=1,
        cpu_offload=False,
        reshard_after_forward=RESHARD_AFTER_FORWARD,
        gradient_accumulation_no_sync=NO_SYNC,
        recompute_ratio=RECOMPUTE_RATIO,
        checkpoint_preserve_rng_state=False,
        torch_compile=MODEL_COMPILE,
        requires_grad=True,
        param_dtype=torch.bfloat16,
        reduce_dtype=torch.float32,
        fp32_lm_head=False,
    ),
    sp_size=SP_SIZE,
    global_batch_size=GLOBAL_BATCH_SIZE,
    micro_batch_size=int(os.environ.get("MICRO_BATCH_SIZE", "1")),
    intra_layer_micro_batch=1,
    total_step=TOTAL_STEP,
    auto_resume=_env_bool("AUTO_RESUME", False),
    checkpoint_interval=int(os.environ.get("CHECKPOINT_INTERVAL", "100")),
    checkpoint_maxkeep=1,
    hf_interval=(
        int(os.environ.get("HF_INTERVAL", str(TOTAL_STEP))) if INIT_CHECKPOINT is not None else None
    ),
    work_dir=WORK_DIR,
    log_dir=WORK_DIR / "logs",
    strict_load=INIT_CHECKPOINT is not None,
    profile_time=_env_bool("PROFILE_TIME", False),
    profile_memory=_env_bool("PROFILE_MEMORY", False),
    debug_skip_save=_env_bool("DEBUG_SKIP_SAVE", False),
    seed=SEED,
    grad_norm_dtype="float32",
)
