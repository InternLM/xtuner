"""Supervised fine-tuning of the DeepSeek-V4.1-Flash text backbone.

The configuration is read from the released ``config.json`` (the pinned transformers has no
``deepseek_v41``), and the FP8 and FP4 weights of the checkpoint are decoded while they are loaded.
By default only the text backbone is trained. Set ``ENABLE_MTP=1`` to also train the native
DSpark drafter, and ``FREEZE_BACKBONE=1`` to train just the drafter. ``MTP_NUM_ANCHORS`` sets
the number of anchor positions sampled per row. The vision tower and aligner are omitted.

Optionally set ``MTP_TOKENS_PER_ANCHOR=1024`` to allocate one anchor per 1024 eligible
positions, rounded up per packed row. Each document with eligible positions gets one
anchor first, subject to the ``MTP_NUM_ANCHORS`` cap. Unused slots stay masked.
Optionally set ``MTP_PRIORITIZE_SPANS=1`` to cover documents first, then distinct
supervised spans within the same budget. Leave both options unset for uniform
sampling. Keep the settings unchanged when resuming.

``MTP_ANCHOR_MODE=dynamic`` samples each packed row from ``MTP_ANCHOR_SEED`` (default 101) plus
its zero-based position in the training stream. Keep the seed, global batch size and input order
on resume. ``MTP_ANCHOR_MODE=fixed`` replays the base seed on every row for alignment and is the
default with ``REFERENCE_NUMERICS=1``.

With length-bucket packing support, set ``PACK_LENGTH_BUCKETS=16384,32768`` to group samples
up to 16K separately from longer samples. The largest bucket sets both length limits. Each global
batch uses one width. By default an incomplete batch repeats rows from its own bucket. Resume
with the same bucket boundaries and packing settings.

With the structured SFT renderer, thinking defaults to ``reasoning_effort="max"`` (100).
Pass ``"high"`` (75) for the original release default. Plain chat stays in chat mode.

``EP_SIZE`` splits the routed experts over that many GPUs; eight is what one node needs for the
release. ``SP_SIZE`` splits every packed row over that many GPUs (sequence parallelism): a GPU runs
the layers on its stretch of the row, and the window K/V and the main K/V that the stretches share
are gathered over the GPUs. The global batch size counts the rows the GPUs hold at once, the world
size over ``SP_SIZE``. The sparse attention runs in the torch implementation; ``SPARSE_ATTN_BACKEND``
selects it. ``OPTIMIZER`` selects ``adamw`` (the default) or ``muon``.

``FREEZE_ENGRAM_TABLES`` (1 by default) leaves the two Engram tables out of training: trained, a
table keeps float32 master weights and two moments on every rank, which does not fit a node; frozen,
it is stored in the dtype of the forward. Set it to 0 to train them.

HF exports are off by default. Use ``CHECKPOINT_INTERVAL`` for periodic DCP checkpoints or
``SNAPSHOT_INTERVAL`` for rolling snapshots.
Set ``HF_INTERVAL`` to a positive number to export weights to a shared filesystem. Each rank
writes its own Engram rows. A full release table takes about 183 GiB of disk in BF16.
Use ``RESUME_FROM`` for a DCP checkpoint or ``AUTO_RESUME=1`` for the latest training state in
``WORK_DIR``. Keep the source weights for frozen parameters. HF exports omit optimizer state.

``FP32_LM_HEAD`` and ``REDUCE_DTYPE`` open the arithmetic of
the runs aligned with AutoModel, a float32 head and float32 reductions; both are off by default.

What is not validated for this model is refused by the model's configuration rather than run another
way: ``torch.compile`` and FP8 training. The release has 748 billion parameters and does not fit a
node; this configuration was exercised on a crop of its first four layers
(``ci/config/deepseek_v41_flash_4layers.py``), which is also how to run it on one node.

Required environment: ``DEEPSEEK_V41_MODEL_PATH`` and ``ALPACA_PATH``.

Packed rows are aligned to the compression groups inside the model, so any pack length works.
"""

import os
from pathlib import Path
from typing import Literal, cast

import torch

from xtuner.v1.config import AdamWConfig, FSDPConfig, LRConfig, MuonConfig
from xtuner.v1.datasets import OpenaiTokenizeFunctionConfig
from xtuner.v1.datasets.config import DataloaderConfig, DatasetCombine, DatasetConfig
from xtuner.v1.loss import CELossConfig
from xtuner.v1.model import get_model_config_from_hf
from xtuner.v1.train import LoadCheckpointConfig, TrainerConfig


def _get_bool_env(name: str, default: bool = False) -> bool:
    return os.environ.get(name, "1" if default else "0").lower() in ("1", "true", "yes", "on")


DEEPSEEK_V41_MODEL_PATH = os.environ["DEEPSEEK_V41_MODEL_PATH"]
ALPACA_PATH = os.environ["ALPACA_PATH"]
# With SP_SIZE above one the trainer splits every row over that many GPUs (the docstring).
SP_SIZE = int(os.environ.get("SP_SIZE", "1"))
EP_SIZE = int(os.environ.get("EP_SIZE", "8"))

work_dir = os.environ.get("WORK_DIR", "work_dirs/deepseek_v41_sft")
resume_from = os.environ.get("RESUME_FROM") or None
auto_resume = _get_bool_env("AUTO_RESUME")
if auto_resume and resume_from:
    raise ValueError("Choose either RESUME_FROM or AUTO_RESUME so the checkpoint is unambiguous.")

global_batch_size = int(os.environ.get("GLOBAL_BATCH_SIZE", os.environ.get("WORLD_SIZE", "8")))
bucket_spec = os.environ.get("PACK_LENGTH_BUCKETS")
pack_length_buckets = [int(width) for width in bucket_spec.split(",")] if bucket_spec else None
if pack_length_buckets and "pack_length_buckets" not in DataloaderConfig.model_fields:
    raise ValueError("PACK_LENGTH_BUCKETS requires a dataloader with length-bucket packing support")
pack_max_length = int(os.environ.get("PACK_MAX_LENGTH", pack_length_buckets[-1] if pack_length_buckets else 16384))
sample_max_length = int(os.environ.get("SAMPLE_MAX_LENGTH", pack_max_length if pack_length_buckets else 4096))
if pack_length_buckets and sample_max_length > pack_max_length:
    raise ValueError("SAMPLE_MAX_LENGTH cannot exceed PACK_MAX_LENGTH when using PACK_LENGTH_BUCKETS")
total_step = int(os.environ.get("TOTAL_STEP", "10"))

loss_cfg = CELossConfig(
    mode=cast('Literal["eager", "chunk", "liger"]', os.environ.get("LOSS_MODE", "chunk")),
    chunk_size=int(os.environ.get("LOSS_CHUNK_SIZE", "1024")),
)

model_cfg = get_model_config_from_hf(Path(DEEPSEEK_V41_MODEL_PATH), enable_mtp=_get_bool_env("ENABLE_MTP", False))
model_cfg.lm_loss_cfg = loss_cfg
# Eight-way expert parallelism is what one node needs for the release. The Engram tables stay out of
# training by default (see above), and the model is not compiled: compile is refused below and FP8
# where the environment is read.
model_cfg.ep_size = EP_SIZE
model_cfg.freeze_engram_tables = _get_bool_env("FREEZE_ENGRAM_TABLES", True)
# Use contiguous ranks for the first lookup hop. Unset keeps direct lookup.
lookup_inner_group_size = (
    os.environ.get("V41_ENGRAM_LOOKUP_INNER_GROUP_SIZE")
    or os.environ.get("V41_ENGRAM_LOOKUP_GROUP_SIZE")
    or os.environ.get("V41_ENGRAM_LOCAL_SIZE")
)
if lookup_inner_group_size and model_cfg.engram is not None:
    model_cfg.engram.lookup_inner_group_size = int(lookup_inner_group_size)
model_cfg.freeze_backbone = _get_bool_env("FREEZE_BACKBONE", False)
if model_cfg.freeze_backbone and model_cfg.dspark is None:
    raise ValueError("FREEZE_BACKBONE=1 requires ENABLE_MTP=1 for draft-only training.")
model_cfg.reference_numerics = _get_bool_env("REFERENCE_NUMERICS")
if model_cfg.dspark is not None:
    if "MTP_NUM_ANCHORS" in os.environ:
        model_cfg.dspark.num_anchors = int(os.environ["MTP_NUM_ANCHORS"])
    if "MTP_TOKENS_PER_ANCHOR" in os.environ:
        model_cfg.dspark.tokens_per_anchor = int(os.environ["MTP_TOKENS_PER_ANCHOR"])
    model_cfg.dspark.prioritize_spans = _get_bool_env("MTP_PRIORITIZE_SPANS")
    model_cfg.dspark.anchor_seed = int(os.environ.get("MTP_ANCHOR_SEED", "101"))
    model_cfg.dspark.anchor_mode = os.environ.get(
        "MTP_ANCHOR_MODE", "fixed" if model_cfg.reference_numerics else "dynamic"
    )
model_cfg.compile_cfg = False
model_cfg.attention.sparse_attn_backend = os.environ.get("SPARSE_ATTN_BACKEND", "torch").strip().lower()

# Optional fixed row count for the FP32 projections that decide routing and mixing (the router
# logits and the mHC coefficients): with one, their forward does not depend on SP_SIZE, and the
# gradients were measured to be the same either way. Zero (the default) is the arithmetic of the
# release.
block = int(os.environ.get("PROJECTION_BLOCK_SIZE", "0"))
model_cfg.hc.projection_block_size = model_cfg.router_projection_block_size = block

dataset_config: list[DatasetCombine] = [
    {
        "dataset": DatasetConfig(
            name="alpaca",
            anno_path=ALPACA_PATH,
            sample_ratio=float(os.environ.get("DATASET_SAMPLE_RATIO", "1.0")),
            cache_dir=os.path.join(work_dir, "jsonl_cache"),
            cache_tag=f"deepseek_v41_{sample_max_length}",
        ),
        "tokenize_fn": OpenaiTokenizeFunctionConfig(chat_template="deepseek-v4.1", max_length=sample_max_length),
    }
]

dataloader_config = DataloaderConfig(
    dataset_config_list=dataset_config,
    pack_level=cast(
        'Literal["soft", "none", "__legacy", "hard", "mllm_hybrid", "preset"]', os.environ.get("PACK_LEVEL", "soft")
    ),
    pack_max_length=pack_max_length,
    pack_length_buckets=pack_length_buckets,
    pack_chunk_size=int(os.environ.get("PACK_CHUNK_SIZE", "10000")),
    pack_workers=int(os.environ.get("PACK_WORKERS", "4")),
    global_pack=_get_bool_env("GLOBAL_PACK", True),
    group_by_length=_get_bool_env("GROUP_BY_LENGTH", True),
    num_workers=int(os.environ.get("DATALOADER_NUM_WORKERS", "4")),
)

optimizer = os.environ.get("OPTIMIZER", "adamw").lower()
# Muon takes a larger learning rate than AdamW.
lr = float(os.environ.get("LR", "3e-5" if optimizer == "muon" else "1e-6"))
# Compile would silently compile nothing (the model has no default compile regions) and FP8 would
# reach the experts only; refuse them here, where the configuration is read.
if _get_bool_env("TORCH_COMPILE", False):
    raise NotImplementedError("torch.compile is not validated for DeepSeek-V4.1; unset TORCH_COMPILE")
optim_cfg: MuonConfig | AdamWConfig
if optimizer == "muon":
    # Every group is clipped and the head takes lr / sqrt(hidden_size), as the GLM-5.3-Flash example
    # sets it. The other settings are AutoModel's Muon conventions, which this model's numerical
    # alignment with AutoModel settled on: the fused projections are orthogonalized whole rather than
    # in the blocks the modules declare, the embedding and the head are not decayed, and each expert's
    # gate and up projections form one matrix. The Engram table and its gains still take AdamW
    # (``get_muon_excluded_params``).
    optim_cfg = MuonConfig(
        lr=lr,
        weight_decay=float(os.environ.get("WEIGHT_DECAY", "0.1")),
        clip_grad_mode="all",
        lm_head_lr=lr / (model_cfg.hidden_size**0.5),
        split_fused_projections=False,
        embed_weight_decay=0.0,
        lm_head_weight_decay=0.0,
        moe_gate_up_joint=True,
        swap_optimizer=_get_bool_env("SWAP_OPTIMIZER", False),
    )
elif optimizer == "adamw":
    optim_cfg = AdamWConfig(
        lr=lr,
        weight_decay=float(os.environ.get("WEIGHT_DECAY", "0.01")),
        foreach=_get_bool_env("ADAMW_FOREACH", False),
        swap_optimizer=_get_bool_env("SWAP_OPTIMIZER", False),
    )
else:
    raise ValueError(f"Unsupported OPTIMIZER={optimizer!r}. Use adamw or muon.")
lr_cfg = LRConfig(
    lr_type=cast('Literal["cosine", "linear", "constant"]', os.environ.get("LR_TYPE", "cosine")),
    warmup_ratio=float(os.environ.get("WARMUP_RATIO", "0")),
)
# CPU offload is refused by the model: the Engram tables are split outside FSDP and stay on the device.
fsdp_cfg = FSDPConfig(
    cpu_offload=_get_bool_env("CPU_OFFLOAD", False),
    torch_compile=False,
    ep_size=EP_SIZE,
    fp32_lm_head=_get_bool_env("FP32_LM_HEAD", False),
    reduce_dtype=cast(
        torch.dtype, os.environ.get("REDUCE_DTYPE", "float32" if _get_bool_env("FP32_REDUCE") else "bfloat16")
    ),
)

trainer = TrainerConfig(
    model_cfg=model_cfg,
    load_from=DEEPSEEK_V41_MODEL_PATH,
    tokenizer_path=DEEPSEEK_V41_MODEL_PATH,
    strict_load=True,
    optim_cfg=optim_cfg,
    dataloader_cfg=dataloader_config,
    lr_cfg=lr_cfg,
    loss_cfg=loss_cfg,
    fsdp_cfg=fsdp_cfg,
    global_batch_size=global_batch_size,
    total_step=total_step,
    # Intra-layer micro-batches are not supported by this model.
    intra_layer_micro_batch=1,
    sp_size=SP_SIZE,
    # A rolling snapshot alone should not also create a full checkpoint at the end.
    checkpoint_interval=(
        None
        if "SNAPSHOT_INTERVAL" in os.environ and "CHECKPOINT_INTERVAL" not in os.environ
        else int(os.environ.get("CHECKPOINT_INTERVAL", "200"))
    ),
    snapshot_interval=int(os.environ["SNAPSHOT_INTERVAL"]) if "SNAPSHOT_INTERVAL" in os.environ else None,
    checkpoint_maxkeep=int(os.environ.get("CHECKPOINT_MAX_KEEP", "3")),
    hf_interval=int(os.environ.get("HF_INTERVAL", "0")),
    hf_max_keep=int(os.environ.get("HF_MAX_KEEP", "0")) or None,
    auto_resume=auto_resume,
    load_checkpoint_cfg=LoadCheckpointConfig(checkpoint_path=resume_from),
    work_dir=work_dir,
    profile_time=_get_bool_env("PROFILE_TIME", False),
    profile_step=[int(x) for x in os.environ.get("PROFILE_STEP", "2,3").split(",") if x],
    profile_memory=_get_bool_env("PROFILE_MEMORY"),
    debug_skip_save=_get_bool_env("DEBUG_SKIP_SAVE", False),
)
