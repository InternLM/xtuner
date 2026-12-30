"""Supervised fine-tuning of DeepSeek-V4.1-Flash with images: the vision tower,
the aligner and the text backbone.

Set ``ENABLE_MTP=1`` to train the checkpoint's native DSpark drafter on assistant tokens.
``MTP_NUM_ANCHORS`` sets the number of anchor positions sampled per row. For draft-only
training, also set ``FREEZE_BACKBONE=1`` to freeze the text target, vision tower and aligner.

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

Three things make this the vision-language counterpart of ``sft_deepseek_v41.py``.
``DeepseekV41BaseConfig.from_hf`` builds the vision tower, the aligner and the text backbone, where
the text-only configuration builds the backbone alone and leaves the other two in the checkpoint.
``DeepseekV41VLTokenizeFnConfig`` reads the image settings and the image token from the
checkpoint: the release has no processor file. And ``deepseek_v41_vl_sft_collator`` concatenates
the pixel patches of a pack and checks every image span against its patch grid.

The data is a JSONL file of conversations in the format of the text configuration, where a user
message may carry image blocks::

    {"messages": [
        {"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": "a.jpg", "image_wh": [896, 672]}},
            {"type": "text", "text": "What is shown?"}]},
        {"role": "assistant", "content": "…"}]}

``image_wh`` is the pixel size of the image. The number of tokens of a sample is counted from it,
before the image is read; a sample whose image turns out to have another size is refused, and the
dataset replaces it with a fake sample and logs a warning. Paths are relative to ``VL_MEDIA_ROOT``.

A JSONL row with ``reasoning_effort="none"`` selects plain chat. Rows that also request thinking
or supply reasoning content are rejected to keep that supervision from being silently discarded.

The tiny launcher uses ``VL_MAX_PIXELS=auto``. With image budget support this caps each image at
1048576 pixels including patch padding. With the original tokenizer, or when the variable is unset,
the config uses the checkpoint's native sizing. ``VL_MIN_PIXELS`` sets the
upscaling target. ``VL_MAX_IMAGE_TOKENS`` separately limits the image span in the language
sequence, including two delimiters and one newline per row. Both ceilings take precedence
over upscaling. Cache and runtime share the same resize plan. Changing either budget changes
the tokenizer hash even when reusing a ``CACHE_TAG``.

With the structured renderer a tool can also return images. Supply one reply per call with ``tool_call_id`` or group several
results in one tool message as ``[{"id": "...", "output": [...]}]``. Text and images are paired
in call order. This example encodes special-token spellings in message text, reasoning, tool
schemas and arguments as literal text. Supply images as structured blocks. Template controls and
real image spans still use their original IDs.

A pack may hold images and text-only samples alike. The vision side runs on every pack, also on
one without images, so that its parameters take part in the forward and the backward pass on every
GPU alike. Under ``SP_SIZE`` the images of a pack are shared over the GPUs of a row and each
encodes a run of them (``vision_config.shard_images_over_sequence_parallel``, on by default);
switched off, every GPU encodes all the images and reads what the tokens of its own stretch take.

Required environment: ``DEEPSEEK_V41_MODEL_PATH`` and ``VL_DATA_PATH``. The rest is as in the text
configuration, Muon included (``OPTIMIZER=muon``, with the learning rate it has there by default).
The release does not fit a node;
``xtuner/tools/model_converters/make_deepseek_v41_crop.py --vision`` writes a directory with its
first layers and their vision side. On the first four layers with it (125.5 GiB as published, one
node of eight H200, ``EP_SIZE`` 8, ``PACK_MAX_LENGTH`` 8192, ``GLOBAL_BATCH_SIZE`` 8, Muon at 3e-5),
the peak memory was 117 GiB on the first rank (118 GiB on the largest of the eight) and an update
took 15 s and 16 s at the median (2026-12-15, twenty updates, twice, on the stack as re-cut). The
gradient norm spikes in one update of some runs, two of the six that day; it is not located (the
design note, §9.7).

Nothing is compiled: ``TORCH_COMPILE`` is refused as in the text configuration, and ``compile_cfg``
is off on the model, the blocks of the vision tower included. Nothing compiles by default either; a
configuration that compiles those blocks changes the numbers: in the run above with them compiled,
the first loss differed by
2.3e-4 relative and an update took 14.6 s at the median against 15.2 s and 16.1 s with them eager
(on the stack before the re-cut, the same day: 14.7 s against 15.9 s and 15.8 s).

Saving is off by default. Set ``CHECKPOINT_INTERVAL`` or ``SNAPSHOT_INTERVAL`` to save training
state independently of Hugging Face exports. ``DEBUG_SKIP_SAVE=1`` disables both.
Set ``HF_INTERVAL`` to a positive number to export weights to a shared filesystem. Each rank
writes its own Engram rows. A full release table takes about 183 GiB of disk in BF16.
Use ``RESUME_FROM`` for a DCP checkpoint or ``AUTO_RESUME=1`` for the latest training state in
``WORK_DIR``. Keep the source weights for frozen parameters. HF exports omit optimizer state.
"""

import os
from typing import Any, Literal, cast

import torch

from xtuner.v1.config import AdamWConfig, FSDPConfig, LRConfig, MuonConfig
from xtuner.v1.datasets import DeepseekV41VLTokenizeFnConfig
from xtuner.v1.datasets.config import DataloaderConfig, DatasetConfig
from xtuner.v1.loss import CELossConfig
from xtuner.v1.model.compose.deepseek_v41 import DeepseekV41BaseConfig
from xtuner.v1.train import LoadCheckpointConfig, TrainerConfig


def _get_bool_env(name: str, default: bool = False) -> bool:
    return os.environ.get(name, "1" if default else "0").lower() in ("1", "true", "yes", "on")


def _get_interval_env(name: str) -> int | None:
    return int(os.environ[name]) if name in os.environ else None


# Pass zero rather than None to avoid an implicit final HF export on a DCP-only run.
hf_interval = int(os.environ.get("HF_INTERVAL", "0"))
save_asked = hf_interval > 0 or any(name in os.environ for name in ("CHECKPOINT_INTERVAL", "SNAPSHOT_INTERVAL"))
skip_save = _get_bool_env("DEBUG_SKIP_SAVE", not save_asked)
if "DEBUG_SKIP_SAVE" in os.environ and not skip_save and not save_asked:
    raise ValueError(
        "DEBUG_SKIP_SAVE is off but no save interval is enabled. Give an interval or leave DEBUG_SKIP_SAVE unset."
    )


DEEPSEEK_V41_MODEL_PATH = os.environ["DEEPSEEK_V41_MODEL_PATH"]
VL_DATA_PATH = os.environ["VL_DATA_PATH"]
VL_MEDIA_ROOT = os.environ.get("VL_MEDIA_ROOT", VL_DATA_PATH)
EP_SIZE = int(os.environ.get("EP_SIZE", "8"))

work_dir = os.environ.get("WORK_DIR", "work_dirs/deepseek_v41_vl_sft")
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

model_cfg = DeepseekV41BaseConfig.from_hf(DEEPSEEK_V41_MODEL_PATH, enable_mtp=_get_bool_env("ENABLE_MTP"))
# Off on the whole model, spelled out: compiled blocks of the vision tower change the numbers (the
# docstring).
model_cfg.compile_cfg = False
# The settings of the text backbone are those of the text configuration.
text = model_cfg.text_config
text.lm_loss_cfg = loss_cfg
text.ep_size = EP_SIZE
text.freeze_engram_tables = _get_bool_env("FREEZE_ENGRAM_TABLES", True)
# Use contiguous ranks for the first lookup hop. Unset keeps direct lookup.
lookup_inner_group_size = (
    os.environ.get("V41_ENGRAM_LOOKUP_INNER_GROUP_SIZE")
    or os.environ.get("V41_ENGRAM_LOOKUP_GROUP_SIZE")
    or os.environ.get("V41_ENGRAM_LOCAL_SIZE")
)
if lookup_inner_group_size and text.engram is not None:
    text.engram.lookup_inner_group_size = int(lookup_inner_group_size)
text.freeze_backbone = _get_bool_env("FREEZE_BACKBONE")
if text.freeze_backbone:
    if text.dspark is None:
        raise ValueError("FREEZE_BACKBONE=1 requires ENABLE_MTP=1 for draft-only training.")
    model_cfg.freeze_vision = model_cfg.freeze_projector = True
text.reference_numerics = _get_bool_env("REFERENCE_NUMERICS")
if text.dspark is not None:
    if "MTP_NUM_ANCHORS" in os.environ:
        text.dspark.num_anchors = int(os.environ["MTP_NUM_ANCHORS"])
    if "MTP_TOKENS_PER_ANCHOR" in os.environ:
        text.dspark.tokens_per_anchor = int(os.environ["MTP_TOKENS_PER_ANCHOR"])
    text.dspark.prioritize_spans = _get_bool_env("MTP_PRIORITIZE_SPANS")
    text.dspark.anchor_seed = int(os.environ.get("MTP_ANCHOR_SEED", "101"))
    text.dspark.anchor_mode = cast(
        'Literal["fixed", "dynamic"]',
        os.environ.get("MTP_ANCHOR_MODE", "fixed" if text.reference_numerics else "dynamic"),
    )
text.compile_cfg = False
text.attention.sparse_attn_backend = cast(
    'Literal["torch", "flash_mla_cudnn"]', os.environ.get("SPARSE_ATTN_BACKEND", "torch").strip().lower()
)
block = int(os.environ.get("PROJECTION_BLOCK_SIZE", "0"))
text.hc.projection_block_size = text.router_projection_block_size = block
vision_default = "sdpa" if text.reference_numerics else "flash_attention"
model_cfg.vision_config.attn_impl = cast(
    'Literal["flash_attention", "flex_attention", "eager_attention", "sdpa"]',
    os.environ.get("VISION_ATTN_IMPL", vision_default).strip().lower(),
)

# A plain checkpoint also works with the original image processor. Apply explicit budgets
# only through a tokenizer that can enforce them in both the cache and the runtime path.
image_options: dict[str, Any] = {}
if "literal_special_tokens" in DeepseekV41VLTokenizeFnConfig.model_fields:
    image_options["literal_special_tokens"] = True
for field in ("min_pixels", "max_pixels", "max_image_tokens"):
    option = "VL_" + field.upper()
    value = os.environ.get(option)
    if field == "max_pixels" and value == "auto":
        value = "1048576" if field in DeepseekV41VLTokenizeFnConfig.model_fields else None
    if value is not None:
        if field not in DeepseekV41VLTokenizeFnConfig.model_fields:
            raise ValueError(f"{option} requires a DeepSeek-V4.1 tokenizer with image budget support")
        image_options[field] = int(value)

dataset_config: Any = [
    {
        "dataset": DatasetConfig(
            name="deepseek_v41_vl",
            anno_path=VL_DATA_PATH,
            class_name="VLMJsonlDataset",
            media_root=VL_MEDIA_ROOT,
            sample_ratio=float(os.environ.get("DATASET_SAMPLE_RATIO", "1.0")),
            cache_dir=os.path.join(work_dir, "jsonl_cache"),
            cache_tag=os.environ.get("CACHE_TAG", f"deepseek_v41_vl_{sample_max_length}"),
        ),
        "tokenize_fn": DeepseekV41VLTokenizeFnConfig(
            model_path=DEEPSEEK_V41_MODEL_PATH,
            max_length=sample_max_length,
            **image_options,
        ),
    }
]

dataloader_config = DataloaderConfig(
    dataset_config_list=dataset_config,
    collator="deepseek_v41_vl_sft_collator",
    collator_kwargs={
        "image_token_id": model_cfg.image_token_id,
        "downsample_ratio": model_cfg.projector_config.downsample_ratio,
    },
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
# Muon takes a larger learning rate than AdamW, as in the text configuration.
lr = float(os.environ.get("LR", "3e-5" if optimizer == "muon" else "1e-6"))
if _get_bool_env("TORCH_COMPILE", False):
    raise NotImplementedError("torch.compile is not validated for DeepSeek-V4.1; unset TORCH_COMPILE")
optim_cfg: MuonConfig | AdamWConfig
if optimizer == "muon":
    # The Muon conventions of the text configuration, which this model's numerical alignment with
    # AutoModel settled on.
    optim_cfg = MuonConfig(
        lr=lr,
        weight_decay=float(os.environ.get("WEIGHT_DECAY", "0.1")),
        clip_grad_mode="all",
        lm_head_lr=lr / (text.hidden_size**0.5),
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
fsdp_cfg = FSDPConfig(
    cpu_offload=_get_bool_env("CPU_OFFLOAD", False),
    torch_compile=False,
    ep_size=EP_SIZE,
    reduce_dtype=cast(
        torch.dtype, os.environ.get("REDUCE_DTYPE", "float32" if _get_bool_env("FP32_REDUCE") else "bfloat16")
    ),
    fp32_lm_head=_get_bool_env("FP32_LM_HEAD"),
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
    sp_size=int(os.environ.get("SP_SIZE", "1")),
    checkpoint_interval=_get_interval_env("CHECKPOINT_INTERVAL"),
    checkpoint_maxkeep=int(os.environ.get("CHECKPOINT_MAX_KEEP", "3")),
    hf_interval=hf_interval,
    hf_max_keep=int(os.environ.get("HF_MAX_KEEP", "3")),
    snapshot_interval=_get_interval_env("SNAPSHOT_INTERVAL"),
    auto_resume=auto_resume,
    load_checkpoint_cfg=LoadCheckpointConfig(checkpoint_path=resume_from),
    work_dir=work_dir,
    profile_time=_get_bool_env("PROFILE_TIME", False),
    profile_step=[int(x) for x in os.environ.get("PROFILE_STEP", "2,3").split(",") if x],
    profile_memory=_get_bool_env("PROFILE_MEMORY"),
    debug_skip_save=skip_save,
)
