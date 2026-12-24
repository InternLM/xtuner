"""Supervised fine-tuning of DeepSeek-V4.1-Flash with images: the vision tower,
the aligner and the text backbone, all trained.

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
sample_max_length = int(os.environ.get("SAMPLE_MAX_LENGTH", "4096"))
pack_max_length = int(os.environ.get("PACK_MAX_LENGTH", "16384"))
total_step = int(os.environ.get("TOTAL_STEP", "10"))

loss_cfg = CELossConfig(
    mode=os.environ.get("LOSS_MODE", "chunk"),
    chunk_size=int(os.environ.get("LOSS_CHUNK_SIZE", "1024")),
)

model_cfg = DeepseekV41BaseConfig.from_hf(DEEPSEEK_V41_MODEL_PATH)
# Off on the whole model, spelled out: compiled blocks of the vision tower change the numbers (the
# docstring).
model_cfg.compile_cfg = False
# The settings of the text backbone are those of the text configuration.
text = model_cfg.text_config
text.lm_loss_cfg = loss_cfg
text.ep_size = EP_SIZE
text.freeze_engram_tables = _get_bool_env("FREEZE_ENGRAM_TABLES", True)
text.compile_cfg = False
text.attention.sparse_attn_backend = os.environ.get("SPARSE_ATTN_BACKEND", "torch").strip().lower()
block = int(os.environ.get("PROJECTION_BLOCK_SIZE", "0"))
text.hc.projection_block_size = text.router_projection_block_size = block
model_cfg.vision_config.attn_impl = os.environ.get("VISION_ATTN_IMPL", "flash_attention").strip().lower()

dataset_config = [
    {
        "dataset": DatasetConfig(
            name="deepseek_v41_vl",
            anno_path=VL_DATA_PATH,
            class_name="VLMJsonlDataset",
            media_root=VL_MEDIA_ROOT,
            sample_ratio=1.0,
            cache_dir=os.path.join(work_dir, "jsonl_cache"),
            cache_tag=f"deepseek_v41_vl_{sample_max_length}",
        ),
        "tokenize_fn": DeepseekV41VLTokenizeFnConfig(model_path=DEEPSEEK_V41_MODEL_PATH, max_length=sample_max_length),
    }
]

dataloader_config = DataloaderConfig(
    dataset_config_list=dataset_config,
    collator="deepseek_v41_vl_sft_collator",
    collator_kwargs={
        "image_token_id": model_cfg.image_token_id,
        "downsample_ratio": model_cfg.projector_config.downsample_ratio,
    },
    pack_level=os.environ.get("PACK_LEVEL", "soft"),
    pack_max_length=pack_max_length,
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
if optimizer == "muon":
    # The Muon conventions of the text configuration, which this model's numerical alignment with
    # AutoModel settled on.
    optim_cfg = MuonConfig(
        lr=lr,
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
        foreach=_get_bool_env("ADAMW_FOREACH", False),
        swap_optimizer=_get_bool_env("SWAP_OPTIMIZER", False),
    )
else:
    raise ValueError(f"Unsupported OPTIMIZER={optimizer!r}. Use adamw or muon.")
lr_cfg = LRConfig(lr_type=os.environ.get("LR_TYPE", "cosine"), warmup_ratio=float(os.environ.get("WARMUP_RATIO", "0")))
fsdp_cfg = FSDPConfig(cpu_offload=_get_bool_env("CPU_OFFLOAD", False), torch_compile=False, ep_size=EP_SIZE)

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
    debug_skip_save=skip_save,
)
