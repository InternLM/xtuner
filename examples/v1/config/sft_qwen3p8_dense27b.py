import os

from xtuner.v1.config import AdamWConfig, FSDPConfig, LRConfig
from xtuner.v1.datasets import OpenaiTokenizeFunctionConfig, Qwen3VLTokenizeFnConfig
from xtuner.v1.datasets.config import DataloaderConfig, DatasetConfig
from xtuner.v1.loss import CELossConfig
from xtuner.v1.model import Qwen3_5_VLDense27BConfig
from xtuner.v1.module.mtp import MTPConfig
from xtuner.v1.train import ResumeConfig, TrainerConfig


def _get_bool_env(name: str, default: bool = False) -> bool:
    return os.environ.get(name, "1" if default else "0").lower() in ("1", "true", "yes", "on")


WORK_DIR = os.environ.get("WORK_DIR", "work_dirs/qwen3p8_dense27b_sft")
QWEN3_8_27B_PATH = os.environ["QWEN3_8_27B_PATH"]
DATA_PATH = os.environ["DATA_PATH"]
MEDIA_ROOT = os.environ.get("MEDIA_ROOT", "")
if DATA_PATH is None:
    raise RuntimeError("DATA_PATH is required")

sample_max_length = int(os.environ.get("SAMPLE_MAX_LENGTH", str(128 * 1024)))
pack_max_length = int(os.environ.get("PACK_MAX_LENGTH", str(128 * 1024)))
global_batch_size = int(os.environ.get("GLOBAL_BATCH_SIZE", "16"))
model_compile = _get_bool_env("MODEL_COMPILE", True)
total_step = int(os.environ["TOTAL_STEP"]) if "TOTAL_STEP" in os.environ else None
is_multimodal = bool(MEDIA_ROOT)

model_cfg = Qwen3_5_VLDense27BConfig(only_llm_forward=not is_multimodal, compile_cfg=model_compile)
# The checkpoint ships one MTP layer, and the example trains it by default, as the Qwen3.5 SFT example
# does. USE_MTP=1 (the default) trains the layer; USE_MTP=1 FREEZE_MTP=1 keeps it frozen for load and
# export only; USE_MTP=0 leaves it unbuilt, and the layer is dropped on export.
if _get_bool_env("USE_MTP", True):
    model_cfg.text_config.mtp_config = MTPConfig(
        num_layers=1,
        frozen=_get_bool_env("FREEZE_MTP"),
        loss_scaling_factor=float(os.environ.get("MTP_LOSS_SCALING_FACTOR", "0.1")),
    )

# Chat template options of Qwen3.8. REASONING_EFFORT takes the official levels (xhigh / medium /
# low) and the labels of the in-house agent data recipes (max / high -> xhigh / medium).
# KEEP_MID_SYSTEM_MESSAGES=0 and LITERAL_SPECIAL_TOKENS=0 select the strict official contract
# (the renderer raises on a system message after the first turn; control-token spellings
# inside text are tokenized as control tokens).
template_options = {
    "reasoning_effort": os.environ.get("REASONING_EFFORT"),
    "preserve_thinking": _get_bool_env("PRESERVE_THINKING", True),
    "keep_mid_system_messages": _get_bool_env("KEEP_MID_SYSTEM_MESSAGES", True),
    "literal_special_tokens": _get_bool_env("LITERAL_SPECIAL_TOKENS", True),
}

# Qwen3VLTokenizeFnConfig handles multimodal data (images of any role, base64 data URIs included);
# pure-text data can use OpenaiTokenizeFunctionConfig.
if is_multimodal:
    tokenize_fn = Qwen3VLTokenizeFnConfig(
        chat_template="qwen3.8-vl",
        processor_path=QWEN3_8_27B_PATH,
        max_length=sample_max_length,
        rand_video_max_frames=int(os.environ.get("RAND_VIDEO_MAX_FRAMES", "24")),
        max_pixels=int(os.environ.get("MAX_PIXELS", str(16384 * 32 * 32))),
        **template_options,
    )
else:
    tokenize_fn = OpenaiTokenizeFunctionConfig(
        chat_template="qwen3.8-vl", max_length=sample_max_length, **template_options
    )

dataset_config = [
    {
        "dataset": DatasetConfig(
            name="multimodal" if is_multimodal else "alpaca",
            anno_path=DATA_PATH,
            class_name="VLMJsonlDataset" if is_multimodal else "JsonlDataset",
            media_root=MEDIA_ROOT,
            sample_ratio=float(os.environ.get("DATASET_SAMPLE_RATIO", "1.0")),
            cache_dir=os.path.join(WORK_DIR, "jsonl_cache"),
            cache_tag=os.environ.get(
                "CACHE_TAG",
                f"qwen3p8_{'vl' if is_multimodal else 'text'}_{sample_max_length}",
            ),
        ),
        "tokenize_fn": tokenize_fn,
    }
]

dataloader_config = DataloaderConfig(
    dataset_config_list=dataset_config,
    pack_level="soft",
    pack_max_length=pack_max_length,
    pack_to_max_length=True,
    pack_chunk_size=int(os.environ.get("PACK_CHUNK_SIZE", "10000")),
    pack_workers=int(os.environ.get("PACK_WORKERS", "4")),
    global_pack=_get_bool_env("GLOBAL_PACK", True),
    group_by_length=_get_bool_env("GROUP_BY_LENGTH", True),
    collator="qwen3_vl_sft_collator" if is_multimodal else "sft_llm_collator",
    pack_extra_buffer_size=int(os.environ.get("PACK_EXTRA_BUFFER_SIZE", "20")),
    num_workers=int(os.environ.get("DATALOADER_NUM_WORKERS", "4")),
)

optim_cfg = AdamWConfig(lr=float(os.environ.get("LR", "1e-5")))
lr_cfg = LRConfig(
    lr_type="cosine",
    warmup_ratio=float(os.environ.get("WARMUP_RATIO", "0.1")),
    lr_min=float(os.environ.get("LR_MIN", "1e-6")),
)
fsdp_cfg = FSDPConfig(
    recompute_ratio=float(os.environ.get("RECOMPUTE_RATIO", "1.0")),
    torch_compile=model_compile,
    checkpoint_preserve_rng_state=False,
)
loss_cfg = CELossConfig(
    mode="chunk",
    chunk_size=int(os.environ.get("LOSS_CHUNK_SIZE", "1024")),
    loss_reduction=os.environ.get("LOSS_REDUCTION", "square"),
)

trainer = TrainerConfig(
    model_cfg=model_cfg,
    load_from=QWEN3_8_27B_PATH,
    tokenizer_path=QWEN3_8_27B_PATH,
    resume_cfg=ResumeConfig(auto_resume=True),
    fsdp_cfg=fsdp_cfg,
    optim_cfg=optim_cfg,
    dataloader_cfg=dataloader_config,
    lr_cfg=lr_cfg,
    loss_cfg=loss_cfg,
    global_batch_size=global_batch_size,
    total_step=total_step,
    total_epoch=None if total_step is not None else int(os.environ.get("TOTAL_EPOCH", "1")),
    sp_size=int(os.environ.get("SP_SIZE", "4")),
    checkpoint_interval=int(os.environ.get("CHECKPOINT_INTERVAL", "500")),
    checkpoint_maxkeep=int(os.environ.get("CHECKPOINT_MAX_KEEP", "2")),
    hf_interval=int(os.environ.get("HF_INTERVAL", "500")),
    hf_max_keep=int(os.environ.get("HF_MAX_KEEP", "2")),
    work_dir=WORK_DIR,
    debug_skip_save=_get_bool_env("DEBUG_SKIP_SAVE"),
)
