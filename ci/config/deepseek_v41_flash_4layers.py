"""Training of DeepSeek-V4.1-Flash on its first four released layers, on one
node.

The release has 748 billion parameters and does not fit a single node.
``xtuner/tools/model_converters/make_deepseek_v41_crop.py`` writes a directory with its first four
layers (one Engram table, the one of layer 1), and this configuration trains that on eight GPUs:
the full ``from_hf`` → forward → loss → backward → optimizer step → FSDP and expert-parallel
reduce chain, on the released weights. What it keeps of a layer is everything; what it says about
the release is limited to its first four layers.

The defaults are the one profile this was measured on: every packed row of 8192 tokens on one GPU
(``SP_SIZE`` is 1 here), expert parallelism 8, the Engram table frozen (training it does not fit
a node) and Muon with 26 GiB of optimizer state per rank left on the host. On eight H200 the
loss went from 14.17 to 11.57 over the 20 updates, the first rank held 114.9 GiB at the most by
the trainer's record and the largest of the eight 116.8 GiB, and an update took 4.8 s after the
first at the median (3.7 s to 9.1 s); the first update, which loads the weights, took 81 s
(2026-12-15). Nothing is saved.

``SP_SIZE`` above one is refused: the trainer would split every row over that many GPUs, and the
modules of this model read the documents of a row off the row they are given, so on a split row
they would lose what lies on the other GPUs, without a word. A row split over GPUs comes with a
later change, which lifts the refusal.

Usage (single node, 8 GPUs), from the root of the repository::

    export DEEPSEEK_V41_MODEL_PATH=/path/to/DeepSeek-V4.1-Flash-4layer
    export ALPACA_PATH=/path/to/alpaca
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True XTUNER_GC_ENABLE=1 \\
        torchrun --nproc-per-node 8 xtuner/v1/train/cli/sft.py --config ci/config/deepseek_v41_flash_4layers.py

``SPARSE_ATTN_BACKEND`` picks the sparse attention, ``flash_mla_cudnn`` (the default) or ``torch``.
"""

import os

from xtuner.v1.config import FSDPConfig, LRConfig, MuonConfig
from xtuner.v1.datasets import OpenaiTokenizeFunctionConfig
from xtuner.v1.datasets.config import DataloaderConfig, DatasetConfig
from xtuner.v1.loss import CELossConfig
from xtuner.v1.model import get_model_config_from_hf
from xtuner.v1.train import TrainerConfig


DEEPSEEK_V41_MODEL_PATH = os.environ["DEEPSEEK_V41_MODEL_PATH"]
ALPACA_PATH = os.environ["ALPACA_PATH"]
# With SP_SIZE > 1 every row is split over that many GPUs; the global batch counts the rows the
# GPUs hold at once. The model does not read a split row yet (the docstring): refused, not run wrong.
SP_SIZE = int(os.environ.get("SP_SIZE", "1"))
if SP_SIZE != 1:
    raise NotImplementedError(
        f"SP_SIZE={SP_SIZE}: a row split over GPUs is not read right by this model yet; keep SP_SIZE at 1"
    )
EP_SIZE = int(os.environ.get("EP_SIZE", "8"))
PACK_MAX_LENGTH = int(os.environ.get("PACK_MAX_LENGTH", "8192"))
TOTAL_STEP = int(os.environ.get("TOTAL_STEP", "20"))
# How many GiB of Muon state per rank stay on the host, the largest parameters first.
SWAP_GIB = float(os.environ.get("SWAP_OPTIMIZER_GIB", "26"))

loss_cfg = CELossConfig(mode="chunk", chunk_size=1024)

model_cfg = get_model_config_from_hf(DEEPSEEK_V41_MODEL_PATH)
model_cfg.lm_loss_cfg = loss_cfg
model_cfg.attention.sparse_attn_backend = os.environ.get("SPARSE_ATTN_BACKEND", "flash_mla_cudnn").strip().lower()
model_cfg.ep_size = EP_SIZE
# A trained table keeps float32 master weights and two moments on every rank; frozen, it stays in
# the dtype of the forward, split by rows over the ranks.
model_cfg.freeze_engram_tables = True
# Optional fixed row count for the FP32 projections that decide routing and mixing, with which
# their forward does not depend on SP_SIZE; zero (the default) is the arithmetic of the release.
model_cfg.hc.projection_block_size = model_cfg.router_projection_block_size = int(
    os.environ.get("PROJECTION_BLOCK_SIZE", "0")
)

lr = 3e-5
# Every group is clipped and the head takes lr / sqrt(hidden_size), as the GLM-5.3-Flash example
# sets it. The other settings are AutoModel's Muon conventions, which this model's numerical
# alignment with AutoModel settled on: the fused projections are orthogonalized whole, the embedding
# and the head are not decayed, and each expert's gate and up projections form one matrix.
optim_cfg = MuonConfig(
    lr=lr,
    weight_decay=0.01,
    clip_grad_mode="all",
    lm_head_lr=lr / model_cfg.hidden_size**0.5,
    split_fused_projections=False,
    embed_weight_decay=0.0,
    lm_head_weight_decay=0.0,
    moe_gate_up_joint=True,
    swap_optimizer=True,
    swap_optimizer_bytes=round(SWAP_GIB * 2**30),
)

dataset_config = [
    {
        "dataset": DatasetConfig(
            name="alpaca",
            anno_path=ALPACA_PATH,
            sample_ratio=1.0,
            cache_dir=os.path.join(os.environ.get("WORK_DIR", "/tmp/deepseek_v41_flash_4layers"), "jsonl_cache"),
            cache_tag=f"deepseek_v41_{PACK_MAX_LENGTH}",
        ),
        "tokenize_fn": OpenaiTokenizeFunctionConfig(chat_template="deepseek-v4.1", max_length=PACK_MAX_LENGTH),
    }
]

dataloader_config = DataloaderConfig(
    dataset_config_list=dataset_config,
    pack_level="soft",
    pack_max_length=PACK_MAX_LENGTH,
    pack_chunk_size=10000,
    pack_workers=4,
    global_pack=True,
    group_by_length=True,
    num_workers=4,
)

trainer = TrainerConfig(
    model_cfg=model_cfg,
    load_from=DEEPSEEK_V41_MODEL_PATH,
    tokenizer_path=DEEPSEEK_V41_MODEL_PATH,
    strict_load=True,
    optim_cfg=optim_cfg,
    dataloader_cfg=dataloader_config,
    lr_cfg=LRConfig(lr_type="constant", warmup_ratio=0.0),
    loss_cfg=loss_cfg,
    fsdp_cfg=FSDPConfig(cpu_offload=False, torch_compile=False, ep_size=EP_SIZE, reduce_dtype="float32"),
    global_batch_size=int(os.environ.get("GLOBAL_BATCH_SIZE", "8")),
    total_step=TOTAL_STEP,
    # Intra-layer micro-batches are not supported by this model.
    intra_layer_micro_batch=1,
    sp_size=SP_SIZE,
    checkpoint_interval=None,
    hf_interval=None,
    snapshot_interval=None,
    auto_resume=False,
    debug_skip_save=True,
    work_dir=os.environ.get("WORK_DIR", "/tmp/deepseek_v41_flash_4layers"),
    seed=42,
    exp_tracker="jsonl",
)
