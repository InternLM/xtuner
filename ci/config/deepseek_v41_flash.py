"""Training smoke test of the DeepSeek-V4.1-Flash integration on one node.

The released model has 748 billion parameters and does not fit a single node. This configuration
keeps the shapes that drive the kernels and the memory of one layer, the 64 heads of width 512, the
window of 128, the compression schedule with ratios 2 then 1, the frozen 32-head indexer with
top-512, the intermediate size of the experts and one Engram table, and shrinks the rest: six
layers, eight routed experts and a small Engram vocabulary. The weights are random. The run checks
that the training path holds on eight GPUs and that the loss goes down; it says nothing about the
numerics of the released model.

The Engram table is split by rows over the ranks, as the tables of the release have to be: every
rank keeps its rows and answers the lookups of all the ranks through all-to-all.

Nothing is saved: the run is a test.

It is not wired into the CI matrix yet; run it by hand from the root of the repository:

    torchrun --nproc-per-node 8 xtuner/v1/train/cli/sft.py --config ci/config/deepseek_v41_flash.py

``DEEPSEEK_V41_PATH`` is a directory with the tokenizer of the release, ``ALPACA_PATH`` a dataset
directory.
"""

import os

from xtuner.v1.config import AdamWConfig, FSDPConfig, LRConfig
from xtuner.v1.datasets import OpenaiTokenizeFunctionConfig
from xtuner.v1.datasets.config import DataloaderConfig, DatasetConfig
from xtuner.v1.loss import CELossConfig
from xtuner.v1.model.moe.deepseek_v41 import DeepseekV41Config, DeepseekV41MTPConfig
from xtuner.v1.module.attention.csa2.config import DEFAULT_ROPE_SCALING, CSA2Config
from xtuner.v1.module.decoder_layer.deepseek_v41.engram import EngramConfig
from xtuner.v1.module.decoder_layer.deepseek_v41.hc import SinglePassHCConfig
from xtuner.v1.module.decoder_layer.moe_decoder_layer import MoEActFnConfig
from xtuner.v1.module.router.noaux_router import NoAuxRouterConfig
from xtuner.v1.train import TrainerConfig


# The tokenizer of the release: the chat template and the Engram hashing need it.
DEEPSEEK_V41_PATH = os.environ["DEEPSEEK_V41_PATH"]
ALPACA_PATH = os.environ["ALPACA_PATH"]
# With EP_SIZE > 1 the routed experts are split over the ranks of the expert group.
EP_SIZE = int(os.environ.get("EP_SIZE", "1"))
# Optional fixed row count of the FP32 projections that decide routing and mixing (zero: the release's
# arithmetic); the SFT example documents it.
BLOCK = int(os.environ.get("PROJECTION_BLOCK_SIZE", "0"))
# With SP_SIZE > 1 every row is split over that many GPUs (sequence parallelism).
SP_SIZE = int(os.environ.get("SP_SIZE", "1"))
ENABLE_MTP = os.environ.get("ENABLE_MTP", "0").lower() in ("1", "true", "yes", "on")
FREEZE_BACKBONE = os.environ.get("FREEZE_BACKBONE", "0").lower() in ("1", "true", "yes", "on")

model_cfg = DeepseekV41Config(
    vocab_size=129280,
    max_position_embeddings=1048576,
    pad_token_id=2,
    eos_token_id=1,
    num_hidden_layers=6,
    hidden_size=5120,
    intermediate_size=2304,
    moe_intermediate_size=2304,
    rms_norm_eps=1e-20,
    swiglu_limit=10.0,
    moe_act_fn_cfg=MoEActFnConfig(act_type="clamped_swiglu_fp32", clip_limit=10.0),
    attention=CSA2Config(
        num_attention_heads=64,
        head_dim=512,
        qk_rope_head_dim=64,
        q_lora_rank=1280,
        o_lora_rank=1024,
        o_groups=8,
        sliding_window=128,
        rms_norm_eps=1e-20,
        rope_theta=10000,
        rope_scaling=DEFAULT_ROPE_SCALING,
        compress_ratios=[0, 0, 2, 2, 1, 1] + ([0, 0, 0] if ENABLE_MTP else []),
        compress_rope_theta=160000,
        kv_source_layer_ids=[2, 4],
        index_source_layer_ids=[2, 4, 5],
        index_n_heads=32,
        index_head_dim=128,
        index_topk=512,
        candidate_source_layer_id=4,
        candidate_topk_blocks=2048,
        candidate_block_size=8,
        sparse_attn_backend=os.environ.get("SPARSE_ATTN_BACKEND", "torch").strip().lower(),
    ),
    n_routed_experts=8,
    n_shared_experts=1,
    num_experts_per_tok=6,
    router=NoAuxRouterConfig(
        n_group=1,
        topk_group=1,
        scoring_func="sqrtsoftplus",
        norm_topk_prob=True,
        router_scaling_factor=1.5,
        router_bias_update_speed=0.0,
    ),
    balancing_loss_cfg=None,
    # Optional fixed row count for the FP32 projections that decide routing and mixing; zero keeps
    # the arithmetic of the release.
    hc=SinglePassHCConfig(hc_mult=4, hc_eps=1e-6, hc_sinkhorn_iters=20, projection_block_size=BLOCK),
    router_projection_block_size=BLOCK,
    # One table, with a vocabulary small enough for a single node. The release hashes into a
    # vocabulary of 16 million, which makes its tables 384 million rows long.
    engram=EngramConfig(
        layer_ids=[1],
        num_embeddings=[2_500_000],
        max_ngram_size=4,
        vocab_size=100_000,
        n_heads=8,
        head_dim=256,
        pad_token_id=2,
        compressed_vocab_size=99092,
        tokenizer_path=DEEPSEEK_V41_PATH,
        dspark=DeepseekV41MTPConfig(
            num_layers=3,
            block_size=5,
            noise_token_id=128799,
            target_layer_ids=[3, 4, 5],
            markov_rank=256,
            n_routed_experts=8,
            num_experts_per_tok=3,
            num_anchors=int(os.environ.get("MTP_NUM_ANCHORS", "4")),
        )
        if ENABLE_MTP
        else None,
        freeze_backbone=FREEZE_BACKBONE,
        initializer_range=0.02,
    ),
    dspark=DeepseekV41MTPConfig(
        num_layers=3,
        block_size=5,
        noise_token_id=128799,
        target_layer_ids=[3, 4, 5],
        markov_rank=256,
        n_routed_experts=8,
        num_experts_per_tok=3,
        num_anchors=int(os.environ.get("MTP_NUM_ANCHORS", "4")),
    )
    if ENABLE_MTP
    else None,
    freeze_backbone=FREEZE_BACKBONE,
    initializer_range=0.02,
)
model_cfg.ep_size = EP_SIZE

loss_cfg = CELossConfig(mode="chunk")
model_cfg.lm_loss_cfg = loss_cfg

dataset_config = [
    {
        "dataset": DatasetConfig(name="alpaca", anno_path=ALPACA_PATH, sample_ratio=1.0),
        "tokenize_fn": OpenaiTokenizeFunctionConfig(chat_template="deepseek-v4.1", max_length=2048),
    }
]
dataloader_config = DataloaderConfig(
    dataset_config_list=dataset_config,
    pack_max_length=4096,
    pack_chunk_size=10000,
    pack_workers=4,
    global_pack=True,
    group_by_length=True,
    num_workers=4,
)

trainer = TrainerConfig(
    model_cfg=model_cfg,
    load_from=None,  # random weights
    tokenizer_path=DEEPSEEK_V41_PATH,
    optim_cfg=AdamWConfig(lr=1e-4),
    dataloader_cfg=dataloader_config,
    lr_cfg=LRConfig(lr_type="cosine", lr_min=1e-6),
    loss_cfg=loss_cfg,
    fsdp_cfg=FSDPConfig(torch_compile=False, cpu_offload=False, ep_size=EP_SIZE),
    global_batch_size=8,
    total_step=int(os.environ.get("TOTAL_STEP", "20")),
    intra_layer_micro_batch=1,
    sp_size=SP_SIZE,
    work_dir=os.environ.get("WORK_DIR", "work_dirs/deepseek_v41_flash_smoke"),
    seed=0,
    profile_step=3,
    debug_skip_save=True,
)
