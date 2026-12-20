# NCP Dense 9B Long-Context SFT (64K → 256K) and 8K Recipe

Training recipes for **NCP Dense 9B** on the xtuner v1 stack (FSDP2 + sequence
parallel, Muon optimizer, `torch.compile`). Two long-context SFT stages are
provided, plus a separate 8K recipe for from-scratch pretraining or 8K SFT.

| Stage | Sequence length | Typical layout | Description |
|---|---|---|---|
| 1 | 64K | SP8, one 8-GPU node (or more) | Mid-length adaptation from the base checkpoint |
| 2 | 256K | SP16 on 2× 8-GPU nodes, or SP8 on 2 nodes / 8×H200 | Full-window long-context SFT |
| 8K | 8K | SP1 (or SP2/4/8) | From-scratch pretraining or short-context SFT |

## Requirements

- Python 3.11+ (see `pyproject.toml`; validated with Python 3.12).
- PyTorch `2.9.1` + CUDA 12.8, Triton 3.5.x, Hopper-class GPUs
  (H100/H200, ≥80 GB). `worker.sh` warns on minor version drift; other
  versions are not validated.
- `flash-linear-attention==0.5.2` (pulls `fla-core==0.5.2` and requires
  `causal-conv1d>=1.4.0`), `tilelang==0.1.11`, `transformers==5.17.0`.
  Install with `pip install -e ".[ncp]"` and make sure the environment
  provides flash-attn v3 (`flash_attn_interface`) and `causal_conv1d_cuda`;
  `image_build.sh` / `Dockerfile` build these for Hopper images.
- A complete **NCP Dense 9B** Hugging Face checkpoint: config
  `model_type` is `ncp_dense_9b_v2` or `ncp_dense_9b_v3`, with the custom
  `configuration_ncp_dense_9b_v2.py` / `modeling_ncp_dense_9b_v2.py` and the
  `model.codebooks.*` weights. A vanilla base checkpoint is not sufficient.
  The HF model code must be published alongside the checkpoint; export
  updates its RoPE implementation in place (marker `NCP_YARN_EXPORT_V1`).
- Packed data produced by `xtuner.v1.datasets.ncp_pack` (see below).

## Data format and packing

`NCPPackedDataset` consumes an offline packed directory with `manifest.json`:

```json
{
  "format": "conceptlm_offline_packed_numeric_npy",
  "sequence_length": 65536,
  "rows": 1000,
  "arrays": {
    "token_ids.npy": ["token_ids.npy"],
    "target_ids.npy": ["token_ids.npy"],
    "position_ids.npy": ["position_ids.npy"],
    "loss_mask.npy": ["loss_mask.npy"],
    "max_seqlen.npy": ["max_seqlen.npy"],
    "cu_seqlens_offsets.npy": ["cu_seqlens_offsets.npy"],
    "cu_seqlens_values.npy": ["cu_seqlens_values.npy"]
  }
}
```

Schema contract (`L = sequence_length`):

- `token_ids.npy` / `target_ids.npy`: shape `[rows, L + 1]`; the two arrays must
  match (they may alias the same file). Every row stores one extra trailing
  token because causal shifting consumes the first source token.
- `position_ids.npy`: shape `[rows, L + 1]`; values reset to `0` at every
  document boundary and the final unused entry is `0`.
- `loss_mask.npy`: shape `[rows, L]` (`uint8`, 1 = supervise, 0 = ignore);
  masked entries become `IGNORE_INDEX` in the shifted labels. Cross-document
  next-token targets must be masked.
- `cu_seqlens_offsets.npy`: shape `[rows + 1]`; each row has at least two
  boundaries. `cu_seqlens_values.npy`: flattened per-row document boundaries,
  starting at `0` and ending at `L` with strictly increasing positive lengths.
- `max_seqlen.npy`: shape `[rows]`; must equal the maximum document length of
  that row. The dataset validates all of these constraints on construction and
  row access.

Pack pre-tokenized documents from JSONL (`tokens`/`input_ids`/`token_ids` and
optional `loss_mask`; one document per line):

```bash
python -m xtuner.v1.datasets.ncp_pack \
  --input docs.jsonl --output /path/to/packed-64k --sequence-length 65536
# 8K recipe: --sequence-length 8192
```

Documents longer than `L` are split into separate documents; a trailing
partial row that cannot reach exactly `L` tokens is dropped. The packer masks
the cross-document target at every boundary and the unused final target slot.
If your documents carry SFT `loss_mask`, pass it through JSONL so prompt tokens
are not supervised.

## Launching (recommended external entry points)

`run_sft.sh` is the minimal launcher and does not require internal scheduler
settings or the strict recipe guard:

```bash
# Stage 1: 64K SFT, single 8-GPU node (adjust SP_SIZE/GLOBAL_BATCH_SIZE as needed)
export NCP_STAGE=1
export NCP_MODEL_PATH=/path/to/base-ncp-dense-9b-hf
export NCP_PACK_PATH=/path/to/packed-64k
export WORK_DIR=/path/to/outputs/stage1
NNODES=1 NPROC_PER_NODE=8 SP_SIZE=8 GLOBAL_BATCH_SIZE=1 TOTAL_STEP=4768 \
  bash examples/v1/scripts/ncp_dense_9b_longctx/run_sft.sh

# Stage 2: 256K SFT (16 GPUs, SP16; run on each node with its own NODE_RANK)
export NCP_STAGE=2
export START_STAGE2_FROM=/path/to/outputs/stage1-hf-export
export NCP_PACK_PATH=/path/to/packed-256k
export WORK_DIR=/path/to/outputs/stage2
NNODES=2 NODE_RANK=$RANK NPROC_PER_NODE=8 SP_SIZE=16 GLOBAL_BATCH_SIZE=1 \
  MASTER_ADDR=$RANK0_IP TOTAL_STEP=1414 \
  bash examples/v1/scripts/ncp_dense_9b_longctx/run_sft.sh
```

For a standalone Stage 2 from a non-stage-1 checkpoint export, set
`DIRECT_STAGE2=1`. Stage 2 accepts `SP_SIZE` 8, 16 or 32 (the recipe default is
SP16; SP8 uses more per-GPU memory). The 8K recipe uses the same packed schema:

```bash
DATA_PATH=/path/to/packed-8k WORK_DIR=/path/to/outputs/8k \
INIT_CHECKPOINT=/path/to/base-ncp-dense-9b-hf \
NNODES=1 NPROC_PER_NODE=8 SP_SIZE=1 GLOBAL_BATCH_SIZE=8 TOTAL_STEP=500 \
  bash examples/v1/scripts/ncp_dense_9b_longctx/run_8k.sh
```

`run_8k.sh` runs `examples/v1/config/ncp_dense_9b_8k.py`; omit
`INIT_CHECKPOINT` for from-scratch pretraining. For SFT, pack tokenized samples
with masks via `ncp_pack.py` and set `LR=6e-5` (the default `8e-4` is the
from-scratch LR).

### Advanced launcher (`worker.sh`)

`worker.sh` is the original two-stage orchestration script with compile
warmup, recipe stamps and checkpoint verification. It supports `NCP_STAGES=1`,
`2`, `1,2`, `NPROC_PER_NODE` (default 8), `GLOBAL_BATCH_SIZE` (default one pack
per DP replica), `GLOBAL_BATCH_TOKENS`, `STAGE1/2_STEPS`,
`STAGE1/2_GLOBAL_BATCH_SIZE`, `STAGE1/2_SP_SIZE`, `STAGE1/2_CHECKPOINT_INTERVAL`,
`STAGE1/2_MICRO_BATCH_SIZE`, `STAGE1/2_SHUFFLE`,
`STAGE1/2_RESHARD_AFTER_FORWARD`, `STAGE1/2_NO_SYNC`,
`STAGE1/2_MUON_ENABLE_ALL2ALL`, `START_STAGE2_FROM`, `DIRECT_STAGE2`,
`PERF_ONLY`, `RECOMPUTE_RATIO`, `NCP_MODEL_COMPILE`, `AUTO_RESUME`,
`CHECKPOINT_INTERVAL`, `LOSS_CHUNK_SIZE`, `NCP_SHUFFLE`, `HSDP_SHARDING_SIZE`,
`DATALOADER_WORKERS`, `PROFILE_STEP`, `YARN_BETA_FAST/SLOW`, `YARN_MSCALE`,
`YARN_MSCALE_ALL_DIM`, `NCP_OPT_PROFILE` (`infra` default or `reference`
numerical-reference kernels), `FLA_CACHE_MODE`,
`XTUNER_GDN_FWD_H_BLOCKLIST`, `XTUNER_USE_FA3`, `FLA_SITE`,
`NCP_DENSE_9B_STRICT_GUARD`, `NCP_DENSE_9B_SKIP_ENV_CHECK` and the
`XTUNER_NCP_DENSE_9B_DYNAMIC_SEQUENCE` / `XTUNER_STAGE*_COMPILE_WARMUP*`
switches. Single-node Stage 1:

```bash
INIT_CHECKPOINT=/path/to/base-hf DATA_ROOT=/path/to/packed OUTPUT_ROOT=/path/to/outputs \
RUN_ID=stage1 RUN_DIR=/path/to/outputs/run-stage1 NCP_STAGES=1 \
NNODES=1 NODE_RANK=0 MASTER_ADDR=127.0.0.1 RUN_MASTER_PORT=29531 \
  bash examples/v1/scripts/ncp_dense_9b_longctx/worker.sh
```

`worker.sh` defaults Stage 1/Stage 2 data to `$DATA_ROOT/stage1-64k` and
`$DATA_ROOT/stage2-256k`; override with `STAGE1_DATA` / `STAGE2_DATA`.
For paired `NCP_STAGES=1,2`, Stage 2 inherits the completed Stage 1 export from
`$OUTPUT_ROOT/stage1/work_dir`; `START_STAGE2_FROM` is only for standalone
`NCP_STAGES=2`. `INIT_CHECKPOINT` is unused by Stage 2.

## Compile warmup

When `XTUNER_STAGE1_COMPILE_WARMUP=1` / `XTUNER_STAGE2_COMPILE_WARMUP=1`
(default), `worker.sh` generates a `ncp_compile_warmup_v1` plan from the active
packed dataset (`manifest_sha256`, row 0, 2 repetitions) under `RUN_DIR` and
passes it to the trainer. You can supply your own plan with
`XTUNER_COMPILE_WARMUP_PLAN` or generate one with:

```bash
python examples/v1/scripts/ncp_dense_9b_longctx/training_guard.py make-warmup-plan \
  --data /path/to/independent-packed --output warmup.json \
  --sequence-length 65536 --sp-size 8 --rows 0 --repetitions 2
```

Warmup replays rows without advancing optimizer/scheduler/step state; a missing
or mismatched plan only logs a warning and skips warmup. `run_sft.sh` leaves
warmup disabled unless you set `XTUNER_COMPILE_WARMUP_PLAN`.

## Recipe guard (`training_guard.py`)

The strict optimizer/recipe audit is **opt-in**: set
`NCP_DENSE_9B_STRICT_GUARD=1` (via `worker.sh` or directly) to validate the
961-parameter optimizer contract, recipe stamp, and HF export keys. Without
it the trainer runs with the normal xtuner configuration and checkpoint
mechanism. `worker.sh` still writes/verifies `LONGCTX_RECIPE.json` for resume
consistency; source fingerprints only hash the NCP Dense 9B training files, so
unrelated repository edits do not break resume. Set
`NCP_DENSE_9B_IGNORE_SOURCE_HASH=1` to disable source fingerprinting entirely.

## Tests

```bash
pytest tests/datasets/test_ncp_packed_dataset.py \
       tests/datasets/test_attention_balanced_sampler.py \
       tests/datasets/test_single_sequence_collator.py \
       tests/datasets/test_conceptlm_pretrain_collator.py \
       tests/datasets/test_megatron_indexed.py \
       tests/loss/test_ncp_concept_loss.py \
       tests/model/test_conceptlm_ncp_dense_9b_*.py \
       tests/model/test_ncp_dense_9b_config.py \
       tests/model/test_ncp_yarn_hf_export.py \
       tests/module/attention/test_concept_ncp_dense_9b_gated_deltanet.py \
       tests/ops/test_ncp_dense_9b_mla_attention.py \
       tests/utils/test_ncp_dense_9b_*.py -q
```

GPU/HF-parity tests skip unless `NCP_DENSE_9B_PATH` points to a real
checkpoint (and CUDA is available).

## Validation status

See [`VALIDATION.md`](VALIDATION.md) for the complete 16× H200 validation report
(2026-12-19/20): 8K from-scratch 500 steps, 8K SFT smoke with HF export, 64K
stage-1 50 steps with `hf-50` export, 256K SP16 and SP8 100 steps each with
matching loss (max absolute loss diff 9.78e-3) and validated HF exports, plus
82 passing CPU tests. Remaining release gates: re-run with the production base
checkpoint and pinned FLA/tilelang versions, and add GPU CI cases.
