#!/usr/bin/env bash
# Before running, activate a Python environment with the training dependencies and torchrun.
# Export DEEPSEEK_V41_MODEL_PATH and VL_DATA_PATH. Set VL_MEDIA_ROOT for relative image paths.
# Set GPU visibility and other site-specific runtime settings externally.
# XTUNER_PATH defaults to this repository and is prepended to PYTHONPATH.
# This launcher does not set machine-specific paths or activate an environment.
set -euo pipefail

# DeepSeek-V4.1-Flash VL SFT on the same 4+3 checkpoint as sft_deepseek_v41_tiny.sh.
# Freeze the vision tower, projector and language backbone while training DSpark.

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
SCRIPT_PATH="${SCRIPT_DIR}/$(basename "$0")"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
cd "${REPO_ROOT}"
XTUNER_PATH="${XTUNER_PATH:-${REPO_ROOT}}"
export PYTHONPATH="${XTUNER_PATH}${PYTHONPATH:+:${PYTHONPATH}}"

: "${DEEPSEEK_V41_MODEL_PATH:?Set DEEPSEEK_V41_MODEL_PATH to the reduced HF checkpoint}"
: "${VL_DATA_PATH:?Set VL_DATA_PATH to the image-text annotations}"
if [[ "${NNODES:-1}" != "1" ]]; then
  : "${NODE_RANK:?Set a different NODE_RANK on each node}"
  : "${MASTER_ADDR:?Set MASTER_ADDR to the address of node 0}"
fi

export CONFIG_PATH="${CONFIG_PATH:-examples/v1/config/sft_deepseek_v41_vl.py}"
export WORK_DIR="${WORK_DIR:-work_dirs/sft_deepseek_v41_vl/tiny}"
export NNODES="${NNODES:-1}"
export NPROC_PER_NODE="${NPROC_PER_NODE:-8}"
export NODE_RANK="${NODE_RANK:-0}"
export MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
export MASTER_PORT="${MASTER_PORT:-29701}"

export EP_SIZE="${EP_SIZE:-8}"
export SP_SIZE="${SP_SIZE:-8}"
export SPARSE_ATTN_BACKEND="${SPARSE_ATTN_BACKEND:-flash_mla_cudnn}"
# Let the config select SDPA for reference arithmetic.
if [[ "${REFERENCE_NUMERICS:-0}" == "0" ]]; then
  export VISION_ATTN_IMPL="${VISION_ATTN_IMPL:-flash_attention}"
fi

export DATASET_SAMPLE_RATIO="${DATASET_SAMPLE_RATIO:-1.0}"
# Keep complete image spans when packing image-text examples.
# For mixed lengths, set PACK_LENGTH_BUCKETS=16384,32768 to keep each global batch at one width.
widths="${PACK_LENGTH_BUCKETS:-16384}"
export PACK_MAX_LENGTH="${PACK_MAX_LENGTH:-${widths##*,}}"
export SAMPLE_MAX_LENGTH="${SAMPLE_MAX_LENGTH:-${PACK_MAX_LENGTH}}"
# Limit the padded pixels per image. VL_MAX_IMAGE_TOKENS independently bounds the language span.
export VL_MAX_PIXELS="${VL_MAX_PIXELS:-1048576}"
# Keep eight packed rows per update across one or two nodes.
export GLOBAL_BATCH_SIZE="${GLOBAL_BATCH_SIZE:-8}"
export TOTAL_STEP="${TOTAL_STEP:-20}"

export ENABLE_MTP="${ENABLE_MTP:-1}"
export FREEZE_BACKBONE="${FREEZE_BACKBONE:-${ENABLE_MTP}}"
export FREEZE_ENGRAM_TABLES="${FREEZE_ENGRAM_TABLES:-1}"
export MTP_NUM_ANCHORS="${MTP_NUM_ANCHORS:-16}"
# Optional MTP_TOKENS_PER_ANCHOR=1024 budgets anchors by supervision and covers packed documents first.
# MTP_PRIORITIZE_SPANS=1 also spreads anchors across contiguous supervised spans without increasing the budget.
# MTP_ANCHOR_MODE defaults to dynamic for training and fixed with REFERENCE_NUMERICS=1.
export MTP_ANCHOR_SEED="${MTP_ANCHOR_SEED:-101}"
export REFERENCE_NUMERICS="${REFERENCE_NUMERICS:-0}"

export FP32_REDUCE="${FP32_REDUCE:-1}"
export FP32_LM_HEAD="${FP32_LM_HEAD:-1}"
# With spare GPU memory, try RECOMPUTE_RATIO=0 and SWAP_OPTIMIZER=0 for draft training.
export RECOMPUTE_RATIO="${RECOMPUTE_RATIO:-1.0}"
export TORCH_COMPILE="${TORCH_COMPILE:-0}"
export LOSS_CHUNK_SIZE="${LOSS_CHUNK_SIZE:-1024}"
export OPTIMIZER="${OPTIMIZER:-muon}"
export LR="${LR:-3e-5}"
export LR_TYPE="${LR_TYPE:-constant}"
export WEIGHT_DECAY="${WEIGHT_DECAY:-0.01}"
export SWAP_OPTIMIZER="${SWAP_OPTIMIZER:-1}"
export SWAP_OPTIMIZER_GIB="${SWAP_OPTIMIZER_GIB:-6}"
if [[ -z "${CHECKPOINT_INTERVAL:-}${SNAPSHOT_INTERVAL:-}${HF_INTERVAL:-}" ]]; then
  export DEBUG_SKIP_SAVE="${DEBUG_SKIP_SAVE:-1}"
fi

export XTUNER_GC_ENABLE="${XTUNER_GC_ENABLE:-1}"

export PROFILE_TIME="${PROFILE_TIME:-0}"
export PROFILE_MEMORY="${PROFILE_MEMORY:-0}"
export PROFILE_STEP="${PROFILE_STEP:-8}"

mkdir -p "${WORK_DIR}"
if [[ "${NODE_RANK}" == "0" ]]; then
  cp -f "${SCRIPT_PATH}" "${WORK_DIR}/$(basename "${SCRIPT_PATH}")"
  cp -f "${CONFIG_PATH}" "${WORK_DIR}/$(basename "${CONFIG_PATH}")"
fi

current_time=$(date "+%m%d%H%M%S")
env | grep -E '^(DEEPSEEK_V41_MODEL_PATH|VL_DATA_PATH|VL_MEDIA_ROOT|VL_MIN_PIXELS|VL_MAX_PIXELS|VL_MAX_IMAGE_TOKENS|CACHE_TAG|DATASET_SAMPLE_RATIO|CONFIG_PATH|WORK_DIR|NNODES|NPROC_PER_NODE|NODE_RANK|MASTER_ADDR|MASTER_PORT|SAMPLE_MAX_LENGTH|PACK_MAX_LENGTH|PACK_LENGTH_BUCKETS|GLOBAL_BATCH_SIZE|TOTAL_STEP|EP_SIZE|SP_SIZE|SPARSE_ATTN_BACKEND|VISION_ATTN_IMPL|ENABLE_MTP|FREEZE_BACKBONE|FREEZE_ENGRAM_TABLES|MTP_NUM_ANCHORS|MTP_TOKENS_PER_ANCHOR|MTP_PRIORITIZE_SPANS|MTP_ANCHOR_MODE|MTP_ANCHOR_SEED|REFERENCE_NUMERICS|FP32_REDUCE|FP32_LM_HEAD|RECOMPUTE_RATIO|TORCH_COMPILE|LOSS_CHUNK_SIZE|OPTIMIZER|LR|LR_TYPE|WEIGHT_DECAY|SWAP_OPTIMIZER|SWAP_OPTIMIZER_GIB|DEBUG_SKIP_SAVE|PROFILE_[A-Z0-9_]+)=' | sort

torchrun \
  --nnodes "${NNODES}" \
  --nproc-per-node "${NPROC_PER_NODE}" \
  --node-rank "${NODE_RANK}" \
  --master-addr "${MASTER_ADDR}" \
  --master-port "${MASTER_PORT}" \
  xtuner/v1/train/cli/sft.py \
  --config "${CONFIG_PATH}" \
  2>&1 | tee -a "${WORK_DIR}/training_log_${current_time}_${NODE_RANK}.txt"
