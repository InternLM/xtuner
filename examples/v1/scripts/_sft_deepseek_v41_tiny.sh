#!/usr/bin/env bash
# Shared settings for the text and VL launchers. Run one of the two public scripts.
set -euo pipefail

: "${DEEPSEEK_V41_MODEL_PATH:?Set DEEPSEEK_V41_MODEL_PATH to the reduced HF checkpoint}"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
XTUNER_PATH="${XTUNER_PATH:-${REPO_ROOT}}"
cd "${XTUNER_PATH}"
export PYTHONPATH="${PWD}${PYTHONPATH:+:${PYTHONPATH}}"

export NNODES="${NNODES:-1}"
export NPROC_PER_NODE="${NPROC_PER_NODE:-8}"
if [[ "${NNODES}" != 1 ]]; then
  : "${NODE_RANK:?Set a different NODE_RANK on each node}"
  : "${MASTER_ADDR:?Set MASTER_ADDR to the address of node 0}"
fi
export NODE_RANK="${NODE_RANK:-0}"
export MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"

# Keep eight packed rows per update when scaling from one to two nodes.
export EP_SIZE="${EP_SIZE:-8}"
export SP_SIZE="${SP_SIZE:-8}"
export GLOBAL_BATCH_SIZE="${GLOBAL_BATCH_SIZE:-8}"
export TOTAL_STEP="${TOTAL_STEP:-20}"
export DATASET_SAMPLE_RATIO="${DATASET_SAMPLE_RATIO:-1.0}"
export SPARSE_ATTN_BACKEND="${SPARSE_ATTN_BACKEND:-flash_mla_cudnn}"
export ENABLE_MTP="${ENABLE_MTP:-1}"
export FREEZE_BACKBONE="${FREEZE_BACKBONE:-${ENABLE_MTP}}"
export FREEZE_ENGRAM_TABLES="${FREEZE_ENGRAM_TABLES:-1}"
export MTP_NUM_ANCHORS="${MTP_NUM_ANCHORS:-16}"
export MTP_ANCHOR_SEED="${MTP_ANCHOR_SEED:-101}"
export REFERENCE_NUMERICS="${REFERENCE_NUMERICS:-0}"
export FP32_REDUCE="${FP32_REDUCE:-1}"
export FP32_LM_HEAD="${FP32_LM_HEAD:-1}"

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

for key in NNODES NPROC_PER_NODE SP_SIZE EP_SIZE GLOBAL_BATCH_SIZE TOTAL_STEP MASTER_PORT; do
  [[ "${!key}" =~ ^[1-9][0-9]*$ ]] || { echo "Expected a positive integer for ${key}" >&2; exit 2; }
done
world_size=$((NNODES * NPROC_PER_NODE))
if [[ ! "${NODE_RANK}" =~ ^(0|[1-9][0-9]*)$ ]] || (( NODE_RANK >= NNODES || MASTER_PORT > 65535 )); then
  echo "Invalid NODE_RANK or MASTER_PORT" >&2
  exit 2
fi
if (( world_size % SP_SIZE || world_size % EP_SIZE || GLOBAL_BATCH_SIZE % (world_size / SP_SIZE) )); then
  echo "SP_SIZE and EP_SIZE must divide the world size. GLOBAL_BATCH_SIZE must be divisible by the DP size." >&2
  exit 2
fi

mkdir -p "${WORK_DIR}"
if [[ "${NODE_RANK}" == 0 ]]; then
  cp -f "${SCRIPT_DIR}/$(basename "$0")" "${BASH_SOURCE[0]}" "${CONFIG_PATH}" "${WORK_DIR}/"
fi
current_time=$(date "+%m%d%H%M%S")
log="${WORK_DIR}/training_log_${current_time}_${NODE_RANK}.txt"
# Record just the training settings. The caller's other environment variables stay private.
settings=(
  DEEPSEEK_V41_MODEL_PATH "${data_settings[@]}" CONFIG_PATH WORK_DIR
  NNODES NPROC_PER_NODE NODE_RANK MASTER_ADDR MASTER_PORT SP_SIZE EP_SIZE GLOBAL_BATCH_SIZE
  TOTAL_STEP DATASET_SAMPLE_RATIO PACK_MAX_LENGTH SAMPLE_MAX_LENGTH SPARSE_ATTN_BACKEND
  ENABLE_MTP FREEZE_BACKBONE FREEZE_ENGRAM_TABLES MTP_NUM_ANCHORS MTP_ANCHOR_SEED REFERENCE_NUMERICS
  FP32_REDUCE FP32_LM_HEAD OPTIMIZER LR LR_TYPE WEIGHT_DECAY SWAP_OPTIMIZER SWAP_OPTIMIZER_GIB
  DEBUG_SKIP_SAVE PROFILE_TIME PROFILE_MEMORY PROFILE_STEP
)
for key in "${settings[@]}"; do
  if [[ -v "${key}" ]]; then printf '%s=%s\n' "${key}" "${!key}"; fi
done | tee -a "${log}"

torchrun \
  --nnodes "${NNODES}" \
  --nproc-per-node "${NPROC_PER_NODE}" \
  --node-rank "${NODE_RANK}" \
  --master-addr "${MASTER_ADDR}" \
  --master-port "${MASTER_PORT}" \
  xtuner/v1/train/cli/sft.py \
  --config "${CONFIG_PATH}" \
  2>&1 | tee -a "${log}"
