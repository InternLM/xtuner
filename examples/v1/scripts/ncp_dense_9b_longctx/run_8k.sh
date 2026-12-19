#!/usr/bin/env bash
# NCP Dense 9B 8K training launcher (from-scratch pretraining or 8K SFT).
#   DATA_PATH=/path/to/packed-8k WORK_DIR=/path/to/work \
#   [INIT_CHECKPOINT=/path/to/hf] NNODES=1 NPROC_PER_NODE=8 bash .../run_8k.sh
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../../.." && pwd)"
cd "${REPO_ROOT}"
export PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
: "${DATA_PATH:?set DATA_PATH to an NCP packed 8K dataset directory}"
export WORK_DIR="${WORK_DIR:-work_dirs/ncp_dense_9b_8k}"
export NNODES="${NNODES:-1}"
export NPROC_PER_NODE="${NPROC_PER_NODE:-8}"
export NODE_RANK="${NODE_RANK:-0}"
export MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
export MASTER_PORT="${MASTER_PORT:-29501}"
export SP_SIZE="${SP_SIZE:-1}"
export GLOBAL_BATCH_SIZE="${GLOBAL_BATCH_SIZE:-$(( NNODES * NPROC_PER_NODE / SP_SIZE ))}"
export TOTAL_STEP="${TOTAL_STEP:-100}"
export XTUNER_USE_FA3="${XTUNER_USE_FA3:-1}"
mkdir -p "${WORK_DIR}"
torchrun \
  --nnodes "${NNODES}" \
  --nproc-per-node "${NPROC_PER_NODE}" \
  --node-rank "${NODE_RANK}" \
  --master-addr "${MASTER_ADDR}" \
  --master-port "${MASTER_PORT}" \
  -m xtuner.v1.train.cli.sft \
  --config examples/v1/config/ncp_dense_9b_8k.py \
  2>&1 | tee -a "${WORK_DIR}/node_${NODE_RANK}.log"
