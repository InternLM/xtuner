#!/usr/bin/env bash
# Minimal external launcher for NCP Dense 9B long-context SFT (single stage).
#
# Stage 1 (64K):
#   NCP_STAGE=1 NCP_MODEL_PATH=/path/to/base-ncp-hf NCP_PACK_PATH=/path/to/packed-64k \
#   WORK_DIR=/path/to/work NNODES=1 NPROC_PER_NODE=8 bash .../run_sft.sh
#
# Stage 2 (256K, 16 GPUs / 2 nodes with SP16):
#   NCP_STAGE=2 START_STAGE2_FROM=/path/to/stage1-hf NCP_PACK_PATH=/path/to/packed-256k \
#   WORK_DIR=/path/to/work NNODES=2 NODE_RANK=$RANK NPROC_PER_NODE=8 \
#   MASTER_ADDR=$RANK0_IP bash .../run_sft.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../../.." && pwd)"
cd "${REPO_ROOT}"
export PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"

export NCP_STAGE="${NCP_STAGE:-1}"
case "${NCP_STAGE}" in 1|2) ;; *) echo "NCP_STAGE must be 1 or 2" >&2; exit 2 ;; esac
: "${NCP_PACK_PATH:?set NCP_PACK_PATH to a packed dataset directory containing manifest.json}"
: "${WORK_DIR:?set WORK_DIR to an absolute output directory}"
export WORK_DIR
export NCP_PACK_PATH

if [[ "${NCP_STAGE}" == "1" ]]; then
  : "${NCP_MODEL_PATH:?set NCP_MODEL_PATH to the base NCP Dense 9B HF checkpoint}"
  export INIT_CHECKPOINT="${NCP_MODEL_PATH}"
else
  if [[ -n "${START_STAGE2_FROM:-}" ]]; then
    export NCP_MODEL_PATH="${START_STAGE2_FROM}"
  fi
  : "${NCP_MODEL_PATH:?set START_STAGE2_FROM (or NCP_MODEL_PATH) to the stage-1 HF export}"
  if [[ -z "${DIRECT_STAGE2:-}" ]]; then
    if ! "${PYTHON_BIN:-python3}" - "${NCP_MODEL_PATH}/config.json" <<'PY'
import json, sys
cfg = json.load(open(sys.argv[1]))
rope = cfg.get("rope_parameters") or cfg.get("rope_scaling") or {}
raise SystemExit(0 if cfg.get("max_position_embeddings") == 65536 and rope.get("factor") == 8 else 1)
PY
    then
      echo "warning: stage-2 initialization does not look like the 64K/YaRN8 stage-1 export; setting DIRECT_STAGE2=1" >&2
      export DIRECT_STAGE2=1
    fi
  fi
fi

export NNODES="${NNODES:-1}"
export NPROC_PER_NODE="${NPROC_PER_NODE:-8}"
export NODE_RANK="${NODE_RANK:-0}"
export MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
export MASTER_PORT="${MASTER_PORT:-29500}"
export SP_SIZE="${SP_SIZE:-$([[ "${NCP_STAGE}" == 1 ]] && echo 8 || echo 16)}"
export GLOBAL_BATCH_SIZE="${GLOBAL_BATCH_SIZE:-$(( NNODES * NPROC_PER_NODE / SP_SIZE ))}"
export TOTAL_STEP="${TOTAL_STEP:-$([[ "${NCP_STAGE}" == 1 ]] && echo 4768 || echo 1414)}"
export SEED="${SEED:-42}"
export NCP_MODEL_COMPILE="${NCP_MODEL_COMPILE:-1}"
export XTUNER_USE_FA3="${XTUNER_USE_FA3:-1}"
export NCP_DENSE_9B_STRICT_GUARD="${NCP_DENSE_9B_STRICT_GUARD:-0}"
export XTUNER_HF_IMPL="${XTUNER_HF_IMPL:-false}" XTUNER_USE_FA3="${XTUNER_USE_FA3:-1}" XTUNER_MUON_USE_TRITON=0
export XTUNER_CHUNK_GRAD_ACCUMULATION="${XTUNER_CHUNK_GRAD_ACCUMULATION:-true}" NCP_AUX_LOSS_CHUNK_SIZE="${NCP_AUX_LOSS_CHUNK_SIZE:-1024}"
export PYTORCH_ALLOC_CONF="${PYTORCH_ALLOC_CONF:-expandable_segments:True}" PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export XTUNER_GDN_CUSTOM_OP=1 XTUNER_GDN_FUSED_QK_L2=1 XTUNER_GDN_FUSED_NORM_GATE=1
export NCP_DENSE_9B_CACHE_CROSS_SOURCE_RMS=0 NCP_DENSE_9B_TRITON_DUAL_CROSS_MUDD=0
export NCP_DENSE_9B_TORCH_RMS=1 NCP_DENSE_9B_MUDD_RMS=1 NCP_DENSE_9B_GDN_TORCH_INPUT_NORM=1
export NCP_DENSE_9B_PACKED_SP_COMM=0 NCP_DENSE_9B_FUSED_MUDD_MIX=0
export NCP_DENSE_9B_SELF_RMS_STATS=0 NCP_DENSE_9B_GDN_MERGED_Q_PROJ=0
export NCP_DENSE_9B_NATIVE_RMS_BACKWARD=1 NCP_DENSE_9B_TRITON_SOURCE_SCALE=1
export NCP_DENSE_9B_LOCAL_OUTPUT_SHARD=1 NCP_DENSE_9B_LOCAL_CONCEPT_SP=1
export XTUNER_GDN_L2NORM_STABLE_BUCKET=1 XTUNER_MUDD_SOURCE_SCALE_DYNAMIC_ROWS=1
export FLA_CACHE_MODE="${FLA_CACHE_MODE:-disabled}" XTUNER_DETERMINISTIC=false
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1 TORCH_NCCL_ENABLE_MONITORING=1 TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC=600
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1
export XTUNER_NCP_DENSE_9B_DYNAMIC_SEQUENCE="${XTUNER_NCP_DENSE_9B_DYNAMIC_SEQUENCE:-$([[ "${NCP_STAGE}" == 1 ]] && echo 1 || echo 0)}"
export NCP_SHUFFLE="${NCP_SHUFFLE:-false}"

CONFIG_PATH="${CONFIG_PATH:-examples/v1/config/ncp_dense_9b_muon_s1s2.py}"
mkdir -p "${WORK_DIR}"
echo "NCP_STAGE=${NCP_STAGE} WORLD=$((NNODES * NPROC_PER_NODE)) SP=${SP_SIZE} GBS=${GLOBAL_BATCH_SIZE} STEPS=${TOTAL_STEP}"
echo "NCP_MODEL_PATH=${NCP_MODEL_PATH}"
echo "NCP_PACK_PATH=${NCP_PACK_PATH}"

"${PYTHON_BIN:-python3}" -m torch.distributed.run \
  --nnodes "${NNODES}" \
  --nproc-per-node "${NPROC_PER_NODE}" \
  --node-rank "${NODE_RANK}" \
  --master-addr "${MASTER_ADDR}" \
  --master-port "${MASTER_PORT}" \
  -m xtuner.v1.train.cli.sft \
  --config "${CONFIG_PATH}" \
  2>&1 | tee -a "${WORK_DIR}/node_${NODE_RANK}.log"
