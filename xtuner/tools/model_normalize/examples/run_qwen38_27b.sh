#!/usr/bin/env bash
# Qwen3.8 27B: FP32 scale computation and reference-guided scale storage.
set -Eeuo pipefail

if [[ $# -ne 1 || ! "$1" =~ ^(bf16|fp8|fp8-sr|all)$ ]]; then
  echo "usage: $0 {bf16|fp8|fp8-sr|all}" >&2
  exit 2
fi
MODE="$1"
: "${SOURCE_DIR:?set SOURCE_DIR to the HF training export}"
: "${OUTPUT_ROOT:?set OUTPUT_ROOT to a separate release directory}"
SHARD_SIZE_GB="${SHARD_SIZE_GB:-4}"

require_file() {
  [[ -f "$1" ]] || { echo "error: missing file: $1" >&2; exit 2; }
}
require_file "${SOURCE_DIR}/config.json"
require_file "${SOURCE_DIR}/model.safetensors.index.json"

# Validate inputs before starting a potentially expensive repack.
if [[ "${MODE}" != bf16 ]]; then
  : "${REFERENCE_DIR:?set REFERENCE_DIR to the verified FP8 reference}"
  require_file "${REFERENCE_DIR}/config.json"
  require_file "${REFERENCE_DIR}/model.safetensors.index.json"
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RUNNER="${SCRIPT_DIR}/../run_model_normalize.sh"
DTYPE_MAP="${DTYPE_MAP:-${SCRIPT_DIR}/reference/qwen38_27b_fp8_dtypes.json}"
require_file "${DTYPE_MAP}"
EXTRA_ARGS=(--dtype-map "${DTYPE_MAP}")
if [[ -n "${BASE_MODEL_DIR:-}" ]]; then
  EXTRA_ARGS+=(--base-model-dir "${BASE_MODEL_DIR}")
fi

if [[ "${MODE}" == bf16 || "${MODE}" == all ]]; then
  bash "${RUNNER}" repack \
    --source "${SOURCE_DIR}" \
    --output "${OUTPUT_ROOT}/hf_bf16" \
    --shard-size-gb "${SHARD_SIZE_GB}" \
    "${EXTRA_ARGS[@]}"
fi
if [[ "${MODE}" == fp8 || "${MODE}" == all ]]; then
  bash "${RUNNER}" to-fp8 \
    --source "${SOURCE_DIR}" \
    --output "${OUTPUT_ROOT}/hf_fp8" \
    --reference "${REFERENCE_DIR}" \
    --scale-compute-dtype float32 \
    --rounding rtn \
    --block-size "${BLOCK_SIZE:-128}" \
    --shard-size-gb "${SHARD_SIZE_GB}" \
    --max-save-workers "${MAX_SAVE_WORKERS:-4}" \
    "${EXTRA_ARGS[@]}"
fi
if [[ "${MODE}" == fp8-sr || "${MODE}" == all ]]; then
  bash "${RUNNER}" to-fp8 \
    --source "${SOURCE_DIR}" \
    --output "${OUTPUT_ROOT}/hf_fp8_sr" \
    --reference "${REFERENCE_DIR}" \
    --scale-compute-dtype float32 \
    --rounding sr \
    --sr-seed "${SR_SEED:-0}" \
    --block-size "${BLOCK_SIZE:-128}" \
    --shard-size-gb "${SHARD_SIZE_GB}" \
    --max-save-workers "${MAX_SAVE_WORKERS:-4}" \
    "${EXTRA_ARGS[@]}"
fi
