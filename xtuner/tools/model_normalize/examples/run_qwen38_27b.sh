#!/usr/bin/env bash
# Qwen3.8 27B: FP32 scale computation and reference-guided scale storage.
set -Eeuo pipefail

if [[ $# -ne 1 || ! "$1" =~ ^(bf16|fp8|both)$ ]]; then
  echo "usage: $0 {bf16|fp8|both}" >&2
  exit 2
fi
MODE="$1"
: "${SOURCE_DIR:?set SOURCE_DIR to the HF training export}"
: "${OUTPUT_ROOT:?set OUTPUT_ROOT to a separate release directory}"
: "${SHARD_SIZE_GB:?set SHARD_SIZE_GB after inspecting the reference release (GiB)}"

require_file() {
  [[ -f "$1" ]] || { echo "error: missing file: $1" >&2; exit 2; }
}
require_file "${SOURCE_DIR}/config.json"
require_file "${SOURCE_DIR}/model.safetensors.index.json"

# Validate both modes before starting a potentially expensive repack.
if [[ "${MODE}" != bf16 ]]; then
  : "${REFERENCE_DIR:?set REFERENCE_DIR to the verified FP8 reference}"
  require_file "${REFERENCE_DIR}/config.json"
  require_file "${REFERENCE_DIR}/model.safetensors.index.json"
  : "${DTYPE_MAP:?set DTYPE_MAP to the FP8 reference structure, including BF16 scale entries}"
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RUNNER="${SCRIPT_DIR}/../run_model_normalize.sh"
EXTRA_ARGS=()
if [[ -n "${DTYPE_MAP:-}" ]]; then
  require_file "${DTYPE_MAP}"
  EXTRA_ARGS+=(--dtype-map "${DTYPE_MAP}")
fi
if [[ -n "${BASE_MODEL_DIR:-}" ]]; then
  EXTRA_ARGS+=(--base-model-dir "${BASE_MODEL_DIR}")
fi

if [[ "${MODE}" != fp8 ]]; then
  bash "${RUNNER}" repack \
    --source "${SOURCE_DIR}" \
    --output "${OUTPUT_ROOT}/hf_bf16" \
    --shard-size-gb "${SHARD_SIZE_GB}" \
    "${EXTRA_ARGS[@]}"
fi
if [[ "${MODE}" != bf16 ]]; then
  bash "${RUNNER}" to-fp8 \
    --source "${SOURCE_DIR}" \
    --output "${OUTPUT_ROOT}/hf_fp8" \
    --reference "${REFERENCE_DIR}" \
    --scale-compute-dtype float32 \
    --block-size "${BLOCK_SIZE:-128}" \
    --shard-size-gb "${SHARD_SIZE_GB}" \
    --max-save-workers "${MAX_SAVE_WORKERS:-4}" \
    "${EXTRA_ARGS[@]}"
fi
