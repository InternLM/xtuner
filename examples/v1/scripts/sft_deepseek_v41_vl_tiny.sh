#!/usr/bin/env bash
# Image-text SFT on the same DSpark checkpoint as sft_deepseek_v41_tiny.sh.
# Export DEEPSEEK_V41_MODEL_PATH and VL_DATA_PATH. Set VL_MEDIA_ROOT for relative image paths.
set -euo pipefail

: "${VL_DATA_PATH:?Set VL_DATA_PATH to the image-text annotations}"
export CONFIG_PATH="${CONFIG_PATH:-examples/v1/config/sft_deepseek_v41_vl.py}"
export WORK_DIR="${WORK_DIR:-work_dirs/sft_deepseek_v41_vl/tiny}"
export MASTER_PORT="${MASTER_PORT:-29701}"
export PACK_MAX_LENGTH="${PACK_MAX_LENGTH:-16384}"
export SAMPLE_MAX_LENGTH="${SAMPLE_MAX_LENGTH:-${PACK_MAX_LENGTH}}"

data_settings=(VL_DATA_PATH VL_MEDIA_ROOT VISION_ATTN_IMPL)
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
source "${SCRIPT_DIR}/_sft_deepseek_v41_tiny.sh"
