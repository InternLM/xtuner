#!/usr/bin/env bash
# Text SFT on a reduced DeepSeek-V4.1 checkpoint with its native DSpark stages.
# Activate the training environment and export DEEPSEEK_V41_MODEL_PATH and ALPACA_PATH.
set -euo pipefail

: "${ALPACA_PATH:?Set ALPACA_PATH to an OpenAI messages JSONL file}"
export CONFIG_PATH="${CONFIG_PATH:-examples/v1/config/sft_deepseek_v41.py}"
export WORK_DIR="${WORK_DIR:-work_dirs/sft_deepseek_v41/tiny}"
export MASTER_PORT="${MASTER_PORT:-29691}"
export PACK_MAX_LENGTH="${PACK_MAX_LENGTH:-4096}"
export SAMPLE_MAX_LENGTH="${SAMPLE_MAX_LENGTH:-${PACK_MAX_LENGTH}}"

data_settings=(ALPACA_PATH)
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
source "${SCRIPT_DIR}/_sft_deepseek_v41_tiny.sh"
