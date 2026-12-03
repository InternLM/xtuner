#!/usr/bin/env bash
# Same launch flow as run_rl.sh, but uses the Probing-enabled RL entry point.
# PROBING=1 activates probing in the driver (telemetry is driver-local);
# PROBING_PORT enables the driver's Web UI. All arguments are forwarded to
# run_rl.sh.
#
# Requires a probing build with the init_job env-propagation fix: older
# builds propagate PROBING* vars to Ray actors via the job-level runtime_env
# and break GPU placement of lmdeploy engine child actors in disaggregated
# multi-engine setups (all engines collapse onto GPU 0 and OOM).
set -ex

export PROBING=${PROBING:-1}
export PROBING_PORT=${PROBING_PORT:-8080}
export XTUNER_RL_ENTRY=${XTUNER_RL_ENTRY:-xtuner/v1/train/cli/rl_probing.py}

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ROOT_DIR=$(cd "${SCRIPT_DIR}/../../.." && pwd)
cd "${ROOT_DIR}"
exec bash examples/v1/scripts/run_rl.sh "$@"
