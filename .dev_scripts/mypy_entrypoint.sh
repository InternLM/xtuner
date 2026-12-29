#! /usr/bin/bash
set -e

repo_root=$(cd "$(dirname "$0")/.." && pwd)
export PYTHONPATH="$repo_root:$repo_root/plugins"
export MYPYPATH="$repo_root/plugins"
mypy xtuner/v1 xtuner/_testing plugins/mini_agent/protocol.py \
    tests/plugins/mini_agent tests/rl/typecheck_agent_loop.py tests/rl/test_direct_session_contracts.py \
    tests/rl/test_sandbox_runtime_v3.py tests/rl/test_rollout_observability.py \
    tests/ops_core tests/ops tests/module_core tests/module tests/model_core tests/model_hf tests/model
