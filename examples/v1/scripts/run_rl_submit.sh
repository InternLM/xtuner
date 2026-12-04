set -ex
ray stop --force
# examples of usage:
# qwen3_8B_grpo_gsm8k training: bash examples/v1/scripts/run_rl.sh examples/v1/config/rl_qwen3_8B_grpo.py "sglang" $MODEL_PATH $DATA_PATH $EVAL_DATA_PATH
# qwen2.5_7B_dapo_math training: bash examples/v1/scripts/run_rl.sh  examples/v1/config/rl_qwen25_7B_dapo.py "sglang" $MODEL_PATH $DATA_PATH $EVAL_DATA_PATH

CONFIG_PATH=$1
INFER_BACKEND=$2
MODEL_PATH=$3
DATA_PATH=$4
EVAL_DATA_PATH=${5:-""}
ACCELERATOR=${6:-"gpu"} # "gpu" or "npu"
ACCELERATOR=$(echo "$ACCELERATOR" | tr '[:lower:]' '[:upper:]')
if [ $ACCELERATOR != "GPU" ] && [ $ACCELERATOR != "NPU" ]; then
  echo "Error: ACCELERATOR must be either 'gpu' or 'npu'!"
  exit 1
fi
if [ "$ACCELERATOR" = "NPU" ]; then
  ACCELERATOR_PER_NODE=${7:-16}
else
  ACCELERATOR_PER_NODE=${7:-8}
fi

ulimit -n 65536  # OSError: [Errno 24] Too many open files

# Ray cluster bootstrap variables. Business/runtime variables are passed through
# ray job runtime_env below instead of relying on raylet shell inheritance.
MASTER_PORT=${MASTER_PORT:-6000}
WORLD_SIZE=${NODE_COUNT:-1}
RANK=${NODE_RANK:-0}
RAY_MASTER_ADDR=${MASTER_ADDR:-"127.0.0.1"}
RAY_RANK=${RANK:-0} # 0 代表主节点, >0 代表工作节点
RAY_HEAD_PORT=${RAY_HEAD_PORT:-"6379"}
RAY_DASHBOARD_PORT=${RAY_DASHBOARD_PORT:-"8265"}

XTUNER_USE_FA3=${XTUNER_USE_FA3:-1}
XTUNER_LOG_LEVEL=${XTUNER_LOG_LEVEL:-"INFO"}
PYTHONPATH_VALUE="$(pwd):${PYTHONPATH:-}"
PYTORCH_CUDA_ALLOC_CONF_VALUE=""
XTUNER_USE_SGLANG=0
XTUNER_USE_LMDEPLOY=0
XTUNER_USE_VLLM=0
 
infer_backend_lower=$(echo "$INFER_BACKEND" | tr '[:upper:]' '[:lower:]')
if [ "$infer_backend_lower" = "sglang" ]; then
  XTUNER_USE_SGLANG=1
elif [ "$infer_backend_lower" = "lmdeploy" ]; then
  XTUNER_USE_LMDEPLOY=1
  PYTORCH_CUDA_ALLOC_CONF_VALUE='expandable_segments:True'
  PYTHONPATH_VALUE="${LMDEPLOY_PATH}:${PYTHONPATH_VALUE}"
elif [ "$infer_backend_lower" = "vllm" ]; then
  XTUNER_USE_VLLM=1
  PYTORCH_CUDA_ALLOC_CONF_VALUE='expandable_segments:True'
else
  echo "Error: INFER_BACKEND '$INFER_BACKEND' is not supported or not specified!"
  exit 1
fi 

current_time=$(date "+%m%d%H")
# 取模型路径的最后一级作为model_name，取数据路径的倒数第二级作为data_name
model_dir_name=$(basename "$MODEL_PATH")
data_dir_name=$(basename "$(dirname "$DATA_PATH")")
DIR=$(pwd)
WORK_DIR="${WORK_DIR:-${DIR}/work_dirs/${model_dir_name}_${data_dir_name}_${infer_backend_lower}}"
if [ ! -d "$WORK_DIR" ]; then
  mkdir -p "$WORK_DIR"
fi
WORK_DIR=$(realpath "$WORK_DIR")
LMDEPLOY_LOG_FILE="${WORK_DIR}/lmdeploy_log_${current_time}.txt"
XTUNER_RL_MEM_DIR=""
if [ "$ACCELERATOR" = "GPU" ]; then
    # TODO: support NPU RL Memory Monitor
    XTUNER_RL_MEM_DIR="${WORK_DIR}/mem_${current_time}"
fi

# 2. Launch Ray cluster
# 根据 NODE_COUNT 分配 num_cpus, 防止内存OOM
node_count=${NODE_COUNT:-1}
expected_accelerator_count=$((node_count * ACCELERATOR_PER_NODE))
# OPD launchers may assign a different number of Student GPUs to each node
# after placing Teacher replicas.  Use their already-computed cluster total
# for readiness and the submitted Trainer resource count.
expected_accelerator_count=${XTUNER_RL_NUM_WORKERS:-$expected_accelerator_count}
export XTUNER_RL_NUM_WORKERS=${expected_accelerator_count}

XTUNER_PAYLOAD_STORE_BACKEND=${XTUNER_PAYLOAD_STORE_BACKEND:-"ray"}
payload_backend_lower=$(echo "$XTUNER_PAYLOAD_STORE_BACKEND" | tr '[:upper:]' '[:lower:]')
if [ "$payload_backend_lower" != "ray" ] && [ "$payload_backend_lower" != "mooncake" ]; then
  echo "Error: XTUNER_PAYLOAD_STORE_BACKEND must be either 'ray' or 'mooncake', got '$XTUNER_PAYLOAD_STORE_BACKEND'!"
  exit 1
fi
export XTUNER_PAYLOAD_STORE_BACKEND="$payload_backend_lower"
XTUNER_OFFLOAD_MULTIMODAL=${XTUNER_OFFLOAD_MULTIMODAL:-"1"}
XTUNER_OFFLOAD_TRAJECTORY=${XTUNER_OFFLOAD_TRAJECTORY:-"1"}
MOONCAKE_PROTOCOL=${MOONCAKE_PROTOCOL:-""}
MOONCAKE_GLOBAL_SEGMENT_SIZE=${MOONCAKE_GLOBAL_SEGMENT_SIZE:-""}
MOONCAKE_LOCAL_BUFFER_SIZE=${MOONCAKE_LOCAL_BUFFER_SIZE:-""}
MOONCAKE_REPLICA_NUM=${MOONCAKE_REPLICA_NUM:-""}
MOONCAKE_CHUNK_BYTES=${MOONCAKE_CHUNK_BYTES:-""}
MOONCAKE_TE_META_DATA_SERVER=${MOONCAKE_TE_META_DATA_SERVER:-""}
MOONCAKE_KEY_PREFIX=${MOONCAKE_KEY_PREFIX:-""}
# Export node-local RDMA HCA and data-NIC IP before 'ray start' so each node's
# raylet preserves its own hardware binding instead of inheriting head-node values.
if [ -n "${MOONCAKE_DEVICE:-}" ]; then
  export MOONCAKE_DEVICE
fi
if [ -n "${MOONCAKE_LOCAL_HOSTNAME:-}" ]; then
  export MOONCAKE_LOCAL_HOSTNAME
fi

MOONCAKE_SPAWNED_PIDS=()
_cleanup_mooncake_masters() {
  for pid in "${MOONCAKE_SPAWNED_PIDS[@]:-}"; do
    if [ -n "${pid}" ] && kill -0 "${pid}" 2>/dev/null; then
      kill "${pid}" 2>/dev/null || true
      for _ in $(seq 1 10); do
        if ! kill -0 "${pid}" 2>/dev/null; then
          break
        fi
        sleep 0.2
      done
      kill -9 "${pid}" 2>/dev/null || true
    fi
  done
}

_start_local_mooncake_master() {
  local label="$1"
  local rpc_port="$2"
  local metrics_port="$3"
  local lease_ttl="$4"
  local soft_pin_ttl="$5"
  local log_file="$6"
  local endpoint="${RAY_MASTER_ADDR}:${rpc_port}"

  if ! command -v mooncake_master >/dev/null 2>&1; then
    echo "Error: mooncake_master binary not found on PATH while starting ${label} master!"
    exit 1
  fi
  mooncake_master \
    --rpc_port "${rpc_port}" \
    --metrics_port "${metrics_port}" \
    --default_kv_lease_ttl "${lease_ttl}" \
    --default_kv_soft_pin_ttl "${soft_pin_ttl}" \
    >"${log_file}" 2>&1 &
  local pid=$!
  MOONCAKE_SPAWNED_PIDS+=("${pid}")
  trap _cleanup_mooncake_masters EXIT

  local ready=0
  for _ in $(seq 1 30); do
    if ! kill -0 "${pid}" 2>/dev/null; then
      echo "Error: ${label} mooncake_master exited prematurely. Log (${log_file}):"
      cat "${log_file}" || true
      exit 1
    fi
    if MOONCAKE_PROBE_ADDR="${endpoint}" python -c "import os, socket; host, port = os.environ['MOONCAKE_PROBE_ADDR'].rsplit(':', 1); s = socket.create_connection((host, int(port)), timeout=1.0); s.close()" 2>/dev/null; then
      ready=1
      break
    fi
    sleep 0.5
  done
  if [ "$ready" -ne 1 ]; then
    echo "Error: Timed out waiting for ${label} mooncake_master at ${endpoint}. Log (${log_file}):"
    cat "${log_file}" || true
    exit 1
  fi
  echo "Mooncake ${label} master ready at ${endpoint} (log: ${log_file})"
}

MOONCAKE_KV_START_MASTER=${MOONCAKE_KV_START_MASTER:-0}
if [ "$XTUNER_PAYLOAD_STORE_BACKEND" = "mooncake" ] || [ "$MOONCAKE_KV_START_MASTER" = "1" ]; then
  export NO_PROXY="${NO_PROXY:+${NO_PROXY},}127.0.0.1,localhost,${RAY_MASTER_ADDR}"
  export no_proxy="${NO_PROXY}"
fi

if [ "$XTUNER_PAYLOAD_STORE_BACKEND" = "mooncake" ]; then
  if [ -z "${MOONCAKE_MASTER:-}" ]; then
    MOONCAKE_START_MASTER=${MOONCAKE_START_MASTER:-1}
    MOONCAKE_MASTER_PORT=${MOONCAKE_MASTER_PORT:-50051}
    MOONCAKE_METRICS_PORT=${MOONCAKE_METRICS_PORT:-50052}
    export MOONCAKE_MASTER="${RAY_MASTER_ADDR}:${MOONCAKE_MASTER_PORT}"
  else
    MOONCAKE_START_MASTER=${MOONCAKE_START_MASTER:-0}
    export MOONCAKE_MASTER
  fi

  if [ "$RAY_RANK" -eq 0 ] && [ "$MOONCAKE_START_MASTER" = "1" ]; then
    _start_local_mooncake_master \
      "payload" \
      "${MOONCAKE_MASTER_PORT}" \
      "${MOONCAKE_METRICS_PORT}" \
      "${MOONCAKE_KV_LEASE_TTL:-3600s}" \
      "${MOONCAKE_KV_SOFT_PIN_TTL:-3600s}" \
      "${WORK_DIR}/mooncake_master_${current_time}.log"
  fi
else
  MOONCAKE_MASTER=${MOONCAKE_MASTER:-""}
fi

if [ "$MOONCAKE_KV_START_MASTER" = "1" ]; then
  MOONCAKE_KV_MASTER_PORT=${MOONCAKE_KV_MASTER_PORT:-50061}
  MOONCAKE_KV_METRICS_PORT=${MOONCAKE_KV_METRICS_PORT:-50062}
  if [ "${MOONCAKE_START_MASTER:-0}" = "1" ] && [ "${MOONCAKE_KV_MASTER_PORT}" = "${MOONCAKE_MASTER_PORT:-50051}" ]; then
    echo "Error: MOONCAKE_KV_MASTER_PORT (${MOONCAKE_KV_MASTER_PORT}) must differ from MOONCAKE_MASTER_PORT (${MOONCAKE_MASTER_PORT:-50051})!"
    exit 1
  fi
  export MOONCAKE_KV_MASTER="${RAY_MASTER_ADDR}:${MOONCAKE_KV_MASTER_PORT}"
  if [ "$RAY_RANK" -eq 0 ]; then
    _start_local_mooncake_master \
      "kv-cache" \
      "${MOONCAKE_KV_MASTER_PORT}" \
      "${MOONCAKE_KV_METRICS_PORT}" \
      "${MOONCAKE_KV_CACHE_LEASE_TTL:-300s}" \
      "${MOONCAKE_KV_CACHE_SOFT_PIN_TTL:-300s}" \
      "${WORK_DIR}/mooncake_kv_master_${current_time}.log"
  fi
fi

if [ "$RAY_RANK" -eq 0 ]; then
  rm -rf /tmp/ray_log
  RAY_LOG_DIR="${WORK_DIR}/ray_${current_time}"
  mkdir -p "$RAY_LOG_DIR"
  ln -sfn "$RAY_LOG_DIR" /tmp/ray_log
  ray start --head \
    --node-ip-address="$RAY_MASTER_ADDR" \
    --port="$RAY_HEAD_PORT" \
    --dashboard-host=0.0.0.0 \
    --dashboard-port=$RAY_DASHBOARD_PORT \
    --include-dashboard=true \
    --disable-usage-stats \
    --temp-dir="/tmp/ray_log"
else
  while true; do
    if curl --connect-timeout 2 "http://${RAY_MASTER_ADDR}:${RAY_DASHBOARD_PORT}" >/dev/null 2>&1; then
      echo "Successfully connected to Ray master at ${RAY_MASTER_ADDR}:${RAY_DASHBOARD_PORT}"
      break
    else
      echo "Waiting for Ray master at ${RAY_MASTER_ADDR}:${RAY_DASHBOARD_PORT} to be available..."
      sleep 2
    fi
  done
  ray start --address="$RAY_MASTER_ADDR:$RAY_HEAD_PORT" --block --disable-usage-stats
fi

while true; do
  result=$(ray status | grep ${ACCELERATOR} | cut -d ' ' -f2 | cut -d '/' -f2)
  if [ "$result" = "$expected_accelerator_count.0" ]; then
    break
  else
    echo "Waiting for ${ACCELERATOR} count to be $expected_accelerator_count, current: $result"
    sleep 2
  fi
done

SCRIPT_NAME=$(basename "$0")
cp "$0" "${WORK_DIR}/${SCRIPT_NAME}"
cp "$CONFIG_PATH" "${WORK_DIR}/config.py"
LOG_FILE="${WORK_DIR}/training_log_${current_time}.txt"

# 3. Submit training job on Head node
if [ "$RAY_RANK" -eq 0 ]; then
  MOONCAKE_CONFIG_PATH_JSON_LINE=""
  if [ -n "${MOONCAKE_CONFIG_PATH:-}" ]; then
    MOONCAKE_CONFIG_PATH_JSON_LINE=$(printf '\n    "MOONCAKE_CONFIG_PATH": "%s",' "${MOONCAKE_CONFIG_PATH}")
  fi
  # Node-local MOONCAKE_DEVICE and MOONCAKE_LOCAL_HOSTNAME are inherited per-node via
  # 'ray start' above so heterogeneous multi-node NIC/HCA names are not overwritten by
  # the head node. Set MOONCAKE_CLUSTER_DEVICE only when every node uses identical HCAs
  # (for example, submitting to a pre-existing homogeneous Ray cluster).
  MOONCAKE_DEVICE_JSON_LINE=""
  if [ -n "${MOONCAKE_CLUSTER_DEVICE:-}" ]; then
    MOONCAKE_DEVICE_JSON_LINE=$(printf '\n    "MOONCAKE_DEVICE": "%s",' "${MOONCAKE_CLUSTER_DEVICE}")
  fi
  # Keep the runtime env explicit and easy to review. This heredoc intentionally
  # mirrors the common Ray examples; values are expected to be simple paths,
  # flags, or numbers. If a value contains JSON-special characters such as
  # quotes, backslashes, or newlines, ray job submit should fail while parsing
  # --runtime-env-json instead of silently dropping the variable.
  RUNTIME_ENV_JSON=$(cat <<EOF_JSON
{
  "env_vars": {
    "WORK_DIR": "${WORK_DIR}",
    "MODEL_PATH": "${MODEL_PATH}",
    "DATA_PATH": "${DATA_PATH}",
    "EVAL_DATA_PATH": "${EVAL_DATA_PATH}",
    "WORLD_SIZE": "${WORLD_SIZE}",
    "MASTER_ADDR": "${RAY_MASTER_ADDR}",
    "MASTER_PORT": "${MASTER_PORT}",
    "RAY_MASTER_ADDR": "${RAY_MASTER_ADDR}",
    "ACCELERATOR": "${ACCELERATOR}",
    "XTUNER_USE_FA3": "${XTUNER_USE_FA3}",
    "XTUNER_LOG_LEVEL": "${XTUNER_LOG_LEVEL}",
    "PYTHONPATH": "${PYTHONPATH_VALUE}",
    "PYTHONUNBUFFERED": "1",
    "XTUNER_USE_SGLANG": "${XTUNER_USE_SGLANG}",
    "XTUNER_USE_LMDEPLOY": "${XTUNER_USE_LMDEPLOY}",
    "XTUNER_USE_VLLM": "${XTUNER_USE_VLLM}",
    "PYTORCH_CUDA_ALLOC_CONF": "${PYTORCH_CUDA_ALLOC_CONF_VALUE}",
    "LMDEPLOY_LOG_FILE": "${LMDEPLOY_LOG_FILE}",
    "XTUNER_RL_MEM_DIR": "${XTUNER_RL_MEM_DIR}",
    "XTUNER_RL_NUM_WORKERS": "${XTUNER_RL_NUM_WORKERS}",
    "CUDA_DEVICE_MAX_CONNECTIONS": "1",
    "SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN": "1",
    "SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION": "False",
    "XTUNER_PAYLOAD_STORE_BACKEND": "${XTUNER_PAYLOAD_STORE_BACKEND}",
    "XTUNER_OFFLOAD_MULTIMODAL": "${XTUNER_OFFLOAD_MULTIMODAL}",
    "XTUNER_OFFLOAD_TRAJECTORY": "${XTUNER_OFFLOAD_TRAJECTORY}",
    "MOONCAKE_MASTER": "${MOONCAKE_MASTER}",
    "MOONCAKE_PROTOCOL": "${MOONCAKE_PROTOCOL}",
    "MOONCAKE_GLOBAL_SEGMENT_SIZE": "${MOONCAKE_GLOBAL_SEGMENT_SIZE}",
    "MOONCAKE_LOCAL_BUFFER_SIZE": "${MOONCAKE_LOCAL_BUFFER_SIZE}",
    "MOONCAKE_REPLICA_NUM": "${MOONCAKE_REPLICA_NUM}",
    "MOONCAKE_CHUNK_BYTES": "${MOONCAKE_CHUNK_BYTES}",
    "MOONCAKE_TE_META_DATA_SERVER": "${MOONCAKE_TE_META_DATA_SERVER}",${MOONCAKE_CONFIG_PATH_JSON_LINE}${MOONCAKE_DEVICE_JSON_LINE}
    "MOONCAKE_KEY_PREFIX": "${MOONCAKE_KEY_PREFIX}"
  }
}
EOF_JSON
)

  ray job submit --address="http://127.0.0.1:$RAY_DASHBOARD_PORT" \
       --runtime-env-json="$RUNTIME_ENV_JSON" \
       -- python xtuner/v1/train/cli/rl.py \
       --config $CONFIG_PATH \
       --num-workers "$XTUNER_RL_NUM_WORKERS" \
       2>&1 | tee -a "$LOG_FILE"

  echo "训练任务提交完成。日志文件: $LOG_FILE"
fi
