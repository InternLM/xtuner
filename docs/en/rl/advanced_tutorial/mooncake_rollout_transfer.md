# Mooncake Rollout Data Transfer

By default, XTuner RL passes rollout tensors and sequence fields across sampling, rollout workers, `ReplayBuffer`, and training workers through Ray's Plasma object store (`/dev/shm`) and inline `RolloutState` fields. Setting `PayloadStoreConfig(backend="mooncake")` offloads large rollout and multimodal payloads to Mooncake Distributed Store while keeping only compact `PayloadRef` handles and lightweight `TrainMeta` summaries on the Ray control plane.

Both colocated training (`RLColocateTrainer`) and disaggregated training (`RLDisaggregatedTrainer`), as well as synchronous and asynchronous `ReplayBuffer` modes, support the Mooncake backend. Training workers receive the exact same hydrated batch tensors with either backend.

Rollout payload transfer and model weight synchronization are configured independently:

- `RolloutConfig.payload_store` / `WorkerConfig.payload_store` selects the rollout payload storage backend (`"ray"` or `"mooncake"`).
- `RolloutConfig.weight_transport_type` selects the model weight update transport (for example `"ipc"` in colocated mode, `"nccl"` in disaggregated mode, or `"checkpoint_engine"`).

## Requirements

Before launching an XTuner RL job with Mooncake enabled:

- Run a consistent Python environment and Mooncake version across every Ray node and the host running `mooncake_master`. XTuner imports `FieldSchema`, `MooncakeBundleTransfer`, `export_ref`, and `import_ref` from `mooncake.structured_object_store`; use **Mooncake `>= 0.3.13`** (`0.3.12.post1` introduced the structured object API and `0.3.13` added safe cleanup for already-removed manifests). See the [Mooncake installation guide](https://kvcache-ai.github.io/Mooncake/getting_started/build.html) for platform packages.
- Start `mooncake_master` (or provide a Mooncake HA endpoint) reachable from every Ray node. XTuner connects as a client and does not manage the external `mooncake_master` process lifecycle.
- Use routable data-network IP addresses for Ray and Mooncake clients in multi-node jobs; `127.0.0.1` works only when all processes run on a single host.
- Reserve sufficient host RAM for `global_segment_size` on writer processes and `local_buffer_size` on clients.
- For RDMA (`protocol="rdma"`), expose the RDMA device to the container/environment, allow memory locking (`ulimit -l unlimited`), and set `MOONCAKE_DEVICE` (or `device_name`) to the local HCA bound to each node's data-network IP rather than relying on automatic multi-HCA selection.

## Configure the Backend

### Option 1: Zero-Code-Change One-Click Launch via `run_rl.sh`

Existing RL recipes can switch to Mooncake without modifying `config.py` by exporting environment variables before calling `examples/v1/scripts/run_rl.sh` (or `run_rl_submit.sh`):

```bash
export XTUNER_PAYLOAD_STORE_BACKEND="mooncake"
export MOONCAKE_PROTOCOL="tcp"              # or "rdma" (pair with per-node export MOONCAKE_DEVICE="mlx5_0")
export MOONCAKE_GLOBAL_SEGMENT_SIZE="8gb"
export MOONCAKE_LOCAL_BUFFER_SIZE="2gb"

# When MOONCAKE_MASTER is unset, run_rl.sh automatically starts mooncake_master on RAY_RANK=0
# (default port MOONCAKE_MASTER_PORT=50051, logged to ${WORK_DIR}/mooncake_master_*.log, cleaned up on exit)
bash examples/v1/scripts/run_rl.sh \
  examples/v1/config/rl_qwen3_8B_grpo.py "lmdeploy" "$MODEL_PATH" "$DATA_PATH" "$EVAL_DATA_PATH"
```

If an external `mooncake_master` (or HA endpoint) is already running, export `MOONCAKE_MASTER="<mooncake-master-ip>:50051"` beforehand and `run_rl.sh` will connect to it directly without spawning a local master.

### Option 2: Explicit `PayloadStoreConfig` in `config.py`

Every setting follows **`config.py` explicit argument > environment variable > default** precedence. To configure Mooncake explicitly in Python, pass `PayloadStoreConfig` to `RolloutConfig` (or `WorkerConfig`):

```python
from xtuner.v1.rl.rollout.storage import MooncakeStoreConfig, PayloadStoreConfig
from xtuner.v1.rl.rollout.worker import RolloutConfig

payload_store_cfg = PayloadStoreConfig(
    backend="mooncake",
    offload_multimodal=True,
    offload_trajectory=True,
    mooncake=MooncakeStoreConfig(
        master_server_address="10.0.0.1:50051",
        protocol="tcp",  # or "rdma"
        global_segment_size="8gb",
        local_buffer_size="2gb",
    ),
)

rollout_config = RolloutConfig(
    ...,
    enable_return_routed_experts=True,
    payload_store=payload_store_cfg,
)
```

```{note}
`BaseRLTrainerConfig` automatically aligns `rollout_config.payload_store` and `train_worker_cfg.payload_store` during config validation: if `payload_store` is explicitly set on only one side, the other side inherits a copy and shares the same `run_id`; if neither side sets it explicitly, both initialize from environment variables and share a generated `run_id`. Node-local settings (`MOONCAKE_DEVICE` and `MOONCAKE_LOCAL_HOSTNAME`) resolve lazily on each worker node when not hardcoded in Python.
```

## Single-Node & Multi-Node Walkthrough

### Single-Node Colocated Quickstart

On a single 8-GPU machine running `RLColocateTrainerConfig`, loopback TCP works out of the box:

```bash
# 1. Start local mooncake_master in the background
mooncake_master \
  --rpc_port 50051 \
  --metrics_port 50052 \
  --default_kv_lease_ttl 3600s \
  --default_kv_soft_pin_ttl 3600s \
  >mooncake_master.log 2>&1 &

# 2. Launch colocated RL training (master_server_address="127.0.0.1:50051", protocol="tcp")
python train_rl_colocate.py
```

### Two-Node Disaggregated Walkthrough

The walkthrough below runs disaggregated asynchronous GRPO across one 8-GPU rollout node and one 8-GPU training node.

| Node | Address variable | Role |
| --- | --- | --- |
| Head | `HEAD_IP` | Ray head, `mooncake_master`, `DisaggAgentLoopManager`, `ReplayBuffer`, rollout engines |
| Worker | `WORKER_IP` | Ray worker, `TrainingWorker` ranks (lazily fetching assigned packs from Mooncake) |

#### 1. Choose the protocol and set node addresses

On the head node:

```bash
export HEAD_IP="<head-data-network-ip>"
export MOONCAKE_PROTOCOL="tcp"  # or "rdma"

# RDMA only: set before starting Ray so Ray actors inherit the local device
# export MOONCAKE_DEVICE="<head-rdma-device>"
```

On the worker node:

```bash
export HEAD_IP="<head-data-network-ip>"
export WORKER_IP="<worker-data-network-ip>"
export MOONCAKE_PROTOCOL="tcp"  # or "rdma"

# RDMA only: set before starting Ray so Ray actors inherit the local device
# export MOONCAKE_DEVICE="<worker-rdma-device>"
```

#### 2. Start Mooncake Master and Ray on the head

```bash
mooncake_master \
  --rpc_port 50051 \
  --metrics_port 50052 \
  --default_kv_lease_ttl 3600s \
  --default_kv_soft_pin_ttl 3600s \
  >mooncake_master.log 2>&1 &

ray stop --force
ray start --head \
  --node-ip-address "${HEAD_IP}" \
  --num-gpus 8 \
  --disable-usage-stats \
  --dashboard-host 0.0.0.0 \
  --dashboard-port 8265
```

#### 3. Join the worker node

```bash
ray stop --force
ray start \
  --address="${HEAD_IP}:6379" \
  --node-ip-address "${WORKER_IP}" \
  --num-gpus 8 \
  --disable-usage-stats
```

When `MooncakeStoreConfig.local_hostname` is `None`, XTuner checks `MOONCAKE_LOCAL_HOSTNAME` first and falls back to `ray.util.get_node_ip_address()`, keeping Ray and Mooncake on the same data network automatically.

#### 4. Launch `RLDisaggregatedTrainerConfig`

```python
import os
from xtuner.v1.rl.rollout.storage import MooncakeStoreConfig, PayloadStoreConfig
from xtuner.v1.rl.rollout.worker import RolloutConfig
from xtuner.v1.rl.utils import AcceleratorResourcesConfig
from xtuner.v1.train.rl_trainer import RLDisaggregatedTrainerConfig

store_cfg = PayloadStoreConfig(
    backend="mooncake",
    offload_multimodal=True,
    offload_trajectory=True,
    mooncake=MooncakeStoreConfig(
        master_server_address=f"{os.environ['HEAD_IP']}:50051",
        protocol=os.environ.get("MOONCAKE_PROTOCOL", "tcp"),
        global_segment_size="8gb",
        local_buffer_size="2gb",
    ),
)

rollout_config = RolloutConfig(
    ...,
    weight_transport_type="nccl",
    enable_return_routed_experts=True,
    payload_store=store_cfg,
)

trainer_cfg = RLDisaggregatedTrainerConfig(
    train_resources=AcceleratorResourcesConfig(accelerator="GPU", num_workers=8),
    rollout_resources=AcceleratorResourcesConfig(accelerator="GPU", num_workers=8),
    train_worker_cfg=train_worker_cfg,  # Automatically inherits payload_store and shared run_id
    rollout_config=rollout_config,
    agent_loop_manager_cfg=disagg_agent_loop_manager_cfg,
    replay_buffer_config=async_replay_buffer_cfg,
    ...,
)

trainer = trainer_cfg.build()
trainer.fit()
```

## Coexisting with Inference Engine Mooncake KV Cache Store

XTuner's `PayloadStore` and inference-engine Mooncake KV-cache connectors (such as LMDeploy `MooncakeStoreConnector` or SGLang HiCache Mooncake) are orthogonal subsystems and must be configured independently:

- **XTuner `PayloadStore`**: Stores ground-truth training payloads (`routed_experts`, `mm_pixel`, `trajectory`) that are deterministically deleted via lease reference counting as soon as samples are discarded or consumed by training.
- **Inference Engine KV Cache Store`**: Stores recomputable prefix KV / SSM state caches. Across RL weight updates (`weight_version` bumps), entries from prior weight versions are not deleted remotely right away and instead remain allocated until lease TTL expiry.

```{warning}
For multi-step RL training, **run two separate `mooncake_master` instances on distinct ports** to isolate memory pools and lease TTLs. Sharing a single long-lease (`3600s`) master allows historical KV-cache entries from prior weight versions to fill the shared segment and fail required `PayloadStore.put` calls with `-800` (out of space). `RLTrainer` automatically logs a warning if `payload_store` and `lmdeploy_kv_transfer_config` point to the same `master_server_address`.
```

Both `run_rl.sh` and `run_rl_submit.sh` support one-click dual-master bootstrap and cleanup (and automatically forward `MOONCAKE_CONFIG_PATH` when set):

```bash
export XTUNER_PAYLOAD_STORE_BACKEND="mooncake"
export MOONCAKE_KV_START_MASTER=1                 # Spawns a second isolated KV-cache master on RAY_RANK=0 (default port 50061, 300s TTL)
export MOONCAKE_KV_CACHE_LEASE_TTL="300s"
export MOONCAKE_CONFIG_PATH="/path/to/lmdeploy_mooncake.json"  # Point master_server_address to <head-ip>:50061

bash examples/v1/scripts/run_rl.sh \
  /path/to/rl_config.py "lmdeploy" "$MODEL_PATH" "$DATA_PATH" "$EVAL_DATA_PATH"
```

## Configuration Reference

### `PayloadStoreConfig`

All fields follow **explicit Python argument > environment variable > default** precedence:

| Field | Default / Env Fallback | Description |
| --- | --- | --- |
| `backend` | `XTUNER_PAYLOAD_STORE_BACKEND`, default `"ray"` | Payload storage backend: `"ray"` or `"mooncake"`. |
| `offload_multimodal` | `XTUNER_OFFLOAD_MULTIMODAL`, default `True` | Offload multimodal pixel arrays (`pixel_values`, `pixel_values_videos`) in `Sampler` when `backend="mooncake"`. |
| `offload_trajectory` | `XTUNER_OFFLOAD_TRAJECTORY`, default `True` | Offload completed sample sequence and alignment bundles upon `ReplayBuffer.put` when `backend="mooncake"`. |
| `mooncake` | `MooncakeStoreConfig()` | Mooncake connection, buffer, and replication settings. |

### `MooncakeStoreConfig`

Fields omitted in Python automatically fall back to the corresponding environment variables:

| Field | Default / Env Fallback | Description |
| --- | --- | --- |
| `master_server_address` | `MOONCAKE_MASTER`, default `""` | `mooncake_master` RPC endpoint (e.g. `"10.0.0.1:50051"`) or HA endpoint. |
| `local_hostname` | `MOONCAKE_LOCAL_HOSTNAME` → `ray.util.get_node_ip_address()` → `"127.0.0.1"` | Data-network address advertised by this client (resolved lazily per node). |
| `metadata_server` | `MOONCAKE_TE_META_DATA_SERVER`, default `"P2PHANDSHAKE"` | Transfer Engine metadata endpoint; keep `"P2PHANDSHAKE"` when not running an external etcd/HTTP metadata server. |
| `protocol` | `MOONCAKE_PROTOCOL`, default `"tcp"` | Transport protocol: `"tcp"` or `"rdma"`. |
| `device_name` | `MOONCAKE_DEVICE`, default `""` | Local RDMA HCA device name (e.g. `"mlx5_0"`), resolved lazily per node when unset in Python. |
| `global_segment_size` | `MOONCAKE_GLOBAL_SEGMENT_SIZE`, default `"4gb"` | Store segment capacity contributed by writer clients (accepts byte `int` or human-readable strings like `"8gb"`). |
| `local_buffer_size` | `MOONCAKE_LOCAL_BUFFER_SIZE`, default `"1gb"` | Local client staging and transfer buffer size. |
| `chunk_bytes` | `MOONCAKE_CHUNK_BYTES`, default `None` | Chunk size for `MooncakeBundleTransfer.put` (accepts `int` or size strings like `"64mb"`). |
| `replica_num` | `MOONCAKE_REPLICA_NUM`, default `1` | Object replica count. Values `>= 2` require proportional store capacity and enable exponential-backoff retries on transient transfer errors (`-800` / `-703`). |
| `key_prefix` | `MOONCAKE_KEY_PREFIX`, default `"xtuner-payload"` | Prefix for stored Mooncake keys. |
| `run_id` | `MOONCAKE_RUN_ID`, default auto-generated UUID aligned across rollout & trainer | Run-scoped namespace suffix; keys are written under `{key_prefix}/{run_id}`. |
| `retry_total_seconds` | `30.0` | Total retry budget in seconds when `replica_num > 1`. |

**Segment contribution rules**: Only producer-side clients (`Sampler`, `SessionServer` / `RolloutWorker`, and `ReplayBuffer`) mount store segments (`contribute_segment=True`). Every `TrainingWorker` connects as a pure reader (`contribute_segment=False`, `global_segment_size=0`), and the lease deleter client allocates a bounded local buffer (`<= 64 MiB`) solely to read bundle manifests during deletion. Size total contributed segments to hold `(max_staleness + 1)` in-flight batches plus buffered `ReplayBuffer` groups, multiplied by `replica_num`.

## Offloaded Payloads & Lifecycle

Under `backend="mooncake"`, XTuner externalizes three payload categories behind a unified immutable `PayloadRef` (`kind: Literal["routed_experts", "mm_pixel", "trajectory"]`):

1. **`routed_experts` (MoE R3 routing replay arrays)**: When `RolloutConfig.enable_return_routed_experts=True`, `SessionServer` and `RolloutWorker` persist per-turn `[T, num_layers, top_k]` routing arrays to Mooncake under `trace:{session_id}` leases (rolling back uncommitted refs on stream/turn errors) and attach per-sample `state:{uuid}` leases upon trace export, supporting multi-turn prefix sharing safely.
2. **`mm_pixel` (Multimodal pixel tensors)**: When `offload_multimodal=True`, `Sampler` uploads `pixel_values` and `pixel_values_videos` once per prompt; all `prompt_repeat_k` rollout clones share the same Mooncake object via independent `mm_lease_owner` leases, and expired-sample rerollouts (`reset_response()`) preserve prompt pixel refs without re-uploading.
3. **`trajectory` (Completed trajectory bundle)**: When `offload_trajectory=True`, `ReplayBuffer.put` packs all per-token sequence and alignment arrays (`input_ids`, `labels`, `prompt_ids`, `tokens`, `response_ids`, `response_model_steps`, `logprobs`, `position_ids`, `teacher_targets`, and multimodal grid arrays `image_grid_thw` / `video_grid_thw` / `mm_token_type_ids`) into a single binary blob in Mooncake, keeping only `TrainMeta`, `min_response_model_step`, `response_supervision_mask`, and `deferred_response_mask` in memory.
   - **Zero-IO scheduling**: `ReplayBuffer` staleness refresh, token-level expiry masking (intersected with `response_supervision_mask` and recorded on `deferred_response_mask` to preserve pre-masked `-100` holes, then applied when hydrated), and `TrainingController` advantage estimation and pack planning perform **zero Mooncake reads**.
   - **Lazy worker materialization**: Only the `TrainingWorker` assigned to a pack hydrates its `trajectory` bundle and resolves `mm_pixel` and `routed_experts` refs inside `TrainBatch`, copying arrays out before releasing Mooncake transfer buffers.

**Deterministic cleanup & checkpointing**:

- **Lease reference counting**: The run-scoped Ray actor `PayloadLeaseManagerActor` (`payload_lease_manager_{run_id}`) tracks active owner sets per `lease_key`. Releasing trace sessions, discarding expired states, or finishing a training step removes the corresponding owners and immediately deletes the underlying Mooncake object via `cleanup_dataproto` (or frees owned Ray Plasma refs) once the owner set becomes empty, and the actor is shut down when `RLTrainer` finishes.
- **End-of-run sweep**: Both `RLColocateTrainer` and `RLDisaggregatedTrainer` invoke `sweep()` in their `finally` blocks to remove any remaining keys under `{key_prefix}/{run_id}/` (such as unconsumed async oversampled groups).
- **Checkpoint snapshot & resume**: When saving `ReplayBuffer` checkpoints, external `PayloadRef` instances are materialized into `SerializedPayloadRef` records on disk and automatically re-uploaded with fresh leases upon resume.

## End-to-End Benchmark (8×H200)

Evaluated on 8×H200 GPUs with `Qwen3.5-35B-A3B` + `lmdeploy` `main` (VLM + MoE, `enable_return_routed_experts=True`, multimodal `geometry3k_longtail_96.jsonl` image inputs, and asynchronous `ReplayBuffer`, 2 steps):

### Colocated Mode (`RLColocateTrainer`, 8×H200, `train_batch_size=32, prompt_repeat_k=2`)

| Metric | Pure Ray (`backend="ray"`) | Mooncake (`backend="mooncake"`) | Delta |
| --- | --- | --- | --- |
| End-to-end `fit()` time (2 steps) | `512.23 s` (`293.73 s` / `218.48 s`) | **`470.55 s`** (`283.13 s` / `183.89 s`) | **-8.1% (41.7 s faster)** |
| Training phase `controller.fit` time (Step 1 / 2) | `126.54 s` / `123.95 s` | **`121.99 s` / `109.59 s`** | **-3.6% / -11.6%** |
| Ray Plasma used after `produce_batch` (Step 1 / 2) | `419.0 MB` (`216` objs) / `401.0 MB` (`214` objs) | **`66.0 MB`** (`58` objs) / **`13.0 MB`** (`46` objs) | **-84.2% / -96.8%** |
| Ray Plasma used after `controller.fit` / fit end | `402.0` / `389.0` / `167.0 MB` (`104` objs) | **`0.0` / `0.0` / `0.0 MB`** (`8` objs) | **-100%** |
| Driver shared memory / node `/dev/shm` used | `581.93 MB` / `664.11 MB` | **`285.22 MB` / `371.10 MB`** | **-51.0% / -44.1%** |
| Driver RSS at end | `1770.69 MB` | **`1459.20 MB`** | **-17.6%** |
| `RolloutState` batch `cloudpickle` (Step 1 / 2) | `3.401 MB` / `4.273 MB` | **`0.859 MB` / `0.920 MB`** | **-74.7% / -78.5%** |
| `ReplayBuffer` `cloudpickle` (Step 1 / 2) | `3.284 MB` / `2.425 MB` | **`1.833 MB` / `1.565 MB`** | **-44.2% / -35.5%** |
| Active leases / Mooncake leftover objects / deleter warnings | N/A | **`0` leases / `0` objects / `0` warnings** | **Zero leak** |
| `mismatch/mismatch_k3_kl` (Step 1 / 2) | `0.0001188` / `0.0001532` | `0.0001097` / `0.0002673` | **Parity** |

### Disaggregated Mode (`RLDisaggregatedTrainer`, 6 Train + 2 Rollout H200s, `train_batch_size=12`, NCCL Weight Sync)

- **Auto-aligned config & clean sweep**: Setting `payload_store` on `RolloutConfig` alone automatically propagated to `WorkerConfig` with a shared `run_id`; completed with `0` warnings, `0` active leases, and `0` leftover Mooncake objects after `fit()` (`lease_actor_shutdown=true`).
- **Memory footprint**: Ray Plasma usage after `get_batch` stayed at `45.0 MB` (Step 1) and **`0.0 MB`** (Step 2), dropping to **`0.0 MB`** after Step 1 `controller.fit`; node `/dev/shm` stayed flat at `240.6 MB`, and `RolloutState` batch `cloudpickle` size was `0.327 MB / 0.366 MB`.
- **Producer-trainer overlap**: Completed 2 steps in `402.58 s`; with background `produce_loop` overlapped against Step 1 training and weight sync, Step 2 `time/get_batch` took **`0.20s`** with `mismatch/mismatch_k3_kl = 0.0001211 / 0.0001307`.
