# Mooncake Rollout 数据传输

XTuner RL 默认通过 Ray Object Store（Plasma `/dev/shm`）与 `RolloutState` 内联字段在采样、Rollout 推理、`ReplayBuffer` 和训练 Worker 之间传递数据。开启 Mooncake Store 后端（`PayloadStoreConfig(backend="mooncake")`）后，大体积张量与序列数组将改由 Mooncake Distributed Store 承载，控制面全程仅传递百字节级的轻量引用 `PayloadRef` 与元数据摘要 `TrainMeta`。

共卡训练（`RLColocateTrainer`）与非共卡分离训练（`RLDisaggregatedTrainer`）、同步与异步 `ReplayBuffer` 均支持 Mooncake 后端，上层算法与损失函数收到的数据结构与默认 Ray 后端完全一致。

Rollout 数据传输后端与模型权重同步通道相互独立配置：

- `RolloutConfig.payload_store` / `WorkerConfig.payload_store`：控制 Rollout 与训练之间的数据载荷存储后端（`"ray"` 或 `"mooncake"`）。
- `RolloutConfig.weight_transport_type`：控制训练向推理同步模型权重的通道（如共卡 `"ipc"`、非共卡 `"nccl"` 或 `"checkpoint_engine"`）。

## 环境与依赖要求

在启动开启 Mooncake 的 XTuner RL 任务前，请确认以下条件：

- 所有 Ray 节点以及运行 `mooncake_master` 的主机安装一致的 Python 环境与 Mooncake 版本。该后端依赖 `mooncake.structured_object_store`（`FieldSchema`、`MooncakeBundleTransfer`、`export_ref`、`import_ref`），建议使用 **Mooncake `>= 0.3.13`**（`0.3.12.post1` 起提供结构化对象接口，`0.3.13` 起支持已移除 manifest 的幂等清理）。安装方式参见 [Mooncake 官方构建与安装文档](https://kvcache-ai.github.io/Mooncake/getting_started/build.html)。
- 预先启动 `mooncake_master`（或提供 Mooncake HA 地址），并确保所有 Ray 节点均可访问该端口。XTuner 以客户端身份连接，不托管外部 `mooncake_master` 生命周期。
- 多机任务中请为 Ray 与 Mooncake 客户端配置互通的数据网 IP；本地回环地址 `127.0.0.1` 仅适用于单机任务。
- 预留充足的主机内存供生产端挂载 `global_segment_size` 与各客户端分配 `local_buffer_size`。
- 使用 RDMA（`protocol="rdma"`）时，需向运行环境暴露 RDMA 设备、放开内存锁定限制（`ulimit -l unlimited`），并在每个节点通过 `MOONCAKE_DEVICE` 或 `device_name` 显式指定对应数据网卡的本地 RDMA 设备名，避免自动选择跨多张 HCA 分散传输导致带宽退化。

## 快速配置后端

### 方式一：通过 `run_rl.sh` + 环境变量零改 `config.py` 一键启动

已有 RL 实验无需修改 `config.py`，直接在启动脚本（如调用 `examples/v1/scripts/run_rl.sh` 或 `run_rl_submit.sh` 前）导出环境变量即可切换至 Mooncake：

```bash
export XTUNER_PAYLOAD_STORE_BACKEND="mooncake"
export MOONCAKE_PROTOCOL="tcp"              # 或 "rdma"（各节点启动前配合 export MOONCAKE_DEVICE="mlx5_0"）
export MOONCAKE_GLOBAL_SEGMENT_SIZE="8gb"
export MOONCAKE_LOCAL_BUFFER_SIZE="2gb"

# 若未预设外部 MOONCAKE_MASTER，run_rl.sh 会在 RAY_RANK=0 节点自动后台拉起 mooncake_master
# （默认端口 MOONCAKE_MASTER_PORT=50051，日志写入 ${WORK_DIR}/mooncake_master_*.log，退出自动回收）
bash examples/v1/scripts/run_rl.sh \
  examples/v1/config/rl_qwen3_8B_grpo.py "lmdeploy" "$MODEL_PATH" "$DATA_PATH" "$EVAL_DATA_PATH"
```

若集群已有独立维护的 `mooncake_master`（或 HA 端点），预先导出 `export MOONCAKE_MASTER="<mooncake-master-ip>:50051"` 后，`run_rl.sh` 会直接复用该地址而不再本地自启进程。

### 方式二：在 `config.py` 中显式配置 `PayloadStoreConfig`

所有配置字段均遵循 **Python 显式传参 > 环境变量 > 默认值** 的三级优先级。若希望在 `config.py` 中显式声明，可构造 `PayloadStoreConfig` 传给 `RolloutConfig`（或 `WorkerConfig`）：

```python
from xtuner.v1.rl.rollout.storage import MooncakeStoreConfig, PayloadStoreConfig
from xtuner.v1.rl.rollout.worker import RolloutConfig

payload_store_cfg = PayloadStoreConfig(
    backend="mooncake",
    offload_multimodal=True,
    offload_trajectory=True,
    mooncake=MooncakeStoreConfig(
        master_server_address="10.0.0.1:50051",
        protocol="tcp",  # 或 "rdma"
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
`BaseRLTrainerConfig` 在校验阶段会自动对齐 `rollout_config.payload_store` 与 `train_worker_cfg.payload_store`：若仅在一侧显式配置了 `payload_store`，另一侧会自动继承相同配置并共享同一个运行级 `run_id`；若两侧均未显式配置，则同时从环境变量初始化并自动对齐 `run_id`。此外，`MOONCAKE_DEVICE` 与 `MOONCAKE_LOCAL_HOSTNAME` 在未显式硬编码时会在每个 Worker 节点本地延迟解析，适配异构网卡与多机 IP。
```

## 单机与双机部署实战

### 单机共卡（Colocate）快速启动

单机 8 卡共卡训练可直接使用本地回环地址与 TCP 协议：

```bash
# 1. 在后台启动本地 mooncake_master
mooncake_master \
  --rpc_port 50051 \
  --metrics_port 50052 \
  --default_kv_lease_ttl 3600s \
  --default_kv_soft_pin_ttl 3600s \
  >mooncake_master.log 2>&1 &

# 2. 启动共卡训练脚本（配置 master_server_address="127.0.0.1:50051", protocol="tcp"）
python train_rl_colocate.py
```

### 双机非共卡（Disaggregated）完整流程

以下示例使用两台 8 卡节点运行非共卡异步 GRPO 训练：Head 节点负责 Rollout 推理与控制面调度，Worker 节点负责 FSDP 训练。

| 节点 | 地址变量 | 承担角色 |
| --- | --- | --- |
| Head | `HEAD_IP` | Ray Head、`mooncake_master`、`DisaggAgentLoopManager`、`ReplayBuffer`、Rollout 实例 |
| Worker | `WORKER_IP` | Ray Worker、`TrainingWorker`（按需拉取各自 Pack 的 Mooncake 数据） |

#### 1. 选择传输协议并设置节点数据网地址

在 Head 节点设置数据网 IP 与协议：

```bash
export HEAD_IP="<head-data-network-ip>"
export MOONCAKE_PROTOCOL="tcp"  # 或 "rdma"

# 仅 RDMA：填写绑定在 HEAD_IP 上的设备名，并在启动 Ray 前导出
# export MOONCAKE_DEVICE="<head-rdma-device>"
```

在 Worker 节点设置相同协议及本机数据网 IP：

```bash
export HEAD_IP="<head-data-network-ip>"
export WORKER_IP="<worker-data-network-ip>"
export MOONCAKE_PROTOCOL="tcp"  # 或 "rdma"

# 仅 RDMA：填写绑定在 WORKER_IP 上的设备名，并在启动 Ray 前导出
# export MOONCAKE_DEVICE="<worker-rdma-device>"
```

#### 2. 在 Head 节点启动 Mooncake Master 与 Ray Head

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

#### 3. 在 Worker 节点加入 Ray 集群

```bash
ray stop --force
ray start \
  --address="${HEAD_IP}:6379" \
  --node-ip-address "${WORKER_IP}" \
  --num-gpus 8 \
  --disable-usage-stats
```

`MooncakeStoreConfig.local_hostname` 为 `None` 时默认优先读取 `MOONCAKE_LOCAL_HOSTNAME`，其次自动取当前进程所在节点的 `ray.util.get_node_ip_address()`。因此使用数据网 IP 启动 Ray 即可保证 Ray 与 Mooncake 走同一张数据网络。

#### 4. 构建并提交 `RLDisaggregatedTrainerConfig`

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
    train_worker_cfg=train_worker_cfg,  # 自动继承并对齐 payload_store 与 run_id
    rollout_config=rollout_config,
    agent_loop_manager_cfg=disagg_agent_loop_manager_cfg,
    replay_buffer_config=async_replay_buffer_cfg,
    ...,
)

trainer = trainer_cfg.build()
trainer.fit()
```

## 与推理引擎 Mooncake KV Cache Store 联合使用

XTuner 的 `PayloadStore` 与推理引擎侧的 Mooncake KV 缓存连接器（例如 LMDeploy `MooncakeStoreConnector` 或 SGLang HiCache Mooncake）职责彼此正交，需分别开启配置：

- **XTuner `PayloadStore`**：承载训练步必需真值（`routed_experts`、`mm_pixel`、`trajectory`），在样本丢弃或训练步完成后通过租约引用计数立即物理删除。
- **推理引擎 KV Cache Store**：承载可重算的前缀 KV / SSM 状态推理缓存。在 RL 每轮权重更新切换 `weight_version` 后，历史版本的旧 KV 条目通常不会立即远端删除，而是等待租约过期回收。

```{warning}
多步长稳训练中，**强烈建议为两者分配不同端口的独立 `mooncake_master` 实例**（物理隔离内存池与租约 TTL）：若共用同一个长租约（如 `3600s`）Master，历次迭代累积的历史 KV 缓存可能占满共享 Segment，导致训练必需的 `PayloadStore.put` 触发 `-800`（空间不足）报错。当 `RLTrainer` 检测到 `payload_store` 与 `lmdeploy_kv_transfer_config` 指向同一 `master_server_address` 时，会自动打印容量风险告警。
```

`run_rl.sh` 与 `run_rl_submit.sh` 原生支持一键拉起并自动清理双 `mooncake_master` 实例（并在 `MOONCAKE_CONFIG_PATH` 非空时自动透传给 Ray 作业）：

```bash
export XTUNER_PAYLOAD_STORE_BACKEND="mooncake"
export MOONCAKE_KV_START_MASTER=1                 # 在 RAY_RANK=0 额外拉起独立 KV 缓存 Master（默认端口 50061，300s 租约）
export MOONCAKE_KV_CACHE_LEASE_TTL="300s"
export MOONCAKE_CONFIG_PATH="/path/to/lmdeploy_mooncake.json"  # JSON 内 master_server_address 指向 <head-ip>:50061

bash examples/v1/scripts/run_rl.sh \
  /path/to/rl_config.py "lmdeploy" "$MODEL_PATH" "$DATA_PATH" "$EVAL_DATA_PATH"
```

## 配置参数参考

### `PayloadStoreConfig`

所有字段均遵循 **Config 显式传参 > 环境变量 > 默认值** 优先级：

| 字段 | 默认值 / 环境变量回退 | 说明 |
| --- | --- | --- |
| `backend` | `XTUNER_PAYLOAD_STORE_BACKEND`，默认 `"ray"` | 载荷存储后端，可选 `"ray"` 或 `"mooncake"`。 |
| `offload_multimodal` | `XTUNER_OFFLOAD_MULTIMODAL`，默认 `True` | 当 `backend="mooncake"` 时，是否在 `Sampler` 阶段将多模态像素（`pixel_values`、`pixel_values_videos`）写入 Mooncake。 |
| `offload_trajectory` | `XTUNER_OFFLOAD_TRAJECTORY`，默认 `True` | 当 `backend="mooncake"` 时，是否在 `ReplayBuffer.put` 阶段将完成样本的序列与对齐数组打包写入 Mooncake。 |
| `mooncake` | `MooncakeStoreConfig()` | Mooncake 连接、缓冲与容错参数。 |

### `MooncakeStoreConfig`

Python 中未显式指定的字段会自动回退读取对应环境变量：

| 字段 | 默认值 / 环境变量回退 | 说明 |
| --- | --- | --- |
| `master_server_address` | `MOONCAKE_MASTER`，默认 `""` | `mooncake_master` RPC 地址（如 `"10.0.0.1:50051"`）或 HA 端点。 |
| `local_hostname` | `MOONCAKE_LOCAL_HOSTNAME` → `ray.util.get_node_ip_address()` → `"127.0.0.1"` | 当前客户端对外通告的数据网地址（在各节点本地延迟解析）。 |
| `metadata_server` | `MOONCAKE_TE_META_DATA_SERVER`，默认 `"P2PHANDSHAKE"` | Transfer Engine 元数据服务地址；无外部 etcd/HTTP 元数据服务时保持 `"P2PHANDSHAKE"` 即可。 |
| `protocol` | `MOONCAKE_PROTOCOL`，默认 `"tcp"` | 传输协议，支持 `"tcp"` 或 `"rdma"`。 |
| `device_name` | `MOONCAKE_DEVICE`，默认 `""` | 本地 RDMA 设备名（如 `"mlx5_0"`）；在各节点本地延迟解析，多节点设备名不同时建议通过各节点环境变量 `MOONCAKE_DEVICE` 注入。 |
| `global_segment_size` | `MOONCAKE_GLOBAL_SEGMENT_SIZE`，默认 `"4gb"` | 贡献存储段的客户端向集群提供的 Mooncake 容量（支持字节整数或 `"512mb"`/`"8gb"` 字符串）。 |
| `local_buffer_size` | `MOONCAKE_LOCAL_BUFFER_SIZE`，默认 `"1gb"` | 客户端本地传输与暂存缓冲区大小。 |
| `chunk_bytes` | `MOONCAKE_CHUNK_BYTES`，默认 `None` | `MooncakeBundleTransfer.put` 分块大小（支持整数或 `"64mb"` 等字符串）。 |
| `replica_num` | `MOONCAKE_REPLICA_NUM`，默认 `1` | 对象副本数；设为 `>= 2` 时占用成倍容量，并在遇到瞬态传输错误（`-800`/`-703`）时开启指数退避重试。 |
| `key_prefix` | `MOONCAKE_KEY_PREFIX`，默认 `"xtuner-payload"` | Mooncake 对象键前缀。 |
| `run_id` | `MOONCAKE_RUN_ID`，默认自动生成 UUID 并跨端对齐 | 运行隔离后缀，实际键命名空间为 `{key_prefix}/{run_id}`。 |
| `retry_total_seconds` | `30.0` | 当 `replica_num > 1` 时的最大重试总时长（秒）。 |

**存储段（Segment）挂载规则**：并非每个进程都会挂载 `global_segment_size`。只有写入端（`Sampler`、`SessionServer` / `RolloutWorker`、`ReplayBuffer`）以 `contribute_segment=True` 挂载存储段；所有 `TrainingWorker` 均以 `contribute_segment=False`（`global_segment_size=0`）初始化，仅按需读取各自负责的 Pack；集中式租约删除客户端仅分配不超过 `64 MiB` 的本地缓冲用于读取待删对象的 manifest。规划容量时需确保总挂载段容量足以容纳 `(max_staleness + 1)` 步以内的在途批次与 `ReplayBuffer` 缓存样本（乘以 `replica_num`）。

## 三类外置载荷与生命周期管理

开启 Mooncake 后，XTuner 通过统一的不可变引用模型 `PayloadRef`（`kind: Literal["routed_experts", "mm_pixel", "trajectory"]`）管理三类大载荷：

1. **`routed_experts`（MoE R3 路由回放矩阵）**：当 `RolloutConfig.enable_return_routed_experts=True` 时，`SessionServer` 或 `RolloutWorker` 将每轮生成的路由专家 ID 数组 `[T, num_layers, top_k]` 写入 Mooncake 并绑定会话租约 `trace:{session_id}`（异常中断自动回滚未提交引用），导出训练样本时追加 `state:{uuid}` 租约，支持多轮 Agent 会话前缀安全共享。
2. **`mm_pixel`（多模态像素张量）**：当 `offload_multimodal=True` 时，`Sampler` 在数据集入口将 `pixel_values` 与 `pixel_values_videos` 写入 Mooncake；同一 Prompt 克隆出的 `prompt_repeat_k` 条样本共享同一份像素对象，各自持有独立的 `mm_lease_owner` 租约，过期重采（`reset_response()`）时保留像素不重复上传。
3. **`trajectory`（完成样本轨迹包）**：当 `offload_trajectory=True` 时，`ReplayBuffer.put` 将已完成样本的序列与对齐数组（`input_ids`、`labels`、`prompt_ids`、`tokens`、`response_ids`、`response_model_steps`、`logprobs`、`position_ids`、`teacher_targets` 及多模态网格 `image_grid_thw`/`video_grid_thw`/`mm_token_type_ids`）打包为紧凑二进制块写入 Mooncake，并在 `RolloutState` 上仅保留 `TrainMeta`、`min_response_model_step`、`response_supervision_mask` 与 `deferred_response_mask`。
   - **调度层零 Mooncake IO**：`ReplayBuffer` 的序列/Token 级过期刷新、动态响应掩码（通过 `response_supervision_mask` 与 `deferred_response_mask` 精确维护含工具观测 `-100` 空洞的监督计数，待 Worker 还原时一次性盖回 `labels`）以及 `TrainingController` 的优势计算与分 Pack 规划**全程不读取 Mooncake**。
   - **Worker 按需惰性还原**：只有分到对应样本的 `TrainingWorker` 在本地构建 `TrainBatch` 及逐 Pack 迭代前向时，才按需拉回 `trajectory`、`mm_pixel` 与 `routed_experts`（并在归还底层传输缓冲前拷出独立副本，防止零拷贝缓冲覆写）。

**确定性回收与断点续训**：

- **引用计数删除**：按运行隔离命名的 `PayloadLeaseManagerActor`（`payload_lease_manager_{run_id}`）按 `lease_key` 维护持有者集合；当会话销毁、样本丢弃或训练步完成后对应持有者释放租约，集合归零时立即调用 `cleanup_dataproto` 物理删除远端对象（或释放 Ray Plasma 对象），并在 `RLTrainer` 结束时销毁该 Actor。
- **退出兜底清扫**：`RLColocateTrainer` 与 `RLDisaggregatedTrainer` 在 `fit()` 结束的 `finally` 阶段均会执行 `sweep()`，按正则清除 `{key_prefix}/{run_id}/` 下残留的所有对象（例如异步过采样未消费完的缓存样本）。
- **Checkpoint 快照兼容**：执行 `ReplayBuffer` 状态保存时，外部 `PayloadRef` 会自动拉回封装为 `SerializedPayloadRef` 落盘；从断点恢复时自动写回新的 Mooncake 实例并重新注册租约。

## 端到端实测效果（8×H200）

在单机 8×H200 上基于 `Qwen3.5-35B-A3B` + `lmdeploy` `main`（VLM + MoE，开启 R3 `enable_return_routed_experts=True`、多模态 `geometry3k_longtail_96.jsonl` 图片输入与异步 `ReplayBuffer`，2 steps）进行端到端 GRPO 实测：

### 共卡模式（`RLColocateTrainer`，8×H200，`train_batch_size=32, prompt_repeat_k=2`）

| 指标 | 纯 Ray（`backend="ray"`） | Mooncake（`backend="mooncake"`） | 变化幅度 |
| --- | --- | --- | --- |
| 端到端 `fit()` 总耗时（2 steps） | `512.23 s`（`293.73 s` / `218.48 s`） | **`470.55 s`**（`283.13 s` / `183.89 s`） | **-8.1%（快 41.7 s）** |
| 训练阶段 `controller.fit` 耗时（Step 1 / 2） | `126.54 s` / `123.95 s` | **`121.99 s` / `109.59 s`** | **-3.6% / -11.6%** |
| `produce_batch` 后 Ray Plasma 占用（Step 1 / 2） | `419.0 MB`（216 对象）/ `401.0 MB`（214 对象） | **`66.0 MB`**（58 对象）/ **`13.0 MB`**（46 对象） | **-84.2% / -96.8%** |
| `controller.fit` 后 / 训练退出时 Plasma 残留 | `402.0` / `389.0` / `167.0 MB`（104 对象） | **`0.0` / `0.0` / `0.0 MB`**（8 对象） | **-100%** |
| Driver 共享内存映射 / 整机 `/dev/shm` 占用 | `581.93 MB` / `664.11 MB` | **`285.22 MB` / `371.10 MB`** | **-51.0% / -44.1%** |
| Driver 常驻内存（RSS） | `1770.69 MB` | **`1459.20 MB`** | **-17.6%** |
| 单批 `RolloutState` `cloudpickle` 体积（Step 1 / 2） | `3.401 MB` / `4.273 MB` | **`0.859 MB` / `0.920 MB`** | **-74.7% / -78.5%** |
| `ReplayBuffer` `cloudpickle` 体积（Step 1 / 2） | `3.284 MB` / `2.425 MB` | **`1.833 MB` / `1.565 MB`** | **-44.2% / -35.5%** |
| `fit()` 退出后活跃租约 / Mooncake 残留对象 / 删除告警 | N/A | **`0` 个租约 / `0` 个对象 / `0` 条告警** | **零泄漏** |
| 训练数值一致性 `mismatch/mismatch_k3_kl`（Step 1 / 2） | `0.0001188` / `0.0001532` | `0.0001097` / `0.0002673` | **精度对齐** |

### 非共卡模式（`RLDisaggregatedTrainer`，6 卡 Train + 2 卡 Rollout，`train_batch_size=12`，NCCL 权重同步）

- **自动对齐与零泄漏**：仅在 `RolloutConfig` 设置 `payload_store` 时自动完成训练侧配置与 `run_id` 对齐，全程 `0` 告警，退出后活跃租约与 Mooncake 残留对象数均为 `0`（`lease_actor_shutdown=true`）。
- **内存与共享内存表现**：`get_batch` 后 Ray Plasma 占用仅 `45.0 MB`（Step 1）/ **`0.0 MB`**（Step 2），Step 1 `controller.fit` 后为 **`0.0 MB`**；整机 `/dev/shm` 全程稳定在 `240.6 MB`，单批 `RolloutState` 序列化体积仅 `0.327 MB / 0.366 MB`。
- **异步流水重叠**：2 步总耗时 `402.58 s`；后台 `produce_loop` 与前台训练并行执行后，Step 2 的 `time/get_batch` 仅耗时 **`0.20s`**，`mismatch/mismatch_k3_kl = 0.0001211 / 0.0001307`。
