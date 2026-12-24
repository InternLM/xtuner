# RL Distillation（Online Rollout Teacher / Train Teacher / ModelResidencyPool）

- **适用范围**：全部 OPD / MOPD 场景（Reasoning RL、Agent RL、混合 MOPD 通用）。
- **核心入口**：`config.py`、`trainer_adapter.py`、`train_teacher_manager.py`、`rollout_teacher_manager.py`、`../model_utils.py`（`ModelResidencyPool`）。

## 双源合流

- **Online Rollout Teacher**：rollout 阶段把 `teacher_targets` 写入 `RolloutState`；`DistillationTrainerAdapter` 在构造 `TrainBatch` 时投影为紧凑的 `teacher_logprobs` / `target_token_ids`。
- **Train Teacher**：`ActorWorker` 的 Stage 3 调用 `TrainTeacherManager.compute_teacher_outputs_for_batch()`，按 Teacher 重组样本、LPT 分块前向并 scatter 回原始 pack 的 loss context。
- **职责分界**：`TrainTeacherManager` 只负责样本分组、分块、跨 rank 防死锁与输出 scatter；模型构建、驻留、预取与 FP8 scale 缓存全部交给 `ModelResidencyPool`。

## ModelResidencyPool

- `ResidencyEntry(name, model_cfg, load_from, fsdp_cfg, residency)` 只描述冻结模型的加载规格，不感知 `PackSpec`、蒸馏损失或 `TrainBatch`；`name` 必须唯一，`residency` 支持：
  - `gpu`：构建后常驻计算设备，跨多次 `with_model` 不卸载；
  - `cpu`：构建后常驻 CPU，每次使用时 `to_device` 上卡，回调结束退回 CPU；
  - `disk`：按需加载，回调结束立即销毁。
- `pool.with_model(index, fn, timings=None, *, prefetch_next=None)` 是访问模型的唯一入口：

```mermaid
flowchart TD
    A["with_model(index, fn, timings=None, *, prefetch_next=None)"] --> B["onload：cpu 上卡 / disk 消费 prefetch 或现场加载"]
    B --> C["attach FP8 scales"]
    C --> D["可选 prefetch_next：在 onload 结束后、compute 计时开始前调度"]
    D --> E["result = fn(model)，compute 计时"]
    E --> F{"residency?"}
    F -->|"disk"| G["清空栈帧 model 引用 -> drop 槽位 -> synchronize -> gc.collect -> empty_cache"]
    F -->|"cpu"| H["to_device('cpu') -> 清空栈帧 model 引用 -> empty_cache"]
    F -->|"gpu"| I["清空栈帧 model 引用，保留在设备"]
    G --> J["返回 result"]
    H --> J
    I --> J
```

- `prefetch(index)` 只对 `disk` entry 生效：主线程构建 meta shell，后台单线程预读 checkpoint。同一时刻最多一个待消费预取；重复预取同一条目幂等跳过，预取另一条目立即报错。调用方必须在 `finally` 中执行 `finish_prefetch()`（或 `release_all()`）。首次遇到 `NotImplementedError`（如无法在 CPU 准备的 Float8 模型）会记入 `_prefetch_unsupported`，之后该 entry 不再构建 shell 或投递线程。
- `drop(index)` 只清空池内槽位；`disk` 的完整释放顺序由 `with_model` 收口。`offload_all_to_cpu()` 把常驻模型退回 CPU；`release_all()` 清空模型、FP8 缓存与预取线程。
- `ModelResidencyTimings` 按 entry 名分桶记录 `onload` / `compute` / `offload` 秒数，`to_dict()` 直接供 TensorBoard 使用；`prefetch_next` 调度不计入 `compute`。`TrainTeacherTimings` 是其 Teacher 兼容子类（`by_teacher` 即 `by_name`）。

## 硬不变量

- **Disk GC 时机**：必须走 `with_model` 回调。禁止恢复 `with activate() as model:` 这类把裸模型绑定到外层局部变量的接口——外层引用会阻止 `gc.collect()` 回收 disk 权重。
- **异常路径断链**：回调或 onload 抛异常时，`with_model` 先 `traceback.clear_frames()` 清除 traceback 子帧里的 `model` / `prepared` 张量引用，再执行 disk 的卸载与 `gc.collect()`，因此 `except` 块内权重已释放，堆栈文本仍完整保留。
- **进程组复用**：所有 FSDP/EP/SP 通信组由 `xtuner/v1/utils/dist_utils.py::get_device_mesh()` 按拓扑进程级缓存复用，`ModelResidencyPool` 严禁对缓存通信组调用 `dist.destroy_process_group()`——PyTorch `DTensor` 的 `ShardingPropagator` LRU 仍持有它们，销毁后下一次重建 disk Teacher 会直接崩溃。
- **FP8 scale 缓存**：Teacher 冻结，首次 onload 把 `_precomputed_scale` 快照到 CPU；后续 onload 优先 reattach，仅 shape 或数量不匹配时才重算 amax。
- **单样本单 Teacher**：当前 `DistillationConfig` 保证每个样本至多路由到 1 位 Teacher。

## 测试规范

- `ModelResidencyPool` 通过构造参数 `model_factory` / `prefetch_fn` 注入替身，验证 `with_model` 生命周期、GC 时机、预取命中与异常清理。
- **禁止新增 `TrainTeacherManager.__new__` 单测**：它会绕过构造器，掩盖池的真实生命周期；生命周期行为在 `ModelResidencyPool` 层用公开 API 验证。
- 验证入口：`pytest tests/rl/test_on_policy_distillation.py tests/rl/test_train_teacher_context.py`。
