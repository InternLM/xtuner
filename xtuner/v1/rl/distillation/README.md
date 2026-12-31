# RL Distillation（Online Rollout Teacher / Train Teacher / ModelResidencyPool）

- **适用范围**：全部 OPD / MOPD 场景（Reasoning RL、Agent RL、混合 MOPD 通用）。
- **核心入口**：`config.py`、`trainer_adapter.py`、`train_teacher_manager.py`、`rollout_teacher_manager.py`、`../model_utils.py`（`ModelResidencyPool`）。

## 双源合流

- **Online Rollout Teacher**：rollout 阶段把 `teacher_targets` 写入 `RolloutState`；`DistillationTrainerAdapter` 在构造 `TrainBatch` 时对齐目标，随后统一压缩为 `CompactTeacherTargets`，`teacher_indices` 单独负责路由。
- **Train Teacher**：`ActorWorker` 的 Stage 3 调用 `TrainTeacherManager.collect_targets(batch, sp_mesh=..., device=...)`，按 Teacher 分组、LPT 分块前向，并经 `TrainBatch.set_teacher_targets()` 写回**同一个** `TrainSample.teacher_targets` 槽位（紧凑 `CompactTeacherTargets`）。
- **职责分界**：`TrainTeacherManager` 只负责样本分组、分块、跨 rank 防死锁与紧凑写回；模型构建、驻留、预取与 FP8 scale 缓存全部交给 `ModelResidencyPool`。
- **ActorSnapshot 不存 Teacher 张量**：Stage 4 对 Teacher 来源完全无感知，统一从 `TrainBatch` 展开 `teacher_logprobs` / `target_token_ids`。

## `collect_targets` 契约

1. 每条样本在 `TrainBatch` 构造期由 `DistillationTrainerAdapter` 产出标量 `teacher_index`（`O(N)` 路由，不再扫描 `torch.unique(teacher_indices)`）。
2. 每个 Teacher 的样本按 `pack_max_length` 做 LPT 分块，经 `batch.iter_packs(chunks, spec, pad_to=[...])` 逐 chunk 物化；每个 chunk 只驻留一份已解析视觉张量。
3. Teacher `spec` 由 `PackSpec.from_model_cfg(entry.model_cfg, need_routed_experts=False, position_layout=..., sp_mesh=..., device=...)` 推导；纯文本 Teacher 自动得到 `need_visual=False, position_layout="2d"`。收到真实像素时在 `ray.get` 前直接报错；无像素的纯文本样本才清理冗余元数据并使用 `(1, T)` 位置。
4. 分块长度统一由 `_resolve_teacher_pack_length` 解析：真实 chunk 只 pad 到自身 token 数（`min(max(real_len, sp_size*min_local_len), pack_max_length)`）；`dispatcher="agrs"`、开启 Float8 或启用 `torch.compile` 的 Teacher 回退固定 `pack_max_length`，避免变长通信与 per-shape 重编译；SP 下先按 `ceil(pack_max_length/sp_size) >= min_sp_local_length` 预检 KDA FLA 下界。这些显式 `pad_to` 优先于 Student 的 `pack_align`，对齐不改变任何 Teacher（含固定形状 Teacher、0 命中 dummy 与空 batch）的前向长度。
5. Teacher 输出只经 `pack.seq_ctx.gather_sequence()` 回到全局布局（自动裁掉 SP padding），再按样本行 `batch.set_teacher_targets()` 写回。
6. 先跨 `WORLD` 执行 `all_reduce(MAX)` 得到 `global_chunks`；0 命中 rank 仍激活 Teacher 并跑匹配 `spec.position_layout` 的缩小 dummy pack（`_MIN_DUMMY_LENGTH=128`，SP 下按 `_DUMMY_TOKENS_PER_SP_RANK=8` 缩放），直到全局 chunk 数对齐。

## CPU 内存护栏

- `CompactTeacherTargets` 只保留 `shifted_labels != ignore_idx` 的监督位，`token_ids` 统一 `torch.int32`。
- 3D 目标宽度必须等于配置 `expected_top_k`，`top_k > 256` 仍合法；宽度不匹配说明可能误传 full-vocab dense logits，必须在 D2H 前直接 `ValueError`，不能在命中 rank 才因固定上限非对称失败。
- 单个 pack 的稠密目标只在 `iter_packs` 物化期间存在，pack 结束立即释放。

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
- **跨 rank 零命中防死锁**：`global_chunks > 0` 的 Teacher 必须在 0 命中 rank 上激活并跑 dummy pack；禁止以 `local_chunks == []` 为由跳过模型激活或预取。
- **Teacher spec 由 model_cfg 推导**：禁止在 manager 内手写 `sp_split` / `sp_gather` / `resolve_mm_inputs`，也禁止回退 `output_buffers` 或把 Teacher 目标塞回 `ActorSnapshot`。

## 测试规范

- `ModelResidencyPool` 通过构造参数 `model_factory` / `prefetch_fn` 注入替身，验证 `with_model` 生命周期、GC 时机、预取命中与异常清理。
- **禁止新增 `TrainTeacherManager.__new__` 单测**：它会绕过构造器，掩盖池的真实生命周期；生命周期行为在 `ModelResidencyPool` 层用公开 API 验证。
- `collect_targets` 行为测试使用真实 `TrainBatch` + `get_lpt_pack_infos` 路径，只替换 `build_frozen_model` 与外部 Ray 存储。
- 验证入口：`pytest tests/rl/test_on_policy_distillation.py tests/rl/test_train_teacher_context.py tests/rl/test_mopd_old_forward_skip.py tests/loss/test_distillation_old_logprobs_optional.py`。
