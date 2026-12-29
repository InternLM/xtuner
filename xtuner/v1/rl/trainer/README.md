# RL Trainer（TrainBatch / PackSpec / Actor & Critic Worker）

- **适用范围**：全部 RL 场景（Reasoning RL、Agent RL、混合 MOPD）的统一训练后端。
- **核心入口**：`train_batch.py`、`train_sample.py`、`compact_teacher_targets.py`、`routed_experts.py`、`actor_worker.py`、`critic_worker.py`。

## 数据流

`TrainingController` 只生成索引计划，`TrainBatch` 保存 CPU 样本并统一执行位移、打包和目标写回。消费方用不可变 `PackSpec` 声明需求，通过公开 `pack()` / `iter_packs()` 获取已解析、已上设备且完成 SP 切分的 `ReadyPack`；公开出口不携带未解析 Ray `ObjectRef`。

```mermaid
flowchart LR
    A["RolloutState[]"] --> B["RLDataPacker<br/>索引 plan"]
    B --> C["TrainBatch<br/>CPU 唯一样本源"]
    C --> D["pack / iter_packs<br/>ReadyPack"]
    D --> E["Actor Stage 1/2/4"]
    D --> F["Critic / Train Teacher"]
```

## PackSpec 规格单

消费方统一通过 `PackSpec.from_model_cfg(model_cfg, ...)` 或显式字段声明需求；非法 `loss_keys` 在构造时立即报错。

| 字段                             | 语义                                                                     |
| -------------------------------- | ------------------------------------------------------------------------ |
| `need_visual`                    | 组合模型且运行视觉塔时为 True；False 遇到像素立即报错，不调用 `ray.get`  |
| `need_routed_experts`            | 仅 MoE Actor/Ref 需要；Critic 与 Teacher 丢弃                            |
| `offload_rollout_routed_experts` | 本地 SP 路由分片留在 CPU 或随 pack 上设备                                |
| `position_layout`                | 真实与 dummy pack 共用 `2d` / `mrope_3d`；非视觉 consumer 强制 `2d`      |
| `loss_keys`                      | `()` 只产 `shifted_labels`；显式元组按需物化；`None` 物化 batch 全量字段 |
| `require_teacher_targets`        | 缺少实际 Teacher 目标时，在模型前向前报错                                |
| `sp_mesh` / `device`             | SP 通信组与目标设备；`None` 或单 rank 时 SP 是 no-op                     |

混合 VLM batch 中的纯文本样本没有像素，非视觉 consumer 只清理冗余模态元数据并重建 `(1, T)` 位置。视觉 consumer 在 NCCL/Gloo 下仅 SP rank 0 拉取像素并广播，异常同步给全组。

## 紧凑 Teacher 目标

Rollout Teacher 与 Train Teacher 都写入 `TrainSample.teacher_targets: CompactTeacherTargets | None`：

- 只保留 `shifted_labels != ignore_idx` 的监督位，ID 以 CPU `int32` 保存，展开时升为 `long`；忽略位补零。
- 3D 目标宽度必须等于配置 `expected_top_k`，包括 `top_k > 256` 的合法配置；不匹配的 full-vocab 张量立即报错。
- `pack()` / `iter_packs()` 仅为当前 pack 展开 `teacher_logprobs` / `target_token_ids`；`teacher_indices` 单独负责路由，不算目标。
- Stage 4 使用 `require_teacher_targets=True` 校验目标；`tool_protocol` 独立保存，不被 Train Teacher 覆写。

## 四阶段与纯 Top-K OPD 快路径

1. **Old Policy**：`requires_old_logprobs=False` 时跳过前向、设备传输、CPU 快照与 FP8 scale 预计算。
2. **Ref（可选）**：`use_kl_loss=True` 时计算 `ref_logprobs`，该配置必须保留 old logprobs。
3. **Train Teacher（可选）**：先跨 rank 对齐 chunk 数，再分块前向并紧凑写回；0 命中 rank 仍跑架构匹配的 dummy pack。
4. **Policy Update**：`loss_cfg.build(pack.loss_fields, like=pack.seq_ctx)`；快路径 step 0 复用 Top-K log-partition 捕获起始策略指标。

## PPO Critic 指标

- 每次更新按监督 token 统计 `|value - old_value| > cliprange_value` 的数量。带 `old_values` 的空 pack 也上报零计数，所有 rank 在 `finalize_metrics` 中一起求和。无 `old_values` 的 SFT MSE 不上报。
- 控制器只从 rank 0 读取全局计数，跨更新累加 `critic/value_clip_count` 和 `critic/value_valid_count`，两者之比为 `critic/value_clip_frac`（分母为零时为 0）。`critic/value_loss` 和 `critic/grad_norm` 按更新取平均。
- 仅 session GAE 在恢复全局行序后对动作 token 统计更新前的 `critic/value_mean`、`critic/value_std` 和未归一化的 `critic/return_mean`、`critic/return_std`。`critic/explained_variance = 1 - Var(return - value) / Var(return)`，使用总体方差，回报恒定时记为 0；无动作 token 时不报这组指标。

## 硬不变量

- **空调度 pack `()`**：物化为字段同构的全 padding pack；未启用的可选字段为 `None`，禁止伪造零张量改变跨 rank 分支。
- **动态长度**：`iter_packs(..., pad_to=[...])` 只按真实长度 padding；Float8、AGRS 或启用 `torch.compile` 的 Teacher 回退固定 `pack_max_length`。
- **路由专家**：先完成 `to(device).split(sp_mesh)`，再只物化本地 `1/sp_size` 分片；padding 用显式 `_RoutedExpertsPadding` 哨兵，裸 Tensor 输入直接报错。
- **SP 往返**：只走 `SequenceContext.split()` / `gather_sequence()`；切分不得覆写原全长路由表，业务层禁止手写裁 pad。
- **Loss 构建**：loss 字段先 CPU SP 切分再上设备；外部 `BaseLossConfig.build()` 必须接受 `like=None` 或 `**kwargs`。
- **采样与工具字段**：`trial_grad_tokens` 在真实与空 pack 上对称生成；`tool_protocol` padding 为 `(1, L, 2)`、`int32`、`-1`。

## 验证入口

```bash
pytest tests/rl/test_train_batch_contract.py tests/rl/test_glm53_multimodal_inputs.py \
  tests/rl/test_routed_experts_dtype.py tests/rl/test_mopd_old_forward_skip.py \
  tests/loss/test_distillation_old_logprobs_optional.py --durations=0
```
