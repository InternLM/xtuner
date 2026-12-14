# RL Trainer（TrainBatch / PackSpec / Actor & Critic Worker）

- **适用范围**：全部 RL 场景（Reasoning RL、Agent RL、混合 MOPD）的统一训练后端。
- **核心入口**：`train_batch.py`、`actor_worker.py`、`critic_worker.py`、`role_worker.py`、`controller.py`、`pack.py`。

## 数据流

`RolloutState[]` 先由 `TrainingController._build_pack_plan`（`RLDataPacker`）只算出索引计划，再由 `TrainBatch` 作为 CPU 唯一事实源收口样本与 loss 字段；各角色用不可变 `PackSpec` 声明需求，由 `TrainBatch` 惰性物化成品 pack。

```mermaid
flowchart LR
    A["RolloutState[]"] --> B["RLDataPacker<br/>只生成索引 plan"]
    B --> C["TrainBatch<br/>CPU 样本与 loss 字段"]
    C --> D["iter_packs(spec)<br/>解析 Ref + to(device) + SP split"]
    D --> E["ActorWorker Stage 1/2/4"]
    D --> F["CriticWorker"]
```

## PackSpec 规格单

消费方统一通过 `PackSpec.from_model_cfg(model_cfg, ...)` 声明需求，`TrainBatch` 是唯一物化出口：

| 字段                             | 语义                                                                            |
| -------------------------------- | ------------------------------------------------------------------------------- |
| `need_visual`                    | 组合模型且 `only_llm_forward=False` 时为 True；False 会清空像素、网格与模态标记 |
| `need_routed_experts`            | 仅 MoE Actor/Ref 需要；Critic 与 Teacher 丢弃                                   |
| `offload_rollout_routed_experts` | 本地 `1/sp_size` 路由分片留在 CPU（False 时在 SP 切分后只搬运该分片上卡）       |
| `strip_mm_token_type_ids`        | 解析视觉后丢弃模态标记，适配不接收该字段的混合配方                              |
| `position_layout`                | 真实 pack 与 dummy pack 统一使用的 `2d` / `mrope_3d` 位置布局                   |
| `loss_keys`                      | 消费方额外读取的 loss 字段；batch 未启用的可选字段在空 pack 中保持 `None`       |
| `require_teacher_targets`        | 缺少实际 Teacher 目标键（非仅 `teacher_indices`）的样本在物化前直接报错         |

## 紧凑 Teacher 目标（`CompactTeacherTargets`）

Rollout Teacher 与 Train Teacher 共用 `TrainSample.teacher_targets` 一个槽位：

- **只存监督位**：`TrainBatch.set_teacher_targets()` 按样本 `shifted_labels != -100` 切片，Agent RL 长 prompt 可省 5x–20x Host CPU 内存。
- **int32 目标 id**：`token_ids` 统一以 `torch.int32` 存储在 CPU（安全覆盖词表 ≤ 2.1B），展开成 pack loss 字段时才升为 `torch.long`。
- **full-vocab 护栏**：`MAX_CACHED_TEACHER_TOP_K = 256`；更宽的目标（full-vocab logits 的伪装）在写入时直接 `ValueError`。
- **按 pack 展开**：`iter_packs` / `iter_chunks` 只在当前 pack 内把紧凑目标展开为稠密 `teacher_logprobs` / `target_token_ids`（忽略位补零），pack 结束即释放。
- **Stage 校验**：Stage 4 在 Teacher 激活时传 `require_teacher_targets=True`；Rollout Teacher 字段 dict 与 Train Teacher 紧凑目标都算有效目标，仅 `teacher_indices` 不算。

## 四阶段与纯 Top-K OPD 快路径

1. **Stage 1（Old Policy）**：`loss_cfg.requires_old_logprobs=False` 时（纯 Top-K OPD 且五门控全部关闭），跳过 `engine.forward_only`、pack 上卡与 FP8 scale 预计算，`ActorSnapshot.old_logprobs=None`。
2. **Stage 2（Ref，可选）**：`use_kl_loss=True` 时计算 `ref_logprobs`；该配置必然要求 old logprobs。
3. **Stage 3（Train Teacher，可选）**：`TrainTeacherManager.collect_targets(batch)` 直接把紧凑目标写回 `TrainBatch`。
4. **Stage 4（Policy Update）**：`loss_cfg.build(pack.loss_fields, like=pack.seq_ctx)`；step 0 在快路径上透传 `capture_start_logprobs=True`，复用 top-k log-partition 采集 step0-sample 熵 / mismatch / rollout-IS 指标。

## 硬不变量

- **空调度 pack `()`**：`RLDataPacker` 会给 pack 偏少的 DP rank 生成 `()`，必须经 `TrainBatch._make_all_padding_pack(spec)` 物化为满长 padding pack，禁止调用 `SequenceContext.cat([])`；其字段集合与非空 pack 同构，batch 未启用的可选字段（如 `rollout_logprobs`、Teacher 目标）必须为 `None`，禁止伪造零张量导致跨 DP rank 集合通信分支不一致。
- **dummy pack**：`make_dummy_pack(spec)` 按 1024-token 分块，并精确匹配 `position_layout`；不注入 `mm_token_type_ids`（dummy 无像素，GLM-5.3 在纯文本路径不会读取该字段）。0 命中 rank 也要跑，保证 FSDP / MoE EP / SP 通信不死锁。
- **position_layout 双向一致**：`from_model_cfg` 对 `only_llm_forward=True` 组合模型与无 MRoPE 的纯文本 `TransformerConfig` 强制 `2d`；`_materialize_pack` 对 `2d` 角色的 3D `position_ids` 用 `copy(position_ids=None)` 重建标准 2D packed 位置，真实 pack 与 dummy pack 永不出现维度分叉。
- **混合多模态/纯文本 pack**：`need_visual and not strip_mm_token_type_ids` 时，只要 pack 内任一样本带 `mm_token_type_ids`，纯文本样本与 padding 段补 `TEXT_MODALITY_ID=0`。
- **SP 往返**：`SequenceContext.split()` 记录 `_global_seq_len`；`sp_mesh is None` 或 `size() <= 1` 时是零克隆、零同步的 no-op。`gather_sequence()` 自动 all-gather、裁掉 SP padding，并在结果短于 `global_seq_len` 时直接报错；业务层禁止手写 `sp_gather` 与手工截断。
- **路由专家 SP 预分片**：`rollout_routed_experts` 不参与 `SequenceContext.to()` / `split()`；`_materialize_pack()` 与 `make_dummy_pack()` 在 `split(sp_mesh)` 之后直接读取 `global_seq_len` / `shard_start` / 本地 `input_ids` 宽度，只分配并挂回本地 `1/sp_size` 分片（256K GLM-5.3 pack 在 `sp_size=16` 下 11.25 MiB，而非 180 MiB），`offload=False` 时也只搬运该分片；`sequence_context.py` 不得引入半切分标志。
- **对称校验与确定性 padding**：单 pack 批量 `ray.get` 后在区间裁剪前校验越界 expert id（`uint8` / `uint16` 免扫表），坏值落在任何 rank 区间都会让全 SP 组对称报错、不触发 NCCL 死锁；pack padding 与 dummy padding 按全局位置 `(g*K + l + k) % E` 周期平铺，零全局 CPU RNG 扰动、逐比特 SP 等价，SP 对齐尾仍补 0。
- **Loss 构建**：`loss_cfg.build(pack.loss_fields, like=pack.seq_ctx)`；先 CPU `sp_split` 再 `.to(device)`，避免全长目标张量先在 GPU 形成尖峰。外部 `BaseLossConfig` 子类若覆写 `build()`，必须接受关键字参数 `*, like=None`（或 `**kwargs`）。
- **`compute_rollout_is` 实参**：传 `(seq_ctx.sp_mesh, seq_ctx.seq_lens_q)`，绝不传 `input_ids`。

## 已删除的旧垫片（PR 3）

- `iter_cpu_packs` 与 `resolve_pack_refs` 已删除；调用方统一改走 `iter_packs` / `iter_chunks` / `make_dummy_pack`。
- `resolve_mm_inputs` 暂时保留：`tests/datasets/test_rl_glm53_vl_tokenize_fn.py`（PR 4）与 `tests/rl/test_glm53_multimodal_inputs.py` 仍直接导入它，Step 3 汇总时再迁移。
- 生产代码除 `train_batch.py` 自身外，不得再引用上述任何垫片。

## 验证入口

```bash
pytest tests/rl/test_train_batch_contract.py tests/rl/test_glm53_multimodal_inputs.py \
  tests/rl/test_routed_experts_dtype.py tests/loss/test_logprob_sp.py \
  tests/loss/test_ce_loss.py tests/loss/test_critic_loss.py tests/loss/test_mtp_ce_cpu_offsets.py \
  tests/loss/test_actor_snapshot_bind.py tests/loss/test_distillation_old_logprobs_optional.py \
  tests/rl/test_mopd_old_forward_skip.py
```
