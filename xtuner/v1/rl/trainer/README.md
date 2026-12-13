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
| `offload_rollout_routed_experts` | 必须在 `.to(device)` 之前写入，否则 MoE 路由表会被误拷到显存                    |
| `strip_mm_token_type_ids`        | 解析视觉后丢弃模态标记，适配不接收该字段的混合配方                              |
| `position_layout`                | 真实 pack 与 dummy pack 统一使用的 `2d` / `mrope_3d` 位置布局                   |
| `loss_keys`                      | 消费方额外读取的 loss 字段；batch 未启用的可选字段在空 pack 中保持 `None`       |
| `require_teacher_targets`        | 缺少实际 Teacher 目标键（非仅 `teacher_indices`）的样本在物化前直接报错         |

## 硬不变量

- **空调度 pack `()`**：`RLDataPacker` 会给 pack 偏少的 DP rank 生成 `()`，必须经 `TrainBatch._make_all_padding_pack(spec)` 物化为满长 padding pack，禁止调用 `SequenceContext.cat([])`；其字段集合与非空 pack 同构，batch 未启用的可选字段（如 `rollout_logprobs`、Teacher 目标）必须为 `None`，禁止伪造零张量导致跨 DP rank 集合通信分支不一致。
- **dummy pack**：`make_dummy_pack(spec)` 按 1024-token 分块，并精确匹配 `position_layout`；不注入 `mm_token_type_ids`（dummy 无像素，GLM-5.3 在纯文本路径不会读取该字段）。0 命中 rank 也要跑，保证 FSDP / MoE EP / SP 通信不死锁（PR 3 接线）。
- **position_layout 双向一致**：`from_model_cfg` 对 `only_llm_forward=True` 组合模型与无 MRoPE 的纯文本 `TransformerConfig` 强制 `2d`；`_materialize_pack` 对 `2d` 角色的 3D `position_ids` 用 `copy(position_ids=None)` 重建标准 2D packed 位置，真实 pack 与 dummy pack 永不出现维度分叉。
- **混合多模态/纯文本 pack**：`need_visual and not strip_mm_token_type_ids` 时，只要 pack 内任一样本带 `mm_token_type_ids`，纯文本样本与 padding 段补 `TEXT_MODALITY_ID=0`。
- **SP 往返**：`SequenceContext.split()` 记录 `_global_seq_len`；`sp_mesh is None` 或 `size() <= 1` 时是零克隆、零同步的 no-op。`gather_sequence()` 自动 all-gather、裁掉 SP padding，并在结果短于 `global_seq_len` 时直接报错；业务层禁止手写 `sp_gather` 与手工截断。
- **Loss 构建**：`loss_cfg.build(pack.loss_fields, like=pack.seq_ctx)`；先 CPU `sp_split` 再 `.to(device)`，避免全长目标张量先在 GPU 形成尖峰。外部 `BaseLossConfig` 子类若覆写 `build()`，必须接受关键字参数 `*, like=None`（或 `**kwargs`）。
- **`compute_rollout_is` 实参**：传 `(seq_ctx.sp_mesh, seq_ctx.seq_lens_q)`，绝不传 `input_ids`。

## 兼容垫片（PR 2）

`iter_cpu_packs` / `resolve_mm_inputs` / `resolve_pack_refs` 保留原有签名，供 `TrainTeacherManager` 与旧测试使用；新代码只走 `iter_packs` / `iter_chunks` / `make_dummy_pack`。

## 验证入口

```bash
pytest tests/rl/test_train_batch_contract.py tests/rl/test_glm53_multimodal_inputs.py \
  tests/rl/test_routed_experts_dtype.py tests/loss/test_logprob_sp.py \
  tests/loss/test_ce_loss.py tests/loss/test_critic_loss.py tests/loss/test_mtp_ce_cpu_offsets.py
```
