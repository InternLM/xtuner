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
| `offload_rollout_routed_experts` | `False` 时本地路由分片随 pack 上卡；`True` 时留在 CPU（SP 切分后才判定）        |
| `position_layout`                | 真实 pack 与 dummy pack 统一使用的 `2d` / `mrope_3d` 位置布局                   |
| `loss_keys`                      | `()` 只产 `shifted_labels`；显式元组按需物化；`None` 显式物化 batch 全量字段    |
| `require_teacher_targets`        | 缺少实际 Teacher 目标键（非仅 `teacher_indices`）的样本在物化前直接报错         |
| `sp_mesh` / `device`             | 角色的 SP 通信组与上卡目标；`None` 或 `size() <= 1` 时 SP 往返是零拷贝 no-op    |

## 硬不变量

- **空调度 pack `()`**：`RLDataPacker` 会给 pack 偏少的 DP rank 生成 `()`，必须经 `TrainBatch._make_all_padding_pack(spec)` 物化为满长 padding pack，禁止调用 `SequenceContext.cat([])`；其字段集合与非空 pack 同构，batch 未启用的可选字段（如 `rollout_logprobs`、Teacher 目标）必须为 `None`，禁止伪造零张量导致跨 DP rank 集合通信分支不一致。
- **dummy pack**：`make_dummy_pack(spec)` 按 1024-token 分块，并精确匹配 `position_layout`；不注入 `mm_token_type_ids`（dummy 无像素，GLM-5.3 在纯文本路径不会读取该字段）。0 命中 rank 也要跑，保证 FSDP / MoE EP / SP 通信不死锁（PR 3 接线）。
- **from_model_cfg 只收真实 config**：统一 `isinstance(BaseComposeConfig)` / `isinstance(TransformerConfig)`，其他类型直接 `TypeError`；`not need_visual` 一律收敛 `2d`；`_materialize_pack` 对 `2d` 角色的 3D `position_ids` 用 `copy(position_ids=None)` 重建标准 2D packed 位置，真实 pack 与 dummy pack 永不出现维度分叉。
- **混合多模态/纯文本 pack**：`need_visual` 时只要 pack 内任一样本带 `mm_token_type_ids`，纯文本样本与 padding 段补 `TEXT_MODALITY_ID=0`。
- **SP0 像素广播**：`_apply_visual_spec` 调 `resolve_mm_inputs(seq_ctx, sp_mesh=spec.sp_mesh)`；支持 NCCL/Gloo 时仅 SP rank 0 `ray.get` 像素并 `broadcast_batch`，leader 异常以字符串广播唤醒 follower，HCCL 等后端回退各 rank 本地解析。
- **路由专家 post-split 预分片**：`_materialize_pack` 先暂存 `rollout_routed_experts` 再置空，等 `to(device).split(sp_mesh)` 完成后由 `_attach_routed_experts_shard` 用 `global_seq_len` / `shard_start` / 本地 `input_ids` 宽度只物化 `1/sp_size` 分片；`SequenceContext` 永不持有半切分态。全 pack 的 Ref 一次性 `ray.get` 并做 uint16 越界校验，坏值在所有 SP rank 对称报错，避免集体通信死锁；padding 行按 `(g*K + l + k) % E` 确定性均衡填充，不扰动全局 RNG。
- **SP 往返**：`SequenceContext.split()` 记录 `_global_seq_len`；`sp_mesh is None` 或 `size() <= 1` 时是零克隆、零同步的 no-op。`gather_sequence()` 自动 all-gather、裁掉 SP padding，并在结果短于 `global_seq_len` 时直接报错；业务层禁止手写 `sp_gather` 与手工截断。
- **Loss 构建**：`loss_cfg.build(pack.loss_fields, like=pack.seq_ctx)`；先 CPU `sp_split` 再 `.to(device)`，避免全长目标张量先在 GPU 形成尖峰。外部 `BaseLossConfig` 子类若覆写 `build()`，必须接受关键字参数 `*, like=None`（或 `**kwargs`）。
- **`pad_to` 动态长度**：`materialize(..., pad_to=...)` / `iter_packs(..., pad_to=[...])` / `_make_all_padding_pack(..., length=...)` 允许 Teacher 只按真实长度物化；校验 `total_tokens <= pad_to <= pack_max_length`，空调度 pack 的 `0` 钳位为 `1`。
- **`trial_grad_tokens` 与 `tool_protocol`**：`loss_reduction="sample"` 的批在真实 pack 与空 pack 上都生成 `int32` `trial_grad_tokens`（需在 `loss_keys` 中显式请求，或传 `None`）；`tool_protocol` 的 padding 为 `(1, L, 2)`、`-1`、`int32`。
- **`compute_rollout_is` 实参**：传 `(seq_ctx.sp_mesh, seq_ctx.seq_lens_q)`，绝不传 `input_ids`。

## 兼容垫片（PR 2）

`resolve_pack_refs` 保留原签名（内部改走 post-split 预分片原语），供 `TrainTeacherManager` 与尚未迁移的旧测试使用；新代码只走 `iter_packs(..., pad_to=...)` / `make_dummy_pack`。

## 验证入口

```bash
pytest tests/rl/test_train_batch_contract.py tests/rl/test_glm53_multimodal_inputs.py \
  tests/rl/test_routed_experts_dtype.py tests/loss/test_logprob_sp.py \
  tests/loss/test_ce_loss.py tests/loss/test_critic_loss.py tests/loss/test_mtp_ce_cpu_offsets.py
```
