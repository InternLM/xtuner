# DataProto（SequenceContext 与 RolloutState 核心契约）

- **适用范围**：全链路共享底层数据结构（SFT、Reasoning RL、Agent RL、混合 MOPD）。
- **核心入口**：`sequence_context.py`、`rl_data.py`、`utils.py`。

## SequenceContext 硬不变量

- `SequenceContext` 永远是**已解析完毕的完整张量对象**，不得夹带未解析的 `ray.ObjectRef`；Ray Ref 由 `TrainBatch` 按 `PackSpec` 私有化解析。
- `split(sp_mesh)` 记录切分前的 `_global_seq_len` 与 `sequence_parallel_mesh`，并在 `copy()` 中显式透传；`sp_mesh is None` 或 `sp_mesh.size() <= 1` 时是**零克隆、零同步的 no-op**（仍记录全长）。
- `gather_sequence(local, dim=1)` 是 `split()` 的逆操作：无 SP 时零通信裁到 `_global_seq_len`；多卡时一次 all-gather 后裁掉 SP padding；若结果短于 `_global_seq_len`（张量与上下文错配或 `dim` 传错）直接 `ValueError`，绝不静默返回截断数据。业务层禁止手写 `sp_gather` 与手工截断。
- `rollout_routed_experts` 在 `SequenceContext` 里只表示**全长或本地分片**两种合法形态，禁止半切分标记：`TrainBatch` 在 `split(sp_mesh)` 之后才挂载本地 `1/sp_size` 分片；`offload_rollout_routed_experts` 决定该分片是否上卡，`pixel_values` / `pixel_values_videos` 始终留在 CPU，由视觉编码器按需搬运。
- `cat([])` 非法：空调度 pack `()` 必须由 `TrainBatch._make_all_padding_pack(spec)` 生成 1024-token 分块 padding，禁止直接拼接空列表。
- 混合多模态 + 纯文本 pack：只要 pack 内任一样本带 `mm_token_type_ids`，其余样本与 padding 段补 `TEXT_MODALITY_ID=0`；整个 pack 都没有模态标记时保持 `None`。
- 位置编码布局必须与模型一致：Qwen3-VL 等 3D MRoPE 使用 `mrope_3d`（`[3, 1, T]`），纯文本使用 `2d`（`[1, T]`）。

## RolloutState 硬不变量

- 保留 `RolloutState` 为唯一 Pydantic `BaseModel`（零破坏兼容 `.model_copy()`、`ReplayBuffer` checkpoint 与外部配方扩展）。
- 克隆新尝试态统一调用 `RolloutState.clone_for_attempt()`：共享只读 `prompt_ids`/`position_ids`/`mm_info`/`message`/`extra_fields["task"]`，隔离顶层 `extra_fields`、`sample_params` 与身份字段；禁止新增 `copy.deepcopy+memo`。
- Ray Ref 对称保护：`mm_info_shared` 与 `routed_experts_shared` 遵循同一规则——标记为 `True` 时 `free_rollout_state_refs()` 只 detach 不 `ray.internal.free`；`TrialAgentLoop` 重算私有 `mm_info` 后重置 `mm_info_shared=False`。
- `sampler_topk` 是采样器在 `input_ids` 每个位置的 top-k 分布（`SamplerTopK`：`int32` ids / `float32` 全词表 logprob，`[T, k]`），与 `logprobs` 同样对齐 `input_ids`，无记录位置与空槽位为 `-1` / `-inf`；只在 `set_training_fields(..., sampler_topk=...)` 校验发布，摘要由 `TrainMeta.has_sampler_topk` 记录，`reset_response()` 清除，`clone_for_attempt()` 不负责构造（仅用于未执行的 prompt 态）。训练侧只在 loss 的 `required_loss_keys` 声明时加载并位移到 `[1, T-1, k]`。

## 验证入口

```bash
pytest tests/datasets/test_sequence_context_cat_mm.py
```
