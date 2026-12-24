# DataProto（SequenceContext 核心契约）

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

## 验证入口

```bash
pytest tests/datasets/test_sequence_context_cat_mm.py
```
