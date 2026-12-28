# AgentLoopManager 与 Sampler（采样、显式克隆与生产策略）

- **适用范围**：Reasoning RL 与 Agent RL 共用（混合任务在 `AgentLoopManagerConfig(tasks=[...])` 中并行调度）。
- **核心入口**：`sampler.py`、`producer.py`、`produce_utils.py`、`agent_loop_manager.py`。

## 核心契约

- **显式字段级克隆（禁 `deepcopy+memo`）**：`Sampler.sample_from_dataloader()` 对每道新题执行一次
  `put_to_ray(data)` 后，调用 `data.clone_for_attempt(group_id=..., rollout_id=..., session_id=..., share_mm_info=...)` 派生 `prompt_repeat_k` 份 `RolloutState`。克隆只读共享 `prompt_ids` /
  `position_ids` / `mm_info` / `message` / 数据集产出的 `extra_fields` 值（如 `task`、
  `train_prompt_ids`、`image_data`），仅隔离顶层 `extra_fields`、`sample_params` 与身份字段
  （`group_id` / `rollout_id` / `session_id` / `uid`）。
- **共享所有权由克隆入口收口**：`clone_for_attempt()` 在真正共享 `mm_info` 时同步把源模板标记为
  `mm_info_shared=True`，丢弃模板只解绑不释放；已标记共享的源禁止降级为非共享克隆，携带
  `routed_experts` 的已执行状态直接拒绝克隆。
- **生产统计不变式**：修改状态流转、超时、过滤或取消逻辑时，必须核对
  `.claude/rules/rl_review.md` 中的 `ProduceBatchResult` 与 `Ray Actor Concurrency` 清单。

## 常见踩坑

- **共享 Ray Ref 不可单份释放**：Sampler 派生的 Attempt 与源模板同指一份 `mm_info`，因此任意
  `prompt_repeat_k`（包括 `K=1` 且 dataloader 复用源模板）都标记 `mm_info_shared=True`。单份
  `discard_rollout_state()` 仅解绑本份引用、绝不调用 `ray.internal.free`，避免误杀模板或 sibling
  仍在使用的像素（与 `routed_experts_shared` 语义一致）。
- **私有 `mm_info_shared=False` 正常释放**：独占像素 Ref 的样本（如 `TrialAgentLoop` 段级重算的
  `mm_info`）仍按普通所有权释放；`attach_trace_multimodal_inputs()` 覆写段级媒体后显式复位
  `mm_info_shared=False`，防止泄漏。
- **禁止原地 mutate 共享输入**：下游需要改写 `extra_fields["task"]` / `prompt_ids` / `mm_info` 时
  须整字段重绑（如 `part.mm_info = ...; part.mm_info_shared = False`），不得原地 `.append()` /
  就地改键。
- **外部子类兼容**：保留 `SamplerConfig` 可扩展性（如 `mini_crg` `PromptOffsetSamplerConfig`）。
- **验证入口**：`pytest tests/rl/test_sampler_session_identity.py tests/rl/test_sample_ownership.py`。
