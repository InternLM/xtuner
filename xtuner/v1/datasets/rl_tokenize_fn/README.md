# RL TokenizeFn（离线预分词与无状态多模态 Codec）

- **严格适用范围**：Reasoning RL（`SingleTurnAgentLoop`）与 token 直连多轮工具 RL（`GSM8KToolAgentLoop`）的数据集离线预分词，返回 `RolloutState`（cache 阶段返回长度 `CacheItem`），不是 Pretrain/SFT 的 `DataItem`。
- **严禁误用**：`TrialAgentLoop` / `AgentInSandboxLoop` / `AgentInLocalhostLoop` 的真实分词发生在 `rl/rollout/session_server.py`，导出阶段会清空并覆写这里产出的 `prompt_ids` / `mm_info` / `position_ids`。Agent RL 任务应使用轻量 `TaskMetadataTokenizeFnConfig`，**切勿配置 `RL*VLTokenizeFnConfig(ignore_multimodal_info=False)` 白跑图像解码与 `put_to_ray`**。
- **两种 Agent 数据契约**：`TaskMetadataTokenizeFn` 直接服务读取 `extra_fields["task"]` JSON 字典的 `TrialAgentLoop`；`AgentInSandboxLoop` / `AgentInLocalhostLoop` 运行时读取上游反序列化的 `extra_fields["rollout_item"]` Pydantic 对象，本 tokenizer 只原样透传 `extra_info`，不负责构造该对象。

## 无状态 Codec 契约

多模态预分词由 `mllm_tokenize_fn/glm53_vl_codec.py` 的 `Glm53VLCodec` 承担；SFT `Glm53VLTokenizeFunction` 与 RL `RLGlm53VLTokenizeFunction` 是平级薄壳，各自实现 `CachableTokenizeFunction` 并组合同一个 codec。

- **禁止** RL 类继承 SFT 类、覆写截断钩子、使用模块级 `ContextVar` 或依赖 `self._image_path` 传值。
- **单次渲染**：`Glm53VLCodec.render()` 一次 chat template 渲染同时给出 rollout 用的 `raw_prompt` 与训练用的 `input_ids` / `labels` / `mm_token_type_ids`。
- **cache 零解码**：`Glm53VLCodec.inspect()` 只按 `image_wh` / 视频元数据做几何预测。
- **hash 不变**：`hash()` 与抽取 codec 之前逐字节一致（RL 为 `rl_glm53_vl_v1_` + SFT 等价 hash），避免线上数据集缓存整体失效。
- **受损图像**：完整捕获 `(FileNotFoundError, UnidentifiedImageError, ValueError)`，交由 `failed_image.py` 按本样本路径精准判定后再丢弃或重抛。
- **Teacher `<think>` 前缀注入（`teacher_prefix`）**：默认 `None` 关闭且与既有路径逐 token 一致；`cache` 阶段绝不注入，仅在 `runtime` 对以 `<think>` 结尾的模板按字面安全编码注入截断后的 `extra_info["teacher_think"]`，严守 `max_length` 与 UTF-8 字符边界并同步对齐 `train_prompt_ids` / 补 `0` 的 `mm_token_type_ids`；同组 `prompt_repeat_k` 共享同一前缀；开启态会在处理后从 `extra_fields` 剥离源 `teacher_think`（不改原入参），`teacher_prefix_ratio` 记录采样档位而非实际字符占比，非字符串 `teacher_think` 立即抛 `TypeError`。

## Agent RL 轻量元数据

`TaskMetadataTokenizeFn`（`task_metadata_tokenize_fn.py`）直接面向消费 `extra_fields["task"]` 字典的 `TrialAgentLoop`；`AgentInSandboxLoop` / `AgentInLocalhostLoop` 所需的 `extra_fields["rollout_item"]` Pydantic 对象由上游反序列化提供，本 tokenizer 仅透传：

- cache 返回占位 `num_tokens=1` 通过数据集过滤；runtime 只把 `prompt` / `tools`、`reward_model` 与 `extra_info`（含 `task`）装进 `RolloutState`；
- 两阶段都不解码图像、不调用 tokenizer，坏图路径也不会触发 PIL；
- 真实分词全部交给 [Rollout README](../../rl/rollout/README.md) 描述的在线链路。

```mermaid
flowchart LR
    A["Reasoning RL 数据行"] --> B["RLGlm53VLTokenizeFunction<br/>组合 Glm53VLCodec"]
    B --> C["cache: 几何预测长度"]
    B --> D["runtime: prompt_ids/mm_info"]
    E["Agent RL 数据行"] --> F["TaskMetadataTokenizeFn<br/>仅透传 task"]
    F --> G["SessionServer 在线分词"]
```

## 验证入口

`pytest tests/datasets/test_rl_glm53_vl_tokenize_fn.py tests/datasets/test_rl_failed_image.py tests/datasets/test_task_metadata_tokenize_fn.py tests/datasets/test_rl_teacher_prefix_injection.py`
