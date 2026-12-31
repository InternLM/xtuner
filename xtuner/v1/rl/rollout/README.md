# Rollout Proxy、SessionServer 与 RolloutTraceStore

- **适用范围**：Agent RL（`TrialAgentLoop` / `AgentInSandboxLoop` / `AgentInLocalhostLoop`）在线分词与轨迹记录的唯一权威入口。Reasoning RL 的 `SingleTurnAgentLoop` 直连推理后端，不走 `SessionServer`。
- **核心入口**：`session_server.py`、`chat_template.py`、`trace_store.py`、`multimodal.py`、`lmdeploy.py`、`worker.py`。

## 在线分词与 TITO 契约

- **纯文本 Agent**：`SessionServer.on_request()` 完成协议归一化 -> `canonicalize_messages_for_chat_template()` -> `tokenizer.apply_chat_template()` -> `RolloutTraceStore` 前缀 Trie 查找 -> 增量 `tokenizer.encode(delta, add_special_tokens=False)`，把已有前缀作为 TITO token 直传。
- **多模态 Agent**：`_prepare_multimodal_request()` Turn 0 透传 LMDeploy 展开的图像 token；后续轮次经 `find_multimodal_text_prefix` + `collapse_image_token_spans` 做多模态 TITO。`on_response()` 记录展开后的 `prompt_token_ids`、`output_token_ids`、`image_data` 与 `image_keys`。
- **训练回放对齐**：导出后由 `agent_loop/trial_agent_loop/multimodal.py` 校验逐图连续 image token span，重算 `mm_info` / `position_ids` 覆写到对应 segment 的 `RolloutState`（并重置 `mm_info_shared=False`），**绝不复用数据集阶段的预分词结果**。

```mermaid
flowchart LR
    A["Agent 请求"] --> B["SessionServer.on_request<br/>协议归一化 + canonicalize"]
    B --> C["apply_chat_template + 前缀 Trie"]
    C --> D["TITO 增量 token"]
    D --> E["推理后端"]
    E --> F["on_response<br/>记录 prompt/output/image"]
    F --> G["导出段重算 mm_info"]
```

## 数据集侧配套

Agent RL 数据集使用 `datasets/rl_tokenize_fn/task_metadata_tokenize_fn.py` 的 `TaskMetadataTokenizeFnConfig`：cache 与 runtime 都零图像解码、零模型分词，只透传 `extra_info`（含 `task`）与数据源映射。**切勿**在多模态 Agent RL 中配置 `RLGlm53VLTokenizeFnConfig(ignore_multimodal_info=False)` 白跑图像解码——结果会在导出阶段被整体覆写。

## 常见踩坑与验证

- 修改 chat template 或多模态 token 展开逻辑必须同步覆盖 OpenAI `/v1/chat/completions` 与 Anthropic `/v1/messages` 两条协议。
- 真实 token / logprob / 权重版本 / MoE routed experts 不可用文本重新 tokenize 替代。
- MoE 路由由后端编码、XTuner 通过公共接口解析：LMDeploy 回放要求 `GenerationConfig.routed_experts_start_len` 和 `lmdeploy.resolve_routed_experts` 存在，worker 与 SessionServer 都调用该公共异步解析；SessionServer 按 `rollout_backend` 区分，非 LMDeploy 后端的 inline 路由直接转成数组。
- **验证入口**：`pytest tests/rl/test_session_server_multimodal.py tests/rl/test_session_response_payload.py`。
