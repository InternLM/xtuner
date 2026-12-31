# Rollout Proxy、SessionServer 与 RolloutTraceStore

- **适用范围**：Agent RL（`TrialAgentLoop` / `AgentInSandboxLoop` / `AgentInLocalhostLoop`）在线分词与轨迹记录的唯一权威入口。Reasoning RL 的 `SingleTurnAgentLoop` 直连推理后端，不走 `SessionServer`。
- **核心入口**：`session_server.py`、`protocol_adapter.py`、`protocol_enforcer.py`、`turn_codec.py`、`message_matcher.py`、`session_forest.py`、`export_pipeline.py`、`trace_store.py`、`multimodal.py`、`lmdeploy.py`、`worker.py`。

## 在线分词、5 层森林（2-RPC）与 TITO 契约

`SessionServer` 按 Step-Down 六阶段线性编排转发与结算（门控准入 → 计划构建 → 上游转发 → 响应追踪 → 租约结算 → 客户端回写）；会话存储采用 `SessionForest` + `MessageMatcher` 2-RPC 不可变节点模型，导出统一走 `ExportPipeline` 四阶段（Assemble → Pick → Postprocess → Account）。

- **纯文本 Agent**：`SessionServer.on_request()` 经 `_parse_trace_request` + `TurnCodec.normalize_incoming_messages` 归一化 -> `RolloutTraceStore.prepare_turn`（RPC #1，`SessionForest` + `MessageMatcher` 语义前缀匹配，返回 `int32` 打包 `PrefixMatch`）-> `TurnCodec.encode_delta_with_text` / `encode_full` 仅编码新增后缀并拼接父前缀 token 作为 TITO `input_ids`。`on_response()` 校验终态、logprob、R3（及可选 `ToolProtocolEnforcer` 在线协议审计）后单次 `commit_turn`（RPC #2）追加 `TurnNode`。
- **多模态 Agent**：`on_request()` 同样经 `prepare_turn`（RPC #1，传图像 `sha256` `media_keys`）匹配可复用前缀；首轮或无父前缀时透传后端做原生多模态展开，命中可复用前缀时由 `_prepare_multimodal_turn()` 调用 `TurnCodec.build_multimodal_tito`（内部复用 `collapse_image_token_spans` 折叠历史图像占位并拼接增量 token）。`on_response()` 校验后端 `prompt_token_ids`、逐图连续 `image_token_spans` 与 R3 对称偏移（父前缀 `prefix_routed=False` 时拒绝增量 R3）后单次 `commit_turn` 落盘。
- **在线工具协议与迟到写入**：`ToolProtocolEnforcer`（底层 Qwen3.5 检测器位于 `xtuner/v1/rl/qwen35_tool_protocol.py`）支持 `"off" | "audit" | "enforce"`（默认 `"off"` 零开销）：`"audit"` 对流式与非流式仅记录 `TurnNode.protocol_audit`；`"enforce"` 仅对受管轨迹请求（`trace_enabled=True`，即携带 `session_id`）拒绝 `stream=True`（HTTP 400），未携带 `session_id` 的无状态旁路请求无论是否流式均透传上游，受管畸形轮正常 `commit_turn` 并完成结算后，在非流式出口以 HTTP 200 剥离畸形工具调用并附 `X-XTuner-Protocol-Violation` 响应头。已退役或废弃会话的迟到 `commit_turn` 静默丢弃时保持 HTTP 200，并将观测指标 `trace_committed` 记为 `False`。
- **训练回放对齐**：导出后由 `agent_loop/trial_agent_loop/multimodal.py` 校验逐图连续 image token span，重算 `mm_info` / `position_ids` 覆写到对应 segment 的 `RolloutState`（并重置 `mm_info_shared=False`），**绝不复用数据集阶段的预分词结果**。

```mermaid
flowchart LR
    A["Agent 请求（OpenAI / Anthropic）"] --> B["on_request：归一化 + prepare_turn（RPC #1）"]
    B -->|"纯文本"| C1["TurnCodec：encode_delta_with_text / encode_full"]
    B -->|"多模态"| C2["首轮透传 / 续轮 build_multimodal_tito"]
    C1 --> D["推理后端（Step-Down 转发）"]
    C2 --> D
    D --> E["on_response：校验 + 可选协议审计 + commit_turn（RPC #2）"]
    E --> F["ExportPipeline 四阶段导出 + 多模态重算 mm_info"]
```

## 数据集侧配套

Agent RL 数据集使用 `datasets/rl_tokenize_fn/task_metadata_tokenize_fn.py` 的 `TaskMetadataTokenizeFnConfig`：cache 与 runtime 都零图像解码、零模型分词，只透传 `extra_info`（含 `task`）与数据源映射。**切勿**在多模态 Agent RL 中配置 `RLGlm53VLTokenizeFnConfig(ignore_multimodal_info=False)` 白跑图像解码——结果会在导出阶段被整体覆写。

## 常见踩坑与验证

- 修改 chat template 或多模态 token 展开逻辑必须同步覆盖 OpenAI `/v1/chat/completions` 与 Anthropic `/v1/messages` 两条协议；畸形或非 `dict` 元素的 `messages` 须在入口归一化前拒收为 HTTP 400。
- 真实 token / logprob / 权重版本 / MoE routed experts 不可用文本重新 tokenize 替代。
- `LMDeployWorker` 默认向服务端注入 `generation_config="lmdeploy"`（可通过 `extra_rollout_config["lmdeploy_generation_config"]` 覆写），防止隐式继承 HF `generation_config.json` 采样参数导致与 `raw_logprobs` / RolloutIS 失配；`run_lmdeploy_server_wrapper` 会按 `serve` 签名兼容旧版 LMDeploy。
- **验证入口**：`pytest tests/rl/session_server/ tests/rl/test_session_server_multimodal.py tests/rl/test_session_response_payload.py tests/rl/test_tool_protocol_qwen35.py tests/rl/test_lmdeploy_trust_remote_code.py --durations=0`。
