# XTuner RL 总览（Reasoning RL / Agent RL / 混合 MOPD）

本目录同时支撑离线预分词的 Reasoning RL、在线沙盒代理的 Agent RL，以及两者混跑的混合 MOPD。改动前先判定目标属于哪条分词链路，再进入对应子目录。

## 双轨分界与统一交汇点

| 维度               | 链路 A：Reasoning RL / 直连多轮                                                                   | 链路 B：Agent RL（Trial / Sandbox / Localhost）                                     |
| ------------------ | ------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------- |
| 典型入口           | `SingleTurnAgentLoop`、`GSM8KToolAgentLoop`                                                       | `TrialAgentLoop`、`AgentInSandboxLoop`、`AgentInLocalhostLoop`                      |
| 真实分词与视觉展开 | `datasets/rl_tokenize_fn/`（离线预分词）                                                          | `rollout/session_server.py` + `chat_template.py` + `RolloutTraceStore`（在线 TITO） |
| 数据集 tokenizer   | `RLGlm53VLTokenizeFnConfig` 等真实预分词配置                                                      | `TaskMetadataTokenizeFnConfig`（零图像解码、零分词）                                |
| 训练输入出口       | 直接沿用 `prompt_ids` / `mm_info`                                                                 | 1 attempt 拆 1..N segment，导出时覆写各段 `prompt_ids` / `mm_info` / `position_ids` |
| 统一后端           | 两者在 `ReplayBuffer` 汇合，共用 `TrainingController` -> `TrainBatch` -> Actor / Critic / Teacher | 同左                                                                                |

Agent 数据契约：`TaskMetadataTokenizeFnConfig` 直接服务读取 `extra_fields["task"]` 字典的 `TrialAgentLoop`；`AgentInSandboxLoop` / `AgentInLocalhostLoop` 读取上游反序列化的 `extra_fields["rollout_item"]` Pydantic 对象，tokenizer 仅原样透传 `extra_info`，不负责构造该对象。

```mermaid
flowchart LR
    A["Reasoning RL 数据行"] --> B["datasets/rl_tokenize_fn<br/>离线预分词 RolloutState"]
    C["Agent RL 数据行"] --> D["TaskMetadataTokenizeFn<br/>仅透传 task 元数据"]
    D --> E["SessionServer / RolloutTraceStore<br/>在线 TITO 分词"]
    B --> F["ReplayBuffer"]
    E --> G["trial_agent_loop/multimodal.py<br/>导出段重算 mm_info"]
    G --> F
    F --> H["TrainingController -> TrainBatch"]
```

## 子目录与入口

- [rollout/README.md](rollout/README.md)：`SessionServer`、在线 TITO 多模态/文本分词、`RolloutTraceStore`
- [../datasets/rl_tokenize_fn/README.md](../datasets/rl_tokenize_fn/README.md)：Reasoning RL 预分词与无状态 Codec 边界
- [agent_loop/trial_agent_loop/README.md](agent_loop/trial_agent_loop/README.md)：沙盒 Trial 原语、取消清理与准入
- [observability/README.md](observability/README.md)：Rollout JSONL 与 OTel 追踪
- 训练侧入口：`trainer/train_batch.py`、`trainer/actor_worker.py`、`agent_loop_manager/sampler.py`、`distillation/`

## 两条硬边界

- `RL*TokenizeFn` 只服务 Reasoning RL / 直连多轮预分词；Agent RL 的数据集若配置真实多模态预分词，会白跑图像解码并被导出阶段整体丢弃。
- Agent RL 的真实 token / logprob / MoE 路由只能来自在线会话与推理后端，不能用重新 tokenize 的文本替代。

## 不完整组恢复

训练显式设置 TrialAgentLoopConfig.recovery 后，仅允许整题重试耗尽且每次均有可恢复证据的名额退出。组内按 rollout_id 去重，缺少监督、后处理丢失或超过排除上限的组需替换。每个任务按消费步限制替换次数，连续无信号按候选组数换算批数。训练前再检查整批大小与排除比例。

单任务单优化步可为 sample reduction 设置 GRPOLossConfig.nominal_trials 为整批名义作答数。空位只计入分母，组优势只使用有效作答。默认按有效权重和归一化。
