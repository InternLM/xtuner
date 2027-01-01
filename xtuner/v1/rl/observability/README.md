# Agent Rollout 可观测性

Agent rollout 默认写进程独立的 JSONL，按 `(run_id, session_id)` 汇总原始成绩、执行终态、训练准入和资源清理。可按需开启 OpenTelemetry（OTel），从同一处阶段计时追踪父端 Attempt、Ray Trial 与模型请求。

JSONL 写入故障每个目录告警一次，OTel 诊断和后台导出错误每进程限频。阶段和 Attempt 在退出时恢复上下文，业务异常和取消继续传给原调用方。Job 退出码和已取回产物在到达时保存，worker 可选观测数据独立于评分。

```mermaid
flowchart LR
    A["父端 Attempt / TITO / 准入"] --> E["每进程 JSONL"]
    B["CPU Trial / Runtime / 原生命令"] --> E
    C["SessionServer 门控 / 请求版本 / token"] --> E
    D["轻量 worker 工具停止计时"] --> B
    E --> F["只读汇总与 SID 诊断"]
```

## 使用

在训练使用的 Python 环境和 XTuner `PYTHONPATH` 下运行；输入目录可以包含多级实验日志目录。输出到操作者可写的位置，无需修改集群产生的日志。

```bash
python -m xtuner.v1.rl.observability "$RUN_DIR" --output progress/rollout_summary.json
python -m xtuner.v1.rl.observability "$RUN_DIR" --session "$SID"
python -m xtuner.v1.rl.observability "$RUN_DIR" --details --ray-address "$RAY_ADDRESS"
```

`--details` 包含逐 Attempt 记录，`--session` 只统计并显示指定 SID。默认解题成功阈值为 1，可用 `--success-threshold` 调整。缺少父端终态时，离线报告仅提供最后观测到的状态与阶段，不把它推断为失败或当前仍存活。可选 Ray State API 查询用于区分当前排队、运行、节点/worker 丢失及终态日志缺失；状态被淘汰或 API 不可用时保留未知，并报告查询结果。实时状态不改写已持久化的执行统计。

### OpenTelemetry

`TraceConfig.enabled` 和 `enable_rollout_trace` 均默认关闭，同时打开才追踪 Trial 阶段并透传 carrier。追踪开启时校验 SDK、OTLP/gRPC 导出器和接收地址。外部接收端暂时不可达会提示并继续执行，后台导出受 OTLP 超时配置约束。

`TrialAgentLoopConfig.observability` 默认开启本地 Attempt 日志。模型侧的本地日志由 `SessionServer(observation_dir, run_id)` 独立控制。关闭本地日志时，OTel 仍可记录阶段并传播上下文。Ray 进程继承接收端和采样配置，例如以下父级采样会让同一 Attempt 的所有请求沿用根采样决定。

```bash
export OTEL_TRACES_SAMPLER=parentbased_traceidratio
export OTEL_TRACES_SAMPLER_ARG=0.01
```

```mermaid
flowchart LR
    A["Attempt span"] --> B["Ray Trial span"]
    B --> C["agent/run span"]
    C -->|"WorkerRequest.trace_carrier"| D["mini_agent SessionBridge"]
    D -->|"W3C 请求头"| E["AffinityRouter"]
    E --> F["SessionServer 请求 1"]
    E --> G["SessionServer 请求 2"]
```

同一 Agent 的生成请求各有一个 `model/request` span，父级为 `agent/run`。模型阶段记录门控等待、实际租约版本、token 数和终态。旧客户端缺少 carrier 时可按 SID 查询。双写时用 `xtuner.observation_span_id` 关联 OTel span 和本地起止事件。Span 属性和事件使用白名单，异常只投影类型、错误码与状态。

## 指标与口径

| 类别                         | 主要内容与分母                                                                                                                                         |
| ---------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `execution`                  | 独立 Attempt 的 started/finished/completed/failed/timeout/cancelled/失联/在途；完成率分母为已观测终态，另列在途；按任务、镜像、错误阶段和错误码汇总    |
| `solution`                   | `before_admission` 为有合法评分的尝试；`after_group` 为通过组检查；`admitted` 仅计训练字段检查通过的尝试；合法 0 分计入评分分母                        |
| `admission`                  | trace、sample、group、producer、buffer、expiry、train 的接收/拒绝及原因，多个 segment 同 SID 只计一次                                                  |
| `expiry`                     | 累计新过期尝试与转换次数，重复版本刷新不重复发出事件；与原有 buffer 当前 EXPIRED 组数 gauge 分开                                                       |
| `resources/creation`         | 操作级 known/failed/unknown/in_flight，按镜像统计；失败率分母只含明确成功或失败，未知与在途单列                                                        |
| `resources/cleanup`          | 有清理记录的尝试、确认删除、剩余 ID、未知创建、未报告清理的已知资源；不能代替执行成功率                                                                |
| `resources/runtime_failures` | 控制面确认的运行期失败资源；按运行/SID/沙箱去重，按资源名（如main/task-server）与原因分别统计，保留OOMKilled或其他Failed及原始原因，不能与创建失败混算 |
| `timing`                     | 各阶段 count、min/mean/p50/p95/p99/max、结果与错误码；失败和取消也保留耗时                                                                             |
| `model`                      | 完成/失败/取消/门控拒绝、实际租约版本、实际输入与输出 token、未知 token 数的请求数量；门控拒绝单列于后端执行                                           |
| `sandbox_http`               | 按规范化 API 路径统计状态码、响应头等待时间与受影响的独立尝试；错误保留阶段、沙箱/命令 ID、请求 ID 和 Retry-After                                      |
| `sandbox_commands`           | 原生命令类型异常、缺退出码与负退出码分别统计；保留安全状态字段与平台起止时间，原退出码继续交给执行逻辑处理                                             |
| `coverage`                   | 缺少或重复终态、不完整 JSONL 行、跨节点时钟负差；复制的同一 event_id 不重复计数                                                                        |

计时均为包含子阶段的区间，不能相加。`dispatch/queue_and_start` 从父端提交到 Trial 入口，包含调度和 worker 启动，使用跨节点墙钟；负差单列而不伪造 0。`model/request` 包括准备、网络/后端排队与执行、TITO 写入；`forward_s` 也不是纯模型计算时间。worker 的工具回收耗时与宿主停止/确认分别展示。

模型输入 token 为各请求的实际 canonical token IDs，包含缓存历史；输出为后端实际 `output_ids`。Attempt 的 `trace_input_tokens` 是分段轨迹输入长度之和，`supervised_tokens` 是 `labels != -100` 的数量，回退与多分段可使这些计数不同。

逐Attempt的`model_request_ids`关联门控已接纳并留下终态事件的模型请求，失败Attempt也保留。原`request_ids`仅来自成功导出的训练轨迹，空列表不能说明没有调用模型。`model/admitted_requests`统计模型门控接纳，`solution/admitted`统计实际入训；按SID查询可分别查看请求状态与训练准入。`model/client_failed_attempts`按SID统计MODEL_REQUEST_FAILED的独立Attempt，覆盖客户端连接/协议等失败；它与服务端已记录的请求终态使用不同单位和观察边界。后端failed=0不能说明整条模型调用链无失败，两类数量不能直接相加。

HTTP 正常调用在 Trial 结束时汇总一次，错误即时持久化；尚无汇总的 Trial 只贡献已记录错误，报告以 `counts_are_lower_bound` 明示不完整。响应头耗时不含流式正文读取。日志不读取 HTTP 请求正文、鉴权头或 URL 查询参数。外层 worker 正常返回失败 envelope 时，Harness 仍可能已异常退出，因此失败详情另保留内层退出码与 stdout/stderr 尾部。作业已观测的退出码独立保留，后续日志或产物读取失败仍按原错误返回，同时记录已知退出码；不把缺文件等同平台未返回退出码。

原生命令已结束但退出码为负时，单列`negative_exit_code`并保留已有响应中的起止时间，不增加请求。该记录只证明平台返回了负值，不能单凭`-1`认定具体信号、OOM或返回值丢失；命令正文不进入观测文件。

原生命令状态查询返回409/503时，客户端读取同一沙箱的控制面状态。只有明确`failed`才返回`SANDBOX_TERMINATED`并保留平台原因，停止恢复轮询且不再尝试中断已终止容器；资源仍须删除确认，模型会话仍须结算。Running或未知继续使用既有只读恢复预算，不重放命令，也不推断退出码0。原生命令等待期间每秒检查已启动服务的原命令；服务容器明确Failed同样结束Trial、停止主命令并执行原有结算/删除，临时503或未知状态不据此中止。HTTP 404/409/503本身不是Attempt失败：例如Ready期间暂时503、确认删除后的404都有各自上下文。

作业已取回的结果文件保存到宿主`job-<id>.artifacts/`，`jobs/<id>/artifact_paths`关联原文件名。这样私有评分解析失败、组过滤和沙箱删除后仍能查原报告及其中的log_tail；不额外下载文件，也不改变评分。可选诊断文件写入失败只记入`artifact_errors`，不覆盖业务结果；`coverage/artifacts`分别统计有索引的作业、已保存文件和写入失败，旧日志缺索引不算写入失败。

## 集成边界

核对一次具名部署时，先按 SID 打开 attempts/<sid>/sandbox_bindings.json，取 stages.run_agent / stages.verify 对应的资源逻辑名；再以 resource_name、operation_id、sandbox_id 对齐 journal 的创建、resource_released 和根 cleanup.json。文件交接继续对照 snapshot_sha256.json、verification_inputs.json 与 grader 的实际输入 SHA。观测只投影这些事实；分数与[释放屏障语义](../agent_loop/trial_agent_loop/README.md#开发一个沙盒任务)仍由 Trial/Runtime 持有。

- `events.py` 管理关联上下文、阶段区间与进程独立写入。`otel.py` 选择可追踪阶段和允许导出的字段。`trial.py` 保存 Attempt 执行结果和按 SID 记录的训练准入。`report.py` 负责离线统计。
- `sandbox_http.py` 用 HTTPX hooks 在现有客户端边界采集，整个 Trial 共用一个汇总上下文；不增加网络请求或重放创建。
- `agent_loop/trial_agent_loop/observation.py` 是原生适配层，原阶段拥有者负责打点。作业索引关联 sandbox/native command ID、退出码和实际存在的本地诊断路径。
- 组阶段按运行与组编号计时。组检查和之后的缓冲区决定按原 SID 落盘，分段仍只计一次 Attempt。已结束的 Attempt 可从本地报告追溯后续准入。
- worker 用标准库读取可选的 `trace_carrier`。工具停止计时写入可选 `observation` 字段与原生命令输出，三字段 `AgentReport` 继续作为核心契约。
- 事件按 hostname/PID/writer ID 分文件、逐行刷新，不依赖 Ray 去重后的终端日志。进程崩溃可留下末行不完整，读取器会统计并跳过。

创建明确返回 429 时，采样器在原 Trial 收尾后保留当前并发槽，等待 `rate_limit_backoff_s`（默认 5 秒）才允许补样，观测阶段为 `dispatch/rate_limit_backoff`。这防止失败组即时补样放大请求压力；原创建不重试，取消仍可打断等待。Retry-After 目前用于诊断，未改写该配置预算。

排查单次 Attempt 时先按 SID 查看原始评分、准入和资源记录，再用追踪定位 Ray Trial 与逐次模型请求的耗时。相关回归见 `tests/rl/test_rollout_observability.py` 和 `tests/rl/test_rollout_otel_smoke.py`。

## Logical sampling audit

Set SamplerConfig.audit_directory to the same observability directory as the trial loop and audit_run_id to the model run ID. Keep one directory per run. Replay-buffer reads retain the original group UUID. Read a completed journal with `python -m xtuner.v1.rl.observability.sampling DIR`. Use `--interval 60` for cumulative updates and optionally `--swanlab-project NAME` for a separate tracker. Only aggregate counters leave the process. Sampling is opt-in. An online reader retains per-request identities for deduplication. Model token costs require model-side logging. Unknown or pending groups stay unassigned until admission, expiry or filtering is observed.
