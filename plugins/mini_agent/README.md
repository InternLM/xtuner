# mini_agent

沙箱内一次性 Agent worker。宿主和沙箱共享纯标准库协议，运行时不依赖 XTuner、Torch、Ray 或 Lagent。支持原生 mini-swe-agent、Claude Code、OpenCode 和 Codex，统一连接服务端 TITO。

```mermaid
flowchart LR
    A["WorkerRequest"] --> B["本机 SessionBridge"]
    B --> C["原生 Harness 子进程与工具"]
    C --> D["回收工具树并关闭桥接"]
    D --> E["原子发布 AgentReport 或 Failure"]
```

宿主及测试环境把 `<XTuner>/plugins` 加入 `PYTHONPATH`。沙箱部署此目录及轻量依赖，使用 Python 3.11 或以上：

```bash
python -m mini_agent.worker --request request.json --result result.json --fatal worker-fatal.txt
PYTHONPATH="$PWD/plugins:$PYTHONPATH" python -m pytest tests/plugins/mini_agent/test_{protocol,bridge,worker}.py -q
```

该测试命令使用仓库 CPU 环境；真实 worker CLI 的隔离解释器由根 `tests/conftest.py` 提供。共享协议自身的标准库边界仍由 `test_protocol.py` 中的 `python -S` 子进程验证。

`request.json` 对应 `dataclasses.asdict(WorkerRequest(...))`。mini-swe 的 `prompt_profile` 可选，缺省使用 `mini`（`plugins/mini_agent/prompts/mini.yaml`，源于 mini-swe-agent 2.4.6）；SWE 任务显式设置 `HarnessSpec("mini_swe", options={"prompt_profile": "swebench"})`。模型采样和模板设置由 `ModelSettings` 统一覆盖 CLI 默认值，单轮输出不超过 `SequenceLimits.max_output`。

- `WorkerRequest.trace_carrier` 可选，旧请求文件缺少该字段时使用空字典。Bridge 在生成请求上保留认证头，并透传 `traceparent`、`tracestate` 和调用路径 baggage。worker 使用标准库处理这些字段。
- `WorkerRequest.reap_descendants` 可选且必须为布尔，默认 `True`，旧请求文件缺失时沿用。`True` 保持既有隔离语义：Harness 退出后收干净整棵工具树再交给 Verifier。`False` 且 Harness 正常退出时不发信号，worker 作为 subreaper 退出后由内核把存活后代（含 `setsid`/detached 会话）托付给容器 PID 1，常驻服务继续供 Verifier 访问；一旦超时/空闲超时/取消/Bridge 崩溃，则仍按 subreaper 完整收割全部后代（含 Claude Bash 工具的 detached 会话）。stdin 始终为 `DEVNULL`，不占用 `execd` 管道。常驻服务题应显式设为 `False`。
- `AgentReport` 只报告终态、提交内容和有序原始请求 ID；训练轨迹由服务端 TITO 提供。原生轮次触顶映射为 `MaxTurns`；单轮输出触顶映射为可继续验分的 `MaxOutputTokens`（无任何完成请求时仍由 `TRACE_INCOMPLETE` 收口）；未恢复的上下文触顶在已有观测请求时映射为 `ContextLimit`，无观测请求时映射为 `CONTEXT_LIMIT`。Anthropic 协议遇到上下文超长时返回 `"prompt is too long"` 并允许客户端按自身策略发起压缩或后续请求，收到新的完整回复后清除未恢复的超长状态。
- 真实模型与协议 `Failure` 锁存后不重放请求（包括 Anthropic 超长之后新出现的上游失败或客户端坏 JSON）。未知 worker 异常保留完整 fatal 诊断。SIGTERM/SIGINT 触发协作取消，重复信号不打断回收。
- Agent 总预算覆盖准备与全部轮次；请求有独立时长。进程树另有 10 秒回收预算，桥接关闭最多等待在途 handler 1 秒，不以新的请求预算拖延退出。
- **空闲看门狗**：`HarnessLimits.idle_seconds`（默认 900s，`None`/`<=0` 关闭）只在**没有**在途模型请求时计时；请求在途（RequestGate 排队、跨权重更新暂停、长 GPU 推理）期间计时完全冻结。静默超时取消 Harness 并等进程树完整收割，确认干净时返回 `AGENT_IDLE_TIMEOUT`，收割失败仍返回 `AGENT_STOP_UNCONFIRMED`；空闲取消会 `uncancel()` 自身计数，收割期间到达的外部取消/外层超时继续传播，不会被吞成空闲超时。
- 内置Harness继续使用mini_swe、claude_code、codex、opencode四个短名称。外部Harness配置使用 `HarnessSpec(module="my_package.harness:MyHarnessConfig", options={...})`；worker从所选runtime导入配置类，用options构造配置，再调用 `build()` 得到 `HarnessAdapter`。只写模块名时默认查找该模块的 `HarnessConfig` 类。外部模块和依赖应随runtime安装；worker通过`-I`运行，不能靠任务目录或PYTHONPATH注入。导入、配置和build错误保留fatal诊断，不回退到其他Harness。
- 外部配置类可使用标准库dataclass或自行携带Pydantic；`build()`返回实现`prepare(options, ctx)`与`interpret(proc, ctx)`的`HarnessAdapter`。构造参数由配置类校验，prepare仍收到原options以保持现有适配接口。标准 `HarnessContext` 提供桥接地址、隔离 HOME 和可选工具用户降权。

worker主流程为读取请求、检查工具环境、打开Bridge、执行Harness、解释诊断、关闭Bridge并原子发布报告。`async_utils.run_with_signals`只在CLI主线程注册信号，取消主任务一次并等待其finally，之后恢复原处理器。纯取消以非零退出且不发布结果、不写fatal；取消与独立收尾故障并存时，fatal 保存独立故障堆栈，原异常组继续抛出。宿主CLI的128+signal退出策略单独保持。

部署的worker、mini-swe控制子进程和工具降权包装器均通过独立解释器加`-I`启动。`WorkerRequest.tool_env`是宿主在注入控制变量前取得的完整题目环境；普通与降权工具都只使用该基线加工具配置，不继承SDK的私有HOME、PYTHONPATH或凭据。直接调用worker的CLI也须显式提供其题目环境。工具输出持续排空，只保留有界UTF-8头尾；截断不修改命令退出码。

- Claude Code 固定注入 `CLAUDE_CODE_DISABLE_BACKGROUND_TASKS=1`：2.1.119/2.1.337 在后台任务存活时会拒绝退出（即使已吐最终答复或撞 `--max-turns`），禁用后 `BASH_*_TIMEOUT_MS` 恢复为真正的杀进程超时。
- Claude Code 的 `HarnessSpec.options["effort"]` 可选，取值为 `low`/`medium`/`high`/`max`，合法时追加 `--effort <level>`；缺省不传，行为保持不变。撞输出上限时 claude 输出的 result 事件带 `api_error=max_output_tokens`（退出码 1），`interpret()` 将其映射为可验分终态 `MaxOutputTokens`；真实进程崩溃仍返回 `HARNESS_EXIT`，不会折算成 0 分。CLI 环境把 `ANTHROPIC_DEFAULT_{SONNET,OPUS,HAIKU}_MODEL`、`CLAUDE_CODE_SUBAGENT_MODEL` 全部指向实验模型，并设置 `CLAUDE_CODE_DISABLE_THINKING="0"`、`MAX_THINKING_TOKENS`（随输出上限缩放，夹在 `[1, 31999]`），避免别名或子代理走官方默认模型。
- Claude Code 使用 Anthropic Messages；OpenCode 使用 Chat Completions；Codex 使用 Responses。桥接只在完整上游响应提交后发送生成内容。Anthropic 流式等待期间发送 ping，已开始的流用 error event 交付上游失败。连接中断不会重放生成；仅当回执能证明后端尚未开始生成（`httpx.ConnectError`/`ConnectTimeout`、`502 Upstream connection failed`、`503`）时，才在同一请求总预算内退避重发最多 2 次，`ReadTimeout`/`ReadError`/`RemoteProtocolError`、HTTP `409`/`410`/`500` 只发送一次。Responses 的普通文本、函数调用和连续轮次映射至 Chat，未支持的服务端工具明确失败。
- mini-swe 工具输出在读取时持续排空，内存最多保留1MiB头尾；普通输出和提交内容保持完整，较大输出用真实字符数计算现有5000字头尾模板的截断数量。UTF-8及换行处理、命令退出码、超时进程组回收和原生提交终态保留；避免先完整缓冲stdout再截断导致OOM。
- mini-swe 控制进程在私有工作目录启动，避免题目目录中的同名包（如 `requests`）遮蔽其 SDK 依赖；工具命令仍由原生环境在题目 workspace 执行。
- 配置 `tool_user` 后使用 worker 自带 Python 设置 `no_new_privs`、切换用户并启动工具，首轮模型调用前检查身份和工作区可写。CLI 的公开配置置于该用户可读的独立 HOME；模型密钥与 worker 控制文件保留在 `/private`。

worker 成功输出只证明沙箱内执行已收口；模型会话结算、私有验证器投放、真实任务评分和资源删除由宿主 Runtime 负责。

## 运行时投递与安装

`HarnessSpec.install` 取代旧的 `runtime_archive`/`runtime_dir` 字段，统一描述"沙箱里放什么、怎么放、什么时候放"。`install_stage` 只允许 `before_agent`（默认，进入 Agent 前）和 `before_prepare`（题目 prepare 前，SWE-bench 类任务需要先拿到 guest 运行时）：

| 安装步骤         | 行为                                                                                          | 典型用途                                        |
| ---------------- | --------------------------------------------------------------------------------------------- | ----------------------------------------------- |
| `MountInstall`   | 声明一个只读卷（默认 `@project` AFS），仅 Agent box 挂载                                      | 已发布的 Python 依赖底座；`check_path` 探测缺卷 |
| `ArchiveInstall` | 把宿主 tar/tar.gz 上传到主容器并解包，默认世界可读                                            | 未发布的自包含 runtime、guest 逻辑包            |
| `FileInstall`    | 上传单个宿主文件并设置 `mode`                                                                 | hook 脚本、单个 `.pth`                          |
| `CommandInstall` | 在容器内执行 argv（`files` 可预置输入），`check_argv` 先探测，`requires_network` 标记联网步骤 | 离线安装探测（如 `claude` preinstalled 回退）   |

投递约定：只读底座卷（`base_py_deps`）只含 CPython 3.12、第三方依赖和指向插件目录的 `mini_agent_plugin.pth`；约 60 KB 的 `plugins/mini_agent` 每次 attempt 通过 `ArchiveInstall` 上传到 `/opt/mini-agent-plugin`，保持 `root:root` 并 `chmod -R a+rX`，不使用 777 或运行时改属主。Compose 任务只有 agent 服务挂载宿主卷（`include_harness_mounts=(service == agent_name)`），文件/归档安装经 `ComposeAwareClient` 两跳落到 `main` 服务；预装缺失、离线安装不支持分别以 `HARNESS_PREINSTALLED_MISSING`、`HARNESS_OFFLINE_INSTALL_UNSUPPORTED` fail-fast。

## 协议契约与回归

主进程退出码、子工具停止、模型回复是三份独立证据。`run_process_tree` 依次 `find_error_harness_exit`、`cleanup_process_tree`、`resolve_result_process_tree`：只启动一次 Harness，收回整棵工具树和原等待任务，再交付输出。worker 始终是 subreaper；`reap_descendants=False` 且 Harness 正常退出时跳过回收、不发任何信号，存活后代随 worker 退出由内核托付给 PID 1；异常退出（超时/空闲超时/取消/崩溃）仍走 `reap_all_descendants(10s)` 完整收割。独立 10 秒清理预算不被 Agent 预算消耗，重复取消仍等同一收尾任务。只有停止未确认时返回 AGENT_STOP_UNCONFIRMED；同时有取消或 Bridge 故障时合并上抛。

`SessionBridge.generate` 每次只提交一个原模型请求，真实 `Failure` 与非 Anthropic 协议的超长回执锁存后不重放；Anthropic 上下文超长返回 `"prompt is too long"` 并允许客户端按自身策略发起压缩或后续请求，仅在未恢复时结算为 `ContextLimit`（无观测请求时为 `CONTEXT_LIMIT`），后续出现真实 `Failure`（含坏 JSON）则覆写并锁存。只有完整回复中的真实 ID 进入观测历史。worker 只在自己的计时器 `expired()` 时报告 AGENT_TIMEOUT，内层同名异常保留来源。`finalize_report → Bridge 关闭 → raise_if_crashed → publish_worker_result` 确认报告与收尾后，才原子发布 result.json；这些回执不代替宿主的模型会话结算。

| 公开入口                      | 行为测试                                                                                                                                           |
| ----------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------- |
| `python -m mini_agent.worker` | `test_worker.py`：真实外部 Harness、主进程先退出后的子工具回收、Agent 预算与内层超时、取消和独立收尾错误、fatal 与原子发布                         |
| 请求态空闲看门狗              | `test_idle_watchdog.py`：在途请求冻结计时、慢请求/多轮间隔不误杀、静默收割 setsid 后代、`idle_seconds=None` 关闭                                   |
| Bridge HTTP 入口              | `test_bridge.py`：HTTP 500 仅生成一次、失败锁存与真实请求历史、Anthropic 超长透传与压缩续跑/未恢复结算、预发送连接错误有界重试、完整回复和计数隔离 |
| 共享协议与宿主交接            | `test_protocol.py` 的 `python -S` 与坏 wire；`tests/rl/test_sandbox_rollout_error_handling.py` 的宿主取消/fatal 和私有验证屏障                     |

宿主从已准备的工作区与公开指令构造 WorkerRequest，worker 返回 AgentReport 或 Failure。具名资源调度、候选交接、私有 grader 投放与确认删除均由宿主负责；worker 不解释资源表。完整契约与接入样例见 [Sandbox Trial](../../xtuner/v1/rl/agent_loop/trial_agent_loop/README.md#开发一个沙盒任务)。共享协议与包入口继续只依赖标准库。

- `protocol.py` 是标准库边界。worker wire 只接受 Complete/MaxTurns/MaxOutputTokens/ContextLimit/FormatError、字符串或 null submission、非 null 字符串 ID 列表。核心 envelope 非法返回 RESULT_INCOMPLETE；可选 observation 与核心报告分开解码。
- 采样映射按实际上游协议选择，Responses 先转换为 Chat。Anthropic 将显式布尔 enable_thinking 映射为原生 thinking，覆盖 CLI 默认；无法表达的显式模板设置明确拒绝。未指定时保留协议语义。
- SessionServer 的请求、响应前缀和完整响应共用有效模板；非 trace 路径保留后端渲染字段。训练导出只使用实际生成的 token/logprob/路由。Anthropic `output_config.effort` 在三处模板渲染时映射为 `reasoning_effort`，但不进入上游 wire body（原始 `input_ids` 与 `output_config` 互斥）。
- `/v1/messages/count_tokens` 使用同一鉴权、模型/会话身份、版本头和模板；绕过生成锁、失败锁存、采样覆写和 ID/trace 记录。上游失败原样返回，未知路径404。
- `tests/rl/test_direct_session_contracts.py` 用真实 SessionServer/Store 验证三协议、模板开关、CLI 冲突和两轮实际输入/导出；`tests/rl/test_rollout_otel_smoke.py` 联通真实 CPU Ray、HTTP 沙箱、worker、SessionServer、Store 与 OTLP。

CPU 模型端使用外部 HTTP 替身；真实 CLI/后端的部署兼容性需单独联调，不能由协议测试推断。
