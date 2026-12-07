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
PYTHONPATH="$PWD/plugins" pytest --confcutdir=tests/plugins tests/plugins/mini_agent -q
```

`request.json` 对应 `dataclasses.asdict(WorkerRequest(...))`。mini-swe 必须显式设置 `HarnessSpec("mini_swe", options={"prompt_profile": "default"})`；默认提示词源于 mini-swe-agent 2.4.6。模型采样和模板设置由 `ModelSettings` 统一覆盖 CLI 默认值，单轮输出不超过 `SequenceLimits.max_output`。

- `AgentReport` 只报告终态、提交内容和有序原始请求 ID；训练轨迹由服务端 TITO 提供。原生轮次触顶映射为 `MaxTurns`，已有生成后的上下文触顶映射为 `ContextLimit`。任务可将明确耗尽单轮输出额度的回复结算为 `OutputLimit`，保留已记录的请求。ZeroBench profile 可通过 `finalize_on_limit` 将最后一次模型请求保留为无工具收尾，把真实回复写入 `answer.txt` 后走原生提交；默认关闭。
- 模型错误锁存为 `Failure`，不重放请求。未知 worker 异常保留完整 fatal 诊断。SIGTERM/SIGINT 触发协作取消，重复信号不打断回收。
- Agent 总预算覆盖准备与全部轮次；请求有独立时长。进程树另有 10 秒回收预算，桥接关闭最多等待在途 handler 1 秒，不以新的请求预算拖延退出。
- 内置Harness继续使用mini_swe、claude_code、codex、opencode四个短名称。外部Harness配置使用 `HarnessSpec(module="my_package.harness:MyHarnessConfig", options={...})`；worker从所选runtime导入配置类，用options构造配置，再调用 `build()` 得到 `HarnessAdapter`。只写模块名时默认查找该模块的 `HarnessConfig` 类。外部模块和依赖应随runtime安装；worker通过`-I`运行，不能靠任务目录或PYTHONPATH注入。导入、配置和build错误保留fatal诊断，不回退到其他Harness。
- 外部配置类可使用标准库dataclass或自行携带Pydantic；`build()`返回实现`prepare(options, ctx)`与`interpret(proc, ctx)`的`HarnessAdapter`。构造参数由配置类校验，prepare仍收到原options以保持现有适配接口。标准 `HarnessContext` 提供桥接地址、隔离 HOME 和可选工具用户降权。

worker主流程为读取请求、检查工具环境、打开Bridge、执行Harness、解释诊断、原子发布报告。`async_utils.run_with_signals`只在CLI主线程注册信号，取消主任务一次并等待其finally，之后恢复原处理器。worker保留取消异常的非零退出，不写fatal；宿主CLI的128+signal退出策略单独保持。

部署的worker、mini-swe控制子进程和工具降权包装器均通过独立解释器加`-I`启动。`WorkerRequest.tool_env`是宿主在注入控制变量前取得的完整题目环境；普通与降权工具都只使用该基线加工具配置，不继承SDK的私有HOME、PYTHONPATH或凭据。直接调用worker的CLI也须显式提供其题目环境。工具输出持续排空，只保留有界UTF-8头尾；截断不修改命令退出码。
- Claude Code 使用 Anthropic Messages；OpenCode 使用 Chat Completions；Codex 使用 Responses。桥接先等待完整上游响应提交，再按 CLI 要求输出原生 SSE；连接中断不会重放生成。Responses 的普通文本、函数调用和连续轮次映射至 Chat，未支持的服务端工具明确失败。
- mini-swe 工具输出在读取时持续排空，内存最多保留1MiB头尾；普通输出和提交内容保持完整，较大输出用真实字符数计算现有5000字头尾模板的截断数量。UTF-8及换行处理、命令退出码、超时进程组回收和原生提交终态保留；避免先完整缓冲stdout再截断导致OOM。
- mini-swe 提示词配置若指定 `environment_class`，必须继承 `MiniSweEnvironment`，以保留工具用户与环境约束。
- mini-swe 控制进程在私有工作目录启动，避免题目目录中的同名包（如 `requests`）遮蔽其 SDK 依赖；工具命令仍由原生环境在题目 workspace 执行。
- 配置 `tool_user` 后使用 worker 自带 Python 设置 `no_new_privs`、切换用户并启动工具，首轮模型调用前检查身份和工作区可写。CLI 的公开配置置于该用户可读的独立 HOME；模型密钥与 worker 控制文件保留在 `/private`。

worker 成功输出只证明沙箱内执行已收口；模型会话结算、私有验证器投放、真实任务评分和资源删除由宿主 Runtime 负责。

## 协议契约与回归

- `protocol.py` 是标准库边界。worker wire 只接受 Submitted/MaxTurns/ContextLimit/OutputLimit、字符串或 null submission、非 null 字符串 ID 列表。核心 envelope 非法返回 RESULT_INCOMPLETE；可选 observation 与核心报告分开解码。
- 采样映射按实际上游协议选择，Responses 先转换为 Chat。Anthropic 将显式布尔 enable_thinking 映射为原生 thinking，覆盖 CLI 默认；无法表达的显式模板设置明确拒绝。未指定时保留协议语义。
- SessionServer 的请求、响应前缀和完整响应共用有效模板；非 trace 路径保留后端渲染字段。训练导出只使用实际生成的 token/logprob/路由。
- `/v1/messages/count_tokens` 使用同一鉴权、模型/会话身份、版本头和模板；绕过生成锁、失败锁存、采样覆写和 ID/trace 记录。上游失败原样返回，未知路径404。
- `test_protocol.py` 验证 `python -S` 和坏 wire；`test_bridge.py` 验证完整回复与计数隔离；`tests/rl/test_direct_session_contracts.py` 用真实 SessionServer/Store 验证三协议、模板开关、CLI 冲突和两轮实际输入/导出。

CPU 模型端使用外部 HTTP 替身；真实 CLI/后端的部署兼容性需单独联调，不能由协议测试推断。

## 版本更新记录

- v1.1（2026-12-03）ZeroBench profile 支持末轮无工具收尾，保持默认 mini-swe 行为不变。
