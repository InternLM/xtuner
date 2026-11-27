# mini_agent

沙箱内一次性 Agent worker。宿主和沙箱共享纯标准库协议，运行时不依赖 XTuner、Torch、Ray 或 Lagent。当前实现 Chat 桥接与原生 mini-swe-agent；其他 Harness 和协议按后续主题接入。

```mermaid
flowchart LR
    A["WorkerRequest"] --> B["本机 SessionBridge"]
    B --> C["原生 mini-swe 子进程与工具"]
    C --> D["回收工具树并关闭桥接"]
    D --> E["原子发布 AgentReport 或 Failure"]
```

宿主及测试环境把 `<XTuner>/plugins` 加入 `PYTHONPATH`。沙箱部署此目录及轻量依赖，使用 Python 3.11 或以上：

```bash
python -m mini_agent.worker --request request.json --result result.json --fatal worker-fatal.txt
PYTHONPATH=plugins pytest --confcutdir=tests/plugins tests/plugins/mini_agent -q
```

`request.json` 对应 `dataclasses.asdict(WorkerRequest(...))`。mini-swe 必须显式设置 `HarnessSpec("mini_swe", options={"prompt_profile": "default"})`；默认提示词源于 mini-swe-agent 2.4.6。模型采样和模板设置由 `ModelSettings` 统一覆盖 CLI 默认值，单轮输出不超过 `SequenceLimits.max_output`。

- `AgentReport` 只报告终态、提交内容和有序原始请求 ID；训练轨迹由服务端 TITO 提供。原生轮次触顶映射为 `MaxTurns`，已有生成后的上下文触顶映射为 `ContextLimit`。
- 模型错误锁存为 `Failure`，不重放请求。未知 worker 异常保留完整 fatal 诊断。SIGTERM/SIGINT 触发协作取消，重复信号不打断回收。
- Agent 总预算覆盖准备与全部轮次；请求有独立时长。进程树另有 10 秒回收预算，桥接关闭最多等待在途 handler 1 秒，不以新的请求预算拖延退出。
- 第三方模块导出 `HARNESS: HarnessAdapter`，实现 `prepare` 与 `interpret`。标准 `HarnessContext` 提供桥接地址、隔离 HOME 和可选工具用户降权。

worker 成功输出只证明沙箱内执行已收口；模型会话结算、私有验证器投放、真实任务评分和资源删除由宿主 Runtime 负责。
