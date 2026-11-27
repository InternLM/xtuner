# mini_agent

XTuner 仓库内的轻量 Agent 插件，负责 Harness 适配、模型协议桥接与一次性 worker。当前仅建立设计入口，尚未实现运行时代码。

## 目标布局

本目录直接对应原设计的 `mini_agent/src/mini_agent/`：

```text
plugins/mini_agent/
  __init__.py           # 仅导出纯标准库协议
  protocol.py
  harness_api.py
  bridge.py
  process_tree.py
  worker.py
  prompts/
  harnesses/
    mini_swe.py
    claude_code.py
    opencode.py
    codex.py
```

源码与 XTuner 一起提交，不使用独立 Git 仓库或 submodule，也不再嵌套 `src/mini_agent/`。插件测试放在仓库的 `tests/plugins/mini_agent/`。

## 导入与部署约定

- 宿主把 `<XTuner 仓库>/plugins` 加入 `PYTHONPATH`，保持 `import mini_agent`。
- 沙箱仅打包本目录及 worker/Harness 的轻量依赖，入口保持 `python -m mini_agent.worker`；不安装完整 XTuner。
- `protocol.py` 与 `__init__.py` 不依赖 Torch、Ray、`xtuner.v1` 或第三方 Harness；训练侧单向使用共享协议。
- 沙箱创建、资源收尾、真实 token 轨迹与 reward 分别由 XTuner 和任务配方负责；不引入 `lagent` / `crg_rl_projects`。

完整方案见工作区的 [设计入口](../../../design/README.md) 和 [当前分支对齐](../../../design/baseline.md)。后续实现直接在本目录展开，运行时边界不随仓库归属改变。
