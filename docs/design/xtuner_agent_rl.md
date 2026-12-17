# XTuner Agent RL 架构与接入

一次 Agent 尝试（Attempt）从独立的会话 ID（SID）开始。宿主调度一个 Trial，Trial 启动沙箱内的原生 Agent，停止工具并结算模型会话后运行私有验证器。训练侧按观测到的请求 ID 导出模型实际生成的轨迹，评分与轨迹分别经过训练准入。本文随主题 1 的 Mini-Agent 闭环提交，覆盖整栈的接入契约。[Stack #2391](https://github.com/InternLM/xtuner/pull/2390) · [原始设计讨论](https://github.com/InternLM/xtuner/pull/2354#issuecomment-7268056464)

## 1. 从一道题到训练样本

```mermaid
flowchart LR
    A["任务 JSONL 与静态 TrialConfig"] --> B["采样器分配 SID，TrialAgentLoop 绑定上下文"]
    B --> C["local 或独立 CPU Ray task 内构建 Trial"]
    C --> D["SandboxRuntime 准备沙箱和工作区"]
    D --> E["mini_agent.worker 托管原生 Harness"]
    E -->|"通过本机 Bridge 发模型请求"| F["SessionServer 与 RequestGate"]
    F -->|"提交真实轨迹"| G["RolloutTraceStore"]
    E --> H["工具停止回执"]
    H --> I["退休和结算原 SID"]
    F --> I
    I --> J["快照交接、私有验证与释放"]
    J --> K["TrialResult 或 Failure"]
    K --> L["父端结果转换和组准入"]
    G -->|"导出观测到的分支"| L
    L --> M["ReplayBuffer 与训练"]
```

| 运行位置 | 所有者与契约 |
| --- | --- |
| 训练宿主 | `TrialAgentLoopConfig` 持有静态策略。`TrialAgentLoop` 绑定 `TrialContext`，持有并发槽、原执行任务、模型兜底结算和导出后的分段，交付训练或评测。 |
| 执行进程 | `TrialConfig.build(ctx).run()` 在本地事件循环或原 CPU Ray task 中构建实例。`SandboxTrial.run()` 用一个 `SandboxRuntime` 持有沙箱、作业、创建和删除回执。`TrialContext` 传任务、SID、模型设置、输出路径、预算和控制面句柄。 |
| 沙箱 | `mini_agent.worker` 用 `WorkerRequest` 接收公开任务和模型入口，通过隔离的本机 Bridge 运行原生 Harness。`AgentReport` 携带终态、提交内容和有序的 `observed_request_ids`。 |
| 模型入口 | `SessionServer` 与 `RequestGate` 跟踪请求 lease 和实际权重版本，`RolloutTraceStore` 持有每 SID 的 Trie 和路由引用。 |
| 任务包 | 离线编译材料和 `TaskInput`，提供 `decode_grade` 与任务配方。宿主按声明投放私有材料并调用该 decoder。 |

本地联调用 `dispatch_mode="local"`。完整 Trial 可选 `"ray_task"`，在模型 placement group 外用独立 CPU 额度执行，父端持有原 ObjectRef。`trial_agent_loop` 是新入口，旧的 `sandbox_agent_loop` 保留自己的调用方。相关入口见 [Trial README](../../xtuner/v1/rl/agent_loop/trial_agent_loop/README.md) 和 [worker README](../../plugins/mini_agent/README.md)。

## 2. 接入新 task

### 声明资源、材料和评分

离线构建 `TaskInput(key, instruction, data, resources)`，用 `to_dict()` 放入采样行的 `extra_info.task`。`key` 标识题目，SID 标识本次尝试。标准 `SandboxTrialConfig` 由实验配置注入 `SandboxConfig`、`HarnessSpec` 和 `decode_grade`。`TaskSpec` 在首次远端创建前校验沙箱、服务和文件引用。资源逐字段按沙箱覆写、样本资源、配方 `default_resources` 的顺序取值。

下面的配方使用仓库 CPU HTTP 夹具的镜像、文件与命令。它把同一份候选文件送到 verifier 的两个位置。项目接入时换成自己的镜像、公开 setup 和私有验证包。用 `cmd(..., bundle=...)` 指定待投放的宿主 tar，`WORKSPACE`、`RESULT_DIR` 和 `service_url(name)` 可用于命令参数、cwd 或 env，运行期由 Runtime 解析。

```python
import json
from math import isfinite
from typing_extensions import TypedDict

from mini_agent import Failure, HarnessSpec
from xtuner.v1.rl.agent_loop.trial_agent_loop.sandbox.types import GradeEvidence, NamedSandboxTaskData, cmd
from xtuner.v1.rl.agent_loop.trial_agent_loop.trial import TaskInput
from xtuner.v1.rl.agent_loop.trial_agent_loop.trial.sandbox_trial import SandboxTrialConfig


class GradeOptions(TypedDict):
    pass


def build_task(image: str) -> TaskInput:
    data: NamedSandboxTaskData[GradeOptions] = {
        "sandboxes": {
            "solver": {"image": image, "release": "after_last_use"},
            "judge": {"image": image, "release": "after_last_use"},
        },
        "prepare": {"solver": {"workspace": "/workspace"}},
        "services": [],
        "run_agent": {"sandbox": "solver", "outputs": {"candidate": "work/a"}},
        "verify": {
            "sandbox": "judge",
            "command": cmd("grade-fixture"),
            "inputs": {"input/b": "candidate", "input/c": "candidate"},
            "outputs": ["grade.json"],
        },
        "grade_options": {},
    }
    return TaskInput(("example", "named"), "solve", dict(data))


def decode_grade(evidence: GradeEvidence, options: GradeOptions) -> float | Failure:
    if evidence.return_code != 0:
        return Failure("VERIFIER_INCOMPLETE", "grade", f"grader rc={evidence.return_code}")
    try:
        score = json.loads(evidence.files["grade.json"])["score"]
    except (ValueError, KeyError, TypeError) as exc:
        return Failure("VERIFIER_INCOMPLETE", "grade", str(exc))
    if type(score) not in (int, float) or not isfinite(score):
        return Failure("VERIFIER_INCOMPLETE", "grade", "expected a finite score")
    return float(score)


task = build_task("same-digest")
row = {
    "data_source": "example",
    "prompt": [{"role": "user", "content": task.instruction}],
    "extra_info": {"task": task.to_dict()},
}
# sandbox_cfg 由调用方提供平台连接与 credential_file。
trial_cfg = SandboxTrialConfig[GradeOptions](
    sandbox=sandbox_cfg,
    harness=HarnessSpec("mini_swe", options={"prompt_profile": "mini"}),
    decode_grade=decode_grade,
)
```

默认 `run_task` 从声明启动依赖服务，再使用 Agent 箱、执行 verifier、确认要求的释放，最后调用 decoder。合法 0 分属于已完成的评分。缺退出回执、报告损坏或材料缺失属于执行失败。离线构建遇到非法样本直接报错。夹具与同箱、分箱回归见 [test_sandbox_runtime_v3.py](../../tests/rl/test_sandbox_runtime_v3.py)。

### 五个异步业务接口

| 接口示例 | 成功回执与含义 |
| --- | --- |
| `await rt.acquire("solver", image=image, ports=(8080,))` | `ResourceHandle`。同名规格一致时复用原获取，端口随首次创建。 |
| `await rt.prepare(handle, workspace="/workspace", setup=cmd("bash", "setup.sh"))` | `PreparedWorkspace`。为该箱准备 workspace，可投放公开材料。 |
| `await rt.start_service(handle, command=cmd("serve"), port=8080, ready=["/health"])` | 等服务 ready 后取得 URL。后续命令可通过 `services` 与 `service_url(name)` 引用。 |
| `await rt.run_agent(workspace, task.instruction, outputs=("work/a",))` | `AgentResult(report, artifacts)`。确认 agent 作业停止并结算模型后，才取声明的相对路径快照。 |
| `await rt.verify(handle, command=cmd("grade-fixture"), outputs=["grade.json"], inputs={"input/b": contents})` | `GradeEvidence(return_code, files, input_sha256)`。选定资源上的私有作业收到宿主读取并校验过的 bytes。 |

每个业务接口遇到已知运行失败返回 `Failure`，调用方立即短路，父 `run()` 继续收尾。`release(name)` 是显式生命周期屏障，与退出共享账本。OpenSandbox 等 GET 404 后确认删除。`after_last_use` 要求在使用阶段结束时确认释放，`on_exit` 由根清理处理。同箱评分只需令 `verify.sandbox="solver"`，未引用的 judge 不会创建。独立 solver 配置 `after_last_use` 且无常驻服务时，Runtime 回收该箱之后才创建 judge，快照和导入的 SHA 分别留在 `snapshot_sha256.json` 和 `verification_inputs.json`。

### 调整标准流程

1. 先通过声明表达多箱、依赖服务和文件交接。额外的工作区初始化用 `prepare[name].setup`，独立 verifier 用具名 `sandboxes["judge"]` 和 `verify.sandbox`。只读验证无需在线 Agent 时可以直接调用 `verify`。
2. 多个任务都需要一种能力时，给配置或 Runtime 原语增加最小字段，并验证同箱、分箱及失败路径。数据集专有逻辑留在任务包。
3. 顺序依赖运行期结果时，覆写 `SandboxTrial.run_task(task, rt)`，由 `SandboxTrialConfig.build(ctx)` 返回子类。复用父 `run()` 的原账本与异常回执。在线子类继续用 `run_agent` 兑现评前屏障，按原报告填写 `terminal` 和 `observed_request_ids`。

例如离线检查配方复用原资源收尾，适用于执行验证或 eval。在线训练还需要真实的生成轨迹。

```python
from xtuner.v1.rl.agent_loop.trial_agent_loop.trial import TrialResult
from xtuner.v1.rl.agent_loop.trial_agent_loop.trial.sandbox_trial import SandboxTrial


class CheckTrial(SandboxTrial[GradeOptions]):
    async def run_task(self, task, rt):
        handle = await rt.acquire("review", image=task.data["image"])
        if isinstance(handle, Failure):
            return handle
        evidence = await rt.verify(handle, command=cmd("grade-fixture"), outputs=["grade.json"])
        if isinstance(evidence, Failure):
            return evidence
        score = decode_grade(evidence, {})
        if isinstance(score, Failure):
            return score
        return TrialResult(score, observed_request_ids=[])


class CheckConfig(SandboxTrialConfig[GradeOptions]):
    def build(self, ctx):
        return CheckTrial(self, ctx)
```

平台连接和报文解码位于 `sandbox/client.py`，支持 OpenSandbox（含 HBox 适配）与 env-gateway。`sandbox/jobs.py` 托管每次原命令。`command_mode="native"` 观察 provider 的 command ID，`"detached"` 走 `process_monitor.py` 的有界 PID/退出码监测。启动只提交一次，恢复读取原命令。明确的容器 Failed 可结束运行，临时 409/503 进入既定只读恢复。任务作者从 [sandbox types](../../xtuner/v1/rl/agent_loop/trial_agent_loop/sandbox/types.py) 和 [Runtime](../../xtuner/v1/rl/agent_loop/trial_agent_loop/sandbox/runtime.py) 查签名与证据。

## 3. 接入新 Harness

共享类型位于 `plugins/mini_agent/protocol.py`，包入口与协议可在 `python -S` 下加载。宿主写 `WorkerRequest` 到 `request.json`。worker 运行 `prepare → run_process_tree → interpret → finalize_report`，等 Bridge 关闭且检查后台异常后原子写入 `result.json`。未捕获异常保留 `worker-fatal.txt`，宿主也收集退出码与诊断。完整回复的真实请求 ID 由 Bridge 记录。

### 同协议 CLI

在沙箱的 worker runtime 中安装模块，导出配置类，`build()` 返回 `HarnessAdapter`。配置走 `HarnessSpec(module="my_package.harness:HarnessConfig", options={"binary": "my-cli"})`，省略类名时查找 `HarnessConfig`。以下示例假设 CLI 用 Chat 并以 JSONL `done` 对外声明完成。实际结束事件和退出码用所选 CLI 的契约替换。

```python
from dataclasses import dataclass

from mini_agent import Failure
from mini_agent.harness_api import HarnessAdapter, HarnessOutcome, parse_jsonl_stdout


@dataclass(frozen=True)
class CliHarness(HarnessAdapter):
    binary: str
    protocol = "chat"

    def prepare(self, options, ctx):
        home = ctx.make_cli_home("my_cli")
        return ctx.cli_invocation(
            (self.binary, "--json", "--model", ctx.model.name, ctx.instruction),
            home=home,
            env={"OPENAI_BASE_URL": ctx.openai_base_url, "OPENAI_API_KEY": ctx.bridge_token},
        )

    def interpret(self, proc, ctx):
        if error := proc.require_zero_exit(self.binary):
            return error
        events = parse_jsonl_stdout(proc)
        if isinstance(events, Failure):
            return events
        for event in reversed(events):
            if event.get("type") == "done":
                output = event.get("output")
                return HarnessOutcome("Complete", output if isinstance(output, str) else None)
        return Failure("RESULT_INCOMPLETE", "interpret", "missing CLI done event")


@dataclass(frozen=True)
class HarnessConfig:
    binary: str = "my-cli"

    def build(self):
        return CliHarness(self.binary)
```

用 `ctx.make_cli_home()` 放独立 CLI 配置，`ctx.cli_invocation()` 以题目环境为基线，把 PWD/cwd 固定到 workspace。worker、mini-swe 控制子进程及降权包装器用隔离解释器 `-I`，扩展模块随 runtime 安装。配置 `tool_user` 时由框架切换身份并检查 workspace 可写，CLI HOME 只需公开的本机桥接设置，worker 控制文件保留在 `/private`。所有适配器共用 worker 正常退出、超时和取消后的原进程树回收逻辑。

### 不同协议或终态

| Harness | wire 与兼容边界 |
| --- | --- |
| mini-swe | Chat。可选 `prompt_profile`（缺省 `mini`，SWE 用 `swebench`），原生轮次与提交终态。有界工具输出，控制进程用私有 cwd。 |
| Claude Code | Anthropic Messages。SDK 追加 `/v1`，环境变量用 `ctx.bridge_url`。先读原生 `error_max_turns` 事件，再检查通用非零退出，策略触顶返回 `MaxTurns`。 |
| OpenCode | Chat。`openai-compatible` provider 和专用 HOME/XDG 路径。`step_finish` 等完成事件支持报告提交。 |
| Codex | Responses。`wire_protocol.py` 将支持的文本、函数调用、`previous_response_id` 映射到 Chat，按 CLI 需要返回 Responses SSE。 |

同协议差异留在 `prepare/interpret`。协议转换集中在 `bridge.py` 和 `wire_protocol.py`，补齐鉴权、字段、工具调用/回包、成功/错误终态、SSE 事件顺序和下一轮输入。Bridge 在完整上游回执后发 SSE，发送中断保留原请求身份。`ModelSettings` 按上游协议覆写采样与模板，例如 Anthropic 把布尔 `enable_thinking` 映射为原生 `thinking`。`/v1/messages/count_tokens` 复用身份和模板，只做计数。已有生成后上下文触顶可返回 `ContextLimit`，首轮无轨迹的上下文拒绝返回 `Failure`。未知适配错误保留 fatal 诊断。公开行为验证见 [外部 Harness 配置](../../tests/plugins/mini_agent/test_external_harness.py)、[Bridge](../../tests/plugins/mini_agent/test_bridge.py) 和 [原生 CLI](../../tests/plugins/mini_agent/test_cli_harnesses.py)。

Claude Code 回传上一轮 `tool_use` 时可能补齐 schema 默认值。例如原生 `Edit` 调用省略 `replace_all`，客户端在历史里填成 `false`，会改变 TITO 的渲染前缀。`SessionBridge` 用工具调用 ID 和名称认领原生成参数，仅在差异完全来自可选字段的 schema 默认值时恢复原参数。生成与 `count_tokens` 共用这一规则，真实参数修改和其余消息原样转发。

## 4. 模型会话与真实轨迹

`SandboxRuntime.run_agent` 确认工具停止后调用 `TrialContext.finish_session()`。`RolloutController.finish_agent_session` 先通过亲和路由退休 SID，再等待各入口的 `SessionServer.finish_agent_session` 排空原 lease。支持经 `/sessions/{sid}/v1/...` 访问，URL 与 body 的 SID 要一致。健康会话结算后才允许快照与私有验证，父端在 Trial 收尾时兜底调用同一结算入口。

已知 HTTP 转发超时只结束本地 I/O。`RequestGate` 将原 SID 和 request ID 登记为待后端确认，等待其他健康请求完成和提交。评前发现该状态就返回 `MODEL_UNSETTLED`，让共卡批次有机会退出。正常 offload 屏障确认所有冻结集合内的 worker 停止，才清除待确认状态并开放换权后的准入。未知后端状态、独立结算故障和取消继续由原所有者处理。[请求门控](../../xtuner/v1/rl/rollout/request_gate.py) · [完整结算回归](../../tests/rl/test_session_finish_integration.py)

TITO（Token-In Token-Out）将实际输入、生成 token 和 logprob 交回训练。`SessionServer.on_request/on_response` 用同一有效模板渲染请求、响应前缀和完整对话，通过 Store 的 `search` 查已有 Trie 前缀，再用 `insert` 保存增量和真实生成段。每段保留原请求 ID 与租约 model step，回复侧保留 MoE 路由引用和终态，用 messages/tools 支持选段。训练标签读取已提交节点。

`RolloutTraceStore.export_session(sid, observed_request_ids, ...)` 验证显式 ID 覆盖每条候选路径上的原 owner。`None` 走服务端已提交顺序。已观察到的原始叶子经 #2327 可选回退后导出，原内部祖先仍保留其角色。共享节点首次提供监督，后续路径把同一节点的标签设为 `-100`。可选 `mask_truncated_turns`（默认 `True`；依赖截断叶施加惩罚的场景如 `OverlongRLOO` 可显式传 `False`）开启时将 `finish_reason == "length"` 的单轮标签掩码为 `-100`，不改写终态 `finish_reason` 且保留早期正常轮监督；无任何监督 token 的叶分段在 Teacher 打分与训练准入前丢弃。训练消费实际 token、logprob、权重版本与路由。

`return_stats=True` 可同时取 `TraceExportStats`。例如观测共生成 6 token，保留重试叶子 1，撤回旧回答 3，未提升祖先 2。恒等式为 `observed_generated_tokens = supervised_tokens + rollback_dropped_tokens + unpromoted_ancestor_tokens + truncated_masked_tokens`（共享截断节点只记一次 `truncated_masked_tokens`，已回滚的未覆盖节点不重复记入）。此统计与训练分段共用相同节点和标签。例如零生成回复可能在全掩码输入边界留下终态，生成量为 0。[Trace Store](../../xtuner/v1/rl/rollout/trace_store.py) · [Trie 导出回归](../../tests/rl/test_trace_sessions_v3.py)

### 实验模板与 KeepThink

实验可把保留中间思考的 Jinja 传给 `prepare_hf_model_with_chat_template(base_checkpoint, run_dir / "model", template)`。将返回路径用于 Trainer 的 `tokenizer_path` 以及 `RolloutConfig.model_path/tokenizer_path`，使推理和训练共用模板。准备的目录通过符号链接引用原权重，原子写入包含 `chat_template.jinja` 和同步 `tokenizer_config.json` 的目录。相同配置可复用，目标已有不同配置会报错。Trainer 导出 actor 时保存已加载该模板的 tokenizer，评测从导出的 actor 目录可继续读到模板。[模板目录实现](../../xtuner/v1/rl/rollout/chat_template.py) · [HF tokenizer 往返回归](../../tests/rl/test_rollout_chat_template.py)

## 5. 采样、训练与评测

实验入口用 `TrialAgentLoopConfig(trial_cfg=..., model_name=..., model_url=..., work_dir=..., limits=...)`。采样器为每次独立尝试分配 SID，Loop 在配置了种子时加 rollout ID，解码 `TaskInput` 后运行 `execute_trial`。父端 `Budgets.attempt` 覆盖提交、Ray 排队和业务执行。Agent、请求、创建、ready、verifier 和 cleanup 各有各自预算。

- 训练将已提交的分段限制在 `SequenceLimits.pack`，接管路由引用后释放 Store。按唯一 SID 计组门槛。例如同一 SID 导出两个叶子仍算一次尝试，默认还需要另一个有效 SID 和不同 reward。未交接或被过滤的分段释放引用。
- `mode="eval"` 直接消费 `TrialResult.score`，仍执行 Trial 和 Store 收尾。`MaxTurns`、`ContextLimit` 映射为超长，训练也保留模型分段的 `length` 终态。可选 `train_on_timeout` 只在已结算的 `AGENT_TIMEOUT` 下使用已提交分段与 `timeout_reward`，保留原失败事实。
- `SandboxTrialConfig.admission_unit_cost` 可给单个宿主 gate 提供一次尝试的准入资源标价（峰值或异构数据集预估均值）。满足平台条件时读剩余配额，也可按运行结果进行被动调节。创建 429 时原尝试先收尾，再保留原并发槽完成冷却。

共卡和分离 Trainer 都在退出时排空原 Trial，再关闭模型服务与撤回路由，最后断开 Ray。独立的 Dense MTP 支持在打开 `MTPConfig(num_layers=1, frozen=True)` 时加载、分片、发布和导出冻结权重。[Loop](../../xtuner/v1/rl/agent_loop/trial_agent_loop/trial_agent_loop.py) · [Trainer](../../xtuner/v1/train/rl_trainer.py)

## 6. 容错三段式与关键注释

每层保留自己的原操作和回执。阶段预算耗尽、已知外部失败、代码异常和取消分别按该层证据裁决。比如工具主进程退出给出 exit code，工具树停止需要清理回执，模型停止需要会话结算。只把已有回执交给下一层。

| 阶段和命名 | 对应代码 | 必须保留的事实 |
| --- | --- | --- |
| 发现错误（find error，`find_error_<内容>`） | `execute_trial` 等原任务或父端计时。worker 的 `find_error_harness_exit` 和 Runtime 的 `find_error_execution` 读取原执行结果。 | 本层计时器的 `expired()` 证明本层超时，原异常来源仍可见。 |
| 清理（cleanup，`cleanup_<对象>`） | `settle_trial` 保护原任务和模型兜底。Runtime 用 `cleanup_sandbox_runtime` / `cleanup_sandbox_resource`，worker 用 `cleanup_process_tree`。 | Ray 先等原远端 Trial 的 finally，local 可并行收尾。重复取消仍等原创建、命令、删除或模型结算。 |
| 裁决（resolve result，`resolve_result_<对象>`） | `resolve_trial_result`、`resolve_result_sandbox_exit`、`resolve_result_process_tree`。 | 已确认隔离时可按配置返回 `Failure`。主异常与独立收尾错误保留在异常组或原异常链，随后等待期间的取消继续传播。 |

运行期预期失败由原阶段短路。任务逻辑异常保留来源交给 `SandboxTrial.run` 的故障隔离和 `fail_fast` 策略，未知清理或会话状态继续上抛。`cleanup.json` 记录原创建是否已知、资源删除是否确认和 TTL 隔离。`require_clean_exit=True` 需要完整回执与确认删除，TTL 只证明隔离。`TrialAgentLoop` 也按相同所有权组织执行结果、Store release 和分段丢弃。简单检查留在原流程内。

关键分支旁写一句简洁中文，说明**拿到了哪份回执、因此可以走哪个出口**。例如：

- 所有权边界：“先记录原创建任务，再发 POST，因此取消能等到同一份创建回执。”
- 异常顺序：“宿主 Agent 计时器已到期且原 Job 已停止，允许报告 `AGENT_TIMEOUT`。”
- 保留主错：“fatal 只说明 worker 独立故障，宿主取消与原停止错误仍需传播。”
- 协议兼容：“Claude Code 的 `error_max_turns` 可随非零退出返回，先读原生完成事件。”
- 文件和轨迹交接：“已校验候选 bytes 与 solver 删除回执，允许创建分箱 verifier。”和“已登记分段的 R3 引用，允许释放 Store。”

## 7. 观测、维护与验证

按 `(run_id, session_id)` 关联进程独立 JSONL。用 `python -m xtuner.v1.rl.observability "$RUN_DIR" --session "$SID"` 查原始评分、上游模型请求、训练拒绝原因和清理。再用原生 sandbox/command ID 查作业退出码和证据文件。观测将请求、评分、训练准入各按自己的分母统计，嵌套阶段包含子阶段时长。打开 `TraceConfig.enabled` 和 `enable_rollout_trace` 后，同一阶段的 W3C carrier 可沿 Ray Trial、worker Bridge 和模型服务传播。执行正确性仍由原阶段回执决定。[观测 README](../../xtuner/v1/rl/observability/README.md)

coding agent 从本文建立全链路，再从根 `AGENTS.md` 进入相关模块 README、TypedDict/Protocol 和公开行为测试。任务、平台、CLI、模型会话和训练准入有各自的入口，外部设计讨论用于追溯选择。修改跨层契约时一起检查调用方、回执及相邻测试。导入检查覆盖插件到宿主、原生到旧运行时和 Loop 到具体平台适配器的依赖边界。[AGENTS.md](../../AGENTS.md) · [导入检查](../../.dev_scripts/check_agent_boundaries.py)

在 XTuner 测试环境、仓库根目录运行。worker CLI 测试使用隔离解释器，协议回归包含 `python -S` 导入。沙箱和模型 HTTP 夹具走真实项目代码，CPU Ray 验证原执行任务归属。原生 CLI 回归按 PATH 中的实际可执行文件运行。

```bash
export PYTHONPATH="$PWD/plugins:$PWD:${PYTHONPATH:-}"
python .dev_scripts/check_agent_boundaries.py
python -m pytest tests/plugins/mini_agent
python -m pytest tests/rl/test_{sandbox_runtime_v3,attempt_ray,process_monitor_recovery,session_finish_integration,trace_sessions_v3,rollout_chat_template,sandbox_agent_loop_v3,rollout_otel_smoke,driver_signal_cleanup}.py
```

## 总结

任务作者用具名资源、五个 Runtime 接口与 decoder 定义评分，Harness 作者用 `prepare/interpret` 定义 CLI 契约。宿主在工具停止和会话结算后才放行私有验证。训练从同一 SID 的已提交 Trie 获取真实轨迹，用独立尝试和实际监督决定准入。维护时可以沿这些回执追到对应模块与公开测试。
