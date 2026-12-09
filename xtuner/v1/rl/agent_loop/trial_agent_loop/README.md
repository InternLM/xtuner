# Sandbox Trial 执行

可复用的 `TrialConfig` 保存静态策略，`TrialContext` 携带本次 task、SID、模型设置、输出目录、预算与控制面句柄。实际执行进程调用 `cfg.build(ctx).run()`，不再单独传 task，也不把活跃 Trial 或客户端传过 Ray。

| 职责                      | 模块                                                                     |
| ------------------------- | ------------------------------------------------------------------------ |
| 共同任务、资源与Trial契约 | `.trial.base`                                                            |
| 独立CPU任务与父端所有权   | `.trial.execution`                                                       |
| 默认线性Trial             | `.trial.sandbox_trial`                                                   |
| 平台契约、生命周期与I/O   | `.sandbox.types`、`.sandbox.runtime`、`.sandbox.jobs`、`.sandbox.client` |

旧链路继续使用 `agent_loop.sandbox_agent_loop` 自己的Runner和Ray适配，不重导出新接口；历史冻结源码保持原样。

```python
from xtuner.v1.rl.agent_loop.trial_agent_loop.trial import TrialContext

# trial_cfg 可预先创建并复用；task、SID 和采样参数只在每次执行中绑定。
ctx = TrialContext(
    task=task, session_id=sid, model=model,
    output_dir=output_dir, budgets=budgets, rollout_ctl=rollout_ctl,
)
result = await trial_cfg.build(ctx).run()
# 生产侧使用 execute_trial(trial_cfg, ctx, dispatch_mode=..., trial_cpus=...)，
# 由其保留总期限、原 Trial 取消与模型兜底结算。
```

## 开发一个沙盒任务

优先在任务包实现 `build_task(row) -> TaskInput` 与 `decode_grade(evidence, options) -> float | Failure`。默认线性流程先启动声明的服务，再运行 Agent，最后评分。具名资源的放置、文件交接与释放分别声明。缺少可复用的宿主能力时，小幅扩展字段或原语，并同时验证同箱、分箱；执行顺序由任务动态决定时，在任务包覆写 `run_task`。公共层不按数据集、镜像或题型选分支。

```mermaid
flowchart LR
    A["任务 JSONL / build_task"] --> B["默认 SandboxTrial.run_task"]
    B --> C["Runtime 五个原语与资源账本"]
    C --> D["所需释放已确认"]
    D --> E["任务 decode_grade"]
```

下列完整 JSONL 行使用本仓 CPU HTTP 夹具的镜像与命令；公开回归 `test_documented_named_task_and_custom_build` 会直接读取它。真实任务替换镜像、公开 setup 和私有 grader 即可。`prompt` 供采样器使用，`extra_info.task` 经 `TaskInput.from_dict` 还原，`key` 是题的两个字符串；一次尝试的 SID 由调用方绑定。

```json
{"data_source":"example","prompt":[{"role":"user","content":"solve"}],"extra_info":{"task":{"key":["example","named"],"instruction":"solve","resources":null,"data":{"sandboxes":{"solver":{"image":"same-digest","release":"after_last_use"}},"prepare":{"solver":{"workspace":"/workspace"}},"services":[],"run_agent":{"sandbox":"solver","outputs":{"candidate":"work/a"}},"verify":{"sandbox":"solver","command":{"argv":["grade-fixture"],"cwd":".","bundle":null,"files":{},"env":{}},"inputs":{"input/b":"candidate","input/c":"candidate"},"outputs":["grade.json"]},"grade_options":{}}}}}
```

| 字段                  | 语义                                                                                                                                 |
| --------------------- | ------------------------------------------------------------------------------------------------------------------------------------ |
| `TaskInput.resources` | 样本覆盖；每字段优先级为沙盒资源、样本资源、配方 `default_resources`                                                                 |
| `sandboxes[name]`     | 必填 image；可选 resources、network_policy、release。默认 release 为 on_exit；after_last_use 要求阶段末确认删除                      |
| `network_policy`      | `{default_action: "deny", egress: [{ref: "model_host"}]}` 在首次 OpenSandbox POST 生效；空 egress 为全拒绝。env_gateway 不支持此字段 |
| `prepare[name]`       | 本箱 workspace、可选 setup/public_bundle；首次实际使用时准备一次。Agent 必须声明工作区                                               |
| `services[]`          | name 为服务引用名，sandbox 为资源名；另含 command、port、ready。端口在首次创建前汇总；只允许引用已 ready 服务                        |
| `run_agent`           | sandbox 选择工作区；outputs 为产物别名到规范相对源路径的映射                                                                         |
| `verify`              | sandbox、command、outputs 必填；inputs 为私有 job 相对目的路径到产物别名的映射。outputs 仍可使用容器绝对路径                         |
| `grade_options`       | 只传给任务 decoder 的 JSON 数据                                                                                                      |

改成分箱，只需增加资源并改评分引用；同一个镜像也会取得独立 ID 与实例凭据。solver 的快照读回、SHA 校验、GET 404 完成后，才首次创建 judge：

```python
data = row["extra_info"]["task"]["data"]
data["sandboxes"]["judge"] = {"image": "same-digest", "release": "after_last_use"}
data["verify"]["sandbox"] = "judge"
# input/b 与 input/c 消费相同原始 bytes；judge 不借用 solver 的 WORKSPACE。
task = TaskInput.from_dict(row["extra_info"]["task"])
result = await cfg.build(ctx).run()  # ctx.task=task；示例配置见测试。
```

五个业务原语均异步，预期执行错误返回 `Failure`；调用方立即结束本次业务流程，由父 `run()` 完成根清理。内部不一致继续抛出，不把失败转成 0 分。

| 原语                                                                              | 参数与成功返回                                                                                            |
| --------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------- |
| `acquire(name, *, image, ports=(), resources=None, network_policy=None)`          | `ResourceHandle`；同名规格必须一致，已释放名称不可重开；未用定义零创建                                    |
| `prepare(resource, *, workspace, public_bundle=None, setup=None, services={})`    | `PreparedWorkspace`；本箱工作区，public_bundle 需要 setup                                                 |
| `start_service(resource, *, command, port, ready, services={}, workspace=None)`   | ready 后的 URL；服务可与 Agent/评分共享或独占沙盒，并保持到评分结束                                       |
| `run_agent(workspace, instruction, *, outputs=())`                                | `AgentResult(report, artifacts)`；先停工具、结算模型，再快照相对路径；空文件合法，缺文件失败              |
| `verify(resource, *, command, outputs, workspace=None, services={}, inputs=None)` | `GradeEvidence(return_code, files, input_sha256)`；对选定 handle 运行一个 grader job，inputs 是宿主 bytes |

在 `prepare[name]` 中，`workspace` 是必填键。显式路径在无 setup 时须已存在，`null` 则通过 OpenSandbox 探测镜像原生 cwd，并按本箱 ID 缓存。解析后的绝对路径同时用于 Agent 工具和 `WORKSPACE` 引用。EnvGateway 需要显式路径，原生 cwd 与 `tool_user` 组合会在任何递归授权前被拒绝。`verify` 和 `start_service` 的 `workspace=None` 仍表示该命令没有绑定工作区。

设置 `tool_user` 的 Agent 在上传请求前创建 0700 私有控制目录，并以受限工具用户验证工作区及已有 Git 元数据可写。镜像中用溢出 UID/GID 表示的条目不会阻断其余授权，工作区根或普通条目的授权失败仍返回 `WORKER_SETUP_FAILED`。

宿主 `release(name) -> Failure | None` 与退出共用同一资源账本；OpenSandbox 只有 GET 404 才记成功。显式屏障失败停止后续阶段，最终追删不能补发被拒绝的分数。`require_clean_exit=True` 还要求完整根回执；默认 False 保持旧任务语义。根 `cleanup.json` 唯一，`released_resources` 保留逻辑名、真实 ID、确认时间、来源 explicit/close 与确认方式。TTL 可证明 SID 隔离，不能证明已删除。创建、释放、根清理与重复取消均等待原操作，不重放 POST。

默认 Trial 只接受上面的具名格式。`TaskSpec` 校验字段类型及跨字段引用，首次 POST 前拒绝未知沙盒、服务端口冲突、未就绪的服务引用和未生产的产物。现有编译器直接输出该格式，没有旧格式适配器或中间执行计划。

`run_task` 按固定顺序执行服务、Agent 和 verify。唯一 `_use(name, rt)` 入口负责懒创建和工作区准备：同名只做一次。Agent 与 verifier 分箱且 Agent 箱没有常驻服务时，其 `after_last_use` 释放紧随快照交接；同箱及服务箱保持到 verify 结束。之后释放所有已打开且声明 `after_last_use` 的资源，再解码分数。未使用定义零创建，`on_exit` 留给 Runtime 根清理。

文件交接拒绝路径冲突，并核对本 SID 的 `snapshot_sha256.json`；`verification_inputs.json` 记录实际发送字节的 SHA。decoder 核对 GradeEvidence 后照实返回合法 0 或 1，评分协议错误返回 Failure。生产 Trial 保留原 AgentReport 的 terminal 和 observed_request_ids，不从文本重建模型请求。

仅当任务有专属执行顺序时，配置 `build(ctx)` 返回子类。下面是没有在线 Agent 的离线检查最小例子，同样复用父 `run()` 的唯一 Runtime 与根清理：

```python
class CheckTrial(SandboxTrial):
    async def run_task(self, task, rt):
        handle = await rt.acquire("review", image=task.data["image"])
        if isinstance(handle, Failure):
            return handle
        evidence = await rt.verify(handle, command=cmd("grade-fixture"), outputs=["grade.json"])
        if isinstance(evidence, Failure):
            return evidence
        return TrialResult(json.loads(evidence.files["grade.json"])["score"], observed_request_ids=[])

class CheckConfig(SandboxTrialConfig):
    def build(self, ctx):
        return CheckTrial(self, ctx)
```

例子使用 [公开 HTTP 行为测试](../../../../../tests/rl/test_sandbox_runtime_v3.py) 与 [平台夹具](../../../../../tests/rl/named_sandbox_http_fixture.py)，无需外部设计仓或数学数据。自定义流程含在线 Agent 时，必须继续使用 `run_agent` 的工具停止/模型结算屏障，并保留真实报告。创建预算 `Budgets.create_rpc` 只管原创建交接，`ready=None` 默认沿用 attempt；配置 ready 可独立限制就绪。

```mermaid
flowchart LR
    A["TaskInput 与 TrialContext"] --> B["独立 CPU Ray task"]
    B --> C["Trial：服务与工作区准备"]
    C --> D["worker 与工具树收尾"]
    D --> E["模型会话结算"]
    E --> F["私有验证与原始评分"]
    F --> G["资源删除及 cleanup.json"]
```

- `SandboxTrialConfig` 适用于标准线性流程，任务配方提供 `decode_grade`；复杂任务可以覆盖 `run_task`。资源按字段合并：样本配置优先，其余来自任务集默认值。
- `execute_trial(..., dispatch_mode="ray_task", trial_cpus=1)` 在模型 placement group 之外运行，不申请 GPU、不自动重放。Ray 排队计入父端 Attempt 总时长；重复取消仍等待原 task 终态。worker 需要能导入配方并访问共享输入和输出路径。业务开始前写入唯一启动交接标记；取消后的 worker 丢失也可能被 Ray 标成 C++ `TASK_CANCELLED`，已启动的此类模糊回执必须上抛。
- `execute_trial`在提交前计算总期限，直接用剩余预算等待原任务；超时或外层中断后先请求取消，再完成执行和模型结算。local先发起模型结算，与Trial收尾并行；Ray先等待原远端Trial及其finally，再发起父端兜底结算。
- 结果归并区分原执行异常、执行等待者取消、模型结算异常和模型等待者取消。仅在已记录总超时或外层中断时忽略原work的预期取消；其他真实异常按原顺序保留。
- `SandboxConfig` 只描述平台连接与命令能力。OpenSandbox 和 env-gateway 均支持窄 I/O；`command_mode="native"` 显式启用 OpenSandbox 命令 ID，不依赖 PID/rc 文件，失败后不切回另一种启动方式。默认 detached 路径复用 #2333 的独立有界观测。
- OpenSandbox明确创建429仍返回`RESOURCE_RATE_LIMITED`、无分数并沿用占槽退避，保留至多2048字符的服务端响应正文用于区分配额或限流原因；不重放创建、不把它误报为未知创建。正文缺失的历史429保留原因未知，不能用后来的配额快照反推具体维度。
- HBox直连接口使用`backend="opensandbox"`、`platform="hbox"`、`command_mode="native"`，endpoint为`https://h.pjlab.org.cn/brainbox`。平台适配只在XTuner客户端内完成，不修改OpenSandbox SDK：控制面附加项目查询参数，代理面使用服务端SAT且不附加project，状态由`status.state`归一化；资源使用`resources`、TTL转为`lifecycleMinutes`。默认`platform="dbox"`保留原连接行为。真实HBox已验证文件往返、原生命令非零退出与日志、SWE私有评分和删除。
- HBox返回的裸`PodIP:port`业务地址使用HTTP，不继承控制面的HTTPS；显式协议、带路径的代理地址和DBox行为保留。真实Gym双沙箱复现确认仅改scheme即可使原setup成功；公开地址契约见`test_service_endpoint.py`。
- 时间参数统一为秒数。父端拥有 Attempt 总超时；阶段拥有者用一次外层超时覆盖启动、轮询与收集。创建交接和全部并发删除共用一次 cleanup 预算，连接关闭另限 2 秒。记录未确认删除的 ID 与未拿到 ID 的创建操作，平台 TTL 提供最终回收。
- `Budgets.model_request` 控制 worker 单次模型 HTTP 的总等待，包含换权期间的准入等待和后端生成；未指定时沿用 `request`。长训练批次应覆盖这两个服务端预算之和，平台命令、文件和状态 RPC 继续使用 `request`。
- 平台 RPC 的外层总预算是唯一取消期限，HTTP 库默认读超时不能提前截断文件上传等调用；原生状态轮询保留短预算，一次性终态日志读取使用调用方请求预算。真实 HTTP 回归见 `test_platform_rpc_and_native_logs_use_requested_deadline`。
- `run_agent` 成功返回前停止工具、调用 `TrialContext.finish_session()` 并快照产物，之后才投放验证器。模型结算接口由会话组件提供；缺失或未结算会阻止判分，不能用空实现绕过。
