# Sandbox Trial 执行

`TrialAgentLoopConfig` 是生产入口；可复用的 `TrialConfig` 保存静态策略，`TrialContext` 携带本次 task、SID、模型设置、输出目录、预算与控制面句柄。实际执行进程调用 `cfg.build(ctx).run()`，不再单独传 task，也不把活跃 Trial 或客户端传过 Ray。

| 职责 | 模块 |
| --- | --- |
| 训练Loop、准入及轨迹交接 | `xtuner.v1.rl.agent_loop.trial_agent_loop.trial_agent_loop` |
| 共同任务、资源与Trial契约 | `.trial.base` |
| 独立CPU任务与父端所有权 | `.trial.execution` |
| 默认线性Trial | `.trial.sandbox_trial` |
| 平台契约、生命周期与I/O | `.sandbox.types`、`.sandbox.runtime`、`.sandbox.jobs`、`.sandbox.client` |

旧链路继续使用 `agent_loop.sandbox_agent_loop` 自己的Runner和Ray适配，不重导出新接口；历史冻结源码保持原样。

```python
from xtuner.v1.rl.agent_loop.trial_agent_loop import TrialAgentLoopConfig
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
- `execute_trial(..., dispatch_mode="ray_task", trial_cpus=1)` 在模型 placement group 之外运行，不申请 GPU、不自动重放。Ray 排队计入父端 Attempt 总时长；重复取消仍等待原 task 终态。worker 需要能导入配方并访问输入和输出路径。
- 任务配置单个远程 Judge 且关闭组级判分时，`TrialContext.judger` 携带由 manager 构建的共享 `RemoteJudger` 轻量 proxy，仅包含 actor 与名称，不携带 `preprocess_judger`；需要自定义预处理时由 Trial 接收端用自身配置在本地构造。Trial 在完成答案后调用 `judge_payload`；取消只对当前 ObjectRef 执行 `ray.cancel(force=False)`，不会 kill 共享 actor，也不保证已经开始的 HTTP 请求立即停止。判分客户端和训练轨迹留在各自的执行进程。
- `execute_trial`在提交前计算总期限，直接用剩余预算等待原任务；超时或外层中断后先请求取消，再完成执行和模型结算。local先发起模型结算，与Trial收尾并行；Ray先等待原远端Trial及其finally，再发起父端兜底结算。
- 结果归并区分原执行异常、执行等待者取消、模型结算异常和模型等待者取消。仅在已记录总超时或外层中断时忽略原work的预期取消；其他真实异常按原顺序保留。公开`execute_trial`行为见`test_attempt_execution.py`，包括实际HTTP退休顺序、排队超时、重复取消、自行取消及同时失败；不只测试私有归并函数。
- `SandboxConfig` 只描述平台连接与命令能力。OpenSandbox 和 env-gateway 均支持窄 I/O；`command_mode="native"` 显式启用 OpenSandbox 命令 ID，不依赖 PID/rc 文件，失败后不切回另一种启动方式。默认 detached 路径复用 #2333 的独立有界观测。
- OpenSandbox明确创建429仍返回`RESOURCE_RATE_LIMITED`、无分数并沿用占槽退避，保留至多2048字符的服务端响应正文用于区分配额或限流原因；不重放创建、不把它误报为未知创建。正文缺失的历史429保留原因未知，不能用后来的配额快照反推具体维度。
- HBox直连接口使用`backend="opensandbox"`、`platform="hbox"`、`command_mode="native"`，endpoint为`https://h.pjlab.org.cn/brainbox`。平台适配只在XTuner客户端内完成，不修改OpenSandbox SDK：控制面附加项目查询参数，代理面使用服务端SAT且不附加project，状态由`status.state`归一化；资源使用`resources`、TTL转为`lifecycleMinutes`。默认`platform="dbox"`保留原连接行为。真实HBox已验证文件往返、原生命令非零退出与日志、SWE私有评分和删除。
- HBox返回的裸`PodIP:port`业务地址使用HTTP，不继承控制面的HTTPS；显式协议、带路径的代理地址和DBox行为保留。真实Gym双沙箱复现确认仅改scheme即可使原setup成功；公开地址契约见`test_service_endpoint.py`。
- 时间参数统一为秒数。父端拥有 Attempt 总超时；阶段拥有者用一次外层超时覆盖启动、轮询与收集。创建交接和全部并发删除共用一次 cleanup 预算，连接关闭另限 2 秒。记录未确认删除的 ID 与未拿到 ID 的创建操作，平台 TTL 提供最终回收。
- `Budgets.model_request` 控制 worker 单次模型 HTTP 的总等待，包含换权期间的准入等待和后端生成；未指定时沿用 `request`。长训练批次应覆盖这两个服务端预算之和，平台命令、文件和状态 RPC 继续使用 `request`。公开真实 worker/Bridge/SessionServer 回归见 `test_model_pause_budget.py`。
- 平台 RPC 的外层总预算是唯一取消期限，HTTP 库默认读超时不能提前截断文件上传等调用；原生状态轮询保留短预算，一次性终态日志读取使用调用方请求预算。真实 HTTP 回归见 `test_platform_rpc_and_native_logs_use_requested_deadline`。
- `run_agent` 成功返回前停止工具、调用 `TrialContext.finish_session()` 并快照产物，之后才投放验证器。模型结算接口由会话组件提供；缺失或未结算会阻止判分，不能用空实现绕过。
- 门控服务校验真实 token、logprob、权重版本和 MoE 路由后，沿用 #2352 的真实 Trie 写入。请求终止节点仅补充 messages/tools/finish_reason；没有请求图主存储或缓存祖先列表。`RolloutTraceStore.export_session(sid, observed_request_ids)` 临时枚举已观测终止节点，复用基线严格导出，共享祖先只监督一次；`enable_last_assistant_rollback` 默认关闭，开启时复用 #2327 的唯一替换判定。保留分支不追加格式掩码，末轮 `length` 原样返回。
- Agent未显式请求`return_token_ids=True`时，响应清理同时剥离内部采集的`prompt_token_ids`与输出token IDs，避免原生Agent保存多轮响应时放大轨迹文件。清理在真实字段写入Store之后进行；显式请求仍保留。PR #2353及真实OpenAI/Anthropic HTTP回归见`test_session_response_payload.py`。
- 训练 driver 在构建模型前持有共享 TraceStore；已交接的 MoE ObjectRef 通过引用计数存活。旧 Trie 导出接口继续可用。相同 SID、相同完整文本的独立采样沿用基线 `Conflicting trace write` 显式拒绝，原采样不覆盖，不自动重放；多版本存储留待独立 PR。
- `TrialAgentLoopConfig` 接入既有 AgentLoopManager。配置声明 Trial、模型地址、序列上限和阶段时长；正式实验显式选择 `dispatch_mode="ray_task"`。失败结果不赋 0 分，pack 超长在导出边界拒绝；上下文触顶和末轮 `length` 传给既有 OverlongRLOO。
- 每次 Attempt 结算后永久退休模型 SID，当前要求异步生产策略 `tail_batch_trigger_size=-1`；共卡与非共卡任务配置均在启动前拒绝 expired rerollout，避免复用旧 SID 或把叶分支误算为独立采样。
- EnvGateway 的 `env.url` 仅作命令/文件控制面使用；没有声明的业务端口映射时，服务端点解析明确报错。需要跨容器服务的任务使用 OpenSandbox。
- SessionServer 按请求模板构造真实 token，校验后写入本轮 delta/response；Trie 父指针保留真实路径。导出时 None 表示选择服务端已提交请求，空列表表示没有观测；显式观测必须覆盖路径上的全部请求来源，不能由节点 ID 补齐。正常观测缺失返回 `TRACE_INCOMPLETE`，已提交节点丢失 provenance、混合 R3 或错误的 prompt 首节点则抛出异常，避免持续补采掩盖框架错误。
- 分支 RolloutState 先接管共享引用，再释放 Store 会话。组过滤按独立 session 计数，默认至少 2 次有效 Attempt 且奖励有变化；多个叶分支不会增加独立尝试数量。
- 训练中的 SIGINT/SIGTERM 只取消主任务一次，等原 CPU Trial 完成异步收尾，再关闭 RolloutController 的后端、SessionServer 与代理路由，最后断开 Ray；重复信号不会跳过清理。训练异常优先保留，独立关闭失败仍对外报错。

宿主新入口需将 `<XTuner>/plugins` 加入 `PYTHONPATH`。实际执行与资源管理、模型结算、TITO 导出、采样训练分别保持独立边界，以便检查每一步的完成证据。

## 维护接缝与验证

| 模块 | 成功保证 / 预期失败 | 所有权、取消与公开测试 |
| --- | --- | --- |
| `sandbox/client.py` | 外部 JSON/形状错误返回 SANDBOX_RESPONSE_INVALID；创建429返回 RESOURCE_RATE_LIMITED；未知状态不当作 Failed | 只解释平台，创建/清理由 Runtime 登记；`test_sandbox_runtime_v3.py` 的 readiness、创建、删除与控制面用例 |
| `sandbox/jobs.py` | 一次启动，保留原回执与已知 rc；日志和产物失败不抹去 rc；坏 PID 返回 Failure | 只拥有单命令，不持有 Runtime/Controller/Store。取消仍等待原 ID，中断后确认终态；Runtime 的 late ID、重复取消、部分产物和真实 shell 用例 |
| `sandbox/runtime.py` | 启动/等待/收集共用阶段预算；明确服务容器失败才联动终止主命令；评分前停止工具并结算模型 | 拥有全部资源和服务政策，cleanup 独立；`test_attempt_ray.py`、`test_session_finish_integration.py`、Runtime 服务 OOM/临时503 用例 |
| `trial_agent_loop.py` / `trial/base.py` | TrialResult 的 observed_request_ids 为 None 表示服务端顺序，空列表不等价；终态区分 ContextLimit、MaxTurns、AgentTimeout、单轮 length | 父端负责 Trial 终态与兜底结算；冷却在原 Trial 收尾后、释放槽前，无创建重试；`test_direct_session_contracts.py`、`test_sandbox_agent_loop_v3.py` |
| `observation.py` | 消费规范 Job/worker 事实，rc 与产物即时保留，不重新执行或裁决评分 | 可选 metadata 降级不影响核心报告；`test_rollout_observability.py` 和 Runtime 部分产物用例 |

平台字段变化主要修改 client；服务联动政策修改 Runtime；新增命令后端在构造处选择一次，Runtime 不读取实现私有字段。导入检查识别相对路径和重导出；动态构造和真实执行仍由行为测试保证。

## 主要步骤与特殊处理的归属

主流程只编排实际步骤；原生启动、只读恢复、协议及所有权由下列工具承担。原失败分类和评分政策保持不变。

| 边界 | 工具与不变量 |
| --- | --- |
| 执行 | `trial.execution.execute_trial`串起start/wait/settle/resolve；`run_trial`直接声明独立CPU Ray任务；队列与执行共用一次总预算 |
| 取消 | `cancel_trial`请求原执行停止；`finish_owned`分别返回原结果/异常和延后的调用方取消；Ray先清理Trial再退休路由，local并发结算以解除在途等待 |
| 资源 | `_drain_pending_creates`、`_delete_known_resources`、`_report_cleanup`共用cleanup预算；晚到ID仍在账本，只有确认删除才计入deleted |
| 材料 | `resolve_command`先校验所有引用，`stage_command_materials`再上传；私有评分屏障仍由Trial显式持有，不增加副作用重试 |
| worker部署 | `_capture_tool_environment`在部署SDK前选择题目环境，`_prepare_worker_files`部署离线解释器、私有凭据和请求；绝对解释器加`-I`启动 |
| 平台 | client中的create/event/status解码各自处理外部报文；短状态读取与完整RPC/日志预算分开，409/503不等于容器已终止 |
| Job | Native/Detached各自拥有原命令；wait要求真实rc，stop要求实际停止。两者共享client读取与observe_process，保留不同的完成条件 |
| 轨迹 | `materialize_training_segments`先接管真实R3引用；`apply_trial_failure`不赋分；Store释放与通用discard保持原所有权工具 |
| 准入 | `_retain_trainable_trials`在可选Judger前及后处理后过滤成员，`_filter_training_group`只检查独立SID数量及奖励差异；整组丢弃集中构造占位并释放引用 |
| 观测 | `decode_worker_observation`只校验可选metadata；span/context在finally恢复，诊断写失败不改写业务成绩 |

```mermaid
flowchart LR
    A["generate_sample"] --> B["execute_trial：一次预算与收尾"]
    B --> C["local / 独立CPU run_trial"]
    C --> D["Trial：服务、workspace、Agent"]
    D --> E["工具停止、模型结算"]
    E --> F["私有评分"]
    F --> G["真实轨迹交接、按SID准入"]
```

SessionServer沿用基线的线性转发流程；`on_response`在真实模板、token/logprob和R3校验完成后写入Trie。`export_session`先校验观测与真实父路径、确定原始叶子，再应用回滚结果并复用`export_training_trace`的严格来源校验；共享监督按实际节点去重，借用同一请求的prompt不会误屏蔽其另一个分支上的独有response。客户端断流仍排空上游，有trace时提交前不发送DONE；不把HTTP完成当作后端已停止。

`TrialAgentLoop.generate_sample`总是返回非空`list[RolloutState]`：训练成功返回全部TITO分段，业务失败返回`[failed_state]`并保留原始Failure与无分数状态。分段共享SID和Attempt评分，不再通过`extra_fields`携带隐藏的分段列表。评测模式返回单个轻量结果，每个SID只记录一次真实执行成绩。

SID由调用方分配：训练Sampler为每个新Attempt分配UUID整数，确定性模式继续使用rollout_id；复用ReplayBuffer中的尝试时保留原SID。评测入口主动分配UUID。Sandbox入口在等待并发槽、解码任务和执行之前要求非空SID，缺失时抛出`ValueError("TrialAgentLoop requires session_id")`。观测开启或关闭都不生成身份；已有SID（包括0）及全部TITO分段保持一致。其他Loop仍可使用全局RolloutState的可选SID字段。

单次生成保持两个含义稳定的结果：`execution_outcome`记录执行事实，`training_result`只表示完整分段列表或Failure。`_build_rollout_states`集中导出、原有轨迹统计和转换；纯转换函数在挂接共享R3及校验前登记每个新分段，构造异常时回收已完成与正在校验的分段，不再经过单段转发helper。

完整列表赋给`training_result`后由Loop接管；内层finally等待Store释放，外层except回收尚未返回的完整列表并直接抛出。取消、重复取消或释放异常都不能跳过该边界，清理失败保留Python异常链。业务Failure仍返回单元素列表且无分数，原始执行成绩继续保留；限流退避在Trial和Store收尾后开始，并持有原并发槽。路由退休及请求排空继续由执行层模型结算承担，Loop不重复调用。

```mermaid
flowchart LR
    A["执行并记录原始事实"] --> B["转换层构建或回收半成品"]
    B --> C["Loop接管完整列表"]
    C --> D["finally等待Store释放"]
    D --> E["交接或Failure占位/退避"]
    D -.->|"异常或取消"| F["回收尚未交接的完整列表并抛出"]
```

身份回归见`test_sampler_session_identity.py`及`test_segmented_agent_loop.py`；分阶段所有权回归见`test_sample_ownership.py`。后者使用真实HTTP模型轨迹、Store和共享Ray引用；只在外部Ray RPC提交边界控制等待或损坏报文，不替换Store、转换、校验与回收实现。

`TrialAgentLoopConfig.mode`在构建时选择`train`（默认）或`eval`。两者共用执行、路由退休、请求排空及Store释放；评测在转换入口直接保留Trial的score和terminal，不调用训练导出，不持有训练字段或R3，不受训练pack、监督token及组准入影响。评测组在Teacher之前跳过训练处理，展平后直接交接；合法0分保持完成，Failure仍无分数，内部异常继续抛出。mini_crg评测入口复制配置并设置`mode="eval"`、`train_on_timeout=False`，保留原训练配置和采样参数。

训练默认`train_on_timeout=False`；显式开启后，仅已完成执行和模型结算的`AGENT_TIMEOUT`可恢复。转换边界按SID导出服务端已提交的完整TITO分支（`observed_request_ids=None`），沿用真实token、logprob、模型版本、共享祖先去重、R3、回滚与pack校验。至少一个有效监督token才恢复为完成样本，奖励使用有限的`timeout_reward`（默认-1），`finish_reason="timeout"`、`agent_terminal="AgentTimeout"`，并在`agent_timeout`保留原Failure。

原执行仍记超时、无评分；恢复或拒绝单独记录`admission/timeout`。无轨迹、无监督或pack拒绝回收半成品并保留原超时Failure；字段损坏、结算失败及取消清理后继续抛出。`ATTEMPT_TIMEOUT`和其他失败不恢复，正常Trial评分不改写。恢复样本继续通过Teacher、任务校验和按SID组准入，因此全组相同固定奖励仍会被过滤。

```mermaid
flowchart LR
    A["执行、模型结算与原始事实"] --> B{"构建模式"}
    B -->|"eval"| C["单个真实成绩或无分数Failure"]
    B -->|"train"| D["正常轨迹或显式Agent超时恢复"]
    D --> E["完整训练分段；原组准入"]
    C --> F["等待Store释放后交接"]
    E --> F
```

上述模式与超时边界由`test_timeout_eval_loop.py`通过真实CPU执行、HTTP、Session/Store和共享Ray引用验证；评测不需要为精度恢复工具统计，未知统计不改写评分。

`BaseAgentLoop[SampleT]`、配置、Actor与Router显式传递单次返回类型；既有单样本Loop继续使用`AgentLoop`及其默认组编排。Manager仅使用组接口，保留具体配置实例，避免Pydantic将泛型子类重新校验成基类并丢失Runner字段。

Teacher时机只由scorer的`defers_to_filter`决定，本地与Ray构建路径保持一致。Loop在任何Teacher等待前登记全部分段所有权，只对完成且有监督token的分段调用sample hook；没有任务校验时立即评分，有任务校验时sample hook直接透传，group hook只评分通过校验的完成组。

```mermaid
flowchart LR
    A["返回完整分段列表"] --> B["登记全部分段所有权"]
    B --> C["可训分段调用sample hook"]
    C --> D["成员过滤、Judger与任务校验"]
    D --> E["group hook按延后策略评分"]
    E --> F["最终准入、交接或回收全部引用"]
```

公开行为回归见`test_segmented_agent_loop.py`：真实Session/Store多分支轨迹、本地/Actor/Router返回、Teacher HTTP评分次数与顺序、失败/无监督分段跳过，以及Teacher异常或取消期间的共享R3引用回收。评测按SID计数与全部分段释放在mini_crg的`test_evaluate_integration.py`中验证。

`mypy --follow-imports=silent tests/rl/typecheck_agent_loop.py`检查公开的本地、Actor、Router及配置构建返回类型，已纳入既有mypy入口。Actor方法显式声明共用的`enable_partial_rollout`参数，避免未声明类型的`**kwargs`使Ray装饰器丢失返回类型。

成员过滤要求同一SID的全部分段完成、且至少一个分段有监督token；同一SID的TITO分段只算一次Attempt。生成时沙箱私有评分已完成，第一次过滤服务于后续可选批量Judger。Judger、任务校验或Teacher可能改变奖励或状态，因此后处理后再次过滤成员，最后才检查`min_valid_attempts`与可选的奖励差异要求。`admission/sample`与`admission/group`分别记录两个操作的耗时；拒绝原因在相应分支记录，不用原因字符串决定是否接受。

```mermaid
flowchart LR
    A["生成及沙箱私有评分"] --> B["保留可训Attempt"]
    B --> C["可选Judger、任务校验、Teacher"]
    C --> D["再次保留可训Attempt"]
    D --> E["检查训练组数量和奖励差异"]
```

整组没有可训成员或不满足组条件时，先为每个SID保留不含训练张量的占位，再释放原样本。Attempt执行Failure保持无分数，已完成评分的合法0分或1分在占位中保留；有效SID中的无监督分段只丢弃该分段，不释放其他分段仍持有的会话资源。

原生mini-swe及工具环境的独立解释器、静态Harness注册和CLI信号策略见 [插件说明](../../../../../plugins/mini_agent/README.md)。使用完整离线运行包时，不向题目Python安装SDK，不用控制环境的PYTHONPATH加载工具。最终维护依据仍是公开行为、真实CPU Trial与实际集群配方的结果。

## 同文本独立采样的后续验收

当前以 #2352 的单值文本 Trie 为边界；不同文本分支、严格来源、回滚选段和引用交接继续由公开测试覆盖。同 SID、同完整文本再次生成会显式拒绝，验证见 `test_repeated_full_text_is_rejected_without_overwriting_the_original` 与真实 HTTP 的 `test_http_same_full_text_conflict_is_explicit_and_preserves_the_first_sample`。

单轮成功的零token回复若与输入渲染在同一边界，只将终态元数据放在本轮新输入delta上；保留真实输入、版本和R3，不插入同键空value，不覆盖缓存节点。原无监督分段过滤、Teacher跳过及超时恢复校验继续生效；再次独立采样相同文本仍拒绝。

以下扩展验收移到独立存储 PR，保留实施前 `53cae1d5` 的测试与历史 RED/GREEN 作为证据，不把整套轨迹测试跳过：

- 同 SID 两次完整文本相同但 request_id 不同，均成功保存，各自的真实 token/logprob/版本/R3 可独立导出。原用例：`test_repeated_text_keeps_independent_generations_and_uses_latest_parent`。
- 同文本多版本可按 expected request IDs 精确读取较早采样；旧 partial API 的最近采样语义及共享引用释放仍保持。原用例：`test_legacy_exports_read_committed_request_graph_without_ambiguous_text_lookup`。
- 通过真实 HTTP 完成两次同文本独立采样和后续续接，不覆盖前一采样，不重放模型请求。原用例：`test_http_commits_distinct_generations_and_exports_the_observed_request_graph`。

显式续接较早的同文本请求、祖先存储布局与内存收益须另行设计和测量；不由本轮恢复 Trie 的冒烟结果推断其已受支持。
