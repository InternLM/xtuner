# Sandbox Trial 执行

`TrialAgentLoopConfig` 是生产入口；可复用的 `TrialConfig` 保存静态策略，`TrialContext` 携带本次 task、SID、模型设置、输出目录、预算与控制面句柄。实际执行进程调用 `cfg.build(ctx).run()`，不再单独传 task，也不把活跃 Trial 或客户端传过 Ray。

| 职责                      | 模块                                                                     |
| ------------------------- | ------------------------------------------------------------------------ |
| 训练Loop、准入及轨迹交接  | `xtuner.v1.rl.agent_loop.trial_agent_loop.trial_agent_loop`              |
| 协议分段汇总与格式门控    | `.protocol_segments`                                                     |
| 共同任务、资源与Trial契约 | `.trial.base`                                                            |
| 独立CPU任务与父端所有权   | `.trial.execution`                                                       |
| 默认线性Trial             | `.trial.sandbox_trial`                                                   |
| 平台契约、生命周期与I/O   | `.sandbox.types`、`.sandbox.runtime`、`.sandbox.jobs`、`.sandbox.client` |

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

## GLM 工具调用协议与审计

`TrialAgentLoopConfig`、`AgentInLocalhostLoopConfig` 和 `AgentInSandboxLoopConfig` 均通过 `glm_tool_protocol_mode: Literal["off", "audit", "mask"] = "off"` 控制学生侧工具检查。评测任务不启用检测。混训时只在目标任务开启导出。

- `"off"`（默认）关闭检测，不导出审计结果或上报工具指标。
- `"audit"` 按当轮工具声明检测并上报错误，保留原始训练标签。
- `"mask"` 在审计基础上将错误区间内仍有监督的标签设为 `-100`，同步更新 `train_meta.supervised_tokens`。GRPO 的 `token` 归约（含 `use_kl_loss` 和 `rollout_is`）和直接 Reverse KL OPD 的 KL 与 loss 均按剩余有效 token 计数。GRPO 的 `sample` 归约按同一 Trial 各分段在 rollout IS 前的剩余监督 token 总数归一化。

Trial 的 `export_session` 完成共享前缀去重和截断轮掩码后，只导出有监督的回复区间与当轮工具声明。默认 `mask_truncated_turns=True`，`length` 轮不导出 `ToolTurn`。要审计或屏蔽 `truncated_argument`，须显式设 `mask_truncated_turns=False`。

Localhost 和 Sandbox 开启检测后调用 `export_training_trace(..., include_tool_turns=True)`，Sandbox 超时恢复调用 `export_partial_training_trace(..., include_tool_turns=True)`。两者均通过 `mask_truncated_turns: bool = False`（默认关闭）控制是否掩码 `length` 轮：默认保留 `length` 轮监督并直接以 `truncated=True` 参与审计；显式设 `mask_truncated_turns=True` 时，`length` 轮标签掩码为 `-100` 且不导出 `ToolTurn`（与 Trial 语义一致）。

三个循环都在教师打分前调用 `agent_loop.py` 中的 `apply_glm_tool_protocol(...)`。审计区间采用原序列的左闭右开坐标，目标位置 `j` 对齐预测行 `j-1`。恢复时按工具掩码前的监督量判断轨迹完整性，避免将全被屏蔽的轨迹误报为 `TRACE_INCOMPLETE`。三个循环均跳过零监督分段的教师打分。Localhost 和 Sandbox 在任务校验和组级打分前剔除失败及零监督样本，释放没有留存分段的会话。Sandbox 按留存会话数检查 `min_valid_attempts`。

若 Localhost 或 Sandbox 组内没有可训练样本，且至少一条已完成样本的监督量为零，整组返回 `Status.FILTERED` 并记录 `filter_reason="no_supervised_tokens"`，由上层回收整组资源。只有全部执行失败时才保留 `Status.FAILED`。

### 训练指标

`response/tool_protocol/*` 只统计最终留存的训练分段，按批次汇总工具掩码前的监督位数 `audited_tokens`、学生错误位数 `student_error_tokens`、分原因计数 `error_tokens/<reason>` 和实际新增屏蔽位数 `masked_error_tokens`。两个比例 `student_error_ratio` 和 `masked_error_ratio` 均以 `audited_tokens` 为分母。

从 `"audit"` 切换到 `"mask"` 后，混合组中被剔除的零监督样本和整组被过滤的样本都不计入 `response/tool_protocol/*`，可能使 `student_error_ratio` 降低。判断错误率变化时，请同时查看 `async/filtered_samples`，结合 Trial 的 `admission(reason="no_supervised_tokens")` 或 Localhost、Sandbox 的 `filter_reason` 区分过滤原因。

### OPD 教师审计

设置 `DistillationLossConfig(tool_protocol_mode="audit", ...)`（默认 `"off"`），并在至少一个训练任务上将 `glm_tool_protocol_mode` 设为 `"audit"` 或 `"mask"`。仅支持纯直接 Reverse KL、`top_k >= 2`、无任务策略梯度或额外 KL 的配方。需确保师生共用词表和控制符 ID。

OPD 审计不改变损失和梯度。`distillation/reduced_tool_*` 跨 mini-batch 累加监督位计数，其余损失标量仍报告均值。禁止闭合的位置上，若教师唯一最高概率的 token 为 `</tool_call>`，则计为教师错误。联用 `glm_tool_protocol_mode="mask"` 和 `tool_protocol_mode="audit"` 时，学生错误位已被屏蔽，`distillation/reduced_tool_student_error_tokens` 恒为 0，`distillation/reduced_tool_audited_tokens` 统计屏蔽后剩余的审计监督位，教师闭合审计也仅覆盖这些位置。

### 检测规则

检测器按独立 GLM 控制符逐块扫描，跳过思考区间，允许调用前后和调用之间出现正文。空工具名按结构错误处理，未声明的非空名称跳过。非截断轮末按完整名称检查未闭合调用，教师闭合判断只使用当前预测位置之前的前缀。已声明工具即使重名或使用条件 schema，仍检查结构、截断参数、重复字段及无变化编辑；仅对可确定顶层必填约束的声明检查缺参和禁止闭合，并保留对带默认值字段的豁免。

同一次调用内，按原始 token 比较同一键的值。若值全部相同，保留首对，仅标记后续参数对（`duplicate_identical_value`）。若当轮声明能确定该键为顶层必填键且值有冲突（如首空次非空、先填后清空或 `A → B → A`），则将该键全部参数对（含首对）标为 `duplicate_conflicting_value`。开启屏蔽后，每对从 `<arg_key>` 到 `</arg_value>` 的 token 均不参与监督，避免重复键按序序列化为 JSON 后仅末值生效，导致 GRPO 将执行结果归给已被覆盖的值。若还缺其他必填键，优先将整块标为 `missing_required`。不同调用独立判断。

可选键、带默认值的键以及重名工具或条件 schema 下无法确定为必填的键，异值重复不扩大屏蔽范围。保留原有兜底规则，`Write.content` 或 `Edit.old_string` 恰好出现两对、首值非空白且次值为空 token 序列时，仅将第二对标为 `duplicate_empty_value`。

## Qwen3.5 工具协议审计、在线剥离与轨迹门控

与上文 `GLMToolDetector`（`glm_tool_protocol_mode`）完全正交，Qwen3.5 XML 工具协议由在线审计/剥离、离线导出与轨迹奖励门控三层协同完成，所有开关默认关闭以保证非目标任务零开销。

- **在线审计与剥离**：`RolloutConfig` / `SessionServer` 通过 `tool_protocol_enforcement: Literal["off", "audit", "enforce"] = "off"` 与 `tool_protocol_family: Literal["none", "glm", "qwen3_5"] = "none"` 驱动 `ToolProtocolEnforcer` 与 `Qwen35XmlToolDetector`（位于 `xtuner/v1/rl/qwen35_tool_protocol.py`，由 `tool_protocol.py` 重导出）。检测器以专用控制 token ID 锚定 `<think>` / `<tool_call>` 外框并维护 UTF-8 字符↔token 映射，生成 `TurnProtocolAudit` 与 4 类 `ProtocolTokenClass`（`CONTENT=0`、`VALID_PROTO=1`、`MALFORMED_PROTO=2`、`VALID_PROTO_BOUNDARY=3`）。`"off"` 零构造开销；`"audit"` 支持流式与非流式，仅落盘 `TurnNode.protocol_audit` 不改响应；`"enforce"` 仅对受管轨迹请求（`trace_enabled=True`）要求非流式（`stream=True` 直接返回 HTTP 400，无 `session_id` 旁路请求保持透传），畸形轮仍正常 `commit_turn` 并完成 `trace_committed` 结算，在非流式出口以 HTTP 200 剥离畸形工具调用（改写为 `stop`/`end_turn`）并附加 `X-XTuner-Protocol-Violation` 响应头，对 `plugins/mini_agent` 保持零耦合。
- **导出与截断协同**：`ExportPipeline` 仅在存在协议审计时输出 `protocol_*` 字段、扫描全量观测节点（含被回滚丢弃叶、去重共享祖先）的会话级 `SessionProtocolSummary`（`session_audited_turns` / `session_malformed_turns` / `session_protocol_violations` 及 3 项早警轮数），以及未移位 `proto_token_class`。开启 `mask_truncated_turns_skip_malformed=True` 时，正常 `length` 轮仍掩码为 `-100`（计入 `truncated_masked_tokens`），而畸形 `length` 轮保留标签与 `proto_token_class` 监督（计入 `supervised_tokens`），I7 四项账本守恒不变。
- **轨迹奖励门控与训练交接**：`TrialAgentLoopConfig` 提供 `tool_protocol_family`、`mask_truncated_turns_skip_malformed`、`tool_protocol_reward_gate: Literal["off", "hard_zero"] = "off"`、`tool_protocol_malformed_reward`（默认 `0.0`）与 `tool_protocol_gate_include_rolled_back`（默认 `True`）。训练模式在 `materialize_training_segments` 中委托无状态子模块 `.protocol_segments` 优先复用在线审计（未开在线审计时可按 `tool_turns` 离线复核），按 `k_mal`（开启 `include_rolled_back` 时取链级与会话级畸形轮数较大值）执行 `"hard_zero"` 奖励门控，并落盘 `RolloutState.proto_token_class`、`proto_is_clean_traj` 与 14 键 `extra_fields["tool_protocol"]`；评测模式保持原始成绩不施加门控。训练侧 4 类优势调制与免 Ref Huber 下界见 [Trainer README](../../trainer/README.md)；公开回归见 `tests/rl/test_tool_protocol_qwen35.py` 与 `tests/rl/test_tool_protocol_export_and_gate.py`。

## 推理复读检测与局部屏蔽

在目标训练任务的 `AgentLoopConfig` 子类上设置 `reasoning_repetition`。默认 `None`，关闭检测。共卡、非共卡训练均在 `BaseRLTrainer` 完成批次校验后、打包前处理，按 `task_name` 选择配置。无需工具声明，可用于单轮文本和多轮工具任务。评测和 `debug_train` 回放不重新检测。

配置检测时必须指定 `words`，可传非空词表或 `"all"`。省略 `words`、传 `None` 或空词表都会触发配置校验错误。建议先用默认的 `audit` 模式统计 Student 复读，保留原始标签。

```python
from xtuner.v1.rl.repetition import ReasoningRepetitionConfig

loop_cfg.reasoning_repetition = ReasoningRepetitionConfig(mode="audit", min_count=8, words="all")
```

确认词表后，可将目标任务切换为 `mask`。其他任务可以继续审计或关闭检测。无需修改 Loss 配置。

```python
loop_cfg.reasoning_repetition = ReasoningRepetitionConfig(mode="mask", min_count=8, words=("hmm", "maybe"))
```

- 使用独立的 `<think>`、`</think>` 控制符和原始 `response_ids`。在连续有效标签内定位推理，遇到工具块、推理结束或忽略位停止。截断回复缺少 `</think>` 时，允许 `<think>` 与有效回复之间有纯空白 Token，如 Qwen3.5 的 `<think>\n`。已被整轮忽略的截断回复不会重新参与监督。
- 按完整单词匹配，可跨多个 Token，忽略大小写，允许词间空白和常见中英文标点。检测会从原序列核对左右词界。若过期掩码切掉 `understand` 的 `under`，剩下的 `stand` 不计入随后连续的 `stand`。已有 `-100` 两侧独立计数。
- `Hmm. Hmm. … Hmm. Next` 达到阈值时，从首词后的句点起到最后一个 `Hmm` 为止写入 `-100`，保留最后的 `. Next`、闭合符和后续工具。未达到阈值时全保留。
- `mask` 调用 `RolloutState.apply_response_mask`，更新 `train_meta.supervised_tokens`，依赖有效标签的 RL 和 OPD 归一化同步变化。首个有效标签不移动，原序列、采样概率、奖励和 Teacher 后缀坐标保留。此操作也会移除重复位上可能有益的纠错监督，不节省已消耗的生成预算。

| `ReasoningRepetitionConfig` 参数      | 行为示例，连续至少 8 次                                                                                               |
| ------------------------------------- | --------------------------------------------------------------------------------------------------------------------- |
| `words=("hmm", "maybe"), mode="mask"` | `Maybe, MAYBE. maybe! Maybe… maybe, maybe, maybe, maybe. Next` 保留首个 `Maybe` 和末尾的 `. Next`。两个词各自连续计数 |
| `words="all", mode="audit"`           | 统计任意同词连续重复，`嗯，嗯，…` 也能命中。单字母、代码变量和数据表中的同值也可能命中，建议先审计                    |
| 任意扩展词表                          | `Wait Okay Wait Okay …`、`123 123 …`、无分隔的 `嗯嗯嗯…` 和短语循环不计入                                             |

单词按连续 Unicode 字母及词边界匹配，不进行中文分词。只使用原始 Token 的解码结果定位。首词或末词与其后标点共享 Token、词首与前文非空白内容共享 Token、局部解码不一致等无法安全对齐的候选跳过。启用检测后需逐段解码和匹配。

`response/repetition/*` 按批次汇总已启用任务的分段数 `segments`、回复无法对齐的分段数 `skipped_segments`、连续重复区间数 `runs`、候选和实际屏蔽 Token 数 `candidate_tokens`、`masked_tokens`。候选 Token 包含词间标点。`audit` 只计候选，实际屏蔽数为零。训练轨迹不额外保存逐样本统计。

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

实际分配与准入标价是两件事：

- **分配**：每个样本先按 `TaskInput.resources` 的单题声明解析，缺省字段回退配方 `default_resources`。异构数据集里 1C/2G 与 4C/8G 的题各自按自身声明启动沙盒，准备脚本不得无故强覆写。
- **准入**：`TrialConfig.admission_unit_cost=(CPU, GiB, boxes)` 只给 `AdaptiveConcurrencyGate` 提供单次 Attempt 的预估标价，不代表实际规格。异构多规格任务应由各自的 `TrialConfig` 子类给出合理预估均值（可高于或低于个题峰值），扎堆超额时由 429 同波减半与冷却兜底；评测等固定并发场景可置 `None` 关闭闸门。

改成分箱，只需增加资源并改评分引用；同一个镜像也会取得独立 ID 与实例凭据。solver 的快照读回、SHA 校验、GET 404 完成后，才首次创建 judge：

```python
data = row["extra_info"]["task"]["data"]
data["sandboxes"]["judge"] = {"image": "same-digest", "release": "after_last_use"}
data["verify"]["sandbox"] = "judge"
# input/b 与 input/c 消费相同原始 bytes；judge 不借用 solver 的 WORKSPACE。
task = TaskInput.from_dict(row["extra_info"]["task"])
result = await cfg.build(ctx).run()  # ctx.task=task；示例配置见测试。
```

如果要把 DinD 中数据库服务的状态交给独立 judge，可在同一个 `data` 中声明导出命令与跨箱产物：

```python
data["run_agent"]["collect"] = [{"service": "db", "command": "pg_dump app > /tmp/app.sql", "timeout_sec": 120}]
data["run_agent"]["artifacts"] = [{"service": "db", "source": "/tmp/app.sql", "dest": "/audit/app.sql", "kind": "auto"}]
```

Agent 的 `outputs` 绑定完成后，按声明顺序运行 `collect`（每条默认 60 秒），再读取 `artifacts`，最后按原策略释放 solver。judge 准备好后先还原，再执行评分命令。OpenSandbox 支持 `file`（默认）、`dir` 和自动探测类型的 `auto`。源与目标须为非根绝对路径。目录还原会清空目标目录中的旧条目。仅当源缺失且显式设置 `optional=True` 时才跳过，采集失败或暂存文件丢失均结束本次尝试。

五个业务原语均异步，预期执行错误返回 `Failure`；调用方立即结束本次业务流程，由父 `run()` 完成根清理。内部不一致继续抛出，不把失败转成 0 分。

| 原语                                                                              | 参数与成功返回                                                                                            |
| --------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------- |
| `acquire(name, *, image, ports=(), resources=None, network_policy=None)`          | `ResourceHandle`；同名规格必须一致，已释放名称不可重开；未用定义零创建                                    |
| `prepare(resource, *, workspace, public_bundle=None, setup=None, services={})`    | `PreparedWorkspace`；本箱工作区，public_bundle 需要 setup                                                 |
| `start_service(resource, *, command, port, ready, services={}, workspace=None)`   | ready 后的 URL；服务可与 Agent/评分共享或独占沙盒，并保持到评分结束                                       |
| `run_agent(workspace, instruction, *, outputs=(), settle_on_timeout=False)`       | `AgentResult(report, artifacts)`；先停工具、结算模型，再快照相对路径；空文件合法，缺文件失败              |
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

例子使用 [公开 HTTP 行为测试](../../../../../tests/rl/test_sandbox_runtime_v3.py) 与 [平台夹具](../../../../../tests/rl/named_sandbox_http_fixture.py)，无需外部设计仓或数学数据。自定义流程含在线 Agent 时，必须继续使用 `run_agent` 的工具停止/模型结算屏障，并保留真实报告。创建预算 `Budgets.create_rpc` 只管原创建交接，`ready=None` 默认沿用 attempt；配置 ready 可独立限制就绪。最终异常优先级与隔离判定见下文。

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
- 结果归并区分原执行异常、执行等待者取消、模型结算异常和模型等待者取消。仅在已记录总超时或外层中断时忽略原work的预期取消；其他真实异常按原顺序保留。公开`execute_trial`行为见`test_attempt_execution.py`，包括实际HTTP退休顺序、排队超时、重复取消、自行取消及同时失败；不只测试私有归并函数。
- `SandboxRuntimeConfig` 只描述平台连接、命令能力、卷/镜像源与 `HarnessSpec.install`。`reap_descendants`（默认 `True`）随 `WorkerRequest` 下发，决定 Harness 以状态码 0 退出后是否收干净整棵进程树；常驻服务题显式设 `False`，Verifier 前保留 `setsid`/`nohup` 守护进程，非零退出、超时/空闲超时、关桥确认前取消或 Bridge 崩溃仍完整收割全部后代。OpenSandbox 和 env-gateway 均支持窄 I/O；`command_mode="native"` 显式启用 OpenSandbox 命令 ID，不依赖 PID/rc 文件，失败后不切回另一种启动方式。默认 detached 路径复用 #2333 的独立有界观测。
- `SandboxRuntimeConfig.pkg_mirror` 的脚本以 base64 经 stdin 注入目标容器的 `sh -s`，不落临时脚本：DinD 内层 `/tmp` 常是 tmpfs，`docker cp` 落盘对随后的 `docker compose exec` 不可见；单盒、HBox 与 Compose 目标容器共用同一条命令，`env` 挂在 `sh -s` 本身；缺 `base64` 时显式失败而非空流静默 rc=0。容器内文件上传/下载（`ArchiveInstall`、verify bundle、目录产物）统一经 `docker exec` 流式传输，穿透内层 tmpfs `/tmp`，不再受 `docker cp` 只写 overlayfs 的限制。
- OpenSandbox明确创建429仍返回`RESOURCE_RATE_LIMITED`、无分数并沿用占槽退避，保留至多2048字符的服务端响应正文用于区分配额或限流原因；不重放创建、不把它误报为未知创建。正文缺失的历史429保留原因未知，不能用后来的配额快照反推具体维度。
- HBox直连接口使用`backend="opensandbox"`、`platform="hbox"`、`command_mode="native"`，endpoint为`https://h.pjlab.org.cn/brainbox`。平台适配只在XTuner客户端内完成，不修改OpenSandbox SDK：控制面附加项目查询参数，代理面使用服务端SAT且不附加project，状态由`status.state`归一化；资源使用`resources`、TTL转为`lifecycleMinutes`。默认`platform="dbox"`保留原连接行为。真实HBox已验证文件往返、原生命令非零退出与日志、SWE私有评分和删除。
- HBox返回的裸`PodIP:port`业务地址使用HTTP，不继承控制面的HTTPS；显式协议、带路径的代理地址和DBox行为保留。真实Gym双沙箱复现确认仅改scheme即可使原setup成功；公开地址契约见`test_service_endpoint.py`。
- **HBox 与 DBox 只读挂载**：`MountInstall` 经 `collect_create_volumes` 转成一个只读 `SandboxVolume`，两个平台写法与路径约束不同：

| 平台 | `MountInstall` / `SandboxVolume` 写法                                        | 路径约束                                                                         |
| ---- | ---------------------------------------------------------------------------- | -------------------------------------------------------------------------------- |
| DBox | `source="@project"`/`"@shared"`/`"@user"`，可加 `sub_path="..."`             | AFS 相对路径；`subPath` 随请求体下发                                             |
| HBox | `source="gpfs://gpfs1/<path>"` 或 `"gpfs://gpfs2/<path>"`，`sub_path` 可留空 | 仅 GPFS 真实规范路径；客户端把 `sub_path` 拼进 `host.path`，请求体不含 `subPath` |

- HBox 不识别 `@project` 和裸本地路径；本地 GPFS 目录要先映射成 `gpfs://gpfs1|gpfs2/...` 并 `resolve()` 掉中间 symlink，否则服务端 `mkdir` 报 `file exists` 导致创建失败。
- `sub_path` 不得为绝对路径或包含 `..`；HBox 会静默忽略 `subPath` 并挂载整个父目录，因此拼接进 `host.path` 是唯一可靠写法。两平台的卷都只读，`check_path` 在容器内用 `test -e` 探测挂载是否生效。
- 时间参数统一为秒数。父端拥有 Attempt 总超时；阶段拥有者用一次外层超时覆盖启动、轮询与收集。创建交接和全部并发删除共用一次 cleanup 预算，连接关闭另限 2 秒。记录未确认删除的 ID 与未拿到 ID 的创建操作，平台 TTL 提供最终回收。
- `Budgets.model_request` 控制 worker 单次模型 HTTP 的总等待，包含换权期间的准入等待和后端生成；未指定时沿用 `request`。长训练批次应覆盖这两个服务端预算之和，平台命令、文件和状态 RPC 继续使用 `request`。公开真实 worker/Bridge/SessionServer 回归见 `test_model_pause_budget.py`。
- **跨权重更新停顿的预算 Sizing**：启用 `cross_weight_update_rollout` 时，训练期间推理引擎整体暂停（如 MOPD 双 Teacher 单步训练可达 40–60 分钟），而 `model_request`、`agent`、`attempt`、`sandbox_ttl` 仍在计时。配置 `Budgets` 必须把跨步训练间隔算进去：`model_request >= cross_weight_update_rollout.wait_timeout`（避免停顿期间客户端流式空闲超时被误判为 `MODEL_REQUEST_FAILED`）；`agent`/`attempt`/`sandbox_ttl` 覆盖「推理 + 停顿 + 验分」；单题 `agent.timeout_sec` 只向上抬高 agent 下限，不得压低全局 `Budgets.agent` 的停顿底线。
- **从日志判断超时预算是否不合理**（`observability/`、`attempts.jsonl`、训练日志）：停顿窗口前后集中出现 `MODEL_REQUEST_FAILED`（ReadTimeout/超时）说明 `model_request` 小于 `wait_timeout` 或流式空闲超时偏小；训练恢复前后大量 `AGENT_TIMEOUT` 且远未到 `max_turns` 说明 `agent`/`attempt` 未覆盖跨步停顿；长轨迹尾部或验分前出现 `SANDBOX_TERMINATED`/沙盒 `404` 提前消失说明 `sandbox_ttl` 短于实际 attempt 生命周期；频繁 `VERIFIER_TIMEOUT`/`JOB_TIMEOUT` 时检查 `attempt` 减去 `agent` 后留给 verify 的窗口是否不足，或 `command` 是否偏小杀掉了合法长编译/训练命令。结合超时/失败轨迹占比与 `queue_wait`，再判断是单纯放大预算还是需同步优化并发/推理速度。
- 平台 RPC 的外层总预算是唯一取消期限，HTTP 库默认读超时不能提前截断文件上传等调用；原生状态轮询保留短预算，一次性终态日志读取使用调用方请求预算。真实 HTTP 回归见 `test_platform_rpc_and_native_logs_use_requested_deadline`。
- `run_agent` 成功返回前停止工具、调用 `TrialContext.finish_session()` 并快照产物，之后才投放验证器。模型结算接口由会话组件提供；缺失或未结算会阻止判分，不能用空实现绕过。
- 门控服务校验真实 token、logprob、权重版本和 MoE 路由后，通过 `SessionForest` 2-RPC（`prepare_turn` + `commit_turn`）追加不可变 `TurnNode` 事实节点（按单调 `seq` 与 `parent_seq` 建链，记录本轮增量 token/logprob、结构化 messages/tools/finish_reason 与可选协议审计摘要）。`RolloutTraceStore.export_session(sid, observed_request_ids)` 经 `ExportPipeline` 四阶段（Assemble → Pick → Postprocess → Account）枚举已观测叶路径并物化，共享祖先只监督一次；`enable_last_assistant_rollback` 默认关闭，开启时复用 #2327 的唯一替换判定。保留分支默认不追加格式掩码，可设 `glm_tool_protocol_mode="mask"` 屏蔽学生侧工具调用错误。`mask_truncated_turns` 默认开启，将 `finish_reason == "length"` 的单轮标签掩码为 `-100`（不改写终态 `finish_reason`，早期正常轮仍保留监督；0 监督叶在 Teacher 打分与训练准入前丢弃；依赖截断叶施加惩罚的场景如 `OverlongRLOO` 可显式传 `False`；也可配合 `mask_truncated_turns_skip_malformed=True` 保留畸形截断轮监督），并记入四项账本 `observed_generated_tokens = supervised_tokens + rollback_dropped_tokens + unpromoted_ancestor_tokens + truncated_masked_tokens`。
- Agent未显式请求`return_token_ids=True`时，响应清理同时剥离内部采集的`prompt_token_ids`与输出token IDs，避免原生Agent保存多轮响应时放大轨迹文件。清理在真实字段写入Store之后进行；显式请求仍保留。PR #2353及真实OpenAI/Anthropic HTTP回归见`test_session_response_payload.py`。
- 训练 driver 在构建模型前持有共享 TraceStore；已交接的 MoE ObjectRef 通过引用计数存活。`export_session` 与按结构化 messages 匹配的 `export_training_trace` 共用同一物化内核。相同 SID、相同完整文本的独立采样作为独立兄弟节点共存，原采样不覆盖，不自动重放；重复 `request_id` 显式拒写。
- `TrialAgentLoopConfig` 接入既有 AgentLoopManager。配置声明 Trial、模型地址、序列上限和阶段时长；正式实验显式选择 `dispatch_mode="ray_task"`。失败结果不赋 0 分，pack 超长在导出边界拒绝；上下文触顶和末轮 `length` 传给既有 OverlongRLOO。
- 每次 Attempt 结算后永久退休模型 SID，当前要求异步生产策略 `tail_batch_trigger_size=-1`；共卡与非共卡任务配置均在启动前拒绝 expired rerollout，避免复用旧 SID 或把叶分支误算为独立采样。
- EnvGateway 的 `env.url` 仅作命令/文件控制面使用；没有声明的业务端口映射时，服务端点解析明确报错。需要跨容器服务的任务使用 OpenSandbox。
- SessionServer 按请求模板构造真实 token，校验后写入本轮 delta/response；`SessionForest` 以 `parent_seq` 保留真实路径。导出时 None 表示选择服务端已提交请求，空列表表示没有观测；显式观测必须覆盖路径上的全部请求来源，不能由节点 ID 补齐。正常观测缺失返回 `TRACE_INCOMPLETE`，已提交节点丢失 provenance、混合 R3 或错误的 prompt 首节点则抛出异常，避免持续补采掩盖框架错误。
- 分支 RolloutState 先接管共享引用，再释放 Store 会话。组过滤按独立 session 计数，默认至少 2 次有效 Attempt 且奖励有变化；多个叶分支不会增加独立尝试数量。
- 训练中的 SIGINT/SIGTERM 只取消主任务一次，等原 CPU Trial 完成异步收尾，再关闭 RolloutController 的后端、SessionServer 与代理路由，最后断开 Ray；重复信号不会跳过清理。训练异常优先保留，独立关闭失败仍对外报错。

宿主新入口需将 `<XTuner>/plugins` 加入 `PYTHONPATH`。实际执行与资源管理、模型结算、TITO 导出、采样训练分别保持独立边界，以便检查每一步的完成证据。

## 单次尝试失败与持续生产

`TrialAgentLoopConfig.fail_fast` 默认关闭，通过 `TrialContext` 传到本地和 Ray Trial。关闭时，意外做题、轨迹导出或转换异常记录原堆栈和 SID，完成必要收尾后返回单次 Failure。开启时，完成同样的收尾并抛出原异常。明确的业务 Failure 保留原失败码。旧 `SandboxTrialConfig.fail_fast_on_worker_crash=True` 仅在已确认 worker 崩溃处停训，不扩大到评分、清理或转换异常。

意外清理异常只有在原本地工作已结束、且每次登记的创建操作都有明确拒绝、确认删除或独立沙箱的有效 TTL 依据时，才可降级为 `TRIAL_CLEANUP_EXCEPTION`。日志保留原执行结果，父端仍须结算模型会话，Loop 仍须释放 Store。模型结算或训练引用去向无法确认时两种模式均抛错。重复取消等待原清理结束，与未解决的清理故障一并传播。

Runtime 的重复或并发退出共享同一个关闭任务，每位等待者保留自己的取消。每个资源独立收回原创建，再按远端 ID 认领一次删除，共用绝对截止时间；A 已 ready 时不等待慢 B。资源去向统一记录为 `REJECTED / UNKNOWN / DELETED / TTL / UNCONTAINED`。有效 TTL 使用 adapter 实际下发的正整秒或向上取整的正分钟。已知 ID 既无删除确认又无有效 TTL，以及 Job 或 client 关闭未确认时，两种模式均抛错。client 关闭有独立 2 秒时限。

显式 `release(name)` 与根清理共用原创建、按远端 ID 登记的删除任务和确认回执；等待者取消不会中断释放，已确认删除不重发 DELETE。`cleanup.json.released_resources` 保留每个具名资源的显式或关闭释放来源。`require_clean_exit=True` 时，已隔离但清理超时、仅有 TTL 或缺失清理报告会返回 `SANDBOX_CLEANUP_UNCONFIRMED`，不能放行原分；无法证明隔离或本地关闭未确认仍须抛错。已隔离的意外异常继续按 `ctx.fail_fast` 裁决。

评测沿用每 SID 一条结果。

## 维护接缝与验证

| 模块                                                                      | 成功保证 / 预期失败                                                                                                                                                                                                                                                                                                                                                  | 所有权、取消与公开测试                                                                                                                                                                                                                    |
| ------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `admission.py` / `TrialConfig.build_admission_gate`                       | 默认关闭；显式 `admission_unit_cost=(CPU, GiB, boxes)` 或 `"passive"` 才启用。水位额度不能重复花，180秒旧预留仅在新合法水位上对账；配额充足时新水位按倍增爬坡（首步32，0→160 约 4 个 20s tick），创建429同波减半一次、冷却40秒且冷却期内不涨额度；减半后记录 `ssthresh`，恢复按每 tick `+8` 线性爬坡，避免冷却结束一跳回峰值。标价只用于闸门记账，不改变实际沙盒规格 | 单Loop持有闸门，多个CPU Loop actor禁止共用此策略。排队先于Attempt预算；取消归还槽，原Trial/Store收尾与占槽退避照旧。`test_adaptive_sandbox_concurrency.py`                                                                                |
| `trial/execution.py`                                                      | 一次派发原 Trial；总期限到达只请求取消，不直接确认 ATTEMPT_TIMEOUT                                                                                                                                                                                                                                                                                                   | `execute_trial` 等原 Trial 和模型会话结清，Ray 先收远端再结算模型；原远端错误、调用方取消均保留。`test_attempt_execution.py`、`test_attempt_ray.py`                                                                                       |
| [`trial/base.py`](trial/base.py) / [`sandbox/types.py`](sandbox/types.py) | TaskInput 与声明式 JSON；GradeEvidence 带输入 SHA                                                                                                                                                                                                                                                                                                                    | [序列化、布局与文件交接测试](../../../../../tests/rl/test_sandbox_runtime_v3.py)                                                                                                                                                          |
| [`trial/sandbox_trial.py`](trial/sandbox_trial.py)                        | 首次使用、服务放置、快照绑定与最后使用释放                                                                                                                                                                                                                                                                                                                           | 同箱、分箱、动态 build/run_task 走公开 cfg.build(ctx).run()                                                                                                                                                                               |
| `sandbox/client.py`                                                       | 外部 JSON/形状错误返回 SANDBOX_RESPONSE_INVALID；创建429返回 RESOURCE_RATE_LIMITED；未知状态不当作 Failed；失败终态在 detail 仅保留平台 reason/message/error 或 metadata.failureReason（截断 500 字符）                                                                                                                                                              | 只解释平台，创建/清理由 Runtime 登记；`test_sandbox_runtime_v3.py` 的 readiness、创建、删除与控制面用例                                                                                                                                   |
| `sandbox/jobs.py`                                                         | 一次启动，保留原回执与已知 rc；日志和产物失败不抹去 rc；坏 PID 返回 Failure                                                                                                                                                                                                                                                                                          | 只拥有单命令，不持有 Runtime/Controller/Store。取消仍等待原 ID，中断后确认终态；Runtime 的 late ID、重复取消、部分产物和真实 shell 用例                                                                                                   |
| [`sandbox/runtime.py`](sandbox/runtime.py)                                | 资源与作业所有权、显式释放与根清理；宿主只按自己的计时器报 AGENT_TIMEOUT；已启动 worker 的 fatal 与宿主取消分别保留；默认确认工具停止（显式 `reap_descendants=False` 且零退出无异常时按约定保留常驻服务）并完成模型结算才投放私有验证器                                                                                                                              | 持有原 Job、资源和服务政策，cleanup 独立；[生命周期与失败矩阵](../../../../../tests/rl/test_sandbox_rollout_error_handling.py)、`test_sandbox_cleanup_protocol.py`、`test_session_finish_integration.py` 与 Runtime 服务 OOM/临时503 用例 |
| `trial_agent_loop.py` / `trial/base.py`                                   | observed_request_ids 的 None 表示服务端顺序，空列表不等价；Store 导出 list 即证实 SID 存在，转换失败也必须收到点名释放回执                                                                                                                                                                                                                                           | 转换器持有半成品，Loop 接管完整分段直到交付，异常则回收；父端持有模型结算。`test_sample_ownership.py`、`test_sandbox_rollout_error_handling.py`、`test_sandbox_agent_loop_v3.py`、`test_timeout_eval_loop.py`                             |
| `observation.py`                                                          | 消费规范 Job/worker 事实，rc 与产物即时保留，不重新执行或裁决评分                                                                                                                                                                                                                                                                                                    | 可选 metadata 降级不影响核心报告；`test_rollout_observability.py` 和 Runtime 部分产物用例                                                                                                                                                 |

平台字段变化主要修改 client；服务联动政策修改 Runtime；新增命令后端在构造处选择一次，Runtime 不读取实现私有字段。导入检查识别相对路径和重导出；动态构造和真实执行仍由行为测试保证。

## 主要步骤与特殊处理的归属

主流程只编排实际步骤；原生启动、只读恢复、协议及所有权由下列工具承担。原失败分类和评分政策保持不变。

| 边界       | 工具与不变量                                                                                                                                                                                                                         |
| ---------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| 执行       | `trial.execution.execute_trial`串起start/wait/settle/resolve；`run_trial`直接声明独立CPU Ray任务；队列与执行共用一次总预算                                                                                                           |
| 取消       | `cancel_trial`请求原执行停止；`finish_owned`分别返回原结果/异常和延后的调用方取消；Ray先清理Trial再退休路由，local并发结算以解除在途等待                                                                                             |
| 资源       | `cleanup_sandbox_runtime` 并发逐资源 `cleanup_sandbox_resource`，共享绝对期限；晚到 ID 仍交接，按 ID 只认领一次删除。`find_error_sandbox_cleanup` 与 `resolve_result_sandbox_runtime` 裁决释放回执，`_report_cleanup` 保留结构化证据 |
| 材料       | `resolve_command`先校验所有引用，`stage_command_materials`再上传；私有评分屏障仍由Trial显式持有，不增加副作用重试                                                                                                                    |
| worker部署 | `_capture_tool_environment`在部署SDK前选择题目环境，`_prepare_worker_files`部署离线解释器、私有凭据和请求；绝对解释器加`-I`启动                                                                                                      |
| 平台       | client中的create/event/status解码各自处理外部报文；短状态读取与完整RPC/日志预算分开，409/503不等于容器已终止                                                                                                                         |
| Job        | Native/Detached各自拥有原命令；wait要求真实rc，stop要求实际停止。两者共享client读取与observe_process，保留不同的完成条件                                                                                                             |
| 轨迹       | `materialize_training_segments`先接管真实R3引用；`apply_trial_failure`不赋分；Store释放与通用discard保持原所有权工具                                                                                                                 |
| 准入       | `_retain_trainable_trials`在可选Judger前及后处理后过滤成员，`_filter_training_group`只检查独立SID数量及奖励差异；整组丢弃集中构造占位并释放引用                                                                                      |
| 观测       | `decode_worker_observation`只校验可选metadata；span/context在finally恢复，诊断写失败不改写业务成绩                                                                                                                                   |

```mermaid
flowchart LR
    A["generate_sample"] --> B["execute_trial：一次预算与收尾"]
    B --> C["local / 独立CPU run_trial"]
    C --> D["Trial：服务、workspace、Agent"]
    D --> E["工具停止、模型结算"]
    E --> F["私有评分"]
    F --> G["真实轨迹交接、按SID准入"]
```

原生图片轨迹保留后端实际 token；训练回放同时校验 image token 总数及每张图连续 span 的长度与 HF grid 推导的占位数一致，总数相同但逐图错位也必须拒绝。公开回归见 `tests/rl/test_session_server_multimodal.py`。

SessionServer 按 Step-Down 六阶段线性编排转发与结算；`on_response` 在真实模板、token/logprob、R3 及可选工具协议审计完成后单次 `commit_turn` 写入 `SessionForest`（已退役或废弃会话静默丢弃迟到写入时保持 HTTP 200 并将观测 `trace_committed` 置 `False`）。`export_session` 在 Assemble 阶段校验观测完备性与租约溯源并确定原始叶子，在 Pick 阶段应用回滚剪枝，再与 `export_training_trace` 共用 `ExportPipeline` 单链物化内核；共享监督按实际节点去重，借用同一请求的 prompt 不会误屏蔽其另一个分支上的独有 response。客户端断流仍排空上游，有 trace 时提交前不发送 DONE；不把 HTTP 完成当作后端已停止。

`TrialAgentLoop.generate_sample`总是返回非空`list[RolloutState]`：训练成功返回全部TITO分段，业务失败返回`[failed_state]`并保留原始Failure与无分数状态。分段共享SID和Attempt评分，不再通过`extra_fields`携带隐藏的分段列表。评测模式返回单个轻量结果，每个SID只记录一次真实执行成绩。

SID由调用方分配：训练Sampler为每个新Attempt分配UUID整数，确定性模式继续使用rollout_id；复用ReplayBuffer中的尝试时保留原SID。评测入口主动分配UUID。Sandbox入口在等待并发槽、解码任务和执行之前要求非空SID，缺失时抛出`ValueError("TrialAgentLoop requires session_id")`。观测开启或关闭都不生成身份；已有SID（包括0）及全部TITO分段保持一致。其他Loop仍可使用全局RolloutState的可选SID字段。

单次生成保持两个含义稳定的结果：`execution_outcome`记录执行事实，`training_result`只表示完整分段列表或Failure。生成入口按执行、`_export_trace_session` 导出、`_build_rollout_states` 统计与转换的顺序编排。每次调用单独保存 Store 已证实 SID 存在的事实，导出函数随后抛错、转换失败或 pack 拒绝也必须收到该 SID 的释放回执。纯转换函数在挂接共享R3及校验前登记每个新分段，构造异常时回收已完成与正在校验的分段。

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

`TrialAgentLoopConfig.mode`在构建时选择`train`（默认）或`eval`。两者共用执行、路由退休、请求排空及Store释放；评测在转换入口直接保留Trial的score和terminal，不调用训练导出，不持有训练字段或R3，不受训练pack、监督token及组准入影响。评测组在Teacher之前跳过训练处理，展平后直接交接；合法0分保持完成，Failure仍无分数。mini_crg评测入口复制配置并设置`mode="eval"`、`train_on_timeout=False`，保留原训练配置和采样参数。

评测诊断可显式设置 `TrialAgentLoopConfig(mode="eval", save_eval_trajectory=True)`。默认关闭，训练忽略该选项。开启后在会话释放前将原始结果、任务和会话标识、各段真实 token ID、解码文本及请求 ID 写入 `work_dir/attempts/<session_id>/trajectory.json`。文本仅用于查看，图片只记录数量。未结算或无法导出时记录 `export_failure` 和空分段，诊断失败不改写分数，仍须完成会话释放。长轨迹会增加导出耗时和存储量，文件可能包含私有输入和工具输出，请限制访问。

`MaxTurns` 与 `ContextLimit` 记录为 `finish_reason="length"`；`FormatError` 记录为 `finish_reason="parse_error"`（OverlongRLOO 的 `trainable_finish_reasons` 已包含 `parse_error`）；`Complete` 记录为 `"stop"`。训练端所有分段沿用该终态映射，评测仍返回真实成绩。

默认 Trial 在 Agent 超时时跳过验分。设置 `SandboxTrialConfig.verify_on_agent_timeout=True` 后，`run_agent` 启用 `settle_on_timeout`。准备与上传仍受原 Agent 期限约束，宿主额外等待最多 `min(30 秒, budgets.request)` 收取 worker 回执。只有 worker 发布的 `AGENT_TIMEOUT/harness` 且工具停止、模型结算均确认时才返回 `AgentTimeoutResult` 并继续验分。宿主单方面超时不能放行。

补验拿到真实分数（含 0）时返回 `TrialResult`，终态为 `AgentTimeout`，按服务端提交顺序导出轨迹。快照或采集缺产物（`ARTIFACT_MISSING`）、验分命令超时或缺结果（`JOB_TIMEOUT`、`RESULT_MISSING`）、解码不完整（`VERIFIER_INCOMPLETE`）才回落原始超时。基础设施故障和释放失败仍保留各自错误。

训练默认`train_on_timeout=False`；显式开启后，仅已完成执行和模型结算的`AGENT_TIMEOUT`可恢复。转换边界按SID导出服务端已提交的完整TITO分支（`observed_request_ids=None`），沿用真实token、logprob、模型版本、共享祖先去重、R3、回滚与pack校验。至少一个有效监督token才恢复为完成样本，奖励使用有限的`timeout_reward`（默认0.0），`finish_reason="timeout"`、`agent_terminal="AgentTimeout"`，并在`agent_timeout`保留原Failure。

原执行仍记超时、无评分；恢复或拒绝单独记录`admission/timeout`。无轨迹、无监督或pack拒绝回收半成品并保留原超时Failure。轨迹导出或字段损坏在 `fail_fast=False` 时拒绝恢复并保留原超时，开启时收尾后抛出。`ATTEMPT_TIMEOUT`、`TRIAL_CLEANUP_EXCEPTION` 等失败不适用超时恢复。恢复样本继续通过Teacher、任务校验和按SID组准入，因此全组相同固定奖励仍会被过滤。

`train_on_output_limit` 默认关闭。显式开启后，训练仅对 `HARNESS_MAX_OUTPUT_TOKENS` 复用上述结算、监督和 pack 检查。通过时各分段记 `OutputTokenLimit`、`finish_reason="length"` 和训练奖励 0.0，来源为 `agent_budget_zero`，没有验证器评分。执行仍记原失败，准入结果单独记录在 `admission/budget`，评测保持无分数。

```mermaid
flowchart LR
    A["执行、模型结算与原始事实"] --> B{"构建模式"}
    B -->|"eval"| C["单个真实成绩或无分数Failure"]
    B -->|"train"| D["正常轨迹或显式恢复超时、输出触顶"]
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

## 同文本独立采样契约

会话存储采用 `SessionForest` 2-RPC 模型：同 SID、同完整文本再次生成（含 0-token 空回复）作为独立兄弟节点落盘并各自保留真实采样结果，重复 `request_id` 显式拒写，同 SID 并发仍由请求门控拒绝。显式续接较早的同文本请求仍未支持；公开行为回归见 [`test_session_server_forest_blackbox.py`](../../../../../tests/rl/session_server/test_session_server_forest_blackbox.py) 的 `test_same_full_text_independent_writes_return_200_siblings`。
