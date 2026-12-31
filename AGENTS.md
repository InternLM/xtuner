# Sandbox Agent 维护入口

修改前确认所属模块、保留的不变量和要验证的公开行为。逻辑保持简洁、内聚，按主题提交；异常先复现，再修复。

| 修改主题                          | 契约与测试入口                                                                                                                                                                                                                                                                                                                                      |
| --------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 新增或扩展沙盒任务                | [任务接入契约](xtuner/v1/rl/agent_loop/trial_agent_loop/README.md#开发一个沙盒任务)：声明优先；通用能力小幅扩展；动态流程覆写 run_task。TaskInput.data → 默认 Trial 调度 → Runtime 五原语；verify 与所需释放成功后再 decoder，Failure 结束业务并收尾。[公开行为测试](tests/rl/test_sandbox_runtime_v3.py)；`.dev_scripts/check_agent_boundaries.py` |
| 平台报文、错误与资源状态          | [Trial README](xtuner/v1/rl/agent_loop/trial_agent_loop/README.md)；`sandbox/client.py`、`test_sandbox_runtime_v3.py`                                                                                                                                                                                                                               |
| 命令生命周期                      | 同一 README；`jobs.py`、Runtime 公开行为测试                                                                                                                                                                                                                                                                                                        |
| 服务失败联动与评分屏障            | 同一 README；`sandbox/runtime.py`、服务 OOM 和 Session finish 测试                                                                                                                                                                                                                                                                                  |
| CLI、模板、worker wire            | [插件 README](plugins/mini_agent/README.md)；协议、Bridge、worker 测试                                                                                                                                                                                                                                                                              |
| 诊断、统计与增量产物              | [观测 README](xtuner/v1/rl/observability/README.md)；`test_rollout_observability.py`                                                                                                                                                                                                                                                                |
| RL 全局双轨（Reasoning vs Agent） | [RL 总览 README](xtuner/v1/rl/README.md)；先判定改动归属离线预分词还是在线 SessionServer                                                                                                                                                                                                                                                            |
| 训练打包、Actor/Critic 阶段与 SP  | [Trainer README](xtuner/v1/rl/trainer/README.md)；[DataProto README](xtuner/v1/data_proto/README.md)；`test_train_batch_contract.py`、`test_ppo_role_wiring.py`                                                                                                                                                                                     |
| 在线/训练 Teacher 蒸馏与模型驻留  | [Distillation README](xtuner/v1/rl/distillation/README.md)；`test_on_policy_distillation.py`、`test_train_teacher_context.py`                                                                                                                                                                                                                       |
| 采样器克隆与共享 Ray Ref 保护     | [AgentLoopManager README](xtuner/v1/rl/agent_loop_manager/README.md)；`test_sampler_session_identity.py`、`test_sample_ownership.py`                                                                                                                                                                                                                |
| 在线 TITO 代理分词与轨迹前缀树    | [Rollout README](xtuner/v1/rl/rollout/README.md)；`test_session_server_multimodal.py`、`test_session_response_payload.py`                                                                                                                                                                                                                           |
| Reasoning RL 预分词与无状态 Codec | [RL TokenizeFn README](xtuner/v1/datasets/rl_tokenize_fn/README.md)；`test_rl_glm53_vl_tokenize_fn.py`、`test_rl_qwen3_vl_tokenize_fn.py`                                                                                                                                                                                                           |

Claude 输出触顶仅凭结构化事件判定，执行保留 `HARNESS_MAX_OUTPUT_TOKENS`。训练恢复由 `train_on_output_limit` 单独控制，见 [Trial 训练与评测](xtuner/v1/rl/agent_loop/trial_agent_loop/README.md) 和 `test_timeout_eval_loop.py`。

只读挂载按平台区分：DBox 用 `SandboxVolume(host_path="@project|@shared|@user", sub_path=...)`；HBox 只接受 `SandboxVolume(host_path="gpfs://gpfs1|gpfs2/<真实路径>")`，客户端把 `sub_path` 拼进 `host.path` 且请求体不发 `subPath`（HBox 会静默忽略该字段），路径须先 `resolve()` 掉 symlink。

创建和命令不重放；取消等待原任务收尾；工具停止、模型结算后才投放私有验证材料；真实 token/logprob/版本/路由不能用重建文本替代。内部不一致必须暴露，合法0分与基础设施失败分别处理。

运行 `.dev_scripts/check_agent_boundaries.py` 检查导入边界；共享协议用现有 `python -S` 测试验证。测试走公开 API 和真实项目路径，仅替换外部依赖。必要说明与测试保存在本仓库，独立设计仓库仅补充历史。

超时补验默认关闭。`verify_on_agent_timeout` 只接受 worker 的 `AGENT_TIMEOUT/harness` 回执，仍须确认工具停止与模型结算。回归见 `tests/rl/test_agent_timeout_verify.py`。

分箱交接遵循 [Trial 契约](xtuner/v1/rl/agent_loop/trial_agent_loop/README.md#开发一个沙盒任务)。先执行 `run_agent.collect` 再快照，释放前确定实际产物类型，评分前还原。可选源缺失与暂存传输失败须区分，见 `tests/rl/test_sandbox_compose.py`。

评测诊断 `save_eval_trajectory` 默认关闭。变更后用 `tests/rl/test_eval_trajectory.py` 验证原始分数和会话释放。

RL 训练与 OPD 硬不变量：

- `TrainBatch` 对外禁止夹带未解析的 `ray.ObjectRef`，消费方只通过 `PackSpec` 获取成品张量；MoE `rollout_routed_experts` 在 `SequenceContext.split(sp_mesh)` 之后按本地 SP 区间预分片挂载，严禁在 `SequenceContext` 引入半切分标记。
- 业务层禁止手写 `sp_split`/`sp_gather` 裁 pad，SP 往返只走 `SequenceContext.split()`/`gather_sequence()` 与 `LossConfig.build(..., like=seq_ctx)`（先 CPU 切分再上卡）。
- 模型驻留与蒸馏：Teacher 生命周期只走 `ModelResidencyPool.with_model()` 回调，`disk` 模型必须在模型引用出栈后再 `gc.collect()`；禁止新增 `TrainTeacherManager.__new__` / `ModelResidencyPool.__new__` 单测。所有 FSDP/EP/SP 通信组由 `xtuner/v1/utils/dist_utils.py::get_device_mesh()` 按拓扑进程级缓存复用，`xtuner/v1/` 生产代码禁止直接调用 `init_device_mesh`，也禁止销毁已缓存的通信组。
- 多 Teacher 前向须先 `all_reduce(MAX)` 对齐全局 chunk 数，0 命中 rank 仍跑架构匹配的分块 dummy pack 防死锁；Teacher 目标写回 CPU 只存 `int32` ID + 有效监督位，3D 目标宽度必须等于配置 `expected_top_k`（允许 `top_k > 256`），宽度不匹配立即报错；纯 Top-K OPD 仅在 `requires_old_logprobs` 全部门控（`skip_unused_old_logprobs`、3 个 `rollout_is` 阈值、`use_policy_gradient`、`task_adv_weight`、`use_kl_loss`、`loss_type`）证明旧策略 logprobs 未使用时才走零前向快路径。
- Loss 额外读取的 pack 字段由 `BaseRLLossConfig.required_loss_keys` 声明，经 `ActorWorker._stage_loss_keys()` 进入 `PackSpec.loss_keys`，由 `TrainBatch(required_loss_keys=...)` 一次性加载、位移与校验；如 score centering 的 `sampler_topk_ids` / `sampler_topk_logprobs`，padding 与 SP 补齐分别保持 `-1` / `-inf`，未声明的 loss 不物化。
- `RL*TokenizeFn` 仅服务 Reasoning RL / 直连多轮离线预分词，严禁在 `TrialAgentLoop` 中依赖其分词或开启无用视觉解码；Agent RL 在线分词权威入口是 `SessionServer` + `RolloutTraceStore`。
- `Sampler` 须通过 `RolloutState.clone_for_attempt()` 派生每份尝试态；Attempt 与源模板同指 `mm_info` 时任意 `prompt_repeat_k`（含复用源模板的 `K=1`）都标记 `mm_info_shared=True`，禁止回退 `copy.deepcopy+memo`。单份 `discard_rollout_state()` 严禁对共享 `mm_info` / `routed_experts` Ray Ref 调用 `ray.internal.free`。

## 错误处理与中文注释

沿原任务的所有权组织错误处理：`find_error_<内容>` 读取已有结果和原异常，`cleanup_<对象>` 收回原 Task、进程树、沙箱或 SID 并交回等待期间的取消，`resolve_result_<对象>` 依据本层回执返回结果、已知 Failure 或上抛。简单判断直接写在原流程，不为三段命名拆浅层函数。

关键分支旁写一句简洁中文，说明**已拿到哪份回执，因此允许哪个出口**。本层计时器的 `expired()` 才能证明本层预算用尽；主进程退出码、子工具停止和模型回复各有来源。纯取消继续传播，取消与独立收尾故障一起保留，不能被可跳过的 Failure 覆盖。

修改前阅读 [Trial 的维护接缝与验证](xtuner/v1/rl/agent_loop/trial_agent_loop/README.md#维护接缝与验证) 或 [插件的协议契约与回归](plugins/mini_agent/README.md#协议契约与回归)，同步更新回执契约及公开行为测试。

## 精简与 Step-Down 线性流程

- **减法精简优先，切忌先拆碎**：先删死代码、合并重复逻辑、用冻结 dataclass 收口多字段比对、用提前返回消深嵌套，不为凑行数造浅层包装。例：用 `_AcquireSpec` 一行 `entry.spec != spec` 取代 20 行逐字段元组比对；把重复的二跳传输收敛为共用原语。
- **业务不可再减时，按 Step-Down Rule 线性排布**：高层入口写成一屏读完的线性主干，细节下沉到高内聚子步骤，文件内按调用顺序自顶向下排布、顺读不回跳。例：`run_task` 在上依次调用 `_start_services` → `_run_agent_stage` → `_run_verify_stage`，共用底层工具置于文末。

## GLM 工具调用审计

遵守 [Trial 审计与蒸馏约定](xtuner/v1/rl/agent_loop/trial_agent_loop/README.md#glm-工具调用协议与审计)。`AgentInLocalhostLoop` 和 `AgentInSandboxLoop` 共享同一 `glm_tool_protocol_mode` 契约，`mask_truncated_turns` 默认关闭（开启后与 Trial 语义一致）。同一调用内，当轮可确定的顶层必填键异值重复屏蔽该键全部参数对，同值重复仍保留首对。改动后运行 `pytest tests/rl/test_opd_tool_protocol.py --durations=0`。

## GRPO 损失归约

默认按 token 归约。`loss_reduction="sample"` 以 rollout IS 前每条 Trial 的监督 token 总数归一化。同一 Trial 的分段允许跨 pack 和 rank，必须落在同一 optimizer step。修改时运行 [CPU 权重和梯度对照](tests/loss/test_grpo_sample_mean.py)。

## 模型架构与分布式训练防踩坑

修改 `xtuner/v1/model/`、`xtuner/v1/module/`、`xtuner/v1/data_proto/`、`xtuner/v1/float8/` 或 `xtuner/v1/loss/` 前，先读 [模型维护与踩坑清单](xtuner/v1/model/README.md) 与 [共享模块契约与踩坑清单](xtuner/v1/module/README.md)（架构术语与演进设计见 [CONTEXT.md](CONTEXT.md)）：

- **DeepSeek-V4.1 Engram**：文本和图文 SFT 示例只通过 `V41_ENGRAM_LOOKUP_INNER_GROUP_SIZE` 设置 `engram.lookup_inner_group_size`，默认直接查表。
- **FSDP / SP / 广播**：`SequenceContext` 严禁 `@dataclass`（防 FSDP2 `dataclasses.replace`）且须保留普通 `__dict__`（SP 广播恢复统一走 `SequenceContext.from_broadcast_dict`，严禁外部裸 `SequenceContext.__new__`）；`pixel_values*` 在 `.to()` 刻意留 CPU，新增自定义类型字段必须同步支持 `sp_batch_broadcast.py`；VLM 空图回退必须跑 `dummy_visual * 0.0` 防 FSDP 死锁。
- **Offload / AC / Compile**：`_saved_tensors_offload_ctx` 只传稠密 0-based 单调 `block_idx`（严禁物理 `layer_idx`），且因原地 `storage().resize_(0)`，跨层张量仅允许在末消费者层 offload；Stage 1 `moe.py` 的 `seq_ctx.inputs_embeds.clone()` 必须保留；`reuse_during_recompute` 必须留在 `fullgraph=True` 之外并传稳定 callable；`PostDispatchResult` 禁 optional-key `TypedDict`；新触及代码解包/清理 AC 前缀统一用 `model/utils/checkpointing.py` 的 `unwrap_checkpoint` / `clean_checkpoint_fqn`。
- **精度 / FP8 / Dispatcher**：`PrecisionPolicy.pin_unit` 只保计算 FP32、落盘仍为 BF16（需 FP32 落盘走 `fp32_param_names`）；`TileWiseFloat8Linear` 要求 `in_features % 128 == 0` 且 3D `[1, seq, din]` BF16 输入；`AGRS` 现网对 `topk_weights` 用不可微 `all_to_all_single`（若做激活内加权必补可微反向）；`xtuner/v1/module/` 与 `xtuner/v1/ops/` 模块顶层禁止反向 import `xtuner/v1/model/`。
- **`MoEFFN` 线性前向与 Stage 1 `StackHooks` 契约**：单批直接内联 `self.mlp(ffn_in, seq_ctx, ...)`，微批走 `forward_domino_moe_layer` + `pre_dispatch`/`DispatchTicket`/`forward_domino` + `PreMLPStep`（纯 `__slots__` 非 dataclass、禁 `getattr`）；禁恢复 `MoEFFN.execute`/`PreMoEOutput`/`run_domino`。同步 `_run_tickets` 必须先 `combine_postprocess` + `del combined` 再 `shared_experts_forward`，合并输出走可 `fullgraph=True` 编译的 `_combine_epilogue`（无共享且 `hidden_factor == 1.0` 零分配直通），EP/ETP（`ep_size > 1 or expert_tp_size > 1`）进 `MoEBlock` 前对 `hidden_states`/`permuted_weights` 标 `mark_dynamic(..., 0)`，`seq_ctx=None` 跳过路由回放；无 ETP `NaiveDispatcher` 在 `forward_domino_moe_layer` 内走同步回退且不吞其他 dispatcher 的 `NotImplementedError`。`LayerForwardOutput`/`DispatchTicket` 用 `NamedTuple`；跨层入参走 `StackHooks.build_layer_ctx`（默认 `None`），`MoE` 默认路径仅非 `None` 传 `layer_ctx=`、覆写 `_call_decoder_layer` 的存量模型按原 6 参调用并透传原始 `previous_layer_results`；过渡适配 `normalize_stage1_*` 必须映射全专家 `router_weights`（`[N,E]`，非 `topk_weights`）；Stage 1 `glm52.py`/`glm53.py`/`qwen3vl_text.py` 保持与 `stack8/base-main` 0 差异。
- **Stage 1 边界与外部 Gold 门禁**：`SequenceContext` 顶层禁加 `token_types`/`raw_token_types` 等单模型字段，私有负载走 `extras`（`ContextExtra` 可选 `fill_missing` / `is_visual` 钩子）；`xtuner/v1/ops/` 禁新增单模型命名文件。`ModelConformanceSuite` 在保留既有 10 个 `test_*` 方法签名不变前提下提供 `M1` FP32 落盘校验、`M2`/`M3` HF Twin 门禁与 `I6` DCP 钩子（契约见 `xtuner/_testing/model_conformance.py` 与两份 README）；Stage 1 边界回归见 `tests/model/test_stage1_architecture_boundaries.py`。

## 构建、文档与测试约定

- **配置与构建分离（`XXX = XXXConfig.build(...)`）**：模块实例统一由对应 `XXXConfig.build(...)` 创建——静态配置项声明在 `XXXConfig` 字段中，运行期动态参数或来自上层模块的共享配置通过 `build(...)` 入参传入，便于用户在实验 `config.py` 中声明式配置。
- **文档与约定同步**：新增功能或调整项目约定、接口契约时，同步更新本 `AGENTS.md` 及对应层级目录的 `README.md`，保持代码与文档一致。
- **单测规范（Good Tests）**：
  - **测公开行为，不测内部细节**：只通过公开 API 走真实代码路径；项目内模块尽量不 mock，仅对项目外依赖（网络、沙盒平台、第三方服务）做 mock。
  - **两级结构与中文注释**：按测试类别分 `Test*` 类，类 docstring 说明测试类别；文件顶部 docstring 按两级（一级 `TestClass`、二级 `test_*`）列出覆盖的行为测试；每个 `test_*` 开头加一行中文注释说明所测行为。
  - **精简用例与耗时控制**：只保留核心行为单测，面向内部实现的临时调试用例用完即删、不要提交；统计并打印各项单测耗时（如 `pytest --durations=0`），排查慢测瓶颈并及时优化。
