# Sandbox Agent 维护入口

修改前确认所属模块、保留的不变量和要验证的公开行为。逻辑保持简洁、内聚，按主题提交；异常先复现，再修复。

| 修改主题                 | 契约与测试入口                                                                                                                                                                                                                                                                                                                                      |
| ------------------------ | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 新增或扩展沙盒任务       | [任务接入契约](xtuner/v1/rl/agent_loop/trial_agent_loop/README.md#开发一个沙盒任务)：声明优先；通用能力小幅扩展；动态流程覆写 run_task。TaskInput.data → 默认 Trial 调度 → Runtime 五原语；verify 与所需释放成功后再 decoder，Failure 结束业务并收尾。[公开行为测试](tests/rl/test_sandbox_runtime_v3.py)；`.dev_scripts/check_agent_boundaries.py` |
| 平台报文、错误与资源状态 | [Trial README](xtuner/v1/rl/agent_loop/trial_agent_loop/README.md)；`sandbox/client.py`、`test_sandbox_runtime_v3.py`                                                                                                                                                                                                                               |
| 命令生命周期             | 同一 README；`jobs.py`、Runtime 公开行为测试                                                                                                                                                                                                                                                                                                        |
| 服务失败联动与评分屏障   | 同一 README；`sandbox/runtime.py`、服务 OOM 和 Session finish 测试                                                                                                                                                                                                                                                                                  |
| CLI、模板、worker wire   | [插件 README](plugins/mini_agent/README.md)；协议、Bridge、worker 测试                                                                                                                                                                                                                                                                              |
| 诊断、统计与增量产物     | [观测 README](xtuner/v1/rl/observability/README.md)；`test_rollout_observability.py`                                                                                                                                                                                                                                                                |

Claude 输出触顶仅凭结构化事件判定，执行保留 `HARNESS_MAX_OUTPUT_TOKENS`。训练恢复由 `train_on_output_limit` 单独控制，见 [Trial 训练与评测](xtuner/v1/rl/agent_loop/trial_agent_loop/README.md) 和 `test_timeout_eval_loop.py`。

只读挂载按平台区分：DBox 用 `SandboxVolume(host_path="@project|@shared|@user", sub_path=...)`；HBox 只接受 `SandboxVolume(host_path="gpfs://gpfs1|gpfs2/<真实路径>")`，客户端把 `sub_path` 拼进 `host.path` 且请求体不发 `subPath`（HBox 会静默忽略该字段），路径须先 `resolve()` 掉 symlink。

创建和命令不重放；取消等待原任务收尾；工具停止、模型结算后才投放私有验证材料；真实 token/logprob/版本/路由不能用重建文本替代。内部不一致必须暴露，合法0分与基础设施失败分别处理。

运行 `.dev_scripts/check_agent_boundaries.py` 检查导入边界；共享协议用现有 `python -S` 测试验证。测试走公开 API 和真实项目路径，仅替换外部依赖。必要说明与测试保存在本仓库，独立设计仓库仅补充历史。

超时补验默认关闭。`verify_on_agent_timeout` 只接受 worker 的 `AGENT_TIMEOUT/harness` 回执，仍须确认工具停止与模型结算。回归见 `tests/rl/test_agent_timeout_verify.py`。

分箱交接遵循 [Trial 契约](xtuner/v1/rl/agent_loop/trial_agent_loop/README.md#开发一个沙盒任务)。先执行 `run_agent.collect` 再快照，释放前确定实际产物类型，评分前还原。可选源缺失与暂存传输失败须区分，见 `tests/rl/test_sandbox_compose.py`。

## 错误处理与中文注释

沿原任务的所有权组织错误处理：`find_error_<内容>` 读取已有结果和原异常，`cleanup_<对象>` 收回原 Task、进程树、沙箱或 SID 并交回等待期间的取消，`resolve_result_<对象>` 依据本层回执返回结果、已知 Failure 或上抛。简单判断直接写在原流程，不为三段命名拆浅层函数。

关键分支旁写一句简洁中文，说明**已拿到哪份回执，因此允许哪个出口**。本层计时器的 `expired()` 才能证明本层预算用尽；主进程退出码、子工具停止和模型回复各有来源。纯取消继续传播，取消与独立收尾故障一起保留，不能被可跳过的 Failure 覆盖。

修改前阅读 [Trial 的维护接缝与验证](xtuner/v1/rl/agent_loop/trial_agent_loop/README.md#维护接缝与验证) 或 [插件的协议契约与回归](plugins/mini_agent/README.md#协议契约与回归)，同步更新回执契约及公开行为测试。

## 精简与 Step-Down 线性流程

- **减法精简优先，切忌先拆碎**：先删死代码、合并重复逻辑、用冻结 dataclass 收口多字段比对、用提前返回消深嵌套，不为凑行数造浅层包装。例：用 `_AcquireSpec` 一行 `entry.spec != spec` 取代 20 行逐字段元组比对；把重复的二跳传输收敛为共用原语。
- **业务不可再减时，按 Step-Down Rule 线性排布**：高层入口写成一屏读完的线性主干，细节下沉到高内聚子步骤，文件内按调用顺序自顶向下排布、顺读不回跳。例：`run_task` 在上依次调用 `_start_services` → `_run_agent_stage` → `_run_verify_stage`，共用底层工具置于文末。

## GRPO 损失归约

默认按 token 归约。`loss_reduction="sample"` 以 rollout IS 前每条 Trial 的监督 token 总数归一化。同一 Trial 的分段允许跨 pack 和 rank，必须落在同一 optimizer step。修改时运行 [CPU 权重和梯度对照](tests/loss/test_grpo_sample_mean.py)。

## 构建、文档与测试约定

- **配置与构建分离（`XXX = XXXConfig.build(...)`）**：模块实例统一由对应 `XXXConfig.build(...)` 创建——静态配置项声明在 `XXXConfig` 字段中，运行期动态参数或来自上层模块的共享配置通过 `build(...)` 入参传入，便于用户在实验 `config.py` 中声明式配置。
- **文档与约定同步**：新增功能或调整项目约定、接口契约时，同步更新本 `AGENTS.md` 及对应层级目录的 `README.md`，保持代码与文档一致。
- **单测规范（Good Tests）**：
  - **测公开行为，不测内部细节**：只通过公开 API 走真实代码路径；项目内模块尽量不 mock，仅对项目外依赖（网络、沙盒平台、第三方服务）做 mock。
  - **两级结构与中文注释**：按测试类别分 `Test*` 类，类 docstring 说明测试类别；文件顶部 docstring 按两级（一级 `TestClass`、二级 `test_*`）列出覆盖的行为测试；每个 `test_*` 开头加一行中文注释说明所测行为。
  - **精简用例与耗时控制**：只保留核心行为单测，面向内部实现的临时调试用例用完即删、不要提交；统计并打印各项单测耗时（如 `pytest --durations=0`），排查慢测瓶颈并及时优化。

## DeepSeek-V4.1 SFT

[文本和图文入口](examples/v1/config/README.md)共用训练快照与 HF 导出路径。修改行分片保存时，检查同步、异步、单个 rank 写入失败和严格重载，参见 `tests/model/test_deepseek_v41_engram_rows.py`。续训时保留冻结权重的原始来源。

修改 Thinking、DSML 或截断时，同步验证文本与图文的监督标签、图片顺序、缓存长度和实际长度，参见 `tests/datasets/test_deepseek_v41_tools.py`。

调整 Muon 续训路径时，核对卸载预算切换、重复加载以及恢复后下一次更新，参见 `tests/optim/test_muon.py`。

修改 4+3 启动示例时，同步核对 `examples/v1/scripts/sft_deepseek_v41{,_vl}_tiny.sh` 和两份 SFT 配置。运行 `tests/model/test_deepseek_v41_mtp_vl.py` 的 `test_tiny_launchers`，检查文本与图文的行宽、冻结范围、锚点种子和双机参数。公开示例动态组批，不能用其训练日志代替冻结批次的数值对照。

验证 DSpark 时分别覆盖文本、带图输入和关闭草稿的加载路径。图像区段只提供上下文，草稿的预测目标应位于同一文档的受监督文本内。回归入口为 `tests/model/test_deepseek_v41_mtp.py` 和 `tests/model/test_deepseek_v41_mtp_vl.py`。

混合精度下主干和 DSpark 层间传递的 `pre_mix` 必须保留 FP32。FSDP 单元可声明 `fsdp_cast_forward_inputs = False` 以保留混合输入类型，参数和梯度仍遵循各自的精度策略。用 `test_bf16_fsdp_preserves_fp32_pre_mix` 核对重计算开关。

CSA² 以调用方行宽为下限，对最后一篇文档也补齐压缩组。SP 各分片汇总有效长度后计算同一组位置映射，纯填充分片仍须参与通信。用 `tests/module/attention/test_csa2_sequence*.py` 核对单进程和多进程的恢复位置及梯度。

DSpark 的 Markov 查表参数使用嵌入组，Markov 输出投影和单输出置信度投影使用 Muon。只有显式声明 `get_muon_param_roles()` 的模块会覆盖查表和单输出矩阵的默认分类。调整时核对 `test_muon_routes_mixed_expert_counts_and_markov_head` 以及 `tests/optim/test_muon_param_routing.py`。

DSpark 的 SDPA 接收原有精度的 Q、K、V，注意力汇点偏置保留 FP32。用 `tests/model/test_deepseek_v41_mtp.py` 核对 FSDP 和重计算下的数据类型。排查 BF16 舍入可显式启用 `reference_numerics` 和视觉侧 `attn_impl="sdpa"`，默认训练路径不启用。验证打包行的投影尺寸、有效稀疏槽位及按专家编号累加的顺序时，分别运行 CSA²、`tests/ops/test_unpermute_sum.py` 和图文回归。

参考模式下，冻结主干和草稿层的共享专家均使用融合 SwiGLU。用 `test_reference_shared_experts_round_alike` 检查两端的 BF16 舍入。

参考路径先构建共享专家分支，再按专家顺序索引路由输入，以固定反向传播时重复 token 的累加顺序。调整激活时用 `tests/ops/test_deepseek_v41_activation.py` 核对空专家、截断边界、尾块以及 FP32 路由权重梯度。跨卡归约与优化器更新需单独对比。

参考模式先求各微批均值再按有效位置权重加权，分母要计入 SP 副本数。常规训练直接使用全局分母。用 `test_uneven_rows_preserve_loss_arithmetic` 检查有效长度不齐时的损失和梯度。

只有各 EP 来源的路由、输入与下游梯度相同时才可显式设置 `replicated_inputs`。用 `tests/module/dispatcher/test_router_weight_in_activation.py` 检查副本合并和拒绝不一致输入，用 `tests/utils/test_dtensor_norm_distributed.py` 检查高精度副本均值写回和裁剪范数。按 DP 行号归并需要在对照脚本另行安装通信钩子。

减层保留 DSpark 需要显式指定特征层。用 `tests/model/test_deepseek_v41_crop.py` 核对裁剪后的层号、权重索引、量化缩放和源目录保护。

修改 Muon 卸载更新时，先按完整专家切分本地正交化，再核对参数、动量、方差和额外显存峰值。对应 `tests/optim/test_muon.py` 的 `test_swapped_local_expert_step` 和 `test_large_adamw_swap_step`。
