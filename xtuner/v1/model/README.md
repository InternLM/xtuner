# XTuner v1 模型层维护与防踩坑清单

修改 `xtuner/v1/model/`、`xtuner/v1/data_proto/`、`xtuner/v1/loss/` 或接入新模型前，先核对以下源码级不变量（共享算子/Dispatcher/FP8/Attention/MTP 坑见 [module/README.md](../module/README.md)，重构术语与 ADR 见 [CONTEXT.md](../../../CONTEXT.md) 与 [compatibility_and_guardrails.md](../../../design/refactor_model/compatibility_and_guardrails.md)）。

## 1. FSDP / HSDP 与 `PrecisionPolicy`

- **`pin_unit` vs `fp32_param_names` 落盘精度不同**（`model/base.py:709-797`）：`pin_unit(mod)` 仅固定 **FP32 计算**，仍参与 HSDP 分片并避开 PyTorch 2.12 下 `ignored_params + AC + cpu_offload` 的 `opt_ready_stream && opt_parent_stream` 断言（`config/fsdp.py:21-29`），**但保存 HF checkpoint 仍为 BF16**；只有 `fp32_param_names` 会以 **FP32 落盘**（走 `Replicate` + `ignored_params` + `reduce_replicated_grads`）。不要为了避开 `ignored_params` 而把 HF 契约要求 FP32 存储的参数（如 mHC `base`/`scale`）盲目改成 `pin_unit`。
- **EP / ETP 梯度缩放与 HSDP 前置**：专家参数在 EP + ETP 维度看到全量梯度和，须按 `ep_size * expert_tp_size` 缩放，其余 `Replicate` 副本走 `reduce_replicated_grads`（`model/moe/moe.py:1570-1588`）；`HSDP` 仅支持 `ep_size == 1` 且 `expert_tp_size == 1`（`config/fsdp.py:47-48`）。
- **混合精度输入强转**：FSDP2 `MixedPrecisionPolicy` 默认 `cast_forward_inputs=True`，若未来引入 FP32 残差流需显式关闭并由分支 `RMSNorm` 降回 BF16；循环/共享物理层不可静态连线跨循环边界的线性 FSDP prefetch（`model/moe/moe.py:1486-1490`）。

## 2. `SequenceContext` 与 Sequence Parallelism（SP）

- **严禁 `@dataclass`，也不可改为无 `__dict__` 的 `__slots__`**：
  - 加 `@dataclass` 会触发 PyTorch 2.8+ FSDP2 `_apply_to_tensors` 在每个 FSDP 边界调用 `dataclasses.replace`（`data_proto/sequence_context.py:12-16`）；
  - `train/sp_batch_broadcast.py` 发送侧读 `vars(value)` 提取字段，接收侧统一调 `SequenceContext.from_broadcast_dict(...)` 恢复（内部封装 `__new__` 与 `__dict__.update` 并重置本地 `sequence_parallel_mesh`/`device`）；**严禁在 `sp_batch_broadcast.py` 或外部裸调 `SequenceContext.__new__`**，若改为纯 `__slots__` 会在 SP 启动第一步报 `TypeError`。
- **SP 广播白名单**（`train/sp_batch_broadcast.py:59-78`）：`extract()` 仅识别 `Tensor / SequenceContext / dict / list / tuple / 基础标量`，往 `SequenceContext` 新增自定义类字段（如未来的 `ContextExtra`）必须同步扩展 `sp_batch_broadcast.py` 递归提取内含 Tensor 走直接广播（绝不把 Tensor 塞进 pickle 元数据）。
- **多模态大张量刻意留 CPU**（`data_proto/sequence_context.py:678-710`）：`SequenceContext.to(device)` 故意跳过 `pixel_values` 与 `pixel_values_videos`，由视觉 SP 切分后再按需 H2D；切勿放回 `.to()`，否则 VLM+SP 单步暴涨 4–5 GB 显存。
- **单源元数据与尾部 padding**：`.to()` / `.copy()` / `.split()` / `.data` 须同步保留 `_shard_start`、`_shard_size`、`cu_seq_lens_q_cpu`（NPU 留 CPU）；SP 下 `num_padding` 只落在全局序列尾部的 rank，前部 rank 为 0，不可直接沿用全局值误掩有效 token。
- **冻结 `mm_token_type_ids` 语义**：顶层 `mm_token_type_ids` 保留通用模态枚举（`0=TEXT, 1=IMAGE, 2=VIDEO, 3=AUDIO`），严禁单模型覆写整数语义导致冲突。
- **顶层零单模型字段与 `extras` 生命周期**：严禁向 `SequenceContext` 新增 `token_types` / `raw_token_types` 等单模型顶层字段（如 DeepSeek 原生 `-1..3` 类型放 `extras` 私有 `ContextExtra`）。`SequenceContext.cat` 按各分段 `extras` 键并集合并：缺 key 时调用可选类方法 `extra_cls.fill_missing(ctx, ref_extra)` 补齐（无此钩子仍严格抛 `ValueError`，同 key 类型不同抛 `TypeError`）。可选类属性 `is_visual`（如 `DeepStackExtra.is_visual = True`，不进 `__slots__`）为 `True` 时，`TrainTeacherManager.construct_teacher_seq_ctx(..., is_composed=False)` 会剥离该视觉 extra 且不改动源 `seq_ctx.extras`（纯文本教师不再只清 `DeepStackExtra`，而是通用按 `is_visual` 过滤）。

## 3. 多模态 Compose 与视觉 SP

- **保持 FSDP Prefetch 顺序**：`BaseComposeModel` 固定 `embed_tokens → vision_tower → projector → language_model` 链路，文本主干需要 `input_ids` 时应改为优先消费 `inputs_embeds` 同时保留 `input_ids`，严禁把 `vision_tower` 塞进文本主干导致 prefetch 颠倒。
- **空图/脏样本必须 FSDP 对称**：任何 rank 上某 micro-batch 无图像（或截断脏样本回退无损占位）时，仍须执行 `dummy_visual * 0.0` 走通 `vision_tower` 与 `projector`，否则各 rank 集体通信不对称导致 FSDP 死锁。
- **禁止热路径同步**：`image_grid_thw` / `video_grid_thw` 切分与边界计算尽量保留 CPU 副本，避免每层重复 `.cpu().tolist()` / `torch.nonzero` 触发 CUDA 同步风暴。

## 4. Activation Offload 与 Recompute（AC）

- **`block_idx` 严禁传物理 `layer_idx`**（`utils/activation_offload.py:35-61`）：`GetCnt` 在 `block_idx` 回退时直接重置状态，且 `get_prefetch_keys` 写死 `block_idx - 1`（跳号必坏预取）；调用 `_saved_tensors_offload_ctx` 必须维护稠密 0-based 单调递增序号（仅 `offload_tensors` 非空时 `+1`）。
- **跨层张量末消费者才允许 offload**（`utils/activation_offload.py:100-108`）：`wait_d2h_finished` 会在下一窗口原地执行 `tensor.storage().resize_(0)`；跨层复用的激活/Carry 张量（如 DSA `topk_ids`、CSA² `compressed_kv`）只允许在最后一个消费者层加入 `offload_tensors`（或先 `clone()`），否则下游读取会被原地清零。
- **重入式 AC 与 `reuse_during_recompute`**（`model/utils/checkpointing.py:51-72`）：跨层非张量元数据不得混入 AC PyTree 张量叶子；`reuse_during_recompute` 带 `@torch.compiler.disable(recursive=False)`，**禁止放进 `fullgraph=True` 函数内部**，且必须传稳定 callable（禁止临时 `lambda`）。
- **公开 checkpoint 解包助手**（`model/utils/checkpointing.py` 与 `model/utils/__init__.py` 导出）：新触及代码解包官方 `CheckpointWrapper` 统一用 `unwrap_checkpoint(module)`，清理模块/参数 FQN 统一用 `clean_checkpoint_fqn(fqn)`；不再手写 `getattr(m, "_checkpoint_wrapped_module", m)` 或内联 `.replace("_checkpoint_wrapped_module.", "")`（未触及的存量 `train_engine.py`/`base.py` 等留 Stage 2 收编）。

## 4.1 Stage 1 `StackHooks` 跨层契约与存量模型零改动边界

- **单一 `layer_ctx` 入参 + `LayerForwardOutput` 返回**：跨层状态经 `StackHooks.build_layer_ctx(layer_idx, static_meta, carry) -> Any`（默认 `None`）传入，替代旧 `layer_kwargs` 散装字典；`after_layer(layer_idx, hidden_states, layer_out: LayerForwardOutput, ...)` 接收 `LayerForwardOutput`（定义在 `module/decoder_layer/moe_ffn.py`，`NamedTuple` 原生 PyTree，`layer_extra` 放注意力扩展产物）。
- **Stage 1 过渡适配与 6 参 `_call_decoder_layer` 护栏**（`model/moe/moe.py`）：
  - 存量模型若覆写 `_call_decoder_layer`（如未改动的 `Glm52MoE`），`_decoder_stack`/`_micro_batch_decoder_stack` 检测 `type(self)._call_decoder_layer is not MoE._call_decoder_layer` 后**只传原 6 个参数**并原样透传原始 `previous_layer_results` 字典；`MoE._call_decoder_layer` 本身保持原 6 参签名。
  - 默认路径在 `_saved_tensors_offload_ctx(offload_block_idx, offload_tensors)` 内直接调 `decoder_layer(...)`，**仅当 `layer_ctx is not None`（微批为 `any(c is not None for c in l_ctx_list)`）才传 `layer_ctx=`**，确保无该形参的存量层不抛 `TypeError`。
  - `normalize_stage1_layer_output` / `normalize_stage1_micro_batch_outputs` 统一旧字典 / 列式字典与新 `LayerForwardOutput` / `list[LayerForwardOutput]`：路由结果**必须映射 `raw["router_weights"]`（全专家 `[N, E]` 概率）到 `router_results["router_weights"]`**，严禁误写 `topk_weights`；非 `_LEGACY_LAYER_KEYS` 键收进 `layer_extra`。Stage 2 PR 2.2 切换 `StandardDecoderLayer` 时删除该适配。
- **8 个存量模型 Stage 1 零改动**：`glm52/glm52.py`、`glm53/glm53.py`、`qwen3vl_text.py` 保持与 `stack8/base-main` 0 字节差异（已删提前迁移，兼容测试在 `tests/model/moe/test_stack_hooks.py::TestLegacyModelsUntouchedCompatibility`），DeepStack/DSA/mHC 迁入 `StackHooks` 留 Stage 2 PR 2.2。
- **严禁删除 `seq_ctx.inputs_embeds.clone()`**：`moe.py` 单批 `_forward` 与 MTP `mtp_seq_ctx` 构造中的 `.clone()` 用于防 `activation_offload` 原地 `storage().resize_(0)` 清空共享存储导致后续 `mtp_block` 重读崩溃，留 Stage 2 PR 2.1 统一 offload 生命周期后再评估。

## 5. Loss、AuxLoss 与权重同步

- **`ChunkLoss` 梯度范围与 8 个 Loss 类一致性**：`loss/chunk_loss.py:48-52` 只对 `(hidden_states_chunk, head_weight)` 调 `autograd.grad`，额外可训练 logits 后处理参数会静默丢梯度；SFT/MTP/GRPO/OPD/LogProb 等 8 个 Loss 类各自调用 `F.linear`，新增 logits 变换须统一透传，且 `mode="liger"`（`loss/ce_loss.py:272-287`）不支持自定义变换须显式拦截。
- **MoE `AuxLoss` 与 Domino 等价性**：`loss/aux_loss.py:203` 与 `loss/moe_loss.py:149` 的 `torch.stack` 假定每层专家数一致（异构专家需按 shape 分组）；Domino 多微批下须先合并非 pad token 池再算 `AuxLoss`，避免 `intra_layer_micro_batch` 改变数值。
- **权重键与 RL 权重同步**：修改 `state_dict` 键名、`_model_hf_keys` 或 `LoadSpec` 后，须同时验证 HF round-trip 与 RL `WeightIterator`（HF bucket），并在 `__init__` 末尾调用 `_init_load_spec()`。

- **DeepSeek-V4.1 VL 与 DSpark 契约**：`DeepseekV41ForConditionalGeneration`（`compose/deepseek_v41/modeling_deepseek_v41.py`）直接委托 `vision_utils.encode_aligned_images` 做视觉编码与 `ImageFrameSharder` 切分，从 `extras["v41_image_markers"]`（`V41ImageMarkersExtra` 的 `.markers` / `.unsharded_markers`）读取 HF 原生 `-1..3` 标记（`TEXT=-1` 表示文本与 padding，`IMAGE_START..IMAGE_END=0..3`），`mm_token_type_ids` 保持 `ModalityId`（文本与 padding 为 `0`，全图像 span 为 `1`）；图像路由偏置经 `text_config.router.vision_bias=True` 开启。DSpark（`mtp.*`）特征捕获走 `DeepseekV41StackHooks.build_layer_ctx`（在 `DeepseekV41LayerCtx` 设置 `capture_dspark_feature`/`detach_dspark_feature`）与 `after_layer`（从 `LayerForwardOutput.layer_extra` 即 `DeepseekV41LayerExtra.dspark_feature` 读取并按 `plan.restore` 还原布局）配合 `DeepseekV41DecoderLayer` 内建捕获，不覆写 `_decoder_stack`/`_call_decoder_layer`。含图像 token 的行必须同时携带 `mm_token_type_ids`（`ModalityId`），开启 `router.vision_bias` 的主干拒绝 `inputs_embeds=None` 却含非文本（`> ModalityId.TEXT`）span 的行；DSpark Loss 在缺 `mm_token_type_ids` 但存在 `pixel_values`、`image_grid_thw` 或 `v41_image_markers != TEXT`（`-1`，不是 `0`）时 fail fast，并在 `num_padding > 0` 时将 `text_positions` 与 `doc_ids >= 0` 取交后再屏蔽 `token_loss_mask` 并过滤显式 `anchor_positions` 的 `block_keep_mask`（对齐 `#2553`，动态与显式两侧均排除图像 span 与尾部 padding）。DSpark 捕获的目标特征当次前向取出后即清空 hooks 缓存，`finally` 兜底不跨步保留 autograd 图。外部 Gold 门禁 `M2`（`XTUNER_HF_IMPL=true` + `reference_numerics=True` 对 AutoModel VLM Twin 的全词表 logits / 文本 CE loss / `dL/d(pixel_values)`）与 `M3`（2-GPU FSDP2 生产内核多样本 token 加权 loss / 监督 logits / 6 子系统探针梯度 vs AutoModel Twin）接在 `TestDeepseekV41ComposeConformance`（`tests/model/test_deepseek_v41_conformance.py`）。

## 6. `ModelConformanceSuite` 外部 Gold 门禁（`M1~M3` 与 `I6`）

- **`M1` FP32 落盘保真**：`test_hf_save_load_byte_equal_roundtrip`（及 `test_rl_weight_iterator_hf_parity`）除字节级往返外，额外收集模型与各塔 `precision.param_names` 映射到 HF key，当 `save_dtype != fp32` 时断言这些 key 落盘仍为 `torch.float32` 且重载后按 `pa.dtype` 精确相等。注意 `pin_unit` 不保 FP32 落盘，须用 `fp32_param_names`。
- **`M2` / `M3` 裁层 HF Twin 外部锚点**：`ModelConformanceSpec` 可声明 `build_reduced_hf_twin()`（返回 `(hf_twin_runner, xt_cropped_model, make_samples)`，`make_samples()` 每次返回 `>=2` 份数值一致、存储独立的新样本）与 `key_grad_probe_names`（同名 `str` 或 `(xt名, hf名)`），或直接给 `m2_check_fn` / `m3_check_fn`（如多卡 FSDP2/EP 用 hook）；两者均未配置时干净 `SkipTest`。
  - `M2`（`test_m2_reduced_hf_twin_e2e_oracle_bitwise_fwd_bwd`）在 `XTUNER_HF_IMPL=true` 下用首条样本校验 `logits`、`loss` 与 `inputs_embeds`/`pixel_values` 输入梯度（默认 `m2_rtol=m2_atol=0` 逐位）。
  - `M3`（`test_m3_fsdp2_prod_loss_logits_and_key_param_grads_vs_hf`）在 `XTUNER_HF_IMPL=false` 下校验多监督 token 加权 `loss`（`m3_loss_rtol=3e-2`）、`logits` 相对 L2（`m3_logits_rel_l2_tol=5e-2`）与各探针参数还原梯度相对 L2（`m3_grad_rel_l2_tol=6e-2`）。两者均在 `try/finally` 中恢复原 `XTUNER_HF_IMPL`。
- **`I6` DCP 钩子与零破坏约束**：`test_dcp_save_load_roundtrip` 默认 `supports_dcp_roundtrip=False` 跳过；开启须配 `dcp_check_fn`（否则 `AssertionError`）。既有 10 个 `test_*` 方法名与签名永久冻结不变。
