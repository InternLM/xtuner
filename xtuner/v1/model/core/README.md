# XTuner v1 `model/core/` 纯模型执行域（Rank 5）

Rank 5 纯血执行域（10 个高内聚 `< 1000L` 模块，新模型只读，单测在 `tests/model/core/`）。
DAG：`ops(1–2) < module(3–4) < model/core(5) < model/hf(6) < model(7)`。
组件层见 [module/README.md](../../module/README.md)，HF 防腐层见 [hf/README.md](../hf/README.md)，写区见 [model/README.md](../README.md)。

## 1. 零 HF 隔离与端口注入（`R5`/`R9`/`R11`/`CORE-DEEP-1`）

- 任意位置（含函数体与 `TYPE_CHECKING`）零导入 `transformers`/`safetensors`/`huggingface_hub`/`model.hf`（`R11`）；零模型族 import 或模型名比较（`R9`）；`base.py` 禁 HF 字段、`model/base.py` 为纯垫片（`R5`）。
- `base.py` 合入 `CheckpointService` 端口、冻结 `TowerExportReport`/`ExportedWeightReport` 与纯 `BaseModel`（零 HF 字段/代理），仅暴露 `checkpoint_io`/`bind_checkpoint_io`/`from_hf`/`save_hf`/`async_save_hf`/`prepare_hf`/`materialize_prepared_hf`/`set_hf` 及 FSDP 钩子 `before_fsdp_shard`/`fsdp_ignored_params`/`fsdp_block_groups`。
- `types.py` 持 `XTunerBaseModelConfig`/`HeadConfig`/`HFSaveCfg`；`outputs.py` 持模型前向输出；`ModelForwardExtraLogInfo` 归 `utils/log_info.py`。

## 2. 主干、层栈钩子与草稿头

- `backbone.py` 统一 `TransformerBackbone` 与薄别名 `Dense`/`MoE`/`MoEConfig`；`moe_runtime.py` 托管 EP/ETP/`dp2ep` mesh、5 阶段 `EPExecutionRuntime`（含默认 no-op `destroy()`）、AuxLoss 与 router bias；`iter_moe_blocks` 按 `MoEBlock` 发现，`destroy_runtime_resources()` 委托 `moe_runtime.destroy()`。
- 跨层状态经 `stack_hooks.py`（`StackHooks`：`before_stack`/`layer_schedule`/`before_layer`/`on_layer_end`/`after_stack`/`extract_draft_context`）与 `LayerForwardOutput` 传递；`static_meta`/`stack_acc` 不进 AC；禁覆写 `_decoder_stack`/`_forward`。
- 草稿/MTP 头实现 `DraftHead`（Rank 3 ABC），`backbone.py` 托管 `merge_draft_output` 与 `freeze_backbone=True`；`FSDPSharder` 统一分片/预取/AC 并保证 `layers[-1]` reshard；`FSDPConfig.recompute_last_layer`（默认 `False` 时 MoE/草稿模型跳过末层 AC 重算，`True` 时末层一并重算以降峰值显存）。

## 3. Compose、FSDP 拓扑、精度与编译/AC

- `compose.py` 持 `BaseComposeModel`（`named_towers()`/`TowerSpec`/`prefetch_chain()`/`destroy_runtime_resources()`/`iter_weight_sync_towers`）并合入视觉 SP 原语（`PatchSequenceSharder`/`ImageFrameSharder`）；`image_grid_thw` 留 CPU，空图回退跑 `attach_zero_dummy_visual`。
- 零 `self._model` 深模块（`CORE-DEEP-1`）：`fsdp.py`（`ParallelTopology` 单次切分 `(fsdp, ep[, etp])`/HSDP + `FSDPSharder` 单跳 `reduce_gradients`）；`precision.py`（`PrecisionPolicy`：`pin_unit` 钉 FP32 计算、`fp32_param_names` 钉 FP32 落盘，视觉 FP32 RoPE 声明 `fsdp_cast_forward_inputs=False`）；`runtime_compile.py`（合并 AC/Offload 与 `ModuleCompiler`）。
- `ModuleCompiler`（`runtime_compile.py`）接受方法符号/字符串与 `TorchCompileOption`/dict，按实例 `types.MethodType` 绑定（禁 `setattr(cls, ...)`，`R8`）；子树 `supports_fullgraph_compile=False` 仅对该实例降级 `fullgraph=False`；未知目标抛 `KeyError`。
- `BaseModel.collect_optim_param_roles()` 返回 AC 清洗 FQN → 角色（`embedding`/`lm_head`/`adamw`/`muon_matrix`）；`BaseComposeModel` 加 `{tower}.` 前缀；`MuonConfig.build` 做 3-LR 分组与 `id(param)` 去重。

## 4. `SequenceContext` 卫生（`R6`/`R7`）

- 保持普通 `__dict__`（禁 `@dataclass`/`__slots__`）；SP 广播走 `sp_batch_broadcast.broadcast_batch`，禁裸 `SequenceContext.__new__`；`.to()` 留 `pixel_values*` 在 CPU；`mm_token_type_ids` 冻结为 `ModalityId`。
- 模型私有标记/特征只放 `seq_ctx.extras`（`ContextExtra` 非 dataclass），严禁顶层模型私有字段（`R7`）；已删符号全仓零引用（`R6`）。
