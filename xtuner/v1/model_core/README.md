# XTuner v1 `model_core/` 纯模型执行域（Rank 5）

Rank 5 纯血执行域，DAG：`ops_core(1) < ops(2) < module_core(3) < module(4) < model_core(5) < model_hf(6) <
model(7)`。层契约见 [module_core/README.md](../module_core/README.md)，HF 层见
[model_hf/README.md](../model_hf/README.md)，写区见 [model/README.md](../model/README.md)。

## 1. 零 HF 隔离与端口注入（D1/D3，`R9`/`R11`）

- 任意位置（含函数体与 `TYPE_CHECKING` 均零导入）：禁 `transformers`/`safetensors`/`model_hf`（`R11`）；零模型族
  import 或模型名比较（`R9`）；`base.py` 禁 HF 字段/`model_hf`、`model/base.py` 纯垫片（`R5`）。
- `BaseModel`（`base.py`）零 HF 字段与代理（`CORE-DEEP-1`），仅暴露 `checkpoint_io`/`bind_checkpoint_io`/`from_hf`/
  `save_hf`/`async_save_hf`/`prepare_hf`/`materialize_prepared_hf`/`set_hf`；子类 FSDP 收敛为
  `before_fsdp_shard`/`fsdp_ignored_params`/`fsdp_block_groups`。
- `ports.py` 持纯端口与冻结 `TowerExportReport`/`ExportedWeightReport`；`HeadConfig`/`HFSaveCfg` 留 `types.py`；
  `ModelForwardExtraLogInfo` 归 `utils/log_info.py`。

## 2. 主干、层栈钩子与草稿头

- `TransformerBackbone`（`backbone.py`）统一 Dense/MoE 骨架；`MoE` 挂 `MoERuntime` 管理 EP/ETP mesh、5 阶段
  `EPExecutionRuntime`（含默认 no-op `destroy()`）、AuxLoss 与 router bias；子配置走 `XXXConfig.build(...)`；
  `iter_moe_blocks` 按 `MoEBlock` 发现，`destroy_runtime_resources()` 委托 `moe_runtime.destroy()`。
- 跨层经 `StackHooks`（`before_stack`/`layer_schedule`/`before_layer`/`on_layer_end`/`after_stack`/
  `extract_draft_context`）与 `LayerForwardOutput` 传递；`static_meta`/`stack_acc` 不进 AC，单批与 Domino 共用
  `_finalize_backbone_outputs`；禁覆写 `_decoder_stack`/`_forward`。
- 草稿/MTP 头走 `DraftHead`（`module_core` ABC，`backbone.py` 托管 `merge_draft_output` 与主干 `no_grad`），
  `FSDPSharder` + `FSDPBlockGroup` 统一分片/预取/AC 并保 `layers[-1]` reshard；冻结主干 `freeze_backbone=True`。

## 3. Compose、FSDP 拓扑、精度与 AC/Offload

- `BaseComposeModel`（`compose.py`）纯多塔容器：`named_towers()` 声明 `TowerSpec`；`prefetch_chain()` 从各塔
  `fsdp_block_groups()` 推导并跳过 `None` 塔；`destroy_runtime_resources()` 级联释放；`iter_weight_sync_towers` 供 RL。
- Compose HF 读写委托 `ComposeCheckpointIO`；`collect_merged_hf_keys()` 拒绝跨塔重复键；空图回退跑
  `attach_zero_dummy_visual`；`image_grid_thw` 留 CPU；视觉 SP 复用 `vision_sp.py`。
- 零 `self._model` 四深模块（`CORE-DEEP-1`）：`ParallelTopology` 单次切分 `(fsdp, ep[, etp])`/HSDP；`FSDPSharder`
  消费 `FSDPShardPlan`+`FSDPBlockGroup` 并单跳 `reduce_gradients`；`PrecisionPolicy`（`scan`/`from_module`）经
  `sync_precision()` 同步；`ModuleCompiler`（`compile_resolver.py`）显式传 `root`。
- `PrecisionPolicy`（`precision.py`）`pin_unit` 固定 FP32 计算，FP32 落盘走 `fp32_param_names`；视觉块 FP32 RoPE 须声明
  `fsdp_cast_forward_inputs=False`；Offload 传 0-based `block_idx`，主干 `inputs_embeds.clone()` 保留。

## 4. `ModuleCompiler`（F4/D5）与 F5 参数角色

- `ModuleCompiler`（`compile_resolver.py`）`compile_cfg` 键收方法符号/字符串、值收 `TorchCompileOption`/dict；
  `default_compile_cfg()` 写直接方法符号，旧路径经 `LEGACY_COMPILE_TARGET_ALIASES` 映射，未知目标抛 `KeyError`。
- 编译结果按实例绑定 `types.MethodType`，禁 `setattr(cls, ...)`（`R8`）；注意力敏感方法遇子树
  `supports_fullgraph_compile=False` 仅对该实例降级 `fullgraph=False`；`compile_cfg=False` 递归关闭、NPU 自动关闭。
- `BaseModel.collect_optim_param_roles()` 返回 AC 清洗 FQN → 角色（`embedding`/`lm_head`/`adamw`/`muon_matrix`）；
  `BaseComposeModel` 各塔加 `{tower}.` 前缀；`MuonConfig.build` 做 3-LR 分组与 `id(param)` tied 去重。

## 5. `SequenceContext` 卫生（`R7`）

- 严禁 `@dataclass`/`__slots__`，保留普通 `__dict__`；SP 广播只走 `sp_batch_broadcast.broadcast_batch`，禁裸
  `SequenceContext.__new__`；`.to()` 留 `pixel_values*` 在 CPU；`mm_token_type_ids` 冻结为 `ModalityId`。
- 模型私有标记/特征只放 `seq_ctx.extras`（`ContextExtra` 非 dataclass，如 `DeepStackExtra`/
  `V41ImageMarkersExtra`），严禁顶层 `token_types`/`visual_pos_masks`/`deepstack_visual_embeds`/`v41_image_markers`
  等字段（`R7`）；已删符号全仓零引用（`R6`）。
