# XTuner v1 `model_core/` 纯模型执行域（Rank 5）

Rank 5 纯血执行域，上方仅 `model_hf(6)`/`model(7)` 可依赖：`ops_core(1) < ops(2) < module_core(3) < module(4) <
model_core(5) < model_hf(6) < model(7)`。层契约见 [module_core/README.md](../module_core/README.md)，HF 持久化见
[model_hf/README.md](../model_hf/README.md)，家族写区见 [model/README.md](../model/README.md)。

## 1. 零 HF 隔离与端口注入（D1/D3，`R9`/`R11`）

- 任意位置（含函数体内，`TYPE_CHECKING` 除外）严禁 import `transformers`/`safetensors`/`model_hf`（`R11`）；零模型族
  import 或模型名字符串比较（`R9`）；`base.py` 禁 HF 字段/`model_hf` 导入、`model/base.py` 纯垫片（`R5`）。
- `BaseModel`（`base.py`）零 HF 字段，仅存 `_checkpoint_io`；`bind_checkpoint_io(io)` 注入端口，`from_hf`/`save_hf`/
  `prepare_hf`/`async_save_hf` 委托 `_require_checkpoint_io()`；`destroy_runtime_resources()` 释放运行期资源（禁毁缓存 `DeviceMesh`）。
- `ports.py` 持纯端口与冻结 `TowerExportReport`/`ExportedWeightReport`；`HeadConfig`/`HFSaveCfg` 留 `types.py`；
  `ModelForwardExtraLogInfo` 归 `utils/log_info.py`。

## 2. 主干、层栈钩子与草稿头

- `TransformerBackbone`（`backbone.py`）统一 Dense/MoE 骨架；`MoE` 挂 `MoERuntime` 管理 EP/ETP mesh、5 阶段
  `EPExecutionRuntime`（含默认 no-op `destroy()`）、AuxLoss 与 router bias；子配置走 `XXXConfig.build(...)`；
  `iter_moe_blocks` 按 `MoEBlock` 发现，`destroy_runtime_resources()` 委托 `moe_runtime.destroy()`。
- 跨层状态只经 `StackHooks`（`before_stack`/`layer_schedule`/`build_layer_ctx`/`after_layer`/`after_stack`）与
  `LayerForwardOutput`（`NamedTuple`）传递；静态元数据不进 AC pytree，Dynamic Carry 只留最小张量；禁覆写
  `_decoder_stack`/`_forward`。
- 草稿/MTP 头走 `DraftHead`（`module_core` ABC，`backbone.py` 托管 `merge_draft_output` 与主干 `no_grad`），
  `FSDPTopology` 统一分片/预取/AC 并保证 `layers[-1]` reshard；冻结主干 `freeze_backbone=True`，选择性重算走
  `activation_checkpoint_override`。

## 3. Compose、FSDP 拓扑、精度与 AC/Offload

- `BaseComposeModel`（`compose.py`）纯多塔容器：`named_towers()` 声明 `TowerSpec`；`prefetch_chain()` 跳过 `None` 塔；
  `destroy_runtime_resources()` 级联各塔释放；`iter_weight_sync_towers` 供 RL 使用。
- Compose HF 读写委托 `ComposeCheckpointIO`；`collect_merged_hf_keys()` 拒绝跨塔重复键；空图回退跑
  `attach_zero_dummy_visual`；`image_grid_thw` 留 CPU；视觉 SP 复用 `vision_sp.py` 的 `ImageFrameSharder`/
  `PatchSequenceSharder`。
- `FSDPTopology`（`fsdp_topology.py`）支持 `(fsdp, ep)`/`(fsdp, ep, etp)` mesh 与 HSDP；MoE 按 `layer_schedule` 收集
  `MoEBlock` 并在 `shard_backbone` 驱动 `EPExecutionRuntime`；专家梯度按 `ep_size * expert_tp_size` 缩放；
  `materialize_meta_preserving_ties` 保留绑权身份与 FSDP2 分片参数。
- `PrecisionPolicy`（`precision.py`）`pin_unit` 固定 FP32 计算、落盘默认 BF16，FP32 落盘走 `fp32_param_names`；
  Offload 传 0-based `block_idx`，末消费者 `storage().resize_(0)`，主干 `inputs_embeds.clone()` 保留。

## 4. `CompileResolver`（F4/D5）与 F5 参数角色

- `CompileResolver`（`compile_resolver.py`）`compile_cfg` 键收方法符号/字符串、值收 `TorchCompileOption`/dict；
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
