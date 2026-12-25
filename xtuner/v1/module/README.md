# XTuner v1 共享模块契约与防踩坑清单

修改 `xtuner/v1/module/`（`attention/`、`dispatcher/`、`decoder_layer/`、`linear/`、`grouped_linear/`、`mtp/`、`head/`、`router/`）或 `xtuner/v1/float8/` 时，先核对以下边界与源码实坑（模型层 FSDP/SP/Offload 坑见 [model/README.md](../model/README.md)）。

## 1. 模块边界（零反向依赖与 L1/L2 算子归属）

- `xtuner/v1/module/` 与 `xtuner/v1/ops/` **严禁在模块顶层反向 import `xtuner/v1/model/`**（AST 解析绝对与相对 import，忽略 `TYPE_CHECKING` 块；`rope.py` 等存量函数内懒导入仅限历史兼容，新代码不得新增任何反向依赖），也不得为单个模型往共享 `router/`、`ops/` 塞布尔开关或模型专用反量化逻辑（单模型特化通过子类或注入槽位留在 `xtuner/v1/model/<family>/`，或模型私有目录 `xtuner/v1/module/decoder_layer/<family>/`，如 `decoder_layer/deepseek_v41/weight_dequant.py`、`decoder_layer/deepseek_v41/router.py`）。
- **L1 `xtuner/v1/ops/` vs L2 / 模型私有算子归属**：
  - L1 `xtuner/v1/ops/` 只放跨模型复用的共享算子族（如 `act_fn`、`moe` permute 等），**禁止新增单模型命名文件**（`deepseek_v41*`、`qwen*`、`glm*`、`gpt_oss*` 等）；仅 Stage 2 待下沉的存量 `flash_attn/flash_sink_varlen_attn_gpt_oss.py` 与 `sparse_mla/` 留显式遗留白名单（白名单内也禁新增 `deepseek`/`qwen`/`glm` 前缀文件）。
  - 模型私有算子（如 V4.1 `weight_dequant`、Engram、CSA2 私有核）放在 `module/decoder_layer/<family>/`、`module/attention/<family>/` 专属子包（`module/` 内同样严禁反向 import `model/`），或新模型的 `model/<family>/ops/`；含 Triton 等可选加速依赖的参考实现（如 `reference.py`）**只允许在函数体内懒导入 `triton` / `reference_triton`**，保证 CPU/NPU 导入安全。
  - 上述 Stage 1 边界由 `tests/model/test_stage1_architecture_boundaries.py` 机器门禁锁定；`ContextExtra` 私有负载遵循 `SequenceContext.extras` 的 `fill_missing` / `is_visual` 可选钩子契约（见 [model/README.md](../model/README.md) §2）。
- **DeepSeek-V4.1 组合式 DecoderLayer 契约**（`decoder_layer/deepseek_v41/decoder_layer.py`）：直接 `nn.Module` 组合 `MoEFFN`（`self.mlp`，通过 `gate_override` 注入私有 `DeepseekV41Gate` 支持 `vision_bias`/`image_mask`）与 `SinglePassHC`（`self.attn_hc`/`self.ffn_hc`），不继承 `MoEDecoderLayer`，也不定义层自身 `init_weights`（由 `default_init_weights` 递归各子模块一次，避免 `BaseModel.init_weights` 下 2 次初始化）。`SinglePassHC` 的 `pre(x, incoming_pre=..., projection_block_size=...)` 在 FP32 预测本站 `next_pre` 存入 `state.next_pre`，并用 `incoming_pre`（缺省退回 `next_pre`，保持 Layer 1 单参 `pre(x)` 兼容）折叠输入流（`projection_block_size=None` 才用默认分块，显式 `0` 覆盖为不分块）；Sinkhorn 统一复用 `mhc.sinkhorn_normalize`，`fn` 走 Muon 2D 矩阵路由，`fn/base/scale` 全部由 `fp32_param_names` 钉 FP32。跨层输入只收 `layer_ctx: DeepseekV41LayerCtx`（`NamedTuple`：`pre_mix=None`、`csa2_state=None`、`capture_dspark_feature=False`、`detach_dspark_feature=True`，由 `StackHooks.build_layer_ctx` 注入）：单批要求 `seq_ctx: SequenceContext` 且 `layer_ctx` 非 list；微批 `list[Tensor]` 要求 `seq_ctx`/`position_embeddings`/（非 `None` 时）`layer_ctx` 均为 `len == n` 的 list。单批在 `forward` 内联 `self.mlp.prepare_single_input` → `_before_mlp`（返回 `PreMLPStep(ffn_input, _V41LayerState, router_kwargs=...)`，不直调 `self.mlp.route`）→ `self.mlp(step.ffn_input, seq_ctx, layer_state=l_state, **step.router_kwargs)` → `_after_mlp`（`mlp` 的 hook/Profiler/FSDP 作用域只包 MoE 自身，不卷入 `self_attn`）；微批直接委派 `forward_domino_moe_layer`。单批返回 `LayerForwardOutput`、微批返回 `list[LayerForwardOutput]`（`router_results` 携带全专家 `router_weights`/`logits`/`topk_ids`），跨层动态负载统一放 `LayerForwardOutput.layer_extra`（`DeepseekV41LayerExtra(NamedTuple)`：`pre_mix`/`csa2_state`/`dspark_feature`）。`DeepseekV41LayerCtx` 与 `DeepseekV41LayerExtra` 必须保持 `NamedTuple`（原生 PyTree 保证重入 AC 梯度连通、非 `@dataclass` 避免 FSDP2 `dataclasses.replace`）。

## 2. EP Dispatcher 与 Expert TP（ETP）

- **Dynamo 禁用 optional-key `TypedDict`**（`module/dispatcher/base.py:192`）：`PreDispatchResult` / `DispatchResult` / `PostDispatchResult` 等所有返回 `TypedDict` 的键必须始终存在（未启用时显式填 `None`），否则 `torch.compile` 构图失败。
- **`router_weight_in_activation` 逐 Dispatcher 梯度与 FP32 combine 契约**：
  - `Naive`、`TorchAll2All`、`AGRS`、`DeepEP` 在 `router_weight_in_activation=True` 时，均在专家激活内乘入路由权重（`permuted_weights`），并在本地 combine 用 `token_unpermute_sum_fp32` / `token_unpermute_sum_fp32_from_map` 以 **FP32 求和后只舍入一次**，禁止回退到 `unpermute(probs=ones)`（其 k-major 内核逐专家 BF16 舍入，产生正漂移）；
  - `Naive`（含 ETP）与 `DeepEP` 在 `dispatch` 搬运可微 `topk_weights`；`DeepEP`/`AGRS` 的 `token_unpermute_sum_fp32_from_map` 兼容 k-major `-1` 丢弃槽位、0-token 与 0-local-row 的 autograd 连通；
  - **激活选择**：`MoEActFnConfig(act_type="clamped_swiglu_fp32", clip_limit=...)` 的 `takes_router_weights=True`，`MoEBlock` 据此把 `permuted_weights` 以 `router_weights` 传入 `moe_act` 在 FP32 激活内乘入只舍入一次；其他激活（如普通 `swiglu`）在 `MoEBlock` 内走通用 `out * permuted_weights` 分支，二者都不要求 `MoEDecoderLayer`/`MoEFFN` 额外限制 `act_type`；
  - **`AGRS` 隐蔽梯度断链坑**：`AGRS` 的 `topk_weights` `all_to_all_single` 必须包进可微 autograd（`_WeightsAllToAll`），否则激活内加权 router 梯度静默全 0；
  - `TorchAll2All` 支持 `router_weight_in_activation=True`（默认 `sum_in_expert_order=False`，置 True 时按全局专家 ID 顺序 FP32 累加）：在 `dispatch` 用 `all_to_all_single_autograd` 同步搬运 `router_weights`，经 `permuted_rows_of` 对齐二次置换后填入 `permuted_weights`，在 `combine_postprocess` 用 `row_of_slot` 做 FP32 归约；仅支持同步且 `tp_group` 大小为 1（`async_op=True` 或 `tp_size>1` 显式 `NotImplementedError`）。
- **Domino `list[Tensor]` 对 dispatcher 的要求**：层微批 `list[Tensor]` 统一走 `forward_domino_moe_layer` 编排（`pre_dispatch(async_op=True)` 交错 + `forward_domino` 重叠）；`NaiveDispatcher` 仅在开启 ExpertTP（`tp_group.size() > 1`）时支持 `async_op=True`，否则抛 `NotImplementedError`。无 ETP 的 `NaiveDispatcher` 同步回退已由 `forward_domino_moe_layer` 内部统一处理（逐微批走同步 `mlp(...)`），各层 `forward` 不再手写 `NaiveDispatcher` 分支（参考 `DeepseekV41DecoderLayer.forward`）。
- **单次排序与 ETP 互斥项**：激活内加权中 `Naive`/`DeepEP`/`AGRS` 复用 `permute` 返回的 `row_ids_map` 反演行号（禁止重复对 `topk_ids` 做多遍 `argsort`）；`TorchAll2All` 因跨卡 all-to-all 改变行归属，由 `routing_weights_by_row` 与 `permuted_rows_of` 生成 `row_of_slot` 和 `permuted_weights` 对齐二次置换；`per_expert_output_norm` 在 ETP 下 `fused_w2` 输出为部分和，必须断言 `expert_tp_size == 1`。

## 3. `torch.compile` 与 FP8 Linear / GroupedLinear

- **`TileWiseFloat8Linear` 强维度与输入约束**（`float8/float8_linear_tile_wise.py:46-91,154`、`float8/float8_linear_tensor_wise.py:63`）：
  - 仅对 `dim=0` 做 `pad_for_fsdp`，从不对 `dim=1`（`in_features`）做 pad，**强制要求 `in_features % 128 == 0`**；低秩投影（如 `rank=16/64`、mHC 投影）禁止传入 `float8_cfg`，遇到不合法维度须构造期 fail-fast 报错（不静默回退 BF16）；
  - 写死 `assert x.shape[0] == 1` 且输出沿用 `x.dtype`：4-stream mHC、ViT 2D 张量与 FP32 残差流禁止直接喂入 `TileWiseFloat8Linear`。
- **`Float8Handler` 单 Mesh 假设**（`float8/float8_handler.py:123-224`）：当前 `pad_for_fsdp` 与 `build_reduce_mesh` 假定单一 `fsdp_mesh`，接入 `dp2ep` 双 mesh 时须按各参数实际 `DTensor.device_mesh` 分组。
- **`MoEBlock.forward` 禁止数据依赖 shape**（`module/grouped_linear/moe_group_linear.py:172`）：`fullgraph=True` 内不可使用 `repeat_interleave(tokens_per_expert)`，per-expert bias/norm 须写 `torch.library.custom_op` Triton kernel 或移到编译边界外。

## 4. Attention 与 MTP

- **`MHA` `with_sink=True` + SP 未切片 Bug**（`module/attention/mha.py:397-402`）：Ulysses all-to-all 已按 `scatter_dim=1` 切分 Q heads，但 `kwargs["s_aux"] = sinks` 未按 `sp_rank` 切片 `self.sinks`（应切 `[sp_rank * local_q : (sp_rank + 1) * local_q]`）；涉及 sink 注意力模型开 SP 必须修复并补 SP=2 vs SP=1 回归。
- **`MTPBlock` 双字段共存冗余通信**（`module/mtp/mtp_block.py:299-339`、`module/mtp/utils.py:146-166`）：`MTPBlock` 已优先消费 `inputs_embeds`，但若 `input_ids` 与 `inputs_embeds` 同时存在且 `use_local_future_embeddings=False`，`roll_sequence_context` 会对两者都执行 `all_gather + roll`，修改时应跳过无用的 `raw_input_ids` 通信。
- **`LMHead` 与 Loss 解耦**（`module/head/lm_head.py:32-52`）：传入 `loss_ctx` 时 `LMHead` 不执行 `F.linear`，直接下发 `(hidden_states, w, b)` 给各 Loss 类；任何头端 logits 后处理不得只写在 `LMHead.forward` 的 `loss_ctx is None` 分支，否则训推不一致。

## 5. `MoEFFN` 线性前向与 Domino 编排（Stage 1 PR 1.2）

- **线性 PyTorch `forward`，严禁回调反转**：`MoEFFN` 作为普通 `nn.Module` 挂在 `layer.mlp`；单批在层 `forward` 内直接调 `self.mlp(ffn_in, seq_ctx, ...)`（`MoEFFN.forward` 返回 `(out, router_results)`，`return_split=True` 时 `out=(routed, shared)`），**严禁恢复 `MoEFFN.execute`/`pre_fn`/`post_fn`/`PreMoEOutput`/`run_domino`**——否则 `mlp` 的 forward hook / Profiler / FSDP 子模块钩子会把 `self_attn` 卷入作用域。`reuse_during_recompute` 留在 `fullgraph=True` 外并传稳定 callable。
- **`_run_tickets` 显存与重叠双分支（`-238 MiB` 护栏，`8e736ce23`）**：
  - 同步 `async_op=False`（单批 `forward` 调 `_run_tickets(..., async_op=False)`）：每票先 `combine(async_op=False)` → `combine_postprocess(async_op=False)` → **`del combined`** → `shared_experts_forward(shared_input or ffn_input)`；**绝不让 `combined` 活过 `shared_experts_forward`**。
  - 异步 `async_op=True`（`forward_domino`）：保留 Loop C 一次性发射全部 `combine(async_op=True)` 并与全部 `shared_experts_forward` 重叠，再进 Loop D 逐票 `combine_postprocess(async_op=True)`。
  - 后处理统一走可 `fullgraph=True` 融合的 `_combine_epilogue(routed, shared)`：`shared is None and hidden_factor == 1.0` 原样返回 `routed`（零分配），`shared` 非 `None` 先加 `shared`，且仅在 `self.hidden_factor != 1.0` 时乘 `hidden_factor`（`==1.0` 不乘 `1.0`，零额外分配且逐位一致）；`route`/`pre_dispatch`/`forward` 允许 `seq_ctx=None`（跳过 `rollout_routed_experts` 回放，直调 `gate(x, None, **router_kwargs)`，供无 `SequenceContext` 的草稿阶段调用）。
  - EP/ETP（`_is_ep_or_etp`：`ep_size > 1 or expert_tp_size > 1`）下进 `MoEBlock.forward`（`self.experts`）前，对 `post["hidden_states"]` 与非 `None` 的 `post["permuted_weights"]` 标 `torch._dynamo.mark_dynamic(..., 0)`；`MoEFFN.{route, shared_experts_forward, _combine_epilogue}` 与 `MoEBlock.forward` 保持方法级 `fullgraph=True` 可编译契约（`CompileResolver` 实例级绑定与全仓 `compile_cfg` 切换分别留 Stage 2 PR 2.1 / PR 2.2）。
- **层级 Domino 与显式交接类型**（均在 `module/decoder_layer/moe_ffn.py` 并从 `decoder_layer/__init__.py` 导出，零 `xtuner.v1.model` 依赖）：
  - `forward_domino_moe_layer(mlp, hidden_states_list, *, seq_ctx_list, position_embeddings_list, before_mlp, after_mlp, layer_ctx_list=None, return_split=False)` 统一编排：Loop A 交错 `before_mlp` 与 `mlp.pre_dispatch(..., async_op=True)`，再 `mlp.forward_domino` → `after_mlp`；函数内**直接读 `PreMLPStep` 字段，0 处 `getattr`**。
  - 无 ETP 的 `NaiveDispatcher`（`isinstance(mlp.dispatcher, NaiveDispatcher) and mlp.dispatcher._expert_tp is None`）不支持 `async_op=True`，由 `forward_domino_moe_layer` 统一走逐微批同步 `mlp(...)` 回退；**不得用 `try/except NotImplementedError` 吞掉 `TorchAll2AllDispatcher` RWA 的 `async_op=True` fail-fast**。
  - `LayerForwardOutput` 与 `DispatchTicket` 必须是 **`NamedTuple`**（原生 PyTree 暴露张量叶子且非 dataclass，可安全跨重入 AC 与 FSDP2）；`PreMLPStep[StateT]` 必须是纯 **`__slots__`**（非 `@dataclass`）并在 `__init__` 显式声明关键字参数，拼错参数名（如 `route_kwargs=`）构造期直接 `TypeError`。
