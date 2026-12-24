# XTuner v1 共享模块契约与防踩坑清单

修改 `xtuner/v1/module/`（`attention/`、`dispatcher/`、`decoder_layer/`、`linear/`、`grouped_linear/`、`mtp/`、`head/`、`router/`）或 `xtuner/v1/float8/` 时，先核对以下边界与源码实坑（模型层 FSDP/SP/Offload 坑见 [model/README.md](../model/README.md)）。

## 1. 模块边界（零反向依赖）

- `xtuner/v1/module/` 与 `xtuner/v1/ops/` **严禁反向 import `xtuner/v1/model/`**，也不得为单个模型往共享 `router/`、`ops/` 塞布尔开关或模型专用反量化逻辑（单模型特化通过子类或注入槽位留在 `xtuner/v1/model/<family>/`）。

## 2. EP Dispatcher 与 Expert TP（ETP）

- **Dynamo 禁用 optional-key `TypedDict`**（`module/dispatcher/base.py:192`）：`PreDispatchResult` / `DispatchResult` / `PostDispatchResult` 等所有返回 `TypedDict` 的键必须始终存在（未启用时显式填 `None`），否则 `torch.compile` 构图失败。
- **`router_weight_in_activation` 逐 Dispatcher 梯度契约**：
  - `Naive`（含 ETP `expert_tp.py:278-282`）与 `DeepEP`（`deepep.py:112-165`）已在 `dispatch` 搬运可微 `topk_weights`，前移至激活乘法且 `combine_preprocess` 传 `probs=None` 与 ETP 数学等价且零额外通信；
  - **`AGRS` 隐蔽梯度断链坑**（`module/dispatcher/agrs.py:122-161,316-323`）：现网 `AGRS` 对 `topk_weights` 用的是**不可微** raw `dist.all_to_all_single` 且 `_AsyncDispatch.backward` 直接返回 `None`；若前移权重乘法到激活，**必须把 `topk_weights` `all_to_all_single` 包进可微 `autograd.Function`（补反向 `all_to_all_single`）**，否则 router 梯度静默全 0；
  - `TorchAll2All`（`module/dispatcher/torch_all2all.py:664-680`）当前在源 rank `combine_postprocess` 才乘 `topk_weights`，支持激活内加权须在 `dispatch` 补轻量可微 `all_to_all` 或显式 `NotImplementedError` 拦截。
- **单次排序与 ETP 互斥项**：激活内加权须复用同一 `row_ids_map`（禁止 3× 冗余 `argsort` 与隐式 C++ tie-break 赌注）；`per_expert_output_norm` 在 ETP 下 `fused_w2` 输出为部分和，必须断言 `expert_tp_size == 1`。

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
