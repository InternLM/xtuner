# XTuner v1 `module_core/` 纯模块核心域（Rank 3）

Rank 3 纯血层与分布式原语，只依赖 `ops_core(1)`/`ops(2)`，上游为 `module(4)`/`model_core(5)`/`model_hf(6)`/`model(7)`。
横向变体见 [module/README.md](../module/README.md)，执行域见 [model_core/README.md](../model_core/README.md)，算子层见
[ops_core/README.md](../ops_core/README.md) 与 [ops/README.md](../ops/README.md)。

## 1. Rank 3 边界铁律（`R1`/`R4`/`R9`/`R11`/`R12`/`R13`）

- 含函数体（`TYPE_CHECKING` 除外）零 `model*`/Rank 4 `module` 上行导入、零 `transformers`/`safetensors`（`R1`/`R11`）、
  零模型族 import 或模型名分支（`R9`）、零模型私有目录（`R13`）。
- 全部 `__init__.py` 静态导出、零模块级 `__getattr__`（`R12`）；公共文件顶层零裸可选加速器依赖（`R4`，`deep_ep`/
  `triton` 仅函数体懒导入）；旧 `module/**` 仅外部垫片（`R15`）。

## 2. `StandardDecoderLayer`、`AttentionOutput` 与 `PlainResidual`

- 标准层唯一实现 `StandardDecoderLayer(DecoderLayerContract)`（`decoder_layer/standard_decoder_layer.py`），组合可选注意力、
  残差槽 `attn_residual`/`ffn_residual`、`self.mlp`（`DenseMLP`/`MoEFFN`）与 post-subblock norm，只注册非 `None`
  槽位；严禁恢复 `DenseDecoderLayer`/`MoEDecoderLayer`/旧 `*DecoderLayer`（`R6`）。
- 层返回 `LayerForwardOutput`（`NamedTuple`：`hidden_states`/`router_results`/`layer_extra` 等，原生 PyTree 非
  dataclass）；`DecoderLayerContract` 暴露 `supports_fullgraph_compile` 与 `activation_checkpoint_override`。
- `AttentionOutput`（`NamedTuple`）：`projected_output`、`raw_output=None`、`softmax_lse=None`、
  `attn_logits=None`、`layer_extra=None`；`_run_attn` 兼容旧 `AttnOutputs` dict。
- `StandardDecoderLayerConfig` 组合 `attention`/`norm_cfg`/`mlp_cfg`/`moe_ffn_cfg`/`residual_cfg` 并 `.build(...)`；
  `DenseMLPConfig`/`RMSNormConfig`/`MoEFFNConfig` 支持可选 `hidden_size`；`ResidualConnector`/`PlainResidual` 自拥
  参数、`init_weights()`、`fp32_param_names`、`norm_eps`（禁 `attach_params`）；`PreMLPStep` 纯 `__slots__` 非
  dataclass，字段直读零 `getattr`。

## 3. Rank-3 ABC、`MoEFFN` 与 `MoEBlock`

- `contract.py` 定义 `AttentionConfig`/`SelfAttentionConfig`/`Router`/`RouterConfig`/`ResidualConfig` 与
  `RouterResults`（5 键 TypedDict）；`rope.py` 定义零 transformers 的 `RoPEConfig`/`DefaultRoPEConfig`/
  `BaseRotaryEmbedding`/`DefaultRotaryEmbedding`；`draft_head.py` 定义 `DraftHead`/`DraftHeadConfig`/`DraftHeadOutput`；
  `MoEActFn = ActFnOp`；`MoEFFN`/`MoEGate` 只按契约调用 router，零 `module/router/` 导入；`seq_ctx=None` 时直调
  `gate(x, None, ...)`。
- `MoEFFN`（`decoder_layer/moe_ffn.py`）挂 `layer.mlp`，自拥 `gate`（`gate_override`）、`experts`（`MoEBlock`）、
  `shared_experts`、`dispatcher` 与 mesh 参数，**零 `MoERuntime` 依赖**（在 Rank 5）。
- `MoEBlock`（`grouped_linear/moe_block.py`）持 `fused_w1w3`/`fused_w1`/`fused_w2` 与专家激活，必须始终经
  `self.experts(...)` 调用以触发 FSDP2 `dp2ep` unshard/reshard；`forward` 内禁数据依赖 shape。
- 单批在层 `forward` 内联 `self.mlp(ffn_in, seq_ctx, ...)` 返回 `(out, router_results)`；严禁回调反转
  `MoEFFN.execute`/`PreMoEOutput`/`run_domino`（`R6`）。`_run_tickets` 同步每票 `combine` → `combine_postprocess` →
  **`del combined`** → `shared_experts_forward`；异步先发射全部 `combine(async_op=True)` 与 `shared_experts_forward`
  重叠；合并走 `_combine_epilogue(routed, shared)`。

## 4. Domino、Dispatcher、Linear/FP8 与 `LMHead`

- 微批 `list[Tensor]` 由 `forward_domino_moe_layer` 编排 Loop A 并直读 `PreMLPStep`；无 ETP 同步回退在编排器内处理；
  `dispatcher/base.py` 各 TypedDict 键恒存在（未启用填 `None`，禁 optional-key）。
- `router_weight_in_activation=True`：各 dispatcher 在专家激活内乘 `permuted_weights` 并以 FP32 归约只舍入一次；
  `AGRS` 权重走可微 `_WeightsAllToAll`；`TorchAll2All` 用 `all_to_all_single_autograd` 并对齐二次置换。
- `build_linear` 对 TileWise FP8 构造期 fail-fast：`in_features % 128 == 0` 且仅收 3D `[1, seq, din]`，否则
  `ValueError` 提示 `float8_cfg=None`。
- `LMHead` 有 `loss_ctx` 时直接交给 `loss_ctx.forward(hidden_states, w, b)` 并透传全部 Loss 类；`ChunkLoss` 只对
  `(hidden_states, weight)` 求梯度；MoE `AuxLoss` 异构专家数按 shape 分组计算。
