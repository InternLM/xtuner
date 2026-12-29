# XTuner v1 `module_core/` 纯模块核心域（Rank 3）

Rank 3 纯血层与分布式原语，只依赖 `ops_core(1)`/`ops(2)`，上游为 `module(4)`/`model_core(5)`/`model_hf(6)`/`model(7)`。
横向变体见 [module/README.md](../module/README.md)，执行域见 [model_core/README.md](../model_core/README.md)，算子层见
[ops_core/README.md](../ops_core/README.md) 与 [ops/README.md](../ops/README.md)。

## 1. Rank 3 边界铁律（`R1`/`R4`/`R9`/`R11`/`R12`/`R13`）

- 本包（含函数体与 `TYPE_CHECKING` 均零导入）：禁 `model*`/Rank 4 `module` 上行、`transformers`/`safetensors`（`R1`/`R11`）、
  零模型族 import 或模型名分支（`R9`）、零模型私有目录（`R13`）。
- 全部 `__init__.py` 静态导出、零模块级 `__getattr__`（`R12`）；公共文件顶层零裸可选加速器依赖（`R4`，`deep_ep`/
  `triton` 仅函数体懒导入）；旧 `module/**` 仅外部垫片（`R15`）。

## 2. `BaseMoEDecoderLayer`、`StandardDecoderLayer` 与 `PlainResidual`

- `BaseMoEDecoderLayer(DecoderLayerContract)`（`decoder_layer/standard_decoder_layer.py`）统一单批与无回调 Domino（保留
  `_before_mlp`/`_after_mlp` 供编译）；`StandardDecoderLayer(BaseMoEDecoderLayer)` 组合注意力、`attn_residual`/
  `mlp_residual`、`self.mlp` 与 post norm，仅注册非 `None` 槽位；禁旧 `*DecoderLayer`（`R6`）。
- `LayerForwardOutput(NamedTuple)`（`hidden_states`/`router_results`/`next_carry`/`tap_feature`，定义于
  `contract.py`，非 dataclass）；`MoEInput(NamedTuple)` 供 `_before_mlp`→`MoEFFN` 直读；`DecoderLayerContract` 暴露
  `supports_fullgraph_compile`、`activation_checkpoint_override` 与 `fsdp_cast_forward_inputs`。
- `AttentionOutput(NamedTuple)`：`projected_output`/`raw_output`/`softmax_lse`/`attn_logits`/`layer_extra`。
- `StandardDecoderLayerConfig` 组合 `attention`/`norm_cfg`/`mlp_cfg`/`moe_ffn_cfg`/`residual_cfg` `.build(...)`；
  `ResidualConnector`/`PlainResidual` 自拥参数、`init_weights()`、`fp32_param_names`、`norm_eps`（禁 `attach_params`）。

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
- 单批由 `BaseMoEDecoderLayer` 直调 `self.mlp(...)`；`MoEFFN` 只暴露 `supports_async_domino`/`pre_dispatch`/
  `forward_domino`，禁回调反转及 `PreMLPStep`/`forward_domino_moe_layer`（`R6`/`CORE-DEEP-2`）。同步先 `combine`→
  `combine_postprocess`→**`del combined`**→`shared_experts_forward`；异步重叠 `combine(async_op=True)` 与共享专家，
  合并走 `_combine_epilogue`。

## 4. Domino、Dispatcher、Linear/FP8 与 `LMHead`

- 微批 `list[Tensor]` 由 `BaseMoEDecoderLayer.forward` 无回调编排：`not supports_async_domino` 回退单批同步，否则
  Loop A 交错 `_before_mlp` + `pre_dispatch(async_op=True)` → `forward_domino` → `_after_mlp`；dispatcher 键恒存在。
- `router_weight_in_activation=True`：各 dispatcher 在专家激活内乘 `permuted_weights` 并以 FP32 归约只舍入一次；
  `AGRS` 权重走可微 `_WeightsAllToAll`；`TorchAll2All` 用 `all_to_all_single_autograd` 并对齐二次置换。
- `build_linear` 对 TileWise FP8 构造期 fail-fast：`in_features % 128 == 0` 且仅收 3D `[1, seq, din]`，否则
  `ValueError` 提示 `float8_cfg=None`。
- `LMHead` 有 `loss_ctx` 时直接交给 `loss_ctx.forward(hidden_states, w, b)` 并透传全部 Loss 类；`ChunkLoss` 只对
  `(hidden_states, weight)` 求梯度；MoE `AuxLoss` 异构专家数按 shape 分组计算。
