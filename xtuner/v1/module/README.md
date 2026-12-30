# XTuner v1 `module/` 核心原语与横向组件（Rank 3–4）

三顶层包 7 级子路径 DAG 中间层：`ops(1–2) < module Rank-3 核心原语(3) < module Rank-4 横向变体(4) < model/core(5) < model/hf(6) < model(7)`。
算子层见 [ops/README.md](../ops/README.md)，执行域见 [model/core/README.md](../model/core/README.md)，DeepSeek-V4.1 私有层见 [model/deepseek_v41/README.md](../model/deepseek_v41/README.md)。

## 1. Rank 3 核心原语 vs Rank 4 横向变体

- **Rank 3 只读核心原语**（新模型禁改，单测在 `tests/module/core/`，零 HF 导入 `R11`）：
  - `linear/`（含 FP8/TileWise 线性层）、`grouped_linear/`、`rms_norm/`、`head/`（`LMHead`）、`dispatcher/`（Naive/DeepEP/AGRS/TorchAll2All，`router_weight_in_activation` 复单次排序 `ops.moe.protocol`）、`decoder_layer/`（`StandardDecoderLayer`/`DecoderLayerContract`/`DenseMLP`/`MoEFFN`/`MoEBlock`/`PlainResidual`/`Router`/`DraftHead`）、`rope/protocol.py`（`RoPEConfig`/`BaseRotaryEmbedding`/`DefaultRoPEConfig`）。
- **Rank 4 横向可复用变体**：`attention/`、`router/`、`residual/`、`mtp/`、`rope/rope.py`；仅可向下 import Rank 1–3 与外部库。
- 全包任意位置**零** `xtuner.v1.model*` 导入（`R1` 零白名单），禁止模型私有目录或模型名分支（`R9`/`R13`）；模型私有逻辑归 `model/<family>/` 并经 `gate_override`/`attn_op_override`/`StackHooks` 注入。
- 全部 `__init__.py` 纯静态导出、零模块级 `__getattr__`（`R12`）；Pydantic 配置声明 `ConfigDict(extra="forbid")`。

## 2. Rank 3 核心层与 MoE 契约（`CORE-DEEP-2`）

- `StandardDecoderLayer(DecoderLayerContract)` 统一 Dense/MoE/混合/4-Norm/单算子/mHC 层；`forward` 同步内联完成单批前向，返回 PyTree `LayerForwardOutput(NamedTuple)`，Domino 重叠直调 `MoEFFN.pre_dispatch`/`forward_domino`（零回调反转）。
- `MoEFFN` 挂于 `layer.mlp`（与 `DenseMLP` 及 HF `.mlp.` 对齐），仅收 `dispatcher` 与 `is_ep_enabled`，彻底解耦 `model.core.MoERuntime`；路由专家始终经 `self.experts(...)` 调用以保留 FSDP2 `dp2ep` unshard/reshard 边界。
- `ResidualConnector`（`PlainResidual` / `HyperConnection` / `SinglePassHC`）自持参数、`init_weights()` 与 `fp32_param_names`，禁止父层参数注入。
- `DraftHead` 协议解耦顺序 `MTPBlock` 与并行草稿头（DSpark/EAGLE-3）。

## 3. Rank 4 横向变体

- `attention/`：`mha.py`/`mla.py`/`kda.py`/`gated_deltanet.py` 统一返回 `AttentionOutput(NamedTuple)`；`MHAConfig`/`MLAConfig` 构造期解析 `attn_op`（`attn_op_override` 直传、`XTUNER_HF_IMPL=true` 切 `oracle_op()`）；`kda`/`gated_deltanet` 声明 `supports_fullgraph_compile=False` 时仅局部降级编译；私有 `CSA2Attention` 在 `model/deepseek_v41/csa2/`。
- `router/`：`GreedyRouter` 与 `NoAuxRouter`（`supports_bias_update=True`、`update_bias()` 与分组路由）继承 `Router`；私有路由经 `MoEFFN(gate_override=...)` 挂载。
- `residual/`：`MHCConfig`/Sinkhorn/`hc_pre`/`hc_post` 与 `HyperConnection`/`SinglePassHC`；`fp32_param_names` 钉 FP32 落盘（`fn` 归 Muon 2D）。
- `mtp/`：`MTPConfig(DraftHeadConfig).build(...)` 与 `MTPBlock(DraftHead)`，透传 `n_routed_experts`/`num_experts_per_tok`，`roll_sequence_context` 走 `SequenceContext.slice_sp_tokens`。
- `rope/rope.py`：`RopeParametersConfig(DefaultRoPEConfig)`、`RotaryEmbedding`/`FourierEmbedding`/`InterleavedMRoPEEmbedding`；VL 专属 RoPE 在 `model/qwen3_vl/`。

## 4. 验证入口

- 提交前运行 `python .dev_scripts/check_model_boundaries.py` 与 `pytest tests/module/ --durations=0`。
