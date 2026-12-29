# XTuner v1 `module/` 横向扩展组件（Rank 4）

Rank 4 横向可插拔变体层：`module_core(3) < module(4) < model_core(5)`。标准层/MoE/残差/Router 协议/Dispatcher/
Linear/FP8/`LMHead` 不变量见 [module_core/README.md](../module_core/README.md)；执行域见
[model_core/README.md](../model_core/README.md)，DeepSeek-V4.1 专属层/DSpark/Engram 见
[model/deepseek_v41/README.md](../model/deepseek_v41/README.md)，L1 算子契约见 [ops/README.md](../ops/README.md) 与
[ops_core/README.md](../ops_core/README.md)。

## 1. Rank 4 边界与目录归属

- 模块顶层与函数体内均**零** import `xtuner.v1.model*`（`R1` 零白名单）；只可向下 import `module_core`/`ops`/`ops_core`
  与外部库（`R11` 仅约束 `*_core`）。
- 全部 `__init__.py` 纯静态导出、零模块级 `__getattr__`（`R12`）；Pydantic 配置类声明 `ConfigDict(extra="forbid")`。
- 只放横向可复用变体（`attention/`/`router/`/`residual/`/`mtp/`/`rope/`）；模型私有偏置、门控或算子走
  `model/<family>/` 子类与 `gate_override`/`attn_op_override`/`StackHooks` 注入槽；`module_core/` 禁模型私有目录（`R13`）。
- 旧 `module/{linear,grouped_linear,rms_norm,dispatcher,decoder_layer}` 垫片已删除，仓内直接 import 规范路径（`R15`）。

## 2. `attention/`（MHA / MLA / KDA / GDN）

- `attention/__init__.py` 重导出 `module_core` 规范 `AttentionOutput(NamedTuple)`（旧 `attn_outputs.py`/`AttnOutputs` 已删除）；
  所有注意力实现统一返回 `AttentionOutput` 供 `StandardDecoderLayer` 消费。
- `mha.py`：`MHAConfig(SelfAttentionConfig).build(...)` 构造期解析/预热 `self.attn_op`（`attn_op_override` 直传），
  `XTUNER_HF_IMPL=true` 经 `oracle_op()` 切回；`with_sink` 在 Ulysses 切 Q heads 后切 `s_aux`。
- `mla.py`：`MLAConfig(SelfAttentionConfig).op_backend` 构造期解析 `self.attn_op`，`forward` 经 `self.attn_op` 分派并透传
  `window_size`（oracle 切 `oracle_op()`）；DSAMLA/NoPEDSAMLA 变体在 `model/glm52`/`model/glm53`。
- `kda.py`/`gated_deltanet.py`：`KDAConfig`/`GatedDeltaNetConfig` 继承 `AttentionConfig`，`.build` 透传 `layer_idx`；
  `supports_fullgraph_compile=False` 时 `CompileResolver` 降级 `fullgraph=False`；FLA/HF 差异经 `use_hf_oracle()` 实时切换
  （KDA `fp32_param_names` 仅 `A_log`/`dt_bias`，卷积权重保持 BF16 落盘）。
- 模型私有 CSA²（`CSA2Attention`/`CSA2Config`）在 `model/deepseek_v41/csa2/`；跨层只读元数据走 `CSA2StaticMeta`，
  纯张量动态状态经 `StackHooks` 组装。

## 3. `router/`、`residual/` 与 `mtp/`

- `router/greedy.py`（`GreedyRouter`/`GreedyRouterConfig`）与 `router/noaux_router.py`（`NoAuxRouter`/
  `NoAuxRouterConfig`，`supports_bias_update=True`、`reset_router_buffers()`/`update_bias()` 与分组路由）继承 `Router`/
  `RouterConfig`；模型私有路由扩展放 `model/<family>/router.py` 经 `MoEFFN(gate_override=...)` 挂载。
- `residual/mhc.py`：`MHCConfig(ResidualConfig)`、共享 Sinkhorn 与 `hc_pre`/`hc_post`。`hyper_connection.py`：
  `HyperConnection`/`SinglePassHC`（`SinglePassHCConfig(MHCConfig)`）继承 `ResidualConnector`，生产走融合 `hc_post`、仅
  `use_hf_oracle()` 走 BF16 舍入参考；`fp32_param_names` 钉 FP32 落盘（`fn` 归 Muon 2D 矩阵角色）。
- `mtp/`：`MTPConfig(DraftHeadConfig).build(...)` 支持 `mtp_layer_cls`/`mtp_block_cls` 覆盖；`MTPBlock(DraftHead)` 挂
  `mtp`/`mtp_block` 插槽，`forward_draft` 在 Domino `lm_head` 前把 `aux_loss` 挂到 mb0 草稿激活并显式传入
  `n_routed_experts`/`num_experts_per_tok`；`roll_sequence_context` 走 `SequenceContext.slice_sp_tokens`。

## 4. `rope/`

- `rope/rope.py`：`RopeParametersConfig(DefaultRoPEConfig)`（`from_hf_config` 兼容 HF `rope_parameters`/旧 `rope_scaling`/
  YARN/FoPE/mrope，`.build(config)` 返回对应 `BaseRotaryEmbedding`）、`RopeScalingConfig.to_rope_config(...)`、
  `RotaryEmbedding`/`FourierEmbedding`/`InterleavedMRoPEEmbedding`、`get_rope_embedding`。
- `rope.py` 零 `xtuner.v1.model*` 导入且不依赖 `RoPEConfigProtocol`；`Qwen3VLTextRotaryEmbedding` /
  `Qwen3VLVisionRotaryEmbedding` 定义在 `model/qwen3_vl/`。
