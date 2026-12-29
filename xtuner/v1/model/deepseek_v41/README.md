# DeepSeek-V4.1 家族包（`model/deepseek_v41/`）

Rank 7 自包含家族包：文本 MoE + 视觉 Compose、CSA² + `SinglePassHC` 非标层、DSpark 并行草稿头、Engram 条件记忆与私有
路由/反量化全部纵向收拢于此。共享约束见 [../../model/README.md](../../model/README.md)、
[../../model_core/README.md](../../model_core/README.md)、[../../model_hf/README.md](../../model_hf/README.md) 与
[../../module/README.md](../../module/README.md)。新 VLM 模板。

## 1. 文件地图与边界

- 入口：`__init__.py`/`config.py`/`text.py`/`modeling.py`；顶层 `model_registry.py` 按
  `model_type == "deepseek_v41"` 分发到 `DeepseekV41Config`；不写 `model/__init__.py`。
- 私有部件：`decoder_layer.py`/`csa2/`/`ops/`/`router.py`/`dspark.py`/`engram*.py`/`engram_io.py`/
  `vision.py`/`aligner.py`/`weight_dequant.py`。
- 跨层状态：只读 `CSA2StaticMeta`（`__slots__`）与纯张量 `CSA2Carry`，无 `@dataclass` 重建。
- 可 import `model_hf`/`model_core`/`module`/`module_core`/`ops`/`ops_core`；禁他族私有 `ops/`（`R3`）。

## 2. 组合式 `DeepseekV41DecoderLayer` 契约

- 组合 `MoEFFN`（`self.mlp`，`gate_override` 注入 `DeepseekV41Gate` 支持 `vision_bias`/`image_mask`）、`SinglePassHC`
  （`attn_hc`/`ffn_hc`）与 `CSA2Attention`（`self_attn`），继承 `DecoderLayerContract`；不定义自身 `init_weights`。
  `vision_bias=True` 持 `e_score_correction_bias_vl`（仅选专家、权重取不加偏置分数，与 `use_grouped_router` 互斥）。
- `SinglePassHC`：FP32 预测 `(pre, post, comb)`，`pre(x, incoming_pre=...)` 优先用上游 `incoming_pre`；Sinkhorn 复用
  `mhc.sinkhorn_normalize`/`hc_post`；`fn/base/scale` 钉 FP32 落盘，`fn` 归 Muon 2D，`projection_block_size` 固定
  GEMM 行分块保 SP 不变性。
- 跨层只传 `layer_ctx: DeepseekV41LayerCtx`（`NamedTuple`，`StackHooks.build_layer_ctx` 注入）；单批要求
  `seq_ctx: SequenceContext` 且非 list；`LayerCtx`/`LayerExtra` 保持 `NamedTuple`（原生 PyTree 保 AC 梯度，
  非 dataclass 防 FSDP2 replace）。
- 单批 `forward` 内联 `self.mlp.prepare_single_input` → `_before_mlp`（`PreMLPStep`）→ `self.mlp(...)` → `_after_mlp`；
  微批委派 `forward_domino_moe_layer`；只读 `static_meta.plan` 在 `_before_mlp` 内取出供 `_after_mlp` 还原路由布局。
- `mm_token_type_ids` 顶层保持 `ModalityId`（0=TEXT/1=IMAGE/2=VIDEO/3=AUDIO）；V4.1 原生 `-1..3` 标记放
  `V41ImageMarkersExtra`（`ContextExtra`），绝不写顶层 `token_types`/`v41_image_markers`。

## 3. DSpark 并行草稿头（`dspark.py`）

- 三阶段五 token 并行草稿（`mtp.0`..`mtp.2`）：`DeepseekV41MTPStage` 复用上述层；Stage 0 持 `main_proj`/`main_norm`，
  末段持 `norm`/`markov_head`/`confidence_head`；挂 `DeepseekV41DSpark(nn.ModuleList, DraftHead)` 于 `self.mtp`，
  保持 `mtp.{i}.*` 键名。Muon 角色：`markov_head.embed.weight`→`embedding`、`markov_head.head.weight`→`lm_head`、
  `confidence_head.proj.weight`→`adamw`。
- 草稿 Loss 只监督文本位置：优先 `mm_token_type_ids == ModalityId.TEXT`，缺失且有非文本媒体标记时抛 `ValueError`；
  padding 也是 `TEXT`，`num_padding > 0` 时先取文本位置与 `doc_ids >= 0` 交再屏蔽 `token_loss_mask`；草稿 `forward`
  内联 `self.mlp(...)`（`seq_ctx=None` 跳过路由回放），禁回调反转。

## 4. Engram、量化与 HF 保存（F2 / D16）

- Engram v2（`engram*.py`）：N-gram 哈希残差记忆查表，按 `routing_policy`（`auto` 以 2 GiB 分流 `intra_group_fsdp` /
  `hierarchical_all2all`）+ 跳前去重 + AC 零重算查表 + 跨层预取 + SP halo 运行；`HasLogicalRows` 支持跨拓扑 DCP，
  `prepare_hf_save_params` 流式写单键 safetensors。
- 量化清理与草稿配置对齐在写 `config.json` 前内存执行（`patch_hf_config_for_export`）；默认 6 区域编译见
  `DEEPSEEK_V41_COMPILE_CFG`。

## 5. 外部只读 `dsv41-alignment-handoff` 兼容（D15）

以下 5 条导入路径永久保留、零修改 harness：
1. `from xtuner.v1.model.compose.deepseek_v41 import DeepseekV41BaseConfig`（冻结纯 re-export 桥，仓内禁 import）。
2. `from xtuner.v1.model import DeepseekV41Config, get_model_config_from_hf`。
3. `from xtuner._testing.deepseek_v41_torch_moe import torch_moe_path`。
4. `from xtuner.v1.engine.train_engine import TrainEngine`。
5. `from xtuner.v1.datasets.mllm_tokenize_fn.deepseek_v41_vl_tokenize_fn import ...`。
