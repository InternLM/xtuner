# XTuner v1 `model_hf/` 共享 HuggingFace 防腐层（Rank 6）

Rank 6 共享 HF ACL：唯一持有 HF 键映射、Day-0 `config.json`、safetensors 读写、反量化与 RL 权重导出状态。新模型不得
修改本包（单测在只读区 `tests/model_hf/`）。依赖方向：`model_core(5) < model_hf(6) < model(7)`；只可向下 import
`model_core`/`module`/`ops`/`ops_core` 与 `transformers`/`safetensors`；禁具体模型名分支（`R9`）。执行域见
[model_core/README.md](../model_core/README.md)，家族写区见 [model/README.md](../model/README.md)。

## 1. `CheckpointIO` 与绑定（D1）

- `CheckpointIO`（`checkpoint_io.py`）实现 `CheckpointService`，独占 `hf_weight_adapter`/`hf_key_mapping`/
  `head_policy`/`raw_hf_config`/`weight_dequantizer`/`_hf_path`/`load_spec_mapping` 与异步句柄；`BaseModel` 只经
  `self._checkpoint_io` 薄委托。
- 绑定入口（`__init__.py` 静态导出、零 `__getattr__`，`R12`）：`bind_hf_checkpoint_io(model, *, adapter=None,
  dequantizer=None, raw_hf_config=None, hf_key_mapping=None)` 与 `bind_compose_checkpoint_io(model, ...)`；模型/塔在
  `__init__` 绑定后 `super().__init__(config, checkpoint_io=...)`，随后 `_init_load_spec()` 生效。

## 2. F1 逐切片双射与 checkpoint 索引核对

- `validate_weight_mapping_bijection(load_specs=None, params=None, tie_word_embeddings=None)`：0-VRAM 建立
  `hf_key -> (runtime_name, slice_idx)` 双射，拦截跨参数与同参数融合切片撞键；唯一豁免为
  `tie_word_embeddings=True` 且 `prev_slice == slice_idx` 且 `p_prev is p_cur`；真实参数映射空键 `[]` 直接
  `ValueError`（仅 buffer 可跳过导出）。
- `init_load_spec()` 写 `load_spec_mapping` 前后各校验一次；`_write_shards_and_report` 落盘前再校验；改键/`LoadSpec`
  后须验证 HF round-trip 与 RL `WeightIterator`。
- `validate_against_checkpoint_index(keys, *, allowed_missing=None, allowed_extra=None)` 先校验双射，再报告
  `missing`/`unexpected` 并抛 `RuntimeError`；`weight_dequantizer.companion_keys` 自动豁免多余键。`from_hf` 按
  `hf_key_mapping`（最长正则优先）解析部署前缀；多塔严格加载汇总各塔预期键并拒绝索引余键，返回
  `(loaded, unloaded, missing)`。

## 3. F2 单次写出报告与分作用域量化清理

- `save_hf` 在写 safetensors 的**同一遍张量遍历**收集 `weight_map` 与导出 dtype，返回冻结 `TowerExportReport`
  （含 `weight_map`/`quantized_keys`/`paired_scale_keys`/`dtypes`）并缓存到 `last_export_report`。
- `build_tower_export_report` 只按真实量化 dtype（`_QUANTIZED_DTYPES`）与 `companion_keys`/`.weight` 配对计算量化键；
  **严禁** `.endswith(".scale")` 猜量化（防 FP32 `hc_attn.scale` 误判）。
- `ComposeCheckpointIO.save_hf` 遍历 `named_towers()` 合并为 `ExportedWeightReport`，跨塔重复 HF 键直接 `ValueError`；
  `async_save_hf` 跨塔判重必须在 `_all_gather_async_hf_object` 后统一抛错，禁单 rank 提前挂死。
- `export_hf_config_dict(raw_config, report)` 与 `CheckpointIO`/`ComposeCheckpointIO` 同名方法先调用各配置
  `patch_hf_config_for_export`（按导出 `weight_map` 对齐 MTP/草稿字段），再走 `_apply_scoped_quantization_cleanup`；
  `_write_hf_index_and_config` 写 `config.json` 前统一内存调用。

## 4. F4 `load_raw_hf_config`、D3 `HFHeadPolicy` 与适配器

- `load_raw_hf_config(source)`：单次解析 `os.PathLike`（目录拼 `config.json`、文件直读，**绝不对 `Path` 调
  `.strip()`**）、`str`（`{` 开头按 JSON，否则按路径）、`bytes` 与 `Mapping`（深拷贝）；非 `dict` JSON 抛
  `ValueError`、非法类型 `TypeError`。
- `HFHeadPolicy` 负责键映射、actor 拒绝 `value_head`、critic 缺头时 `HeadLoadPlan` 回退与 `Normal(0, 1/(hidden+1))`
  初始化；`value_head` 模式抑制 `tie_word_embeddings` 改写。
- `StandardHFWeightAdapter`（`to_hf_key_list`/`hf_tensor_to_canonical`/`param_to_safetensor`）：声明 `prefix`、
  `expert_layout`（`per_expert_split`/`stacked_3d_*`）、`expert_proj_names`、`is_gated`、`n_routed_experts`、
  `tie_word_embeddings`、`mtp_rule` 等；运行时专家键统一 `.mlp.experts.fused_w1w3`（`mlp.gate`），转置只走张量方法。
- `MTPKeyRule`：`mode` 取 `append_after_backbone`/`mtp_prefix`/`direct_mtp_stages`（支持 DSpark `mtp.{k}.*`）；
  私有反量化器经 `model_hf/dequant.py` 声明 `companion_keys`。
- pre-3B DCP：`assert_dcp_dir_not_pre_3b_legacy`/`assert_dcp_not_pre_3b_legacy` 在 `dcp.load` 前拒绝旧扁平
  `layers.N.(experts|gate|shared_experts)` 或 `hc_*` 键，抛 `RuntimeError` 指引改用 `from_hf`。
