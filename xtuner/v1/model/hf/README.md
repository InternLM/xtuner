# XTuner v1 `model/hf/` 共享 HuggingFace 防腐层（Rank 6）

Rank 6 共享 HF ACL：唯一持有 HF 键映射、Day-0 `config.json`、safetensors 读写、反量化与 RL 导出状态；新模型禁改本包（单测在 `tests/model/hf/`）。
DAG：`ops(1–2) < module(3–4) < model/core(5) < model/hf(6) < model(7)`，禁模型名分支（`R9`）。
执行域见 [core/README.md](../core/README.md)，写区见 [model/README.md](../README.md)。

## 1. `CheckpointIO` 拆分与绑定（D1）

- `CheckpointIO`（`checkpoint_io.py`，同步 I/O + F1）实现 `CheckpointService`，拆出 `async_save.py`（异步快照/锁/Gloo）、`compose_io.py`（`ComposeCheckpointIO`）、`save_buckets.py`（桶流式写出 + F2 清理）；独占 `hf_weight_adapter`/`hf_key_mapping`/`head_policy`/`raw_hf_config`/`weight_dequantizer`/`_hf_path`/`load_spec_mapping`，`BaseModel` 仅薄委托 `self._checkpoint_io`。
- 绑定入口（`__init__.py` 静态导出、零 `__getattr__`，`R12`）：`bind_hf_checkpoint_io` 与 `bind_compose_checkpoint_io`；绑定后调 `_notify_weights_rematerialized()` 刷新 `load_spec`。
- `HFWeightStreamService`（`stream_service.py`，D1）扩展 `CheckpointService`，提供 `iter_hf_buckets`/`iter_layer_hf_batches` 与 HF 导出接口供 RL `WeightIterator` 使用（Rank 5 不持有）。
- 加载线程解耦：`from_hf`/`prepare_hf`/`materialize_prepared_hf` 用 `hf_load_cpu_threads()`（`XTUNER_HF_LOAD_THREADS`，默认 `min(16, affinity, host//LOCAL_WORLD_SIZE)`，`'0'`/`'off'` 禁用）临时提升 PyTorch CPU 线程并在 `finally` 恢复，避免 `OMP=16` 留驻训练步争用 CPU。

## 2. F1 逐切片双射与 checkpoint 索引核对

- `validate_weight_mapping_bijection(load_specs=None, params=None, tie_word_embeddings=None)`：0-VRAM 建立 `hf_key -> (runtime_name, slice_idx)` 双射，拦截跨参数与融合切片撞键；唯一豁免为 `tie_word_embeddings=True` 且 `prev_slice == slice_idx` 且 `p_prev is p_cur`；真实参数映射空键 `[]` 抛 `ValueError`。
- `init_load_spec()` 写 `load_spec_mapping` 前后各校验一次；`_write_shards_and_report` 落盘前再校验；改键/`LoadSpec` 后须验证 HF round-trip 与 RL `WeightIterator`。
- `validate_against_checkpoint_index(keys, *, allowed_missing=None, allowed_extra=None)` 先验双射再报 `missing`/`unexpected` 抛 `RuntimeError`；`weight_dequantizer.companion_keys` 自动豁免多余键。`from_hf` 按 `hf_key_mapping`（最长正则优先）解析部署前缀；多塔严格加载汇总各塔预期键并拒绝余键。

## 3. F2 单次写出报告与分作用域量化清理

- `save_hf` 在写 safetensors 的**同一遍张量遍历**收集 `weight_map` 与导出 dtype，返回冻结 `TowerExportReport`（`weight_map`/`quantized_keys`/`paired_scale_keys`/`dtypes`）并缓存到 `last_export_report`。
- `build_tower_export_report` 只按真实量化 dtype（`_QUANTIZED_DTYPES`）与 `companion_keys`/`.weight` 配对判定量化键；**严禁** `.endswith(".scale")` 猜量化（防 FP32 `hc_attn.scale` 误判）。
- `ComposeCheckpointIO.save_hf` 遍历 `named_towers()` 合并为 `ExportedWeightReport`，跨塔重键抛 `ValueError`；`async_save_hf` 跨塔判重须在 `_all_gather_async_hf_object` 后统一抛错，禁单 rank 提前挂死。
- `export_hf_config_dict(raw_config, report)` 先调 `patch_hf_config_for_export`（按 `weight_map` 对齐 MTP/草稿），再走 `_apply_scoped_quantization_cleanup`；写 `config.json` 前统一内存调用。

## 4. F4 `load_raw_hf_config`、D3 `HFHeadPolicy` 与适配器

- `load_raw_hf_config(source)`：单次解析 `os.PathLike`（目录拼 `config.json`、**禁对 `Path` 调 `.strip()`**）、`str`（`{` 开头按 JSON，否则路径）、`bytes`/`Mapping`（深拷贝）；非 `dict` 抛 `ValueError`、非法类型 `TypeError`。
- `HFHeadPolicy` 负责键映射、actor 拒 `value_head`、critic 缺头回退 `HeadLoadPlan` 与 `Normal(0, 1/(hidden+1))` 初始化；`value_head` 模式抑制 `tie_word_embeddings` 改写。
- `StandardHFWeightAdapter` 声明 `prefix`/`expert_layout`/`expert_proj_names`/`is_gated`/`n_routed_experts`/`tie_word_embeddings`/`mtp_rule`；运行时专家键统一 `.mlp.experts.fused_w1w3`（`mlp.gate`），转置只走张量方法。
- `MTPKeyRule` 支持 `append_after_backbone`/`mtp_prefix`/`direct_mtp_stages`；反量化协议位于 `ops/base.py`（`WeightDequantizer`）+ `ops/quant/`，私有反量化器声明 `companion_keys`。
- pre-3B DCP：`assert_dcp_dir_not_pre_3b_legacy`/`assert_dcp_not_pre_3b_legacy` 在 `dcp.load` 前拒绝旧扁平 `layers.N.(experts|gate|shared_experts)` 或 `hc_*` 键并指引改用 `from_hf`。
