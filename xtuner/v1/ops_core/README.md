# XTuner v1 `ops_core/` 算子纯血底座（Rank 1）

Rank 1 算子底座：`ops_core(1) < ops(2) < module_core(3) < module(4) < model_core(5) < model_hf(6) < model(7)`。本包对
**新模型接入只读**；共享算子族在 Rank 2 [ops/README.md](../ops/README.md)，模型私有 L2 算子在 `model/<family>/ops/`。
上层契约见 [module_core/README.md](../module_core/README.md) 与 [module/README.md](../module/README.md)。

## 1. 边界与导入卫生（`R1`/`R2`/`R4`/`R11`/`R12`/`OPS-R1–R5`）

- 本包（含函数体内，`TYPE_CHECKING` 除外）零 `xtuner.v1.model*`、零 `module*`/`ops` 上行导入（`R1`），零
  `transformers`/`safetensors` 导入（`R11`）；`TorchOracle` 留在 `ops/<family>/`，不放底座。
- 全部 `__init__.py` 静态导出、零模块级 `__getattr__`（`R12`）；公共文件模块顶层零裸可选加速器导入（`triton`/
  `flash_attn`/`fla`/`deep_ep`/`liger_kernel`/`transformer_engine`/`torch_npu` 等，含 `try/except`，`R4/OPS-R2`）。
- 私有 JIT 叶子（`_*.py`、`*_kernels/`、`triton_kernels/`）只允许函数体内懒导入，公共模块顶层不可传递可达。
- 禁 `OP_REGISTRY`/`@register_op`（`OPS-R5`，解析走静态 `match`）；禁 `try/except ImportError` 或裸 `except` 包裹
  内部/相对导入（`OPS-R3`）；零单模型命名 token（空豁免，`R2/OPS-R4`）；仓内直接 import `xtuner.v1.ops_core.*`（`R15`）。

## 2. `base.py`：`OptionalDep`、`OpBackend` 与 `OpBackendConfig`

- `OptionalDep(module_name, *, install_hint, validator=None)`（`__slots__`）：懒导入并缓存 `_loaded`/`_module`/
  `_error`；未预热时在 `torch.compile(fullgraph=True)` 内冷触发抛 `RuntimeError`（先在编译外 `resolve_*_op` 或
  `require_available` 预热）；预热后 Dynamo 无 graph break。`require()` 缺包抛带 `install_hint` 的 `RuntimeError`；
  `reset_cache()` 仅供测试。
- `OpBackend`（`ABC`）：`name`、`supports_fullgraph_compile`、`is_non_differentiable_selection`、
  `is_available(device="cuda")`、`require_available(device="cuda")`、`warmup()`、`oracle_op()`
  （`XTUNER_HF_IMPL` 下返回 HF 真源实现）。
- `OpBackendConfig`（Pydantic `BaseModel`，`extra="forbid", frozen=True`）：10 个选择字段默认 `None`
  （`attn`/`attn_by_layer_type` 及 `attn_for`/`rms_norm`/`causal_conv1d`/`moe_permute`/`group_gemm`/
  `sparse_mla`/`sparse_indexer`/`topk_selector`/`mhc`），配四级合并 `merge_op_choice`/`resolve_backend_choice`
  与 `*BackendName`。`resolve_device_type` 映射 `"auto"`/`None` 至 `get_device()`；`use_hf_oracle()` 实时读
  `XTUNER_HF_IMPL`（`true`/`1`/`yes`/`on`）。

## 3. `comm/` 与懒分发 `tensor_parallel/`（D10）

- `comm/`：`all_to_all_single_autograd`、`ulysses_all_to_all`、`gather_for_sequence_parallel`/
  `split_for_sequence_parallel`、`causal_halo_exchange`/`build_sp_causal_halos`、`foreach_all_gather`，以及
  `deepep_op.py` 的 DeepEP 封装（`OptionalDep` + `_LazySymbol` 隔离 C++ 扩展，缺 `deep_ep` 时 import 不崩溃）。
- `tensor_parallel/`：`protocol.py` 定义 `AttnRowwiseParallelProtocol`/`AttnColwiseParallelProtocol` 与 CPU 参考；
  `cuda.py`/`_npu.py` 按设备懒加载。禁止导入期 eager 赋值 `attn_row_parallel = get_attn_rowwise_parallel()`（D10）：
  顶层 `attn_row_parallel(...)`/`attn_column_parallel(...)` 是普通可调用包装函数，首次调用才解析后端并缓存，保证
  import 不连带 CUDA/NPU 叶子、不初始化 CUDA；Rank 2 `ops/__init__.py` 静态重导出，不用 `__getattr__` 懒转发。

## 4. 阻塞可选依赖子进程契约（`OPS-R6`）

- `.dev_scripts/check_model_boundaries.py`（`OPS-R6`）在独立 CPU 子进程（`CUDA_VISIBLE_DEVICES=""`、
  `XTUNER_DETERMINISTIC=0`）用 `sys.meta_path` `Blocker` 拦截全部 `_OPTIONAL_OP_DEPS` 后 import `ops`/`ops_core`
  公共模块与全部 L2 包；必须干净 import、`is_available("cuda")` 如实返回 `False`、`torch.cuda.is_initialized()`
  为 `False`。本包改动须本地跑通完整 `python .dev_scripts/check_model_boundaries.py`。
