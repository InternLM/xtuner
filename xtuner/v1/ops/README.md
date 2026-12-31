# XTuner v1 `ops/` 算子底座与 L1 共享算子族（Rank 1–2）

三顶层包 7 级子路径 DAG 底座：`ops/{base,comm,tensor_parallel}(1) < ops/**(2) < module Rank-3(3) < module(4) < model/core(5) < model/hf(6) < model(7)`。
边界检查入口 `.dev_scripts/check_model_boundaries.py`；组件层见 [module/README.md](../module/README.md)，写区见 [model/README.md](../model/README.md)。

## 1. Rank 1 底座与 Rank 2 L1 算子族

- **Rank 1 只读核心底座**：
  - `base.py`：`OptionalDep` 声明式可选依赖、`OpBackend` 协议、`OpBackendConfig`、`resolve_backend_choice`、`use_hf_oracle()` 与反量化接口 `WeightDequantizer`。
  - `comm/` 与 `tensor_parallel/`：零加速库依赖的分布式通信原语与张量并行原语（单测在 `tests/ops/core/`）。
- **Rank 2 L1 跨族共享算子族**（共 10 族）：`attn/`、`rms_norm/`、`rotary_emb/`、`act_fn/`、`moe/`、`causal_conv1d/`、`quant/`、`sparse_mla/`、`kda/`、`gated_deltanet/`；其中 `moe/protocol.py` 为零 `.cuda` 纯函数模块（`permuted_rows_of`/`routing_weights_by_row`），由 `moe/permute.py`、`moe/__init__.py`、`ops/__init__.py` 重导出。
- 禁止单模型名 token（文件/目录/符号，`R2/OPS-R4` 空豁免）；模型私有 L2 算子放 `model/<family>/ops/`。
- 全包任意位置（含 `TYPE_CHECKING`）零 `xtuner.v1.module*`/`xtuner.v1.model*` 上行导入（`R1`），零 `transformers`/`safetensors`/`huggingface_hub` 导入（`R11` 覆盖 Rank 1–5 及 `float8` 纯域）。新模型接入时 Rank 1 底座严格只读，L1 仅在至少两个模型族真实复用时扩展。

## 2. 公共契约（`R4`/`R12`/`OPS-R3`/`OPS-R5`/`OPS-R6`）

- 静态导出：`ops/__init__.py` 与全部子包 `__init__.py` 100% 显式导出，零模块级 `def __getattr__`（`R12`）。`from xtuner.v1.ops import sparse_mla` 等符号必须可直接调用，不得被同名子模块遮蔽。
- 可选加速器依赖：公共模块（含 `ops/base.py`、`ops/comm/`、`ops/tensor_parallel/`、`model/**/ops`、`reference.py`）顶层零裸可选依赖导入（含 `try/except`），统一经 `ops.base.OptionalDep` 声明并在函数体内懒导入。
- 私有 JIT 叶子：`_*.py`、`*_kernels/`、`triton_kernels/` 仅允许函数体内懒导入，不得被公共模块顶层可达。
- 禁止 `OP_REGISTRY` / `@register_op` 全局可变注册表（`OPS-R5`），解析统一走静态 `match` 的 `resolve_*_op`。
- 禁止 `try/except ImportError` 或裸 `except` 包裹内部 `xtuner.*`/相对导入（`OPS-R3`）；缺失内部符号必须直接报错。

## 3. Resolver 与 HF Oracle

- 每个 L1/L2 算子族暴露静态 `resolve_*_op(backend="auto", *, device="auto")`：
  - `backend` 为算子对象时先 `require_available(dev)`，`XTUNER_HF_IMPL=true` 时切换 `.oracle_op()`。
  - `"auto"` 按设备择优返回可用后端；`use_hf_oracle()` 实时读取 `XTUNER_HF_IMPL`（大小写不敏感）。
  - 候选加速器后端必须先 `require_available()` 再返回，未安装时回退 Torch 参考实现或显式报错。
- `torch.compile(fullgraph=True)` 要求 `OptionalDep` 预热在编译外完成；无法全图编译须声明 `supports_fullgraph_compile = False`。
- 算子元数据（`name`/`supports_fullgraph_compile`/`is_non_differentiable_selection`/`is_available`/`require_available`/`oracle_op`）与 `ops.base.OpBackend` 一致。

## 4. 一致性测试与提交前检查

- 测试位置分层：L1 算子族在 `tests/ops/test_op_conformance_*.py` 提供 `OpConformanceSpec`；L2 `model/<family>/ops/` 在 `tests/model/<family>/test_op_conformance*.py` 提供 `OpConformanceSpec`（非 `tests/ops/`），两者均须非 `None` 外部锚点（`hf_submodule_gold_fn` 或 `fp64_math_gold_fn`），且绑定到无 `__test__ = False` 的 `Test*(OpConformanceSuite).SPEC`（`R14`），由 `OPS-R6` 双目录校验。
- `OpConformanceSuite` 覆盖：O1 外部权威 Gold 锚定 Oracle；O2 百倍尖峰/偏置压力输入；O3 推理引擎对照；Gate 1–7 覆盖前反向/FP64 gradcheck、打包零泄漏、fullgraph compile、AC/oracle 切换、确定性、缺依赖安全、SP/ETP 一致性。
- 阻塞可选依赖子进程：CPU 子进程用 `sys.meta_path` 拦截全部可选加速器根包后，导入 `ops` 公共模块与全部 L2 包必须成功，且 `is_available("cuda") is False`、不初始化 CUDA。
- 提交前运行 `python .dev_scripts/check_model_boundaries.py` 与 `pytest tests/ops/ --durations=0`。
