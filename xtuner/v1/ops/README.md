# XTuner v1 `ops/` L1 共享算子族（Rank 2）

Rank 2 跨模型共享算子层：`ops_core(1) < ops(2) < module_core(3) < module(4) < model_core(5) < model_hf(6) < model(7)`。
本包只放可被多个模型族复用的 L1 算子族，模型私有算子放 `model/<family>/ops/`（L2），底座契约见
[ops_core/README.md](../ops_core/README.md)，边界检查入口 `.dev_scripts/check_model_boundaries.py`。

## 1. 目录与归属

- L1 算子族：`attn/`、`rms_norm/`、`rotary_emb/`、`act_fn/`、`moe/`、`causal_conv1d/`、`quant/`、`sparse_mla/`。
- 禁止任何单模型名 token（文件、目录、类/函数名；`R2/OPS-R4` 空豁免）；单模型逻辑只允许放 Rank 7
  `xtuner/v1/model/<family>/` 或 `model/<family>/ops/`。
- 本包与 `ops_core/` 任意位置零 `xtuner.v1.model*` 导入、零 `module*`/`module_core` 上行导入（`R1`）。
- 新模型接入时本包为只读区；若确需新增跨族共享算子，先确认至少两个模型族真实复用后再扩展。

## 2. 公共契约（`R4`/`R12`/`OPS-R3`/`OPS-R5`/`OPS-R6`）

- 静态导出：`ops/__init__.py` 与所有 `__init__.py` 100% 显式导出，零模块级 `def __getattr__`（`R12`）。
  `from xtuner.v1.ops import sparse_mla` 等名字必须是可调用符号，不能被同名子模块遮蔽。
- 选择性加速器依赖：公共模块（及 `ops_core`、`module_core`、`model/**/ops`、`reference.py`）模块顶层零
  裸可选依赖导入（含 `try/except`）；统一经 `ops_core.OptionalDep` 声明并在函数体内懒导入。
- 私有 JIT 叶子：`_*.py`、`*_kernels/`、`triton_kernels/` 仅允许函数体内懒导入，且不得被公共模块顶层可达。
- 禁止 `OP_REGISTRY` / `@register_op` 全局可变注册表（`OPS-R5`），解析统一走静态 `match` 的 `resolve_*_op`。
- 禁止 `try/except ImportError` 或裸 `except` 包裹内部 `xtuner.*`/相对导入（`OPS-R3`）；缺失内部符号应直接报错。

## 3. Resolver 与 HF Oracle

- 每个算子族暴露静态 `resolve_*_op(backend="auto", *, device="auto")`：
  - `backend` 为算子对象时先 `require_available(dev)`，`XTUNER_HF_IMPL=true` 时返回 `.oracle_op()`。
  - `"auto"` 按设备选择可用后端；`use_hf_oracle()` 实时读取 `XTUNER_HF_IMPL`（大小写不敏感）。
  - 候选加速器后端必须先 `require_available()` 再返回，未安装时回退 Torch 参考实现或显式报错。
- `torch.compile(fullgraph=True)` 路径要求 `OptionalDep` 预热在编译外完成，编译内冷触发应明确报错；
  无法全图编译的算子须如实声明 `supports_fullgraph_compile = False`。
- 算子元数据：`name`、`supports_fullgraph_compile`、`is_non_differentiable_selection`、`is_available(device)`、
  `require_available(device)`、`oracle_op()`，与 `ops_core.base.OpBackend` 协议一致。

## 4. 一致性测试与命令

- 每个 L1 算子族与 L2 `model/<family>/ops/` 包都须有 `tests/ops/test_op_conformance_*.py` 中的
  `OpConformanceSpec`，并提供非 `None` 的 `hf_submodule_gold_fn` 或 `fp64_math_gold_fn` 锚点（`OPS-R6`）。
- `OpConformanceSuite` 校验：O1 外部权威 Gold（O1a HF 子模块逐位或 O1b FP64 数学参考）锚定内部 Oracle；
  O2 百倍激活尖峰与非对称均值偏移压力输入下 Oracle 前反向有限且精度达标；O3 推理引擎或跨后端参考前向
  一致性（未声明 `inference_engine_gold_fn` 时显式不适用，不 SkipTest）；Gate 1–7 覆盖候选 vs Oracle
  前反向/FP64 gradcheck、打包文档零泄漏与边界形状、torch.compile fullgraph、激活检查点与 HF oracle 切换、
  逐位确定性、缺可选依赖导入安全、SP/ETP 分片一致性等通用门禁。
- 阻塞可选依赖子进程契约：独立 CPU 子进程（`CUDA_VISIBLE_DEVICES=""`、`XTUNER_DETERMINISTIC=0`）用
  `sys.meta_path` 拦截全部可选加速器根包后，导入 `ops_core`、`ops` 公共模块与全部 L2 包必须成功，
  后端 `is_available("cuda")` 老老实实返回 `False`，且不初始化 CUDA。
- 提交前运行完整检查（非仅 `--skip-subprocess`）：
  `python .dev_scripts/check_model_boundaries.py`
  与 `pytest tests/ops/ tests/ops_core/ --durations=0`。
