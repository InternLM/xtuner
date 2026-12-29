# XTuner v1 `model/` 模型家族写区（Rank 7）

修改 `xtuner/v1/model/` 或接入新模型前读本文件。执行域见 [model_core/README.md](../model_core/README.md)，HF 防腐层见
[model_hf/README.md](../model_hf/README.md)，横向组件见 [module/README.md](../module/README.md) 与
[module_core/README.md](../module_core/README.md)，算子层见 [ops_core/README.md](../ops_core/README.md) 与
[ops/README.md](../ops/README.md)。门禁 `.dev_scripts/check_model_boundaries.py`（`R1–R15` + `OPS-R1–OPS-R6`，测试
`tests/model/test_boundaries_*.py`）。DAG：`ops_core(1) < ops(2) < module_core(3) < module(4) <
model_core(5) < model_hf(6) < model(7)`，Rank `i` 只可 import Rank `j <= i`（顶层与函数体内均查，`R1`）。

## 1. 扁平化 `model/<family>/` 写区与跨族复用

- 11 个自包含家族：`qwen2`/`qwen3`/`qwen3_vl`/`qwen3_5`/`deepseek_v3`/`deepseek_v41`/`gpt_oss`/`glm52`/`glm53`/
  `intern_s1`/`internvl`；Config、HF Adapter、多模态包装与私有 `ops/` 收在同一 `model/<family>/`。
- **VLM 接入标准参考模板：`deepseek_v41/`**（`modeling.py`/`config.py`/`vision.py` + Compose `TowerSpec`，复用共享
  `shard_vision_tower`）；新 VLM 只参考它；存量 5 个 VLM 不迁移其手写 VisionSP。
- 新模型写权限：`xtuner/v1/model/<family>/**`、`tests/model/<family>/test_conformance.py`（及家族测试）、
  `xtuner/v1/model_registry.py`。只读核心区：`xtuner/v1/{ops_core,module_core,model_core,model_hf}`、
  `xtuner/_testing`、`tests/{ops_core,module_core,model_core,model_hf}`，禁改宽核心断言或加 `skip/xfail`。
- 跨族只允许 Rank 7 → Rank 7 import 公开 Config/Model（`qwen3_5 -> qwen3_vl`、`intern_s1 -> qwen3`、
  `internvl -> intern_s1 & qwen3`）；严禁跨族 import 私有 `model/<B>/ops/`（`R3`）。
- 家族私有 L2 算子放 `model/<family>/ops/`（`gpt_oss/ops/`、`glm53/ops/`），经 `OptionalDep` + 静态 `match` resolver
  暴露；私有 JIT 叶子仅函数体内懒导入（`R4/OPS-R2`）；L1 `ops/` 零单模型 token（`R2/OPS-R4`）；除 `model/__init__.py`
  采用 PEP 562 静态 `match __getattr__`（`D1`）外，其余 `__init__.py` 静态导出、零 `__getattr__`。
- 核心基建（`model_core`/`module_core`/`model_hf`/标准层/`mha`）禁模型族 import 或模型名分支（`R9`）；家族模型/塔在
  `__init__` 经 `model_hf.bind_hf_checkpoint_io`/`bind_compose_checkpoint_io` 绑定服务；Pydantic Config 声明
  `ConfigDict(extra="forbid")`。

## 2. `model_registry.py` 静态 `match` 与 `model/__init__.py` 冻结（D2，`R12`）

- 新模型只在 `resolve_model_config_cls` 的 `match model_type:` 加分支：`case "<model_type>":` 内真实
  `from xtuner.v1.model.<family> import <ConfigCls>` 并返回，`case _:` 抛 `ValueError`；禁 `AutoConfig`/
  `importlib.import_module`/`pydoc.locate`/字符串反射（`ModelRegistry` 同样拒绝字符串 resolver）。
- `get_model_config_from_hf` 用 `CheckpointIO.load_raw_hf_config_with_dir`（F4）单次解析目录/文件/JSON/bytes/Mapping，从
  根级或 `text_config` 取 `model_type`；透传 `source_dir`（非标准 JSON 用其父目录）与 `enable_mtp`，新进程只加载命中家族。
- `model/__init__.py` 导出集与 `__all__` **冻结**（测试锁定），家族属性首次访问时懒导入；`model_mapping` 懒实例化（顶层零
  `Config()`）；严禁新增模型写入 `model/__init__.py`。

## 3. 外部兼容垫片策略（`R13` / `R15`）

- 只保留 `_FROZEN_MODEL_SHIM_FILES` 锁定的 7 个外部兼容文件：`model/__init__.py`、`model/base.py`、
  `model/moe/{qwen3,gpt_oss}.py`、`model/compose/{glm53,qwen3_vl,deepseek_v41}/__init__.py`（仅允许
  docstring/import/`__all__`，`R13`）；`ops/`/`module/`/`model_hf/` 禁放跨包纯 re-export 垫片。
- 仓内 `xtuner/`、`_testing/` 与核心/模型测试一律 import 规范七包路径（`R15`）；新增未冻结垫片直接失败。

## 4. 一致性验收与提交前检查

- Option A 两层门禁：Tier 1 合成模型走 `SyntheticModelConformanceSuite`（仅无盘内部代数等价，禁冒充挂载套件）；
  Tier 2 挂载盘在 `tests/model/<family>/test_conformance.py` 声明 `ModelConformanceSpec` 并继承 `ModelConformanceSuite`
  （13 门禁零 `skip/xfail`）：M1 源盘逐键一致、M2 原生 HF（VLM FP32）、M3 `world_size>=2` FSDP2+`train()`+生产内核+
  双侧非零探针梯度，M2 waivers 须在 `APPROVED_M2_BOUNDS` 内实测对齐。
- 提交前运行 `python .dev_scripts/check_model_boundaries.py`、`python .dev_scripts/check_agent_boundaries.py`、
  `.dev_scripts/mypy_entrypoint.sh`、`python .dev_scripts/test_pydantic.py` 与
  `pytest tests/model/test_boundaries_*.py --durations=0`。
