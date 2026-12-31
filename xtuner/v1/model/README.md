# XTuner v1 `model/` 模型家族写区（Rank 7）

修改 `xtuner/v1/model/` 或接入新模型前读本文件。执行域见 [core/README.md](core/README.md)，HF 防腐层见 [hf/README.md](hf/README.md)，组件层见 [module/README.md](../module/README.md)，算子层见 [ops/README.md](../ops/README.md)。
门禁 `.dev_scripts/check_model_boundaries.py`（`R1–R15` + `OPS-R1–OPS-R6` + `CORE-DEEP-1/2`）。
三顶层包 7 级子路径 DAG：`ops/{base,comm,tensor_parallel}(1) < ops/**(2) < module Rank-3(3) < module/**(4) < model/core/**(5) < model/hf/**(6) < model/{registry,__init__,<family>/**}(7)`，Rank `i` 只可 import Rank `j <= i`（顶层与函数体内均查，`R1`）。

## 1. 扁平化 `model/<family>/` 写区与跨族复用

- 11 个自包含家族：`qwen2`/`qwen3`/`qwen3_vl`/`qwen3_5`/`deepseek_v3`/`deepseek_v41`/`gpt_oss`/`glm52`/`glm53`/`intern_s1`/`internvl`；Config、HF Adapter、多模态包装与私有 `ops/` 收在同一 `model/<family>/`。
- **VLM 模板：`deepseek_v41/`**（`modeling/config/vision.py` + `TowerSpec`，`fsdp_block_groups` + `StandardHFWeightAdapter`）；新 VLM 只参考它；存量 VLM 不迁 VisionSP。
- **新模型写权限**：`xtuner/v1/model/<family>/**`、`tests/model/<family>/test_conformance.py`、`xtuner/v1/model/registry.py`。
- **只读核心区**：`ops/{base.py,comm/**,tensor_parallel/**}`、Rank-3 `module/{linear,grouped_linear,rms_norm,head,dispatcher,decoder_layer,rope/protocol.py}`、`model/{core,hf}/**`、`xtuner/_testing/**` 与 `tests/{ops/core,module/core,model/core,model/hf}/**`，禁改宽核心断言或加 `skip/xfail`。
- 跨族仅允 Rank 7 → Rank 7 import 公开 Config/Model（`qwen3_5 -> qwen3_vl`、`intern_s1 -> qwen3`、`internvl -> intern_s1 & qwen3`）；严禁跨族 import 私有 `model/<B>/ops/`（`R3`）。
- 家族私有 L2 算子放 `model/<family>/ops/`，经 `OptionalDep` + 静态 `match` resolver 暴露；私有 JIT 叶子仅函数体内懒导入（`R4/OPS-R2`）；L1 `ops/` 零单模型 token（`R2/OPS-R4`）。
- 核心基建（Rank 1–6 与 `_testing`）禁模型族 import 或模型名分支（`R9`）；家族模型/塔在 `__init__` 经 `model.hf.bind_hf_checkpoint_io`/`bind_compose_checkpoint_io` 绑定服务；Pydantic Config 声明 `ConfigDict(extra="forbid")`。

## 2. `model/registry.py` 与 `model/__init__.py` 零 HF 冷启动（`R12`）

- 新模型只在 `model/registry.py::resolve_model_config_cls` 的 `match model_type:` 加分支：`case "<model_type>":` 内真实 `from xtuner.v1.model.<family> import <ConfigCls>`，`case _:` 抛 `ValueError`；禁 `AutoConfig`/`importlib.import_module`/`pydoc.locate`/字符串反射。
- `model/registry.py` 顶层零 HF/家族导入：`CheckpointIO` 下沉至 `_load_raw_hf_config()` 函数体，单次解析目录/文件/JSON/bytes/Mapping，新进程仅加载命中家族。
- `model/__init__.py` 导出集与 `__all__` **冻结**（顶层仅导 `model.core`，零 HF/家族冷启动）；`get_model_config_from_hf` 与存量家族符号经 PEP 562 静态 `match __getattr__` 懒导出；严禁新增模型写入 `model/__init__.py`。

## 3. 外部兼容垫片与旧包名防回流（`R13` / `R15`）

- 仅保留 `_FROZEN_MODEL_SHIM_FILES` 锁定的 7 个外部兼容文件：`model/__init__.py`、`model/base.py`、`model/moe/{qwen3,gpt_oss}.py`、`model/compose/{glm53,qwen3_vl,deepseek_v41}/__init__.py`（纯 re-export，`R13`）。
- 仓内 `xtuner/`、`_testing/` 与测试一律 import 规范三包路径，严禁回流已删旧顶层名（`R15`）；新增未冻结垫片直接失败。

## 4. 一致性验收与提交前检查

- Option A 两层门禁：Tier 1 合成模型走 `SyntheticModelConformanceSuite`（禁冒充挂载套件）；Tier 2 挂载盘在 `tests/model/<family>/test_conformance.py` 声明 `ModelConformanceSpec` 继承 `ModelConformanceSuite`（13 门禁零 `skip/xfail`）：M1 源盘逐键一致、M2 原生 HF（VLM FP32）、M3 `world_size>=2` FSDP2+`train()`+生产内核+双侧非零梯度。
- 提交前运行 `python .dev_scripts/check_model_boundaries.py`、`python .dev_scripts/check_agent_boundaries.py`、`.dev_scripts/mypy_entrypoint.sh`、`python .dev_scripts/test_pydantic.py` 与 `pytest tests/model/test_boundaries_*.py --durations=0`。
