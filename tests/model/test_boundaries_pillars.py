"""``check_model_boundaries.py`` 支柱规则 R11/R12/R14 与 M1/M2/算子容差备案护栏正反例单元测试。

- TestModelBoundaryCheckerPillarRules
  - test_r11_core_no_transformers_safetensors_imports, test_r11_core_forbids_model_hf_incl_type_checking
  - test_r11_base_and_compose_init_zero_hf_fields, test_r12_no_dunder_getattr_in_package_inits
  - test_r12_ops_file_dunder_getattr_forbidden, test_r12_registry_forbids_string_reflection
  - test_r12_model_init_eager_config_and_frozen_all, test_r12_model_init_pep562_ast_alignment
  - test_r14_no_skip_or_skiptest_in_core_conformance, test_r14_waivers_rationale_and_unwaivable_gates
  - test_r14_function_body_skip_imports, test_r14_waivers_literal_forms_strict
  - test_r14_xfail_missing_family_and_unregistered_waiver, test_r14_unlisted_moe_family_supports_ep_false
  - test_r14_ban_synthetic_suite_alias, test_r14_conformance_file_must_inherit_model_conformance_suite
  - test_r14_m2_waiver_requires_approved_bounds_and_sync, test_r14_m1_exempt_keys_allowlist_and_sync
  - test_r14_forbidden_spec_escape_kwargs, test_r14_op_conformance_skip_bans_and_tolerance_allowlist
  - test_r14_fail_closed_op_tolerance_and_star_kwargs_banned
  - test_r11_rank4_float8_hf_isolation_and_model_hf_type_checking
  - test_r11_weight_dequantizer_attr_in_base_and_compose_init
  - test_r11_all_methods_base_compose_backbone_zero_hf_fields
  - test_r14_conformance_suite_test_prefix_spec_and_no_test_false
  - test_r14_op_conformance_suite_binding_rules
"""

from __future__ import annotations

from pathlib import Path

from model.test_boundaries_core_and_ops import _CONFORMANCE_SUITE_STUB, _load_checker, _write


REPO_ROOT = Path(__file__).resolve().parents[2]
_APPROVED_M1_LINE = (
    "APPROVED_M1_EXEMPT_KEYS = {'deepseek_v41': frozenset("
    "[f'vision.blocks.{i}.{norm}.weight' for i in range(32) for norm in ('norm1', 'norm2')] "
    "+ ['vision.norm.weight', 'layers.1.attn.compressor.wkv.weight'])}\n"
)
_APPROVED_M2_STUB = "APPROVED_M2_BOUNDS = {'deepseek_v3': (0.0005, 0.0005)}\n" + _APPROVED_M1_LINE


def _approved_op_tol_stub(mod) -> str:
    return f"APPROVED_OP_TOLERANCE_BOUNDS = {mod.APPROVED_OP_TOLERANCE_BOUNDS!r}\n"


class TestModelBoundaryCheckerPillarRules:
    """验证新增支柱规则 R11/R12/R14 与 F12/M2 备案护栏的反例拦截与正例放行。"""

    def setup_method(self, method) -> None:
        import tempfile

        self._tmp = tempfile.TemporaryDirectory()

    def teardown_method(self, method) -> None:
        self._tmp.cleanup()

    def test_r11_core_no_transformers_safetensors_imports(self) -> None:
        # 验证 R11 拦截 Rank-1/2/3/4/5（含 Rank-4 module 与 float8）的 transformers/safetensors 导入，仅放行 model/hf 与 Rank 7
        mod = _load_checker()
        root = Path(self._tmp.name)
        _write(root, "xtuner/v1/ops/base.py", "import transformers\n")
        _write(root, "xtuner/v1/module/decoder_layer/bad2.py", "def f():\n    import safetensors.torch\n")
        _write(root, "xtuner/v1/model/core/bad3.py", "from transformers import AutoConfig\n")
        _write(root, "xtuner/v1/model/core/bad4.py", "from safetensors.torch import save_file as save_file\n")
        _write(root, "xtuner/v1/model/core/bad5.py", "from huggingface_hub import constants\n")
        _write(
            root, "xtuner/v1/model/hf/ok.py", "import transformers\nimport safetensors.torch\nimport huggingface_hub\n"
        )
        _write(root, "xtuner/v1/module/rope/ok.py", "import torch\n")

        r11 = mod.check_r11_core_external_isolation(root)
        assert len(r11) == 5 and all(v.startswith("R11:") for v in r11), r11
        all_v = mod.run_all_checks(root, run_subprocess=False)
        assert len([v for v in all_v if v.startswith("R11:")]) == 5

    def test_r11_rank4_float8_hf_isolation_and_model_hf_type_checking(self) -> None:
        # 验证 Rank-4 module（attention/router/rope 等）与 float8 在函数体及 TYPE_CHECKING 下同样禁 transformers/model.hf
        mod = _load_checker()
        root = Path(self._tmp.name)
        _write(
            root,
            "xtuner/v1/module/rope/rope.py",
            "def init(self):\n    from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS\n    return ROPE_INIT_FUNCTIONS\n",
        )
        _write(
            root,
            "xtuner/v1/module/attention/mha.py",
            "from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n    import huggingface_hub\n",
        )
        _write(
            root,
            "xtuner/v1/float8/bad_hf.py",
            "from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n    from xtuner.v1.model.hf import CheckpointIO\n",
        )
        _write(root, "xtuner/v1/float8/bad_tc2.py", "import safetensors\n")
        _write(root, "xtuner/v1/module/rope/ok.py", "import math\nimport torch\n")
        _write(root, "xtuner/v1/model/hf/ok.py", "import transformers\n")

        r11 = mod.check_r11_core_external_isolation(root)
        assert len(r11) == 4, r11
        assert sum("module/rope/rope.py" in v for v in r11) == 1
        assert sum("module/attention/mha.py" in v for v in r11) == 1
        assert sum("float8/bad_hf.py" in v for v in r11) == 1
        assert sum("float8/bad_tc2.py" in v for v in r11) == 1

    def test_r11_weight_dequantizer_attr_in_base_and_compose_init(self) -> None:
        # 验证 BaseModel/BaseComposeModel.__init__ 写入无下划线 self.weight_dequantizer 被 R11 拦截
        mod = _load_checker()
        root = Path(self._tmp.name)
        _write(
            root,
            "xtuner/v1/model/core/base.py",
            "class BaseModel:\n    def __init__(self, d):\n        self.weight_dequantizer = d\n",
        )
        _write(
            root,
            "xtuner/v1/model/core/compose.py",
            "class BaseComposeModel:\n    def __init__(self, d):\n        setattr(self, 'weight_dequantizer', d)\n",
        )
        r11 = mod.check_r11_core_external_isolation(root)
        assert len(r11) == 2, r11
        assert all("weight_dequantizer" in v for v in r11)

    def test_r11_core_forbids_model_hf_incl_type_checking(self) -> None:
        # 验证 R11 在 Rank-1/2/3/4/5 任何位置（含 TYPE_CHECKING、绝对与相对导入）封禁 xtuner.v1.model.hf
        mod = _load_checker()
        root = Path(self._tmp.name)
        _write(
            root,
            "xtuner/v1/model/core/base.py",
            "from typing import TYPE_CHECKING\n"
            "if TYPE_CHECKING:\n"
            "    from xtuner.v1.model.hf.checkpoint_io import CheckpointIO\n",
        )
        _write(
            root,
            "xtuner/v1/module/decoder_layer/a.py",
            "from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n    from ...model.hf import CheckpointIO\n",
        )
        _write(
            root,
            "xtuner/v1/ops/base.py",
            "from typing import TYPE_CHECKING\n"
            "if TYPE_CHECKING:\n"
            "    import xtuner.v1.model.hf\n"
            "    from xtuner.v1.model import hf\n",
        )
        _write(root, "xtuner/v1/model/qwen3/ok.py", "from xtuner.v1.model.hf import CheckpointIO\n")
        _write(root, "xtuner/v1/model/hf/ok.py", "from xtuner.v1.model.core.base import BaseModel\n")

        r11 = mod.check_r11_core_external_isolation(root)
        assert len(r11) == 4 and all(v.startswith("R11:") and "model/hf" in v for v in r11), r11
        assert not any("model/qwen3/ok.py" in v or "model/hf/ok.py" in v for v in r11)

    def test_r11_base_and_compose_init_zero_hf_fields(self) -> None:
        # 验证 R11 拦截 BaseModel.__init__ 与 BaseComposeModel.__init__ 的全部禁配 HF 字段（含 _async_hf_* 与 setattr）
        mod = _load_checker()
        root = Path(self._tmp.name)
        _write(
            root,
            "xtuner/v1/model/core/base.py",
            "class BaseModel:\n"
            "    def __init__(self, cfg, checkpoint_io=None):\n"
            "        self._checkpoint_io = checkpoint_io\n"
            "        self._hf_path = '/tmp/x'\n"
            "        self.hf_weight_adapter = None\n",
        )
        _write(
            root,
            "xtuner/v1/model/core/compose.py",
            "class BaseComposeModel:\n"
            "    def __init__(self, cfg):\n"
            "        self._weight_dequantizer = None\n"
            "        self.raw_hf_config = {}\n"
            "        self.load_spec_mapping = {}\n"
            "        self._async_hf_cache = {}\n"
            "        setattr(self, '_hf_path', '/tmp')\n",
        )
        _write(root, "xtuner/v1/model/core/other.py", "def f(self):\n    self._hf_path = 1\n")
        r11 = mod.check_r11_core_external_isolation(root)
        assert len(r11) == 7, r11
        assert sum("model/core/base.py" in v for v in r11) == 2
        assert sum("model/core/compose.py" in v for v in r11) == 5

        _write(
            root,
            "xtuner/v1/model/core/base.py",
            "class BaseModel:\n    def __init__(self, cfg, checkpoint_io=None):\n        self._checkpoint_io = checkpoint_io\n",
        )
        _write(
            root,
            "xtuner/v1/model/core/compose.py",
            "class BaseComposeModel:\n    def __init__(self, cfg):\n        self.config = cfg\n",
        )
        assert mod.check_r11_core_external_isolation(root) == []

    def test_r11_all_methods_base_compose_backbone_zero_hf_fields(self) -> None:
        # 验证 R11 扫描 BaseModel/BaseComposeModel/TransformerBackbone 全部方法（非仅 __init__）拦截 HF 属性写入与 setattr/__dict__
        mod = _load_checker()
        root = Path(self._tmp.name)
        _write(
            root,
            "xtuner/v1/model/core/base.py",
            "class BaseModel:\n"
            "    def __init__(self):\n"
            "        self._checkpoint_io = None\n"
            "    def load_spec(self, v):\n"
            "        self.load_spec_mapping = v\n"
            "    async def save_async(self):\n"
            "        self.__dict__['raw_hf_config'] = {}\n",
        )
        _write(
            root,
            "xtuner/v1/model/core/compose.py",
            "class BaseComposeModel:\n    def bind_tower(self, io):\n        setattr(self, 'hf_weight_adapter', io)\n",
        )
        _write(
            root,
            "xtuner/v1/model/core/backbone.py",
            "class TransformerBackbone:\n"
            "    def prepare_hf_cache(self, p):\n"
            "        self._hf_path = p\n"
            "    def reset_hf(self):\n"
            "        self._weight_dequantizer = None\n",
        )
        _write(root, "xtuner/v1/model/core/other.py", "def f(self):\n    self._hf_path = 1\n")

        r11 = mod.check_r11_core_external_isolation(root)
        assert len(r11) == 5, r11
        assert any("BaseModel.load_spec" in v for v in r11), r11
        assert any("BaseModel.save_async" in v for v in r11), r11
        assert any("BaseComposeModel.bind_tower" in v for v in r11), r11
        assert any("TransformerBackbone.prepare_hf_cache" in v for v in r11), r11
        assert any("TransformerBackbone.reset_hf" in v for v in r11), r11
        assert not any("other.py" in v for v in r11), r11

        _write(
            root,
            "xtuner/v1/model/core/base.py",
            "class BaseModel:\n    def load_spec(self, io):\n        self._checkpoint_io = io\n",
        )
        _write(
            root,
            "xtuner/v1/model/core/compose.py",
            "class BaseComposeModel:\n    def bind_tower(self, t):\n        self.tower = t\n",
        )
        _write(
            root,
            "xtuner/v1/model/core/backbone.py",
            "class TransformerBackbone:\n    def reset(self):\n        self.ready = True\n",
        )
        assert mod.check_r11_core_external_isolation(root) == []

    def test_r12_no_dunder_getattr_in_package_inits(self) -> None:
        # 验证 R12 拦截各包 __init__.py 的同步/异步 __getattr__，普通静态导出放行
        mod = _load_checker()
        root = Path(self._tmp.name)
        frozen_all = "__all__ = " + repr(sorted(mod._FROZEN_MODEL_EXPORTS)) + "\n"
        for pkg in mod._INIT_PACKAGES:
            _write(root, f"xtuner/v1/{pkg}/__init__.py", "VALUE = 1\n")
        _write(root, "xtuner/v1/ops/__init__.py", "def __getattr__(name):\n    return 1\n")
        _write(root, "xtuner/v1/model/core/__init__.py", "async def __getattr__(name):\n    return 1\n")
        _write(root, "xtuner/v1/model/__init__.py", frozen_all + "def __getattr__(name):\n    return 1\n")

        r12 = mod.check_r12_static_entrypoints(root)
        assert len(r12) == 3 and all(v.startswith("R12:") for v in r12), r12
        _write(root, "xtuner/v1/ops/__init__.py", "VALUE = 1\n")
        _write(root, "xtuner/v1/model/core/__init__.py", "VALUE = 1\n")
        _write(root, "xtuner/v1/model/__init__.py", frozen_all)
        assert mod.check_r12_static_entrypoints(root) == []

        # 模块级 __getattr__ = ... 赋值绑定同样被拦截
        _write(root, "xtuner/v1/ops/__init__.py", "__getattr__ = lambda name: 1\n")
        _write(root, "xtuner/v1/module/decoder_layer/__init__.py", "__getattr__: object = lambda name: 1\n")
        r12_assign = mod.check_r12_static_entrypoints(root)
        assert len(r12_assign) == 2 and all("assign __getattr__" in v for v in r12_assign), r12_assign
        _write(root, "xtuner/v1/ops/__init__.py", "VALUE = 1\n")
        _write(root, "xtuner/v1/module/decoder_layer/__init__.py", "VALUE = 1\n")
        assert mod.check_r12_static_entrypoints(root) == []

    def test_r12_ops_file_dunder_getattr_forbidden(self) -> None:
        # 验证 R12 扫描 ops/ 模块与三包 __init__.py（含 if/try 块内）拦截模块级 __getattr__，放行类方法及 rl 包
        mod = _load_checker()
        root = Path(self._tmp.name)
        _write(root, "xtuner/v1/ops/moe/cuda/lazy.py", "def __getattr__(name: str):\n    return None\n")
        _write(root, "xtuner/v1/ops/comm/lazy.py", "async def __getattr__(name: str):\n    return None\n")
        _write(
            root,
            "xtuner/v1/ops/moe/cuda/conditional_lazy.py",
            "if True:\n    def __getattr__(name: str):\n        return None\n",
        )
        _write(
            root,
            "xtuner/v1/ops/comm/klass.py",
            "class _Lazy:\n    def __getattr__(self, name: str):\n        return None\n",
        )
        _write(
            root,
            "xtuner/v1/rl/agent_loop/__init__.py",
            "def __getattr__(name: str):\n    return None\n",
        )
        r12 = mod.check_r12_static_entrypoints(root)
        assert len(r12) == 3 and all("must not define __getattr__" in v for v in r12), r12
        assert any("xtuner/v1/ops/moe/cuda/lazy.py" in v for v in r12)
        assert any("xtuner/v1/ops/moe/cuda/conditional_lazy.py" in v for v in r12)
        assert any("xtuner/v1/ops/comm/lazy.py" in v for v in r12)
        assert not any("xtuner/v1/rl/" in v for v in r12)

    def test_r12_registry_forbids_string_reflection(self) -> None:
        # 验证 R12 拦截 model/registry.py 反射/__import__/模块级提前模型与 model.hf 导入与缺失静态 match 的查表分发，放行 model.core 与分支内懒导入
        mod = _load_checker()
        root = Path(self._tmp.name)
        good_reg = (
            "def resolve(model_type):\n"
            "    match model_type:\n"
            "        case 'qwen3':\n"
            "            from xtuner.v1.model.qwen3 import Qwen3DenseConfig\n"
            "            return Qwen3DenseConfig\n"
        )
        reg_rel = "xtuner/v1/model/registry.py"
        _write(root, reg_rel, good_reg)
        assert mod.check_r12_static_entrypoints(root) == []

        # 已有合法 match 前提下单独注入单项反射构造，精确断言对应违规
        _write(root, reg_rel, "import importlib\nCFG = importlib.import_module('xtuner.v1.model.qwen3')\n" + good_reg)
        assert len(mod.check_r12_static_entrypoints(root)) == 1

        _write(root, reg_rel, "CFG = pydoc.locate('xtuner.v1.model.qwen3.Qwen3DenseConfig')\n" + good_reg)
        assert len(mod.check_r12_static_entrypoints(root)) == 1

        _write(root, reg_rel, "from transformers import AutoConfig\nCFG = AutoConfig\n" + good_reg)
        assert len(mod.check_r12_static_entrypoints(root)) == 2

        _write(root, reg_rel, "TARGET = 'xtuner.v1.model.qwen3:Qwen3DenseConfig'\n" + good_reg)
        r12 = mod.check_r12_static_entrypoints(root)
        assert len(r12) == 1 and "string-reflection" in r12[0]

        # F1 反例 1：无 match 的顶层提前导入 + 字典查表分发
        _write(
            root,
            reg_rel,
            "from xtuner.v1.model.qwen3 import Qwen3DenseConfig\n"
            "_MAP = {'qwen3': Qwen3DenseConfig}\n"
            "def resolve_model_config_cls(t):\n"
            "    return _MAP[t]\n",
        )
        r12_dict = mod.check_r12_static_entrypoints(root)
        assert len(r12_dict) == 2, r12_dict
        assert sum("module-scope eager model family/hf" in v for v in r12_dict) == 1
        assert sum("requires static match" in v for v in r12_dict) == 1

        # F1 反例 2：__import__ 字符串动态导入
        _write(root, reg_rel, 'def resolve_model_config_cls(t):\n    return __import__(f"xtuner.v1.model.{t}")\n')
        r12_import = mod.check_r12_static_entrypoints(root)
        assert len(r12_import) == 2 and any("__import__" in v for v in r12_import), r12_import

        _write(root, reg_rel, "builtins.__import__('xtuner.v1.model.qwen3')\n" + good_reg)
        assert len(mod.check_r12_static_entrypoints(root)) == 1
        _write(root, reg_rel, "__import__('xtuner.v1.model.qwen3')\n" + good_reg)
        assert len(mod.check_r12_static_entrypoints(root)) == 1

        # F1 反例 3：模块顶层 eager 导入模型族或 model.hf（绝对/相对/ast.Import 均拦截），仅 model.core 与 stdlib 放行
        for eager_line in (
            "from xtuner.v1.model.qwen3 import Qwen3DenseConfig\n",
            "from xtuner.v1.model.hf.checkpoint_io import CheckpointIO\n",
            "from .qwen3 import Qwen3DenseConfig\n",
            "import xtuner.v1.model.glm53\n",
            "from xtuner.v1 import model\n",
        ):
            _write(root, reg_rel, eager_line + good_reg)
            r12_eager = mod.check_r12_static_entrypoints(root)
            assert len(r12_eager) == 1 and "module-scope eager" in r12_eager[0], (eager_line, r12_eager)

        _write(
            root,
            reg_rel,
            "import os\nfrom pathlib import Path\nfrom xtuner.v1.model.core.types import XTunerBaseModelConfig\n"
            + good_reg,
        )
        assert mod.check_r12_static_entrypoints(root) == []

    def test_r12_model_init_eager_config_and_frozen_all(self) -> None:
        # 验证 model/__init__.py 顶层禁 *Config() 实例化（放行 lambda 懒构造），__all__ 严格冻结
        mod = _load_checker()
        root = Path(self._tmp.name)
        frozen_list = repr(sorted(mod._FROZEN_MODEL_EXPORTS))
        good_init = f"Q = Qwen3DenseConfig\nLAZY = lambda: Qwen3DenseConfig()\n__all__ = {frozen_list}\n"
        _write(root, "xtuner/v1/model/__init__.py", good_init)
        assert mod.check_r12_static_entrypoints(root) == []

        _write(
            root,
            "xtuner/v1/model/__init__.py",
            good_init + "EXTRA = {'a': Qwen3Dense8BConfig()}\nCFG = Qwen3MoEConfig()\n",
        )
        r12 = mod.check_r12_static_entrypoints(root)
        assert len(r12) == 2 and all("eager Config instantiation" in v for v in r12), r12

        bad_all_extra = repr(sorted(mod._FROZEN_MODEL_EXPORTS | {"BrandNewConfig"}))
        _write(root, "xtuner/v1/model/__init__.py", f"__all__ = {bad_all_extra}\n")
        r12_extra = mod.check_r12_static_entrypoints(root)
        assert len(r12_extra) == 1 and "__all__" in r12_extra[0]

        _write(root, "xtuner/v1/model/__init__.py", "Q = 1\n")
        assert len(mod.check_r12_static_entrypoints(root)) == 1

    def test_r12_model_init_pep562_ast_alignment(self) -> None:
        # 验证 R12 放行标准 PEP 562 static match 与 TYPE_CHECKING 1:1 对齐，并拦截 importlib、__class__ 篡改、动态分支与集合漂移
        mod = _load_checker()
        root = Path(self._tmp.name)
        frozen_list = repr(sorted(mod._FROZEN_MODEL_EXPORTS))
        good_init = (
            "from typing import TYPE_CHECKING\n"
            "from xtuner.v1.model.core.base import BaseModel\n"
            "if TYPE_CHECKING:\n"
            "    from xtuner.v1.model.qwen3 import Qwen3DenseConfig\n"
            "    from xtuner.v1.model.registry import get_model_config_from_hf\n"
            "def __getattr__(name):\n"
            "    match name:\n"
            "        case 'Qwen3DenseConfig':\n"
            "            from xtuner.v1.model.qwen3 import Qwen3DenseConfig\n"
            "            value = Qwen3DenseConfig\n"
            "        case 'get_model_config_from_hf':\n"
            "            from xtuner.v1.model.registry import get_model_config_from_hf\n"
            "            value = get_model_config_from_hf\n"
            "        case _:\n"
            "            raise AttributeError(f'module {__name__!r} has no attribute {name!r}')\n"
            "    globals()[name] = value\n"
            "    return value\n"
            f"__all__ = {frozen_list}\n"
        )
        _write(root, "xtuner/v1/model/__init__.py", good_init)
        assert mod.check_r12_static_entrypoints(root) == []

        _write(
            root,
            "xtuner/v1/model/__init__.py",
            "from xtuner.v1.model.registry import get_model_config_from_hf\n" + good_init,
        )
        r12_eager_reg = mod.check_r12_static_entrypoints(root)
        assert any("only model.core allowed at module scope" in v for v in r12_eager_reg), r12_eager_reg

        _write(root, "xtuner/v1/model/__init__.py", "import importlib\n" + good_init)
        r12_importlib = mod.check_r12_static_entrypoints(root)
        assert any("importlib" in v for v in r12_importlib), r12_importlib

        _write(
            root,
            "xtuner/v1/model/__init__.py",
            good_init + "import sys\nsys.modules[__name__].__class__ = type(sys)\n",
        )
        r12_class = mod.check_r12_static_entrypoints(root)
        assert any("__class__" in v for v in r12_class), r12_class

        _write(
            root,
            "xtuner/v1/model/__init__.py",
            "from typing import TYPE_CHECKING\n"
            "if TYPE_CHECKING:\n"
            "    from xtuner.v1.model.qwen3 import Qwen3DenseConfig\n"
            "def __getattr__(name):\n"
            "    return globals().get(name)\n"
            f"__all__ = {frozen_list}\n",
        )
        r12_dynamic = mod.check_r12_static_entrypoints(root)
        assert any("static `match name:`" in v for v in r12_dynamic), r12_dynamic

        mismatch_init = good_init.replace(
            "    from xtuner.v1.model.qwen3 import Qwen3DenseConfig\n",
            "    from xtuner.v1.model.qwen3 import Qwen3DenseConfig, Qwen3MoEConfig\n",
            1,
        )
        _write(root, "xtuner/v1/model/__init__.py", mismatch_init)
        r12_mismatch = mod.check_r12_static_entrypoints(root)
        assert any("TYPE_CHECKING imports must equal" in v for v in r12_mismatch), r12_mismatch

        outside_all_init = (
            "from typing import TYPE_CHECKING\n"
            "if TYPE_CHECKING:\n"
            "    from xtuner.v1.model.qwen3 import BrandNewConfig\n"
            "def __getattr__(name):\n"
            "    match name:\n"
            "        case 'BrandNewConfig':\n"
            "            from xtuner.v1.model.qwen3 import BrandNewConfig\n"
            "            value = BrandNewConfig\n"
            "        case _:\n"
            "            raise AttributeError(name)\n"
            "    globals()[name] = value\n"
            "    return value\n"
            f"__all__ = {frozen_list}\n"
        )
        _write(root, "xtuner/v1/model/__init__.py", outside_all_init)
        r12_outside = mod.check_r12_static_entrypoints(root)
        assert any("must be listed in __all__" in v for v in r12_outside), r12_outside

    def test_r14_no_skip_or_skiptest_in_core_conformance(self) -> None:
        # 验证 R14 拦截指定核心文件与 tests/model/*/test_conformance.py 的 skip/skipif/SkipTest，明确放行 Tier 1 合成测试
        mod = _load_checker()
        root = Path(self._tmp.name)
        _write(
            root,
            "xtuner/_testing/model_conformance.py",
            "import pytest\ndef t():\n    pytest.skip('x')\n" + _APPROVED_M2_STUB,
        )
        _write(
            root,
            "xtuner/_testing/op_conformance.py",
            "import pytest\n@pytest.mark.skip\ndef t():\n    pass\n" + _approved_op_tol_stub(mod),
        )
        _write(
            root,
            "tests/model/_mounted_conformance.py",
            "import unittest\nraise unittest.SkipTest('x')\n",
        )
        _write(
            root,
            "tests/model/qwen3/test_conformance.py",
            _CONFORMANCE_SUITE_STUB + "import pytest\n@pytest.mark.skipif(True, reason='r')\ndef t():\n    pass\n",
        )
        _write(
            root,
            "tests/model/glm53/test_conformance.py",
            _CONFORMANCE_SUITE_STUB
            + "from pytest import skip\nfrom unittest import SkipTest\ndef t():\n    skip('x')\ndef u():\n    raise SkipTest()\n",
        )
        # Tier 1 合成 conformance 与普通单测不在 R14 禁用范围
        _write(root, "xtuner/_testing/synthetic_conformance.py", "import pytest\npytest.skip('tier1')\n")
        _write(root, "tests/model/test_synthetic_text_models.py", "import pytest\npytest.skip('tier1')\n")
        _write(root, "tests/model/qwen3/test_unit.py", "import pytest\ndef t():\n    pytest.skip('unit')\n")

        r14 = mod.check_r14_conformance_hygiene(root)
        assert len(r14) == 7 and all(v.startswith("R14:") for v in r14), r14
        assert any("synthetic_conformance.py" in v for v in r14), r14

        for rel in (
            "xtuner/_testing/model_conformance.py",
            "xtuner/_testing/synthetic_conformance.py",
            "xtuner/_testing/op_conformance.py",
            "tests/model/_mounted_conformance.py",
            "tests/model/qwen3/test_conformance.py",
            "tests/model/glm53/test_conformance.py",
        ):
            content = (
                _CONFORMANCE_SUITE_STUB
                if rel.endswith("test_conformance.py")
                else _approved_op_tol_stub(mod)
                if rel.endswith("op_conformance.py")
                else _APPROVED_M2_STUB
            )
            _write(root, rel, content)
        assert mod.check_r14_conformance_hygiene(root) == []

    def test_r14_waivers_rationale_and_unwaivable_gates(self, monkeypatch) -> None:
        # 验证 waivers 空/纯空白理由、M1/DCP/FSDP2_HYGIENE 豁免与 M2+M3 双豁免全部失败，合法已备案单门豁免放行
        mod = _load_checker()
        root = Path(self._tmp.name)
        cases = {
            "a": "S = Spec(waivers={'M2': 'audited BF16 rounding reason'})\n",
            "b": "S = Spec(waivers={'M2': ''})\n",
            "c": "S = Spec(waivers={'M1': 'reason'})\n",
            "d": "S = Spec(waivers={'DCP': 'reason'})\n",
            "e": "S = Spec(waivers={'FSDP2_HYGIENE': 'reason'})\n",
            "f": "S = Spec(waivers={'M2': 'r2', 'M3': 'r3'})\n",
            "g": "_W = {'M2': '   '}\nS = Spec(waivers=_W)\n",
        }
        monkeypatch.setattr(
            mod._pillars,
            "APPROVED_M2_BOUNDS",
            {**mod._pillars.APPROVED_M2_BOUNDS, **{fam: (1e-2, 1e-2) for fam in cases}},
        )
        monkeypatch.setattr(
            mod,
            "APPROVED_D_WAIVERS",
            {
                **mod.APPROVED_D_WAIVERS,
                **{fam: frozenset({"M2"}) for fam in cases},
                "f": frozenset({"M2", "M3"}),
            },
        )
        for fam, body in cases.items():
            _write(root, f"tests/model/{fam}/test_conformance.py", _CONFORMANCE_SUITE_STUB + body)

        r14 = mod.check_r14_conformance_hygiene(root)
        assert len(r14) == 6 and all(v.startswith("R14:") for v in r14), r14
        assert not any("model/a/" in v for v in r14)

        for fam in cases:
            _write(
                root,
                f"tests/model/{fam}/test_conformance.py",
                _CONFORMANCE_SUITE_STUB + "S = Spec(waivers={'M2': 'audited reason'})\n",
            )
        assert mod.check_r14_conformance_hygiene(root) == []

    def test_r14_function_body_skip_imports(self) -> None:
        # 验证 R14 收集函数体内的 pytest/skip/mark/SkipTest 导入别名并拦截其跳过调用
        mod = _load_checker()
        root = Path(self._tmp.name)
        _write(
            root,
            "xtuner/_testing/model_conformance.py",
            "def test_x():\n    from pytest import skip\n    skip('no weights')\n" + _APPROVED_M2_STUB,
        )
        _write(
            root,
            "tests/model/qwen3/test_conformance.py",
            _CONFORMANCE_SUITE_STUB + "def test_x():\n    import pytest as pt\n    pt.skip('no weights')\n",
        )
        _write(
            root,
            "xtuner/_testing/op_conformance.py",
            "def f():\n    from unittest import SkipTest as ST\n    raise ST('skip')\n" + _approved_op_tol_stub(mod),
        )
        _write(
            root,
            "tests/model/_mounted_conformance.py",
            "def outer():\n    from pytest import mark as pm\n    @pm.skipif(True, reason='x')\n    def inner():\n        pass\n    return inner\n",
        )
        r14 = mod.check_r14_conformance_hygiene(root)
        assert len(r14) == 4 and all(v.startswith("R14:") for v in r14), r14

        for rel in (
            "xtuner/_testing/model_conformance.py",
            "tests/model/qwen3/test_conformance.py",
            "xtuner/_testing/op_conformance.py",
            "tests/model/_mounted_conformance.py",
        ):
            content = (
                _CONFORMANCE_SUITE_STUB
                if rel.endswith("test_conformance.py")
                else _approved_op_tol_stub(mod)
                if rel.endswith("op_conformance.py")
                else _APPROVED_M2_STUB
            )
            _write(root, rel, content)
        assert mod.check_r14_conformance_hygiene(root) == []

    def test_r14_waivers_literal_forms_strict(self, monkeypatch) -> None:
        # 验证 R14 覆盖 AnnAssign 字典解析、dict()/helper()/None waivers 与 {**...} 解包绕过，合法字面量放行
        mod = _load_checker()
        root = Path(self._tmp.name)
        cases = {
            "fam_ok": "S = Spec(waivers={'M2': 'audited reason'})\n",
            "fam_ann_ok": "waivers: dict[str, str] = {'M2': 'audited reason'}\n",
            "fam_ann_bad": "_W: dict[str, str] = {'M1': 'bad reason'}\nS = Spec(waivers=_W)\n",
            "fam_dict_call": "S = Spec(waivers=dict(M2='reason'))\n",
            "fam_helper": "S = Spec(waivers=get_waivers())\n",
            "fam_none": "S = Spec(waivers=None)\n",
            "fam_unpack": "_BAD = {'M2': 'some reason'}\nS = Spec(waivers={**_BAD})\n",
            "fam_bare": "waivers: dict[str, str]\n",
        }
        monkeypatch.setattr(
            mod._pillars,
            "APPROVED_M2_BOUNDS",
            {**mod._pillars.APPROVED_M2_BOUNDS, **{fam: (1e-2, 1e-2) for fam in cases}},
        )
        monkeypatch.setattr(
            mod,
            "APPROVED_D_WAIVERS",
            {**mod.APPROVED_D_WAIVERS, **{fam: frozenset({"M2"}) for fam in cases}},
        )
        for fam, body in cases.items():
            _write(root, f"tests/model/{fam}/test_conformance.py", _CONFORMANCE_SUITE_STUB + body)

        r14 = mod.check_r14_conformance_hygiene(root)
        assert len(r14) == 6 and all(v.startswith("R14:") for v in r14), r14
        for fam in ("fam_ok", "fam_ann_ok"):
            assert not any(f"model/{fam}/" in v for v in r14)
        for fam in ("fam_ann_bad", "fam_dict_call", "fam_helper", "fam_none", "fam_unpack", "fam_bare"):
            assert sum(f"model/{fam}/" in v for v in r14) == 1, (fam, r14)

        for fam in cases:
            _write(
                root,
                f"tests/model/{fam}/test_conformance.py",
                _CONFORMANCE_SUITE_STUB + "S = Spec(waivers={'M2': 'audited reason'})\n",
            )
        assert mod.check_r14_conformance_hygiene(root) == []

    def test_r14_xfail_missing_family_and_unregistered_waiver(self, monkeypatch) -> None:
        # 验证 R14 拦截 pytest.xfail、注册家族缺少 test_conformance.py 与未备案 waiver
        mod = _load_checker()
        root = Path(self._tmp.name)
        _write(
            root,
            "xtuner/v1/model/registry.py",
            "def resolve_model_config_cls(model_type):\n"
            "    match model_type:\n"
            "        case 'orphan':\n"
            "            from xtuner.v1.model.orphan import OrphanConfig\n"
            "            return OrphanConfig\n",
        )
        _write(
            root,
            "tests/model/qwen3/test_conformance.py",
            _CONFORMANCE_SUITE_STUB + "import pytest\ndef test_x():\n    pytest.xfail('broken')\n",
        )
        _write(
            root,
            "tests/model/glm52/test_conformance.py",
            _CONFORMANCE_SUITE_STUB
            + "S = ModelConformanceSpec(name='Glm52', supports_ep=True, waivers={'M2': 'unapproved reason'})\n",
        )

        r14 = mod.check_r14_conformance_hygiene(root)
        assert any("pytest.xfail is forbidden" in v for v in r14), r14
        assert any("model/orphan/test_conformance.py" in v and "missing Tier 2 conformance" in v for v in r14), r14
        assert any("APPROVED_D_WAIVERS" in v and "glm52" in v for v in r14), r14

        monkeypatch.setattr(mod, "APPROVED_D_WAIVERS", {**mod.APPROVED_D_WAIVERS, "glm52": frozenset({"M2"})})
        monkeypatch.setattr(
            mod._pillars, "APPROVED_M2_BOUNDS", {**mod._pillars.APPROVED_M2_BOUNDS, "glm52": (1e-2, 1e-2)}
        )
        _write(
            root,
            "tests/model/glm52/test_conformance.py",
            _CONFORMANCE_SUITE_STUB
            + "S = ModelConformanceSpec(name='Glm52', supports_ep=True, waivers={'M2': 'approved'})\n",
        )
        assert not any("model/glm52/" in v for v in mod.check_r14_conformance_hygiene(root))

    def test_r14_unlisted_moe_family_supports_ep_false(self) -> None:
        # 验证 R14 对全部 MoE 家族强制 supports_ep=True，放行 Dense 家族
        mod = _load_checker()
        root = Path(self._tmp.name)
        _write(
            root,
            "tests/model/fake_moe/test_conformance.py",
            _CONFORMANCE_SUITE_STUB + "S = ModelConformanceSpec(name='FakeMoE', supports_ep=False)\n",
        )
        _write(
            root,
            "tests/model/glm52/test_conformance.py",
            _CONFORMANCE_SUITE_STUB + "S = ModelConformanceSpec(name='Glm52Mounted', supports_ep=False)\n",
        )
        _write(
            root,
            "tests/model/qwen2/test_conformance.py",
            _CONFORMANCE_SUITE_STUB + "S = ModelConformanceSpec(name='Qwen2Mounted', supports_ep=False)\n",
        )

        r14 = mod.check_r14_conformance_hygiene(root)
        assert sum("supports_ep=True" in v for v in r14) == 2, r14
        assert any("fake_moe" in v for v in r14)
        assert any("glm52" in v for v in r14)
        assert not any("qwen2" in v for v in r14)

        _write(
            root,
            "tests/model/glm52/test_conformance.py",
            _CONFORMANCE_SUITE_STUB + "S = ModelConformanceSpec(name='Glm52Mounted', supports_ep=True)\n",
        )
        assert not any("model/glm52/" in v for v in mod.check_r14_conformance_hygiene(root))

    def test_r14_ban_synthetic_suite_alias(self) -> None:
        # 验证 R14 拦截将 Tier 1 SyntheticModelConformanceSuite 别名为 ModelConformanceSuite 的行为
        mod = _load_checker()
        root = Path(self._tmp.name)
        _write(
            root,
            "tests/model/qwen2/test_alias.py",
            "from xtuner._testing.synthetic_conformance import SyntheticModelConformanceSuite as ModelConformanceSuite\n",
        )
        r14 = mod.check_r14_conformance_hygiene(root)
        assert any("forbidden alias" in v and "test_alias.py" in v for v in r14), r14

        _write(
            root,
            "tests/model/qwen2/test_alias.py",
            "from xtuner._testing.synthetic_conformance import SyntheticModelConformanceSuite\n",
        )
        assert not any("test_alias.py" in v for v in mod.check_r14_conformance_hygiene(root))

    def test_r14_conformance_file_must_inherit_model_conformance_suite(self) -> None:
        # 验证 R14 要求每个 tests/model/<family>/test_conformance.py 定义继承 ModelConformanceSuite 的类
        mod = _load_checker()
        root = Path(self._tmp.name)
        _write(
            root,
            "tests/model/fake/test_conformance.py",
            "S = ModelConformanceSpec(name='FakeDense')\n",
        )
        r14 = mod.check_r14_conformance_hygiene(root)
        assert any("must define a class inheriting ModelConformanceSuite" in v for v in r14), r14
        _write(
            root,
            "tests/model/fake/test_conformance.py",
            "S = ModelConformanceSpec(name='FakeDense')\n" + _CONFORMANCE_SUITE_STUB,
        )
        assert mod.check_r14_conformance_hygiene(root) == []

    def test_r14_conformance_suite_test_prefix_spec_and_no_test_false(self) -> None:
        # 验证 R14 逐一检查全部 ModelConformanceSuite 子类（含间接继承）：非 Test 开头、__test__=False、缺 SPEC 均报红
        mod = _load_checker()
        root = Path(self._tmp.name)
        _write(
            root,
            "tests/model/fake/test_conformance.py",
            "class TestGood(ModelConformanceSuite):\n"
            "    SPEC = object()\n"
            "\n"
            "class HiddenSuite(ModelConformanceSuite):\n"
            "    SPEC = object()\n"
            "\n"
            "class TestDisabled(ModelConformanceSuite):\n"
            "    __test__: bool = False\n"
            "    SPEC = object()\n"
            "\n"
            "class TestMissingSpec(ModelConformanceSuite):\n"
            "    pass\n"
            "\n"
            "class TestBareAnn(ModelConformanceSuite):\n"
            "    SPEC: object\n",
        )
        r14 = mod.check_r14_conformance_hygiene(root)
        assert sum("must start with 'Test'" in v for v in r14) == 1, r14
        assert sum("__test__ = False" in v for v in r14) == 1, r14
        assert sum("must define SPEC" in v for v in r14) == 2, r14
        assert any("TestBareAnn" in v and "must define SPEC" in v for v in r14), r14
        assert not any("TestGood" in v for v in r14), r14

        # 间接继承链中，隐藏基类本身同样受发现完整性约束；正常子类不受牵连
        _write(
            root,
            "tests/model/fake/test_conformance.py",
            "class _BaseSuite(ModelConformanceSuite):\n"
            "    __test__ = False\n"
            "    SPEC = object()\n"
            "\n"
            "class TestChildSuite(_BaseSuite):\n"
            "    SPEC = object()\n",
        )
        r14_indirect = mod.check_r14_conformance_hygiene(root)
        assert sum("must start with 'Test'" in v for v in r14_indirect) == 1, r14_indirect
        assert sum("__test__ = False" in v for v in r14_indirect) == 1, r14_indirect
        assert not any("TestChildSuite" in v for v in r14_indirect), r14_indirect

        _write(
            root,
            "tests/model/fake/test_conformance.py",
            "class TestChildSuite(ModelConformanceSuite):\n    SPEC: object = object()\n",
        )
        assert mod.check_r14_conformance_hygiene(root) == []

    def test_r14_m2_waiver_requires_approved_bounds_and_sync(self, monkeypatch) -> None:
        # 验证 R14 要求 M2 豁免家族登记在 APPROVED_M2_BOUNDS 且与 model_conformance.py 声明完全一致
        mod = _load_checker()
        root = Path(self._tmp.name)
        approved_bounds = {"deepseek_v3": (5e-4, 5e-4)}
        _write(
            root,
            "xtuner/_testing/model_conformance.py",
            f"APPROVED_M2_BOUNDS = {approved_bounds!r}\n" + _APPROVED_M1_LINE,
        )
        _write(
            root,
            "tests/model/deepseek_v3/test_conformance.py",
            _CONFORMANCE_SUITE_STUB
            + "S = ModelConformanceSpec(name='DeepSeekV3Mounted', family='deepseek_v3', supports_ep=True, "
            "waivers={'M2': 'audited reason'})\n",
        )
        _write(
            root,
            "tests/model/glm52/test_conformance.py",
            _CONFORMANCE_SUITE_STUB
            + "S = ModelConformanceSpec(name='Glm52Mounted', supports_ep=True, waivers={'M2': 'reason'})\n",
        )
        monkeypatch.setattr(mod, "APPROVED_D_WAIVERS", {**mod.APPROVED_D_WAIVERS, "glm52": frozenset({"M2"})})
        r14 = mod.check_r14_conformance_hygiene(root)
        assert any("APPROVED_M2_BOUNDS" in v and "glm52" in v for v in r14), r14
        assert not any("deepseek_v3" in v for v in r14), r14

        _write(
            root,
            "xtuner/_testing/model_conformance.py",
            "APPROVED_M2_BOUNDS = {'deepseek_v3': (0.1, 0.1)}\n" + _APPROVED_M1_LINE,
        )
        _write(
            root,
            "tests/model/glm52/test_conformance.py",
            _CONFORMANCE_SUITE_STUB + "S = ModelConformanceSpec(name='Glm52', supports_ep=True)\n",
        )
        r14 = mod.check_r14_conformance_hygiene(root)
        assert any("must match" in v and "APPROVED_M2_BOUNDS" in v for v in r14), r14

        _write(
            root,
            "xtuner/_testing/model_conformance.py",
            f"APPROVED_M2_BOUNDS = {approved_bounds!r}\n" + _APPROVED_M1_LINE,
        )
        assert mod.check_r14_conformance_hygiene(root) == []

    def test_r14_m1_exempt_keys_allowlist_and_sync(self) -> None:
        # 验证 R14 严格审计 m1_source_conversion_exempt_keys 对齐 APPROVED_M1_EXEMPT_KEYS 及 model_conformance.py 同步
        # 示例:
        #   deepseek_v41 传入已审批 66 键推导式 -> 放行；增第 67 键或 qwen3 偷用键或传动态调用 -> R14 拦截
        #   model_conformance.py 中 APPROVED_M1_EXEMPT_KEYS 漂移 -> R14 拦截
        mod = _load_checker()
        root = Path(self._tmp.name)
        _write(root, "xtuner/_testing/model_conformance.py", _APPROVED_M2_STUB)
        _write(
            root,
            "tests/model/deepseek_v41/test_conformance.py",
            _CONFORMANCE_SUITE_STUB + "S = ModelConformanceSpec(\n"
            "    name='DeepSeekV41Mounted',\n"
            "    supports_ep=True,\n"
            "    m1_source_conversion_exempt_keys=frozenset(\n"
            "        [f'vision.blocks.{i}.{norm}.weight' for i in range(32) for norm in ('norm1', 'norm2')]\n"
            "        + ['vision.norm.weight', 'layers.1.attn.compressor.wkv.weight']\n"
            "    ),\n"
            ")\n",
        )
        assert mod.check_r14_conformance_hygiene(root) == []

        _write(
            root,
            "tests/model/qwen3/test_conformance.py",
            _CONFORMANCE_SUITE_STUB
            + "S = ModelConformanceSpec(name='Qwen3Mounted', m1_source_conversion_exempt_keys=frozenset(['vision.norm.weight']))\n",
        )
        _write(
            root,
            "tests/model/glm52/test_conformance.py",
            _CONFORMANCE_SUITE_STUB
            + "S = ModelConformanceSpec(name='Glm52Mounted', supports_ep=True, m1_source_conversion_exempt_keys=get_keys())\n",
        )
        _write(
            root,
            "xtuner/_testing/model_conformance.py",
            "APPROVED_M2_BOUNDS = {'deepseek_v3': (0.0005, 0.0005)}\n"
            "APPROVED_M1_EXEMPT_KEYS = {'deepseek_v41': frozenset(['vision.norm.weight'])}\n",
        )
        r14 = mod.check_r14_conformance_hygiene(root)
        assert any("qwen3" in v and "unapproved m1_source_conversion_exempt_keys" in v for v in r14), r14
        assert any("glm52" in v and "must be a static string collection" in v for v in r14), r14
        assert any("APPROVED_M1_EXEMPT_KEYS must match" in v for v in r14), r14

    def test_r14_forbidden_spec_escape_kwargs(self) -> None:
        # 验证 R14 拦截 ModelConformanceSpec 5 个逃生口参数与 OpConformanceSpec 的 is_available_fn 逃生口
        # 示例:
        #   ModelConformanceSpec(..., m2_check_fn=fn, supports_hf_roundtrip=False) -> R14 逐项拦截
        #   OpConformanceSpec(..., is_available_fn=fn) -> R14 拦截
        mod = _load_checker()
        root = Path(self._tmp.name)
        _write(
            root,
            "tests/model/qwen2/test_conformance.py",
            _CONFORMANCE_SUITE_STUB + "S = ModelConformanceSpec(\n"
            "    name='Bypass',\n"
            "    m2_check_fn=lambda s: None,\n"
            "    m3_check_fn=lambda s: None,\n"
            "    dcp_check_fn=lambda s: None,\n"
            "    supports_hf_roundtrip=False,\n"
            "    supports_dcp_roundtrip=False,\n"
            ")\n",
        )
        _write(
            root,
            "tests/ops/test_op_conformance_attn.py",
            "class TestAttn(OpConformanceSuite):\n"
            "    SPEC = OpConformanceSpec(name='attn_cpu', op=OP, is_available_fn=lambda d: True)\n",
        )
        r14 = mod.check_r14_conformance_hygiene(root)
        for kw in mod.FORBIDDEN_SPEC_ESCAPE_KWARGS:
            assert any(f"forbidden escape kwarg {kw!r}" in v for v in r14), (kw, r14)
        assert any("forbidden escape kwarg 'is_available_fn'" in v for v in r14), r14

        _write(
            root,
            "tests/model/qwen2/test_conformance.py",
            _CONFORMANCE_SUITE_STUB + "S = ModelConformanceSpec(name='Ok')\n",
        )
        _write(
            root,
            "tests/ops/test_op_conformance_attn.py",
            "class TestAttn(OpConformanceSuite):\n    SPEC = OpConformanceSpec(name='attn_cpu', op=OP)\n",
        )
        assert mod.check_r14_conformance_hygiene(root) == []

    def test_r14_op_conformance_suite_binding_rules(self) -> None:
        # 验证 R14 检查 OpConformanceSuite 子类 Test 前缀、SPEC 定义与 __test__=False，并拦截非 SPEC 绑定的悬空 OpConformanceSpec
        mod = _load_checker()
        root = Path(self._tmp.name)
        _write(
            root,
            "tests/model/fake/test_op_conformance_extra.py",
            "class GoodBase:\n"
            "    def build_local(self):\n"
            "        return OpConformanceSpec(name='in_fn')\n"
            "class TestOk(OpConformanceSuite):\n"
            "    SPEC = OpConformanceSpec(name='ok')\n"
            "class BadName(OpConformanceSuite):\n"
            "    SPEC = OpConformanceSpec(name='bad_name')\n"
            "class TestHidden(OpConformanceSuite):\n"
            "    __test__: bool = False\n"
            "    SPEC: object = OpConformanceSpec(name='hidden')\n"
            "class TestBare(OpConformanceSuite):\n"
            "    SPEC: object\n"
            "_DEAD_SPEC = OpConformanceSpec(name='dead')\n",
        )
        r14 = mod.check_r14_conformance_hygiene(root)
        assert sum("must start with 'Test'" in v for v in r14) == 1, r14
        assert sum("__test__ = False" in v for v in r14) == 1, r14
        assert sum("must define SPEC" in v for v in r14) == 1, r14
        assert sum("dangling or non-SPEC-bound spec" in v for v in r14) == 2, r14

        # 间接继承 Test* 子类不携带 __test__=False 时放行，SPEC 本地变量解析同样合法
        _write(
            root,
            "tests/model/fake/test_op_conformance_extra.py",
            "_SPEC = OpConformanceSpec(name='base_ok')\n"
            "class TestBase(OpConformanceSuite):\n"
            "    SPEC = _SPEC\n"
            "class TestChild(TestBase):\n"
            "    SPEC: object = _SPEC\n",
        )
        assert mod.check_r14_conformance_hygiene(root) == []

    def test_r14_op_conformance_skip_bans_and_tolerance_allowlist(self) -> None:
        # 验证 R14 封禁 L1/L2 test_op_conformance*.py 的 skip/skipif/xfail/SkipTest，并审计超默认容差与白名单同步
        # 示例:
        #   tests/ops/test_op_conformance_attn.py 的 @pytest.mark.skipif 与未登记 oracle_atol=0.05 -> R14 拦截
        #   tests/model/glm53/test_op_conformance.py 的 pytest.skip -> R14 拦截
        #   已登记 flash_v2_cuda(oracle_atol=2e-2) 与 with pytest.raises(...) 内反例构造 -> R14 放行
        mod = _load_checker()
        root = Path(self._tmp.name)
        _write(root, "xtuner/_testing/op_conformance.py", _approved_op_tol_stub(mod))
        _write(
            root,
            "tests/ops/test_op_conformance_attn.py",
            "import pytest\n"
            "@pytest.mark.skipif(True, reason='no gpu')\n"
            "class TestBad:\n"
            "    SPEC = OpConformanceSpec(name='unregistered_attn', op=OP, oracle_atol=0.05)\n"
            "def _factory(op, name):\n"
            "    return OpConformanceSpec(name=name, op=op, fp64_rel_l2_tol=0.09)\n"
            "BAD2 = _factory(OP, 'rogue_factory_op')\n",
        )
        _write(
            root,
            "tests/model/glm53/test_op_conformance.py",
            "import pytest\ndef test_x():\n    pytest.skip('skip l2')\n",
        )

        r14 = mod.check_r14_conformance_hygiene(root)
        assert any("test_op_conformance_attn.py" in v and "pytest.mark.skipif" in v for v in r14), r14
        assert any(
            "test_op_conformance_attn.py" in v and "unregistered_attn" in v and "oracle_atol=0.05" in v for v in r14
        ), r14
        assert any(
            "test_op_conformance_attn.py" in v and "rogue_factory_op" in v and "fp64_rel_l2_tol=0.09" in v for v in r14
        ), r14
        assert any("model/glm53/test_op_conformance.py" in v and "pytest.skip" in v for v in r14), r14

        # 修正为合法容差 + pytest.raises 负向单测，仅漂移 op_conformance.py 白名单时仍报 sync 错
        _write(
            root,
            "tests/ops/test_op_conformance_attn.py",
            "import pytest\n"
            "class TestFlashOk(OpConformanceSuite):\n"
            "    SPEC = OpConformanceSpec(name='flash_v2_cuda', op=OP, oracle_atol=2e-2, oracle_rtol=2e-2)\n"
            "def test_neg():\n"
            "    with pytest.raises(ValueError):\n"
            "        OpConformanceSpec(name='unregistered_op', op=OP, oracle_atol=0.05)\n",
        )
        _write(
            root,
            "tests/model/glm53/test_op_conformance.py",
            "class TestKPoolOk(OpConformanceSuite):\n"
            "    SPEC = OpConformanceSpec(name='torch_kpool_cpu', op=OP, fp64_rel_l2_tol=1e-4)\n",
        )
        assert mod.check_r14_conformance_hygiene(root) == []

        _write(
            root,
            "xtuner/_testing/op_conformance.py",
            "APPROVED_OP_TOLERANCE_BOUNDS = {'flash_v2_cuda': {'oracle_atol': 0.9}}\n",
        )
        r14_drift = mod.check_r14_conformance_hygiene(root)
        assert len(r14_drift) == 1 and "APPROVED_OP_TOLERANCE_BOUNDS must match" in r14_drift[0], r14_drift

    def test_r14_fail_closed_op_tolerance_and_star_kwargs_banned(self) -> None:
        # 验证 R14 对算子容差严格 fail-closed（拦变量名+动态容差、工厂传入非字面量、@staticmethod 工厂）并封禁 **kwargs 解包
        # 示例:
        #   NAME='rogue_op'; TOL=0.5*2; OpConformanceSpec(name=NAME, oracle_atol=TOL) -> R14 拦截
        #   class Base: @staticmethod def make(name, tol): return OpConformanceSpec(...) -> R14 拦截
        #   ModelConformanceSpec(**{...}) 与 OpConformanceSpec(**{...}) -> R14 拦截
        mod = _load_checker()
        root = Path(self._tmp.name)
        _write(
            root,
            "tests/ops/test_op_conformance_bypass.py",
            "NAME = 'rogue_op'\n"
            "TOL_DYN = 0.5 * 2\n"
            "TOL_BAD = 0.5\n"
            "class TestDyn(OpConformanceSuite):\n"
            "    SPEC = OpConformanceSpec(name=NAME, op=OP, oracle_atol=TOL_DYN, fp64_math_gold_fn=gold)\n"
            "class TestConst(OpConformanceSuite):\n"
            "    SPEC = OpConformanceSpec(name=NAME, op=OP, oracle_atol=TOL_BAD, fp64_math_gold_fn=gold)\n"
            "def _make(name, tol):\n"
            "    return OpConformanceSpec(name=name, op=OP, oracle_atol=tol, fp64_math_gold_fn=gold)\n"
            "N_ARG = 'rogue_factory'\n"
            "T_ARG = float('inf')\n"
            "class TestFac(OpConformanceSuite):\n"
            "    SPEC = _make(N_ARG, T_ARG)\n"
            "class Base:\n"
            "    @staticmethod\n"
            "    def make(name, tol):\n"
            "        return OpConformanceSpec(name=name, op=OP, oracle_atol=tol, fp64_math_gold_fn=gold)\n"
            "class TestStar(OpConformanceSuite):\n"
            "    SPEC = OpConformanceSpec(name='star_op', op=OP, **{'is_available_fn': fn, 'oracle_atol': 99.0})\n",
        )
        _write(
            root,
            "tests/model/qwen2/test_conformance.py",
            _CONFORMANCE_SUITE_STUB + "S = ModelConformanceSpec(name='Q', **{'supports_hf_roundtrip': False})\n",
        )
        r14 = mod.check_r14_conformance_hygiene(root)
        assert sum("must be a static numeric literal" in v for v in r14) == 3, r14
        assert any("OpConformanceSpec('rogue_op') oracle_atol=0.5 exceeds allowed bound" in v for v in r14), r14
        assert any("**kwargs unpacking is forbidden on OpConformanceSpec" in v for v in r14), r14
        assert any("**kwargs unpacking is forbidden on ModelConformanceSpec" in v for v in r14), r14

        # 正向对照：未调用顶层辅助函数形参占位 + 模块级静态字符串/数值常量绑定已审批容差 -> 放行
        _write(
            root,
            "tests/ops/test_op_conformance_bypass.py",
            "APPROVED_NAME = 'flash_v2_cuda'\n"
            "APPROVED_TOL = 2e-2\n"
            "class TestOk(OpConformanceSuite):\n"
            "    SPEC = OpConformanceSpec(name=APPROVED_NAME, op=OP, oracle_atol=APPROVED_TOL, fp64_math_gold_fn=gold)\n"
            "def _unused_helper(op, name, tol):\n"
            "    return OpConformanceSpec(name=name, op=op, oracle_atol=tol, fp64_math_gold_fn=gold)\n",
        )
        _write(
            root,
            "tests/model/qwen2/test_conformance.py",
            _CONFORMANCE_SUITE_STUB + "S = ModelConformanceSpec(name='Q')\n",
        )
        assert mod.check_r14_conformance_hygiene(root) == []
