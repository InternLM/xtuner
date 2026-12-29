"""``check_model_boundaries.py`` 支柱规则 R11/R12/R14 与 M2 备案护栏正反例单元测试。
- TestModelBoundaryCheckerPillarRules
  - test_r11_core_no_transformers_safetensors_imports, test_r11_base_and_compose_init_zero_hf_fields, test_r12_no_dunder_getattr_in_package_inits, test_r12_ops_file_dunder_getattr_forbidden
  - test_r12_registry_forbids_string_reflection, test_r12_model_init_eager_config_and_frozen_all, test_r12_model_init_pep562_ast_alignment, test_r14_no_skip_or_skiptest_in_core_conformance
  - test_r14_waivers_rationale_and_unwaivable_gates, test_r14_function_body_skip_imports, test_r14_waivers_literal_forms_strict, test_r14_xfail_missing_family_and_unregistered_waiver
  - test_r14_unlisted_moe_family_supports_ep_false, test_r14_ban_synthetic_suite_alias, test_r14_conformance_file_must_inherit_model_conformance_suite, test_r14_m2_waiver_requires_approved_bounds_and_sync
"""

from __future__ import annotations

from pathlib import Path

from model.test_boundaries_core_and_ops import _CONFORMANCE_SUITE_STUB, _load_checker, _write


REPO_ROOT = Path(__file__).resolve().parents[2]
_APPROVED_M2_STUB = "APPROVED_M2_BOUNDS = {'deepseek_v3': (0.0005, 0.0005)}\n"


class TestModelBoundaryCheckerPillarRules:
    """验证新增支柱规则 R11/R12/R14 与 F12/M2 备案护栏的反例拦截与正例放行。"""

    def setup_method(self, method) -> None:
        import tempfile

        self._tmp = tempfile.TemporaryDirectory()

    def teardown_method(self, method) -> None:
        self._tmp.cleanup()

    def test_r11_core_no_transformers_safetensors_imports(self) -> None:
        # 验证 R11 拦截 ops_core/module_core/model_core 内顶层/函数体/try 内 transformers 与 safetensors，放行 model_hf
        mod = _load_checker()
        root = Path(self._tmp.name)
        _write(root, "xtuner/v1/ops_core/bad1.py", "import transformers\n")
        _write(root, "xtuner/v1/module_core/bad2.py", "def f():\n    import safetensors.torch\n")
        _write(root, "xtuner/v1/model_core/bad3.py", "from transformers import AutoConfig\n")
        _write(root, "xtuner/v1/model_core/bad4.py", "from safetensors.torch import save_file as save_file\n")
        _write(root, "xtuner/v1/model_core/bad5.py", "from huggingface_hub import constants\n")
        _write(
            root, "xtuner/v1/model_hf/ok.py", "import transformers\nimport safetensors.torch\nimport huggingface_hub\n"
        )
        _write(root, "xtuner/v1/module/ok.py", "import transformers\n")

        r11 = mod.check_r11_core_external_isolation(root)
        assert len(r11) == 5 and all(v.startswith("R11:") for v in r11), r11
        all_v = mod.run_all_checks(root, run_subprocess=False)
        assert len([v for v in all_v if v.startswith("R11:")]) == 5

    def test_r11_base_and_compose_init_zero_hf_fields(self) -> None:
        # 验证 R11 拦截 BaseModel.__init__ 与 BaseComposeModel.__init__ 的全部禁配 HF 字段（含 _async_hf_* 与 setattr）
        mod = _load_checker()
        root = Path(self._tmp.name)
        _write(
            root,
            "xtuner/v1/model_core/base.py",
            "class BaseModel:\n"
            "    def __init__(self, cfg, checkpoint_io=None):\n"
            "        self._checkpoint_io = checkpoint_io\n"
            "        self._hf_path = '/tmp/x'\n"
            "        self.hf_weight_adapter = None\n",
        )
        _write(
            root,
            "xtuner/v1/model_core/compose.py",
            "class BaseComposeModel:\n"
            "    def __init__(self, cfg):\n"
            "        self._weight_dequantizer = None\n"
            "        self.raw_hf_config = {}\n"
            "        self.load_spec_mapping = {}\n"
            "        self._async_hf_cache = {}\n"
            "        setattr(self, '_hf_path', '/tmp')\n",
        )
        _write(root, "xtuner/v1/model_core/other.py", "def f(self):\n    self._hf_path = 1\n")
        r11 = mod.check_r11_core_external_isolation(root)
        assert len(r11) == 7, r11
        assert sum("model_core/base.py" in v for v in r11) == 2
        assert sum("model_core/compose.py" in v for v in r11) == 5

        _write(
            root,
            "xtuner/v1/model_core/base.py",
            "class BaseModel:\n    def __init__(self, cfg, checkpoint_io=None):\n        self._checkpoint_io = checkpoint_io\n",
        )
        _write(
            root,
            "xtuner/v1/model_core/compose.py",
            "class BaseComposeModel:\n    def __init__(self, cfg):\n        self.config = cfg\n",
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
        _write(root, "xtuner/v1/model_core/__init__.py", "async def __getattr__(name):\n    return 1\n")
        _write(root, "xtuner/v1/model/__init__.py", frozen_all + "def __getattr__(name):\n    return 1\n")

        r12 = mod.check_r12_static_entrypoints(root)
        assert len(r12) == 3 and all(v.startswith("R12:") for v in r12), r12
        _write(root, "xtuner/v1/ops/__init__.py", "VALUE = 1\n")
        _write(root, "xtuner/v1/model_core/__init__.py", "VALUE = 1\n")
        _write(root, "xtuner/v1/model/__init__.py", frozen_all)
        assert mod.check_r12_static_entrypoints(root) == []

        # 模块级 __getattr__ = ... 赋值绑定同样被拦截
        _write(root, "xtuner/v1/ops/__init__.py", "__getattr__ = lambda name: 1\n")
        _write(root, "xtuner/v1/module_core/__init__.py", "__getattr__: object = lambda name: 1\n")
        r12_assign = mod.check_r12_static_entrypoints(root)
        assert len(r12_assign) == 2 and all("assign __getattr__" in v for v in r12_assign), r12_assign
        _write(root, "xtuner/v1/ops/__init__.py", "VALUE = 1\n")
        _write(root, "xtuner/v1/module_core/__init__.py", "VALUE = 1\n")
        assert mod.check_r12_static_entrypoints(root) == []

    def test_r12_ops_file_dunder_getattr_forbidden(self) -> None:
        # 验证 R12 扫描 ops* 模块与七包 __init__.py（含 if/try 块内）拦截模块级 __getattr__，放行类方法及 rl 包
        mod = _load_checker()
        root = Path(self._tmp.name)
        _write(root, "xtuner/v1/ops/moe/cuda/lazy.py", "def __getattr__(name: str):\n    return None\n")
        _write(root, "xtuner/v1/ops_core/comm/lazy.py", "async def __getattr__(name: str):\n    return None\n")
        _write(
            root,
            "xtuner/v1/ops/moe/cuda/conditional_lazy.py",
            "if True:\n    def __getattr__(name: str):\n        return None\n",
        )
        _write(
            root,
            "xtuner/v1/ops_core/comm/klass.py",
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
        assert any("xtuner/v1/ops_core/comm/lazy.py" in v for v in r12)
        assert not any("xtuner/v1/rl/" in v for v in r12)

    def test_r12_registry_forbids_string_reflection(self) -> None:
        # 验证 R12 拦截 registry.py 反射/__import__/模块级提前模型导入与缺失静态 match 的查表分发，放行分支内懒导入
        mod = _load_checker()
        root = Path(self._tmp.name)
        good_reg = (
            "def resolve(model_type):\n"
            "    match model_type:\n"
            "        case 'qwen3':\n"
            "            from xtuner.v1.model.qwen3 import Qwen3DenseConfig\n"
            "            return Qwen3DenseConfig\n"
        )
        reg_rel = "xtuner/v1/model_registry.py"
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

        # F1 反例 1：无 match 的顶层提前导入 + 字典查表分发（模块级 model.<family> 导入与缺静态 match 各 1 条）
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
        assert sum("module-scope eager model family import" in v for v in r12_dict) == 1
        assert sum("requires static match" in v for v in r12_dict) == 1

        # F1 反例 2：__import__ 字符串动态导入（单独无 match 2 条；叠加合法 match 后仅 __import__ 1 条）
        _write(root, reg_rel, 'def resolve_model_config_cls(t):\n    return __import__(f"xtuner.v1.model.{t}")\n')
        r12_import = mod.check_r12_static_entrypoints(root)
        assert len(r12_import) == 2 and any("__import__" in v for v in r12_import), r12_import

        _write(root, reg_rel, "builtins.__import__('xtuner.v1.model.qwen3')\n" + good_reg)
        assert len(mod.check_r12_static_entrypoints(root)) == 1
        _write(root, reg_rel, "__import__('xtuner.v1.model.qwen3')\n" + good_reg)
        assert len(mod.check_r12_static_entrypoints(root)) == 1

        # F1 反例 3：已有 match 但模块顶层仍 eager 导入模型族（绝对/相对/ast.Import 均拦截），model_core/model_hf/stdlib 放行
        for eager_line in (
            "from xtuner.v1.model.qwen3 import Qwen3DenseConfig\n",
            "from .qwen3 import Qwen3DenseConfig\n",
            "import xtuner.v1.model.glm53\n",
            "from xtuner.v1 import model\n",
        ):
            _write(root, reg_rel, eager_line + good_reg)
            r12_eager = mod.check_r12_static_entrypoints(root)
            assert len(r12_eager) == 1 and "module-scope eager model family" in r12_eager[0], (eager_line, r12_eager)

        _write(
            root,
            reg_rel,
            "import os\nfrom pathlib import Path\nfrom xtuner.v1.model_core.types import XTunerBaseModelConfig\n"
            "from xtuner.v1.model_hf.checkpoint_io import CheckpointIO\n" + good_reg,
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
            "if TYPE_CHECKING:\n"
            "    from xtuner.v1.model.qwen3 import Qwen3DenseConfig\n"
            "def __getattr__(name):\n"
            "    match name:\n"
            "        case 'Qwen3DenseConfig':\n"
            "            from xtuner.v1.model.qwen3 import Qwen3DenseConfig\n"
            "            value = Qwen3DenseConfig\n"
            "        case _:\n"
            "            raise AttributeError(f'module {__name__!r} has no attribute {name!r}')\n"
            "    globals()[name] = value\n"
            "    return value\n"
            f"__all__ = {frozen_list}\n"
        )
        _write(root, "xtuner/v1/model/__init__.py", good_init)
        assert mod.check_r12_static_entrypoints(root) == []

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
            "import pytest\ndef t():\n    pytest.skip('x')\nAPPROVED_M2_BOUNDS = {'deepseek_v3': (0.0005, 0.0005)}\n",
        )
        _write(
            root,
            "xtuner/_testing/op_conformance.py",
            "import pytest\n@pytest.mark.skip\ndef t():\n    pass\n",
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
            _write(root, rel, _CONFORMANCE_SUITE_STUB if rel.endswith("test_conformance.py") else _APPROVED_M2_STUB)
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
            "def test_x():\n    from pytest import skip\n    skip('no weights')\nAPPROVED_M2_BOUNDS = {'deepseek_v3': (0.0005, 0.0005)}\n",
        )
        _write(
            root,
            "tests/model/qwen3/test_conformance.py",
            _CONFORMANCE_SUITE_STUB + "def test_x():\n    import pytest as pt\n    pt.skip('no weights')\n",
        )
        _write(
            root,
            "xtuner/_testing/op_conformance.py",
            "def f():\n    from unittest import SkipTest as ST\n    raise ST('skip')\n",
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
            _write(root, rel, _CONFORMANCE_SUITE_STUB if rel.endswith("test_conformance.py") else _APPROVED_M2_STUB)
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
            "xtuner/v1/model_registry.py",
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

    def test_r14_m2_waiver_requires_approved_bounds_and_sync(self, monkeypatch) -> None:
        # 验证 R14 要求 M2 豁免家族登记在 APPROVED_M2_BOUNDS 且与 model_conformance.py 声明完全一致
        mod = _load_checker()
        root = Path(self._tmp.name)
        approved_bounds = {"deepseek_v3": (5e-4, 5e-4)}
        _write(
            root,
            "xtuner/_testing/model_conformance.py",
            f"APPROVED_M2_BOUNDS = {approved_bounds!r}\n",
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
            "APPROVED_M2_BOUNDS = {'deepseek_v3': (0.1, 0.1)}\n",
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
            f"APPROVED_M2_BOUNDS = {approved_bounds!r}\n",
        )
        assert mod.check_r14_conformance_hygiene(root) == []
