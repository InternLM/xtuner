"""``check_model_boundaries.py`` R13/R15 shim 规则、端到端执行与运行时边界行为测试。

- TestModelBoundaryCheckerR13R15Rules
  - test_r13_dense_moe_compose_pure_shims_only, test_r1_r13_non_literal_all_rejected
  - test_r13_no_model_private_dirs_in_module_core, test_r13_ops_module_model_hf_pure_cross_package_shims_banned
  - test_r15_unfrozen_shim_and_test_shim_import, test_r15_non_shim_files_never_import_legacy_shims
  - test_r15_non_allowlisted_model_shim_trees_rejected, test_r11_to_r15_wired_into_run_all_checks
  - test_r14_moe_spec_classification_and_omitted_supports_ep, test_core_deep1_zero_backpointer_and_base_proxies_positive_and_negative
  - test_core_deep2_moe_ffn_purity_positive_and_negative
  - test_core_deep1_dynamic_bypass_and_new_deep_module_paths, test_core_deep1_dynamically_catches_new_helper
  - test_core_deep2_init_and_callback_name_patterns
  - test_r15_full_tests_scope_and_top_level_family_config_shim_ban, test_r15_core_tests_forbid_rank7_family_imports
- TestModelBoundaryCheckerEndToEnd
  - test_run_all_checks_on_live_repo_is_clean, test_cli_main_pass_table_and_failure_format
  - test_checker_stdlib_only_and_executable, test_pre_commit_config_wires_model_boundaries
  - test_ci_workflows_wire_full_model_boundaries_and_diff_guard
  - test_check_new_model_diff_core_zone_rejected_and_family_allowed, test_cold_start_hf_isolation_subprocess
  - test_check_new_model_diff_staged_unstaged_untracked_and_merge_base
  - test_check_new_model_diff_git_mv_out_of_core_zone
- TestMergedRuntimeBoundaryBehaviors
  - test_sequence_context_live_hygiene, test_deepseek_v41_reference_and_triton_import_checker
  - test_moe_ffn_linear_contract_and_no_transition_glue
"""

from __future__ import annotations

import ast
import dataclasses
import inspect
import os
import re
import subprocess
import sys
from pathlib import Path

import torch
from model.test_boundaries_core_and_ops import _CONFORMANCE_SUITE_STUB, _load_checker, _write

from xtuner.v1.data_proto import SequenceContext


REPO_ROOT = Path(__file__).resolve().parents[2]


class TestModelBoundaryCheckerR13R15Rules:
    def setup_method(self, method) -> None:
        import tempfile

        self._tmp = tempfile.TemporaryDirectory()

    def teardown_method(self, method) -> None:
        self._tmp.cleanup()

    """验证 R13/R15 shim 卫生、冻结垫片白名单与 R11-R15 接线。"""

    def test_core_deep1_zero_backpointer_and_base_proxies_positive_and_negative(self) -> None:
        # 验证 CORE-DEEP-1 放行真实仓库与零反向指针深模块，拦截 self._model/self.model、私有钩子回调与 BaseModel HF 代理回流
        mod = _load_checker()
        assert mod.check_core_deep1_zero_backpointer_and_base_proxies(REPO_ROOT) == []

        clean_root = Path(self._tmp.name) / "clean"
        _write(
            clean_root,
            "xtuner/v1/model/core/precision.py",
            "class PrecisionPolicy:\n    def __init__(self, *, cast_forward_inputs: bool = True) -> None:\n        self.cast_forward_inputs = cast_forward_inputs\n",
        )
        _write(
            clean_root,
            "xtuner/v1/model/core/base.py",
            "class BaseModel:\n    @property\n    def checkpoint_io(self):\n        return self._checkpoint_io\n    def from_hf(self, path):\n        return None\n",
        )
        assert mod.check_core_deep1_zero_backpointer_and_base_proxies(clean_root) == []

        bad_root = Path(self._tmp.name) / "bad"
        _write(
            bad_root,
            "xtuner/v1/model/core/fsdp.py",
            "class BadSharder:\n"
            "    def __init__(self, m):\n"
            "        self._model = m\n"
            "    def run(self, m):\n"
            "        m._before_fsdp_shard(None)\n"
            "        m._fsdp_ignored_params(m)\n"
            "        m._init_load_spec()\n",
        )
        _write(
            bad_root,
            "xtuner/v1/model/core/runtime_compile.py",
            "class BadCompiler:\n    def __init__(self, m):\n        self.model = m\n",
        )
        _write(
            bad_root,
            "xtuner/v1/model/core/base.py",
            "class BaseModel:\n"
            "    def to_hf_key_list(self, k):\n        return [k]\n"
            "    def _model_hf_keys(self, k):\n        return [k]\n"
            "    def _init_load_spec(self):\n        pass\n"
            "    @property\n"
            "    def load_spec_mapping(self):\n        return {}\n",
        )
        violations = mod.check_core_deep1_zero_backpointer_and_base_proxies(bad_root)
        joined = "\n".join(violations)
        assert "self._model" in joined
        assert "self.model" in joined
        assert "._before_fsdp_shard" in joined
        assert "._fsdp_ignored_params" in joined
        assert "._init_load_spec" in joined
        assert "'to_hf_key_list'" in joined
        assert "'_model_hf_keys'" in joined
        assert "'load_spec_mapping'" in joined
        assert "'_init_load_spec'" in joined

    def test_core_deep2_moe_ffn_purity_positive_and_negative(self) -> None:
        # 验证 CORE-DEEP-2 放行真实仓库与合法 MoEFFN，拦截 PreMLPStep/forward_domino_moe_layer/prepare_single_input/before_mlp/after_mlp/Callable 回调
        mod = _load_checker()
        assert mod.check_core_deep2_moe_ffn_purity(REPO_ROOT) == []

        root = Path(self._tmp.name)
        _write(
            root,
            "xtuner/v1/module/decoder_layer/moe_ffn.py",
            "from collections.abc import Callable\n"
            "class MoEFFNConfig:\n"
            "    act_fn: Callable | None = None\n"
            "class MoEFFN:\n"
            "    def __init__(self) -> None:\n"
            "        self.recv_tokens_hook: Callable | None = None\n"
            "    def forward(self, x):\n"
            "        return x\n",
        )
        assert mod.check_core_deep2_moe_ffn_purity(root) == []

        _write(
            root,
            "xtuner/v1/module/decoder_layer/moe_ffn.py",
            "from collections.abc import Callable\n"
            "class PreMLPStep:\n"
            "    pass\n"
            "def forward_domino_moe_layer(before_mlp: Callable, after_mlp: Callable):\n"
            "    return before_mlp, after_mlp\n"
            "class MoEFFN:\n"
            "    def prepare_single_input(self, x):\n"
            "        return x\n"
            "    def forward(self, x, hook: Callable[[int], int] | None = None):\n"
            "        return x\n",
        )
        bad = mod.check_core_deep2_moe_ffn_purity(root)
        assert all(v.startswith("CORE-DEEP-2:") for v in bad), bad
        joined = "\n".join(bad)
        for token in (
            "PreMLPStep",
            "forward_domino_moe_layer",
            "before_mlp",
            "after_mlp",
            "prepare_single_input",
            "Callable callback param 'hook'",
        ):
            assert token in joined, (token, bad)

    def test_core_deep1_dynamic_bypass_and_new_deep_module_paths(self) -> None:
        # 验证 moe_runtime/outputs/stack_hooks/动态新模块全部纳入 CORE-DEEP-1，且动态 setattr/__dict__/元组解包回指与 HF 属性均被拦截
        mod = _load_checker()
        root = Path(self._tmp.name)
        cases = {
            "xtuner/v1/model/core/moe_runtime.py": (
                'class Runtime:\n    def bind(self, m):\n        self.__dict__["_model"] = m\n'
                '        self.__setattr__("_model", m)\n',
                "self._model",
            ),
            "xtuner/v1/model/core/outputs.py": (
                'class Out:\n    def bind(self, m):\n        setattr(self, "model", m)\n',
                "self.model",
            ),
            "xtuner/v1/model/core/stack_hooks.py": (
                'class Hooks:\n    def bind(self, m):\n        object.__setattr__(self, "_owner", m)\n',
                "self._owner",
            ),
            "xtuner/v1/model/core/_fake_helper.py": (
                "class FakeHelper:\n    def bind(self, m, d):\n        (self._model, other) = (m, 1)\n"
                "        self.weight_dequantizer = d\n",
                "self.weight_dequantizer",
            ),
        }
        for rel, (src, _) in cases.items():
            _write(root, rel, src)
        violations = mod.check_core_deep1_zero_backpointer_and_base_proxies(root)
        assert all(v.startswith("CORE-DEEP-1:") for v in violations), violations
        for rel, (_, marker) in cases.items():
            assert any(rel in v and marker in v for v in violations), (rel, violations)
        assert sum("_fake_helper.py" in v for v in violations) == 2
        # moe_runtime.py 的 __dict__ 与 self.__setattr__("_model", ...) 两条回指必须分别被抓住
        assert sum("moe_runtime.py" in v for v in violations) == 2
        assert len(violations) == 6, violations

        for rel in cases:
            _write(
                root,
                rel,
                "class Ok:\n    def __init__(self, cfg, layers):\n        self.cfg = cfg\n"
                '        setattr(self, "layers", layers)\n        self.__dict__["name"] = "ok"\n'
                '        self.__setattr__("layers", layers)\n',
            )
        assert mod.check_core_deep1_zero_backpointer_and_base_proxies(root) == []

    def test_core_deep2_init_and_callback_name_patterns(self) -> None:
        # 验证 CORE-DEEP-2 不再跳过 MoEFFN.__init__，且 *_fn/*_callback/*hook* 形参名（无 Callable 注解）同样拦截
        mod = _load_checker()
        root = Path(self._tmp.name)
        _write(
            root,
            "xtuner/v1/module/decoder_layer/moe_ffn.py",
            "from collections.abc import Callable\n"
            "class MoEFFN:\n"
            "    def __init__(self, pre_fn, cb_callback, recv_hook: object = None) -> None:\n"
            "        self.recv = recv_hook\n"
            "    def forward(self, x, dispatch: Callable[[int], int] | None = None):\n"
            "        return x\n",
        )
        bad = mod.check_core_deep2_moe_ffn_purity(root)
        joined = "\n".join(bad)
        assert all(v.startswith("CORE-DEEP-2:") for v in bad), bad
        for token in ("'pre_fn'", "'cb_callback'", "'recv_hook'", "Callable callback param 'dispatch'"):
            assert token in joined, (token, bad)
        assert len(bad) == 4, bad

        _write(
            root,
            "xtuner/v1/module/decoder_layer/moe_ffn.py",
            "class MoEFFN:\n"
            "    def __init__(self, config, layer_idx: int = 0) -> None:\n"
            "        self.config = config\n"
            "        self.layer_idx = layer_idx\n"
            "        self.recv_tokens_hook = None\n"
            "    def forward(self, x, seq_ctx=None):\n"
            "        return x\n",
        )
        assert mod.check_core_deep2_moe_ffn_purity(root) == []

    def test_core_deep1_dynamically_catches_new_helper(self) -> None:
        # 验证新增 model/core/*.py 内部深模块自动纳入 CORE-DEEP-1，而排除清单中的公开门面/主干文件不误扫
        mod = _load_checker()
        root = Path(self._tmp.name)
        _write(
            root,
            "xtuner/v1/model/core/backbone.py",
            "class TransformerBackbone:\n    def __init__(self, m):\n        self._model = m\n",
        )
        _write(
            root,
            "xtuner/v1/model/core/_fake_helper.py",
            "class _FakeHelper:\n    def __init__(self, m):\n        self._model = m\n",
        )
        violations = mod.check_core_deep1_zero_backpointer_and_base_proxies(root)
        assert len(violations) == 1 and "_fake_helper.py" in violations[0] and "self._model" in violations[0], (
            violations
        )

        _write(
            root,
            "xtuner/v1/model/core/_fake_helper.py",
            "class _FakeHelper:\n    def __init__(self, cfg):\n        self.cfg = cfg\n",
        )
        assert mod.check_core_deep1_zero_backpointer_and_base_proxies(root) == []

    def test_r15_full_tests_scope_and_top_level_family_config_shim_ban(self) -> None:
        # 验证 R15 扫描整个 tests/（含 rl/train/utils）并封禁 xtuner/v1、_testing、tests 从顶层 xtuner.v1.model 导入家族 Config
        mod = _load_checker()
        root = Path(self._tmp.name)
        bad_sources = {
            "tests/rl/test_legacy_shim.py": "from xtuner.v1.model.base import BaseModel\n",
            "tests/train/test_fam_shim.py": "from xtuner.v1.model import DeepseekV41Config\n",
            "xtuner/v1/datasets/bad_cfg.py": "from xtuner.v1.model import Qwen3Dense4BConfig as Cfg\n",
            "xtuner/_testing/bad_cfg.py": "from xtuner.v1.model import Qwen3MoEConfig\n",
            "tests/utils/test_tc_cfg.py": (
                "from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n    from xtuner.v1.model import Glm52MoEConfig\n"
            ),
            "xtuner/v1/model/deepseek_v41/rel_cfg.py": "from .. import DeepseekV41Config\n",
        }
        for rel, src in bad_sources.items():
            _write(root, rel, src)
        _write(
            root,
            "tests/utils/test_ok.py",
            "from xtuner.v1.model.deepseek_v41 import DeepseekV41Config\n"
            "from xtuner.v1.model import TransformerConfig, MoEConfig, get_model_config, model_mapping\n",
        )
        _write(
            root,
            "tests/model/core/test_base_and_purity.py",
            "from xtuner.v1.model import Qwen3Dense4BConfig\n",
        )
        r15 = mod.check_r15_no_internal_legacy_shim_imports(root)
        assert all(v.startswith("R15:") for v in r15), r15
        for rel in bad_sources:
            assert sum(rel in v for v in r15) == 1, (rel, r15)
        assert sum("tests/model/core/test_base_and_purity.py" in v for v in r15) == 2, r15
        assert not any("tests/utils/test_ok.py" in v for v in r15)

        for rel in bad_sources:
            _write(root, rel, "from xtuner.v1.model.deepseek_v41 import DeepseekV41Config\n")
        _write(
            root,
            "tests/model/core/test_base_and_purity.py",
            "from xtuner.v1.model.core import TransformerConfig\n",
        )
        assert mod.check_r15_no_internal_legacy_shim_imports(root) == []

    def test_r15_core_tests_forbid_rank7_family_imports(self) -> None:
        # 验证 R15 核心单测隔离棘轮拦截 tests/{ops/core,module/core,model/core}/ 内顶层/函数体/TYPE_CHECKING 的 Rank-7 家族导入
        mod = _load_checker()
        root = Path(self._tmp.name)
        core_files = {
            "tests/ops/core/test_bad_abc.py": ("from xtuner.v1.model.glm53.ops.protocol import KPoolOp\n"),
            "tests/module/core/test_bad_local.py": (
                "def test_x():\n    from xtuner.v1.model.qwen3 import Qwen3DenseConfig\n"
            ),
            "tests/model/core/test_bad_tc.py": (
                "from typing import TYPE_CHECKING\n"
                "if TYPE_CHECKING:\n    from xtuner.v1.model.deepseek_v41 import DeepseekV41Config\n"
            ),
            "tests/model/core/test_bad_import.py": "import xtuner.v1.model.gpt_oss\n",
        }
        for rel, src in core_files.items():
            _write(root, rel, src)
        ok_files = {
            "tests/ops/core/test_ok_ops.py": "from xtuner.v1.ops.attn import AttnOp\n",
            "tests/module/core/test_ok_mod.py": "from xtuner.v1.model.core.types import TransformerConfig\n",
            "tests/model/core/test_ok_core.py": (
                "from xtuner.v1.model.core import MoEConfig\nfrom xtuner.v1.model.hf import bind_hf_checkpoint_io\n"
            ),
            "tests/model/qwen3/test_family_ok.py": ("from xtuner.v1.model.qwen3 import Qwen3DenseConfig\n"),
            "tests/model/hf/test_hf_ok.py": ("from xtuner.v1.model.qwen3 import Qwen3DenseConfig\n"),
        }
        for rel, src in ok_files.items():
            _write(root, rel, src)

        r15 = mod.check_r15_no_internal_legacy_shim_imports(root)
        assert len(r15) == 4 and all(v.startswith("R15:") for v in r15), r15
        for rel in core_files:
            assert sum(rel in v for v in r15) == 1, (rel, r15)

        for rel in core_files:
            _write(root, rel, "from xtuner.v1.model.core import TransformerConfig\n")
        assert mod.check_r15_no_internal_legacy_shim_imports(root) == []

    def test_r13_dense_moe_compose_pure_shims_only(self) -> None:
        # 验证 R13 拦截 model/{dense,moe,compose} 的类/函数/sys.modules 改写与非 re-export 语句，放行纯静态 shim
        mod = _load_checker()
        root = Path(self._tmp.name)
        _write(root, "xtuner/v1/model/moe/foo.py", "class Foo:\n    pass\n")
        _write(root, "xtuner/v1/model/dense/bar.py", "import sys\nsys.modules['x'] = 1\n")
        _write(root, "xtuner/v1/model/compose/baz.py", "def build():\n    return 1\n")
        r13 = mod.check_r13_flattened_model_hygiene(root)
        assert len(r13) == 4 and all(v.startswith("R13:") for v in r13), r13
        assert sum("sys.modules mutation" in v for v in r13) == 1

        for cat, name in (("moe", "foo"), ("dense", "bar"), ("compose", "baz")):
            _write(
                root,
                f"xtuner/v1/model/{cat}/{name}.py",
                '"""shim"""\nfrom xtuner.v1.model.qwen3 import Qwen3DenseConfig\n__all__ = ["Qwen3DenseConfig"]\n',
            )
        assert mod.check_r13_flattened_model_hygiene(root) == []

    def test_r1_r13_non_literal_all_rejected(self) -> None:
        # 验证 R13 拒绝非字面量 __all__，且 Rank-3 module/decoder_layer 上行导入始终被 R1 拦截
        mod = _load_checker()
        root = Path(self._tmp.name)
        _write(root, "xtuner/v1/model/moe/evil.py", "__all__ = modules.__setitem__('evil', 1) or []\n")
        _write(root, "xtuner/v1/model/dense/exec_all.py", "__all__ = [exec('pass')]\n")
        r13 = mod.check_r13_flattened_model_hygiene(root)
        assert len(r13) == 2 and all("non-literal value" in v for v in r13), r13

        contract_rel = "xtuner/v1/module/decoder_layer/mhc.py"
        _write(
            root,
            contract_rel,
            "from xtuner.v1.model.core.types import TransformerConfig\n__all__ = ('TransformerConfig',)\n",
        )
        r1 = mod.check_r1_reverse_imports(root)
        assert len(r1) == 1 and "mhc.py" in r1[0], r1

        _write(root, contract_rel, "VALUE = 1\n")
        for rel in ("xtuner/v1/model/moe/evil.py", "xtuner/v1/model/dense/exec_all.py"):
            _write(root, rel, "from xtuner.v1.model.qwen3 import Qwen3DenseConfig\n__all__ = ('Qwen3DenseConfig',)\n")
        assert mod.check_r13_flattened_model_hygiene(root) == []

    def test_r13_no_model_private_dirs_in_module_core(self) -> None:
        # 验证 R13 拦截 module/ 内模型私有目录与 Rank-3 目录下的二级子包（含 decoder_layer/foo），放行扁平核心组件目录
        mod = _load_checker()
        root = Path(self._tmp.name)
        _write(root, "xtuner/v1/module/decoder_layer/deepseek_v41/__init__.py", "")
        _write(root, "xtuner/v1/module/decoder_layer/foo/__init__.py", "")
        _write(root, "xtuner/v1/module/qwen3/helper.py", "X = 1\n")
        r13 = mod.check_r13_flattened_model_hygiene(root)
        assert len(r13) == 3 and all(v.startswith("R13:") for v in r13), r13

        import shutil

        shutil.rmtree(root / "xtuner" / "v1" / "module")
        _write(root, "xtuner/v1/module/decoder_layer/standard_decoder_layer.py", "X = 1\n")
        _write(root, "xtuner/v1/module/linear/__init__.py", "")
        assert mod.check_r13_flattened_model_hygiene(root) == []

    def test_r13_ops_module_model_hf_pure_cross_package_shims_banned(self) -> None:
        # 验证 R13 禁止 ops/module/model/hf 纯跨包 re-export 垫片，放行同包公共 barrel 与非纯转发模块
        mod = _load_checker()
        root = Path(self._tmp.name)
        _write(
            root,
            "xtuner/v1/ops/utils_shim.py",
            "from xtuner.v1.utils import get_device\n__all__ = ['get_device']\n",
        )
        _write(
            root,
            "xtuner/v1/module/ops_shim.py",
            "from xtuner.v1.ops.base import OptionalDep\n__all__ = ['OptionalDep']\n",
        )
        _write(
            root,
            "xtuner/v1/model/hf/dequant.py",
            "from xtuner.v1.ops.quant import WeightDequantizer\n__all__ = ['WeightDequantizer']\n",
        )
        _write(root, "xtuner/v1/module/barrel/__init__.py", "from .impl import VALUE\n__all__ = ['VALUE']\n")
        _write(root, "xtuner/v1/module/impl.py", "def build():\n    return 1\n")
        r13 = mod.check_r13_flattened_model_hygiene(root)
        assert len(r13) == 3 and all(v.startswith("R13:") for v in r13), r13
        assert any("ops/utils_shim.py" in v for v in r13)
        assert any("module/ops_shim.py" in v for v in r13)
        assert any("model/hf/dequant.py" in v for v in r13)
        assert not any("barrel" in v or "impl.py" in v for v in r13)

    def test_r15_unfrozen_shim_and_test_shim_import(self) -> None:
        # 验证 R15 拦截未冻结 model shim 文件、已删 7 包重建与模型测试导入 shim，放行 registry.py 与显式兼容测试文件
        mod = _load_checker()
        root = Path(self._tmp.name)
        _write(
            root,
            "xtuner/v1/model/dense/unapproved_shim.py",
            "from xtuner.v1.model.qwen3 import Qwen3DenseConfig\n__all__ = ['Qwen3DenseConfig']\n",
        )
        _write(root, "xtuner/v1/model/registry.py", "VALUE = 1\n")
        _write(root, "tests/model/fam/test_unit.py", "from xtuner.v1.model.base import BaseModel\n")
        _write(
            root,
            "tests/model/hf/test_model_init_and_handoff.py",
            "from xtuner.v1.model.compose.deepseek_v41 import DeepseekV41BaseConfig\n",
        )
        _write(
            root,
            "tests/model/fam/test_canonical.py",
            "from xtuner.v1.model.core.base import BaseModel\n",
        )
        r15 = mod.check_r15_no_internal_legacy_shim_imports(root)
        assert len(r15) == 2 and all(v.startswith("R15:") for v in r15), r15
        assert any("model/dense/unapproved_shim.py" in v for v in r15)
        assert any("tests/model/fam/test_unit.py" in v for v in r15)
        assert not any("model/registry.py" in v for v in r15)
        assert not any("test_model_init_and_handoff.py" in v for v in r15)
        assert not any("test_canonical.py" in v for v in r15)

    def test_r15_non_shim_files_never_import_legacy_shims(self) -> None:
        # 验证 R15 拦截非 shim 文件经绝对/函数体导入遗留 shim 与已删 7 包路径，放行 shim 自身与 3 包规范路径
        mod = _load_checker()
        root = Path(self._tmp.name)
        _write(
            root,
            "xtuner/v1/model/intern_s1/config.py",
            "from xtuner.v1.model.dense.qwen3 import Qwen3DenseConfig\n",
        )
        _write(
            root,
            "xtuner/v1/model/intern_s1/other.py",
            "from xtuner.v1.model import base\nfrom xtuner.v1.model.utils import checkpointing\n",
        )
        _write(
            root,
            "xtuner/v1/module/attention/mha.py",
            "from xtuner.v1.ops_core.comm import all_to_all_single_autograd\n",
        )
        _write(
            root,
            "xtuner/v1/module/decoder_layer/x.py",
            "from xtuner.v1.module_core.decoder_layer import StandardDecoderLayer\n"
            "from xtuner.v1.model_core.base import BaseModel\n"
            "from xtuner.v1.model_hf import CheckpointIO\n"
            "from xtuner.v1.model_registry import get_model_config_from_hf\n",
        )
        _write(
            root,
            "xtuner/v1/train/t.py",
            "def f():\n    from xtuner.v1.model.moe import qwen3\nfrom xtuner.v1.model.compose.deepseek_v41 import C\n",
        )
        r15 = mod.check_r15_no_internal_legacy_shim_imports(root)
        assert len(r15) == 10 and all(v.startswith("R15:") for v in r15), r15

        for p in list(root.rglob("*.py")):
            p.write_text("VALUE = 1\n", encoding="utf-8")
        _write(
            root,
            "xtuner/v1/model/moe/qwen3.py",
            "from xtuner.v1.model.qwen3 import Qwen3DenseConfig\n__all__ = ['Qwen3DenseConfig']\n",
        )
        _write(
            root,
            "xtuner/v1/module/decoder_layer/canonical_consumer.py",
            "from xtuner.v1.model.core.base import BaseModel\n"
            "from xtuner.v1.module.linear import build_linear\n"
            "from xtuner.v1.module.decoder_layer.contract import StandardDecoderLayer\n"
            "from xtuner.v1.ops.base import OpBackend\n"
            "from xtuner.v1.ops.comm import all_to_all_single_autograd\n"
            "from xtuner.v1.ops.tensor_parallel import attn_row_parallel\n"
            "from xtuner.v1.model.qwen3 import Qwen3DenseConfig\n"
            "from xtuner.v1.model.registry import get_model_config_from_hf\n",
        )
        assert mod.check_r15_no_internal_legacy_shim_imports(root) == []

    def test_r15_non_allowlisted_model_shim_trees_rejected(self) -> None:
        # 验证 R15 仅允许冻结的 7 个 model/ 垫片，拒绝 dense/moe/compose/utils 下未冻结文件
        mod = _load_checker()
        root = Path(self._tmp.name)
        for rel in (
            "xtuner/v1/model/dense/extra.py",
            "xtuner/v1/model/moe/extra.py",
            "xtuner/v1/model/compose/extra/__init__.py",
            "xtuner/v1/model/utils/extra.py",
        ):
            _write(
                root,
                rel,
                "from xtuner.v1.model.qwen3 import Qwen3DenseConfig\n__all__ = ['Qwen3DenseConfig']\n",
            )
        _write(
            root,
            "xtuner/v1/model/moe/qwen3.py",
            "from xtuner.v1.model.qwen3 import Qwen3DenseConfig\n__all__ = ['Qwen3DenseConfig']\n",
        )
        r15 = mod.check_r15_no_internal_legacy_shim_imports(root)
        assert len(r15) == 4 and all(v.startswith("R15:") for v in r15), r15
        for rel in (
            "model/dense/extra.py",
            "model/moe/extra.py",
            "model/compose/extra/__init__.py",
            "model/utils/extra.py",
        ):
            assert any(rel in v for v in r15), (rel, r15)
        assert not any("model/moe/qwen3.py" in v for v in r15)

    def test_r11_to_r15_wired_into_run_all_checks(self) -> None:
        # 验证 R11-R15 五条新规则全部真实接入 run_all_checks 统一出口且违规前缀正确
        mod = _load_checker()
        root = Path(self._tmp.name)
        _write(root, "xtuner/v1/ops/base.py", "import transformers\n")
        frozen_all = "__all__ = " + repr(sorted(mod._FROZEN_MODEL_EXPORTS)) + "\n"
        _write(root, "xtuner/v1/model/__init__.py", frozen_all)
        _write(root, "xtuner/v1/ops/__init__.py", "def __getattr__(name):\n    return 1\n")
        _write(root, "xtuner/v1/model/moe/r13.py", "class Bad:\n    pass\n")
        _write(root, "tests/model/fam/test_conformance.py", "import pytest\npytest.skip('bad')\n")
        _write(root, "xtuner/v1/train/r15.py", "from xtuner.v1.model.base import BaseModel\n")

        violations = mod.run_all_checks(root, run_subprocess=False)
        for rule_id in ("R11", "R12", "R13", "R14", "R15"):
            assert any(v.startswith(f"{rule_id}:") for v in violations), (rule_id, violations)
        assert violations == sorted(set(violations))

    def test_r14_moe_spec_classification_and_omitted_supports_ep(self) -> None:
        # 验证 R14 按单个 spec 区分 qwen3 与 qwen3_vl 的 Dense/MoE 且省略 supports_ep 的 MoE spec 同样被拒绝
        mod = _load_checker()
        root = Path(self._tmp.name)
        _write(
            root,
            "tests/model/qwen3/test_conformance.py",
            _CONFORMANCE_SUITE_STUB
            + "DENSE = ModelConformanceSpec(name='Qwen3Mounted', build_model_from_hf=_build_model_from_hf, "
            "supports_ep=False)\n"
            "MOE = ModelConformanceSpec(name='Qwen3MoEMounted', build_model_from_hf=_build_moe_model_from_hf, "
            "supports_ep=False)\n",
        )
        _write(
            root,
            "tests/model/qwen3_vl/test_conformance.py",
            _CONFORMANCE_SUITE_STUB
            + "DENSE = ModelConformanceSpec(name='Qwen3VLMounted', build_model_from_hf=_build_model_from_hf, "
            "supports_ep=False)\n"
            "MOE = ModelConformanceSpec(name='Qwen3VLMoEMounted', build_model_from_hf=_build_moe_model_from_hf, "
            "supports_ep=False)\n",
        )
        _write(
            root,
            "tests/model/fake_moe/test_conformance.py",
            _CONFORMANCE_SUITE_STUB + "S = ModelConformanceSpec(name='FakeMoE')\n",
        )
        _write(
            root,
            "tests/model/glm52/test_conformance.py",
            _CONFORMANCE_SUITE_STUB + "S = ModelConformanceSpec(name='Glm52Mounted', supports_ep=True)\n",
        )

        r14 = mod.check_r14_conformance_hygiene(root)
        assert any("Qwen3MoEMounted" in v and "supports_ep=True" in v for v in r14), r14
        assert not any("Qwen3Mounted" in v for v in r14), r14
        assert any("Qwen3VLMoEMounted" in v and "supports_ep=True" in v for v in r14), r14
        assert not any("Qwen3VLMounted" in v for v in r14), r14
        assert any("FakeMoE" in v and "explicitly set supports_ep=True" in v for v in r14), r14
        assert not any("model/glm52/" in v for v in r14), r14


class TestModelBoundaryCheckerEndToEnd:
    """验证统一脚本在真实仓库上的全量端到端行为、CLI 退出码/输出契约、stdlib 约束与 pre-commit 接线。"""

    def test_run_all_checks_on_live_repo_is_clean(self) -> None:
        # 对真实仓库执行全量（含阻塞依赖子进程）与快速模式全部规则并断言零违规
        mod = _load_checker()
        assert mod.run_all_checks(REPO_ROOT, run_subprocess=True) == []
        assert mod.run_all_checks(REPO_ROOT, run_subprocess=False) == []

    def test_cli_main_pass_table_and_failure_format(self, monkeypatch, capsys) -> None:
        # 验证 main(--skip-subprocess) 在干净仓库退出 0 打印全规则 PASS，在临时违规仓库退出 1 且违规行排序规范
        mod = _load_checker()
        assert mod.main(["--skip-subprocess"]) == 0
        out = capsys.readouterr().out
        for label in ("R1/OPS-R1", "OPS-R6", "R5", "R10", "R11", "R12", "R13", "R14", "R15"):
            assert label in out

        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write(root, "xtuner/v1/ops/base.py", "from xtuner.v1.ops.attn import X\n")
            _write(root, "xtuner/v1/model/core/bad.py", "import transformers\n")
            monkeypatch.setattr(mod, "ROOT", root)
            assert mod.main(["--skip-subprocess"]) == 1
            err_lines = [line for line in capsys.readouterr().err.splitlines() if line.strip()]
            assert err_lines == sorted(err_lines)
            assert all(re.match(r"^[A-Z0-9-]+: [^:]+:\d+: .+$", line) for line in err_lines), err_lines
            assert any(line.startswith("R1: xtuner/v1/ops/base.py:") for line in err_lines)
            assert any(line.startswith("R11: xtuner/v1/model/core/bad.py:") for line in err_lines)

    def test_checker_stdlib_only_and_executable(self) -> None:
        # 验证检查脚本保持可执行权限且顶层仅导入标准库模块
        script = REPO_ROOT / ".dev_scripts" / "check_model_boundaries.py"
        assert os.access(script, os.X_OK)
        tree = ast.parse(script.read_text(encoding="utf-8"), filename=str(script))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root_mod = alias.name.split(".")[0]
                    assert root_mod in sys.stdlib_module_names, root_mod
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                root_mod = node.module.split(".")[0]
                assert root_mod in sys.stdlib_module_names, root_mod

    def test_pre_commit_config_wires_model_boundaries(self) -> None:
        # 验证 .pre-commit-config.yaml 在 agent-boundaries 右侧紧邻接入 --skip-subprocess 模型边界钩子
        text = (REPO_ROOT / ".pre-commit-config.yaml").read_text(encoding="utf-8")
        idx_agent = text.index("id: agent-boundaries")
        idx_model = text.index("id: check-model-boundaries")
        idx_mypy = text.index("id: mypy")
        assert idx_agent < idx_model < idx_mypy
        block = text[idx_model:idx_mypy]
        assert "entry: python .dev_scripts/check_model_boundaries.py --skip-subprocess" in block
        assert "language: system" in block
        assert "pass_filenames: false" in block
        assert "always_run: true" in block
        files_block = text[text.index("files: >") : text.index("repos:")]
        assert ".dev_scripts/check_model_boundaries.py" in files_block
        assert ".dev_scripts/_model_boundary_" in files_block

    def test_ci_workflows_wire_full_model_boundaries_and_diff_guard(self) -> None:
        # 验证 GitLab lint 跑完整版 check_model_boundaries.py（无 --skip-subprocess）且 GIT_DEPTH=0，GitHub ubuntu-latest 跑 --skip-subprocess 且双方均接入 --check-new-model-diff
        import yaml  # type: ignore[import-untyped]

        gitlab_cfg = yaml.safe_load((REPO_ROOT / "ci/workflow/lint.yaml").read_text(encoding="utf-8"))
        assert str(gitlab_cfg["lint"]["variables"]["GIT_DEPTH"]) == "0"
        gitlab_script = "\n".join(gitlab_cfg["lint"]["script"])
        assert "python .dev_scripts/check_model_boundaries.py\n" in gitlab_script + "\n"
        assert "--skip-subprocess" not in gitlab_script
        assert "--check-new-model-diff" in gitlab_script
        assert "CI_MERGE_REQUEST_TARGET_BRANCH_NAME" in gitlab_script
        assert "xtuner/_testing" in gitlab_script and ".dev_scripts/_model_boundary_*.py" in gitlab_script
        # D1 硬阻断：GitLab 无 core-zone-approved 标签时 check-new-model-diff 失败必须 exit 1，不再仅打印 [WARN]
        assert "CI_MERGE_REQUEST_LABELS" in gitlab_script and "core-zone-approved" in gitlab_script
        assert "exit 1" in gitlab_script and "[WARN] Read-only core-zone" not in gitlab_script
        proc = subprocess.run(["bash", "-n"], input=gitlab_script, text=True, capture_output=True, check=False)
        assert proc.returncode == 0, proc.stderr
        for token in ("plugins/mini_agent", "tests/plugins/mini_agent", "tests/rl"):
            assert token in gitlab_script, (token, gitlab_script)

        ut_cfg = yaml.safe_load((REPO_ROOT / ".github/workflows/unit_test.yaml").read_text(encoding="utf-8"))
        ut_lint_run = "\n".join(
            step["run"] for step in ut_cfg["jobs"]["lint"]["steps"] if step.get("name") == "Linting"
        )
        assert (
            "xtuner/v1 xtuner/_testing plugins/mini_agent tests/plugins/mini_agent tests/rl tests/ops tests/module tests/model"
            in ut_lint_run
        )
        for script in (gitlab_script, ut_lint_run):
            proc = subprocess.run(["bash", "-n"], input=script, text=True, capture_output=True, check=False)
            assert proc.returncode == 0, proc.stderr

        gh_cfg = yaml.safe_load((REPO_ROOT / ".github/workflows/lint.yml").read_text(encoding="utf-8"))
        steps = gh_cfg["jobs"]["lint"]["steps"]
        gh_guard = [s for s in steps if "--check-new-model-diff" in s.get("run", "")]
        assert len(gh_guard) == 1 and "continue-on-error" not in gh_guard[0], gh_guard
        runs = [step.get("run", "") for step in steps if "run" in step]
        assert any(
            "xtuner/_testing" in r
            and "tests/ops" in r
            and "tests/module" in r
            and "tests/model" in r
            and ".dev_scripts/check_model_boundaries.py" in r
            and ".dev_scripts/_model_boundary_*.py" in r
            for r in runs
        ), runs
        assert any(r.strip() == "python .dev_scripts/check_model_boundaries.py --skip-subprocess" for r in runs), runs
        assert not any(r.strip() == "python .dev_scripts/check_model_boundaries.py" for r in runs), runs
        assert any("--check-new-model-diff" in r and "github.base_ref" in r for r in runs), runs

    def test_check_new_model_diff_core_zone_rejected_and_family_allowed(self, tmp_path, monkeypatch, capsys) -> None:
        # 验证 --check-new-model-diff 基于 merge-base 拦截只读核心区改动（含 boundary 脚本与 model/__init__.py）并放行 model/<family>
        mod = _load_checker()
        root = Path(tmp_path)
        core_rels = (
            "xtuner/v1/model/core/core.py",
            "xtuner/v1/module/rope/protocol.py",
            "tests/model/core/test_core.py",
            ".dev_scripts/_model_boundary_constants.py",
            ".dev_scripts/check_model_boundaries.py",
            "tests/model/_mounted_conformance.py",
            "xtuner/v1/model/__init__.py",
        )
        for rel in core_rels:
            _write(root, rel, "VALUE = 1\n")
        fam_file = _write(root, "xtuner/v1/model/newfam/model.py", "VALUE = 1\n")
        subprocess.run(["git", "init", "-q"], cwd=root, check=True)
        subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=root, check=True)
        subprocess.run(["git", "config", "user.name", "Test"], cwd=root, check=True)
        subprocess.run(["git", "add", "."], cwd=root, check=True)
        subprocess.run(["git", "commit", "-q", "-m", "base"], cwd=root, check=True)
        base_ref = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, check=True
        ).stdout.strip()

        for rel in core_rels:
            _write(root, rel, "VALUE = 2\n")
        fam_file.write_text("VALUE = 2\n", encoding="utf-8")
        subprocess.run(["git", "add", "."], cwd=root, check=True)
        subprocess.run(["git", "commit", "-q", "-m", "change"], cwd=root, check=True)

        violations = mod.check_new_model_diff(root, base_ref)
        assert len(violations) == len(core_rels), violations
        for rel in core_rels:
            assert any(v.startswith(f"NEW-MODEL-DIFF: {rel}:") for v in violations), (rel, violations)
        assert not any("newfam/model.py" in v for v in violations)

        monkeypatch.setattr(mod, "ROOT", root)
        assert mod.main(["--check-new-model-diff", base_ref]) == 1
        err = capsys.readouterr().err
        assert "NEW-MODEL-DIFF: xtuner/v1/model/core/core.py" in err
        assert "NEW-MODEL-DIFF: .dev_scripts/_model_boundary_constants.py" in err
        assert "NEW-MODEL-DIFF: xtuner/v1/model/__init__.py" in err
        assert "xtuner/v1/model/newfam/model.py" not in err

        for rel in core_rels:
            _write(root, rel, "VALUE = 1\n")
        subprocess.run(["git", "add", "."], cwd=root, check=True)
        subprocess.run(["git", "commit", "-q", "-m", "revert-core"], cwd=root, check=True)
        assert mod.main(["--check-new-model-diff", base_ref]) == 0
        assert "zero read-only core-zone modifications" in capsys.readouterr().out

    def test_check_new_model_diff_staged_unstaged_untracked_and_merge_base(self, tmp_path) -> None:
        # 验证 check_new_model_diff 同时抓已提交、已暂存、未暂存与未跟踪核心区文件（含全部新增前缀），且用 merge-base 不误判分叉基线分支
        mod = _load_checker()
        root = Path(tmp_path)

        def git(*args: str) -> str:
            return subprocess.run(["git", *args], cwd=root, capture_output=True, text=True, check=True).stdout.strip()

        git("init", "-q")
        git("config", "user.email", "test@example.com")
        git("config", "user.name", "Test")
        _write(root, ".gitignore", "xtuner/v1/model/core/ignored/\n")
        tracked_core = (
            "xtuner/v1/model/core/committed_core.py",
            "xtuner/v1/data_proto/sequence_context.py",
            "xtuner/v1/train/sp_batch_broadcast.py",
        )
        for rel in tracked_core:
            _write(root, rel, "V = 1\n")
        _write(root, "xtuner/v1/model/qwen3/keep.py", "V = 1\n")
        git("add", ".")
        git("commit", "-q", "-m", "base")
        base_sha = git("rev-parse", "HEAD")

        # 基线分支自身多出一个仅存在于 base_ref 上的核心区提交（不在 HEAD 祖先链上）
        git("checkout", "-q", "-b", "other-base")
        other_only_rel = "xtuner/v1/model/hf/other_branch_only.py"
        _write(root, other_only_rel, "V = 1\n")
        git("add", other_only_rel)
        git("commit", "-q", "-m", "other-only")
        other_ref = git("rev-parse", "HEAD")
        git("checkout", "-q", "-b", "topic", base_sha)

        # 1) 分支内已提交核心改动
        _write(root, tracked_core[0], "V = 2\n")
        git("add", tracked_core[0])
        git("commit", "-q", "-m", "topic-core")

        # 2) 已暂存（staged）新增与修改
        staged_new = "xtuner/v1/float8/staged_new.py"
        _write(root, staged_new, "V = 1\n")
        _write(root, tracked_core[1], "V = 2\n")
        git("add", staged_new, tracked_core[1])

        # 3) 未暂存（unstaged）修改已跟踪核心文件
        _write(root, tracked_core[2], "V = 2\n")

        # 4) 未跟踪（untracked）核心文件，覆盖规格新增的全部前缀/垫片类型
        untracked_core = [
            "tests/model/test_boundaries_extra.py",
            "tests/ops/test_op_conformance_extra.py",
            "tests/module/decoder_layer/test_extra.py",
            "tests/module/dispatcher/test_extra.py",
            "tests/model/test_synthetic_extra.py",
            "xtuner/v1/ops/__init__.py",
            "xtuner/v1/module/__init__.py",
            "xtuner/v1/model/__init__.py",
            "xtuner/v1/model/base.py",
            "xtuner/v1/model/moe/qwen3.py",
            "xtuner/v1/model/moe/gpt_oss.py",
            "xtuner/v1/model/compose/glm53/__init__.py",
            "xtuner/v1/model/compose/qwen3_vl/__init__.py",
            "xtuner/v1/model/compose/deepseek_v41/__init__.py",
            "xtuner/v1/float8/untracked.py",
            ".pre-commit-config.yaml",
            ".github/workflows/extra.yml",
            "ci/workflow/extra.yaml",
        ]
        for rel in untracked_core:
            _write(root, rel, "V = 1\n")

        # 被 .gitignore 忽略的核心路径与非核心路径均不应报红
        _write(root, "xtuner/v1/model/core/ignored/secret.py", "V = 1\n")
        non_core_untracked = ["xtuner/v1/model/qwen3/new_untracked.py", "tests/rl/test_new_family.py"]
        for rel in non_core_untracked:
            _write(root, rel, "V = 1\n")

        expected_core = {tracked_core[0], staged_new, tracked_core[1], tracked_core[2], *untracked_core}
        violations = mod.check_new_model_diff(root, other_ref)
        assert len(violations) == len(expected_core), (len(violations), violations)
        for rel in expected_core:
            assert any(v.startswith(f"NEW-MODEL-DIFF: {rel}:") for v in violations), (rel, violations)
        assert not any(
            other_only_rel in v or "ignored/secret.py" in v or rel in v
            for v in violations
            for rel in non_core_untracked
        )

        # 撤销工作区与暂存区回 base_sha 并仅删除本测试创建的未跟踪文件后恢复全绿
        git("reset", "--hard", base_sha)
        for rel in untracked_core + non_core_untracked:
            p = root / rel
            if p.exists():
                p.unlink()
        assert mod.check_new_model_diff(root, other_ref) == []

    def test_check_new_model_diff_git_mv_out_of_core_zone(self, tmp_path, monkeypatch, capsys) -> None:
        # 验证 git mv 将只读核心文件移出核心目录时（已暂存与已提交两种形态）都报告源路径并触发 NEW-MODEL-DIFF
        mod = _load_checker()
        root = Path(tmp_path)

        def git(*args: str) -> str:
            return subprocess.run(["git", *args], cwd=root, capture_output=True, text=True, check=True).stdout.strip()

        git("init", "-q")
        git("config", "user.email", "test@example.com")
        git("config", "user.name", "Test")
        git("config", "commit.gpgsign", "false")
        core_rel = "xtuner/v1/model/core/moved_core.py"
        moved_rel = "moved_outside_core.py"
        _write(root, core_rel, "VALUE = 1\n")
        git("add", ".")
        git("commit", "-q", "-m", "base")
        base_sha = git("rev-parse", "HEAD")
        assert mod.check_new_model_diff(root, base_sha) == []

        git("mv", core_rel, moved_rel)
        staged = mod.check_new_model_diff(root, base_sha)
        assert any(v.startswith(f"NEW-MODEL-DIFF: {core_rel}:") for v in staged), staged

        git("commit", "-q", "-m", "git-mv-core-out")
        committed = mod.check_new_model_diff(root, base_sha)
        assert any(v.startswith(f"NEW-MODEL-DIFF: {core_rel}:") for v in committed), committed

        monkeypatch.setattr(mod, "ROOT", root)
        assert mod.main(["--check-new-model-diff", base_sha]) == 1
        assert core_rel in capsys.readouterr().err

    def test_cold_start_hf_isolation_subprocess(self) -> None:
        # 验证屏蔽 transformers/safetensors/huggingface_hub 后核心三包与 deepep 子进程冷启动导入成功
        script = (
            "import importlib, sys\n"
            "BLOCKED = {'transformers', 'safetensors', 'huggingface_hub'}\n"
            "class _Blocker:\n"
            "    def find_spec(self, fullname, path=None, target=None):\n"
            "        if fullname.split('.', 1)[0] in BLOCKED:\n"
            "            raise ModuleNotFoundError('Blocked HF dependency: ' + fullname)\n"
            "        return None\n"
            "sys.meta_path.insert(0, _Blocker())\n"
            "for _mod in ('xtuner.v1.ops', 'xtuner.v1.module', 'xtuner.v1.model', 'xtuner.v1.model.registry',\n"
            "             'xtuner.v1.model.core', 'xtuner.v1.module.dispatcher.deepep'):\n"
            "    importlib.import_module(_mod)\n"
            "assert 'xtuner.v1.model.hf' not in sys.modules\n"
            "assert not any(name.split('.', 1)[0] in BLOCKED for name in sys.modules), sys.modules.keys()\n"
            "print('COLD_START_HF_ISOLATED_OK')\n"
        )
        env = os.environ.copy()
        env.update(
            {
                "CUDA_VISIBLE_DEVICES": "",
                "PYTHONPATH": str(REPO_ROOT) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else ""),
                "PYTHONDONTWRITEBYTECODE": "1",
                "XTUNER_DETERMINISTIC": "0",
            }
        )
        proc = subprocess.run(
            [sys.executable, "-c", script],
            cwd=REPO_ROOT,
            env=env,
            capture_output=True,
            text=True,
            timeout=120,
        )
        assert proc.returncode == 0, proc.stderr
        assert "COLD_START_HF_ISOLATED_OK" in proc.stdout


# fmt: off
_SINGLE_MODEL_TOKENS = ("deepseek", "dsv4", "qwen", "chatglm", "glm", "gpt_oss", "gptoss", "kimi", "minimax", "ernie",
                        "llama", "intern", "mistral", "gemma", "baichuan", "stepfun", "v41_", "kpool")
# fmt: on
_FORBIDDEN_SC_FIELDS = frozenset(
    {
        "token_types",
        "raw_token_types",
        "_raw_token_types",
        "token_type_ids",
        "raw_token_type_ids",
        "token_type_field_names",
        "v41_image_markers",
        "deepseek_v41_token_types",
        "deepstack_visual_embeds",
        "visual_pos_masks",
    }
)


def _iter_module_scope_imports(stmts, tc_names):
    """遍历模块导入期会执行的 import（跳过函数体懒导入与 TYPE_CHECKING 分支）。"""
    for stmt in stmts:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        if isinstance(stmt, ast.If) and isinstance(stmt.test, ast.Name) and stmt.test.id in tc_names:
            yield from _iter_module_scope_imports(stmt.orelse, tc_names)
        elif isinstance(stmt, (ast.With, ast.AsyncWith)):
            yield from _iter_module_scope_imports(stmt.body, tc_names)
        elif isinstance(stmt, (ast.If, ast.For, ast.While, ast.AsyncFor)):
            yield from _iter_module_scope_imports(stmt.body, tc_names)
            yield from _iter_module_scope_imports(stmt.orelse, tc_names)
        elif isinstance(stmt, ast.Try):
            yield from _iter_module_scope_imports(stmt.body, tc_names)
            for handler in stmt.handlers:
                yield from _iter_module_scope_imports(handler.body, tc_names)
            yield from _iter_module_scope_imports(stmt.orelse, tc_names)
            yield from _iter_module_scope_imports(stmt.finalbody, tc_names)
        elif isinstance(stmt, ast.ClassDef):
            yield from _iter_module_scope_imports(stmt.body, tc_names)
        elif isinstance(stmt, (ast.Import, ast.ImportFrom)):
            yield stmt


def _top_level_triton_imports(source: str) -> list[str]:
    tree = ast.parse(source)
    tc_names = {"TYPE_CHECKING"}
    for node in tree.body:
        if isinstance(node, ast.ImportFrom) and node.module in ("typing", "typing_extensions"):
            for alias in node.names:
                if alias.name == "TYPE_CHECKING":
                    tc_names.add(alias.asname or alias.name)
    hits: list[str] = []
    for node in _iter_module_scope_imports(tree.body, tc_names):
        if isinstance(node, ast.Import):
            for alias in node.names:
                mod = alias.name
                if (
                    mod == "triton"
                    or mod.startswith("triton.")
                    or mod.endswith(".triton")
                    or "reference_triton" in mod
                ):
                    hits.append(f"line {node.lineno}: {mod}")
        else:
            mod = node.module or ""
            is_triton = (
                mod == "triton" or mod.startswith("triton.") or mod.endswith(".triton") or "reference_triton" in mod
            )
            has_triton_alias = any(a.name in {"triton", "reference_triton"} for a in node.names)
            if is_triton or has_triton_alias:
                names = ", ".join(a.name for a in node.names)
                hits.append(
                    f"line {node.lineno}: from {mod} import {names}" if mod else f"line {node.lineno}: {names}"
                )
    return hits


def _is_single_model_ops_file(rel_posix: str) -> bool:
    rel = Path(rel_posix)
    if rel.suffix != ".py":
        return False
    return any(token in part.lower() for part in rel.with_suffix("").parts for token in _SINGLE_MODEL_TOKENS)


class TestMergedRuntimeBoundaryBehaviors:
    """合并自过渡期边界测试的非重复运行时/AST 行为护栏。"""

    def test_sequence_context_live_hygiene(self) -> None:
        # 验证真实 SequenceContext 非 dataclass、保留普通 __dict__ 且无模型私有字段泄漏
        assert not dataclasses.is_dataclass(SequenceContext)
        assert "__slots__" not in SequenceContext.__dict__
        ids = torch.zeros(1, 3, dtype=torch.long)
        ctx = SequenceContext.from_input_ids((ids,), device="cpu")
        assert not dataclasses.is_dataclass(ctx)
        assert hasattr(ctx, "__dict__") and vars(ctx) is ctx.__dict__
        init_params = set(inspect.signature(SequenceContext.__init__).parameters) - {"self"}
        annotations = set(getattr(SequenceContext, "__annotations__", {}))
        leaked = (init_params | annotations) & _FORBIDDEN_SC_FIELDS
        assert not leaked, f"Model-private fields leaked onto SequenceContext: {sorted(leaked)}"
        for attr in ("token_types", "raw_token_types", "v41_image_markers"):
            assert not hasattr(ctx, attr)

    def test_deepseek_v41_reference_and_triton_import_checker(self) -> None:
        # 验证 deepseek_v41/reference.py 顶层零 triton 导入，且绝对/相对 reference_triton 导入均被拦截
        ref_path = REPO_ROOT / "xtuner" / "v1" / "model" / "deepseek_v41" / "reference.py"
        if ref_path.exists():
            hits = _top_level_triton_imports(ref_path.read_text(encoding="utf-8"))
            assert not hits, f"Top-level Triton imports in {ref_path}: {hits}"
        sample = (
            "import triton\n"
            "from . import reference_triton\n"
            "from .reference_triton import kernel\n"
            "from typing import TYPE_CHECKING\n"
            "if TYPE_CHECKING:\n"
            "    import triton.language\n"
            "def run():\n"
            "    import triton\n"
            "    from . import reference_triton\n"
        )
        assert len(_top_level_triton_imports(sample)) == 3
        triton_sample = (
            "from xtuner.v1.model.deepseek_v41 import reference_triton\n"
            "from ... import reference_triton\n"
            "from xtuner.v1.model.deepseek_v41.ops._reference_triton import kernel\n"
            "from xtuner.v1.ops.comm import _a2a_triton\n"
        )
        assert len(_top_level_triton_imports(triton_sample)) == 3
        for bad in (
            "flash_attn/sink_gpt_oss.py",
            "sparse_mla/cooperative_kpool.py",
            "flash_attn/flash_attn_deepseek_v41.py",
            "act_fn_qwen3.py",
            "deepseek_v41/kernel.py",
            "sparse_mla/kimi_sparse.py",
        ):
            assert _is_single_model_ops_file(bad), bad
        for ok in (
            "sparse_mla/__init__.py",
            "sparse_mla/flash_mla_cudnn.py",
            "kv_cache_quant.py",
            "act_fn.py",
            "moe/cuda/permute_unpermute.py",
        ):
            assert not _is_single_model_ops_file(ok), ok

    def test_moe_ffn_linear_contract_and_no_transition_glue(self) -> None:
        # 验证 moe_ffn.py 遵循 L3 纯净契约（无 PreMLPStep/forward_domino_moe_layer/LayerForwardOutput），_run_tickets 调 _combine_epilogue 与 maybe_mark_dynamic，且主干无过渡胶水
        path = REPO_ROOT / "xtuner" / "v1" / "module" / "decoder_layer" / "moe_ffn.py"
        source = path.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(path))
        classes = {n.name: n for n in tree.body if isinstance(n, ast.ClassDef)}
        assert "PreMoEOutput" not in classes and "PreMoEOutput" not in source
        assert "PreMLPStep" not in classes and "LayerForwardOutput" not in classes
        assert {"DispatchTicket", "MoEFFNConfig", "MoEFFN"} <= set(classes)
        mlp_methods = {n.name for n in classes["MoEFFN"].body if isinstance(n, ast.FunctionDef)}
        assert "execute" not in mlp_methods and "run_domino" not in mlp_methods
        assert "prepare_single_input" not in mlp_methods and "prepare_layer_inputs" not in mlp_methods
        assert {
            "supports_async_domino",
            "route",
            "pre_dispatch",
            "shared_experts_forward",
            "_combine_epilogue",
            "_run_tickets",
            "forward",
            "forward_domino",
        } <= mlp_methods
        run_tickets_def = next(
            n for n in classes["MoEFFN"].body if isinstance(n, ast.FunctionDef) and n.name == "_run_tickets"
        )
        assert any(
            isinstance(n, ast.Call)
            and isinstance(n.func, ast.Attribute)
            and n.func.attr == "_combine_epilogue"
            and isinstance(n.func.value, ast.Name)
            and n.func.value.id == "self"
            for n in ast.walk(run_tickets_def)
        )
        assert any(
            isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "maybe_mark_dynamic"
            for n in ast.walk(run_tickets_def)
        )
        fns = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
        assert "forward_domino_moe_layer" not in fns
        from xtuner.v1.module.decoder_layer import BaseMoEDecoderLayer, LayerForwardOutput, MoEInput
        from xtuner.v1.module.decoder_layer.moe_ffn import DispatchTicket

        assert (
            issubclass(LayerForwardOutput, tuple) and issubclass(DispatchTicket, tuple) and issubclass(MoEInput, tuple)
        )
        assert not dataclasses.is_dataclass(LayerForwardOutput) and not dataclasses.is_dataclass(DispatchTicket)
        assert not dataclasses.is_dataclass(MoEInput)
        assert LayerForwardOutput._fields == ("hidden_states", "router_results", "next_carry", "tap_feature")
        assert hasattr(BaseMoEDecoderLayer, "_before_mlp") and hasattr(BaseMoEDecoderLayer, "_after_mlp")
        backbone_path = REPO_ROOT / "xtuner" / "v1" / "model" / "core" / "backbone.py"
        backbone_src = backbone_path.read_text(encoding="utf-8")
        assert "seq_ctx.inputs_embeds.clone()" in backbone_src
        assert "normalize_stage1" not in backbone_src and "_call_decoder_layer" not in backbone_src
        backbone_tree = ast.parse(backbone_src, filename=str(backbone_path))
        moe_cls = next(n for n in backbone_tree.body if isinstance(n, ast.ClassDef) and n.name == "MoE")
        assert not any(isinstance(n, ast.FunctionDef) and n.name == "_call_decoder_layer" for n in moe_cls.body)
