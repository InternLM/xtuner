"""``check_model_boundaries.py`` 核心与 ops 规则（R1-R10 / OPS-R3-R6 / F12）正反例单元测试。
- TestModelBoundaryCheckerCoreRules
  - test_r1_strict_7_rank_dag_edges_and_d11, test_r1_zero_rope_allowlist_and_verified_shim_exemption
  - test_r1_except_match_try_star_ast_traversal, test_r2_single_model_tokens_ops_and_ops_core
  - test_r3_flattened_and_legacy_cross_family_ops, test_r4_public_vs_private_jit_leaves_and_ops_core
  - test_r4_module_core_top_level_deep_ep, test_r4_canonical_ops_reexport_impl_closure
  - test_r4_private_leaf_outside_ops_pulled_into_public_closure, test_r5_base_purity_and_legacy_shim
  - test_r6_deleted_legacy_symbols_ast_scan, test_r7_sequence_context_hygiene
  - test_r8_compile_resolver_class_setattr_model_core, test_r9_core_infra_no_model_branching_all_packages
  - test_r10_readme_line_budgets_all_packages, test_r10_readme_char_budget_rejects_single_line_wall
  - test_r9_startswith_tuple_and_intern_variants, test_f12_model_core_and_module_core_import_purity
- TestModelBoundaryCheckerOpsRules
  - test_ops_r3_internal_try_import_in_ops_and_ops_core, test_ops_r5_no_global_registry_in_ops_and_ops_core
  - test_ops_r6_anchored_spec_ast_coverage, test_legacy_l2_ops_shim_dir_strict_bypass_cases
  - test_ops_r6_ops_core_blocked_deps_subprocess_real
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]


def _load_checker():
    script = REPO_ROOT / ".dev_scripts" / "check_model_boundaries.py"
    spec = importlib.util.spec_from_file_location("check_model_boundaries_mod", script)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _write(root: Path, rel: str, content: str) -> Path:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return path


_CONFORMANCE_SUITE_STUB = "class TestMounted(ModelConformanceSuite):\n    pass\n"


class TestModelBoundaryCheckerCoreRules:
    """通过最小临时文件树验证 R1-R10（含 7 秩 DAG、D11、ops_core 扩展）的正例放行与反例拦截。"""

    def setup_method(self, method) -> None:
        import tempfile

        self._tmp = tempfile.TemporaryDirectory()

    def teardown_method(self, method) -> None:
        self._tmp.cleanup()

    def test_r1_strict_7_rank_dag_edges_and_d11(self) -> None:
        # 验证 R1 拦截全部指定上行边（module_core->module、model_core->model_hf、ops_core->ops 等）与 D11，放行同秩/下行
        mod = _load_checker()
        root = Path(self._tmp.name)
        _write(root, "xtuner/v1/module_core/a.py", "from xtuner.v1.module.router import RouterResults\n")
        _write(root, "xtuner/v1/model_core/a.py", "from xtuner.v1.model_hf.checkpoint_io import CheckpointIO\n")
        _write(root, "xtuner/v1/ops_core/base.py", "from xtuner.v1.ops.attn import MHA\n")
        _write(
            root,
            "xtuner/v1/module/rope/rope.py",
            "def build():\n    from xtuner.v1.model_core.types import TransformerConfig\n    return TransformerConfig\n",
        )
        _write(root, "xtuner/v1/module/attention/mha.py", "from xtuner.v1.model.qwen3 import Qwen3DenseConfig\n")
        _write(root, "xtuner/v1/model_core/b.py", "def f():\n    import xtuner.v1.model\n")
        _write(root, "xtuner/v1/ops/a.py", "import xtuner.v1.module_core.linear\n")
        _write(root, "xtuner/v1/model_hf/c.py", "from ..model.qwen3 import Qwen3DenseConfig\n")
        _write(root, "xtuner/v1/loss/ce_loss.py", "from xtuner.v1.model.qwen3 import Qwen3DenseConfig\n")
        _write(root, "xtuner/v1/data_proto/messages.py", "def f():\n    from xtuner.v1.model_core.types import X\n")

        r1 = mod.check_r1_reverse_imports(root)
        assert len(r1) == 10, r1
        assert all(v.startswith("R1: xtuner/v1/") for v in r1)
        assert sum("module_core (rank 3) -> module (rank 4)" in v for v in r1) == 1
        assert sum("model_core (rank 5) -> model_hf (rank 6)" in v for v in r1) == 1
        assert sum("ops_core (rank 1) -> ops (rank 2)" in v for v in r1) == 1
        assert sum("rope.py" in v for v in r1) == 1

        _write(
            root,
            "xtuner/v1/module_core/ok.py",
            "from typing import TYPE_CHECKING\n"
            "if TYPE_CHECKING:\n"
            "    from xtuner.v1.module import GreedyRouterConfig\n"
            "from xtuner.v1.ops_core.base import OpBackend\n"
            "from xtuner.v1.module_core.linear import build_linear\n",
        )
        assert len(mod.check_r1_reverse_imports(root)) == 10

    def test_r1_zero_rope_allowlist_and_verified_shim_exemption(self) -> None:
        # 验证 rope.py 历史 6 边函数体豁免彻底删除，外部兼容 shim 仅在纯 re-export 内容校验通过时豁免
        mod = _load_checker()
        assert not hasattr(mod, "_ROPE_LEGACY_FUNCTION_BODY_MODEL_IMPORT")
        root = Path(self._tmp.name)
        six_imports = "".join(
            f"def f{i}():\n    from xtuner.v1.model.base import TransformerConfig\n    return TransformerConfig\n"
            for i in range(6)
        )
        _write(root, "xtuner/v1/module/rope/rope.py", six_imports)
        assert len(mod.check_r1_reverse_imports(root)) == 6

        shim_rel = "xtuner/v1/module/decoder_layer/mhc.py"
        _write(
            root,
            shim_rel,
            "from xtuner.v1.model_core.types import TransformerConfig\n__all__ = ['TransformerConfig']\n",
        )
        # module(4) -> model_core(5) 本属上行，但纯 re-export 外部兼容 shim 豁免
        assert not any("mhc.py" in v for v in mod.check_r1_reverse_imports(root))
        _write(root, shim_rel, "from xtuner.v1.model_core.types import TransformerConfig\nVALUE = 1\n")
        assert sum("mhc.py" in v for v in mod.check_r1_reverse_imports(root)) == 1

    def test_r1_except_match_try_star_ast_traversal(self) -> None:
        # 验证 R1 穿透 except、裸 except、TryStar 与 match/case 分支（含函数体内），忽略 TYPE_CHECKING
        mod = _load_checker()
        root = Path(self._tmp.name)
        _write(
            root,
            "xtuner/v1/ops/attn/bad_handlers.py",
            "try:\n"
            "    pass\n"
            "except Exception:\n"
            "    from xtuner.v1.model.base import BaseModel\n"
            "try:\n"
            "    pass\n"
            "except* ValueError:\n"
            "    import xtuner.v1.module\n"
            "match mode:\n"
            "    case 'a':\n"
            "        from xtuner.v1 import module_core\n"
            "def f(x):\n"
            "    try:\n"
            "        x()\n"
            "    except:\n"
            "        import xtuner.v1.model.moe.deepseek_v3\n"
            "    match x:\n"
            "        case {'k': 1}:\n"
            "            from xtuner.v1.model_hf import adapter\n"
            "    from typing import TYPE_CHECKING\n"
            "    if TYPE_CHECKING:\n"
            "        import xtuner.v1.model.base\n",
        )
        r1 = mod.check_r1_reverse_imports(root)
        assert len(r1) == 5, r1

    def test_r2_single_model_tokens_ops_and_ops_core(self) -> None:
        # 验证 R2/OPS-R4 空白名单同时拦截 ops/ 与 ops_core/ 下的单模型文件/目录名，放行通用命名
        mod = _load_checker()
        assert mod._LEGACY_OPS_FILE_ALLOWLIST == frozenset()
        root = Path(self._tmp.name)
        for rel in (
            "xtuner/v1/ops/qwen3_attn.py",
            "xtuner/v1/ops/sparse_mla/kpool.py",
            "xtuner/v1/ops/gpt_oss/x.py",
            "xtuner/v1/ops_core/glm_helper.py",
            "xtuner/v1/ops_core/deepseek/foo.py",
        ):
            _write(root, rel, "VALUE = 1\n")
        _write(root, "xtuner/v1/ops/sparse_mla/cudnn_dsa.py", "VALUE = 1\n")
        _write(root, "xtuner/v1/ops_core/base.py", "VALUE = 1\n")
        violations = mod.check_r2_single_model_ops_files(root)
        assert len(violations) == 5 and all(v.startswith("R2:") for v in violations)

    def test_r3_flattened_and_legacy_cross_family_ops(self) -> None:
        # 验证扁平 model/<family>/ops 与旧布局跨家族私有 ops 导入全部拦截（glm53/qwen3 指定反例），同家族放行
        mod = _load_checker()
        root = Path(self._tmp.name)
        _write(root, "xtuner/v1/model/glm53/text.py", "from xtuner.v1.model.gpt_oss.ops import A\n")
        _write(root, "xtuner/v1/model/qwen3/moe.py", "from xtuner.v1.model.gpt_oss.ops import B\n")
        _write(root, "xtuner/v1/model/qwen3/dense.py", "from xtuner.v1.model.glm53.ops import C\n")
        _write(
            root,
            "xtuner/v1/model/glm53/rel.py",
            "from ..gpt_oss.ops import D\ndef f():\n    from xtuner.v1.model.qwen3.ops import E\n",
        )
        _write(root, "xtuner/v1/model/moe/glm53/legacy.py", "from xtuner.v1.model.gpt_oss.ops import F\n")
        _write(
            root,
            "xtuner/v1/model/qwen3/ok.py",
            "from xtuner.v1.model.qwen3.ops import Q\nfrom .ops import W\nfrom xtuner.v1.ops.moe import G\n",
        )
        violations = mod.check_r3_cross_model_ops_imports(root)
        assert len(violations) == 6 and all(v.startswith("R3:") for v in violations), violations

    def test_r4_public_vs_private_jit_leaves_and_ops_core(self) -> None:
        # 验证 R4 覆盖 ops_core、ops、扁平 model/<family>/ops 与 reference.py，隔离私有 JIT 叶子且拦截被顶层引用叶子
        mod = _load_checker()
        root = Path(self._tmp.name)
        _write(
            root,
            "xtuner/v1/ops_core/attn_bad.py",
            "try:\n    import triton\nexcept ImportError:\n    triton = None\n",
        )
        _write(root, "xtuner/v1/ops/kda/_good_kernel.py", "import triton\ndef kernel():\n    return triton\n")
        _write(
            root,
            "xtuner/v1/ops/kda/lazy_user.py",
            "def run():\n    from xtuner.v1.ops.kda import _good_kernel\n    return _good_kernel\n",
        )
        _write(root, "xtuner/v1/ops/kda/_bad_leaf.py", "import tilelang\n")
        _write(root, "xtuner/v1/ops/kda/eager_user.py", "from xtuner.v1.ops.kda import _bad_leaf\n")
        _write(root, "xtuner/v1/model/glm53/ops/_sink_kernel.py", "import triton\n")
        _write(
            root,
            "xtuner/v1/model/glm53/ops/l2_lazy.py",
            "def f():\n    from ._sink_kernel import x\n    return x\n",
        )
        _write(root, "xtuner/v1/model/deepseek_v41/reference.py", "import triton\n")

        violations = mod.check_r4_optional_dep_imports(root)
        assert any("ops_core/attn_bad.py" in v for v in violations), violations
        assert any("_bad_leaf.py" in v and "eager_user.py" in v for v in violations)
        assert not any("_good_kernel.py" in v for v in violations)
        assert not any("_sink_kernel.py" in v for v in violations)
        assert any("reference.py" in v for v in violations)

    def test_r4_module_core_top_level_deep_ep(self) -> None:
        # 验证 R4 扩展拦截 module_core 模块顶层 deep_ep 导入并放行函数体内懒导入
        mod = _load_checker()
        root = Path(self._tmp.name)
        _write(root, "xtuner/v1/module_core/dispatcher/bad_deepep.py", "from deep_ep import EventOverlap\n")
        _write(
            root,
            "xtuner/v1/module_core/dispatcher/lazy_ok.py",
            "def load():\n    from deep_ep import EventOverlap\n    return EventOverlap\n",
        )
        violations = mod.check_r4_optional_dep_imports(root)
        assert len(violations) == 2 and all("module_core/dispatcher/bad_deepep.py:1:" in v for v in violations), (
            violations
        )

    def test_r4_canonical_ops_reexport_impl_closure(self) -> None:
        # 验证 canonical model/<family>/ops/__init__.py re-export ..impl 不能把 impl.py 顶层 triton 偷渡进模块导入期
        mod = _load_checker()
        root = Path(self._tmp.name)
        _write(root, "xtuner/v1/model/fakefam/ops/__init__.py", "from ..impl import SINK_OP\n__all__ = ['SINK_OP']\n")
        _write(root, "xtuner/v1/model/fakefam/impl.py", "import triton\nSINK_OP = object()\n")
        violations = mod.check_r4_optional_dep_imports(root)
        assert len(violations) == 1 and "model/fakefam/impl.py:1:" in violations[0], violations

    def test_r4_private_leaf_outside_ops_pulled_into_public_closure(self) -> None:
        # 验证公共 ops 与 reference.py 模块顶层引用 ops/ 外的 _*.py 私有 JIT 叶子时同样被 R4 拦截，函数体懒导入放行
        mod = _load_checker()
        root = Path(self._tmp.name)
        _write(root, "xtuner/v1/model/fakefam/ops/__init__.py", "from .._impl import SINK_OP\n__all__ = ['SINK_OP']\n")
        _write(root, "xtuner/v1/model/fakefam/_impl.py", "import triton\nSINK_OP = object()\n")
        _write(root, "xtuner/v1/model/deepseek_v41/reference.py", "from ._reference_triton import k\n")
        _write(root, "xtuner/v1/model/deepseek_v41/_reference_triton.py", "import triton\n")

        violations = mod.check_r4_optional_dep_imports(root)
        assert len(violations) == 2, violations
        assert sum("model/fakefam/_impl.py:1:" in v for v in violations) == 1
        assert sum("_reference_triton.py:1:" in v for v in violations) == 1

        _write(
            root,
            "xtuner/v1/model/fakefam/ops/__init__.py",
            "def get():\n    from .._impl import SINK_OP\n    return SINK_OP\n",
        )
        _write(
            root,
            "xtuner/v1/model/deepseek_v41/reference.py",
            "def get():\n    from ._reference_triton import k\n    return k\n",
        )
        assert mod.check_r4_optional_dep_imports(root) == []

    def test_r5_base_purity_and_legacy_shim(self) -> None:
        # 验证 R5 无行数上限（600 行纯净 base.py 放行），拦截 model_hf/transformers 导入与 BaseModel 任意方法 HF 字段写入，且模型基垫片仅允许纯 re-export
        mod = _load_checker()
        root = Path(self._tmp.name)
        _write(
            root,
            "xtuner/v1/model_core/base.py",
            "class BaseModel:\n    def __init__(self) -> None:\n        self._checkpoint_io = None\n"
            + "\n".join(f"# {i}" for i in range(600)),
        )
        assert len((root / "xtuner/v1/model_core/base.py").read_text(encoding="utf-8").splitlines()) > 600
        assert mod.check_r5_base_purity(root) == []

        # 模块顶层与函数体内的 model_hf / transformers 导入均拦截
        _write(
            root,
            "xtuner/v1/model_core/base.py",
            "from xtuner.v1.model_hf.checkpoint_io import CheckpointIO\n"
            "class BaseModel:\n    def load(self):\n        from transformers import AutoConfig\n        return AutoConfig\n",
        )
        violations = mod.check_r5_base_purity(root)
        assert len(violations) == 2 and all(v.startswith("R5: xtuner/v1/model_core/base.py:") for v in violations)

        # BaseModel 任意方法内赋值或 setattr HF 字段（含 _async_hf*）均拦截
        _write(
            root,
            "xtuner/v1/model_core/base.py",
            "class BaseModel:\n"
            "    def __init__(self):\n"
            "        self._hf_path = None\n"
            "    def prepare(self):\n"
            "        self._async_hf_handle = object()\n"
            "        setattr(self, 'load_spec_mapping', None)\n"
            "        self.__dict__['raw_hf_config'] = {}\n",
        )
        violations = mod.check_r5_base_purity(root)
        assert len(violations) == 4 and all(v.startswith("R5: xtuner/v1/model_core/base.py:") for v in violations)

        # model/base.py 纯 re-export 垫片放行，出现 class/def 即拦截
        _write(
            root,
            "xtuner/v1/model/base.py",
            '"""shim"""\nfrom xtuner.v1.model_core.base import BaseModel\n__all__ = ["BaseModel"]\n',
        )
        _write(root, "xtuner/v1/model_core/base.py", "class BaseModel:\n    pass\n")
        assert mod.check_r5_base_purity(root) == []
        _write(
            root,
            "xtuner/v1/model/base.py",
            "from xtuner.v1.model_core.base import BaseModel\nclass Extra:\n    pass\ndef helper():\n    return 1\n",
        )
        violations = mod.check_r5_base_purity(root)
        assert len(violations) == 2 and all(v.startswith("R5: xtuner/v1/model/base.py:") for v in violations)
        assert any("legacy shim forbids definition of Extra" in v for v in violations)

    def test_r6_deleted_legacy_symbols_ast_scan(self) -> None:
        # 验证 R6 拦截 AST 标识符/属性/导入引用，且不拦截普通字符串常量
        mod = _load_checker()
        root = Path(self._tmp.name)
        _write(
            root,
            "xtuner/v1/model_core/bad.py",
            "from xtuner.v1.module_core import DenseDecoderLayer\nx = PreMoEOutput()\ny = MoEFFN.execute\nz = obj.GLM52MTPLayer\n",
        )
        _write(root, "tests/model/doc_ok.py", 'DOC = "PreMoEOutput DenseDecoderLayer MoEFFN.execute"\n')
        violations = mod.check_r6_deleted_legacy_symbols(root)
        assert len(violations) == 4 and all(v.startswith("R6:") for v in violations)

    def test_r7_sequence_context_hygiene(self) -> None:
        # 验证 R7 精确作用于 SequenceContext 类本身，不误伤同文件 DeepStackExtra.visual_pos_masks
        mod = _load_checker()
        root = Path(self._tmp.name)
        _write(
            root,
            "xtuner/v1/data_proto/sequence_context.py",
            "class DeepStackExtra:\n    __slots__ = ('visual_embeds', 'visual_pos_masks')\n"
            "class SequenceContext:\n    def __init__(self, token_types=None):\n        self.token_types = token_types\n",
        )
        _write(
            root,
            "xtuner/v1/train/sp_batch_broadcast.py",
            "ctx = SequenceContext.__new__(SequenceContext)\n",
        )
        violations = mod.check_r7_sequence_context_hygiene(root)
        assert len(violations) == 2 and all(v.startswith("R7:") for v in violations)

        _write(
            root,
            "xtuner/v1/data_proto/sequence_context.py",
            "class DeepStackExtra:\n    __slots__ = ('visual_embeds', 'visual_pos_masks')\n"
            "class SequenceContext:\n    def __init__(self, input_ids=None):\n        self.input_ids = input_ids\n",
        )
        _write(root, "xtuner/v1/train/sp_batch_broadcast.py", "ctx = SequenceContext.from_broadcast_dict(d)\n")
        assert mod.check_r7_sequence_context_hygiene(root) == []

        _write(
            root,
            "xtuner/v1/data_proto/sequence_context.py",
            "from dataclasses import dataclass\n@dataclass\nclass SequenceContext:\n    __slots__ = ('x',)\n",
        )
        assert len(mod.check_r7_sequence_context_hygiene(root)) == 2

    def test_r8_compile_resolver_class_setattr_model_core(self) -> None:
        # 验证 R8 在 model_core/compile_resolver.py 拦截对类对象的 setattr，实例方法绑定放行
        mod = _load_checker()
        root = Path(self._tmp.name)
        _write(
            root,
            "xtuner/v1/model_core/compile_resolver.py",
            "class CompileResolver:\n    def bind(self, cls, raw_mod):\n        setattr(cls, 'f', 1)\n        setattr(raw_mod, 'f', 2)\n",
        )
        violations = mod.check_r8_compile_resolver_no_class_mutation(root)
        assert len(violations) == 1 and violations[0].startswith("R8: xtuner/v1/model_core/compile_resolver.py:")

        _write(
            root,
            "xtuner/v1/model_core/compile_resolver.py",
            "class CompileResolver:\n"
            "    def bind(self, cls, raw_mod):\n"
            "        setattr(type(raw_mod), 'f', 1)\n"
            "        setattr(raw_mod.__class__, 'g', 2)\n"
            "        setattr(CompileResolver, 'h', 3)\n"
            "        setattr(raw_mod, 'ok', 4)\n",
        )
        assert len(mod.check_r8_compile_resolver_no_class_mutation(root)) == 3

    def test_r9_core_infra_no_model_branching_all_packages(self) -> None:
        # 验证 R9 覆盖 ops_core/module_core/model_core/model_hf 四目录的导入、元组/集合成员、MatchValue、startswith 比较
        mod = _load_checker()
        root = Path(self._tmp.name)
        _write(
            root,
            "xtuner/v1/model_hf/adapter.py",
            "from xtuner.v1.model.qwen3 import Qwen3DenseConfig\ndef f(t):\n    return t in ('qwen3', 'other')\n",
        )
        _write(
            root,
            "xtuner/v1/model_core/backbone.py",
            "def f(model_type, name):\n    match model_type:\n        case 'glm': return 1\n    return name.startswith('deepseek')\n",
        )
        _write(
            root,
            "xtuner/v1/ops_core/base.py",
            "def f(x):\n    from xtuner.v1.model.glm53 import C\n    return x in {'gpt_oss', 'ok'}\n",
        )
        _write(
            root,
            "xtuner/v1/module_core/decoder_layer/standard_decoder_layer.py",
            "from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n    from xtuner.v1.model.qwen3 import Q\n"
            "def f(x):\n    return x not in ('qwen3_vl', 'ok')\n",
        )
        violations = mod.check_r9_no_model_branching_in_core_infra(root)
        assert len(violations) == 7 and all(v.startswith("R9:") for v in violations), violations
        assert sum("standard_decoder_layer.py" in v for v in violations) == 1

        for p in root.rglob("*.py"):
            p.write_text("VALUE = 1\n", encoding="utf-8")
        assert mod.check_r9_no_model_branching_in_core_infra(root) == []

    def test_r10_readme_line_budgets_all_packages(self) -> None:
        # 验证全部必读 README 的行数预算精确生效，缺失 README 不报错
        mod = _load_checker()
        root = Path(self._tmp.name)
        assert mod.check_r10_model_readme_budget(root) == []
        readme_paths = (
            "xtuner/v1/model/README.md",
            "xtuner/v1/module/README.md",
            "xtuner/v1/model_core/README.md",
            "xtuner/v1/model_hf/README.md",
            "xtuner/v1/module_core/README.md",
            "xtuner/v1/ops/README.md",
            "xtuner/v1/ops_core/README.md",
            "xtuner/v1/model/deepseek_v41/README.md",
        )
        for rel in readme_paths:
            _write(root, rel, "\n".join(f"line {i}" for i in range(61)))
        violations = mod.check_r10_model_readme_budget(root)
        assert len(violations) == len(readme_paths), violations
        assert any("xtuner/v1/module/README.md" in v for v in violations)
        assert any("xtuner/v1/ops/README.md" in v for v in violations)

        for rel in readme_paths:
            _write(root, rel, "\n".join(f"line {i}" for i in range(60)))
        assert mod.check_r10_model_readme_budget(root) == []

    def test_r10_readme_char_budget_rejects_single_line_wall(self) -> None:
        # 验证 R10 拦截单行超过 3600 字符的 README 塞字
        mod = _load_checker()
        root = Path(self._tmp.name)
        _write(root, "xtuner/v1/model/README.md", "x" * 3600 + "\n")
        violations = mod.check_r10_model_readme_budget(root)
        assert len(violations) == 1 and "3601 chars" in violations[0] and "(budget <= 3600)" in violations[0]

    def test_r9_startswith_tuple_and_intern_variants(self) -> None:
        # 验证 R9 拦截 startswith/endswith 元组参数及 interns1/internvl 比较，不误伤 internal 单词
        mod = _load_checker()
        root = Path(self._tmp.name)
        _write(
            root, "xtuner/v1/model_hf/checkpoint_io.py", "def f(name):\n    return name.startswith(('qwen', 'glm'))\n"
        )
        _write(root, "xtuner/v1/model_core/moe.py", "def f(name):\n    return name.endswith(('internvl', 'x'))\n")
        _write(
            root,
            "xtuner/v1/module_core/decoder_layer/moe_ffn.py",
            "def f(t):\n    match t:\n        case 'interns1': return 1\n    return t == 'internal'\n",
        )
        violations = mod.check_r9_no_model_branching_in_core_infra(root)
        assert len(violations) == 3 and all(v.startswith("R9:") for v in violations), violations
        assert not any("'internal'" in v for v in violations)

        for p in root.rglob("*.py"):
            p.write_text("def f(t):\n    return t == 'internal'\n", encoding="utf-8")
        assert mod.check_r9_no_model_branching_in_core_infra(root) == []

    def test_f12_model_core_and_module_core_import_purity(self) -> None:
        # 验证 F12.1 拦截 model_core 直连 module/ops 与 module_core 穿透导入 ops.*.cuda.*，放行 ops_core/module_core
        mod = _load_checker()
        root = Path(self._tmp.name)
        _write(root, "xtuner/v1/model_core/bad_module.py", "from xtuner.v1.module.router import RouterResults\n")
        _write(root, "xtuner/v1/model_core/bad_ops.py", "import xtuner.v1.ops.quant\n")
        _write(
            root,
            "xtuner/v1/model_core/ok.py",
            "from xtuner.v1.ops_core.quant import WeightDequantizer\nfrom xtuner.v1.module_core.linear import build_linear\n",
        )
        _write(
            root,
            "xtuner/v1/module_core/bad_cuda.py",
            "from xtuner.v1.ops.moe.cuda.permute_unpermute import X\n",
        )
        _write(root, "xtuner/v1/module_core/ok_ops.py", "from xtuner.v1.ops_core.moe_permute import X\n")
        r1 = mod.check_r1_reverse_imports(root)
        assert sum("F12.1" in v for v in r1) == 3, r1
        assert any("model_core/bad_module.py" in v for v in r1)
        assert any("model_core/bad_ops.py" in v for v in r1)
        assert any("module_core/bad_cuda.py" in v for v in r1)
        assert not any("model_core/ok.py" in v or "module_core/ok_ops.py" in v for v in r1)


class TestModelBoundaryCheckerOpsRules:
    """通过最小临时文件树与真实阻塞依赖子进程验证 OPS-R3、OPS-R5、OPS-R6 与 L2 shim 判定。"""

    def setup_method(self, method) -> None:
        import tempfile

        self._tmp = tempfile.TemporaryDirectory()

    def teardown_method(self, method) -> None:
        self._tmp.cleanup()

    def test_ops_r3_internal_try_import_in_ops_and_ops_core(self) -> None:
        # 验证 OPS-R3 在 ops/ 与 ops_core/ 拦截 try/except ImportError、裸 except、TryStar 包裹内部导入，放行第三方包
        mod = _load_checker()
        root = Path(self._tmp.name)
        _write(
            root,
            "xtuner/v1/ops/attn/bad.py",
            "try:\n    from .impl import x\nexcept ImportError:\n    x = None\n"
            "try:\n    import xtuner.v1.ops.y\nexcept ModuleNotFoundError:\n    pass\n",
        )
        _write(
            root,
            "xtuner/v1/ops_core/comm/bad.py",
            "try:\n    from .impl import z\nexcept:\n    pass\n"
            "try:\n    from xtuner.v1.ops_core.base import OpBackend\nexcept* ImportError:\n    pass\n",
        )
        _write(
            root,
            "xtuner/v1/ops/attn/ok.py",
            "try:\n    import some_optional_ext\nexcept ImportError:\n    some_optional_ext = None\n",
        )
        violations = mod.check_ops_r3_internal_try_import(root)
        assert len(violations) == 4 and all(v.startswith("OPS-R3:") for v in violations), violations

    def test_ops_r5_no_global_registry_in_ops_and_ops_core(self) -> None:
        # 验证 OPS-R5 在 ops/ 与 ops_core/ 拦截 @register_op 与 OP_REGISTRY，放行静态 match
        mod = _load_checker()
        root = Path(self._tmp.name)
        _write(
            root,
            "xtuner/v1/ops_core/moe/bad.py",
            "def register_op(cls):\n    return cls\n\n@register_op\nclass Foo:\n    pass\n\nOP_REGISTRY = {}\n",
        )
        _write(root, "xtuner/v1/ops/moe/bad2.py", "@register_op\ndef bar():\n    pass\n")
        _write(
            root,
            "xtuner/v1/ops/moe/ok.py",
            "def resolve(name):\n    match name:\n        case 'a':\n            return 1\n",
        )
        violations = mod.check_ops_r5_no_global_registry(root)
        assert len(violations) == 3 and all(v.startswith("OPS-R5:") for v in violations)

    def test_ops_r6_anchored_spec_ast_coverage(self) -> None:
        # 验证 OPS-R6 覆盖 L1 与扁平 model/<family>/ops 包，缺失或非 None 锚点不齐报错，补齐锚点后放行
        mod = _load_checker()
        root = Path(self._tmp.name)
        _write(root, "xtuner/v1/ops/attn/__init__.py", "OP = object()\n")
        _write(root, "xtuner/v1/ops/sparse_mla/__init__.py", "OP = object()\n")
        _write(root, "xtuner/v1/model/flatfam/ops/__init__.py", "OP = object()\n")
        _write(root, "xtuner/v1/model/legacyfake/ops/__init__.py", "OP = object()\n")
        _write(
            root,
            "tests/ops/test_op_conformance_fake.py",
            "from xtuner._testing.op_conformance import OpConformanceSpec\n"
            "from xtuner.v1.ops.attn import OP as ATTN_OP\n"
            "from xtuner.v1.ops.sparse_mla import OP as SM_OP\n"
            "from xtuner.v1.model.flatfam.ops import OP as FLAT_OP\n"
            "S1 = OpConformanceSpec(name='a', op=ATTN_OP, make_inputs=None, call_op=None, hf_submodule_gold_fn=object())\n"
            "S2 = OpConformanceSpec(name='b', op=SM_OP, make_inputs=None, call_op=None, fp64_math_gold_fn=None)\n"
            "S3 = OpConformanceSpec(name='c', op=FLAT_OP, make_inputs=None, call_op=None, fp64_math_gold_fn=object())\n",
        )
        violations = mod.check_ops_r6_conformance_coverage_and_subprocess(root, run_subprocess=False)
        assert len(violations) == 2, violations
        assert any("'sparse_mla'" in v for v in violations)
        assert any("xtuner.v1.model.legacyfake.ops" in v for v in violations)

        _write(
            root,
            "tests/ops/test_op_conformance_l2.py",
            "from xtuner._testing.op_conformance import OpConformanceSpec\n"
            "from xtuner.v1.ops.sparse_mla import OP as SM_OP\n"
            "from xtuner.v1.model.legacyfake.ops import OP as LG_OP\n"
            "S4 = OpConformanceSpec(name='d', op=SM_OP, make_inputs=None, call_op=None, hf_submodule_gold_fn=object())\n"
            "S5 = OpConformanceSpec(name='e', op=LG_OP, make_inputs=None, call_op=None, hf_submodule_gold_fn=object())\n",
        )
        assert mod.check_ops_r6_conformance_coverage_and_subprocess(root, run_subprocess=False) == []

    def test_legacy_l2_ops_shim_dir_strict_bypass_cases(self) -> None:
        # 验证 _is_legacy_l2_ops_shim_dir 严格拒绝三类绕过（ops/sub 代码、空 __init__+_kernels、re-export ..impl），正向纯 shim 仍豁免
        mod = _load_checker()
        root = Path(self._tmp.name)
        model_root = root / "xtuner" / "v1" / "model"

        # 正向对照：旧目录全部文件纯 re-export canonical model.<fam>.ops 时才豁免，canonical 包仍须覆盖
        _write(root, "xtuner/v1/model/realfam/ops/__init__.py", "OP = object()\n")
        legacy_real = root / "xtuner" / "v1" / "model" / "moe" / "realfam" / "ops"
        _write(
            root,
            "xtuner/v1/model/moe/realfam/ops/__init__.py",
            "from xtuner.v1.model.realfam.ops import OP\n__all__ = ['OP']\n",
        )
        assert mod._is_legacy_l2_ops_shim_dir(legacy_real, model_root) is True
        assert "xtuner.v1.model.moe.realfam.ops" not in mod._l2_ops_packages(root)
        assert "xtuner.v1.model.realfam.ops" in mod._l2_ops_packages(root)
        _write(
            root,
            "tests/ops/test_op_conformance_real.py",
            "from xtuner._testing.op_conformance import OpConformanceSpec\n"
            "from xtuner.v1.model.realfam.ops import OP\n"
            "S = OpConformanceSpec(name='r', op=OP, make_inputs=None, call_op=None, hf_submodule_gold_fn=object())\n",
        )
        assert mod.check_ops_r6_conformance_coverage_and_subprocess(root, run_subprocess=False) == []

        # 绕过 1：ops/sub/*.py 夹带非 shim 实现代码 -> 旧目录不再豁免，OPS-R6 与 R4 同时拦截
        _write(
            root,
            "xtuner/v1/model/moe/realfam/ops/sub/impl.py",
            "import triton\nVALUE = 1\n",
        )
        assert mod._is_legacy_l2_ops_shim_dir(legacy_real, model_root) is False
        assert "xtuner.v1.model.moe.realfam.ops" in mod._l2_ops_packages(root)
        assert any(
            "xtuner.v1.model.moe.realfam.ops" in v
            for v in mod.check_ops_r6_conformance_coverage_and_subprocess(root, run_subprocess=False)
        )
        assert any("ops/sub/impl.py" in v for v in mod.check_r4_optional_dep_imports(root))
        (legacy_real / "sub" / "impl.py").unlink()

        # 绕过 2：空 __init__.py + _kernels/k.py -> 不能伪装成纯 re-export shim，包必须纳入 L2 并因缺 spec 失败
        _write(root, "xtuner/v1/model/emptyfam/ops/__init__.py", "OP = object()\n")
        _write(root, "xtuner/v1/model/moe/emptyfam/ops/__init__.py", "")
        _write(root, "xtuner/v1/model/moe/emptyfam/ops/_kernels/k.py", "import triton\n")
        empty_dir = model_root / "moe" / "emptyfam" / "ops"
        assert mod._is_legacy_l2_ops_shim_dir(empty_dir, model_root) is False
        assert "xtuner.v1.model.moe.emptyfam.ops" in mod._l2_ops_packages(root)
        assert any(
            "xtuner.v1.model.moe.emptyfam.ops" in v
            for v in mod.check_ops_r6_conformance_coverage_and_subprocess(root, run_subprocess=False)
        )
        assert not any("_kernels/k.py" in v for v in mod.check_r4_optional_dep_imports(root))

        # 绕过 3a：旧 shim 目录 __init__.py 改为相对 re-export `..impl` -> 非 canonical 纯 re-export，不豁免且 OPS-R6 拦截
        _write(root, "xtuner/v1/model/relfam/ops/__init__.py", "OP = object()\n")
        _write(root, "xtuner/v1/model/moe/relfam/ops/__init__.py", "from ..impl import OP\n")
        rel_dir = model_root / "moe" / "relfam" / "ops"
        assert mod._is_legacy_l2_ops_shim_dir(rel_dir, model_root) is False
        assert "xtuner.v1.model.moe.relfam.ops" in mod._l2_ops_packages(root)
        assert any(
            "xtuner.v1.model.moe.relfam.ops" in v
            for v in mod.check_ops_r6_conformance_coverage_and_subprocess(root, run_subprocess=False)
        )

        # 绕过 3b：canonical model/<fam>/ops/__init__.py re-export `..impl`（真实顶层可选依赖在 ops/ 外）-> R4 闭包拦截
        _write(root, "xtuner/v1/model/canonfam/ops/__init__.py", "from ..impl import OP\n__all__ = ['OP']\n")
        _write(root, "xtuner/v1/model/canonfam/impl.py", "import triton\nOP = 1\n")
        canon_dir = model_root / "canonfam" / "ops"
        assert mod._is_legacy_l2_ops_shim_dir(canon_dir, model_root) is False
        assert "xtuner.v1.model.canonfam.ops" in mod._l2_ops_packages(root)
        assert any("model/canonfam/impl.py" in v for v in mod.check_r4_optional_dep_imports(root))

    def test_ops_r6_ops_core_blocked_deps_subprocess_real(self) -> None:
        # 真实仓库运行 OPS-R6 阻塞依赖子进程（覆盖 ops_core 及 base/comm/tensor_parallel、ops 全公开模块与全部 L2 包）
        mod = _load_checker()
        l2_modules = list(mod._l2_ops_packages(REPO_ROOT))
        assert "xtuner.v1.model.glm53.ops" in l2_modules and "xtuner.v1.model.gpt_oss.ops" in l2_modules
        assert mod.check_ops_r6_conformance_coverage_and_subprocess(REPO_ROOT, run_subprocess=True) == []
        assert mod.check_ops_r6_conformance_coverage_and_subprocess(REPO_ROOT, run_subprocess=False) == []
