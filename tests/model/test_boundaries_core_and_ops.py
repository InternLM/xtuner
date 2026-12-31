"""``check_model_boundaries.py`` 核心与 ops 规则（R1-R10 / OPS-R3-R6 / F12）正反例单元测试。

- TestModelBoundaryCheckerCoreRules
  - test_r1_strict_7_rank_dag_edges_and_d11, test_r1_zero_rope_allowlist_and_verified_shim_exemption
  - test_r1_except_match_try_star_ast_traversal, test_r1_r2_testing_and_module_expansion_with_d15_shim
  - test_r2_single_model_tokens_ops_and_ops_core, test_r3_flattened_and_legacy_cross_family_ops
  - test_r4_public_vs_private_jit_leaves_and_ops_core, test_r4_module_core_top_level_deep_ep
  - test_r4_canonical_ops_reexport_impl_closure, test_r4_private_leaf_outside_ops_pulled_into_public_closure
  - test_r4_float8_adaptive_gemm_and_triton_lazy_wrapper, test_r5_base_purity_and_legacy_shim
  - test_r6_deleted_legacy_symbols_ast_scan, test_r7_sequence_context_hygiene
  - test_r8_compile_resolver_class_setattr_model_core, test_r9_core_infra_no_model_branching_all_packages
  - test_r9_module_and_testing_leak_kimi_and_d15_shim, test_r10_readme_line_budgets_all_packages
  - test_r10_readme_char_budget_rejects_single_line_wall, test_r9_startswith_tuple_and_intern_variants
  - test_f12_model_core_and_module_core_import_purity
  - test_r1_container_root_init_type_checking_upward_and_float8_ranks
  - test_r5_base_purity_weight_dequantizer_attr
  - test_r6_stage25_deleted_symbols_blocked_and_strings_allowed
  - test_r9_rank2_and_float8_unified_tokens_and_exact_algorithm_exemptions
- TestModelBoundaryCheckerOpsRules
  - test_ops_r3_internal_try_import_in_ops_and_ops_core, test_ops_r5_no_global_registry_in_ops_and_ops_core
  - test_ops_r6_anchored_spec_ast_coverage, test_ops_r6_backend_class_coverage_and_l2_model_op_tests
  - test_ops_r6_kda_and_gated_deltanet_l1_coverage, test_ops_r6_and_r14_reject_dangling_and_hidden_op_specs
  - test_legacy_l2_ops_shim_dir_strict_bypass_cases, test_ops_r6_ops_core_blocked_deps_subprocess_real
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


_CONFORMANCE_SUITE_STUB = "class TestMounted(ModelConformanceSuite):\n    SPEC = None\n"


class TestModelBoundaryCheckerCoreRules:
    """通过最小临时文件树验证 R1-R10（含 7 秩 DAG、D11、ops_core 扩展）的正例放行与反例拦截。"""

    def setup_method(self, method) -> None:
        import tempfile

        self._tmp = tempfile.TemporaryDirectory()

    def teardown_method(self, method) -> None:
        self._tmp.cleanup()

    def test_r1_strict_7_rank_dag_edges_and_d11(self) -> None:
        # 验证 R1 拦截全部 7 级子路径上行边（rank3->4、rank5->6、rank1->2 等）与 D11，放行同秩/下行（含 rope/protocol.py Rank 3）
        mod = _load_checker()
        root = Path(self._tmp.name)
        _write(root, "xtuner/v1/module/decoder_layer/a.py", "from xtuner.v1.module.router import RouterResults\n")
        _write(root, "xtuner/v1/model/core/a.py", "from xtuner.v1.model.hf.checkpoint_io import CheckpointIO\n")
        _write(root, "xtuner/v1/ops/base.py", "from xtuner.v1.ops.attn import MHA\n")
        _write(
            root,
            "xtuner/v1/module/rope/rope.py",
            "def build():\n    from xtuner.v1.model.core.types import TransformerConfig\n    return TransformerConfig\n",
        )
        _write(root, "xtuner/v1/module/attention/mha.py", "from xtuner.v1.model.qwen3 import Qwen3DenseConfig\n")
        _write(root, "xtuner/v1/model/core/b.py", "def f():\n    import xtuner.v1.model\n")
        _write(root, "xtuner/v1/ops/a.py", "import xtuner.v1.module.linear\n")
        _write(root, "xtuner/v1/model/hf/c.py", "from ..qwen3 import Qwen3DenseConfig\n")
        _write(root, "xtuner/v1/loss/ce_loss.py", "from xtuner.v1.model.qwen3 import Qwen3DenseConfig\n")
        _write(root, "xtuner/v1/data_proto/messages.py", "def f():\n    from xtuner.v1.model.core.types import X\n")

        r1 = mod.check_r1_reverse_imports(root)
        assert len(r1) == 10, r1
        assert all(v.startswith("R1: xtuner/v1/") for v in r1)
        assert sum("upward import rank 3 -> rank 4" in v for v in r1) == 1
        assert sum("upward import rank 5 -> rank 6" in v for v in r1) == 1
        assert sum("upward import rank 1 -> rank 2" in v for v in r1) == 1
        assert sum("rope.py" in v for v in r1) == 1

        _write(
            root,
            "xtuner/v1/module/decoder_layer/ok.py",
            "from typing import TYPE_CHECKING\n"
            "if TYPE_CHECKING:\n"
            "    import xtuner.v1.ops.base\n"
            "from xtuner.v1.ops.base import OpBackend\n"
            "from xtuner.v1.module.linear import build_linear\n"
            "from xtuner.v1.module.rope.protocol import RoPEConfig\n",
        )
        _write(root, "xtuner/v1/model/hf/ok.py", "from xtuner.v1.model.core.base import BaseModel\n")
        assert len(mod.check_r1_reverse_imports(root)) == 10

        # TYPE_CHECKING 分支内的上行导入同样被 R1 拦截（正向下行 TYPE_CHECKING 导入仍放行）
        _write(
            root,
            "xtuner/v1/module/decoder_layer/tc_up.py",
            "from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n    from xtuner.v1.model.core.base import BaseModel\n",
        )
        r1_tc = mod.check_r1_reverse_imports(root)
        assert len(r1_tc) == 11, r1_tc
        assert sum("tc_up.py" in v for v in r1_tc) == 1
        assert not any("ok.py" in v for v in r1_tc)

    def test_r1_zero_rope_allowlist_and_verified_shim_exemption(self) -> None:
        # 验证 rope.py 历史 6 边函数体豁免彻底删除，Rank-3 module/decoder_layer 规范路径无 shim 豁免
        mod = _load_checker()
        assert not hasattr(mod, "_ROPE_LEGACY_FUNCTION_BODY_MODEL_IMPORT")
        root = Path(self._tmp.name)
        six_imports = "".join(
            f"def f{i}():\n    from xtuner.v1.model.base import TransformerConfig\n    return TransformerConfig\n"
            for i in range(6)
        )
        _write(root, "xtuner/v1/module/rope/rope.py", six_imports)
        assert len(mod.check_r1_reverse_imports(root)) == 6

        non_shim_rel = "xtuner/v1/module/decoder_layer/mhc.py"
        _write(
            root,
            non_shim_rel,
            "from xtuner.v1.model.core.types import TransformerConfig\n__all__ = ['TransformerConfig']\n",
        )
        # module/decoder_layer(rank 3) -> model/core(rank 5) 规范路径绝不豁免
        assert sum("mhc.py" in v for v in mod.check_r1_reverse_imports(root)) == 1

    def test_r1_except_match_try_star_ast_traversal(self) -> None:
        # 验证 R1 穿透 except、裸 except、TryStar 与 match/case 分支（含函数体内与 TYPE_CHECKING 分支）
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
            "        from xtuner.v1.module import linear\n"
            "def f(x):\n"
            "    try:\n"
            "        x()\n"
            "    except:\n"
            "        import xtuner.v1.model.moe.deepseek_v3\n"
            "    match x:\n"
            "        case {'k': 1}:\n"
            "            from xtuner.v1.model.hf import adapter\n"
            "    from typing import TYPE_CHECKING\n"
            "    if TYPE_CHECKING:\n"
            "        import xtuner.v1.model.base\n",
        )
        r1 = mod.check_r1_reverse_imports(root)
        assert len(r1) == 6, r1
        assert any("bad_handlers.py:22:" in v for v in r1), r1

    def test_r1_r2_testing_and_module_expansion_with_d15_shim(self) -> None:
        # 验证 R1/R2 扩围至 xtuner/_testing 与 xtuner/v1/module，合规 D15 纯垫片放行、篡改垫片立刻失豁免
        # 示例:
        #   xtuner/_testing/bad.py 导入 xtuner.v1.model.qwen3 -> R1 拦截
        #   xtuner/v1/module/rope/qwen3_vl_rope.py 与 xtuner/_testing/glm52_hf.py -> R2 拦截
        #   xtuner/_testing/deepseek_v41_torch_moe.py 纯 re-export -> 放行；夹带 def -> R2 拦截
        mod = _load_checker()
        root = Path(self._tmp.name)
        _write(root, "xtuner/_testing/bad_import.py", "from xtuner.v1.model.qwen3 import Qwen3DenseConfig\n")
        _write(root, "xtuner/_testing/glm52_hf.py", "VALUE = 1\n")
        _write(root, "xtuner/v1/module/rope/qwen3_vl_rope.py", "VALUE = 1\n")
        _write(
            root,
            "xtuner/_testing/deepseek_v41_torch_moe.py",
            "from tests.model.deepseek_v41._helpers.deepseek_v41_torch_moe import torch_moe_path\n"
            "__all__ = ['torch_moe_path']\n",
        )
        _write(root, "xtuner/v1/module/attention/kda.py", "class KimiDeltaAttention:\n    pass\n")

        r1 = mod.check_r1_reverse_imports(root)
        assert len(r1) == 1 and "xtuner/_testing/bad_import.py:1:" in r1[0], r1
        r2 = mod.check_r2_single_model_ops_files(root)
        assert len(r2) == 2, r2
        assert any("xtuner/_testing/glm52_hf.py" in v for v in r2)
        assert any("xtuner/v1/module/rope/qwen3_vl_rope.py" in v for v in r2)
        assert not any("deepseek_v41_torch_moe.py" in v or "kda.py" in v for v in r2)

        # 篡改 D15 垫片夹带实现函数后立即失去 R2 豁免
        _write(
            root,
            "xtuner/_testing/deepseek_v41_torch_moe.py",
            "from tests.model.deepseek_v41._helpers.deepseek_v41_torch_moe import torch_moe_path\n"
            "def sneaky():\n    return 1\n",
        )
        r2_corrupt = mod.check_r2_single_model_ops_files(root)
        assert any("deepseek_v41_torch_moe.py" in v for v in r2_corrupt), r2_corrupt

        # 偷换 D15 垫片导入目标至具体模型（即使保持纯 re-export 语法）同样失去 R1/R2 豁免
        _write(
            root,
            "xtuner/_testing/deepseek_v41_torch_moe.py",
            "from xtuner.v1.model.qwen3 import Qwen3DenseConfig\n__all__ = ['Qwen3DenseConfig']\n",
        )
        assert any("deepseek_v41_torch_moe.py" in v for v in mod.check_r1_reverse_imports(root))
        assert any("deepseek_v41_torch_moe.py" in v for v in mod.check_r2_single_model_ops_files(root))

    def test_r2_single_model_tokens_ops_and_ops_core(self) -> None:
        # 验证 R2/OPS-R4 空白名单同时拦截 ops/（含 comm/tensor_parallel 底座）下的单模型文件/目录名，放行通用命名
        mod = _load_checker()
        assert mod._LEGACY_OPS_FILE_ALLOWLIST == frozenset()
        root = Path(self._tmp.name)
        for rel in (
            "xtuner/v1/ops/qwen3_attn.py",
            "xtuner/v1/ops/sparse_mla/kpool.py",
            "xtuner/v1/ops/gpt_oss/x.py",
            "xtuner/v1/ops/comm/glm_helper.py",
            "xtuner/v1/ops/tensor_parallel/deepseek/foo.py",
        ):
            _write(root, rel, "VALUE = 1\n")
        _write(root, "xtuner/v1/ops/sparse_mla/cudnn_dsa.py", "VALUE = 1\n")
        _write(root, "xtuner/v1/ops/base.py", "VALUE = 1\n")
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
        # 验证 R4 覆盖 ops（含 Rank 1 comm/base）、扁平 model/<family>/ops 与 reference.py，隔离私有 JIT 叶子且拦截被顶层引用叶子
        mod = _load_checker()
        root = Path(self._tmp.name)
        _write(
            root,
            "xtuner/v1/ops/comm/attn_bad.py",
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
        assert any("ops/comm/attn_bad.py" in v for v in violations), violations
        assert any("_bad_leaf.py" in v and "eager_user.py" in v for v in violations)
        assert not any("_good_kernel.py" in v for v in violations)
        assert not any("_sink_kernel.py" in v for v in violations)
        assert any("reference.py" in v for v in violations)

    def test_r4_module_core_top_level_deep_ep(self) -> None:
        # 验证 R4 扩展拦截 Rank-3 module 模块顶层 deep_ep 导入并放行函数体内懒导入
        mod = _load_checker()
        root = Path(self._tmp.name)
        _write(root, "xtuner/v1/module/dispatcher/bad_deepep.py", "from deep_ep import EventOverlap\n")
        _write(
            root,
            "xtuner/v1/module/dispatcher/lazy_ok.py",
            "def load():\n    from deep_ep import EventOverlap\n    return EventOverlap\n",
        )
        violations = mod.check_r4_optional_dep_imports(root)
        assert len(violations) == 2 and all("module/dispatcher/bad_deepep.py:1:" in v for v in violations), violations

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

    def test_r4_float8_adaptive_gemm_and_triton_lazy_wrapper(self) -> None:
        # 验证 R4 扩围至 xtuner/v1/float8/：裸导 adaptive_gemm 或顶层拉入 triton 叶子被拦截，懒函数包装放行
        # 示例:
        #   float8/float8_gmm_tile_wise.py 顶层 `from adaptive_gemm import ...` -> R4 拦截
        #   float8/triton_kernels/__init__.py 顶层懒包装 `def per_tile_quant()` -> R4 放行
        #   float8/triton_kernels/__init__.py 顶层改为 `from .per_tile_quant import ...` -> R4 拦截
        mod = _load_checker()
        root = Path(self._tmp.name)
        _write(
            root,
            "xtuner/v1/float8/triton_kernels/per_tile_quant.py",
            "import triton\ndef per_tile_quant():\n    pass\n",
        )
        _write(
            root,
            "xtuner/v1/float8/triton_kernels/__init__.py",
            "def per_tile_quant():\n    from .per_tile_quant import per_tile_quant as fn\n    return fn()\n",
        )
        _write(
            root,
            "xtuner/v1/float8/float8_linear_tile_wise.py",
            "from xtuner.v1.float8.triton_kernels import per_tile_quant\n",
        )
        _write(root, "xtuner/v1/float8/float8_gmm_tile_wise.py", "from adaptive_gemm import grouped_gemm\n")

        r4 = mod.check_r4_optional_dep_imports(root)
        assert len(r4) == 2 and all("float8_gmm_tile_wise.py:1:" in v and "adaptive_gemm" in v for v in r4), r4
        assert not any("per_tile_quant.py" in v for v in r4), r4

        # 改为在函数体内懒导入 adaptive_gemm 后，float8 整体干净放行
        _write(
            root,
            "xtuner/v1/float8/float8_gmm_tile_wise.py",
            "def run():\n    from adaptive_gemm import grouped_gemm\n    return grouped_gemm\n",
        )
        assert mod.check_r4_optional_dep_imports(root) == []

        # 若 triton_kernels/__init__.py 退化为顶层导入子模块，则立即被 R4 闭包拦截
        _write(
            root,
            "xtuner/v1/float8/triton_kernels/__init__.py",
            "from .per_tile_quant import per_tile_quant\n",
        )
        r4_eager = mod.check_r4_optional_dep_imports(root)
        assert any("triton_kernels/per_tile_quant.py:1:" in v for v in r4_eager), r4_eager

    def test_r5_base_purity_and_legacy_shim(self) -> None:
        # 验证 R5 无行数上限（600 行纯净 base.py 放行），拦截 model.hf/transformers 导入与 BaseModel 任意方法 HF 字段写入，且模型基垫片仅允许纯 re-export
        mod = _load_checker()
        root = Path(self._tmp.name)
        _write(
            root,
            "xtuner/v1/model/core/base.py",
            "class BaseModel:\n    def __init__(self) -> None:\n        self._checkpoint_io = None\n"
            + "\n".join(f"# {i}" for i in range(600)),
        )
        assert len((root / "xtuner/v1/model/core/base.py").read_text(encoding="utf-8").splitlines()) > 600
        assert mod.check_r5_base_purity(root) == []

        # 模块顶层与函数体内的 model.hf / transformers 导入均拦截
        _write(
            root,
            "xtuner/v1/model/core/base.py",
            "from xtuner.v1.model.hf.checkpoint_io import CheckpointIO\n"
            "class BaseModel:\n    def load(self):\n        from transformers import AutoConfig\n        return AutoConfig\n",
        )
        violations = mod.check_r5_base_purity(root)
        assert len(violations) == 2 and all(v.startswith("R5: xtuner/v1/model/core/base.py:") for v in violations)

        # BaseModel 任意方法内赋值或 setattr HF 字段（含 _async_hf*）均拦截
        _write(
            root,
            "xtuner/v1/model/core/base.py",
            "class BaseModel:\n"
            "    def __init__(self):\n"
            "        self._hf_path = None\n"
            "    def prepare(self):\n"
            "        self._async_hf_handle = object()\n"
            "        setattr(self, 'load_spec_mapping', None)\n"
            "        self.__dict__['raw_hf_config'] = {}\n",
        )
        violations = mod.check_r5_base_purity(root)
        assert len(violations) == 4 and all(v.startswith("R5: xtuner/v1/model/core/base.py:") for v in violations)

        # model/base.py 纯 re-export 垫片放行，出现 class/def 即拦截
        _write(
            root,
            "xtuner/v1/model/base.py",
            '"""shim"""\nfrom xtuner.v1.model.core.base import BaseModel\n__all__ = ["BaseModel"]\n',
        )
        _write(root, "xtuner/v1/model/core/base.py", "class BaseModel:\n    pass\n")
        assert mod.check_r5_base_purity(root) == []
        _write(
            root,
            "xtuner/v1/model/base.py",
            "from xtuner.v1.model.core.base import BaseModel\nclass Extra:\n    pass\ndef helper():\n    return 1\n",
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
            "xtuner/v1/model/core/bad.py",
            "from xtuner.v1.module.decoder_layer import DenseDecoderLayer\nx = PreMoEOutput()\ny = MoEFFN.execute\nz = obj.GLM52MTPLayer\n",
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
        # 验证 R8 在 model/core/runtime_compile.py 拦截对类对象的 setattr，实例方法绑定放行
        mod = _load_checker()
        root = Path(self._tmp.name)
        _write(
            root,
            "xtuner/v1/model/core/runtime_compile.py",
            "class ModuleCompiler:\n    def bind(self, cls, raw_mod):\n        setattr(cls, 'f', 1)\n        setattr(raw_mod, 'f', 2)\n",
        )
        violations = mod.check_r8_compile_resolver_no_class_mutation(root)
        assert len(violations) == 1 and violations[0].startswith("R8: xtuner/v1/model/core/runtime_compile.py:")

        _write(
            root,
            "xtuner/v1/model/core/runtime_compile.py",
            "class ModuleCompiler:\n"
            "    def bind(self, cls, raw_mod):\n"
            "        setattr(type(raw_mod), 'f', 1)\n"
            "        setattr(raw_mod.__class__, 'g', 2)\n"
            "        setattr(ModuleCompiler, 'h', 3)\n"
            "        setattr(raw_mod, 'ok', 4)\n",
        )
        assert len(mod.check_r8_compile_resolver_no_class_mutation(root)) == 3

    def test_r9_core_infra_no_model_branching_all_packages(self) -> None:
        # 验证 R9 覆盖 Rank 1..6（含 TYPE_CHECKING 分支）的 Rank-7 导入与模型名分支，并放行合法正向依赖
        mod = _load_checker()
        root = Path(self._tmp.name)
        _write(
            root,
            "xtuner/v1/model/hf/adapter.py",
            "from xtuner.v1.model.core.base import BaseModel\n"
            "from xtuner.v1.model.qwen3 import Qwen3DenseConfig\n"
            "def f(t):\n    return t in ('qwen3', 'other')\n",
        )
        _write(
            root,
            "xtuner/v1/model/core/backbone.py",
            "def f(model_type, name):\n    match model_type:\n        case 'glm': return 1\n    return name.startswith('deepseek')\n",
        )
        _write(
            root,
            "xtuner/v1/ops/base.py",
            "def f(x):\n    from xtuner.v1.model.glm53 import C\n    return x in {'gpt_oss', 'ok'}\n",
        )
        _write(
            root,
            "xtuner/v1/module/decoder_layer/standard_decoder_layer.py",
            "from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n    from xtuner.v1.model.qwen3 import Q\n"
            "def f(x):\n    return x not in ('qwen3_vl', 'ok')\n",
        )
        violations = mod.check_r9_no_model_branching_in_core_infra(root)
        assert len(violations) == 8 and all(v.startswith("R9:") for v in violations), violations
        assert sum("standard_decoder_layer.py" in v for v in violations) == 2

        for p in root.rglob("*.py"):
            p.write_text("VALUE = 1\n", encoding="utf-8")
        assert mod.check_r9_no_model_branching_in_core_infra(root) == []

    def test_r9_module_and_testing_leak_kimi_and_d15_shim(self) -> None:
        # 验证 R9 扩围至 xtuner/v1/module 与 xtuner/_testing，精准放行 KimiDeltaAttention 与 5 行 D15 纯垫片
        # 示例:
        #   module/rope/rope.py `rope_type == 'qwen3_vl'` 与 _testing/patch_hf.py 导入 qwen3_vl -> R9 拦截
        #   module/__init__.py 导入 KimiDeltaAttention 与合法 D15 5 行纯 re-export -> R9 放行
        #   篡改 D15 垫片新增函数定义 -> R9 拦截 D15 非垫片语句
        mod = _load_checker()
        root = Path(self._tmp.name)
        _write(root, "xtuner/v1/module/__init__.py", "from .attention.kda import KimiDeltaAttention\n")
        _write(root, "xtuner/v1/module/attention/__init__.py", "from .kda import KimiDeltaAttention\n")
        _write(root, "xtuner/v1/module/rope/rope.py", "def build(t):\n    return t == 'qwen3_vl'\n")
        _write(root, "xtuner/v1/module/bad_model.py", "from xtuner.v1.model.brandnew import BrandNewConfig\n")
        _write(root, "xtuner/v1/module/bad_kimi.py", "from xtuner.v1.model.kimi import KimiConfig\n")
        _write(
            root,
            "xtuner/_testing/patch_hf.py",
            "from transformers.models.qwen3_vl import Qwen3VLVisionModel\n"
            "def f(kind):\n    return kind == 'deepseek_v41'\n",
        )
        _write(
            root,
            "xtuner/_testing/deepseek_v41_torch_moe.py",
            "from tests.model.deepseek_v41._helpers.deepseek_v41_torch_moe import torch_moe_path\n"
            "__all__ = ['torch_moe_path']\n",
        )

        r9 = mod.check_r9_no_model_branching_in_core_infra(root)
        assert len(r9) == 5, r9
        assert any("module/rope/rope.py" in v and "qwen3_vl" in v for v in r9)
        assert any("module/bad_model.py" in v for v in r9)
        assert any("module/bad_kimi.py" in v for v in r9)
        assert sum("_testing/patch_hf.py" in v for v in r9) == 2
        assert not any("module/__init__.py" in v or "module/attention/__init__.py" in v for v in r9)
        assert not any("deepseek_v41_torch_moe.py" in v for v in r9)

        # 篡改 D15 垫片新增自定义函数时，R9 必须同时拦截非垫片语句并取消豁免
        _write(
            root,
            "xtuner/_testing/deepseek_v41_torch_moe.py",
            "from tests.model.deepseek_v41._helpers.deepseek_v41_torch_moe import torch_moe_path\n"
            "def extra():\n    return 1\n",
        )
        r9_corrupt = mod.check_r9_no_model_branching_in_core_infra(root)
        assert any("D15 testing shim forbids definition of extra" in v for v in r9_corrupt), r9_corrupt

        # 偷换 D15 垫片导入目标至具体模型（即使语法仍是纯 re-export）必须被目标前缀锁拦截
        _write(
            root,
            "xtuner/_testing/deepseek_v41_torch_moe.py",
            "from xtuner.v1.model.qwen3 import Qwen3DenseConfig\n__all__ = ['Qwen3DenseConfig']\n",
        )
        r9_swap = mod.check_r9_no_model_branching_in_core_infra(root)
        assert any("outside allowed D15 target" in v for v in r9_swap), r9_swap
        assert any("xtuner.v1.model.qwen3" in v for v in r9_swap), r9_swap

    def test_r10_readme_line_budgets_all_packages(self) -> None:
        # 验证全部必读 README 的行数预算精确生效，缺失 README 不报错
        mod = _load_checker()
        root = Path(self._tmp.name)
        assert mod.check_r10_model_readme_budget(root) == []
        readme_paths = (
            "xtuner/v1/model/README.md",
            "xtuner/v1/module/README.md",
            "xtuner/v1/model/core/README.md",
            "xtuner/v1/model/hf/README.md",
            "xtuner/v1/ops/README.md",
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
        # 验证 R9 拦截 startswith/endswith 元组参数、连字符/下划线归一化（gpt-oss / intern_s1 / intern-s1）与 interns1/internvl 比较，不误伤 internal 单词
        mod = _load_checker()
        root = Path(self._tmp.name)
        _write(
            root,
            "xtuner/v1/model/hf/checkpoint_io.py",
            "def f(name):\n    return name.startswith(('qwen', 'glm')) or name == 'gpt-oss'\n",
        )
        _write(
            root,
            "xtuner/v1/model/core/backbone.py",
            "def f(name):\n    return name.endswith(('internvl', 'x')) or name == 'intern_s1'\n",
        )
        _write(
            root,
            "xtuner/v1/module/decoder_layer/moe_ffn.py",
            "def f(t):\n    match t:\n        case 'interns1': return 1\n        case 'intern-s1': return 2\n    return t == 'internal'\n",
        )
        violations = mod.check_r9_no_model_branching_in_core_infra(root)
        assert len(violations) == 6 and all(v.startswith("R9:") for v in violations), violations
        assert not any("'internal'" in v for v in violations)

        for p in root.rglob("*.py"):
            p.write_text("def f(t):\n    return t == 'internal'\n", encoding="utf-8")
        assert mod.check_r9_no_model_branching_in_core_infra(root) == []

    def test_f12_model_core_and_module_core_import_purity(self) -> None:
        # 验证 F12.1 拦截 model/core 直连 Rank-2 ops/Rank-4 module 与 Rank-3 module 穿透导入 ops.*.cuda.*，放行 Rank-1/Rank-3（含 ops/base 与 rope/protocol）
        mod = _load_checker()
        root = Path(self._tmp.name)
        _write(root, "xtuner/v1/model/core/bad_module.py", "from xtuner.v1.module.router import RouterResults\n")
        _write(root, "xtuner/v1/model/core/bad_ops.py", "import xtuner.v1.ops.quant\n")
        _write(
            root,
            "xtuner/v1/model/core/ok.py",
            "from xtuner.v1.ops.base import WeightDequantizer\n"
            "from xtuner.v1.module.linear import build_linear\n"
            "from xtuner.v1.module.rope.protocol import RoPEConfig\n",
        )
        _write(
            root,
            "xtuner/v1/module/dispatcher/bad_cuda.py",
            "from xtuner.v1.ops.moe.cuda.permute_unpermute import X\n",
        )
        _write(root, "xtuner/v1/module/dispatcher/ok_ops.py", "from xtuner.v1.ops.moe.protocol import X\n")
        r1 = mod.check_r1_reverse_imports(root)
        assert sum("F12.1" in v for v in r1) == 3, r1
        assert any("model/core/bad_module.py" in v for v in r1)
        assert any("model/core/bad_ops.py" in v for v in r1)
        assert any("module/dispatcher/bad_cuda.py" in v for v in r1)
        assert not any("model/core/ok.py" in v or "module/dispatcher/ok_ops.py" in v for v in r1)

    def test_r1_container_root_init_type_checking_upward_and_float8_ranks(self) -> None:
        # 验证 R1 容器根包 __init__ 展开、TYPE_CHECKING 扫描与 float8 Rank 3（kernel 叶子 Rank 2）上下行约束
        mod = _load_checker()
        root = Path(self._tmp.name)
        assert mod.resolve_subpath_rank("xtuner/v1/float8/config.py") == 3
        assert mod.resolve_subpath_rank("xtuner/v1/float8/float8_tensor.py") == 3
        assert mod.resolve_subpath_rank("xtuner/v1/float8/triton_kernels/per_tile_quant.py") == 2
        assert mod.resolve_subpath_rank("xtuner/v1/float8/float8_utils.py") == 2
        assert mod.rank_of_module("xtuner.v1.float8") == 3
        assert mod.rank_of_module("xtuner.v1.float8.float8_tensor") == 3
        assert mod.rank_of_module("xtuner.v1.float8.triton_kernels.per_tile_quant") == 2
        assert mod.rank_of_module("xtuner.v1.float8.float8_utils") == 2

        # module Rank 3 经 from xtuner.v1.module import linear 触发 Rank-4 包 __init__，扩展名本身 rank 3 不违规、仅容器 base 违规
        _write(root, "xtuner/v1/module/decoder_layer/bad_base.py", "from xtuner.v1.module import linear\n")
        # Rank-1 ops/base 触发 Rank-2 ops 包 __init__（comm 本身 Rank 1 合法，仅容器 base 违规）
        _write(root, "xtuner/v1/ops/base.py", "from xtuner.v1.ops import comm\n")
        # model/core Rank 5 触发顶层 model 包 __init__（Rank 7）
        _write(root, "xtuner/v1/model/core/bad_root.py", "from xtuner.v1.model import core\n")
        # float8 作为 Rank 3 源文件：禁止上行 import Rank-4 module 或 Rank-5 model.core
        _write(
            root,
            "xtuner/v1/float8/bad_up.py",
            "import xtuner.v1.module.attention.mha\nimport xtuner.v1.model.core.base\n",
        )
        # Rank-2 ops 反向 import Rank-3 float8 张量模块同样拦截
        _write(root, "xtuner/v1/ops/quant/bad_f8.py", "import xtuner.v1.float8.float8_tensor\n")
        # TYPE_CHECKING 分支内上行导入拦截
        _write(
            root,
            "xtuner/v1/float8/tc_bad.py",
            "from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n    import xtuner.v1.module.router\n",
        )

        r1 = mod.check_r1_reverse_imports(root)
        assert len(r1) == 7, r1
        assert any("module/decoder_layer/bad_base.py" in v and "rank 3 -> rank 4" in v for v in r1), r1
        assert any("ops/base.py" in v and "rank 1 -> rank 2" in v for v in r1), r1
        assert any("model/core/bad_root.py" in v and "rank 5 -> rank 7" in v for v in r1), r1
        assert sum("float8/bad_up.py" in v for v in r1) == 2
        assert any("float8/tc_bad.py" in v for v in r1)
        assert any("ops/quant/bad_f8.py" in v and "rank 2 -> rank 3" in v for v in r1), r1

        # 正例：同秩或下行容器导入、float8 -> ops、ops -> float8 Triton kernel 叶子均放行
        for p in root.rglob("*.py"):
            p.write_text("VALUE = 1\n", encoding="utf-8")
        _write(root, "xtuner/v1/module/router/ok.py", "from xtuner.v1.module import linear\n")
        _write(root, "xtuner/v1/float8/ok.py", "import xtuner.v1.ops.moe\n")
        _write(
            root,
            "xtuner/v1/ops/quant/ok.py",
            "def f():\n    from xtuner.v1.float8.triton_kernels import per_tile_quant\n    return per_tile_quant\n",
        )
        assert mod.check_r1_reverse_imports(root) == []

    def test_r5_base_purity_weight_dequantizer_attr(self) -> None:
        # 验证 weight_dequantizer（无下划线）写入 BaseModel 被 R5 拦截，经 CheckpointIO 组合引用放行
        mod = _load_checker()
        root = Path(self._tmp.name)
        _write(
            root,
            "xtuner/v1/model/core/base.py",
            "class BaseModel:\n"
            "    def __init__(self, d):\n"
            "        self.weight_dequantizer = d\n"
            "        setattr(self, 'weight_dequantizer', d)\n"
            "        self.__dict__['weight_dequantizer'] = d\n"
            "    def set_w(self, d):\n"
            "        self.weight_dequantizer = d\n",
        )
        r5 = mod.check_r5_base_purity(root)
        assert len(r5) == 4, r5
        assert all("weight_dequantizer" in v for v in r5)

        _write(
            root,
            "xtuner/v1/model/core/base.py",
            "class BaseModel:\n    def __init__(self, io):\n        self._checkpoint_io = io\n",
        )
        assert mod.check_r5_base_purity(root) == []

    def test_r6_stage25_deleted_symbols_blocked_and_strings_allowed(self) -> None:
        # 验证 Stage-2.5 删除的 11 个符号在定义、调用属性、Name 与 import 形式下均被 R6 拦截，字符串字面量不误伤
        mod = _load_checker()
        root = Path(self._tmp.name)
        symbols = (
            "PreMLPStep",
            "forward_domino_moe_layer",
            "prepare_single_input",
            "build_layer_ctx",
            "FSDPTopology",
            "CompileResolver",
            "DraftHeadProtocol",
            "shard_vision_tower",
            "_before_fsdp_shard",
            "_fsdp_ignored_params",
            "_init_load_spec",
        )
        lines = [f"class {symbols[0]}:\n    pass\n"]
        lines.append(f"def {symbols[1]}(x):\n    return x\n")
        for sym in symbols[2:]:
            lines.append(f"obj.{sym}({sym})\n")
        _write(root, "xtuner/v1/model/deepseek_v41/zombie.py", "\n".join(lines) + "\n")
        _write(
            root,
            "tests/model/deepseek_v41/test_zombie_import.py",
            "from xtuner.v1.model.core.backbone import build_layer_ctx as blc\n",
        )
        _write(
            root,
            "tests/model/doc_strings_ok.py",
            'DOC = "PreMLPStep forward_domino_moe_layer build_layer_ctx FSDPTopology _init_load_spec"\n',
        )
        r6 = mod.check_r6_deleted_legacy_symbols(root)
        assert all(v.startswith("R6:") for v in r6), r6
        joined = "\n".join(r6)
        for sym in symbols:
            assert sym in joined, (sym, r6)
        assert not any("doc_strings_ok.py" in v for v in r6)
        assert sum("test_zombie_import.py" in v for v in r6) == 1

        _write(root, "xtuner/v1/model/deepseek_v41/zombie.py", "VALUE = 1\n")
        _write(root, "tests/model/deepseek_v41/test_zombie_import.py", "VALUE = 1\n")
        assert mod.check_r6_deleted_legacy_symbols(root) == []

    def test_r9_rank2_and_float8_unified_tokens_and_exact_algorithm_exemptions(self) -> None:
        # 验证 Rank-2 ops 与 float8 的 R9 模型名分支/导入（含 TYPE_CHECKING）拦截，且仅放行精确算法命名豁免
        mod = _load_checker()
        root = Path(self._tmp.name)
        _write(
            root,
            "xtuner/v1/ops/rms_norm/bad.py",
            "def f(m):\n    return m == 'deepseek_v41'\n",
        )
        _write(
            root,
            "xtuner/v1/ops/moe/bad_import.py",
            "from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n    from xtuner.v1.model.qwen3 import C\n",
        )
        _write(
            root,
            "xtuner/v1/float8/bad_branch.py",
            "def f(x):\n    match x:\n        case 'kimi': return 1\n    return x.startswith('minimax')\n",
        )
        # 非精确豁免：rope.py 之外比较 llama3、cudnn.deepseek_sparse_attention 之外的仿冒前缀均须拦截
        _write(root, "xtuner/v1/module/rope/other_rope.py", "def f(t):\n    return t == 'llama3'\n")
        _write(
            root,
            "xtuner/v1/ops/sparse_mla/bad_cudnn_prefix.py",
            "from cudnn.deepseek_sparse_attention_extra import foo\n",
        )
        # 精确豁免正例：rope.py 的 llama3、cudnn.deepseek_sparse_attention 算法命名空间、英文 internal
        _write(
            root,
            "xtuner/v1/module/rope/rope.py",
            "def f(t):\n    return t == 'llama3' or t == 'internal'\n",
        )
        _write(
            root,
            "xtuner/v1/ops/sparse_mla/good_cudnn.py",
            "from cudnn.deepseek_sparse_attention.utils.runtime import resolve_stream\n",
        )

        r9 = mod.check_r9_no_model_branching_in_core_infra(root)
        assert len(r9) == 6, r9
        assert sum("ops/rms_norm/bad.py" in v for v in r9) == 1
        assert sum("ops/moe/bad_import.py" in v for v in r9) == 1
        assert sum("float8/bad_branch.py" in v for v in r9) == 2
        assert sum("module/rope/other_rope.py" in v for v in r9) == 1
        assert sum("bad_cudnn_prefix.py" in v for v in r9) == 1
        assert not any("rope/rope.py" in v or "good_cudnn.py" in v for v in r9)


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
            "xtuner/v1/ops/comm/bad.py",
            "try:\n    from .impl import z\nexcept:\n    pass\n"
            "try:\n    from xtuner.v1.ops.base import OpBackend\nexcept* ImportError:\n    pass\n",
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
            "xtuner/v1/ops/comm/bad.py",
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
            "from xtuner._testing.op_conformance import OpConformanceSpec, OpConformanceSuite\n"
            "from xtuner.v1.ops.attn import OP as ATTN_OP\n"
            "from xtuner.v1.ops.sparse_mla import OP as SM_OP\n"
            "from xtuner.v1.model.flatfam.ops import OP as FLAT_OP\n"
            "class TestAttnFake(OpConformanceSuite):\n"
            "    SPEC = OpConformanceSpec(name='a', op=ATTN_OP, make_inputs=None, call_op=None, "
            "hf_submodule_gold_fn=object())\n"
            "class TestSparseFake(OpConformanceSuite):\n"
            "    SPEC = OpConformanceSpec(name='b', op=SM_OP, make_inputs=None, call_op=None, fp64_math_gold_fn=None)\n"
            "class TestFlatFake(OpConformanceSuite):\n"
            "    SPEC = OpConformanceSpec(name='c', op=FLAT_OP, make_inputs=None, call_op=None, "
            "fp64_math_gold_fn=object())\n",
        )
        violations = mod.check_ops_r6_conformance_coverage_and_subprocess(root, run_subprocess=False)
        assert len(violations) == 2, violations
        assert any("'sparse_mla'" in v for v in violations)
        assert any("xtuner.v1.model.legacyfake.ops" in v for v in violations)

        _write(
            root,
            "tests/ops/test_op_conformance_l2.py",
            "from xtuner._testing.op_conformance import OpConformanceSpec, OpConformanceSuite\n"
            "from xtuner.v1.ops.sparse_mla import OP as SM_OP\n"
            "from xtuner.v1.model.legacyfake.ops import OP as LG_OP\n"
            "class TestSparseOk(OpConformanceSuite):\n"
            "    SPEC = OpConformanceSpec(name='d', op=SM_OP, make_inputs=None, call_op=None, "
            "hf_submodule_gold_fn=object())\n"
            "class TestLegacyFakeOk(OpConformanceSuite):\n"
            "    SPEC = OpConformanceSpec(name='e', op=LG_OP, make_inputs=None, call_op=None, "
            "hf_submodule_gold_fn=object())\n",
        )
        assert mod.check_ops_r6_conformance_coverage_and_subprocess(root, run_subprocess=False) == []

    def test_ops_r6_kda_and_gated_deltanet_l1_coverage(self) -> None:
        # 验证 kda 与 gated_deltanet 已注册进 _L1_OP_FAMILIES，缺任一锚定 Spec 即被 OPS-R6 拦截，补齐后放行
        mod = _load_checker()
        root = Path(self._tmp.name)
        assert {"kda", "gated_deltanet"} <= set(mod._constants._L1_OP_FAMILIES)
        _write(root, "xtuner/v1/ops/kda/__init__.py", "OP = object()\n")
        _write(root, "xtuner/v1/ops/gated_deltanet/__init__.py", "OP = object()\n")
        _write(
            root,
            "tests/ops/test_op_conformance_kda.py",
            "from xtuner._testing.op_conformance import OpConformanceSpec, OpConformanceSuite\n"
            "from xtuner.v1.ops.kda import OP as KDA_OP\n"
            "class TestKda(OpConformanceSuite):\n"
            "    SPEC = OpConformanceSpec(name='kda', op=KDA_OP, make_inputs=None, call_op=None, "
            "fp64_math_gold_fn=object())\n",
        )
        violations = mod.check_ops_r6_conformance_coverage_and_subprocess(root, run_subprocess=False)
        assert len(violations) == 1 and "'gated_deltanet'" in violations[0], violations

        # 仅给 gated_deltanet 非 None 锚点缺失（fp64_math_gold_fn=None 且无 hf gold）仍须拦截
        _write(
            root,
            "tests/ops/test_op_conformance_gdn_unanchored.py",
            "from xtuner._testing.op_conformance import OpConformanceSpec, OpConformanceSuite\n"
            "from xtuner.v1.ops.gated_deltanet import OP as GDN_OP\n"
            "class TestGdnUnanchored(OpConformanceSuite):\n"
            "    SPEC = OpConformanceSpec(name='gdn', op=GDN_OP, make_inputs=None, call_op=None, fp64_math_gold_fn=None)\n",
        )
        violations = mod.check_ops_r6_conformance_coverage_and_subprocess(root, run_subprocess=False)
        assert len(violations) == 1 and "'gated_deltanet'" in violations[0], violations

        _write(
            root,
            "tests/ops/test_op_conformance_gdn_unanchored.py",
            "from xtuner._testing.op_conformance import OpConformanceSpec, OpConformanceSuite\n"
            "from xtuner.v1.ops.gated_deltanet import OP as GDN_OP\n"
            "class TestGdnAnchored(OpConformanceSuite):\n"
            "    SPEC = OpConformanceSpec(name='gdn', op=GDN_OP, make_inputs=None, call_op=None, "
            "hf_submodule_gold_fn=object())\n",
        )
        assert mod.check_ops_r6_conformance_coverage_and_subprocess(root, run_subprocess=False) == []

    def test_ops_r6_and_r14_reject_dangling_and_hidden_op_specs(self) -> None:
        # 验证悬空 _DEAD_SPEC、__test__=False 与非 Test 前缀子类均不计 OPS-R6 覆盖且被 R14 拦截，SPEC = _SPEC 绑定解析后放行
        mod = _load_checker()
        root = Path(self._tmp.name)
        _write(root, "xtuner/v1/ops/attn/__init__.py", "OP = object()\n")
        _write(
            root,
            "tests/ops/test_op_conformance_hidden.py",
            "from xtuner._testing.op_conformance import OpConformanceSpec, OpConformanceSuite\n"
            "from xtuner.v1.ops.attn import OP as ATTN_OP\n"
            "_DEAD_SPEC = OpConformanceSpec(name='dead', op=ATTN_OP, hf_submodule_gold_fn=object())\n"
            "class TestHidden(OpConformanceSuite):\n"
            "    __test__ = False\n"
            "    SPEC = OpConformanceSpec(name='hidden', op=ATTN_OP, hf_submodule_gold_fn=object())\n"
            "class HiddenPrefixSuite(OpConformanceSuite):\n"
            "    SPEC = OpConformanceSpec(name='bad_prefix', op=ATTN_OP, hf_submodule_gold_fn=object())\n"
            "class TestNoSpec(OpConformanceSuite):\n"
            "    pass\n",
        )
        ops_r6 = mod.check_ops_r6_conformance_coverage_and_subprocess(root, run_subprocess=False)
        assert any("'attn'" in v for v in ops_r6), ops_r6
        r14 = mod.check_r14_conformance_hygiene(root)
        assert any("dangling or non-SPEC-bound spec" in v for v in r14), r14
        assert sum("__test__ = False" in v for v in r14) == 1, r14
        assert sum("must start with 'Test'" in v for v in r14) == 1, r14
        assert sum("must define SPEC" in v for v in r14) == 1, r14

        # 正例对照：模块级 _SPEC 绑定到 Test*(OpConformanceSuite).SPEC 后 OPS-R6 与 R14 同时放行
        _write(
            root,
            "tests/ops/test_op_conformance_hidden.py",
            "from xtuner._testing.op_conformance import OpConformanceSpec, OpConformanceSuite\n"
            "from xtuner.v1.ops.attn import OP as ATTN_OP\n"
            "_SPEC = OpConformanceSpec(name='live', op=ATTN_OP, hf_submodule_gold_fn=object())\n"
            "class TestLive(OpConformanceSuite):\n"
            "    SPEC = _SPEC\n",
        )
        assert mod.check_ops_r6_conformance_coverage_and_subprocess(root, run_subprocess=False) == []
        assert mod.check_r14_conformance_hygiene(root) == []

    def test_ops_r6_backend_class_coverage_and_l2_model_op_tests(self) -> None:
        # 验证 OPS-R6 细化至具体 OpBackend 类级并同时扫描 tests/ops 与 tests/model/*/test_op_conformance*.py
        # 示例:
        #   定义具体类 CustomAttnOp(AttnOp) 与 CustomModelOp(OpBackend) 无锚定 Spec -> OPS-R6 均拦截
        #   抽象基类 AttnOp(OpBackend, ABC)、私有 _HelperOp、白名单 FlashAttnV4Op -> 无需 Spec 放行
        #   在 L1 tests/ops 与 L2 tests/model/myfam/test_op_conformance.py 补齐锚定 Spec -> OPS-R6 全绿
        mod = _load_checker()
        root = Path(self._tmp.name)
        _write(
            root,
            "xtuner/v1/ops/attn/protocol.py",
            "from abc import ABC, abstractmethod\n"
            "class AttnOp(OpBackend, ABC):\n"
            "    @abstractmethod\n"
            "    def __call__(self): ...\n",
        )
        _write(
            root,
            "xtuner/v1/ops/attn/custom.py",
            "from .protocol import AttnOp\n"
            "class _HelperOp(AttnOp):\n    pass\n"
            "class CustomAttnOp(AttnOp):\n    pass\n"
            "class FlashAttnV4Op(AttnOp):\n    pass\n"
            "CUSTOM_ATTN = CustomAttnOp()\n",
        )
        _write(root, "xtuner/v1/ops/attn/__init__.py", "from .custom import CUSTOM_ATTN\n")
        _write(
            root,
            "xtuner/v1/model/myfam/ops/custom.py",
            "class CustomModelOp(OpBackend):\n    pass\nCUSTOM_MODEL_OP = CustomModelOp()\n",
        )
        _write(root, "xtuner/v1/model/myfam/ops/__init__.py", "from .custom import CUSTOM_MODEL_OP\n")
        # 仅给无外部锚点的 Spec 不能满足后端级覆盖
        _write(
            root,
            "tests/ops/test_op_conformance_attn.py",
            "from xtuner._testing.op_conformance import OpConformanceSpec, OpConformanceSuite\n"
            "from xtuner.v1.ops.attn import CUSTOM_ATTN\n"
            "class TestCustomAttn(OpConformanceSuite):\n"
            "    SPEC = OpConformanceSpec(name='bad', op=CUSTOM_ATTN, hf_submodule_gold_fn=None)\n",
        )

        v = mod.check_ops_r6_conformance_coverage_and_subprocess(root, run_subprocess=False)
        assert any("concrete OpBackend 'CustomAttnOp'" in item for item in v), v
        assert any("concrete OpBackend 'CustomModelOp'" in item for item in v), v
        assert not any("'AttnOp'" in item or "_HelperOp" in item or "FlashAttnV4Op" in item for item in v), v

        # 在 L1 与 L2 (tests/model/<family>/test_op_conformance.py + 工厂函数) 补齐锚定 Spec 后全绿
        _write(
            root,
            "tests/ops/test_op_conformance_attn.py",
            "from xtuner._testing.op_conformance import OpConformanceSpec, OpConformanceSuite\n"
            "from xtuner.v1.ops.attn import CUSTOM_ATTN\n"
            "class TestCustomAttn(OpConformanceSuite):\n"
            "    SPEC = OpConformanceSpec(name='ok_attn', op=CUSTOM_ATTN, hf_submodule_gold_fn=object())\n",
        )
        _write(
            root,
            "tests/model/myfam/test_op_conformance.py",
            "from xtuner._testing.op_conformance import OpConformanceSpec, OpConformanceSuite\n"
            "from xtuner.v1.model.myfam.ops import CUSTOM_MODEL_OP\n"
            "def _make_spec(op, name):\n"
            "    return OpConformanceSpec(name=name, op=op, fp64_math_gold_fn=object())\n"
            "class TestCustom(OpConformanceSuite):\n"
            "    SPEC = _make_spec(CUSTOM_MODEL_OP, 'custom_model_op_cpu')\n",
        )
        assert mod.check_ops_r6_conformance_coverage_and_subprocess(root, run_subprocess=False) == []

        # 不同算子族声明同名公开单例 SHARED_OP 时必须按模块精确归属，覆盖其一不能误放行另一族
        _write(
            root,
            "xtuner/v1/ops/attn/custom.py",
            "from .protocol import AttnOp\nclass CustomAttnOp(AttnOp):\n    pass\nSHARED_OP = CustomAttnOp()\n",
        )
        _write(root, "xtuner/v1/ops/attn/__init__.py", "from .custom import SHARED_OP\n")
        _write(
            root,
            "xtuner/v1/model/myfam/ops/custom.py",
            "class CustomModelOp(OpBackend):\n    pass\nSHARED_OP = CustomModelOp()\n",
        )
        _write(root, "xtuner/v1/model/myfam/ops/__init__.py", "from .custom import SHARED_OP\n")
        _write(
            root,
            "tests/ops/test_op_conformance_attn.py",
            "from xtuner._testing.op_conformance import OpConformanceSpec, OpConformanceSuite\n"
            "from xtuner.v1.ops.attn import SHARED_OP\n"
            "class TestSharedAttn(OpConformanceSuite):\n"
            "    SPEC = OpConformanceSpec(name='ok_attn', op=SHARED_OP, hf_submodule_gold_fn=object())\n",
        )
        (root / "tests/model/myfam/test_op_conformance.py").unlink()
        v_collide = mod.check_ops_r6_conformance_coverage_and_subprocess(root, run_subprocess=False)
        assert any("concrete OpBackend 'CustomModelOp'" in item for item in v_collide), v_collide
        assert not any("concrete OpBackend 'CustomAttnOp'" in item for item in v_collide), v_collide

        _write(
            root,
            "tests/model/myfam/test_op_conformance.py",
            "from xtuner._testing.op_conformance import OpConformanceSpec, OpConformanceSuite\n"
            "from xtuner.v1.model.myfam.ops import SHARED_OP\n"
            "class TestSharedL2(OpConformanceSuite):\n"
            "    SPEC = OpConformanceSpec(name='ok_l2', op=SHARED_OP, fp64_math_gold_fn=object())\n",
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
            "from xtuner._testing.op_conformance import OpConformanceSpec, OpConformanceSuite\n"
            "from xtuner.v1.model.realfam.ops import OP\n"
            "class TestReal(OpConformanceSuite):\n"
            "    SPEC = OpConformanceSpec(name='r', op=OP, make_inputs=None, call_op=None, "
            "hf_submodule_gold_fn=object())\n",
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
