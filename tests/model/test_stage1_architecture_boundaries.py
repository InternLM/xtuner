"""Stage 1 架构边界静态与轻量运行时护栏（纯 AST + SequenceContext 实例检查，测试耗时 <0.5s）。

- TestStage1ArchitectureBoundaries
  - test_no_reverse_imports_from_module_or_ops_to_model  module/ 与 ops/ 模块级零反向 import xtuner.v1.model（忽略 TYPE_CHECKING）
  - test_sequence_context_hygiene_and_no_model_private_fields  SequenceContext 非 dataclass、具普通 __dict__ 且无单模型顶层字段
  - test_no_new_single_model_files_in_shared_ops  共享 ops/ 禁止新增单模型命名文件（仅 Stage 2 精确路径白名单豁免）
  - test_deepseek_v41_reference_has_no_top_level_triton_import  reference.py（若存在）顶层不 import triton/reference_triton
  - test_single_model_ops_and_triton_import_checker_edge_cases  对抗性单模型路径/目录与 from-package reference_triton 导入均拦截
  - test_sp_broadcast_has_no_bare_sequence_context_new  sp_batch_broadcast.py 收口 SequenceContext.from_broadcast_dict 且零裸 __new__
  - test_moe_ffn_linear_contract_and_legacy_models_no_transition_glue  moe_ffn.py 无 PreMoEOutput/execute 残留、_run_tickets 走 _combine_epilogue 与 mark_dynamic 且存量三模型无过渡胶水
"""

from __future__ import annotations

import ast
import dataclasses
import importlib.util
import inspect
from collections.abc import Iterable, Iterator
from pathlib import Path, PurePosixPath
from typing import cast

import torch

from xtuner.v1.data_proto import SequenceContext


_REPO_ROOT = Path(__file__).resolve().parents[2]

# 单模型顶层字段黑名单：DeepSeek-V4.1 等模型的私有 token 类型/标记只能走 extras，严禁污染共享 SequenceContext。
_FORBIDDEN_SC_FIELDS = frozenset(
    {
        "token_types",
        "raw_token_types",
        "_raw_token_types",
        "token_type_ids",
        "raw_token_type_ids",
        "TOKEN_TYPE_FIELDS",
        "v41_image_markers",
        "deepseek_v41_token_types",
    }
)

# Stage 2 PR 2.2 才下沉的单模型遗留文件白名单（仅豁免精确相对路径，不豁免整个目录）。
_LEGACY_OPS_FILE_ALLOWLIST = frozenset({"flash_attn/flash_sink_varlen_attn_gpt_oss.py"})
# 单模型 token：出现在任意路径段（前缀/后缀/`_` 分隔或内嵌，如 gpt_oss_v2、qwen3、deepseek_v41）即判为单模型命名。
_SINGLE_MODEL_TOKENS = (
    "deepseek",
    "dsv4",
    "qwen",
    "chatglm",
    "glm",
    "gpt_oss",
    "gptoss",
    "kimi",
    "minimax",
    "ernie",
    "llama",
    "intern",
    "mistral",
    "gemma",
    "baichuan",
    "stepfun",
    "v41_",
)


def _type_checking_names(tree: ast.Module) -> set[str]:
    names = {"TYPE_CHECKING"}
    for node in tree.body:
        if isinstance(node, ast.ImportFrom) and node.module in ("typing", "typing_extensions"):
            for alias in node.names:
                if alias.name == "TYPE_CHECKING":
                    names.add(alias.asname or alias.name)
    return names


def _is_type_checking_test(node: ast.expr, tc_names: set[str]) -> bool:
    if isinstance(node, ast.Name):
        return node.id in tc_names
    return isinstance(node, ast.Attribute) and node.attr == "TYPE_CHECKING"


def _iter_module_scope_imports(stmts: Iterable[ast.stmt], tc_names: set[str]) -> Iterator[ast.Import | ast.ImportFrom]:
    """遍历模块导入期会执行的 import（跳过函数体懒导入与 TYPE_CHECKING 分支）。"""
    for stmt in stmts:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        if isinstance(stmt, ast.If) and _is_type_checking_test(stmt.test, tc_names):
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


def _resolve_from_base(node: ast.ImportFrom, current_module: str, is_pkg_init: bool) -> str:
    if node.level == 0:
        return node.module or ""
    pkg = current_module if is_pkg_init else current_module.rpartition(".")[0]
    return importlib.util.resolve_name("." * node.level + (node.module or ""), pkg)


def _is_model_target(mod: str) -> bool:
    return mod == "xtuner.v1.model" or mod.startswith("xtuner.v1.model.")


def _reverse_model_import_target(
    node: ast.Import | ast.ImportFrom, current_module: str, is_pkg_init: bool
) -> str | None:
    if isinstance(node, ast.Import):
        for alias in node.names:
            if _is_model_target(alias.name):
                return alias.name
        return None
    base = _resolve_from_base(node, current_module, is_pkg_init)
    if _is_model_target(base):
        return base
    if base == "xtuner.v1" and any(alias.name == "model" for alias in node.names):
        return "xtuner.v1.model"
    return None


def _is_single_model_ops_file(rel_posix: str) -> bool:
    rel = PurePosixPath(rel_posix)
    if rel.suffix != ".py" or rel_posix in _LEGACY_OPS_FILE_ALLOWLIST:
        return False
    return any(token in part.lower() for part in rel.with_suffix("").parts for token in _SINGLE_MODEL_TOKENS)


def _top_level_triton_imports(source: str) -> list[str]:
    tree = ast.parse(source)
    tc_names = _type_checking_names(tree)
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
            # 既查 from 的目标模块路径，也查 import 的符号名，防止 from pkg.deepseek_v41 import reference_triton 漏网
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


class TestStage1ArchitectureBoundaries:
    """锁定 8A Stage 1 的四条核心架构不变量：零顶层反向依赖、SequenceContext 零污染、L1 ops 无单模型文件、参考核 Triton 懒加载。"""

    def test_no_reverse_imports_from_module_or_ops_to_model(self) -> None:
        # 验证 module/ 与 ops/ 下所有 .py 的模块级 import（含相对导入解析）均不指向 xtuner.v1.model
        violations: list[str] = []
        for sub in ("xtuner/v1/module", "xtuner/v1/ops"):
            base_dir = _REPO_ROOT / sub
            for path in sorted(base_dir.rglob("*.py")):
                if "__pycache__" in path.parts:
                    continue
                rel = path.relative_to(_REPO_ROOT)
                mod_parts = list(rel.with_suffix("").parts)
                is_pkg_init = mod_parts[-1] == "__init__"
                current_module = ".".join(mod_parts[:-1] if is_pkg_init else mod_parts)
                tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
                tc_names = _type_checking_names(tree)
                for node in _iter_module_scope_imports(tree.body, tc_names):
                    target = _reverse_model_import_target(node, current_module, is_pkg_init)
                    if target is not None:
                        violations.append(f"{rel.as_posix()}:{node.lineno} -> {target}")
        assert not violations, "Reverse imports into xtuner.v1.model found:\n" + "\n".join(violations)

        # 自检判定器非空跑：绝对/相对/from-package import 顶层均拦截，TYPE_CHECKING 与函数内懒导入不误伤
        sample = (
            "import xtuner.v1.model.base\n"
            "from xtuner.v1.model import BaseModel\n"
            "from xtuner.v1 import model\n"
            "from ...model.moe import deepseek_v41\n"
            "from typing import TYPE_CHECKING as TC\n"
            "if TC:\n"
            "    from xtuner.v1.model import OnlyType\n"
            "def f():\n"
            "    from xtuner.v1.model import LazyOK\n"
        )
        sample_tree = ast.parse(sample)
        sample_tc = _type_checking_names(sample_tree)
        hits = [
            t
            for n in _iter_module_scope_imports(sample_tree.body, sample_tc)
            if (t := _reverse_model_import_target(n, "xtuner.v1.module.sub.mod", False)) is not None
        ]
        assert len(hits) == 4

    def test_sequence_context_hygiene_and_no_model_private_fields(self) -> None:
        # 验证 SequenceContext 非 @dataclass、保留普通 __dict__，且构造参数/注解/实例属性无单模型 token 类型字段
        assert not dataclasses.is_dataclass(SequenceContext)
        assert "__slots__" not in SequenceContext.__dict__

        ids = cast(torch.LongTensor, torch.zeros(1, 3, dtype=torch.long))
        ctx = SequenceContext.from_input_ids((ids,), device="cpu")
        assert not dataclasses.is_dataclass(ctx)
        assert hasattr(ctx, "__dict__") and vars(ctx) is ctx.__dict__

        init_params = set(inspect.signature(SequenceContext.__init__).parameters) - {"self"}
        annotations = set(getattr(SequenceContext, "__annotations__", {}))
        leaked = (init_params | annotations) & _FORBIDDEN_SC_FIELDS
        assert not leaked, f"Model-private fields leaked onto SequenceContext: {sorted(leaked)}"
        for attr in ("token_types", "raw_token_types", "v41_image_markers"):
            assert not hasattr(ctx, attr), f"SequenceContext instance unexpectedly carries {attr}"

    def test_no_new_single_model_files_in_shared_ops(self) -> None:
        # 验证共享 xtuner/v1/ops/ 下无新增单模型命名文件（仅精确白名单遗留文件豁免，sparse_mla/ 目录不整体豁免）
        ops_dir = _REPO_ROOT / "xtuner" / "v1" / "ops"
        offenders = [
            path.relative_to(ops_dir).as_posix()
            for path in sorted(ops_dir.rglob("*.py"))
            if "__pycache__" not in path.parts and _is_single_model_ops_file(path.relative_to(ops_dir).as_posix())
        ]
        assert not offenders, f"Single-model-named files found in shared xtuner/v1/ops/: {offenders}"

        for bad in (
            "deepseek_v41_matmul.py",
            "qwen3_vl_attn.py",
            "glm53_mlp.py",
            "nested/glm4_act.py",
            "gpt_oss_sink.py",
            "sparse_mla/deepseek_v41_sparse.py",
        ):
            assert _is_single_model_ops_file(bad), f"Checker failed to flag {bad}"
        for ok in (
            "__init__.py",
            "act_fn.py",
            "kv_cache_quant.py",
            "flash_attn/flash_sink_varlen_attn_gpt_oss.py",
            "sparse_mla/flash_mla_cudnn.py",
        ):
            assert not _is_single_model_ops_file(ok), f"Checker wrongly flagged {ok}"

    def test_deepseek_v41_reference_has_no_top_level_triton_import(self) -> None:
        # 验证 deepseek_v41/reference.py（若存在）仅在函数体内懒导入 triton/reference_triton，模块顶层零 Triton 依赖
        ref_path = _REPO_ROOT / "xtuner" / "v1" / "module" / "decoder_layer" / "deepseek_v41" / "reference.py"
        if ref_path.exists():
            hits = _top_level_triton_imports(ref_path.read_text(encoding="utf-8"))
            assert not hits, f"Top-level Triton imports in {ref_path}: {hits}"

        # 自检：顶层 import triton / 相对导入 reference_triton 被拦截，TYPE_CHECKING 与函数内懒导入放行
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

    def test_single_model_ops_and_triton_import_checker_edge_cases(self) -> None:
        # 验证内嵌/后缀/目录名含单模型 token 的对抗路径全部拦截，精确遗留文件与真实共享 ops 文件不误伤
        for bad in (
            "flash_attn/flash_sink_varlen_attn_gpt_oss_v2.py",
            "flash_attn/flash_attn_deepseek_v41.py",
            "act_fn_qwen3.py",
            "deepseek_v41/kernel.py",
            "sparse_mla/kimi_sparse.py",
        ):
            assert _is_single_model_ops_file(bad), f"Checker failed to flag adversarial path {bad}"

        for ok in (
            "flash_attn/flash_sink_varlen_attn_gpt_oss.py",
            "sparse_mla/__init__.py",
            "sparse_mla/cudnn_dsa.py",
            "sparse_mla/flash_mla_cudnn.py",
            "kv_cache_quant.py",
            "act_fn.py",
            "moe/cuda/permute_unpermute.py",
        ):
            assert not _is_single_model_ops_file(ok), f"Checker wrongly flagged shared/legacy file {ok}"

        # 验证绝对/相对 from-package import reference_triton 均被拦截，而共享 _a2a_triton 不误伤
        triton_sample = (
            "from xtuner.v1.module.decoder_layer.deepseek_v41 import reference_triton\n"
            "from ... import reference_triton\n"
            "from xtuner.v1.module.decoder_layer.deepseek_v41.reference_triton import kernel\n"
            "from xtuner.v1.ops.comm import _a2a_triton\n"
        )
        hits = _top_level_triton_imports(triton_sample)
        assert len(hits) == 3, f"Expected 3 top-level reference_triton imports flagged, got: {hits}"

    def test_sp_broadcast_has_no_bare_sequence_context_new(self) -> None:
        # 验证 sp_batch_broadcast.py 通过 SequenceContext.from_broadcast_dict 恢复上下文且无任何裸 SequenceContext.__new__ 调用
        path = _REPO_ROOT / "xtuner" / "v1" / "train" / "sp_batch_broadcast.py"
        source = path.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(path))

        def bare_new_calls(t: ast.AST) -> list[ast.Call]:
            return [
                n
                for n in ast.walk(t)
                if isinstance(n, ast.Call)
                and isinstance(n.func, ast.Attribute)
                and n.func.attr == "__new__"
                and isinstance(n.func.value, ast.Name)
                and n.func.value.id == "SequenceContext"
            ]

        assert not bare_new_calls(tree), "sp_batch_broadcast.py still calls SequenceContext.__new__ directly"
        assert "SequenceContext.__new__" not in source
        has_factory_call = any(
            isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "from_broadcast_dict"
            for n in ast.walk(tree)
        )
        assert has_factory_call, "sp_batch_broadcast.py must restore contexts via from_broadcast_dict"

        bad_tree = ast.parse("ctx = SequenceContext.__new__(SequenceContext)")
        assert len(bare_new_calls(bad_tree)) == 1

    def test_moe_ffn_linear_contract_and_legacy_models_no_transition_glue(self) -> None:
        # 验证 moe_ffn.py 无 PreMoEOutput/execute/run_domino、_run_tickets 统一调 self._combine_epilogue 与 mark_dynamic，且存量三模型无过渡胶水
        path = _REPO_ROOT / "xtuner" / "v1" / "module" / "decoder_layer" / "moe_ffn.py"
        source = path.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(path))

        classes = {n.name: n for n in tree.body if isinstance(n, ast.ClassDef)}
        assert "PreMoEOutput" not in classes
        assert "PreMoEOutput" not in source
        assert {"LayerForwardOutput", "PreMLPStep", "DispatchTicket", "MoEFFN"} <= set(classes)

        mlp_methods = {n.name for n in classes["MoEFFN"].body if isinstance(n, ast.FunctionDef)}
        assert "execute" not in mlp_methods and "run_domino" not in mlp_methods
        assert {
            "prepare_single_input",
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
        ), "_run_tickets must call self._combine_epilogue instead of inlining merge arithmetic"
        assert any(
            isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "mark_dynamic"
            for n in ast.walk(run_tickets_def)
        ), "_run_tickets must mark dynamic dim-0 for EP/ETP dispatched tensors"

        fns = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
        assert "forward_domino_moe_layer" in fns
        domino_fn = fns["forward_domino_moe_layer"]
        assert not any(
            isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "getattr"
            for n in ast.walk(domino_fn)
        ), "forward_domino_moe_layer must access PreMLPStep fields directly without getattr"

        from xtuner.v1.module.decoder_layer.moe_ffn import DispatchTicket, LayerForwardOutput, PreMLPStep

        assert issubclass(LayerForwardOutput, tuple) and issubclass(DispatchTicket, tuple)
        assert not dataclasses.is_dataclass(LayerForwardOutput) and not dataclasses.is_dataclass(DispatchTicket)
        assert not dataclasses.is_dataclass(PreMLPStep) and "__slots__" in PreMLPStep.__dict__

        # 3 个存量模型文件保持 base-main 原貌，不含 StackHooks/layer_ctx/normalize_stage1 过渡胶水
        for rel in (
            "xtuner/v1/model/moe/glm52/glm52.py",
            "xtuner/v1/model/moe/glm53/glm53.py",
            "xtuner/v1/model/moe/qwen3vl_text.py",
        ):
            legacy_src = (_REPO_ROOT / rel).read_text(encoding="utf-8")
            for forbidden in ("StackHooks", "layer_ctx", "layer_kwargs", "normalize_stage1"):
                assert forbidden not in legacy_src, f"{rel} unexpectedly contains transition glue {forbidden!r}"

        # 主干保留 seq_ctx.inputs_embeds.clone() 防 activation_offload 原地 resize_(0)，且 _call_decoder_layer 保持原 6 参签名
        moe_path = _REPO_ROOT / "xtuner" / "v1" / "model" / "moe" / "moe.py"
        moe_src = moe_path.read_text(encoding="utf-8")
        assert "seq_ctx.inputs_embeds.clone()" in moe_src
        moe_tree = ast.parse(moe_src, filename=str(moe_path))
        moe_cls = next(n for n in moe_tree.body if isinstance(n, ast.ClassDef) and n.name == "MoE")
        call_layer_def = next(
            n for n in moe_cls.body if isinstance(n, ast.FunctionDef) and n.name == "_call_decoder_layer"
        )
        assert [a.arg for a in call_layer_def.args.kwonlyargs] == [
            "decoder_layer",
            "layer_idx",
            "hidden_states",
            "position_embeddings",
            "seq_ctx",
            "previous_layer_results",
        ]
        assert not call_layer_def.args.args[1:]  # self 之外无位置参数
