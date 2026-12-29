"""OPS boundary rules OPS-R3/OPS-R5/OPS-R6 (single-pass indexed)."""

import ast
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import cast

from _model_boundary_constants import _L1_OP_FAMILIES, _OPTIONAL_OP_DEPS
from _model_boundary_index import (
    _iter_module_scope_stmts,
    _RepoIndex,
)
from _model_boundary_rules_ops import _l1_ops_dir, _l2_ops_packages


def check_ops_r3_internal_try_import(root: Path, repo: _RepoIndex | None = None) -> list[str]:
    index = repo or _RepoIndex(root)
    out: list[str] = []
    for sub in ("xtuner/v1/ops_core", "xtuner/v1/ops"):
        for path in index.py_files_under(root / sub):
            tc = index.tc_names(path)
            rel = index.rel(path)
            for stmt in index.module_stmts(path):
                if not isinstance(stmt, (ast.Try, ast.TryStar)):
                    continue
                for handler in stmt.handlers:
                    t = handler.type
                    names: set[str] = set()
                    if isinstance(t, ast.Name):
                        names.add(t.id)
                    elif isinstance(t, ast.Attribute):
                        names.add(t.attr)
                    elif isinstance(t, ast.Tuple):
                        for elt in t.elts:
                            if isinstance(elt, ast.Name):
                                names.add(elt.id)
                            elif isinstance(elt, ast.Attribute):
                                names.add(elt.attr)
                    # 裸 except: 与 except ImportError 一样不得包裹内部 xtuner/相对导入（吞错伪装缺依赖）
                    if t is not None and not (names & {"ImportError", "ModuleNotFoundError"}):
                        continue
                    for inner in _iter_module_scope_stmts(stmt.body, tc):
                        if (
                            isinstance(inner, ast.ImportFrom)
                            and inner.level == 0
                            and (inner.module or "").startswith("xtuner")
                        ):
                            out.append(
                                f"OPS-R3: {rel}:{inner.lineno}: try/except ImportError wraps xtuner import {inner.module}"
                            )
                        elif isinstance(inner, ast.ImportFrom) and inner.level > 0:
                            out.append(f"OPS-R3: {rel}:{inner.lineno}: try/except ImportError wraps relative import")
                        elif isinstance(inner, ast.Import):
                            for alias in inner.names:
                                if alias.name.startswith("xtuner"):
                                    out.append(
                                        f"OPS-R3: {rel}:{inner.lineno}: try/except ImportError wraps import {alias.name}"
                                    )
                                    break
    return sorted(out)


def check_ops_r5_no_global_registry(root: Path, repo: _RepoIndex | None = None) -> list[str]:
    index = repo or _RepoIndex(root)
    out: list[str] = []
    for sub in ("xtuner/v1/ops_core", "xtuner/v1/ops"):
        for path in index.py_files_under(root / sub):
            rel = index.rel(path)
            for node in index.iter_nodes(path):
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    for dec in node.decorator_list:
                        target = dec.func if isinstance(dec, ast.Call) else dec
                        name = (
                            target.id
                            if isinstance(target, ast.Name)
                            else target.attr
                            if isinstance(target, ast.Attribute)
                            else ""
                        )
                        if name == "register_op":
                            out.append(
                                f"OPS-R5: {rel}:{node.lineno}: @register_op decorator is forbidden (use static match)"
                            )
                if isinstance(node, ast.Name) and node.id == "OP_REGISTRY":
                    out.append(f"OPS-R5: {rel}:{node.lineno}: global OP_REGISTRY identifier is forbidden")
                elif isinstance(node, ast.Attribute) and node.attr == "OP_REGISTRY":
                    out.append(f"OPS-R5: {rel}:{node.lineno}: attribute OP_REGISTRY is forbidden")
    return sorted(out)


def _op_expr_modules(node: ast.expr, symbol_to_module: dict[str, str]) -> set[str]:
    if isinstance(node, ast.Name):
        return {symbol_to_module[node.id]} if node.id in symbol_to_module else set()
    if isinstance(node, ast.Call):
        return _op_expr_modules(node.func, symbol_to_module)
    if isinstance(node, ast.Attribute):
        return _op_expr_modules(node.value, symbol_to_module)
    return set()


def check_ops_r6_conformance_coverage_and_subprocess(
    root: Path, *, run_subprocess: bool = True, repo: _RepoIndex | None = None
) -> list[str]:
    index = repo or _RepoIndex(root)
    out: list[str] = []
    covered_l1: set[str] = set()
    covered_l2: set[str] = set()
    tests_dir = root / "tests" / "ops"
    l1_set = set(_L1_OP_FAMILIES)
    if tests_dir.is_dir():
        for test_path in sorted(tests_dir.glob("test_op_conformance_*.py")):
            symbol_to_module: dict[str, str] = {}
            for node in index.module_stmts(test_path):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        symbol_to_module[alias.asname or alias.name.split(".")[0]] = alias.name
                elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                    for alias in node.names:
                        symbol_to_module[alias.asname or alias.name] = node.module
            for ast_node in index.iter_nodes(test_path):
                if not isinstance(ast_node, ast.Call):
                    continue
                func = ast_node.func
                is_spec = (isinstance(func, ast.Name) and func.id == "OpConformanceSpec") or (
                    isinstance(func, ast.Attribute) and func.attr == "OpConformanceSpec"
                )
                if not is_spec:
                    continue
                kws: dict[str, ast.expr] = {kw.arg: kw.value for kw in ast_node.keywords if kw.arg is not None}
                anchored = any(
                    kws.get(field) is not None
                    and not (isinstance(kws.get(field), ast.Constant) and cast(ast.Constant, kws[field]).value is None)
                    for field in ("hf_submodule_gold_fn", "fp64_math_gold_fn")
                )
                if not anchored or "op" not in kws:
                    continue
                for mod in _op_expr_modules(kws["op"], symbol_to_module):
                    parts = mod.split(".")
                    if len(parts) >= 4 and parts[:3] == ["xtuner", "v1", "ops"] and parts[3] in l1_set:
                        covered_l1.add(parts[3])
                    # 同时匹配旧布局 model.{dense,moe,compose}.<fam>.ops 与扁平布局 model.<fam>.ops
                    m = re.match(r"^xtuner\.v1\.model\.(?:(?:dense|moe|compose)\.)?[^.]+\.ops(?:\.|$)", mod)
                    if m:
                        pkg = mod.split(".ops")[0] + ".ops"
                        covered_l2.add(pkg)
    for fam in _L1_OP_FAMILIES:
        if (root / "xtuner" / "v1" / "ops" / fam).is_dir() and fam not in covered_l1:
            out.append(f"OPS-R6: tests/ops:1: missing anchored OpConformanceSpec covering L1 op family {fam!r}")
    l2_pkgs = _l2_ops_packages(root, index)
    for pkg in l2_pkgs:
        if pkg not in covered_l2:
            out.append(f"OPS-R6: tests/ops:1: missing anchored OpConformanceSpec covering L2 ops package {pkg!r}")
    if run_subprocess:
        oc_root = root / "xtuner" / "v1" / "ops_core"
        ops_core_modules = (
            [
                mod_name
                for mod_name, rel_file in (
                    ("xtuner.v1.ops_core", "xtuner/v1/ops_core/__init__.py"),
                    ("xtuner.v1.ops_core.base", "xtuner/v1/ops_core/base.py"),
                    ("xtuner.v1.ops_core.comm", "xtuner/v1/ops_core/comm/__init__.py"),
                    ("xtuner.v1.ops_core.tensor_parallel", "xtuner/v1/ops_core/tensor_parallel/__init__.py"),
                )
                if (root / rel_file).is_file()
            ]
            if oc_root.is_dir()
            else []
        )
        l1_modules = [
            f"xtuner.v1.ops.{fam}" for fam in _L1_OP_FAMILIES if (root / "xtuner" / "v1" / "ops" / fam).is_dir()
        ]
        # 收集 ops/ 下全部公开顶层模块与子包（排除 _ 私有前缀），连同 ops_core 与全部 L2 包一起做阻塞依赖导入
        public_ops_modules: list[str] = []
        ops_dir = _l1_ops_dir(root)
        if ops_dir.is_dir():
            for entry in sorted(ops_dir.iterdir()):
                if entry.name.startswith("_") or entry.name == "__pycache__":
                    continue
                if entry.is_file() and entry.suffix == ".py":
                    public_ops_modules.append(f"xtuner.v1.ops.{entry.stem}")
                elif entry.is_dir() and (entry / "__init__.py").is_file():
                    public_ops_modules.append(f"xtuner.v1.ops.{entry.name}")
        l1_all = list(dict.fromkeys([*ops_core_modules, *l1_modules, *public_ops_modules]))
        script = _build_import_safety_subprocess_script(l1_all, l2_pkgs)
        env = dict(os.environ)
        env.update(
            {
                "CUDA_VISIBLE_DEVICES": "",
                "PYTHONPATH": str(root) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else ""),
                "PYTHONDONTWRITEBYTECODE": "1",
                "XTUNER_DETERMINISTIC": "0",
            }
        )
        try:
            proc = subprocess.run(
                [sys.executable, "-c", script],
                cwd=str(root),
                env=env,
                capture_output=True,
                text=True,
                timeout=180,
            )
        except subprocess.TimeoutExpired:
            out.append("OPS-R6: subprocess:1: blocked-deps import check timed out after 180s")
        else:
            if proc.returncode != 0 or "MODEL_BOUNDARY_IMPORT_SAFE_OK" not in proc.stdout:
                tail = (proc.stderr or proc.stdout).strip().splitlines()[-8:]
                msg = " | ".join(tail).replace("\n", " ")[:600]
                out.append(f"OPS-R6: subprocess:1: blocked-deps import check failed rc={proc.returncode}: {msg}")
    return sorted(set(out))


def _build_import_safety_subprocess_script(l1_modules: list[str], l2_modules: list[str]) -> str:
    blocked = sorted(_OPTIONAL_OP_DEPS)
    modules = list(dict.fromkeys(["xtuner.v1.ops", *l1_modules, *l2_modules]))
    return f"""
import importlib
import importlib.util
import sys

BLOCKED = set({json.dumps(blocked)})

class _Blocker:
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".", 1)[0] in BLOCKED:
            raise ModuleNotFoundError("Blocked optional accelerator dependency: " + fullname)
        return None

_orig_find_spec = importlib.util.find_spec
def _safe_find_spec(name, package=None):
    if name.split(".", 1)[0] in BLOCKED:
        return None
    return _orig_find_spec(name, package)

importlib.util.find_spec = _safe_find_spec
sys.meta_path.insert(0, _Blocker())

import torch
for _m in {json.dumps(modules)}:
    importlib.import_module(_m)

from xtuner.v1.ops.attn import FLASH_ATTN_V2
from xtuner.v1.ops.rms_norm import TRITON_RMS_NORM
assert not FLASH_ATTN_V2.is_available("cuda"), "FLASH_ATTN_V2 reported available under blocked deps"
assert not TRITON_RMS_NORM.is_available("cuda"), "TRITON_RMS_NORM reported available under blocked deps"
try:
    importlib.import_module("triton")
except ModuleNotFoundError:
    pass
else:
    raise AssertionError("Blocker did not block import triton")
assert not torch.cuda.is_initialized(), "import initialized CUDA under blocked deps"
print("MODEL_BOUNDARY_IMPORT_SAFE_OK")
"""
