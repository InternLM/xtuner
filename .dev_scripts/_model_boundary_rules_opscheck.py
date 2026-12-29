"""OPS boundary rules OPS-R3/OPS-R5/OPS-R6 (single-pass indexed)."""

import ast
import importlib.util
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import cast

from _model_boundary_constants import _L1_OP_FAMILIES, _OPTIONAL_OP_DEPS, OPS_R6_EXEMPT_BACKENDS
from _model_boundary_index import (
    _collect_op_conformance_specs,
    _iter_module_scope_stmts,
    _op_conformance_test_files,
    _RepoIndex,
)
from _model_boundary_rules_ops import _is_private_jit_leaf, _l1_ops_dir, _l2_ops_packages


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


def _op_expr_modules(
    node: ast.expr,
    symbol_to_module: dict[str, str],
    local_bindings: dict[str, ast.expr] | None = None,
    _depth: int = 0,
) -> set[str]:
    if _depth > 6:
        return set()
    if isinstance(node, ast.Name):
        if node.id in symbol_to_module:
            return {symbol_to_module[node.id]}
        if local_bindings and node.id in local_bindings:
            return _op_expr_modules(local_bindings[node.id], symbol_to_module, local_bindings, _depth + 1)
        return set()
    if isinstance(node, ast.Call):
        return _op_expr_modules(node.func, symbol_to_module, local_bindings, _depth + 1)
    if isinstance(node, ast.Attribute):
        return _op_expr_modules(node.value, symbol_to_module, local_bindings, _depth + 1)
    return set()


def _discover_concrete_op_backends(
    root: Path, l2_pkgs: list[str], index: _RepoIndex
) -> tuple[dict[str, tuple[str, int]], dict[tuple[str, str], str], dict[str, str]]:
    """Return (concrete OpBackend cls -> (rel, lineno), (module, symbol) -> cls, unambiguous bare symbol -> cls)."""
    scan_dirs = [root / "xtuner" / "v1" / "ops_core", root / "xtuner" / "v1" / "ops"]
    for pkg in l2_pkgs:
        scan_dirs.append(root / Path(*pkg.split(".")))

    by_name: dict[str, list[tuple[str, str, int, list[str], bool, bool]]] = {}
    for base_dir in scan_dirs:
        for path in index.py_files_under(base_dir):
            mod, _, _ = index.module_info(path)
            rel = index.rel(path)
            is_leaf = _is_private_jit_leaf(path, root)
            for node in index.tree(path).body:
                if not isinstance(node, ast.ClassDef):
                    continue
                bases = [
                    b.id if isinstance(b, ast.Name) else b.attr if isinstance(b, ast.Attribute) else ""
                    for b in node.bases
                ]
                is_abstract = "ABC" in bases or any(
                    kw.arg == "metaclass"
                    and (
                        (isinstance(kw.value, ast.Name) and kw.value.id == "ABCMeta")
                        or (isinstance(kw.value, ast.Attribute) and kw.value.attr == "ABCMeta")
                    )
                    for kw in node.keywords
                )
                if not is_abstract:
                    for item in node.body:
                        if not isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                            continue
                        for dec in item.decorator_list:
                            dname = (
                                dec.id
                                if isinstance(dec, ast.Name)
                                else dec.attr
                                if isinstance(dec, ast.Attribute)
                                else ""
                            )
                            if dname == "abstractmethod":
                                is_abstract = True
                                break
                by_name.setdefault(node.name, []).append((mod, rel, node.lineno, bases, is_abstract, is_leaf))

    op_backend_names = {"OpBackend"}
    changed = True
    while changed:
        changed = False
        for cname, entries in by_name.items():
            if cname in op_backend_names:
                continue
            if any(any(base in op_backend_names for base in entry[3]) for entry in entries):
                op_backend_names.add(cname)
                changed = True

    concrete_public: dict[str, tuple[str, int]] = {}
    qualified_to_cls: dict[tuple[str, str], str] = {}
    for cname in sorted(op_backend_names):
        if cname == "OpBackend" or cname.startswith("_"):
            continue
        for mod, rel, lineno, _bases, is_abstract, is_leaf in by_name[cname]:
            if is_abstract or is_leaf or rel.startswith("xtuner/v1/ops_core/"):
                continue
            concrete_public[cname] = (rel, lineno)
            qualified_to_cls[(mod, cname)] = cname

    op_files = [path for base_dir in scan_dirs[1:] for path in index.py_files_under(base_dir)]
    reexports: list[tuple[str, str, str, str]] = []
    for path in op_files:
        mod, pkg, _ = index.module_info(path)
        for stmt in index.tree(path).body:
            if isinstance(stmt, ast.Assign) and isinstance(stmt.value, ast.Call):
                fn = stmt.value.func
                cname = fn.id if isinstance(fn, ast.Name) else fn.attr if isinstance(fn, ast.Attribute) else ""
                if cname in concrete_public:
                    for target in stmt.targets:
                        if isinstance(target, ast.Name):
                            qualified_to_cls[(mod, target.id)] = cname
            elif (
                isinstance(stmt, ast.AnnAssign)
                and isinstance(stmt.target, ast.Name)
                and isinstance(stmt.value, ast.Call)
            ):
                fn = stmt.value.func
                cname = fn.id if isinstance(fn, ast.Name) else fn.attr if isinstance(fn, ast.Attribute) else ""
                if cname in concrete_public:
                    qualified_to_cls[(mod, stmt.target.id)] = cname
            elif isinstance(stmt, ast.ImportFrom):
                try:
                    src_mod = (
                        importlib.util.resolve_name("." * stmt.level + (stmt.module or ""), pkg)
                        if stmt.level
                        else (stmt.module or "")
                    )
                except ValueError:
                    src_mod = stmt.module or ""
                if src_mod:
                    for alias in stmt.names:
                        if alias.name != "*":
                            reexports.append((mod, alias.asname or alias.name, src_mod, alias.name))

    # 沿包内 re-export 链路传播 (module_or_pkg, exported_symbol) -> concrete_cls，消除不同算子族同名单例冲突。
    changed = True
    while changed:
        changed = False
        for dst_mod, dst_name, src_mod, src_name in reexports:
            cls_name = qualified_to_cls.get((src_mod, src_name))
            if cls_name is not None and (dst_mod, dst_name) not in qualified_to_cls:
                qualified_to_cls[(dst_mod, dst_name)] = cls_name
                changed = True

    bare_candidates: dict[str, set[str]] = {}
    for (_mod, sym), cls_name in qualified_to_cls.items():
        bare_candidates.setdefault(sym, set()).add(cls_name)
    bare_to_cls = {sym: next(iter(clss)) for sym, clss in bare_candidates.items() if len(clss) == 1}
    return concrete_public, qualified_to_cls, bare_to_cls


def _resolve_op_backend_cls(
    expr: ast.expr,
    symbol_to_module: dict[str, str],
    alias_to_orig: dict[str, str],
    local_bindings: dict[str, ast.expr],
    qualified_to_cls: dict[tuple[str, str], str],
    bare_to_cls: dict[str, str],
    _depth: int = 0,
) -> str | None:
    if _depth > 6:
        return None
    if isinstance(expr, ast.Name):
        orig = alias_to_orig.get(expr.id, expr.id)
        mod = symbol_to_module.get(expr.id)
        if mod is not None and (mod, orig) in qualified_to_cls:
            return qualified_to_cls[(mod, orig)]
        if orig in bare_to_cls:
            return bare_to_cls[orig]
        if expr.id in local_bindings:
            return _resolve_op_backend_cls(
                local_bindings[expr.id],
                symbol_to_module,
                alias_to_orig,
                local_bindings,
                qualified_to_cls,
                bare_to_cls,
                _depth + 1,
            )
        return None
    if isinstance(expr, ast.Call):
        return _resolve_op_backend_cls(
            expr.func, symbol_to_module, alias_to_orig, local_bindings, qualified_to_cls, bare_to_cls, _depth + 1
        )
    if isinstance(expr, ast.Attribute):
        if isinstance(expr.value, ast.Name):
            mod = symbol_to_module.get(expr.value.id)
            if mod is not None and (mod, expr.attr) in qualified_to_cls:
                return qualified_to_cls[(mod, expr.attr)]
        return bare_to_cls.get(expr.attr)
    return None


def _float8_public_modules(root: Path) -> list[str]:
    float8_dir = root / "xtuner" / "v1" / "float8"
    if not float8_dir.is_dir():
        return []
    modules: list[str] = []
    if (float8_dir / "__init__.py").is_file():
        modules.append("xtuner.v1.float8")
    for entry in sorted(float8_dir.iterdir()):
        if entry.name.startswith("_") or entry.name == "__pycache__":
            continue
        if entry.is_file() and entry.suffix == ".py":
            modules.append(f"xtuner.v1.float8.{entry.stem}")
        elif entry.is_dir() and (entry / "__init__.py").is_file():
            modules.append(f"xtuner.v1.float8.{entry.name}")
    return list(dict.fromkeys(modules))


def check_ops_r6_conformance_coverage_and_subprocess(
    root: Path,
    *,
    run_subprocess: bool = True,
    repo: _RepoIndex | None = None,
    exempt_backends: frozenset[str] | None = None,
) -> list[str]:
    index = repo or _RepoIndex(root)
    exempt = OPS_R6_EXEMPT_BACKENDS if exempt_backends is None else exempt_backends
    out: list[str] = []
    covered_l1: set[str] = set()
    covered_l2: set[str] = set()
    covered_backends: set[str] = set()
    l1_set = set(_L1_OP_FAMILIES)
    l2_pkgs = _l2_ops_packages(root, index)
    concrete_backends, qualified_to_cls, bare_to_cls = _discover_concrete_op_backends(root, l2_pkgs, index)
    for test_path in _op_conformance_test_files(root):
        tree = index.tree(test_path)
        symbol_to_module: dict[str, str] = {}
        alias_to_orig: dict[str, str] = {}
        local_bindings: dict[str, ast.expr] = {}
        for node in index.module_stmts(test_path):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    symbol_to_module[alias.asname or alias.name.split(".")[0]] = alias.name
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                for alias in node.names:
                    local_name = alias.asname or alias.name
                    symbol_to_module[local_name] = node.module
                    alias_to_orig[local_name] = alias.name
            elif isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                local_bindings[node.targets[0].id] = node.value
            elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.value is not None:
                local_bindings[node.target.id] = node.value
        for spec in _collect_op_conformance_specs(tree, include_uncalled_helpers=False):
            kws = spec.keywords
            anchored = any(
                kws.get(field) is not None
                and not (isinstance(kws.get(field), ast.Constant) and cast(ast.Constant, kws[field]).value is None)
                for field in ("hf_submodule_gold_fn", "fp64_math_gold_fn")
            )
            if not anchored or "op" not in kws:
                continue
            op_expr = kws["op"]
            for mod in _op_expr_modules(op_expr, symbol_to_module, local_bindings):
                parts = mod.split(".")
                if len(parts) >= 4 and parts[:3] == ["xtuner", "v1", "ops"] and parts[3] in l1_set:
                    covered_l1.add(parts[3])
                # 同时匹配旧布局 model.{dense,moe,compose}.<fam>.ops 与扁平布局 model.<fam>.ops
                m = re.match(r"^xtuner\.v1\.model\.(?:(?:dense|moe|compose)\.)?[^.]+\.ops(?:\.|$)", mod)
                if m:
                    pkg = mod.split(".ops")[0] + ".ops"
                    covered_l2.add(pkg)
            cls_name = _resolve_op_backend_cls(
                op_expr, symbol_to_module, alias_to_orig, local_bindings, qualified_to_cls, bare_to_cls
            )
            if cls_name is not None:
                covered_backends.add(cls_name)
    for fam in _L1_OP_FAMILIES:
        if (root / "xtuner" / "v1" / "ops" / fam).is_dir() and fam not in covered_l1:
            out.append(f"OPS-R6: tests/ops:1: missing anchored OpConformanceSpec covering L1 op family {fam!r}")
    for pkg in l2_pkgs:
        if pkg not in covered_l2:
            out.append(f"OPS-R6: tests/ops:1: missing anchored OpConformanceSpec covering L2 ops package {pkg!r}")
    for cls_name, (rel, lineno) in sorted(concrete_backends.items()):
        if cls_name in exempt or cls_name in covered_backends:
            continue
        out.append(
            f"OPS-R6: {rel}:{lineno}: concrete OpBackend {cls_name!r} has no anchored OpConformanceSpec "
            "(add conformance suite or register in OPS_R6_EXEMPT_BACKENDS)"
        )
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
                    ("xtuner.v1.ops_core.quant", "xtuner/v1/ops_core/quant.py"),
                )
                if (root / rel_file).is_file()
            ]
            if oc_root.is_dir()
            else []
        )
        l1_modules = [
            f"xtuner.v1.ops.{fam}" for fam in _L1_OP_FAMILIES if (root / "xtuner" / "v1" / "ops" / fam).is_dir()
        ]
        # 收集 ops/ 下全部公开顶层模块与子包（排除 _ 私有前缀），连同 ops_core、float8 与全部 L2 包一起做阻塞依赖导入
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
        float8_modules = _float8_public_modules(root)
        l1_all = list(dict.fromkeys([*ops_core_modules, *l1_modules, *public_ops_modules, *float8_modules]))
        check_fp8_group_gemm = (root / "xtuner" / "v1" / "ops" / "moe" / "fp8_group_gemm.py").is_file()
        script = _build_import_safety_subprocess_script(l1_all, l2_pkgs, check_fp8_group_gemm=check_fp8_group_gemm)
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


def _build_import_safety_subprocess_script(
    l1_modules: list[str], l2_modules: list[str], *, check_fp8_group_gemm: bool = False
) -> str:
    blocked = sorted(_OPTIONAL_OP_DEPS)
    modules = list(dict.fromkeys(["xtuner.v1.ops", *l1_modules, *l2_modules]))
    fp8_check = (
        "from xtuner.v1.ops.moe import ADAPTIVE_GEMM_FP8_GROUP_GEMM\n"
        'assert not ADAPTIVE_GEMM_FP8_GROUP_GEMM.is_available("cuda"), '
        '"ADAPTIVE_GEMM_FP8_GROUP_GEMM reported available under blocked deps"\n'
        if check_fp8_group_gemm
        else ""
    )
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
{fp8_check}try:
    importlib.import_module("triton")
except ModuleNotFoundError:
    pass
else:
    raise AssertionError("Blocker did not block import triton")
assert not torch.cuda.is_initialized(), "import initialized CUDA under blocked deps"
print("MODEL_BOUNDARY_IMPORT_SAFE_OK")
"""
