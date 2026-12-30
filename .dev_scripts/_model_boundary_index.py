"""Single-pass repository AST/text index and shared path/import helpers for boundary rules."""

import ast
import importlib.util
from collections.abc import Iterable
from pathlib import Path
from typing import Any, NamedTuple

from _model_boundary_constants import (
    _LEGACY_SHIM_MODEL_MODULES,
    _LEGACY_SHIM_PKG_PREFIXES,
    _MODULE_RANK3_DIRS,
    _MODULE_RANK3_FILES,
    _OPS_RANK1_DIRS,
    _OPS_RANK1_FILES,
)


def resolve_subpath_rank(rel_path: str) -> int | None:
    """Map a repo-relative path under ``xtuner/v1/{ops,module,model}`` to its 1..7 DAG rank."""
    norm = rel_path.replace("\\", "/").lstrip("./")
    parts = norm.split("/")
    if len(parts) < 4 or parts[0] != "xtuner" or parts[1] != "v1":
        return None
    top = parts[2]
    rest = parts[3:]
    sub_rel = "/".join(rest)

    if top == "ops":
        if (len(rest) == 1 and rest[0] in _OPS_RANK1_FILES) or rest[0] in _OPS_RANK1_DIRS:
            return 1
        return 2

    if top == "module":
        if sub_rel in _MODULE_RANK3_FILES or rest[0] in _MODULE_RANK3_DIRS:
            return 3
        return 4

    if top == "model":
        if rest[0] == "core":
            return 5
        if rest[0] == "hf":
            return 6
        return 7

    return None


def rank_of_module(dotted: str) -> int | None:
    """Map an imported dotted module name under ``xtuner.v1.{ops,module,model}`` to its 1..7 DAG rank."""
    segs = dotted.split(".")
    if len(segs) < 3 or segs[0] != "xtuner" or segs[1] != "v1":
        return None
    top = segs[2]
    rest = segs[3:]

    if top == "ops":
        if not rest:
            return 2
        if rest[0] == "base" or rest[0] in _OPS_RANK1_DIRS:
            return 1
        return 2

    if top == "module":
        if not rest:
            return 4
        if rest[0] in _MODULE_RANK3_DIRS:
            return 3
        if len(rest) >= 2 and rest[0] == "rope" and rest[1] == "protocol":
            return 3
        return 4

    if top == "model":
        if not rest:
            return 7
        if rest[0] == "core":
            return 5
        if rest[0] == "hf":
            return 6
        return 7

    return None


_RANK_CONTAINER_ROOTS = frozenset(
    {
        "xtuner.v1",
        "xtuner.v1.ops",
        "xtuner.v1.module",
        "xtuner.v1.module.rope",
        "xtuner.v1.model",
    }
)


def _rank_check_targets(node: ast.Import | ast.ImportFrom, pkg: str) -> list[str]:
    """Return dotted module targets for rank-aware import checks without blaming container roots for lower subpackages."""
    if isinstance(node, ast.Import):
        return [a.name for a in node.names]
    try:
        base = (
            importlib.util.resolve_name("." * node.level + (node.module or ""), pkg)
            if node.level
            else (node.module or "")
        )
    except ValueError:
        base = node.module or ""
    if base in _RANK_CONTAINER_ROOTS:
        out: list[str] = []
        for a in node.names:
            if a.name == "*":
                out.append(base)
            else:
                out.append(f"{base}.{a.name}")
        return out
    return [base] if base else []


def _rel(path: Path, root: Path) -> str:
    return path.relative_to(root).as_posix()


def _in_module_tree(target: str, prefix: str) -> bool:
    return target == prefix or target.startswith(prefix + ".")


def _module_info(path: Path, root: Path) -> tuple[str, str, bool]:
    parts = list(path.relative_to(root).with_suffix("").parts)
    is_init = parts[-1] == "__init__"
    if is_init:
        parts = parts[:-1]
    mod = ".".join(parts)
    pkg = mod if is_init else mod.rpartition(".")[0]
    return mod, pkg, is_init


def _py_files_under(base: Path) -> list[Path]:
    if not base.is_dir():
        return []
    return sorted(p for p in base.rglob("*.py") if "__pycache__" not in p.parts)


def _type_checking_names(tree: ast.Module) -> set[str]:
    names = {"TYPE_CHECKING"}
    for node in tree.body:
        if isinstance(node, ast.ImportFrom) and node.module in ("typing", "typing_extensions"):
            for alias in node.names:
                if alias.name == "TYPE_CHECKING":
                    names.add(alias.asname or alias.name)
    return names


def _is_tc_test(node: ast.expr, tc_names: set[str]) -> bool:
    if isinstance(node, ast.Name):
        return node.id in tc_names
    return isinstance(node, ast.Attribute) and node.attr == "TYPE_CHECKING"


def _iter_module_scope_stmts(stmts: Iterable[ast.stmt], tc_names: set[str]) -> Iterable[ast.stmt]:
    """Yield statements executed at import time (skipping function bodies and TYPE_CHECKING branches)."""
    for stmt in stmts:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        if isinstance(stmt, ast.If) and _is_tc_test(stmt.test, tc_names):
            yield from _iter_module_scope_stmts(stmt.orelse, tc_names)
        elif isinstance(stmt, ast.If):
            yield from _iter_module_scope_stmts(stmt.body, tc_names)
            yield from _iter_module_scope_stmts(stmt.orelse, tc_names)
        elif isinstance(stmt, (ast.For, ast.AsyncFor, ast.While)):
            yield from _iter_module_scope_stmts(stmt.body, tc_names)
            yield from _iter_module_scope_stmts(stmt.orelse, tc_names)
        elif isinstance(stmt, (ast.With, ast.AsyncWith)):
            yield from _iter_module_scope_stmts(stmt.body, tc_names)
        elif isinstance(stmt, (ast.Try, ast.TryStar)):
            # 保留 Try 节点本身供 OPS-R3 检查，同时递归遍历其内部模块级语句
            yield stmt
            yield from _iter_module_scope_stmts(stmt.body, tc_names)
            for handler in stmt.handlers:
                yield from _iter_module_scope_stmts(handler.body, tc_names)
            yield from _iter_module_scope_stmts(stmt.orelse, tc_names)
            yield from _iter_module_scope_stmts(stmt.finalbody, tc_names)
        elif isinstance(stmt, ast.ClassDef):
            yield from _iter_module_scope_stmts(stmt.body, tc_names)
        elif isinstance(stmt, ast.Match):
            for case in stmt.cases:
                yield from _iter_module_scope_stmts(case.body, tc_names)
        else:
            yield stmt


def _iter_module_scope_imports(stmts: Iterable[ast.stmt], tc_names: set[str]) -> Iterable[ast.Import | ast.ImportFrom]:
    """Yield imports executed at module scope without yielding unrelated statements."""
    for stmt in stmts:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        if isinstance(stmt, (ast.Import, ast.ImportFrom)):
            yield stmt
        elif isinstance(stmt, ast.If):
            branch = stmt.orelse if _is_tc_test(stmt.test, tc_names) else stmt.body
            yield from _iter_module_scope_imports(branch, tc_names)
            if not _is_tc_test(stmt.test, tc_names):
                yield from _iter_module_scope_imports(stmt.orelse, tc_names)
        elif isinstance(stmt, (ast.For, ast.AsyncFor, ast.While)):
            yield from _iter_module_scope_imports(stmt.body, tc_names)
            yield from _iter_module_scope_imports(stmt.orelse, tc_names)
        elif isinstance(stmt, (ast.With, ast.AsyncWith)):
            yield from _iter_module_scope_imports(stmt.body, tc_names)
        elif isinstance(stmt, (ast.Try, ast.TryStar)):
            yield from _iter_module_scope_imports(stmt.body, tc_names)
            for handler in stmt.handlers:
                yield from _iter_module_scope_imports(handler.body, tc_names)
            yield from _iter_module_scope_imports(stmt.orelse, tc_names)
            yield from _iter_module_scope_imports(stmt.finalbody, tc_names)
        elif isinstance(stmt, ast.ClassDef):
            yield from _iter_module_scope_imports(stmt.body, tc_names)
        elif isinstance(stmt, ast.Match):
            for case in stmt.cases:
                yield from _iter_module_scope_imports(case.body, tc_names)


def _iter_all_non_tc_imports(stmts: Iterable[ast.stmt], tc_names: set[str]) -> Iterable[ast.Import | ast.ImportFrom]:
    """Yield imports in module scope and function bodies, skipping TYPE_CHECKING branches (incl. TryStar/match)."""
    for stmt in stmts:
        if isinstance(stmt, (ast.Import, ast.ImportFrom)):
            yield stmt
        elif isinstance(stmt, ast.If) and _is_tc_test(stmt.test, tc_names):
            yield from _iter_all_non_tc_imports(stmt.orelse, tc_names)
        else:
            for child in ast.iter_child_nodes(stmt):
                if isinstance(child, ast.stmt):
                    yield from _iter_all_non_tc_imports([child], tc_names)
                elif isinstance(child, (ast.ExceptHandler, ast.match_case)):
                    yield from _iter_all_non_tc_imports(child.body, tc_names)


def _import_targets(node: ast.Import | ast.ImportFrom, pkg: str, root_pkg: str = "xtuner") -> list[str]:
    if isinstance(node, ast.Import):
        return [a.name for a in node.names]
    try:
        base = (
            importlib.util.resolve_name("." * node.level + (node.module or ""), pkg)
            if node.level
            else (node.module or "")
        )
    except ValueError:
        base = node.module or ""
    targets = [base] if base else []
    targets.extend(f"{base}.{a.name}" if base else a.name for a in node.names)
    return targets


def _pure_reexport_shim_reasons(tree: ast.Module) -> list[tuple[int, str]]:
    """Return (lineno, reason) for statements beyond pure static re-exports + __all__ + docstrings (empty = shim)."""
    bad: list[tuple[int, str]] = []
    for node in tree.body:
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
            continue
        if isinstance(node, ast.ImportFrom):
            continue
        is_all_target = (
            isinstance(node, ast.Assign)
            and bool(node.targets)
            and all(isinstance(t, ast.Name) and t.id == "__all__" for t in node.targets)
        ) or (isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.target.id == "__all__")
        if is_all_target and isinstance(node, (ast.Assign, ast.AnnAssign)):
            value = node.value
            if isinstance(value, (ast.List, ast.Tuple)) and all(
                isinstance(e, ast.Constant) and isinstance(e.value, str) for e in value.elts
            ):
                continue
            bad.append((node.lineno, "__all__ with non-literal value (must be literal list/tuple of strings)"))
            continue
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            desc = f"definition of {node.name}"
        elif "sys.modules" in ast.unparse(node) and isinstance(node, (ast.Assign, ast.AnnAssign, ast.Expr)):
            desc = "sys.modules mutation"
        else:
            desc = f"non-shim statement {type(node).__name__}"
        bad.append((node.lineno, desc))
    return bad


def _d15_testing_shim_reasons(tree: ast.Module, allowed_prefix: str) -> list[tuple[int, str]]:
    """Return (lineno, reason) violations for a D15 testing shim (empty = pure re-export from allowed_prefix)."""
    bad = _pure_reexport_shim_reasons(tree)
    saw_valid_import = False
    for node in tree.body:
        if not isinstance(node, ast.ImportFrom):
            continue
        if node.level == 0 and node.module and _in_module_tree(node.module, allowed_prefix):
            saw_valid_import = True
        else:
            mod_desc = "." * node.level + (node.module or "")
            bad.append((node.lineno, f"import from {mod_desc!r} outside allowed D15 target {allowed_prefix!r}"))
    if not saw_valid_import:
        bad.append((1, f"missing ImportFrom targeting allowed D15 module {allowed_prefix!r}"))
    return bad


def _is_legacy_shim_file_rel(rel: str) -> bool:
    """True for files located at the explicit external compatibility shim locations."""
    if any(rel.startswith(f"xtuner/v1/model/{cat}/") for cat in ("dense", "moe", "compose", "utils")):
        return True
    if rel in {f"xtuner/v1/model/{name}.py" for name in _LEGACY_SHIM_MODEL_MODULES}:
        return True
    return False


def _is_legacy_shim_target(target: str) -> bool:
    if any(_in_module_tree(target, prefix) for prefix in _LEGACY_SHIM_PKG_PREFIXES):
        return True
    return any(_in_module_tree(target, f"xtuner.v1.model.{name}") for name in _LEGACY_SHIM_MODEL_MODULES)


def _iter_eager_calls(stmts: Iterable[ast.stmt]) -> Iterable[ast.Call]:
    """Yield ast.Call nodes in module-scope statements without descending into lazy def/lambda bodies."""
    for stmt in stmts:
        stack: list[ast.AST] = [stmt]
        while stack:
            cur = stack.pop()
            if isinstance(cur, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
                continue
            if isinstance(cur, ast.Call):
                yield cur
            stack.extend(ast.iter_child_nodes(cur))


def _iter_module_level_stmts(stmts: Iterable[ast.stmt], tc_names: set[str]) -> Iterable[ast.stmt]:
    """Yield module-level statements including module-scope if/try/with/for/match control flow.

    Function and class bodies are not descended into, so class methods named ``__getattr__``
    (e.g. lazy attribute proxies) are not treated as module-level ``__getattr__`` definitions.
    """
    for stmt in stmts:
        if isinstance(stmt, ast.If) and _is_tc_test(stmt.test, tc_names):
            yield from _iter_module_level_stmts(stmt.orelse, tc_names)
        elif isinstance(stmt, ast.If):
            yield from _iter_module_level_stmts(stmt.body, tc_names)
            yield from _iter_module_level_stmts(stmt.orelse, tc_names)
        elif isinstance(stmt, (ast.For, ast.AsyncFor, ast.While)):
            yield from _iter_module_level_stmts(stmt.body, tc_names)
            yield from _iter_module_level_stmts(stmt.orelse, tc_names)
        elif isinstance(stmt, (ast.With, ast.AsyncWith)):
            yield from _iter_module_level_stmts(stmt.body, tc_names)
        elif isinstance(stmt, (ast.Try, ast.TryStar)):
            yield from _iter_module_level_stmts(stmt.body, tc_names)
            for handler in stmt.handlers:
                yield from _iter_module_level_stmts(handler.body, tc_names)
            yield from _iter_module_level_stmts(stmt.orelse, tc_names)
            yield from _iter_module_level_stmts(stmt.finalbody, tc_names)
        elif isinstance(stmt, ast.Match):
            for case in stmt.cases:
                yield from _iter_module_level_stmts(case.body, tc_names)
        else:
            yield stmt


def _module_defined_names(tree: ast.Module, tc_names: set[str]) -> set[str]:
    """Return top-level names locally defined (def/class/assign) at module scope, excluding imports."""
    names: set[str] = set()
    for stmt in _iter_module_level_stmts(tree.body, tc_names):
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(stmt.name)
        elif isinstance(stmt, ast.Assign):
            for target in stmt.targets:
                if isinstance(target, ast.Name):
                    names.add(target.id)
        elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
            names.add(stmt.target.id)
    return names


def _is_pytest_raises_with(node: ast.AST) -> bool:
    if not isinstance(node, ast.With):
        return False
    for item in node.items:
        ctx = item.context_expr
        if isinstance(ctx, ast.Call):
            fn = ctx.func
            name = fn.id if isinstance(fn, ast.Name) else fn.attr if isinstance(fn, ast.Attribute) else ""
            if name == "raises":
                return True
    return False


class _CollectedOpSpec(NamedTuple):
    """Resolved OpConformanceSpec site with call-origin metadata for fail-closed R14 and OPS-R6 checks."""

    lineno: int
    keywords: dict[str, ast.expr]
    star_kwargs_lines: tuple[int, ...]
    is_uncalled_helper: bool
    helper_params: frozenset[str]


def _collect_op_conformance_specs(
    tree: ast.Module,
    *,
    include_uncalled_helpers: bool = False,
) -> list[_CollectedOpSpec]:
    """Resolve OpConformanceSpec(...) calls (direct and via top-level helper factories), skipping pytest.raises."""
    parents: dict[ast.AST, ast.AST] = {}
    for parent in ast.walk(tree):
        for child in ast.iter_child_nodes(parent):
            parents[child] = parent

    def _inside_raises(node: ast.AST) -> bool:
        cur: ast.AST | None = node
        while cur in parents:
            cur = parents[cur]
            if _is_pytest_raises_with(cur):
                return True
        return False

    top_funcs = {stmt.name: stmt for stmt in tree.body if isinstance(stmt, ast.FunctionDef)}
    func_spec_calls: dict[str, list[ast.Call]] = {}
    direct_specs: list[_CollectedOpSpec] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        fn = node.func
        is_spec = (isinstance(fn, ast.Name) and fn.id == "OpConformanceSpec") or (
            isinstance(fn, ast.Attribute) and fn.attr == "OpConformanceSpec"
        )
        if not is_spec or _inside_raises(node):
            continue
        cur: ast.AST | None = node
        enclosing_fn: ast.FunctionDef | None = None
        while cur in parents:
            cur = parents[cur]
            if isinstance(cur, ast.FunctionDef) and cur.name in top_funcs and parents.get(cur) is tree:
                enclosing_fn = cur
                break
        if enclosing_fn is not None:
            func_spec_calls.setdefault(enclosing_fn.name, []).append(node)
        else:
            star_lines = tuple(int(getattr(kw, "lineno", node.lineno)) for kw in node.keywords if kw.arg is None)
            direct_specs.append(
                _CollectedOpSpec(
                    lineno=node.lineno,
                    keywords={kw.arg: kw.value for kw in node.keywords if kw.arg is not None},
                    star_kwargs_lines=star_lines,
                    is_uncalled_helper=False,
                    helper_params=frozenset(),
                )
            )

    resolved: list[_CollectedOpSpec] = list(direct_specs)
    called_funcs: set[str] = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or _inside_raises(node):
            continue
        if not (isinstance(node.func, ast.Name) and node.func.id in func_spec_calls):
            continue
        fn_name = node.func.id
        called_funcs.add(fn_name)
        fn_def = top_funcs[fn_name]
        pos_params = [a.arg for a in fn_def.args.posonlyargs] + [a.arg for a in fn_def.args.args]
        bindings: dict[str, ast.expr] = {}
        if fn_def.args.defaults:
            offset = len(pos_params) - len(fn_def.args.defaults)
            for pname, dval in zip(pos_params[offset:], fn_def.args.defaults):
                bindings[pname] = dval
        for kw_param, kw_def in zip(fn_def.args.kwonlyargs, fn_def.args.kw_defaults):
            if kw_def is not None:
                bindings[kw_param.arg] = kw_def
        for pname, arg_val in zip(pos_params, node.args):
            bindings[pname] = arg_val
        call_star_lines = [int(getattr(kw, "lineno", node.lineno)) for kw in node.keywords if kw.arg is None]
        for kw in node.keywords:
            if kw.arg is not None:
                bindings[kw.arg] = kw.value
        for spec_call in func_spec_calls[fn_name]:
            kws: dict[str, ast.expr] = {}
            spec_star_lines = [
                int(getattr(kw, "lineno", spec_call.lineno)) for kw in spec_call.keywords if kw.arg is None
            ]
            for kw in spec_call.keywords:
                if kw.arg is None:
                    continue
                val = kw.value
                if isinstance(val, ast.Name) and val.id in bindings:
                    val = bindings[val.id]
                kws[kw.arg] = val
            resolved.append(
                _CollectedOpSpec(
                    lineno=node.lineno,
                    keywords=kws,
                    star_kwargs_lines=tuple(call_star_lines + spec_star_lines),
                    is_uncalled_helper=False,
                    helper_params=frozenset(),
                )
            )

    if include_uncalled_helpers:
        for fn_name, spec_calls in func_spec_calls.items():
            if fn_name not in called_funcs:
                fn_def = top_funcs[fn_name]
                param_names = (
                    {a.arg for a in fn_def.args.posonlyargs}
                    | {a.arg for a in fn_def.args.args}
                    | {a.arg for a in fn_def.args.kwonlyargs}
                )
                if fn_def.args.vararg is not None:
                    param_names.add(fn_def.args.vararg.arg)
                if fn_def.args.kwarg is not None:
                    param_names.add(fn_def.args.kwarg.arg)
                helper_params = frozenset(param_names)
                for spec_call in spec_calls:
                    star_lines = tuple(
                        int(getattr(kw, "lineno", spec_call.lineno)) for kw in spec_call.keywords if kw.arg is None
                    )
                    kws = {kw.arg: kw.value for kw in spec_call.keywords if kw.arg is not None}
                    resolved.append(
                        _CollectedOpSpec(
                            lineno=spec_call.lineno,
                            keywords=kws,
                            star_kwargs_lines=star_lines,
                            is_uncalled_helper=True,
                            helper_params=helper_params,
                        )
                    )
    return resolved


def _op_conformance_test_files(root: Path) -> list[Path]:
    """Return all L1 (tests/ops/test_op_conformance_*.py) and L2 (tests/model/*/test_op_conformance*.py) files."""
    files: list[Path] = []
    l1_dir = root / "tests" / "ops"
    if l1_dir.is_dir():
        files.extend(
            p for p in l1_dir.glob("test_op_conformance_*.py") if p.is_file() and "__pycache__" not in p.parts
        )
    l2_dir = root / "tests" / "model"
    if l2_dir.is_dir():
        files.extend(
            p for p in l2_dir.glob("*/test_op_conformance*.py") if p.is_file() and "__pycache__" not in p.parts
        )
    return sorted(set(files))


def _module_expr_bindings(tree: ast.Module) -> dict[str, ast.expr]:
    bindings: dict[str, ast.expr] = {}
    for stmt in tree.body:
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
            bindings[stmt.targets[0].id] = stmt.value
        elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name) and stmt.value is not None:
            bindings[stmt.target.id] = stmt.value
    return bindings


def _find_top_level_binding(tree: ast.Module, name: str) -> tuple[int, ast.expr] | None:
    found: tuple[int, ast.expr] | None = None
    for stmt in tree.body:
        if isinstance(stmt, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in stmt.targets):
            found = (stmt.lineno, stmt.value)
        elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name) and stmt.target.id == name:
            if stmt.value is not None:
                found = (stmt.lineno, stmt.value)
    return found


def _eval_static_float(node: ast.expr, bindings: dict[str, ast.expr], _depth: int = 0) -> float | None:
    if _depth > 8:
        return None
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return float(node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        inner = _eval_static_float(node.operand, bindings, _depth + 1)
        if inner is None:
            return None
        return -inner if isinstance(node.op, ast.USub) else inner
    if isinstance(node, ast.Name) and node.id in bindings:
        return _eval_static_float(bindings[node.id], bindings, _depth + 1)
    return None


def _eval_static_str_expr(node: ast.expr, bindings: dict[str, ast.expr], _depth: int = 0) -> str | None:
    if _depth > 8:
        return None
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.Name) and node.id in bindings:
        return _eval_static_str_expr(bindings[node.id], bindings, _depth + 1)
    return None


def _eval_static_str(node: ast.expr, env: dict[str, Any]) -> str | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.Name) and node.id in env:
        val = env[node.id]
        return val if isinstance(val, str) else None
    if isinstance(node, ast.JoinedStr):
        parts: list[str] = []
        for part in node.values:
            if isinstance(part, ast.Constant) and isinstance(part.value, str):
                parts.append(part.value)
            elif isinstance(part, ast.FormattedValue) and part.conversion == -1 and part.format_spec is None:
                if isinstance(part.value, ast.Name) and part.value.id in env:
                    parts.append(str(env[part.value.id]))
                else:
                    return None
            else:
                return None
        return "".join(parts)
    return None


def _eval_static_iterable(node: ast.expr, *, max_items: int = 2000) -> list[Any] | None:
    if isinstance(node, (ast.Tuple, ast.List, ast.Set)):
        vals: list[Any] = []
        for elt in node.elts:
            if isinstance(elt, ast.Constant) and isinstance(elt.value, (str, int)):
                vals.append(elt.value)
            else:
                return None
        return vals if len(vals) <= max_items else None
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "range"
        and not node.keywords
    ):
        int_args: list[int] = []
        for arg in node.args:
            if isinstance(arg, ast.Constant) and isinstance(arg.value, int) and not isinstance(arg.value, bool):
                int_args.append(arg.value)
            else:
                return None
        if not (1 <= len(int_args) <= 3):
            return None
        rng = range(*int_args)
        return list(rng) if len(rng) <= max_items else None
    return None


def _eval_static_str_collection(
    node: ast.expr, bindings: dict[str, ast.expr], *, max_items: int = 2000, _depth: int = 0
) -> frozenset[str] | None:
    """Safely evaluate static string collections (literals, frozenset/list/tuple, +, |, and simple f-string comps)."""
    if _depth > 8:
        return None
    if isinstance(node, ast.Name) and node.id in bindings:
        return _eval_static_str_collection(bindings[node.id], bindings, max_items=max_items, _depth=_depth + 1)
    if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
        items: list[str] = []
        for elt in node.elts:
            s = _eval_static_str(elt, {})
            if s is None:
                return None
            items.append(s)
        return frozenset(items) if len(items) <= max_items else None
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id in {"frozenset", "set", "list", "tuple"}
        and not node.keywords
    ):
        if len(node.args) == 0:
            return frozenset()
        if len(node.args) == 1:
            return _eval_static_str_collection(node.args[0], bindings, max_items=max_items, _depth=_depth + 1)
        return None
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.BitOr)):
        left = _eval_static_str_collection(node.left, bindings, max_items=max_items, _depth=_depth + 1)
        right = _eval_static_str_collection(node.right, bindings, max_items=max_items, _depth=_depth + 1)
        if left is None or right is None or len(left) + len(right) > max_items:
            return None
        return left | right
    if isinstance(node, (ast.ListComp, ast.SetComp, ast.GeneratorExp)):
        envs: list[dict[str, Any]] = [{}]
        for gen in node.generators:
            if gen.is_async or gen.ifs or not isinstance(gen.target, ast.Name):
                return None
            seq = _eval_static_iterable(gen.iter, max_items=max_items)
            if seq is None:
                return None
            next_envs: list[dict[str, Any]] = []
            for env in envs:
                for val in seq:
                    next_envs.append({**env, gen.target.id: val})
                    if len(next_envs) > max_items:
                        return None
            envs = next_envs
        out_items: list[str] = []
        for env in envs:
            s = _eval_static_str(node.elt, env)
            if s is None:
                return None
            out_items.append(s)
        return frozenset(out_items)
    return None


class _PyFile:
    """Cached parse result for one Python file: text, AST plus lazily derived imports/defs/nodes."""

    __slots__ = (
        "path",
        "rel",
        "text",
        "line_count",
        "tree",
        "_tc_names",
        "_module_stmts",
        "_module_imports",
        "_module_import_ids",
        "_all_imports",
        "_nodes",
        "_defs",
    )

    def __init__(self, path: Path, rel: str, text: str, tree: ast.Module) -> None:
        self.path = path
        self.rel = rel
        self.text = text
        self.line_count = len(text.splitlines())
        self.tree = tree
        self._tc_names: set[str] | None = None
        self._module_stmts: tuple[ast.stmt, ...] | None = None
        self._module_imports: list[ast.Import | ast.ImportFrom] | None = None
        self._module_import_ids: set[int] | None = None
        self._all_imports: list[ast.Import | ast.ImportFrom] | None = None
        self._nodes: tuple[ast.AST, ...] | None = None
        self._defs: tuple[ast.AST, ...] | None = None

    @property
    def tc_names(self) -> set[str]:
        if self._tc_names is None:
            self._tc_names = _type_checking_names(self.tree)
        return self._tc_names

    @property
    def module_stmts(self) -> tuple[ast.stmt, ...]:
        if self._module_stmts is None:
            self._module_stmts = tuple(_iter_module_scope_stmts(self.tree.body, self.tc_names))
        return self._module_stmts

    @property
    def module_imports(self) -> list[ast.Import | ast.ImportFrom]:
        if self._module_imports is None:
            self._module_imports = list(_iter_module_scope_imports(self.tree.body, self.tc_names))
        return self._module_imports

    @property
    def module_import_ids(self) -> set[int]:
        if self._module_import_ids is None:
            self._module_import_ids = {id(node) for node in self.module_imports}
        return self._module_import_ids

    @property
    def all_imports(self) -> list[ast.Import | ast.ImportFrom]:
        if self._all_imports is None:
            self._all_imports = list(_iter_all_non_tc_imports(self.tree.body, self.tc_names))
        return self._all_imports

    @property
    def nodes(self) -> tuple[ast.AST, ...]:
        if self._nodes is None:
            self._nodes = tuple(ast.walk(self.tree))
        return self._nodes

    @property
    def defs(self) -> tuple[ast.AST, ...]:
        if self._defs is None:
            self._defs = tuple(
                node for node in self.nodes if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
            )
        return self._defs


class _RepoIndex:
    """Parse every Python file at most once and reuse its AST, imports, defs, lines and text across all rules."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self._files: dict[Path, _PyFile] = {}
        self._raw_texts: dict[Path, str] = {}
        self._py_under: dict[Path, list[Path]] = {}
        self._module_info: dict[Path, tuple[str, str, bool]] = {}

    def raw_text(self, path: Path) -> str:
        cached = self._raw_texts.get(path)
        if cached is None:
            if path in self._files:
                cached = self._files[path].text
            else:
                cached = path.read_text(encoding="utf-8")
            self._raw_texts[path] = cached
        return cached

    def data(self, path: Path) -> _PyFile:
        cached = self._files.get(path)
        if cached is None:
            text = self.raw_text(path)
            tree = ast.parse(text, filename=str(path))
            try:
                rel = path.relative_to(self.root).as_posix()
            except ValueError:
                rel = path.as_posix()
            cached = _PyFile(path, rel, text, tree)
            self._files[path] = cached
        return cached

    def tree(self, path: Path) -> ast.Module:
        return self.data(path).tree

    def text(self, path: Path) -> str:
        return self.data(path).text

    def line_count(self, path: Path) -> int:
        return self.data(path).line_count

    def iter_nodes(self, path: Path) -> Iterable[ast.AST]:
        return ast.walk(self.data(path).tree)

    def nodes(self, path: Path) -> tuple[ast.AST, ...]:
        return self.data(path).nodes

    def defs(self, path: Path) -> tuple[ast.AST, ...]:
        return self.data(path).defs

    def tc_names(self, path: Path) -> set[str]:
        return self.data(path).tc_names

    def module_stmts(self, path: Path) -> tuple[ast.stmt, ...]:
        return self.data(path).module_stmts

    def module_imports(self, path: Path) -> list[ast.Import | ast.ImportFrom]:
        return self.data(path).module_imports

    def module_import_ids(self, path: Path) -> set[int]:
        return self.data(path).module_import_ids

    def all_imports(self, path: Path) -> list[ast.Import | ast.ImportFrom]:
        return self.data(path).all_imports

    def rel(self, path: Path) -> str:
        try:
            return path.relative_to(self.root).as_posix()
        except ValueError:
            return path.as_posix()

    def py_files_under(self, base: Path) -> list[Path]:
        cached = self._py_under.get(base)
        if cached is None:
            cached = _py_files_under(base)
            self._py_under[base] = cached
        return cached

    def module_info(self, path: Path) -> tuple[str, str, bool]:
        info = self._module_info.get(path)
        if info is None:
            info = _module_info(path, self.root)
            self._module_info[path] = info
        return info
