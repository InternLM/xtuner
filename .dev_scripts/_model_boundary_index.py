"""Single-pass repository AST/text index and shared path/import helpers for boundary rules."""

import ast
import importlib.util
from collections.abc import Iterable
from pathlib import Path

from _model_boundary_constants import _LEGACY_SHIM_MODEL_MODULES, _LEGACY_SHIM_PKG_PREFIXES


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


def _is_legacy_shim_file_rel(rel: str) -> bool:
    """True for files located at the explicit external compatibility shim locations."""
    if any(rel.startswith(f"xtuner/v1/ops/{pkg}/") for pkg in ("comm", "tensor_parallel")):
        return True
    if any(
        rel.startswith(f"xtuner/v1/module/{pkg}/")
        for pkg in ("linear", "grouped_linear", "rms_norm", "dispatcher", "decoder_layer")
    ):
        return True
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
