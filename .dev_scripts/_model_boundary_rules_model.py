"""Model-level boundary rules R5-R10, R13, R15 and new-model diff guard (single-pass indexed)."""

import ast
import importlib.util
import subprocess
from fnmatch import fnmatchcase
from pathlib import Path

from _model_boundary_constants import (
    _CORE_DEEP1_BASEMODEL_PATHS,
    _CORE_DEEP1_EXCLUDED_FILES,
    _CORE_DEEP1_FORBIDDEN_BASEMODEL_HF_PROXIES,
    _CORE_DEEP1_FORBIDDEN_OWNER_ATTRS,
    _CORE_DEEP1_FORBIDDEN_PRIVATE_HOOKS,
    _CORE_DEEP2_FORBIDDEN_MOE_FFN_SYMBOLS,
    _CORE_DEEP2_MOE_FFN_PATHS,
    _CORE_TEST_FAMILY_BAN_PREFIXES,
    _D15_TESTING_SHIMS,
    _DELETED_LEGACY_SYMBOLS,
    _DELETED_LEGACY_TOP_PACKAGES,
    _FORBIDDEN_CORE_HF_ATTRS,
    _FORBIDDEN_SC_FIELDS,
    _FROZEN_MODEL_FAMILY_CONFIG_EXPORTS,
    _FROZEN_MODEL_SHIM_FILES,
    _HF_FORBIDDEN_IMPORT_ROOTS,
    _MODEL_NON_SHIM_ROOT_FILES,
    _MODULE_RANK3_DIRS,
    _NEW_MODEL_DIFF_ALLOWED_CORE_FILES,
    _NEW_MODEL_DIFF_CORE_PREFIXES,
    _R9_ALLOWED_EXTERNAL_IMPORT_PREFIXES,
    _R9_ALLOWED_RANKS,
    _R9_ALLOWED_SHARED_SYMBOLS,
    _R9_ALLOWED_STRING_LITERAL_EXEMPTIONS,
    _R15_COMPAT_EXEMPT_FILES,
    _R15_TEST_DIRS,
    _README_BUDGETS,
    _SINGLE_MODEL_TOKENS,
)
from _model_boundary_index import (
    _d15_testing_shim_reasons,
    _import_targets,
    _in_module_tree,
    _is_legacy_shim_file_rel,
    _is_legacy_shim_target,
    _pure_reexport_shim_reasons,
    _rank_check_targets,
    _RepoIndex,
    rank_of_module,
    resolve_subpath_rank,
)


def _is_forbidden_hf_attr(attr: str) -> bool:
    return attr in _FORBIDDEN_CORE_HF_ATTRS or attr.startswith("_async_hf")


def check_r5_base_purity(root: Path, repo: _RepoIndex | None = None) -> list[str]:
    index = repo or _RepoIndex(root)
    out: list[str] = []
    core_rel = "xtuner/v1/model/core/base.py"
    core_path = root / core_rel
    if core_path.is_file():
        _, pkg, _ = index.module_info(core_path)
        for node in index.iter_nodes(core_path):
            if not isinstance(node, (ast.Import, ast.ImportFrom)):
                continue
            for imp_target in _import_targets(node, pkg):
                if (
                    _in_module_tree(imp_target, "xtuner.v1.model.hf")
                    or _in_module_tree(imp_target, "xtuner.v1.model_hf")
                    or imp_target.split(".")[0] in _HF_FORBIDDEN_IMPORT_ROOTS
                ):
                    out.append(
                        f"R5: {core_rel}:{node.lineno}: model/core/base.py must not import {imp_target} (HF isolation)"
                    )
                    break
        for cls in index.tree(core_path).body:
            if not isinstance(cls, ast.ClassDef) or cls.name != "BaseModel":
                continue
            for stmt in cls.body:
                if isinstance(stmt, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
                    targets = stmt.targets if isinstance(stmt, ast.Assign) else [stmt.target]
                    for target in targets:
                        if isinstance(target, ast.Name) and _is_forbidden_hf_attr(target.id):
                            out.append(
                                f"R5: {core_rel}:{stmt.lineno}: BaseModel must not declare HF class attribute {target.id}"
                            )
                if not isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    continue
                for node in ast.walk(stmt):
                    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "setattr":
                        if (
                            len(node.args) >= 2
                            and isinstance(node.args[0], ast.Name)
                            and node.args[0].id == "self"
                            and isinstance(node.args[1], ast.Constant)
                            and isinstance(node.args[1].value, str)
                            and _is_forbidden_hf_attr(node.args[1].value)
                        ):
                            out.append(
                                f"R5: {core_rel}:{node.lineno}: BaseModel.{stmt.name} must not set HF attr "
                                f"self.{node.args[1].value}"
                            )
                    elif isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
                        assign_targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                        for target in assign_targets:
                            for sub_t in ast.walk(target):
                                if (
                                    isinstance(sub_t, ast.Attribute)
                                    and isinstance(sub_t.value, ast.Name)
                                    and sub_t.value.id == "self"
                                    and _is_forbidden_hf_attr(sub_t.attr)
                                ):
                                    out.append(
                                        f"R5: {core_rel}:{sub_t.lineno}: BaseModel.{stmt.name} must not assign HF attr "
                                        f"self.{sub_t.attr}"
                                    )
                                elif (
                                    isinstance(sub_t, ast.Subscript)
                                    and isinstance(sub_t.value, ast.Attribute)
                                    and sub_t.value.attr == "__dict__"
                                    and isinstance(sub_t.value.value, ast.Name)
                                    and sub_t.value.value.id == "self"
                                    and isinstance(sub_t.slice, ast.Constant)
                                    and isinstance(sub_t.slice.value, str)
                                    and _is_forbidden_hf_attr(sub_t.slice.value)
                                ):
                                    out.append(
                                        f"R5: {core_rel}:{sub_t.lineno}: BaseModel.{stmt.name} must not assign HF attr "
                                        f"self.__dict__[{sub_t.slice.value!r}]"
                                    )
    legacy_rel = "xtuner/v1/model/base.py"
    legacy_path = root / legacy_rel
    if legacy_path.is_file():
        for lineno, desc in _pure_reexport_shim_reasons(index.tree(legacy_path)):
            out.append(f"R5: {legacy_rel}:{lineno}: legacy shim forbids {desc}")
    return sorted(set(out))


def check_r6_deleted_legacy_symbols(root: Path, repo: _RepoIndex | None = None) -> list[str]:
    index = repo or _RepoIndex(root)
    out: list[str] = []
    files = [p for base in ("xtuner", "tests") for p in index.py_files_under(root / base)]
    markers = (*_DELETED_LEGACY_SYMBOLS, "execute", "run_domino", "MoEFFN")
    for path in sorted(files):
        if not any(marker in index.raw_text(path) for marker in markers):
            continue
        rel = index.rel(path)
        for node in index.iter_nodes(path):
            if isinstance(node, ast.Name) and node.id in _DELETED_LEGACY_SYMBOLS:
                out.append(f"R6: {rel}:{node.lineno}: reference to deleted symbol {node.id}")
            elif isinstance(node, ast.Attribute) and node.attr in _DELETED_LEGACY_SYMBOLS:
                out.append(f"R6: {rel}:{node.lineno}: attribute reference to deleted symbol {node.attr}")
            elif isinstance(node, ast.Attribute) and node.attr in {"execute", "run_domino"}:
                base_expr = ast.unparse(node.value)
                if base_expr == "MoEFFN" or base_expr.endswith(".mlp"):
                    out.append(f"R6: {rel}:{node.lineno}: deleted MoEFFN API reference {ast.unparse(node)}")
            elif isinstance(node, (ast.Import, ast.ImportFrom)):
                for alias in node.names:
                    tail = alias.name.rsplit(".", 1)[-1]
                    if tail in _DELETED_LEGACY_SYMBOLS:
                        out.append(f"R6: {rel}:{node.lineno}: import of deleted symbol {alias.name}")
            elif (
                isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
                and node.name in _DELETED_LEGACY_SYMBOLS
            ):
                out.append(f"R6: {rel}:{node.lineno}: definition of deleted symbol {node.name}")
    return sorted(out)


def check_r7_sequence_context_hygiene(root: Path, repo: _RepoIndex | None = None) -> list[str]:
    index = repo or _RepoIndex(root)
    out: list[str] = []
    sc_path = root / "xtuner" / "v1" / "data_proto" / "sequence_context.py"
    if sc_path.is_file():
        rel = index.rel(sc_path)
        for node in index.tree(sc_path).body:
            if not isinstance(node, ast.ClassDef) or node.name != "SequenceContext":
                continue
            for dec in node.decorator_list:
                target = dec.func if isinstance(dec, ast.Call) else dec
                dname = (
                    target.id
                    if isinstance(target, ast.Name)
                    else target.attr
                    if isinstance(target, ast.Attribute)
                    else ""
                )
                if dname == "dataclass":
                    out.append(f"R7: {rel}:{node.lineno}: SequenceContext must not be decorated with @dataclass")
            for stmt in node.body:
                if isinstance(stmt, (ast.Assign, ast.AnnAssign)):
                    targets = stmt.targets if isinstance(stmt, ast.Assign) else [stmt.target]
                    for t in targets:
                        if isinstance(t, ast.Name):
                            if t.id == "__slots__":
                                out.append(f"R7: {rel}:{stmt.lineno}: SequenceContext must not define __slots__")
                            elif t.id in _FORBIDDEN_SC_FIELDS:
                                out.append(f"R7: {rel}:{stmt.lineno}: forbidden field {t.id} on SequenceContext")
                if isinstance(stmt, ast.FunctionDef) and stmt.name == "__init__":
                    args = list(stmt.args.posonlyargs) + list(stmt.args.args) + list(stmt.args.kwonlyargs)
                    for arg in args:
                        if arg.arg in _FORBIDDEN_SC_FIELDS:
                            out.append(
                                f"R7: {rel}:{stmt.lineno}: forbidden __init__ param {arg.arg} on SequenceContext"
                            )
    sp_path = root / "xtuner" / "v1" / "train" / "sp_batch_broadcast.py"
    if sp_path.is_file():
        rel = index.rel(sp_path)
        for ast_node in index.iter_nodes(sp_path):
            if (
                isinstance(ast_node, ast.Call)
                and isinstance(ast_node.func, ast.Attribute)
                and ast_node.func.attr == "__new__"
                and isinstance(ast_node.func.value, ast.Name)
                and ast_node.func.value.id == "SequenceContext"
            ):
                out.append(f"R7: {rel}:{ast_node.lineno}: bare SequenceContext.__new__ call (use from_broadcast_dict)")
    return sorted(out)


def check_r8_compile_resolver_no_class_mutation(root: Path, repo: _RepoIndex | None = None) -> list[str]:
    index = repo or _RepoIndex(root)
    path = root / "xtuner" / "v1" / "model" / "core" / "runtime_compile.py"
    if not path.is_file():
        return []
    rel = index.rel(path)
    nodes = list(index.iter_nodes(path))
    class_names = {n.name for n in nodes if isinstance(n, ast.ClassDef)} | {"cls"}
    out: list[str] = []
    for node in nodes:
        if not (
            isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "setattr" and node.args
        ):
            continue
        arg0 = node.args[0]
        is_class_target = (
            (isinstance(arg0, ast.Name) and arg0.id in class_names)
            or (isinstance(arg0, ast.Call) and isinstance(arg0.func, ast.Name) and arg0.func.id == "type")
            or (isinstance(arg0, ast.Attribute) and arg0.attr == "__class__")
        )
        if is_class_target:
            out.append(f"R8: {rel}:{node.lineno}: class-level setattr(cls, ...) mutation")
    return sorted(out)


def _compare_string_consts(node: ast.Compare) -> list[str]:
    consts: list[str] = []
    for expr in (node.left, *node.comparators):
        if isinstance(expr, ast.Constant) and isinstance(expr.value, str):
            consts.append(expr.value)
        elif isinstance(expr, (ast.Tuple, ast.Set, ast.List)):
            for elt in expr.elts:
                if isinstance(elt, ast.Constant) and isinstance(elt.value, str):
                    consts.append(elt.value)
    return consts


def check_r9_no_model_branching_in_core_infra(root: Path, repo: _RepoIndex | None = None) -> list[str]:
    index = repo or _RepoIndex(root)
    import_tokens = _SINGLE_MODEL_TOKENS
    # "intern" 是英文词前缀（如 internal），字符串比较中展开为具体家族前缀以免误伤普通英文单词。
    compare_tokens = tuple(t for t in _SINGLE_MODEL_TOKENS if t != "intern") + (
        "intern_s1",
        "interns1",
        "internvl",
    )
    allowed_shared_lower = frozenset(sym.lower() for sym in _R9_ALLOWED_SHARED_SYMBOLS)
    scan_paths: list[Path] = [
        p
        for p in index.py_files_under(root / "xtuner" / "v1")
        if resolve_subpath_rank(index.rel(p)) in _R9_ALLOWED_RANKS
    ]
    scan_paths.extend(index.py_files_under(root / "xtuner" / "_testing"))
    out: list[str] = []
    for path in sorted(set(scan_paths)):
        rel = index.rel(path)
        if rel in _D15_TESTING_SHIMS:
            # D15 外部兼容垫片必须保持纯 re-export 结构且目标模块锁定在允许前缀内，否则立即报红并失去豁免。
            shim_reasons = _d15_testing_shim_reasons(index.tree(path), _D15_TESTING_SHIMS[rel])
            if not shim_reasons:
                continue
            for lineno, desc in shim_reasons:
                out.append(f"R9: {rel}:{lineno}: D15 testing shim forbids {desc}")
        _, pkg, _ = index.module_info(path)
        for node in index.all_imports(path):
            rank_hit = next((t for t in _rank_check_targets(node, pkg) if rank_of_module(t) == 7), None)
            if rank_hit is not None:
                out.append(f"R9: {rel}:{node.lineno}: core infra imports concrete model family {rank_hit!r}")
                continue
            for target in _import_targets(node, pkg):
                if any(_in_module_tree(target, p) for p in _R9_ALLOWED_EXTERNAL_IMPORT_PREFIXES):
                    continue
                segs = target.lower().split(".")
                bad_segs = [seg for seg in segs if any(seg.startswith(tok) for tok in import_tokens)]
                if bad_segs:
                    # 仅对 xtuner.v1.module 命名空间内的共享算法符号（如 KimiDeltaAttention）精准放行。
                    if _in_module_tree(target, "xtuner.v1.module") and all(
                        seg in allowed_shared_lower for seg in bad_segs
                    ):
                        continue
                    out.append(f"R9: {rel}:{node.lineno}: core infra imports concrete model family {target!r}")
                    break
        for ast_node in index.iter_nodes(path):
            consts: list[str] = []
            lineno = getattr(ast_node, "lineno", 1)
            if isinstance(ast_node, ast.Compare):
                consts = _compare_string_consts(ast_node)
            elif isinstance(ast_node, ast.MatchValue) and isinstance(ast_node.value, ast.Constant):
                if isinstance(ast_node.value.value, str):
                    consts = [ast_node.value.value]
            elif (
                isinstance(ast_node, ast.Call)
                and isinstance(ast_node.func, ast.Attribute)
                and ast_node.func.attr in {"startswith", "endswith"}
                and ast_node.args
            ):
                arg0 = ast_node.args[0]
                if isinstance(arg0, ast.Constant) and isinstance(arg0.value, str):
                    consts = [arg0.value]
                elif isinstance(arg0, (ast.Tuple, ast.List)):
                    consts = [
                        elt.value for elt in arg0.elts if isinstance(elt, ast.Constant) and isinstance(elt.value, str)
                    ]
            for val in consts:
                if (rel, val) in _R9_ALLOWED_STRING_LITERAL_EXEMPTIONS:
                    continue
                norm_val = val.lower().replace("-", "_")
                if any(tok in norm_val for tok in compare_tokens):
                    out.append(f"R9: {rel}:{lineno}: model-name string comparison {val!r} in core infra")
                    break
    return sorted(set(out))


def check_r10_model_readme_budget(root: Path, repo: _RepoIndex | None = None) -> list[str]:
    _ = repo
    out: list[str] = []
    for rel, max_lines, max_chars in _README_BUDGETS:
        path = root / rel
        if not path.is_file():
            continue
        text = path.read_text(encoding="utf-8")
        count = len(text.splitlines())
        if count > max_lines:
            out.append(f"R10: {rel}:1: README has {count} lines (budget <= {max_lines})")
        chars = len(text)
        if chars > max_chars:
            out.append(f"R10: {rel}:1: README has {chars} chars (budget <= {max_chars})")
    return sorted(out)


def _is_cross_package_reexport_shim(path: Path, tree: ast.Module, index: _RepoIndex) -> bool:
    if _pure_reexport_shim_reasons(tree):
        return False
    _, pkg, _ = index.module_info(path)
    imports = [node for node in tree.body if isinstance(node, ast.ImportFrom)]
    if not imports:
        return False
    for node in imports:
        for target in _import_targets(node, pkg):
            if target == pkg or target.startswith(pkg + "."):
                return False
    return True


def check_r13_flattened_model_hygiene(root: Path, repo: _RepoIndex | None = None) -> list[str]:
    index = repo or _RepoIndex(root)
    out: list[str] = []
    model_root = root / "xtuner" / "v1" / "model"
    for cat in ("dense", "moe", "compose"):
        for path in index.py_files_under(model_root / cat):
            for lineno, desc in _pure_reexport_shim_reasons(index.tree(path)):
                out.append(f"R13: {index.rel(path)}:{lineno}: model/{cat}/ shim-only tree forbids {desc}")
    for sub in ("ops", "module", "model/hf"):
        for path in index.py_files_under(root / "xtuner" / "v1" / sub):
            if _is_cross_package_reexport_shim(path, index.tree(path), index):
                out.append(
                    f"R13: {index.rel(path)}:1: pure cross-package re-export shim module forbidden under {sub}/"
                )
    mod_root = root / "xtuner" / "v1" / "module"
    if mod_root.is_dir():
        for d in sorted(p for p in mod_root.rglob("*") if p.is_dir()):
            rel_parts = d.relative_to(mod_root).parts
            if "__pycache__" in rel_parts or any(part.startswith(".") for part in rel_parts):
                continue
            # Rank-3 核心组件目录禁止二级子包（如 decoder_layer/<model>/），且 module/ 顶层禁止单模型私有目录
            if (len(rel_parts) >= 2 and rel_parts[0] in _MODULE_RANK3_DIRS) or any(
                tok in rel_parts[0].lower() for tok in _SINGLE_MODEL_TOKENS
            ):
                out.append(
                    f"R13: {index.rel(d)}:1: model-private subdirectory {'/'.join(rel_parts)!r} forbidden in module/"
                )
    return sorted(set(out))


def _check_r15_frozen_model_shims(root: Path, index: _RepoIndex | None = None) -> list[str]:
    idx = index or _RepoIndex(root)
    out: list[str] = []
    v1_root = root / "xtuner" / "v1"
    for deleted in sorted(_DELETED_LEGACY_TOP_PACKAGES):
        legacy_dir = v1_root / deleted
        legacy_file = v1_root / f"{deleted}.py"
        if legacy_dir.is_dir() or legacy_file.is_file():
            rel = idx.rel(legacy_dir if legacy_dir.is_dir() else legacy_file)
            out.append(
                f"R15: {rel}:1: deleted legacy 7-package entry {deleted!r} must not be recreated (use 3-package layout)"
            )
    model_root = v1_root / "model"
    if not model_root.is_dir():
        return out
    for path in idx.py_files_under(model_root):
        rel = idx.rel(path)
        if rel in _FROZEN_MODEL_SHIM_FILES:
            continue
        rel_parts = path.relative_to(model_root).parts
        is_root_module = len(rel_parts) == 1 and rel_parts[0] not in _MODEL_NON_SHIM_ROOT_FILES
        in_frozen_cat_tree = len(rel_parts) >= 2 and rel_parts[0] in ("dense", "moe", "compose", "utils")
        if _is_legacy_shim_file_rel(rel) or is_root_module or in_frozen_cat_tree:
            out.append(
                f"R15: {rel}:1: unapproved model shim/module file (only the 7 frozen model/ shim files and registry.py may remain)"
            )
    return out


def check_r15_no_internal_legacy_shim_imports(root: Path, repo: _RepoIndex | None = None) -> list[str]:
    index = repo or _RepoIndex(root)
    out: list[str] = _check_r15_frozen_model_shims(root, index)
    scan_files: list[Path] = []
    scan_files.extend(index.py_files_under(root / "xtuner" / "v1"))
    scan_files.extend(index.py_files_under(root / "xtuner" / "_testing"))
    for sub in _R15_TEST_DIRS:
        scan_files.extend(index.py_files_under(root / sub))
    for path in sorted(set(scan_files)):
        rel = index.rel(path)
        if rel.startswith("xtuner/v1/") and _is_legacy_shim_file_rel(rel):
            continue
        _, pkg, _ = index.module_info(path)
        if rel.startswith(_CORE_TEST_FAMILY_BAN_PREFIXES):
            for node in index.all_imports(path):
                fam_hit = next((t for t in _import_targets(node, pkg) if rank_of_module(t) == 7), None)
                if fam_hit is not None:
                    out.append(
                        f"R15: {rel}:{node.lineno}: core mechanism tests must not import Rank-7 model family "
                        f"{fam_hit!r} (use xtuner.v1.model.core or move family assertions to tests/model/<family>/)"
                    )
        if rel in _R15_COMPAT_EXEMPT_FILES:
            continue
        for node in index.all_imports(path):
            bad = next((t for t in _import_targets(node, pkg) if _is_legacy_shim_target(t)), None)
            if bad is not None:
                out.append(
                    f"R15: {rel}:{node.lineno}: non-shim internal module imports legacy shim/deleted path {bad!r} "
                    "(use canonical 3-package path)"
                )
            if isinstance(node, ast.ImportFrom):
                try:
                    base = (
                        importlib.util.resolve_name("." * node.level + (node.module or ""), pkg)
                        if node.level
                        else (node.module or "")
                    )
                except ValueError:
                    base = node.module or ""
                fam_cfg = next((a.name for a in node.names if a.name in _FROZEN_MODEL_FAMILY_CONFIG_EXPORTS), None)
                if base == "xtuner.v1.model" and fam_cfg is not None:
                    out.append(
                        f"R15: {rel}:{node.lineno}: imports concrete family config {fam_cfg!r} from frozen top-level "
                        "xtuner.v1.model shim (use canonical xtuner.v1.model.<family>)"
                    )
    return sorted(set(out))


def _annotation_contains_callable(annotation: ast.expr | None) -> bool:
    if annotation is None:
        return False
    return any(
        (isinstance(sub, ast.Name) and sub.id == "Callable")
        or (isinstance(sub, ast.Attribute) and sub.attr == "Callable")
        for sub in ast.walk(annotation)
    )


def _iter_fn_args(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> list[ast.arg]:
    args = list(fn.args.posonlyargs) + list(fn.args.args) + list(fn.args.kwonlyargs)
    if fn.args.vararg is not None:
        args.append(fn.args.vararg)
    if fn.args.kwarg is not None:
        args.append(fn.args.kwarg)
    return args


def _iter_assigned_targets(stmt: ast.stmt) -> list[ast.expr]:
    if isinstance(stmt, ast.Assign):
        return list(stmt.targets)
    if isinstance(stmt, (ast.AnnAssign, ast.AugAssign)):
        return [stmt.target]
    return []


def check_core_deep1_zero_backpointer_and_base_proxies(root: Path, repo: _RepoIndex | None = None) -> list[str]:
    """Enforce CORE-DEEP-1: zero self._model/self.model back-pointers & private hook callbacks in deep modules,
    and zero deleted HF passthrough proxies on BaseModel."""
    index = repo or _RepoIndex(root)
    out: list[str] = []

    def _forbidden_owner_or_hf(name: str) -> bool:
        return name in _CORE_DEEP1_FORBIDDEN_OWNER_ATTRS or _is_forbidden_hf_attr(name)

    core_dir = root / "xtuner" / "v1" / "model" / "core"
    deep_rels = [
        index.rel(p)
        for p in index.py_files_under(core_dir)
        if p.parent == core_dir and p.name not in _CORE_DEEP1_EXCLUDED_FILES
    ]
    for rel in deep_rels:
        path = root / rel
        tree = index.tree(path)
        for cls in tree.body:
            if not isinstance(cls, ast.ClassDef):
                continue
            for member in cls.body:
                if isinstance(member, (ast.AnnAssign, ast.Assign)):
                    for target in _iter_assigned_targets(member):
                        if isinstance(target, ast.Name) and target.id in _CORE_DEEP1_FORBIDDEN_OWNER_ATTRS:
                            out.append(
                                f"CORE-DEEP-1: {rel}:{member.lineno}: forbidden back-pointer field "
                                f"{target.id!r} on {cls.name}"
                            )
            # ast.walk 覆盖类方法/嵌套函数与类体语句，封堵元组解包、setattr、object.__setattr__、self.__dict__ 绕过。
            for sub in ast.walk(cls):
                if isinstance(sub, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
                    for target in _iter_assigned_targets(sub):
                        for t in ast.walk(target):
                            if (
                                isinstance(t, ast.Attribute)
                                and isinstance(t.value, ast.Name)
                                and t.value.id == "self"
                                and _forbidden_owner_or_hf(t.attr)
                            ):
                                out.append(
                                    f"CORE-DEEP-1: {rel}:{sub.lineno}: forbidden back-pointer/HF assignment "
                                    f"self.{t.attr} in {cls.name}"
                                )
                            elif (
                                isinstance(t, ast.Subscript)
                                and isinstance(t.value, ast.Attribute)
                                and t.value.attr == "__dict__"
                                and isinstance(t.value.value, ast.Name)
                                and t.value.value.id == "self"
                                and isinstance(t.slice, ast.Constant)
                                and isinstance(t.slice.value, str)
                                and _forbidden_owner_or_hf(t.slice.value)
                            ):
                                out.append(
                                    f"CORE-DEEP-1: {rel}:{sub.lineno}: forbidden back-pointer/HF assignment "
                                    f"self.{t.slice.value} via self.__dict__[{t.slice.value!r}] in {cls.name}"
                                )
                elif isinstance(sub, ast.Call) and len(sub.args) >= 2:
                    is_setattr = isinstance(sub.func, ast.Name) and sub.func.id == "setattr"
                    is_obj_setattr = (
                        isinstance(sub.func, ast.Attribute)
                        and sub.func.attr == "__setattr__"
                        and isinstance(sub.func.value, ast.Name)
                        and sub.func.value.id == "object"
                    )
                    is_self_setattr = (
                        isinstance(sub.func, ast.Attribute)
                        and sub.func.attr == "__setattr__"
                        and isinstance(sub.func.value, ast.Name)
                        and sub.func.value.id == "self"
                    )
                    # setattr/object.__setattr__ 的第 2 个实参是属性名；self.__setattr__(name, val) 的第 1 个实参才是属性名
                    if (
                        (is_setattr or is_obj_setattr)
                        and isinstance(sub.args[0], ast.Name)
                        and sub.args[0].id == "self"
                    ):
                        attr_node: ast.expr | None = sub.args[1]
                    elif is_self_setattr:
                        attr_node = sub.args[0]
                    else:
                        attr_node = None
                    if (
                        attr_node is not None
                        and isinstance(attr_node, ast.Constant)
                        and isinstance(attr_node.value, str)
                        and _forbidden_owner_or_hf(attr_node.value)
                    ):
                        out.append(
                            f"CORE-DEEP-1: {rel}:{sub.lineno}: forbidden dynamic back-pointer/HF assignment "
                            f"self.{attr_node.value} in {cls.name}"
                        )
        for node in index.iter_nodes(path):
            if isinstance(node, ast.Attribute) and node.attr in _CORE_DEEP1_FORBIDDEN_PRIVATE_HOOKS:
                out.append(f"CORE-DEEP-1: {rel}:{node.lineno}: forbidden private model hook callback '.{node.attr}'")

    for rel in _CORE_DEEP1_BASEMODEL_PATHS:
        path = root / rel
        if not path.is_file():
            continue
        for cls in index.tree(path).body:
            if not isinstance(cls, ast.ClassDef) or cls.name != "BaseModel":
                continue
            for stmt in cls.body:
                if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    if stmt.name in _CORE_DEEP1_FORBIDDEN_BASEMODEL_HF_PROXIES:
                        out.append(
                            f"CORE-DEEP-1: {rel}:{stmt.lineno}: forbidden HF proxy method/property "
                            f"{stmt.name!r} on BaseModel"
                        )
                elif isinstance(stmt, (ast.Assign, ast.AnnAssign)):
                    for target in _iter_assigned_targets(stmt):
                        if isinstance(target, ast.Name) and target.id in _CORE_DEEP1_FORBIDDEN_BASEMODEL_HF_PROXIES:
                            out.append(
                                f"CORE-DEEP-1: {rel}:{stmt.lineno}: forbidden HF proxy attribute "
                                f"{target.id!r} on BaseModel"
                            )
    return sorted(set(out))


def check_core_deep2_moe_ffn_purity(root: Path, repo: _RepoIndex | None = None) -> list[str]:
    """Enforce CORE-DEEP-2: moe_ffn.py stays pure L3 with zero callback inversion or Domino glue."""
    index = repo or _RepoIndex(root)
    out: list[str] = []
    for rel in _CORE_DEEP2_MOE_FFN_PATHS:
        path = root / rel
        if not path.is_file():
            continue
        for node in index.iter_nodes(path):
            if (
                isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
                and node.name in _CORE_DEEP2_FORBIDDEN_MOE_FFN_SYMBOLS
            ):
                out.append(f"CORE-DEEP-2: {rel}:{node.lineno}: forbidden definition {node.name!r} in moe_ffn.py")
            elif isinstance(node, ast.arg) and node.arg in _CORE_DEEP2_FORBIDDEN_MOE_FFN_SYMBOLS:
                out.append(f"CORE-DEEP-2: {rel}:{node.lineno}: forbidden parameter {node.arg!r} in moe_ffn.py")
            elif isinstance(node, ast.Name) and node.id in _CORE_DEEP2_FORBIDDEN_MOE_FFN_SYMBOLS:
                out.append(f"CORE-DEEP-2: {rel}:{node.lineno}: forbidden symbol {node.id!r} in moe_ffn.py")
            elif isinstance(node, ast.Attribute) and node.attr in _CORE_DEEP2_FORBIDDEN_MOE_FFN_SYMBOLS:
                out.append(f"CORE-DEEP-2: {rel}:{node.lineno}: forbidden attribute {node.attr!r} in moe_ffn.py")
            elif isinstance(node, (ast.Import, ast.ImportFrom)):
                for alias in node.names:
                    tail = alias.name.rsplit(".", 1)[-1]
                    if tail in _CORE_DEEP2_FORBIDDEN_MOE_FFN_SYMBOLS or (
                        alias.asname in _CORE_DEEP2_FORBIDDEN_MOE_FFN_SYMBOLS
                    ):
                        out.append(f"CORE-DEEP-2: {rel}:{node.lineno}: forbidden import {alias.name!r} in moe_ffn.py")

        tree = index.tree(path)
        for stmt in tree.body:
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                for arg in _iter_fn_args(stmt):
                    if _annotation_contains_callable(arg.annotation):
                        out.append(
                            f"CORE-DEEP-2: {rel}:{stmt.lineno}: Callable callback param {arg.arg!r} forbidden on {stmt.name}"
                        )
            elif isinstance(stmt, ast.ClassDef) and stmt.name == "MoEFFN":
                for member in stmt.body:
                    if not isinstance(member, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        continue
                    for arg in _iter_fn_args(member):
                        if _annotation_contains_callable(arg.annotation):
                            out.append(
                                f"CORE-DEEP-2: {rel}:{member.lineno}: Callable callback param {arg.arg!r} "
                                f"forbidden on MoEFFN.{member.name}"
                            )
                        elif arg.arg.endswith("_fn") or arg.arg.endswith("_callback") or "hook" in arg.arg:
                            out.append(
                                f"CORE-DEEP-2: {rel}:{member.lineno}: callback param name {arg.arg!r} "
                                f"(*_fn/*_callback/*hook*) forbidden on MoEFFN.{member.name}"
                            )
    return sorted(set(out))


def check_new_model_diff(root: Path, base_ref: str, repo: _RepoIndex | None = None) -> list[str]:
    _ = repo
    try:
        mb_proc = subprocess.run(
            ["git", "-C", str(root), "merge-base", base_ref, "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        )
        mb = mb_proc.stdout.strip()
        diff_proc = subprocess.run(
            ["git", "-C", str(root), "diff", "--no-renames", "--name-only", "-z", mb],
            capture_output=True,
            text=True,
            check=True,
        )
        untracked_proc = subprocess.run(
            ["git", "-C", str(root), "ls-files", "--others", "--exclude-standard", "-z"],
            capture_output=True,
            text=True,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError) as exc:
        return [f"NEW-MODEL-DIFF: .:1: failed to run git merge-base/diff against {base_ref!r} and HEAD: {exc}"]
    # --no-renames + -z 同时报告删除的源路径与新增目标路径，且不按换行/引号转义路径名，封死 git mv 移出核心区逃逸
    changed_paths = sorted({p for raw in (diff_proc.stdout, untracked_proc.stdout) for p in raw.split("\0") if p})
    out: list[str] = []
    for rel in changed_paths:
        if rel in _NEW_MODEL_DIFF_ALLOWED_CORE_FILES:
            continue
        if any(
            fnmatchcase(rel, prefix) if "*" in prefix else rel.startswith(prefix)
            for prefix in _NEW_MODEL_DIFF_CORE_PREFIXES
        ):
            out.append(
                f"NEW-MODEL-DIFF: {rel}:1: modification inside read-only core zone requires explicit human approval"
            )
    return sorted(set(out))
