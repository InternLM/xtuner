"""Pillar boundary rules R11, R12 and R14 (single-pass indexed AST checks)."""

import ast
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from _model_boundary_constants import (
    _FORBIDDEN_CORE_HF_ATTRS,
    _FROZEN_MODEL_EXPORTS,
    _HF_FORBIDDEN_IMPORT_ROOTS,
    _INIT_PACKAGES,
    _MIXED_DENSE_MOE_FAMILIES,
    _MODEL_NON_FAMILY_DIRS,
    _MOE_MODEL_FAMILIES,
    _R11_PURE_RANKS,
    _R14_CORE_FILES,
    _STRING_REF_RE,
    _UNWAIVABLE_GATES,
    APPROVED_D_WAIVERS,
    APPROVED_M1_EXEMPT_KEYS,
    APPROVED_M2_BOUNDS,
    APPROVED_OP_TOLERANCE_BOUNDS,
    DEFAULT_OP_TOLERANCE_BOUNDS,
    FORBIDDEN_OP_SPEC_ESCAPE_KWARGS,
    FORBIDDEN_SPEC_ESCAPE_KWARGS,
)
from _model_boundary_index import (
    _collect_op_conformance_specs,
    _eval_static_float,
    _eval_static_str_collection,
    _eval_static_str_expr,
    _find_top_level_binding,
    _import_targets,
    _in_module_tree,
    _iter_eager_calls,
    _iter_module_level_stmts,
    _module_expr_bindings,
    _op_conformance_test_files,
    _rank_check_targets,
    _RepoIndex,
    rank_of_module,
    resolve_subpath_rank,
)


def _is_forbidden_hf_attr(attr: str) -> bool:
    return attr in _FORBIDDEN_CORE_HF_ATTRS or attr.startswith("_async_hf")


def check_r11_core_external_isolation(root: Path, repo: _RepoIndex | None = None) -> list[str]:
    index = repo or _RepoIndex(root)
    out: list[str] = []
    v1_root = root / "xtuner" / "v1"
    for path in index.py_files_under(v1_root):
        rel = index.rel(path)
        if resolve_subpath_rank(rel) not in _R11_PURE_RANKS:
            continue
        _, pkg, _ = index.module_info(path)
        # 模块顶层、函数体乃至 TYPE_CHECKING 分支均禁止引入 transformers / safetensors / huggingface_hub / model.hf
        for node in index.iter_nodes(path):
            if not isinstance(node, (ast.Import, ast.ImportFrom)):
                continue
            for imp_target in _import_targets(node, pkg):
                if imp_target.split(".")[0] in _HF_FORBIDDEN_IMPORT_ROOTS:
                    out.append(
                        f"R11: {rel}:{node.lineno}: pure core domain must not import {imp_target} (external HF isolation)"
                    )
                    break
                if _in_module_tree(imp_target, "xtuner.v1.model.hf") or _in_module_tree(
                    imp_target, "xtuner.v1.model_hf"
                ):
                    out.append(
                        f"R11: {rel}:{node.lineno}: pure core domain must not import {imp_target} "
                        "(incl. TYPE_CHECKING; model/hf isolation)"
                    )
                    break
    for rel, cls_name in (
        ("xtuner/v1/model/core/base.py", "BaseModel"),
        ("xtuner/v1/model/core/compose.py", "BaseComposeModel"),
        ("xtuner/v1/model/core/backbone.py", "TransformerBackbone"),
    ):
        path = root / rel
        if not path.is_file():
            continue
        tree = index.tree(path)
        for cls in tree.body:
            if not isinstance(cls, ast.ClassDef) or cls.name != cls_name:
                continue
            for fn in cls.body:
                if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    continue
                for node in ast.walk(fn):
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
                                f"R11: {rel}:{node.lineno}: {cls_name}.{fn.name} must not set HF attr "
                                f"self.{node.args[1].value}"
                            )
                        continue
                    if not isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
                        continue
                    targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                    for target in targets:
                        for sub_t in ast.walk(target):
                            if (
                                isinstance(sub_t, ast.Attribute)
                                and isinstance(sub_t.value, ast.Name)
                                and sub_t.value.id == "self"
                                and _is_forbidden_hf_attr(sub_t.attr)
                            ):
                                out.append(
                                    f"R11: {rel}:{sub_t.lineno}: {cls_name}.{fn.name} must not assign HF field "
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
                                    f"R11: {rel}:{sub_t.lineno}: {cls_name}.{fn.name} must not assign HF field "
                                    f"self.__dict__[{sub_t.slice.value!r}]"
                                )
    return sorted(set(out))


def check_r12_static_entrypoints(root: Path, repo: _RepoIndex | None = None) -> list[str]:
    index = repo or _RepoIndex(root)
    out: list[str] = []
    v1_root = root / "xtuner" / "v1"
    scanned: set[Path] = set()
    if v1_root.is_dir():
        # R12 严格限定在三顶层包（含嵌套 __init__.py）、全部 ops/ 模块，以及 model/registry.py。
        for pkg in _INIT_PACKAGES:
            pkg_root = v1_root / pkg
            if pkg_root.is_dir():
                scanned.update(p for p in pkg_root.rglob("__init__.py") if "__pycache__" not in p.parts)
        ops_root = v1_root / "ops"
        if ops_root.is_dir():
            scanned.update(index.py_files_under(ops_root))
        model_registry = v1_root / "model" / "registry.py"
        if model_registry.is_file():
            scanned.add(model_registry)
    for path in sorted(scanned):
        if not path.is_file():
            continue
        rel = index.rel(path)
        tree = index.tree(path)
        is_model_init = rel == "xtuner/v1/model/__init__.py"
        for stmt in _iter_module_level_stmts(tree.body, index.tc_names(path)):
            if isinstance(stmt, ast.FunctionDef) and stmt.name == "__getattr__":
                if not is_model_init:
                    out.append(f"R12: {rel}:{stmt.lineno}: static entrypoint module must not define __getattr__ (D2)")
            elif isinstance(stmt, ast.AsyncFunctionDef) and stmt.name == "__getattr__":
                out.append(f"R12: {rel}:{stmt.lineno}: static entrypoint module must not define __getattr__ (D2)")
            elif isinstance(stmt, ast.Assign) and any(
                isinstance(n, ast.Name) and n.id == "__getattr__" for t in stmt.targets for n in ast.walk(t)
            ):
                out.append(f"R12: {rel}:{stmt.lineno}: static entrypoint module must not assign __getattr__ (D2)")
            elif (
                isinstance(stmt, ast.AnnAssign)
                and isinstance(stmt.target, ast.Name)
                and stmt.target.id == "__getattr__"
            ):
                out.append(f"R12: {rel}:{stmt.lineno}: static entrypoint module must not assign __getattr__ (D2)")
    reg_path = root / "xtuner" / "v1" / "model" / "registry.py"
    if reg_path.is_file():
        rel = index.rel(reg_path)
        tree = index.tree(reg_path)
        _, reg_pkg, _ = index.module_info(reg_path)
        for stmt in index.module_stmts(reg_path):
            if isinstance(stmt, ast.ImportFrom) and stmt.level > 0:
                out.append(
                    f"R12: {rel}:{stmt.lineno}: model/registry.py forbids module-scope eager relative model import (D2)"
                )
                continue
            if isinstance(stmt, (ast.Import, ast.ImportFrom)):
                bad_eager = next(
                    (
                        t
                        for t in _rank_check_targets(stmt, reg_pkg)
                        if rank_of_module(t) in (6, 7) or _in_module_tree(t, "xtuner.v1.model_hf")
                    ),
                    None,
                )
                if bad_eager is not None:
                    out.append(
                        f"R12: {rel}:{stmt.lineno}: model/registry.py forbids module-scope eager model family/hf "
                        f"import {bad_eager!r} (only model.core allowed at module scope; D2)"
                    )
        has_static_match_import = False
        for node in index.iter_nodes(reg_path):
            if isinstance(node, ast.Match):
                for case in node.cases:
                    if any(
                        isinstance(stmt, ast.ImportFrom)
                        and stmt.level == 0
                        and stmt.module is not None
                        and stmt.module.startswith("xtuner.v1.model.")
                        and (fam := stmt.module[len("xtuner.v1.model.") :].split(".")[0])
                        and fam not in _MODEL_NON_FAMILY_DIRS
                        and fam != "registry"
                        for stmt in case.body
                    ):
                        has_static_match_import = True
            if isinstance(node, ast.Attribute) and node.attr in {"import_module", "locate", "__import__"}:
                out.append(f"R12: {rel}:{node.lineno}: model/registry.py forbids reflection {node.attr} (D2)")
            elif isinstance(node, ast.Name) and node.id in {"import_module", "locate", "AutoConfig", "__import__"}:
                out.append(f"R12: {rel}:{node.lineno}: model/registry.py forbids symbol {node.id} (D2)")
            elif isinstance(node, ast.Attribute) and node.attr == "AutoConfig":
                out.append(f"R12: {rel}:{node.lineno}: model/registry.py forbids AutoConfig (D2)")
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.split(".")[0] == "pydoc":
                        out.append(f"R12: {rel}:{node.lineno}: model/registry.py forbids import {alias.name} (D2)")
                        break
            elif isinstance(node, ast.ImportFrom):
                for alias in node.names:
                    if alias.name in {"AutoConfig", "import_module", "locate"} or node.module in (
                        "pydoc",
                        "importlib",
                    ):
                        out.append(f"R12: {rel}:{node.lineno}: model/registry.py forbids import {alias.name} (D2)")
                        break
            elif (
                isinstance(node, ast.Constant) and isinstance(node.value, str) and _STRING_REF_RE.fullmatch(node.value)
            ):
                out.append(
                    f"R12: {rel}:{node.lineno}: model/registry.py forbids string-reflection literal {node.value!r}"
                )
        if not has_static_match_import:
            out.append(
                f"R12: {rel}:1: model/registry.py requires static match with branch-local "
                "from xtuner.v1.model.<family> import ... (D2)"
            )
    init_path = root / "xtuner" / "v1" / "model" / "__init__.py"
    if init_path.is_file():
        rel = index.rel(init_path)
        tree = index.tree(init_path)
        _, init_pkg, _ = index.module_info(init_path)
        module_stmts = index.module_stmts(init_path)
        for imp in index.module_imports(init_path):
            bad_init_imp = next(
                (
                    t
                    for t in _rank_check_targets(imp, init_pkg)
                    if rank_of_module(t) in (6, 7) or _in_module_tree(t, "xtuner.v1.model_hf")
                ),
                None,
            )
            if bad_init_imp is not None:
                out.append(
                    f"R12: {rel}:{imp.lineno}: model/__init__.py module-scope import {bad_init_imp!r} forbidden "
                    "(only model.core allowed at module scope; move registry/family into PEP 562 __getattr__)"
                )
        for call in _iter_eager_calls(module_stmts):
            func = call.func
            fname = func.id if isinstance(func, ast.Name) else func.attr if isinstance(func, ast.Attribute) else ""
            if fname.endswith("Config"):
                out.append(
                    f"R12: {rel}:{call.lineno}: eager Config instantiation {fname}(...) at module scope in model/__init__.py"
                )
        all_node: ast.expr | None = None
        all_lineno = 1
        all_mutated = False
        for stmt in tree.body:
            if isinstance(stmt, ast.Assign) and any(
                isinstance(t, ast.Name) and t.id == "__all__" for t in stmt.targets
            ):
                all_node, all_lineno = stmt.value, stmt.lineno
            elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name) and stmt.target.id == "__all__":
                all_node, all_lineno = stmt.value, stmt.lineno
            elif isinstance(stmt, ast.AugAssign) and isinstance(stmt.target, ast.Name) and stmt.target.id == "__all__":
                all_mutated, all_lineno = True, stmt.lineno
        for call in _iter_eager_calls(module_stmts):
            if (
                isinstance(call.func, ast.Attribute)
                and call.func.attr in {"append", "extend", "remove", "pop", "insert", "clear"}
                and isinstance(call.func.value, ast.Name)
                and call.func.value.id == "__all__"
            ):
                all_mutated = True
                all_lineno = call.lineno
        values: list[str] | None = None
        if isinstance(all_node, (ast.List, ast.Tuple)) and all(
            isinstance(e, ast.Constant) and isinstance(e.value, str) for e in all_node.elts
        ):
            values = [e.value for e in all_node.elts if isinstance(e, ast.Constant)]
        if all_mutated:
            out.append(f"R12: {rel}:{all_lineno}: model/__init__.py __all__ must stay frozen without mutation")
        elif values is None:
            out.append(f"R12: {rel}:{all_lineno}: model/__init__.py must define __all__ as a literal string list")
        elif frozenset(values) != _FROZEN_MODEL_EXPORTS:
            extra = sorted(set(values) - _FROZEN_MODEL_EXPORTS)
            missing = sorted(_FROZEN_MODEL_EXPORTS - set(values))
            out.append(
                f"R12: {rel}:{all_lineno}: model/__init__.py __all__ is not frozen to the released export set "
                f"(extra={extra}, missing={missing})"
            )
        out.extend(_check_r12_model_init_pep562(tree, rel, index.tc_names(init_path), values))
    return sorted(set(out))


def _is_pytest_mark_base(node: ast.expr, pytest_names: set[str], mark_names: set[str]) -> bool:
    if isinstance(node, ast.Name) and node.id in mark_names:
        return True
    return (
        isinstance(node, ast.Attribute)
        and node.attr == "mark"
        and isinstance(node.value, ast.Name)
        and node.value.id in pytest_names
    )


def _check_r14_skip_bans(tree: ast.Module, rel: str, nodes: Iterable[ast.AST] | None = None) -> list[str]:
    node_seq = tuple(ast.walk(tree)) if nodes is None else nodes
    pytest_names = {"pytest"}
    skip_names: set[str] = set()
    xfail_names: set[str] = set()
    mark_names: set[str] = set()
    skiptest_names = {"SkipTest"}
    for stmt in node_seq:
        if isinstance(stmt, ast.Import):
            for alias in stmt.names:
                if alias.name == "pytest":
                    pytest_names.add(alias.asname or alias.name)
        elif isinstance(stmt, ast.ImportFrom) and stmt.level == 0:
            for alias in stmt.names:
                if stmt.module == "pytest" and alias.name == "skip":
                    skip_names.add(alias.asname or alias.name)
                elif stmt.module == "pytest" and alias.name == "xfail":
                    xfail_names.add(alias.asname or alias.name)
                elif stmt.module == "pytest" and alias.name == "mark":
                    mark_names.add(alias.asname or alias.name)
                elif stmt.module == "unittest" and alias.name == "SkipTest":
                    skiptest_names.add(alias.asname or alias.name)
    out: list[str] = []
    for node in node_seq:
        if isinstance(node, ast.Attribute):
            if node.attr == "SkipTest":
                out.append(f"R14: {rel}:{node.lineno}: unittest.SkipTest is forbidden in core conformance gates")
            elif node.attr == "skip" and isinstance(node.value, ast.Name) and node.value.id in pytest_names:
                out.append(f"R14: {rel}:{node.lineno}: pytest.skip is forbidden in core conformance gates")
            elif node.attr == "xfail" and isinstance(node.value, ast.Name) and node.value.id in pytest_names:
                out.append(f"R14: {rel}:{node.lineno}: pytest.xfail is forbidden in core conformance gates")
            elif node.attr in ("skip", "skipif", "xfail") and _is_pytest_mark_base(
                node.value, pytest_names, mark_names
            ):
                out.append(f"R14: {rel}:{node.lineno}: pytest.mark.{node.attr} is forbidden in core conformance gates")
        elif isinstance(node, ast.Name):
            if node.id in skiptest_names:
                out.append(f"R14: {rel}:{node.lineno}: unittest.SkipTest is forbidden in core conformance gates")
            elif node.id in skip_names:
                out.append(f"R14: {rel}:{node.lineno}: pytest.skip is forbidden in core conformance gates")
            elif node.id in xfail_names:
                out.append(f"R14: {rel}:{node.lineno}: pytest.xfail is forbidden in core conformance gates")
    return out


def _check_r14_waivers(
    tree: ast.Module,
    rel: str,
    *,
    family: str | None = None,
    approved: Any = None,
    approved_m2_bounds: dict[str, tuple[float, float]] | None = None,
    nodes: Any = None,
) -> list[str]:
    node_seq = tuple(ast.walk(tree)) if nodes is None else nodes
    out: list[str] = []
    dict_literals: dict[str, ast.Dict] = {}
    for stmt in tree.body:
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
            if isinstance(stmt.value, ast.Dict):
                dict_literals[stmt.targets[0].id] = stmt.value
        elif (
            isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name) and isinstance(stmt.value, ast.Dict)
        ):
            dict_literals[stmt.target.id] = stmt.value
    dicts: list[ast.Dict] = []
    for node in node_seq:
        found_binding = False
        value: ast.expr | None = None
        if isinstance(node, ast.keyword) and node.arg == "waivers":
            found_binding, value = True, node.value
        elif isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "waivers" for t in node.targets):
            found_binding, value = True, node.value
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.target.id == "waivers":
            found_binding, value = True, node.value
        if not found_binding:
            continue
        if isinstance(value, ast.Name) and value.id in dict_literals:
            value = dict_literals[value.id]
        if isinstance(value, ast.Dict):
            dicts.append(value)
        else:
            lineno = value.lineno if value is not None else int(getattr(node, "lineno", 1))
            out.append(
                f"R14: {rel}:{lineno}: waivers must be an explicit dict literal "
                f"(got {type(value).__name__ if value is not None else 'None'}; dict()/helper calls forbidden)"
            )
    for d in dicts:
        keys: set[str] = set()
        for k_node, v_node in zip(d.keys, d.values):
            if k_node is None:
                out.append(
                    f"R14: {rel}:{d.lineno}: waiver dict unpacking {{**...}} is forbidden (use explicit literal keys)"
                )
                continue
            if not (isinstance(k_node, ast.Constant) and isinstance(k_node.value, str)):
                out.append(f"R14: {rel}:{k_node.lineno}: waiver keys must be string literals")
                continue
            key = k_node.value.strip()
            norm_key = key.upper()
            keys.add(norm_key)
            if not (isinstance(v_node, ast.Constant) and isinstance(v_node.value, str) and v_node.value.strip()):
                out.append(f"R14: {rel}:{v_node.lineno}: waiver for {key!r} must have a non-empty rationale string")
            if norm_key in _UNWAIVABLE_GATES:
                out.append(
                    f"R14: {rel}:{k_node.lineno}: unwaivable gate {key!r} must not be waived (M1/DCP/FSDP2_HYGIENE)"
                )
            if (
                family is not None
                and norm_key not in _UNWAIVABLE_GATES
                and norm_key not in approved.get(family, frozenset())
            ):
                out.append(
                    f"R14: {rel}:{k_node.lineno}: waiver {key!r} for family {family!r} is not registered in "
                    "APPROVED_D_WAIVERS"
                )
            if norm_key == "M2" and family is not None and approved_m2_bounds is not None:
                if family not in approved_m2_bounds:
                    out.append(
                        f"R14: {rel}:{k_node.lineno}: M2 waiver for family {family!r} is missing from "
                        "APPROVED_M2_BOUNDS"
                    )
        if {"M2", "M3"} <= keys:
            out.append(f"R14: {rel}:{d.lineno}: waivers must not waive both M2 and M3 simultaneously")
    return out


def _registered_model_families(root: Path, repo: _RepoIndex | None = None) -> set[str]:
    index = repo or _RepoIndex(root)
    reg_path = root / "xtuner" / "v1" / "model" / "registry.py"
    if not reg_path.is_file():
        return set()
    families: set[str] = set()
    for node in index.iter_nodes(reg_path):
        if (
            isinstance(node, ast.ImportFrom)
            and node.level == 0
            and node.module is not None
            and node.module.startswith("xtuner.v1.model.")
        ):
            parts = node.module.split(".")
            if len(parts) >= 4 and parts[3] and parts[3] not in _MODEL_NON_FAMILY_DIRS and parts[3] != "registry":
                families.add(parts[3])
    return families


def _is_moe_conformance_spec(family: str, call: ast.Call) -> bool:
    """Classify one ModelConformanceSpec call as MoE or Dense without flagging
    mixed-family Dense specs."""
    name = ""
    for kw in call.keywords:
        if kw.arg == "name" and isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str):
            name = kw.value.value
            break
    if "moe" in name.lower():
        return True
    for kw in call.keywords:
        if kw.arg in {"build_model_from_hf", "build_reduced_hf_twin", "cfg_cls", "config_cls", "model_cls"}:
            if "moe" in ast.unparse(kw.value).lower():
                return True
    if family in _MOE_MODEL_FAMILIES:
        # qwen3 同族混有 Dense/MoE 两个 spec：只有明确标识 MoE 的 spec 才按 MoE 约束。
        if family in _MIXED_DENSE_MOE_FAMILIES:
            return False
        return True
    return "moe" in family.lower()


def _check_r14_moe_supports_ep(family: str, rel: str, *, nodes: Any) -> list[str]:
    out: list[str] = []
    for node in nodes:
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        fname = func.id if isinstance(func, ast.Name) else func.attr if isinstance(func, ast.Attribute) else ""
        if fname != "ModelConformanceSpec" or not _is_moe_conformance_spec(family, node):
            continue
        spec_name = next(
            (
                kw.value.value
                for kw in node.keywords
                if kw.arg == "name" and isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str)
            ),
            "<unnamed>",
        )
        supports_ep = next((kw for kw in node.keywords if kw.arg == "supports_ep"), None)
        if supports_ep is None:
            out.append(
                f"R14: {rel}:{node.lineno}: MoE spec {spec_name!r} in family {family!r} must explicitly set "
                "supports_ep=True (omitted defaults to False)"
            )
        elif not (isinstance(supports_ep.value, ast.Constant) and supports_ep.value.value is True):
            lineno = getattr(supports_ep.value, "lineno", node.lineno)
            out.append(
                f"R14: {rel}:{lineno}: MoE spec {spec_name!r} in family {family!r} must set supports_ep=True "
                "(EP is mandatory for MoE families)"
            )
    return out


def _check_r14_synthetic_suite_alias(tree: ast.Module, rel: str) -> list[str]:
    return [
        f"R14: {rel}:{node.lineno}: forbidden alias {alias.name} as {alias.asname} "
        "(Tier 1 synthetic suite must not impersonate mounted ModelConformanceSuite)"
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom)
        for alias in node.names
        if alias.name == "SyntheticModelConformanceSuite" and alias.asname is not None
    ]


def _check_r14_model_conformance_suite_inheritance(tree: ast.Module, rel: str) -> list[str]:
    top_classes = [stmt for stmt in tree.body if isinstance(stmt, ast.ClassDef)]
    suite_names: set[str] = set()
    # 迭代求不动点，覆盖同文件内经由中间基类间接继承 ModelConformanceSuite 的子类。
    while True:
        added = False
        for cls in top_classes:
            if cls.name in suite_names:
                continue
            for base in cls.bases:
                bname = (
                    base.id if isinstance(base, ast.Name) else base.attr if isinstance(base, ast.Attribute) else None
                )
                if bname == "ModelConformanceSuite" or bname in suite_names:
                    suite_names.add(cls.name)
                    added = True
                    break
        if not added:
            break

    out: list[str] = []
    for cls in top_classes:
        if cls.name not in suite_names:
            continue
        if not cls.name.startswith("Test"):
            out.append(
                f"R14: {rel}:{cls.lineno}: ModelConformanceSuite subclass {cls.name!r} must start with 'Test' "
                "so pytest discovers it"
            )
        has_spec = False
        for stmt in cls.body:
            if isinstance(stmt, ast.Assign):
                targets = stmt.targets
                value = stmt.value
            elif isinstance(stmt, ast.AnnAssign):
                targets = [stmt.target]
                value = stmt.value
            else:
                continue
            for target in targets:
                if isinstance(target, ast.Name) and target.id == "SPEC" and value is not None:
                    has_spec = True
                elif (
                    isinstance(target, ast.Name)
                    and target.id == "__test__"
                    and isinstance(value, ast.Constant)
                    and value.value is False
                ):
                    out.append(
                        f"R14: {rel}:{stmt.lineno}: ModelConformanceSuite subclass {cls.name!r} must not declare "
                        "__test__ = False (hides conformance tests from pytest)"
                    )
        if not has_spec:
            out.append(
                f"R14: {rel}:{cls.lineno}: ModelConformanceSuite subclass {cls.name!r} must define SPEC in its class body"
            )
    if not out and not suite_names:
        out.append(
            f"R14: {rel}:1: tests/model/<family>/test_conformance.py must define a class inheriting ModelConformanceSuite"
        )
    return out


def _resolve_spec_call_linenos(expr: ast.expr, bindings: dict[str, ast.expr], _depth: int = 0) -> set[int]:
    if _depth > 8:
        return set()
    if isinstance(expr, ast.Name) and expr.id in bindings:
        return _resolve_spec_call_linenos(bindings[expr.id], bindings, _depth + 1)
    if isinstance(expr, ast.Call):
        return {expr.lineno}
    return set()


def _op_conformance_spec_linenos(tree: ast.Module) -> tuple[set[int], set[int]]:
    """Return (all SPEC-bound call linenos, valid Test* SPEC call linenos).

    SPEC may directly call OpConformanceSpec(...), call a top-level factory resolved by
    _collect_op_conformance_specs at the same call-site lineno, or reference a local/module variable.
    """
    module_bindings = _module_expr_bindings(tree)
    top_classes = [stmt for stmt in tree.body if isinstance(stmt, ast.ClassDef)]
    suite_names: set[str] = set()
    while True:
        added = False
        for cls in top_classes:
            if cls.name in suite_names:
                continue
            for base in cls.bases:
                bname = (
                    base.id if isinstance(base, ast.Name) else base.attr if isinstance(base, ast.Attribute) else None
                )
                if bname == "OpConformanceSuite" or bname in suite_names:
                    suite_names.add(cls.name)
                    added = True
                    break
        if not added:
            break

    all_bound: set[int] = set()
    valid_bound: set[int] = set()
    for cls in top_classes:
        if cls.name not in suite_names:
            continue
        bindings = dict(module_bindings)
        spec_value: ast.expr | None = None
        has_test_false = False
        targets: list[ast.expr] = []
        value: ast.expr | None = None
        for stmt in cls.body:
            if isinstance(stmt, ast.Assign):
                targets = stmt.targets
                value = stmt.value
            elif isinstance(stmt, ast.AnnAssign):
                targets = [stmt.target]
                value = stmt.value
            else:
                continue
            for target in targets:
                if not isinstance(target, ast.Name):
                    continue
                if value is not None:
                    bindings[target.id] = value
                if target.id == "SPEC" and value is not None:
                    spec_value = value
                elif target.id == "__test__" and isinstance(value, ast.Constant) and value.value is False:
                    has_test_false = True
        linenos = _resolve_spec_call_linenos(spec_value, bindings) if spec_value is not None else set()
        all_bound.update(linenos)
        if cls.name.startswith("Test") and not has_test_false and spec_value is not None:
            valid_bound.update(linenos)
    return all_bound, valid_bound


def _check_r14_op_conformance_suite_inheritance(tree: ast.Module, rel: str) -> list[str]:
    top_classes = [stmt for stmt in tree.body if isinstance(stmt, ast.ClassDef)]
    suite_names: set[str] = set()
    while True:
        added = False
        for cls in top_classes:
            if cls.name in suite_names:
                continue
            for base in cls.bases:
                bname = (
                    base.id if isinstance(base, ast.Name) else base.attr if isinstance(base, ast.Attribute) else None
                )
                if bname == "OpConformanceSuite" or bname in suite_names:
                    suite_names.add(cls.name)
                    added = True
                    break
        if not added:
            break

    out: list[str] = []
    for cls in top_classes:
        if cls.name not in suite_names:
            continue
        if not cls.name.startswith("Test"):
            out.append(
                f"R14: {rel}:{cls.lineno}: OpConformanceSuite subclass {cls.name!r} must start with 'Test' "
                "so pytest discovers it"
            )
        has_spec = False
        targets: list[ast.expr] = []
        value: ast.expr | None = None
        for stmt in cls.body:
            if isinstance(stmt, ast.Assign):
                targets = stmt.targets
                value = stmt.value
            elif isinstance(stmt, ast.AnnAssign):
                targets = [stmt.target]
                value = stmt.value
            else:
                continue
            for target in targets:
                if isinstance(target, ast.Name) and target.id == "SPEC" and value is not None:
                    has_spec = True
                elif (
                    isinstance(target, ast.Name)
                    and target.id == "__test__"
                    and isinstance(value, ast.Constant)
                    and value.value is False
                ):
                    out.append(
                        f"R14: {rel}:{stmt.lineno}: OpConformanceSuite subclass {cls.name!r} must not declare "
                        "__test__ = False (hides conformance tests from pytest)"
                    )
        if not has_spec:
            out.append(
                f"R14: {rel}:{cls.lineno}: OpConformanceSuite subclass {cls.name!r} must define SPEC in its class body"
            )

    all_bound, _ = _op_conformance_spec_linenos(tree)
    for spec in _collect_op_conformance_specs(tree, include_uncalled_helpers=True):
        # 未调用的顶层工厂函数不在导入期实例化（由 _check_r14_op_spec_hygiene 审计其容差），不计悬空实例。
        if spec.is_uncalled_helper:
            continue
        if spec.lineno not in all_bound:
            out.append(
                f"R14: {rel}:{spec.lineno}: OpConformanceSpec must be bound to SPEC on an OpConformanceSuite "
                "subclass (dangling or non-SPEC-bound spec is never executed by pytest)"
            )
    return out


def _static_match_case_names(pattern: Any) -> tuple[list[str], bool]:
    if isinstance(pattern, ast.MatchAs) and pattern.pattern is None and pattern.name is None:
        return [], True
    if (
        isinstance(pattern, ast.MatchValue)
        and isinstance(pattern.value, ast.Constant)
        and isinstance(pattern.value.value, str)
    ):
        return [pattern.value.value], True
    if isinstance(pattern, ast.MatchOr):
        names: list[str] = []
        for sub in pattern.patterns:
            if (
                isinstance(sub, ast.MatchValue)
                and isinstance(sub.value, ast.Constant)
                and isinstance(sub.value.value, str)
            ):
                names.append(sub.value.value)
            else:
                return [], False
        return names, True
    return [], False


def _raises_attribute_error(body: list[ast.stmt]) -> bool:
    for stmt in body:
        if not isinstance(stmt, ast.Raise) or stmt.exc is None:
            continue
        exc = stmt.exc
        if isinstance(exc, ast.Call):
            exc = exc.func
        if (isinstance(exc, ast.Name) and exc.id == "AttributeError") or (
            isinstance(exc, ast.Attribute) and exc.attr == "AttributeError"
        ):
            return True
    return False


def _check_r12_model_init_pep562(
    tree: ast.Module, rel: str, tc_names: set[str], all_values: list[str] | None
) -> list[str]:
    out: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] == "importlib":
                    out.append(f"R12: {rel}:{node.lineno}: model/__init__.py must not import importlib (D1)")
        elif isinstance(node, ast.ImportFrom):
            if node.level == 0 and node.module and node.module.split(".")[0] == "importlib":
                out.append(f"R12: {rel}:{node.lineno}: model/__init__.py must not import {node.module} (D1)")
        elif isinstance(node, ast.Name) and node.id in {"import_module", "locate", "__import__"}:
            out.append(f"R12: {rel}:{node.lineno}: model/__init__.py must not use reflection {node.id} (D1)")
        elif isinstance(node, ast.Attribute) and node.attr in {"import_module", "locate"}:
            out.append(f"R12: {rel}:{node.lineno}: model/__init__.py must not use reflection {node.attr} (D1)")
        if isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign, ast.Delete)):
            targets = node.targets if isinstance(node, (ast.Assign, ast.Delete)) else [node.target]
            for target in targets:
                for sub in ast.walk(target):
                    if isinstance(sub, ast.Attribute) and sub.attr == "__class__":
                        out.append(f"R12: {rel}:{sub.lineno}: model/__init__.py must not mutate __class__ (D1)")
        elif (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "setattr"
            and len(node.args) >= 2
            and isinstance(node.args[1], ast.Constant)
            and node.args[1].value == "__class__"
        ):
            out.append(f"R12: {rel}:{node.lineno}: model/__init__.py must not mutate __class__ (D1)")

    type_checking_names: set[str] = set()
    for stmt in tree.body:
        if not isinstance(stmt, ast.If):
            continue
        is_tc = (isinstance(stmt.test, ast.Name) and stmt.test.id in tc_names) or (
            isinstance(stmt.test, ast.Attribute) and stmt.test.attr == "TYPE_CHECKING"
        )
        if not is_tc:
            continue
        for child in stmt.body:
            if isinstance(child, ast.ImportFrom):
                for alias in child.names:
                    type_checking_names.add(alias.asname or alias.name)

    getattr_defs = [stmt for stmt in tree.body if isinstance(stmt, ast.FunctionDef) and stmt.name == "__getattr__"]
    match_case_names: set[str] = set()
    if len(getattr_defs) > 1:
        out.append(f"R12: {rel}:{getattr_defs[1].lineno}: model/__init__.py must define __getattr__ once (D1)")
    if getattr_defs:
        fn = getattr_defs[0]
        valid_import_ids: set[int] = set()
        saw_name_match = False
        for node in ast.walk(fn):
            if not isinstance(node, ast.Match):
                continue
            if not (isinstance(node.subject, ast.Name) and node.subject.id == "name"):
                out.append(
                    f"R12: {rel}:{node.lineno}: model/__init__.py __getattr__ must dispatch via static `match name:` (D1)"
                )
                continue
            saw_name_match = True
            has_wildcard = False
            for case in node.cases:
                case_names, is_static = _static_match_case_names(case.pattern)
                if not is_static:
                    lineno = getattr(case.pattern, "lineno", node.lineno)
                    out.append(
                        f"R12: {rel}:{lineno}: model/__init__.py match cases must be static string literals (D1)"
                    )
                    continue
                if not case_names:
                    has_wildcard = True
                    if not _raises_attribute_error(case.body):
                        out.append(
                            f"R12: {rel}:{node.lineno}: model/__init__.py wildcard case must raise AttributeError (D1)"
                        )
                    continue
                match_case_names.update(case_names)
                case_imported: set[str] = set()
                for stmt in case.body:
                    if isinstance(stmt, ast.Import):
                        out.append(
                            f"R12: {rel}:{stmt.lineno}: model/__init__.py lazy imports must use "
                            "`from xtuner.v1.model.<family> import ...` (D1)"
                        )
                    elif isinstance(stmt, ast.ImportFrom):
                        parts = (stmt.module or "").split(".")
                        if stmt.level != 0 or len(parts) != 4 or parts[:3] != ["xtuner", "v1", "model"]:
                            out.append(
                                f"R12: {rel}:{stmt.lineno}: model/__init__.py lazy imports must come from "
                                "`xtuner.v1.model.<family>` (D1)"
                            )
                            continue
                        valid_import_ids.add(id(stmt))
                        for alias in stmt.names:
                            case_imported.add(alias.name)
                missing_imports = sorted(set(case_names) - case_imported)
                if missing_imports:
                    out.append(
                        f"R12: {rel}:{node.lineno}: model/__init__.py match case {sorted(case_names)} is missing "
                        f"branch-local import(s) {missing_imports} (D1)"
                    )
            if not has_wildcard:
                out.append(
                    f"R12: {rel}:{node.lineno}: model/__init__.py __getattr__ match must include `case _` raising "
                    "AttributeError (D1)"
                )
        if not saw_name_match:
            out.append(
                f"R12: {rel}:{fn.lineno}: model/__init__.py __getattr__ must dispatch via static `match name:` (D1)"
            )
        for node in ast.walk(fn):
            if isinstance(node, (ast.Import, ast.ImportFrom)) and id(node) not in valid_import_ids:
                out.append(
                    f"R12: {rel}:{node.lineno}: model/__init__.py lazy imports must be branch-local inside match cases (D1)"
                )
    if type_checking_names != match_case_names:
        extra = sorted(type_checking_names - match_case_names)
        missing = sorted(match_case_names - type_checking_names)
        out.append(
            f"R12: {rel}:1: model/__init__.py TYPE_CHECKING imports must equal __getattr__ match cases "
            f"(extra={extra}, missing={missing})"
        )
    if all_values is not None:
        not_in_all = sorted((type_checking_names | match_case_names) - set(all_values))
        if not_in_all:
            out.append(
                f"R12: {rel}:1: model/__init__.py lazy exports must be listed in __all__ (missing={not_in_all})"
            )
    return out


def _extract_dict_literal(node: ast.expr) -> dict[str, Any] | None:
    """Extract a static ``{str: literal}`` dict from a limited AST expression
    (dicts/tuples/floats)."""
    if not isinstance(node, ast.Dict):
        return None
    result: dict[str, Any] = {}
    for k_node, v_node in zip(node.keys, node.values):
        if not (isinstance(k_node, ast.Constant) and isinstance(k_node.value, str)):
            return None
        if isinstance(v_node, ast.Constant) and isinstance(v_node.value, (int, float)):
            result[k_node.value] = float(v_node.value)
        elif (
            isinstance(v_node, ast.UnaryOp)
            and isinstance(v_node.op, ast.USub)
            and isinstance(v_node.operand, ast.Constant)
            and isinstance(v_node.operand.value, (int, float))
        ):
            result[k_node.value] = -float(v_node.operand.value)
        elif isinstance(v_node, (ast.Tuple, ast.List)):
            vals: list[float] = []
            for elt in v_node.elts:
                if isinstance(elt, ast.Constant) and isinstance(elt.value, (int, float)):
                    vals.append(float(elt.value))
                elif (
                    isinstance(elt, ast.UnaryOp)
                    and isinstance(elt.op, ast.USub)
                    and isinstance(elt.operand, ast.Constant)
                    and isinstance(elt.operand.value, (int, float))
                ):
                    vals.append(-float(elt.operand.value))
                else:
                    return None
            result[k_node.value] = tuple(vals)
        else:
            return None
    return result


def _extract_m1_exempt_dict(node: ast.expr, bindings: dict[str, ast.expr]) -> dict[str, frozenset[str]] | None:
    if not isinstance(node, ast.Dict):
        return None
    result: dict[str, frozenset[str]] = {}
    for k_node, v_node in zip(node.keys, node.values):
        if not (isinstance(k_node, ast.Constant) and isinstance(k_node.value, str)):
            return None
        vals = _eval_static_str_collection(v_node, bindings)
        if vals is None:
            return None
        result[k_node.value] = vals
    return result


def _extract_op_tolerance_dict(node: ast.expr) -> dict[str, dict[str, float]] | None:
    if not isinstance(node, ast.Dict):
        return None
    result: dict[str, dict[str, float]] = {}
    for k_node, v_node in zip(node.keys, node.values):
        if not (isinstance(k_node, ast.Constant) and isinstance(k_node.value, str)) or not isinstance(
            v_node, ast.Dict
        ):
            return None
        inner: dict[str, float] = {}
        for ik, iv in zip(v_node.keys, v_node.values):
            if not (isinstance(ik, ast.Constant) and isinstance(ik.value, str)):
                return None
            fval = _eval_static_float(iv, {})
            if fval is None:
                return None
            inner[ik.value] = fval
        result[k_node.value] = inner
    return result


def _check_r14_m2_bounds_sync(
    root: Path, rel: str, approved_m2_bounds: dict[str, tuple[float, float]], index: _RepoIndex
) -> list[str]:
    """R14：xtuner/_testing/model_conformance.py 的 APPROVED_M2_BOUNDS
    必须与常量表完全一致。"""
    path = root / rel
    if not path.is_file():
        return []
    found = _find_top_level_binding(index.tree(path), "APPROVED_M2_BOUNDS")
    declared = _extract_dict_literal(found[1]) if found is not None else None
    if found is None or declared is None:
        return [f"R14: {rel}:1: missing APPROVED_M2_BOUNDS literal for R14 bounds sync"]
    lineno = found[0]
    expected = {k: tuple(v) if isinstance(v, (tuple, list)) else v for k, v in approved_m2_bounds.items()}
    if declared != expected:
        return [
            f"R14: {rel}:{lineno}: APPROVED_M2_BOUNDS {declared!r} must match "
            f".dev_scripts/_model_boundary_constants.APPROVED_M2_BOUNDS {expected!r}"
        ]
    return []


def _check_r14_m1_exempt_sync(
    root: Path, rel: str, approved_m1_exempt: dict[str, frozenset[str]], index: _RepoIndex
) -> list[str]:
    """R14：xtuner/_testing/model_conformance.py 的 APPROVED_M1_EXEMPT_KEYS
    必须与常量表逐键一致。"""
    path = root / rel
    if not path.is_file():
        return []
    tree = index.tree(path)
    found = _find_top_level_binding(tree, "APPROVED_M1_EXEMPT_KEYS")
    declared = _extract_m1_exempt_dict(found[1], _module_expr_bindings(tree)) if found is not None else None
    if found is None or declared is None:
        return [f"R14: {rel}:1: missing APPROVED_M1_EXEMPT_KEYS static mapping for R14 sync"]
    lineno = found[0]
    if declared != approved_m1_exempt:
        return [
            f"R14: {rel}:{lineno}: APPROVED_M1_EXEMPT_KEYS must match "
            ".dev_scripts/_model_boundary_constants.APPROVED_M1_EXEMPT_KEYS"
        ]
    return []


def _check_r14_op_tolerance_bounds_sync(
    root: Path, rel: str, approved_op_tolerances: dict[str, dict[str, float]], index: _RepoIndex
) -> list[str]:
    """R14：xtuner/_testing/op_conformance.py 的 APPROVED_OP_TOLERANCE_BOUNDS
    必须与常量表逐键一致。"""
    path = root / rel
    if not path.is_file():
        return []
    found = _find_top_level_binding(index.tree(path), "APPROVED_OP_TOLERANCE_BOUNDS")
    declared = _extract_op_tolerance_dict(found[1]) if found is not None else None
    if found is None or declared is None:
        return [f"R14: {rel}:1: missing APPROVED_OP_TOLERANCE_BOUNDS literal for R14 sync"]
    lineno = found[0]
    if declared != approved_op_tolerances:
        return [
            f"R14: {rel}:{lineno}: APPROVED_OP_TOLERANCE_BOUNDS must match "
            ".dev_scripts/_model_boundary_constants.APPROVED_OP_TOLERANCE_BOUNDS"
        ]
    return []


def _check_r14_model_spec_hygiene(
    tree: ast.Module,
    rel: str,
    family: str,
    approved_m1_exempt: dict[str, frozenset[str]],
    nodes: Any,
) -> list[str]:
    """R14：拦截写区 ModelConformanceSpec 逃生口参数，并强校验
    m1_source_conversion_exempt_keys 白名单。"""
    out: list[str] = []
    bindings = _module_expr_bindings(tree)
    approved_keys = approved_m1_exempt.get(family, frozenset())
    for node in nodes:
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        fname = func.id if isinstance(func, ast.Name) else func.attr if isinstance(func, ast.Attribute) else ""
        if fname != "ModelConformanceSpec":
            continue
        for kw in node.keywords:
            if kw.arg is None:
                kw_line = getattr(kw, "lineno", node.lineno)
                out.append(
                    f"R14: {rel}:{kw_line}: **kwargs unpacking is forbidden on ModelConformanceSpec "
                    "(use explicit literal keyword arguments)"
                )
            elif kw.arg in FORBIDDEN_SPEC_ESCAPE_KWARGS:
                out.append(f"R14: {rel}:{kw.lineno}: forbidden escape kwarg {kw.arg!r} on ModelConformanceSpec")
            elif kw.arg == "m1_source_conversion_exempt_keys":
                keys = _eval_static_str_collection(kw.value, bindings)
                if keys is None:
                    out.append(
                        f"R14: {rel}:{kw.lineno}: m1_source_conversion_exempt_keys must be a static string collection"
                    )
                else:
                    unapproved = sorted(keys - approved_keys)
                    if unapproved:
                        out.append(
                            f"R14: {rel}:{kw.lineno}: unapproved m1_source_conversion_exempt_keys {unapproved[:3]} "
                            f"for family {family!r} (not registered in APPROVED_M1_EXEMPT_KEYS)"
                        )
    return out


def _check_r14_op_spec_hygiene(
    tree: ast.Module,
    rel: str,
    approved_op_tolerances: dict[str, dict[str, float]],
) -> list[str]:
    """R14：拦截 OpConformanceSpec 逃生口与 **kwargs 解包，并 fail-closed 审计超默认容差白名单。"""
    out: list[str] = []
    bindings = _module_expr_bindings(tree)
    for spec in _collect_op_conformance_specs(tree, include_uncalled_helpers=True):
        for star_line in spec.star_kwargs_lines:
            out.append(
                f"R14: {rel}:{star_line}: **kwargs unpacking is forbidden on OpConformanceSpec "
                "(use explicit literal keyword arguments)"
            )
        for kw_name, kw_val in spec.keywords.items():
            if kw_name in FORBIDDEN_OP_SPEC_ESCAPE_KWARGS:
                kw_line = getattr(kw_val, "lineno", spec.lineno)
                out.append(f"R14: {rel}:{kw_line}: forbidden escape kwarg {kw_name!r} on OpConformanceSpec")
        name_expr = spec.keywords.get("name")
        spec_name = _eval_static_str_expr(name_expr, bindings) if name_expr is not None else None
        approved = approved_op_tolerances.get(spec_name, {}) if spec_name is not None else {}
        for field_name, default_bound in DEFAULT_OP_TOLERANCE_BOUNDS.items():
            val_expr = spec.keywords.get(field_name)
            if val_expr is None:
                continue
            val = _eval_static_float(val_expr, bindings)
            val_line = getattr(val_expr, "lineno", spec.lineno)
            if val is None:
                # 仅未调用顶层辅助函数体内直接引用自身形参时放行；所有真实实例化点一律 fail-closed。
                if spec.is_uncalled_helper and isinstance(val_expr, ast.Name) and val_expr.id in spec.helper_params:
                    continue
                out.append(
                    f"R14: {rel}:{val_line}: OpConformanceSpec tolerance {field_name!r} must be a static numeric literal"
                )
                continue
            if val < 0.0:
                out.append(f"R14: {rel}:{val_line}: OpConformanceSpec {field_name}={val} must be >= 0")
                continue
            if val > default_bound:
                if spec_name is None:
                    out.append(
                        f"R14: {rel}:{val_line}: OpConformanceSpec with relaxed {field_name}={val} (> {default_bound}) "
                        "must use a static string literal name registered in APPROVED_OP_TOLERANCE_BOUNDS"
                    )
                    continue
                max_allowed = max(default_bound, float(approved.get(field_name, default_bound)))
                if val > max_allowed:
                    out.append(
                        f"R14: {rel}:{val_line}: OpConformanceSpec({spec_name!r}) {field_name}={val} exceeds allowed "
                        f"bound {max_allowed} (register in APPROVED_OP_TOLERANCE_BOUNDS)"
                    )
    return out


def check_r14_conformance_hygiene(
    root: Path,
    repo: Any = None,
    *,
    approved: Any = None,
    approved_m2_bounds: dict[str, tuple[float, float]] | None = None,
    approved_m1_exempt_keys: dict[str, frozenset[str]] | None = None,
    approved_op_tolerance_bounds: dict[str, dict[str, float]] | None = None,
) -> list[str]:
    index = repo or _RepoIndex(root)
    approved_waivers = APPROVED_D_WAIVERS if approved is None else approved
    m2_bounds = APPROVED_M2_BOUNDS if approved_m2_bounds is None else approved_m2_bounds
    m1_exempt = APPROVED_M1_EXEMPT_KEYS if approved_m1_exempt_keys is None else approved_m1_exempt_keys
    op_tolerances = (
        APPROVED_OP_TOLERANCE_BOUNDS if approved_op_tolerance_bounds is None else approved_op_tolerance_bounds
    )
    out: list[str] = []
    for rel in _R14_CORE_FILES:
        path = root / rel
        if path.is_file():
            tree = index.tree(path)
            out.extend(_check_r14_skip_bans(tree, index.rel(path), index.nodes(path)))
    if (tests_root := root / "tests").is_dir():
        for path in index.py_files_under(tests_root):
            if "__pycache__" in path.parts or "SyntheticModelConformanceSuite" not in index.raw_text(path):
                continue
            out.extend(_check_r14_synthetic_suite_alias(index.tree(path), index.rel(path)))
    model_dir = root / "tests" / "model"
    fam_paths = sorted(model_dir.glob("*/test_conformance.py")) if model_dir.is_dir() else []
    for path in fam_paths:
        if "__pycache__" in path.parts or not path.is_file():
            continue
        rel = index.rel(path)
        family = path.parent.name
        tree = index.tree(path)
        nodes = index.nodes(path)
        out.extend(_check_r14_skip_bans(tree, rel, nodes))
        out.extend(
            _check_r14_waivers(
                tree, rel, family=family, approved=approved_waivers, approved_m2_bounds=m2_bounds, nodes=nodes
            )
        )
        out.extend(_check_r14_moe_supports_ep(family, rel, nodes=nodes))
        out.extend(_check_r14_model_conformance_suite_inheritance(tree, rel))
        out.extend(_check_r14_model_spec_hygiene(tree, rel, family, m1_exempt, nodes))
    for path in _op_conformance_test_files(root):
        rel = index.rel(path)
        tree = index.tree(path)
        out.extend(_check_r14_skip_bans(tree, rel, index.nodes(path)))
        out.extend(_check_r14_op_spec_hygiene(tree, rel, op_tolerances))
        out.extend(_check_r14_op_conformance_suite_inheritance(tree, rel))
    for family in sorted(_registered_model_families(root, index)):
        expected = root / "tests" / "model" / family / "test_conformance.py"
        if not expected.is_file():
            out.append(
                f"R14: tests/model/{family}/test_conformance.py:1: missing Tier 2 conformance file ({family!r})"
            )
    out.extend(_check_r14_m2_bounds_sync(root, "xtuner/_testing/model_conformance.py", m2_bounds, index))
    out.extend(_check_r14_m1_exempt_sync(root, "xtuner/_testing/model_conformance.py", m1_exempt, index))
    out.extend(_check_r14_op_tolerance_bounds_sync(root, "xtuner/_testing/op_conformance.py", op_tolerances, index))
    return sorted(set(out))
