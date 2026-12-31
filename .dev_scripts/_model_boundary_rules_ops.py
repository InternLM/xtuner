"""Boundary rules R1-R4 and shared ops/module-scope graph helpers (single-pass
indexed)."""

import ast
import importlib.util
import re
from collections import deque
from pathlib import Path

from _model_boundary_constants import (
    _D11_MODEL_PACKAGES,
    _D11_SOURCE_PACKAGES,
    _D15_TESTING_SHIMS,
    _LEGACY_OPS_FILE_ALLOWLIST,
    _MODEL_NON_FAMILY_DIRS,
    _OPTIONAL_OP_DEPS,
    _SINGLE_MODEL_TOKENS,
)
from _model_boundary_index import (
    _d15_testing_shim_reasons,
    _import_targets,
    _is_legacy_shim_file_rel,
    _module_defined_names,
    _pure_reexport_shim_reasons,
    _rank_check_targets,
    _RepoIndex,
    rank_of_module,
    resolve_subpath_rank,
)


def _is_private_jit_leaf(path: Path, root: Path) -> bool:
    rel = path.relative_to(root)
    if rel.name == "__init__.py":
        return False
    if rel.name.startswith("_"):
        return True
    return "_kernels" in rel.parts[:-1] or "triton_kernels" in rel.parts[:-1]


def _l1_ops_dir(root: Path) -> Path:
    return root / "xtuner" / "v1" / "ops"


def _ops_py_files(root: Path, repo: _RepoIndex | None = None) -> list[Path]:
    index = repo or _RepoIndex(root)
    files: list[Path] = list(index.py_files_under(root / "xtuner" / "v1" / "ops"))
    model_root = root / "xtuner" / "v1" / "model"
    if model_root.is_dir():
        files.extend(
            p
            for p in index.py_files_under(model_root)
            if p.relative_to(model_root).parts[0] not in ("core", "hf")
            and "ops" in p.relative_to(model_root).parts[:-1]
        )
    return sorted(set(files))


def _is_legacy_l2_ops_shim_dir(d: Path, model_root: Path, repo: _RepoIndex | None = None) -> bool:
    """True only for legacy model/{dense,moe,compose}/<fam>/ops dirs that
    purely re-export canonical model.<fam>.ops."""
    index = repo or _RepoIndex(model_root)
    rel = d.relative_to(model_root).parts
    if len(rel) != 3 or rel[0] not in ("dense", "moe", "compose") or rel[2] != "ops":
        return False
    fam = rel[1]
    if not (model_root / fam / "ops" / "__init__.py").is_file():
        return False
    target_prefix = f"xtuner.v1.model.{fam}.ops"
    py_files = [p for p in d.rglob("*.py") if "__pycache__" not in p.parts]
    if not py_files:
        return False
    for path in py_files:
        tree = index.tree(path)
        saw_import = False
        for node in tree.body:
            if isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                if node.module == target_prefix or node.module.startswith(target_prefix + "."):
                    saw_import = True
                    continue
                return False
            if (
                isinstance(node, ast.Expr)
                and isinstance(node.value, ast.Constant)
                and isinstance(node.value.value, str)
            ):
                continue
            if isinstance(node, ast.Assign) and all(
                isinstance(t, ast.Name) and t.id == "__all__" for t in node.targets
            ):
                continue
            return False
        if not saw_import:
            return False
    return True


def _l2_ops_packages(root: Path, repo: _RepoIndex | None = None) -> list[str]:
    index = repo or _RepoIndex(root)
    model_root = root / "xtuner" / "v1" / "model"
    pkgs: list[str] = []
    if model_root.is_dir():
        for d in sorted(model_root.rglob("ops")):
            if d.is_dir() and (d / "__init__.py").is_file() and "__pycache__" not in d.parts:
                # 仅排除指向已存在 canonical model.<fam>.ops 的纯 re-export 旧 shim 目录，真实实现绝不跳过
                if _is_legacy_l2_ops_shim_dir(d, model_root, index):
                    continue
                pkgs.append(".".join(d.relative_to(root).with_suffix("").parts))
    return pkgs


def _internal_module_scope_graph(
    root: Path, repo: _RepoIndex | None = None
) -> tuple[dict[Path, str], dict[Path, set[Path]]]:
    """Return (path -> dotted module, file -> module-scope internal file
    dependencies) over xtuner/**/*.py."""
    index = repo or _RepoIndex(root)
    all_py = index.py_files_under(root / "xtuner")
    mod_to_path: dict[str, Path] = {}
    infos: dict[Path, tuple[str, str]] = {}
    pkg_defined: dict[Path, set[str]] = {}
    for p in all_py:
        mod, pkg, is_init = index.module_info(p)
        mod_to_path[mod] = p
        infos[p] = (mod, pkg)
        if is_init:
            pkg_defined[p] = _module_defined_names(index.tree(p), index.tc_names(p))
    deps: dict[Path, set[Path]] = {}
    for p in all_py:
        _, pkg = infos[p]
        names: set[str] = set()
        for node in index.module_imports(p):
            if isinstance(node, ast.Import):
                names.update(a.name for a in node.names)
            else:
                try:
                    base = (
                        importlib.util.resolve_name("." * node.level + (node.module or ""), pkg)
                        if node.level
                        else (node.module or "")
                    )
                except ValueError:
                    base = node.module or ""
                if base:
                    names.add(base)
                base_path = mod_to_path.get(base)
                defined_on_pkg = pkg_defined.get(base_path, set()) if base_path is not None else set()
                for alias in node.names:
                    # 遵循 CPython _handle_fromlist：包 __init__.py 本地已定义同名函数/类时，from pkg import fn 不会导入同名子模块。
                    if alias.name in defined_on_pkg:
                        continue
                    names.add(f"{base}.{alias.name}" if base else alias.name)
        resolved: set[Path] = set()
        for name in names:
            parts = name.split(".")
            for k in range(len(parts), 0, -1):
                cand = ".".join(parts[:k])
                if cand in mod_to_path:
                    resolved.add(mod_to_path[cand])
                    break
        resolved.discard(p)
        deps[p] = resolved
    return {p: mod for p, (mod, _) in infos.items()}, deps


def check_r1_reverse_imports(root: Path, repo: _RepoIndex | None = None) -> list[str]:
    index = repo or _RepoIndex(root)
    out: list[str] = []
    v1_root = root / "xtuner" / "v1"
    for path in index.py_files_under(v1_root):
        rel = index.rel(path)
        rel_parts = path.relative_to(v1_root).parts
        src_pkg = rel_parts[0]
        src_rank = resolve_subpath_rank(rel)
        in_dag = src_rank is not None
        if not in_dag and src_pkg not in _D11_SOURCE_PACKAGES:
            continue
        _, pkg, _ = index.module_info(path)
        # 豁免仅限已识别的外部兼容 shim 路径且内容经 R13 同等纯 re-export 校验的文件；rope.py 无任何豁免
        shim_exempt = _is_legacy_shim_file_rel(rel) and not _pure_reexport_shim_reasons(index.tree(path))
        mod_import_ids = index.module_import_ids(path)
        for node in index.all_imports(path):
            targets = _import_targets(node, pkg)
            rank_targets = _rank_check_targets(node, pkg)
            scope = "module-scope" if id(node) in mod_import_ids else "function-body"
            if src_pkg in _D11_SOURCE_PACKAGES:
                d11_hit = next(
                    (
                        t
                        for t in targets
                        if len(t.split(".")) >= 3
                        and t.split(".")[:2] == ["xtuner", "v1"]
                        and t.split(".")[2] in _D11_MODEL_PACKAGES
                    ),
                    None,
                )
                if d11_hit is not None:
                    out.append(f"R1: {rel}:{node.lineno}: {scope} {src_pkg} -> {d11_hit} forbidden (D11)")
                    continue
            if src_rank == 5:
                # F12.1：model/core（Rank 5）仅可依赖 Rank 1（ops 底座）与 Rank 3（module 核心原语），禁止直连 Rank 2/4 扩展子包。
                f12_hit = next(
                    (t for t in rank_targets if rank_of_module(t) in (2, 4)),
                    None,
                )
                if f12_hit is not None:
                    out.append(
                        f"R1: {rel}:{node.lineno}: {scope} model/core (rank 5) -> {f12_hit} forbidden "
                        "(F12.1: model/core may import only rank-1 ops core and rank-3 module core)"
                    )
            elif src_rank == 3:
                # F12.1：Rank-3 module 核心原语禁止穿透导入 ops 的具体 CUDA 实现模块。
                cuda_hit = next(
                    (t for t in targets if (tp := t.split("."))[:3] == ["xtuner", "v1", "ops"] and "cuda" in tp[3:]),
                    None,
                )
                if cuda_hit is not None:
                    out.append(
                        f"R1: {rel}:{node.lineno}: {scope} rank-3 module -> {cuda_hit} forbidden "
                        "(F12.1: rank-3 module must not import xtuner.v1.ops.*.cuda.*)"
                    )
            if not in_dag or shim_exempt:
                continue
            assert src_rank is not None
            upward_hit = next(
                ((t, dst_r) for t in rank_targets if (dst_r := rank_of_module(t)) is not None and dst_r > src_rank),
                None,
            )
            if upward_hit is not None:
                hit_target, dst_rank = upward_hit
                out.append(
                    f"R1: {rel}:{node.lineno}: {scope} upward import rank {src_rank} -> rank {dst_rank}: {hit_target}"
                )
    # 扩围至只读测试基础设施 xtuner/_testing/：允许 Rank 1..6（含 model.core 与 model.hf），严禁导入 Rank 7（model.<family>/registry/根 model）。
    for path in index.py_files_under(root / "xtuner" / "_testing"):
        rel = index.rel(path)
        if rel in _D15_TESTING_SHIMS and not _d15_testing_shim_reasons(index.tree(path), _D15_TESTING_SHIMS[rel]):
            continue
        _, pkg, _ = index.module_info(path)
        mod_import_ids = index.module_import_ids(path)
        for node in index.all_imports(path):
            rank_targets = _rank_check_targets(node, pkg)
            model_hit = next((t for t in rank_targets if rank_of_module(t) == 7), None)
            if model_hit is not None:
                scope = "module-scope" if id(node) in mod_import_ids else "function-body"
                out.append(
                    f"R1: {rel}:{node.lineno}: {scope} _testing -> {model_hit} forbidden "
                    "(test ACL forbids importing rank-7 xtuner.v1.model)"
                )
    return sorted(out)


def check_r2_single_model_ops_files(root: Path, repo: _RepoIndex | None = None) -> list[str]:
    index = repo or _RepoIndex(root)
    out: list[str] = []
    for sub in ("xtuner/v1/ops", "xtuner/v1/module", "xtuner/_testing"):
        scan_dir = root / sub
        for path in index.py_files_under(scan_dir):
            rel = index.rel(path)
            if rel in _D15_TESTING_SHIMS and not _d15_testing_shim_reasons(index.tree(path), _D15_TESTING_SHIMS[rel]):
                continue
            rel_path = path.relative_to(scan_dir)
            if sub == "xtuner/v1/ops" and rel_path.as_posix() in _LEGACY_OPS_FILE_ALLOWLIST:
                continue
            hit = next(
                (
                    tok
                    for part in rel_path.with_suffix("").parts
                    for tok in _SINGLE_MODEL_TOKENS
                    if tok in part.lower()
                ),
                None,
            )
            if hit is not None:
                out.append(f"R2: {rel}:1: single-model token {hit!r} in shared {sub} path")
    return sorted(out)


def check_r3_cross_model_ops_imports(root: Path, repo: _RepoIndex | None = None) -> list[str]:
    index = repo or _RepoIndex(root)
    model_root = root / "xtuner" / "v1" / "model"
    if not model_root.is_dir():
        return []
    out: list[str] = []
    pattern = re.compile(r"^xtuner\.v1\.model\.(?:(?:dense|moe|compose)\.)?([^.]+)\.ops(?:\.|$)")
    for path in index.py_files_under(model_root):
        rel = path.relative_to(model_root)
        if rel.parts[0] in ("dense", "moe", "compose"):
            owner = rel.parts[1] if len(rel.parts) >= 3 else path.stem
        elif len(rel.parts) >= 2:
            owner = rel.parts[0]
        else:
            continue
        if owner in _MODEL_NON_FAMILY_DIRS or owner in ("__init__", "registry"):
            continue
        _, pkg, _ = index.module_info(path)
        for node in index.all_imports(path):
            for target in _import_targets(node, pkg):
                m = pattern.match(target)
                if m and m.group(1) not in ("core", "hf") and m.group(1) != owner:
                    out.append(
                        f"R3: {index.rel(path)}:{node.lineno}: model {owner!r} imports private ops of {m.group(1)!r} ({target})"
                    )
                    break
    return sorted(out)


def check_r4_optional_dep_imports(root: Path, repo: _RepoIndex | None = None) -> list[str]:
    index = repo or _RepoIndex(root)
    ref_files = (
        [p for p in root.rglob("reference.py") if "__pycache__" not in p.parts and ".git" not in p.parts]
        if root.is_dir()
        else []
    )
    float8_files = set(index.py_files_under(root / "xtuner" / "v1" / "float8"))
    files = sorted(set(_ops_py_files(root, index)) | set(ref_files) | float8_files)
    file_set = set(files)
    rank3_module_files = {
        p for p in index.py_files_under(root / "xtuner" / "v1" / "module") if resolve_subpath_rank(index.rel(p)) == 3
    }
    all_scan = sorted(file_set | rank3_module_files | set(index.py_files_under(root / "xtuner")))
    opt_imports: dict[Path, list[tuple[int, str]]] = {}
    for path in all_scan:
        _, pkg, _ = index.module_info(path)
        hits: list[tuple[int, str]] = []
        for stmt in index.module_imports(path):
            for target in _import_targets(stmt, pkg):
                if target.split(".", 1)[0] in _OPTIONAL_OP_DEPS:
                    hits.append((stmt.lineno, target))
        if hits:
            opt_imports[path] = hits
    # 计算非叶子模块顶层反向可达祖先：叶子内核只能被其他私有叶子模块顶层引用，公共模块只能在函数体内懒导入。
    _, deps = _internal_module_scope_graph(root, index)
    rev: dict[Path, set[Path]] = {}
    for src, dsts in deps.items():
        for d in dsts:
            rev.setdefault(d, set()).add(src)
    # 公共 ops 种子模块顶层前向依赖闭包：拦截 ops/__init__.py re-export ..impl 把顶层可选依赖偷渡进导入期
    non_leaf_seeds = {p for p in files if not _is_private_jit_leaf(p, root)}
    reached_from_public = set(non_leaf_seeds)
    fwd_queue = deque(sorted(non_leaf_seeds))
    while fwd_queue:
        cur = fwd_queue.popleft()
        for nxt in deps.get(cur, ()):
            if nxt not in reached_from_public:
                reached_from_public.add(nxt)
                fwd_queue.append(nxt)
    out: list[str] = []
    for path, hits in opt_imports.items():
        rel = index.rel(path)
        if path in rank3_module_files:
            for lineno, target in hits:
                out.append(
                    f"R4: {rel}:{lineno}: bare top-level optional dep import {target!r} in public rank-3 module"
                )
            continue
        if path not in file_set:
            # ops/ 目录外任何模块（含 _impl.py / _reference_triton.py 私有叶子）被公共 ops/reference.py 模块顶层拉入即拦截
            if path in reached_from_public:
                first_lineno, first_target = hits[0]
                out.append(
                    f"R4: {rel}:{first_lineno}: module imports {first_target!r} at module scope and is "
                    f"pulled into public ops/reference.py module scope ({len(hits)} optional-dep imports)"
                )
            continue
        if not _is_private_jit_leaf(path, root):
            zone = "float8" if path in float8_files else "ops"
            for lineno, target in hits:
                out.append(
                    f"R4: {rel}:{lineno}: bare top-level optional dep import {target!r} in public {zone} module"
                )
            continue
        seen: set[Path] = set()
        queue = deque([path])
        public_ancestors: set[Path] = set()
        while queue:
            cur = queue.popleft()
            for imp in rev.get(cur, ()):
                if imp in seen:
                    continue
                seen.add(imp)
                queue.append(imp)
                if not _is_private_jit_leaf(imp, root):
                    public_ancestors.add(imp)
        if public_ancestors:
            anc = sorted(index.rel(a) for a in public_ancestors)
            first_lineno, first_target = hits[0]
            out.append(
                f"R4: {rel}:{first_lineno}: private JIT leaf imports {first_target!r} but is reached at module "
                f"scope by public files {anc[:3]} (total {len(anc)})"
            )
    return sorted(out)
