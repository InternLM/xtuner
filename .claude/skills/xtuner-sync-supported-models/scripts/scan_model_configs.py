#!/usr/bin/env python3
"""Scan xtuner/v1/model/core and xtuner/v1/model family packages for model Config classes and output JSON."""

from __future__ import annotations

import ast
import json
import sys
from pathlib import Path
from typing import Any


CORE_ROOT_BASES: tuple[str, ...] = (
    "XTunerBaseModelConfig",
    "TransformerConfig",
    "MoEConfig",
    "BaseComposeConfig",
)
MODEL_ANCESTOR_ROOTS: frozenset[str] = frozenset({"TransformerConfig", "MoEConfig", "BaseComposeConfig"})
COMPONENT_CONFIG_EXACT_NAMES: frozenset[str] = frozenset({"CSA2Config", "EngramConfig", "HeadConfig"})
COMPONENT_CONFIG_SUFFIXES: tuple[str, ...] = (
    "VisionConfig",
    "ProjectorConfig",
    "AlignerConfig",
    "MTPConfig",
    "LossConfig",
    "RouterConfig",
    "MLAConfig",
)


def _base_name(node: ast.expr) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    if isinstance(node, ast.Subscript):
        return _base_name(node.value)
    return None


def _is_component_config(class_name: str) -> bool:
    return class_name in COMPONENT_CONFIG_EXACT_NAMES or class_name.endswith(COMPONENT_CONFIG_SUFFIXES)


def scan_file(path: Path, root: Path) -> list[dict[str, Any]]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    rel_file = path.relative_to(root).as_posix()
    results: list[dict[str, Any]] = []
    for node in tree.body:
        if not isinstance(node, ast.ClassDef):
            continue
        if node.name.startswith("_") or not node.name.endswith("Config"):
            continue
        parents = [name for base in node.bases if (name := _base_name(base)) is not None]
        if not parents:
            continue
        results.append({"class": node.name, "parents": parents, "file": rel_file})
    return results


def _collect_ancestors(class_name: str, parent_map: dict[str, list[str]]) -> set[str]:
    visited: set[str] = set()
    stack = list(parent_map.get(class_name, ()))
    while stack:
        cur = stack.pop()
        if cur in visited:
            continue
        visited.add(cur)
        stack.extend(parent_map.get(cur, ()))
    return visited


def _classify_model_config(ancestors: set[str]) -> str | None:
    if "BaseComposeConfig" in ancestors:
        return "compose"
    if "MoEConfig" in ancestors:
        return "moe"
    if "TransformerConfig" in ancestors:
        return "dense"
    return None


def main() -> None:
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(".")
    model_dir = root / "xtuner" / "v1" / "model"
    model_core_dir = model_dir / "core"
    model_hf_dir = model_dir / "hf"
    if not model_core_dir.exists():
        print(f"Model core directory not found: {model_core_dir}", file=sys.stderr)
        sys.exit(1)
    if not model_dir.exists():
        print(f"Model directory not found: {model_dir}", file=sys.stderr)
        sys.exit(1)

    core_scanned: list[dict[str, Any]] = []
    for py_file in sorted(model_core_dir.rglob("*.py")):
        core_scanned.extend(scan_file(py_file, root))

    model_scanned: list[dict[str, Any]] = []
    for py_file in sorted(model_dir.rglob("*.py")):
        if py_file.is_relative_to(model_core_dir) or py_file.is_relative_to(model_hf_dir):
            continue
        model_scanned.extend(scan_file(py_file, root))

    parent_map: dict[str, list[str]] = {}
    for entry in (*core_scanned, *model_scanned):
        parent_map[entry["class"]] = list(entry["parents"])

    core_by_name = {entry["class"]: entry for entry in core_scanned}
    core_bases = [core_by_name[name] for name in CORE_ROOT_BASES if name in core_by_name]

    configs: list[dict[str, Any]] = []
    for entry in model_scanned:
        cls_name = entry["class"]
        if _is_component_config(cls_name):
            continue
        ancestors = _collect_ancestors(cls_name, parent_map)
        if not (ancestors & MODEL_ANCESTOR_ROOTS):
            continue
        category = _classify_model_config(ancestors)
        configs.append({**entry, "category": category})

    kept_names = {entry["class"] for entry in (*core_bases, *configs)}
    children: dict[str, list[str]] = {}
    for entry in (*core_bases, *configs):
        for parent in entry["parents"]:
            if parent in kept_names:
                children.setdefault(parent, []).append(entry["class"])

    for k in children:
        children[k] = sorted(set(children[k]))

    output = {
        "core_bases": core_bases,
        "configs": configs,
        "children": children,
    }
    print(json.dumps(output, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
