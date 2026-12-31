#!/usr/bin/env python3
"""Stage 2 model & L1/L2 ops 7-pillar architecture boundary checker (stdlib-only, single-pass AST index).

Usage:
    python .dev_scripts/check_model_boundaries.py [--skip-subprocess]
    python .dev_scripts/check_model_boundaries.py --check-new-model-diff <BASE_REF>

Rules, shared AST index and constants live in sibling ``_model_boundary_*.py`` modules so each
file stays compact while preserving the full R1-R15 + OPS-R1-OPS-R6 ratchet.
"""

from __future__ import annotations

import argparse
import importlib
import sys
from pathlib import Path
from typing import Any


_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

_constants = importlib.import_module("_model_boundary_constants")
_index = importlib.import_module("_model_boundary_index")
_ops = importlib.import_module("_model_boundary_rules_ops")
_opscheck = importlib.import_module("_model_boundary_rules_opscheck")
_model = importlib.import_module("_model_boundary_rules_model")
_pillars = importlib.import_module("_model_boundary_rules_pillars")


ROOT = Path(__file__).resolve().parents[1]
_RepoIndex = _index._RepoIndex

# Public constants re-exported for tests and callers.
APPROVED_D_WAIVERS = _constants.APPROVED_D_WAIVERS
APPROVED_M1_EXEMPT_KEYS = _constants.APPROVED_M1_EXEMPT_KEYS
APPROVED_M2_BOUNDS = _constants.APPROVED_M2_BOUNDS
APPROVED_OP_TOLERANCE_BOUNDS = _constants.APPROVED_OP_TOLERANCE_BOUNDS
DEFAULT_OP_TOLERANCE_BOUNDS = _constants.DEFAULT_OP_TOLERANCE_BOUNDS
FORBIDDEN_SPEC_ESCAPE_KWARGS = _constants.FORBIDDEN_SPEC_ESCAPE_KWARGS
FORBIDDEN_OP_SPEC_ESCAPE_KWARGS = _constants.FORBIDDEN_OP_SPEC_ESCAPE_KWARGS
OPS_R6_EXEMPT_BACKENDS = _constants.OPS_R6_EXEMPT_BACKENDS
_D15_TESTING_SHIMS = _constants._D15_TESTING_SHIMS
_FROZEN_MODEL_EXPORTS = _constants._FROZEN_MODEL_EXPORTS
_INIT_PACKAGES = _constants._INIT_PACKAGES
_LEGACY_OPS_FILE_ALLOWLIST = _constants._LEGACY_OPS_FILE_ALLOWLIST
_MIXED_DENSE_MOE_FAMILIES = _constants._MIXED_DENSE_MOE_FAMILIES
_MOE_MODEL_FAMILIES = _constants._MOE_MODEL_FAMILIES

resolve_subpath_rank = _index.resolve_subpath_rank
rank_of_module = _index.rank_of_module

# Rule functions re-exported with their historical names.
check_r1_reverse_imports = _ops.check_r1_reverse_imports
check_r2_single_model_ops_files = _ops.check_r2_single_model_ops_files
check_r3_cross_model_ops_imports = _ops.check_r3_cross_model_ops_imports
check_r4_optional_dep_imports = _ops.check_r4_optional_dep_imports
check_ops_r3_internal_try_import = _opscheck.check_ops_r3_internal_try_import
check_ops_r5_no_global_registry = _opscheck.check_ops_r5_no_global_registry
check_r5_base_purity = _model.check_r5_base_purity
check_r6_deleted_legacy_symbols = _model.check_r6_deleted_legacy_symbols
check_r7_sequence_context_hygiene = _model.check_r7_sequence_context_hygiene
check_r8_compile_resolver_no_class_mutation = _model.check_r8_compile_resolver_no_class_mutation
check_r9_no_model_branching_in_core_infra = _model.check_r9_no_model_branching_in_core_infra
check_r10_model_readme_budget = _model.check_r10_model_readme_budget
check_r11_core_external_isolation = _pillars.check_r11_core_external_isolation
check_r12_static_entrypoints = _pillars.check_r12_static_entrypoints
check_r13_flattened_model_hygiene = _model.check_r13_flattened_model_hygiene
check_r15_no_internal_legacy_shim_imports = _model.check_r15_no_internal_legacy_shim_imports
check_core_deep1_zero_backpointer_and_base_proxies = _model.check_core_deep1_zero_backpointer_and_base_proxies
check_core_deep2_moe_ffn_purity = _model.check_core_deep2_moe_ffn_purity
check_new_model_diff = _model.check_new_model_diff
_is_legacy_l2_ops_shim_dir = _ops._is_legacy_l2_ops_shim_dir
_l2_ops_packages = _ops._l2_ops_packages


def check_ops_r6_conformance_coverage_and_subprocess(
    root: Path, *, run_subprocess: bool = True, repo: Any = None
) -> list[str]:
    return _opscheck.check_ops_r6_conformance_coverage_and_subprocess(
        root, run_subprocess=run_subprocess, repo=repo, exempt_backends=OPS_R6_EXEMPT_BACKENDS
    )


def check_r14_conformance_hygiene(root: Path, repo: Any = None) -> list[str]:
    # Read overrideable constants from this module at call time so monkeypatch stays effective.
    return _pillars.check_r14_conformance_hygiene(
        root,
        repo,
        approved=APPROVED_D_WAIVERS,
        approved_m2_bounds=_pillars.APPROVED_M2_BOUNDS,
        approved_m1_exempt_keys=APPROVED_M1_EXEMPT_KEYS,
        approved_op_tolerance_bounds=APPROVED_OP_TOLERANCE_BOUNDS,
    )


# Declarative rule table: (rule label, checker, passes run_subprocess kwarg).
RULES: tuple[tuple[str, Any, bool], ...] = (
    ("R1/OPS-R1", check_r1_reverse_imports, False),
    ("R2/OPS-R4", check_r2_single_model_ops_files, False),
    ("R3", check_r3_cross_model_ops_imports, False),
    ("R4/OPS-R2", check_r4_optional_dep_imports, False),
    ("OPS-R3", check_ops_r3_internal_try_import, False),
    ("OPS-R5", check_ops_r5_no_global_registry, False),
    ("OPS-R6", check_ops_r6_conformance_coverage_and_subprocess, True),
    ("R5", check_r5_base_purity, False),
    ("R6", check_r6_deleted_legacy_symbols, False),
    ("R7", check_r7_sequence_context_hygiene, False),
    ("R8", check_r8_compile_resolver_no_class_mutation, False),
    ("R9", check_r9_no_model_branching_in_core_infra, False),
    ("R10", check_r10_model_readme_budget, False),
    ("R11", check_r11_core_external_isolation, False),
    ("R12", check_r12_static_entrypoints, False),
    ("R13", check_r13_flattened_model_hygiene, False),
    ("R14", check_r14_conformance_hygiene, False),
    ("R15", check_r15_no_internal_legacy_shim_imports, False),
    ("CORE-DEEP-1", check_core_deep1_zero_backpointer_and_base_proxies, False),
    ("CORE-DEEP-2", check_core_deep2_moe_ffn_purity, False),
)

PASS_LABELS = (
    "R1/OPS-R1  strict 7-rank subpath unidirectional DAG + _testing ACL (incl. function bodies, zero rope.py allowlist) + D11",
    "R2/OPS-R4  zero single-model files/dirs in ops/module/_testing (excl. verified D15 shims)",
    "R3         zero cross-model private ops/ imports (flattened model/<family>/ops)",
    "R4/OPS-R2  zero bare top-level optional-dep imports in public ops/rank-3 module/float8/L2/reference.py "
    "(JIT leaves isolated)",
    "OPS-R3     zero internal try/except ImportError in xtuner/v1/ops",
    "OPS-R5     zero global mutable op registries in xtuner/v1/ops",
    "R5         model/core/base.py structural purity (zero HF fields/model.hf imports) & model/base.py pure shim",
    "R6         zero deleted legacy / Stage-2.5 removed decoder & MoEFFN symbols in xtuner/tests",
    "R7         SequenceContext hygiene + zero bare SequenceContext.__new__ in sp_batch_broadcast",
    "R8         zero class-level setattr(cls, ...) mutation in model/core/runtime_compile.py",
    "R9         zero concrete model-family imports / model-name string comparisons in rank-1..6 + float8 infra and _testing",
    "R10        README line & char budgets (all 6 required READMEs <= 60 lines and <= 3600 chars)",
    "R11        rank-1/2/3/4/5 (+ float8) pure domain zero transformers/safetensors/model.hf imports (incl. TYPE_CHECKING) + zero HF fields",
    "R12        3-package __init__.py + ops/**/*.py zero module-level __getattr__ (incl. control flow); static registry/init 0-HF contracts",
    "R13        flattened model/{dense,moe,compose} pure shims + no model-private dirs in module/",
    "R14        zero skip/xfail/SkipTest + Test*/SPEC/no-__test__=False conformance suites + M1/M2/op-tolerance allowlists",
    "R15        zero legacy shim / deleted 7-pkg imports and zero top-shim family config imports in xtuner/v1, _testing, all tests/",
    "CORE-DEEP-1 zero back-pointers (incl. setattr/__dict__) & private hook/HF attrs in deep modules + zero BaseModel HF proxies",
    "CORE-DEEP-2 moe_ffn.py L3 purity (zero deleted symbols, zero Callable/*_fn/*_callback/*hook* callbacks incl. MoEFFN.__init__)",
)


def run_all_checks(root: Path = ROOT, *, run_subprocess: bool = True) -> list[str]:
    repo = _RepoIndex(root)
    violations: list[str] = []
    for _label, checker, needs_subprocess in RULES:
        if needs_subprocess:
            violations.extend(checker(root, run_subprocess=run_subprocess, repo=repo))
        else:
            violations.extend(checker(root, repo))
    return sorted(set(violations))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Stage 2 model & ops 7-pillar boundary ratchet (stdlib-only).")
    parser.add_argument(
        "--skip-subprocess",
        action="store_true",
        help="Skip OPS-R6 blocked-deps subprocess import check (fast pre-commit mode).",
    )
    parser.add_argument(
        "--check-new-model-diff",
        metavar="BASE_REF",
        default=None,
        help=(
            "Check merge-base(<BASE_REF>, HEAD) diff (committed/staged/unstaged) plus untracked files "
            "for unauthorized read-only core-zone modifications."
        ),
    )
    args = parser.parse_args(argv)
    if args.check_new_model_diff is not None:
        violations = check_new_model_diff(ROOT, args.check_new_model_diff)
        if violations:
            print("\n".join(violations), file=sys.stderr)
            return 1
        print(
            "New-model diff boundary check passed against "
            f"{args.check_new_model_diff}: zero read-only core-zone modifications"
        )
        return 0
    run_subprocess = not args.skip_subprocess
    violations = run_all_checks(ROOT, run_subprocess=run_subprocess)
    if violations:
        print("\n".join(violations), file=sys.stderr)
        return 1
    mode = "fast (--skip-subprocess)" if not run_subprocess else "full (incl. blocked-deps subprocess)"
    print(f"Model & Ops 7-pillar architecture boundaries passed [{mode}]:")
    ops_r6_suffix = "" if run_subprocess else " (coverage AST; subprocess skipped)"
    for label in (
        PASS_LABELS[0],
        PASS_LABELS[1],
        PASS_LABELS[2],
        PASS_LABELS[3],
        PASS_LABELS[4],
        PASS_LABELS[5],
        f"OPS-R6     OpConformanceSpec coverage ({len(_constants._L1_OP_FAMILIES)} L1 + all L2 + concrete OpBackends) + ops/float8/L2 blocked-deps import safety{ops_r6_suffix}",
        *PASS_LABELS[6:],
    ):
        print(f"  PASS {label}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
