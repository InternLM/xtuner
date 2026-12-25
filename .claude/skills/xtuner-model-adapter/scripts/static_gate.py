#!/usr/bin/env python3
# Copyright (c) OpenMMLab. All rights reserved.
"""Lightweight static gate for XTuner model-adapter PRs.

Checks changed Python files for high-signal anti-patterns:
1. Unilateral length check (`shape[1] < len(...)`) that silently slices overlong tensors.
2. Disclaimer workaround comments (temporary hack / fallback-for-now notes).
3. Model-name string branching inside shared collator / base_mllm_tokenize_fn modules.
"""

import io
import re
import sys
import tokenize
from pathlib import Path


SHARED_MODEL_AGNOSTIC_FILES = {"collator.py", "base_mllm_tokenize_fn.py"}

UNILATERAL_LEN_RE = re.compile(r"\.shape\[\s*1\s*\]\s*<\s*len\(")
DISCLAIMER_COMMENT_RE = re.compile(
    r"\b(fallback for now|temporary hack|workaround for now|ignore for now)\b",
    re.IGNORECASE,
)
MODEL_BRANCH_RE = re.compile(
    r'\b(?:if|elif)\b[^\n]*(?:==|!=|\bin\b)[^\n]*["\'](?:deepseek|glm|qwen|internvl)[^"\']*["\']',
    re.IGNORECASE,
)


def check_file(path: Path) -> list[str]:
    findings: list[str] = []
    if not path.is_file() or path.suffix != ".py":
        return findings
    text = path.read_text(encoding="utf-8", errors="replace")
    lines = text.splitlines()
    is_shared = path.name in SHARED_MODEL_AGNOSTIC_FILES

    for lineno, line in enumerate(lines, start=1):
        if UNILATERAL_LEN_RE.search(line):
            findings.append(
                f"{path}:{lineno}: [unilateral-length-check] Avoid unilateral `shape[1] < len(...)`; "
                "check strict equality (`!=`) or explicit truncated length."
            )
        if is_shared and MODEL_BRANCH_RE.search(line):
            findings.append(
                f"{path}:{lineno}: [shared-model-branch] Avoid model-specific string branching in shared {path.name}; "
                "drive behavior via ModelAdapterSpec / field-spec table."
            )

    try:
        for tok in tokenize.generate_tokens(io.StringIO(text).readline):
            if tok.type == tokenize.COMMENT and DISCLAIMER_COMMENT_RE.search(tok.string):
                findings.append(
                    f"{path}:{tok.start[0]}: [disclaimer-comment] Do not leave disclaimer workaround comments; "
                    "fix root cause or register explicit rule in policy.yaml."
                )
    except tokenize.TokenError:
        pass

    return findings


def main() -> int:
    if len(sys.argv) < 2:
        print("Usage: static_gate.py <file1.py> [file2.py ...]", file=sys.stderr)
        return 1
    all_findings: list[str] = []
    for arg in sys.argv[1:]:
        all_findings.extend(check_file(Path(arg)))
    if all_findings:
        for item in all_findings:
            print(item)
        print(f"\nstatic_gate: {len(all_findings)} violation(s) found.", file=sys.stderr)
        return 1
    print(f"static_gate: PASS ({len(sys.argv) - 1} file(s) checked, 0 violations).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
