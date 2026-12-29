#!/usr/bin/env python3
# Copyright (c) OpenMMLab. All rights reserved.
"""AST + tokenize static gate for XTuner model-adapter PRs.

Checks modified Python files for high-signal anti-patterns learned from real adaptations:
1. Unilateral length check (comparing tensor dim 0/1 `< len(...)` without strict equality).
2. `dict.get("content_blocks", fallback)` 2-arg trap (fails when key exists with value `None`).
3. Unversioned `@lru_cache` on a single-argument `tokenizer` helper (stale after `add_tokens`).
4. Model-name string branching inside shared model-agnostic dataset/collator modules.
5. Disclaimer workaround comments (English & Chinese) on real comment tokens.
"""

import ast
import io
import json
import re
import sys
import tokenize
from pathlib import Path


SHARED_MODEL_AGNOSTIC_FILES = {
    "collator.py",
    "base_mllm_tokenize_fn.py",
    "openai.py",
    "token_stats.py",
    "vlm_jsonl.py",
}

UNILATERAL_LEN_RE = re.compile(
    r"(?:\.(?:shape\[\s*[01]\s*\]|size\(\s*[01]\s*\))\s*<\s*len\(|len\([^)]+\)\s*>\s*[^\n]+\.(?:shape\[\s*[01]\s*\]|size\(\s*[01]\s*\)))"
)
DISCLAIMER_COMMENT_RE = re.compile(
    r"(?:\b(fallback for now|temporary hack|workaround for now|ignore for now)\b|临时兼容|先绕一下|暂时兜底)",
    re.IGNORECASE,
)
MODEL_NAME_RE = re.compile(r"(?:deepseek|glm|qwen|internvl)", re.IGNORECASE)


def _is_lru_cache_decorator(node: ast.expr) -> bool:
    target = node.func if isinstance(node, ast.Call) else node
    if isinstance(target, ast.Name):
        return target.id in ("lru_cache", "cache")
    if isinstance(target, ast.Attribute):
        return target.attr in ("lru_cache", "cache")
    return False


def _ast_checks(path: Path, tree: ast.AST, is_shared: bool) -> list[dict]:
    findings: list[dict] = []
    for node in ast.walk(tree):
        # Rule 2: dict.get("content_blocks", default) fails silently or crashes when content_blocks=None
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "get"
            and len(node.args) >= 2
            and isinstance(node.args[0], ast.Constant)
            and node.args[0].value == "content_blocks"
        ):
            findings.append(
                {
                    "file": str(path),
                    "line": node.lineno,
                    "rule": "content-blocks-none-trap",
                    "message": (
                        "Avoid 2-arg `.get('content_blocks', default)`: when `content_blocks=None` it returns `None` "
                        "instead of falling back to `content`. Read `.get('content_blocks')` then check `is None`."
                    ),
                }
            )

        # Rule 3: @lru_cache/@cache on def fn(tokenizer) without vocab_size / added_len version key
        if isinstance(node, ast.FunctionDef) and any(_is_lru_cache_decorator(d) for d in node.decorator_list):
            arg_names = [a.arg for a in (*node.args.args, *node.args.kwonlyargs)]
            if len(arg_names) == 1 and "tok" in arg_names[0].lower():
                findings.append(
                    {
                        "file": str(path),
                        "line": node.lineno,
                        "rule": "unversioned-tokenizer-lru-cache",
                        "message": (
                            f"`@lru_cache` on `{node.name}({arg_names[0]})` lacks vocab/added_token version args; "
                            "`tokenizer.add_tokens()` will serve stale cached snapshots."
                        ),
                    }
                )

        # Rule 4: Model-name string branching in shared modules
        if is_shared and isinstance(node, ast.If):
            test_src = ast.unparse(node.test)
            if MODEL_NAME_RE.search(test_src) and any(
                isinstance(sub, ast.Constant) and isinstance(sub.value, str) and MODEL_NAME_RE.search(sub.value)
                for sub in ast.walk(node.test)
            ):
                findings.append(
                    {
                        "file": str(path),
                        "line": node.lineno,
                        "rule": "shared-model-branch",
                        "message": (
                            f"Model-specific string branching in shared `{path.name}` (`{test_src[:80]}`); "
                            "prefer ModelAdapterSpec / field-spec dispatch."
                        ),
                    }
                )

    return findings


def check_file(path: Path) -> list[dict]:
    findings: list[dict] = []
    if not path.exists():
        return [
            {
                "file": str(path),
                "line": 1,
                "rule": "missing-file",
                "message": f"Target file does not exist: {path}",
            }
        ]
    if not path.is_file() or path.suffix != ".py":
        return findings
    text = path.read_text(encoding="utf-8", errors="replace")
    lines = text.splitlines()
    is_shared = path.name in SHARED_MODEL_AGNOSTIC_FILES

    for lineno, line in enumerate(lines, start=1):
        if UNILATERAL_LEN_RE.search(line):
            findings.append(
                {
                    "file": str(path),
                    "line": lineno,
                    "rule": "unilateral-length-check",
                    "message": "Avoid unilateral `shape[1] < len(...)`; check strict equality (`!=`) or explicit truncated length.",
                }
            )

    try:
        tree = ast.parse(text, filename=str(path))
    except SyntaxError as exc:
        findings.append(
            {
                "file": str(path),
                "line": exc.lineno or 1,
                "rule": "syntax-error",
                "message": f"Failed to parse Python file: {exc.msg}",
            }
        )
    else:
        findings.extend(_ast_checks(path, tree, is_shared))

    try:
        for tok in tokenize.generate_tokens(io.StringIO(text).readline):
            if tok.type == tokenize.COMMENT and DISCLAIMER_COMMENT_RE.search(tok.string):
                findings.append(
                    {
                        "file": str(path),
                        "line": tok.start[0],
                        "rule": "disclaimer-comment",
                        "message": "Do not leave disclaimer workaround comments; fix root cause or register explicit rule in policy.yaml.",
                    }
                )
    except tokenize.TokenError as exc:
        findings.append(
            {
                "file": str(path),
                "line": 1,
                "rule": "tokenize-error",
                "message": f"Failed to tokenize Python file: {exc}",
            }
        )

    return findings


def main() -> int:
    as_json = "--json" in sys.argv
    files = [Path(arg) for arg in sys.argv[1:] if arg != "--json"]
    if not files:
        print("Usage: static_gate.py [--json] <file1.py> [file2.py ...]", file=sys.stderr)
        return 1

    all_findings: list[dict] = []
    for path in files:
        all_findings.extend(check_file(path))

    if as_json:
        print(json.dumps({"checked_files": len(files), "violations": all_findings}, ensure_ascii=False, indent=2))
    elif all_findings:
        for item in all_findings:
            print(f"{item['file']}:{item['line']}: [{item['rule']}] {item['message']}")
        print(f"\nstatic_gate: {len(all_findings)} violation(s) found.", file=sys.stderr)
    else:
        print(f"static_gate: PASS ({len(files)} file(s) checked, 0 violations).")

    return 1 if all_findings else 0


if __name__ == "__main__":
    raise SystemExit(main())
