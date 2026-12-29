#!/usr/bin/env python3
# Copyright (c) OpenMMLab. All rights reserved.
"""Scan an official Hugging Face model snapshot and emit L0 contract facts.

Handles HF symlinked blobs cleanly and extracts:
- config.json vision & special-token constants
- tokenizer.json added_tokens grouped into {grounding, task, image, control, other}
- available oracle files (encoding/encoding.py, chat_template.jinja, inference/image_processor.py)
- official golden fixtures (encoding/tests/test_input_*.json)
"""

import argparse
import json
import re
import sys
from pathlib import Path


GROUNDING_RE = re.compile(
    r"[<｜|]/(?:box|point|polygon|ref|bbox|quad)[>｜|]|[<｜|](?:box|point|polygon|ref|bbox|quad)[>｜|]", re.IGNORECASE
)
TASK_RE = re.compile(r"[<｜|](?:action|query|authority|domain|title|read_url)[>｜|]", re.IGNORECASE)
IMAGE_RE = re.compile(r"(image|video|vision|img_)", re.IGNORECASE)
CONTROL_RE = re.compile(
    r"(begin[_▁]of[_▁]sentence|end[_▁]of[_▁]sentence|bos|eos|pad|system|user|assistant|think|dsml|tool|reminder|observation)",
    re.IGNORECASE,
)


def classify_token(content: str) -> str:
    low = content.lower()
    if GROUNDING_RE.search(low):
        return "grounding"
    if IMAGE_RE.search(low):
        return "image"
    if TASK_RE.search(low) and ("｜" in content or "|" in content or "<" in content):
        return "task"
    if CONTROL_RE.search(low):
        return "control"
    return "other"


def scan_snapshot(snapshot_dir: Path) -> dict:
    snapshot_dir = snapshot_dir.resolve()
    result: dict = {
        "snapshot_dir": str(snapshot_dir),
        "oracle_files": {},
        "golden_fixtures": [],
        "config_vision_and_tokens": {},
        "added_tokens_grouped": {"control": [], "grounding": [], "task": [], "image": [], "other_count": 0},
    }

    for rel in (
        "encoding/encoding.py",
        "encoding/test_encoding.py",
        "chat_template.jinja",
        "inference/image_processor.py",
        "tokenizer_config.json",
        "tokenizer.json",
        "config.json",
    ):
        p = snapshot_dir / rel
        if p.exists():
            result["oracle_files"][rel] = str(p)

    tests_dir = snapshot_dir / "encoding" / "tests"
    if tests_dir.is_dir():
        result["golden_fixtures"] = sorted(str(p) for p in tests_dir.glob("test_input_*.json"))
        result["golden_outputs"] = sorted(str(p) for p in tests_dir.glob("test_output_*.txt"))
    examples_dir = snapshot_dir / "inference" / "examples"
    if examples_dir.is_dir():
        result["inference_examples"] = sorted(str(p) for p in examples_dir.iterdir() if p.is_file())

    cfg_path = snapshot_dir / "config.json"
    if cfg_path.is_file():
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        keep_keys = [
            "model_type",
            "bos_token_id",
            "eos_token_id",
            "pad_token_id",
            "image_token_id",
            "video_token_id",
            "vision_config",
            "image_size",
            "patch_size",
            "downsample_ratio",
            "min_pixels",
            "max_pixels",
            "max_image_tokens",
            "max_wh_ratio",
        ]
        result["config_vision_and_tokens"] = {k: cfg[k] for k in keep_keys if k in cfg}

    tok_path = snapshot_dir / "tokenizer.json"
    if tok_path.is_file():
        tok = json.loads(tok_path.read_text(encoding="utf-8"))
        groups = result["added_tokens_grouped"]
        for entry in tok.get("added_tokens", []):
            content = entry.get("content", "")
            bucket = classify_token(content)
            item = {"id": entry.get("id"), "content": content, "special": bool(entry.get("special", False))}
            if bucket == "other":
                groups["other_count"] += 1
            else:
                groups[bucket].append(item)

    return result


def main() -> int:
    parser = argparse.ArgumentParser(description="Discover official HF snapshot contract facts.")
    parser.add_argument("snapshot_dir", type=Path, help="Path to local HF snapshot directory.")
    parser.add_argument("--out", type=Path, default=None, help="Output JSON path (default: stdout).")
    args = parser.parse_args()

    if not args.snapshot_dir.exists():
        print(f"ERROR: snapshot_dir does not exist: {args.snapshot_dir}", file=sys.stderr)
        return 1

    data = scan_snapshot(args.snapshot_dir)
    text = json.dumps(data, ensure_ascii=False, indent=2) + "\n"
    if args.out is not None:
        args.out.write_text(text, encoding="utf-8")
        g = data["added_tokens_grouped"]
        print(
            f"Wrote official ref summary to {args.out} "
            f"(fixtures={len(data['golden_fixtures'])}, control={len(g['control'])}, "
            f"grounding={len(g['grounding'])}, task={len(g['task'])}, image={len(g['image'])})",
            file=sys.stderr,
        )
    else:
        print(text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
