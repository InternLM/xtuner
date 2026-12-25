#!/usr/bin/env python3
# Copyright (c) OpenMMLab. All rights reserved.
"""Render a 3-color Mermaid Statechart from structured verification trace JSON.

Input JSON schema:
{
  "stages": [
    {"id": "N1", "label": "消息归一化 & 媒体收集", "next_edge": "解析完成"},
    {"id": "N2", "label": "image_wh 几何规划 & Cache", "next_edge": "尺寸合法"}
  ],
  "events": [
    {"stage": "N1", "trigger": "非标图块 [render过/collect崩]", "outcome": "violation", "summary": "双遍解析裂口（违规）"},
    {"stage": "N2", "trigger": "缺 image_wh [Cache=0]", "outcome": "policy", "summary": "缺尺寸缓存丢弃（策略）"}
  ]
}
"""

import argparse
import json
import sys
from pathlib import Path


def _esc(text: str) -> str:
    return text.replace('"', "'").replace("\n", "<br/>")


def render_mermaid(trace: dict) -> tuple[str, int, int]:
    stages = trace.get("stages", [])
    events = trace.get("events", [])
    lines = ["flowchart TD", '    S(("开始"))']

    normal_ids = ["S"]
    violation_ids = []
    policy_ids = []

    if stages:
        lines.append(f'    S --> {stages[0]["id"]}["{_esc(stages[0]["label"])}"]')

    for idx, stage in enumerate(stages):
        sid = stage["id"]
        normal_ids.append(sid)
        if idx + 1 < len(stages):
            nxt = stages[idx + 1]
            edge = _esc(stage.get("next_edge", "通过"))
            lines.append(f'    {sid} -- "{edge}" --> {nxt["id"]}["{_esc(nxt["label"])}"]')

    for e_idx, ev in enumerate(events, start=1):
        outcome = ev.get("outcome", "violation")
        if outcome == "normal":
            continue
        prefix = "R" if outcome == "violation" else "Y"
        nid = f"{prefix}{e_idx}"
        (violation_ids if outcome == "violation" else policy_ids).append(nid)
        trigger = _esc(ev["trigger"])
        summary = _esc(ev["summary"])
        lines.append(f'    {ev["stage"]} -- "{trigger}" --> {nid}["{summary}"]')

    lines.extend(
        [
            "",
            "    classDef normal fill:#f2f2f2,stroke:#b8b8b8,stroke-width:1.5px,color:#222222",
            "    classDef violation fill:#fad7d7,stroke:#c0392b,stroke-width:2px,color:#7a1c1c",
            "    classDef policy fill:#fff3cd,stroke:#d69e00,stroke-width:1.5px,color:#7a5200",
            f"    class {','.join(normal_ids)} normal",
        ]
    )
    if violation_ids:
        lines.append(f"    class {','.join(violation_ids)} violation")
    if policy_ids:
        lines.append(f"    class {','.join(policy_ids)} policy")

    return "\n".join(lines) + "\n", len(violation_ids), len(policy_ids)


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate 3-color Mermaid Statechart from trace JSON.")
    parser.add_argument("trace_json", type=Path, help="Path to verification trace JSON.")
    parser.add_argument("--out", type=Path, default=None, help="Output .mmd path (default: stdout).")
    parser.add_argument(
        "--fail-on-violation",
        action="store_true",
        help="Exit with code 2 when any red violation node exists.",
    )
    args = parser.parse_args()

    trace = json.loads(args.trace_json.read_text(encoding="utf-8"))
    mermaid, n_viol, n_policy = render_mermaid(trace)

    if args.out is not None:
        args.out.write_text(mermaid, encoding="utf-8")
        print(f"Wrote Statechart to {args.out} (violations={n_viol}, policy={n_policy})", file=sys.stderr)
    else:
        print(mermaid, end="")

    if args.fail_on_violation and n_viol > 0:
        print(f"FAIL: {n_viol} red violation(s) remain; fix before PR.", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
