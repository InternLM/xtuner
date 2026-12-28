#!/usr/bin/env python3
# Copyright (c) OpenMMLab. All rights reserved.
"""Render a policy-verified 3-color Mermaid Statechart from trace JSON.

Supports 4 strict outcomes:
- `normal`: counted in stage pass badges (never silently dropped without visibility)
- `violation`: rendered RED; fails `--fail-on-violation`
- `policy_candidate`: rendered YELLOW (pending human sign-off); fails `--fail-on-violation`
- `policy_approved`: rendered YELLOW only if `policy_id` is `status: approved` in `--policy`;
  otherwise automatically escalated to RED `violation`!
"""

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path


VALID_OUTCOMES = {"normal", "violation", "policy_approved", "policy_candidate"}


def _esc_label(text: str, max_len: int = 84) -> str:
    clean = " ".join(text.replace("\n", " ").split())
    clean = (
        clean.replace('"', "'")
        .replace("|", "/")
        .replace("[", "(")
        .replace("]", ")")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )
    if len(clean) > max_len:
        clean = clean[: max_len - 1] + "…"
    return clean


def _stable_node_id(prefix: str, key: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9_]", "_", key)[:24].strip("_")
    digest = hashlib.sha1(key.encode("utf-8")).hexdigest()[:6]
    return f"{prefix}_{slug}_{digest}" if slug else f"{prefix}_{digest}"


def _load_approved_policies(policy_path: Path | None) -> set[str]:
    if policy_path is None:
        return set()
    text = policy_path.read_text(encoding="utf-8")
    # Zero-dependency parse for `id: "..."` + `status: "approved"` blocks (works with or without PyYAML).
    try:
        import yaml  # type: ignore

        data = yaml.safe_load(text) or {}
        entries = data.get("policies", []) if isinstance(data, dict) else []
        return {str(e["id"]) for e in entries if isinstance(e, dict) and e.get("status") == "approved" and "id" in e}
    except Exception:
        approved: set[str] = set()
        current_id: str | None = None
        for line in text.splitlines():
            m_id = re.match(r'\s*-\s*id:\s*["\']?([^"\'#\s]+)', line)
            if m_id:
                current_id = m_id.group(1)
                continue
            m_st = re.match(r'\s*status:\s*["\']?([^"\'#\s]+)', line)
            if m_st and current_id is not None:
                if m_st.group(1) == "approved":
                    approved.add(current_id)
                current_id = None
        return approved


def render_mermaid(trace: dict, approved_policies: set[str], enforce_policy: bool) -> tuple[str, int, int, int]:
    stages = trace.get("stages", [])
    events = trace.get("events", [])
    stage_stats: dict[str, dict[str, int]] = {s["id"]: {"normal": 0, "violation": 0, "policy": 0} for s in stages}

    normalized_events: list[tuple[str, str, str, str, str]] = []
    n_viol = 0
    n_pending = 0
    n_approved = 0

    for idx, ev in enumerate(events):
        outcome = ev.get("outcome", "violation")
        if outcome not in VALID_OUTCOMES:
            raise ValueError(f"Event #{idx} has invalid outcome {outcome!r}; expected one of {sorted(VALID_OUTCOMES)}")
        sid = ev["stage"]
        if sid not in stage_stats:
            stage_stats[sid] = {"normal": 0, "violation": 0, "policy": 0}

        if outcome == "normal":
            stage_stats[sid]["normal"] += 1
            continue

        policy_id = ev.get("policy_id")
        if outcome == "policy_approved":
            if enforce_policy and (not policy_id or policy_id not in approved_policies):
                # Escalate unapproved policy claims to red violation so AI cannot bypass the gate.
                effective = "violation"
                summary = f"(UNAPPROVED POLICY) {ev['summary']}"
            else:
                effective = "policy_approved"
                summary = ev["summary"]
        elif outcome == "policy_candidate":
            effective = "policy_candidate"
            summary = f"(PENDING) {ev['summary']}"
        else:
            effective = "violation"
            summary = ev["summary"]

        if effective == "violation":
            n_viol += 1
            stage_stats[sid]["violation"] += 1
        elif effective == "policy_candidate":
            n_pending += 1
            stage_stats[sid]["policy"] += 1
        else:
            n_approved += 1
            stage_stats[sid]["policy"] += 1

        stable_key = str(ev.get("case_id") or f"{sid}:{ev.get('trigger', idx)}")
        normalized_events.append((effective, sid, stable_key, ev["trigger"], summary))

    lines = ["flowchart TD", '    S(("开始"))']
    normal_ids = ["S"]
    warn_stage_ids: list[str] = []
    violation_ids: list[str] = []
    approved_policy_ids: list[str] = []
    pending_policy_ids: list[str] = []
    used_node_ids: set[str] = set()

    def _stage_label(stage: dict) -> str:
        st = stage_stats[stage["id"]]
        badge = f"pass={st['normal']}"
        if st["violation"]:
            badge += f", red={st['violation']}"
        if st["policy"]:
            badge += f", policy={st['policy']}"
        return f"{_esc_label(stage['label'], 60)}<br/>({badge})"

    if stages:
        lines.append(f'    S --> {stages[0]["id"]}["{_stage_label(stages[0])}"]')

    for idx, stage in enumerate(stages):
        sid = stage["id"]
        if stage_stats[sid]["violation"] > 0:
            warn_stage_ids.append(sid)
        else:
            normal_ids.append(sid)
        if idx + 1 < len(stages):
            nxt = stages[idx + 1]
            edge = _esc_label(stage.get("next_edge", "通过"), 40)
            lines.append(f'    {sid} -- "{edge}" --> {nxt["id"]}["{_stage_label(nxt)}"]')

    for effective, sid, stable_key, trigger, summary in normalized_events:
        prefix = "R" if effective == "violation" else ("YP" if effective == "policy_candidate" else "Y")
        nid = _stable_node_id(prefix, stable_key)
        suffix = 2
        while nid in used_node_ids:
            nid = f"{_stable_node_id(prefix, stable_key)}_{suffix}"
            suffix += 1
        used_node_ids.add(nid)
        if effective == "violation":
            violation_ids.append(nid)
        elif effective == "policy_candidate":
            pending_policy_ids.append(nid)
        else:
            approved_policy_ids.append(nid)
        lines.append(f'    {sid} -- "{_esc_label(trigger, 56)}" --> {nid}["{_esc_label(summary, 84)}"]')

    lines.extend(
        [
            "",
            "    classDef normal fill:#f2f2f2,stroke:#b8b8b8,stroke-width:1.5px,color:#222222",
            "    classDef stageWarn fill:#fff5f5,stroke:#d9534f,stroke-width:1.5px,color:#222222",
            "    classDef violation fill:#fad7d7,stroke:#c0392b,stroke-width:2px,color:#7a1c1c",
            "    classDef policy fill:#fff3cd,stroke:#d69e00,stroke-width:1.5px,color:#7a5200",
            "    classDef pendingPolicy fill:#fff9db,stroke:#d69e00,stroke-width:1.5px,stroke-dasharray: 5 5,color:#7a5200",
            f"    class {','.join(normal_ids)} normal",
        ]
    )
    if warn_stage_ids:
        lines.append(f"    class {','.join(warn_stage_ids)} stageWarn")
    if violation_ids:
        lines.append(f"    class {','.join(violation_ids)} violation")
    if approved_policy_ids:
        lines.append(f"    class {','.join(approved_policy_ids)} policy")
    if pending_policy_ids:
        lines.append(f"    class {','.join(pending_policy_ids)} pendingPolicy")

    return "\n".join(lines) + "\n", n_viol, n_pending, n_approved


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Generate policy-verified 3-color Mermaid Statechart from trace JSON."
    )
    parser.add_argument("trace_json", type=str, help="Path to verification trace JSON (or '-' for stdin).")
    parser.add_argument("--policy", type=Path, default=None, help="Path to policy.yaml to verify approved policy IDs.")
    parser.add_argument("--out", type=Path, default=None, help="Output .mmd path (default: stdout).")
    parser.add_argument(
        "--fail-on-violation",
        action="store_true",
        help="Exit with code 2 when any red violation or unapproved policy_candidate exists.",
    )
    args = parser.parse_args()

    raw = sys.stdin.read() if args.trace_json == "-" else Path(args.trace_json).read_text(encoding="utf-8")
    trace = json.loads(raw)
    approved = _load_approved_policies(args.policy)
    # Fail-closed when --fail-on-violation is requested or --policy is supplied.
    enforce_policy = args.policy is not None or args.fail_on_violation
    mermaid, n_viol, n_pending, n_approved = render_mermaid(trace, approved, enforce_policy=enforce_policy)

    if args.out is not None:
        args.out.write_text(mermaid, encoding="utf-8")
        print(
            f"Wrote Statechart to {args.out} (violations={n_viol}, pending_policy={n_pending}, approved_policy={n_approved})",
            file=sys.stderr,
        )
    else:
        print(mermaid, end="")

    if args.fail_on_violation and (n_viol > 0 or n_pending > 0):
        print(
            f"FAIL: {n_viol} red violation(s) and {n_pending} pending policy choice(s) remain.",
            file=sys.stderr,
        )
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
