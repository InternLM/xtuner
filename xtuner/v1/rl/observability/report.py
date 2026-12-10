"""Read journals without changing them; denominators are unique run/SID
pairs."""

from __future__ import annotations

import json
import math
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable, TypedDict


class _ScoreCounts(TypedDict):
    scored: int
    solved: int
    rate: float | None


def read_report(root: str | Path, *, success_threshold: float = 1.0, session_id: str | None = None) -> dict[str, Any]:
    events, seen = [], set()
    malformed = 0
    for path in sorted(Path(root).rglob("events.*.jsonl")):
        # A crash may truncate a multibyte character as well as the JSON value.
        # Decode each line inside the same boundary, retaining all intact events.
        with path.open("rb") as source:
            for line in source:
                try:
                    event = json.loads(line)
                except (UnicodeDecodeError, json.JSONDecodeError):
                    malformed += 1
                    continue
                if session_id is not None and str(event.get("session_id")) != session_id:
                    continue
                if event["event_id"] not in seen:
                    seen.add(event["event_id"])
                    events.append(event)
    return summarize(events, success_threshold=success_threshold, malformed=malformed)


def summarize(
    events: Iterable[dict[str, Any]], *, success_threshold: float = 1.0, malformed: int = 0
) -> dict[str, Any]:
    attempts: dict[tuple[str, str], dict[str, Any]] = {}
    timings: dict[str, list[float]] = defaultdict(list)
    phase_errors: dict[str, Counter] = defaultdict(Counter)
    phase_codes: dict[str, Counter] = defaultdict(Counter)
    model_events = []
    expiry_transitions = 0
    for event in sorted(events, key=lambda item: item["time"]):
        name, data = event["event"], event["data"]
        if name == "phase_finished":
            value = data["duration_s"]
            if value >= 0 and math.isfinite(value):
                timings[data["phase"]].append(value)
            phase_errors[data["phase"]][data["status"]] += 1
            if data.get("error"):
                phase_codes[data["phase"]][data["error"].get("code", data["error"].get("type", "unknown"))] += 1
        if name == "model_request":
            model_events.append(event)
        if event.get("session_id") is None:
            continue
        key = (event.get("run_id", ""), str(event["session_id"]))
        row = attempts.setdefault(
            key,
            {
                "session_id": key[1],
                "run_id": key[0],
                "task_key": event.get("task_key"),
                "group_id": event.get("group_id"),
                "started": False,
                "terminals": 0,
                "status": "untracked",
                "resources": [],
                "jobs": {},
                "request_ids": [],
                "model_request_ids": [],
                "admission": {},
                "creation": {},
                "cleanup": None,
                "http_summary": None,
                "http_errors": [],
                "command_status_observations": [],
                "runtime_failures": {},
            },
        )
        if name == "attempt_started":
            row["started"] = True
            row["status"] = "in_flight"
            row["started_at"] = event["time"]
            row.update({key: event.get(key) for key in ("task_key", "group_id", "dispatch_mode")})
        elif name == "attempt_finished":
            row["terminals"] += 1
            row.update(data)
        elif name in {"trial_started", "trial_submitted"}:
            row["ray_task_id"] = data.get("ray_task_id")
            if name == "trial_submitted":
                row["ray_job_id"] = data.get("ray_job_id")
            row[name + "_at"] = event["time"]
            if data.get("ray_node_id"):
                row["ray_node_id"] = data["ray_node_id"]
        elif name == "resource_create_started":
            row["creation"].setdefault(data["operation_id"], {**data, "status": "in_flight"})
        elif name == "resource_create_finished":
            row["creation"][data["operation_id"]] = data
            if data["status"] == "known":
                row["resources"].append(data)
        elif name == "cleanup_finished":
            row["cleanup"] = data
        elif name == "sandbox_http_summary":
            row["http_summary"] = data["operations"]
        elif name == "sandbox_http_response":
            row["http_errors"].append(data)
        elif name == "sandbox_command_status":
            row["command_status_observations"].append(data)
        elif name == "sandbox_failed":
            row["runtime_failures"][data["sandbox_id"]] = data
        elif name in {"job_created", "job_started", "job_launched", "job_finished"}:
            row["jobs"].setdefault(data["job_id"], {}).update(data)
        elif name == "model_request" and data["request_id"] is not None:
            # Failed Trials can have model calls but no exported training trace.
            row["model_request_ids"].append(data["request_id"])
        elif name == "trace_exported":
            row.update(
                {
                    key: data[key]
                    for key in (
                        "request_ids",
                        "model_version_min",
                        "model_version_max",
                        "segments",
                        "trace_input_tokens",
                        "supervised_tokens",
                    )
                    if key in data
                }
            )
        elif name == "admission_decided":
            row["admission"][data["stage"]] = data
            expiry_transitions += data["stage"] == "expiry"
        if name in {"phase_started", "phase_finished"}:
            row["last_phase"] = {"name": data["phase"], "event": name, "at": event["time"]}
        row["last_event"] = name
        row["last_time"] = event["time"]

    counts = Counter(
        started=0,
        finished=0,
        completed=0,
        failed=0,
        timeout=0,
        cancelled=0,
        node_lost=0,
        worker_lost=0,
        unknown=0,
        in_flight=0,
    )
    failures_phase: Counter[str] = Counter()
    failures_code: Counter[str] = Counter()
    scores: _ScoreCounts = {"scored": 0, "solved": 0, "rate": None}
    admitted_scores: _ScoreCounts = {"scored": 0, "solved": 0, "rate": None}
    group_scores: _ScoreCounts = {"scored": 0, "solved": 0, "rate": None}
    admissions: dict[str, dict[str, Any]] = {}
    creation = Counter(known=0, failed=0, unknown=0, in_flight=0)
    creation_by_image: dict[str, Counter[str]] = defaultdict(
        lambda: Counter(known=0, failed=0, unknown=0, in_flight=0)
    )
    cleanup_attempts = Counter(confirmed=0, incomplete=0, not_reported=0)
    cleanup_resources = Counter(deleted=0, remaining=0, unknown_creates=0, unconfirmed_known=0, active_known=0)
    duplicates = 0
    grouped: dict[str, dict[str, list[dict[str, Any]]]] = {
        "by_task": defaultdict(list),
        "by_image": defaultdict(list),
    }
    for row in attempts.values():
        last_state = (
            row["status"]
            if row["terminals"]
            else (
                "running"
                if row.get("trial_started_at") or row["creation"] or row["jobs"]
                else "queued"
                if row.get("ray_task_id")
                else "waiting_dispatch"
            )
        )
        row["liveness"] = {"last_known_state": last_state, "verified_now": False}
        if not row["started"]:
            continue
        grouped["by_task"]["/".join(row["task_key"] or ["unknown"])].append(row)
        for image in {operation["image"] for operation in row["creation"].values()}:
            grouped["by_image"][image].append(row)
        counts["started"] += 1
        counts["finished"] += bool(row["terminals"])
        counts[row["status"]] += 1
        duplicates += max(0, row["terminals"] - 1)
        error = row.get("error")
        if error:
            failures_phase[error.get("phase", "unknown")] += 1
            failures_code[error.get("code", error.get("type", "unknown"))] += 1
        score = row.get("score")
        if score is not None and math.isfinite(score):
            scores["scored"] += 1
            scores["solved"] += score >= success_threshold
        for stage, decision in row["admission"].items():
            target = admissions.setdefault(stage, {"accepted": 0, "rejected": 0, "reasons": Counter()})
            target["accepted" if decision["accepted"] else "rejected"] += 1
            target["reasons"][decision["reason"]] += 1
        group = row["admission"].get("group")
        if group and group["accepted"] and score is not None:
            group_scores["scored"] += 1
            group_scores["solved"] += score >= success_threshold
        final = row["admission"].get("train")
        if final and final["accepted"] and score is not None:
            admitted_scores["scored"] += 1
            admitted_scores["solved"] += score >= success_threshold
        for operation in row["creation"].values():
            if row["terminals"] and operation["status"] == "in_flight":
                operation["status"] = "unknown"
            creation[operation["status"]] += 1
            creation_by_image[operation["image"]][operation["status"]] += 1
        cleanup = row["cleanup"]
        if cleanup is None:
            cleanup_attempts["not_reported"] += 1
            cleanup_resources["unconfirmed_known" if row["terminals"] else "active_known"] += len(
                {res["sandbox_id"] for res in row["resources"]}
            )
            cleanup_resources["unknown_creates"] += sum(op["status"] == "unknown" for op in row["creation"].values())
        else:
            incomplete = bool(cleanup["remaining_ids"] or cleanup["unknown_creates"] or cleanup["errors"])
            cleanup_attempts["incomplete" if incomplete else "confirmed"] += 1
            cleanup_resources["deleted"] += len(cleanup["deleted_ids"])
            cleanup_resources["remaining"] += len(cleanup["remaining_ids"])
            cleanup_resources["unknown_creates"] += len(cleanup["unknown_creates"])
    for view in (scores, group_scores, admitted_scores):
        view["rate"] = view["solved"] / view["scored"] if view["scored"] else None
    execution_groups: dict[str, dict[str, dict[str, Any]]] = {}
    for dimension, groups in grouped.items():
        execution_groups[dimension] = {}
        for label, rows in groups.items():
            outcomes = Counter({key: 0 for key in counts})
            codes: Counter[str] = Counter()
            for row in rows:
                outcomes["started"] += 1
                outcomes["finished"] += bool(row["terminals"])
                outcomes[row["status"]] += 1
                if row.get("error"):
                    codes[row["error"]["code"]] += 1
            execution_groups[dimension][label] = {
                "attempts": dict(outcomes),
                "failure_codes": dict(codes),
                "completion_rate": outcomes["completed"] / outcomes["finished"] if outcomes["finished"] else None,
            }
    creation_views: dict[str | None, dict[str, Any]] = {}
    for image, operations in [(None, creation), *creation_by_image.items()]:
        resolved = operations["known"] + operations["failed"]
        total = sum(operations.values())
        creation_views[image] = {
            "operations": dict(operations),
            "failure_rate": operations["failed"] / resolved if resolved else None,
            "unknown_rate": operations["unknown"] / total if total else None,
        }
    creation_view = creation_views.pop(None)
    creation_view["by_image"] = creation_views

    queue_clock_skew = 0
    for row in attempts.values():
        if "trial_submitted_at" in row and "trial_started_at" in row:
            elapsed = row["trial_started_at"] - row["trial_submitted_at"]
            row["queue_and_start_s"] = elapsed if elapsed >= 0 else None
            if elapsed < 0:
                queue_clock_skew += 1
            else:
                timings["dispatch/queue_and_start"].append(elapsed)
                phase_errors["dispatch/queue_and_start"]["completed"] += 1
    timing_report = {}
    for phase, values in timings.items():
        values.sort()

        def quantile(q):
            offset = (len(values) - 1) * q
            low = int(offset)
            return values[low] + (values[min(low + 1, len(values) - 1)] - values[low]) * (offset - low)

        timing_report[phase] = {
            "count": len(values),
            "mean_s": sum(values) / len(values),
            "min_s": values[0],
            "max_s": values[-1],
            "p50_s": quantile(0.5),
            "p95_s": quantile(0.95),
            "p99_s": quantile(0.99),
            "inclusive": True,
            "outcomes": dict(phase_errors[phase]),
            "failure_codes": dict(phase_codes[phase]),
        }
    run_ids = {key[0] for key in attempts}
    model_counts = Counter(completed=0, failed=0, cancelled=0, rejected=0)
    versions: Counter[str] = Counter()
    model_tokens = Counter(input_tokens=0, generated_tokens=0)
    for event in model_events:
        data = event["data"]
        model_counts[data["status"]] += 1
        if data["model_version"] is not None:
            versions[str(data["model_version"])] += 1
        for field in model_tokens:
            model_tokens[field] += data.get(field) or 0
    tracked = [row for row in attempts.values() if row["started"]]
    window_start = min((row["started_at"] for row in tracked), default=None)
    window_end = max((row["last_time"] for row in tracked), default=None)
    if counts["in_flight"]:
        window_end = time.time()
    duration = window_end - window_start if window_start is not None else 0
    http_status: Counter[str] = Counter()
    command_status: Counter[str] = Counter()
    http_operations: dict[str, dict[str, Any]] = {}
    http_affected: dict[str, set[tuple[str, str]]] = defaultdict(set)
    command_samples: list[dict[str, Any]] = []
    runtime_failures: list[dict[str, Any]] = []
    artifacts = Counter(indexed_jobs=0, recorded_files=0, write_failures=0)
    summarized = 0
    for key, row in attempts.items():
        for job in row["jobs"].values():
            artifacts["indexed_jobs"] += "artifact_paths" in job
            artifacts["recorded_files"] += len(job.get("artifact_paths", {}))
            artifacts["write_failures"] += len(job.get("artifact_errors", {}))
        resource_names = {item["sandbox_id"]: item["resource_name"] for item in row["resources"]}
        runtime_failures.extend(
            {
                "run_id": key[0],
                "session_id": key[1],
                "resource_name": data.get("resource_name") or resource_names.get(data["sandbox_id"], "unknown"),
                **data,
            }
            for data in row["runtime_failures"].values()
        )
        summary = row["http_summary"]
        summarized += summary is not None
        if summary is None:
            summary = {}
            # A running/lost Trial may not have flushed its summary. These
            # immediate error records are a lower bound, not a total-call rate.
            for error in row["http_errors"]:
                op = summary.setdefault(error["operation"], {"status_counts": Counter()})
                op["status_counts"][str(error["status"])] += 1
        for operation, metrics in summary.items():
            target = http_operations.setdefault(
                operation,
                {
                    "status_counts": Counter(),
                    "response_headers_count": 0,
                    "response_headers_total_s": 0.0,
                    "response_headers_max_s": 0.0,
                },
            )
            target["status_counts"].update(metrics["status_counts"])
            http_status.update(metrics["status_counts"])
            for status in metrics["status_counts"]:
                if row["started"] and (status == "no_response" or int(status) >= 400):
                    http_affected[status].add(key)
            target["response_headers_count"] += metrics.get("response_headers_count", 0)
            target["response_headers_total_s"] += metrics.get("response_headers_total_s", 0.0)
            target["response_headers_max_s"] = max(
                target["response_headers_max_s"], metrics.get("response_headers_max_s", 0.0)
            )
        for sample in row["command_status_observations"]:
            command_status[sample["kind"]] += 1
            if len(command_samples) < 20:
                command_samples.append({"run_id": key[0], "session_id": key[1], **sample})
    for metrics in http_operations.values():
        count = metrics["response_headers_count"]
        metrics["response_headers_mean_s"] = metrics["response_headers_total_s"] / count if count else None
    return {
        "schema_version": 1,
        "definitions": {
            "success_threshold": success_threshold,
            "timing": "Inclusive phase intervals; nested or concurrent phases must not be summed.",
            "in_flight": "No parent terminal observed; liveness is unverified without runtime evidence.",
            "queue_and_start": "Submit to Trial entry, including scheduling and worker startup; cross-host wall clock, negative deltas excluded.",
            "tokens": "Model input tokens include cached history; model generated tokens are backend output IDs. Trace input tokens count packed segments; supervised_tokens count labels != -100.",
        },
        "coverage": {
            "artifacts": dict(artifacts),
            "duplicate_terminals": duplicates,
            "queue_clock_skew": queue_clock_skew,
            "malformed_lines": malformed,
            "missing_terminals": counts["started"] - counts["finished"],
        },
        "execution": {
            "attempts": dict(counts),
            "completion_rate": counts["completed"] / counts["finished"] if counts["finished"] else None,
            "throughput": {
                "finished_attempts_per_minute": counts["finished"] * 60 / duration if duration > 0 else None,
                "observed_window_s": duration,
                "start": window_start,
                "end": window_end,
            },
            **execution_groups,
            "failures": {"by_phase": dict(failures_phase), "by_code": dict(failures_code)},
        },
        "solution": {"before_admission": scores, "after_group": group_scores, "admitted": admitted_scores},
        "admission": {stage: {**value, "reasons": dict(value["reasons"])} for stage, value in admissions.items()},
        "expiry": {
            "transitions": expiry_transitions,
            "attempts": sum("expiry" in row["admission"] for row in attempts.values()),
        },
        "resources": {
            "creation": creation_view,
            "cleanup": {"attempts": dict(cleanup_attempts), "resources": dict(cleanup_resources)},
            "runtime_failures": {
                "confirmed": len(runtime_failures),
                "by_resource_name": dict(Counter(item["resource_name"] for item in runtime_failures)),
                "by_cause": dict(
                    Counter("OOMKilled" if "OOMKilled" in item["reason"] else "Failed" for item in runtime_failures)
                ),
                "samples": runtime_failures[:20],
            },
        },
        "timing": timing_report,
        "model": {
            "client_failed_attempts": sum(
                (row.get("error") or {}).get("code") == "MODEL_REQUEST_FAILED" for row in attempts.values()
            ),
            "recorded_requests": len(model_events),
            "admitted_requests": sum(event["data"]["request_id"] is not None for event in model_events),
            "requests": dict(model_counts),
            "by_version": dict(versions),
            "unknown_generated_token_requests": sum(
                event["data"]["generated_tokens"] is None for event in model_events
            ),
            "requests_without_attempt_start": sum(
                not attempts[(event.get("run_id", ""), str(event["session_id"]))]["started"] for event in model_events
            ),
            **model_tokens,
        },
        "sandbox_http": {
            "status_counts": dict(http_status),
            "by_operation": http_operations,
            "affected_attempts_by_status": {key: len(value) for key, value in http_affected.items()},
            "summarized_sessions": summarized,
            "counts_are_lower_bound": any(
                (row["started"] or row["http_errors"]) and row["http_summary"] is None for row in attempts.values()
            ),
        },
        "sandbox_commands": {"status_observations": dict(command_status), "samples": command_samples},
        "attempts": {(f"{run}/{sid}" if len(run_ids) > 1 else sid): row for (run, sid), row in attempts.items()},
    }
