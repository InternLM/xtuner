"""Read-only diagnostics: python -m xtuner.v1.rl.observability RUN_DIR."""

import argparse
import json
from collections import Counter
from pathlib import Path

from .report import read_report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--session", help="Inspect one independent Attempt SID")
    parser.add_argument("--details", action="store_true", help="Include per-Attempt records")
    parser.add_argument("--success-threshold", type=float, default=1.0)
    parser.add_argument("--output", type=Path, help="Write to an operator-owned path; input journals stay read-only")
    parser.add_argument("--ray-address", help="Optionally verify unfinished tasks through the live Ray State API")
    args = parser.parse_args()
    report = read_report(args.directory, success_threshold=args.success_threshold, session_id=args.session)
    if args.ray_address:
        from ray.util.state import list_tasks

        pending = [row for row in report["attempts"].values() if row["started"] and not row["terminals"]]
        for job in {row.get("ray_job_id") for row in pending if row.get("ray_job_id")}:
            try:
                tasks = list_tasks(
                    address=args.ray_address,
                    detail=True,
                    timeout=10,
                    limit=10000,
                    filters=[("job_id", "=", job), ("name", "=", "run_trial")],
                )
                by_id = {task.task_id: task for task in tasks}
                for row in pending:
                    if row.get("ray_job_id") != job:
                        continue
                    task = by_id.get(row.get("ray_task_id"))
                    if task is None:
                        row["liveness"]["query_result"] = "task_not_retained_or_not_found"
                        continue
                    if task.state == "RUNNING":
                        state = "running"
                    elif task.state in {"FINISHED", "FAILED"}:
                        state = {"NODE_DIED": "node_lost", "WORKER_DIED": "worker_lost"}.get(
                            task.error_type, "terminal_log_missing"
                        )
                    else:
                        state = "queued"
                    row["liveness"] = {
                        "last_known_state": state,
                        "verified_now": True,
                        "ray_state": task.state,
                        "error_type": task.error_type,
                    }
            except Exception as exc:
                for row in pending:
                    if row.get("ray_job_id") == job:
                        row["liveness"]["query_error"] = f"{type(exc).__name__}: {exc}"
        report["liveness"] = dict(Counter(row["liveness"]["last_known_state"] for row in pending))
    if not args.details and not args.session:
        report.pop("attempts")
    payload = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload)
    else:
        print(payload, end="")


if __name__ == "__main__":
    main()
