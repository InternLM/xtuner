"""Logical answers, physical attempts and independent trace reads.

Events are joined by identity, never by arrival order or model step.
"""

from __future__ import annotations

import json
import time
from collections import Counter, defaultdict
from contextlib import contextmanager
from pathlib import Path
from uuid import uuid4

from .events import Observation


def sample_group(directory: Path, run_id: str, task: str, states: list) -> None:
    """Allocate identity exactly once, before a new group can be filtered."""
    group = uuid4().hex
    common = dict(run_id=run_id, task_name=task, group_id=states[0].group_id, sample_group_id=group)
    answers = []
    for state in states:
        identity = dict(common, rollout_id=state.rollout_id, trial_id=f"{group}/{state.rollout_id}")
        state.extra_fields["sampling_observation"] = Observation(directory, identity).to_dict()
        answers.append(identity["trial_id"])
    Observation(directory, common).emit("group_sampled", trial_ids=answers)


@contextmanager
def observe_answer(state):
    ref = state.extra_fields.get("sampling_observation")
    if not ref:
        yield {}
        return
    obs = Observation.from_dict(ref)
    started = time.monotonic()
    obs.emit("answer_started", producer_step=state.extra_fields.get("producer_future_step"))
    result = {}
    try:
        yield result
    except BaseException as exc:
        result.update(error_type=type(exc).__name__)
        raise
    finally:
        obs.emit("answer_finished", duration_s=time.monotonic() - started, **result)


class SamplingAudit:
    """Incrementally read only new complete lines from one experiment directory."""

    def __init__(self):
        self._offsets = {}
        self._seen = set()
        self._events = {}
        self._requests = defaultdict(Counter)
        self._errors = Counter()

    def read(self, directory: Path) -> dict:
        for path in directory.glob("events.*.jsonl"):
            with path.open("rb") as stream:
                offset = self._offsets.get(path, 0)
                stream.seek(offset if path.stat().st_size >= offset else 0)
                while line := stream.readline():
                    if not line.endswith(b"\n"):
                        self._errors["pending_lines"] += 1
                        break
                    self._offsets[path] = stream.tell()
                    try:
                        self.add(json.loads(line))
                    except (ValueError, KeyError, TypeError, AttributeError):
                        self._errors["malformed"] += 1
        result = self.metrics()
        self._errors.pop("pending_lines", None)
        return result

    def add(self, event: dict) -> None:
        kind = event["event"]
        if kind not in {
            "group_sampled",
            "answer_started",
            "answer_finished",
            "attempt_started",
            "attempt_finished",
            "collection_started",
            "collection_finished",
            "retry_scheduled",
            "admission_decided",
            "model_request",
        }:
            return
        event_id = event["event_id"]
        if event_id in self._seen:
            return
        data = event["data"]
        sid = (event.get("run_id"), event.get("session_id"))
        if kind == "model_request":
            # 模型端只知道 SID，按请求去重，缺失 token 不能当成生成了零个。
            key = (sid, data.get("request_id") or event_id)
            if key in self._seen:
                return
            self._seen.add(key)
            row = self._requests[sid]
            tokens = data.get("generated_tokens")
            row["tokens_unknown"] += tokens is None
            row["generated_tokens"] += tokens or 0
            row["model_seconds"] += data.get("duration_s", 0)
            return
        group = event.get("sample_group_id")
        if not group:
            return
        self._seen.add(event_id)
        trial = event.get("trial_id")
        index = event.get("attempt_index", 0)
        stage = data.get("stage")
        if kind == "admission_decided" and stage not in ("train", "expiry", "group"):
            return
        key = (group, trial, kind, index, data.get("collect_index"), stage, data.get("scope"))
        # 只保留汇总需要的小字段，不能长期持有异常文本、请求列表或轨迹。
        value = (
            sid,
            {
                k: data[k]
                for k in ("trial_ids", "accepted", "reason", "score", "duration_s", "code", "status", "error_type")
                if k in data
            },
        )
        if key in self._events:
            self._errors["duplicate" if self._events[key] == value else "conflict"] += 1
            return
        self._events[key] = value

    def metrics(self) -> dict:
        totals = Counter()
        outcomes = defaultdict(set)
        slots, finished, started, ended, retried, scored = set(), set(), set(), set(), set(), set()
        known = set()
        costs = defaultdict(Counter)
        for (group, trial, kind, index, collect, stage, scope), (sid, data) in self._events.items():
            if kind == "group_sampled":
                slots.update(data["trial_ids"])
            elif kind == "answer_finished":
                finished.add(trial)
                if data.get("score") is not None:
                    scored.add(trial)
            elif kind == "attempt_started":
                started.add((trial, index))
                known.add(sid)
                if index:
                    retried.add(trial)
                    costs[group]["extra"] += 1
                    costs[group].update(self._requests.get(sid, {}))
            elif kind == "attempt_finished":
                ended.add((trial, index))
                if index:
                    costs[group]["wall_seconds"] += data.get("duration_s", 0)
            elif kind == "collection_started":
                totals["collection_requests"] += 1
                totals["collection_retries"] += int(collect > 0)
            elif kind == "retry_scheduled":
                totals[f"{scope}_scheduled"] += 1
                totals[f"reason/{data['code']}"] += 1
            elif kind == "admission_decided":
                if stage == "train" and data["accepted"]:
                    outcomes[group].add("train")
                elif stage == "expiry":
                    outcomes[group].add("stale")
                elif stage == "group" and data.get("reason") in ("too_few_attempts", "replaced", "same_reward"):
                    outcomes[group].add("filtered" if data["reason"] == "same_reward" else "replaced")
        for group, cost in costs.items():
            targets = outcomes[group]
            target = next(iter(targets)) if len(targets) == 1 else ("conflict" if targets else "unassigned")
            for name, value in cost.items():
                totals[f"all_{name}"] += value
                totals[f"{target}_{name}"] += value
        totals.update(
            slots=len(slots),
            attempts=len(started),
            retried=len(retried),
            recovered=len(retried & scored),
            unfinished=len(slots - finished),
            missing_terminal=len(started - ended),
            missing_start=len(ended - started),
            orphan_model_sessions=len(self._requests.keys() - known),
        )
        if retried:
            totals["recovery_rate"] = len(retried & scored) / len(retried)
        for name in ("all", "train", "filtered", "stale", "replaced", "unassigned", "conflict"):
            totals.setdefault(name + "_extra", 0)
        totals.update(self._errors)
        return {"retry/" + key: value for key, value in sorted(totals.items())}


def main():
    """Read locally by default. Network logging requires explicit opt-in."""
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--interval", type=float, default=0)
    parser.add_argument("--swanlab-project")
    args = parser.parse_args()
    if not args.directory.is_dir() or args.interval < 0:
        parser.error("require a journal directory and nonnegative poll interval")
    tracker = None
    if args.swanlab_project:
        import swanlab

        tracker = swanlab.init(project=args.swanlab_project)
    audit = SamplingAudit()
    try:
        while True:
            metrics = audit.read(args.directory)
            print(json.dumps(metrics), flush=True)
            if tracker is not None:
                tracker.log(metrics)
            if not args.interval:
                break
            time.sleep(args.interval)
    finally:
        if tracker is not None:
            tracker.finish()


if __name__ == "__main__":
    main()
