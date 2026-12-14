"""Public observation reports follow real buffer lifecycle transitions."""

import asyncio
import json
import subprocess
import sys
from pathlib import Path

import pytest

from xtuner.v1.data_proto.rl_data import RolloutState, Status
from xtuner.v1.rl.observability import Observation, TrialObservation, read_report
from xtuner.v1.rl.replay_buffer import SyncReplayBufferConfig


@pytest.mark.parametrize("bad_value", [object(), float("nan")])
def test_diagnostic_serialization_preserves_business_exception_and_span_parent(tmp_path, caplog, bad_value):
    from xtuner.v1.rl.observability.events import current_phase

    observation = Observation(tmp_path, {"session_id": "diagnostic-failure"})
    original = RuntimeError("business failure")
    with pytest.raises(RuntimeError) as caught:
        with observation.phase("broken", metadata=bad_value):
            assert current_phase() is not None
            raise original
    assert caught.value is original
    assert current_phase() is None
    assert "observation" in caplog.text.lower()
    with observation.phase("independent"):
        pass
    records = [json.loads(line) for path in tmp_path.glob("events.*.jsonl") for line in path.read_text().splitlines()]
    assert records[0]["data"]["parent_span_id"] is None


def test_unwritable_journal_does_not_change_business_result(tmp_path, caplog):
    target = tmp_path / "file"
    target.write_text("cannot be a directory")
    with TrialObservation(Observation(target, {"session_id": "io-failure"})) as attempt:
        attempt.result = {"status": "completed", "score": 0.0, "error": None}
    assert "observation" in caplog.text.lower()


def test_failed_attempt_keeps_model_requests_without_exported_training_trace(tmp_path):
    fixture = Path(__file__).parent / "fixtures/observability/sphinx_worker_exit.jsonl"
    (tmp_path / "events.sphinx.jsonl").write_bytes(fixture.read_bytes())
    report = read_report(tmp_path)
    row = report["attempts"]["36763161111376764208863843104201807600"]
    assert row["status"] == "failed" and row["error"]["code"] == "WORKER_CRASH"
    assert report["model"]["requests"]["completed"] == 22
    assert report["model"]["client_failed_attempts"] == 0
    assert len(row["model_request_ids"]) == len(set(row["model_request_ids"])) == 22
    assert row["request_ids"] == []  # No training trace was exported on failure.
    assert report["model"]["admitted_requests"] == 22  # Model gate admission.
    assert report["solution"]["admitted"]["scored"] == 0  # Training admission.


def test_expiry_counts_attempt_once_across_segments_and_repeated_refresh(tmp_path):
    async def scenario():
        observation = Observation(tmp_path, {"run_id": "run", "session_id": "42", "task_key": ["suite", "task"]})
        observation.emit("attempt_started")
        observation.emit("attempt_finished", status="completed", score=1.0, duration_s=0.1, error=None)
        ref = observation.to_dict()
        group = []
        for version in (1, 2, 3):
            state = RolloutState(
                group_id=1,
                rollout_id=0,
                session_id=42,
                status=Status.COMPLETED,
                message=[{"role": "user", "content": "task"}],
                prompt_ids=[1],
                response_ids=[2],
                response_model_steps=[version],
                reward={"score": 1},
                extra_fields={"rollout_observation": ref},
            )
            state.set_training_fields(input_ids=[1, 2], labels=[-100, 2], logprobs=[0, -0.1])
            group.append(state)
        buffer = SyncReplayBufferConfig().build()
        await buffer.put(group, "task", model_step=3, current_train_step=3, stale_threshold=4)
        for _ in range(2):
            await buffer.refresh_staleness(task_stale_thresholds={"task": 4}, current_train_step=8)
        assert await buffer.count("task", Status.EXPIRED) == 1  # a group gauge
        report = read_report(tmp_path)
        assert report["execution"]["attempts"]["completed"] == 1
        assert report["admission"]["buffer"]["accepted"] == 1
        assert report["admission"]["expiry"] == {"accepted": 0, "rejected": 1, "reasons": {"expired": 1}}
        assert report["expiry"] == {"transitions": 1, "attempts": 1}
        expiry = report["attempts"]["42"]["admission"]["expiry"]
        assert (expiry["segments"], expiry["model_version_min"], expiry["model_version_max"]) == (3, 1, 3)

    asyncio.run(scenario())


def test_report_counts_distinct_terminal_facts_once_per_attempt(tmp_path):
    obs = Observation(tmp_path, {"run_id": "run", "session_id": "42"})
    obs.emit("attempt_started")
    for _ in range(2):
        obs.emit("attempt_finished", status="completed", score=0, error=None)
    report = read_report(tmp_path)
    assert report["coverage"]["duplicate_terminals"] == 1
    assert report["execution"]["attempts"]["finished"] == 1
    assert report["solution"]["before_admission"]["scored"] == 1


@pytest.mark.parametrize("tail", [b'{"truncated":', b'{"detail":"\xe9', b'{"detail":"\xf0\x9f'])
def test_cli_distinguishes_missing_terminal_from_failure_and_reads_partial_journal(tmp_path, tail):
    queued = Observation(tmp_path, {"run_id": "run", "session_id": "queued", "task_key": ["suite", "task"]})
    queued.emit("attempt_started")
    queued.emit("trial_submitted", ray_task_id="queued-task", ray_job_id="job")
    done = Observation(tmp_path, {"run_id": "run", "session_id": "done", "task_key": ["suite", "task"]})
    with TrialObservation(done) as attempt:
        with done.phase("agent/run"):
            pass
        attempt.result = {"status": "completed", "score": 0.0, "error": None}
    done.emit(
        "admission_decided",
        stage="group",
        accepted=True,
        reason="accepted",
        segments=1,
        model_version_min=None,
        model_version_max=None,
    )
    journal = next(tmp_path.glob("events.*.jsonl"))
    (tmp_path / "events.copy.jsonl").write_bytes(journal.read_bytes() + tail)
    output = tmp_path / "report.json"
    process = subprocess.run(
        [sys.executable, "-m", "xtuner.v1.rl.observability", str(tmp_path), "--details", "--output", str(output)],
        capture_output=True,
        timeout=10,
    )
    assert process.returncode == 0, process.stderr.decode()
    report = json.loads(output.read_text())
    assert report["execution"]["attempts"]["started"] == 2
    assert report["execution"]["attempts"]["failed"] == 0
    assert report["execution"]["attempts"]["in_flight"] == 1
    assert report["coverage"]["missing_terminals"] == 1
    assert report["coverage"]["malformed_lines"] == 1
    assert report["coverage"]["duplicate_terminals"] == 0
    assert report["attempts"]["queued"]["liveness"] == {"last_known_state": "queued", "verified_now": False}
    assert report["execution"]["by_task"]["suite/task"]["attempts"]["started"] == 2
    assert report["solution"]["before_admission"] == {"scored": 1, "solved": 0, "rate": 0.0}
    assert report["solution"]["admitted"]["scored"] == 0
    assert report["solution"]["after_group"]["scored"] == 1
    assert report["timing"]["agent/run"]["p99_s"] >= 0


def test_model_client_failure_is_visible_without_a_recorded_model_gate_request(tmp_path):
    fixture = Path(__file__).parent / "fixtures/observability/client_model_failure.jsonl"
    (tmp_path / "events.client.jsonl").write_bytes(fixture.read_bytes())
    report = read_report(tmp_path)
    assert report["execution"]["attempts"]["failed"] == 1
    assert report["execution"]["failures"]["by_code"] == {"MODEL_REQUEST_FAILED": 1}
    assert report["model"]["recorded_requests"] == 0
    assert report["model"]["admitted_requests"] == 0
    assert report["model"]["requests"]["failed"] == 0
    assert report["model"]["client_failed_attempts"] == 1
    assert report["solution"]["admitted"]["scored"] == 0


@pytest.mark.parametrize("tail", [b'{"truncated":', b'{"detail":"\xe9', b'{"detail":"\xf0\x9f'])
def test_report_retains_complete_events_around_corrupt_bytes_and_truncated_utf8(tmp_path, tail):
    observation = Observation(tmp_path, {"run_id": "utf8", "session_id": "attempt"})
    observation.emit("attempt_started")
    observation.emit(
        "attempt_finished",
        status="failed",
        score=None,
        error={"code": "RESULT_MISSING", "phase": "job", "detail": "验证文件缺失 🧪"},
    )
    journal = next(tmp_path.glob("events.*.jsonl"))
    started, finished = journal.read_bytes().splitlines(keepends=True)
    crashed = started + b'{"detail":"\xff"}\n' + finished + tail
    journal.write_bytes(crashed)
    report = read_report(tmp_path)
    assert report["execution"]["attempts"]["started"] == 1
    assert report["execution"]["attempts"]["failed"] == 1
    assert report["coverage"]["malformed_lines"] == 2
    assert report["attempts"]["attempt"]["error"]["detail"] == "验证文件缺失 🧪"
    assert journal.read_bytes() == crashed


@pytest.mark.parametrize("character", ["验", "🧪"])
def test_report_exposes_missing_terminal_when_observation_ends_inside_utf8(tmp_path, character):
    observation = Observation(tmp_path, {"run_id": "utf8", "session_id": "attempt"})
    observation.emit("attempt_started")
    observation.emit("attempt_finished", status="failed", score=None, error={"detail": character})
    journal = next(tmp_path.glob("events.*.jsonl"))
    complete = journal.read_bytes()
    journal.write_bytes(complete[: complete.index(character.encode()) + 1])
    report = read_report(tmp_path)
    assert report["execution"]["attempts"]["started"] == 1
    assert report["execution"]["attempts"]["finished"] == 0
    assert report["coverage"]["malformed_lines"] == 1
    assert report["coverage"]["missing_terminals"] == 1


def test_observation_emit_is_thread_safe_under_concurrent_writers(tmp_path):
    from concurrent.futures import ThreadPoolExecutor

    num_threads, per_thread = 8, 40

    def worker(tid: int) -> None:
        obs = Observation(tmp_path, {"run_id": "mt", "session_id": f"s-{tid}"})
        for idx in range(per_thread):
            obs.emit("tick", thread=tid, seq=idx, payload="x" * 64)

    with ThreadPoolExecutor(max_workers=num_threads) as pool:
        list(pool.map(worker, range(num_threads)))

    journal = next(tmp_path.glob("events.*.jsonl"))
    lines = journal.read_text(encoding="utf-8").splitlines()
    assert len(lines) == num_threads * per_thread
    parsed = [json.loads(line) for line in lines]
    assert len({(r["data"]["thread"], r["data"]["seq"]) for r in parsed}) == num_threads * per_thread
