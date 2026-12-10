"""Admission decisions are journaled at most once per SID and stage."""

import json
from pathlib import Path

from xtuner.v1.data_proto.rl_data import RolloutState
from xtuner.v1.rl.observability import Observation, record_admission_decision


def _events(root: Path) -> list[dict]:
    return [
        json.loads(line)
        for path in sorted(root.rglob("events.*.jsonl"))
        for line in path.read_text().splitlines()
    ]


def _state(ref: dict, sid: int) -> RolloutState:
    return RolloutState(
        session_id=sid,
        group_id=1,
        rollout_id=0,
        message=[{"role": "user", "content": "task"}],
        extra_fields={"rollout_observation": ref},
    )


def test_repeated_stage_decisions_are_ignored_and_copies_share_the_marker(tmp_path):
    ref = Observation(tmp_path, {"run_id": "run", "session_id": "7"}).to_dict()
    state = _state(ref, 7)
    record_admission_decision([state], stage="group", accepted=False, reason="WORKSPACE_MISSING")
    record_admission_decision([state], stage="group", accepted=False, reason="WORKSPACE_MISSING")
    # The second retention pass sees placeholders whose extra_fields shallow-copy
    # the same observation reference; the decision must not be replayed.
    copy = RolloutState(session_id=7, group_id=1, rollout_id=0, message=state.message, extra_fields=dict(state.extra_fields))
    record_admission_decision([copy], stage="group", accepted=False, reason="WORKSPACE_MISSING")

    decisions = [row for row in _events(tmp_path) if row["event"] == "admission_decided"]
    assert len(decisions) == 1
    assert decisions[0]["data"]["stage"] == "group"
    assert decisions[0]["data"]["reason"] == "WORKSPACE_MISSING"

    # Another stage is a distinct decision and is still recorded exactly once.
    record_admission_decision([state], stage="trace", accepted=False, reason="WORKSPACE_MISSING")
    record_admission_decision([copy], stage="trace", accepted=False, reason="WORKSPACE_MISSING")
    stages = [row["data"]["stage"] for row in _events(tmp_path) if row["event"] == "admission_decided"]
    assert stages == ["group", "trace"]


def test_each_session_keeps_its_own_decision(tmp_path):
    ref7 = Observation(tmp_path, {"run_id": "run", "session_id": "7"}).to_dict()
    ref8 = Observation(tmp_path, {"run_id": "run", "session_id": "8"}).to_dict()
    record_admission_decision(
        [_state(ref7, 7), _state(ref8, 8)], stage="group", accepted=True, reason="accepted"
    )
    record_admission_decision([_state(ref7, 7)], stage="group", accepted=True, reason="accepted")
    decisions = [row for row in _events(tmp_path) if row["event"] == "admission_decided"]
    assert len(decisions) == 2 and {row["session_id"] for row in decisions} == {"7", "8"}