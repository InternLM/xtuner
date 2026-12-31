"""Admission decisions are journaled at most once per SID and stage."""

import json
from pathlib import Path

import pytest

from xtuner.v1.data_proto.rl_data import RolloutState, Status
from xtuner.v1.rl.observability import AdmissionJournal, Observation, admission_journal, record_admission_decision


def _events(root: Path) -> list[dict]:
    return [
        json.loads(line) for path in sorted(root.rglob("events.*.jsonl")) for line in path.read_text().splitlines()
    ]


def _decisions(root: Path) -> list[dict]:
    return [row for row in _events(root) if row["event"] == "admission_decided"]


def _state(ref: dict, sid: int, status: Status = Status.COMPLETED) -> RolloutState:
    return RolloutState(
        session_id=sid,
        group_id=1,
        rollout_id=0,
        message=[{"role": "user", "content": "task"}],
        status=status,
        extra_fields={"rollout_observation": ref},
    )


def test_repeated_stage_decisions_are_ignored_and_deep_copies_share_the_journal(tmp_path):
    ref = Observation(tmp_path, {"run_id": "run", "session_id": "7"}).to_dict()
    state = _state(ref, 7)
    with admission_journal():
        record_admission_decision([state], stage="group", accepted=False, reason="WORKSPACE_MISSING")
        record_admission_decision([state], stage="group", accepted=False, reason="WORKSPACE_MISSING")
        # A deep copy no longer shares the observation dict, but the group-scoped
        # journal keys on SID, so the decision is still not replayed.
        copy = state.model_copy(deep=True)
        assert copy.extra_fields["rollout_observation"] is not state.extra_fields["rollout_observation"]
        record_admission_decision([copy], stage="group", accepted=False, reason="WORKSPACE_MISSING")
        record_admission_decision([state], stage="trace", accepted=False, reason="WORKSPACE_MISSING")
        record_admission_decision([copy], stage="trace", accepted=False, reason="WORKSPACE_MISSING")

    decisions = _decisions(tmp_path)
    assert [row["data"]["stage"] for row in decisions] == ["group", "trace"]
    assert decisions[0]["data"]["reason"] == "WORKSPACE_MISSING"
    # Runtime deduplication state must never leak into the persisted observation payload.
    for candidate in (state, copy):
        assert "admission_stages" not in candidate.extra_fields["rollout_observation"]


def test_each_session_keeps_its_own_decision(tmp_path):
    ref7 = Observation(tmp_path, {"run_id": "run", "session_id": "7"}).to_dict()
    ref8 = Observation(tmp_path, {"run_id": "run", "session_id": "8"}).to_dict()
    with admission_journal():
        record_admission_decision([_state(ref7, 7), _state(ref8, 8)], stage="group", accepted=True, reason="accepted")
        record_admission_decision([_state(ref7, 7)], stage="group", accepted=True, reason="accepted")
    decisions = _decisions(tmp_path)
    assert len(decisions) == 2 and {row["session_id"] for row in decisions} == {"7", "8"}


def test_conflicting_decisions_raise_instead_of_being_silently_skipped(tmp_path):
    ref = Observation(tmp_path, {"run_id": "run", "session_id": "7"}).to_dict()
    state = _state(ref, 7)
    with admission_journal():
        record_admission_decision([state], stage="group", accepted=True, reason="accepted")
        with pytest.raises(ValueError, match=r"conflicting admission decisions for session 7 at stage group"):
            record_admission_decision(
                [state.model_copy(deep=True)], stage="group", accepted=False, reason="same_reward"
            )
        with pytest.raises(ValueError, match=r"conflicting admission decisions"):
            record_admission_decision([state], stage="group", accepted=True, reason="too_few_attempts")
    assert len(_decisions(tmp_path)) == 1


def test_all_failed_group_is_journaled_once_across_retention_passes(tmp_path):
    ref = Observation(tmp_path, {"run_id": "run", "session_id": "7"}).to_dict()
    failed = _state(ref, 7, Status.FAILED)
    failed.extra_fields["agent_failure"] = {"code": "RESULT_MISSING"}
    with admission_journal():
        # First retention pass rejects the failed Attempt once.
        record_admission_decision([failed], stage="trace", accepted=False, reason="RESULT_MISSING")
        record_admission_decision([failed], stage="group", accepted=False, reason="RESULT_MISSING")
        # The placeholder synthesized by the all-failed discard carries the same decision; replaying it
        # is identical and must not emit a second event.
        placeholder = RolloutState(
            session_id=7,
            group_id=1,
            rollout_id=0,
            message=failed.message,
            status=Status.FAILED,
            extra_fields=dict(failed.extra_fields),
        )
        record_admission_decision([placeholder], stage="group", accepted=False, reason="RESULT_MISSING")
    assert [row["data"]["stage"] for row in _decisions(tmp_path)] == ["trace", "group"]


def test_journal_decides_each_key_exactly_once():
    journal = AdmissionJournal()
    assert journal.decide("7", "sample", True, "accepted") is True
    assert journal.decide("7", "sample", True, "accepted") is False
    assert journal.decide("7", "group", True, "accepted") is True
    assert journal.decide("8", "sample", True, "accepted") is True
