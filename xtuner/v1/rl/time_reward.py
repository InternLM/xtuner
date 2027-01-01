"""Zero-sum duration bonus among verified successes of a mixed group."""

from math import fsum, isfinite

from xtuner.v1.rl.observability import Observation


def apply_time_reward(group, weight: float) -> None:
    trials = {}
    for part in group:
        meta = part.extra_fields
        timing = (
            part.reward["score"],
            meta.get("agent_run_time"),
            meta.get("agent_terminal"),
            meta.get("verified_score"),
        )
        if trials.setdefault(part.session_id, timing) != timing:
            raise ValueError("inconsistent timing or reward across trial segments")
    eligible = {
        sid: t
        for sid, (raw, t, terminal, verified) in trials.items()
        if raw == verified == 1 and terminal == "Complete" and type(t) in (int, float) and isfinite(t) and t > 0
    }
    bonus = {}
    if len(eligible) >= 2 and any(row[0] != 1 for row in trials.values()):
        mean = fsum(t / len(eligible) for t in eligible.values())
        values = {sid: weight / (1 + t / mean) for sid, t in eligible.items()}
        baseline = fsum(values.values()) / len(values)
        bonus = {sid: v - baseline for sid, v in values.items()}
    emitted = set()
    for part in group:
        raw = part.reward["score"]
        delta = bonus.get(part.session_id, 0.0)
        summary = dict(
            raw_reward=raw,
            wall_clock_bonus=delta,
            training_reward=raw + delta,
            time_eligible=part.session_id in eligible,
        )
        meta = part.extra_fields
        meta.update(summary)
        if (ref := meta.get("rollout_observation")) and part.session_id not in emitted:
            emitted.add(part.session_id)
            Observation.from_dict(ref).emit(
                "time_reward",
                **summary,
                agent_run_time=meta.get("agent_run_time"),
                model_request_s=meta.get("model_request_s"),
                verify_s=meta.get("verify_s"),
                admission_s=meta.get("admission_s"),
            )
