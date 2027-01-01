"""Bounded recovery for incomplete groups of logical trials."""

import math
from dataclasses import dataclass
from itertools import groupby

from pydantic import BaseModel, ConfigDict, Field

from xtuner.v1.data_proto.rl_data import RolloutState, Status


class GroupRecoveryConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)
    group_size: int = Field(ge=2)
    batch_groups: int = Field(ge=1)
    max_excluded: int = Field(default=2, ge=0)
    max_fraction: float = Field(default=1 / 16, ge=0, lt=1)
    replacements: int = Field(default=16, ge=0)
    empty_batches: int = Field(default=32, ge=1)


def admit_slots(samples: list[RolloutState], cfg: GroupRecoveryConfig) -> bool:
    """Account for every rollout ID before the first destructive filter."""

    def slot(part):
        return part.rollout_id

    valid = set()
    excluded = []
    for rid, rows in groupby(sorted(samples, key=slot), key=slot):
        parts = list(rows)
        if len({p.session_id for p in parts}) != 1:
            raise ValueError("concurrent results for a single rollout")
        if all(p.status == Status.COMPLETED and p.train_meta is not None for p in parts) and any(
            p.train_meta.supervised_tokens for p in parts
        ):
            valid.add(rid)
            continue
        first = parts[0]
        failures = first.extra_fields.get("trial_failures")
        if (
            len(parts) == 1
            and first.status == Status.FAILED
            and first.extra_fields.get("trial_resolution") == "exhausted"
            and failures
            and all(f.get("eligible") is True for f in failures)
        ):
            excluded.append(rid)
    ok = len(valid) + len(excluded) == cfg.group_size and len(excluded) <= cfg.max_excluded and len(valid) >= 2
    info = dict(**cfg.model_dump(), excluded=excluded, valid=sorted(valid), outcome="kept" if ok else "replaced")
    for sample in samples:
        sample.extra_fields["trial_recovery"] = info
    return ok


def complete_slots(group: list[RolloutState], info: dict) -> bool:
    ids = {part.rollout_id for part in group}
    return (
        ids == set(info["valid"])
        and len(ids) == len({p.session_id for p in group})
        and len(ids) + len(info["excluded"]) == info["group_size"]
        and all(
            p.status == Status.COMPLETED
            and p.reward is not None
            and isinstance(p.reward.get("score"), (int, float))
            and math.isfinite(p.reward["score"])
            for p in group
        )
    )


def validate_recovered_batch(groups: list[list[RolloutState]]) -> None:
    infos = [g[0].extra_fields.get("trial_recovery") for g in groups if g]
    if not any(infos):
        return
    cfg = next(i for i in infos if i)
    if len(groups) != cfg["batch_groups"] or len(infos) != len(groups):
        raise ValueError("incomplete recovery batch")
    excluded = 0
    for group, info in zip(groups, infos, strict=True):
        if (
            not info
            or info["outcome"] != "kept"
            or not complete_slots(group, info)
            or any(info[k] != cfg[k] for k in GroupRecoveryConfig.model_fields)
        ):
            raise ValueError("inconsistent recovery batch")
        excluded += len(info["excluded"])
    if excluded > cfg["max_fraction"] * len(groups) * cfg["group_size"]:
        raise ValueError(f"batch exclusion budget exceeded: {excluded}")


@dataclass
class RecoveryWindow:
    step: int = -1
    replacements: int = 0
    empty_groups: int = 0

    def record(self, step: int, info: dict) -> None:
        if self.step != step:
            self.step = step
            self.replacements = 0
        if info["outcome"] == "kept":
            self.empty_groups = 0
            return
        if info["outcome"] == "replaced":
            self.replacements += 1
            if self.replacements > info["replacements"]:
                raise RuntimeError("replacement budget exceeded")
        self.empty_groups += 1
        if self.empty_groups >= info["empty_batches"] * info["batch_groups"]:
            raise RuntimeError("no training signal within candidate budget")
