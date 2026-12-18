"""Trainer-side adapter for on-policy distillation."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, cast

import torch

from xtuner.v1.data_proto.rl_data import RolloutState, TeacherTargets

from .config import DistillationConfig, RolloutTeacherScorerConfig, TrainTeacherManagerConfig


if TYPE_CHECKING:
    from xtuner.v1.rl.trainer.worker import WorkerLogItem


class DistillationTrainerAdapter:
    """Adapt distillation semantics to the Trainer integration points.

    The adapter is intentionally stateless.  It does not own Teacher or model
    lifecycle and does not keep cross-batch mutable state.  A ``None`` config
    is represented by the same object and produces the non-distillation
    defaults.
    """

    def __init__(self, config: DistillationConfig | None):
        self._config = config

    @property
    def rollout_teacher_scorer_config(self) -> RolloutTeacherScorerConfig | None:
        if self._config is None:
            return None
        return self._config.rollout_teacher_scorer_config

    @property
    def train_teacher_manager_config(self) -> TrainTeacherManagerConfig | None:
        if self._config is None:
            return None
        return self._config.train_teacher_manager_config

    @property
    def task_adv_weight(self) -> float:
        if self._config is None:
            return 1.0
        return self._config.loss_config.task_adv_weight

    def train_teacher_indices(self, states: Sequence[RolloutState]) -> list[int] | None:
        """Return per-sample training Teacher indices when multiple train
        Teachers are active, otherwise ``None``."""
        if self._config is None or len(self._config.train_teachers) <= 1:
            return None
        return [self._train_teacher_index(state) for state in states]

    def _train_teacher_index(self, state: RolloutState) -> int:
        assert self._config is not None
        data_source = state.extra_fields.get("origin_data_source")
        if not isinstance(data_source, str):
            raise ValueError(f"Missing origin_data_source for rollout_id={state.rollout_id}")
        teacher_index = self._config.teacher_index_by_data_source.get(data_source)
        if teacher_index is None:
            raise KeyError(f"Unknown origin_data_source={data_source!r} for rollout_id={state.rollout_id}")
        return teacher_index

    def rollout_teacher_targets(
        self,
        state: RolloutState,
        *,
        shifted_labels: Sequence[int],
    ) -> dict[str, torch.Tensor]:
        """Return all Teacher fields needed to populate one training batch."""

        if self._config is None:
            return {}

        fields: dict[str, torch.Tensor] = {}
        if self._config.loss_config.tool_protocol_mode != "off":
            fields["tool_protocol"] = self._protocol_rows(state, len(shifted_labels))
        if self._config.rollout_teachers:
            target_start = next(
                (index for index, label in enumerate(shifted_labels) if label != self._config.loss_config.ignore_idx),
                len(shifted_labels),
            )
            if state.teacher_targets is None:
                raise ValueError(f"Rollout state has no Teacher targets: rollout_id={state.rollout_id}")
            expected_kind = "sampled" if self._config.loss_config.uses_sampled_token_targets else "topk"
            if state.teacher_targets.kind != expected_kind:
                raise ValueError(
                    f"Expected {expected_kind} Teacher targets, got {state.teacher_targets.kind}: "
                    f"rollout_id={state.rollout_id}"
                )
            teacher_logprobs, target_token_ids = self._align_rollout_teacher_targets(
                state.teacher_targets,
                shifted_labels=shifted_labels,
                target_start=target_start,
                ignore_idx=self._config.loss_config.ignore_idx,
            )
            fields["teacher_logprobs"] = teacher_logprobs
            if target_token_ids is not None:
                fields["target_token_ids"] = target_token_ids

        if self._config.train_teachers:
            teacher_index = self._train_teacher_index(state)
            fields["teacher_indices"] = torch.full((1, len(shifted_labels)), teacher_index, dtype=torch.long)
        return fields

    @staticmethod
    def _protocol_rows(state: RolloutState, length: int) -> torch.Tensor:
        """Map trace target j to prediction j-1.

        Columns are error flag and forbidden close ID.
        """
        rows = torch.full((1, length, 2), -1, dtype=torch.int32)
        audit = state.extra_fields.get("glm_tool_audit")
        if audit is None:
            return rows
        if audit["length"] != length + 1 or audit["close_id"] < 0:
            raise ValueError("GLM tool audit does not match the training sequence")
        for start, end in audit["turns"]:
            if not 1 <= start < end <= length + 1:
                raise ValueError("Invalid GLM tool turn span")
            rows[:, start - 1 : end - 1, 0] = 0
        for start, end, *_ in audit["errors"]:
            if not 1 <= start < end <= length + 1:
                raise ValueError("Invalid GLM tool error span")
            rows[:, start - 1 : end - 1, 0] = 1
        for start, end in audit["forbidden"]:
            if not 1 <= start < end <= length + 1:
                raise ValueError("Invalid GLM tool decision span")
            rows[:, start - 1 : end - 1, 1] = audit["close_id"]
        return rows

    @staticmethod
    def _align_rollout_teacher_targets(
        targets: TeacherTargets,
        *,
        shifted_labels: Sequence[int],
        target_start: int,
        ignore_idx: int,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        sequence_length = len(shifted_labels)
        if target_start < 0 or target_start > sequence_length:
            raise ValueError(
                f"Teacher target_start must be within the shifted sequence: {target_start} vs {sequence_length}"
            )
        if any(label != ignore_idx for label in shifted_labels[:target_start]):
            raise ValueError("Teacher target prefix must contain only ignored labels")

        expected_rows = sequence_length - target_start
        if len(targets.logprobs) != expected_rows:
            raise ValueError(
                "Teacher logprobs must align with the target suffix: "
                f"expected {expected_rows} rows, got {len(targets.logprobs)}"
            )

        if targets.kind == "sampled":
            sampled_logprobs = cast(list[float], targets.logprobs)
            return (
                torch.tensor([0.0] * target_start + sampled_logprobs, dtype=torch.float32).unsqueeze(0),
                None,
            )

        topk_tokens = cast(list[list[int]], targets.tokens)
        topk_logprobs = cast(list[list[float]], targets.logprobs)
        top_k = len(topk_logprobs[0])
        prompt_tokens = [[0] * top_k for _ in range(target_start)]
        prompt_logprobs = [[0.0] * top_k for _ in range(target_start)]
        return (
            torch.tensor(prompt_logprobs + topk_logprobs, dtype=torch.float32).unsqueeze(0),
            torch.tensor(prompt_tokens + topk_tokens, dtype=torch.int64).unsqueeze(0),
        )

    def reward_scalars(
        self,
        observations: Sequence[tuple[RolloutState, float]],
    ) -> dict[str, float]:
        """Aggregate representative session rewards by their configured
        Teacher."""

        if self._config is None:
            return {}

        teacher_rewards: dict[str, list[float]] = {}
        for representative, reward in observations:
            data_source = representative.extra_fields.get("origin_data_source")
            if not isinstance(data_source, str):
                continue
            teacher_name = self._config.data_source_teacher_map.get(data_source)
            if teacher_name is not None:
                teacher_rewards.setdefault(teacher_name, []).append(float(reward))

        return {
            f"rewards/{teacher_name}/mean": float(torch.tensor(rewards, dtype=torch.float32).mean().item())
            for teacher_name, rewards in teacher_rewards.items()
            if rewards
        }

    def metric_scalars(self, train_metrics: Sequence[Any]) -> dict[str, float]:
        """Format rank-zero mini-batch distillation metrics for the trainer
        log."""

        if self._config is None:
            return {}

        metric_values: dict[str, list[float]] = {}
        for mini_batch_metrics in train_metrics:
            for key, value in mini_batch_metrics.items():
                metric_values.setdefault(key, []).append(float(value))

        scalars: dict[str, float] = {}
        for key, values in metric_values.items():
            if key.startswith("reduced_tool_"):
                scalars[f"distillation/{key}"] = sum(values)
                continue
            if "opd" not in key and "distillation" not in key:
                continue
            value = sum(values) / len(values)
            scalars[f"distillation/{key}"] = float(value)
            if key in {"opd_reverse_kl", "opd_abs_logprob_loss"}:
                scalars[key] = float(value)
        return scalars

    def timing_scalars(self, worker_log_items: Sequence[WorkerLogItem]) -> dict[str, float]:
        """Aggregate train Teacher timings across workers on the critical
        path."""

        phases = ("compute", "onload", "offload")
        teacher_timings_by_worker = [log_item.get("teacher_timings", {}) for log_item in worker_log_items]
        teacher_names = sorted(
            {teacher_name for teacher_timings in teacher_timings_by_worker for teacher_name in teacher_timings}
        )
        scalars: dict[str, float] = {}
        for teacher_name in teacher_names:
            for phase in phases:
                phase_values = [
                    float(teacher_timings[teacher_name][phase])
                    for teacher_timings in teacher_timings_by_worker
                    if teacher_name in teacher_timings
                ]
                scalars[f"time/train_teacher/{teacher_name}/{phase}"] = max(phase_values)

        # Training waits for the slowest worker, so report per-worker Teacher
        # totals and then take the maximum as the step-level critical-path time.
        for phase in phases:
            worker_totals = [
                sum(float(teacher_timing[phase]) for teacher_timing in teacher_timings.values())
                for teacher_timings in teacher_timings_by_worker
            ]
            if not teacher_names:
                continue
            total = max(worker_totals)
            scalars[f"time/train_teacher/total/{phase}"] = total
            scalars[f"time/train_teacher_{phase}"] = total
        return scalars
