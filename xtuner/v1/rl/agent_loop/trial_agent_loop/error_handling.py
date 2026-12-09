"""Record unexpected rollout production errors with their original
traceback."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any


if TYPE_CHECKING:
    from xtuner.v1.rl.agent_loop.trial_agent_loop.trial.base import TrialContext


logger = logging.getLogger(__name__)


def record_production_exception(
    exc: Exception,
    *,
    phase: str,
    ctx: TrialContext,
    isolation: dict[str, Any],
    command_ids: dict[str, str | None] | None = None,
    request_ids: list[str] | None = None,
    exported: list | None = None,
) -> None:
    # Only emit known identifiers for reproduction. Prompts, task data, URLs and
    # credentials can contain private materials and are not part of this record.
    request_ids = list(request_ids or ())
    versions: set[int] = set()
    for part in exported if isinstance(exported, list) else ():
        if not isinstance(part, dict):
            continue
        if isinstance(part.get("response_model_steps"), list):
            versions.update(step for step in part["response_model_steps"] if type(step) is int)
        if isinstance(part.get("request_ids"), list):
            request_ids.extend(rid for rid in part["request_ids"] if isinstance(rid, str))
    fields = {
        "sid": ctx.session_id,
        "phase": phase,
        "task": ctx.task.key,
        "model": ctx.model.name,
        "response_model_steps": sorted(versions),
        "command_ids": command_ids or {},
        "request_ids": list(dict.fromkeys(request_ids)),
        "reproduction": {"sampling_seed": ctx.model.sampling.get("sampling_seed"), "output_dir": str(ctx.output_dir)},
        "isolation": isolation,
    }
    logger.error(
        "Rollout production exception %s",
        fields,
        extra={"production_exception": fields},
        exc_info=(type(exc), exc, exc.__traceback__),
    )
