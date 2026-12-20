"""Learning rate schedulers shared by the standard training loop."""

import math
from typing import TYPE_CHECKING, Any

from torch.optim import Optimizer
from torch.optim.lr_scheduler import CosineAnnealingLR, LambdaLR, LinearLR, LRScheduler, SequentialLR


class RatioCosineAnnealingLR(CosineAnnealingLR):
    """Apply one cosine multiplier to every group's initial learning rate."""

    def get_lr(self) -> list[float]:
        min_ratio = self.eta_min / self.optimizer.defaults["lr"]
        progress = min(self.last_epoch / self.T_max, 1.0)
        multiplier = min_ratio + (1 - min_ratio) * (1 + math.cos(math.pi * progress)) / 2
        return [base_lr * multiplier for base_lr in self.base_lrs]


if TYPE_CHECKING:
    from xtuner.v1.config import LRConfig


def load_lr_scheduler_state(scheduler: LRScheduler, state_dict: dict[str, Any]) -> None:
    """Restore a legacy checkpoint when a horizon change alters SequentialLR
    wrapping."""
    saved_is_sequential = "_schedulers" in state_dict
    if isinstance(scheduler, SequentialLR) and not saved_is_sequential:
        current_state = scheduler.state_dict()
        child_states = current_state["_schedulers"]
        if len(child_states) != 2:
            raise ValueError("Cannot adapt a non-SequentialLR checkpoint to this scheduler")
        warmup_state = child_states[0]
        current_state["last_epoch"] = state_dict["last_epoch"]
        current_state["_last_lr"] = state_dict["_last_lr"]
        for key in ("last_epoch", "_last_lr", "_step_count"):
            if key in state_dict:
                warmup_state[key] = state_dict[key]
        current_state.update(
            _milestones=[0],
            _schedulers=[warmup_state, state_dict],
        )
        state_dict = current_state
    elif not isinstance(scheduler, SequentialLR) and saved_is_sequential:
        if state_dict["_schedulers"][-1]["last_epoch"] == -1:
            raise ValueError("Cannot restore an unfinished warmup when the resumed scheduler has no warmup wrapper")
        state_dict = state_dict["_schedulers"][-1]
    scheduler.load_state_dict(state_dict)


class WarmupDecayLR(LRScheduler):
    """Explicit-horizon warmup/decay with absolute LRs and a fixed decay floor.

    Args:
        optimizer (Optimizer): Optimizer with per-group peak learning rates.
        style (str): Validated constant, linear, cosine, wsd or wsd_minus_sqrt schedule.
        minimum (float): Minimum LR shared by the parameter groups.
        warmup (int): Number of warmup updates starting from zero LR.
        decay (int): Full schedule horizon in optimizer updates.
        tail (int | None): WSD decay-tail length, otherwise None.
        initial_step (int): Schedule position consumed by the first optimizer update; zero preserves existing recipes.
        min_lr_ratio (float): Per-group terminal fraction for wsd_minus_sqrt.
            That opt-in style uses the existing completed-update numbering, including zero LR
            for the first update when warmup is enabled. Other styles retain absolute lr_min.
    """

    def __init__(
        self,
        optimizer: Optimizer,
        style: str,
        minimum: float,
        warmup: int,
        decay: int,
        tail: int | None,
        min_lr_ratio: float = 0.1,
        initial_step: int = 0,
    ) -> None:
        self.style = style
        self.minimum = minimum
        # A group multiplier is an explicit opt-in; ordinary groups retain the
        # absolute floor used by existing explicit-horizon recipes.
        self.minimums = [minimum * group.get("lr_multiplier", 1.0) for group in optimizer.param_groups]
        self.warmup = warmup
        self.decay = decay
        self.tail = tail
        self.initial_step = initial_step
        if style == "wsd_minus_sqrt":
            self.min_lr_ratio = min_lr_ratio
        super().__init__(optimizer)

    def get_lr(self) -> list[float]:
        """Compute absolute LRs for the next update from completed updates.

        Returns:
            list[float]: Per-group LRs for the next update.
        """
        step = self.last_epoch + self.initial_step
        if self.warmup > 0 and step <= self.warmup:
            return [peak * float(step) / float(self.warmup) for peak in self.base_lrs]
        if self.style == "constant":
            return list(self.base_lrs)
        if step > self.decay:
            if self.style == "wsd_minus_sqrt":
                return [peak * self.min_lr_ratio for peak in self.base_lrs]
            return list(self.minimums)
        if self.style in ("wsd", "wsd_minus_sqrt"):
            assert self.tail is not None
            start = self.decay - self.tail
            ratio = 0.0 if step <= start else float(step - start) / float(self.tail)
        else:
            ratio = float(step - self.warmup) / float(self.decay - self.warmup)
        if self.style == "wsd_minus_sqrt":
            coefficient = self.min_lr_ratio + (1.0 - self.min_lr_ratio) * (1.0 - math.sqrt(ratio))
            return [peak * coefficient for peak in self.base_lrs]
        coefficient = 1.0 - ratio if self.style == "linear" else 0.5 * (math.cos(math.pi * ratio) + 1.0)
        return [floor + coefficient * (peak - floor) for peak, floor in zip(self.base_lrs, self.minimums, strict=True)]

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        """Reject recipe changes when restoring the opt-in minus-sqrt schedule.

        Existing scheduler checkpoint behavior is retained for the other styles.
        """
        saved_minimum = state_dict.get("minimum", self.minimum)
        saved_floors = state_dict.get("minimums", [saved_minimum] * len(state_dict["base_lrs"]))
        expected_floors = [saved_minimum * group.get("lr_multiplier", 1.0) for group in self.optimizer.param_groups]
        if saved_floors != expected_floors:
            raise ValueError(
                "Cannot resume scheduler with changed group LR multipliers; restore optimizer arguments "
                "or rebuild the scheduler explicitly"
            )
        initial_step = state_dict.get("initial_step", 0)
        if initial_step != self.initial_step:
            raise ValueError(f"Cannot resume with changed initial_step: {initial_step} != {self.initial_step}")
        minus_sqrt = self.style == "wsd_minus_sqrt" or state_dict.get("style") == "wsd_minus_sqrt"
        if minus_sqrt or self.initial_step:
            keys: tuple[str, ...] = ("style", "warmup", "decay", "tail", "min_lr_ratio", "base_lrs")
            if self.initial_step:
                keys += ("minimum",)
            for key in keys:
                if state_dict.get(key) != getattr(self, key, None):
                    raise ValueError(
                        f"Cannot resume scheduler with changed {key}: "
                        f"{state_dict.get(key)!r} != {getattr(self, key, None)!r}"
                    )
        super().load_state_dict(state_dict)
        # Older checkpoints stored only the shared absolute floor. Rebuild its
        # per-group representation instead of retaining constructor defaults.
        self.minimums = list(saved_floors)
        if minus_sqrt or self.initial_step:
            for group, lr in zip(self.optimizer.param_groups, self._last_lr, strict=True):
                group["lr"] = lr


def build_lr_scheduler(optimizer: Optimizer, config: "LRConfig", total_steps: int) -> LRScheduler:
    """Build a scheduler whose initial LR is used by the first optimizer
    update.

    Explicit step counts use completed optimizer updates, rather than microsteps.
    With fixed GBS this is equivalent to a sample-count schedule. The
    caller advances the scheduler after each update; resume restores its state.
    Existing recipes without explicit counts retain their legacy schedulers.

    Args:
        optimizer (Optimizer): Optimizer with the configured peak LR in each group.
        config (LRConfig): Schedule type, floor and optional explicit horizons.
        total_steps (int): Run length used only when no decay horizon is specified.

    Returns:
        LRScheduler: Initialized scheduler, including the LR for update zero.
    """
    initial_step = getattr(config, "initial_step", 0)
    decay = config.decay_steps if config.decay_steps is not None else total_steps
    warmup = config.warmup_steps
    if warmup is None:
        warmup = int(config.warmup_ratio * decay if config.warmup_ratio < 1 else config.warmup_ratio)
    if warmup < 0 or decay <= 0 or config.lr_min < 0:
        raise ValueError("Warmup and minimum LR must be nonnegative; decay_steps must be positive")
    is_wsd = config.lr_type in ("wsd", "wsd_minus_sqrt")
    explicit = is_wsd or config.warmup_steps is not None or config.decay_steps is not None or initial_step == 1
    if not explicit:
        # Preserve existing recipes, including SequentialLR checkpoint format.
        warmup_scheduler = LambdaLR(optimizer, lambda step: step / warmup if step < warmup else 1)
        scheduler: LRScheduler
        if config.lr_type == "linear":
            scheduler = LinearLR(
                optimizer,
                start_factor=1.0,
                end_factor=config.lr_min / optimizer.defaults["lr"],
                total_iters=decay - warmup,
            )
        elif config.lr_type == "cosine":
            scheduler = RatioCosineAnnealingLR(optimizer, T_max=decay - warmup, eta_min=config.lr_min)
        elif config.lr_type == "constant":
            scheduler = LambdaLR(optimizer, lambda step: 1.0)
        else:
            raise ValueError(f"Unsupported lr type: {config.lr_type}")
        if warmup == 0:
            return scheduler
        return SequentialLR(optimizer, [warmup_scheduler, scheduler], milestones=[warmup])

    if warmup >= decay:
        raise ValueError("warmup_steps must be smaller than the full decay_steps horizon")
    tail = config.wsd_decay_steps
    if is_wsd and (tail is None or tail <= 0 or tail > decay - warmup):
        raise ValueError("WSD requires 0 < wsd_decay_steps <= decay_steps - warmup_steps")
    if not is_wsd and tail is not None:
        raise ValueError("wsd_decay_steps is only valid for a WSD schedule")
    peaks = [group["lr"] for group in optimizer.param_groups]
    floors = [config.lr_min * group.get("lr_multiplier", 1.0) for group in optimizer.param_groups]
    if any(
        peak <= 0 or (config.lr_type != "wsd_minus_sqrt" and floor > peak)
        for peak, floor in zip(peaks, floors, strict=True)
    ):
        raise ValueError("Each peak LR must be positive and at least lr_min")

    if config.lr_type == "wsd_minus_sqrt":
        ratio = config.wsd_min_lr_ratio
        if not math.isfinite(ratio) or not 0.0 <= ratio <= 1.0:
            raise ValueError("wsd_min_lr_ratio must be finite and in [0, 1]")
        return WarmupDecayLR(optimizer, config.lr_type, config.lr_min, warmup, decay, tail, ratio, initial_step)
    return WarmupDecayLR(optimizer, config.lr_type, config.lr_min, warmup, decay, tail, initial_step=initial_step)
