"""Map verified workspace changes to supervised completion intervals."""

from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class TurnScores:
    initial: float | None
    # Request -> (parent action request, verified score, changed workspace)
    actions: dict[str, tuple[str | None, float | None, bool]]
    beta: float = 0.0
    discount: float = 0.0

    def __post_init__(self):
        if not 0 <= self.discount <= 1 or not 0 <= self.beta <= 1:
            raise ValueError("turn coefficients must be within [0,1]")
        for score in [self.initial, *(s for _, s, _ in self.actions.values())]:
            if score is not None and (not isfinite(score) or not 0 <= score <= 1):
                raise ValueError("invalid turn score")

    def align(self, spans, labels):
        previous = None
        score = self.initial
        deltas = []
        for rid, start, end in spans:
            if rid not in self.actions:
                continue
            parent, value, changed = self.actions[rid]
            if previous != parent:
                # A rollback or summary cannot join unrelated states.
                score = None
                deltas.append(None)
            if changed:
                if score is None or value is None:
                    deltas.append(None)
                else:
                    deltas.append((rid, start, end, value - score))
            elif score != value or value is None:
                deltas.append(None)
            score = value
            previous = rid
        out = []
        future = 0.0
        for action in reversed(deltas):
            if action is None:
                future = 0.0
                continue
            rid, start, end, delta = action
            if not 0 <= start <= end <= len(labels):
                raise ValueError("turn outside token sequence")
            future = delta + self.discount * future
            if any(label != -100 for label in labels[max(1, start) : end]):
                out.append((rid, max(0, start - 1), end - 1, delta, future, self.beta * future))
        return out[::-1]


def turn_advantages(states, scalars):
    """Keep scalar dispatch unchanged for observation-only batches."""
    if not any(delta for state in states for *_, delta in state.extra_fields.get("turn_targets", ())):
        return None
    rows = []
    for state, base in zip(states, scalars, strict=True):
        row = [base] * state.num_tokens
        for _, start, end, _, _, change in state.extra_fields.get("turn_targets", ()):
            for pos in range(start, end):
                row[pos] += change
        rows.append(row)
    return rows
