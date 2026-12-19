"""Match packed-attention work across DP ranks without changing step
contents."""

import numpy as np
from torch.utils.data import ConcatDataset

from xtuner.v1.utils import log_rank0

from .ncp_packed import NCPPackedDataset
from .sampler import ParallelSampler


class AttentionBalancedSampler(ParallelSampler):
    """Group similar sum(L_doc**2) costs inside each global optimizer batch.

    ParallelSampler strides the global order by DP size. Sorting within each global batch therefore groups adjacent
    costs into synchronous microsteps. Alternate rank assignment across groups so one rank does not always receive the
    largest cost. SP peers share a DP-local rank and receive identical rows.

    Padding/truncation and shuffling happen first, reordering second, and resume slicing last. Consequently step
    membership and repeated tail rows match the ordinary ParallelSampler, while resuming reproduces the same suffix.
    """

    dp_attention_balance = True

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        parts = self.dataset.datasets if isinstance(self.dataset, ConcatDataset) else [self.dataset]
        if not parts or not all(isinstance(part, NCPPackedDataset) for part in parts):
            raise ValueError("DP attention balancing requires NCPPackedDataset (or a concat of them)")
        self._parts = parts
        self._costs: np.ndarray | None = None

    def _get_global_indices(self) -> list[int]:
        indices = super()._get_global_indices()
        if self.world_size == 1 or not indices:
            return indices
        if self._costs is None:
            self._costs = np.concatenate([part.attention_costs for part in self._parts])
        costs = self._costs
        batches = np.asarray(indices, dtype=np.int64).reshape(-1, self.global_batch_size)
        order = np.argsort(-costs[batches], axis=1, kind="stable")
        balanced = np.take_along_axis(batches, order, axis=1)
        groups = balanced.reshape(-1, self.global_batch_size // self.world_size, self.world_size)
        groups[:, 1::2, :] = groups[:, 1::2, ::-1].copy()
        before = costs[batches].reshape(-1, self.world_size).max(axis=1).sum()
        after = costs[balanced].reshape(-1, self.world_size).max(axis=1).sum()
        log_rank0.info(
            f"[DP attention balance] epoch={self.epoch}, dp_size={self.world_size}, "
            f"global_batch_size={self.global_batch_size}, cost=sum(doc_length^2), "
            f"sum_microstep_max_cost_ratio={after / before:.6f}; "
            "reordered within each optimizer batch only (proxy, not measured speedup)."
        )
        return balanced.reshape(-1).tolist()

    def get_state_dict(self, total_consumed_steps: int):
        state = super().get_state_dict(total_consumed_steps)
        state.update(
            dp_attention_balance=True, balance_version=1, global_batch_size=self.global_batch_size, seed=self.seed
        )
        return state

    def load_state_dict(self, state_dict) -> None:
        expected = dict(
            dp_attention_balance=True,
            balance_version=1,
            global_batch_size=self.global_batch_size,
            world_size=self.world_size,
            seed=self.seed,
            round_up=self.round_up,
            total_size=self.total_size,
        )
        for name, value in expected.items():
            if state_dict.get(name) != value:
                raise ValueError(
                    f"DP attention sampler resume mismatch for {name}: {state_dict.get(name)!r} != {value!r}"
                )
        if not 0 <= state_dict["step"] <= self.total_size or state_dict["step"] % self.world_size:
            raise ValueError("DP attention sampler resume offset must align across DP ranks")
        super().load_state_dict(state_dict)
