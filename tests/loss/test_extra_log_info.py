import torch

from xtuner.v1.model.utils import ModelForwardExtraLogInfo


def _chunk_rows(n_chunks: int, value: float) -> torch.Tensor:
    return torch.full((n_chunks, 1), value, dtype=torch.float64)


class TestExtraLogInfoAppend:
    def test_unequal_chunk_counts_accumulate_sum_max_min(self) -> None:
        # Dynamic tree padding produces different physical bucket lengths (and thus different
        # LM-head chunk counts, e.g. 32 vs 64 vs 1) across micro-batches in one step.
        log_info = ModelForwardExtraLogInfo()
        for n_chunks, count, ratio_max, ratio_min in (
            (32, 2.0, 1.2, 0.8),
            (64, 3.0, 1.9, 0.4),
            (32, 1.5, 1.4, 0.6),
            (1, 0.0, 1.0, 1.0),
        ):
            log_info.append(
                {
                    "reduced_train_policy_valid_count": _chunk_rows(n_chunks, count),
                    "max_ratio": _chunk_rows(n_chunks, ratio_max),
                    "reduced_train_policy_ratio_max": _chunk_rows(n_chunks, ratio_max),
                    "reduced_train_policy_ratio_min": _chunk_rows(n_chunks, ratio_min),
                }
            )
        reduced = log_info.get()
        assert reduced["reduced_train_policy_valid_count"] == 32 * 2.0 + 64 * 3.0 + 32 * 1.5
        assert reduced["max_ratio"] == 1.9
        assert reduced["reduced_train_policy_ratio_max"] == 1.9
        assert reduced["reduced_train_policy_ratio_min"] == 0.4

    def test_equal_chunk_counts_keep_micro_batch_axis(self) -> None:
        log_info = ModelForwardExtraLogInfo()
        log_info.append(
            {"reduced_train_policy_valid_count": _chunk_rows(4, 1.0), "local_base_loss": torch.tensor(0.5)}
        )
        log_info.append(
            {"reduced_train_policy_valid_count": _chunk_rows(4, 2.0), "local_base_loss": torch.tensor(1.5)}
        )
        assert tuple(log_info["reduced_train_policy_valid_count"].shape) == (2, 4, 1)
        assert tuple(log_info["local_base_loss"].shape) == (2, 1)
        reduced = log_info.get()
        assert reduced["reduced_train_policy_valid_count"] == 12.0
        assert reduced["local_base_loss"] == 2.0
