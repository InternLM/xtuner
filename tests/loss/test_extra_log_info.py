import torch

from xtuner.v1.model.utils import ModelForwardExtraLogInfo


def _chunk_rows(n_chunks: int, value: float) -> torch.Tensor:
    return torch.full((n_chunks, 1), value, dtype=torch.float64)


class TestExtraLogInfoAppend:
    def test_unequal_chunk_counts_accumulate(self) -> None:
        # Packs of different lengths split into different numbers of chunks; sum and max keys
        # still reduce over every micro batch, including one shaped like the first again.
        log_info = ModelForwardExtraLogInfo()
        for n_chunks, count, ratio in ((60, 2.0, 0.5), (54, 3.0, 0.9), (60, 2.0, 0.7)):
            log_info.append(
                {
                    "reduced_train_policy_valid_count": _chunk_rows(n_chunks, count),
                    "max_ratio": _chunk_rows(n_chunks, ratio),
                }
            )
        reduced = log_info.get()
        assert reduced["reduced_train_policy_valid_count"] == 60 * 2.0 + 54 * 3.0 + 60 * 2.0
        assert reduced["max_ratio"] == 0.9

    def test_equal_chunk_counts_keep_the_micro_batch_axis(self) -> None:
        log_info = ModelForwardExtraLogInfo()
        log_info.append(
            {"reduced_train_policy_valid_count": _chunk_rows(4, 1.0), "local_base_loss": torch.tensor(0.5)}
        )
        log_info.append(
            {"reduced_train_policy_valid_count": _chunk_rows(4, 2.0), "local_base_loss": torch.tensor(1.5)}
        )
        reduced = log_info.get()
        assert reduced["reduced_train_policy_valid_count"] == 12.0
        assert reduced["local_base_loss"] == 2.0
