"""TestTrainerETA
test_sp_shards: A padding-only shard and a busy shard have the same remaining steps.
test_without_sp: Preserve token-based estimates without sequence parallelism.
test_last_step: A completed run has no remaining time.
"""

import pytest

from xtuner.v1.train.trainer import estimate_eta_seconds


class TestTrainerETA:
    """检查 SFT 训练进度日志中的剩余时间。"""

    @pytest.mark.parametrize("tgs", [0.0, 400.0])
    def test_sp_shards(self, tgs: float) -> None:
        # 同一步中，纯填充的分片和含有效 token 的分片都还需完成五次同步更新。
        seconds = estimate_eta_seconds(
            remaining_steps=5, step_time=52.0, sp_size=8, avg_tokens_per_step=26288, tgs=tgs
        )
        assert seconds == 260.0

    def test_without_sp(self) -> None:
        # 未开启序列并行时，仍按历史平均 token 数和当前吞吐估算。
        seconds = estimate_eta_seconds(
            remaining_steps=5, step_time=52.0, sp_size=1, avg_tokens_per_step=26000, tgs=400
        )
        assert seconds == 325.0

    def test_last_step(self) -> None:
        # 最后一步即使只分到填充，也应显示零秒。
        seconds = estimate_eta_seconds(remaining_steps=0, step_time=52.0, sp_size=8, avg_tokens_per_step=26288, tgs=0)
        assert seconds == 0.0
