"""TestTimeReward
- test_mixed_group
- test_missing_and_degenerate
"""

from types import SimpleNamespace

import pytest

from xtuner.v1.rl.time_reward import apply_time_reward


def trial(sid, seconds, score=1, terminal="Complete"):
    return SimpleNamespace(
        session_id=sid,
        reward={"score": score},
        extra_fields=dict(agent_terminal=terminal, verified_score=score, agent_run_time=seconds),
    )


class TestTimeReward:
    """时间项只在符合条件的逻辑作答之间零和分配。"""

    def test_mixed_group(self):
        # 同一 SID 的两个分支共用时间项，超时的满分保留原分。
        rows = [trial(1, 1), trial(1, 1), trial(2, 3), trial(3, 100, terminal="AgentTimeout"), trial(4, 7, 0)]
        for _ in range(2):
            apply_time_reward(rows, 0.8)
            assert [r.extra_fields["training_reward"] for r in rows] == pytest.approx(
                [1 + 8 / 75, 1 + 8 / 75, 1 - 8 / 75, 1, 0]
            )
            assert [r.reward["score"] for r in rows] == [1, 1, 1, 1, 0]
        with pytest.raises(ValueError, match="inconsistent"):
            apply_time_reward(rows + [trial(1, 2)], 0.8)

    def test_missing_and_degenerate(self):
        # 全成功或只有一个可计时的成功时保持原分。
        for rows in ([trial(1, 1), trial(2, 3)], [trial(1, None), trial(2, 1), trial(3, 2, 0)]):
            apply_time_reward(rows, 0.8)
            assert all(r.extra_fields["wall_clock_bonus"] == 0 for r in rows)
