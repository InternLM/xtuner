"""TestTurnReward
- test_branch
- test_returns
- test_snapshots
"""

from types import SimpleNamespace

import pytest
from mini_agent.turns import TurnRecorder

from xtuner.v1.rl.turn_reward import TurnScores, turn_advantages


class TestTurnReward:
    """快照及分支按请求标识对齐。"""

    def test_branch(self):
        # 乱序的两条分支各自与共同父节点比较，缺测不跨越。
        scores = TurnScores(
            0,
            {
                "c": ("a", 0.1, True),
                "b": ("a", 0.7, True),
                "a": (None, 0.2, True),
                "d": ("b", None, True),
                "e": ("d", 1.0, True),
            },
            0.1,
        )
        rows = scores.align([("a", 1, 2), ("b", 3, 4), ("d", 4, 5), ("e", 5, 6)], [-100, 1, -100, 2, 3, 4])
        assert [r[-1] for r in rows] == pytest.approx([0.02, 0.05])
        other = scores.align([("a", 1, 2), ("c", 3, 4)], [-100, -100, -100, 4])
        assert [r[-1] for r in other] == pytest.approx([-0.01])
        assert not scores.align([("a", 1, 2), ("b", 2, 3), ("c", 3, 4)], [-100, -100, -100, 4])

    def test_returns(self):
        # β=0 保留标量路径，启用时只写 shifted 生成区间。
        actions = {str(i): (str(i - 1) if i else None, v, True) for i, v in enumerate([0.2, 0.7, 0.5, 1])}
        spans = [(str(i), i * 2 + 1, i * 2 + 2) for i in range(4)]
        for beta in (0.0, 0.1):
            targets = TurnScores(0, actions, beta, 1.0).align(spans, [-100, 1] * 4)
            state = SimpleNamespace(num_tokens=7, extra_fields={"turn_targets": targets})
            rows = turn_advantages([state], [0.5])
            if beta:
                assert rows[0] == pytest.approx([0.60, 0.5, 0.58, 0.5, 0.53, 0.5, 0.55])
            else:
                assert rows is None

    def test_snapshots(self, tmp_path):
        # 读取与重复工具返回不增加存储，符号链接拒绝读取。
        target = tmp_path / "a"
        target.write_text("before")
        rec = TurnRecorder(str(tmp_path), ["a"])
        for i in range(3):
            rec.received(dict(id=str(i), content=[dict(type="tool_use", id="x")]))
            if i == 1:
                target.write_text("after")
            if i == 2:
                target.unlink()
                target.symlink_to("other")
            rec.before_request([dict(content=[dict(type="tool_result", tool_use_id="x")])])
        assert [r["snapshot"] for r in rec.steps] == [0, 1, None]
