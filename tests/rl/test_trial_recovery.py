"""TestTrialRecovery
- test_exclusions
- test_limits
- test_gradient
"""

from types import SimpleNamespace

import pytest
import torch

from xtuner.v1.data_proto.rl_data import Status
from xtuner.v1.rl.loss import GRPOLossConfig, GRPOLossContext
from xtuner.v1.rl.recovery import GroupRecoveryConfig, RecoveryWindow, admit_slots, validate_recovered_batch


def group(n):
    rows = [
        SimpleNamespace(
            rollout_id=i,
            session_id=i,
            status=Status.COMPLETED,
            reward={"score": i % 2},
            train_meta=SimpleNamespace(supervised_tokens=1),
            extra_fields={},
        )
        for i in range(8)
    ]
    for p in rows[:n]:
        p.status = Status.FAILED
        p.reward = None
        p.extra_fields.update(trial_resolution="exhausted", trial_failures=[{"eligible": True}])
    return rows


class TestTrialRecovery:
    """组、批次、优化器分母与生产保护。"""

    def test_exclusions(self):
        # 按逻辑作答计数，未获准异常不能排除。
        cfg = GroupRecoveryConfig(group_size=8, batch_groups=64)
        rows = group(2)
        assert admit_slots(rows + [rows[-1]], cfg)
        assert not admit_slots(group(3), cfg)
        rows[0].extra_fields["trial_failures"][0]["eligible"] = False
        assert not admit_slots(rows, cfg)
        groups = []
        for i in range(64):
            rows = group(int(i < 32))
            assert admit_slots(rows, cfg)
            groups.append(rows[int(i < 32) :])
        validate_recovered_batch(groups)
        rows = group(1)
        assert admit_slots(rows, cfg)
        groups[-1] = rows[1:]
        with pytest.raises(ValueError, match="33"):
            validate_recovered_batch(groups)

    def test_limits(self):
        # 换组和同分没有共用预算。
        window = RecoveryWindow()
        info = dict(outcome="replaced", replacements=16, batch_groups=1, empty_batches=32)
        for _ in range(16):
            window.record(1, info)
        with pytest.raises(RuntimeError, match="replacement"):
            window.record(1, info)
        window.record(2, dict(info, outcome="kept"))
        info["outcome"] = "same_reward"
        for _ in range(31):
            window.record(2, info)
        with pytest.raises(RuntimeError, match="signal"):
            window.record(2, info)

    def test_gradient(self):
        # 仅改变全局分母，不改变有效作答的相对权重。
        for nominal in (None, 512):
            cfg = GRPOLossConfig(
                policy_loss_cfg=dict(loss_type="vanilla", cliprange_low=0.2, cliprange_high=0.2),
                loss_reduction="sample",
                nominal_trials=nominal,
            )
            args = SimpleNamespace(
                loss_weight=torch.ones(510),
                old_logprobs=torch.zeros(510),
                shifted_labels=torch.ones(510),
                is_weights=None,
            )
            GRPOLossContext._build_sample_mean_batches([SimpleNamespace(loss_cfg=cfg, loss_kwargs=args)])
            x = torch.ones(510, requires_grad=True)
            (x * args.policy_loss_weight).sum().backward()
            torch.testing.assert_close(x.grad, torch.full_like(x, 1 / (nominal or 510)))
