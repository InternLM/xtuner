"""TrialAgentLoop defaults consumed by the recipes and terminal conversion."""

from xtuner.v1.rl.agent_loop.trial_agent_loop import TrialAgentLoopConfig


def test_trial_loop_timeout_reward_defaults_to_zero():
    assert TrialAgentLoopConfig.model_fields["timeout_reward"].default == 0.0


def test_trial_loop_mask_truncated_turns_defaults_to_true():
    assert TrialAgentLoopConfig.model_fields["mask_truncated_turns"].default is True
