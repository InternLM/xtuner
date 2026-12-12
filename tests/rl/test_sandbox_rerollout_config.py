"""Task assembly rejects reuse of retired sandbox Attempt sessions."""

import pytest
from mini_agent import HarnessSpec, SequenceLimits

from xtuner.v1.datasets.config import DataloaderConfig
from xtuner.v1.rl.agent_loop.trial_agent_loop import TrialAgentLoopConfig
from xtuner.v1.rl.agent_loop.trial_agent_loop.sandbox.types import SandboxRuntimeConfig
from xtuner.v1.rl.agent_loop.trial_agent_loop.trial.sandbox_trial import SandboxTrialConfig
from xtuner.v1.rl.agent_loop_manager import TaskSpecConfig
from xtuner.v1.rl.agent_loop_manager.disagg_agent_loop_manager import DisaggTaskSpecConfig
from xtuner.v1.rl.agent_loop_manager.disagg_producer import DisaggAsyncProduceStrategyConfig
from xtuner.v1.rl.agent_loop_manager.producer import AsyncProduceStrategyConfig
from xtuner.v1.rl.agent_loop_manager.sampler import SamplerConfig


@pytest.mark.parametrize("disagg", [False, True])
@pytest.mark.parametrize("trigger", [-1, 0, 1])
def test_task_rejects_expired_sandbox_rerollout_before_starting_resources(tmp_path, disagg, trigger):
    loop = TrialAgentLoopConfig(
        hf_checkpoint="unused",
        trial_cfg=SandboxTrialConfig(
            runtime=SandboxRuntimeConfig(
                endpoint="http://unused",
                project="test",
                credential_file="unused",
                harness=HarnessSpec("mini_swe"),
            )
        ),
        model_name="test",
        model_url="http://unused",
        work_dir=tmp_path,
        limits=SequenceLimits(4096, 4096, 100),
    )
    task_type = DisaggTaskSpecConfig if disagg else TaskSpecConfig
    strategy_type = DisaggAsyncProduceStrategyConfig if disagg else AsyncProduceStrategyConfig
    options = dict(
        task_name="test",
        agent_loop_config=loop,
        sampler_config=SamplerConfig(dataloader_cfg=DataloaderConfig()),
        produce_strategy_config=strategy_type(tail_batch_trigger_size=trigger),
    )
    if trigger >= 0:
        with pytest.raises(ValueError, match="TrialAgentLoopConfig requires tail_batch_trigger_size=-1"):
            task_type(**options)
    else:
        assert task_type(**options).agent_loop_config is loop
    assert list(tmp_path.iterdir()) == []
