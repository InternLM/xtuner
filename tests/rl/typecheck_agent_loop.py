"""Run with mypy: scalar and segmented APIs retain their public result types."""

from typing import assert_type

from ray import ObjectRef

from xtuner.v1.data_proto.rl_data import RolloutState
from xtuner.v1.rl.agent_loop.agent_loop import AgentLoopActor, AgentLoopSpec, RouterAgentLoop
from xtuner.v1.rl.agent_loop.single_turn_agent_loop import SingleTurnAgentLoopConfig
from xtuner.v1.rl.mini_agent_loop.loop import SandboxAgentLoop, SandboxAgentLoopConfig


async def sample_contracts(
    state: RolloutState,
    sandbox: SandboxAgentLoop,
    segmented_router: RouterAgentLoop[list[RolloutState]],
    scalar_router: RouterAgentLoop[RolloutState],
    segmented_actor: AgentLoopActor[list[RolloutState]],
    scalar_actor: AgentLoopActor[RolloutState],
) -> None:
    assert_type(await sandbox.generate_sample(state), list[RolloutState])
    assert_type(await sandbox.generate_sample(rollout_state=state), list[RolloutState])
    assert_type(await segmented_router.generate_sample(state), list[RolloutState])
    assert_type(await scalar_router.generate_sample(state), RolloutState)
    assert_type(segmented_actor.generate_sample.remote(state), ObjectRef[list[RolloutState]])
    assert_type(scalar_actor.generate_sample.remote(state), ObjectRef[RolloutState])
    assert_type(await sandbox.generate_group([state]), list[RolloutState])


def build_contracts(sandbox: SandboxAgentLoopConfig, scalar: SingleTurnAgentLoopConfig) -> None:
    assert_type(sandbox.build(None), AgentLoopSpec[list[RolloutState]])
    assert_type(scalar.build(None), AgentLoopSpec[RolloutState])
