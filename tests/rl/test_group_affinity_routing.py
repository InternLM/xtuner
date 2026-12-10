"""Group-affinity routing for stateless single-turn rollout requests."""

from __future__ import annotations

import asyncio
import unittest
from collections import Counter
from unittest.mock import MagicMock, patch

from xtuner.v1.data_proto.rl_data import RolloutState, SampleParams, Status
from xtuner.v1.rl.agent_loop.single_turn_agent_loop import SingleTurnAgentLoop
from xtuner.v1.rl.rollout.rollout_topology import RolloutEngine, RolloutServerProcess, RolloutTopology
from xtuner.v1.rl.rollout.utils import SessionRouter, routing_key_for
from xtuner.v1.rl.rollout.worker import RolloutWorkerInitResult
from xtuner.v1.rl.rollout.worker_registry import RolloutWorkerRegistry, WorkerLifecycleState


def _registry(num_workers: int) -> tuple[RolloutWorkerRegistry, list[object]]:
    actors: list[object] = [object() for _ in range(num_workers)]
    engines = []
    init_results = []
    for rank, actor in enumerate(actors):
        engines.append(
            RolloutEngine(
                engine_ranks=(rank,),
                dist_init_addr=f"addr{rank}",
                server_processes=(
                    RolloutServerProcess(
                        worker_rank=rank,
                        placement_group_bundle_idxs=(rank,),
                        weight_update_ranks=(rank,),
                    ),
                ),
            )
        )
        init_results.append(
            RolloutWorkerInitResult(rank=rank, server_url=f"http://worker-{rank}", session_url=f"http://session-{rank}")
        )
    registry = RolloutWorkerRegistry(rollout_topology=RolloutTopology(engines=tuple(engines)))
    registry.register_started_servers(
        init_results=tuple(init_results),
        workers_by_rank=tuple(actors),
        lifecycle_state=WorkerLifecycleState.ACTIVE,
    )
    return registry, actors


def _state(*, group_id: int | None, session_id: int | None = None, group_affinity: bool = False) -> RolloutState:
    return RolloutState(
        message=[],
        group_id=group_id,
        session_id=session_id,
        group_affinity=group_affinity,
    )


class TestGroupAffinityRouting(unittest.IsolatedAsyncioTestCase):
    async def test_same_group_shares_one_worker_and_groups_stay_balanced(self) -> None:
        # 行为:同一 group_id 的 k 条单轮请求固定到同一 worker,不同 group
        # 按 round-robin 均匀分散(8 组 / 4 worker = 每组 2 个 group)。
        registry, actors = _registry(4)
        router = SessionRouter(registry, max_idle_seconds=None)
        group_worker: dict[int, set[int]] = {}
        for group_id in range(8):
            for sample in range(8):
                state = _state(group_id=group_id, session_id=1000 + group_id * 8 + sample, group_affinity=True)
                worker = await router.get_worker(routing_key_for(state))
                group_worker.setdefault(group_id, set()).add(id(worker))

        self.assertTrue(all(len(workers) == 1 for workers in group_worker.values()))
        groups_per_worker = Counter(next(iter(workers)) for workers in group_worker.values())
        self.assertEqual(sorted(groups_per_worker.values()), [2, 2, 2, 2])
        self.assertEqual(len(groups_per_worker), len(actors))

    async def test_multi_turn_session_affinity_is_unchanged(self) -> None:
        # 行为:未开启 group affinity 的多轮请求仍按 session_id 粘滞,
        # 同一会话固定 worker,不同会话独立分配。
        registry, _ = _registry(4)
        router = SessionRouter(registry, max_idle_seconds=None)
        session_a = _state(group_id=3, session_id=111)
        session_b = _state(group_id=3, session_id=222)

        worker_a = await router.get_worker(routing_key_for(session_a))
        self.assertIs(await router.get_worker(routing_key_for(session_a)), worker_a)
        worker_b = await router.get_worker(routing_key_for(session_b))
        self.assertIs(await router.get_worker(routing_key_for(session_b)), worker_b)
        self.assertIsNot(worker_a, worker_b)

    def test_routing_keys_do_not_collide_across_groups_and_sessions(self) -> None:
        # 行为:group 路由键为负数,与 sampler 生成的非负 uuid4 session id 永不碰撞。
        self.assertEqual(routing_key_for(_state(group_id=0, session_id=99, group_affinity=True)), -1)
        self.assertEqual(routing_key_for(_state(group_id=5, session_id=99, group_affinity=True)), -6)
        self.assertEqual(routing_key_for(_state(group_id=5, session_id=99)), 99)
        keys = {routing_key_for(_state(group_id=g, group_affinity=True)) for g in range(64)}
        self.assertEqual(len(keys), 64)


class _FakeGenerate:
    def __init__(self) -> None:
        self.states: list[RolloutState] = []

    def remote(self, rollout_state: RolloutState):
        self.states.append(rollout_state)
        rollout_state.status = Status.COMPLETED

        async def _resolved() -> RolloutState:
            return rollout_state

        return _resolved()


class _FakeController:
    def __init__(self) -> None:
        self.generate = _FakeGenerate()


class TestSingleTurnAgentLoopGroupAffinity(unittest.TestCase):
    def test_generate_sample_opts_into_group_affinity(self) -> None:
        # 行为:单轮 loop 在调用推理引擎前把请求标记为 group 亲和。
        controller = _FakeController()
        with (
            patch("xtuner.v1.rl.agent_loop.agent_loop.load_tokenizer", MagicMock()),
            patch("xtuner.v1.rl.agent_loop.agent_loop.load_processor", MagicMock()),
        ):
            loop = SingleTurnAgentLoop(
                rollout_ctl=controller,  # type: ignore[arg-type]
                sample_params=SampleParams(),
                hf_checkpoint="unused",
            )
        state = _state(group_id=7, session_id=123)

        result = asyncio.run(loop.generate_sample(state))

        self.assertTrue(result.group_affinity)
        self.assertIs(controller.generate.states[0], state)


if __name__ == "__main__":
    unittest.main()