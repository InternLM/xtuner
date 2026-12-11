"""CPU contracts for direct partial / HTTP complete-turn coexistence."""

import asyncio
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from xtuner.v1.rl.agent_loop import SingleTurnAgentLoopConfig
from xtuner.v1.rl.agent_loop.agent_loop import BaseAgentLoop
from xtuner.v1.rl.agent_loop_manager import AgentLoopManagerConfig, DisaggAgentLoopManagerConfig, produce_utils
from xtuner.v1.rl.agent_loop_manager.agent_loop_manager import TaskSpecConfig
from xtuner.v1.rl.agent_loop_manager.producer import AsyncProduceStrategyConfig
from xtuner.v1.rl.rollout.controller import RolloutController
from xtuner.v1.rl.rollout.worker_registry import WorkerLifecycleState
from xtuner.v1.train import rl_trainer as trainer


def task(partial=False, proxy=False, provenance=True):
    loop = (
        NS(requires_rollout_proxy=True, require_turn_provenance=provenance)
        if proxy
        else SingleTurnAgentLoopConfig.model_construct(sample_params=None)
    )
    return NS(agent_loop_config=loop, produce_strategy_config=NS(enable_partial_rollout=partial))


def config(tasks, cross=True, backend="lmdeploy", disagg=False):
    manager = DisaggAgentLoopManagerConfig.model_construct(tasks=tasks) if disagg else NS(tasks=tasks)
    return NS(
        agent_loop_manager_cfg=manager,
        rollout_config=NS(
            cross_weight_update_rollout=object() if cross else None,
            health_check_failure_threshold=0,
            rollout_backend=backend,
        ),
        enable_evaluate=False,
        enable_initial_evaluate=False,
        eval_agent_loop_manager_cfg=None,
        load_checkpoint_cfg=NS(checkpoint_path=None),
        auto_resume=False,
    )


def test_direct_consistency_and_cross_weight_matrix():
    for cross in (False, True):
        cfg = config([task(True), task(False)], cross=cross)
        with pytest.raises(ValueError, match="cannot mix"):
            trainer._validate_cross_weight_update_rollout_config(cfg)
    for tasks in ([task(True), task(proxy=True)], [task(False)], [task(proxy=True)]):
        trainer._validate_cross_weight_update_rollout_config(config(tasks))
    assert not trainer._resolve_direct_partial_rollout_flag(NS(tasks=task(proxy=True)))
    cases = [
        (config([task(True)], backend="vllm"), "LMDeploy"),
        (config([task(True)], disagg=True), "disaggregated"),
        (config([task(proxy=True, provenance=False)]), "provenance"),
        (config([task(True, proxy=True)]), "Complete-turn"),
    ]
    no_ids = task(True)
    no_ids.agent_loop_config.sample_params = NS(return_token_ids=False)
    cases.append((config([no_ids]), "return_token_ids"))
    for cfg, message in cases:
        with pytest.raises(ValueError, match=message):
            trainer._validate_cross_weight_update_rollout_config(cfg)


@pytest.mark.parametrize("partial", [False, True])
@pytest.mark.parametrize("disagg", [False, True])
def test_single_broadcast(partial, disagg):
    cfg = config([task(partial), task(proxy=True)], cross=False, disagg=disagg)
    # External construction is mocked; execute the actual trainer build path.
    cfg.agent_loop_manager_cfg = MagicMock(tasks=cfg.agent_loop_manager_cfg.tasks)
    cfg.tokenizer_path = "unused"
    cfg.sync_weights_interval = 1
    owner = MagicMock(_enable_evaluate=False)
    with patch.object(trainer.AutoTokenizer, "from_pretrained"), patch.object(trainer.ray, "get"):
        trainer.BaseRLTrainer._build_agent_loop_components(owner, cfg, MagicMock())
    calls = owner.rollout_controller.set_enable_partial_rollout.remote
    if partial:
        calls.assert_called_once_with(True)
    else:
        calls.assert_not_called()


@pytest.mark.parametrize("manager_type", [AgentLoopManagerConfig, DisaggAgentLoopManagerConfig])
@pytest.mark.parametrize("cross", [False, True])
def test_manager_retains_only_proxy_tasks(manager_type, cross):
    for proxy in (False, True):
        loop = MagicMock(requires_rollout_proxy=proxy)
        strategy = MagicMock(tail_batch_trigger_size=-1)
        spec = TaskSpecConfig.model_construct(
            task_name="task",
            agent_loop_config=loop,
            produce_strategy_config=strategy,
            sampler_config=MagicMock(),
            judger_config=None,
            weight=1.0,
        )
        manager_type.model_construct(tasks=spec).build(
            rollout_controller=MagicMock(),
            tokenizer=MagicMock(),
            replay_buffer=MagicMock(),
            cross_weight_update_rollout=object() if cross else None,
        )
        assert strategy.build.call_args.kwargs["retain_live_tasks"] is (cross and proxy)
        assert "rollout_controller" not in strategy.build.call_args.kwargs


def test_abort_and_loop_pause_do_not_reenter_barrier():
    controller = RolloutController.__new__(RolloutController)
    controller.config = NS(cross_weight_update_rollout=object())
    controller._require_request_barrier = MagicMock(return_value="paused-barrier")
    controller._run_on_barrier_workers = MagicMock()
    controller._broadcast_to_workers = MagicMock()
    controller.pause_generation = MagicMock(side_effect=AssertionError("barrier re-entry"))

    async def abort():
        controller.abort_workers()

    owner = NS(_judger_pause_event=asyncio.Event(), rollout_ctl=NS(abort_workers=NS(remote=abort)))
    asyncio.run(BaseAgentLoop.pause(owner))
    assert not owner._judger_pause_event.is_set()
    controller._require_request_barrier.assert_called_once_with("paused")
    controller._run_on_barrier_workers.assert_called_once_with("paused-barrier", "pause_generation")
    controller.config.cross_weight_update_rollout = None
    controller.abort_workers()
    controller._broadcast_to_workers.assert_called_once_with("pause_generation", WorkerLifecycleState.ACTIVE)


def test_pause_timeout_cancels_before_raising(monkeypatch):
    asyncio.run(_pause_timeout(monkeypatch))


async def _pause_timeout(monkeypatch):
    pending = produce_utils._PendingTasks()
    cancelled = asyncio.Event()

    async def work():
        try:
            await asyncio.Event().wait()
        finally:
            cancelled.set()

    # Exercise actual task ownership and producer forwarding, not just a mock counter.
    job = asyncio.create_task(work())
    await asyncio.sleep(0)
    await pending.schedule_one(max_pending=1, should_abort=lambda: False, spawn_one=AsyncMock(return_value=job))
    strategy = AsyncProduceStrategyConfig().build()
    strategy._pending_tasks = pending
    monkeypatch.setattr(produce_utils, "PRODUCER_PAUSE_PENDING_TASK_TIMEOUT_S", -1)
    monkeypatch.setattr(produce_utils, "request_agent_loop_pause", AsyncMock())
    with pytest.raises(TimeoutError, match="before offload"):
        await strategy.pause_produce(NS(task_name="direct"), fail_on_timeout=True)
    assert cancelled.is_set()
    assert pending.count() == 0
