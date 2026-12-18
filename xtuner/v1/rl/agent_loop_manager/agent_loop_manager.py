from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

from pydantic import BaseModel, ConfigDict, Field, InstanceOf, model_validator

from transformers import PreTrainedTokenizer, PreTrainedTokenizerFast
from xtuner.v1.data_proto.rl_data import Status
from xtuner.v1.rl.agent_loop import AgentLoopConfig, IsValidSampleFn
from xtuner.v1.rl.judger import ComposedJudgerConfig, JudgerConfig, build_judger
from xtuner.v1.rl.replay_buffer import ReplayBuffer
from xtuner.v1.rl.rollout import RolloutController
from xtuner.v1.rl.rollout.cross_weight_update_rollout import CrossWeightUpdateRolloutConfig
from xtuner.v1.rl.utils import await_cancellable_tasks
from xtuner.v1.rl.utils.async_utils import finish_owned
from xtuner.v1.utils import get_logger

from .produce_utils import (
    _MANAGER_STATE_PATH,
    _STATUS_POLL_INTERVAL_S,
    _TASK_CHECKPOINT_DIR,
    ProduceBatchResult,
    _TaskRunner,
    _TaskSamplerView,
    allocate_task_batch_sizes,
    check_expired_rerollout,
    get_pending_task_counts,
    manager_state_path,
    refresh_for_all_tasks,
    take_train_batch,
    task_checkpoint_path,
)
from .producer import (
    ProduceContext,
    ProduceProgress,
    ProduceStrategy,
    ProduceStrategyConfig,
    SyncProduceStrategyConfig,
)
from .sampler import Sampler, SamplerConfig


if TYPE_CHECKING:
    from xtuner.v1.rl.distillation import RolloutTeacherScorerConfig


class TaskSpecConfig(BaseModel):
    """Configuration for one task managed by ``AgentLoopManager``.

    A task spec binds together the dataset sampler, agent loop, optional judger,
    production strategy, and sampling weight for one RL data source. Multi-task
    training is represented as a list of ``TaskSpecConfig`` objects.

    Args:
        task_name (str): Unique task name used for logging, replay-buffer
            routing, and checkpoint state.
        weight (float): Relative batch allocation weight for this task in
            multi-task training. Defaults to 1.0.
        agent_loop_config (AgentLoopConfig): Agent loop configuration used to
            generate rollout samples for this task.
        judger_config (JudgerConfig | ComposedJudgerConfig | None): Optional
            judger configuration used to score generated samples. Defaults to
            None.
        is_valid_sample_fn (IsValidSampleFn | None): Optional validity check
            applied by the agent loop after generation. Defaults to None.
        produce_strategy_config (ProduceStrategyConfig): Strategy used to
            produce rollout samples. Defaults to ``SyncProduceStrategyConfig``.
        sampler_config (SamplerConfig): Dataset sampler configuration for this
            task.

    **Examples:**

    Example configuration for one task::

        task = TaskSpecConfig(
            task_name="gsm8k",
            weight=1.0,
            agent_loop_config=SingleTurnAgentLoopConfig(
                hf_checkpoint="Qwen/Qwen3-8B",
                sample_params=SampleParams(max_tokens=1024),
            ),
            judger_config=GSM8KJudgerConfig(),
            sampler_config=SamplerConfig(dataloader_cfg=dataloader_cfg, prompt_repeat_k=8),
        )
    """

    model_config = ConfigDict(extra="forbid", arbitrary_types_allowed=True)

    task_name: str
    weight: float = Field(default=1.0, ge=0.0)
    # Preserve the concrete config; generic revalidation would erase Runner fields.
    agent_loop_config: InstanceOf[AgentLoopConfig[Any]]
    judger_config: JudgerConfig | ComposedJudgerConfig | None = None
    is_valid_sample_fn: IsValidSampleFn | None = None
    produce_strategy_config: ProduceStrategyConfig = SyncProduceStrategyConfig()
    sampler_config: SamplerConfig

    @model_validator(mode="after")
    def _check_expired_rerollout(self) -> TaskSpecConfig:
        check_expired_rerollout(self.agent_loop_config, self.produce_strategy_config)
        return self


class AgentLoopManagerConfig(BaseModel):
    """Configuration for the agent loop manager.

    ``AgentLoopManagerConfig`` defines the rollout-producing side of RL
    training. It may manage a single task or a weighted list of tasks, and each
    task owns its sampler, agent loop, judger, and production strategy.

    Args:
        tasks (list[TaskSpecConfig] | TaskSpecConfig): One task config or a
            list of task configs. Task names must be unique when a list is
            provided.

    **Examples:**

    Example configuration for a single-task manager::

        config = AgentLoopManagerConfig(
            tasks=TaskSpecConfig(
                task_name="gsm8k",
                agent_loop_config=SingleTurnAgentLoopConfig(
                    hf_checkpoint="Qwen/Qwen3-8B",
                    sample_params=SampleParams(max_tokens=1024),
                ),
                judger_config=GSM8KJudgerConfig(),
                sampler_config=SamplerConfig(dataloader_cfg=dataloader_cfg, prompt_repeat_k=8),
            )
        )
    """

    model_config = ConfigDict(extra="forbid", arbitrary_types_allowed=True)

    tasks: list[TaskSpecConfig] | TaskSpecConfig

    def build(
        self,
        rollout_controller: RolloutController,
        tokenizer: PreTrainedTokenizer | PreTrainedTokenizerFast,
        replay_buffer: ReplayBuffer,
        logger=None,
        sync_weights_interval: int = 1,
        rollout_teacher_scorer_config: RolloutTeacherScorerConfig | None = None,
        *,
        cross_weight_update_rollout: CrossWeightUpdateRolloutConfig | None = None,
        enable_return_routed_experts: bool = False,
    ) -> AgentLoopManager:
        tasks = self.tasks if isinstance(self.tasks, list) else [self.tasks]
        if not tasks:
            raise ValueError("AgentLoopManagerConfig requires at least one task config.")

        seen_task_names: set[str] = set()
        task_runners: list[_TaskRunner] = []
        for order, task_cfg in enumerate(tasks):
            if task_cfg.task_name in seen_task_names:
                raise ValueError(f"Duplicate task_name found in AgentLoopManagerConfig: {task_cfg.task_name}")
            seen_task_names.add(task_cfg.task_name)

            agent_loop = task_cfg.agent_loop_config.build(
                rollout_controller=rollout_controller,
                judger=build_judger(task_cfg.judger_config) if task_cfg.judger_config is not None else None,
                logger=logger,
                is_valid_sample_fn=task_cfg.is_valid_sample_fn,
                rollout_teacher_scorer_config=rollout_teacher_scorer_config,
                require_routed_experts=enable_return_routed_experts,
            )
            produce_strategy = task_cfg.produce_strategy_config.build(
                sync_weights_interval=sync_weights_interval,
                retain_live_tasks=(
                    cross_weight_update_rollout is not None and task_cfg.agent_loop_config.requires_rollout_proxy
                ),
            )
            sampler = task_cfg.sampler_config.build(tokenizer=tokenizer, replay_buffer=replay_buffer)
            task_runners.append(
                _TaskRunner(
                    task_name=task_cfg.task_name,
                    agent_loop=agent_loop,
                    produce_strategy=produce_strategy,
                    sampler=sampler,
                    weight=task_cfg.weight,
                    order=order,
                )
            )

        return AgentLoopManager(
            task_runners=task_runners,
            replay_buffer=replay_buffer,
            rollout_controller=rollout_controller,
            logger=logger,
            cross_weight_update_rollout=cross_weight_update_rollout,
        )


class AgentLoopManager:
    _TASK_CHECKPOINT_DIR = _TASK_CHECKPOINT_DIR
    _MANAGER_STATE_PATH = _MANAGER_STATE_PATH
    _STATUS_POLL_INTERVAL_S = _STATUS_POLL_INTERVAL_S
    _GATE_HEALTH_POLL_INTERVAL_S = 5.0
    _GATE_HEALTH_RPC_GRACE_S = 15.0
    task_runners: list[_TaskRunner]
    replay_buffer: ReplayBuffer
    _rollout_controller: RolloutController
    data_sampler: Sampler | _TaskSamplerView
    name: str
    logger: Any
    task_names: list[str]

    def __init__(
        self,
        task_runners: list[_TaskRunner],
        replay_buffer: ReplayBuffer,
        rollout_controller: RolloutController,
        logger=None,
        cross_weight_update_rollout: CrossWeightUpdateRolloutConfig | None = None,
    ):
        if not task_runners:
            raise ValueError("AgentLoopManager requires at least one task runner.")
        if sum(task.weight for task in task_runners) <= 0:
            raise ValueError("At least one task weight must be positive for AgentLoopManager.")

        self.task_runners = task_runners
        self.replay_buffer = replay_buffer
        self._rollout_controller = rollout_controller
        self.cross_weight_update_rollout = cross_weight_update_rollout
        self.data_sampler = (
            task_runners[0].sampler
            if len(task_runners) == 1
            else _TaskSamplerView([task.sampler for task in task_runners])
        )
        self.name = task_runners[0].task_name if len(task_runners) == 1 else "multi_task"
        self.logger = get_logger() if logger is None else logger
        self.task_names = [task.task_name for task in task_runners]
        # One stable production ledger for the manager lifetime. Windows update targets and the consume step;
        # groups delivered after a window returns add their increments to the next report.
        self._produce_progress = ProduceProgress.build(
            task_names=self.task_names,
            target_samples={task_name: 0 for task_name in self.task_names},
        )

    async def produce_batch(
        self,
        batch_size: int,
        train_step: int,
        *,
        model_step: int,
        abort_on_pause: bool = False,
    ) -> ProduceBatchResult:
        # 生产入 buffer -> 安全暂停 rollout -> 取非空训练 batch；live Agent 可跨权重更新继续执行。
        if batch_size <= 0:
            raise ValueError(f"produce_batch expects batch_size > 0, got {batch_size}")
        start = time.perf_counter()
        self.logger.info(
            f"[AgentLoopManager][{self.name}] Start produce_batch: train_step={train_step} model_step={model_step} batch_size={batch_size}"
        )
        current_sizes = allocate_task_batch_sizes(self.task_runners, batch_size, train_step)
        active_tasks = [task for task in self.task_runners if current_sizes[task.task_name] > 0]
        assert active_tasks, "No active tasks found"

        # Re-target the stable ledger without replacing it or clearing increments from earlier windows.
        # 先更新消费步，训练/切换期间完成交付的旧组按本次消费步判定 staleness。
        progress = self._produce_progress
        progress.target_samples.clear()
        progress.target_samples.update(current_sizes)
        progress.next_consumer_step = train_step

        await self._rollout_controller.continue_generation.remote(model_step=model_step)  # type: ignore[attr-defined]
        if self.cross_weight_update_rollout is not None:
            await self._rollout_controller.assert_request_gates_healthy.remote()  # type: ignore[attr-defined]
        # 生产前刷新可训练/可重试数据的 staleness。
        await refresh_for_all_tasks(
            task_runners=self.task_runners,
            replay_buffer=self.replay_buffer,
            logger=self.logger,
            manager_name=self.name,
            train_step=train_step,
            statuses=[Status.COMPLETED, Status.ABORTED, Status.EXPIRED],
        )
        contexts = {
            task.task_name: ProduceContext(
                agent_loop=task.agent_loop,
                sampler=task.sampler,
                replay_buffer=self.replay_buffer,
                task_batch_size=current_sizes[task.task_name],
                task_name=task.task_name,
                train_step=train_step,
                model_step=model_step,
                progress=progress,
                stale_threshold=task.stale_threshold,
                token_stale_threshold=task.token_stale_threshold,
                expired_groups_retryable=task.expired_groups_retryable,
            )
            for task in self.task_runners
        }
        produce_start = time.perf_counter()
        await self._run_production_with_gate_watch(active_tasks, contexts)
        progress.add_produce_time(time.perf_counter() - produce_start)

        pause_time_s = 0.0
        if abort_on_pause:
            # Final rollout window with no further rollout/eval: close gates, abort in-flight generation,
            # and cancel/clean up remaining oversampled tasks immediately instead of draining or holding
            # their sandboxes through final training.
            await self._rollout_controller.abort_for_close.remote()  # type: ignore[attr-defined]
            pause_start = time.perf_counter()
            await self.close()
            pause_time_s = time.perf_counter() - pause_start
        else:
            await self._rollout_controller.pause_generation.remote()  # type: ignore[attr-defined]

            # Delegate the retain/legacy difference to the strategy: legacy drains, turn mode claims the results that
            # completed during gate drain. Turn-mode live futures stay in the original PendingTasks, never ABORTED.
            for task in self.task_runners:
                produce_strategy = cast(ProduceStrategy, task.produce_strategy)
                pause_time_s += await produce_strategy.pause_produce(
                    contexts[task.task_name], fail_on_timeout=self.cross_weight_update_rollout is not None
                )
        result = await take_train_batch(
            task_runners=self.task_runners,
            replay_buffer=self.replay_buffer,
            logger=self.logger,
            manager_name=self.name,
            task_batch_sizes=current_sizes,
            progress=progress,
            current_train_step=train_step,
            pause_time_s=pause_time_s,
        )
        assert result.rollout_states, (
            "AgentLoopManager.produce_batch() must return non-empty rollout_states for colocated training. "
            "Use get_batch() for disaggregated empty/expired reads."
        )

        # Later deliveries (training/sync window) are evaluated against the next consume step.
        progress.next_consumer_step = train_step + 1
        self.logger.info(
            f"[AgentLoopManager][{self.name}] produce_batch done "
            f"elapsed={time.perf_counter() - start:.3f}, completed_groups={len(result.rollout_states)}"
        )
        return result

    async def _run_production_with_gate_watch(
        self,
        active_tasks: list[_TaskRunner],
        contexts: dict[str, ProduceContext],
    ) -> None:
        """Run rollout production while polling cross-weight request gates for
        Tier-3 poisoning."""
        produce_coro = await_cancellable_tasks(
            cast(ProduceStrategy, task.produce_strategy).produce_batch(contexts[task.task_name])
            for task in active_tasks
        )
        if self.cross_weight_update_rollout is None:
            await produce_coro
            return

        # 与 trial/execution.py 一致：`finish_owned` 的返回值与 Task 泛型解耦，避免误注 Task 结果参数。
        produce_task: asyncio.Task = asyncio.create_task(produce_coro)
        watch_task: asyncio.Task = asyncio.create_task(self._watch_request_gates())
        outer_cancel: asyncio.CancelledError | None = None
        try:
            done, _ = await asyncio.wait({produce_task, watch_task}, return_when=asyncio.FIRST_COMPLETED)
            if watch_task in done:
                # 门控巡检已触发第 3 层故障：立刻中断调度循环，交由外层 abort_for_close + close 核销沙盒。
                produce_task.cancel()
        except asyncio.CancelledError as exc:
            outer_cancel = exc
            produce_task.cancel()

        # Task.cancel() 对已完成任务幂等；收齐双任务真实终态后再统一裁决异常与延后取消。
        watch_task.cancel()
        watch_outcome, watch_deferred = await finish_owned(watch_task)
        produce_outcome, produce_deferred = await finish_owned(produce_task)

        cancel = outer_cancel or watch_deferred or produce_deferred
        gate_error = (
            watch_outcome
            if isinstance(watch_outcome, BaseException) and not isinstance(watch_outcome, asyncio.CancelledError)
            else None
        )
        produce_error = produce_outcome if isinstance(produce_outcome, BaseException) else None
        if (gate_error is not None or cancel is not None) and isinstance(produce_error, asyncio.CancelledError):
            produce_error = None
        if gate_error is not None and produce_error is not None:
            self.logger.error(
                "Production task also failed after request gate poisoning; preserving gate failure.",
                exc_info=(type(produce_error), produce_error, produce_error.__traceback__),
            )
            produce_error = None

        errors = [err for err in (cancel, gate_error, produce_error) if err is not None]
        if errors:
            raise errors[0] if len(errors) == 1 else BaseExceptionGroup("rollout production failed", errors)

    async def _watch_request_gates(self) -> None:
        settings = cast(CrossWeightUpdateRolloutConfig, self.cross_weight_update_rollout)
        # 外层超时宽于控制器内部 freeze_timeout，捕获 RolloutController 自身失联/假死（第 3 层硬故障）。
        rpc_timeout = settings.freeze_timeout + self._GATE_HEALTH_RPC_GRACE_S
        while True:
            # t=0 的健康检查已在 produce_batch 入口完成，这里从首个轮询间隔后才开始复查。
            await asyncio.sleep(self._GATE_HEALTH_POLL_INTERVAL_S)
            async with asyncio.timeout(rpc_timeout):
                await self._rollout_controller.assert_request_gates_healthy.remote()  # type: ignore[attr-defined]

    async def close(self) -> None:
        """Cancel retained Agents and wait for their original Runner cleanup.

        Covers both modes: an exception may end a legacy window before its normal pause/drain ran.
        """
        results = await asyncio.gather(
            *[task.produce_strategy.close() for task in self.task_runners], return_exceptions=True
        )
        for result in results:
            if isinstance(result, BaseException) and not isinstance(result, asyncio.CancelledError):
                raise result

    async def save(
        self,
        checkpoint_path: Path | str,
        model_step: int,
        *,
        no_save_replay_buffer: bool = False,
    ) -> None:
        """Save task samplers and the shared replay buffer after scheduling
        stops.

        Live Agent/tool state is not saved. Across weight updates, sampler, buffer and metrics are not an atomic
        snapshot; cold resume is not data-exact.
        """
        checkpoint_path = Path(checkpoint_path)
        checkpoint_path.mkdir(parents=True, exist_ok=True)
        pending_task_counts = get_pending_task_counts(self.task_runners)
        if pending_task_counts:
            if self.cross_weight_update_rollout is None:
                raise RuntimeError(
                    "Cannot save AgentLoopManager while pending rollout tasks still exist: "
                    f"{pending_task_counts}. Finish the current produce_batch before saving."
                )
            self.logger.warning(
                f"Non-exact rollout checkpoint: tracked group Tasks={pending_task_counts}. "
                "Live Agent/tool state is not saved; the sampler may be ahead of the buffer. "
                "Cold resume can lose unfinished groups and change sample order and metrics."
            )
        for task in self.task_runners:
            checkpoint_dir = task_checkpoint_path(checkpoint_path, task.task_name)
            checkpoint_dir.mkdir(parents=True, exist_ok=True)
            task.sampler.save(checkpoint_dir)
        # manager 层保持 async 语义；同步入口只允许在 trainer 边界用 asyncio_run 包起来。
        if no_save_replay_buffer:
            self.logger.info(f"Skip saving replay buffer to {checkpoint_path}")
        else:
            await self.replay_buffer.save(checkpoint_path)
        state_path = manager_state_path(checkpoint_path)
        with state_path.open("w") as f:
            json.dump(
                {
                    # 完整组 Task 存档格式标识；恢复时先验证，旧格式直接拒绝。
                    "group_task_lifecycle_version": 1,
                    "model_step": model_step,
                    "replay_buffer_saved": not no_save_replay_buffer,
                },
                f,
            )

    async def resume(self, checkpoint_path: Path | str) -> int:
        """Resume all task sampler states and the shared replay buffer."""
        checkpoint_path = Path(checkpoint_path)
        state_path = manager_state_path(checkpoint_path)
        with state_path.open("r") as f:
            manager_state = json.load(f)
        # 在恢复任何数据前拒绝旧格式，不补字段、不转换。
        if manager_state.get("group_task_lifecycle_version") != 1:
            raise ValueError("Only complete-group checkpoint version 1 is supported")
        for task in self.task_runners:
            task.sampler.resume(task_checkpoint_path(checkpoint_path, task.task_name))

        if manager_state["replay_buffer_saved"]:
            # replay buffer 恢复是 async I/O，不能在已有 event loop 中再次嵌套 asyncio_run。
            await self.replay_buffer.resume(checkpoint_path)
        elif len(self.replay_buffer) > 0:
            raise RuntimeError("Cannot resume without replay buffer checkpoint into a non-empty buffer")
        else:
            self.logger.info(f"Skip replay buffer resume for checkpoint without replay buffer: {checkpoint_path}")
        saved_model_step = manager_state["model_step"]
        # Cold resume starts a fresh ledger; the next consume step follows the restored training step.
        self._produce_progress = ProduceProgress.build(
            task_names=self.task_names,
            target_samples={task_name: 0 for task_name in self.task_names},
        )
        self._produce_progress.next_consumer_step = saved_model_step + 1
        if self.cross_weight_update_rollout is not None:
            self.logger.warning(
                "Non-exact rollout resume: live Agent/tool state is not restored. "
                "Unfinished groups can be lost; sample order and metrics may differ from uninterrupted training."
            )
        return saved_model_step
