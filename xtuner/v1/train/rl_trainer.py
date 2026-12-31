import asyncio
import json
import os
import re
import sys
import time
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from shutil import rmtree
from typing import TYPE_CHECKING, Any, List, cast

import ray
import torch
from mmengine.dist import get_rank
from mmengine.runner import set_random_seed
from pydantic import BaseModel, ConfigDict, Field, model_validator
from typing_extensions import Literal, TypedDict

from transformers import AutoTokenizer, PreTrainedTokenizer, PreTrainedTokenizerFast
from xtuner.v1._writer import get_writer
from xtuner.v1.data_proto.rl_data import MM_PIXEL_FIELDS, RolloutState, validate_train_group
from xtuner.v1.patch import patch_default_save_plan
from xtuner.v1.rl.advantage import BaseAdvantageConfig, GRPOAdvantageConfig
from xtuner.v1.rl.agent_loop import SingleTurnAgentLoopConfig
from xtuner.v1.rl.agent_loop_manager import (
    AgentLoopManager,
    AgentLoopManagerConfig,
    AsyncProduceStrategyConfig,
    DisaggAgentLoopManager,
    DisaggAgentLoopManagerConfig,
    DisaggAsyncProduceStrategyConfig,
    ProduceBatchResult,
    ProduceBatchStatus,
)
from xtuner.v1.rl.agent_loop_manager.agent_loop_manager import TaskSpecConfig
from xtuner.v1.rl.agent_loop_manager.produce_utils import default_should_continue_fn
from xtuner.v1.rl.distillation import DistillationConfig, DistillationTrainerAdapter
from xtuner.v1.rl.evaluator import EvaluatorConfig
from xtuner.v1.rl.health_manager import RLHealthManager, _NoOpRLHealthManager
from xtuner.v1.rl.observability import record_admission_decision
from xtuner.v1.rl.repetition import ReasoningRepetitionDetector
from xtuner.v1.rl.replay_buffer import (
    AsyncReplayBufferConfig,
    SyncReplayBufferConfig,
    _restore_nested_objectrefs,
    _snapshot_nested_objectrefs,
)
from xtuner.v1.rl.rollout.controller import RolloutControllerProxy
from xtuner.v1.rl.rollout.trace_store import get_store, release_and_discard_rollout_groups
from xtuner.v1.rl.rollout.worker import RolloutConfig
from xtuner.v1.rl.rollout.worker_registry import WorkerLifecycleState
from xtuner.v1.rl.trace import TraceConfig, close_trace, configure_trace
from xtuner.v1.rl.trainer.controller import TrainingController
from xtuner.v1.rl.trainer.worker import WorkerConfig, WorkerLogItem
from xtuner.v1.rl.utils import (
    AcceleratorResourcesConfig,
    AutoAcceleratorWorkers,
    CPUResourceManager,
    await_owned_operation,
    create_task,
    free_object_refs,
    set_cpu_resource_manager,
    sort_rollout_state_for_deterministic,
)
from xtuner.v1.rl.utils.async_utils import run_with_signals
from xtuner.v1.train.trainer import LoadCheckpointConfig, XTunerMeta
from xtuner.v1.utils import XTUNER_DETERMINISTIC, get_logger, is_hf_model_path, set_deterministic, timer
from xtuner.v1.utils.device import get_device, get_torch_device_module
from xtuner.v1.utils.env_check import get_rollout_engine_version
from xtuner.v1.utils.memory_watch import log_memory_event


# TODO: Move DEVICE to `xtuner.utils.device`
PG_READY_TIMEOUT = 30
RL_TRAINER_RAY_GET_TIMEOUT = 3600
DEVICE = get_device()
DEVICE_MODULE = get_torch_device_module()


def _agent_loop_manager_requires_rollout_proxy(
    cfg: AgentLoopManagerConfig | DisaggAgentLoopManagerConfig | None,
) -> bool:
    # TODO: This is a temporary hardcoded adapter over current AgentLoopManagerConfig shapes.
    # Prefer moving this behind a manager-level capability method/property when the config API is cleaned up.
    if cfg is None:
        return False
    tasks = getattr(cfg, "tasks", None)
    if tasks is None:
        agent_loop_config = getattr(cfg, "agent_loop_config", None)
        return bool(getattr(agent_loop_config, "requires_rollout_proxy", False))
    task_cfgs = tasks if isinstance(tasks, list) else [tasks]
    return any(bool(getattr(task.agent_loop_config, "requires_rollout_proxy", False)) for task in task_cfgs)


def _trainer_config_requires_rollout_proxy(cfg: "BaseRLTrainerConfig") -> bool:
    return _agent_loop_manager_requires_rollout_proxy(
        cfg.agent_loop_manager_cfg
    ) or _agent_loop_manager_requires_rollout_proxy(cfg.eval_agent_loop_manager_cfg)


def _migrate_manager_is_valid_sample_fn(
    manager_cfg: AgentLoopManagerConfig | DisaggAgentLoopManagerConfig | None,
    logger,
) -> AgentLoopManagerConfig | DisaggAgentLoopManagerConfig | None:
    """Move the legacy produce-strategy validity check to its task config."""
    if manager_cfg is None:
        return None

    tasks = manager_cfg.tasks if isinstance(manager_cfg.tasks, list) else [manager_cfg.tasks]
    migrated_tasks = []
    changed = False
    for task in tasks:
        strategy_cfg = task.produce_strategy_config
        legacy_fn = strategy_cfg.is_valid_sample_fn
        if legacy_fn is None:
            migrated_tasks.append(task)
            continue
        if task.is_valid_sample_fn is not None and task.is_valid_sample_fn is not legacy_fn:
            raise ValueError(
                f"Task {task.task_name!r} configures is_valid_sample_fn in both the task and its "
                "produce strategy. Remove the deprecated produce-strategy value."
            )

        logger.warning(
            f"Task {task.task_name!r} uses deprecated produce_strategy_config.is_valid_sample_fn; "
            "move it to TaskSpecConfig.is_valid_sample_fn."
        )
        migrated_tasks.append(
            task.model_copy(
                update={
                    "is_valid_sample_fn": legacy_fn,
                    "produce_strategy_config": strategy_cfg.model_copy(update={"is_valid_sample_fn": None}),
                }
            )
        )
        changed = True

    if not changed:
        return manager_cfg
    migrated_value = migrated_tasks if isinstance(manager_cfg.tasks, list) else migrated_tasks[0]
    return manager_cfg.model_copy(update={"tasks": migrated_value})


def _migrate_legacy_is_valid_sample_fn(cfg: "BaseRLTrainerConfig", logger) -> None:
    cfg.agent_loop_manager_cfg = cast(
        AgentLoopManagerConfig | DisaggAgentLoopManagerConfig,
        _migrate_manager_is_valid_sample_fn(cfg.agent_loop_manager_cfg, logger),
    )
    cfg.eval_agent_loop_manager_cfg = cast(
        AgentLoopManagerConfig | None,
        _migrate_manager_is_valid_sample_fn(cfg.eval_agent_loop_manager_cfg, logger),
    )


def _trace_session_ids(rollout_batches: list[list[RolloutState]]) -> list[str]:
    """Return stable, unique trace session ids owned by rollout batches."""
    return list(
        dict.fromkeys(
            str(rollout_state.session_id)
            for group in rollout_batches
            for rollout_state in group
            if rollout_state.session_id is not None
        )
    )


def check_fa3():
    if os.environ.get("XTUNER_USE_FA3", "0") != "1":
        return

    try:
        from xtuner.v1.ops.flash_attn import get_flash_attn_varlen

        get_flash_attn_varlen()
    except RuntimeError as e:
        raise RuntimeError(f"Flash attention v3 runtime error {e}, Please install it first or set XTUNER_USE_FA3=0.")


def bind_train_rollout(
    train_controller: TrainingController,
    rollout_controller: RolloutControllerProxy,
    rollout_config: RolloutConfig,
) -> None:
    """Bind the training and rollout workers for update weights."""
    # Promote pending workers to active before the regular weight update so
    # subsequent lifecycle operations can handle them together.
    ray.get(
        rollout_controller.mark_worker_groups_lifecycle_state.remote(
            source_state=WorkerLifecycleState.PENDING_WEIGHTS,
            target_state=WorkerLifecycleState.ACTIVE,
        ),
        timeout=RL_TRAINER_RAY_GET_TIMEOUT,
    )
    targets = ray.get(
        rollout_controller.get_weight_update_targets.remote(target_state=WorkerLifecycleState.ACTIVE),
        timeout=RL_TRAINER_RAY_GET_TIMEOUT,
    )
    train_controller.bind_rollout_weight_update(
        targets=targets,
        rollout_config=rollout_config,
    )
    return


def _parse_debug_rollout_step(path: Path) -> int:
    match = re.fullmatch(r"debug_rollout_(\d+)\.pt", path.name)
    if match is None:
        raise ValueError(f"Unexpected debug rollout file name: {path}")
    return int(match.group(1))


class TrainInfo(TypedDict, total=False):
    data_info: dict[str, float]
    workers_log_item: list[WorkerLogItem]


@dataclass(frozen=True)
class RLThroughputBenchmark:
    """Throughput metrics exported by RL trainer.

    Keep this dataclass focused on concise, user-facing throughput signals.
    Large counters and intermediate rates used only for computation should stay
    as local variables in `_compute_benchmark_metrics`.

    Metrics:
        sgs means samples per GPU per second, and tgs means tokens per GPU per second.

        e2e_effective_sgs: Run-level E2E effective sample throughput per train
            worker/GPU.
            It uses cumulative training-consumed samples since RL training start
            divided by elapsed wall time from RL training start to current step
            log time and train worker count.
        e2e_effective_tgs: Per-train-worker run-level E2E effective token
            throughput. It uses cumulative training-consumed tokens since RL
            training start divided by run-level E2E elapsed time and train
            worker count.
        effective_sgs: Current step effective sample throughput per train
            worker/GPU. It
            uses samples consumed by the current training step divided by the
            full current step wall time, including rollout/get, prepare,
            training, sync/save/eval phases that run inside the step timer,
            and train worker count.
        effective_tgs: Per-train-worker current step effective token throughput.
            It uses tokens consumed by the current training step divided by the
            full current step wall time and train worker count.
        training_tgs: Per-train-worker training-only token throughput. It uses
            current step training-consumed tokens divided by `train_controller.fit`
            time and train worker count.
        rollout_sgs: Rollout sample throughput per rollout worker/GPU. It uses samples
            produced by the current rollout window divided by producer
            `produce_batch` wall time and rollout worker count.
        rollout_tgs: Per-rollout-worker rollout token throughput. It uses
            response tokens produced by the current rollout window divided by
            producer `produce_batch` wall time and rollout worker count.
    """

    e2e_effective_sgs: float
    e2e_effective_tgs: float
    effective_sgs: float
    effective_tgs: float
    training_tgs: float
    rollout_sgs: float
    rollout_tgs: float

    def to_scalars(self) -> dict[str, float]:
        return {f"throughput/{key}": value for key, value in asdict(self).items()}


def _validate_sync_intervals(
    sync_weights_interval: int,
    checkpoint_interval: int | None,
    hf_interval: int | None,
    evaluate_step: int | None = None,
    enable_evaluate: bool = False,
) -> None:
    if sync_weights_interval <= 0:
        raise ValueError(f"sync_weights_interval must be positive, got {sync_weights_interval}.")

    for name, interval in (
        ("checkpoint_interval", checkpoint_interval),
        ("hf_interval", hf_interval),
    ):
        if interval is None or interval == -1:
            continue
        if interval <= 0:
            raise ValueError(f"{name} must be positive or -1/None to disable it, got {interval}.")
        if interval % sync_weights_interval != 0:
            raise ValueError(
                f"{name}={interval} must be a multiple of sync_weights_interval={sync_weights_interval}, "
                "because checkpoint/HF saves only run on weight-sync steps."
            )

    if enable_evaluate:
        if evaluate_step is None or evaluate_step <= 0:
            raise ValueError(f"evaluate_step must be positive when evaluation is enabled, got {evaluate_step}.")
        if evaluate_step % sync_weights_interval != 0:
            raise ValueError(
                f"evaluate_step={evaluate_step} must be a multiple of "
                f"sync_weights_interval={sync_weights_interval}, because evaluation only runs on weight-sync steps."
            )


def _iter_manager_tasks(manager_cfg) -> list[TaskSpecConfig]:
    tasks = manager_cfg.tasks
    return tasks if isinstance(tasks, list) else [tasks]


def _task_partial_rollout(task) -> bool:
    return bool(getattr(task.produce_strategy_config, "enable_partial_rollout", False))


def _resolve_direct_partial_rollout_flag(manager_cfg) -> bool:
    flags = {
        _task_partial_rollout(task)
        for task in _iter_manager_tasks(manager_cfg)
        if not task.agent_loop_config.requires_rollout_proxy
    }
    if len(flags) > 1:
        raise ValueError("Direct tasks cannot mix enable_partial_rollout=True and False")
    return next(iter(flags), False)


def _validate_cross_weight_update_rollout_config(cfg: "BaseRLTrainerConfig") -> None:
    """Validate the cross-trainer half of the cross-weight-update rollout
    contract."""
    _resolve_direct_partial_rollout_flag(cfg.agent_loop_manager_cfg)
    settings = cfg.rollout_config.cross_weight_update_rollout
    if settings is None:
        return
    if getattr(settings, "partial_rollout_mode", "drain") == "suspend":
        if type(cfg).__name__ == "RLDisaggregatedTrainerConfig" or isinstance(
            cfg.agent_loop_manager_cfg, DisaggAgentLoopManagerConfig
        ):
            raise ValueError("partial_rollout_mode='suspend' is only supported for colocated deployment")
        rollout_backend = getattr(cfg.rollout_config, "rollout_backend", None)
        if rollout_backend is not None and rollout_backend != "lmdeploy":
            raise ValueError(
                "partial_rollout_mode='suspend' requires the LMDeploy PyTorch backend; "
                f"got rollout_backend={rollout_backend!r}"
            )
        extra_rollout_config = getattr(cfg.rollout_config, "extra_rollout_config", None) or {}
        lmdeploy_backend = extra_rollout_config.get("lmdeploy_backend", "pytorch")
        if lmdeploy_backend != "pytorch":
            raise ValueError(
                "partial_rollout_mode='suspend' requires the LMDeploy PyTorch backend; "
                f"got lmdeploy_backend={lmdeploy_backend!r}"
            )
        if getattr(cfg, "sync_weights_interval", 1) > 1:
            raise ValueError("partial_rollout_mode='suspend' requires sync_weights_interval == 1")
        for task in _iter_manager_tasks(cfg.agent_loop_manager_cfg):
            loop = task.agent_loop_config
            if not (
                getattr(loop, "requires_rollout_proxy", False)
                and any(cls.__name__ == "TrialAgentLoopConfig" for cls in type(loop).__mro__)
                and getattr(loop, "mode", "train") == "train"
            ):
                raise ValueError(
                    "partial_rollout_mode='suspend' requires all tasks to use TrialAgentLoopConfig "
                    f"in train mode (SessionServer + finish_agent_session); got {type(loop).__name__}"
                )
        timeout = getattr(cfg.rollout_config, "session_server_timeout", None)
        if timeout is not None and timeout < 1800:
            get_logger().warning(
                f"partial_rollout_mode='suspend' has session_server_timeout={timeout}s < 1800s; "
                "long weight updates can time out suspended requests."
            )
    if cfg.rollout_config.health_check_failure_threshold != 0:
        raise ValueError("Cross-weight-update rollout requires a fixed topology: disable automatic worker recovery")
    if cfg.enable_evaluate or cfg.enable_initial_evaluate or cfg.eval_agent_loop_manager_cfg is not None:
        raise ValueError("Cross-weight-update rollout rejects every online evaluation entrypoint")
    load = cfg.load_checkpoint_cfg
    has_checkpoint = load.checkpoint_path is not None
    resuming = has_checkpoint or cfg.auto_resume
    if resuming:
        if cfg.debug_rollout or cfg.debug_train:
            raise ValueError("Use a full online run for cold resume; debug modes start fresh")
        if has_checkpoint and cfg.auto_resume:
            raise ValueError("Choose explicit checkpoint_path or auto_resume, not both")
        if not load.load_optimizer_states or not load.load_optimizer_args:
            raise ValueError("Cross-weight-update rollout cold resume requires optimizer states and optimizer args")
    has_direct_single_turn = False
    for task in _iter_manager_tasks(cfg.agent_loop_manager_cfg):
        loop = task.agent_loop_config
        partial = _task_partial_rollout(task)
        if isinstance(loop, SingleTurnAgentLoopConfig):
            has_direct_single_turn = True
            if partial and loop.sample_params is not None and not loop.sample_params.return_token_ids:
                raise ValueError("Partial rollout requires sample_params.return_token_ids=True")
            continue
        if not getattr(loop, "require_turn_provenance", False):
            raise ValueError("Cross-weight-update rollout requires complete request provenance and MoE routes")
        if partial:
            raise ValueError("Complete-turn pause cannot use token partial rollout")

    if has_direct_single_turn:
        if cfg.rollout_config.rollout_backend != "lmdeploy":
            raise ValueError("Direct SingleTurn cross-weight-update rollout requires LMDeploy backend")
        if isinstance(cfg.agent_loop_manager_cfg, DisaggAgentLoopManagerConfig):
            raise ValueError("Direct SingleTurn cross-weight-update rollout does not support disaggregated mode")


class BaseRLTrainerConfig(BaseModel):
    """Base configuration shared by XTuner RL trainers.

    This base class defines the common training, rollout, evaluation, checkpoint, and logging fields used by both
    colocated and disaggregated RL trainers. Concrete trainer configs add their resource layout fields.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True, extra="forbid")

    train_worker_cfg: WorkerConfig
    rollout_config: RolloutConfig
    tokenizer_path: str | Path
    replay_buffer_config: SyncReplayBufferConfig | AsyncReplayBufferConfig = SyncReplayBufferConfig()
    agent_loop_manager_cfg: AgentLoopManagerConfig | DisaggAgentLoopManagerConfig
    eval_agent_loop_manager_cfg: AgentLoopManagerConfig | None = None
    evaluator_config: EvaluatorConfig | None = None
    load_from: str | Path
    total_train_steps: int | None = None
    total_epochs: int | None = None
    train_batch_size: int
    advantage_estimator_config: BaseAdvantageConfig = Field(default_factory=GRPOAdvantageConfig)
    distillation_config: DistillationConfig | None = None
    sync_weights_interval: int = 1

    enable_evaluate: bool = True
    enable_initial_evaluate: bool = False
    evaluate_step: int = 1
    work_dir: Path | str | None = None
    auto_resume: bool = False
    load_checkpoint_cfg: LoadCheckpointConfig = LoadCheckpointConfig()
    checkpoint_interval: int | None = -1
    checkpoint_maxkeep: int | None = -1
    hf_interval: int | None = -1
    hf_max_keep: int | None = -1
    checkpoint_no_save_optimizer: bool = False
    checkpoint_no_save_replay_buffer: bool = False
    log_dir: Path | str | None = None
    seed: int = 42
    debug_rollout: bool = False
    debug_rollout_dir: Path | str | None = None
    debug_train: bool = False
    skip_checkpoint_validation: bool = False
    exp_tracker: Literal["tensorboard", "jsonl"] = "tensorboard"
    trace_config: TraceConfig = Field(default_factory=TraceConfig)

    @model_validator(mode="after")
    def _validate_sync_intervals(self):
        if self.debug_rollout and self.debug_train:
            raise ValueError("debug_rollout and debug_train cannot be enabled at the same time.")
        if self.debug_rollout and self.debug_rollout_dir is None:
            raise ValueError("debug_rollout_dir must be provided when debug_rollout=True.")
        if self.debug_train and self.debug_rollout_dir is None:
            raise ValueError("debug_rollout_dir must be provided when debug_train=True.")
        if not self.debug_train and self.total_train_steps is None and self.total_epochs is None:
            raise ValueError("Either total_train_steps or total_epochs must be provided.")
        if self.total_train_steps is not None and self.total_train_steps <= 0:
            raise ValueError(f"total_train_steps must be positive, got {self.total_train_steps}.")
        if self.total_epochs is not None and self.total_epochs <= 0:
            raise ValueError(f"total_epochs must be positive, got {self.total_epochs}.")
        if self.distillation_config is not None:
            self.distillation_config.validate_trainer(self)
        _validate_sync_intervals(
            sync_weights_interval=self.sync_weights_interval,
            checkpoint_interval=self.checkpoint_interval,
            hf_interval=self.hf_interval,
            evaluate_step=self.evaluate_step,
            enable_evaluate=self.enable_evaluate,
        )
        _validate_cross_weight_update_rollout_config(self)
        return self


class RLColocateTrainerConfig(BaseRLTrainerConfig):
    """Configuration for the colocated RL trainer.

    ``RLColocateTrainerConfig`` runs training workers and rollout workers on a
    shared accelerator resource pool. It is typically used when rollout and
    training alternate on the same set of devices.

    Args:
        train_worker_cfg (WorkerConfig): Training worker configuration,
            including model, optimizer, loss, and FSDP settings.
        rollout_config (RolloutConfig): Rollout backend configuration.
        tokenizer_path (str | Path): Tokenizer path used by the agent loop
            sampler and rollout processing.
        replay_buffer_config (SyncReplayBufferConfig | AsyncReplayBufferConfig):
            Replay buffer configuration. Defaults to ``SyncReplayBufferConfig``.
        agent_loop_manager_cfg (AgentLoopManagerConfig): Agent loop manager
            configuration used for training rollout production.
        eval_agent_loop_manager_cfg (AgentLoopManagerConfig | None): Optional
            agent loop manager for evaluation. Defaults to None.
        evaluator_config (EvaluatorConfig | None): Optional evaluator
            configuration. Defaults to None.
        load_from (str | Path): Initial checkpoint or model path to load.
        total_train_steps (int | None): Total number of training steps.
            Defaults to None.
        total_epochs (int | None): Total number of dataset epochs. Defaults to
            None.
        train_batch_size (int): Number of rollout samples consumed per training
            step.
        advantage_estimator_config (BaseAdvantageConfig): Advantage estimator
            configuration. Defaults to ``GRPOAdvantageConfig``.
        sync_weights_interval (int): Interval, in train steps, for syncing
            weights from training to rollout. Defaults to 1.
        enable_evaluate (bool): Whether to run evaluation. Defaults to True.
        enable_initial_evaluate (bool): Whether to evaluate before training.
            Defaults to False.
        evaluate_step (int): Evaluation interval in train steps. Defaults to 1.
        work_dir (Path | str | None): Directory for checkpoints and runtime
            state. Defaults to None.
        auto_resume (bool): Whether to resume automatically from ``work_dir``.
            Defaults to False.
        load_checkpoint_cfg (LoadCheckpointConfig): Checkpoint loading policy.
            Defaults to ``LoadCheckpointConfig()``.
        checkpoint_interval (int | None): Native checkpoint interval. Defaults
            to -1.
        checkpoint_maxkeep (int | None): Maximum number of native checkpoints
            to keep. Defaults to -1.
        hf_interval (int | None): Hugging Face checkpoint export interval.
            Defaults to -1.
        hf_max_keep (int | None): Maximum number of Hugging Face checkpoints to
            keep. Defaults to -1.
        checkpoint_no_save_optimizer (bool): Whether to skip optimizer states
            when saving checkpoints. Defaults to False.
        checkpoint_no_save_replay_buffer (bool): Whether to skip replay buffer
            state when saving checkpoints. Defaults to False.
        log_dir (Path | str | None): Directory for logs. Defaults to None.
        seed (int): Global random seed. Defaults to 66.
        debug_rollout (bool): Whether to enable rollout debugging. Defaults to
            False.
        skip_checkpoint_validation (bool): Whether to skip checkpoint
            validation. Defaults to False.
        exp_tracker (Literal["tensorboard", "jsonl"]): Experiment tracker type.
            Defaults to "tensorboard".
        resources (AcceleratorResourcesConfig): Shared accelerator resources
            used by both training and rollout workers.

    **Examples:**

    Example colocated trainer configuration::

        config = RLColocateTrainerConfig(
            train_worker_cfg=train_worker_cfg,
            rollout_config=rollout_config,
            tokenizer_path="Qwen/Qwen3-8B",
            agent_loop_manager_cfg=agent_loop_manager_cfg,
            load_from="Qwen/Qwen3-8B",
            total_train_steps=1000,
            train_batch_size=128,
            resources=AcceleratorResourcesConfig(num_workers=8),
        )
    """

    agent_loop_manager_cfg: AgentLoopManagerConfig
    resources: AcceleratorResourcesConfig

    @model_validator(mode="after")
    def _validate_cross_weight_update_rollout_strategy(self):
        if self.rollout_config.cross_weight_update_rollout is None:
            return self
        tasks = self.agent_loop_manager_cfg.tasks
        for task in tasks if isinstance(tasks, list) else [tasks]:
            if not isinstance(task.produce_strategy_config, AsyncProduceStrategyConfig):
                raise ValueError("Colocate cross-weight-update rollout requires AsyncProduceStrategyConfig")
        return self

    def build(self) -> "RLColocateTrainer":
        return RLColocateTrainer(self)


class RLDisaggregatedTrainerConfig(BaseRLTrainerConfig):
    """Configuration for the disaggregated RL trainer.

    ``RLDisaggregatedTrainerConfig`` uses separate accelerator resource pools
    for training and rollout. It is typically used when rollout production runs
    concurrently with training on dedicated devices.

    Args:
        train_worker_cfg (WorkerConfig): Training worker configuration,
            including model, optimizer, loss, and FSDP settings.
        rollout_config (RolloutConfig): Rollout backend configuration.
        tokenizer_path (str | Path): Tokenizer path used by the agent loop
            sampler and rollout processing.
        replay_buffer_config (SyncReplayBufferConfig | AsyncReplayBufferConfig):
            Replay buffer configuration. Defaults to ``SyncReplayBufferConfig``.
        agent_loop_manager_cfg (AgentLoopManagerConfig): Agent loop manager
            configuration used for training rollout production.
        eval_agent_loop_manager_cfg (AgentLoopManagerConfig | None): Optional
            agent loop manager for evaluation. Defaults to None.
        evaluator_config (EvaluatorConfig | None): Optional evaluator
            configuration. Defaults to None.
        load_from (str | Path): Initial checkpoint or model path to load.
        total_train_steps (int | None): Total number of training steps.
            Defaults to None.
        total_epochs (int | None): Total number of dataset epochs. Defaults to
            None.
        train_batch_size (int): Number of rollout samples consumed per training
            step.
        advantage_estimator_config (BaseAdvantageConfig): Advantage estimator
            configuration. Defaults to ``GRPOAdvantageConfig``.
        sync_weights_interval (int): Interval, in train steps, for syncing
            weights from training to rollout. Defaults to 1.
        enable_evaluate (bool): Whether to run evaluation. Defaults to True.
        enable_initial_evaluate (bool): Whether to evaluate before training.
            Defaults to False.
        evaluate_step (int): Evaluation interval in train steps. Defaults to 1.
        work_dir (Path | str | None): Directory for checkpoints and runtime
            state. Defaults to None.
        auto_resume (bool): Whether to resume automatically from ``work_dir``.
            Defaults to False.
        load_checkpoint_cfg (LoadCheckpointConfig): Checkpoint loading policy.
            Defaults to ``LoadCheckpointConfig()``.
        checkpoint_interval (int | None): Native checkpoint interval. Defaults
            to -1.
        checkpoint_maxkeep (int | None): Maximum number of native checkpoints
            to keep. Defaults to -1.
        hf_interval (int | None): Hugging Face checkpoint export interval.
            Defaults to -1.
        hf_max_keep (int | None): Maximum number of Hugging Face checkpoints to
            keep. Defaults to -1.
        checkpoint_no_save_optimizer (bool): Whether to skip optimizer states
            when saving checkpoints. Defaults to False.
        checkpoint_no_save_replay_buffer (bool): Whether to skip replay buffer
            state when saving checkpoints. Defaults to False.
        log_dir (Path | str | None): Directory for logs. Defaults to None.
        seed (int): Global random seed. Defaults to 66.
        debug_rollout (bool): Whether to enable rollout debugging. Defaults to
            False.
        skip_checkpoint_validation (bool): Whether to skip checkpoint
            validation. Defaults to False.
        exp_tracker (Literal["tensorboard", "jsonl"]): Experiment tracker type.
            Defaults to "tensorboard".
        train_resources (AcceleratorResourcesConfig): Accelerator resources for
            training workers.
        rollout_resources (AcceleratorResourcesConfig): Accelerator resources
            for rollout workers.

    **Examples:**

    Example disaggregated trainer configuration::

        config = RLDisaggregatedTrainerConfig(
            train_worker_cfg=train_worker_cfg,
            rollout_config=rollout_config,
            tokenizer_path="Qwen/Qwen3-8B",
            agent_loop_manager_cfg=agent_loop_manager_cfg,
            load_from="Qwen/Qwen3-8B",
            total_train_steps=1000,
            train_batch_size=128,
            train_resources=AcceleratorResourcesConfig(num_workers=4),
            rollout_resources=AcceleratorResourcesConfig(num_workers=4),
        )
    """

    agent_loop_manager_cfg: DisaggAgentLoopManagerConfig
    train_resources: AcceleratorResourcesConfig
    rollout_resources: AcceleratorResourcesConfig

    @model_validator(mode="after")
    def _validate_cross_weight_update_rollout_strategy(self):
        if self.rollout_config.cross_weight_update_rollout is None:
            return self
        tasks = self.agent_loop_manager_cfg.tasks
        for task in tasks if isinstance(tasks, list) else [tasks]:
            if not isinstance(task.produce_strategy_config, DisaggAsyncProduceStrategyConfig):
                raise ValueError("Disaggregated cross-weight-update rollout requires DisaggAsyncProduceStrategyConfig")
        return self

    def build(self) -> "RLDisaggregatedTrainer":
        return RLDisaggregatedTrainer(self)


class BaseRLTrainer:
    _EXP_TRACKING_PATH = "exp_tracking"
    _CHECKPOINT_DIR = "checkpoints"
    _HF_DIR = "hf"
    _SAVE_TRAIN_STATE_PATH = "train_state.json"

    train_controller: TrainingController
    rollout_controller: RolloutControllerProxy
    agent_loop_manager: AgentLoopManager | DisaggAgentLoopManager
    eval_agent_loop_manager: AgentLoopManager
    _debug_train_files: dict[int, Path]
    _repetition_detectors: dict[str, ReasoningRepetitionDetector] | None = None
    _distillation: DistillationTrainerAdapter
    _distillation_config: DistillationConfig | None

    if TYPE_CHECKING:

        async def _fit(self) -> None: ...

    async def _abort_rollout_for_close(self) -> None:
        """Close request gates and abort active backend generation before
        closing owned agent tasks so shutdown never drains in-flight LLM
        requests."""
        if self._debug_train:
            return
        try:
            await await_owned_operation(self.rollout_controller.abort_for_close.remote())
        except Exception:
            self.logger.exception("Failed to abort in-flight rollout requests before closing manager.")

    async def _fit_and_shutdown_rollout(self) -> None:
        try:
            await self._fit()
        finally:
            # _fit first drains owned Agent Trials. Stop their model services
            # and withdraw proxy routes while Ray and signal ownership remain live.
            original_error = sys.exception() is not None
            if not self._debug_train:
                try:
                    await await_owned_operation(self.rollout_controller.shutdown.remote())
                except (Exception, asyncio.CancelledError):
                    if not original_error:
                        raise
                    self.logger.exception("Rollout shutdown failed; original training error is preserved")

    def _init_common(self, cfg: BaseRLTrainerConfig, *, meta_path: str, logger_tag: str) -> None:
        distillation_config = cfg.distillation_config
        if distillation_config is not None and distillation_config.rollout_teachers:
            endpoint_map = json.loads(os.environ.get("XTUNER_OPD_TEACHER_ENDPOINTS_JSON", "{}"))
            distillation_config = distillation_config.resolve_teacher_endpoints(endpoint_map)

        self._distillation = DistillationTrainerAdapter(distillation_config)
        self._distillation_config = distillation_config

        check_fa3()
        self._init_work_dir_and_meta(cfg, meta_path)
        self._init_load_source(cfg)
        self._init_save_config(cfg)
        log_dir = self._init_logger(cfg, logger_tag)
        _migrate_legacy_is_valid_sample_fn(cfg, self.logger)
        self._init_trace(cfg)
        self._save_runtime_environment(log_dir)
        self._init_train_state(cfg)
        self._init_train_worker_config(cfg, log_dir)
        self._init_rollout_config(cfg, log_dir)
        self._ensure_rollout_proxy_config(cfg)
        self._init_runtime_flags(cfg)
        if not self._debug_train:
            matcher = self._rollout_config.trace_store_matcher if self._rollout_config is not None else "strict"
            get_store(matcher=matcher)
            self.logger.info(f"RolloutTraceStore singleton ready with matcher={matcher!r}")
        self._advantage_estimator = cfg.advantage_estimator_config.build()
        self._cpu_resource_manager: CPUResourceManager | None = None
        self._num_workers = 1.0
        self._rollout_num_workers = 1.0
        self._benchmark_start_time_s: float | None = None
        self._benchmark_training_samples: int = 0
        self._benchmark_training_tokens: int = 0

        self._exp_tracker = get_writer(writer_type=cfg.exp_tracker, log_dir=log_dir / self._EXP_TRACKING_PATH)
        self._display_all_workers_log = False

    def _init_work_dir_and_meta(self, cfg: BaseRLTrainerConfig, meta_path: str) -> None:
        work_dir = Path(cfg.work_dir) if cfg.work_dir else Path.cwd() / "work_dirs"
        if get_rank() == 0:
            work_dir.mkdir(parents=True, exist_ok=True)
        self._meta = XTunerMeta.build(work_dir, meta_path, cfg.auto_resume)
        self._meta_path = meta_path

    def _init_load_source(self, cfg: BaseRLTrainerConfig) -> None:
        self._load_from = Path(cfg.load_from) if isinstance(cfg.load_from, str) else cfg.load_from
        is_hf_path, error_info = is_hf_model_path(cfg.load_from) if cfg.load_from is not None else (False, "")
        self._load_from_hf = is_hf_path
        if not self._load_from_hf:
            raise NotImplementedError(error_info)

    def _init_save_config(self, cfg: BaseRLTrainerConfig) -> None:
        self._hf_max_keep = cfg.hf_max_keep
        self._hf_interval = cfg.hf_interval

        self._checkpoint_interval = cfg.checkpoint_interval
        self._checkpoint_maxkeep = cfg.checkpoint_maxkeep
        self._checkpoint_no_save_optimizer = cfg.checkpoint_no_save_optimizer
        self._checkpoint_no_save_replay_buffer = cfg.checkpoint_no_save_replay_buffer
        self._load_checkpoint_cfg = self._resolve_load_checkpoint_cfg(cfg.auto_resume, cfg.load_checkpoint_cfg)

    def _init_logger(self, cfg: BaseRLTrainerConfig, logger_tag: str) -> Path:
        log_dir = self.exp_dir / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        self.logger = get_logger(log_dir=log_dir, tag=logger_tag)

        if cfg.skip_checkpoint_validation:
            patch_default_save_plan()
        return log_dir

    def _init_trace(self, cfg: BaseRLTrainerConfig) -> None:
        trace_config = cfg.trace_config
        if trace_config.output_dir is None:
            trace_config = trace_config.model_copy(update={"output_dir": self.exp_dir / "otel"})
        self._trace_runtime = configure_trace(trace_config)

    def _save_runtime_environment(self, log_dir: Path) -> None:
        if get_rank() != 0:
            return

        env_path = log_dir / "env.json"
        environment_variables = dict(os.environ)
        xtuner_environment = {
            key: value for key, value in sorted(environment_variables.items()) if key.startswith("XTUNER")
        }
        log_str = "\n============XTuner RL Training Environment============\n"
        for key, value in xtuner_environment.items():
            log_str += f"{key}: {value}\n"
        log_str += "======================================================"
        self.logger.info(log_str)

        infer_engine_version = get_rollout_engine_version()
        environment_variables.update(infer_engine_version)
        with env_path.open("w") as f:
            json.dump(environment_variables, f, indent=2)

    def _init_train_state(self, cfg: BaseRLTrainerConfig) -> None:
        self._total_train_steps = cfg.total_train_steps or 0
        self._total_epochs = cfg.total_epochs
        self._cur_step = 0
        self._global_train_step = 0
        self._seed = cfg.seed
        self.train_batch_size = cfg.train_batch_size
        self._sync_weights_interval = cfg.sync_weights_interval
        if XTUNER_DETERMINISTIC:
            set_deterministic()
        set_random_seed(cfg.seed)

    def _init_train_worker_config(self, cfg: BaseRLTrainerConfig, log_dir: Path) -> None:
        if cfg.train_worker_cfg.seed is None:
            self.logger.warning(f"RLTrainer seed {cfg.seed} is used as train worker seed.")
            cfg.train_worker_cfg.seed = cfg.seed
        cfg.train_worker_cfg.load_from = cfg.load_from
        cfg.train_worker_cfg.log_dir = log_dir
        cfg.train_worker_cfg.train_teacher_manager_config = self._distillation.train_teacher_manager_config
        cfg.train_worker_cfg.distillation_config = self._distillation_config
        self._train_worker_cfg = cfg.train_worker_cfg

    def _init_rollout_config(self, cfg: BaseRLTrainerConfig, log_dir: Path) -> None:
        cfg.rollout_config.worker_log_dir = log_dir
        if self._load_checkpoint_cfg.checkpoint_path is not None:
            cfg.rollout_config.skip_load_weights = True
            self.logger.info(
                f"Skip load rollout weights due to resume from checkpoint {self._load_checkpoint_cfg.checkpoint_path}"
            )
        self._rollout_config = cfg.rollout_config

    def _ensure_rollout_proxy_config(self, cfg: BaseRLTrainerConfig) -> None:
        if not _trainer_config_requires_rollout_proxy(cfg):
            return
        self._rollout_config.enable_proxy = True

    def _init_runtime_flags(self, cfg: BaseRLTrainerConfig) -> None:
        self._enable_evaluate = cfg.enable_evaluate
        self._enable_initial_evaluate = cfg.enable_initial_evaluate and cfg.enable_evaluate
        self._evaluate_step = cfg.evaluate_step
        self._debug_rollout = cfg.debug_rollout
        self._debug_rollout_dir = Path(cfg.debug_rollout_dir) if cfg.debug_rollout_dir is not None else None
        self._debug_train = cfg.debug_train
        self._debug_train_files: dict[int, Path] = {}

    def _build_agent_loop_components(self, cfg: BaseRLTrainerConfig, replay_buffer) -> None:
        """Build managers, samplers and Agent clients in the original
        construction flow.

        Construction only creates synchronous fields and lazily bound asyncio primitives; async resume, first I/O,
        produce, save and close run on the fit loop. The same loop is an activation constraint, not a construction
        constraint.
        """
        self.tokenizer = AutoTokenizer.from_pretrained(cfg.tokenizer_path, trust_remote_code=True)
        self._repetition_detectors = {
            task.task_name: policy.build(self.tokenizer)
            for task in _iter_manager_tasks(cfg.agent_loop_manager_cfg)
            if getattr(task.agent_loop_config, "mode", "train") == "train"
            and (policy := task.agent_loop_config.reasoning_repetition) is not None
        }
        agent_loop_manager = cfg.agent_loop_manager_cfg.build(
            rollout_controller=self.rollout_controller,
            tokenizer=self.tokenizer,
            replay_buffer=replay_buffer,
            logger=self.logger,
            sync_weights_interval=cfg.sync_weights_interval,
            rollout_teacher_scorer_config=self._distillation.rollout_teacher_scorer_config,
            cross_weight_update_rollout=cfg.rollout_config.cross_weight_update_rollout,
            enable_return_routed_experts=cfg.rollout_config.enable_return_routed_experts,
        )
        self.agent_loop_manager = cast(AgentLoopManager | DisaggAgentLoopManager, agent_loop_manager)
        if _resolve_direct_partial_rollout_flag(cfg.agent_loop_manager_cfg):
            ray.get(self.rollout_controller.set_enable_partial_rollout.remote(True))

        if self._enable_evaluate:
            assert cfg.eval_agent_loop_manager_cfg is not None
            # 评测始终走一次同步 rollout。
            self.eval_agent_loop_manager = cast(
                AgentLoopManager,
                cfg.eval_agent_loop_manager_cfg.build(
                    rollout_controller=self.rollout_controller,
                    tokenizer=self.tokenizer,
                    replay_buffer=replay_buffer,
                    logger=self.logger,
                    sync_weights_interval=cfg.sync_weights_interval,
                    rollout_teacher_scorer_config=None,
                ),
            )

            total_eval_samples = len(self.eval_agent_loop_manager.data_sampler)
            assert cfg.evaluator_config is not None
            self.evaluator = cfg.evaluator_config.build(total_eval_samples=total_eval_samples)
        self._resolve_total_train_steps(cfg)

    def _resolve_total_train_steps(self, cfg: BaseRLTrainerConfig) -> None:
        if cfg.total_train_steps is not None:
            self._total_train_steps = cfg.total_train_steps
            return

        assert cfg.total_epochs is not None
        dataset_size = len(self.agent_loop_manager.data_sampler)
        self._total_train_steps = dataset_size // cfg.train_batch_size * cfg.total_epochs
        self.logger.info(
            "Resolved total_train_steps from total_epochs: "
            f"dataset_size={dataset_size}, train_batch_size={cfg.train_batch_size}, "
            f"total_epochs={cfg.total_epochs}, total_train_steps={self._total_train_steps}"
        )

    @property
    def exp_dir(self) -> Path:
        return Path(self._meta.latest_exp.exp_dir)

    def _resolve_load_checkpoint_cfg(
        self, auto_resume: bool, load_checkpoint_cfg: LoadCheckpointConfig
    ) -> LoadCheckpointConfig:
        """Resolve checkpoint path for auto-resume."""
        latest_checkpoint = self._meta.latest_exp.latest_checkpoint
        if latest_checkpoint is not None and auto_resume:
            load_checkpoint_cfg.checkpoint_path = Path(latest_checkpoint)
        return load_checkpoint_cfg

    def _resume_train_controller_and_state(self, checkpoint_path: Path | str) -> Path:
        # 权重同步恢复由共卡/非共卡子类分别处理。
        self.logger.info(f"Resume train controller and state from {checkpoint_path}")
        checkpoint_path = Path(checkpoint_path)
        self.train_controller.resume(self._load_checkpoint_cfg)

        train_state_path = checkpoint_path / self._SAVE_TRAIN_STATE_PATH
        with train_state_path.open("r") as f:
            train_state = json.load(f)
        self._cur_step = train_state["cur_step"]
        return checkpoint_path

    async def _resume_agent_loop_manager(self, checkpoint_path: Path | str) -> int:
        self.logger.info(f"Resume agent_loop_manager from {checkpoint_path}")
        checkpoint_path = Path(checkpoint_path)
        # manager/replay_buffer 保持 async，与 fit 主循环共用同一个 loop。
        saved_model_step = await self.agent_loop_manager.resume(checkpoint_path)
        return saved_model_step

    def _checkpoint_due(self, cur_step: int) -> bool:
        interval = self._checkpoint_interval
        return interval is not None and interval > 0 and cur_step % interval == 0

    def _is_eval_step(self, step: int) -> bool:
        """Whether the completed ``step`` schedules a rollout evaluation."""
        return self._enable_evaluate and step > 0 and step % self._evaluate_step == 0

    async def _maybe_save_checkpoint(self, cur_step: int) -> None:
        """Save checkpoint if interval condition is met."""
        if not self._checkpoint_due(cur_step):
            return

        checkpoint_path = self.exp_dir / self._CHECKPOINT_DIR / f"ckpt-step-{cur_step}"
        checkpoint_path.mkdir(parents=True, exist_ok=True)

        # 1. Save sampler (dataloader) state; manager and replay buffer stay on the fit loop.
        self.logger.info(f"Saving sampler state to {checkpoint_path}")
        await self.agent_loop_manager.save(
            checkpoint_path,
            model_step=cur_step,
            no_save_replay_buffer=self._checkpoint_no_save_replay_buffer,
        )

        def save_training_state() -> None:
            # 2. Save DCP checkpoint (model + optimizer)
            self.logger.info(f"Saving DCP checkpoint to {checkpoint_path}")
            self.train_controller.save(str(checkpoint_path), self._checkpoint_no_save_optimizer)

            # 3. Save train state JSON
            train_state_path = checkpoint_path / self._SAVE_TRAIN_STATE_PATH
            with train_state_path.open("w") as f:
                json.dump({"cur_step": cur_step}, f)

            # 4. Update meta
            current_exp = self._meta.latest_exp
            current_exp.checkpoint_list.append(str(checkpoint_path))

            # 5. Prune old checkpoints
            ckp_maxkeep = self._checkpoint_maxkeep
            ckp_list = current_exp.checkpoint_list
            if ckp_maxkeep is not None and ckp_maxkeep > 0 and len(ckp_list) > ckp_maxkeep:
                for deleted in ckp_list[:-ckp_maxkeep]:
                    if Path(deleted).exists():
                        rmtree(deleted, ignore_errors=True)
                current_exp.checkpoint_list = ckp_list[-ckp_maxkeep:]

            # 6. Persist meta to disk
            meta_path = self.exp_dir.parent / self._meta_path
            with meta_path.open("w") as f:
                f.write(self._meta.model_dump_json(indent=2))

        # DCP 与 metadata 写盘可能阻塞；等待结束前不进入下一阶段。
        await await_owned_operation(asyncio.to_thread(save_training_state))

    def _maybe_save_hf(self, cur_step: int):
        if self._hf_interval is None or self._hf_interval == -1:
            return

        if not self._load_from_hf:
            raise RuntimeError(
                "Only support saving to Huggingface format when loading from Huggingface! "
                "You meet this error means `load_from` of trainer is not a Huggingface model path."
            )

        if cur_step % self._hf_interval != 0 and cur_step != self._total_train_steps:
            return

        save_hf_path = self.exp_dir / self._HF_DIR / f"hf-step-{cur_step}"
        save_hf_path.mkdir(parents=True, exist_ok=True)

        # update meta
        current_exp = self._meta.latest_exp
        current_exp.hf_checkpoint_list.append(str(save_hf_path))

        # save hf
        self.logger.info(f"Saving Huggingface checkpoint to {save_hf_path}")
        hf_list = self._meta.latest_exp.hf_checkpoint_list
        if self._hf_max_keep is not None and self._hf_max_keep > 0 and len(hf_list) > self._hf_max_keep:
            for deleted in hf_list[: -self._hf_max_keep]:
                if Path(deleted).exists():
                    rmtree(deleted, ignore_errors=True)
            current_exp.hf_checkpoint_list = hf_list[-self._hf_max_keep :]
        self.train_controller.save_hf(str(save_hf_path))

        # save tokenizer
        if isinstance(self.tokenizer, (PreTrainedTokenizer, PreTrainedTokenizerFast)):
            self.tokenizer.save_pretrained(str(save_hf_path / "actor"))

    async def _run_initial_evaluate(self) -> None:
        eval_batch: list[list[RolloutState]] = []
        try:
            eval_produce_result = await self.eval_agent_loop_manager.produce_batch(
                self.evaluator.eval_batch_size,
                train_step=1,
                model_step=0,
            )
            log_memory_event(tag="rl_trainer", marker="take_eval_batch_done train_step=0")
            if XTUNER_DETERMINISTIC:
                eval_produce_result.rollout_states = sort_rollout_state_for_deterministic(
                    eval_produce_result.rollout_states
                )
            eval_batch = eval_produce_result.rollout_states
            eval_metrics = self.evaluator.run(eval_batch)
            eval_trajectory_dir = self.exp_dir / "eval_rollout"
            eval_trajectory_dir.mkdir(parents=True, exist_ok=True)
            eval_trajectory_path = eval_trajectory_dir / "eval_rollout_0.jsonl"
            self._save_eval_trajectories(eval_batch, eval_trajectory_path)
            self.logger.info(f"Initial eval trajectories saved to {eval_trajectory_path}")
            self.logger.info(f"Initial rollout evaluate scores {eval_metrics} and start training")
            tb_scores = {f"eval/{k}": v for k, v in eval_metrics.items()}
            self._exp_tracker.add_scalars(tag_scalar_dict=tb_scores, global_step=0)
        finally:
            self._release_trace_sessions(_trace_session_ids(eval_batch))

    def _release_trace_sessions(self, session_ids: list[str]) -> set[str]:
        from xtuner.v1.rl.rollout.trace_store import get_existing_store

        session_ids = list(dict.fromkeys(str(session_id) for session_id in session_ids))
        if not session_ids:
            return set()

        store = get_existing_store()
        if store is None:
            return set()

        released_session_ids = ray.get(store.release_sessions.remote(session_ids))
        self.logger.info(
            "Release owned trace sessions and preserve sessions held by other consumers: "
            f"released={len(released_session_ids)}, requested={len(session_ids)}"
        )
        return set(released_session_ids)

    def _release_train_batch_resources(self, train_batch: list[list[RolloutState]]) -> None:
        """Release the consumed batch's trace sessions and remaining remote
        refs.

        Trace-owned routed-expert refs are released with their session; shared single-image pixel refs are detached
        and left to Ray reference counting; everything else (ordinary routed refs and pixels) is freed once,
        deduplicated.

        Args:
            train_batch (list[list[RolloutState]]): The batch that was fully consumed.

        Returns:
            None
        """
        released_sessions = self._release_trace_sessions(_trace_session_ids(train_batch))
        refs: list[ray.ObjectRef] = []
        for group in train_batch:
            for state in group:
                if state.mm_info_shared:
                    state.mm_info = None
                    state.mm_info_shared = False
                pixels = [state.mm_info.get(name) for name in MM_PIXEL_FIELDS] if state.mm_info is not None else []
                trace_released = state.session_id is not None and str(state.session_id) in released_sessions
                routed = None if trace_released else state.routed_experts
                for value in (*pixels, routed):
                    if isinstance(value, ray.ObjectRef):
                        refs.append(value)
                    elif isinstance(value, (list, tuple)):
                        refs.extend(item for item in value if isinstance(item, ray.ObjectRef))
        free_object_refs(refs)

    async def _prepare_train_batch(
        self,
        train_batch: list[list[RolloutState]],
        train_step: int,
        produce_result: ProduceBatchResult | None = None,
    ) -> tuple[int, int]:
        """Drop invalid groups before training; preserve the labels from batch
        retrieval.

        Evaluation never enters this path. Staleness is already handled by take_train_batch, and debug replay preserves
        its saved label masks.

        ``ProduceBatchResult`` production counters and raw rewards describe the producer window (including groups that
        may not be in this retrieved training batch); ``task_batch_sizes`` records requested buffer counts. Keep those
        metrics unchanged when this method filters invalid training groups. The dropped groups are reported separately
        through the returned counts and ``response/invalid_train_groups`` / ``response/invalid_train_samples``.
        """
        valid_groups = []
        rejected_groups = []
        rejected_samples = 0
        for group in train_batch:
            task_name = (group[0].task_name if group else None) or "train"
            try:
                validate_train_group(group, task_name=task_name)
            except ValueError as exc:
                self.logger.warning(
                    f"Discard invalid training group: task={task_name!r}, "
                    f"rollout_ids={[state.rollout_id for state in group]}, reason={exc}"
                )
                record_admission_decision(
                    group,
                    stage="train",
                    accepted=False,
                    reason="invalid_training_fields",
                    detail=str(exc),
                    train_step=train_step,
                )
                rejected_groups.append(group)
                rejected_samples += len(group)
                continue

            record_admission_decision(group, stage="train", accepted=True, reason="accepted", train_step=train_step)
            valid_groups.append(group)

        if rejected_groups:
            await release_and_discard_rollout_groups(rejected_groups)
        train_batch[:] = valid_groups
        if produce_result is not None:
            produce_result.rollout_states[:] = valid_groups
        if produce_result is not None and produce_result.task_results is not None:
            kept_states = {id(state) for group in valid_groups for state in group}
            for result in produce_result.task_results.values():
                result.rollout_states[:] = [
                    group for group in result.rollout_states if group and id(group[0]) in kept_states
                ]
        self.logger.info(
            f"Training field check: kept_groups={len(valid_groups)}, "
            f"discarded_groups={len(rejected_groups)}, discarded_samples={rejected_samples}"
        )
        if not valid_groups:
            raise ValueError(
                f"No valid training data remains after checking training fields: train_step={train_step}, "
                f"discarded_groups={len(rejected_groups)}, discarded_samples={rejected_samples}"
            )
        return len(rejected_groups), rejected_samples

    async def _train_one_batch(
        self,
        train_batch: list[list[RolloutState]],
        train_step: int,
        step_timer_dict: dict,
        *,
        offload_rollout_before_train: bool = False,
        resume_train_nccl_before_train: bool = False,
        raw_rewards_sum: float = 0.0,
        raw_rewards_count: int = 0,
        produce_result: ProduceBatchResult | None = None,
    ) -> TrainInfo:
        dropped_groups, dropped_samples = await self._prepare_train_batch(train_batch, train_step, produce_result)
        train_sample_count = sum(len(group) for group in train_batch)
        self.logger.info(f"generate {train_sample_count} samples for training")

        def train() -> TrainInfo:
            repetition: Counter[str] = Counter()
            if self._repetition_detectors:
                for group in train_batch:
                    for state in group:
                        detector = self._repetition_detectors.get(state.task_name or "")
                        if detector is not None:
                            repetition.update(detector.apply(state))
            # 同步大段留在一个线程：轨迹写盘、资源切换和 controller.fit 不接触 manager / ReplayBuffer。
            train_trajectory_dir = self.exp_dir / "train_rollout"
            train_trajectory_dir.mkdir(parents=True, exist_ok=True)
            train_trajectory_path = train_trajectory_dir / f"train_rollout_{train_step}.jsonl"
            self._save_trajectories(train_batch, train_trajectory_path)
            self.logger.info(f"Train step {train_step} train trajectories saved to {train_trajectory_path}")

            # 共卡训练前切换资源：检查 rollout -> offload rollout
            if offload_rollout_before_train:
                ray.get(self.rollout_controller.offload.remote(), timeout=RL_TRAINER_RAY_GET_TIMEOUT)
            if resume_train_nccl_before_train and getattr(self, "_train_nccl_suspended", False):
                with timer("resume_train_nccl", step_timer_dict):
                    self.train_controller.resume_train_nccl_process_groups()
                self._train_nccl_suspended = False

            # fit内部再做worker的onload，ppo onload critic, 其他的onload actor
            with timer("training", step_timer_dict):
                try:
                    workers_log_item, data_info = self.train_controller.fit(
                        train_batch,
                        pack_max_length=self._train_worker_cfg.pack_max_length,
                        rollout_idx=train_step,
                        raw_rewards_sum=raw_rewards_sum,
                        raw_rewards_count=raw_rewards_count,
                    )
                finally:
                    self._release_train_batch_resources(train_batch)

            data_info.update({f"repetition/{key}": float(value) for key, value in repetition.items()})
            data_info["invalid_train_groups"] = dropped_groups
            data_info["invalid_train_samples"] = dropped_samples
            return {"data_info": data_info, "workers_log_item": workers_log_item}

        # 取消后仍等训练线程（含 finally 中的 batch 释放）真正结束，不在使用 refs 时提前清理。
        return await await_owned_operation(asyncio.to_thread(train))

    async def _run_evaluation(self, train_step: int) -> dict[str, float]:
        eval_batch: list[list[RolloutState]] = []
        try:
            eval_produce_result = await self.eval_agent_loop_manager.produce_batch(
                self.evaluator.eval_batch_size,
                train_step=train_step,
                model_step=train_step,
            )
            log_memory_event(tag="rl_trainer", marker=f"take_eval_batch_done train_step={train_step}")
            if XTUNER_DETERMINISTIC:
                eval_produce_result.rollout_states = sort_rollout_state_for_deterministic(
                    eval_produce_result.rollout_states
                )
            eval_batch = eval_produce_result.rollout_states
            eval_metrics = self.evaluator.run(eval_batch)
            eval_trajectory_dir = self.exp_dir / "eval_rollout"
            eval_trajectory_dir.mkdir(parents=True, exist_ok=True)
            eval_trajectory_path = eval_trajectory_dir / f"eval_rollout_{train_step}.jsonl"
            self._save_eval_trajectories(eval_batch, eval_trajectory_path)
            self.logger.info(f"Train step {train_step} eval trajectories saved to {eval_trajectory_path}")
            return eval_metrics
        finally:
            self._release_trace_sessions(_trace_session_ids(eval_batch))

    def _save_debug_rollout_batch(self, train_batch: list[list[RolloutState]], train_step: int) -> None:
        assert self._debug_rollout_dir is not None
        self._debug_rollout_dir.mkdir(parents=True, exist_ok=True)
        save_path = self._debug_rollout_dir / f"debug_rollout_{train_step}.pt"
        serializable_batch = [
            [cast(RolloutState, _snapshot_nested_objectrefs(rollout_state)) for rollout_state in group]
            for group in train_batch
        ]
        torch.save(serializable_batch, save_path)
        self.logger.info(f"Debug rollout batch for step {train_step} saved to {save_path}")

    async def _fit_debug_train(self) -> None:
        self._benchmark_start_time_s = time.perf_counter()
        self._benchmark_training_samples = 0
        self._benchmark_training_tokens = 0

        init_train_step = self._cur_step + 1
        for train_step in range(init_train_step, self._total_train_steps + 1):
            self.logger.info(f"Debug train step {train_step}/{self._total_train_steps} start")
            step_timer_dict: dict[str, float] = {}
            with timer("step", step_timer_dict):
                with timer("load_debug_rollout", step_timer_dict):
                    train_batch = await await_owned_operation(
                        asyncio.to_thread(self._load_debug_rollout_batch, train_step)
                    )
                train_log_info = await self._train_one_batch(
                    train_batch,
                    train_step,
                    step_timer_dict,
                    offload_rollout_before_train=False,
                    resume_train_nccl_before_train=False,
                )
                eval_log_info: dict[str, float] = {}
                produce_result = ProduceBatchResult(rollout_states=train_batch)

            self._log_step(train_step, step_timer_dict, produce_result, train_log_info, eval_log_info)
            self._cur_step = train_step

    def _list_debug_rollout_files(self, debug_rollout_dir: Path) -> dict[int, Path]:
        debug_files = {
            _parse_debug_rollout_step(path): path
            for path in sorted(debug_rollout_dir.glob("debug_rollout_*.pt"), key=_parse_debug_rollout_step)
        }
        if not debug_files:
            raise FileNotFoundError(f"No debug rollout files found in {debug_rollout_dir}")
        return debug_files

    def _load_debug_rollout_batch(self, train_step: int) -> list[list[RolloutState]]:
        debug_file = self._debug_train_files.get(train_step)
        if debug_file is None:
            raise FileNotFoundError(f"No debug rollout file found for train step {train_step}")
        train_batch = torch.load(debug_file, map_location="cpu", weights_only=False)
        train_batch = [
            [cast(RolloutState, _restore_nested_objectrefs(rollout_state)) for rollout_state in group]
            for group in train_batch
        ]
        self.logger.info(f"Loaded debug rollout batch for step {train_step} from {debug_file}")
        return cast(list[list[RolloutState]], train_batch)

    def _compute_benchmark_metrics(
        self,
        data_info: dict[str, float],
        produce_result: ProduceBatchResult,
        step_timer_dict: dict,
        benchmark_end_time_s: float,
    ) -> RLThroughputBenchmark | None:
        benchmark_start_time_s = self._benchmark_start_time_s
        if benchmark_start_time_s is None:
            return None
        e2e_s = benchmark_end_time_s - benchmark_start_time_s
        step_s = step_timer_dict.get("step")
        training_s = step_timer_dict.get("training")
        rollout_s = produce_result.produce_time_s or step_timer_dict.get("produce_batch")
        if e2e_s <= 0 or step_s is None or step_s <= 0 or training_s is None or training_s <= 0:
            return None

        training_samples = float(data_info.get("training_samples", data_info.get("batch_size", 0.0)))
        training_tokens = float(data_info.get("training_tokens", 0.0))
        effective_samples = float(self._benchmark_training_samples)
        effective_tokens = float(self._benchmark_training_tokens)
        rollout_samples = float(produce_result.produced_samples)
        rollout_tokens = float(produce_result.produced_tokens)
        train_gpu_count = float(getattr(self, "_num_workers", 1.0))
        if train_gpu_count <= 0:
            train_gpu_count = 1.0
        rollout_gpu_count = float(getattr(self, "_rollout_num_workers", train_gpu_count))
        if rollout_gpu_count <= 0:
            rollout_gpu_count = 1.0

        e2e_effective_tokens_per_s = effective_tokens / e2e_s
        effective_tokens_per_s = training_tokens / step_s
        training_tokens_per_s = training_tokens / training_s
        rollout_samples_per_s = rollout_samples / rollout_s if rollout_s is not None and rollout_s > 0 else 0.0
        rollout_tokens_per_s = rollout_tokens / rollout_s if rollout_s is not None and rollout_s > 0 else 0.0
        return RLThroughputBenchmark(
            e2e_effective_sgs=effective_samples / e2e_s / train_gpu_count,
            e2e_effective_tgs=e2e_effective_tokens_per_s / train_gpu_count,
            effective_sgs=training_samples / step_s / train_gpu_count,
            effective_tgs=effective_tokens_per_s / train_gpu_count,
            training_tgs=training_tokens_per_s / train_gpu_count,
            rollout_sgs=rollout_samples_per_s / rollout_gpu_count,
            rollout_tgs=rollout_tokens_per_s / rollout_gpu_count,
        )

    def _log_step(
        self,
        train_step: int,
        step_timer_dict: dict,
        produce_result: ProduceBatchResult,
        train_info: TrainInfo,
        eval_info: dict[str, float],
    ):
        all_scalars = {}
        log_time_str = ""
        trajectory_str = ""
        throughput_str = ""
        eval_str = ""
        if step_timer_dict:
            all_scalars.update({f"time/{k}": v for k, v in step_timer_dict.items()})
            log_time_str = f"\nTrain step {train_step} finished and timing listed:\n"
            log_time_str += "\n".join([f" - {k:<25}: {v:.2f}s" for k, v in step_timer_dict.items()])

        if produce_result.group_gen_count is not None:
            all_scalars["timing/task_n"] = produce_result.group_gen_count
            all_scalars["timing/task_mean_s"] = produce_result.group_gen_mean_s
            all_scalars["timing/task_p50_s"] = produce_result.group_gen_p50_s
            all_scalars["timing/task_p99_s"] = produce_result.group_gen_p99_s
            all_scalars["timing/task_p99_p50_ratio"] = produce_result.group_gen_p99_p50_ratio
        if produce_result.group_gen_pause_time_s is not None:
            all_scalars["timing/pause_s"] = produce_result.group_gen_pause_time_s
        all_scalars["async/init_samples"] = produce_result.leftover_init
        all_scalars["async/completed_samples"] = produce_result.leftover_completed
        all_scalars["async/aborted_samples"] = produce_result.leftover_aborted
        all_scalars["async/expired_samples"] = produce_result.leftover_expired
        all_scalars["async/failed_samples"] = produce_result.failed_samples
        all_scalars["async/filtered_samples"] = produce_result.filtered_samples

        if train_info:
            data_info = train_info.get("data_info", {})
            training_samples = int(data_info.get("training_samples", data_info.get("batch_size", 0)))
            training_tokens = int(data_info.get("training_tokens", 0))
            self._benchmark_training_samples += training_samples
            self._benchmark_training_tokens += training_tokens
            benchmark_end_time_s = float(data_info.get("benchmark_end_time_s", time.perf_counter()))
            benchmark_data_info_keys = {
                "training_samples",
                "training_tokens",
                "benchmark_end_time_s",
            }
            # Keys already carrying a "time/" prefix (phase timers from the
            # controller) keep their own group; the rest go under response/.
            response_data_info = {
                k: v for k, v in data_info.items() if k not in benchmark_data_info_keys and not k.startswith("time/")
            }
            all_scalars.update({f"response/{k}": v for k, v in response_data_info.items()})
            all_scalars.update({k: v for k, v in data_info.items() if k.startswith("time/")})
            throughput_benchmark = self._compute_benchmark_metrics(
                data_info,
                produce_result,
                step_timer_dict,
                benchmark_end_time_s,
            )
            if throughput_benchmark is not None:
                throughput_metrics = throughput_benchmark.to_scalars()
                all_scalars.update(throughput_metrics)
                throughput_str = f"\nTrain step {train_step} throughput statistics:\n"
                throughput_str += "\n".join(
                    [f"- {k.removeprefix('throughput/'):<25}: {v:.4f}" for k, v in throughput_metrics.items()]
                )
            trajectory_str = f"\nTrain step {train_step} data statistics:\n"
            trajectory_str += "\n".join([f"- {k:<25}: {v:.4f}" for k, v in response_data_info.items()])
            worker_log_items = train_info["workers_log_item"]
            rank0_log_item = worker_log_items[0]
            rank0_rollout_is_metrics = rank0_log_item.get("rollout_is_metrics", {})
            rank0_mismatch_metrics = rank0_log_item.get("mismatch_metrics", {})
            rank0_rollout_entropy = rank0_log_item.get("rollout_entropy", 0.0)
            all_scalars.update({f"rollout_is/{k}": v for k, v in rank0_rollout_is_metrics.items()})
            all_scalars.update({f"{k}": v for k, v in rank0_mismatch_metrics.items()})
            all_scalars.update({"entropy/rollout": rank0_rollout_entropy})
            all_scalars.update({"entropy/train": rank0_log_item["train_entropy"]})

            all_scalars.update(self._distillation.timing_scalars(worker_log_items))
            for worker_idx, log_item in enumerate(worker_log_items):
                if not self._display_all_workers_log and worker_idx > 0:
                    break
                mini_batch_metrics: dict[str, List[float]] = {}
                for mini_batch_log in log_item["train_metrics"]:
                    for k, v in mini_batch_log.items():
                        mini_batch_metrics.setdefault(k, []).append(cast(float, v))

                for key, value in mini_batch_metrics.items():
                    avg_value = sum(value) / len(value)
                    all_scalars.update({f"train_metrics/worker_{worker_idx}/step_avg_{key}": avg_value})

                rank_sft_log = log_item["sft_train_metrics"]
                for k, v in rank_sft_log.items():
                    all_scalars.update({f"sft_train_metrics/worker_{worker_idx}/{k}": v})

            all_scalars.update(self._distillation.metric_scalars(rank0_log_item["train_metrics"]))

            self._log_mini_batch_metrics(train_info["workers_log_item"])

        if eval_info:
            all_scalars.update({f"eval/{k}": v for k, v in eval_info.items()})
            eval_str = " ".join([f"{k}: {v:.4f}" for k, v in eval_info.items()])

        self.logger.info(
            f"Train step {train_step}/{self._total_train_steps}{log_time_str} {trajectory_str} {throughput_str}"
        )
        if eval_str:
            self.logger.info(f"Eval: {eval_str}")
        self._exp_tracker.add_scalars(tag_scalar_dict=all_scalars, global_step=train_step)
        log_memory_event(tag="rl_trainer", marker=f"train_step={train_step}")

    def _save_trajectories(self, data_groups: list[list[RolloutState]], save_path: Path) -> None:
        rewards = []
        response_len_list = []
        valid_groups = []

        for group in data_groups:
            valid_groups.append(group)
            for data in group:
                reward = data.reward.get("score") if data.reward is not None else None
                if reward is not None:
                    rewards.append(reward)
                response_ids = self._get_trajectory_response_ids(data)
                response_len_list.append(len(response_ids))

        rewards_tensor = torch.tensor(rewards).float() if rewards else torch.tensor([0.0]).float()
        response_lens = torch.tensor(response_len_list).float() if response_len_list else torch.tensor([0.0]).float()

        with open(save_path, "w", encoding="utf-8") as f:
            summary = {
                "reward_mean": rewards_tensor.mean().item(),
                "reward_std": rewards_tensor.std().item(),
                "reward_max": rewards_tensor.max().item(),
                "reward_min": rewards_tensor.min().item(),
                "response_len_mean": response_lens.mean().item(),
                "response_len_std": response_lens.std().item(),
                "response_len_max": response_lens.max().item(),
                "response_len_min": response_lens.min().item(),
                "total_len": len(rewards),
            }
            json.dump(summary, f, ensure_ascii=False, separators=(",", ":"))
            f.write("\n")
            for group in valid_groups:
                for data in group:
                    reward = data.reward.get("score") if data.reward is not None else None
                    response_ids = self._get_trajectory_response_ids(data)
                    response = data.response
                    if response is None and response_ids:
                        response = self.tokenizer.decode(response_ids)
                    ground_truth = None
                    if data.reward_model is not None:
                        ground_truth = data.reward_model.get("ground_truth")

                    item = {
                        "rollout_id": data.rollout_id,
                        "group_id": data.group_id,
                        "task_name": data.task_name,
                        "data_source": data.data_source,
                        "status": data.status.value if hasattr(data.status, "value") else str(data.status),
                        "finish_reason": data.finish_reason,
                        "error_msg": data.error_msg,
                        "prompt": data.message,
                        "label": ground_truth,
                        "response": response,
                        "reward": reward,
                        "prompt_len": (
                            data.train_meta.prompt_length if data.train_meta is not None else data.num_tokens
                        ),
                        "response_len": (
                            data.train_meta.response_length if data.train_meta is not None else len(response_ids)
                        ),
                        "reward_payload": data.reward,
                        "agent": {
                            "name": data.extra_fields.get("agent_name"),
                            "selected": data.extra_fields.get("agent_selected"),
                            "status": data.extra_fields.get("agent_status", None),
                            "judgers": data.extra_fields.get("agent_judgers", None),
                            "finish_info": data.extra_fields.get("agent_finish_info", None),
                            "tool_calls": data.extra_fields.get("agent_tool_calls", None),
                            "session_id": str(data.session_id) if data.session_id is not None else None,
                            "segment_index": (
                                data.train_meta.segment_index
                                if data.train_meta is not None
                                else data.extra_fields.get("agent_trace_segment_index")
                            ),
                            "segment_count": data.extra_fields.get("agent_trace_segment_count"),
                            "artifacts": data.extra_fields.get("agent_artifacts"),
                            "trace_selection": data.extra_fields.get("agent_trace_selection"),
                            "messages": data.extra_fields.get("agent_messages"),
                            "tools": data.extra_fields.get("agent_tools"),
                        },
                    }
                    json.dump(item, f, ensure_ascii=False, separators=(",", ":"))
                    f.write("\n")

    def _save_eval_trajectories(self, data_groups: list[list[RolloutState]], save_path: Path) -> None:
        rewards = []
        response_len_list = []

        for group in data_groups:
            for data in group:
                reward = data.reward["score"] if data.reward is not None and "score" in data.reward else 0.0
                response_ids = self._get_trajectory_response_ids(data)
                rewards.append(reward)
                response_len_list.append(len(response_ids))

        rewards_tensor = torch.tensor(rewards).float() if rewards else torch.tensor([0.0]).float()
        response_lens = torch.tensor(response_len_list).float() if response_len_list else torch.tensor([0.0]).float()

        with open(save_path, "w", encoding="utf-8") as f:
            summary = {
                "reward_mean": rewards_tensor.mean().item(),
                "reward_std": rewards_tensor.std(unbiased=False).item(),
                "reward_max": rewards_tensor.max().item(),
                "reward_min": rewards_tensor.min().item(),
                "response_len_mean": response_lens.mean().item(),
                "response_len_std": response_lens.std(unbiased=False).item(),
                "response_len_max": response_lens.max().item(),
                "response_len_min": response_lens.min().item(),
                "total_len": len(rewards),
            }
            json.dump(summary, f, ensure_ascii=False, separators=(",", ":"))
            f.write("\n")
            for group in data_groups:
                for data in group:
                    reward = data.reward["score"] if data.reward is not None and "score" in data.reward else 0.0
                    response_ids = self._get_trajectory_response_ids(data)
                    ground_truth = None
                    if data.reward_model is not None:
                        ground_truth = data.reward_model.get("ground_truth")

                    item = {
                        "rollout_id": data.rollout_id,
                        "group_id": data.group_id,
                        "task_name": data.task_name,
                        "data_source": data.data_source,
                        "status": data.status.value if hasattr(data.status, "value") else str(data.status),
                        "prompt": data.message,
                        "response": data.response or "",
                        "prompt_len": (
                            data.train_meta.prompt_length if data.train_meta is not None else data.num_tokens
                        ),
                        "response_len": (
                            data.train_meta.response_length if data.train_meta is not None else len(response_ids)
                        ),
                        "label": ground_truth,
                        "reward": reward,
                        "reward_payload": data.reward or {"score": reward},
                        "finish_reason": data.finish_reason,
                        "error_msg": data.error_msg,
                        "agent": {
                            "name": data.extra_fields.get("agent_name"),
                            "selected": data.extra_fields.get("agent_selected"),
                            "status": data.extra_fields.get("agent_status", None),
                            "judgers": data.extra_fields.get("agent_judgers", None),
                            "finish_info": data.extra_fields.get("agent_finish_info", None),
                            "tool_calls": data.extra_fields.get("agent_tool_calls", None),
                            "session_id": str(data.session_id) if data.session_id is not None else None,
                            "segment_index": (
                                data.train_meta.segment_index
                                if data.train_meta is not None
                                else data.extra_fields.get("agent_trace_segment_index")
                            ),
                            "segment_count": data.extra_fields.get("agent_trace_segment_count"),
                            "artifacts": data.extra_fields.get("agent_artifacts"),
                            "messages": data.extra_fields.get("agent_messages"),
                            "tools": data.extra_fields.get("agent_tools"),
                        },
                    }
                    json.dump(item, f, ensure_ascii=False, separators=(",", ":"))
                    f.write("\n")

    def _get_trajectory_response_ids(self, data: RolloutState) -> list[int]:
        if data.response_ids is not None:
            if isinstance(data.response_ids, torch.Tensor):
                return data.response_ids.flatten().tolist()
            return data.response_ids
        if data.input_ids is not None and data.labels is not None:
            return [label for label in data.labels[1:] if label != -100]
        if data.response is not None:
            return self.tokenizer.encode(data.response, add_special_tokens=False)
        return []

    def _log_mini_batch_metrics(self, workers_log_item: List[WorkerLogItem]):
        train_start_step = self._global_train_step + 1
        for worker_idx, log_item in enumerate(workers_log_item):
            for step_idx, mini_batch_log in enumerate(log_item["train_metrics"]):
                if not self._display_all_workers_log and worker_idx > 0:
                    break
                current_global_step = train_start_step + step_idx

                metrics: dict[str, Any] = dict(mini_batch_log)

                self._exp_tracker.add_scalars(
                    tag_scalar_dict={f"train_metrics/worker_{worker_idx}/{k}": float(v) for k, v in metrics.items()},
                    global_step=current_global_step,
                )
        self._global_train_step += len(workers_log_item[0]["train_metrics"])


class RLColocateTrainer(BaseRLTrainer):
    _META_PATH = ".xtuner_rl_colocate_trainer"
    agent_loop_manager: AgentLoopManager
    rl_health_manager: RLHealthManager | _NoOpRLHealthManager

    # 共卡保留资源切换和权重同步流程；通用保存、日志在 BaseRLTrainer。
    def __init__(self, cfg: RLColocateTrainerConfig):
        self._init_common(cfg, meta_path=self._META_PATH, logger_tag="RLTrainer")
        self._num_workers = float(cfg.resources.num_workers)
        self._rollout_num_workers = float(cfg.resources.num_workers)

        self._pg = AutoAcceleratorWorkers.build_placement_group(cfg.resources)
        self._cpu_resource_manager = CPUResourceManager(self._pg)
        self._cpu_resource_manager.log_initial_snapshot()
        set_cpu_resource_manager(self._cpu_resource_manager)

        if self._debug_rollout:
            self.rl_health_manager = _NoOpRLHealthManager()
            if self._rollout_config.skip_load_weights:
                self.logger.info(
                    "debug_rollout cannot be used with rollout_config.skip_load_weights=True. force set skip_load_weights to False"
                )
                self._rollout_config.skip_load_weights = False
            self.rollout_controller = self._rollout_config.build(self._pg)

            replay_buffer = cfg.replay_buffer_config.build()
            self._build_agent_loop_components(cfg, replay_buffer)
            self._cpu_resource_manager.log_registered_summary()
            self.logger.warning("Debug rollout mode is enabled. Only rollout workers will be started.")
            return

        self.train_controller = self._train_worker_cfg.build(
            self._pg,
            advantage_estimator=self._advantage_estimator,
            distillation=self._distillation,
        )

        checkpoint_path = self._load_checkpoint_cfg.checkpoint_path
        if checkpoint_path is not None:
            checkpoint_path = self._resume_train_controller_and_state(checkpoint_path)

        if self._debug_train:
            self.rl_health_manager = _NoOpRLHealthManager()
            assert self._debug_rollout_dir is not None
            self.tokenizer = AutoTokenizer.from_pretrained(cfg.tokenizer_path, trust_remote_code=True)
            self._debug_train_files = self._list_debug_rollout_files(self._debug_rollout_dir)
            if cfg.total_train_steps is None:
                self._total_train_steps = max(self._debug_train_files)
            self.logger.warning(
                "Debug train mode is enabled. Only training workers will be started and rollout weights will not be synchronized."
            )
            return

        # 先释放训练显存，再启动共卡 rollout worker。
        self.train_controller.offload(target="all")

        self.rollout_controller = self._rollout_config.build(self._pg)
        if self._rollout_config.weight_transport_type is None:
            self._rollout_config.weight_transport_type = "ipc"

        self.rl_health_manager = RLHealthManager(
            train_controller=self.train_controller,
            rollout_controller=self.rollout_controller,
            rollout_config=self._rollout_config,
        )

        bind_train_rollout(
            train_controller=self.train_controller,
            rollout_controller=self.rollout_controller,
            rollout_config=self._rollout_config,
        )

        # 原构造流程：同步构造 ReplayBuffer、sampler、Agent 与 manager，并推导 total_epochs。
        # 异步恢复、首次权重 I/O 与发布在 _fit 中执行。
        replay_buffer = cfg.replay_buffer_config.build()
        self._build_agent_loop_components(cfg, replay_buffer)
        self._cpu_resource_manager.log_registered_summary()

    def _init_work_dir_and_meta(self, cfg: BaseRLTrainerConfig, meta_path: str) -> None:
        if cfg.rollout_config.cross_weight_update_rollout is not None and cfg.auto_resume:
            # Reuse native metadata and native selection, but write the resumed run into a new native exp_dir.
            # Old HF/log/trajectory evidence must not be overwritten when replaying from an earlier saved step.
            work_dir = Path(cfg.work_dir) if cfg.work_dir else Path.cwd() / "work_dirs"
            previous_meta_path = work_dir / meta_path
            if previous_meta_path.exists():
                previous = XTunerMeta.model_validate_json(previous_meta_path.read_text())
                # A prior resumed exp may have emitted HF but no new DCP. Consult only recorded metadata,
                # newest experiment first, and keep each ExpInfo.latest_checkpoint's native selection.
                checkpoint_exp = next(
                    (exp for exp in reversed(previous.exps) if exp.latest_checkpoint is not None), None
                )
                if checkpoint_exp is not None:
                    self._meta = previous.model_copy(update={"exps": [checkpoint_exp]})
                    self._resolve_load_checkpoint_cfg(True, cfg.load_checkpoint_cfg)
            super()._init_work_dir_and_meta(cfg.model_copy(update={"auto_resume": False}), meta_path)
        else:
            super()._init_work_dir_and_meta(cfg, meta_path)

    def _is_suspend_partial_rollout(self) -> bool:
        cross_settings = self._rollout_config.cross_weight_update_rollout
        return cross_settings is not None and getattr(cross_settings, "partial_rollout_mode", "drain") == "suspend"

    def _onload_rollout_kvcache(self, policy_version: int | None = None) -> None:
        if self._is_suspend_partial_rollout():
            ray.get(
                self.rollout_controller.onload_kvcache.remote(policy_version=policy_version),
                timeout=RL_TRAINER_RAY_GET_TIMEOUT,
            )
        else:
            ray.get(self.rollout_controller.onload_kvcache.remote(), timeout=RL_TRAINER_RAY_GET_TIMEOUT)

    def _sync_weights_from_train_workers(self, policy_version: int | None = None) -> None:
        if self._rollout_config.weight_transport_type == "checkpoint_engine":
            ray.get(self.rollout_controller.offload.remote(), timeout=RL_TRAINER_RAY_GET_TIMEOUT)
            self.train_controller.onload(target="model")
            self.train_controller.weight_update(need_register=True, need_update=False)
            self.train_controller.offload(target="model")
            ray.get(self.rollout_controller.onload_weights.remote(), timeout=RL_TRAINER_RAY_GET_TIMEOUT)
            self.train_controller.weight_update(need_register=False, need_update=True)
            self._onload_rollout_kvcache(policy_version)
            self.logger.info("Rollout workers updated weights from Checkpoint Engine.")
            return
        else:
            self.logger.info("Rollout workers skip load weights, update weights from train workers.")
            ray.get(self.rollout_controller.offload.remote(), timeout=RL_TRAINER_RAY_GET_TIMEOUT)
            self.train_controller.onload(target="model")
            ray.get(self.rollout_controller.onload_weights.remote(), timeout=RL_TRAINER_RAY_GET_TIMEOUT)
            self.train_controller.weight_update()
            self.train_controller.offload(target="model")
            self._onload_rollout_kvcache(policy_version)
            self.logger.info("Rollout workers updated weights from train workers.")

    def fit(self):
        try:
            run_with_signals(self._fit_and_shutdown_rollout())
        finally:
            self._exp_tracker.close()
            close_trace()

    async def _fit(self):
        self.logger.info("Start RL training")
        self.rl_health_manager.start()
        manager = None
        try:
            if self._debug_train:
                await self._fit_debug_train()
                return

            manager = self.agent_loop_manager
            if self._cur_step >= self._total_train_steps:
                self.logger.info(f"Train steps {self._total_train_steps} reached, stop training")
                return

            model_step = await self._initialize_rollout(self._load_checkpoint_cfg.checkpoint_path)

            await await_owned_operation(
                asyncio.to_thread(
                    ray.get,
                    self.rollout_controller.validate_registered_workers_to_proxy.remote(),
                    timeout=RL_TRAINER_RAY_GET_TIMEOUT,
                )
            )

            if self._enable_initial_evaluate and not self._debug_rollout:
                await self._run_initial_evaluate()

            self._benchmark_start_time_s = time.perf_counter()
            self._benchmark_training_samples = 0
            self._benchmark_training_tokens = 0

            init_train_step = self._cur_step + 1
            for train_step in range(init_train_step, self._total_train_steps + 1):
                self.logger.info(f"Train step {train_step}/{self._total_train_steps} start")
                step_timer_dict = {}
                with timer("step", step_timer_dict):
                    # 共卡一次调用内完成生产和消费。
                    await await_owned_operation(
                        asyncio.to_thread(self.rl_health_manager.set_rollout_resources_available, True)
                    )
                    self.logger.info(
                        f"[Step {train_step}] start to generate rollout experience for train step {train_step} "
                        f"with model step {model_step}"
                    )
                    will_evaluate = self._is_eval_step(train_step)
                    is_final_rollout = (
                        not self._debug_rollout
                        and train_step == self._total_train_steps
                        and not will_evaluate
                        and self._rollout_config.cross_weight_update_rollout is not None
                    )
                    try:
                        with timer("produce_batch", step_timer_dict):
                            produce_result: ProduceBatchResult = await self.agent_loop_manager.produce_batch(
                                self.train_batch_size,
                                train_step=train_step,
                                model_step=model_step,
                                abort_on_pause=is_final_rollout,
                            )
                    finally:
                        await await_owned_operation(
                            asyncio.to_thread(self.rl_health_manager.set_rollout_resources_available, False)
                        )
                    log_memory_event(tag="rl_trainer", marker=f"take_train_batch_done train_step={train_step}")

                    if XTUNER_DETERMINISTIC:
                        produce_result.rollout_states = sort_rollout_state_for_deterministic(
                            produce_result.rollout_states
                        )
                    train_batch = produce_result.rollout_states
                    assert train_batch, (
                        "RLColocateTrainer expects agent_loop_manager.produce_batch() to return non-empty rollout_states."
                    )

                    if not self._debug_rollout:
                        train_log_info = await self._train_one_batch(
                            train_batch,
                            train_step,
                            step_timer_dict,
                            offload_rollout_before_train=True,
                            resume_train_nccl_before_train=True,
                            raw_rewards_sum=produce_result.raw_rewards_sum,
                            raw_rewards_count=produce_result.raw_rewards_count,
                            produce_result=produce_result,
                        )
                    else:
                        await await_owned_operation(
                            asyncio.to_thread(self._save_debug_rollout_batch, train_batch, train_step)
                        )
                        train_log_info = {}

                    if not self._debug_rollout:
                        weights_synced = await self._sync_weights_and_save(train_step, step_timer_dict)
                        if weights_synced:
                            model_step = train_step

                        eval_log_info = {}
                        if weights_synced and will_evaluate:
                            with timer("evaluation", step_timer_dict):
                                eval_log_info.update(await self._run_evaluation(train_step))
                    else:
                        eval_log_info = {}

                self._log_step(train_step, step_timer_dict, produce_result, train_log_info, eval_log_info)
                self._cur_step = train_step
        finally:
            original_error = sys.exc_info()[0] is not None
            cleanup_error: BaseException | None = None
            try:
                if manager is not None:
                    await self._abort_rollout_for_close()
                    await await_owned_operation(manager.close())
            except (Exception, asyncio.CancelledError) as exc:
                cleanup_error = exc
                self.logger.exception("Agent cleanup failed; original training error is preserved")
            finally:
                self.rl_health_manager.stop()
            if cleanup_error is not None and not original_error:
                raise cleanup_error

    def _get_colocate_rollout_model_step(self, train_step: int) -> int:
        previous_step = train_step - 1
        return previous_step - (previous_step % self._sync_weights_interval)

    async def _initialize_rollout(self, checkpoint_path: Path | str | None) -> int:
        # The first window serves the last fully synced version; a resumed run starts from its restored step.
        model_step = self._get_colocate_rollout_model_step(self._cur_step + 1)
        if self._rollout_config.cross_weight_update_rollout is None:
            if checkpoint_path is not None:
                await self._resume_agent_loop_manager(checkpoint_path)
            if self._rollout_config.skip_load_weights:
                await await_owned_operation(asyncio.to_thread(self._sync_weights_from_train_workers))
            return model_step

        # Turn mode: admission is born closed, so the restored weights and version are published before any group.
        await self.rollout_controller.pause_generation.remote()
        if checkpoint_path is not None:
            restored_step = await self._resume_agent_loop_manager(checkpoint_path)
            if restored_step != self._cur_step:
                raise ValueError("Restored manager model_step disagrees with train state")
        if checkpoint_path is not None or self._rollout_config.skip_load_weights:
            policy_version = model_step if self._is_suspend_partial_rollout() else None
            await await_owned_operation(asyncio.to_thread(self._sync_weights_from_train_workers, policy_version))
        await self.rollout_controller.continue_generation.remote(model_step=model_step)
        return model_step

    async def _sync_weights_and_save(self, train_step: int, step_timer_dict: dict) -> bool:
        """保存后切回共卡 rollout 资源。"""
        should_sync_weights = train_step % self._sync_weights_interval == 0
        will_evaluate = self._is_eval_step(train_step)
        needs_rollout_ready = train_step < self._total_train_steps or will_evaluate
        with timer("save_ckpt", step_timer_dict):
            await await_owned_operation(asyncio.to_thread(self.train_controller.offload, "optimizer"))
            await self._maybe_save_checkpoint(train_step)
            await await_owned_operation(asyncio.to_thread(self._maybe_save_hf, train_step))

        if not needs_rollout_ready:
            with timer("final_offload", step_timer_dict):
                await await_owned_operation(asyncio.to_thread(self.train_controller.offload, "model"))
            self.logger.info("Final train step reached without scheduled evaluation; skip rollout worker onload.")
            return False

        def switch_rollout() -> None:
            timer_name = "sync_weight" if should_sync_weights else "switch_to_rollout"
            with timer(timer_name, step_timer_dict):
                if should_sync_weights:
                    with self.rl_health_manager.weight_update_guard():
                        bind_train_rollout(
                            train_controller=self.train_controller,
                            rollout_controller=self.rollout_controller,
                            rollout_config=self._rollout_config,
                        )
                        if self._rollout_config.weight_transport_type == "checkpoint_engine":
                            self.train_controller.weight_update(need_register=True, need_update=False)
                            self.train_controller.offload(target="model")
                            ray.get(
                                self.rollout_controller.onload_weights.remote(),
                                timeout=RL_TRAINER_RAY_GET_TIMEOUT,
                            )
                            self.train_controller.weight_update(need_register=False, need_update=True)
                        else:
                            ray.get(
                                self.rollout_controller.onload_weights.remote(),
                                timeout=RL_TRAINER_RAY_GET_TIMEOUT,
                            )
                            self.train_controller.weight_update()
                            self.train_controller.offload(target="model")
                        self.logger.info("Rollout workers update weights successfully in colocate mode")

                    suspend_train_nccl = (
                        os.getenv(
                            "XTUNER_SUSPEND_TRAIN_NCCL_AFTER_SYNC",
                            os.getenv("XTUNER_DESTROY_TRAIN_NCCL_AFTER_SYNC", "0"),
                        )
                        == "1"
                    )
                    already_suspended = getattr(self, "_train_nccl_suspended", False)
                    if suspend_train_nccl and not already_suspended:
                        with timer("suspend_train_nccl", step_timer_dict):
                            self.train_controller.suspend_train_nccl_process_groups()
                        self._train_nccl_suspended = True
                else:
                    self.train_controller.offload(target="model")
                    ray.get(self.rollout_controller.onload_weights.remote(), timeout=RL_TRAINER_RAY_GET_TIMEOUT)
                if self._is_suspend_partial_rollout():
                    self._onload_rollout_kvcache(policy_version=train_step)
                else:
                    self._onload_rollout_kvcache()

        await await_owned_operation(asyncio.to_thread(switch_rollout))
        return should_sync_weights


class RLDisaggregatedTrainer(BaseRLTrainer):
    _META_PATH = ".xtuner_rl_disaggregated_trainer"
    agent_loop_manager: DisaggAgentLoopManager

    def __init__(self, cfg: RLDisaggregatedTrainerConfig):
        self._init_common(cfg, meta_path=self._META_PATH, logger_tag="RLDisaggTrainer")
        self._num_workers = float(cfg.train_resources.num_workers)
        self._rollout_num_workers = float(cfg.rollout_resources.num_workers)

        self._train_pg, self._rollout_pg = self._build_disaggregated_placement_groups(
            train_resources=cfg.train_resources,
            rollout_resources=cfg.rollout_resources,
        )
        self._cpu_resource_manager = CPUResourceManager(
            [pg for pg in (self._train_pg, self._rollout_pg) if pg is not None]
        )
        self._cpu_resource_manager.log_initial_snapshot()
        set_cpu_resource_manager(self._cpu_resource_manager)
        if not self._debug_rollout:
            self.train_controller = self._train_worker_cfg.build(
                self._train_pg, advantage_estimator=self._advantage_estimator, distillation=self._distillation
            )
        if self._debug_train:
            assert self._debug_rollout_dir is not None
            self.tokenizer = AutoTokenizer.from_pretrained(cfg.tokenizer_path, trust_remote_code=True)
            self._debug_train_files = self._list_debug_rollout_files(self._debug_rollout_dir)
            if cfg.total_train_steps is None:
                self._total_train_steps = max(self._debug_train_files)
            return
        if self._debug_rollout:
            self._rollout_config.skip_load_weights = False
        self.rollout_controller = self._rollout_config.build(self._rollout_pg)

        if self._rollout_config.weight_transport_type != "nccl":
            self.logger.warning(
                "Currently, disaggregated mode only support nccl as weight update transport. It will use NCCL for weight transport."
            )
            self._rollout_config.weight_transport_type = "nccl"
        replay_buffer = cfg.replay_buffer_config.build()
        self._build_agent_loop_components(cfg, replay_buffer)
        # 非共卡 producer 不允许早停，否则 consumer 可能永久等不到 batch。
        for task_runner in self.agent_loop_manager.task_runners:
            if task_runner.produce_strategy.should_continue_fn is not default_should_continue_fn:
                raise ValueError(
                    "In disaggregated mode, should_continue_fn must be default, "
                    "because it does not allow early stopping in production."
                )

        if self._debug_rollout:
            return

        bind_train_rollout(
            train_controller=self.train_controller,
            rollout_controller=self.rollout_controller,
            rollout_config=self._rollout_config,
        )
        if self._load_checkpoint_cfg.checkpoint_path is not None:
            self._resume_train_controller_and_state(self._load_checkpoint_cfg.checkpoint_path)

        self._cpu_resource_manager.log_registered_summary()

    def _build_disaggregated_placement_groups(
        self,
        train_resources: AcceleratorResourcesConfig,
        rollout_resources: AcceleratorResourcesConfig,
    ):
        pg_name_prefix = f"xtuner_rl_disagg_{self.exp_dir.name}"
        train_pg_name = f"{pg_name_prefix}_train"
        rollout_pg_name = f"{pg_name_prefix}_rollout"

        train_pg = (
            None
            if self._debug_rollout
            else AutoAcceleratorWorkers.build_placement_group(train_resources, name=train_pg_name)
        )
        rollout_pg = (
            None
            if self._debug_train
            else AutoAcceleratorWorkers.build_placement_group(rollout_resources, name=rollout_pg_name)
        )
        if train_pg is not None and rollout_pg is not None and train_pg.id == rollout_pg.id:
            raise RuntimeError(
                "RLDisaggregatedTrainer requires distinct placement groups for train and rollout, "
                f"but both resolved to the same placement group id={train_pg.id}. "
                "Please check placement-group naming and stale Ray cluster state."
            )

        self.logger.info(
            "Created disaggregated placement groups: "
            f"train={train_pg_name}(id={getattr(train_pg, 'id', None)}), "
            f"rollout={rollout_pg_name}(id={getattr(rollout_pg, 'id', None)})"
        )
        return train_pg, rollout_pg

    async def _initialize_rollout(self, checkpoint_path: Path | str | None) -> None:
        # 原训练 actor/state 已恢复；新建和恢复运行均先关闭 gate，尚无 producer。
        model_step = 0
        if checkpoint_path is not None:
            model_step = await self._resume_agent_loop_manager(checkpoint_path)
            if model_step != self._cur_step:
                raise ValueError("Restored manager model_step disagrees with train state")
        if self._rollout_config.cross_weight_update_rollout is not None:
            await self.agent_loop_manager.pause_produce()
        if checkpoint_path is not None or self._rollout_config.skip_load_weights:
            # Empty-init engines can retain GPU allocations while marked asleep.
            # Use the same offload/allocate/receive/warmup lifecycle as online sync;
            # NCCL transfer alone does not clear the engine's weights sleep tag.
            await self.rollout_controller.offload.remote()
            await self.rollout_controller.onload_weights.remote()
            await await_owned_operation(asyncio.to_thread(self.weight_update))
            # Empty-init workers need KV cache allocation and warmup before inference.
            await self.rollout_controller.onload_kvcache.remote()
        if self._rollout_config.cross_weight_update_rollout is not None or checkpoint_path is not None:
            # A new cross-weight-update rollout run must publish version zero before any group is admitted.
            await self.agent_loop_manager.continue_produce(model_step=model_step)

    def fit(self):
        # 对外同步 fit；内部用 async loop 组织 producer/consumer。
        try:
            run_with_signals(self._fit_and_shutdown_rollout())
        finally:
            self._exp_tracker.close()
            close_trace()

    async def _get_batch_or_raise_producer_failure(
        self,
        producer_task: asyncio.Task,
        *,
        batch_size: int,
        train_step: int,
    ) -> ProduceBatchResult:
        # consumer 等 batch 时同步观察后台 producer；producer 异常立即终止训练。
        get_batch_task = create_task(
            self.agent_loop_manager.get_batch(batch_size, train_step=train_step),
            done_callbacks=[],
        )
        done, _ = await asyncio.wait(
            {get_batch_task, producer_task},
            return_when=asyncio.FIRST_COMPLETED,
        )
        if producer_task in done:
            if not get_batch_task.done():
                get_batch_task.cancel()
                await asyncio.gather(get_batch_task, return_exceptions=True)
            if producer_task.cancelled():
                raise asyncio.CancelledError
            if producer_task.exception() is not None:
                producer_task.result()
            raise RuntimeError("Disaggregated background producer exited before training finished.")

        return get_batch_task.result()

    async def _fit(self):
        self.logger.info("Start RL disaggregated training")
        if self._debug_train:
            await self._fit_debug_train()
            # Diagnostic actor/optimizer checkpoint; full manager/replay checkpoint uses the online save path.
            await await_owned_operation(
                asyncio.to_thread(self.train_controller.save, str(self.exp_dir / "debug-train-dcp"), False)
            )
            return
        manager: DisaggAgentLoopManager | None = None
        producer_task: asyncio.Task | None = None
        try:
            manager = self.agent_loop_manager
            if self._cur_step >= self._total_train_steps:
                self.logger.info(f"Train steps {self._total_train_steps} reached, stop training")
                return

            await self._initialize_rollout(self._load_checkpoint_cfg.checkpoint_path)
            await self.rollout_controller.validate_registered_workers_to_proxy.remote()  # type: ignore[attr-defined]

            if self._enable_initial_evaluate:
                await self._run_initial_evaluate()
                # 初始 eval 会暂停 rollout generation；启动后台 producer 前先恢复。
                await manager.continue_produce(model_step=self._cur_step)

            self._benchmark_start_time_s = time.perf_counter()
            self._benchmark_training_samples = 0
            self._benchmark_training_tokens = 0

            # 后台 producer 写 buffer，前台 trainer 取 batch。
            producer_task = create_task(
                manager.produce_loop(
                    batch_size=self.train_batch_size,
                ),
                done_callbacks=[],
            )
            # train_step 表示“下一步待完成训练”；空 expired 不算完成，所以必须用 while 支持重试同一步。
            train_step = self._cur_step + 1
            while train_step <= self._total_train_steps:
                self.logger.info(f"Train step {train_step}/{self._total_train_steps} start")
                step_timer_dict: dict[str, float] = {}
                train_log_info = {}
                eval_log_info = {}
                with timer("step", step_timer_dict):
                    with timer("get_batch", step_timer_dict):
                        produce_result = await self._get_batch_or_raise_producer_failure(
                            producer_task,
                            batch_size=self.train_batch_size,
                            train_step=train_step,
                        )
                    if produce_result.rollout_states:
                        log_memory_event(tag="rl_trainer", marker=f"take_train_batch_done train_step={train_step}")
                    if XTUNER_DETERMINISTIC:
                        produce_result.rollout_states = sort_rollout_state_for_deterministic(
                            produce_result.rollout_states
                        )

                    train_batch = produce_result.rollout_states
                    # 空 expired 只触发同步；非空 expired 仍需训练。
                    empty_expired_batch = produce_result.status == ProduceBatchStatus.EXPIRED_BATCH and not train_batch
                    if empty_expired_batch:
                        sync_model_step = train_step - 1
                        self.logger.info(
                            "Skip train step because rollout model is expired and a newer model already exists; "
                            f"sync completed model_step={sync_model_step} first."
                        )
                    else:
                        assert train_batch, (
                            "RLDisaggregatedTrainer expects get_batch() to return non-empty rollout_states "
                            "unless status is empty EXPIRED_BATCH."
                        )
                        if self._debug_rollout:
                            await await_owned_operation(
                                asyncio.to_thread(self._save_debug_rollout_batch, train_batch, train_step)
                            )
                            self._release_train_batch_resources(train_batch)
                            train_log_info = {}
                        else:
                            train_log_info = await self._train_one_batch(
                                train_batch,
                                train_step,
                                step_timer_dict,
                                raw_rewards_sum=produce_result.raw_rewards_sum,
                                raw_rewards_count=produce_result.raw_rewards_count,
                                produce_result=produce_result,
                            )
                        sync_model_step = train_step

                    # 保存、同步、评测、恢复 producer 都以已完成 model_step 为口径。
                    need_sync = (
                        empty_expired_batch
                        or produce_result.status == ProduceBatchStatus.EXPIRED_BATCH
                        or sync_model_step % self._sync_weights_interval == 0
                        or sync_model_step == self._total_train_steps
                    )

                    will_evaluate = self._is_eval_step(sync_model_step)
                    skip_final_rollout_sync = (
                        not empty_expired_batch
                        and sync_model_step == self._total_train_steps
                        and not will_evaluate
                        and self._rollout_config.cross_weight_update_rollout is not None
                    )

                    if need_sync and not self._debug_rollout:
                        if skip_final_rollout_sync:
                            # Final train step without scheduled evaluation: skip draining in-flight
                            # requests, weight transfer, and continue_produce; finally will abort and close.
                            # Stop the background producer first so it cannot mutate sampler/replay_buffer
                            # while the checkpoint reads them.
                            manager.shutdown()
                            with timer("save_ckpt", step_timer_dict):
                                await self._maybe_save_checkpoint(sync_model_step)
                                await await_owned_operation(asyncio.to_thread(self._maybe_save_hf, sync_model_step))
                        else:
                            # 停止补采并安全暂停 LLM；live Agent 可继续工具/评分，checkpoint 不保存其进行中状态。
                            with timer("pause_produce", step_timer_dict):
                                await manager.pause_produce()

                            await self._sync_weights_and_save(sync_model_step, step_timer_dict)

                            if will_evaluate:
                                # eval 在恢复 producer 前执行，避免资源抢占。
                                with timer("evaluation", step_timer_dict):
                                    eval_log_info.update(await self._run_evaluation(sync_model_step))

                            await manager.continue_produce(model_step=sync_model_step)

                if empty_expired_batch:
                    # 空 expired 不推进训练步。
                    continue
                self._log_step(train_step, step_timer_dict, produce_result, train_log_info, eval_log_info)
                self._cur_step = train_step
                train_step = self._cur_step + 1
        finally:
            original_error = sys.exc_info()[0] is not None
            cleanup_error: BaseException | None = None

            async def close() -> None:
                if manager is not None:
                    manager.shutdown()
                await self._abort_rollout_for_close()
                outcome: tuple[Any, ...] = ()
                if producer_task is not None:
                    # Let the parked producer observe the finish event before forcing cancellation.
                    await asyncio.sleep(0)
                    if not producer_task.done():
                        producer_task.cancel()
                    outcome = await asyncio.gather(producer_task, return_exceptions=True)
                if manager is not None:
                    await manager.close()
                for result in outcome:
                    if isinstance(result, BaseException) and not isinstance(result, asyncio.CancelledError):
                        raise result

            try:
                await await_owned_operation(close())
            except (Exception, asyncio.CancelledError) as exc:
                cleanup_error = exc
                self.logger.exception("Producer/Agent cleanup failed; original error is preserved")
            if cleanup_error is not None and not original_error:
                raise cleanup_error

    async def _sync_weights_and_save(self, model_step: int, step_timer_dict: dict):
        # 补采已暂停，live Agent 仍可交付；保存不保证数据严格恢复，保持 save -> bind -> update 顺序。
        with timer("save_ckpt", step_timer_dict):
            await self._maybe_save_checkpoint(model_step)
            await await_owned_operation(asyncio.to_thread(self._maybe_save_hf, model_step))

        def transfer() -> None:
            # 同步 Ray/get 和资源切换留在一个线程；保持 offload → onload weights → bind → update → KV 顺序。
            with timer("sync_weight", step_timer_dict):
                # 1) 清 KV + 释放旧权重（sleep level=2 -> meta）
                ray.get(
                    self.rollout_controller.offload.remote(),
                    timeout=RL_TRAINER_RAY_GET_TIMEOUT,
                )
                # 2) 只 wakeup weights（empty_init），此时不要 onload_kvcache/warmup
                ray.get(
                    self.rollout_controller.onload_weights.remote(),
                    timeout=RL_TRAINER_RAY_GET_TIMEOUT,
                )
                bind_train_rollout(
                    train_controller=self.train_controller,
                    rollout_controller=self.rollout_controller,
                    rollout_config=self._rollout_config,
                )
                # 3) 先把权重更新完（含 finished=True finalize）
                self.weight_update()
                # 4) 最后再 onload_kvcache（这里才会 warmup）
                ray.get(
                    self.rollout_controller.onload_kvcache.remote(),
                    timeout=RL_TRAINER_RAY_GET_TIMEOUT,
                )

        await await_owned_operation(asyncio.to_thread(transfer))

    def weight_update(self):
        # rollout 恢复由 AgentLoopManager 控制。
        self.train_controller.weight_update()
        self.logger.info("Rollout workers update weights successfully in disaggregated mode")
