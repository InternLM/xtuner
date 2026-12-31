import contextlib
import gc
import inspect
import json
import math
import os
import pickle
import sys
import threading
import time
from collections.abc import Mapping
from concurrent.futures import Future, wait
from contextlib import contextmanager
from datetime import datetime, timedelta
from pathlib import Path
from shutil import rmtree
from typing import (
    Annotated,
    Any,
    Callable,
    Literal,
    Protocol,
    Sequence,
    Sized,
    cast,
    overload,
    runtime_checkable,
)

import torch
import torch.distributed as dist
import torch.nn as nn
from cyclopts import Parameter
from mmengine import load
from mmengine.dist import get_rank, get_world_size
from mmengine.runner import set_random_seed
from pydantic import BaseModel, ConfigDict, field_serializer, field_validator, model_serializer, model_validator
from torch.distributed import init_process_group
from torch.optim.lr_scheduler import LambdaLR, LinearLR, SequentialLR
from typing_extensions import NotRequired, Self, TypedDict

from transformers import AutoTokenizer, PreTrainedTokenizer, PreTrainedTokenizerFast
from xtuner.v1._writer import get_writer
from xtuner.v1.config import FSDPConfig, LRConfig, OptimConfig
from xtuner.v1.data_proto.sequence_context import SequenceContext
from xtuner.v1.datasets.config import BaseDataloaderConfig, DataloaderConfig, DatasetConfigList
from xtuner.v1.engine import TrainEngine
from xtuner.v1.engine.train_engine import TrainStepInfo
from xtuner.v1.loss import CELossConfig
from xtuner.v1.model.core.backbone import MoEConfig
from xtuner.v1.model.core.base import ModelItem, XTunerBaseModelConfig
from xtuner.v1.patch import (
    patch_dcp_async_daemon_port,
    patch_dcp_save_state_dict,
    patch_dcp_save_with_cache_storage,
    patch_default_save_plan,
)
from xtuner.v1.profiler import profiling_memory, profiling_time
from xtuner.v1.profiler.prober import ProberList
from xtuner.v1.profiler.prober_utils import setup_prober_list
from xtuner.v1.utils import (
    XTUNER_DETERMINISTIC,
    ParallelConfigException,
    StrEnum,
    get_logger,
    is_hf_model_path,
    log_format,
    log_rank0,
    profile_time_and_memory,
    record_git_info,
    set_deterministic,
)
from xtuner.v1.utils.async_save_monitor import AsyncSaveMonitor, AsyncSaveWatchItem
from xtuner.v1.utils.check_health import check_health
from xtuner.v1.utils.device import get_device, get_device_memory_stats, get_torch_device_module
from xtuner.v1.utils.dist_utils import get_device_mesh
from xtuner.v1.utils.internal_metrics import (
    InternalMetrics,
    InternalMetricsConfig,
    InternalMetricsRecorder,
    flatten_internal_metrics_for_logs,
)
from xtuner.v1.utils.numa_affinity import try_bind_numa

from .empty_cache import EmptyCacheConfig
from .sp_batch_broadcast import broadcast_batch, broadcast_control, mirror_base_seed_draw
from .toy_tokenizer import UTF8ByteTokenizer


# TODO: Move DEVICE to `xtuner.utils.device`
DEVICE = get_device()
DEVICE_MODULE = get_torch_device_module()


logger = get_logger()


class GitInfo(TypedDict):
    commit: str | None
    staged: str
    unstaged: str


class ExpHistory(TypedDict):
    begin: int
    timestamp: str
    git_info: GitInfo
    end: NotRequired[int]
    comment: NotRequired[str]


class PerformanceStatistics(TypedDict):
    local_step_consumed_tokens: int
    local_step_seqlen_tokens: int
    local_step_consumed_img_tokens: int | None
    local_total_consumed_tokens: int
    approximate_total_consumed_tokens: int
    tgs: float
    seqlen_tgs: float
    exp_tgs: float
    eta_seconds: float
    eta_hms: str
    e2e_train_time: float


def estimate_eta_seconds(
    *, remaining_steps: int, step_time: float, sp_size: int, avg_tokens_per_step: float, tgs: float
) -> float:
    """Estimate remaining training time using the most recent step.

    Args:
        remaining_steps (int): Steps left after the current update.
        step_time (float): Seconds spent on the current update.
        sp_size (int): Number of ranks sharing one sequence.
        avg_tokens_per_step (float): Estimated mean token count per rank per step.
        tgs (float): Current non-padding tokens per second on this rank.

    Returns:
        float: Estimated seconds until the final update.
    """
    # SP ranks share updates, but one rank can receive only padding and report zero local throughput.
    if sp_size > 1:
        return remaining_steps * step_time
    return remaining_steps * avg_tokens_per_step / max(tgs, 1)


class ExpInfo(BaseModel):
    model_config = ConfigDict(extra="forbid")
    history: list[ExpHistory]
    exp_dir: str
    hf_checkpoint_list: list[str] = []
    checkpoint_list: list[str] = []
    snap_checkpoint_list: list[str] = []
    cur_step: int = 0
    cur_epoch: int = 0
    consumed_tokens: int = 0
    consumed_samples: int = 0

    @property
    def latest_checkpoint(self) -> str | None:
        # compare checkpoint_list and snap_checkpoint_list, return the latest checkpoint
        latest_ckp = None
        if self.checkpoint_list:
            latest_ckp = self.checkpoint_list[-1]
        if self.snap_checkpoint_list:
            snap_ckp = self.snap_checkpoint_list[-1]
            latest_ckp = self._get_latest_checkpoint(latest_ckp, snap_ckp)
        return latest_ckp

    def _get_latest_checkpoint(self, ckp1: str | None, ckp2: str | None) -> str | None:
        if ckp1 is None:
            return ckp2
        if ckp2 is None:
            return ckp1
        # compare the timestamp of ckp1 and ckp2, return the latest one
        # ckp path is like: checkpoints/epoch-1-step-20 or checkpoints/snapshot-epoch-3-step-50
        step1 = int(ckp1.split("-")[-1])
        step2 = int(ckp2.split("-")[-1])
        return ckp1 if step1 > step2 else ckp2


class XTunerMeta(BaseModel):
    model_config = ConfigDict(extra="forbid")
    exps: list[ExpInfo]

    @property
    def latest_checkpoint(self) -> str | None:
        for exp in self.exps:
            if exp.latest_checkpoint is not None:
                return exp.latest_checkpoint
        return None

    @property
    def latest_hf_checkpoint(self) -> str | None:
        for exp in self.exps:
            if exp.hf_checkpoint_list:
                return exp.hf_checkpoint_list[-1]
        return None

    @property
    def latest_exp(self) -> ExpInfo:
        return self.exps[-1]

    def get_exp_by_checkpoint(self, checkpoint: str) -> ExpInfo | None:
        for exp in self.exps:
            for cp in exp.checkpoint_list:
                if cp == checkpoint:
                    return exp
        return None

    @classmethod
    def build(cls, work_dir: Path, meta_filename: str, resume: bool) -> "XTunerMeta":
        """Create or load meta from work_dir and optionally start a new exp or
        resume.

        Single-process helper (e.g. for rl_trainer). For distributed training use the trainer's _init_xtuner_meta.
        """
        if not work_dir.exists():
            work_dir.mkdir(parents=True, exist_ok=True)

        meta_path = work_dir / meta_filename
        if not meta_path.exists():
            meta = cls(exps=[])
            with open(meta_path, "w") as f:
                f.write(meta.model_dump_json(indent=2))

        meta = cast(XTunerMeta, cls.model_validate(load(meta_path, file_format="json")))
        resume = resume and bool(meta.exps)

        if resume and meta.exps:
            latest_exp = meta.exps[-1]
            latest_exp_history = latest_exp.history[-1]
            begin = cast(int, latest_exp_history.get("end") or latest_exp_history["begin"])
            exp_dir = Path(latest_exp.exp_dir)
            git_dir = exp_dir / f"git-info-begin-{begin}"
            if not git_dir.exists():
                git_dir.mkdir(parents=True, exist_ok=True)
            staged_path, unstaged_path = git_dir / "staged.diff", git_dir / "unstaged.diff"
            commit = record_git_info(staged_path, unstaged_path)
            git_info = GitInfo(
                commit=commit,
                staged=str(staged_path),
                unstaged=str(unstaged_path),
            )
            timestamp = datetime.now().strftime("%Y%m%d%H%M%S")
            new_exp_history = ExpHistory(
                begin=begin,
                timestamp=timestamp,
                git_info=git_info,
            )
            latest_exp.history.append(new_exp_history)
        else:
            timestamp = datetime.now().strftime("%Y%m%d%H%M%S")
            exp_dir = work_dir / timestamp
            git_dir = Path(f"{exp_dir}/git-info-begin-0")
            if not git_dir.exists():
                git_dir.mkdir(parents=True, exist_ok=True)
            staged_path, unstaged_path = git_dir / "staged.diff", git_dir / "unstaged.diff"
            commit = record_git_info(staged_path, unstaged_path)
            git_info = GitInfo(
                commit=commit,
                staged=str(staged_path),
                unstaged=str(unstaged_path),
            )
            new_history = ExpHistory(
                begin=0,
                timestamp=timestamp,
                git_info=git_info,
            )
            new_exp = ExpInfo(history=[new_history], exp_dir=str(exp_dir))
            meta.exps.append(new_exp)
        return meta


class ResumeConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    resume_from: str | Path | None = None
    auto_resume: bool = False
    load_optimizer_states: bool = True
    load_optimizer_args: bool = True
    load_dataset: bool = True
    load_scheduler: bool = True


@runtime_checkable
class CheckpointHookBase(Protocol):
    def __call__(
        self,
        checkpoint: Path,
        step: int,
        epoch: int | None,
        total_step: int,
        total_epoch: int | None,
    ) -> None: ...


@runtime_checkable
class CheckpointHook(CheckpointHookBase, Protocol):
    def connect_trainer(self, trainer: "Trainer"): ...


@runtime_checkable
class TrainStepHookBase(Protocol):
    def __call__(
        self,
        train_step_info: TrainStepInfo,
        step: int,
        epoch: int | None,
        total_step: int,
        total_epoch: int | None,
    ) -> None: ...


@runtime_checkable
class TrainStepHook(TrainStepHookBase, Protocol):
    def connect_trainer(self, trainer: "Trainer"): ...


TrainStepHookProtocol = TrainStepHookBase | TrainStepHook
CheckpointHookProtocol = CheckpointHookBase | CheckpointHook
HookProtocol = TrainStepHookProtocol | CheckpointHookProtocol


class HookStage(StrEnum):
    AFTER_SAVE_DCP = "after_save_dcp"
    AFTER_SAVE_HF = "after_save_hf"
    AFTER_SAVE_SNAPSHOT = "after_save_snapshot"
    AFTER_TRAIN_STEP = "after_train_step"


class HooksConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", arbitrary_types_allowed=True)
    after_save_dcp: list[CheckpointHookProtocol] | CheckpointHookProtocol | None = None
    after_save_hf: list[CheckpointHookProtocol] | CheckpointHookProtocol | None = None
    after_save_snapshot: list[CheckpointHookProtocol] | CheckpointHookProtocol | None = None
    after_train_step: list[TrainStepHookBase] | TrainStepHookBase | None = None

    @field_validator("after_train_step", "after_save_dcp", "after_save_hf", "after_save_snapshot", mode="after")
    @classmethod
    def _validate_hooks(
        cls,
        value: list[HookProtocol] | HookProtocol | None,
    ) -> list[Callable] | None:
        if value is None:
            return None
        if not isinstance(value, list):
            value = [value]
        return value

    def _get_hook_name(self, hook: HookProtocol) -> str:
        if inspect.isfunction(hook):
            return hook.__name__
        else:
            return hook.__class__.__name__

    @model_serializer
    def serialize_hooks(self) -> dict[str, list[str] | None]:
        def serialize_hook_list(hook_list: Sequence[HookProtocol]) -> list[str]:
            return [self._get_hook_name(hook) for hook in hook_list]

        return {
            "after_save_dcp": serialize_hook_list(self.get_hooks(HookStage.AFTER_SAVE_DCP)),
            "after_save_hf": serialize_hook_list(self.get_hooks(HookStage.AFTER_SAVE_HF)),
            "after_save_snapshot": serialize_hook_list(self.get_hooks(HookStage.AFTER_SAVE_SNAPSHOT)),
            "after_train_step": serialize_hook_list(self.get_hooks(HookStage.AFTER_TRAIN_STEP)),
        }

    @overload
    def get_hooks(self, stage: Literal[HookStage.AFTER_TRAIN_STEP]) -> list[TrainStepHookProtocol]: ...

    @overload
    def get_hooks(
        self,
        stage: Literal[HookStage.AFTER_SAVE_DCP, HookStage.AFTER_SAVE_HF, HookStage.AFTER_SAVE_SNAPSHOT],
    ) -> list[CheckpointHookProtocol]: ...

    @overload
    def get_hooks(self, stage: HookStage) -> list[HookProtocol]: ...

    def get_hooks(
        self,
        stage: HookStage,
    ) -> list:
        hooks = getattr(self, stage)
        if hooks is None:
            return []
        if not isinstance(hooks, list):
            hooks = [hooks]
        return hooks

    def __getstate__(self):
        state = {}
        for k, v in self.__dict__.items():
            try:
                pickle.dumps(v)
            # Some <local> function could raise AttributeError
            except (pickle.PicklingError, AttributeError):
                state[k] = f"<unpicklable: {type(v)}>"
            else:
                state[k] = v
        return state

    def __setstate__(self, state):
        valid_state = {
            k: None if isinstance(v, str) and v.startswith("<unpicklable:") else v for k, v in state.items()
        }
        self.__dict__.update(valid_state)


class LoadCheckpointConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    checkpoint_path: str | Path | None = None
    load_optimizer_states: bool = True
    load_optimizer_args: bool = True
    load_dataset: bool = True
    load_scheduler: bool = True
    offload_optimizer_first_step: bool = False


class TrainerConfig(BaseModel):
    model_config = ConfigDict(
        title="Trainer config",
        extra="forbid",
        arbitrary_types_allowed=True,
        protected_namespaces=(),
    )
    model_cfg: XTunerBaseModelConfig
    load_from: str | Path | None = None
    tokenizer_path: str | Path | None = None
    dataset_cfg: Annotated[DatasetConfigList | None, Parameter(show_default=False)] = (
        None  # TODO: Removed in version 1.1.0
    )
    dataloader_cfg: BaseDataloaderConfig
    optim_cfg: OptimConfig
    lr_cfg: LRConfig
    loss_cfg: CELossConfig = CELossConfig()
    fsdp_cfg: FSDPConfig | None = None
    global_batch_size: int | None
    work_dir: Path | str | None = None
    log_dir: Path | str | None = None
    sp_size: int = 1
    total_step: int | None = None
    total_epoch: int | None = None
    resume_cfg: ResumeConfig | None = None  # TODO: Removed in version 1.1.0
    auto_resume: bool = False
    load_checkpoint_cfg: LoadCheckpointConfig = LoadCheckpointConfig()
    strict_load: bool = True
    checkpoint_interval: int | None = -1
    checkpoint_maxkeep: int | None = -1
    async_hf_export: bool = False
    skip_checkpoint_validation: bool = False  # Suggest enabled if fsdp_size is larger than 512
    patch_for_dcp_finish: bool = False
    async_checkpoint: bool = False
    snapshot_interval: int | None = None
    check_health_interval: int | None = None
    hf_interval: int | None = None
    hf_max_keep: int | None = None
    exp_tracker: Literal["tensorboard", "jsonl"] = "jsonl"
    profile_step: list[int] | int | None = None
    profile_time_step: list[int] | None = None
    profile_memory_step: list[int] | None = None
    profile_time: bool = True
    profile_memory: bool = False
    intra_layer_micro_batch: int = 1
    seed: int = 42
    dist_backend: str | None = None
    debug: bool = False
    debug_skip_save: bool = False
    prober_list: list[str] = []
    do_clip: bool = True
    grad_norm_dtype: torch.dtype = torch.float32
    hooks_config: HooksConfig = HooksConfig()
    internal_metrics_cfg: InternalMetricsConfig | None = None
    empty_cache_cfg: EmptyCacheConfig | None = None

    @model_validator(mode="after")
    def _convert_work_dir(self):
        if isinstance(self.work_dir, str):
            self.work_dir = Path(self.work_dir)
        elif self.work_dir is None:
            self.work_dir = Path.cwd()
        return self

    @field_serializer("grad_norm_dtype")
    def serialize_dtype(self, value: torch.dtype) -> str:
        return str(value)

    @field_validator("grad_norm_dtype", mode="before")
    @classmethod
    def deserialize_dtype(cls, value: str) -> torch.dtype:
        if "float32" in value:
            return torch.float32
        elif "float64" in value:
            return torch.float64
        else:
            raise ValueError(f"grad_norm_dtype {value} is not supported, must be 'float32' or 'float64'")


def write_resume_config_files(
    checkpoint_path: Path,
    *,
    trainer_cfg: TrainerConfig | None,
    model_cfg: XTunerBaseModelConfig | None,
) -> None:
    """Write ``trainer_config.json`` (+ pickle backup) or fallback
    ``model_config.json`` into a checkpoint dir."""
    checkpoint_path.mkdir(parents=True, exist_ok=True)
    if trainer_cfg is not None:
        config_path = checkpoint_path / "trainer_config.json"
        config_bin = checkpoint_path / "trainer_config.bin"
        with config_path.open("w", encoding="utf-8") as config_file:
            # serialize_as_any=True preserves concrete subclass fields of polymorphic model_cfg / sub-tower configs.
            config_file.write(trainer_cfg.model_dump_json(indent=2, serialize_as_any=True))
        with config_bin.open("wb") as config_bin_file:
            pickle.dump(trainer_cfg, config_bin_file)
    elif model_cfg is not None:
        model_config_path = checkpoint_path / "model_config.json"
        with model_config_path.open("w", encoding="utf-8") as model_config_file:
            model_config_file.write(model_cfg.model_dump_json(indent=2, serialize_as_any=True))


def validate_resume_model_config(
    resume_from: Path | str, model_cfg: XTunerBaseModelConfig | None
) -> Mapping[str, Any] | None:
    """Validate ``model_cfg`` against saved checkpoint config before any DCP
    I/O and return the saved mapping.

    Reads ``trainer_config.json['model_cfg']`` first, falling back to ``model_config.json``; when either side is
    missing, logs the legacy-checkpoint warning and returns ``None`` without side effects.
    """
    resume_from = Path(resume_from)
    saved_model_cfg: Any = None
    trainer_cfg_path = resume_from / "trainer_config.json"
    model_cfg_path = resume_from / "model_config.json"
    if trainer_cfg_path.is_file():
        with trainer_cfg_path.open("r", encoding="utf-8") as f:
            trainer_cfg_data = json.load(f)
        if isinstance(trainer_cfg_data, Mapping):
            saved_model_cfg = trainer_cfg_data.get("model_cfg")
    if saved_model_cfg is None and model_cfg_path.is_file():
        with model_cfg_path.open("r", encoding="utf-8") as f:
            saved_model_cfg = json.load(f)

    if isinstance(saved_model_cfg, Mapping) and model_cfg is not None:
        model_cfg.validate_resume_compatibility(saved_model_cfg)
        return saved_model_cfg
    log_rank0.warning(
        f"No saved model config found under {resume_from} "
        "(checked trainer_config.json and model_config.json); "
        "skipping resume model config compatibility check."
    )
    return None


class Trainer:
    """Trainer class for fine-tuning transformer models with FSDP support.

    This class provides a high-level interface for training transformer models
    with configurable distributed training, optimization, and checkpointing.
    It supports various training configurations including sequence parallelism,
    tensor parallelism, and data parallelism.

    Args:
        load_from (str | Path | None): Path to Huggingface model or saved trainer checkpoint.
        model_cfg (TransformerConfig | InternS1BaseConfig): Configuration for the transformer model architecture.
        optim_cfg (OptimConfig): Configuration for the optimizer.
        fsdp_cfg (FSDPConfig | None): Configuration for Fully Sharded Data Parallel (FSDP).
        dataset_cfg (DatasetConfigList): Configuration for training datasets.
        dataloader_cfg (DataloaderConfig): Configuration for the data loader.
        loss_cfg (CELossConfig | None): Config for the cross-entropy loss function.
        lr_cfg (LRConfig): Configuration for the learning rate scheduler.
        tokenizer_path (str | Path | None): Path to the tokenizer.
        global_batch_size (int | None): Global batch size for training.
        work_dir (Path | str | None): Directory for saving experiment outputs.
        log_dir (Path | str | None): Directory for log files.
        sp_size (int): Sequence parallel size.
        total_step (int | None): Total training steps.
        total_epoch (int | None): Number of training epochs.
        resume_cfg (ResumeConfig | None): Configuration for resuming training.
        auto_resume (bool): Whether to automatically resume training. Defaults to False.
        load_checkpoint_cfg (LoadCheckpointConfig): Configuration for loading checkpoints.
        strict_load (bool): Whether to strictly load model weights.
        checkpoint_interval (int | None): Interval for saving checkpoints.
        checkpoint_maxkeep (int | None): Maximum number of checkpoints to keep.
        patch_for_dcp_finish (bool): If True, skip returning finish_checkpoint result.
        hf_interval (int | None): Interval for saving Huggingface format checkpoints. ``None`` saves
            once at the end of training; ``0`` never.
        hf_max_keep (int | None): Maximum number of Huggingface checkpoints to keep.
        profile_step (list[int] | int | None): Step to perform profiling.
        profile_time_step (list[int] | None): Steps to profile time, defaults to ``profile_step``.
        profile_memory_step (list[int] | None): Steps to profile memory, defaults to ``profile_step``.
        profile_time (bool): Whether to profile training time.
        profile_memory (bool): Whether to profile memory usage.
        intra_layer_micro_batch (int): Intra-layer micro batch size.
        seed (int): Random seed for reproducibility.
        debug (bool): Whether to enable debug mode.
        backend (str): Backend for distributed training.
        empty_cache_cfg (EmptyCacheConfig | None): Optional end-of-step empty_cache policy.
    """

    _config: TrainerConfig | None
    _META_PATH = ".xtuner"
    _PROFILE_TIME_PATH = "profiling_time"
    _PROFILE_MEMORY_PATH = "profiling_memory"
    _EXP_TRACKING_PATH = "exp_tracking"
    _CHECKPOINT_DIR = "checkpoints"

    _SAVE_WEIGHTS_DIR = "weights"
    _SAVE_DATALOADER_DIR = "dataloader"
    _SAVE_SCHEDULER_DIR = "lr_scheduler"
    _SAVE_TRAIN_STATE_PATH = "train_state.json"
    _DEFAULT_LOG_DIR = "logs"

    def __init__(
        self,
        *,
        load_from: str | Path | None = None,  # Huggingface model path or saved trainer_path
        model_cfg: XTunerBaseModelConfig,
        optim_cfg: OptimConfig,
        fsdp_cfg: FSDPConfig | None = FSDPConfig(),
        dataset_cfg: DatasetConfigList | None = None,  # TODO: Removed in version 1.1.0
        dataloader_cfg: DataloaderConfig,
        loss_cfg: CELossConfig | None = CELossConfig(),
        lr_cfg: LRConfig,
        tokenizer_path: str | Path | None = None,
        global_batch_size: int | None,
        work_dir: Path | str | None = None,
        log_dir: Path | str | None = None,
        sp_size: int = 1,
        total_step: int | None = None,
        total_epoch: int | None = None,
        resume_cfg: ResumeConfig | None = ResumeConfig(),  # TODO: Removed in version 1.1.0
        auto_resume: bool = False,
        load_checkpoint_cfg: LoadCheckpointConfig = LoadCheckpointConfig(),
        strict_load: bool = True,
        checkpoint_interval: int | None = -1,
        checkpoint_maxkeep: int | None = -1,
        async_hf_export: bool = False,
        skip_checkpoint_validation: bool = False,  # Suggest enabled if fsdp_size is larger than 512
        patch_for_dcp_finish: bool = False,
        async_checkpoint: bool = False,
        snapshot_interval: int | None = None,
        check_health_interval: int | None = None,
        hf_interval: int | None = None,
        hf_max_keep: int | None = None,
        exp_tracker: Literal["tensorboard", "jsonl"] = "jsonl",
        profile_step: list[int] | int | None = None,
        profile_time_step: list[int] | None = None,
        profile_memory_step: list[int] | None = None,
        profile_time: bool = True,
        profile_memory: bool = False,
        intra_layer_micro_batch: int = 1,
        seed: int = 42,
        debug: bool = False,
        backend: str | None = None,
        debug_skip_save: bool = False,
        prober_list: list[str] = [],
        do_clip: bool = True,
        grad_norm_dtype: torch.dtype = torch.float32,
        trainer_cfg: TrainerConfig | None = None,
        hooks_config: HooksConfig = HooksConfig(),
        internal_metrics_cfg: InternalMetricsConfig | None = None,
        empty_cache_cfg: EmptyCacheConfig | None = None,
    ):
        self._do_clip = do_clip
        self._grad_norm_dtype = grad_norm_dtype
        self._dataloader_config = dataloader_cfg

        self._total_step = total_step
        self._total_epoch = total_epoch
        self._cur_epoch = 1
        self._cur_step = 0

        self._trainer_cfg = trainer_cfg
        self._model_cfg = model_cfg

        self._micro_batch_size: int | None = None
        if skip_checkpoint_validation:
            patch_default_save_plan()

        # Keep the DCP async checkpoint daemon port out of the kernel ephemeral range to
        # avoid the TCPStore EADDRINUSE race where get_free_port's port is grabbed by a
        # transient connection during the spawn window (more likely at large scale).
        # Only relevant to async (process) checkpointing, so gate it on async_checkpoint.
        if async_checkpoint:
            patch_dcp_async_daemon_port()

        if patch_for_dcp_finish:
            if torch.__version__.startswith("2.7."):
                patch_dcp_save_state_dict()
                patch_dcp_save_with_cache_storage()

        if isinstance(profile_step, int):
            profile_step = [profile_step]
        self._profile_step = profile_step
        # A memory snapshot usually belongs to an early step while the time trace belongs to a
        # steady-state step, so each profiler may override the shared `profile_step`.
        self._profile_time_step = profile_time_step if profile_time_step is not None else profile_step
        self._profile_memory_step = profile_memory_step if profile_memory_step is not None else profile_step
        self._profile_time = profile_time
        self._profile_memory = profile_memory
        self._load_from = Path(load_from) if isinstance(load_from, str) else load_from

        is_hf_path, error_info = is_hf_model_path(load_from) if load_from is not None else False, None
        self._load_from_hf = is_hf_path

        self._checkpoint_interval = checkpoint_interval
        self._checkpoint_maxkeep = checkpoint_maxkeep
        self._init_async_save_resources(async_hf_export=async_hf_export, async_checkpoint=async_checkpoint)
        self._snapshot_interval = snapshot_interval
        self._check_health_interval = check_health_interval
        self._hf_max_keep = hf_max_keep
        # A negative interval has every step for a multiple: it would export at each step.
        if hf_interval is not None and hf_interval < 0:
            raise ValueError(f"hf_interval must be None or not negative, got {hf_interval}")
        self._hf_interval = hf_interval or None  # 0: never

        if fsdp_cfg is None:
            fsdp_cfg = FSDPConfig()
        self._fsdp_config = fsdp_cfg
        self._optim_config = optim_cfg
        self._sp_size = sp_size
        self._debug = debug
        self._seed = seed

        # 日志变量前缀规则：
        # 空间上，当前rank的用 local_，默认 reduced 无前缀
        # 时间上，当前步用 step_, 累积用 total_
        # self._local_total_consumed_tokens 表示时间上累积到现在的当前rank的和，resume则只考虑resume步数到现在
        self._local_total_consumed_tokens = 0
        self._init_total_tokens = 0

        self._train_time = 0
        self._train_time_offset = 0

        self._init_dist(backend)
        if resume_cfg is None:
            resume_cfg = ResumeConfig()

        self._work_dir = self._resolve_work_dir(work_dir)
        self._auto_resume = auto_resume
        self._auto_resume = self._resolve_deprecated_resume_cfg(
            resume_cfg, self._auto_resume
        )  # TODO: Removed in version 1.1.0
        self._meta = self._init_xtuner_meta(self.work_dir, auto_resume=self._auto_resume)
        self._log_dir = self._resolve_log_dir(log_dir)  # depends on exp_dir(work_dir and meta)
        self.logger, log_dir = self._init_logger(self._log_dir)  # depends on log_dir and init_dist(get_rank)

        # After init logger
        log_rank0.warning("`resume_cfg` is deprecated, please use `auto_resume` and `load_checkpoint_cfg` instead")

        self._try_bind_numa()
        self._set_deterministic()
        self._set_random_seed(seed)
        self._setup_env()

        if tokenizer_path is not None:
            self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, trust_remote_code=True)
        else:
            self.tokenizer = UTF8ByteTokenizer()
            log_rank0.info(f"Using toy tokenizer: {self.tokenizer}!")

        self._load_checkpoint_cfg = self._resolve_load_checkpoint_cfg(self._auto_resume, load_checkpoint_cfg)

        self._exp_tracker = self._init_tracker(
            exp_tracker, self._log_dir / f"{self._EXP_TRACKING_PATH}/rank{self.rank}"
        )

        self.data_mesh = self._init_data_mesh(
            fsdp_cfg.tp_size,
            sp_size,
        )
        self.sp_mesh = self.data_mesh["sp"]

        if global_batch_size is None:
            global_batch_size = self.data_mesh["dp"].size() * intra_layer_micro_batch
        self._global_batch_size = global_batch_size

        self._resolve_model_loss_cfg(model_cfg, loss_cfg)

        if loss_cfg is None:
            loss_cfg = CELossConfig()

        self._resolve_config_conflicts(self.tokenizer, model_cfg, dataloader_cfg, fsdp_cfg)

        if dataset_cfg is not None:  # TODO: Removed in version 1.1.0
            log_rank0.warning("`dataset_cfg` is deprecated, please use `dataloader_cfg.dataset_config_list` instead")
            # For backward compatibility, reserve the dataset_cfg interface, remove it later
            if dataloader_cfg.dataset_config_list is not None:
                log_rank0.warning("Outside dataset_cfg will override inner dataset_config_list")
            dataloader_cfg.dataset_config_list = dataset_cfg

        # 仅 mapped DataLoader 开启去重且 SP>1 时改变供数方式；关闭开关或 SP1 保持原路径。
        # SP batch dedup: only the mapped DataloaderConfig carries the switch, and only
        # SP>1 re-routes data supply; SP1 or switch-off keeps the original single-copy path.
        # 当前实现仅支持并验证 TP=1；TP>1 保留现有拒绝分支，不推断其必然失效原因。
        # This implementation supports and has been validated with TP=1 only; reject TP>1.
        self._sp_media_dedup = (
            isinstance(dataloader_cfg, DataloaderConfig) and dataloader_cfg.sp_media_dedup and self.sp_mesh.size() > 1
        )
        if self._sp_media_dedup and self.data_mesh["tp"].size() != 1:
            raise ValueError("SP batch dedup currently requires TP=1")
        self._dataloader = dataloader_cfg.build(
            tokenizer=self.tokenizer,
            dp_mesh=self.data_mesh["dp"],
            global_batch_size=self.global_batch_size,
            micro_batch_size=self.micro_batch_size,
            seed=seed,
            total_step=total_step,
            # 仅该配置的 build 接受 sp_mesh；其他 DataLoader 配置保留原调用签名。
            # Only the mapped DataloaderConfig.build accepts sp_mesh (for the follower check
            # inside build); other dataloader config types keep their original signature.
            **({"sp_mesh": self.sp_mesh} if isinstance(dataloader_cfg, DataloaderConfig) else {}),
        )
        # streaming dataloader may override `total_step`, so we may move this check after `build_dataloader` later.
        assert total_epoch is not None or total_step is not None, "`total_epoch` or `total_step` should be set"
        assert total_epoch is None or total_step is None, (
            f"`total_epoch`: {total_epoch}, `total_step`: {total_step} should not be set at the same time"
        )

        # 按 epoch 训练时，follower 没有可求长度的 DataLoader，需同步 leader 长度计算总步数。
        # total_epoch mode: followers have no DataLoader, so len() exists only on the SP
        # leader. Broadcast the length inside each SP group and derive total_step locally,
        # otherwise the total_step property's Sized fallback would fail on dataloader=None.
        if self._sp_media_dedup and self._total_step is None:
            loader_len = broadcast_control(
                len(self._dataloader) if self._dataloader is not None else None, self.sp_mesh.get_group()
            )
            self._total_step = loader_len * cast(int, self._total_epoch)

        if isinstance(load_from, str):
            load_from = Path(load_from)

        self._can_save_hf = model_cfg.hf_config is not None or self._load_from_hf
        if not self._can_save_hf:
            assert_info = (
                f"`hf_interval`: {hf_interval}, `hf_max_keep`: {hf_max_keep} and "
                f"`async_hf_export`: {async_hf_export} "
                f"should be off (hf_interval None or 0, hf_max_keep None, async_hf_export False) when "
                f"`load_from` is not a Huggingface model path, "
            )
            if is_hf_path is False and error_info is not None:
                assert_info += f", HF path load error Info: {error_info}"
            assert not hf_interval and hf_max_keep is None and async_hf_export is False, assert_info

        self._engine = self.build_engine(
            model_path=load_from,
            model_config=model_cfg,
            optim_config=optim_cfg,
            fsdp_config=fsdp_cfg,
            load_checkpoint_path=self._load_checkpoint_cfg.checkpoint_path,
            strict=strict_load,
            intra_layer_micro_batch=intra_layer_micro_batch,
        )
        self._lr_cfg = lr_cfg
        self._lr_scheduler = self.build_lr_scheduler(lr_cfg, self.total_step)

        self.loss_cfg = loss_cfg

        if debug:
            self._register_debug_hook()

        if self._can_save_hf and hf_interval is None:
            self._hf_interval = self.total_step

        if debug_skip_save:
            self._hf_interval = None
            self._checkpoint_interval = None
            self._snapshot_interval = None

        self._offload_optimizer_first_step = False
        if self._load_checkpoint_cfg.checkpoint_path is not None:
            self._load_checkpoint()
            self._offload_optimizer_first_step = self._load_checkpoint_cfg.offload_optimizer_first_step
            if self._offload_optimizer_first_step:
                self._engine.put_optimizer_to_device("cpu")
                self.logger.info(
                    "[Checkpoint Resume] Optimizer states are temporarily offloaded "
                    "to CPU until the first optimizer step."
                )

            # Release DCP's temporary state and the allocator cache left by the
            # optimizer-state transfer before the first resumed training step.
            gc.collect()
            DEVICE_MODULE.empty_cache()
            if DEVICE != "cpu":
                self.logger.info(f"[Checkpoint Resume Memory] {get_device_memory_stats(unit='GB', as_str=True)}")

        self.hooks_config = self._setup_hooks(hooks_config=hooks_config)

        setup_prober_list(self.exp_dir, self._profile_step, self._engine.model, prober_list)

        self._metrics_recorder = self._maybe_init_model_metrics_recorder(internal_metrics_cfg)
        self._empty_cache_controller = empty_cache_cfg.build() if empty_cache_cfg is not None else None

    def _init_async_save_resources(self, *, async_hf_export: bool, async_checkpoint: bool) -> None:
        self._async_hf_export = async_hf_export
        self._pending_async_hf_future: Future[Path] | None = None
        self._pending_async_hf_finalize_done: threading.Event | None = None
        self._async_checkpoint = async_checkpoint
        self._pending_checkpoint: Future | None = None
        self._pending_checkpoint_finalize_done: threading.Event | None = None
        self._async_save_monitor = AsyncSaveMonitor()
        self._save_finalize_lock = threading.RLock()

    @classmethod
    def from_config(cls, config: TrainerConfig) -> Self:
        """Create a Trainer instance from a TrainerConfig.

        Args:
            config (TrainerConfig): TrainerConfig instance containing all configuration parameters.

        Returns:
            Self: Trainer instance initialized with the provided config.
        """
        self = cls(
            load_from=config.load_from,
            model_cfg=config.model_cfg,
            optim_cfg=config.optim_cfg,
            fsdp_cfg=config.fsdp_cfg,
            dataset_cfg=config.dataset_cfg,
            dataloader_cfg=config.dataloader_cfg,
            loss_cfg=config.loss_cfg,
            lr_cfg=config.lr_cfg,
            tokenizer_path=config.tokenizer_path,
            global_batch_size=config.global_batch_size,
            work_dir=config.work_dir,
            log_dir=config.log_dir,
            sp_size=config.sp_size,
            total_step=config.total_step,
            total_epoch=config.total_epoch,
            resume_cfg=config.resume_cfg,
            auto_resume=config.auto_resume,
            load_checkpoint_cfg=config.load_checkpoint_cfg,
            strict_load=config.strict_load,
            checkpoint_interval=config.checkpoint_interval,
            checkpoint_maxkeep=config.checkpoint_maxkeep,
            async_hf_export=config.async_hf_export,
            skip_checkpoint_validation=config.skip_checkpoint_validation,
            patch_for_dcp_finish=config.patch_for_dcp_finish,
            async_checkpoint=config.async_checkpoint,
            snapshot_interval=config.snapshot_interval,
            check_health_interval=config.check_health_interval,
            hf_interval=config.hf_interval,
            hf_max_keep=config.hf_max_keep,
            exp_tracker=config.exp_tracker,
            profile_step=config.profile_step,
            profile_time_step=config.profile_time_step,
            profile_memory_step=config.profile_memory_step,
            profile_time=config.profile_time,
            profile_memory=config.profile_memory,
            intra_layer_micro_batch=config.intra_layer_micro_batch,
            seed=config.seed,
            backend=config.dist_backend,
            debug=config.debug,
            debug_skip_save=config.debug_skip_save,
            prober_list=config.prober_list,
            do_clip=config.do_clip,
            grad_norm_dtype=config.grad_norm_dtype,
            hooks_config=config.hooks_config,
            trainer_cfg=config,
            internal_metrics_cfg=config.internal_metrics_cfg,
            empty_cache_cfg=config.empty_cache_cfg,
        )
        self._config = config
        self._print_training_config()
        return self

    def fit(self):
        """Run the training loop.

        This method executes the main training loop, iterating through the dataset and performing training steps. It
        handles data loading, forward pass, backward pass, optimization, logging, and checkpointing.
        """
        if self._async_hf_export or self._async_checkpoint:
            self._async_save_monitor.start()

        train_begin = time.time()
        time_before_get_data = time.time()
        for data_batch in self._data_iter():
            time_before_train_step = time.time()

            ProberList.set_step(self._cur_step + 1)
            DEVICE_MODULE.reset_peak_memory_stats()

            with self._maybe_profiling():
                engine_input = self._prepare_model_input(data_batch)
                train_step_info = self._engine.train_step(engine_input)
                hooks = self.hooks_config.get_hooks(HookStage.AFTER_TRAIN_STEP)
                for hook in hooks:
                    hook(
                        train_step_info=train_step_info,
                        step=self.cur_step,
                        epoch=self._cur_epoch,
                        total_step=self.total_step,
                        total_epoch=self.total_epoch,
                    )

                grad_norm = self._engine.clip_grad_norm(do_clip=self._do_clip, dtype=self._grad_norm_dtype)
                if self._offload_optimizer_first_step:
                    self._engine.put_optimizer_to_device(DEVICE)
                    self._offload_optimizer_first_step = False
                self._engine.step_optimizer(grad_norm)
                # 步末清理紧随 step_optimizer，计入 step_time 且让日志看到真实峰值/清理后水位、存档前释放 HBM。
                if self._empty_cache_controller is not None:
                    self._empty_cache_controller.maybe_empty_cache(step=self._cur_step + 1)

            time_after_train_step = time.time()
            ProberList.after_step()

            data_time = time_before_train_step - time_before_get_data
            step_time = time_after_train_step - time_before_train_step

            internal_metrics = self._maybe_pop_model_internal_metrics(engine_input)

            self._cur_step += 1
            step_tokens = train_step_info["step_consumed_tokens"]
            self._local_total_consumed_tokens += step_tokens
            self._train_time = time_after_train_step - train_begin

            # Compute training metrics
            training_metrics = self._compute_performance_metrics(
                local_step_consumed_tokens=step_tokens,
                local_step_seqlen_tokens=train_step_info["step_seqlen_tokens"],
                local_step_consumed_img_tokens=train_step_info.get("step_consumed_img_tokens"),
                step_time=step_time,
            )

            # TODO: This log should be move before lr_scheduler.step, but for CI BC, keep it temporarily
            self._log_step(
                train_step_info=train_step_info,
                training_metrics=training_metrics,
                grad_norm=grad_norm.item(),
                data_time=data_time,
                step_time=step_time,
                internal_metrics=internal_metrics,
            )

            self._lr_scheduler.step()
            self._maybe_check_health()
            # The checkpoint first: with synchronous checkpoints, a failed Huggingface export leaves it on disk.
            ckpt_saved = self._maybe_save(is_snapshot=False)
            if not ckpt_saved:
                _ = self._maybe_save(is_snapshot=True)
            self._maybe_save_hf()

            time_before_get_data = time.time()

            if self.cur_step % 50 == 0:
                gc.collect()

        if self._async_hf_export:
            self._wait_for_pending_async_hf()
            self._engine.model.destroy_async_hf_resources()

        if self._async_checkpoint:
            self._wait_for_pending_checkpoint()
            self._engine.destroy_async_checkpoint_pg()

        self._engine.model.destroy_runtime_resources()

        # TODO: Should use flush rather than close
        if self._async_hf_export or self._async_checkpoint:
            self._async_save_monitor.stop()
        self._exp_tracker.close()
        if self._metrics_recorder:
            self._metrics_recorder.close()
        log_rank0.info(f"Training finished in {time.time() - train_begin:.2f} seconds")
        dist.barrier()

    def _prepare_model_input(self, data_batch) -> list[ModelItem]:
        seq_ctx_list: list[SequenceContext] = []

        # 1. Extract seq_ctx
        for data in data_batch:
            seq_ctx = data["seq_ctx"].to(DEVICE)
            if self.sp_mesh.size() > 1:
                seq_ctx = seq_ctx.split(sequence_parallel_mesh=self.sp_mesh)
            seq_ctx_list.append(seq_ctx)

        # 2. Compute cu_seq_lens_list (for calibration)
        # 3. Call model's interface to build and calibrate all loss_ctx (done in one shot)
        # 按采样器的 DP 交错顺序还原全局行号。续训沿用已完成的步数，同一行的 SP 分片共享行号。
        dp = self.data_mesh["dp"]
        first_row = self.cur_step * self.global_batch_size + dp.get_local_rank()
        data_batch = [{**row, "global_row_index": first_row + i * dp.size()} for i, row in enumerate(data_batch)]
        loss_ctx_dict_list = self._engine.model.build_loss_ctx_batch(data_batch, sp_mesh=self.sp_mesh)

        # TODO: Consider moving data_batch deletion to the caller for better memory management.
        del data_batch

        # 4. Return ModelItem
        engine_input = [
            ModelItem(seq_ctx=seq_ctx, loss_ctx=loss_ctx_dict)
            for seq_ctx, loss_ctx_dict in zip(seq_ctx_list, loss_ctx_dict_list)
        ]
        return engine_input

    def _reduce_number_across_rank(self, rank_number: int | float) -> int:
        _gathered_list = [None for _ in range(self.world_size)]
        dist.all_gather_object(_gathered_list, rank_number)
        reduced_number = sum(_gathered_list)  # type: ignore[arg-type]
        return reduced_number

    def _maybe_init_model_metrics_recorder(
        self,
        internal_metrics_cfg: InternalMetricsConfig | None,
    ) -> InternalMetricsRecorder | None:
        if internal_metrics_cfg and internal_metrics_cfg.internal_metrics_interval:
            self._internal_metrics_interval = internal_metrics_cfg.internal_metrics_interval
            assert self._internal_metrics_interval > 0, (
                "internal_metrics_interval must be greater than zero (or set to `None`)"
            )
            torch._dynamo.config.skip_nnmodule_hook_guards = (
                False  # otherwise the hook will be ignored for compiled modules
            )
            return InternalMetricsRecorder(internal_metrics_cfg, self._engine.model)

        else:
            return None

    def _maybe_pop_model_internal_metrics(self, data_batches: list[ModelItem]) -> InternalMetrics | None:
        if not self._metrics_recorder:
            return None

        if self._internal_metrics_interval is None:
            return None

        if self.cur_step % self._internal_metrics_interval != 0 and self.cur_step != self.total_step:
            return None

        with profile_time_and_memory("[Check Model Internal Metrics]"):
            metrics = self._metrics_recorder.pop_metrics(data_batches)

        return metrics

    @property
    def world_size(self) -> int:
        """Get the total number of processes in the distributed training group.

        Returns:
            int: Total number of processes.
        """
        return get_world_size()

    @property
    def rank(self) -> int:
        """Get the rank of the current process in the distributed training
        group.

        Returns:
            int: Rank of the current process.
        """
        return get_rank()

    @property
    def micro_batch_size(self) -> int:
        """Calculate the micro batch size per data parallel rank.

        Returns:
            int: Micro batch size for the current rank.
        """
        if self._micro_batch_size is None:
            micro_batch_size = self.global_batch_size / self.data_mesh["dp"].size()
            if not micro_batch_size.is_integer():
                raise ParallelConfigException(
                    f"Global batch size {self.global_batch_size} must be divisible by "
                    f"data parallel size {self.data_mesh['dp'].size()}. "
                    "Please adjust the global batch size."
                )
            self._micro_batch_size = int(micro_batch_size)

        return self._micro_batch_size

    @property
    def global_batch_size(self) -> int:
        """Get the global batch size across all data parallel ranks.

        Returns:
            int: Global batch size.
        """
        return self._global_batch_size

    @property
    def total_step(self) -> int:
        """Calculate the total number of training steps.

        Returns:
            int: Total training steps.
        """
        if self._total_step is None:
            assert isinstance(self._dataloader, Sized), (
                f"Epoch-based training requires a sized dataloader, got {type(self._dataloader).__name__}"
            )
            self._total_step = len(self._dataloader) * cast(int, self._total_epoch)
        return self._total_step

    @property
    def total_epoch(self) -> int | None:
        return self._total_epoch

    @property
    def cur_step(self) -> int:
        """Get the current training step.

        Returns:
            int: Current step number.
        """
        return self._cur_step

    @property
    def cur_epoch(self) -> int | None:
        """Get the current training epoch.

        Returns:
            int | None: Current epoch number or None if not applicable.
        """
        return self._cur_epoch

    @property
    def config(self) -> TrainerConfig | None:
        return self._config

    def _init_logger(self, log_dir: Path):
        # Logging system maybe need better design
        log_level = os.environ.get("XTUNER_LOG_LEVEL", "INFO").upper()
        logger = get_logger()
        logger.remove()
        logger.add(log_dir / f"rank{get_rank()}.log", format=log_format(), backtrace=True, catch=True, level="DEBUG")
        # Set log level to hide debug output
        logger.add(sys.stderr, format=log_format(rank=get_rank()), level=log_level)
        return logger, log_dir

    def _init_tracker(self, exp_tracker: Literal["tensorboard", "jsonl"], log_dir: Path):
        writer = get_writer(writer_type=exp_tracker, log_dir=log_dir)
        return writer

    def _init_data_mesh(
        self,
        tp_size: int,
        sp_size: int,
    ):
        if self.world_size % tp_size != 0:
            raise ParallelConfigException(
                f"Found tp_size {tp_size}, world_size {self.world_size}."
                "tensor parallel size must be a divisor of world size."
            )

        if self.world_size % sp_size != 0:
            raise ParallelConfigException(
                f"Found sp_size {sp_size}, world_size {self.world_size}."
                "sequence parallel size must be a divisor of world size."
            )

        if self.world_size % (tp_size * sp_size) != 0:
            raise ParallelConfigException(
                f"Found tp_size {tp_size}, sp_size {sp_size}, world_size {self.world_size}."
                "`tp_size * sp_size` size must be a divisor of world size."
            )

        dp_size = self.world_size // (tp_size * sp_size)

        # TODO: fsdp_config could be None
        device = str(DEVICE) if self._fsdp_config.cpu_offload else "cpu"

        data_mesh = get_device_mesh(
            device,
            (dp_size, sp_size, tp_size),
            mesh_dim_names=("dp", "sp", "tp"),
        )
        return data_mesh

    def build_engine(
        self,
        model_path: Path | None,
        model_config: XTunerBaseModelConfig,
        optim_config: OptimConfig,
        fsdp_config: FSDPConfig,
        load_checkpoint_path: str | Path | None,
        intra_layer_micro_batch: int = 1,
        strict: bool = True,
    ):
        """Build the training engine for the transformer model.

        Args:
            model_path (Path | None): Path to the model checkpoint or None for new initialization.
            model_config (TransformerConfig | BaseComposeConfig): Model configuration.
            optim_config (OptimConfig): Optimizer configuration.
            fsdp_config (FSDPConfig): FSDP configuration for distributed training.
            resume_cfg (ResumeConfig | None): Resume configuration for continuing training.
            intra_layer_micro_batch (int): Intra-layer micro batch size for gradient accumulation.
            strict (bool): Whether to strictly load model weights.

        Returns:
            TrainEngine: Initialized training engine.
        """
        engine = TrainEngine(  # type: ignore
            optim_cfg=optim_config,
            fsdp_cfg=fsdp_config,
            model_cfg=model_config,
            intra_layer_micro_batch=intra_layer_micro_batch,
        )
        if model_path is not None and (model_config.dcp_ignore_frozen_params or load_checkpoint_path is None):
            engine.from_hf(hf_path=model_path, strict=strict)
        elif load_checkpoint_path is None:
            engine.init_model_weights()

        if model_path is not None:
            engine.model.set_hf(model_path)

        if engine.model.compile_cfg is not None:
            log_rank0.info(f"The `compile_cfg` of model is {json.dumps(engine.model.compile_cfg, indent=4)}")
        return engine

    def build_lr_scheduler(self, lr_cfg: LRConfig, scheduler_step: int) -> torch.optim.lr_scheduler.LRScheduler:
        """Build the learning rate scheduler.

        Args:
            lr_cfg (LRConfig): Configuration for the learning rate scheduler.

        Returns:
            torch.optim.lr_scheduler.LRScheduler: Configured learning rate scheduler.
        """
        if lr_cfg.warmup_ratio < 1:
            warmup_steps = int(lr_cfg.warmup_ratio * scheduler_step)
        else:
            warmup_steps = int(lr_cfg.warmup_ratio)

        def warmup_fn(x):
            return x / warmup_steps if x < warmup_steps else 1

        warmup_scheduler = LambdaLR(self._engine.optimizer, warmup_fn)

        scheduler: torch.optim.lr_scheduler.LRScheduler
        if lr_cfg.lr_type == "linear":
            scheduler = LinearLR(
                self._engine.optimizer,
                start_factor=1.0,
                end_factor=lr_cfg.lr_min / self._engine.optimizer.defaults["lr"],
                total_iters=scheduler_step - warmup_steps,
            )
        elif lr_cfg.lr_type == "cosine":
            # CosineAnnealingLR uses one absolute eta_min for every parameter group,
            # making a low-LR head converge to the same floor as the base group
            # (and even increase its LR if its initial LR is below eta_min).
            # Instead, apply one cosine multiplier to each group's initial LR:
            # lr_min is the base LR floor, and a head with base_lr / 64 ends at
            # lr_min / 64, preserving its LR ratio throughout the schedule.
            min_ratio = lr_cfg.lr_min / self._engine.optimizer.defaults["lr"]

            def cosine_fn(step: int) -> float:
                progress = min(step / (scheduler_step - warmup_steps), 1.0)
                return min_ratio + (1 - min_ratio) * (1 + math.cos(math.pi * progress)) / 2

            scheduler = LambdaLR(self._engine.optimizer, cosine_fn)
        elif lr_cfg.lr_type == "constant":
            scheduler = LambdaLR(self._engine.optimizer, lambda x: 1.0)
        else:
            raise ValueError(f"Unsupported lr type: {lr_cfg.lr_type}")
        # SequentialLR initializes only its first (warmup) scheduler, leaving the
        # main scheduler at step -1. With a zero milestone, its first step only
        # advances the main scheduler to 0, repeating the peak LR for one update.
        # Skip the wrapper when there is no warmup to avoid this one-step delay.
        if warmup_steps == 0:
            return scheduler
        lr_scheduler = SequentialLR(
            optimizer=self._engine.optimizer,
            schedulers=[warmup_scheduler, scheduler],
            milestones=[warmup_steps],
        )
        return lr_scheduler

    def _maybe_check_health(self):
        if self._check_health_interval is None:
            return
        if (
            (self._check_health_interval is not None and self.cur_step % self._check_health_interval == 0)
            or (self._checkpoint_interval is not None and self.cur_step % self._checkpoint_interval == 0)
            or (self._snapshot_interval is not None and self.cur_step % self._snapshot_interval == 0)
        ):
            if not check_health():
                raise RuntimeError("Health check failed, exit training")
            log_rank0.info(f"Health check passed at step {self.cur_step}")

    def _wait_for_pending_checkpoint(self) -> None:
        if self._pending_checkpoint is None:
            return

        future = self._pending_checkpoint
        finalize_done = self._pending_checkpoint_finalize_done
        self._pending_checkpoint = None
        self._pending_checkpoint_finalize_done = None

        # Trainer owns pending async DCP state. AsyncSaveMonitor only observes
        # the registered future and must not mutate this pending field.
        wait([future])
        if finalize_done is not None:
            finalize_done.wait()

    def _maybe_save(self, is_snapshot: bool = False) -> bool:
        ckp_interval = self._checkpoint_interval if not is_snapshot else self._snapshot_interval
        if ckp_interval is None:
            return False

        if ckp_interval == -1:  # only save at the end of training
            if self._cur_step != self.total_step:
                return False
        else:
            if self.cur_step % ckp_interval != 0 and (is_snapshot or self._cur_step != self.total_step):
                # if is_snapshot, only save at interval
                # else save at interval or at the end of training
                return False

        checkpoint_path = self._get_checkpoint_path(epoch=self._cur_epoch, step=self.cur_step, is_snapshot=is_snapshot)
        checkpoint_path.mkdir(parents=True, exist_ok=True)

        # Ensure at most one async checkpoint is in flight.
        self._wait_for_pending_checkpoint()

        meta_path = self.work_dir / self._META_PATH

        weights_path = checkpoint_path / self._SAVE_WEIGHTS_DIR
        dataloader_path = checkpoint_path / self._SAVE_DATALOADER_DIR
        scheduler_path = checkpoint_path / self._SAVE_SCHEDULER_DIR
        train_state_path = checkpoint_path / self._SAVE_TRAIN_STATE_PATH

        total_consumed_tokens = (
            self._reduce_number_across_rank(self._local_total_consumed_tokens) + self._init_total_tokens
        )

        if self.cur_step % ckp_interval == 0:
            DEVICE_MODULE.empty_cache()

        # Save model and optimizer
        async_dcp_future: Future | None = None
        if self._async_checkpoint:
            async_dcp_future = self._engine.async_save_dcp(weights_dir=weights_path)
            self._register_async_save_future(
                "async_dcp",
                async_dcp_future,
                weights_path,
            )
        else:
            self._engine.save_dcp(weights_dir=weights_path)

        # Save dataloader
        self._save_dataloader(dataloader_path)

        DEVICE_MODULE.empty_cache()

        # Save scheduler
        if self.rank == 0:
            lr_scheduler_state = self._lr_scheduler.state_dict()
            torch.save(lr_scheduler_state, scheduler_path)

        # Save trainer config (or model_config.json fallback when Trainer was instantiated directly)
        if self.rank == 0:
            write_resume_config_files(
                checkpoint_path,
                trainer_cfg=self._trainer_cfg,
                model_cfg=self._current_model_cfg(),
            )

        dist.barrier()

        # Save train state
        if self.rank == 0:
            with train_state_path.open("w") as f:
                f.write(
                    json.dumps(
                        {
                            "cur_step": self.cur_step,
                            "cur_epoch": self._cur_epoch,
                            "total_consumed_tokens": total_consumed_tokens,
                            "train_time_offset": self._train_time + self._train_time_offset,
                        }
                    )
                )

        if self._async_checkpoint:
            assert async_dcp_future is not None
            future = async_dcp_future
            finalize_done = threading.Event()
            save_step = self.cur_step
            save_epoch = self._cur_epoch
            save_total_consumed_tokens = int(total_consumed_tokens)

            def finalize_dcp_save(done_future: Future) -> None:
                try:
                    done_future.result()
                    self._finalize_dcp_save(
                        checkpoint_path=checkpoint_path,
                        meta_path=meta_path,
                        is_snapshot=is_snapshot,
                        step=save_step,
                        epoch=save_epoch,
                        total_consumed_tokens=save_total_consumed_tokens,
                        barrier_before_hooks=False,
                    )
                finally:
                    finalize_done.set()

            future.add_done_callback(finalize_dcp_save)
            self._pending_checkpoint = future
            self._pending_checkpoint_finalize_done = finalize_done
            return True
        else:
            self._finalize_dcp_save(
                checkpoint_path=checkpoint_path,
                meta_path=meta_path,
                is_snapshot=is_snapshot,
                step=self.cur_step,
                epoch=self._cur_epoch,
                total_consumed_tokens=int(total_consumed_tokens),
                barrier_before_hooks=True,
            )
            return True

    def _finalize_dcp_save(
        self,
        *,
        checkpoint_path: Path,
        meta_path: Path,
        is_snapshot: bool,
        step: int,
        epoch: int,
        total_consumed_tokens: int,
        barrier_before_hooks: bool,
    ) -> None:
        with self._save_finalize_lock:
            # Update meta
            current_exp = self.meta.latest_exp
            ckp_list = current_exp.checkpoint_list if not is_snapshot else current_exp.snap_checkpoint_list
            ckp_list.append(str(checkpoint_path))
            current_exp.cur_step = step
            current_exp.cur_epoch = epoch
            current_exp.consumed_tokens = total_consumed_tokens
            current_exp.history[-1]["end"] = step

            # Delete checkpoints and update meta's checkpoint_list
            ckp_maxkeep = self._checkpoint_maxkeep if not is_snapshot else 1
            if ckp_maxkeep is not None and ckp_maxkeep > 0 and len(ckp_list) > ckp_maxkeep:
                ckp_pop_num = len(ckp_list) - ckp_maxkeep
                for _ in range(ckp_pop_num):
                    deleted_ckp = ckp_list.pop(0)
                    if self.rank == 0 and Path(deleted_ckp).exists():
                        rmtree(deleted_ckp)

            # Save meta, must after deleting checkpoints to ensure the checkpoint_list is updated in the meta file
            if self.rank == 0:
                with meta_path.open("w") as f:
                    f.write(self.meta.model_dump_json(indent=2))

        if barrier_before_hooks:
            dist.barrier()

        if is_snapshot:
            hooks = self.hooks_config.get_hooks(HookStage.AFTER_SAVE_SNAPSHOT)
        else:
            hooks = self.hooks_config.get_hooks(HookStage.AFTER_SAVE_DCP)

        for hook in hooks:
            hook(
                checkpoint=checkpoint_path,
                step=step,
                epoch=epoch,
                total_step=self.total_step,
                total_epoch=self.total_epoch,
            )

    def _save_dataloader(self, dataloader_path: Path | str):
        # 只有各 SP 组 leader 持有 DataLoader；这些 leader 仍须完整参与其原 DP 组状态汇总。
        # follower 跳过数据状态保存，world 保存屏障不变，最终仍由 global rank0 写一个文件。
        # SP dedup: only SP leaders own a DataLoader and still participate in their original
        # complete DP group. The other
        # ranks return early; the collective sequence and the world save barrier are the
        # original ones, and global rank 0 (a leader) still writes the single state file.
        if self._dataloader is None:
            return
        dataloader_state = self._dataloader.get_state_dict()
        if self.rank == 0:
            torch.save(dataloader_state, dataloader_path)

    @property
    def work_dir(self) -> Path:
        """Get the working directory for the trainer.

        Returns:
            Path: Working directory path.
        """
        return self._work_dir

    @property
    def exp_dir(self) -> Path:
        """Get the experiment directory for the current run.

        Returns:
            Path: Experiment directory path.
        """
        return Path(self._meta.latest_exp.exp_dir)

    @property
    def log_dir(self) -> Path:
        return self._log_dir

    @property
    def checkpoint_dir(self) -> Path:
        """Get the path to the latest checkpoint.

        Returns:
            Path | None: Path to the latest checkpoint or None if not available.
        """
        return self.exp_dir / self._CHECKPOINT_DIR

    @property
    def meta(self) -> XTunerMeta:
        """Get the XTuner metadata for tracking experiments.

        Returns:
            XTunerMeta: Experiment metadata tracker.
        """
        return self._meta

    def _data_iter(self):
        # 共用一份取数循环：持有 DataLoader 的 rank 执行原 next/跨 epoch 逻辑，follower 等广播。
        # 控制流伪代码 / Fetch-control pseudocode (not extra work each step):
        #   leader: seed_draw = will_create_underlying_iterator; batch = original_fetch()
        #   all ranks: batch, epoch, seed_draw = broadcast_batch(...)
        #   follower: if seed_draw: draw_one_cpu_int64_and_discard()
        # seed_draw 只传“是否发生一次抽取”，不传 seed 数值，也不创建 follower worker。
        # Transmit a draw event, not a seed value; followers do not create data workers.
        # One fetching loop shared by leaders and followers (R2): ranks owning a DataLoader
        # run the original next/StopIteration/set_epoch sequence; followers contribute
        # data=None and receive the leader's complete batch from the per-step broadcast.
        # XTuner 的 __iter__ 含 yield：iter(loader) 只创建外层生成器，首次 next 才创建底层
        # PyTorch iterator。因此下面的 seed_draw 判断仍发生在真正创建/抽 seed 之前。
        # XTuner's __iter__ is a generator: iter(loader) defers the underlying PyTorch
        # iterator creation until next(), so the seed_draw check below runs before that draw.
        data_iter = iter(self._dataloader) if self._dataloader is not None else None
        seed_draw = self._sp_media_dedup and data_iter is not None and self._dataloader.will_consume_base_seed()
        while self._cur_step < self.total_step:
            data = None
            if data_iter is not None:
                try:
                    data = next(data_iter)
                except StopIteration:
                    self._cur_epoch += 1
                    self._dataloader.set_epoch(self._cur_epoch)
                    seed_draw = self._sp_media_dedup and self._dataloader.will_consume_base_seed()
                    data_iter = iter(self._dataloader)
                    data = next(data_iter)
            if self._sp_media_dedup:
                # 同步完整 batch、实际 epoch 和 seed_draw 标记；follower 补消耗一次 CPU 随机数，
                # 维持 BASE 各 rank 创建 iterator 时的 RNG 推进方式，不是重设或广播 seed 数值。
                # Broadcast the whole batch, the leader's epoch (followers sync it), and
                # the seed_draw signal — followers mirror the leader's RNG consumption
                # below, keeping each main-process RNG stream aligned with
                # the BASE topology where each rank drew its own base_seed.
                data, self._cur_epoch, seed_draw = broadcast_batch(
                    data,
                    self.sp_mesh.get_group(),
                    epoch=self._cur_epoch,
                    seed_draw=seed_draw,
                )
                if self._dataloader is None and seed_draw:
                    mirror_base_seed_draw()
            yield data
            # 当前数据路径仅在 iterator 创建事件补抽；普通取下一批不重复补抽。
            # Mirror iterator creation once; ordinary fetches on this path need no extra draw.
            seed_draw = False

    def _get_checkpoint_path(self, epoch: int, step: int, is_snapshot: bool = False) -> Path:
        prefix = "snapshot-" if is_snapshot else "ckpt-"
        # TODO: epoch在不同rank间可能不一致，在这个问题下使用 epoch 会出错, 待解决。
        #       先使用 step 作为 checkpoint 的命名。
        # return self.checkpoint_dir / f"{prefix}epoch-{epoch}-step-{step}"
        return self.checkpoint_dir / f"{prefix}step-{step}"

    def _set_deterministic(self):
        if XTUNER_DETERMINISTIC:
            log_rank0.info("Setting deterministic algorithms")
            set_deterministic()

    def _set_random_seed(self, seed: int):
        set_random_seed(seed)

    def _try_bind_numa(self):
        try_bind_numa(self.rank)

    def _init_dist(self, backend: str | None = None):
        if backend is None:
            if torch.accelerator.current_accelerator().type == "cuda":
                backend = "cpu:gloo,cuda:nccl"
            elif torch.accelerator.current_accelerator().type == "npu":
                backend = "npu:hccl"
            else:
                raise NotImplementedError

        if not dist.is_initialized():
            init_process_group(backend=backend)
        torch.accelerator.set_device_index(int(os.environ["LOCAL_RANK"]))
        # In some cases, the datasets can perform massive numpy loading before the first communication.
        # After build dataset, massive numpy loading causing a lot of anonymous mmap allocation.
        # THP(transparent huge page) kernel thread would continuously scan and merge these anonymous mmap to huge page.
        # At the same time, if we perform communication for the first time, backend (e.g., NCCL) may register
        # and lock address that might have been changed by THP, which causes a crash. So we should warmup first.
        warmup_tensor = torch.ones(4, 4, device=torch.accelerator.current_accelerator())
        dist.all_reduce(warmup_tensor)

    def _init_xtuner_meta(self, work_dir: Path, auto_resume: bool) -> XTunerMeta:
        # TODO: simplify with XTunerMeta.build() of dist version
        if not work_dir.exists():
            if self.rank == 0:
                work_dir.mkdir(parents=True, exist_ok=True)

        meta_path = work_dir / self._META_PATH
        if not meta_path.exists() and self.rank == 0:
            meta = XTunerMeta(exps=[])
            with open(meta_path, "w") as f:
                f.write(meta.model_dump_json(indent=2))
        dist.barrier()

        meta = cast(XTunerMeta, XTunerMeta.model_validate(load(meta_path, file_format="json")))

        if auto_resume and meta.exps:
            latest_exp = meta.exps[-1]
            latest_exp_history = latest_exp.history[-1]

            begin = cast(int, latest_exp_history.get("end") or latest_exp_history["begin"])
            exp_dir = Path(latest_exp.exp_dir)
            git_dir = exp_dir / f"git-info-begin-{begin}"

            staged_path, unstaged_path = git_dir / "staged.diff", git_dir / "unstaged.diff"
            if not git_dir.exists() and self.rank == 0:
                git_dir.mkdir(parents=True, exist_ok=True)
                commit = record_git_info(staged_path, unstaged_path)
                _commit_tmp = [commit]
            else:
                _commit_tmp = [None]  # type: ignore[list-item]
            dist.broadcast_object_list(_commit_tmp, src=0)
            commit = cast(str, _commit_tmp[0])
            dist.barrier()

            git_info = GitInfo(
                commit=commit,
                staged=str(staged_path),
                unstaged=str(unstaged_path),
            )

            timestamp_list = [datetime.now().strftime("%Y%m%d%H%M%S")]
            dist.broadcast_object_list(timestamp_list, src=0)
            timestamp = timestamp_list[0]
            new_exp_history = ExpHistory(
                begin=begin,
                timestamp=timestamp,
                git_info=git_info,
            )
            latest_exp.history.append(new_exp_history)
        else:
            timestamp_list = [datetime.now().strftime("%Y%m%d%H%M%S")]
            dist.broadcast_object_list(timestamp_list, src=0)
            timestamp = timestamp_list[0]
            exp_dir = work_dir / timestamp
            git_dir = Path(f"{exp_dir}/git-info-begin-{0}")

            if not git_dir.exists() and self.rank == 0:
                git_dir.mkdir(parents=True, exist_ok=True)
            dist.barrier()

            staged_path, unstaged_path = git_dir / "staged.diff", git_dir / "unstaged.diff"
            if self.rank == 0:
                commit = record_git_info(staged_path, unstaged_path)
                _commit_tmp = [commit]
            else:
                _commit_tmp = [None]  # type: ignore[list-item]
            dist.broadcast_object_list(_commit_tmp, src=0)
            commit = cast(str, _commit_tmp[0])
            git_info = GitInfo(
                commit=commit,
                staged=str(staged_path),
                unstaged=str(unstaged_path),
            )

            new_history = ExpHistory(
                begin=0,
                timestamp=timestamp,
                git_info=git_info,
            )
            new_exp = ExpInfo(
                history=[new_history],
                exp_dir=str(exp_dir),
            )
            meta.exps.append(new_exp)
        return meta

    @contextmanager
    def _maybe_profiling(self):
        """Check if profiling is enabled and perform profiling if necessary."""
        with contextlib.ExitStack() as stack:
            if self._profile_time and self._profile_time_step and self._cur_step in self._profile_time_step:
                time_dir = self.exp_dir / self._PROFILE_TIME_PATH / f"step-{self._cur_step}"
                stack.enter_context(profiling_time(time_dir))

            if self._profile_memory and self._profile_memory_step and self._cur_step in self._profile_memory_step:
                memory_dir = self.exp_dir / self._PROFILE_MEMORY_PATH / f"step-{self._cur_step}"
                stack.enter_context(profiling_memory(memory_dir))
            yield

    def _compute_performance_metrics(
        self,
        local_step_consumed_tokens: int,
        local_step_seqlen_tokens: int,
        local_step_consumed_img_tokens: int | None,
        step_time: float,
    ) -> PerformanceStatistics:
        """Compute training metrics including tokens and throughput statistics.

        Args:
            local_step_consumed_tokens (int): Tokens consumed in current step on current rank.
            local_step_seqlen_tokens (int): Sequence slots processed in current step on current rank,
                including soft-pack padding.
            local_step_consumed_img_tokens (int | None): Image tokens consumed in current step on current rank.
            step_time (float): Time spent on current training step in seconds.

        Returns:
            TrainingMetrics: Dictionary containing computed training metrics.
        """
        e2e_train_time = self._train_time + self._train_time_offset

        tgs = local_step_consumed_tokens / step_time
        seqlen_tgs = local_step_seqlen_tokens / step_time
        approximate_total_consumed_tokens = (
            self._init_total_tokens + self._local_total_consumed_tokens * self.world_size
        )
        # TODO: approximate_total_consumed_tokens_per_rank could be incorrect if world_size changed.
        approximate_total_consumed_tokens_per_rank = approximate_total_consumed_tokens / self.world_size
        exp_tgs = self._local_total_consumed_tokens / self._train_time if self._train_time > 0 else 0.0

        eta_seconds = estimate_eta_seconds(
            remaining_steps=self.total_step - self.cur_step,
            step_time=step_time,
            sp_size=self._sp_size,
            avg_tokens_per_step=approximate_total_consumed_tokens_per_rank / self.cur_step,
            tgs=tgs,
        )
        eta_hms = str(timedelta(seconds=int(eta_seconds)))

        return PerformanceStatistics(
            local_step_consumed_tokens=local_step_consumed_tokens,
            local_step_seqlen_tokens=local_step_seqlen_tokens,
            local_step_consumed_img_tokens=local_step_consumed_img_tokens,
            local_total_consumed_tokens=self._local_total_consumed_tokens,
            approximate_total_consumed_tokens=approximate_total_consumed_tokens,
            tgs=tgs,
            seqlen_tgs=seqlen_tgs,
            exp_tgs=exp_tgs,
            eta_seconds=eta_seconds,
            eta_hms=eta_hms,
            e2e_train_time=e2e_train_time,
        )

    def _log_step(
        self,
        train_step_info: TrainStepInfo,
        training_metrics: PerformanceStatistics,
        grad_norm: float,
        data_time: float,
        step_time: float,
        internal_metrics: InternalMetrics | None = None,
    ):
        """Log the training step information.

        Args:
            train_step_info (TrainStepInfo): Info returned per engine train_step.
            training_metrics (TrainingMetrics): Computed training metrics including tokens and throughput.
            grad_norm (float): Gradient norm value.
            data_time (float): Time spent loading data in seconds.
            step_time (float): Time spent on training step in seconds.
            internal_metrics (InternalMetrics | None): Internal metrics from the model.
        """
        train_step_info = train_step_info.copy()
        lr = self._lr_scheduler.get_last_lr()[0]

        loss_logs_info = train_step_info.pop("logs_info") | {"local_loss": train_step_info.pop("total_loss")}  # type: ignore[misc]
        loss_log_list = [f"{k}: {v:.8f}" for k, v in loss_logs_info.items()]
        loss_log_str = ", ".join(loss_log_list)

        extra_info = train_step_info.pop("extra_info")  # type: ignore[misc]
        extra_info_log_list = [f"{k}: {v:.4f}" for k, v in extra_info.get().items()]
        extra_info_str = ", ".join(extra_info_log_list)

        data_info_str = ", ".join([f"{k}: {v:.8f}" for k, v in train_step_info.items()])

        mem_stats = cast(dict[str, float], get_device_memory_stats(peak=True, unit="GB"))
        max_memory_gb = mem_stats.get("torch_max_allocated", 0.0)
        reserved_memory_gb = mem_stats.get("torch_max_reserved", 0.0)
        device_mem_scalars = {
            f"memory/{k}_GB": round(v, 3) for k, v in mem_stats.items() if not k.startswith("torch_")
        }

        flattened_internal_metrics = {}
        if internal_metrics:
            flattened_internal_metrics = flatten_internal_metrics_for_logs(internal_metrics)

        if training_metrics["local_step_consumed_img_tokens"] is not None:
            img_tokens_str = f"img_tokens: {training_metrics['local_step_consumed_img_tokens']} "
        else:
            img_tokens_str = ""

        self.logger.info(
            f"Epoch {self._cur_epoch} Step {self.cur_step}/{self.total_step} "
            f"data_time: {data_time:.4f} lr: {lr:.6e} time: {step_time:.4f} "
            f"text_tokens: {training_metrics['local_step_consumed_tokens']} "
            f"seqlen_tokens: {training_metrics['local_step_seqlen_tokens']} {img_tokens_str}"
            f"approximate_total_consumed_tokens: {training_metrics['approximate_total_consumed_tokens']} "
            f"{loss_log_str} "
            f"{data_info_str} "
            f"{extra_info_str} "
            f"grad_norm: {grad_norm:.8f} "
            f"{', '.join(f'{k}: {v:.2f} GB' for k, v in mem_stats.items())} "
            f"tgs: {training_metrics['tgs']:.1f} "
            f"seqlen_tgs: {training_metrics['seqlen_tgs']:.1f} "
            f"exp_tgs: {training_metrics['exp_tgs']:.1f} "
            f"eta: {training_metrics['eta_hms']} "
        )

        log_scalars = {
            "lr": lr,
            "time/data_time": round(data_time, 4),
            "time/step_time": round(step_time, 4),
            "time/train_time": round(self._train_time, 4),
            "time/eta_seconds": round(training_metrics["eta_seconds"], 1),
            "runtime_info/text_tokens": training_metrics["local_step_consumed_tokens"],
            "runtime_info/seqlen_tokens": training_metrics["local_step_seqlen_tokens"],
            "runtime_info/approximate_total_consumed_tokens": training_metrics["approximate_total_consumed_tokens"],
            "runtime_info/tgs": training_metrics["tgs"],
            "runtime_info/seqlen_tgs": training_metrics["seqlen_tgs"],
            "runtime_info/exp_tgs": training_metrics["exp_tgs"],
            "runtime_info/efficient_attn_ratio": train_step_info["efficient_attn_ratio"],
            "runtime_info/img_efficient_attn_ratio": train_step_info["img_efficient_attn_ratio"],
            "memory/max_memory_GB": round(max_memory_gb, 3),
            "memory/reserved_memory_GB": round(reserved_memory_gb, 3),
            **device_mem_scalars,
            "grad_norm": grad_norm,
            **flattened_internal_metrics,
        }
        log_scalars.update({f"loss/{k}": v for k, v in loss_logs_info.items()})
        self._exp_tracker.add_scalars(tag_scalar_dict=log_scalars, global_step=self.cur_step)

        DEVICE_MODULE.reset_peak_memory_stats()  # type: ignore[attr-defined]

    def _maybe_save_hf(self):
        if self._hf_interval is None:
            return

        assert self._can_save_hf, "Model does not support saving in Huggingface format."

        if self.cur_step % self._hf_interval != 0 and self.cur_step != self.total_step:
            return

        save_hf_path = self.exp_dir / f"hf-{self.cur_step}"
        if self._async_hf_export:
            self._wait_for_pending_async_hf()
            future = self._engine.async_save_hf(hf_dir=str(save_hf_path))
            finalize_done = threading.Event()
            save_step = self.cur_step
            save_epoch = self._cur_epoch
            self._register_async_save_future("async_hf", future, save_hf_path)

            def finalize_hf_save(done_future: Future[Path]) -> None:
                try:
                    finalized_hf_path = done_future.result()
                    self._finalize_hf_save(
                        finalized_hf_path,
                        step=save_step,
                        epoch=save_epoch,
                        delete_hf_dirs=True,
                    )
                finally:
                    finalize_done.set()

            future.add_done_callback(finalize_hf_save)
            self._pending_async_hf_future = future
            self._pending_async_hf_finalize_done = finalize_done
            return
        else:
            self._engine.save_hf(str(save_hf_path))
            self._finalize_hf_save(
                save_hf_path,
                step=self.cur_step,
                epoch=self._cur_epoch,
                delete_hf_dirs=True,
            )
            return

    def _register_async_save_future(
        self,
        name: str,
        future: Future,
        path: Path,
    ) -> AsyncSaveWatchItem:
        watch_item = AsyncSaveWatchItem(
            name=name,
            future=future,
            path=path,
            step=self.cur_step,
            epoch=self._cur_epoch,
        )
        self._async_save_monitor.register(watch_item)
        return watch_item

    def _wait_for_pending_async_hf(self) -> None:
        if self._pending_async_hf_future is None:
            return

        future = self._pending_async_hf_future
        finalize_done = self._pending_async_hf_finalize_done
        self._pending_async_hf_future = None
        self._pending_async_hf_finalize_done = None

        # Trainer owns pending async HF state. AsyncSaveMonitor only observes
        # the registered future and must not mutate these pending fields.
        wait([future])
        if finalize_done is not None:
            finalize_done.wait()

    def _finalize_hf_save(self, finalized_hf_path: Path, step: int, epoch: int, delete_hf_dirs: bool) -> None:
        latest_hf_link = self.exp_dir / "hf-latest"
        save_hf_path = finalized_hf_path

        with self._save_finalize_lock:
            self.meta.latest_exp.hf_checkpoint_list.append(str(save_hf_path))

            if self._hf_max_keep is not None and len(self.meta.latest_exp.hf_checkpoint_list) > self._hf_max_keep:
                deleted_hf_checkpoints = self.meta.latest_exp.hf_checkpoint_list[: -self._hf_max_keep]
                self.meta.latest_exp.hf_checkpoint_list = self.meta.latest_exp.hf_checkpoint_list[-self._hf_max_keep :]
                for hf_dir in deleted_hf_checkpoints:
                    if delete_hf_dirs and self.rank == 0 and Path(hf_dir).exists():
                        rmtree(hf_dir)

            if self.rank == 0:
                if isinstance(self.tokenizer, (PreTrainedTokenizer, PreTrainedTokenizerFast)):
                    self.tokenizer.save_pretrained(str(save_hf_path))
                # 将 latest_hf_link 指向 save_hf_path
                latest_hf_link.unlink(missing_ok=True)
                latest_hf_link.symlink_to(save_hf_path.absolute(), target_is_directory=True)

            meta_path = self.work_dir / self._META_PATH

            if self.rank == 0:
                with meta_path.open("w") as f:
                    f.write(self.meta.model_dump_json(indent=2))

        hooks = self.hooks_config.get_hooks(HookStage.AFTER_SAVE_HF)
        for hook in hooks:
            hook(
                checkpoint=save_hf_path,
                step=step,
                epoch=epoch,
                total_step=self.total_step,
                total_epoch=self.total_epoch,
            )

    def _register_debug_hook(self):
        """Register a debug hook function to be called at the end of each
        training step."""

        def _detect_nan(module: nn.Module, output):
            if isinstance(output, torch.Tensor):
                if output.isnan().any():
                    logger.warning(f"Detect NaN in output of module {module.__class__.__name__}")
            elif isinstance(output, (tuple, list)):
                for item in output:
                    _detect_nan(module, item)
            elif isinstance(output, dict):
                for value in output.values():
                    _detect_nan(module, value)

        def module_debug_forward_hook(module, input, output):
            """Debug hook to print module name and input/output shapes."""
            _detect_nan(module, output)

        for model in self._engine.model.modules():
            if isinstance(model, nn.Module):
                model.register_forward_hook(module_debug_forward_hook)

    def _resolve_work_dir(self, work_dir: Path | str | None) -> Path:
        if work_dir is None:
            work_dir = Path.cwd() / "work_dir"

        if isinstance(work_dir, str):
            work_dir = Path(work_dir)

        if get_rank() == 0:
            work_dir.mkdir(parents=True, exist_ok=True)

        return work_dir

    def _resolve_log_dir(self, log_dir: Path | str | None) -> Path:
        if log_dir is None:
            log_dir = self.exp_dir / self._DEFAULT_LOG_DIR
        if isinstance(log_dir, str):
            log_dir = Path(log_dir)
        return log_dir

    def _resolve_config_conflicts(
        self,
        tokenizer: PreTrainedTokenizer,
        model_cfg: XTunerBaseModelConfig,
        dataloader_cfg: DataloaderConfig,
        fsdp_cfg: FSDPConfig,
    ):
        if hasattr(tokenizer, "pad_token_id"):
            pad_token_id = tokenizer.pad_token_id
        else:
            pad_token_id = tokenizer.eos_token_id

        if not isinstance(pad_token_id, int):
            log_rank0.warning(
                f"Tokenizer pad_token_id is {pad_token_id}, which is not an integer. Setting pad_token_id to 0."
            )

        if isinstance(pad_token_id, list):
            pad_token_id = pad_token_id[0]

        assert isinstance(pad_token_id, int), f"pad_token_id should be an integer, but got {pad_token_id}"

        # Model's pad_token_id only affects the embedding module which acts specially for pad token.
        # Model's pad_token_id may be different from tokenizer's pad_token_id.
        # Note: Qwen3 Model's pad_token_id is None, which is different from Qwen tokenizer's pad_token_id.
        # if isinstance(model_cfg, BaseComposeConfig):
        #     if model_cfg.text_config.pad_token_id != pad_token_id:
        #         logger.warning(
        #             f"Model pad_token_id {model_cfg.text_config.pad_token_id} is different from tokenizer "
        #             f"pad_token_id {pad_token_id}. Using tokenizer pad_token_id {pad_token_id}."
        #         )
        #         model_cfg.text_config.pad_token_id = pad_token_id

        # elif model_cfg.pad_token_id != pad_token_id:
        #     logger.warning(
        #         f"Model pad_token_id {model_cfg.pad_token_id} is different from tokenizer pad_token_id "
        #         f"{pad_token_id}. Using tokenizer pad_token_id {pad_token_id}."
        #     )
        #     model_cfg.pad_token_id = pad_token_id

        if dataloader_cfg.pad_token_id is None:
            dataloader_cfg.pad_token_id = pad_token_id
        elif dataloader_cfg.pad_token_id != pad_token_id:
            log_rank0.warning(
                f"Dataloader pad_token_id {dataloader_cfg.pad_token_id} is different from tokenizer "
                f"pad_token_id {pad_token_id}. Using tokenizer pad_token_id {pad_token_id}."
            )
            dataloader_cfg.pad_token_id = pad_token_id

        if self._sp_size > 1:
            if dataloader_cfg.pack_to_max_length is False:
                log_rank0.warning(
                    "pack_to_max_length must be True when using sequence parallel. Setting pack_to_max_length to True."
                )
                dataloader_cfg.pack_to_max_length = True

        # Resolve parallel config conlicts between model and fsdp configs
        self._resolve_deprecate_compile_cfg(model_cfg=model_cfg, fsdp_cfg=fsdp_cfg)  # TODO: Remove in version 1.1.0

        match model_cfg, fsdp_cfg:
            case (MoEConfig(ep_size=1), FSDPConfig(ep_size=1)):
                ...
            case (MoEConfig(ep_size=1), _):
                model_cfg.ep_size = fsdp_cfg.ep_size
                log_rank0.warning(f"Found model ep_size 1, using fsdp ep_size {fsdp_cfg.ep_size}.")
            case (MoEConfig(), FSDPConfig(ep_size=1)):
                fsdp_cfg.ep_size = model_cfg.ep_size
                log_rank0.warning(f"Found fsdp ep_size 1, using fsdp ep_size {fsdp_cfg.ep_size}.")

        match dataloader_cfg, model_cfg:
            case DataloaderConfig(pack_to_max_length=False), XTunerBaseModelConfig(compile_cfg=value) if (
                value is not False and value != {}
            ):
                raise RuntimeError(
                    "`model_cfg.compile_cfg` and `fsdp_cfg.torch_compile` must be `False` if "
                    "`dataloader_cfg.pack_to_max_length` is `False`., but got:\n"
                    f"dataloader_cfg.pack_to_max_length: {dataloader_cfg.pack_to_max_length}\n"
                    f"model_cfg.compile_cfg: {model_cfg.compile_cfg}\n"
                    f"fsdp_cfg.torch_compile: {fsdp_cfg.torch_compile}"  # TODO: removed in version 1.1.0 (FSDPConfig.torch_compile is deprecated)
                )

    def _resolve_deprecated_resume_cfg(self, resume_cfg: ResumeConfig, auto_resume: bool) -> bool:
        if resume_cfg.auto_resume:
            return True
        return auto_resume

    def _resolve_model_loss_cfg(self, model_cfg: XTunerBaseModelConfig, loss_cfg: CELossConfig | None):
        """Backward compatibility: set Trainer's loss_cfg to model's lm_loss_cfg if not already set.

        Args:
            model_cfg (XTunerBaseModelConfig): Model configuration
            loss_cfg (CELossConfig): Loss configuration from Trainer
        """
        if loss_cfg is not None:
            if hasattr(model_cfg, "text_config"):
                model_cfg.text_config.lm_loss_cfg = loss_cfg
            else:
                model_cfg.lm_loss_cfg = loss_cfg
            log_rank0.warning(
                "Setting model_cfg.lm_loss_cfg from Trainer's loss_cfg for backward compatibility. "
                "In the future, please set lm_loss_cfg directly in model_cfg instead of Trainer."
            )

    def _resolve_load_checkpoint_cfg(
        self, auto_resume: bool, load_checkpoint_cfg: LoadCheckpointConfig
    ) -> LoadCheckpointConfig:
        # auto_resume优先级高，如果有latest ckp，则说明走auto_resume逻辑
        # 此时，覆盖load checkpoint path，并且加载optimizer states, optimizer args, dataset, scheduler
        latest_checkpoint = self.meta.latest_exp.latest_checkpoint
        if latest_checkpoint is not None and auto_resume:
            load_checkpoint_cfg.checkpoint_path = Path(latest_checkpoint)
            load_checkpoint_cfg.load_optimizer_states = True
            load_checkpoint_cfg.load_optimizer_args = True
            load_checkpoint_cfg.load_dataset = True
            load_checkpoint_cfg.load_scheduler = True
        return load_checkpoint_cfg

    def _load_checkpoint(self):
        load_checkpoint_cfg: LoadCheckpointConfig = self._load_checkpoint_cfg

        if (resume_from := load_checkpoint_cfg.checkpoint_path) is None:
            log_rank0.info("No checkpoint to resume from.")
            return

        if isinstance(resume_from, str):
            resume_from = Path(resume_from)
        log_rank0.info(f"Resume from checkpoint: {resume_from}")

        if not resume_from.exists():
            raise FileNotFoundError(f"Checkpoint path {resume_from} does not exist.")

        weights_path = resume_from / self._SAVE_WEIGHTS_DIR
        if not weights_path.exists():
            raise FileNotFoundError(f"Checkpoint at {resume_from} has no '{self._SAVE_WEIGHTS_DIR}/' directory.")

        # Validate saved model config invariants before launching DCP I/O.
        self._validate_resume_model_config(resume_from)

        self._engine.load_dcp(
            weights_dir=weights_path,
            load_states=load_checkpoint_cfg.load_optimizer_states,
            load_args=load_checkpoint_cfg.load_optimizer_args,
        )

        train_state_path = resume_from / self._SAVE_TRAIN_STATE_PATH

        with train_state_path.open("r") as f:
            train_state = json.load(f)

        self._cur_step = train_state["cur_step"]
        self._cur_epoch = train_state["cur_epoch"]

        if load_checkpoint_cfg.load_dataset:
            self._train_time_offset = train_state["train_time_offset"]
            self._init_total_tokens = train_state.get("total_consumed_tokens", 0)  # default 0 for BC

            dataloader_path = resume_from / self._SAVE_DATALOADER_DIR
            self._resume_dataloader(dataloader_path)

        if load_checkpoint_cfg.load_scheduler:
            scheduler_path = resume_from / self._SAVE_SCHEDULER_DIR
            if not scheduler_path.exists():
                raise FileNotFoundError(f"Scheduler path {scheduler_path} does not exist.")
            lr_scheduler_state = torch.load(scheduler_path, map_location=DEVICE)
            self._lr_scheduler.load_state_dict(lr_scheduler_state)
        else:
            assert self.total_step > self._cur_step
            scheduler_step = self.total_step - self._cur_step
            self._lr_scheduler = self.build_lr_scheduler(self._lr_cfg, scheduler_step)

    def _current_model_cfg(self) -> XTunerBaseModelConfig | None:
        return getattr(self._engine, "model_cfg", None) or getattr(self, "_model_cfg", None)

    def _validate_resume_model_config(self, resume_from: Path) -> None:
        validate_resume_model_config(resume_from, self._current_model_cfg())

    def _resume_dataloader(self, dataloader_path: Path):
        if not dataloader_path.exists():
            raise FileNotFoundError(f"Dataloader path {dataloader_path} does not exist.")
        # follower 无 DataLoader 则跳过；leader 保留原加载两行，包括 map_location=DEVICE。
        # SP dedup compatibility: followers have no DataLoader and skip the load; leaders
        # keep the original two lines, including map_location=DEVICE (R3: do not repoint
        # the data-state device mapping for this feature).
        if self._dataloader is not None:
            dataloader_state = torch.load(dataloader_path, map_location=DEVICE)
            self._dataloader.load_state_dict(dataloader_state)

    def _setup_hooks(self, hooks_config: HooksConfig) -> HooksConfig:
        for stage in HookStage:
            hooks = hooks_config.get_hooks(stage)
            for hook in hooks:
                if isinstance(hook, (TrainStepHook, CheckpointHook)):
                    hook.connect_trainer(self)
        return hooks_config

    def _setup_env(self):
        if os.getenv("XTUNER_GC_ENABLE", "0") == "0":
            gc.disable()
        os.environ["TOKENIZERS_PARALLELISM"] = "true"

        log_str = "\n============XTuner Training Environment============\n"
        env = {
            "XTUNER_DETERMINISTIC": os.getenv("XTUNER_DETERMINISTIC"),
            "XTUNER_GC_ENABLE": os.getenv("XTUNER_GC_ENABLE"),
            "XTUNER_DISABLE_NUMA": os.getenv("XTUNER_DISABLE_NUMA"),
            "XTUNER_FILE_OPEN_CONCURRENCY": os.getenv("XTUNER_FILE_OPEN_CONCURRENCY"),
            "XTUNER_TOKENIZE_CHUNK_SIZE": os.getenv("XTUNER_TOKENIZE_CHUNK_SIZE"),
            "XTUNER_TOKENIZE_WORKERS": os.getenv("XTUNER_TOKENIZE_WORKERS"),
            "XTUNER_ACTIVATION_OFFLOAD": os.getenv("XTUNER_ACTIVATION_OFFLOAD"),
            "XTUNER_USE_FA3": os.getenv("XTUNER_USE_FA3"),
            "XTUNER_DISPATCHER_DEBUG": os.getenv("XTUNER_DISPATCHER_DEBUG"),
            "XTUNER_ROUTER_DEBUG": os.getenv("XTUNER_ROUTER_DEBUG"),
            "XTUNER_DECORD_VIDEO_THREADS": os.getenv("XTUNER_DECORD_VIDEO_THREADS"),
            "XTUNER_USE_CUTLASS_GROUP_GEMM": os.getenv("XTUNER_USE_CUTLASS_GROUP_GEMM"),
            "GROUPED_GEMM_USE_CUTLASS": os.getenv("GROUPED_GEMM_USE_CUTLASS"),
            "XTUNER_USE_NATIVE_RMSNORM": os.getenv("XTUNER_USE_NATIVE_RMSNORM"),
            "XTUNER_SM_MARGIN": os.getenv("XTUNER_SM_MARGIN"),
            "XTUNER_RL_FP8_QUANTIZE_IN_BF16": os.getenv("XTUNER_RL_FP8_QUANTIZE_IN_BF16"),
        }

        for k, v in env.items():
            log_str += f"{k}: {v}\n"
        log_str += "=================================================="
        log_rank0.info(log_str)

    def _print_training_config(self):
        if self._config is not None and self.rank == 0:
            config_str = self._config.model_dump_json(
                indent=2,
                # Printing `dataset_cfg` and `dataloader_cfg` would take up a huge amount of space and make
                # the logs unreadable, so the trainer only prints the model-related configuration.
                exclude={"dataset_cfg", "dataloader_cfg"},
                serialize_as_any=True,
            )
            logger.info(f"Training config: {config_str}")

    def _resolve_deprecate_compile_cfg(self, model_cfg: XTunerBaseModelConfig, fsdp_cfg: FSDPConfig):
        log_rank0.warning(
            "FSDPConfig.torch_compile is deprecated, and will be removed in version 1.1.0. "
            "Please use XTunerBaseModelConfig.compile_cfg to control whether to use torch.compile for the model"
        )
        if not fsdp_cfg.torch_compile:
            log_rank0.warning("FSDPConfig.torch_compile is set to False, setting model_cfg.compile_cfg to False.")
            model_cfg.compile_cfg = False
