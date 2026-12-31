"""Single-role training lifecycle shared by the actor and critic workers."""

from __future__ import annotations

import contextlib
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, Literal, cast

import torch
import torch.distributed as dist

from xtuner.v1.model.base import ModelItem
from xtuner.v1.rl.loss import BaseRLLossConfig
from xtuner.v1.train.trainer import LoadCheckpointConfig
from xtuner.v1.utils import get_device, get_device_memory_stats, get_torch_device_module

from .pack import default_tree_pad_align
from .train_batch import PackSpec


DEVICE = get_device()
DEVICE_MODULE = get_torch_device_module()

if TYPE_CHECKING:
    from logging import Logger

    from torch.distributed.device_mesh import DeviceMesh

    from xtuner.v1.data_proto.sequence_context import SequenceContext
    from xtuner.v1.engine.train_engine import TrainEngine
    from xtuner.v1.loss import BaseLossContext

    from .train_batch import TrainBatch
    from .worker import WorkerLogItem, WorkerTrainLogItem

RoleName = Literal["actor", "critic"]

# One prepared (seq_ctx, loss_ctx dict) pair per pack; roles build the dict
# (e.g. ``{"lm": ctx}`` or ``{"lm": ctx, "mtp": [depth ctxs]}``) before handing
# the step to ``_train_update``.
_PackItem = tuple["SequenceContext", dict[str, "BaseLossContext"]]


def _model_sub_configs(model_cfg: Any) -> list[Any]:
    sub_cfgs = [model_cfg]
    for name in ("text_config", "vision_config", "projector_config"):
        sub_cfg = getattr(model_cfg, name, None)
        if sub_cfg is not None:
            sub_cfgs.append(sub_cfg)
    return sub_cfgs


def _has_torch_compile_enabled(model_cfg: Any) -> bool:
    if hasattr(model_cfg, "compile_cfg") and model_cfg.compile_cfg is False:
        return False
    for cfg in _model_sub_configs(model_cfg):
        if not hasattr(cfg, "compile_cfg"):
            continue
        compile_cfg = cfg.compile_cfg
        if compile_cfg is None or compile_cfg is True or (isinstance(compile_cfg, dict) and compile_cfg):
            return True
    return False


def _has_float8_enabled(model_cfg: Any) -> bool:
    for cfg in _model_sub_configs(model_cfg):
        float8_cfg = getattr(cfg, "float8_cfg", None)
        if float8_cfg is not None and bool(getattr(float8_cfg, "enable_float8", False)):
            return True
    return False


@dataclass(frozen=True)
class RoleContext:
    """Process-local dependencies handed to a role at construction.

    Args:
        data_mesh (DeviceMesh): Data/sequence-parallel mesh owned by the host.
        device (torch.device): Compute device of the role engine.
        rank (int): Global process rank.
        seed (int): Shared training seed for deterministic pass ordering.
        logger (Logger): Process logger.
        log_dir (Path | None): Experiment log directory used by profiling.
    """

    data_mesh: DeviceMesh
    device: torch.device
    rank: int
    seed: int
    logger: Logger
    log_dir: Path | None


def resolve_dynamic_tree_pad_align(
    config: Any,
    *,
    pack_max_length: int | None = None,
    sp_size: int | None = None,
) -> int | None:
    """Return the coarse-bucket alignment for tree packs when dynamic padding
    is safe."""
    if config is None or getattr(config, "pack_strategy", "legacy") != "tree":
        return None
    model_cfg = getattr(config, "model_cfg", None)
    if model_cfg is None:
        return None
    text_cfg = model_cfg.text_config if hasattr(model_cfg, "text_config") else model_cfg
    fsdp_cfg = getattr(config, "fsdp_cfg", None)
    compile_enabled = (
        False
        if fsdp_cfg is not None and not getattr(fsdp_cfg, "torch_compile", True)
        else _has_torch_compile_enabled(model_cfg)
    )
    if compile_enabled or _has_float8_enabled(model_cfg) or getattr(text_cfg, "dispatcher", None) == "agrs":
        return None
    max_len = pack_max_length if pack_max_length is not None else getattr(config, "pack_max_length", None)
    if type(max_len) is not int or max_len <= 0:
        return None
    if sp_size is None:
        cfg_sp = getattr(config, "sp_size", 1)
        sp_size = cfg_sp if type(cfg_sp) is int and cfg_sp > 0 else 1
    return default_tree_pad_align(max_len, sp_size)


class RoleWorker(ABC):
    """One role's engine, scheduler, update counters and placement facts.

    A role owns only its own engine. It does not hold the host or read the
    host's batch cache: every fit/collect call receives the ``TrainBatch``
    explicitly. Model/optimizer placement is recorded per role and only moved
    through the onload/offload methods below.
    """

    role_name: ClassVar[RoleName]

    engine: TrainEngine
    lr_scheduler: torch.optim.lr_scheduler.LRScheduler | None = None
    # ``finalize_metrics`` is only defined on RL loss configs.
    loss_cfg: BaseRLLossConfig | None = None

    def __init__(self, config: Any, ctx: RoleContext) -> None:
        self.config = config
        self.data_mesh = ctx.data_mesh
        self.sp_mesh = ctx.data_mesh["sp"]
        self.device = ctx.device
        self.rank = ctx.rank
        self.seed = ctx.seed
        self.logger = ctx.logger
        self.log_dir = ctx.log_dir
        # Placement facts updated by the granular move methods below.
        self._model_on_device = True
        self._optimizer_on_device = True
        self._global_train_step = 0

    @property
    def model_on_device(self) -> bool:
        """Whether the role model currently resides on the compute device."""
        return self._model_on_device

    @property
    def optimizer_on_device(self) -> bool:
        """Whether the role optimizer state currently resides on the compute
        device."""
        return self._optimizer_on_device

    def require_model_residency(self) -> None:
        """Fail fast when the role model is not resident for a forward pass."""
        if not self._model_on_device:
            raise RuntimeError(f"{self.role_name} model is not on the compute device")

    def require_train_residency(self) -> None:
        """Fail fast when either the model or optimizer is off the compute
        device."""
        self.require_model_residency()
        if not self._optimizer_on_device:
            raise RuntimeError(f"{self.role_name} optimizer is not on the compute device")

    def onload(self) -> None:
        """Move model + optimizer to the compute device as a whole."""
        self.onload_model()
        self.onload_optimizer()

    def offload(self) -> None:
        """Move model + optimizer to the CPU as a whole."""
        self.offload_optimizer()
        self.offload_model()

    def log_gpu_memory(self, event: str) -> None:
        if self.device.type != "cuda":
            return
        free, total = torch.cuda.mem_get_info(self.device)
        self.logger.info(
            f"[GPU memory] event={event}, rank={self.rank}, device={self.device}, "
            f"free={free / 1024**3:.2f}GiB, total={total / 1024**3:.2f}GiB, "
            f"used={(total - free) / 1024**3:.2f}GiB, "
            f"allocated={torch.cuda.memory_allocated(self.device) / 1024**2:.2f}MiB, "
            f"reserved={torch.cuda.memory_reserved(self.device) / 1024**2:.2f}MiB"
        )

    def onload_model(self) -> bool:
        """Move the model to the compute device; return whether it moved."""
        moved = self.engine.put_model_to_device(self.device)
        if not moved:
            self.logger.info("Skip model onload because model placement is unchanged.")
        self._model_on_device = True
        self.log_gpu_memory("model onloaded")
        return moved

    def onload_optimizer(self) -> bool:
        """Move the optimizer to the compute device; return whether it
        moved."""
        moved = self.engine.put_optimizer_to_device(self.device)
        if not moved:
            self.logger.info("Skip optimizer onload because no optimizer state needs to be moved.")
        self._optimizer_on_device = True
        return moved

    def offload_model(self) -> bool:
        """Move the model to the CPU; return whether it moved."""
        moved = self.engine.put_model_to_device("cpu")
        self._model_on_device = False
        if not moved:
            self.logger.info("Skip model offload because model placement is unchanged.")
            return False
        DEVICE_MODULE.empty_cache()
        self.logger.info(f"Offloaded model to CPU. {get_device_memory_stats(unit='MB', as_str=True)}")
        self.log_gpu_memory("model offloaded")
        return True

    def offload_optimizer(self) -> bool:
        """Move the optimizer to the CPU; return whether it moved."""
        moved = self.engine.put_optimizer_to_device("cpu")
        self._optimizer_on_device = False
        DEVICE_MODULE.empty_cache()
        if not moved:
            self.logger.info("Skip optimizer offload because no optimizer state needs to be moved.")
            return False
        self.logger.info(f"Offloaded optimizer to CPU. {get_device_memory_stats(unit='MB', as_str=True)}")
        return True

    @abstractmethod
    def fit(self, batch: TrainBatch) -> WorkerLogItem:
        """Train one round on the complete local batch.

        Args:
            batch (TrainBatch): The batch installed by the worker.

        Returns:
            WorkerLogItem: Role training metrics.
        """

    def save(self, path: Path, no_save_optimizer: bool = False) -> None:
        """Save the role checkpoint under ``path``.

        Args:
            path (Path): Role directory chosen by the host (``actor``/``critic``).
            no_save_optimizer (bool): Skip optimizer state.

        Returns:
            None
        """
        self.engine.save_dcp(weights_dir=path, save_optimizer=not no_save_optimizer)
        path.mkdir(parents=True, exist_ok=True)
        rng_state: dict[str, object] = {"torch": torch.get_rng_state()}
        if torch.cuda.is_initialized():
            rng_state["cuda"] = torch.cuda.get_rng_state_all()
        torch.save(rng_state, path / f"rng_state_rank{self.rank}.pt")
        if self.rank == 0:
            torch.save(
                {
                    "global_train_step": self._global_train_step,
                    "scheduler": self.lr_scheduler.state_dict() if self.lr_scheduler is not None else None,
                    # LambdaLR.state_dict does not store the lambda closure; persist its definition too.
                    "scheduler_config": self._scheduler_config(),
                },
                path / "role_state.pt",
            )

    def resume(self, path: Path, cfg: LoadCheckpointConfig) -> None:
        """Restore the role checkpoint under ``path``.

        Args:
            path (Path): Role directory chosen by the host.
            cfg (LoadCheckpointConfig): Optimizer/scheduler loading switches.

        Returns:
            None
        """
        if not (path / ".metadata").is_file():
            raise FileNotFoundError(f"Checkpoint at {path} has no DCP metadata.")
        initial_lrs = self.lr_scheduler.get_last_lr() if self.lr_scheduler is not None else None
        self.engine.load_dcp(
            weights_dir=path,
            load_states=cfg.load_optimizer_states,
            load_args=cfg.load_optimizer_args,
        )
        state_file = path / "role_state.pt"
        if not state_file.is_file():
            raise FileNotFoundError(f"Role checkpoint at {path} has no role_state.pt.")
        state = torch.load(state_file, weights_only=True)
        if cfg.load_scheduler and self.lr_scheduler is not None:
            if state["scheduler_config"] != self._scheduler_config():
                raise ValueError("Scheduler configuration changed; explicitly choose load_scheduler=False")
            self.lr_scheduler.load_state_dict(state["scheduler"])
        self._global_train_step = state["global_train_step"]
        if self.lr_scheduler is not None:
            lrs = cast(list[float], self.lr_scheduler.get_last_lr() if cfg.load_scheduler else initial_lrs)
            for group, lr in zip(self.engine.optimizer.param_groups, lrs):
                group["lr"] = lr

        rng_file = path / f"rng_state_rank{self.rank}.pt"
        if not rng_file.is_file():
            raise FileNotFoundError(f"Role checkpoint at {path} has no rng_state_rank{self.rank}.pt.")
        rng_state = torch.load(rng_file, weights_only=True)
        torch.set_rng_state(rng_state["torch"])
        if "cuda" in rng_state and torch.cuda.is_initialized():
            torch.cuda.set_rng_state_all(rng_state["cuda"])

    def save_hf(self, hf_dir: Path, save_dtype: torch.dtype) -> None:
        """Save the role model in Hugging Face format under ``hf_dir``.

        Args:
            hf_dir (Path): Output directory.
            save_dtype (torch.dtype): Export dtype.

        Returns:
            None
        """
        # HF shard reconstruction uses the training process groups (NCCL).
        # The host must select this role before any parameter all-gather.
        self.require_model_residency()
        self.engine.save_hf(hf_dir=hf_dir, save_dtype=save_dtype)
        self.logger.info(f"In save_hf, before empty_cache. {get_device_memory_stats(unit='MB', as_str=True)}")
        DEVICE_MODULE.empty_cache()
        self.logger.info(f"In save_hf, after empty_cache. {get_device_memory_stats(unit='MB', as_str=True)}")

    def _scheduler_config(self) -> dict | None:
        if self.lr_scheduler is None:
            return None
        return {"lr_cfg": self.config.lr_cfg.model_dump(), "scheduler_steps": self.config.scheduler_steps}

    def _dynamic_tree_pad_align(self) -> int | None:
        """Return the coarse-bucket alignment for tree packs when dynamic
        padding is safe."""
        sp_mesh = getattr(self, "sp_mesh", None)
        try:
            sp_size = int(sp_mesh.size()) if sp_mesh is not None else 1
        except AttributeError:
            sp_size = 1
        return resolve_dynamic_tree_pad_align(getattr(self, "config", None), sp_size=sp_size)

    def _pack_spec(
        self,
        batch: TrainBatch,
        *,
        loss_keys: tuple[str, ...] | None = (),
        require_teacher_targets: bool = False,
        need_routed_experts: bool = False,
    ) -> PackSpec:
        """Declare this role's exact pack requirements.

        Args:
            batch (TrainBatch): Local batch whose position layout is used.
            loss_keys (tuple[str, ...] | None): Extra loss fields every pack must carry;
                ``()`` keeps only ``shifted_labels`` and ``None`` requests all fields.
            require_teacher_targets (bool): Fail fast on samples without Teacher targets.
            need_routed_experts (bool): Whether the role reads MoE routed experts.

        Returns:
            PackSpec: The role's pack requirements.
        """
        return PackSpec.from_model_cfg(
            self.config.model_cfg,
            need_routed_experts=need_routed_experts,
            offload_rollout_routed_experts=getattr(self.config, "offload_rollout_routed_experts", False),
            position_layout="mrope_3d" if batch.attrs["use_3d_position_ids"] else "2d",
            loss_keys=loss_keys,
            require_teacher_targets=require_teacher_targets,
            sp_mesh=self.sp_mesh,
            device=self.device,
            dynamic_tree_pad_align=self._dynamic_tree_pad_align(),
        )

    def _train_update(self, items: list[ModelItem]) -> WorkerTrainLogItem:
        """Run one optimizer update for an already calibrated step.

        Args:
            items (list[ModelItem]): Engine inputs of one optimizer step.

        Returns:
            WorkerTrainLogItem: Per-step training log item.
        """
        self._global_train_step += 1
        global_train_step = self._global_train_step

        # Make max_memory/reserved_memory below this step's peak instead of the
        # process-lifetime peak (~2us, no sync).
        DEVICE_MODULE.reset_peak_memory_stats()
        with self._maybe_profiling(global_train_step):
            train_step_info = self.engine.train_step(data_batches=items)
        grad_norm = self.engine.clip_grad_norm()
        applied = self.engine.step_optimizer(grad_norm)
        if applied and self.lr_scheduler is not None:
            self.lr_scheduler.step()

        engine_logs_info = dict(train_step_info.pop("logs_info"))  # type: ignore[misc]
        engine_extra_info = train_step_info.pop("extra_info")  # type: ignore[misc]
        train_step_info.pop("total_loss", None)  # type: ignore[misc]
        if hasattr(engine_extra_info, "get"):
            extra_info_dict = engine_extra_info.get()
        else:
            extra_info_dict = engine_extra_info
        extra_info_dict = {
            k: v.item() if isinstance(v, torch.Tensor) else v
            for k, v in extra_info_dict.items()
            if isinstance(v, (torch.Tensor, int, float))
        }
        if self.loss_cfg is not None:
            extra_info_dict = self.loss_cfg.finalize_metrics(extra_info_dict, DEVICE)
        extra_info_dict.update(self._extra_step_metrics())
        mem_stats = cast(dict[str, float], get_device_memory_stats(peak=True, unit="GB"))
        max_memory = mem_stats.get("torch_max_allocated", 0.0)
        reserved_memory = mem_stats.get("torch_max_reserved", 0.0)
        device_memory_metrics = {k: v for k, v in mem_stats.items() if not k.startswith("torch_")}

        train_log_item = cast(
            "WorkerTrainLogItem",
            {
                **engine_logs_info,
                **train_step_info,
                **extra_info_dict,
                "grad_norm": grad_norm.item(),
                "max_memory": max_memory,
                "reserved_memory": reserved_memory,
                **device_memory_metrics,
            },
        )
        memory_keys = {"max_memory", "reserved_memory", *device_memory_metrics}
        log_items = [
            f"{key}={value:.4f}" if isinstance(value, float) else f"{key}={value}"
            for key, value in train_log_item.items()
            if not key.startswith("reduced_train_policy_") and key != "max_ratio" and key not in memory_keys
        ]
        log_items.append(", ".join(f"{k}: {v:.2f} GB" for k, v in mem_stats.items()))
        log_str = ", ".join(log_items)
        self.logger.info(f"Rank{self.rank} GlobalStep {global_train_step}: {log_str}")
        return train_log_item

    def _maybe_profiling(self, global_train_step: int) -> Any:
        """Profile matching steps when the role enables profiling; no-op
        default."""
        return contextlib.nullcontext()

    def _extra_step_metrics(self) -> dict[str, float]:
        """Role-specific per-step metrics merged into the training log."""
        return {}

    def _masked_token_count(self, batch: TrainBatch, packs: list[list[int]]) -> int:
        """Count trainable tokens across all ranks for a set of packs.

        Args:
            batch (TrainBatch): The local batch.
            packs (list[list[int]]): Local pack indices.

        Returns:
            int: Global masked-token count.
        """
        local_tokens = batch.local_masked_token_count(packs)
        # NCCL-only process groups reject CPU tensors; keep it on the device.
        total = torch.tensor(float(local_tokens), device=self.device)
        if dist.is_available() and dist.is_initialized():
            dist.all_reduce(total, op=dist.ReduceOp.SUM)
        return int(total.item())
