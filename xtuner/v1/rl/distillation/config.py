from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, cast

from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, model_validator

from xtuner.v1.config.fsdp import FSDPConfig
from xtuner.v1.data_proto.rl_data import SampleParams
from xtuner.v1.model.base import TransformerConfig
from xtuner.v1.model.compose.base import BaseComposeConfig
from xtuner.v1.rl.loss.distillation_loss import DistillationLossConfig
from xtuner.v1.rl.model_utils import normalize_frozen_fsdp_cfg


if TYPE_CHECKING:
    from xtuner.v1.train.rl_trainer import BaseRLTrainerConfig

    from .rollout_teacher_manager import RolloutTeacherScorer
    from .train_teacher_manager import TrainTeacherManager


def validate_opd_sample_params(sample_params: SampleParams) -> None:
    """Validate Student sampling required by sampled-token PG-OPD."""
    identity_sampling_params: dict[str, Any] = {
        "temperature": 1.0,
        "top_p": 1.0,
        "top_k": 0,
        "repetition_penalty": 1.0,
        "presence_penalty": 0.0,
        "frequency_penalty": 0.0,
        "min_tokens": 0,
    }
    non_identity_params = {
        name: getattr(sample_params, name)
        for name, expected in identity_sampling_params.items()
        if getattr(sample_params, name) != expected
    }
    if non_identity_params:
        raise ValueError(f"PG-OPD requires identity student sampling, got {non_identity_params}")
    if not sample_params.return_logprob or not sample_params.return_token_ids:
        raise ValueError("PG-OPD requires return_logprob=True and return_token_ids=True")


class RolloutTeacherLaunchConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model_path: str | Path
    num_workers: int = Field(default=1, gt=0)
    server_port: int = Field(gt=0, le=65535)
    dtype: Literal["auto", "float16", "bfloat16"] = "bfloat16"
    tensor_parallel_size: int = Field(default=1, gt=0)
    expert_parallel_size: int = Field(default=1, gt=0)
    context_length: int | None = Field(default=None, gt=0)
    max_batch_size: int | None = Field(default=None, gt=0)
    log_level: Literal["critical", "error", "warning", "info", "debug"] | None = None
    chunked_prefill_size: int | None = Field(default=4096, gt=0)
    max_prefill_token_num: int | None = Field(default=4096, gt=0)
    gpu_memory_utilization: float = Field(default=0.6, gt=0.0, le=1.0)


class RolloutTeacherConfig(BaseModel):
    """Teacher served by an external rollout/inference engine."""

    model_config = ConfigDict(extra="forbid")

    name: str
    num_replicas: int = Field(default=1, gt=0)
    endpoints: list[str] = Field(default_factory=list)
    api_key: str | None = None
    request_timeout_s: float = Field(default=1200.0, gt=0.0)
    max_retry_per_sample: int = Field(default=2, ge=0)
    max_concurrency: int = Field(default=128, gt=0)
    enable_prefix_caching: bool = False
    launch_config: RolloutTeacherLaunchConfig | None = None

    @model_validator(mode="after")
    def validate_endpoints(self) -> RolloutTeacherConfig:
        if self.launch_config is None and not self.endpoints:
            raise ValueError(f"Rollout Teacher {self.name!r} requires at least one endpoint")
        return self


def _is_explicit_compile_enabled(compile_cfg: Any) -> bool:
    return compile_cfg is True or (isinstance(compile_cfg, dict) and len(compile_cfg) > 0)


def _is_compile_enabled(compile_cfg: Any) -> bool:
    return compile_cfg is None or _is_explicit_compile_enabled(compile_cfg)


class TrainTeacherConfig(BaseModel):
    """Frozen Teacher loaded and executed by each training worker."""

    model_config = ConfigDict(extra="forbid", arbitrary_types_allowed=True)

    name: str
    model_path: str | Path
    model_cfg: TransformerConfig | BaseComposeConfig
    fsdp_cfg: FSDPConfig | None = None
    residency: Literal["cpu", "disk"] = "cpu"
    dynamic_pack_padding: bool = False

    @model_validator(mode="after")
    def enforce_frozen_fsdp_config(self) -> TrainTeacherConfig:
        # Teachers built on the train engine are always frozen: normalize FSDPConfig
        # to force requires_grad=False and disable text/vision activation recompute
        # (FSDPConfig defaults both ratios to 1.0). Disk-resident Teachers also drop
        # cpu_offload so weights load straight to GPU.
        explicit_fsdp_compile = (
            self.fsdp_cfg is not None
            and "torch_compile" in self.fsdp_cfg.model_fields_set
            and bool(self.fsdp_cfg.torch_compile)
        )
        fsdp_compile_disabled = self.fsdp_cfg is not None and not self.fsdp_cfg.torch_compile
        fsdp_cfg = normalize_frozen_fsdp_cfg(self.fsdp_cfg)
        if self.residency == "disk" and fsdp_cfg.cpu_offload:
            fsdp_cfg = fsdp_cfg.model_copy(update={"cpu_offload": False})
        if self.dynamic_pack_padding:
            fsdp_cfg = self._validate_dynamic_pack_padding(
                fsdp_cfg,
                explicit_fsdp_compile=explicit_fsdp_compile,
                fsdp_compile_disabled=fsdp_compile_disabled,
            )
        self.fsdp_cfg = fsdp_cfg
        return self

    def _validate_dynamic_pack_padding(
        self,
        fsdp_cfg: FSDPConfig,
        *,
        explicit_fsdp_compile: bool,
        fsdp_compile_disabled: bool,
    ) -> FSDPConfig:
        sub_cfgs = (
            (self.model_cfg.text_config, self.model_cfg.vision_config, self.model_cfg.projector_config)
            if isinstance(self.model_cfg, BaseComposeConfig)
            else ()
        )
        for cfg in (self.model_cfg, *sub_cfgs):
            if cfg.float8_cfg is not None and bool(cfg.float8_cfg.enable_float8):
                raise ValueError(
                    f"TrainTeacherConfig {self.name!r} with dynamic_pack_padding=True does not support Float8 "
                    "(e.g. tile-wise Float8 triggers per-shape Triton recompilation); "
                    "set dynamic_pack_padding=False or disable Float8."
                )
            attn_impl = getattr(cfg, "attn_impl", None) or getattr(getattr(cfg, "attention", None), "attn_impl", None)
            if attn_impl == "flex_attention":
                raise ValueError(
                    f"TrainTeacherConfig {self.name!r} with dynamic_pack_padding=True does not support "
                    "flex_attention (compiled with dynamic=False); use flash_attention or set "
                    "dynamic_pack_padding=False."
                )

        top_compile = getattr(self.model_cfg, "compile_cfg", False)
        top_compile_enabled = _is_explicit_compile_enabled(top_compile) or (
            top_compile is None and not fsdp_compile_disabled
        )
        if top_compile is False:
            sub_compile_enabled = False
        elif top_compile is None:
            sub_compile_enabled = any(
                _is_explicit_compile_enabled(getattr(sub_cfg, "compile_cfg", False)) for sub_cfg in sub_cfgs
            )
        else:
            sub_compile_enabled = any(
                _is_compile_enabled(getattr(sub_cfg, "compile_cfg", False)) for sub_cfg in sub_cfgs
            )

        if explicit_fsdp_compile or top_compile_enabled or sub_compile_enabled:
            raise ValueError(
                f"TrainTeacherConfig {self.name!r} with dynamic_pack_padding=True does not support torch.compile; "
                "set model_cfg.compile_cfg=False and fsdp_cfg.torch_compile=False, "
                "or set dynamic_pack_padding=False."
            )

        if fsdp_compile_disabled and top_compile is None:
            self.model_cfg = self.model_cfg.model_copy(update={"compile_cfg": False}, deep=True)
        elif isinstance(self.model_cfg, BaseComposeConfig):
            self.model_cfg = self.model_cfg.model_copy(deep=True)
        return fsdp_cfg.model_copy(update={"torch_compile": False})


TeacherConfig = RolloutTeacherConfig | TrainTeacherConfig


class TeacherTargetConfig(BaseModel):
    """Configuration for the output protocol requested from a Teacher."""

    model_config = ConfigDict(extra="forbid")

    mode: Literal["sampled_token", "topk"]
    top_k: int | None = Field(default=None, gt=0)

    @model_validator(mode="after")
    def validate_target_config(self) -> TeacherTargetConfig:
        if self.mode == "topk" and self.top_k is None:
            raise ValueError("top_k is required for top-k Teacher targets")
        if self.mode == "sampled_token" and self.top_k is not None:
            raise ValueError("top_k is only valid for top-k Teacher targets")
        return self

    @property
    def uses_sampled_token_targets(self) -> bool:
        return self.mode == "sampled_token"

    @property
    def uses_topk_targets(self) -> bool:
        return self.mode == "topk"


class RolloutTeacherScorerConfig(BaseModel):
    """Serializable configuration used to build a rollout Teacher scorer."""

    model_config = ConfigDict(extra="forbid")

    teachers: list[RolloutTeacherConfig] = Field(min_length=1)
    data_source_teacher_map: dict[str, str] = Field(min_length=1)
    target_config: TeacherTargetConfig

    @model_validator(mode="after")
    def validate_config(self) -> RolloutTeacherScorerConfig:
        teacher_names_list = [teacher.name for teacher in self.teachers]
        if len(teacher_names_list) != len(set(teacher_names_list)):
            raise ValueError("Rollout Teacher names must be unique")
        teacher_names = set(teacher_names_list)
        unknown_teachers = set(self.data_source_teacher_map.values()) - teacher_names
        if unknown_teachers:
            raise ValueError(f"data_source_teacher_map references unknown teachers: {sorted(unknown_teachers)}")
        return self

    def build(self, *, defers_to_filter: bool, image_token_id: int | None = None) -> RolloutTeacherScorer:
        from .rollout_teacher_manager import RolloutTeacherScorer

        return RolloutTeacherScorer.from_config(self, defers_to_filter=defers_to_filter, image_token_id=image_token_id)


class TrainTeacherManagerConfig(BaseModel):
    """Serializable configuration used to build a training Teacher manager."""

    model_config = ConfigDict(extra="forbid", arbitrary_types_allowed=True)

    teachers: list[TrainTeacherConfig] = Field(min_length=1)
    data_source_teacher_map: dict[str, str] = Field(min_length=1)
    target_config: TeacherTargetConfig
    prefetch: bool = True

    @model_validator(mode="after")
    def validate_config(self) -> TrainTeacherManagerConfig:
        teacher_names_list = [teacher.name for teacher in self.teachers]
        if len(teacher_names_list) != len(set(teacher_names_list)):
            raise ValueError("Train Teacher names must be unique")
        teacher_names = set(teacher_names_list)
        unknown_teachers = set(self.data_source_teacher_map.values()) - teacher_names
        if unknown_teachers:
            raise ValueError(f"data_source_teacher_map references unknown teachers: {sorted(unknown_teachers)}")
        return self

    @property
    def teacher_index_by_data_source(self) -> dict[str, int]:
        teacher_index_by_name = {teacher.name: index for index, teacher in enumerate(self.teachers)}
        return {
            data_source: teacher_index_by_name[teacher_name]
            for data_source, teacher_name in self.data_source_teacher_map.items()
        }

    def build(self, *, chunk_size: int | None) -> TrainTeacherManager:
        from .train_teacher_manager import TrainTeacherManager

        return TrainTeacherManager(self, chunk_size=chunk_size)


class DistillationConfig(BaseModel):
    """Distillation objective, Teacher runtimes, and data-source routing."""

    model_config = ConfigDict(extra="forbid", arbitrary_types_allowed=True)

    loss_config: DistillationLossConfig
    teachers: list[TeacherConfig] = Field(min_length=1)
    data_source_teacher_map: dict[str, str] = Field(min_length=1)
    train_teacher_prefetch: bool = True
    _teacher_index_by_data_source: dict[str, int] = PrivateAttr(default_factory=dict)

    @model_validator(mode="after")
    def validate_config(self) -> DistillationConfig:
        teacher_names = [teacher.name for teacher in self.teachers]
        if len(teacher_names) != len(set(teacher_names)):
            raise ValueError("Distillation teacher names must be unique")
        unknown_teachers = set(self.data_source_teacher_map.values()) - set(teacher_names)
        if unknown_teachers:
            raise ValueError(f"data_source_teacher_map references unknown teachers: {sorted(unknown_teachers)}")

        teacher_types = {type(teacher) for teacher in self.teachers}
        if len(teacher_types) != 1:
            raise ValueError(
                "Distillation requires all teachers to use the same runtime type; "
                "mixing RolloutTeacherConfig and TrainTeacherConfig is not supported"
            )
        teacher_index_by_name = {teacher.name: index for index, teacher in enumerate(self.teachers)}
        self._teacher_index_by_data_source = {
            data_source: teacher_index_by_name[teacher_name]
            for data_source, teacher_name in self.data_source_teacher_map.items()
        }
        return self

    @property
    def rollout_teachers(self) -> list[RolloutTeacherConfig]:
        return [teacher for teacher in self.teachers if isinstance(teacher, RolloutTeacherConfig)]

    @property
    def train_teachers(self) -> list[TrainTeacherConfig]:
        return [teacher for teacher in self.teachers if isinstance(teacher, TrainTeacherConfig)]

    @property
    def teacher_index_by_data_source(self) -> dict[str, int]:
        return self._teacher_index_by_data_source

    @property
    def teacher_target_config(self) -> TeacherTargetConfig:
        return TeacherTargetConfig(
            mode="topk" if self.loss_config.uses_topk_targets else "sampled_token",
            top_k=self.loss_config.top_k if self.loss_config.uses_topk_targets else None,
        )

    @property
    def rollout_teacher_scorer_config(self) -> RolloutTeacherScorerConfig | None:
        if not self.rollout_teachers:
            return None
        return RolloutTeacherScorerConfig(
            teachers=list(self.rollout_teachers),
            data_source_teacher_map=dict(self.data_source_teacher_map),
            target_config=self.teacher_target_config,
        )

    @property
    def train_teacher_manager_config(self) -> TrainTeacherManagerConfig | None:
        if not self.train_teachers:
            return None
        return TrainTeacherManagerConfig(
            teachers=list(self.train_teachers),
            data_source_teacher_map=dict(self.data_source_teacher_map),
            target_config=self.teacher_target_config,
            prefetch=self.train_teacher_prefetch,
        )

    def validate_student_model(self, student_model_cfg: TransformerConfig | BaseComposeConfig) -> None:
        """Validate contracts that require both Student and TrainTeacher
        configs."""
        if not self.train_teachers:
            return
        student_lm_cfg = (
            student_model_cfg.text_config if isinstance(student_model_cfg, BaseComposeConfig) else student_model_cfg
        )
        student_vocab_size = cast(TransformerConfig, student_lm_cfg).vocab_size
        for teacher in self.train_teachers:
            teacher_lm_cfg = (
                teacher.model_cfg.text_config
                if isinstance(teacher.model_cfg, BaseComposeConfig)
                else teacher.model_cfg
            )
            teacher_vocab_size = cast(TransformerConfig, teacher_lm_cfg).vocab_size
            if teacher_vocab_size != student_vocab_size:
                raise ValueError(
                    f"distillation teacher {teacher.name!r} vocab_size={teacher_vocab_size} does not match "
                    f"student vocab_size={student_vocab_size}"
                )

    def validate_trainer(self, trainer_cfg: BaseRLTrainerConfig) -> None:
        """Validate contracts that span the distillation and trainer
        configs."""
        if trainer_cfg.train_worker_cfg.loss_cfg != self.loss_config:
            raise ValueError("train_worker_cfg.loss_cfg must be distillation_config.loss_config")

        self.validate_student_model(trainer_cfg.train_worker_cfg.model_cfg)

        if not self.loss_config.uses_sampled_token_targets and self.loss_config.tool_protocol_mode == "off":
            return

        tasks = trainer_cfg.agent_loop_manager_cfg.tasks
        task_configs = tasks if isinstance(tasks, list) else [tasks]
        if self.loss_config.tool_protocol_mode != "off":
            if not any(
                getattr(task.agent_loop_config, "glm_tool_protocol_mode", "off") != "off"
                and task.agent_loop_config.mode == "train"
                for task in task_configs
            ):
                raise ValueError(
                    "Tool protocol auditing requires glm_tool_protocol_mode in ('audit', 'mask') "
                    "on at least one training task"
                )
            return
        for task in task_configs:
            sample_params = task.agent_loop_config.sample_params
            if sample_params is None:
                raise ValueError(
                    f"Task {task.task_name!r} must configure sample_params for sampled-token distillation"
                )
            try:
                validate_opd_sample_params(sample_params)
            except ValueError as exc:
                raise ValueError(f"Invalid sample_params for task {task.task_name!r}: {exc}") from exc

    def resolve_teacher_endpoints(
        self,
        endpoint_map: dict[str, list[str]],
    ) -> DistillationConfig:
        teachers = [
            teacher
            if not isinstance(teacher, RolloutTeacherConfig) or teacher.launch_config is None
            else teacher.model_copy(update={"endpoints": endpoint_map.get(teacher.name, [])})
            for teacher in self.teachers
        ]
        missing_endpoints = [
            teacher.name for teacher in teachers if isinstance(teacher, RolloutTeacherConfig) and not teacher.endpoints
        ]
        if missing_endpoints:
            raise ValueError(f"Rollout Teachers have no resolved endpoints: {missing_endpoints}")
        return self.model_copy(update={"teachers": teachers})
