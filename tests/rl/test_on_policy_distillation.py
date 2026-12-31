"""On-policy distillation tests.

Coverage map (one level per TestClass, one level per test):

- TestDistillationConfigValidation: config validation and launcher command building.
  - test_teacher_launcher_reads_distillation_config
  - test_sampled_token_sampling_is_validated_by_trainer_config
  - test_distillation_trainer_validation_handles_multiple_tasks
  - test_distillation_trainer_validation_rejects_missing_sample_params
  - test_distillation_trainer_validation_skips_sampling_constraints_for_topk
  - test_distillation_trainer_validation_rejects_mismatched_loss_config
- TestDistillationConfigProjection: config-to-worker/manager projection.
  - test_rollout_teacher_scorer_config_is_projected_from_distillation_config
  - test_train_teacher_config_is_not_forwarded_to_agent_loop_manager
- TestTrainTeacherConfig: TrainTeacherConfig FSDP constraints.
  - test_train_teacher_config_normalizes_frozen_fsdp_config
  - test_disk_teacher_ignores_fsdp_cpu_offload
- TestFrozenModelFSDPConfig: frozen model builder FSDP normalization.
  - test_build_frozen_model_entrypoints_disable_recompute_and_grad
- TestTrainTeacherManagerLifecycle: manager delegation of Teacher construction to the pool.
  - test_disk_teacher_is_not_built_during_manager_init
  - test_cpu_teacher_is_built_once_during_manager_init
- TestModelResidencyPool: onload/offload, prefetch, GC, timings and FP8 scale cache.
  - test_disk_models_are_released_after_each_callback
  - test_disk_model_is_released_when_callback_raises
  - test_gpu_resident_model_stays_on_device_across_with_model
  - test_unconsumed_prefetch_stops_worker
  - test_prefetch_different_index_while_pending_fails_fast
  - test_with_model_prefetch_next_runs_after_onload_and_outside_compute
  - test_with_model_accepts_omitted_timings
  - test_duplicate_entry_names_are_rejected
  - test_prefetch_result_is_consumed_by_model_factory
  - test_prefetch_failure_is_cleaned_up
  - test_prefetch_is_noop_for_cpu_and_disabled_entries
  - test_prefetch_fallback_loads_directly
  - test_offload_all_to_cpu_and_release_all
  - test_lifecycle_timings_are_recorded_for_every_teacher
  - test_fp8_scales_are_cached_and_reattached_across_onloads
  - test_fp8_scale_onload_recomputes_on_mismatched_weights
  - test_fp8_precompute_skipped_when_scale_cache_exists
- TestDeviceMeshReuse: cached DeviceMesh reuse across repeated FSDP rebuilds
  and distributed re-initialization.
  - test_get_device_mesh_reuses_same_topology_and_resets_across_dist_reinit
  - test_disk_teacher_lifecycle_reuses_dense_and_moe_device_meshes_across_rebuilds
  - test_xtuner_v1_uses_cached_get_device_mesh
- TestCollectTargets: Teacher grouping, chunked forwards and compact targets written
  into TrainBatch (sampled/top-k, SP gather, dummy packs, lazy visual refs),
  including dynamic pad / shrunk dummy / KDA FLA / torch.compile / AGRS guards.
  - test_collect_targets_writes_compact_targets_for_sampled_and_topk
  - test_collect_targets_gathers_sp_shards_and_trims_padding
  - test_collect_targets_runs_dummy_pack_for_zero_hit_rank
  - test_only_llm_forward_composed_teacher_is_plain_text_and_fails_fast_on_pixels
  - test_collect_targets_resolves_visuals_lazily_per_chunk
  - test_collect_targets_topk_257_allows_zero_hit_and_hit_ranks
  - test_collect_targets_device_conflicts_fail_fast
  - test_devices_match_handles_cuda_current_device_alias
  - test_collect_targets_skips_all_when_no_rank_hits_any_teacher
  - test_collect_targets_sp_gathers_odd_length_topk_with_3d_batch
  - test_collect_targets_sp_dummy_lengths
  - test_collect_targets_dynamic_pad_262k_sp_and_dummy
  - test_kda_fla_sp_floor_runtime_and_guards
  - test_float8_teacher_falls_back_to_fixed_pack_max_length
  - test_torch_compile_teacher_fixed_length_fallback_semantics
  - test_collect_targets_pack_align_keeps_fixed_and_dynamic_teacher_lengths
  - test_compose_without_outer_compile_cfg_checks_text_config
  - test_agrs_teacher_falls_back_to_fixed_pack_max_length
- TestDistillationLossMetrics: loss kwargs plumbing and metric finalization.
  - test_distillation_loss_kwargs_carry_teacher_indices
  - test_distillation_loss_kwargs_split_teacher_indices_with_ignore_padding
  - test_distillation_loss_finalizes_policy_and_distillation_keys
- TestRolloutTeacherClient: Teacher HTTP client response parsing and retries.
  - test_compute_sampled_token_logprobs_uses_current_interface
  - test_malformed_sampled_response_becomes_failed_state
  - test_sampled_response_rejects_non_numeric_logprob
  - test_malformed_topk_responses_become_failed_states
  - test_invalid_topk_response_is_retried_before_success
- TestSkipUnusedOldLogprobs: opt-in skip_unused_old_logprobs switch,
  ActorWorker.fit skip/fallback, and Direct GKD numerical equivalence.
  - test_skip_unused_old_logprobs_gate_conditions
  - test_actor_worker_fit_respects_skip_unused_old_logprobs
  - test_direct_gkd_loss_and_grad_identical_without_old_logprobs
"""

import ast
import gc
import tempfile
import threading
import unittest
import weakref
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import torch
import torch.distributed as dist
from torch.distributed.tensor import DTensor

from recipe.on_policy_distillation.build_teacher_server_commands import (
    build_teacher_launch_server_commands,
)
from xtuner.v1.config import FSDPConfig
from xtuner.v1.data_proto.rl_data import RolloutState, SampleParams, Status
from xtuner.v1.loss import LogProbConfig
from xtuner.v1.model import Qwen3Dense4BConfig, Qwen3MoE30BA3Config
from xtuner.v1.model.compose.base import BaseComposeModel
from xtuner.v1.model.compose.qwen3_vl import Qwen3VLDense4BConfig
from xtuner.v1.module.attention import MHAConfig
from xtuner.v1.rl import model_utils as model_utils_module
from xtuner.v1.rl.distillation import (
    DistillationConfig,
    DistillationTrainerAdapter,
    RolloutTeacherClient,
    RolloutTeacherConfig,
    TeacherTargetConfig,
    TrainTeacherConfig,
    TrainTeacherManager,
    TrainTeacherManagerConfig,
    TrainTeacherTimings,
)
from xtuner.v1.rl.distillation.train_teacher_manager import _devices_match
from xtuner.v1.rl.loss import (
    DistillationLossConfig,
    DistillationLossContext,
    DistillationLossKwargs,
    GRPOLossConfig,
    OrealLossConfig,
)
from xtuner.v1.rl.model_utils import (
    ModelResidencyPool,
    ModelResidencyTimings,
    ResidencyEntry,
    build_frozen_model,
    build_frozen_model_shell,
)
from xtuner.v1.rl.rollout_is import RolloutImportanceSampling
from xtuner.v1.rl.trainer import actor_worker as actor_worker_module
from xtuner.v1.rl.trainer import role_worker as role_worker_module
from xtuner.v1.rl.trainer.actor_worker import ActorWorker
from xtuner.v1.rl.trainer.pack import RankPlan
from xtuner.v1.rl.trainer.train_batch import PackSpec, TrainBatch
from xtuner.v1.train.rl_trainer import BaseRLTrainer, BaseRLTrainerConfig
from xtuner.v1.utils import dist_utils as dist_utils_module
from xtuner.v1.utils.dist_utils import get_device_mesh
from xtuner.v1.utils.interleaved_shard import RuntimeLayout


def _make_loss_config(**kwargs: Any) -> DistillationLossConfig:
    return DistillationLossConfig(policy_loss_cfg={"loss_type": "vanilla"}, **kwargs)


def _make_distillation_config(loss_config: DistillationLossConfig, **kwargs: Any) -> DistillationConfig:
    kwargs.setdefault("teachers", [RolloutTeacherConfig(name="teacher", endpoints=["http://teacher"])])
    kwargs.setdefault("data_source_teacher_map", {"math": "teacher"})
    return DistillationConfig(loss_config=loss_config, **kwargs)


def _make_trainer_cfg(
    loss_config: DistillationLossConfig,
    *,
    tasks: Any,
) -> SimpleNamespace:
    return SimpleNamespace(
        train_worker_cfg=SimpleNamespace(loss_cfg=loss_config, model_cfg=MagicMock()),
        agent_loop_manager_cfg=SimpleNamespace(tasks=tasks),
    )


def _make_sample_params_task(name: str = "math", sample_params: Any = None) -> SimpleNamespace:
    return SimpleNamespace(
        task_name=name,
        agent_loop_config=SimpleNamespace(sample_params=sample_params),
    )


class TestDistillationConfigValidation(unittest.TestCase):
    """DistillationConfig 校验规则与 Teacher launcher 命令构建的行为测试。"""

    def test_teacher_launcher_reads_distillation_config(self) -> None:
        # 行为:launcher 从配置文件读取 Teacher 定义并产出服务器启动命令。
        config_source = """
from xtuner.v1.rl.distillation import (
    DistillationConfig,
    RolloutTeacherConfig,
    RolloutTeacherLaunchConfig,
)
from xtuner.v1.rl.loss import DistillationLossConfig

loss_cfg = DistillationLossConfig(policy_loss_cfg={"loss_type": "vanilla"})
distillation_config = DistillationConfig(
    loss_config=loss_cfg,
    teachers=[
        RolloutTeacherConfig(
            name="teacher",
            launch_config=RolloutTeacherLaunchConfig(
                model_path="/models/teacher",
                num_workers=1,
                server_port=13141,
            ),
        )
    ],
    data_source_teacher_map={"math": "teacher"},
)
"""
        with tempfile.TemporaryDirectory() as temp_dir:
            config_path = Path(temp_dir) / "distillation_config.py"
            config_path.write_text(config_source)
            with patch.dict(
                "os.environ",
                {
                    "NODE_COUNT": "1",
                    "NODE_RANK": "0",
                    "PROC_PER_NODE": "2",
                    "WORKER_ALL_SOCKET_ADDRS": "127.0.0.1",
                },
            ):
                endpoint_map, student_num_workers, student_local_num_workers, records = (
                    build_teacher_launch_server_commands(str(config_path), "lmdeploy")
                )

        self.assertEqual(endpoint_map, {"teacher": ["http://127.0.0.1:13141"]})
        self.assertEqual(student_num_workers, 1)
        self.assertEqual(student_local_num_workers, 1)
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0][:4], ["teacher[0]", "0", "1", "http://127.0.0.1:13141"])
        self.assertIn("lmdeploy", records[0][7:])

    def test_sampled_token_sampling_is_validated_by_trainer_config(self) -> None:
        # 行为:sampled-token 目标要求 task 配置 temperature,否则报错。
        loss_config = _make_loss_config()
        distillation_config = _make_distillation_config(loss_config)
        config = BaseRLTrainerConfig.model_construct(
            train_worker_cfg=SimpleNamespace(loss_cfg=loss_config, model_cfg=MagicMock()),
            agent_loop_manager_cfg=SimpleNamespace(
                tasks=_make_sample_params_task(sample_params=SampleParams(temperature=0.7)),
            ),
            distillation_config=distillation_config,
            total_train_steps=1,
        )

        with self.assertRaisesRegex(ValueError, "Invalid sample_params for task 'math'.*temperature"):
            config._validate_sync_intervals()

    def test_distillation_trainer_validation_handles_multiple_tasks(self) -> None:
        # 行为:多个 task 均配置合法 sample_params 时校验通过。
        loss_config = _make_loss_config()
        distillation_config = _make_distillation_config(loss_config)
        trainer_cfg = _make_trainer_cfg(
            loss_config,
            tasks=[
                _make_sample_params_task("math", SampleParams()),
                _make_sample_params_task("code", SampleParams()),
            ],
        )

        distillation_config.validate_trainer(trainer_cfg)

    def test_distillation_trainer_validation_rejects_missing_sample_params(self) -> None:
        # 行为:task 缺少 sample_params 时校验失败。
        loss_config = _make_loss_config()
        distillation_config = _make_distillation_config(loss_config)
        trainer_cfg = _make_trainer_cfg(loss_config, tasks=_make_sample_params_task(sample_params=None))

        with self.assertRaisesRegex(ValueError, "Task 'math' must configure sample_params"):
            distillation_config.validate_trainer(trainer_cfg)

    def test_distillation_trainer_validation_skips_sampling_constraints_for_topk(self) -> None:
        # 行为:top-k 模式不要求 task 配置采样参数。
        loss_config = _make_loss_config(loss_mode="forward_kl_topk", use_policy_gradient=False, top_k=2)
        distillation_config = _make_distillation_config(loss_config)
        trainer_cfg = _make_trainer_cfg(
            loss_config,
            tasks=_make_sample_params_task(sample_params=SampleParams(temperature=0.7)),
        )

        distillation_config.validate_trainer(trainer_cfg)

    def test_distillation_trainer_validation_rejects_mismatched_loss_config(self) -> None:
        # 行为:worker loss_cfg 必须与 distillation_config.loss_config 同一实例。
        loss_config = _make_loss_config()
        distillation_config = _make_distillation_config(loss_config)
        worker_loss_config = _make_loss_config(task_adv_weight=1.0)
        trainer_cfg = SimpleNamespace(
            train_worker_cfg=SimpleNamespace(loss_cfg=worker_loss_config, model_cfg=MagicMock()),
            agent_loop_manager_cfg=SimpleNamespace(tasks=SimpleNamespace()),
        )

        with self.assertRaisesRegex(ValueError, "train_worker_cfg.loss_cfg must be distillation_config.loss_config"):
            distillation_config.validate_trainer(trainer_cfg)


class TestDistillationConfigProjection(unittest.TestCase):
    """DistillationConfig 到 rollout scorer / train manager 的投影行为。"""

    def test_rollout_teacher_scorer_config_is_projected_from_distillation_config(self) -> None:
        # 行为:rollout scorer 配置由 distillation 配置推导,target 无 top_k。
        loss_config = _make_loss_config()
        distillation_config = _make_distillation_config(loss_config)

        scorer_config = distillation_config.rollout_teacher_scorer_config

        self.assertIsNotNone(scorer_config)
        assert scorer_config is not None
        self.assertEqual(scorer_config.target_config, distillation_config.teacher_target_config)
        self.assertEqual([teacher.name for teacher in scorer_config.teachers], ["teacher"])
        self.assertEqual(scorer_config.data_source_teacher_map, {"math": "teacher"})
        self.assertTrue(scorer_config.target_config.uses_sampled_token_targets)
        self.assertIsNone(scorer_config.target_config.top_k)
        self.assertIsNone(distillation_config.train_teacher_manager_config)

        # rollout scorer 与 train manager 是同一配置的两个独立投影。
        prefetch_distillation_config = _make_distillation_config(
            loss_config,
            teachers=[
                TrainTeacherConfig(
                    name="teacher",
                    model_path="/models/teacher",
                    model_cfg=Qwen3Dense4BConfig(),
                    residency="disk",
                )
            ],
            train_teacher_prefetch=False,
        )
        manager_config = prefetch_distillation_config.train_teacher_manager_config
        self.assertIsNotNone(manager_config)
        assert manager_config is not None
        self.assertFalse(manager_config.prefetch)

    def test_train_teacher_config_is_not_forwarded_to_agent_loop_manager(self) -> None:
        # 行为:agent loop manager 构建时不接收 train teacher 的 scorer 配置。
        trainer = BaseRLTrainer.__new__(BaseRLTrainer)
        trainer._distillation = DistillationTrainerAdapter(None)
        trainer._enable_evaluate = False
        trainer._resolve_total_train_steps = MagicMock()
        trainer.rollout_controller = MagicMock()
        trainer.logger = MagicMock()
        built_manager = MagicMock()
        manager_config = MagicMock()
        manager_config.build.return_value = built_manager
        config = SimpleNamespace(
            tokenizer_path="student",
            agent_loop_manager_cfg=manager_config,
            sync_weights_interval=1,
            rollout_config=SimpleNamespace(cross_weight_update_rollout=None, enable_return_routed_experts=False),
        )

        with patch("xtuner.v1.train.rl_trainer.AutoTokenizer.from_pretrained", return_value=MagicMock()):
            trainer._build_agent_loop_components(config, replay_buffer=MagicMock())

        self.assertIs(trainer.agent_loop_manager, built_manager)
        self.assertIsNone(manager_config.build.call_args.kwargs["rollout_teacher_scorer_config"])


class TestTrainTeacherConfig(unittest.TestCase):
    """TrainTeacherConfig 的 FSDP 冻结约束验证。"""

    def test_train_teacher_config_normalizes_frozen_fsdp_config(self) -> None:
        # 行为:默认和显式 FSDPConfig 均强制关闭 requires_grad 与文本/视觉 recompute,
        # 保留显式 cpu_offload 且不原地修改调用方配置实例。
        default_teacher = TrainTeacherConfig(
            name="teacher_default",
            model_path="/models/teacher",
            model_cfg=Qwen3Dense4BConfig(),
        )
        raw_fsdp_cfg = FSDPConfig(
            requires_grad=True, recompute_ratio=0.5, vision_recompute_ratio=1.0, cpu_offload=True
        )
        explicit_teacher = TrainTeacherConfig(
            name="teacher",
            model_path="/models/teacher",
            model_cfg=Qwen3Dense4BConfig(),
            fsdp_cfg=raw_fsdp_cfg,
        )

        for cfg, expect_offload in (
            (default_teacher.fsdp_cfg, False),
            (explicit_teacher.fsdp_cfg, True),
        ):
            assert cfg is not None
            self.assertEqual(
                (cfg.requires_grad, cfg.recompute_ratio, cfg.vision_recompute_ratio, cfg.cpu_offload),
                (False, 0.0, 0.0, expect_offload),
            )
        self.assertEqual(
            (
                raw_fsdp_cfg.requires_grad,
                raw_fsdp_cfg.recompute_ratio,
                raw_fsdp_cfg.vision_recompute_ratio,
                raw_fsdp_cfg.cpu_offload,
            ),
            (True, 0.5, 1.0, True),
        )

    def test_disk_teacher_ignores_fsdp_cpu_offload(self) -> None:
        # 行为:disk 驻留 Teacher 的 cpu_offload 被验证器改写,且不影响原始实例;
        # 磁盘 entry 现场构建时以 target=load=device 方式加载并携带 cpu_offload=False 配置。
        raw_fsdp_cfg = FSDPConfig(cpu_offload=True)
        teacher_config = TrainTeacherConfig(
            name="teacher",
            model_path="/models/teacher",
            model_cfg=Qwen3Dense4BConfig(),
            fsdp_cfg=raw_fsdp_cfg,
            residency="disk",
        )
        pool = ModelResidencyPool(
            [
                ResidencyEntry(
                    name=teacher_config.name,
                    model_cfg=teacher_config.model_cfg,
                    load_from=teacher_config.model_path,
                    fsdp_cfg=teacher_config.fsdp_cfg,
                    residency="disk",
                )
            ],
            device="cpu",
            enable_prefetch=False,
        )

        with patch(
            "xtuner.v1.rl.model_utils.build_frozen_model",
            return_value=MagicMock(),
        ) as build:
            pool.with_model(0, lambda teacher: None, TrainTeacherTimings())

        self.assertTrue(raw_fsdp_cfg.cpu_offload)
        self.assertIsNotNone(teacher_config.fsdp_cfg)
        assert teacher_config.fsdp_cfg is not None
        self.assertFalse(teacher_config.fsdp_cfg.cpu_offload)
        self.assertFalse(build.call_args.args[2].cpu_offload)
        self.assertEqual(
            build.call_args.kwargs,
            {
                "target_device": torch.device("cpu"),
                "load_device": torch.device("cpu"),
                "precompute_fp8_scales": True,
            },
        )


class TestFrozenModelFSDPConfig(unittest.TestCase):
    """build_frozen_model 与 build_frozen_model_shell 的 FSDP 冻结归一化验证。"""

    def test_build_frozen_model_entrypoints_disable_recompute_and_grad(self) -> None:
        # 行为:build_frozen_model 与 build_frozen_model_shell 在传给 fully_shard 前强制关闭 requires_grad 与文本/视觉 recompute,且不修改调用方配置。
        recorded: list[FSDPConfig] = []

        class _FakeModel:
            float8_handler = None

            def fully_shard(self, fsdp_cfg: FSDPConfig, *, materialize_device: Any = None) -> "_FakeModel":
                recorded.append(fsdp_cfg)
                return self

            def from_hf(self, *, hf_path: Any, load_device: Any = None) -> None:
                pass

            def eval(self) -> "_FakeModel":
                return self

            def to_device(self, device: Any) -> None:
                pass

        class _FakeModelCfg:
            def build(self) -> _FakeModel:
                return _FakeModel()

        raw_cfg = FSDPConfig(requires_grad=True, recompute_ratio=0.5, vision_recompute_ratio=1.0, cpu_offload=True)
        with patch.object(model_utils_module.DEVICE_MODULE, "empty_cache", create=True):
            build_frozen_model(_FakeModelCfg(), "/models/ref", fsdp_cfg=None, precompute_fp8_scales=False)  # type: ignore[arg-type]
            build_frozen_model(_FakeModelCfg(), "/models/ref", fsdp_cfg=raw_cfg, precompute_fp8_scales=False)  # type: ignore[arg-type]
            build_frozen_model_shell(_FakeModelCfg(), fsdp_cfg=None)  # type: ignore[arg-type]
            build_frozen_model_shell(_FakeModelCfg(), fsdp_cfg=raw_cfg)  # type: ignore[arg-type]

        self.assertEqual(len(recorded), 4)
        for cfg, expect_offload in zip(recorded, (False, True, False, True)):
            self.assertEqual(
                (cfg.requires_grad, cfg.recompute_ratio, cfg.vision_recompute_ratio, cfg.cpu_offload),
                (False, 0.0, 0.0, expect_offload),
            )
        self.assertEqual(
            (raw_cfg.requires_grad, raw_cfg.recompute_ratio, raw_cfg.vision_recompute_ratio, raw_cfg.cpu_offload),
            (True, 0.5, 1.0, True),
        )


def _make_residency_entry(name: str = "teacher", *, residency: str = "disk") -> ResidencyEntry:
    return ResidencyEntry(
        name=name,
        model_cfg=Qwen3Dense4BConfig(),
        load_from=f"/models/{name}",
        residency=residency,  # type: ignore[arg-type]
    )


class _FakeResidentModel:
    """Minimal model stand-in that records device moves."""

    def __init__(self) -> None:
        self.to_device_calls: list[Any] = []

    def to_device(self, device: Any) -> None:
        self.to_device_calls.append(device)


class _FakeComposeTeacher(BaseComposeModel):
    """FP8-capable model stand-in exposing one language model parameter list."""

    def __init__(self, weights: list[Any]) -> None:
        self.language_model = SimpleNamespace(parameters=lambda: weights)

    def to_device(self, device: Any) -> None:
        return None


class TestTrainTeacherManagerLifecycle(unittest.TestCase):
    """TrainTeacherManager 将 Teacher 构建委托给驻留池的公开行为。"""

    @staticmethod
    def _make_config(*, residency: str = "disk") -> TrainTeacherManagerConfig:
        return TrainTeacherManagerConfig(
            teachers=[
                TrainTeacherConfig(
                    name="teacher",
                    model_path="/models/teacher",
                    model_cfg=Qwen3Dense4BConfig(),
                    residency=residency,  # type: ignore[arg-type]
                )
            ],
            data_source_teacher_map={"math": "teacher"},
            target_config=TeacherTargetConfig(mode="sampled_token"),
            prefetch=False,
        )

    def test_disk_teacher_is_not_built_during_manager_init(self) -> None:
        # 行为:disk 驻留 Teacher 在 manager 初始化时只登记规格,不构建模型。
        with patch("xtuner.v1.rl.model_utils.build_frozen_model") as build:
            manager = TrainTeacherManager(self._make_config(residency="disk"), chunk_size=None)

        self.assertEqual(manager.teacher_count, 1)
        build.assert_not_called()

    def test_cpu_teacher_is_built_once_during_manager_init(self) -> None:
        # 行为:cpu 驻留 Teacher 在 manager 初始化时构建一次并常驻。
        teacher = MagicMock()
        with patch("xtuner.v1.rl.model_utils.build_frozen_model", return_value=teacher) as build:
            manager = TrainTeacherManager(self._make_config(residency="cpu"), chunk_size=None)

        self.assertEqual(manager.teacher_count, 1)
        build.assert_called_once()


class TestModelResidencyPool(unittest.TestCase):
    """驻留池的 onload/offload、预取、GC、计时与 FP8 缓存行为。"""

    def test_disk_models_are_released_after_each_callback(self) -> None:
        # 行为:disk entry 每次 with_model 都重新构建,回调返回后模型立即被 GC 回收;
        # 每次使用只触发一次 empty_cache,且触发时模型已释放。
        refs: list[weakref.ref[_FakeResidentModel]] = []
        empty_cache_states: list[bool] = []
        real_empty_cache = model_utils_module._empty_device_cache

        def factory(entry: ResidencyEntry, device: torch.device, prepared: Any) -> _FakeResidentModel:
            model = _FakeResidentModel()
            refs.append(weakref.ref(model))
            return model

        def probe(device: torch.device) -> None:
            empty_cache_states.append(refs[-1]() is not None)
            real_empty_cache(device)

        pool = ModelResidencyPool(
            [_make_residency_entry()], device="cpu", enable_prefetch=False, model_factory=factory
        )
        with patch("xtuner.v1.rl.model_utils._empty_device_cache", side_effect=probe):
            for _ in range(2):
                pool.with_model(0, lambda teacher: None, TrainTeacherTimings())

        self.assertEqual(len(refs), 2)
        self.assertTrue(all(ref() is None for ref in refs))
        self.assertEqual(empty_cache_states, [False, False])

    def test_disk_model_is_released_when_callback_raises(self) -> None:
        # 行为:回调抛异常时,活跃 traceback 帧中的强引用被清理;disk 模型在唯一的
        # empty_cache 触发前已释放,调用方 except 中 weakref 也已失效。
        refs: list[weakref.ref[_FakeResidentModel]] = []
        empty_cache_states: list[bool] = []
        real_empty_cache = model_utils_module._empty_device_cache

        def factory(entry: ResidencyEntry, device: torch.device, prepared: Any) -> _FakeResidentModel:
            model = _FakeResidentModel()
            refs.append(weakref.ref(model))
            return model

        def probe(device: torch.device) -> None:
            empty_cache_states.append(refs[-1]() is not None)
            real_empty_cache(device)

        pool = ModelResidencyPool(
            [_make_residency_entry()], device="cpu", enable_prefetch=False, model_factory=factory
        )
        alive_in_except = None
        with patch("xtuner.v1.rl.model_utils._empty_device_cache", side_effect=probe):
            try:
                pool.with_model(
                    0,
                    lambda teacher: (_ for _ in ()).throw(RuntimeError("forward boom")),
                    TrainTeacherTimings(),
                )
            except RuntimeError as exc:
                alive_in_except = refs[-1]() is not None
                self.assertIn("forward boom", str(exc))

        self.assertFalse(alive_in_except)
        self.assertEqual(empty_cache_states, [False])
        self.assertIsNone(refs[0]())
        gc.collect()
        self.assertIsNone(refs[0]())

    def test_gpu_resident_model_stays_on_device_across_with_model(self) -> None:
        # 行为:gpu 驻留模型跨多次 with_model 始终留在计算设备,不会被卸载回 CPU。
        model = _FakeResidentModel()
        pool = ModelResidencyPool(
            [_make_residency_entry(residency="gpu")],
            device="meta",
            enable_prefetch=False,
            model_factory=lambda entry, device, prepared: model,
        )
        timings = TrainTeacherTimings()
        pool.with_model(0, lambda teacher: None, timings)
        pool.with_model(0, lambda teacher: None, timings)

        self.assertEqual(model.to_device_calls, [torch.device("meta"), torch.device("meta")])
        self.assertNotIn("cpu", model.to_device_calls)

    def test_unconsumed_prefetch_stops_worker(self) -> None:
        # 行为:未被消费的预取在 finish_prefetch 中关闭线程池,
        # 再次 release_all 幂等且无线程残留。
        shell = MagicMock()
        pool = ModelResidencyPool([_make_residency_entry()], device="cpu")

        def prefetch_threads() -> list[threading.Thread]:
            return [thread for thread in threading.enumerate() if thread.name.startswith("model-residency-prefetch")]

        threads_before = len(prefetch_threads())
        with (
            patch("xtuner.v1.rl.model_utils.build_frozen_model_shell", return_value=shell),
            patch("xtuner.v1.rl.model_utils.prepare_frozen_model", return_value=(shell, object())),
        ):
            pool.prefetch(0)
            pool.finish_prefetch()
            pool.release_all()

        self.assertEqual(len(prefetch_threads()), threads_before)

    def test_prefetch_different_index_while_pending_fails_fast(self) -> None:
        # 行为:已有待消费预取时再预取另一槽位立即报错;消费顺序错配也会显式报错。
        pool = ModelResidencyPool(
            [_make_residency_entry("first"), _make_residency_entry("second")],
            device="cpu",
            model_factory=lambda entry, device, prepared: _FakeResidentModel(),
            prefetch_fn=lambda entry: object(),
        )
        pool.prefetch(0)
        with self.assertRaisesRegex(RuntimeError, "Cannot prefetch model 1 while model 0"):
            pool.prefetch(1)
        with self.assertRaisesRegex(RuntimeError, "prefetch order mismatch: expected 0, got 1"):
            pool.with_model(1, lambda teacher: None, TrainTeacherTimings())
        pool.finish_prefetch()

    def test_with_model_prefetch_next_runs_after_onload_and_outside_compute(self) -> None:
        # 行为:prefetch_next 在 onload 计时结束后、compute 计时开始前调度,
        # 不污染 timings.compute。
        order: list[tuple[str, int, int]] = []
        timings = TrainTeacherTimings()
        perf_counter = MagicMock(side_effect=[1.0, 2.0, 3.0, 5.0, 6.0, 9.0])
        pool = ModelResidencyPool(
            [_make_residency_entry("first"), _make_residency_entry("second")],
            device="cpu",
            model_factory=lambda entry, device, prepared: _FakeResidentModel(),
            prefetch_fn=lambda entry: object(),
        )
        original_prefetch = pool.prefetch

        def spy_prefetch(index: int) -> None:
            order.append(("prefetch", index, perf_counter.call_count))
            original_prefetch(index)

        pool.prefetch = spy_prefetch
        with patch("xtuner.v1.rl.model_utils.time.perf_counter", perf_counter):
            pool.with_model(
                0,
                lambda teacher: order.append(("callback", -1, perf_counter.call_count)),
                timings,
                prefetch_next=1,
            )
        pool.finish_prefetch()

        self.assertEqual(order, [("prefetch", 1, 1), ("callback", -1, 3)])
        self.assertEqual((timings.onload, timings.compute, timings.offload), (1.0, 2.0, 3.0))

    def test_with_model_accepts_omitted_timings(self) -> None:
        # 行为:timings 可省略,with_model 仍执行并返回回调结果。
        pool = ModelResidencyPool(
            [_make_residency_entry(residency="cpu")],
            device="cpu",
            enable_prefetch=False,
            model_factory=lambda entry, device, prepared: _FakeResidentModel(),
        )
        self.assertEqual(pool.with_model(0, lambda teacher: "ok"), "ok")

    def test_duplicate_entry_names_are_rejected(self) -> None:
        # 行为:重复的 entry name 在构造时 fail-fast,避免计时桶被静默合并。
        with self.assertRaisesRegex(ValueError, "unique"):
            ModelResidencyPool(
                [_make_residency_entry("dup", residency="cpu"), _make_residency_entry("dup", residency="cpu")],
                device="cpu",
            )

    def test_prefetch_result_is_consumed_by_model_factory(self) -> None:
        # 行为:disk entry 的后台预取结果作为 prepared 交给 model_factory,且同一时刻只调度一个预取。
        prepared = object()
        received: list[Any] = []
        submitted: list[ResidencyEntry] = []

        def prefetch_fn(entry: ResidencyEntry) -> Any:
            submitted.append(entry)
            return prepared

        def factory(entry: ResidencyEntry, device: torch.device, value: Any) -> _FakeResidentModel:
            received.append(value)
            return _FakeResidentModel()

        pool = ModelResidencyPool(
            [_make_residency_entry()],
            device="cpu",
            model_factory=factory,
            prefetch_fn=prefetch_fn,
        )
        pool.prefetch(0)
        pool.prefetch(0)
        pool.with_model(0, lambda teacher: None, TrainTeacherTimings())
        pool.finish_prefetch()

        self.assertEqual(len(submitted), 1)
        self.assertEqual(received, [prepared])

    def test_prefetch_failure_is_cleaned_up(self) -> None:
        # 行为:预取线程异常在 with_model 处上抛;finish_prefetch 关闭线程池后仍可重新预取。
        attempts = 0

        def prefetch_fn(entry: ResidencyEntry) -> Any:
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                raise RuntimeError("prefetch boom")
            return "prepared"

        pool = ModelResidencyPool(
            [_make_residency_entry()],
            device="cpu",
            model_factory=lambda entry, device, prepared: _FakeResidentModel(),
            prefetch_fn=prefetch_fn,
        )
        pool.prefetch(0)
        with self.assertRaisesRegex(RuntimeError, "prefetch boom"):
            pool.with_model(0, lambda teacher: None, TrainTeacherTimings())
        pool.finish_prefetch()

        pool.prefetch(0)
        pool.with_model(0, lambda teacher: None, TrainTeacherTimings())
        pool.finish_prefetch()
        self.assertEqual(attempts, 2)

    def test_prefetch_is_noop_for_cpu_and_disabled_entries(self) -> None:
        # 行为:只有启用预取的 disk entry 才会调度后台准备。
        submitted: list[ResidencyEntry] = []

        def prefetch_fn(entry: ResidencyEntry) -> Any:
            submitted.append(entry)
            return None

        cpu_pool = ModelResidencyPool(
            [_make_residency_entry(residency="cpu")],
            device="cpu",
            model_factory=lambda entry, device, prepared: _FakeResidentModel(),
            prefetch_fn=prefetch_fn,
        )
        cpu_pool.prefetch(0)
        cpu_pool.finish_prefetch()

        disabled_pool = ModelResidencyPool(
            [_make_residency_entry()],
            device="cpu",
            enable_prefetch=False,
            model_factory=lambda entry, device, prepared: _FakeResidentModel(),
            prefetch_fn=prefetch_fn,
        )
        disabled_pool.prefetch(0)
        disabled_pool.finish_prefetch()

        self.assertEqual(submitted, [])

    def test_prefetch_fallback_loads_directly(self) -> None:
        # 行为:CPU materialization 不可用时回退为同步构建,并记忆该条目;
        # 第 2 轮 prefetch 直接早退,不再构建 shell 或投递线程。
        shell = MagicMock()
        direct_model = _FakeResidentModel()
        pool = ModelResidencyPool([_make_residency_entry()], device="cpu")

        with (
            patch("xtuner.v1.rl.model_utils.build_frozen_model_shell", return_value=shell) as build_shell,
            patch("xtuner.v1.rl.model_utils.prepare_frozen_model", return_value=(shell, object())),
            patch(
                "xtuner.v1.rl.model_utils.materialize_frozen_model",
                side_effect=NotImplementedError("CPU materialization is not supported"),
            ),
            patch("xtuner.v1.rl.model_utils.build_frozen_model", return_value=direct_model),
        ):
            pool.prefetch(0)
            seen: list[Any] = []
            pool.with_model(0, seen.append, TrainTeacherTimings())
            pool.finish_prefetch()
            self.assertEqual(build_shell.call_count, 1)

            # 第 2 轮：已标记不支持预取，prefetch 直接早退且仍能同步加载。
            pool.prefetch(0)
            pool.with_model(0, seen.append, TrainTeacherTimings())
            pool.finish_prefetch()

        self.assertEqual(seen, [direct_model, direct_model])
        self.assertEqual(build_shell.call_count, 1)
        self.assertEqual(pool._prefetch_unsupported, {0})

    def test_offload_all_to_cpu_and_release_all(self) -> None:
        # 行为:offload_all_to_cpu 把常驻模型退回 CPU;release_all 清空模型,后续使用重新构建。
        built: list[_FakeResidentModel] = []

        def factory(entry: ResidencyEntry, device: torch.device, prepared: Any) -> _FakeResidentModel:
            model = _FakeResidentModel()
            built.append(model)
            return model

        pool = ModelResidencyPool(
            [_make_residency_entry(residency="cpu")], device="cpu", enable_prefetch=False, model_factory=factory
        )
        pool.offload_all_to_cpu()
        self.assertEqual(built[0].to_device_calls[-1], "cpu")

        pool.release_all()
        pool.with_model(0, lambda teacher: None, TrainTeacherTimings())
        self.assertEqual(len(built), 2)
        self.assertEqual(pool.entries[0].name, "teacher")

    def test_lifecycle_timings_are_recorded_for_every_teacher(self) -> None:
        # 行为:onload/compute/offload 计时按 entry 名分桶并汇总；by_name 为通用接口，
        # by_teacher 保留 Teacher 兼容视图。
        pool = ModelResidencyPool(
            [
                _make_residency_entry("teacher_a", residency="cpu"),
                _make_residency_entry("teacher_b", residency="cpu"),
            ],
            device="cpu",
            enable_prefetch=False,
            model_factory=lambda entry, device, prepared: _FakeResidentModel(),
        )
        timings = TrainTeacherTimings()

        with (
            patch(
                "xtuner.v1.rl.model_utils.time.perf_counter",
                side_effect=[1.0, 2.0, 3.0, 5.0, 6.0, 9.0, 10.0, 14.0, 15.0, 20.0, 21.0, 27.0],
            ),
            patch("xtuner.v1.rl.model_utils._synchronize_device"),
        ):
            pool.with_model(0, lambda teacher: None, timings)
            pool.with_model(1, lambda teacher: None, timings)

        self.assertEqual(
            timings.to_dict(),
            {
                "teacher_a": {"compute": 2.0, "onload": 1.0, "offload": 3.0},
                "teacher_b": {"compute": 5.0, "onload": 4.0, "offload": 6.0},
            },
        )
        self.assertEqual((timings.compute, timings.onload, timings.offload), (7.0, 5.0, 9.0))
        self.assertEqual(timings.by_name, timings.by_teacher)
        self.assertEqual(
            ModelResidencyTimings().to_dict(),
            {},
        )

    def test_fp8_scales_are_cached_and_reattached_across_onloads(self) -> None:
        # 行为:首次 onload 快照 scale 到 CPU 缓存;wrapper 丢失 scale 后从缓存 reattach,不重算 amax。
        scale = torch.tensor([1.0])
        weight = SimpleNamespace(shape=(128, 128), _precomputed_scale=scale)
        teacher = _FakeComposeTeacher([weight])
        pool = ModelResidencyPool(
            [_make_residency_entry(residency="cpu")],
            device="cpu",
            enable_prefetch=False,
            model_factory=lambda entry, device, prepared: teacher,
        )

        pool.with_model(0, lambda model: None, TrainTeacherTimings())
        weight._precomputed_scale = None
        with patch("xtuner.v1.rl.model_utils._precompute_float8_dynamic_scale") as recompute:
            pool.with_model(0, lambda model: None, TrainTeacherTimings())

        recompute.assert_not_called()
        self.assertTrue(torch.allclose(weight._precomputed_scale.cpu(), scale))

    def test_fp8_scale_onload_recomputes_on_mismatched_weights(self) -> None:
        # 行为:shape 或数量不匹配时放弃缓存,降级为一次完整的 amax 重算。
        weight = SimpleNamespace(shape=(128, 128), _precomputed_scale=torch.tensor([1.0]))
        teacher = _FakeComposeTeacher([weight])
        pool = ModelResidencyPool(
            [_make_residency_entry(residency="cpu")],
            device="cpu",
            enable_prefetch=False,
            model_factory=lambda entry, device, prepared: teacher,
        )

        pool.with_model(0, lambda model: None, TrainTeacherTimings())
        rebuilt = SimpleNamespace(shape=(256, 128), _precomputed_scale=None)
        teacher.language_model = SimpleNamespace(parameters=lambda: [rebuilt])
        with patch("xtuner.v1.rl.model_utils._precompute_float8_dynamic_scale") as recompute:
            pool.with_model(0, lambda model: None, TrainTeacherTimings())
        recompute.assert_called_once_with(teacher)

        teacher.language_model = SimpleNamespace(parameters=lambda: [weight, rebuilt])
        with patch("xtuner.v1.rl.model_utils._precompute_float8_dynamic_scale") as recompute:
            pool.with_model(0, lambda model: None, TrainTeacherTimings())
        recompute.assert_called_once_with(teacher)

    def test_fp8_precompute_skipped_when_scale_cache_exists(self) -> None:
        # 行为:已有 scale 缓存时,同步 disk build 与 prefetch materialize 都跳过 amax 计算;
        # 首次构建(无缓存)则执行。
        weight = SimpleNamespace(shape=(128, 128), _precomputed_scale=torch.tensor([1.0]))
        teacher = _FakeComposeTeacher([weight])
        pool = ModelResidencyPool([_make_residency_entry()], device="cpu", enable_prefetch=False)

        with patch("xtuner.v1.rl.model_utils.build_frozen_model", return_value=teacher) as build:
            pool.with_model(0, lambda model: None, TrainTeacherTimings())
            self.assertTrue(build.call_args.kwargs["precompute_fp8_scales"])

            pool.with_model(0, lambda model: None, TrainTeacherTimings())
            self.assertFalse(build.call_args.kwargs["precompute_fp8_scales"])

        prefetch_pool = ModelResidencyPool([_make_residency_entry()], device="cpu")
        shell = MagicMock()
        with (
            patch("xtuner.v1.rl.model_utils.build_frozen_model", return_value=teacher),
            patch("xtuner.v1.rl.model_utils.build_frozen_model_shell", return_value=shell),
            patch("xtuner.v1.rl.model_utils.prepare_frozen_model", return_value=(shell, object())),
        ):
            prefetch_pool.with_model(0, lambda model: None, TrainTeacherTimings())

            with patch("xtuner.v1.rl.model_utils.materialize_frozen_model", return_value=teacher) as materialize:
                prefetch_pool.prefetch(0)
                prefetch_pool.with_model(0, lambda model: None, TrainTeacherTimings())
                prefetch_pool.finish_prefetch()

        self.assertFalse(materialize.call_args.kwargs["precompute_fp8_scales"])


class TestDeviceMeshReuse(unittest.TestCase):
    """进程级 DeviceMesh 按拓扑缓存复用与异构 disk Teacher 跨步重建行为。"""

    def setUp(self) -> None:
        if dist.is_initialized():
            self.skipTest("Requires isolated single-rank gloo process group")
        dist.init_process_group("gloo", store=dist.HashStore(), rank=0, world_size=1)

    @staticmethod
    def _clear_dtensor_sharding_cache() -> None:
        dispatcher = getattr(DTensor, "_op_dispatcher", None)
        propagator = getattr(dispatcher, "sharding_propagator", None)
        propagate_fn = getattr(propagator, "propagate_op_sharding", None)
        cache = getattr(propagate_fn, "cache", None)
        if hasattr(cache, "cache_clear"):
            cache.cache_clear()

    def tearDown(self) -> None:
        if dist.is_initialized():
            dist.destroy_process_group()
        self._clear_dtensor_sharding_cache()

    @staticmethod
    def _make_tiny_dense_cfg(hidden_size: int) -> Qwen3Dense4BConfig:
        return Qwen3Dense4BConfig(
            vocab_size=64,
            max_position_embeddings=64,
            num_hidden_layers=1,
            max_window_layers=1,
            hidden_size=hidden_size,
            intermediate_size=hidden_size * 2,
            attention=MHAConfig(num_attention_heads=2, num_key_value_heads=2, head_dim=16, qk_norm=True),
            compile_cfg=False,
        )

    @staticmethod
    def _make_tiny_moe_cfg(hidden_size: int) -> Qwen3MoE30BA3Config:
        return Qwen3MoE30BA3Config(
            vocab_size=64,
            max_position_embeddings=64,
            num_hidden_layers=1,
            max_window_layers=1,
            hidden_size=hidden_size,
            intermediate_size=hidden_size * 2,
            moe_intermediate_size=hidden_size,
            n_routed_experts=2,
            num_experts_per_tok=1,
            ep_size=1,
            dispatcher=None,
            attention=MHAConfig(num_attention_heads=2, num_key_value_heads=2, head_dim=16, qk_norm=True),
            compile_cfg=False,
        )

    @staticmethod
    def _collect_dtensor_groups(model: torch.nn.Module) -> dict[str, tuple[dist.ProcessGroup, ...]]:
        groups: dict[str, tuple[dist.ProcessGroup, ...]] = {}
        for name, param in model.named_parameters():
            if isinstance(param, DTensor):
                layout = RuntimeLayout.from_dtensor(param)
                groups[name] = tuple(shard.group for shard in layout.ordered_shards)
        return groups

    def test_get_device_mesh_reuses_same_topology_and_resets_across_dist_reinit(self) -> None:
        # 行为:相同拓扑复用同一通信组,不同 shape/dim_names 隔离缓存,未初始化时显式报错,分布式重启后自动刷新全部缓存。
        mesh_1 = get_device_mesh("cpu", (1, 1), mesh_dim_names=("default.fsdp", "default.others"))
        mesh_2 = get_device_mesh("cpu", (1, 1), mesh_dim_names=("default.fsdp", "default.others"))
        self.assertIs(mesh_1, mesh_2)
        self.assertIs(mesh_1.get_group(0), mesh_2.get_group(0))

        mesh_diff_names = get_device_mesh("cpu", (1, 1), mesh_dim_names=("default.fsdp", "default.ep"))
        mesh_1d = get_device_mesh("cpu", (1,))
        self.assertIsNot(mesh_1, mesh_diff_names)
        self.assertIsNot(mesh_1, mesh_1d)
        self.assertIs(mesh_1d, get_device_mesh("cpu", (1,)))

        dist.destroy_process_group()
        with self.assertRaises(RuntimeError):
            get_device_mesh("cpu", (1, 1), mesh_dim_names=("default.fsdp", "default.others"))

        dist.init_process_group("gloo", store=dist.HashStore(), rank=0, world_size=1)

        mesh_3 = get_device_mesh("cpu", (1, 1), mesh_dim_names=("default.fsdp", "default.others"))
        mesh_1d_after = get_device_mesh("cpu", (1,))
        self.assertIsNot(mesh_1, mesh_3)
        self.assertIsNot(mesh_1d, mesh_1d_after)
        self.assertIsNotNone(mesh_3.get_group(0))

    def test_disk_teacher_lifecycle_reuses_dense_and_moe_device_meshes_across_rebuilds(self) -> None:
        # 行为:异构 Dense/MoE disk Teacher 经由 TrainTeacherManager 跨两轮重建与释放,
        # 第 2 轮不再新建通信组且 DTensor 通信组解析持续有效。
        # 改前:每轮重建新建多维 DeviceMesh 并在释放后 destroy_process_group,第 2 轮命中
        # DTensor ShardingPropagator LRU 缓存绑上已销毁通信组而抛 RuntimeError。
        # 改后:按拓扑复用进程级 DeviceMesh,第 2 轮 0 新增通信组且 DTensor 组解析一致。
        student_cfg = self._make_tiny_dense_cfg(hidden_size=32)
        dense_teacher_cfg = self._make_tiny_dense_cfg(hidden_size=64)
        moe_teacher_cfg = self._make_tiny_moe_cfg(hidden_size=64)
        fsdp_cfg = FSDPConfig(torch_compile=False, cpu_offload=False, ep_size=1, requires_grad=False)

        manager_cfg = TrainTeacherManagerConfig(
            teachers=[
                TrainTeacherConfig(
                    name="dense_teacher",
                    model_path="/models/dense_teacher",
                    model_cfg=dense_teacher_cfg,
                    fsdp_cfg=fsdp_cfg,
                    residency="disk",
                ),
                TrainTeacherConfig(
                    name="moe_teacher",
                    model_path="/models/moe_teacher",
                    model_cfg=moe_teacher_cfg,
                    fsdp_cfg=fsdp_cfg,
                    residency="disk",
                ),
            ],
            data_source_teacher_map={"gsm8k": "dense_teacher", "geo3k": "moe_teacher"},
            target_config=TeacherTargetConfig(mode="topk", top_k=8),
            prefetch=False,
        )

        def _build_cpu_teacher(cfg: Any, _path: Any, cfg_fsdp: FSDPConfig, **_kw: Any) -> Any:
            with torch.device("meta"):
                model = cfg.build()
            return model.fully_shard(cfg_fsdp, materialize_device="cpu")

        real_init_device_mesh = dist_utils_module.init_device_mesh
        with (
            patch("xtuner.v1.model.base.DEVICE", "cpu"),
            patch("xtuner.v1.model.dense.dense.DEVICE", "cpu"),
            patch("xtuner.v1.model.moe.moe.DEVICE", "cpu"),
            patch("xtuner.v1.rl.distillation.train_teacher_manager.DEVICE", "cpu"),
            patch("torch.cuda.Stream", return_value=MagicMock()),
            patch.object(dist_utils_module, "init_device_mesh", wraps=real_init_device_mesh) as init_mesh_spy,
            patch("xtuner.v1.rl.model_utils.build_frozen_model", side_effect=_build_cpu_teacher),
        ):
            # 池在构造时锁定 device，因此 manager 必须在 DEVICE 被 patch 成 cpu 后再构建。
            manager = manager_cfg.build(chunk_size=128)
            student = _build_cpu_teacher(student_cfg, "/models/student", fsdp_cfg)
            self.assertTrue(self._collect_dtensor_groups(student))

            step1_groups: list[dict[str, tuple[dist.ProcessGroup, ...]]] = []
            for idx in range(2):
                groups = manager._pool.with_model(
                    idx, lambda teacher: self._collect_dtensor_groups(teacher), TrainTeacherTimings()
                )
                self.assertTrue(groups)
                step1_groups.append(groups)

            calls_after_step1 = init_mesh_spy.call_count
            self.assertGreaterEqual(calls_after_step1, 2)

            for idx in range(2):
                step2_groups = manager._pool.with_model(
                    idx, lambda teacher: self._collect_dtensor_groups(teacher), TrainTeacherTimings()
                )
                self.assertEqual(step2_groups.keys(), step1_groups[idx].keys())
                for param_name, expected_pgs in step1_groups[idx].items():
                    for pg1, pg2 in zip(expected_pgs, step2_groups[param_name]):
                        self.assertIs(pg1, pg2)

            # 第 2 轮重建 Dense 与 MoE Teacher 全部命中缓存,不再调用 init_device_mesh 新建组。
            self.assertEqual(init_mesh_spy.call_count, calls_after_step1)

    def test_xtuner_v1_uses_cached_get_device_mesh(self) -> None:
        # 行为:xtuner/v1 生产代码禁止绕过 get_device_mesh 直接导入或调用 init_device_mesh,
        # 防止未来新增模型(含被 ruff 排除的 modeling_*)静默重新引入通信组泄漏。
        repo_root = Path(__file__).resolve().parents[2]
        allowed = {
            repo_root / "xtuner/v1/utils/dist_utils.py",
            repo_root / "xtuner/v1/utils/test_utils.py",
        }
        violations: list[str] = []
        for path in sorted((repo_root / "xtuner/v1").rglob("*.py")):
            if path in allowed:
                continue
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom) and any(alias.name == "init_device_mesh" for alias in node.names):
                    violations.append(f"{path.relative_to(repo_root)}:{node.lineno}")
                elif isinstance(node, ast.Call) and (
                    (isinstance(node.func, ast.Name) and node.func.id == "init_device_mesh")
                    or (isinstance(node.func, ast.Attribute) and node.func.attr == "init_device_mesh")
                ):
                    violations.append(f"{path.relative_to(repo_root)}:{node.lineno}")
        self.assertEqual(violations, [], f"Direct init_device_mesh usage found: {violations}")


class TestCollectTargets(unittest.TestCase):
    """Train Teacher 分组、分块前向与紧凑目标写回 TrainBatch 的公开行为。"""

    @staticmethod
    def _state(
        uid: int,
        *,
        prompt: list[int],
        response: list[int],
        data_source: str,
        mm_info: dict | None = None,
        routed_experts: Any = None,
    ) -> RolloutState:
        state = RolloutState(
            rollout_id=uid,
            group_id=uid,
            message=[],
            prompt_ids=prompt,
            response_ids=response,
            status=Status.COMPLETED,
            mm_info=mm_info,
            extra_fields={"origin_data_source": data_source},
        )
        state.routed_experts = routed_experts
        state.set_training_fields(input_ids=prompt + response, labels=[-100] * len(prompt) + response, logprobs=None)
        return state

    @staticmethod
    def _train_batch(
        states: list[RolloutState],
        distill_cfg: DistillationConfig,
        *,
        pack_max_length: int,
        pack_align: int | None = None,
        teacher_loss_keys: list[str],
        has_routed_experts: bool = False,
        use_3d: bool = False,
        adapter: DistillationTrainerAdapter | None = None,
    ) -> TrainBatch:
        return TrainBatch(
            states,
            RankPlan(global_indices=tuple(range(len(states))), steps=((tuple(range(len(states))),),)),
            {
                "rollout_idx": 0,
                "use_3d_position_ids": use_3d,
                "pack_loss_keys": [],
                "has_routed_experts": has_routed_experts,
            },
            adapter if adapter is not None else DistillationTrainerAdapter(distill_cfg),
            pack_max_length=pack_max_length,
            pack_align=pack_align,
            model_cfg=SimpleNamespace(n_routed_experts=8, num_hidden_layers=2, num_experts_per_tok=2),  # type: ignore[arg-type]
            teacher_loss_keys=teacher_loss_keys,
            distillation_config=distill_cfg,
        )

    @staticmethod
    def _distill_config(
        loss_config: DistillationLossConfig,
        *,
        teacher_names: list[str],
        model_cfgs: list[Any],
        data_source_teacher_map: dict[str, str],
    ) -> DistillationConfig:
        return DistillationConfig(
            loss_config=loss_config,
            teachers=[
                TrainTeacherConfig(name=name, model_path=f"/m/{index}", model_cfg=model_cfgs[index])
                for index, name in enumerate(teacher_names)
            ],
            data_source_teacher_map=data_source_teacher_map,
        )

    def _make_manager(
        self,
        teacher_names: list[str],
        model_cfgs: list[Any],
        teachers: list[Any],
        *,
        data_source_teacher_map: dict[str, str],
        mode: str = "sampled_token",
        top_k: int | None = None,
        device: str = "cpu",
    ) -> TrainTeacherManager:
        config = TrainTeacherManagerConfig(
            teachers=[
                TrainTeacherConfig(name=name, model_path=f"/m/{index}", model_cfg=model_cfgs[index])
                for index, name in enumerate(teacher_names)
            ],
            data_source_teacher_map=data_source_teacher_map,
            target_config=TeacherTargetConfig(mode=mode, top_k=top_k),
            prefetch=False,
        )

        def _with_attribute_outputs(teacher):
            def _forward(*args, **kwargs):
                output = teacher(*args, **kwargs)
                return SimpleNamespace(**output) if isinstance(output, dict) else output

            return MagicMock(side_effect=_forward)

        teachers_by_path = {f"/m/{index}": _with_attribute_outputs(teacher) for index, teacher in enumerate(teachers)}
        with patch(
            "xtuner.v1.rl.model_utils.build_frozen_model",
            side_effect=lambda model_cfg, load_from, fsdp_cfg, **kwargs: teachers_by_path[str(load_from)],
        ):
            return TrainTeacherManager(config, chunk_size=None, device=device)

    @staticmethod
    def _teacher_outputs(offset: float, *, topk: bool):
        def _forward(seq_ctx: Any, loss_ctx: Any) -> dict[str, Any]:
            base = seq_ctx.input_ids.float() + offset
            if not topk:
                return {"loss": base, "logits": None}
            ids = seq_ctx.input_ids.long()
            return {
                "loss": torch.stack([base, base + 0.5], dim=-1),
                "logits": torch.stack([ids, ids + 100], dim=-1),
            }

        return _forward

    def test_collect_targets_writes_compact_targets_for_sampled_and_topk(self) -> None:
        # 行为:真实 TrainBatch 上各 Teacher 分块前向后把监督位目标写回统一槽位,
        # 展开的稠密 loss 字段与 Teacher 输出一致;sampled 与 top-k 两种模式均正确。
        for mode, top_k in (("sampled_token", None), ("topk", 2)):
            with self.subTest(mode=mode):
                loss_config = (
                    _make_loss_config()
                    if mode == "sampled_token"
                    else _make_loss_config(loss_mode="reverse", use_policy_gradient=False, top_k=2)
                )
                data_source_teacher_map = {"src0": "teacher_0", "src1": "teacher_1"}
                distill_cfg = self._distill_config(
                    loss_config,
                    teacher_names=["teacher_0", "teacher_1"],
                    model_cfgs=[Qwen3Dense4BConfig(), Qwen3Dense4BConfig()],
                    data_source_teacher_map=data_source_teacher_map,
                )
                states = [
                    self._state(1, prompt=[10, 11], response=[20, 21], data_source="src0"),
                    self._state(2, prompt=[30, 31], response=[40, 41], data_source="src1"),
                ]
                teacher_loss_keys = ["teacher_logprobs"]
                if mode == "topk":
                    teacher_loss_keys = ["teacher_indices", "teacher_logprobs", "target_token_ids"]
                batch = self._train_batch(
                    states,
                    distill_cfg,
                    pack_max_length=6,
                    teacher_loss_keys=teacher_loss_keys,
                )
                teachers = [
                    MagicMock(side_effect=self._teacher_outputs(10.0, topk=mode == "topk")),
                    MagicMock(side_effect=self._teacher_outputs(20.0, topk=mode == "topk")),
                ]
                manager = self._make_manager(
                    ["teacher_0", "teacher_1"],
                    [Qwen3Dense4BConfig(), Qwen3Dense4BConfig()],
                    teachers,
                    data_source_teacher_map=data_source_teacher_map,
                    mode=mode,
                    top_k=top_k,
                )

                manager.collect_targets(batch, device="cpu")

                (pack,) = list(
                    batch.iter_packs(
                        [(0, 1)],
                        PackSpec(
                            need_visual=False,
                            need_routed_experts=False,
                            loss_keys=("teacher_logprobs", "target_token_ids"),
                            require_teacher_targets=True,
                            device="cpu",
                        ),
                    )
                )
                if mode == "sampled_token":
                    expected_logprobs = torch.tensor([[0.0, 21.0, 30.0, 0.0, 51.0, 60.0]])
                    torch.testing.assert_close(pack.loss_fields["teacher_logprobs"], expected_logprobs)
                    self.assertIsNone(pack.loss_fields.get("target_token_ids"))
                else:
                    expected_base = torch.tensor([[0.0, 21.0, 30.0, 0.0, 51.0, 60.0]])
                    expected_logprobs = torch.stack([expected_base, expected_base + 0.5], dim=-1)
                    expected_logprobs[0, 0] = 0.0
                    expected_logprobs[0, 3] = 0.0
                    expected_ids = torch.tensor(
                        [[[0, 0], [11, 111], [20, 120], [0, 0], [31, 131], [40, 140]]],
                        dtype=torch.long,
                    )
                    torch.testing.assert_close(pack.loss_fields["teacher_logprobs"], expected_logprobs)
                    torch.testing.assert_close(pack.loss_fields["target_token_ids"], expected_ids)

    def test_collect_targets_gathers_sp_shards_and_trims_padding(self) -> None:
        # 行为:SP 下 Teacher 输出先 all-gather、再按 global_seq_len 裁掉 SP padding,
        # 样本内跨 shard 的 token 按全局顺序正确写回。
        sp_mesh = SimpleNamespace(size=lambda: 2, get_local_rank=lambda: 0, get_group=lambda: None)

        def fake_split(tensor: torch.Tensor, dim: int, sp_mesh: Any, split_size: int | None = None) -> torch.Tensor:
            return tensor.narrow(dim, 0, tensor.shape[dim] // 2).clone()

        def fake_all_gather(shards: list[torch.Tensor], tensor: torch.Tensor, group: Any = None) -> None:
            shards[0].copy_(tensor)
            shards[1].copy_(tensor + 100.0)

        loss_config = _make_loss_config()
        data_source_teacher_map = {"src0": "teacher_0"}
        distill_cfg = self._distill_config(
            loss_config,
            teacher_names=["teacher_0"],
            model_cfgs=[Qwen3Dense4BConfig()],
            data_source_teacher_map=data_source_teacher_map,
        )
        states = [self._state(1, prompt=[10, 11], response=[20, 21, 22, 23], data_source="src0")]
        # 真实长度 5（输入 6 去掉最后一个 token）保持奇数，SP=2 补到 6，gather 必须裁回 5。
        batch = self._train_batch(
            states,
            distill_cfg,
            pack_max_length=5,
            teacher_loss_keys=["teacher_indices", "teacher_logprobs"],
        )
        manager = self._make_manager(
            ["teacher_0"],
            [Qwen3Dense4BConfig()],
            [MagicMock(side_effect=self._teacher_outputs(10.0, topk=False))],
            data_source_teacher_map=data_source_teacher_map,
        )

        with (
            patch("xtuner.v1.data_proto.sequence_context.split_for_sequence_parallel", side_effect=fake_split),
            patch("xtuner.v1.data_proto.utils.split_for_sequence_parallel", side_effect=fake_split),
            patch("xtuner.v1.loss.utils.split_for_sequence_parallel", side_effect=fake_split),
            patch("xtuner.v1.data_proto.sequence_context.dist.all_gather", side_effect=fake_all_gather),
        ):
            manager.collect_targets(batch, sp_mesh=sp_mesh, device="cpu")

        (pack,) = list(
            batch.iter_packs(
                [(0,)],
                PackSpec(
                    need_visual=False,
                    need_routed_experts=False,
                    loss_keys=("teacher_logprobs",),
                    require_teacher_targets=True,
                    device="cpu",
                ),
            )
        )
        # 样本 ids [10, 11, 20, 21, 22] -> rank-0 分片 [10, 11, 20]，rank-1 分片 +100。
        # gather 后裁回 5 行：[20, 21, 30, 120, 121]；监督位 1..4 同时命中 rank-1 的首个 token。
        expected_logprobs = torch.tensor([[0.0, 21.0, 30.0, 120.0, 121.0]])
        torch.testing.assert_close(pack.loss_fields["teacher_logprobs"], expected_logprobs)

    def test_collect_targets_runs_dummy_pack_for_zero_hit_rank(self) -> None:
        # 行为:全局命中但本 rank 0 样本的 Teacher 仍激活并跑 1024-token 分块 dummy pack;
        # 全局未命中的 Teacher 完全跳过,dummy pack 不写入任何样本目标。
        dummy_seen: list[Any] = []
        called: list[int] = []

        def make_teacher(index: int):
            def _forward(seq_ctx: Any, loss_ctx: Any) -> dict[str, Any]:
                called.append(index)
                if index == 0:
                    dummy_seen.append(seq_ctx)
                base = seq_ctx.input_ids.float() + (index + 1) * 10.0
                return {"loss": base, "logits": None}

            return MagicMock(side_effect=_forward)

        loss_config = _make_loss_config()
        data_source_teacher_map = {"src": "teacher_2"}
        distill_cfg = self._distill_config(
            loss_config,
            teacher_names=["teacher_0", "teacher_1", "teacher_2"],
            model_cfgs=[Qwen3Dense4BConfig(compile_cfg=False)] * 3,
            data_source_teacher_map=data_source_teacher_map,
        )
        states = [self._state(1, prompt=[10, 11], response=[20, 21], data_source="src")]
        batch = self._train_batch(
            states,
            distill_cfg,
            pack_max_length=2048,
            teacher_loss_keys=["teacher_indices", "teacher_logprobs"],
        )
        manager = self._make_manager(
            ["teacher_0", "teacher_1", "teacher_2"],
            [Qwen3Dense4BConfig(compile_cfg=False)] * 3,
            [make_teacher(0), make_teacher(1), make_teacher(2)],
            data_source_teacher_map=data_source_teacher_map,
        )

        with patch.object(manager, "_global_max_count", side_effect=[1, 0, 1]):
            manager.collect_targets(batch, device="cpu")

        self.assertEqual(called, [0, 2])
        self.assertEqual(len(dummy_seen), 1)
        dummy = dummy_seen[0]
        # 0 命中 Teacher 的 dummy 收缩到 128（单段），不再跑满 2048。
        self.assertEqual(dummy.input_ids.shape, (1, 128))
        self.assertEqual(dummy.cu_seq_lens_q.tolist(), [0, 128])
        self.assertTrue(dummy.input_ids.eq(0).all())

        (pack,) = list(
            batch.iter_packs(
                [(0,)],
                PackSpec(
                    need_visual=False,
                    need_routed_experts=False,
                    loss_keys=("teacher_logprobs",),
                    require_teacher_targets=True,
                    device="cpu",
                ),
            )
        )
        # Only teacher_2's values are written: sample ids [10, 11, 20] + 30, supervised at position 1..2.
        self.assertEqual(pack.loss_fields["teacher_logprobs"][0, 1:3].tolist(), [41.0, 50.0])

    def test_only_llm_forward_composed_teacher_is_plain_text_and_fails_fast_on_pixels(self) -> None:
        # only_llm_forward 组合 Teacher 收到像素 Ref 时，在像素解析和 Teacher 前向前直接报错。
        import ray

        teacher_cfg = Qwen3VLDense4BConfig(only_llm_forward=True)
        data_source_teacher_map = {"src": "teacher"}
        distill_cfg = self._distill_config(
            _make_loss_config(),
            teacher_names=["teacher"],
            model_cfgs=[teacher_cfg],
            data_source_teacher_map=data_source_teacher_map,
        )
        pixel_ref = ray.ObjectRef.from_random()
        batch = self._train_batch(
            [
                self._state(
                    1, prompt=[10, 11], response=[20, 21], data_source="src", mm_info={"pixel_values": pixel_ref}
                )
            ],
            distill_cfg,
            pack_max_length=4,
            teacher_loss_keys=["teacher_indices", "teacher_logprobs"],
        )
        teacher = MagicMock()
        manager = self._make_manager(
            ["teacher"], [teacher_cfg], [teacher], data_source_teacher_map=data_source_teacher_map
        )

        with (
            patch.object(ray, "get") as ray_get,
            self.assertRaisesRegex(ValueError, "plain-text or only_llm_forward"),
        ):
            manager.collect_targets(batch, device="cpu")

        ray_get.assert_not_called()
        teacher.assert_not_called()

    def test_collect_targets_resolves_visuals_lazily_per_chunk(self) -> None:
        # 行为:多模态 Teacher 每个 chunk 只解析一次 pixel_values;纯文本 Teacher 与
        # 两类 Teacher 均不解析 rollout_routed_experts;结束后源 refs 保持不变。
        import numpy as np
        import ray

        px_1 = np.full((2, 4), 2.5, dtype=np.float32)
        exp_0 = np.arange(3 * 2 * 2, dtype=np.uint16).reshape(3, 2, 2)
        exp_1 = (np.arange(3 * 2 * 2, dtype=np.uint16) + 1).reshape(3, 2, 2)
        px_ref_1 = ray.ObjectRef.from_random()
        exp_ref_0 = ray.ObjectRef.from_random()
        exp_ref_1 = ray.ObjectRef.from_random()
        store: dict[Any, Any] = {px_ref_1: px_1, exp_ref_0: exp_0, exp_ref_1: exp_1}
        resolved_refs: list[Any] = []

        def fake_ray_get(refs: Any) -> Any:
            if isinstance(refs, list):
                resolved_refs.extend(refs)
                return [store[ref] for ref in refs]
            resolved_refs.append(refs)
            return store[refs]

        loss_config = _make_loss_config()
        data_source_teacher_map = {"vl_src": "vl_teacher", "text_src": "text_teacher"}
        distill_cfg = self._distill_config(
            loss_config,
            teacher_names=["vl_teacher", "text_teacher"],
            model_cfgs=[Qwen3VLDense4BConfig(), Qwen3Dense4BConfig()],
            data_source_teacher_map=data_source_teacher_map,
        )
        states = [
            self._state(
                1,
                prompt=[10, 11],
                response=[20, 21],
                data_source="text_src",
                routed_experts=exp_ref_0,
            ),
            self._state(
                2,
                prompt=[10, 11],
                response=[30, 31],
                data_source="vl_src",
                mm_info={"pixel_values": px_ref_1},
                routed_experts=exp_ref_1,
            ),
        ]
        batch = self._train_batch(
            states,
            distill_cfg,
            pack_max_length=8,
            teacher_loss_keys=["teacher_indices", "teacher_logprobs"],
            has_routed_experts=True,
        )
        seen_seq_ctx: dict[int, Any] = {}

        def make_teacher(index: int):
            def _forward(seq_ctx: Any, loss_ctx: Any) -> dict[str, Any]:
                seen_seq_ctx[index] = seq_ctx
                return {"loss": seq_ctx.input_ids.float() + (index + 1) * 10.0, "logits": None}

            return MagicMock(side_effect=_forward)

        manager = self._make_manager(
            ["vl_teacher", "text_teacher"],
            [Qwen3VLDense4BConfig(), Qwen3Dense4BConfig()],
            [make_teacher(0), make_teacher(1)],
            data_source_teacher_map=data_source_teacher_map,
        )

        with patch.object(ray, "get", side_effect=fake_ray_get):
            manager.collect_targets(batch, device="cpu")

        # Only the composed Teacher's sample resolved its pixel ref; routes never resolved.
        self.assertEqual(resolved_refs, [px_ref_1])
        self.assertNotIn(exp_ref_0, resolved_refs)
        self.assertNotIn(exp_ref_1, resolved_refs)
        torch.testing.assert_close(seen_seq_ctx[0].pixel_values, torch.as_tensor(px_1))
        self.assertIsNone(seen_seq_ctx[0].rollout_routed_experts)
        self.assertIsNone(seen_seq_ctx[1].pixel_values)
        self.assertIsNone(seen_seq_ctx[1].rollout_routed_experts)

        # Student re-materialization still sees pristine source refs and can resolve them itself.
        resolved_refs.clear()
        self.assertIs(states[0].routed_experts, exp_ref_0)
        self.assertIs(states[1].routed_experts, exp_ref_1)
        self.assertIs(states[1].mm_info["pixel_values"], px_ref_1)
        with patch.object(ray, "get", side_effect=fake_ray_get):
            (student_pack,) = list(
                batch.iter_packs(
                    [(0, 1)],
                    PackSpec(need_visual=True, need_routed_experts=True, device="cpu"),
                )
            )
        torch.testing.assert_close(student_pack.seq_ctx.pixel_values, torch.as_tensor(px_1))
        self.assertEqual(student_pack.seq_ctx.rollout_routed_experts.shape, (8, 2, 2))
        self.assertEqual(student_pack.seq_ctx.rollout_routed_experts[:3, 0, 0].tolist(), [0, 4, 8])
        self.assertEqual(student_pack.seq_ctx.rollout_routed_experts[3:6, 0, 0].tolist(), [1, 5, 9])

    def test_collect_targets_topk_257_allows_zero_hit_and_hit_ranks(self) -> None:
        # 多 Teacher top_k=257：0 命中 Teacher 跑 dummy，命中 Teacher 正常写回，不再出现跨 rank 非对称失败。
        top_k = 257
        data_source_teacher_map = {"hit": "teacher_1"}
        model_cfgs = [Qwen3Dense4BConfig(compile_cfg=False), Qwen3Dense4BConfig(compile_cfg=False)]
        distill_cfg = self._distill_config(
            _make_loss_config(loss_mode="reverse", use_policy_gradient=False, top_k=top_k),
            teacher_names=["teacher_0", "teacher_1"],
            model_cfgs=model_cfgs,
            data_source_teacher_map=data_source_teacher_map,
        )
        batch = self._train_batch(
            [self._state(1, prompt=[10, 11], response=[20, 21], data_source="hit")],
            distill_cfg,
            pack_max_length=4,
            teacher_loss_keys=["teacher_indices", "teacher_logprobs", "target_token_ids"],
        )
        called: list[int] = []

        def make_teacher(index: int):
            def forward(seq_ctx: Any, loss_ctx: Any) -> SimpleNamespace:
                called.append(index)
                base = seq_ctx.input_ids.float() + (index + 1) * 10.0
                ids = seq_ctx.input_ids.long()
                return SimpleNamespace(
                    loss=base.unsqueeze(-1).expand(*base.shape, top_k),
                    logits=ids.unsqueeze(-1).expand(*ids.shape, top_k),
                )

            return MagicMock(side_effect=forward)

        manager = self._make_manager(
            ["teacher_0", "teacher_1"],
            model_cfgs,
            [make_teacher(0), make_teacher(1)],
            data_source_teacher_map=data_source_teacher_map,
            mode="topk",
            top_k=top_k,
        )
        with patch.object(manager, "_global_max_count", side_effect=[1, 1]):
            manager.collect_targets(batch, device="cpu")

        self.assertEqual(called, [0, 1])
        (pack,) = list(
            batch.iter_packs(
                [(0,)],
                PackSpec(
                    need_visual=False,
                    need_routed_experts=False,
                    loss_keys=("teacher_logprobs", "target_token_ids"),
                    require_teacher_targets=True,
                    device="cpu",
                ),
            )
        )
        self.assertEqual(pack.loss_fields["teacher_logprobs"].shape, (1, 4, top_k))
        self.assertEqual(pack.loss_fields["target_token_ids"].shape, (1, 4, top_k))
        self.assertEqual(pack.loss_fields["teacher_logprobs"][0, 1, 0].item(), 31.0)
        self.assertEqual(pack.loss_fields["target_token_ids"][0, 2, 0].item(), 20)

    def test_collect_targets_device_conflicts_fail_fast(self) -> None:
        # 行为:manager 驻留设备与显式 collect_targets 设备冲突时立即 ValueError;
        # 一致设备正常写回,且裸 cuda 与 cuda:<current> 视为同一设备。
        loss_config = _make_loss_config()
        data_source_teacher_map = {"src0": "teacher_0"}
        distill_cfg = self._distill_config(
            loss_config,
            teacher_names=["teacher_0"],
            model_cfgs=[Qwen3Dense4BConfig()],
            data_source_teacher_map=data_source_teacher_map,
        )
        states = [self._state(1, prompt=[10, 11], response=[20, 21], data_source="src0")]
        batch = self._train_batch(
            states,
            distill_cfg,
            pack_max_length=4,
            teacher_loss_keys=["teacher_indices", "teacher_logprobs"],
        )
        teacher = MagicMock(side_effect=self._teacher_outputs(10.0, topk=False))
        manager = self._make_manager(
            ["teacher_0"],
            [Qwen3Dense4BConfig()],
            [teacher],
            data_source_teacher_map=data_source_teacher_map,
            device="cpu",
        )

        with self.assertRaisesRegex(ValueError, "conflicts with manager residency device"):
            manager.collect_targets(batch, device="cuda")
        manager.collect_targets(batch, device="cpu")
        teacher.assert_called_once()

    def test_devices_match_handles_cuda_current_device_alias(self) -> None:
        # 行为:裸 cuda 只在索引等于 current_device 时匹配 cuda:N;不同索引或设备类型不匹配。
        with patch("torch.cuda.current_device", return_value=0):
            self.assertTrue(_devices_match(torch.device("cuda"), torch.device("cuda:0")))
            self.assertTrue(_devices_match(torch.device("cuda:0"), torch.device("cuda")))
        self.assertFalse(_devices_match(torch.device("cuda:0"), torch.device("cuda:1")))
        self.assertFalse(_devices_match(torch.device("cpu"), torch.device("cuda")))

    def test_collect_targets_skips_all_when_no_rank_hits_any_teacher(self) -> None:
        # 行为:本 rank 没有任何样本命中任何 Teacher 时,不激活模型、不调用 Teacher、
        # timings 为空,清洁跳过全部 Teacher。
        loss_config = _make_loss_config()
        data_source_teacher_map = {"src0": "teacher_0"}
        distill_cfg = self._distill_config(
            loss_config,
            teacher_names=["teacher_0"],
            model_cfgs=[Qwen3Dense4BConfig()],
            data_source_teacher_map=data_source_teacher_map,
        )
        states = [self._state(1, prompt=[10, 11], response=[20, 21], data_source="src0")]
        batch = self._train_batch(
            states,
            distill_cfg,
            pack_max_length=4,
            teacher_loss_keys=["teacher_indices", "teacher_logprobs"],
            adapter=DistillationTrainerAdapter(None),
        )
        teacher = MagicMock(side_effect=self._teacher_outputs(10.0, topk=False))
        manager = self._make_manager(
            ["teacher_0"],
            [Qwen3Dense4BConfig()],
            [teacher],
            data_source_teacher_map=data_source_teacher_map,
        )

        timings = manager.collect_targets(batch, device="cpu")

        teacher.assert_not_called()
        self.assertEqual(timings.to_dict(), {})

    def test_collect_targets_sp_gathers_odd_length_topk_with_3d_batch(self) -> None:
        # 行为:SP=2 奇数长度 + 3D-MRoPE Top-K 下,Teacher 输出 all-gather 后裁掉 SP
        # padding,最后一个监督位来自 rank 1 的首个 local token;仅真实 chunk 触发 gather。
        sp_mesh = SimpleNamespace(size=lambda: 2, get_local_rank=lambda: 0, get_group=lambda: None)
        gather_calls: list[int] = []

        def fake_split(tensor: torch.Tensor, dim: int, sp_mesh: Any, split_size: int | None = None) -> torch.Tensor:
            return tensor.narrow(dim, 0, tensor.shape[dim] // 2).clone()

        def fake_all_gather(shards: list[torch.Tensor], tensor: torch.Tensor, group: Any = None) -> None:
            gather_calls.append(int(tensor.shape[1]))
            shards[0].copy_(tensor)
            shards[1].copy_(tensor + 100.0)

        loss_config = _make_loss_config(loss_mode="reverse", use_policy_gradient=False, top_k=2)
        data_source_teacher_map = {"src0": "teacher_0"}
        distill_cfg = self._distill_config(
            loss_config,
            teacher_names=["teacher_0"],
            model_cfgs=[Qwen3VLDense4BConfig()],
            data_source_teacher_map=data_source_teacher_map,
        )
        states = [self._state(1, prompt=[10, 11], response=[20, 21, 22, 23], data_source="src0")]
        # 真实长度 5（输入 6 去掉最后一个 token）保持奇数；SP=2 补到 6，gather 必须裁回 5。
        batch = self._train_batch(
            states,
            distill_cfg,
            pack_max_length=5,
            teacher_loss_keys=["teacher_indices", "teacher_logprobs", "target_token_ids"],
            use_3d=True,
        )
        seen_position_shapes: list[tuple[int, ...]] = []

        def forward(seq_ctx: Any, loss_ctx: Any) -> dict[str, Any]:
            seen_position_shapes.append(tuple(seq_ctx.position_ids.shape))
            base = seq_ctx.input_ids.float()
            ids = seq_ctx.input_ids.long()
            return {"loss": torch.stack([base, base + 0.5], dim=-1), "logits": torch.stack([ids, ids + 100], dim=-1)}

        manager = self._make_manager(
            ["teacher_0"],
            [Qwen3VLDense4BConfig()],
            [MagicMock(side_effect=forward)],
            data_source_teacher_map=data_source_teacher_map,
            mode="topk",
            top_k=2,
        )

        with (
            patch("xtuner.v1.data_proto.sequence_context.split_for_sequence_parallel", side_effect=fake_split),
            patch("xtuner.v1.data_proto.sequence_context.dist.all_gather", side_effect=fake_all_gather),
        ):
            manager.collect_targets(batch, sp_mesh=sp_mesh, device="cpu")

        # Composed Teacher keeps the Student's 3D MRoPE layout on the SP-local shard.
        self.assertEqual(seen_position_shapes, [(3, 1, 3)])
        # Top-K gathers both logprobs and token ids; no dummy pack ever reaches this path.
        self.assertEqual(gather_calls, [3, 3])

        (pack,) = list(
            batch.iter_packs(
                [(0,)],
                PackSpec(
                    need_visual=False,
                    need_routed_experts=False,
                    loss_keys=("teacher_logprobs", "target_token_ids"),
                    require_teacher_targets=True,
                    device="cpu",
                ),
            )
        )
        dense_lp = pack.loss_fields["teacher_logprobs"]
        dense_ids = pack.loss_fields["target_token_ids"]
        # fake split 返回 rank-0 本地 ids [10, 11, 20]；fake gather 追加 local + 100
        # -> [10, 11, 20, 110, 111]，gather_sequence 再裁掉 SP padding 回 5。
        expected_lp = torch.zeros((1, 5, 2))
        expected_ids = torch.zeros((1, 5, 2), dtype=torch.long)
        for position, value in ((1, 11.0), (2, 20.0), (3, 110.0), (4, 111.0)):
            expected_lp[0, position] = torch.tensor([value, value + 0.5])
        for position, value in ((1, 11), (2, 20), (3, 110), (4, 111)):
            expected_ids[0, position] = torch.tensor([value, value + 100])
        torch.testing.assert_close(dense_lp, expected_lp)
        torch.testing.assert_close(dense_ids, expected_ids)

    def test_collect_targets_sp_dummy_lengths(self) -> None:
        # 行为：dummy pack 长度按 SP 缩放并受 pack_max_length 上限约束,
        # 经真实 LogProbConfig sp_split 后 shifted_labels 与 seq_ctx 分片长度严格一致。
        for sp_size, pack_max_length, expected_local in (
            (1, 262144, 128),
            (16, 262144, 8),
            (64, 262144, 8),
            (16, 50, 4),
        ):
            with self.subTest(sp_size=sp_size, pack_max_length=pack_max_length):
                sp_mesh = SimpleNamespace(size=lambda s=sp_size: s, get_local_rank=lambda: 0, get_group=lambda: None)
                seen: list[tuple[int, int]] = []

                def fake_split(
                    tensor: torch.Tensor, dim: int, sp_mesh: Any, split_size: int | None = None
                ) -> torch.Tensor:
                    return tensor.narrow(dim, 0, tensor.shape[dim] // sp_size).clone()

                def record(seq_ctx: Any, loss_ctx: Any) -> dict[str, Any]:
                    labels = loss_ctx["lm"].loss_kwargs.shifted_labels
                    seen.append((int(seq_ctx.input_ids.shape[1]), int(labels.shape[1])))
                    return {"loss": seq_ctx.input_ids.float(), "logits": None}

                loss_config = _make_loss_config()
                data_source_teacher_map = {"src": "teacher_1"}
                distill_cfg = self._distill_config(
                    loss_config,
                    teacher_names=["teacher_0", "teacher_1"],
                    model_cfgs=[Qwen3Dense4BConfig(compile_cfg=False)] * 2,
                    data_source_teacher_map=data_source_teacher_map,
                )
                states = [self._state(1, prompt=[10, 11], response=[20, 21], data_source="src")]
                batch = self._train_batch(
                    states,
                    distill_cfg,
                    pack_max_length=pack_max_length,
                    teacher_loss_keys=["teacher_indices", "teacher_logprobs"],
                )
                manager = self._make_manager(
                    ["teacher_0", "teacher_1"],
                    [Qwen3Dense4BConfig(compile_cfg=False)] * 2,
                    [MagicMock(side_effect=record), MagicMock(side_effect=self._teacher_outputs(10.0, topk=False))],
                    data_source_teacher_map=data_source_teacher_map,
                )

                def fake_all_gather(shards: list[torch.Tensor], tensor: torch.Tensor, group: Any = None) -> None:
                    for shard in shards:
                        shard.copy_(tensor)

                with (
                    patch("xtuner.v1.data_proto.sequence_context.split_for_sequence_parallel", side_effect=fake_split),
                    patch("xtuner.v1.data_proto.utils.split_for_sequence_parallel", side_effect=fake_split),
                    patch("xtuner.v1.loss.utils.split_for_sequence_parallel", side_effect=fake_split),
                    patch("xtuner.v1.data_proto.sequence_context.dist.all_gather", side_effect=fake_all_gather),
                    patch.object(manager, "_global_max_count", side_effect=[1, 1]),
                ):
                    manager.collect_targets(batch, sp_mesh=sp_mesh if sp_size > 1 else None, device="cpu")

                self.assertEqual(seen, [(expected_local, expected_local)])

    def test_collect_targets_dynamic_pad_262k_sp_and_dummy(self) -> None:
        # 行为：262K 槽位下真实 chunk 只按真实长度（19 token）物化并经 SP=16 切成 2；
        # 0 命中 Teacher 走缩小 dummy=128（分片 8），紧凑写回覆盖两个样本的全部监督位。
        pack_max_length, sp_size = 262144, 16
        sp_mesh = SimpleNamespace(size=lambda: sp_size, get_local_rank=lambda: 0, get_group=lambda: None)

        def fake_split(tensor: torch.Tensor, dim: int, sp_mesh: Any, split_size: int | None = None) -> torch.Tensor:
            return tensor.narrow(dim, 0, tensor.shape[dim] // sp_size).clone()

        def fake_all_gather(shards: list[torch.Tensor], tensor: torch.Tensor, group: Any = None) -> None:
            shards[0].copy_(tensor)
            for rank in range(1, sp_size):
                shards[rank].copy_(tensor + 100.0)

        seen: dict[str, list[tuple[int, int]]] = {"t0": [], "t1": []}

        def record(name: str):
            def _forward(seq_ctx: Any, loss_ctx: Any) -> dict[str, Any]:
                labels = getattr(loss_ctx["lm"].loss_kwargs, "shifted_labels", seq_ctx.input_ids)
                seen[name].append((int(seq_ctx.input_ids.shape[1]), int(labels.shape[1])))
                ids = seq_ctx.input_ids
                return {
                    "loss": torch.stack([ids.float(), ids.float() + 0.5], dim=-1),
                    "logits": torch.stack([ids, ids + 100], dim=-1),
                }

            return _forward

        loss_config = _make_loss_config(loss_mode="reverse", use_policy_gradient=False, top_k=2)
        data_source_teacher_map = {"a": "t0", "b": "t1"}
        distill_cfg = self._distill_config(
            loss_config,
            teacher_names=["t0", "t1"],
            model_cfgs=[Qwen3Dense4BConfig(compile_cfg=False)] * 2,
            data_source_teacher_map=data_source_teacher_map,
        )
        states = [
            self._state(1, prompt=list(range(100, 102)), response=list(range(102, 110)), data_source="a"),
            self._state(2, prompt=list(range(200, 202)), response=list(range(202, 211)), data_source="a"),
        ]
        batch = self._train_batch(
            states,
            distill_cfg,
            pack_max_length=pack_max_length,
            teacher_loss_keys=["teacher_indices", "teacher_logprobs", "target_token_ids"],
        )
        manager = self._make_manager(
            ["t0", "t1"],
            [Qwen3Dense4BConfig(compile_cfg=False)] * 2,
            [MagicMock(side_effect=record("t0")), MagicMock(side_effect=record("t1"))],
            data_source_teacher_map=data_source_teacher_map,
            mode="topk",
            top_k=2,
        )
        with (
            patch("xtuner.v1.data_proto.sequence_context.split_for_sequence_parallel", side_effect=fake_split),
            patch("xtuner.v1.data_proto.utils.split_for_sequence_parallel", side_effect=fake_split),
            patch("xtuner.v1.loss.utils.split_for_sequence_parallel", side_effect=fake_split),
            patch("xtuner.v1.data_proto.sequence_context.dist.all_gather", side_effect=fake_all_gather),
            patch.object(manager, "_global_max_count", side_effect=[1, 1]),
        ):
            manager.collect_targets(batch, sp_mesh=sp_mesh, device="cpu")

        # 真实 chunk: 19 token -> SP 补到 32 -> 本地 2；dummy: 128 -> 本地 8。
        self.assertEqual(seen, {"t0": [(2, 2)], "t1": [(8, 8)]})

        (pack,) = list(
            batch.iter_packs(
                [(0, 1)],
                PackSpec(
                    need_visual=False,
                    need_routed_experts=False,
                    loss_keys=("teacher_logprobs", "target_token_ids"),
                    require_teacher_targets=True,
                    device="cpu",
                ),
            )
        )
        # 物化时仍按 pack_max_length 展开（ActorWorker 侧不传 pad_to），紧凑目标落在监督位上。
        self.assertEqual(pack.loss_fields["teacher_logprobs"].shape, (1, pack_max_length, 2))
        self.assertEqual(pack.loss_fields["target_token_ids"].shape, (1, pack_max_length, 2))

    def test_kda_fla_sp_floor_runtime_and_guards(self) -> None:
        # 行为：KDA FLA SP 下界按 ceil(pack_max_length/sp_size) >= conv_kernel_size-1 统一判定
        # (SP=16,k=4 时 32 拒/47 过),inactive Teacher 不拦截当前 batch,
        # 且本地 0 包但全局 active 的 Teacher 在模型激活前同步 fail-fast。
        from xtuner.v1.model.compose.glm53.glm53_config import Glm53BaseConfig
        from xtuner.v1.model.moe.glm53.glm53 import Glm53TextMoEConfig
        from xtuner.v1.module.attention.kda import KDAConfig

        def kda(kernel: int, sp_impl: str) -> KDAConfig:
            return KDAConfig(num_heads=4, head_dim=16, conv_kernel_size=kernel, sp_impl=sp_impl)  # type: ignore[arg-type]

        def fake_split(tensor: torch.Tensor, dim: int, sp_mesh: Any, split_size: int | None = None) -> torch.Tensor:
            return tensor.narrow(dim, 0, tensor.shape[dim] // 16).clone()

        sp_size = 16
        sp_mesh = SimpleNamespace(size=lambda: sp_size, get_local_rank=lambda: 0, get_group=lambda: None)
        seen: dict[str, list[tuple[int, int]]] = {"fla_k4": [], "fla_k17_inactive": [], "ulysses_k4": []}

        def record(name: str):
            def _forward(seq_ctx: Any, loss_ctx: Any) -> dict[str, Any]:
                labels = loss_ctx["lm"].loss_kwargs.shifted_labels
                seen[name].append((int(seq_ctx.input_ids.shape[1]), int(labels.shape[1])))
                return {"loss": seq_ctx.input_ids.float(), "logits": None}

            return _forward

        model_cfgs = [
            Glm53BaseConfig(compile_cfg=False, text_config=Glm53TextMoEConfig(linear_attention=kda(4, "fla"))),
            Glm53TextMoEConfig(compile_cfg=False, linear_attention=kda(17, "fla")),
            Glm53TextMoEConfig(compile_cfg=False, linear_attention=kda(4, "ulysses")),
        ]
        teacher_names = ["fla_k4", "fla_k17_inactive", "ulysses_k4"]
        data_source_teacher_map = {"fla": "fla_k4", "inactive": "fla_k17_inactive", "uly": "ulysses_k4"}
        loss_config = _make_loss_config()
        distill_cfg = self._distill_config(
            loss_config,
            teacher_names=teacher_names,
            model_cfgs=model_cfgs,
            data_source_teacher_map=data_source_teacher_map,
        )
        states = [
            self._state(1, prompt=[100, 101], response=list(range(102, 107)), data_source="fla"),
            self._state(2, prompt=[200, 201], response=list(range(202, 208)), data_source="fla"),
            self._state(3, prompt=[300, 301], response=list(range(302, 314)), data_source="uly"),
        ]
        teacher_loss_keys = ["teacher_indices", "teacher_logprobs"]

        # pack_max_length=32 -> ceil(32/16)=2 < min_local_len=3 -> 激活 Teacher 直接拒绝。
        batch32 = self._train_batch(states, distill_cfg, pack_max_length=32, teacher_loss_keys=teacher_loss_keys)
        manager = self._make_manager(
            teacher_names,
            model_cfgs,
            [MagicMock(side_effect=record(name)) for name in teacher_names],
            data_source_teacher_map=data_source_teacher_map,
        )

        def fake_all_gather(shards: list[torch.Tensor], tensor: torch.Tensor, group: Any = None) -> None:
            for shard in shards:
                shard.copy_(tensor)

        with (
            patch("xtuner.v1.data_proto.sequence_context.split_for_sequence_parallel", side_effect=fake_split),
            patch("xtuner.v1.data_proto.utils.split_for_sequence_parallel", side_effect=fake_split),
            patch("xtuner.v1.loss.utils.split_for_sequence_parallel", side_effect=fake_split),
            patch("xtuner.v1.data_proto.sequence_context.dist.all_gather", side_effect=fake_all_gather),
            patch.object(manager, "_global_max_count", side_effect=[1, 0, 1]),
        ):
            with self.assertRaisesRegex(ValueError, "requires local SP length >= 3"):
                manager.collect_targets(batch32, sp_mesh=sp_mesh, device="cpu")

        # pack_max_length=47 -> ceil(47/16)=3 通过；inactive Teacher 不拦截当前 batch。
        batch47 = self._train_batch(states, distill_cfg, pack_max_length=47, teacher_loss_keys=teacher_loss_keys)
        with (
            patch("xtuner.v1.data_proto.sequence_context.split_for_sequence_parallel", side_effect=fake_split),
            patch("xtuner.v1.data_proto.utils.split_for_sequence_parallel", side_effect=fake_split),
            patch("xtuner.v1.loss.utils.split_for_sequence_parallel", side_effect=fake_split),
            patch("xtuner.v1.data_proto.sequence_context.dist.all_gather", side_effect=fake_all_gather),
            patch.object(manager, "_global_max_count", side_effect=[1, 0, 1]),
        ):
            manager.collect_targets(batch47, sp_mesh=sp_mesh, device="cpu")
        self.assertEqual(seen, {"fla_k4": [(3, 3)], "fla_k17_inactive": [], "ulysses_k4": [(1, 1)]})

        # 本地 0 包但全局 active 的 Teacher 在 with_model 之前同步报错。
        empty_batch = self._train_batch([], distill_cfg, pack_max_length=32, teacher_loss_keys=teacher_loss_keys)
        with (
            patch.object(manager, "_global_max_count", return_value=1),
            patch.object(manager._pool, "with_model") as mock_with_model,
        ):
            with self.assertRaisesRegex(ValueError, "requires local SP length >= 3"):
                manager.collect_targets(empty_batch, sp_mesh=sp_mesh, device="cpu")
        mock_with_model.assert_not_called()

    def test_torch_compile_teacher_fixed_length_fallback_semantics(self) -> None:
        # BF16 Teacher：compile_cfg=None/True/非空 dict 回退固定长度；False/{} 保留动态 pad。
        pack_max_length = 256
        for compile_cfg, expected_length in (
            (None, pack_max_length),
            (True, pack_max_length),
            ({"model.forward": {"fullgraph": True}}, pack_max_length),
            (False, 2),
            ({}, 2),
        ):
            with self.subTest(compile_cfg=compile_cfg):
                model_cfg = Qwen3Dense4BConfig(compile_cfg=compile_cfg)
                data_source_teacher_map = {"src": "teacher"}
                distill_cfg = self._distill_config(
                    _make_loss_config(),
                    teacher_names=["teacher"],
                    model_cfgs=[model_cfg],
                    data_source_teacher_map=data_source_teacher_map,
                )
                batch = self._train_batch(
                    [self._state(1, prompt=[10, 11], response=[20], data_source="src")],
                    distill_cfg,
                    pack_max_length=pack_max_length,
                    teacher_loss_keys=["teacher_indices", "teacher_logprobs"],
                )
                seen: list[int] = []

                def forward(seq_ctx: Any, loss_ctx: Any) -> SimpleNamespace:
                    seen.append(int(seq_ctx.input_ids.shape[1]))
                    return SimpleNamespace(loss=seq_ctx.input_ids.float(), logits=None)

                manager = self._make_manager(
                    ["teacher"],
                    [model_cfg],
                    [MagicMock(side_effect=forward)],
                    data_source_teacher_map=data_source_teacher_map,
                )
                manager.collect_targets(batch, device="cpu")

                self.assertEqual(seen, [expected_length])

    def test_collect_targets_pack_align_keeps_fixed_and_dynamic_teacher_lengths(self) -> None:
        # 行为:Student 的 pack_align 只影响未显式指定 pad_to 的 pack;自建分块的 Teacher 显式长度优先,
        # 固定形状 Teacher 仍按 pack_max_length 前向,动态 Teacher 按真实长度,0 命中与空 batch 跑缩小 dummy。
        pack_max_length, pack_align = 256, 16
        model_cfgs = [Qwen3Dense4BConfig(compile_cfg=None), Qwen3Dense4BConfig(compile_cfg=False)]
        data_source_teacher_map = {"f": "fixed", "d": "dynamic"}
        distill_cfg = self._distill_config(
            _make_loss_config(),
            teacher_names=["fixed", "dynamic"],
            model_cfgs=model_cfgs,
            data_source_teacher_map=data_source_teacher_map,
        )
        seen: dict[str, list[int]] = {"fixed": [], "dynamic": []}

        def record(name: str):
            def _forward(seq_ctx: Any, loss_ctx: Any) -> dict[str, Any]:
                seen[name].append(int(seq_ctx.input_ids.shape[1]))
                return {"loss": seq_ctx.input_ids.float(), "logits": None}

            return _forward

        manager = self._make_manager(
            ["fixed", "dynamic"],
            model_cfgs,
            [MagicMock(side_effect=record("fixed")), MagicMock(side_effect=record("dynamic"))],
            data_source_teacher_map=data_source_teacher_map,
        )
        teacher_loss_keys = ["teacher_indices", "teacher_logprobs"]
        # 短样本(shifted 长度 2)路由到动态 Teacher;4 token 样本路由到固定形状 Teacher。
        short_state = self._state(1, prompt=[10, 11], response=[20], data_source="d")
        fixed_state = self._state(2, prompt=[100, 101], response=[102, 103, 104], data_source="f")
        batch = self._train_batch(
            [short_state, fixed_state],
            distill_cfg,
            pack_max_length=pack_max_length,
            pack_align=pack_align,
            teacher_loss_keys=teacher_loss_keys,
        )
        # Student 默认 pack 按 16 对齐(short_state shifted 2 -> 16),但 Teacher 走显式长度。
        (student_pack,) = list(
            batch.iter_packs([(0,)], PackSpec(need_visual=False, need_routed_experts=False, device="cpu"))
        )
        self.assertEqual(student_pack.seq_ctx.input_ids.shape[1], 16)

        manager.collect_targets(batch, device="cpu")
        self.assertEqual(seen, {"fixed": [pack_max_length], "dynamic": [2]})

        # 只命中固定形状 Teacher 时,动态 Teacher 的 0 命中 dummy 缩到 128,固定形状仍为 pack_max_length。
        seen["fixed"].clear()
        seen["dynamic"].clear()
        fixed_only = self._train_batch(
            [fixed_state],
            distill_cfg,
            pack_max_length=pack_max_length,
            pack_align=pack_align,
            teacher_loss_keys=teacher_loss_keys,
        )
        with patch.object(manager, "_global_max_count", side_effect=[1, 1]):
            manager.collect_targets(fixed_only, device="cpu")
        self.assertEqual(seen, {"fixed": [pack_max_length], "dynamic": [128]})

        # 空 batch 在两个 Teacher 均全局 active 时也按同一 dummy 契约前向。
        seen["fixed"].clear()
        seen["dynamic"].clear()
        empty_batch = self._train_batch(
            [],
            distill_cfg,
            pack_max_length=pack_max_length,
            pack_align=pack_align,
            teacher_loss_keys=teacher_loss_keys,
        )
        with patch.object(manager, "_global_max_count", side_effect=[1, 1]):
            manager.collect_targets(empty_batch, device="cpu")
        self.assertEqual(seen, {"fixed": [pack_max_length], "dynamic": [128]})

    def test_compose_without_outer_compile_cfg_checks_text_config(self) -> None:
        # 外层缺少 compile_cfg 的组合配置仍根据 text_config 决定是否回退固定长度。
        # 示例：text_config.compile_cfg=None 时真实长度为 2，Teacher 前向应收 pack_max_length=256。
        model_cfg = Qwen3VLDense4BConfig(only_llm_forward=True)
        model_cfg.text_config.compile_cfg = None
        del model_cfg.compile_cfg
        data_source_teacher_map = {"src": "teacher"}
        distill_cfg = self._distill_config(
            _make_loss_config(),
            teacher_names=["teacher"],
            model_cfgs=[model_cfg],
            data_source_teacher_map=data_source_teacher_map,
        )
        batch = self._train_batch(
            [self._state(1, prompt=[10, 11], response=[20], data_source="src")],
            distill_cfg,
            pack_max_length=256,
            teacher_loss_keys=["teacher_indices", "teacher_logprobs"],
        )
        seen: list[int] = []

        def forward(seq_ctx: Any, loss_ctx: Any) -> SimpleNamespace:
            seen.append(int(seq_ctx.input_ids.shape[1]))
            return SimpleNamespace(loss=seq_ctx.input_ids.float(), logits=None)

        manager = self._make_manager(
            ["teacher"],
            [model_cfg],
            [MagicMock(side_effect=forward)],
            data_source_teacher_map=data_source_teacher_map,
        )
        manager.collect_targets(batch, device="cpu")

        self.assertEqual(seen, [256])

    def test_float8_teacher_falls_back_to_fixed_pack_max_length(self) -> None:
        # 行为：Tensor-wise GEMM、Tile-wise Grouped GEMM 与 Compose 包装三种 Float8 Teacher 的
        # 真实 chunk 与 dummy 都回退固定 pack_max_length（避免 cuBLASLt 16 对齐与 Triton per-shape
        # 重编译），显式关闭 torch.compile 的 BF16 Teacher 仍按真实长度动态 pad。
        from xtuner.v1.float8.config import Float8Config, ScalingGranularity
        from xtuner.v1.model.compose.glm53.glm53_config import Glm53BaseConfig
        from xtuner.v1.model.moe.glm53.glm53 import Glm53TextMoEConfig

        float8_cfgs = (
            Qwen3Dense4BConfig(float8_cfg=Float8Config(scaling_granularity_gemm=ScalingGranularity.TENSORWISE)),
            Qwen3MoE30BA3Config(float8_cfg=Float8Config(scaling_granularity_grouped_gemm=ScalingGranularity.TILEWISE)),
            Glm53BaseConfig(
                text_config=Glm53TextMoEConfig(
                    float8_cfg=Float8Config(scaling_granularity_grouped_gemm=ScalingGranularity.TILEWISE)
                )
            ),
        )
        pack_max_length = 256
        src_map = {"f": "f8", "b": "bf16"}
        for float8_cfg in float8_cfgs:
            with self.subTest(cfg=type(float8_cfg).__name__):
                seen: dict[str, list[tuple[int, int, int]]] = {"f8": [], "bf16": []}

                def record(name: str):
                    def _forward(seq_ctx: Any, loss_ctx: Any) -> dict[str, Any]:
                        labels = loss_ctx["lm"].loss_kwargs.shifted_labels
                        seen[name].append(
                            (int(seq_ctx.input_ids.shape[1]), int(labels.shape[1]), int(seq_ctx.global_seq_len))
                        )
                        return {"loss": seq_ctx.input_ids.float(), "logits": None}

                    return _forward

                model_cfgs = [float8_cfg, Qwen3Dense4BConfig(compile_cfg=False)]
                distill_cfg = self._distill_config(
                    _make_loss_config(),
                    teacher_names=["f8", "bf16"],
                    model_cfgs=model_cfgs,
                    data_source_teacher_map=src_map,
                )
                manager = self._make_manager(
                    ["f8", "bf16"],
                    model_cfgs,
                    [MagicMock(side_effect=record("f8")), MagicMock(side_effect=record("bf16"))],
                    data_source_teacher_map=src_map,
                )

                # 1) 真实 chunk 路由到 Float8 Teacher：固定 pack_max_length。
                f8_batch = self._train_batch(
                    [self._state(1, prompt=[10, 11], response=[20], data_source="f")],
                    distill_cfg,
                    pack_max_length=pack_max_length,
                    teacher_loss_keys=["teacher_indices", "teacher_logprobs"],
                )
                manager.collect_targets(f8_batch, device="cpu")
                self.assertEqual(seen["f8"], [(pack_max_length, pack_max_length, pack_max_length)])

                # 2) 0 命中 rank 的 Float8 dummy 同样固定；同批 BF16 Teacher 仍动态缩到真实长度。
                seen["f8"].clear()
                bf16_batch = self._train_batch(
                    [self._state(2, prompt=[30, 31], response=[40], data_source="b")],
                    distill_cfg,
                    pack_max_length=pack_max_length,
                    teacher_loss_keys=["teacher_indices", "teacher_logprobs"],
                )
                with patch.object(manager, "_global_max_count", side_effect=[1, 1]):
                    manager.collect_targets(bf16_batch, device="cpu")
                self.assertEqual(seen["f8"], [(pack_max_length, pack_max_length, pack_max_length)])
                # BF16 Teacher 保持动态：3 个输入 token -> 2 个 pack token。
                self.assertEqual(seen["bf16"], [(2, 2, 2)])

    def test_agrs_teacher_falls_back_to_fixed_pack_max_length(self) -> None:
        # 行为：使用 AGRS dispatcher 的 Teacher(含 compose 包装)自动回退固定 pack_max_length,
        # 真实包与 dummy 包均保持等长通信,避免跨 EP rank all_gather/all_to_all 报错或挂死。
        from xtuner.v1.model.compose.glm53.glm53_config import Glm53BaseConfig
        from xtuner.v1.model.moe.glm53.glm53 import Glm53TextMoEConfig

        pack_max_length, sp_size = 256, 16
        sp_mesh = SimpleNamespace(size=lambda: sp_size, get_local_rank=lambda: 0, get_group=lambda: None)

        def fake_split(tensor: torch.Tensor, dim: int, sp_mesh: Any, split_size: int | None = None) -> torch.Tensor:
            return tensor.narrow(dim, 0, tensor.shape[dim] // sp_size).clone()

        seen: dict[str, list[tuple[int, int]]] = {"real": [], "dummy": []}

        def record(name: str):
            def _forward(seq_ctx: Any, loss_ctx: Any) -> dict[str, Any]:
                labels = loss_ctx["lm"].loss_kwargs.shifted_labels
                seen[name].append((int(seq_ctx.input_ids.shape[1]), int(labels.shape[1])))
                return {"loss": seq_ctx.input_ids.float(), "logits": None}

            return _forward

        model_cfgs = [
            Glm53BaseConfig(text_config=Glm53TextMoEConfig(dispatcher="agrs")),
            Glm53TextMoEConfig(dispatcher="agrs"),
        ]
        data_source_teacher_map = {"a": "real", "b": "dummy"}
        loss_config = _make_loss_config()
        distill_cfg = self._distill_config(
            loss_config,
            teacher_names=["real", "dummy"],
            model_cfgs=model_cfgs,
            data_source_teacher_map=data_source_teacher_map,
        )
        states = [self._state(1, prompt=[100, 101], response=list(range(102, 120)), data_source="a")]
        batch = self._train_batch(
            states,
            distill_cfg,
            pack_max_length=pack_max_length,
            teacher_loss_keys=["teacher_indices", "teacher_logprobs"],
        )
        manager = self._make_manager(
            ["real", "dummy"],
            model_cfgs,
            [MagicMock(side_effect=record("real")), MagicMock(side_effect=record("dummy"))],
            data_source_teacher_map=data_source_teacher_map,
        )

        def fake_all_gather(shards: list[torch.Tensor], tensor: torch.Tensor, group: Any = None) -> None:
            for shard in shards:
                shard.copy_(tensor)

        with (
            patch("xtuner.v1.data_proto.sequence_context.split_for_sequence_parallel", side_effect=fake_split),
            patch("xtuner.v1.data_proto.utils.split_for_sequence_parallel", side_effect=fake_split),
            patch("xtuner.v1.loss.utils.split_for_sequence_parallel", side_effect=fake_split),
            patch("xtuner.v1.data_proto.sequence_context.dist.all_gather", side_effect=fake_all_gather),
            patch.object(manager, "_global_max_count", side_effect=[1, 1]),
        ):
            manager.collect_targets(batch, sp_mesh=sp_mesh, device="cpu")

        self.assertEqual(seen, {"real": [(16, 16)], "dummy": [(16, 16)]})


class TestDistillationLossMetrics(unittest.TestCase):
    """蒸馏 loss kwargs 的字段传递、SP 切分与指标汇总。"""

    def test_distillation_loss_kwargs_carry_teacher_indices(self) -> None:
        # 行为:loss ctx 构建时保留 token 级 teacher_indices。
        loss_cfg = DistillationLossConfig(policy_loss_cfg={"loss_type": "vanilla"})
        teacher_indices = torch.tensor([[0, 1]], dtype=torch.long)
        loss_ctx = loss_cfg.build(
            data={
                "shifted_labels": torch.tensor([[-100, 10]], dtype=torch.long),
                "advantages": torch.ones(1, 2),
                "teacher_indices": teacher_indices,
            }
        )

        assert loss_ctx is not None
        torch.testing.assert_close(
            loss_ctx.loss_kwargs.teacher_indices,
            teacher_indices.to(loss_ctx.loss_kwargs.teacher_indices.device),
        )

    def test_distillation_loss_kwargs_split_teacher_indices_with_ignore_padding(self) -> None:
        # 行为:SP split 时 teacher_indices 使用 -1 作为 padding 值。
        loss_kwargs = DistillationLossKwargs(
            shifted_labels=torch.ones(1, 2, dtype=torch.long),
            advantages=torch.ones(1, 2),
            teacher_logprobs=torch.ones(1, 2),
            target_token_ids=torch.ones(1, 2, dtype=torch.long),
            teacher_indices=torch.tensor([[0, 1]], dtype=torch.long),
        )
        sp_mesh = SimpleNamespace(size=lambda: 2)

        with (
            patch("xtuner.v1.loss.ce_loss.sp_split", side_effect=lambda tensor, **_: tensor),
            patch("xtuner.v1.rl.loss.base_loss.sp_split", side_effect=lambda tensor, **_: tensor),
            patch(
                "xtuner.v1.rl.loss.distillation_loss.sp_split",
                side_effect=lambda tensor, **_: tensor,
            ) as split,
        ):
            loss_kwargs.sp_split(sp_mesh)

        padding_values = [call.kwargs["padding_value"] for call in split.call_args_list]
        self.assertEqual(padding_values, [0.0, 0, -1])

    def test_distillation_loss_finalizes_policy_and_distillation_keys(self) -> None:
        # 行为:reduced 指标按 valid_count 归一并派生蒸馏/opd 指标键。
        loss_cfg = DistillationLossConfig(policy_loss_cfg={"loss_type": "vanilla"})
        metrics = loss_cfg.finalize_metrics(
            {
                "reduced_train_policy_ratio_abs_dev_sum": 2.0,
                "reduced_train_policy_kl1_sum": 4.0,
                "reduced_train_policy_kl3_sum": 6.0,
                "reduced_train_policy_valid_count": 2.0,
                "reduced_train_policy_ratio_max": 1.5,
                "reduced_train_policy_ratio_min": 0.5,
                "reduced_distillation_kl_sum": 8.0,
                "reduced_distillation_abs_loss_sum": 10.0,
                "reduced_distillation_valid_count": 2.0,
                "reduced_opd_reverse_kl_sum": 8.0,
                "reduced_opd_abs_logprob_loss_sum": 10.0,
            },
            "cpu",
        )

        self.assertEqual(metrics["reduced_train_policy_ratio_abs_dev_mean"], 1.0)
        self.assertEqual(metrics["reduced_train_policy_kl1"], 2.0)
        self.assertEqual(metrics["reduced_train_policy_kl3"], 3.0)
        self.assertEqual(metrics["reduced_train_policy_ratio_max"], 1.5)
        self.assertEqual(metrics["reduced_train_policy_ratio_min"], 0.5)
        self.assertEqual(metrics["reduced_distillation_kl"], 4.0)
        self.assertEqual(metrics["reduced_distillation_abs_loss"], 5.0)
        self.assertEqual(metrics["opd_reverse_kl"], 4.0)
        self.assertEqual(metrics["opd_abs_logprob_loss"], 5.0)


class TestRolloutTeacherClient(unittest.IsolatedAsyncioTestCase):
    """Teacher HTTP 客户端的响应解析、畸形响应处理与重试行为。"""

    @staticmethod
    def _response(payload: dict) -> httpx.Response:
        return httpx.Response(
            200,
            request=httpx.Request("POST", "http://teacher/generate"),
            json=payload,
        )

    def _build_sampled_client(self, *, max_retry_per_sample: int = 0) -> RolloutTeacherClient:
        with patch.dict(
            "os.environ",
            {"XTUNER_USE_LMDEPLOY": "1", "XTUNER_USE_SGLANG": "0", "XTUNER_USE_VLLM": "0"},
        ):
            client = RolloutTeacherClient(
                RolloutTeacherConfig(
                    name="teacher",
                    endpoints=["http://teacher"],
                    max_retry_per_sample=max_retry_per_sample,
                ),
                TeacherTargetConfig(mode="sampled_token"),
            )
        self.addAsyncCleanup(client._client.aclose)
        return client

    def _build_topk_client(self, *, max_retry_per_sample: int = 0) -> RolloutTeacherClient:
        with patch.dict(
            "os.environ",
            {"XTUNER_USE_LMDEPLOY": "1", "XTUNER_USE_SGLANG": "0", "XTUNER_USE_VLLM": "0"},
        ):
            client = RolloutTeacherClient(
                RolloutTeacherConfig(
                    name="teacher",
                    endpoints=["http://teacher"],
                    max_retry_per_sample=max_retry_per_sample,
                ),
                TeacherTargetConfig(mode="topk", top_k=2),
            )
        self.addAsyncCleanup(client._client.aclose)
        return client

    @staticmethod
    def _state() -> RolloutState:
        return RolloutState(
            group_id=1,
            message=[],
            prompt_ids=[10, 11, 12],
            response_ids=[13, 14],
            status=Status.COMPLETED,
            extra_fields={"origin_data_source": "math"},
        )

    async def test_compute_sampled_token_logprobs_uses_current_interface(self) -> None:
        # 行为:sampled-token 模式按当前接口解析响应,取 response 段的
        # token id 与 logprob。
        response = self._response(
            {
                "meta_info": {
                    "prompt_tokens": 5,
                    "input_token_logprobs": [
                        [-0.1, 11],
                        [-0.2, 12],
                        [-0.3, 13],
                        [-0.4, 14],
                    ],
                }
            }
        )
        client = self._build_sampled_client()
        client._client.post = AsyncMock(return_value=response)

        result = await client.compute_logprobs(self._state())

        self.assertEqual(result.status, Status.COMPLETED)
        self.assertEqual(result.teacher_targets.kind, "sampled")
        self.assertEqual(result.teacher_targets.tokens, [13, 14])
        self.assertEqual(result.teacher_targets.logprobs, [-0.3, -0.4])
        self.assertIn("teacher_score_time_s", result.extra_fields)

    async def test_malformed_sampled_response_becomes_failed_state(self) -> None:
        # 行为:响应缺少 prompt_tokens 时状态置为 FAILED 并带出错误信息。
        client = self._build_sampled_client()
        client._client.post = AsyncMock(
            return_value=self._response(
                {
                    "meta_info": {
                        "input_token_logprobs": [
                            [-0.1, 11],
                            [-0.2, 12],
                            [-0.3, 13],
                            [-0.4, 14],
                        ]
                    }
                }
            )
        )

        result = await client.compute_logprobs(self._state())

        self.assertEqual(result.status, Status.FAILED)
        self.assertIn("prompt_tokens", result.error_msg or "")

    async def test_sampled_response_rejects_non_numeric_logprob(self) -> None:
        # 行为:logprob 非数值(如 bool)时状态置为 FAILED。
        client = self._build_sampled_client()
        client._client.post = AsyncMock(
            return_value=self._response(
                {
                    "meta_info": {
                        "prompt_tokens": 5,
                        "input_token_logprobs": [
                            [-0.1, 11],
                            [-0.2, 12],
                            [True, 13],
                            [-0.4, 14],
                        ],
                    }
                }
            )
        )

        result = await client.compute_logprobs(self._state())

        self.assertEqual(result.status, Status.FAILED)
        self.assertIn("non-numeric logprob", result.error_msg or "")

    async def test_malformed_topk_responses_become_failed_states(self) -> None:
        # 行为:top-k 响应的各种畸形(meta 缺失、字段缺失、类型/行数/k 长度
        # 不符、非法 token id、NaN)均导致 FAILED 且不重试。
        valid_rows = [
            [[-0.1, 1], [-0.2, 2]],
            [[-0.3, 3], [-0.4, 4]],
            [[-0.5, 5], [-0.6, 6]],
            [[-0.7, 7], [-0.8, 8]],
        ]
        malformed_payloads = {
            "missing_meta_info": {},
            "missing_topk_field": {"meta_info": {"prompt_tokens": 5}},
            "wrong_topk_type": {"meta_info": {"prompt_tokens": 5, "input_top_logprobs": "invalid"}},
            "wrong_row_count": {"meta_info": {"prompt_tokens": 5, "input_top_logprobs": valid_rows[:-1]}},
            "ragged_k": {"meta_info": {"prompt_tokens": 5, "input_top_logprobs": [*valid_rows[:-1], [[-0.7, 7]]]}},
            "invalid_token_id": {
                "meta_info": {
                    "prompt_tokens": 5,
                    "input_top_logprobs": [*valid_rows[:-1], [[-0.7, "7"], [-0.8, 8]]],
                }
            },
        }

        for case_name, payload in malformed_payloads.items():
            with self.subTest(case=case_name):
                client = self._build_topk_client()
                client._client.post = AsyncMock(return_value=self._response(payload))

                result = await client.compute_logprobs(self._state())

                self.assertEqual(result.status, Status.FAILED)
                self.assertIsNone(result.teacher_targets)
                self.assertIn("last_error=", result.error_msg or "")
                client._client.post.assert_awaited_once()

        client = self._build_topk_client()
        non_finite_response = httpx.Response(
            200,
            request=httpx.Request("POST", "http://teacher/generate"),
            headers={"content-type": "application/json"},
            content=(
                b'{"meta_info":{"prompt_tokens":5,"input_top_logprobs":'
                b"[[[-0.1,1],[-0.2,2]],[[-0.3,3],[-0.4,4]],"
                b"[[0.5,5],[-0.6,6]],[[NaN,7],[-0.8,8]]]}}"
            ),
        )
        client._client.post = AsyncMock(return_value=non_finite_response)

        result = await client.compute_logprobs(self._state())

        self.assertEqual(result.status, Status.FAILED)
        self.assertIn("NaN or Inf", result.error_msg or "")

    async def test_invalid_topk_response_is_retried_before_success(self) -> None:
        # 行为:top-k 响应非法时按 max_retry_per_sample 重试,成功后返回
        # 解析结果并携带正确请求参数。
        invalid_response = self._response({"meta_info": {"prompt_tokens": 5}})
        valid_response = self._response(
            {
                "meta_info": {
                    "prompt_tokens": 5,
                    "input_top_logprobs": [
                        [[-0.1, 1], [-0.2, 2]],
                        [[-0.3, 3], [-0.4, 4]],
                        [[-0.5, 5], [-0.6, 6]],
                        [[-0.7, 7], [-0.8, 8]],
                    ],
                }
            }
        )
        client = self._build_topk_client(max_retry_per_sample=1)
        client._client.post = AsyncMock(side_effect=[invalid_response, valid_response])

        with patch("xtuner.v1.rl.distillation.rollout_teacher_manager.asyncio.sleep", new=AsyncMock()):
            result = await client.compute_logprobs(self._state())

        self.assertEqual(result.status, Status.COMPLETED)
        self.assertEqual(result.teacher_targets.kind, "topk")
        self.assertEqual(result.teacher_targets.tokens, [[5, 6], [7, 8]])
        self.assertEqual(result.teacher_targets.logprobs, [[-0.5, -0.6], [-0.7, -0.8]])
        self.assertEqual(client._client.post.await_count, 2)
        request_payload = client._client.post.await_args.kwargs["json"]
        self.assertEqual(request_payload["input_ids"], [10, 11, 12, 13, 14])
        self.assertEqual(request_payload["top_logprobs_num"], 2)


if __name__ == "__main__":
    unittest.main()


class TestSkipUnusedOldLogprobs(unittest.TestCase):
    """测试 skip_unused_old_logprobs 显式开关、门禁判定、ActorWorker 真实 fit 路径与数值等价性。"""

    @staticmethod
    def _make_direct_gkd_cfg(**overrides: Any) -> DistillationLossConfig:
        params: dict[str, Any] = {
            "loss_mode": "reverse",
            "use_policy_gradient": False,
            "top_k": 4,
            "task_adv_weight": 0.0,
            "use_kl_loss": False,
            "policy_loss_cfg": {
                "loss_type": "vanilla",
                "cliprange_low": 0.2,
                "cliprange_high": 0.2,
            },
        }
        params.update(overrides)
        return DistillationLossConfig(**params)

    @staticmethod
    def _direct_gkd_distill_config(loss_cfg: DistillationLossConfig, use_train_teacher: bool) -> DistillationConfig:
        if use_train_teacher:
            return DistillationConfig(
                loss_config=loss_cfg,
                teachers=[TrainTeacherConfig(name="t0", model_path="/tmp/t0", model_cfg=Qwen3Dense4BConfig())],
                data_source_teacher_map={"math": "t0"},
            )
        return _make_distillation_config(loss_cfg)

    @staticmethod
    def _make_direct_gkd_batch(
        loss_cfg: DistillationLossConfig,
        *,
        use_train_teacher: bool,
        top_k: int = 4,
    ) -> Any:
        from xtuner.v1.data_proto.rl_data import TeacherTargets
        from xtuner.v1.rl.trainer.pack import RankPlan
        from xtuner.v1.rl.trainer.train_batch import TrainBatch

        state = RolloutState(
            message=[],
            prompt_ids=[1, 2],
            response_ids=[3, 4],
            extra_fields={"origin_data_source": "math"},
            teacher_targets=(
                None
                if use_train_teacher
                else TeacherTargets(
                    kind="topk",
                    tokens=[[0, 1, 2, 3], [1, 2, 3, 4]],
                    logprobs=[[-0.5, -1.0, -1.5, -2.0], [-0.4, -0.9, -1.4, -1.9]],
                )
            ),
        )
        state.set_training_fields(
            input_ids=[1, 2, 3, 4],
            labels=[-100, -100, 3, 4],
            logprobs=[-0.5, -0.5, -0.6, -0.7],
        )
        distill_cfg = TestSkipUnusedOldLogprobs._direct_gkd_distill_config(loss_cfg, use_train_teacher)
        # Controller 会用 worker.teacher_loss_keys() 建 batch；topk 训练 Teacher 需要全部三个键。
        teacher_loss_keys = (
            ["teacher_indices", "teacher_logprobs", "target_token_ids"]
            if use_train_teacher
            else ["teacher_logprobs", "target_token_ids"]
        )
        batch = TrainBatch(
            [state],
            RankPlan(global_indices=(0,), steps=(((0,),),)),
            {
                "rollout_idx": 0,
                "use_3d_position_ids": False,
                "pack_loss_keys": ["rollout_logprobs"],
                "has_routed_experts": False,
            },
            DistillationTrainerAdapter(distill_cfg),
            pack_max_length=4,
            model_cfg=Qwen3Dense4BConfig(),
            teacher_loss_keys=teacher_loss_keys,
            distillation_config=distill_cfg,
        )
        batch.set_advantages([1.0])
        return batch

    @staticmethod
    def _make_actor_for_fit(
        loss_cfg: DistillationLossConfig,
        *,
        train_teacher_manager: Any = None,
        distillation_config: DistillationConfig | None = None,
    ) -> tuple[ActorWorker, list[Any], list[Any]]:
        actor = ActorWorker.__new__(ActorWorker)
        actor.rank = 0
        actor.device = "cpu"
        actor.sp_mesh = SimpleNamespace(size=lambda: 1)
        actor.logger = MagicMock()
        actor.loss_cfg = loss_cfg
        actor.config = SimpleNamespace(
            loss_cfg=loss_cfg,
            model_cfg=Qwen3Dense4BConfig(),
            pack_max_length=4,
            offload_rollout_routed_experts=False,
            distillation_config=distillation_config,
        )
        actor.logprob_cfg = LogProbConfig(mode="eager")
        actor._has_ref = False
        actor._train_teacher_manager = train_teacher_manager
        actor.mtp_cfgs = []
        actor._mtp_trainable_parameters = []
        actor._rollout_step = 0
        actor._global_train_step = 0
        actor._sft_dataloader = None
        actor._profile_step = set()
        actor.lr_scheduler = None
        actor.offload_optimizer = MagicMock()
        actor.offload_model = MagicMock()
        actor.onload_optimizer = MagicMock()
        actor.onload_model = MagicMock()

        seen_loss_ctxs: list[Any] = []
        # 记录每个训练步 forward 前的 old_logprobs：step-0 捕获会在之后回填该字段。
        seen_old_logprobs: list[Any] = []
        hidden = torch.randn(1, 4, 8)
        weight = torch.randn(16, 8)

        def fake_forward_only(*, seq_ctx: Any, loss_ctx: Any) -> dict[str, torch.Tensor]:
            return {"loss": torch.full_like(loss_ctx.loss_kwargs.shifted_labels, -1.5, dtype=torch.float32)}

        def fake_train_step(*, data_batches: list[Any]) -> dict[str, Any]:
            lm_ctx = data_batches[0]["loss_ctx"]["lm"]
            seen_loss_ctxs.append(lm_ctx)
            seen_old_logprobs.append(lm_ctx.loss_kwargs.old_logprobs)
            loss, (_, extra_info) = lm_ctx.forward(
                hidden.clone().requires_grad_(True), weight.clone().requires_grad_(True)
            )
            loss.backward()
            return {"logs_info": {"loss": loss.item()}, "extra_info": extra_info}

        engine = MagicMock()
        engine.forward_only.side_effect = fake_forward_only
        engine.train_step.side_effect = fake_train_step
        engine.clip_grad_norm.return_value = torch.tensor(0.5)
        engine.step_optimizer.return_value = True
        actor.engine = engine
        return actor, seen_loss_ctxs, seen_old_logprobs

    def test_skip_unused_old_logprobs_gate_conditions(self) -> None:
        # 行为:默认 skip_unused_old_logprobs=False 保持计算 old_logprobs;开启开关后仅在纯 Direct GKD
        # 下 requires_old_logprobs 为 False,任一依赖 old_logprobs 的开关打开或其他算法均回退为 True。
        for loss_mode in ("forward", "reverse", "forward_kl_topk"):
            with self.subTest(default_disabled=loss_mode):
                default_cfg = self._make_direct_gkd_cfg(loss_mode=loss_mode)
                self.assertFalse(default_cfg.skip_unused_old_logprobs)
                self.assertTrue(default_cfg.requires_old_logprobs)

            with self.subTest(enabled_pure_direct_gkd=loss_mode):
                skip_cfg = self._make_direct_gkd_cfg(loss_mode=loss_mode, skip_unused_old_logprobs=True)
                self.assertFalse(skip_cfg.requires_old_logprobs)

        required_cases: list[tuple[str, Any]] = [
            (
                "use_policy_gradient",
                DistillationLossConfig(
                    loss_mode="k1",
                    use_policy_gradient=True,
                    task_adv_weight=0.0,
                    use_kl_loss=False,
                    skip_unused_old_logprobs=True,
                    policy_loss_cfg={"loss_type": "vanilla", "cliprange_low": 0.2, "cliprange_high": 0.2},
                ),
            ),
            ("task_adv_weight", self._make_direct_gkd_cfg(task_adv_weight=0.1, skip_unused_old_logprobs=True)),
            ("use_kl_loss", self._make_direct_gkd_cfg(use_kl_loss=True, skip_unused_old_logprobs=True)),
            (
                "rollout_is_threshold",
                self._make_direct_gkd_cfg(
                    skip_unused_old_logprobs=True,
                    rollout_is=RolloutImportanceSampling(rollout_is_threshold=(2.0, 0.5)),
                ),
            ),
            (
                "rollout_is_mask_threshold",
                self._make_direct_gkd_cfg(
                    skip_unused_old_logprobs=True,
                    rollout_is=RolloutImportanceSampling(rollout_is_mask_threshold=(2.0, 0.5)),
                ),
            ),
            (
                "rollout_is_veto_threshold",
                self._make_direct_gkd_cfg(
                    skip_unused_old_logprobs=True,
                    rollout_is=RolloutImportanceSampling(rollout_is_veto_threshold=(10.0, 0.1)),
                ),
            ),
            (
                "grpo_loss_config",
                GRPOLossConfig(
                    policy_loss_cfg={"loss_type": "vanilla", "cliprange_low": 0.2, "cliprange_high": 0.2},
                    use_kl_loss=False,
                    skip_unused_old_logprobs=True,
                ),
            ),
            (
                "oreal_loss_config",
                OrealLossConfig(
                    policy_loss_cfg={"loss_type": "vanilla", "cliprange_low": 0.2, "cliprange_high": 0.2},
                    use_kl_loss=False,
                    skip_unused_old_logprobs=True,
                ),
            ),
        ]
        for case_name, cfg in required_cases:
            with self.subTest(case=case_name):
                self.assertTrue(cfg.requires_old_logprobs)

    def test_actor_worker_fit_respects_skip_unused_old_logprobs(self) -> None:
        # 行为:经由真实 TrainBatch 与 ActorWorker.fit() 完整链路(仅替换 engine 与外部 teacher 桩):
        # 1. 默认 False 或混合 task_adv_weight 照常执行 engine.forward_only();
        # 2. skip_unused_old_logprobs=True + 纯 Direct GKD 在 RolloutTeacher 与 TrainTeacher 两种路径下
        #    均跳过 engine.forward_only(),并通过 _stage_teacher_outputs/_capture_snapshot/_build_step_input 完成前向反传。
        teacher_lp = torch.full((1, 4, 4), -1.0)
        teacher_ids = torch.arange(4, dtype=torch.long).view(1, 1, 4).expand(1, 4, 4).clone()

        class _StubTrainTeacherManager:
            def collect_targets(self, batch: Any, *, sp_mesh: Any = None, device: Any = None) -> TrainTeacherTimings:
                # 走公开的紧凑写回槽位：按 pack 切分整行目标，未监督位由 set_teacher_targets 丢弃。
                for step in batch.plan.steps:
                    for indices in step:
                        for sample_index in indices:
                            length = batch.sample_lengths([sample_index])[0]
                            batch.set_teacher_targets(
                                sample_index,
                                logprobs=teacher_lp[:, :length],
                                token_ids=teacher_ids[:, :length],
                            )
                return TrainTeacherTimings()

        with (
            patch.object(role_worker_module, "DEVICE", "cpu"),
            patch.object(role_worker_module.DEVICE_MODULE, "reset_peak_memory_stats", create=True),
            patch.object(role_worker_module, "get_device_memory_stats", return_value={}),
            patch.object(actor_worker_module.DEVICE_MODULE, "empty_cache", create=True),
            patch.object(actor_worker_module.dist, "all_reduce"),
        ):
            # 1. 默认 skip_unused_old_logprobs=False 照常调用 engine.forward_only()。
            default_cfg = self._make_direct_gkd_cfg()
            default_actor, default_ctxs, default_seen = self._make_actor_for_fit(
                default_cfg, distillation_config=self._direct_gkd_distill_config(default_cfg, False)
            )
            default_log = default_actor.fit(self._make_direct_gkd_batch(default_cfg, use_train_teacher=False))
            default_actor.engine.forward_only.assert_called_once()
            self.assertIsNotNone(default_seen[0])
            self.assertIn("max_ratio", default_log["train_metrics"][0])

            # 2. skip_unused_old_logprobs=True + RolloutTeacher 跳过 engine.forward_only()。
            pure_cfg = self._make_direct_gkd_cfg(skip_unused_old_logprobs=True)
            rollout_actor, rollout_ctxs, rollout_seen = self._make_actor_for_fit(
                pure_cfg, distillation_config=self._direct_gkd_distill_config(pure_cfg, False)
            )
            rollout_log = rollout_actor.fit(self._make_direct_gkd_batch(pure_cfg, use_train_teacher=False))
            rollout_actor.engine.forward_only.assert_not_called()
            self.assertIsNone(rollout_seen[0])
            # step-0 捕获复用 Top-K 配分，回填真实 train_entropy 而不额外做全词表 softmax。
            self.assertGreater(rollout_log["train_entropy"], 0.0)
            self.assertNotIn("max_ratio", rollout_log["train_metrics"][0])

            # 3. skip_unused_old_logprobs=True + TrainTeacher 跳过 forward_only 且 snapshot 正常交接。
            train_teacher_actor, train_teacher_ctxs, train_teacher_seen = self._make_actor_for_fit(
                pure_cfg,
                train_teacher_manager=_StubTrainTeacherManager(),
                distillation_config=self._direct_gkd_distill_config(pure_cfg, True),
            )
            train_teacher_log = train_teacher_actor.fit(self._make_direct_gkd_batch(pure_cfg, use_train_teacher=True))
            train_teacher_actor.engine.forward_only.assert_not_called()
            self.assertIsNone(train_teacher_seen[0])
            # 紧凑槽位只保留监督位：样本 0 位与 pack padding 位展开为 0，监督位与写入值一致。
            dense_lp = train_teacher_ctxs[0].loss_kwargs.teacher_logprobs
            dense_ids = train_teacher_ctxs[0].loss_kwargs.target_token_ids
            torch.testing.assert_close(dense_lp[:, 1:3], teacher_lp[:, 1:3])
            torch.testing.assert_close(dense_ids[:, 1:3], teacher_ids[:, 1:3])
            self.assertTrue(dense_lp[:, [0, 3]].eq(0).all())
            self.assertTrue(dense_ids[:, [0, 3]].eq(0).all())
            self.assertIn("reduced_topk_opd_kl", train_teacher_log["train_metrics"][0])

            # 4. skip_unused_old_logprobs=True 但 task_adv_weight>0 不能跳过,仍执行 engine.forward_only()。
            hybrid_cfg = self._make_direct_gkd_cfg(task_adv_weight=0.1, skip_unused_old_logprobs=True)
            hybrid_actor, hybrid_ctxs, hybrid_seen = self._make_actor_for_fit(
                hybrid_cfg, distillation_config=self._direct_gkd_distill_config(hybrid_cfg, False)
            )
            hybrid_actor.fit(self._make_direct_gkd_batch(hybrid_cfg, use_train_teacher=False))
            hybrid_actor.engine.forward_only.assert_called_once()
            self.assertIsNotNone(hybrid_seen[0])

    def test_direct_gkd_loss_and_grad_identical_without_old_logprobs(self) -> None:
        # 行为:纯 Direct GKD 经公开 ctx.forward() 在 eager 与 chunk 模式下,old_logprobs=None 与真实
        # old_logprobs 的 loss、参数梯度及蒸馏指标完全一致,且前者省略 train_policy ratio 指标。
        torch.manual_seed(42)
        seq_len, hidden_dim, vocab_size, top_k = 6, 8, 16, 4
        base_hidden = torch.randn(1, seq_len, hidden_dim)
        base_weight = torch.randn(vocab_size, hidden_dim)
        shifted_labels = torch.tensor([[-100, 2, 5, -100, 7, 11]], dtype=torch.long)
        advantages = torch.randn(1, seq_len)
        teacher_logits = torch.randn(1, seq_len, vocab_size)
        teacher_log_probs_full = torch.log_softmax(teacher_logits, dim=-1)
        teacher_logprobs, target_token_ids = torch.topk(teacher_log_probs_full, k=top_k, dim=-1)
        real_old_logprobs = torch.randn(1, seq_len) - 2.0

        for mode, chunk_size in (("eager", None), ("chunk", 2)):
            for loss_mode in ("reverse", "forward", "forward_kl_topk"):
                with self.subTest(mode=mode, loss_mode=loss_mode):
                    loss_cfg = self._make_direct_gkd_cfg(
                        mode=mode,
                        chunk_size=chunk_size,
                        loss_mode=loss_mode,
                        top_k=top_k,
                        skip_unused_old_logprobs=True,
                    )

                    def run_once(old_lp: torch.Tensor | None):
                        hidden = base_hidden.clone().requires_grad_(True)
                        weight = base_weight.clone().requires_grad_(True)
                        ctx = loss_cfg.build(
                            data={
                                "shifted_labels": shifted_labels.clone(),
                                "advantages": advantages.clone(),
                                "old_logprobs": None if old_lp is None else old_lp.clone(),
                                "teacher_logprobs": teacher_logprobs.clone(),
                                "target_token_ids": target_token_ids.clone(),
                            },
                            device="cpu",
                        )
                        assert ctx is not None
                        DistillationLossContext.build_batches([ctx])
                        loss, (logits, extra_info) = ctx.forward(hidden, weight)
                        if logits is not None:
                            logits.retain_grad()
                        loss.backward()
                        raw_extra = extra_info.get() if hasattr(extra_info, "get") else extra_info
                        scalar_extra = {
                            k: v.item() if isinstance(v, torch.Tensor) else v for k, v in raw_extra.items()
                        }
                        finalized = loss_cfg.finalize_metrics(scalar_extra, "cpu")
                        logits_grad = None if logits is None else logits.grad.detach()
                        return loss.detach(), logits_grad, hidden.grad.detach(), weight.grad.detach(), finalized

                    loss_none, logits_grad_none, hidden_grad_none, weight_grad_none, metrics_none = run_once(None)
                    loss_real, logits_grad_real, hidden_grad_real, weight_grad_real, metrics_real = run_once(
                        real_old_logprobs
                    )

                    self.assertTrue(torch.equal(loss_none, loss_real))
                    self.assertTrue(torch.equal(hidden_grad_none, hidden_grad_real))
                    self.assertTrue(torch.equal(weight_grad_none, weight_grad_real))
                    if logits_grad_none is not None:
                        self.assertTrue(torch.equal(logits_grad_none, logits_grad_real))

                    self.assertNotIn("max_ratio", metrics_none)
                    self.assertNotIn("reduced_train_policy_kl1", metrics_none)
                    self.assertIn("max_ratio", metrics_real)
                    self.assertIn("reduced_train_policy_kl1", metrics_real)

                    for key in (
                        "reduced_distillation_kl",
                        "reduced_distillation_abs_loss",
                        "reduced_topk_opd_kl",
                        "reduced_topk_opd_loss",
                        "reduced_topk_opd_student_selected_mass",
                        "reduced_topk_opd_teacher_selected_mass",
                        "reduced_topk_opd_overlap_fraction",
                    ):
                        self.assertIn(key, metrics_none)
                        self.assertAlmostEqual(metrics_none[key], metrics_real[key], places=6)

        # 防御检查:未开启开关或需要 old_logprobs 时,build_batches 仍对 old_logprobs=None 报错。
        for case_name, cfg in (
            ("default_disabled", self._make_direct_gkd_cfg(top_k=top_k)),
            (
                "hybrid_task_adv",
                self._make_direct_gkd_cfg(task_adv_weight=0.1, top_k=top_k, skip_unused_old_logprobs=True),
            ),
        ):
            with self.subTest(reject_none=case_name):
                ctx = cfg.build(
                    data={
                        "shifted_labels": shifted_labels,
                        "advantages": advantages,
                        "old_logprobs": None,
                        "teacher_logprobs": teacher_logprobs,
                        "target_token_ids": target_token_ids,
                    },
                    device="cpu",
                )
                assert ctx is not None
                with self.assertRaisesRegex(AssertionError, "old_logprobs can not be None"):
                    DistillationLossContext.build_batches([ctx])


if __name__ == "__main__":
    unittest.main()


if __name__ == "__main__":
    unittest.main()
