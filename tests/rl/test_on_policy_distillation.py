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
  - test_train_teacher_config_forces_fsdp_requires_grad_false
  - test_disk_teacher_ignores_fsdp_cpu_offload
- TestTrainTeacherManagerLifecycle: Teacher build/prefetch/onload/drop lifecycle
  and the FP8 scale cache.
  - test_disk_teacher_is_not_built_during_manager_init
  - test_prefetch_prepares_cpu_tensors_for_main_thread_model_shell
  - test_fp8_scales_are_cached_and_reattached_across_onloads
  - test_fp8_scale_onload_recomputes_on_mismatched_weights
  - test_fp8_precompute_skipped_when_scale_cache_exists
  - test_lifecycle_timings_are_recorded_for_every_teacher
  - test_disk_teacher_is_rebuilt_and_dropped_for_each_use
  - test_disk_teacher_destroys_only_process_groups_created_by_its_build
  - test_prefetch_take_folds_materialize_process_groups_into_ownership
  - test_prefetch_fallback_releases_materialize_process_groups
  - test_disk_teacher_consumes_cpu_prefetch_and_starts_next
  - test_disk_teacher_is_dropped_when_compute_fails
- TestTeacherOutputRegroupAndScatter: sample regrouping, dynamic padding/bucketing,
  SP dummy/KDA FLA floor guards, Teacher forward and output scattering.
  - test_compute_teacher_outputs_grouped_scatters_sampled_and_topk
  - test_compute_teacher_outputs_grouped_sp_gather_scatter_and_split
  - test_compute_teacher_outputs_grouped_sp_dummy_pack_and_inactive_teacher_skip
  - test_compute_teacher_outputs_for_batch_regroups_samples_by_teacher
  - test_compute_teacher_outputs_for_batch_real_train_batch_skips_redundant_refs
  - test_compute_teacher_outputs_for_batch_lazy_per_chunk_pixel_lifetime
  - test_compute_teacher_outputs_grouped_sp_dummy_lengths
  - test_compute_teacher_outputs_for_batch_dynamic_pad_262k_sp_and_dummy
  - test_align_teacher_pack_length_buckets_and_caps
  - test_min_sp_local_length_on_kda_and_model_configs
  - test_kda_fla_sp_floor_runtime_and_guards
  - test_only_llm_forward_composed_teacher_is_plain_text_and_fails_fast_on_pixels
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

import tempfile
import unittest
from concurrent.futures import Future
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import torch

from recipe.on_policy_distillation.build_teacher_server_commands import (
    build_teacher_launch_server_commands,
)
from xtuner.v1.config import FSDPConfig
from xtuner.v1.data_proto.rl_data import RolloutState, SampleParams, Status
from xtuner.v1.loss import LogProbConfig, TopKLogProbConfig
from xtuner.v1.model import Qwen3Dense4BConfig
from xtuner.v1.model.compose.base import BaseComposeModel
from xtuner.v1.rl.distillation import (
    DistillationConfig,
    DistillationTrainerAdapter,
    RolloutTeacherClient,
    RolloutTeacherConfig,
    TeacherTargetConfig,
    TrainTeacherConfig,
    TrainTeacherManager,
    TrainTeacherManagerConfig,
    TrainTeacherPack,
    TrainTeacherTimings,
)
from xtuner.v1.rl.distillation import train_teacher_manager as train_teacher_manager_module
from xtuner.v1.rl.loss import (
    DistillationLossConfig,
    DistillationLossContext,
    DistillationLossKwargs,
    GRPOLossConfig,
    OrealLossConfig,
)
from xtuner.v1.rl.rollout_is import RolloutImportanceSampling
from xtuner.v1.rl.trainer import actor_worker as actor_worker_module
from xtuner.v1.rl.trainer import role_worker as role_worker_module
from xtuner.v1.rl.trainer.actor_worker import ActorWorker
from xtuner.v1.train.rl_trainer import BaseRLTrainer, BaseRLTrainerConfig


def _make_loss_config(**kwargs: Any) -> DistillationLossConfig:
    return DistillationLossConfig(policy_loss_cfg={"loss_type": "vanilla"}, **kwargs)


def _make_distillation_config(loss_config: DistillationLossConfig, **kwargs: Any) -> DistillationConfig:
    return DistillationConfig(
        loss_config=loss_config,
        teachers=[RolloutTeacherConfig(name="teacher", endpoints=["http://teacher"])],
        data_source_teacher_map={"math": "teacher"},
        **kwargs,
    )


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
            rollout_config=SimpleNamespace(cross_weight_update_rollout=None),
        )

        with patch("xtuner.v1.train.rl_trainer.AutoTokenizer.from_pretrained", return_value=MagicMock()):
            trainer._build_agent_loop_components(config, replay_buffer=MagicMock())

        self.assertIs(trainer.agent_loop_manager, built_manager)
        self.assertIsNone(manager_config.build.call_args.kwargs["rollout_teacher_scorer_config"])


class TestTrainTeacherConfig(unittest.TestCase):
    """TrainTeacherConfig 的 FSDP 冻结约束验证。"""

    def test_train_teacher_config_forces_fsdp_requires_grad_false(self) -> None:
        # 行为:传入 requires_grad=True 的 FSDPConfig 被强制改写为 False。
        teacher_config = TrainTeacherConfig(
            name="teacher",
            model_path="/models/teacher",
            model_cfg=Qwen3Dense4BConfig(),
            fsdp_cfg=FSDPConfig(requires_grad=True),
        )

        self.assertIsNotNone(teacher_config.fsdp_cfg)
        assert teacher_config.fsdp_cfg is not None
        self.assertFalse(teacher_config.fsdp_cfg.requires_grad)

    def test_disk_teacher_ignores_fsdp_cpu_offload(self) -> None:
        # 行为:disk 驻留 Teacher 的 cpu_offload 被验证器改写,且不影响原始实例;
        # build 时以 target=load=device 方式加载并携带 cpu_offload=False 配置。
        raw_fsdp_cfg = FSDPConfig(cpu_offload=True)
        teacher_config = TrainTeacherConfig(
            name="teacher",
            model_path="/models/teacher",
            model_cfg=Qwen3Dense4BConfig(),
            fsdp_cfg=raw_fsdp_cfg,
            residency="disk",
        )
        manager = TrainTeacherManager.__new__(TrainTeacherManager)
        manager._teacher_configs = [teacher_config]
        manager._teacher_process_groups = [[]]
        manager._fp8_scale_cache = [None]

        with patch(
            "xtuner.v1.rl.distillation.train_teacher_manager.build_frozen_model",
            return_value=MagicMock(),
        ) as build:
            manager._build_disk_teacher(0, "cpu")

        self.assertTrue(raw_fsdp_cfg.cpu_offload)
        self.assertIsNotNone(teacher_config.fsdp_cfg)
        assert teacher_config.fsdp_cfg is not None
        self.assertFalse(teacher_config.fsdp_cfg.cpu_offload)
        self.assertFalse(build.call_args.args[2].cpu_offload)
        self.assertEqual(
            build.call_args.kwargs, {"target_device": "cpu", "load_device": "cpu", "precompute_fp8_scales": True}
        )


class TestTrainTeacherManagerLifecycle(unittest.TestCase):
    """Teacher 构建、prefetch、onload、释放生命周期与 FP8 scale 缓存行为。"""

    def _make_disk_manager(self, *, residency: str = "disk") -> TrainTeacherManager:
        manager = TrainTeacherManager.__new__(TrainTeacherManager)
        manager._teacher_configs = [
            SimpleNamespace(
                name="teacher",
                residency=residency,
                model_cfg=MagicMock(),
                model_path="/models/teacher",
                fsdp_cfg=None,
            )
        ]
        manager._teachers = [None]
        manager._teacher_names = ["teacher"]
        manager._teacher_process_groups = [[]]
        manager._fp8_scale_cache = [None]
        manager._prefetch_enabled = False
        manager._prefetch_executor = None
        manager._prefetch_future = None
        manager._prefetch_teacher_index = None
        return manager

    def test_disk_teacher_is_not_built_during_manager_init(self) -> None:
        # 行为:disk 驻留 Teacher 在 manager 初始化时只登记配置,不构建模型。
        config = TrainTeacherManagerConfig(
            teachers=[
                TrainTeacherConfig(
                    name="teacher",
                    model_path="/models/teacher",
                    model_cfg=Qwen3Dense4BConfig(),
                    residency="disk",
                )
            ],
            data_source_teacher_map={"math": "teacher"},
            target_config=TeacherTargetConfig(mode="sampled_token"),
        )

        with patch("xtuner.v1.rl.distillation.train_teacher_manager.build_frozen_model") as build:
            manager = TrainTeacherManager(config, chunk_size=None)

        self.assertEqual(manager._teachers, [None])
        build.assert_not_called()

    def test_prefetch_prepares_cpu_tensors_for_main_thread_model_shell(self) -> None:
        # 行为:主线程构建 meta shell,后台线程负责 checkpoint 的 CPU preparation。
        manager = self._make_disk_manager()
        manager._prefetch_enabled = True
        manager._prefetch_executor = MagicMock()
        teacher_config = manager._teacher_configs[0]
        model = MagicMock()

        with (
            patch(
                "xtuner.v1.rl.distillation.train_teacher_manager.build_frozen_model_shell",
                return_value=model,
            ) as build_shell,
            patch("xtuner.v1.rl.distillation.train_teacher_manager.prepare_frozen_model") as prepare,
        ):
            manager._start_teacher_prefetch(0)

        build_shell.assert_called_once_with(teacher_config.model_cfg, None)
        manager._prefetch_executor.submit.assert_called_once_with(prepare, model, teacher_config.model_path)

    def test_fp8_scales_are_cached_and_reattached_across_onloads(self) -> None:
        # 行为:首次 onload 快照 scale 到 CPU 缓存;wrapper 丢失 scale 后从缓存
        # reattach,不重算 amax。
        manager = TrainTeacherManager.__new__(TrainTeacherManager)
        manager._fp8_scale_cache = [None]
        scale = torch.tensor([1.0])
        weight = SimpleNamespace(shape=(128, 128), _precomputed_scale=scale)
        teacher = MagicMock(spec=BaseComposeModel)
        teacher.language_model.parameters.return_value = [weight]

        manager._onload_fp8_scales(teacher, 0)
        cached_shape, cached_scale = manager._fp8_scale_cache[0][0]
        self.assertEqual(cached_shape, (128, 128))
        self.assertIsNot(cached_scale, scale)
        self.assertTrue(torch.equal(cached_scale, scale))

        # ``to_device`` recreates FP8 wrappers without the cached scales.
        weight._precomputed_scale = None
        with patch("xtuner.v1.rl.distillation.train_teacher_manager._precompute_float8_dynamic_scale") as recompute:
            manager._onload_fp8_scales(teacher, 0)
        recompute.assert_not_called()
        self.assertTrue(torch.allclose(weight._precomputed_scale.cpu(), scale))

    def test_fp8_scale_onload_recomputes_on_mismatched_weights(self) -> None:
        # 行为:shape 或数量不匹配时放弃缓存,降级为一次完整的 amax 重算。
        manager = TrainTeacherManager.__new__(TrainTeacherManager)
        manager._fp8_scale_cache = [None]
        weight = SimpleNamespace(shape=(128, 128), _precomputed_scale=torch.tensor([1.0]))
        teacher = MagicMock(spec=BaseComposeModel)
        teacher.language_model.parameters.return_value = [weight]
        manager._onload_fp8_scales(teacher, 0)
        self.assertIsNotNone(manager._fp8_scale_cache[0])

        rebuilt = SimpleNamespace(shape=(256, 128), _precomputed_scale=None)
        teacher.language_model.parameters.return_value = [rebuilt]
        with patch("xtuner.v1.rl.distillation.train_teacher_manager._precompute_float8_dynamic_scale") as recompute:
            manager._onload_fp8_scales(teacher, 0)
        recompute.assert_called_once_with(teacher)

        teacher.language_model.parameters.return_value = [weight, rebuilt]
        with patch("xtuner.v1.rl.distillation.train_teacher_manager._precompute_float8_dynamic_scale") as recompute:
            manager._onload_fp8_scales(teacher, 0)
        recompute.assert_called_once_with(teacher)

    def test_fp8_precompute_skipped_when_scale_cache_exists(self) -> None:
        # 行为:已有 scale 缓存时,同步 build 与 prefetch materialize 两个出口
        # 都跳过 amax 计算;首次构建(无缓存)则执行。
        with self.subTest(path="sync_build"):
            manager = self._make_disk_manager()
            with (
                patch(
                    "xtuner.v1.rl.distillation.train_teacher_manager.build_frozen_model",
                    return_value=MagicMock(),
                ) as build,
                patch.object(manager, "_synchronize_device"),
                patch.object(manager, "_empty_device_cache"),
                patch.object(manager, "_onload_fp8_scales"),
            ):
                with manager._teacher_on_device(0, TrainTeacherTimings(), "teacher"):
                    pass
                self.assertTrue(build.call_args.kwargs["precompute_fp8_scales"])

                manager._fp8_scale_cache = [MagicMock()]
                with manager._teacher_on_device(0, TrainTeacherTimings(), "teacher"):
                    pass
                self.assertFalse(build.call_args.kwargs["precompute_fp8_scales"])

        with self.subTest(path="prefetch_materialize"):
            manager = self._make_disk_manager()
            future: Future[tuple[MagicMock, MagicMock]] = Future()
            future.set_result((MagicMock(), MagicMock()))
            manager._prefetch_executor = MagicMock()
            manager._prefetch_future = future
            manager._prefetch_teacher_index = 0
            manager._fp8_scale_cache = [MagicMock()]

            with (
                patch("xtuner.v1.rl.distillation.train_teacher_manager.build_frozen_model") as build,
                patch(
                    "xtuner.v1.rl.distillation.train_teacher_manager.materialize_frozen_model",
                    return_value=MagicMock(),
                ) as materialize,
                patch.object(manager, "_synchronize_device"),
                patch.object(manager, "_empty_device_cache"),
                patch.object(manager, "_onload_fp8_scales"),
            ):
                with manager._teacher_on_device(0, TrainTeacherTimings(), "teacher"):
                    pass

            build.assert_not_called()
            self.assertFalse(materialize.call_args.kwargs["precompute_fp8_scales"])

    def test_lifecycle_timings_are_recorded_for_every_teacher(self) -> None:
        # 行为:onload/compute/offload 计时按 Teacher 名分桶并汇总。
        manager = TrainTeacherManager.__new__(TrainTeacherManager)
        manager._teacher_configs = [
            SimpleNamespace(name="teacher", residency="cpu"),
            SimpleNamespace(name="teacher", residency="cpu"),
        ]
        manager._teachers = [MagicMock(), MagicMock()]
        timings = TrainTeacherTimings()

        with (
            patch(
                "xtuner.v1.rl.distillation.train_teacher_manager.time.perf_counter",
                side_effect=[1.0, 2.0, 3.0, 5.0, 6.0, 9.0, 10.0, 14.0, 15.0, 20.0, 21.0, 27.0],
            ),
            patch.object(manager, "_synchronize_device"),
            patch.object(manager, "_offload_to_cpu"),
        ):
            with manager._teacher_on_device(0, timings, "teacher_a"):
                pass
            with manager._teacher_on_device(1, timings, "teacher_b"):
                pass

        self.assertEqual(
            timings.to_dict(),
            {
                "teacher_a": {"compute": 2.0, "onload": 1.0, "offload": 3.0},
                "teacher_b": {"compute": 5.0, "onload": 4.0, "offload": 6.0},
            },
        )
        self.assertEqual((timings.compute, timings.onload, timings.offload), (7.0, 5.0, 9.0))

    def test_disk_teacher_is_rebuilt_and_dropped_for_each_use(self) -> None:
        # 行为:disk Teacher 每次使用时构建、用完即销毁,不常驻。
        manager = self._make_disk_manager()
        first_teacher = MagicMock()
        second_teacher = MagicMock()

        with (
            patch(
                "xtuner.v1.rl.distillation.train_teacher_manager.build_frozen_model",
                side_effect=[first_teacher, second_teacher],
            ) as build,
            patch.object(manager, "_synchronize_device"),
            patch.object(manager, "_empty_device_cache") as empty_cache,
        ):
            with manager._teacher_on_device(0, TrainTeacherTimings(), "teacher") as teacher:
                self.assertIs(teacher, first_teacher)
            self.assertIsNone(manager._teachers[0])
            with manager._teacher_on_device(0, TrainTeacherTimings(), "teacher") as teacher:
                self.assertIs(teacher, second_teacher)
            self.assertIsNone(manager._teachers[0])

        self.assertEqual(build.call_count, 2)
        self.assertEqual(empty_cache.call_count, 2)
        first_teacher.to_device.assert_called_once()
        second_teacher.to_device.assert_called_once()

    def test_disk_teacher_destroys_only_process_groups_created_by_its_build(self) -> None:
        # 行为:disk Teacher 释放时只销毁自己 build 期间新建的进程组。
        manager = self._make_disk_manager()
        existing_group = object()
        teacher_group = object()

        with (
            patch(
                "xtuner.v1.rl.distillation.train_teacher_manager.build_frozen_model",
                return_value=MagicMock(),
            ),
            patch.object(
                manager,
                "_snapshot_process_groups",
                side_effect=[(existing_group,), (existing_group, teacher_group)],
            ),
            patch.object(manager, "_destroy_process_groups") as destroy,
            patch.object(manager, "_synchronize_device"),
            patch.object(manager, "_empty_device_cache"),
        ):
            with manager._teacher_on_device(0, TrainTeacherTimings(), "teacher"):
                pass

        destroy.assert_called_once_with([teacher_group])
        self.assertEqual(manager._teacher_process_groups, [[]])

    def test_prefetch_take_folds_materialize_process_groups_into_ownership(self) -> None:
        # 行为:prefetch materialize 期间新建的进程组并入 Teacher ownership,
        # 保留创建顺序,不立即销毁。
        manager = self._make_disk_manager()
        prefetched_teacher = MagicMock()
        future: Future[tuple[MagicMock, MagicMock]] = Future()
        future.set_result((MagicMock(), MagicMock()))
        manager._prefetch_executor = MagicMock()
        manager._prefetch_future = future
        manager._prefetch_teacher_index = 0
        shell_group = object()
        fp8_group = object()
        # shell-time ownership snapshot already recorded `shell_group`;
        # materialize (FP8 handler/reduce mesh) registers `fp8_group` after it.
        manager._teacher_process_groups[0] = [shell_group]

        with (
            patch(
                "xtuner.v1.rl.distillation.train_teacher_manager.materialize_frozen_model",
                return_value=prefetched_teacher,
            ),
            patch.object(
                manager,
                "_snapshot_process_groups",
                side_effect=[(shell_group,), (shell_group, fp8_group)],
            ),
            patch.object(manager, "_destroy_process_groups") as destroy,
        ):
            teacher = manager._take_teacher_prefetch(0)

        self.assertIs(teacher, prefetched_teacher)
        destroy.assert_not_called()
        self.assertEqual(manager._teacher_process_groups[0], [shell_group, fp8_group])

    def test_prefetch_fallback_releases_materialize_process_groups(self) -> None:
        # 行为:prefetch 回退到同步加载时,shell 与 materialize 创建的进程组
        # 一并按创建顺序释放。
        manager = self._make_disk_manager()
        future: Future[tuple[MagicMock, MagicMock]] = Future()
        future.set_result((MagicMock(), MagicMock()))
        manager._prefetch_executor = MagicMock()
        manager._prefetch_future = future
        manager._prefetch_teacher_index = 0
        shell_group = object()
        fp8_group = object()
        manager._teacher_process_groups[0] = [shell_group]

        with (
            patch(
                "xtuner.v1.rl.distillation.train_teacher_manager.materialize_frozen_model",
                side_effect=NotImplementedError("CPU materialization is not supported for Float8 Teachers"),
            ),
            patch.object(
                manager,
                "_snapshot_process_groups",
                side_effect=[(shell_group,), (shell_group, fp8_group)],
            ),
            patch.object(manager, "_destroy_process_groups") as destroy,
        ):
            teacher = manager._take_teacher_prefetch(0)

        self.assertIsNone(teacher)
        destroy.assert_called_once_with([shell_group, fp8_group])
        self.assertEqual(manager._teacher_process_groups, [[]])

    def test_disk_teacher_consumes_cpu_prefetch_and_starts_next(self) -> None:
        # 行为:onload 优先消费 prefetch future,并预取下一个 Teacher。
        manager = self._make_disk_manager()
        prefetched_teacher = MagicMock()
        future: Future[tuple[MagicMock, MagicMock]] = Future()
        future.set_result((MagicMock(), MagicMock()))
        manager._prefetch_executor = MagicMock()
        manager._prefetch_future = future
        manager._prefetch_teacher_index = 0

        with (
            patch("xtuner.v1.rl.distillation.train_teacher_manager.build_frozen_model") as build,
            patch(
                "xtuner.v1.rl.distillation.train_teacher_manager.materialize_frozen_model",
                return_value=prefetched_teacher,
            ),
            patch.object(manager, "_start_teacher_prefetch") as start_prefetch,
            patch.object(manager, "_synchronize_device"),
            patch.object(manager, "_empty_device_cache"),
        ):
            with manager._teacher_on_device(
                0, TrainTeacherTimings(), "teacher", prefetch_next_teacher_index=1
            ) as teacher:
                self.assertIs(teacher, prefetched_teacher)
                start_prefetch.assert_called_once_with(1)

        build.assert_not_called()
        prefetched_teacher.to_device.assert_called_once()
        self.assertIsNone(manager._teachers[0])
        self.assertIsNone(manager._prefetch_future)
        self.assertIsNone(manager._prefetch_teacher_index)

    def test_disk_teacher_is_dropped_when_compute_fails(self) -> None:
        # 行为:Teacher 前向异常时 disk Teacher 被丢弃并回收设备缓存。
        manager = self._make_disk_manager()

        with (
            patch(
                "xtuner.v1.rl.distillation.train_teacher_manager.build_frozen_model",
                return_value=MagicMock(),
            ),
            patch.object(manager, "_synchronize_device"),
            patch.object(manager, "_empty_device_cache") as empty_cache,
        ):
            with self.assertRaisesRegex(RuntimeError, "forward failed"):
                with manager._teacher_on_device(0, TrainTeacherTimings(), "teacher"):
                    raise RuntimeError("forward failed")

        self.assertIsNone(manager._teachers[0])
        empty_cache.assert_called_once_with()


class TestTeacherOutputRegroupAndScatter(unittest.TestCase):
    """样本按 Teacher 重组、动态 padding/分桶、SP dummy/KDA FLA 下界守卫与输出 scatter 回原始 pack 的行为(含 SP)。"""

    @staticmethod
    def _make_fake_seq_ctx(input_ids: torch.Tensor, *, split_log: list[Any] | None = None) -> Any:
        class _FakeSeqCtx:
            def __init__(self, ids: torch.Tensor, sp_mesh: Any = None) -> None:
                self.input_ids = ids
                self.sequence_parallel_mesh = sp_mesh

            def copy(self, **overrides: Any) -> "_FakeSeqCtx":
                copied = _FakeSeqCtx(self.input_ids.clone(), self.sequence_parallel_mesh)
                for k, v in overrides.items():
                    setattr(copied, k, v)
                return copied

            def to(self, _device: Any) -> "_FakeSeqCtx":
                return self

            def split(self, *, sequence_parallel_mesh: Any) -> "_FakeSeqCtx":
                if split_log is not None:
                    split_log.append(sequence_parallel_mesh)
                sp_size = sequence_parallel_mesh.size()
                seq_len = self.input_ids.shape[1]
                padded_len = ((seq_len + sp_size - 1) // sp_size) * sp_size
                if padded_len > seq_len:
                    pad = torch.zeros((self.input_ids.shape[0], padded_len - seq_len), dtype=self.input_ids.dtype)
                    ids = torch.cat([self.input_ids, pad], dim=1)
                else:
                    ids = self.input_ids
                # Keep rank-0 local shard for fake SP forward.
                local_len = padded_len // sp_size
                return _FakeSeqCtx(ids[:, :local_len], sequence_parallel_mesh)

        return _FakeSeqCtx(input_ids)

    def _make_grouped_manager(
        self,
        *,
        teachers: list[Any],
        mode: str = "sampled_token",
        top_k: int | None = None,
        residencies: list[str] | None = None,
        use_real_logprob_config: bool = False,
    ) -> TrainTeacherManager:
        manager = TrainTeacherManager.__new__(TrainTeacherManager)
        residencies = residencies or ["cpu"] * len(teachers)
        manager.target_config = TeacherTargetConfig(mode=mode, top_k=top_k)  # type: ignore[arg-type]
        if use_real_logprob_config:
            manager.logprob_config = LogProbConfig(chunk_size=None, mode="eager")
            manager.topk_logprob_config = (
                TopKLogProbConfig(top_k=top_k, chunk_size=None, mode="eager")
                if mode == "topk" and top_k is not None
                else None
            )
        else:
            manager.logprob_config = MagicMock()
            manager.logprob_config.build.side_effect = lambda data, **kwargs: SimpleNamespace(data=data, kwargs=kwargs)
            manager.topk_logprob_config = MagicMock() if mode == "topk" else None
            if manager.topk_logprob_config is not None:
                manager.topk_logprob_config.build.side_effect = lambda data: SimpleNamespace(data=data)
        manager._teacher_configs = [
            SimpleNamespace(
                name=f"teacher_{i}",
                residency=residency,
                model_cfg=SimpleNamespace(),
                model_path=f"/m/{i}",
                fsdp_cfg=None,
            )
            for i, residency in enumerate(residencies)
        ]
        manager._teacher_names = [f"teacher_{i}" for i in range(len(teachers))]
        manager._teacher_is_composed = [False] * len(teachers)
        manager._teachers = list(teachers)
        manager._teacher_process_groups = [[] for _ in teachers]
        manager._fp8_scale_cache = [None for _ in teachers]
        manager._prefetch_enabled = False
        manager._prefetch_executor = None
        manager._prefetch_future = None
        manager._prefetch_teacher_index = None
        return manager

    def test_compute_teacher_outputs_grouped_scatters_sampled_and_topk(self) -> None:
        # 行为:非 SP 下,重组 pack 的 Teacher 输出按 sample 区间 scatter 回
        # 原始 pack 的 loss ctx;sampled-token 与 top-k 两种目标模式均正确,
        # Teacher 前向全程 no_grad。
        grad_states: list[bool] = []

        def make_teacher(offset: float, *, topk: bool) -> Any:
            def _forward(seq_ctx: Any, loss_ctx: Any) -> Any:
                grad_states.append(torch.is_grad_enabled())
                seq_len = seq_ctx.input_ids.shape[1]
                base = torch.arange(seq_len, dtype=torch.float32).view(1, seq_len) + offset
                if not topk:
                    return SimpleNamespace(loss=base, logits=None)
                lp = torch.stack([base, base + 0.5], dim=-1)
                ids = torch.stack(
                    [
                        torch.arange(seq_len, dtype=torch.long).view(1, seq_len) + int(offset),
                        torch.arange(seq_len, dtype=torch.long).view(1, seq_len) + int(offset) + 100,
                    ],
                    dim=-1,
                )
                return SimpleNamespace(loss=lp, logits=ids)

            teacher = MagicMock(side_effect=_forward)
            return teacher

        for mode, top_k in [("sampled_token", None), ("topk", 2)]:
            with self.subTest(mode=mode):
                grad_states.clear()
                t0 = make_teacher(10.0, topk=mode == "topk")
                t1 = make_teacher(20.0, topk=mode == "topk")
                manager = self._make_grouped_manager(teachers=[t0, t1], mode=mode, top_k=top_k)

                # Original pack (0, 1) of length 6:
                # sample 0 -> teacher 1, len 2 at [0:2]
                # sample 1 -> teacher 0, len 3 at [2:5]
                # tail padding at [5:6]
                loss_ctx = SimpleNamespace(
                    loss_kwargs=SimpleNamespace(
                        shifted_labels=torch.zeros((1, 6), dtype=torch.long),
                        teacher_logprobs=None,
                        target_token_ids=None,
                    )
                )
                teacher_packs = {
                    0: [
                        TrainTeacherPack(
                            seq_ctx=self._make_fake_seq_ctx(torch.tensor([[1, 2, 3]])),
                            shifted_labels=torch.tensor([[1, 2, 3]]),
                            sample_indices=(1,),
                            sample_lengths=(3,),
                        )
                    ],
                    1: [
                        TrainTeacherPack(
                            seq_ctx=self._make_fake_seq_ctx(torch.tensor([[4, 5]])),
                            shifted_labels=torch.tensor([[4, 5]]),
                            sample_indices=(0,),
                            sample_lengths=(2,),
                        )
                    ],
                }
                sample_locations = {0: ((0, 1), 0, 2), 1: ((0, 1), 2, 5)}

                with (
                    patch.object(train_teacher_manager_module, "DEVICE", "cpu"),
                    patch.object(manager, "construct_teacher_seq_ctx", side_effect=lambda s, **_: s),
                    patch.object(manager, "_onload_fp8_scales"),
                    patch.object(manager, "_synchronize_device"),
                    patch.object(manager, "_offload_to_cpu"),
                ):
                    manager.compute_teacher_outputs_grouped(
                        teacher_packs,
                        {(0, 1): loss_ctx},
                        sample_locations,
                        sp_mesh=None,
                        pack_max_length=6,
                    )

                self.assertEqual(grad_states, [False, False])
                if mode == "sampled_token":
                    expected = torch.tensor([[20.0, 21.0, 10.0, 11.0, 12.0, 0.0]])
                    torch.testing.assert_close(loss_ctx.loss_kwargs.teacher_logprobs, expected)
                    self.assertIsNone(loss_ctx.loss_kwargs.target_token_ids)
                else:
                    expected_lp = torch.tensor(
                        [[[20.0, 20.5], [21.0, 21.5], [10.0, 10.5], [11.0, 11.5], [12.0, 12.5], [0.0, 0.0]]]
                    )
                    expected_ids = torch.tensor(
                        [[[20, 120], [21, 121], [10, 110], [11, 111], [12, 112], [0, 0]]],
                        dtype=torch.long,
                    )
                    torch.testing.assert_close(loss_ctx.loss_kwargs.teacher_logprobs, expected_lp)
                    torch.testing.assert_close(loss_ctx.loss_kwargs.target_token_ids, expected_ids)

    def test_compute_teacher_outputs_grouped_sp_gather_scatter_and_split(self) -> None:
        # 行为:SP 模式下输出先 gather 回全局序列序,再按 sample 区间回填,
        # 最后按 Actor 的 SP 布局 split;两种目标模式、两个 SP rank 均正确。
        sp_mesh = SimpleNamespace(size=lambda: 2)

        for mode, top_k in [("sampled_token", None), ("topk", 2)]:
            for sp_rank in (0, 1):
                with self.subTest(mode=mode, sp_rank=sp_rank):
                    # Original pack (0, 1) has pack_max_length=8 (each SP rank owns 4 tokens):
                    # sample 0 -> teacher 0, len 3 at [0:3] -> values [10, 11, 12]
                    # sample 1 -> teacher 1, len 3 at [3:6] -> values [20, 21, 22]
                    # tail padding at [6:8] -> 0
                    # Under SP=2:
                    # - Each logical pack of length 3 is padded to 4 and split into 2 local tokens.
                    # - Fake sp_gather returns padded length 4 with sentinel 999.0 at index 3 to verify
                    #   `_local_to_global_teacher_output` trims to `global_length=3`.
                    full_outputs_by_teacher = {
                        0: torch.tensor([[10.0, 11.0, 12.0, 999.0]]),
                        1: torch.tensor([[20.0, 21.0, 22.0, 888.0]]),
                    }
                    full_ids_by_teacher = {
                        0: torch.tensor([[[10, 110], [11, 111], [12, 112], [999, 999]]], dtype=torch.long),
                        1: torch.tensor([[[20, 120], [21, 121], [22, 122], [888, 888]]], dtype=torch.long),
                    }

                    def make_sp_teacher(teacher_idx: int) -> Any:
                        def _forward(seq_ctx: Any, loss_ctx: Any) -> Any:
                            self.assertIs(seq_ctx.sequence_parallel_mesh, sp_mesh)
                            self.assertEqual(seq_ctx.input_ids.shape[1], 2)
                            # Encode teacher_idx in a local stub tensor so fake sp_gather can look it up.
                            tag = torch.full((1, 2), float(teacher_idx))
                            if mode == "sampled_token":
                                return SimpleNamespace(loss=tag, logits=None)
                            return SimpleNamespace(
                                loss=tag.unsqueeze(-1).expand(1, 2, 2),
                                logits=torch.full((1, 2, 2), teacher_idx, dtype=torch.long),
                            )

                        return MagicMock(side_effect=_forward)

                    def fake_sp_gather(tensor: torch.Tensor, _mesh: Any, dim: int = 1) -> torch.Tensor:
                        self.assertEqual(dim, 1)
                        teacher_idx = int(tensor.flatten()[0].item())
                        if tensor.dtype == torch.long:
                            return full_ids_by_teacher[teacher_idx]
                        base = full_outputs_by_teacher[teacher_idx]
                        if mode == "topk":
                            return torch.stack([base, base + 0.5], dim=-1)
                        return base

                    def fake_sp_split(
                        tensor: torch.Tensor, _mesh: Any, split_dim: int = 1, padding_value: Any = 0
                    ) -> torch.Tensor:
                        self.assertEqual(split_dim, 1)
                        chunk = tensor.shape[1] // 2
                        return tensor.narrow(1, sp_rank * chunk, chunk).clone()

                    manager = self._make_grouped_manager(
                        teachers=[make_sp_teacher(0), make_sp_teacher(1)],
                        mode=mode,
                        top_k=top_k,
                    )
                    loss_ctx = SimpleNamespace(
                        loss_kwargs=SimpleNamespace(
                            # Local SP shard has length 4, global pack_max_length is 8.
                            shifted_labels=torch.zeros((1, 4), dtype=torch.long),
                            teacher_logprobs=None,
                            target_token_ids=None,
                        )
                    )
                    teacher_packs = {
                        0: [
                            TrainTeacherPack(
                                seq_ctx=self._make_fake_seq_ctx(torch.tensor([[1, 2, 3]])),
                                shifted_labels=torch.tensor([[1, 2, 3]]),
                                sample_indices=(0,),
                                sample_lengths=(3,),
                            )
                        ],
                        1: [
                            TrainTeacherPack(
                                seq_ctx=self._make_fake_seq_ctx(torch.tensor([[4, 5, 6]])),
                                shifted_labels=torch.tensor([[4, 5, 6]]),
                                sample_indices=(1,),
                                sample_lengths=(3,),
                            )
                        ],
                    }
                    sample_locations = {0: ((0, 1), 0, 3), 1: ((0, 1), 3, 6)}

                    with (
                        patch.object(train_teacher_manager_module, "DEVICE", "cpu"),
                        patch.object(train_teacher_manager_module, "sp_gather", side_effect=fake_sp_gather),
                        patch.object(train_teacher_manager_module, "sp_split", side_effect=fake_sp_split),
                        patch.object(manager, "construct_teacher_seq_ctx", side_effect=lambda s, **_: s),
                        patch.object(manager, "_onload_fp8_scales"),
                        patch.object(manager, "_synchronize_device"),
                        patch.object(manager, "_offload_to_cpu"),
                    ):
                        manager.compute_teacher_outputs_grouped(
                            teacher_packs,
                            {(0, 1): loss_ctx},
                            sample_locations,
                            sp_mesh=sp_mesh,
                            pack_max_length=8,
                        )

                    expected_global_lp = torch.tensor([[10.0, 11.0, 12.0, 20.0, 21.0, 22.0, 0.0, 0.0]])
                    if mode == "sampled_token":
                        expected_shard = expected_global_lp[:, sp_rank * 4 : (sp_rank + 1) * 4]
                        torch.testing.assert_close(loss_ctx.loss_kwargs.teacher_logprobs, expected_shard)
                        self.assertIsNone(loss_ctx.loss_kwargs.target_token_ids)
                    else:
                        expected_global_topk_lp = torch.stack([expected_global_lp, expected_global_lp + 0.5], dim=-1)
                        expected_global_topk_lp[:, 6:, :] = 0.0
                        expected_global_ids = torch.tensor(
                            [[[10, 110], [11, 111], [12, 112], [20, 120], [21, 121], [22, 122], [0, 0], [0, 0]]],
                            dtype=torch.long,
                        )
                        torch.testing.assert_close(
                            loss_ctx.loss_kwargs.teacher_logprobs,
                            expected_global_topk_lp[:, sp_rank * 4 : (sp_rank + 1) * 4, :],
                        )
                        torch.testing.assert_close(
                            loss_ctx.loss_kwargs.target_token_ids,
                            expected_global_ids[:, sp_rank * 4 : (sp_rank + 1) * 4, :],
                        )

    def test_compute_teacher_outputs_grouped_sp_dummy_pack_and_inactive_teacher_skip(self) -> None:
        # 行为:全局命中但本地无 pack 的 Teacher 执行 SP-split dummy forward;
        # 全局未命中的 Teacher 完全跳过。
        sp_mesh = SimpleNamespace(size=lambda: 2)
        dummy_split_meshes: list[Any] = []
        called_teachers: list[int] = []

        def make_teacher(idx: int) -> Any:
            def _forward(seq_ctx: Any, loss_ctx: Any) -> Any:
                called_teachers.append(idx)
                return SimpleNamespace(loss=torch.ones((1, 2)), logits=None)

            return MagicMock(side_effect=_forward)

        manager = self._make_grouped_manager(
            teachers=[make_teacher(0), make_teacher(1), make_teacher(2)],
            mode="sampled_token",
        )
        # Teacher 0: 0 local packs, 1 global pack (must run SP-split dummy forward)
        # Teacher 1: 0 local packs, 0 global packs (inactive, must be skipped)
        # Teacher 2: 1 local pack, 1 global pack
        loss_ctx = SimpleNamespace(
            loss_kwargs=SimpleNamespace(
                shifted_labels=torch.zeros((1, 2), dtype=torch.long),
                teacher_logprobs=None,
                target_token_ids=None,
            )
        )
        teacher_packs = {
            2: [
                TrainTeacherPack(
                    seq_ctx=self._make_fake_seq_ctx(torch.tensor([[7, 8]])),
                    shifted_labels=torch.tensor([[7, 8]]),
                    sample_indices=(0,),
                    sample_lengths=(2,),
                )
            ]
        }

        def fake_dummy_from_input_ids(input_ids_tuple: tuple[torch.Tensor, ...], device: Any = None) -> Any:
            return self._make_fake_seq_ctx(input_ids_tuple[0], split_log=dummy_split_meshes)

        with (
            patch.object(train_teacher_manager_module, "DEVICE", "cpu"),
            patch.object(
                train_teacher_manager_module.SequenceContext, "from_input_ids", side_effect=fake_dummy_from_input_ids
            ),
            patch.object(manager, "_global_max_count", side_effect=[1, 0, 1]),
            patch.object(
                train_teacher_manager_module, "sp_gather", side_effect=lambda t, _m, dim=1: torch.cat([t, t], dim=1)
            ),
            patch.object(
                train_teacher_manager_module,
                "sp_split",
                side_effect=lambda t, _m, split_dim=1, padding_value=0: t[:, :2],
            ),
            patch.object(manager, "construct_teacher_seq_ctx", side_effect=lambda s, **_: s),
            patch.object(manager, "_onload_fp8_scales"),
            patch.object(manager, "_synchronize_device"),
            patch.object(manager, "_offload_to_cpu"),
        ):
            manager.compute_teacher_outputs_grouped(
                teacher_packs,
                {(0,): loss_ctx},
                {0: ((0,), 0, 2)},
                sp_mesh=sp_mesh,
                pack_max_length=4,
            )

        self.assertEqual(called_teachers, [0, 2])
        self.assertEqual(dummy_split_meshes, [sp_mesh])

    def test_compute_teacher_outputs_for_batch_regroups_samples_by_teacher(self) -> None:
        # 行为:batch 入口扫描原始 pack,校验 Teacher 归属,按 Teacher 生成轻量延迟
        # pack 构造器并记录 sample -> 原始 pack 区间映射(Step 2 不提前物化)。
        manager = self._make_grouped_manager(teachers=[MagicMock(), MagicMock()], mode="sampled_token")
        captured: dict[str, Any] = {}

        original_pack = SimpleNamespace(
            indices=(0, 1),
            lengths=(2, 3),
            full_data={
                "teacher_indices": torch.tensor([[1, 1, 0, 0, 0, -1]], dtype=torch.long),
            },
        )
        regrouped_by_chunk = {
            (1,): SimpleNamespace(
                indices=(1,),
                lengths=(3,),
                full_data={
                    "seq_ctx": self._make_fake_seq_ctx(torch.tensor([[1, 2, 3]])),
                    "shifted_labels": torch.tensor([[1, 2, 3]]),
                },
            ),
            (0,): SimpleNamespace(
                indices=(0,),
                lengths=(2,),
                full_data={
                    "seq_ctx": self._make_fake_seq_ctx(torch.tensor([[4, 5]])),
                    "shifted_labels": torch.tensor([[4, 5]]),
                },
            ),
        }

        regrouped_pad_to: dict[tuple[int, ...], int | None] = {}

        def _fake_materialize(chunk: tuple[int, ...], pad_to: int | None = None) -> Any:
            key = tuple(chunk)
            if key == (0, 1):
                return original_pack
            regrouped_pad_to[key] = pad_to
            return regrouped_by_chunk[key]

        batch = MagicMock()
        batch.materialize.side_effect = _fake_materialize

        def fake_grouped(teacher_packs, loss_ctx_by_pack, sample_locations, *, sp_mesh=None, pack_max_length=None):
            captured["materialize_calls_before_step3"] = [call.args[0] for call in batch.materialize.call_args_list]
            captured["teacher_packs"] = {k: list(v) for k, v in teacher_packs.items()}
            captured["loss_ctx_by_pack"] = dict(loss_ctx_by_pack)
            captured["sample_locations"] = dict(sample_locations)
            return TrainTeacherTimings()

        loss_ctx_by_pack: dict[tuple[int, ...], Any] = {}
        with patch.object(manager, "compute_teacher_outputs_grouped", side_effect=fake_grouped):
            manager.compute_teacher_outputs_for_batch(
                batch=batch,
                pack_indices=[[0, 1]],
                loss_ctx_by_pack=loss_ctx_by_pack,
                build_loss_ctx=lambda pack: SimpleNamespace(pack_id=pack.indices),
                sp_mesh=None,
                pack_max_length=6,
            )

        self.assertEqual(captured["materialize_calls_before_step3"], [(0, 1)])
        self.assertEqual(captured["sample_locations"], {0: ((0, 1), 0, 2), 1: ((0, 1), 2, 5)})
        self.assertEqual(list(captured["loss_ctx_by_pack"].keys()), [(0, 1)])
        materialized_0 = [entry() for entry in captured["teacher_packs"][0]]
        materialized_1 = [entry() for entry in captured["teacher_packs"][1]]
        self.assertEqual([p.sample_indices for p in materialized_0], [(1,)])
        self.assertEqual([p.sample_indices for p in materialized_1], [(0,)])
        self.assertEqual(regrouped_pad_to, {(1,): 3, (0,): 2})

    def test_compute_teacher_outputs_for_batch_real_train_batch_skips_redundant_refs(self) -> None:
        # 行为:经由真实 TrainBatch -> iter_cpu_packs -> manager -> SP split/scatter:
        # Step 1 不解析任何 ObjectRef; Step 2 仅 composed teacher 解析 pixel_values,
        # 纯文本 teacher 不解析 pixel_values, 两种 teacher 均不解析 rollout_routed_experts;
        # teacher 执行后 student 再次 materialize 仍能完整解析未改动的源 refs。
        import numpy as np
        import ray

        from xtuner.v1.rl.trainer.pack import RankPlan
        from xtuner.v1.rl.trainer.train_batch import TrainBatch, resolve_pack_refs

        for mode, top_k in (("sampled_token", None), ("topk", 2)):
            with self.subTest(mode=mode):
                px_1 = np.full((2, 4), 2.5, dtype=np.float32)
                exp_0 = np.arange(3 * 2 * 2, dtype=np.uint16).reshape(3, 2, 2)
                exp_1 = (np.arange(3 * 2 * 2, dtype=np.uint16) + 1).reshape(3, 2, 2)
                px_ref_1 = ray.ObjectRef.from_random()
                exp_ref_0 = ray.ObjectRef.from_random()
                exp_ref_1 = ray.ObjectRef.from_random()
                store: dict[Any, Any] = {
                    px_ref_1: px_1,
                    exp_ref_0: exp_0,
                    exp_ref_1: exp_1,
                }
                resolved_refs: list[Any] = []

                def fake_ray_get(refs: Any) -> Any:
                    if isinstance(refs, list):
                        resolved_refs.extend(refs)
                        return [store[r] for r in refs]
                    resolved_refs.append(refs)
                    return store[refs]

                def make_state(tokens: list[int], px_ref: Any, exp_ref: Any, data_source: str) -> RolloutState:
                    state = RolloutState(
                        message=[],
                        prompt_ids=tokens[:2],
                        response_ids=tokens[2:],
                        mm_info={"pixel_values": px_ref} if px_ref is not None else None,
                        extra_fields={"origin_data_source": data_source},
                        routed_experts=exp_ref,
                    )
                    state.set_training_fields(
                        input_ids=tokens,
                        labels=[-100, -100] + tokens[2:],
                        logprobs=None,
                    )
                    return state

                # Sample 0 -> teacher 1 (pure text); Sample 1 -> teacher 0 (composed VLM).
                # Each sample has 4 tokens -> shifted_labels length 3; combined pack len 6, padded to 8 (SP=2).
                s0 = make_state([10, 11, 12, 13], None, exp_ref_0, "text_src")
                s1 = make_state([20, 21, 22, 23], px_ref_1, exp_ref_1, "vl_src")

                teacher_cfg_0 = TrainTeacherConfig(
                    name="vl_teacher", model_path="/tmp/t0", model_cfg=Qwen3Dense4BConfig()
                )
                teacher_cfg_1 = TrainTeacherConfig(
                    name="text_teacher", model_path="/tmp/t1", model_cfg=Qwen3Dense4BConfig()
                )
                distill_cfg = DistillationConfig(
                    loss_config=_make_loss_config(),
                    teachers=[teacher_cfg_0, teacher_cfg_1],
                    data_source_teacher_map={"vl_src": "vl_teacher", "text_src": "text_teacher"},
                )
                adapter = DistillationTrainerAdapter(distill_cfg)
                model_cfg = SimpleNamespace(n_routed_experts=8, num_hidden_layers=2, num_experts_per_tok=2)
                batch = TrainBatch(
                    [s0, s1],
                    RankPlan(global_indices=(0, 1), steps=(((0, 1),),)),
                    {
                        "rollout_idx": 0,
                        "use_3d_position_ids": False,
                        "pack_loss_keys": [],
                        "has_routed_experts": True,
                    },
                    adapter,
                    pack_max_length=8,
                    model_cfg=model_cfg,
                    teacher_loss_keys=["teacher_indices"],
                    distillation_config=distill_cfg,
                )

                seen_seq_ctx: dict[int, Any] = {}
                sp_rank = 0
                sp_mesh = SimpleNamespace(size=lambda: 2, get_local_rank=lambda: sp_rank)

                def make_teacher(teacher_idx: int) -> Any:
                    def _forward(seq_ctx: Any, loss_ctx: Any) -> Any:
                        seen_seq_ctx[teacher_idx] = seq_ctx
                        shard_len = seq_ctx.input_ids.shape[1]
                        base = torch.arange(shard_len, dtype=torch.float32).unsqueeze(0) + (teacher_idx + 1) * 10.0
                        if mode == "sampled_token":
                            return SimpleNamespace(loss=base, logits=None)
                        topk_lp = torch.stack([base, base + 0.5], dim=-1)
                        topk_ids = torch.stack([base.long(), base.long() + 100], dim=-1)
                        return SimpleNamespace(loss=topk_lp, logits=topk_ids)

                    return MagicMock(side_effect=_forward)

                manager = self._make_grouped_manager(
                    teachers=[make_teacher(0), make_teacher(1)],
                    mode=mode,
                    top_k=top_k,
                )
                manager._teacher_is_composed = [True, False]

                def fake_sp_gather(tensor: torch.Tensor, _mesh: Any, dim: int = 1) -> torch.Tensor:
                    # Simulate rank 0 + rank 1 shards forming the SP-padded global tensor (len 4 for real_len=3).
                    return torch.cat([tensor, tensor + tensor.shape[1]], dim=dim)

                def fake_sp_split(
                    tensor: torch.Tensor, _mesh: Any, split_dim: int = 1, padding_value: Any = 0
                ) -> torch.Tensor:
                    chunk = tensor.shape[1] // 2
                    return tensor.narrow(1, sp_rank * chunk, chunk).clone()

                loss_ctx_by_pack: dict[tuple[int, ...], Any] = {}

                def build_loss_ctx(full_pack: Any) -> Any:
                    # Step 1 must trigger 0 ray.get calls.
                    self.assertEqual(resolved_refs, [])
                    return SimpleNamespace(
                        loss_kwargs=SimpleNamespace(
                            shifted_labels=torch.zeros((1, 4), dtype=torch.long),
                            teacher_logprobs=None,
                            target_token_ids=None,
                        )
                    )

                def fake_split_for_sp(tensor: torch.Tensor, dim: int, sp_mesh: Any) -> torch.Tensor:
                    chunk = tensor.shape[dim] // sp_mesh.size()
                    return tensor.narrow(dim, sp_mesh.get_local_rank() * chunk, chunk).clone()

                with (
                    patch.object(ray, "get", side_effect=fake_ray_get),
                    patch(
                        "xtuner.v1.data_proto.sequence_context.split_for_sequence_parallel",
                        side_effect=fake_split_for_sp,
                    ),
                    patch.object(train_teacher_manager_module, "DEVICE", "cpu"),
                    patch.object(train_teacher_manager_module, "sp_gather", side_effect=fake_sp_gather),
                    patch.object(train_teacher_manager_module, "sp_split", side_effect=fake_sp_split),
                    patch.object(manager, "_onload_fp8_scales"),
                    patch.object(manager, "_synchronize_device"),
                    patch.object(manager, "_offload_to_cpu"),
                ):
                    manager.compute_teacher_outputs_for_batch(
                        batch=batch,
                        pack_indices=[[0, 1]],
                        loss_ctx_by_pack=loss_ctx_by_pack,
                        build_loss_ctx=build_loss_ctx,
                        sp_mesh=sp_mesh,
                        pack_max_length=8,
                    )

                # Only composed teacher 0's sample 1 pixel_values was resolved via ray.get.
                self.assertEqual(resolved_refs, [px_ref_1])
                self.assertNotIn(exp_ref_0, resolved_refs)
                self.assertNotIn(exp_ref_1, resolved_refs)

                # Each sample has real_len=3 -> dynamically padded to 4 under SP=2 (shard_len=2, not 4).
                self.assertEqual(seen_seq_ctx[0].input_ids.shape[1], 2)
                self.assertEqual(seen_seq_ctx[1].input_ids.shape[1], 2)
                # Composed teacher 0 saw resolved pixel_values and cleared routed_experts.
                torch.testing.assert_close(seen_seq_ctx[0].pixel_values, torch.as_tensor(px_1))
                self.assertIsNone(seen_seq_ctx[0].rollout_routed_experts)
                # Pure-text teacher 1 saw neither pixel_values nor routed_experts.
                self.assertIsNone(seen_seq_ctx[1].pixel_values)
                self.assertIsNone(seen_seq_ctx[1].rollout_routed_experts)

                # SP scatter populated rank 0's local shard: sample 0 (teacher 1: 20,21,22) + sample 1[0] (teacher 0: 10).
                loss_ctx = loss_ctx_by_pack[(0, 1)]
                expected_shard_lp = torch.tensor([[20.0, 21.0, 22.0, 10.0]])
                if mode == "sampled_token":
                    torch.testing.assert_close(loss_ctx.loss_kwargs.teacher_logprobs, expected_shard_lp)
                    self.assertIsNone(loss_ctx.loss_kwargs.target_token_ids)
                else:
                    expected_topk_lp = torch.stack([expected_shard_lp, expected_shard_lp + 0.5], dim=-1)
                    expected_topk_ids = torch.tensor([[[20, 120], [21, 121], [22, 122], [10, 110]]], dtype=torch.long)
                    torch.testing.assert_close(loss_ctx.loss_kwargs.teacher_logprobs, expected_topk_lp)
                    torch.testing.assert_close(loss_ctx.loss_kwargs.target_token_ids, expected_topk_ids)

                # Student re-materialization afterwards still sees untouched source refs and resolves them cleanly.
                resolved_refs.clear()
                with patch.object(ray, "get", side_effect=fake_ray_get):
                    student_pack = batch.materialize((0, 1)).full_data["seq_ctx"]
                    self.assertEqual(student_pack.pixel_values, [px_ref_1])
                    self.assertEqual(student_pack.rollout_routed_experts[:2], [exp_ref_0, exp_ref_1])
                    resolve_pack_refs(student_pack, model_cfg=model_cfg, pack_max_length=8)
                torch.testing.assert_close(student_pack.pixel_values, torch.as_tensor(px_1))
                torch.testing.assert_close(student_pack.rollout_routed_experts[:3], torch.as_tensor(exp_0))
                torch.testing.assert_close(student_pack.rollout_routed_experts[3:6], torch.as_tensor(exp_1))

    def test_compute_teacher_outputs_for_batch_lazy_per_chunk_pixel_lifetime(self) -> None:
        # 行为:真实 TrainBatch 多 chunk 场景下:
        # 1. Step 1 触发 0 次 ray.get;
        # 2. 纯文本 Teacher (is_composed=False) 对 pixel_values 与 R3 触发 0 次 ray.get;
        # 3. 多模态 Teacher (is_composed=True) 每个 chunk 仅触发 1 次 pixel_values ray.get,
        #    0 次 R3 ray.get, 且同一时刻 CPU 上最多仅驻留 1 个 chunk 的已解析 pixel_values;
        # 4. scatter 输出与 eager baseline 完全一致。
        import weakref

        import numpy as np
        import ray

        from xtuner.v1.rl.trainer.pack import RankPlan
        from xtuner.v1.rl.trainer.train_batch import TrainBatch, resolve_mm_inputs

        px_1 = np.full((2, 4), 2.0, dtype=np.float32)
        px_2 = np.full((2, 4), 3.0, dtype=np.float32)
        exp_0 = np.arange(3 * 2 * 2, dtype=np.uint16).reshape(3, 2, 2)
        exp_1 = (np.arange(3 * 2 * 2, dtype=np.uint16) + 1).reshape(3, 2, 2)
        exp_2 = (np.arange(3 * 2 * 2, dtype=np.uint16) + 2).reshape(3, 2, 2)
        px_ref_1 = ray.ObjectRef.from_random()
        px_ref_2 = ray.ObjectRef.from_random()
        exp_ref_0 = ray.ObjectRef.from_random()
        exp_ref_1 = ray.ObjectRef.from_random()
        exp_ref_2 = ray.ObjectRef.from_random()
        store: dict[Any, Any] = {
            px_ref_1: px_1,
            px_ref_2: px_2,
            exp_ref_0: exp_0,
            exp_ref_1: exp_1,
            exp_ref_2: exp_2,
        }
        resolved_calls: list[list[Any]] = []

        def fake_ray_get(refs: Any) -> Any:
            if isinstance(refs, list):
                resolved_calls.append(list(refs))
                return [store[r] for r in refs]
            resolved_calls.append([refs])
            return store[refs]

        def make_state(tokens: list[int], px_ref: Any, exp_ref: Any, data_source: str) -> RolloutState:
            state = RolloutState(
                message=[],
                prompt_ids=tokens[:2],
                response_ids=tokens[2:],
                mm_info={"pixel_values": px_ref} if px_ref is not None else None,
                extra_fields={"origin_data_source": data_source},
                routed_experts=exp_ref,
            )
            state.set_training_fields(
                input_ids=tokens,
                labels=[-100, -100] + tokens[2:],
                logprobs=None,
            )
            return state

        # Sample 0 -> text_teacher; Samples 1 & 2 -> vl_teacher.
        # Each sample has 4 tokens -> shifted length 3; pack_max_length=5 forces LPT to
        # place sample 1 and sample 2 into two separate logical chunks for vl_teacher.
        s0 = make_state([10, 11, 12, 13], None, exp_ref_0, "text_src")
        s1 = make_state([20, 21, 22, 23], px_ref_1, exp_ref_1, "vl_src")
        s2 = make_state([30, 31, 32, 33], px_ref_2, exp_ref_2, "vl_src")

        teacher_cfg_0 = TrainTeacherConfig(name="vl_teacher", model_path="/tmp/t0", model_cfg=Qwen3Dense4BConfig())
        teacher_cfg_1 = TrainTeacherConfig(name="text_teacher", model_path="/tmp/t1", model_cfg=Qwen3Dense4BConfig())
        distill_cfg = DistillationConfig(
            loss_config=_make_loss_config(),
            teachers=[teacher_cfg_0, teacher_cfg_1],
            data_source_teacher_map={"vl_src": "vl_teacher", "text_src": "text_teacher"},
        )
        adapter = DistillationTrainerAdapter(distill_cfg)
        model_cfg = SimpleNamespace(n_routed_experts=8, num_hidden_layers=2, num_experts_per_tok=2)
        batch = TrainBatch(
            [s0, s1, s2],
            RankPlan(global_indices=(0, 1, 2), steps=(((0,), (1,), (2,)),)),
            {
                "rollout_idx": 0,
                "use_3d_position_ids": False,
                "pack_loss_keys": [],
                "has_routed_experts": True,
            },
            adapter,
            pack_max_length=5,
            model_cfg=model_cfg,
            teacher_loss_keys=["teacher_indices"],
            distillation_config=distill_cfg,
        )

        live_vl_pixel_refs: list[weakref.ReferenceType[torch.Tensor]] = []
        vl_chunk_ray_get_counts: list[int] = []
        vl_pixel_values_seen: list[float] = []

        def vl_forward(seq_ctx: Any, loss_ctx: Any) -> Any:
            # Previous chunk's resolved pixel_values must already be freed before this chunk runs.
            self.assertTrue(
                all(ref() is None for ref in live_vl_pixel_refs),
                "More than one chunk's resolved pixel_values tensor stayed alive simultaneously",
            )
            self.assertIsNone(seq_ctx.rollout_routed_experts)
            self.assertIsInstance(seq_ctx.pixel_values, torch.Tensor)
            vl_chunk_ray_get_counts.append(len(resolved_calls))
            vl_pixel_values_seen.append(float(seq_ctx.pixel_values[0, 0].item()))
            live_vl_pixel_refs.append(weakref.ref(seq_ctx.pixel_values))
            return SimpleNamespace(loss=seq_ctx.input_ids.to(torch.float32) + 100.0, logits=None)

        def text_forward(seq_ctx: Any, loss_ctx: Any) -> Any:
            self.assertIsNone(seq_ctx.pixel_values)
            self.assertIsNone(seq_ctx.rollout_routed_experts)
            return SimpleNamespace(loss=seq_ctx.input_ids.to(torch.float32) + 200.0, logits=None)

        class _StatelessTeacher:
            """Callable teacher stub that does not retain call_args references."""

            def __init__(self, fn: Any) -> None:
                self._fn = fn

            def to_device(self, _device: Any) -> None:
                return None

            def __call__(self, *, seq_ctx: Any, loss_ctx: Any) -> Any:
                return self._fn(seq_ctx, loss_ctx)

        manager = self._make_grouped_manager(
            teachers=[_StatelessTeacher(vl_forward), _StatelessTeacher(text_forward)],
            mode="sampled_token",
        )
        manager._teacher_is_composed = [True, False]

        step1_ray_get_counts: list[int] = []
        loss_ctx_by_pack: dict[tuple[int, ...], Any] = {}

        def build_loss_ctx(full_pack: Any) -> Any:
            step1_ray_get_counts.append(len(resolved_calls))
            return SimpleNamespace(
                loss_kwargs=SimpleNamespace(
                    shifted_labels=full_pack.full_data["shifted_labels"],
                    teacher_logprobs=None,
                    target_token_ids=None,
                )
            )

        with (
            patch.object(ray, "get", side_effect=fake_ray_get),
            patch.object(train_teacher_manager_module, "DEVICE", "cpu"),
            patch.object(manager, "_onload_fp8_scales"),
            patch.object(manager, "_synchronize_device"),
            patch.object(manager, "_offload_to_cpu"),
        ):
            manager.compute_teacher_outputs_for_batch(
                batch=batch,
                pack_indices=[[0], [1], [2]],
                loss_ctx_by_pack=loss_ctx_by_pack,
                build_loss_ctx=build_loss_ctx,
                sp_mesh=None,
                pack_max_length=5,
            )

        # Step 1 triggered 0 ray.get calls.
        self.assertEqual(step1_ray_get_counts, [0, 0, 0])
        # Lazy per-chunk resolution: chunk 0 resolved only 1 ref before forward, chunk 1 resolved the 2nd.
        self.assertEqual(vl_chunk_ray_get_counts, [1, 2])
        # Total ray.get calls: 1 per multimodal chunk (2 total), 0 for text teacher, 0 for R3.
        self.assertEqual(resolved_calls, [[px_ref_1], [px_ref_2]])
        self.assertEqual(vl_pixel_values_seen, [2.0, 3.0])
        # After forward finishes, no chunk's resolved pixel tensor remains alive.
        self.assertTrue(all(ref() is None for ref in live_vl_pixel_refs))

        # Verify scattered outputs match an eager concrete-pack baseline.
        eager_loss_ctx_by_pack: dict[tuple[int, ...], Any] = {}
        eager_packs: dict[int, list[TrainTeacherPack]] = {0: [], 1: []}
        with patch.object(ray, "get", side_effect=fake_ray_get):
            for idx, teacher_idx in ((0, 1), (1, 0), (2, 0)):
                full_pack = batch.materialize((idx,))
                eager_loss_ctx_by_pack[(idx,)] = SimpleNamespace(
                    loss_kwargs=SimpleNamespace(
                        shifted_labels=full_pack.full_data["shifted_labels"],
                        teacher_logprobs=None,
                        target_token_ids=None,
                    )
                )
                seq_ctx = full_pack.full_data["seq_ctx"]
                if teacher_idx == 0:
                    resolve_mm_inputs(seq_ctx)
                eager_packs[teacher_idx].append(
                    TrainTeacherPack(
                        seq_ctx=seq_ctx,
                        shifted_labels=full_pack.full_data["shifted_labels"],
                        sample_indices=full_pack.indices,
                        sample_lengths=full_pack.lengths,
                    )
                )

        eager_manager = self._make_grouped_manager(
            teachers=[
                MagicMock(
                    side_effect=lambda seq_ctx, loss_ctx: SimpleNamespace(
                        loss=seq_ctx.input_ids.to(torch.float32) + 100.0, logits=None
                    )
                ),
                MagicMock(
                    side_effect=lambda seq_ctx, loss_ctx: SimpleNamespace(
                        loss=seq_ctx.input_ids.to(torch.float32) + 200.0, logits=None
                    )
                ),
            ],
            mode="sampled_token",
        )
        eager_manager._teacher_is_composed = [True, False]
        with (
            patch.object(train_teacher_manager_module, "DEVICE", "cpu"),
            patch.object(eager_manager, "_onload_fp8_scales"),
            patch.object(eager_manager, "_synchronize_device"),
            patch.object(eager_manager, "_offload_to_cpu"),
        ):
            eager_manager.compute_teacher_outputs_grouped(
                eager_packs,
                eager_loss_ctx_by_pack,
                {0: ((0,), 0, 3), 1: ((1,), 0, 3), 2: ((2,), 0, 3)},
                sp_mesh=None,
                pack_max_length=5,
            )

        for pack_id in ((0,), (1,), (2,)):
            torch.testing.assert_close(
                loss_ctx_by_pack[pack_id].loss_kwargs.teacher_logprobs,
                eager_loss_ctx_by_pack[pack_id].loss_kwargs.teacher_logprobs,
            )

    @staticmethod
    def _make_token_state(tokens: list[int], data_source: str) -> RolloutState:
        state = RolloutState(
            message=[],
            prompt_ids=tokens[:2],
            response_ids=tokens[2:],
            extra_fields={"origin_data_source": data_source},
        )
        state.set_training_fields(input_ids=tokens, labels=[-100, -100] + tokens[2:], logprobs=None)
        return state

    @staticmethod
    def _make_distill_batch(
        states: list[RolloutState],
        teachers: list[TrainTeacherConfig],
        data_source_teacher_map: dict[str, str],
        pack_max_length: int,
        loss_config: DistillationLossConfig | None = None,
    ) -> Any:
        from xtuner.v1.rl.trainer.pack import RankPlan
        from xtuner.v1.rl.trainer.train_batch import TrainBatch

        distill_cfg = DistillationConfig(
            loss_config=loss_config or _make_loss_config(),
            teachers=teachers,
            data_source_teacher_map=data_source_teacher_map,
        )
        indices = tuple(range(len(states)))
        return TrainBatch(
            states,
            RankPlan(global_indices=indices, steps=((indices,),)),
            {"rollout_idx": 0, "use_3d_position_ids": False, "pack_loss_keys": [], "has_routed_experts": False},
            DistillationTrainerAdapter(distill_cfg),
            pack_max_length=pack_max_length,
            model_cfg=SimpleNamespace(n_routed_experts=0, num_hidden_layers=1, num_experts_per_tok=1),
            teacher_loss_keys=["teacher_indices"],
            distillation_config=distill_cfg,
        )

    def test_compute_teacher_outputs_grouped_sp_dummy_lengths(self) -> None:
        # 行为:公开入口 compute_teacher_outputs_grouped 下,缺包 DP 的 dummy_length 按 SP 缩放
        # 并受 pack_max_length 上限约束(含非 SP 整除与 None 上限),且真实 LogProbConfig sp_split 后的
        # shifted_labels 分片与 seq_ctx 严格对齐。
        for sp_size, pack_max_length, expected_local in (
            (1, 262144, 128),
            (16, 262144, 8),
            (64, 262144, 8),
            (16, 64, 4),
            (16, 50, 4),
            (1, None, 128),
            (16, None, 8),
        ):
            with self.subTest(sp_size=sp_size, pack_max_length=pack_max_length):
                sp_mesh = SimpleNamespace(size=lambda s=sp_size: s, get_local_rank=lambda: 0, get_group=lambda: None)
                seen_shapes: list[tuple[int, int]] = []

                def _forward(seq_ctx: Any, loss_ctx: Any) -> Any:
                    labels = loss_ctx["lm"].loss_kwargs.shifted_labels
                    self.assertTrue(torch.all(labels == -100))
                    seen_shapes.append((int(seq_ctx.input_ids.shape[1]), int(labels.shape[1])))
                    return SimpleNamespace(loss=torch.zeros_like(seq_ctx.input_ids, dtype=torch.float32), logits=None)

                manager = self._make_grouped_manager(
                    teachers=[MagicMock(side_effect=_forward)],
                    mode="sampled_token",
                    use_real_logprob_config=True,
                )
                with (
                    patch.object(train_teacher_manager_module, "DEVICE", "cpu"),
                    patch("xtuner.v1.data_proto.utils.dist.get_rank", return_value=0),
                    patch.object(manager, "_global_max_count", return_value=1),
                    patch.object(manager, "_onload_fp8_scales"),
                    patch.object(manager, "_synchronize_device"),
                    patch.object(manager, "_offload_to_cpu"),
                ):
                    manager.compute_teacher_outputs_grouped(
                        teacher_packs={0: []},
                        loss_ctx_by_pack={},
                        sample_locations={},
                        sp_mesh=sp_mesh if sp_size > 1 else None,
                        pack_max_length=pack_max_length,
                    )
                self.assertEqual(seen_shapes, [(expected_local, expected_local)])

    def test_compute_teacher_outputs_for_batch_dynamic_pad_262k_sp_and_dummy(self) -> None:
        # 行为(真实 split_for_sequence_parallel / sp_split / TopKLogProbConfig):262K 槽位下真实
        # Teacher pack 以 0 padding 物化(real_len=19),经 SP=16 切分(shard=2, cu_seq_lens=[0,10,19,32]) ->
        # rank0 forward -> all_gather -> narrow -> scatter 回 262K Student buffer 并 split 到本地分片;
        # 缺包 Teacher 走 dummy=128 (shard=8, cu_seq_lens=[0,128])。
        pack_max_length, sp_size = 262144, 16
        sp_mesh = SimpleNamespace(size=lambda: sp_size, get_local_rank=lambda: 0, get_group=lambda: None)
        # Sample 0: shifted len 9, Sample 1: shifted len 10 -> real_len=19 (not divisible by SP=16).
        batch = self._make_distill_batch(
            [
                self._make_token_state(list(range(100, 110)), "src_a"),
                self._make_token_state(list(range(200, 211)), "src_a"),
            ],
            [
                TrainTeacherConfig(name="t0", model_path="/tmp/t0", model_cfg=Qwen3Dense4BConfig()),
                TrainTeacherConfig(name="t1", model_path="/tmp/t1", model_cfg=Qwen3Dense4BConfig()),
            ],
            {"src_a": "t0", "src_b": "t1"},
            pack_max_length,
            DistillationLossConfig(
                policy_loss_cfg={"loss_type": "vanilla"},
                loss_mode="forward_kl_topk",
                use_policy_gradient=False,
                top_k=2,
            ),
        )

        seen_shards: dict[str, list[tuple[int, list[int]]]] = {"t0": [], "t1": []}

        def _make_stub(name: str) -> Any:
            def _forward(seq_ctx: Any, loss_ctx: Any) -> Any:
                self.assertIsNotNone(loss_ctx["lm"])
                seen_shards[name].append((int(seq_ctx.input_ids.shape[1]), seq_ctx.cu_seq_lens_q.tolist()))
                ids = seq_ctx.input_ids
                return SimpleNamespace(
                    loss=torch.stack([ids.float(), ids.float() + 0.5], dim=-1),
                    logits=torch.stack([ids + 10, ids + 100], dim=-1),
                )

            return MagicMock(side_effect=_forward)

        # LPT orders s1 [200..209] before s0 [100..108], padded from 19 to 32 (shard=2) by SP=16.
        full_padded_ids = torch.tensor([[*range(200, 210), *range(100, 109), *([0] * 13)]], dtype=torch.long)

        def fake_all_gather(tensor: torch.Tensor, group: Any = None) -> list[torch.Tensor]:
            self.assertEqual(tensor.shape[1], 2)
            full = (
                torch.stack([full_padded_ids + 10, full_padded_ids + 100], dim=-1)
                if tensor.dtype == torch.long
                else torch.stack([full_padded_ids.float(), full_padded_ids.float() + 0.5], dim=-1)
            )
            torch.testing.assert_close(tensor, full[:, :2])
            return [tensor, *(full[:, 2 * r : 2 * (r + 1)] for r in range(1, sp_size))]

        manager = self._make_grouped_manager(
            teachers=[_make_stub("t0"), _make_stub("t1")],
            mode="topk",
            top_k=2,
            use_real_logprob_config=True,
        )
        loss_ctx_by_pack: dict[tuple[int, ...], Any] = {}
        with (
            patch.object(train_teacher_manager_module, "DEVICE", "cpu"),
            patch("xtuner.v1.data_proto.utils.dist.get_rank", return_value=0),
            patch("xtuner.v1.loss.utils.dist.all_gather", side_effect=fake_all_gather),
            patch.object(manager, "_global_max_count", side_effect=[1, 1]),
            patch.object(manager, "_onload_fp8_scales"),
            patch.object(manager, "_synchronize_device"),
            patch.object(manager, "_offload_to_cpu"),
        ):
            manager.compute_teacher_outputs_for_batch(
                batch=batch,
                pack_indices=[[0, 1]],
                loss_ctx_by_pack=loss_ctx_by_pack,
                build_loss_ctx=lambda _fp: SimpleNamespace(
                    loss_kwargs=SimpleNamespace(
                        shifted_labels=torch.zeros((1, pack_max_length // sp_size), dtype=torch.long),
                        teacher_logprobs=None,
                        target_token_ids=None,
                    )
                ),
                sp_mesh=sp_mesh,
                pack_max_length=pack_max_length,
            )

        # t0: real_len=19 (docs 10+9, 0 pack padding) -> SP=16 appends 13 padding tokens to 32 (shard=2).
        # t1: dummy=128 -> SP=16 splits evenly to 8.
        self.assertEqual(seen_shards, {"t0": [(2, [0, 10, 19, 32])], "t1": [(8, [0, 128])]})
        shard_lp = loss_ctx_by_pack[(0, 1)].loss_kwargs.teacher_logprobs
        shard_ids = loss_ctx_by_pack[(0, 1)].loss_kwargs.target_token_ids
        self.assertEqual(tuple(shard_lp.shape), (1, pack_max_length // sp_size, 2))
        self.assertEqual(tuple(shard_ids.shape), (1, pack_max_length // sp_size, 2))
        expected_real = torch.tensor([*range(100, 109), *range(200, 210)], dtype=torch.float32)
        torch.testing.assert_close(shard_lp[0, :19, 0], expected_real)
        torch.testing.assert_close(shard_ids[0, :19, 0], expected_real.long() + 10)
        self.assertTrue(torch.all(shard_lp[0, 19:, :] == 0.0))
        self.assertTrue(torch.all(shard_ids[0, 19:, :] == 0))

    def test_align_teacher_pack_length_buckets_and_caps(self) -> None:
        # 行为:Teacher 动态长度 <=128 保持精确;>128 按 4-step-per-doubling 几何分桶并对齐 sp_size
        # (最多 +25% padding,>=8K 天然为 2048 倍数),同时受 pack_max_length 上限与 floor 下限约束。
        align = train_teacher_manager_module._align_teacher_pack_length
        for real_len, required, cap, sp_size, expected in (
            (2, 1, 6, 1, 2),
            (3, 1, 6, 1, 3),
            (19, 16, 262144, 16, 19),
            (13, 48, 256, 16, 48),
            (128, 16, 262144, 16, 128),
            (129, 16, 262144, 16, 160),
            (160, 16, 262144, 16, 160),
            (161, 16, 262144, 16, 192),
            (256, 16, 262144, 16, 256),
            (129, 16, 262144, 64, 192),
            (8192, 16, 262144, 16, 8192),
            (8193, 16, 262144, 16, 10240),
            (10000, 16, 10100, 16, 10100),
            (10000, 16, None, 16, 10240),
            (200000, 16, 262144, 16, 229376),
        ):
            with self.subTest(real_len=real_len, required=required, cap=cap, sp_size=sp_size):
                self.assertEqual(align(real_len, required, cap, sp_size), expected)

        # Verify bounded bucket count, <=25% overhead, and 2048 alignment >=8K for SP=16.
        all_buckets: set[int] = set()
        large_buckets: set[int] = set()
        for length in range(129, 262145, 73):
            bucket = align(length, 16, 262144, 16)
            self.assertGreaterEqual(bucket, length)
            self.assertLessEqual(bucket - length, length * 0.25)
            self.assertEqual(bucket % 16, 0)
            if length >= 8192:
                self.assertEqual(bucket % 2048, 0)
            all_buckets.add(bucket)
            if length > 32768:
                large_buckets.add(bucket)
        self.assertLessEqual(len(all_buckets), 44)
        self.assertEqual(len(large_buckets), 12)

        # End-to-end check: real_len=130 under pack_max_length=1024, SP=16 buckets to 160 (shard=10).
        sp_size, pack_max_length = 16, 1024
        sp_mesh = SimpleNamespace(size=lambda: sp_size, get_local_rank=lambda: 0, get_group=lambda: None)
        batch = self._make_distill_batch(
            [self._make_token_state(list(range(131)), "src_a")],
            [TrainTeacherConfig(name="t0", model_path="/tmp/t0", model_cfg=Qwen3Dense4BConfig())],
            {"src_a": "t0"},
            pack_max_length,
        )
        seen_shards: list[tuple[int, int]] = []

        def _forward(seq_ctx: Any, loss_ctx: Any) -> Any:
            labels = loss_ctx["lm"].loss_kwargs.shifted_labels
            seen_shards.append((int(seq_ctx.input_ids.shape[1]), int(labels.shape[1])))
            return SimpleNamespace(loss=torch.zeros_like(seq_ctx.input_ids, dtype=torch.float32), logits=None)

        manager = self._make_grouped_manager(
            teachers=[MagicMock(side_effect=_forward)],
            mode="sampled_token",
            use_real_logprob_config=True,
        )
        with (
            patch.object(train_teacher_manager_module, "DEVICE", "cpu"),
            patch("xtuner.v1.data_proto.utils.dist.get_rank", return_value=0),
            patch(
                "xtuner.v1.loss.utils.dist.all_gather",
                side_effect=lambda t, group=None: [t] + [torch.zeros_like(t) for _ in range(sp_size - 1)],
            ),
            patch.object(manager, "_global_max_count", return_value=1),
            patch.object(manager, "_onload_fp8_scales"),
            patch.object(manager, "_synchronize_device"),
            patch.object(manager, "_offload_to_cpu"),
        ):
            manager.compute_teacher_outputs_for_batch(
                batch=batch,
                pack_indices=[[0]],
                loss_ctx_by_pack={},
                build_loss_ctx=lambda _fp: SimpleNamespace(
                    loss_kwargs=SimpleNamespace(
                        shifted_labels=torch.zeros((1, pack_max_length // sp_size), dtype=torch.long),
                        teacher_logprobs=None,
                        target_token_ids=None,
                    )
                ),
                sp_mesh=sp_mesh,
                pack_max_length=pack_max_length,
            )
        self.assertEqual(seen_shards, [(10, 10)])

    def test_min_sp_local_length_on_kda_and_model_configs(self) -> None:
        # 行为:KDAConfig / TransformerConfig / BaseComposeConfig 正确暴露并透传 min_sp_local_length。
        from xtuner.v1.model.compose.glm53.glm53_config import Glm53BaseConfig
        from xtuner.v1.model.compose.qwen3_vl import Qwen3VLDense4BConfig
        from xtuner.v1.model.moe.glm53.glm53 import Glm53TextMoEConfig
        from xtuner.v1.module.attention.kda import KDAConfig

        def _kda(kernel: int, sp_impl: str) -> KDAConfig:
            return KDAConfig(num_heads=4, head_dim=16, conv_kernel_size=kernel, sp_impl=sp_impl)  # type: ignore[arg-type]

        for sp_impl, kernel, expected in (("fla", 4, 3), ("fla", 1, 1), ("fla", 17, 16), ("ulysses", 4, 1)):
            with self.subTest(sp_impl=sp_impl, kernel=kernel):
                self.assertEqual(_kda(kernel, sp_impl).min_sp_local_length, expected)

        self.assertEqual(Qwen3Dense4BConfig().min_sp_local_length, 1)
        self.assertEqual(Glm53TextMoEConfig(linear_attention=_kda(4, "fla")).min_sp_local_length, 3)
        self.assertEqual(Glm53TextMoEConfig(linear_attention=_kda(4, "ulysses")).min_sp_local_length, 1)
        self.assertEqual(
            Glm53BaseConfig(text_config=Glm53TextMoEConfig(linear_attention=_kda(4, "fla"))).min_sp_local_length,
            3,
        )
        self.assertEqual(Qwen3VLDense4BConfig().min_sp_local_length, 1)

    def test_kda_fla_sp_floor_runtime_and_guards(self) -> None:
        # 行为:KDA FLA SP 下真实 pack 与 dummy 均满足 sp_size * min_sp_local_length 下界;
        # 使用真实 CPU LogProbConfig 验证分片对齐;pack_max_length 不足、直接传短包给
        # compute_teacher_outputs_grouped、以及非法 min_sp_local_length 均立即 ValueError fail-fast。
        from xtuner.v1.data_proto.sequence_context import SequenceContext
        from xtuner.v1.model.compose.glm53.glm53_config import Glm53BaseConfig
        from xtuner.v1.model.moe.glm53.glm53 import Glm53TextMoEConfig
        from xtuner.v1.module.attention.kda import KDAConfig

        def _kda(kernel: int, sp_impl: str) -> KDAConfig:
            return KDAConfig(num_heads=4, head_dim=16, conv_kernel_size=kernel, sp_impl=sp_impl)  # type: ignore[arg-type]

        teachers = [
            TrainTeacherConfig(
                name="fla_k4",
                model_path="/tmp/t0",
                model_cfg=Glm53BaseConfig(text_config=Glm53TextMoEConfig(linear_attention=_kda(4, "fla"))),
                residency="disk",
            ),
            TrainTeacherConfig(
                name="fla_k17_dummy",
                model_path="/tmp/t1",
                model_cfg=Glm53TextMoEConfig(linear_attention=_kda(17, "fla")),
                residency="disk",
            ),
            TrainTeacherConfig(
                name="ulysses_k4",
                model_path="/tmp/t2",
                model_cfg=Glm53TextMoEConfig(linear_attention=_kda(4, "ulysses")),
                residency="disk",
            ),
            TrainTeacherConfig(
                name="inactive", model_path="/tmp/t3", model_cfg=Qwen3Dense4BConfig(), residency="disk"
            ),
        ]
        src_map = {"src_fla": "fla_k4", "src_dummy": "fla_k17_dummy", "src_ulysses": "ulysses_k4"}
        manager = TrainTeacherManager(
            TrainTeacherManagerConfig(
                target_config=TeacherTargetConfig(mode="sampled_token"),
                data_source_teacher_map=src_map,
                prefetch=False,
                teachers=teachers,
            ),
            chunk_size=None,
        )
        sp_size = 16
        sp_mesh = SimpleNamespace(size=lambda: sp_size, get_local_rank=lambda: 0, get_group=lambda: None)
        states = [
            self._make_token_state(list(range(100, 107)), "src_fla"),
            self._make_token_state(list(range(200, 208)), "src_fla"),
            self._make_token_state(list(range(300, 314)), "src_ulysses"),
        ]

        for bad_cap, expected_msg in ((47, "requires at least 48 tokens"), (255, "requires at least 256 tokens")):
            with self.subTest(pack_max_length=bad_cap):
                with self.assertRaisesRegex(ValueError, expected_msg):
                    manager.compute_teacher_outputs_for_batch(
                        batch=self._make_distill_batch(states, teachers, src_map, bad_cap),
                        pack_indices=[[0, 1, 2]],
                        loss_ctx_by_pack={},
                        build_loss_ctx=lambda _fp: SimpleNamespace(
                            loss_kwargs=SimpleNamespace(shifted_labels=torch.zeros((1, 1), dtype=torch.long))
                        ),
                        sp_mesh=sp_mesh,
                        pack_max_length=bad_cap,
                    )

        seen_shards: dict[str, list[tuple[int, int]]] = {}

        def _make_stub(name: str) -> Any:
            seen_shards[name] = []

            def _forward(seq_ctx: Any, loss_ctx: Any) -> Any:
                labels = loss_ctx["lm"].loss_kwargs.shifted_labels
                seen_shards[name].append((int(seq_ctx.input_ids.shape[1]), int(labels.shape[1])))
                return SimpleNamespace(loss=seq_ctx.input_ids.to(torch.float32), logits=None)

            return MagicMock(side_effect=_forward)

        with (
            patch.object(train_teacher_manager_module, "DEVICE", "cpu"),
            patch("xtuner.v1.data_proto.utils.dist.get_rank", return_value=0),
            patch(
                "xtuner.v1.loss.utils.dist.all_gather",
                side_effect=lambda t, group=None: [t] + [torch.zeros_like(t) for _ in range(sp_size - 1)],
            ),
            patch.object(manager, "_global_max_count", side_effect=[1, 1, 1, 0]),
            patch.object(
                manager,
                "_build_disk_teacher",
                side_effect=[_make_stub("fla_k4"), _make_stub("fla_k17_dummy"), _make_stub("ulysses_k4")],
            ),
            patch.object(manager, "_onload_fp8_scales"),
            patch.object(manager, "_synchronize_device"),
            patch.object(manager, "_collect_and_log_release"),
        ):
            manager.compute_teacher_outputs_for_batch(
                batch=self._make_distill_batch(states, teachers, src_map, 256),
                pack_indices=[[0, 1, 2]],
                loss_ctx_by_pack={},
                build_loss_ctx=lambda _fp: SimpleNamespace(
                    loss_kwargs=SimpleNamespace(
                        shifted_labels=torch.zeros((1, 256 // sp_size), dtype=torch.long),
                        teacher_logprobs=None,
                        target_token_ids=None,
                    )
                ),
                sp_mesh=sp_mesh,
                pack_max_length=256,
            )

        self.assertEqual(seen_shards, {"fla_k4": [(3, 3)], "fla_k17_dummy": [(16, 16)], "ulysses_k4": [(1, 1)]})

        # Direct compute_teacher_outputs_grouped guard: short eager packs fail-fast before forward,
        # while a pack whose SP-aligned length reaches required_length (33 -> 48) succeeds.
        direct_calls: list[tuple[int, int]] = []

        def _direct_forward(seq_ctx: Any, loss_ctx: Any) -> Any:
            labels = loss_ctx["lm"].loss_kwargs.shifted_labels
            direct_calls.append((int(seq_ctx.input_ids.shape[1]), int(labels.shape[1])))
            return SimpleNamespace(loss=seq_ctx.input_ids.to(torch.float32), logits=None)

        direct_teacher = MagicMock(side_effect=_direct_forward)
        direct_manager = self._make_grouped_manager(
            teachers=[direct_teacher],
            mode="sampled_token",
            use_real_logprob_config=True,
        )
        direct_manager._teacher_configs[0].model_cfg = Glm53TextMoEConfig(linear_attention=_kda(4, "fla"))

        def _eager_pack(length: int) -> TrainTeacherPack:
            ids = torch.arange(length, dtype=torch.long).unsqueeze(0)
            return TrainTeacherPack(
                seq_ctx=SequenceContext.from_input_ids((ids,), device="cpu"),
                shifted_labels=ids.clone(),
                sample_indices=(0,),
                sample_lengths=(length,),
            )

        for short_len in (16, 32):
            with self.subTest(direct_short_len=short_len):
                with (
                    patch.object(train_teacher_manager_module, "DEVICE", "cpu"),
                    patch("xtuner.v1.data_proto.utils.dist.get_rank", return_value=0),
                    patch.object(direct_manager, "_global_max_count", return_value=1),
                    patch.object(direct_manager, "_onload_fp8_scales"),
                    patch.object(direct_manager, "_synchronize_device"),
                    patch.object(direct_manager, "_offload_to_cpu"),
                ):
                    with self.assertRaisesRegex(ValueError, "shorter than required_length=48"):
                        direct_manager.compute_teacher_outputs_grouped(
                            teacher_packs={0: [_eager_pack(short_len)]},
                            loss_ctx_by_pack={
                                (0,): SimpleNamespace(
                                    loss_kwargs=SimpleNamespace(
                                        shifted_labels=torch.zeros((1, 4), dtype=torch.long),
                                        teacher_logprobs=None,
                                        target_token_ids=None,
                                    )
                                )
                            },
                            sample_locations={0: ((0,), 0, short_len)},
                            sp_mesh=sp_mesh,
                            pack_max_length=64,
                        )
        direct_teacher.assert_not_called()

        with (
            patch.object(train_teacher_manager_module, "DEVICE", "cpu"),
            patch("xtuner.v1.data_proto.utils.dist.get_rank", return_value=0),
            patch(
                "xtuner.v1.loss.utils.dist.all_gather",
                side_effect=lambda t, group=None: [t] + [torch.zeros_like(t) for _ in range(sp_size - 1)],
            ),
            patch.object(direct_manager, "_global_max_count", return_value=1),
            patch.object(direct_manager, "_onload_fp8_scales"),
            patch.object(direct_manager, "_synchronize_device"),
            patch.object(direct_manager, "_offload_to_cpu"),
        ):
            direct_manager.compute_teacher_outputs_grouped(
                teacher_packs={0: [_eager_pack(33)]},
                loss_ctx_by_pack={
                    (0,): SimpleNamespace(
                        loss_kwargs=SimpleNamespace(
                            shifted_labels=torch.zeros((1, 4), dtype=torch.long),
                            teacher_logprobs=None,
                            target_token_ids=None,
                        )
                    )
                },
                sample_locations={0: ((0,), 0, 33)},
                sp_mesh=sp_mesh,
                pack_max_length=64,
            )
        self.assertEqual(direct_calls, [(3, 3)])

        for bad_min_len in (0, True):
            with self.subTest(invalid_min_sp_local_length=bad_min_len):
                direct_manager._teacher_configs[0].model_cfg = SimpleNamespace(min_sp_local_length=bad_min_len)
                with self.assertRaisesRegex(ValueError, "invalid min_sp_local_length"):
                    direct_manager._required_sp_length(0, sp_mesh, 64)

    def test_only_llm_forward_composed_teacher_is_plain_text_and_fails_fast_on_pixels(self) -> None:
        # 行为: only_llm_forward=True 的 BaseComposeConfig 被视为非视觉 Teacher;
        # 非视觉 Teacher 收到非空 MM_PIXEL_FIELDS 时在 ray.get / forward 前直接 ValueError fail-fast。
        import ray

        from xtuner.v1.data_proto.sequence_context import SequenceContext
        from xtuner.v1.model.compose.qwen3_vl import Qwen3VLDense4BConfig

        manager_cfg = TrainTeacherManagerConfig(
            target_config=TeacherTargetConfig(mode="sampled_token"),
            data_source_teacher_map={"src": "llm_only_vlm"},
            prefetch=False,
            teachers=[
                TrainTeacherConfig(
                    name="llm_only_vlm",
                    model_path="/tmp/llm_only_vlm",
                    model_cfg=Qwen3VLDense4BConfig(only_llm_forward=True),
                    residency="disk",
                ),
                TrainTeacherConfig(
                    name="full_vlm",
                    model_path="/tmp/full_vlm",
                    model_cfg=Qwen3VLDense4BConfig(only_llm_forward=False),
                    residency="disk",
                ),
                TrainTeacherConfig(
                    name="plain_llm",
                    model_path="/tmp/plain_llm",
                    model_cfg=Qwen3Dense4BConfig(),
                    residency="disk",
                ),
            ],
        )
        manager = TrainTeacherManager(manager_cfg, chunk_size=None)
        self.assertEqual(manager._teacher_is_composed, [False, True, False])

        teacher_mock = MagicMock()
        manager._teachers[0] = teacher_mock
        seq_ctx = SequenceContext.from_input_ids((torch.tensor([[1, 2, 3]], dtype=torch.long),), device="cpu")
        seq_ctx.pixel_values = [ray.ObjectRef.from_random()]  # type: ignore[assignment]
        pack = TrainTeacherPack(
            seq_ctx=seq_ctx,
            shifted_labels=torch.tensor([[2, 3, -100]], dtype=torch.long),
            sample_indices=(0,),
            sample_lengths=(3,),
        )
        loss_ctx_by_pack = {
            (0,): SimpleNamespace(
                loss_kwargs=SimpleNamespace(
                    shifted_labels=torch.zeros((1, 3), dtype=torch.long),
                    teacher_logprobs=None,
                    target_token_ids=None,
                )
            )
        }
        with (
            patch.object(ray, "get") as mock_ray_get,
            patch.object(train_teacher_manager_module, "DEVICE", "cpu"),
            patch.object(manager, "_onload_fp8_scales"),
            patch.object(manager, "_synchronize_device"),
            patch.object(manager, "_drop_teacher"),
            patch.object(manager, "_collect_and_log_release"),
        ):
            with self.assertRaisesRegex(ValueError, "Plain-text Teacher 'llm_only_vlm'"):
                manager.compute_teacher_outputs_grouped(
                    {0: [pack]},
                    loss_ctx_by_pack,
                    {0: ((0,), 0, 3)},
                    sp_mesh=None,
                    pack_max_length=3,
                )
        mock_ray_get.assert_not_called()
        teacher_mock.assert_not_called()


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
        if use_train_teacher:
            distill_cfg = DistillationConfig(
                loss_config=loss_cfg,
                teachers=[TrainTeacherConfig(name="t0", model_path="/tmp/t0", model_cfg=Qwen3Dense4BConfig())],
                data_source_teacher_map={"math": "t0"},
            )
            teacher_loss_keys = ["teacher_indices"]
        else:
            distill_cfg = _make_distillation_config(loss_cfg)
            teacher_loss_keys = ["teacher_logprobs", "target_token_ids"]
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
    ) -> tuple[ActorWorker, list[Any]]:
        from xtuner.v1.loss import LogProbConfig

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
        hidden = torch.randn(1, 4, 8)
        weight = torch.randn(16, 8)

        def fake_forward_only(*, seq_ctx: Any, loss_ctx: Any) -> dict[str, torch.Tensor]:
            return {"loss": torch.full_like(loss_ctx.loss_kwargs.shifted_labels, -1.5, dtype=torch.float32)}

        def fake_train_step(*, data_batches: list[Any]) -> dict[str, Any]:
            lm_ctx = data_batches[0]["loss_ctx"]["lm"]
            seen_loss_ctxs.append(lm_ctx)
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
        return actor, seen_loss_ctxs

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
            def compute_teacher_outputs_for_batch(
                self, *, batch, pack_indices, loss_ctx_by_pack, build_loss_ctx, sp_mesh=None, pack_max_length
            ) -> TrainTeacherTimings:
                for indices in pack_indices:
                    full_pack = batch.materialize(tuple(indices))
                    ctx = build_loss_ctx(full_pack)
                    ctx.loss_kwargs.teacher_logprobs = teacher_lp.clone()
                    ctx.loss_kwargs.target_token_ids = teacher_ids.clone()
                    loss_ctx_by_pack[full_pack.indices] = ctx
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
            default_actor, default_ctxs = self._make_actor_for_fit(default_cfg)
            default_log = default_actor.fit(self._make_direct_gkd_batch(default_cfg, use_train_teacher=False))
            default_actor.engine.forward_only.assert_called_once()
            self.assertIsNotNone(default_ctxs[0].loss_kwargs.old_logprobs)
            self.assertIn("max_ratio", default_log["train_metrics"][0])

            # 2. skip_unused_old_logprobs=True + RolloutTeacher 跳过 engine.forward_only()。
            pure_cfg = self._make_direct_gkd_cfg(skip_unused_old_logprobs=True)
            rollout_actor, rollout_ctxs = self._make_actor_for_fit(pure_cfg)
            rollout_log = rollout_actor.fit(self._make_direct_gkd_batch(pure_cfg, use_train_teacher=False))
            rollout_actor.engine.forward_only.assert_not_called()
            self.assertIsNone(rollout_ctxs[0].loss_kwargs.old_logprobs)
            self.assertEqual(rollout_log["train_entropy"], 0.0)
            self.assertNotIn("max_ratio", rollout_log["train_metrics"][0])

            # 3. skip_unused_old_logprobs=True + TrainTeacher 跳过 forward_only 且 snapshot 正常交接。
            train_teacher_actor, train_teacher_ctxs = self._make_actor_for_fit(
                pure_cfg, train_teacher_manager=_StubTrainTeacherManager()
            )
            train_teacher_log = train_teacher_actor.fit(self._make_direct_gkd_batch(pure_cfg, use_train_teacher=True))
            train_teacher_actor.engine.forward_only.assert_not_called()
            self.assertIsNone(train_teacher_ctxs[0].loss_kwargs.old_logprobs)
            torch.testing.assert_close(train_teacher_ctxs[0].loss_kwargs.teacher_logprobs, teacher_lp)
            torch.testing.assert_close(train_teacher_ctxs[0].loss_kwargs.target_token_ids, teacher_ids)
            self.assertIn("reduced_topk_opd_kl", train_teacher_log["train_metrics"][0])

            # 4. skip_unused_old_logprobs=True 但 task_adv_weight>0 不能跳过,仍执行 engine.forward_only()。
            hybrid_cfg = self._make_direct_gkd_cfg(task_adv_weight=0.1, skip_unused_old_logprobs=True)
            hybrid_actor, hybrid_ctxs = self._make_actor_for_fit(hybrid_cfg)
            hybrid_actor.fit(self._make_direct_gkd_batch(hybrid_cfg, use_train_teacher=False))
            hybrid_actor.engine.forward_only.assert_called_once()
            self.assertIsNotNone(hybrid_ctxs[0].loss_kwargs.old_logprobs)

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
