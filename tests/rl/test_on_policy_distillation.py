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
- TestTeacherOutputRegroupAndScatter: sample regrouping, Teacher forward and
  output scattering (non-SP, SP, dummy packs, batch entry point).
  - test_compute_teacher_outputs_grouped_scatters_sampled_and_topk
  - test_compute_teacher_outputs_grouped_sp_gather_scatter_and_split
  - test_compute_teacher_outputs_grouped_sp_dummy_pack_and_inactive_teacher_skip
  - test_compute_teacher_outputs_for_batch_regroups_samples_by_teacher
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
- TestDirectGKDSkipOldLogprobs: old_logprobs skip gate, ActorWorker.fit skip,
  entropy scalar omission, and numerical equivalence for pure Direct GKD.
  - test_requires_old_logprobs_gate_conditions
  - test_actor_worker_fit_skips_old_policy_forward_for_rollout_and_train_teacher
  - test_rl_trainer_log_step_omits_unmeasured_entropy_scalars
  - test_direct_gkd_loss_and_grad_identical_without_old_logprobs
"""

import tempfile
import unittest
from concurrent.futures import Future
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import torch

from recipe.on_policy_distillation.build_teacher_server_commands import (
    build_teacher_launch_server_commands,
)
from xtuner.v1.config import FSDPConfig
from xtuner.v1.data_proto.rl_data import RolloutState, SampleParams, Status, TeacherTargets
from xtuner.v1.model import Qwen3Dense4BConfig
from xtuner.v1.model.compose.base import BaseComposeModel
from xtuner.v1.rl.agent_loop_manager.produce_utils import ProduceBatchResult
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
from xtuner.v1.rl.loss import DistillationLossConfig, DistillationLossContext, DistillationLossKwargs, GRPOLossConfig
from xtuner.v1.rl.rollout_is import RolloutImportanceSampling
from xtuner.v1.rl.trainer.actor_worker import ActorSnapshot, ActorWorker
from xtuner.v1.rl.trainer.pack import RankPlan
from xtuner.v1.rl.trainer.train_batch import TrainBatch, iter_cpu_packs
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
    """样本按 Teacher 重组、前向与输出 scatter 回原始 pack 的行为(含 SP)。"""

    @staticmethod
    def _make_fake_seq_ctx(input_ids: torch.Tensor, *, split_log: list[Any] | None = None) -> Any:
        class _FakeSeqCtx:
            def __init__(self, ids: torch.Tensor, sp_mesh: Any = None) -> None:
                self.input_ids = ids
                self.sequence_parallel_mesh = sp_mesh

            def copy(self) -> "_FakeSeqCtx":
                return _FakeSeqCtx(self.input_ids.clone(), self.sequence_parallel_mesh)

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
    ) -> TrainTeacherManager:
        manager = TrainTeacherManager.__new__(TrainTeacherManager)
        residencies = residencies or ["cpu"] * len(teachers)
        manager.target_config = TeacherTargetConfig(mode=mode, top_k=top_k)  # type: ignore[arg-type]
        manager.logprob_config = MagicMock()
        manager.logprob_config.build.side_effect = lambda data, **kwargs: SimpleNamespace(data=data, kwargs=kwargs)
        manager.topk_logprob_config = MagicMock() if mode == "topk" else None
        if manager.topk_logprob_config is not None:
            manager.topk_logprob_config.build.side_effect = lambda data: SimpleNamespace(data=data)
        manager._teacher_configs = [
            SimpleNamespace(
                name=f"teacher_{i}", residency=residency, model_cfg=MagicMock(), model_path=f"/m/{i}", fsdp_cfg=None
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
        # 行为:batch 入口扫描原始 pack,校验 Teacher 归属,按 Teacher 重组并
        # 记录 sample -> 原始 pack 区间映射。
        manager = self._make_grouped_manager(teachers=[MagicMock(), MagicMock()], mode="sampled_token")
        captured: dict[str, Any] = {}

        def fake_grouped(teacher_packs, loss_ctx_by_pack, sample_locations, *, sp_mesh=None, pack_max_length=None):
            captured["teacher_packs"] = teacher_packs
            captured["loss_ctx_by_pack"] = dict(loss_ctx_by_pack)
            captured["sample_locations"] = dict(sample_locations)
            return TrainTeacherTimings()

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

        def fake_iter_cpu_packs(_batch, pack_indices, _resolve_refs):
            for chunk in pack_indices:
                key = tuple(chunk)
                yield original_pack if key == (0, 1) else regrouped_by_chunk[key]

        loss_ctx_by_pack: dict[tuple[int, ...], Any] = {}
        with (
            patch("xtuner.v1.rl.trainer.train_batch.iter_cpu_packs", side_effect=fake_iter_cpu_packs),
            patch.object(manager, "compute_teacher_outputs_grouped", side_effect=fake_grouped),
        ):
            manager.compute_teacher_outputs_for_batch(
                batch=MagicMock(),
                pack_indices=[[0, 1]],
                loss_ctx_by_pack=loss_ctx_by_pack,
                build_loss_ctx=lambda pack: SimpleNamespace(pack_id=pack.indices),
                resolve_refs=lambda _seq: None,
                sp_mesh=None,
                pack_max_length=6,
            )

        self.assertEqual(captured["sample_locations"], {0: ((0, 1), 0, 2), 1: ((0, 1), 2, 5)})
        self.assertEqual(list(captured["loss_ctx_by_pack"].keys()), [(0, 1)])
        self.assertEqual([p.sample_indices for p in captured["teacher_packs"][0]], [(1,)])
        self.assertEqual([p.sample_indices for p in captured["teacher_packs"][1]], [(0,)])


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


class TestDirectGKDSkipOldLogprobs(unittest.TestCase):
    """纯 Direct GKD 下跳过 old_logprobs 前向的门禁、调度与数值等价验证。"""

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
    def _make_stub_actor(
        loss_cfg: Any,
        *,
        has_ref: bool | None = None,
        train_teacher_manager: Any = None,
        pack_max_length: int = 16,
    ) -> ActorWorker:
        actor = ActorWorker.__new__(ActorWorker)
        actor.loss_cfg = loss_cfg
        actor._has_ref = bool(getattr(loss_cfg, "use_kl_loss", False)) if has_ref is None else has_ref
        actor._train_teacher_manager = train_teacher_manager
        actor.sp_mesh = SimpleNamespace(size=lambda: 1)  # type: ignore[assignment]
        actor.device = torch.device("cpu")
        actor.mtp_cfgs = []
        actor._sft_dataloader = None
        actor._rollout_step = 0
        actor._rollout_steps_per_sft = 1
        actor.config = SimpleNamespace(
            model_cfg=Qwen3Dense4BConfig(),
            pack_max_length=pack_max_length,
            loss_cfg=loss_cfg,
        )  # type: ignore[assignment]
        actor.engine = MagicMock()
        actor.engine.forward_only.side_effect = AssertionError("engine.forward_only should not be called")
        return actor

    @staticmethod
    def _make_direct_gkd_batch(
        loss_cfg: DistillationLossConfig,
        *,
        use_train_teacher: bool,
        pack_max_length: int = 8,
    ) -> TrainBatch:
        top_k = loss_cfg.top_k or 4
        if use_train_teacher:
            distillation_cfg = DistillationConfig(
                loss_config=loss_cfg,
                teachers=[
                    TrainTeacherConfig(
                        name="teacher",
                        model_cfg=Qwen3Dense4BConfig(),
                        model_path="/tmp/teacher",
                    )
                ],
                data_source_teacher_map={"math": "teacher"},
            )
            teacher_targets = None
            teacher_loss_keys = ["teacher_indices"]
        else:
            distillation_cfg = _make_distillation_config(loss_cfg)
            teacher_targets = TeacherTargets(
                kind="topk",
                tokens=[[1, 2, 3, 4][:top_k] for _ in range(3)],
                logprobs=[[-0.2, -0.5, -1.0, -2.0][:top_k] for _ in range(3)],
            )
            teacher_loss_keys = ["teacher_logprobs", "target_token_ids"]

        state = RolloutState(
            rollout_id=1,
            group_id=1,
            extra_fields={"origin_data_source": "math"},
            message=[{"role": "user", "content": "prompt"}],
            prompt_ids=[10, 11],
            response="response",
            response_ids=[20, 21, 22],
            input_ids=[10, 11, 20, 21, 22],
            labels=[-100, -100, 20, 21, 22],
            logprobs=[0.0, 0.0, -0.1, -0.2, -0.3],
            reward={"score": 1.0},
            status=Status.COMPLETED,
            finish_reason="stop",
            teacher_targets=teacher_targets,
        )
        batch = TrainBatch(
            [state],
            RankPlan(global_indices=(0,), steps=(((0,),),)),
            {
                "rollout_idx": 1,
                "use_3d_position_ids": False,
                "pack_loss_keys": ["rollout_logprobs"],
                "has_routed_experts": False,
            },
            DistillationTrainerAdapter(distillation_cfg),
            pack_max_length=pack_max_length,
            model_cfg=Qwen3Dense4BConfig(),
            teacher_loss_keys=teacher_loss_keys,
            distillation_config=distillation_cfg,
        )
        batch.set_advantages([0.5])
        return batch

    def test_requires_old_logprobs_gate_conditions(self) -> None:
        # 纯 Direct GKD（forward / reverse / forward_kl_topk）均不需要 old_logprobs。
        self.assertFalse(RolloutImportanceSampling().is_enabled)
        for loss_mode in ("forward", "reverse", "forward_kl_topk"):
            with self.subTest(pure_direct_gkd=loss_mode):
                cfg = self._make_direct_gkd_cfg(loss_mode=loss_mode)
                self.assertFalse(cfg.requires_old_logprobs)
                self.assertFalse(self._make_stub_actor(cfg)._needs_old_policy_snapshots())

        # 防御边界：即使 loss_cfg.requires_old_logprobs=False，_has_ref=True 仍要求旧策略快照。
        pure_cfg = self._make_direct_gkd_cfg()
        self.assertFalse(pure_cfg.requires_old_logprobs)
        self.assertTrue(self._make_stub_actor(pure_cfg, has_ref=True)._needs_old_policy_snapshots())

        # 防御边界：任一依赖 old_logprobs 的开关打开或非 DistillationLossConfig 时必须返回 True。
        required_cases: list[tuple[str, Any]] = [
            (
                "use_policy_gradient",
                DistillationLossConfig(
                    loss_mode="k1",
                    use_policy_gradient=True,
                    task_adv_weight=0.0,
                    use_kl_loss=False,
                    policy_loss_cfg={"loss_type": "vanilla", "cliprange_low": 0.2, "cliprange_high": 0.2},
                ),
            ),
            ("task_adv_weight", self._make_direct_gkd_cfg(task_adv_weight=0.1)),
            ("use_kl_loss", self._make_direct_gkd_cfg(use_kl_loss=True)),
            (
                "rollout_is_threshold",
                self._make_direct_gkd_cfg(rollout_is=RolloutImportanceSampling(rollout_is_threshold=(2.0, 0.5))),
            ),
            (
                "rollout_is_mask_threshold",
                self._make_direct_gkd_cfg(rollout_is=RolloutImportanceSampling(rollout_is_mask_threshold=(2.0, 0.5))),
            ),
            (
                "rollout_is_veto_threshold",
                self._make_direct_gkd_cfg(rollout_is=RolloutImportanceSampling(rollout_is_veto_threshold=(10.0, 0.1))),
            ),
            (
                "grpo_loss_config",
                GRPOLossConfig(
                    policy_loss_cfg={"loss_type": "vanilla", "cliprange_low": 0.2, "cliprange_high": 0.2},
                    use_kl_loss=False,
                ),
            ),
        ]
        for case_name, cfg in required_cases:
            with self.subTest(case=case_name):
                self.assertTrue(cfg.requires_old_logprobs)
                self.assertTrue(self._make_stub_actor(cfg)._needs_old_policy_snapshots())

    def test_actor_worker_fit_skips_old_policy_forward_for_rollout_and_train_teacher(self) -> None:
        # 1) rollout_teacher：真实 TrainBatch -> fit -> _fit_policy_then_sft -> _build_step_input -> build_batches。
        pure_cfg = self._make_direct_gkd_cfg(top_k=4)
        rollout_batch = self._make_direct_gkd_batch(pure_cfg, use_train_teacher=False, pack_max_length=8)
        rollout_actor = self._make_stub_actor(pure_cfg, pack_max_length=8)
        captured_rollout_items: list[Any] = []

        def fake_rollout_update(items: list[Any]) -> dict[str, float]:
            captured_rollout_items.extend(items)
            return {"loss": 0.1}

        with (
            patch.object(
                rollout_actor,
                "_collect_old_policy_snapshots",
                side_effect=AssertionError("_collect_old_policy_snapshots should be skipped"),
            ),
            patch.object(rollout_actor, "_train_update", side_effect=fake_rollout_update),
        ):
            rollout_log = rollout_actor.fit(rollout_batch)

        cast(MagicMock, rollout_actor.engine.forward_only).assert_not_called()
        self.assertNotIn("train_entropy", rollout_log)
        self.assertNotIn("rollout_entropy", rollout_log)
        self.assertEqual(len(captured_rollout_items), 1)
        rollout_ctx = captured_rollout_items[0]["loss_ctx"]["lm"]
        self.assertIsNone(rollout_ctx.loss_kwargs.old_logprobs)
        self.assertIsNotNone(rollout_ctx.loss_kwargs.distillation_loss_weight)
        self.assertIsNotNone(rollout_ctx.loss_kwargs.teacher_logprobs)
        self.assertIsNotNone(rollout_ctx.loss_kwargs.target_token_ids)

        # 2) train_teacher：真实 TrainBatch -> fit -> _stage_teacher_outputs -> _capture_snapshot(old_logprobs=None)
        #    -> _build_step_input -> bind_actor_snapshot -> build_batches。
        train_batch = self._make_direct_gkd_batch(pure_cfg, use_train_teacher=True, pack_max_length=8)
        staged_teacher_logprobs = torch.full((1, 8, 4), -0.75)
        staged_target_ids = torch.arange(4, dtype=torch.long).view(1, 1, 4).expand(1, 8, 4).clone()

        class _StubTrainTeacherManager:
            def compute_teacher_outputs_for_batch(
                self,
                *,
                batch: TrainBatch,
                pack_indices: list[tuple[int, ...]],
                loss_ctx_by_pack: dict[tuple[int, ...], Any],
                build_loss_ctx: Any,
                resolve_refs: Any,
                sp_mesh: Any,
                pack_max_length: int,
            ) -> TrainTeacherTimings:
                for full_pack in iter_cpu_packs(batch, pack_indices, resolve_refs):
                    ctx = build_loss_ctx(full_pack)
                    ctx.loss_kwargs.teacher_logprobs = staged_teacher_logprobs.clone()
                    ctx.loss_kwargs.target_token_ids = staged_target_ids.clone()
                    loss_ctx_by_pack[full_pack.indices] = ctx
                return TrainTeacherTimings()

        train_actor = self._make_stub_actor(
            pure_cfg,
            train_teacher_manager=_StubTrainTeacherManager(),
            pack_max_length=8,
        )
        captured_train_items: list[Any] = []
        captured_snapshots: list[ActorSnapshot] = []
        orig_capture_snapshot = train_actor._capture_snapshot

        def spy_capture_snapshot(ctx: Any, **kwargs: Any) -> ActorSnapshot:
            snap = orig_capture_snapshot(ctx, **kwargs)
            captured_snapshots.append(snap)
            return snap

        def fake_train_update(items: list[Any]) -> dict[str, float]:
            captured_train_items.extend(items)
            return {"loss": 0.2}

        with (
            patch.object(
                train_actor,
                "_collect_old_policy_snapshots",
                side_effect=AssertionError("_collect_old_policy_snapshots should be skipped"),
            ),
            patch.object(train_actor, "_capture_snapshot", side_effect=spy_capture_snapshot),
            patch.object(train_actor, "offload_optimizer"),
            patch.object(train_actor, "offload_model"),
            patch.object(train_actor, "onload_model"),
            patch.object(train_actor, "onload_optimizer"),
            patch("xtuner.v1.rl.trainer.actor_worker.DEVICE_MODULE.empty_cache"),
            patch.object(train_actor, "_train_update", side_effect=fake_train_update),
        ):
            train_log = train_actor.fit(train_batch)

        cast(MagicMock, train_actor.engine.forward_only).assert_not_called()
        self.assertNotIn("train_entropy", train_log)
        self.assertNotIn("rollout_entropy", train_log)
        self.assertIn("teacher_timings", train_log)
        self.assertEqual(len(captured_snapshots), 1)
        self.assertIsNone(captured_snapshots[0].old_logprobs)
        self.assertEqual(len(captured_train_items), 1)
        train_ctx = captured_train_items[0]["loss_ctx"]["lm"]
        self.assertIsNone(train_ctx.loss_kwargs.old_logprobs)
        self.assertIsNotNone(train_ctx.loss_kwargs.distillation_loss_weight)
        torch.testing.assert_close(train_ctx.loss_kwargs.teacher_logprobs, staged_teacher_logprobs)
        torch.testing.assert_close(train_ctx.loss_kwargs.target_token_ids, staged_target_ids)

        # 3) 打开 task_adv_weight 后，ActorWorker.fit() 必须照常调用 _collect_old_policy_snapshots()。
        hybrid_actor = self._make_stub_actor(self._make_direct_gkd_cfg(task_adv_weight=0.1), pack_max_length=8)
        with (
            patch.object(hybrid_actor, "_collect_old_policy_snapshots", return_value={}) as collect_mock,
            patch.object(hybrid_actor, "_stage_ref_logprobs"),
            patch.object(hybrid_actor, "_stage_teacher_outputs", return_value=None),
            patch.object(hybrid_actor, "_fit_policy_then_sft", side_effect=lambda _b, _s, log: log),
        ):
            hybrid_actor.fit(rollout_batch)
        collect_mock.assert_called_once()

    def test_rl_trainer_log_step_omits_unmeasured_entropy_scalars(self) -> None:
        def make_trainer() -> BaseRLTrainer:
            trainer = BaseRLTrainer.__new__(BaseRLTrainer)
            trainer._benchmark_training_samples = 0
            trainer._benchmark_training_tokens = 0
            trainer._total_train_steps = 10
            trainer._display_all_workers_log = False
            trainer._distillation = DistillationTrainerAdapter(None)
            trainer._exp_tracker = MagicMock()
            trainer.logger = MagicMock()
            trainer._compute_benchmark_metrics = MagicMock(return_value=None)  # type: ignore[method-assign]
            trainer._log_mini_batch_metrics = MagicMock()  # type: ignore[method-assign]
            return trainer

        # 当 worker_log_item 省略 train_entropy / rollout_entropy 时，不发布伪造的 0.0 标量。
        trainer_omitted = make_trainer()
        trainer_omitted._log_step(
            train_step=1,
            step_timer_dict={},
            produce_result=ProduceBatchResult(rollout_states=[]),
            train_info={
                "data_info": {"training_samples": 1, "training_tokens": 8},
                "workers_log_item": [{"train_metrics": [], "sft_train_metrics": {}}],
            },
            eval_info={},
        )
        omitted_scalars = cast(MagicMock, trainer_omitted._exp_tracker).add_scalars.call_args.kwargs["tag_scalar_dict"]
        self.assertNotIn("entropy/train", omitted_scalars)
        self.assertNotIn("entropy/rollout", omitted_scalars)

        # 当 worker_log_item 提供 train_entropy / rollout_entropy 时，原样发布。
        trainer_present = make_trainer()
        trainer_present._log_step(
            train_step=2,
            step_timer_dict={},
            produce_result=ProduceBatchResult(rollout_states=[]),
            train_info={
                "data_info": {"training_samples": 1, "training_tokens": 8},
                "workers_log_item": [
                    {
                        "train_entropy": 1.25,
                        "rollout_entropy": 0.75,
                        "train_metrics": [],
                        "sft_train_metrics": {},
                    }
                ],
            },
            eval_info={},
        )
        present_scalars = cast(MagicMock, trainer_present._exp_tracker).add_scalars.call_args.kwargs["tag_scalar_dict"]
        self.assertEqual(present_scalars["entropy/train"], 1.25)
        self.assertEqual(present_scalars["entropy/rollout"], 0.75)

    def test_direct_gkd_loss_and_grad_identical_without_old_logprobs(self) -> None:
        # 同一份输入在 old_logprobs=None 与传入真实 old_logprobs 下，eager 与 chunk 模式
        # 的 loss、参数梯度及蒸馏指标完全一致，且不发布伪造的 policy ratio 指标。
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
                        loss_mode=loss_mode,
                        top_k=top_k,
                        mode=mode,
                        chunk_size=chunk_size,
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
                        loss, (logits, extra_info) = ctx.forward(hidden, weight, None)
                        if logits is not None:
                            logits.retain_grad()
                        loss.backward()
                        finalized = loss_cfg.finalize_metrics(cast(Any, extra_info).get(), "cpu")
                        logits_grad = None
                        if logits is not None:
                            assert logits.grad is not None
                            logits_grad = logits.grad.detach()
                        assert hidden.grad is not None and weight.grad is not None
                        return loss.detach(), logits_grad, hidden.grad.detach(), weight.grad.detach(), finalized

                    loss_none, logits_grad_none, hidden_grad_none, weight_grad_none, metrics_none = run_once(None)
                    loss_real, logits_grad_real, hidden_grad_real, weight_grad_real, metrics_real = run_once(
                        real_old_logprobs
                    )

                    self.assertTrue(torch.equal(loss_none, loss_real))
                    if mode == "eager":
                        assert logits_grad_none is not None and logits_grad_real is not None
                        self.assertTrue(torch.equal(logits_grad_none, logits_grad_real))
                    self.assertTrue(torch.equal(hidden_grad_none, hidden_grad_real))
                    self.assertTrue(torch.equal(weight_grad_none, weight_grad_real))

                    self.assertNotIn("reduced_train_policy_valid_count", metrics_none)
                    self.assertNotIn("max_ratio", metrics_none)
                    self.assertIn("max_ratio", metrics_real)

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

        # 防御检查：需要 old_logprobs 时，build_batches 仍对 old_logprobs=None 报错。
        hybrid_cfg = self._make_direct_gkd_cfg(task_adv_weight=0.1, top_k=top_k)
        hybrid_ctx = hybrid_cfg.build(
            data={
                "shifted_labels": shifted_labels,
                "advantages": advantages,
                "old_logprobs": None,
                "teacher_logprobs": teacher_logprobs,
                "target_token_ids": target_token_ids,
            },
            device="cpu",
        )
        assert hybrid_ctx is not None
        with self.assertRaisesRegex(AssertionError, "old_logprobs can not be None"):
            DistillationLossContext.build_batches([hybrid_ctx])


if __name__ == "__main__":
    unittest.main()
