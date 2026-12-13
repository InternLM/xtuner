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
- TestTrainTeacherManagerLifecycle: manager delegation of Teacher construction to the pool.
  - test_disk_teacher_is_not_built_during_manager_init
  - test_cpu_teacher_is_built_once_during_manager_init
  - test_offload_to_disk_rejects_unknown_teacher
- TestModelResidencyPool: pure residency, prefetch, GC, process-group ownership, timings and FP8 cache.
  - test_disk_models_are_released_after_each_callback
  - test_disk_model_is_released_when_callback_raises
  - test_gpu_resident_model_stays_on_device_across_with_model
  - test_unconsumed_prefetch_releases_process_groups_and_stops_worker
  - test_prefetch_different_index_while_pending_fails_fast
  - test_with_model_prefetch_next_runs_after_onload_and_outside_compute
  - test_with_model_accepts_omitted_timings
  - test_duplicate_entry_names_are_rejected
  - test_prefetch_result_is_consumed_by_model_factory
  - test_prefetch_failure_is_cleaned_up
  - test_prefetch_is_noop_for_cpu_and_disabled_entries
  - test_disk_build_releases_only_its_own_process_groups
  - test_prefetch_folds_materialize_process_groups_into_ownership
  - test_prefetch_fallback_releases_process_groups_and_loads_directly
  - test_offload_all_to_cpu_and_release_all
  - test_lifecycle_timings_are_recorded_for_every_teacher
  - test_fp8_scales_are_cached_and_reattached_across_onloads
  - test_fp8_scale_onload_recomputes_on_mismatched_weights
  - test_fp8_precompute_skipped_when_scale_cache_exists
- TestCollectTargets: Teacher grouping, chunked forwards and compact targets written
  into TrainBatch (sampled/top-k, SP gather, dummy packs, lazy visual refs).
  - test_collect_targets_writes_compact_targets_for_sampled_and_topk
  - test_collect_targets_gathers_sp_shards_and_trims_padding
  - test_collect_targets_runs_dummy_pack_for_zero_hit_rank
  - test_collect_targets_resolves_visuals_lazily_per_chunk
  - test_collect_targets_device_conflicts_fail_fast
  - test_devices_match_handles_cuda_current_device_alias
  - test_collect_targets_skips_all_when_no_rank_hits_any_teacher
  - test_collect_targets_sp_gathers_odd_length_topk_with_3d_batch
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
"""

import gc
import tempfile
import threading
import unittest
import weakref
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock, call, patch

import httpx
import torch

from recipe.on_policy_distillation.build_teacher_server_commands import (
    build_teacher_launch_server_commands,
)
from xtuner.v1.config import FSDPConfig
from xtuner.v1.data_proto.rl_data import RolloutState, SampleParams, Status
from xtuner.v1.model import Qwen3Dense4BConfig
from xtuner.v1.model.compose.base import BaseComposeModel
from xtuner.v1.model.compose.qwen3_vl import Qwen3VLDense4BConfig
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
from xtuner.v1.rl.loss import DistillationLossConfig, DistillationLossKwargs
from xtuner.v1.rl.model_utils import ModelResidencyPool, ResidencyEntry
from xtuner.v1.rl.trainer.pack import RankPlan
from xtuner.v1.rl.trainer.train_batch import PackSpec, TrainBatch
from xtuner.v1.train.rl_trainer import BaseRLTrainer, BaseRLTrainerConfig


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

    def test_offload_to_disk_rejects_unknown_teacher(self) -> None:
        # 行为:按名称卸载未知 Teacher 时 fail-fast。
        manager = TrainTeacherManager(self._make_config(residency="disk"), chunk_size=None)
        with self.assertRaisesRegex(KeyError, "Unknown training Teacher"):
            manager.offload_to_disk("missing")


class TestModelResidencyPool(unittest.TestCase):
    """驻留池的 onload/offload、预取、GC、进程组所有权、计时与 FP8 缓存行为。"""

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

    def test_unconsumed_prefetch_releases_process_groups_and_stops_worker(self) -> None:
        # 行为:未被消费的预取在 finish_prefetch 中释放进程组并关闭线程池,
        # 再次 release_all 幂等且无线程残留。
        shell = MagicMock()
        group = object()
        pool = ModelResidencyPool([_make_residency_entry()], device="cpu")

        def prefetch_threads() -> list[threading.Thread]:
            return [thread for thread in threading.enumerate() if thread.name.startswith("model-residency-prefetch")]

        threads_before = len(prefetch_threads())
        with (
            patch("xtuner.v1.rl.model_utils.build_frozen_model_shell", return_value=shell),
            patch("xtuner.v1.rl.model_utils.prepare_frozen_model", return_value=(shell, object())),
            patch("xtuner.v1.rl.model_utils._snapshot_process_groups", side_effect=[(), (group,)]),
            patch("xtuner.v1.rl.model_utils._destroy_process_groups") as destroy,
        ):
            pool.prefetch(0)
            pool.finish_prefetch()
            destroy.assert_called_once_with([group])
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

    def test_disk_build_releases_only_its_own_process_groups(self) -> None:
        # 行为:disk 构建时新建的进程组在模型释放时按创建顺序销毁,既有进程组不受影响。
        existing_group = object()
        teacher_group = object()
        pool = ModelResidencyPool(
            [_make_residency_entry()],
            device="cpu",
            enable_prefetch=False,
            model_factory=lambda entry, device, prepared: _FakeResidentModel(),
        )

        with (
            patch(
                "xtuner.v1.rl.model_utils._snapshot_process_groups",
                side_effect=[(existing_group,), (existing_group, teacher_group)],
            ),
            patch("xtuner.v1.rl.model_utils._destroy_process_groups") as destroy,
        ):
            pool.with_model(0, lambda teacher: None, TrainTeacherTimings())

        destroy.assert_called_once_with([teacher_group])

    def test_prefetch_folds_materialize_process_groups_into_ownership(self) -> None:
        # 行为:shell 与 materialize 创建的进程组并入同一 entry 所有权,回调期间不释放,
        # 模型 drop 时按创建顺序统一释放。
        shell_group = object()
        fp8_group = object()
        shell = MagicMock()
        pool = ModelResidencyPool([_make_residency_entry()], device="cpu")

        with (
            patch("xtuner.v1.rl.model_utils.build_frozen_model_shell", return_value=shell),
            patch("xtuner.v1.rl.model_utils.prepare_frozen_model", return_value=(shell, object())),
            patch(
                "xtuner.v1.rl.model_utils.materialize_frozen_model",
                return_value=_FakeResidentModel(),
            ) as materialize,
            patch(
                "xtuner.v1.rl.model_utils._snapshot_process_groups",
                side_effect=[(), (shell_group,), (shell_group,), (shell_group, fp8_group)],
            ),
            patch("xtuner.v1.rl.model_utils._destroy_process_groups") as destroy,
        ):
            pool.prefetch(0)
            destroyed_during_forward: list[Any] = []
            pool.with_model(
                0,
                lambda teacher: destroyed_during_forward.extend(destroy.call_args_list),
                TrainTeacherTimings(),
            )
            pool.finish_prefetch()

        self.assertEqual(destroyed_during_forward, [])
        materialize.assert_called_once()
        destroy.assert_called_once_with([shell_group, fp8_group])

    def test_prefetch_fallback_releases_process_groups_and_loads_directly(self) -> None:
        # 行为:CPU materialization 不可用时释放预取期间创建的进程组,回退为同步构建。
        shell_group = object()
        fp8_group = object()
        shell = MagicMock()
        direct_model = _FakeResidentModel()
        pool = ModelResidencyPool([_make_residency_entry()], device="cpu")

        with (
            patch("xtuner.v1.rl.model_utils.build_frozen_model_shell", return_value=shell),
            patch("xtuner.v1.rl.model_utils.prepare_frozen_model", return_value=(shell, object())),
            patch(
                "xtuner.v1.rl.model_utils.materialize_frozen_model",
                side_effect=NotImplementedError("CPU materialization is not supported"),
            ),
            patch("xtuner.v1.rl.model_utils.build_frozen_model", return_value=direct_model),
            patch(
                "xtuner.v1.rl.model_utils._snapshot_process_groups",
                side_effect=[(), (shell_group,), (shell_group,), (shell_group, fp8_group), (), ()],
            ),
            patch("xtuner.v1.rl.model_utils._destroy_process_groups") as destroy,
        ):
            pool.prefetch(0)
            seen: list[Any] = []
            pool.with_model(0, seen.append, TrainTeacherTimings())
            pool.finish_prefetch()

        self.assertEqual(seen, [direct_model])
        self.assertEqual(destroy.call_args_list, [call([shell_group, fp8_group]), call([])])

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
        # 行为:onload/compute/offload 计时按 Teacher 名分桶并汇总。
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
            patch("xtuner.v1.rl.model_utils._snapshot_process_groups", return_value=()),
            patch("xtuner.v1.rl.model_utils._destroy_process_groups"),
        ):
            prefetch_pool.with_model(0, lambda model: None, TrainTeacherTimings())

            with patch("xtuner.v1.rl.model_utils.materialize_frozen_model", return_value=teacher) as materialize:
                prefetch_pool.prefetch(0)
                prefetch_pool.with_model(0, lambda model: None, TrainTeacherTimings())
                prefetch_pool.finish_prefetch()

        self.assertFalse(materialize.call_args.kwargs["precompute_fp8_scales"])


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
        teachers_by_path = {f"/m/{index}": teacher for index, teacher in enumerate(teachers)}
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
        states = [self._state(1, prompt=[10, 11], response=[20, 21, 22], data_source="src0")]
        # pack_max_length=5 keeps the pack odd, so SP=2 pads it to 6 and gather must trim back to 5.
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
                    require_teacher_targets=True,
                    device="cpu",
                ),
            )
        )
        # Sample ids [10, 11, 20, 21, 22] -> rank-0 shard [10, 11, 20], rank-1 shard +100.
        # Gathered/trimmed row: [20, 21, 30, 120, 121]; supervised positions 1..3 pick rank-1's first token too.
        expected_logprobs = torch.tensor([[0.0, 21.0, 30.0, 120.0, 0.0]])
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
            model_cfgs=[Qwen3Dense4BConfig(), Qwen3Dense4BConfig(), Qwen3Dense4BConfig()],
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
            [Qwen3Dense4BConfig()] * 3,
            [make_teacher(0), make_teacher(1), make_teacher(2)],
            data_source_teacher_map=data_source_teacher_map,
        )

        with patch.object(manager, "_global_max_count", side_effect=[1, 0, 1]):
            manager.collect_targets(batch, device="cpu")

        self.assertEqual(called, [0, 2])
        self.assertEqual(len(dummy_seen), 1)
        dummy = dummy_seen[0]
        self.assertEqual(dummy.input_ids.shape, (1, 2048))
        self.assertEqual(dummy.cu_seq_lens_q.tolist(), [0, 1024, 2048])
        self.assertTrue(dummy.input_ids.eq(0).all())

        (pack,) = list(
            batch.iter_packs(
                [(0,)],
                PackSpec(need_visual=False, need_routed_experts=False, require_teacher_targets=True, device="cpu"),
            )
        )
        # Only teacher_2's values are written: sample ids [10, 11, 20] + 30, supervised at position 1..2.
        self.assertEqual(pack.loss_fields["teacher_logprobs"][0, 1:3].tolist(), [41.0, 50.0])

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
        with patch.object(ray, "get", side_effect=fake_ray_get):
            raw = batch.materialize((0, 1)).full_data["seq_ctx"]
            self.assertEqual(raw.pixel_values, [px_ref_1])
            self.assertEqual(raw.rollout_routed_experts[:2], [exp_ref_0, exp_ref_1])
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
        states = [self._state(1, prompt=[10, 11], response=[20, 21, 22], data_source="src0")]
        # pack_max_length=5 keeps the pack odd; SP=2 pads it to 6 and gather must trim back to 5.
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
                    require_teacher_targets=True,
                    device="cpu",
                ),
            )
        )
        dense_lp = pack.loss_fields["teacher_logprobs"]
        dense_ids = pack.loss_fields["target_token_ids"]
        # The fake split returns rank-0's local ids [10, 11, 20]; the fake gather appends
        # local + 100 -> [10, 11, 20, 110, 111], then gather_sequence trims the SP padding to 5.
        expected_lp = torch.zeros((1, 5, 2))
        expected_ids = torch.zeros((1, 5, 2), dtype=torch.long)
        for position, value in ((1, 11.0), (2, 20.0), (3, 110.0)):
            expected_lp[0, position] = torch.tensor([value, value + 0.5])
        for position, value in ((1, 11), (2, 20), (3, 110)):
            expected_ids[0, position] = torch.tensor([value, value + 100])
        torch.testing.assert_close(dense_lp, expected_lp)
        torch.testing.assert_close(dense_ids, expected_ids)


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
