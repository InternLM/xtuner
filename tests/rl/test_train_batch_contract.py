"""Canonical field validation, staleness metadata, reusable packing layouts and PackSpec materialization.

Covered behavior:
- TestPackSpecMaterialization
    - test_from_model_cfg_covers_only_llm_forward: only_llm_forward / 纯文本 / 测试桩的 need_visual 与 position_layout
    - test_only_llm_forward_pack_strips_visual_payloads: 无视觉模型不解析像素/模态标记
    - test_empty_schedule_pack_materializes_chunked_padding: 空调度 pack () 满长分块物化
    - test_dummy_pack_matches_position_layout_and_chunking: dummy pack 1024 分块与 2D/3D 布局，且不注入模态标记
    - test_mixed_multimodal_and_text_pack_keeps_zero_modality_ids: 混合 pack 纯文本补 0
    - test_require_teacher_targets_fails_fast: 仅有 teacher_indices 而无实际目标时报错
    - test_empty_pack_optional_loss_keys_follow_batch: 空 pack 可选字段严格跟随 batch 启用状态
    - test_2d_spec_rebuilds_3d_real_packs_and_dummy: 2D 角色的真实 pack 与 dummy pack 均降为 2D 位置
    - test_empty_pack_carries_zero_trial_grad_tokens_for_sample_reduction: loss_keys=() 只产 shifted_labels，显式/None 且有 trial_supervised_tokens 才产 trial_grad_tokens
    - test_default_empty_loss_keys_skips_extra_loss_fields_for_critic: 默认 loss_keys=() 不合成 rollout_logprobs/trial_grad_tokens/Teacher 字段
    - test_sp_routed_experts_empty_and_real_pack_contract: SP>1 下真实与空调度 pack 的路由表行数等于本地宽度且无半切分标志
"""

import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import numpy as np
import ray
import torch

from xtuner.v1.data_proto import sequence_context as sequence_context_module
from xtuner.v1.data_proto.rl_data import RolloutState, Status, validate_rollout_group, validate_train_group
from xtuner.v1.data_proto.sequence_context import SequenceContext
from xtuner.v1.model.compose.qwen3_vl import Qwen3VLDense4BConfig
from xtuner.v1.model.dense.qwen3 import Qwen3Dense0P6BConfig
from xtuner.v1.module.rope import RopeParametersConfig
from xtuner.v1.rl.agent_loop_manager.produce_utils import ProduceBatchResult, _TaskRunner, take_train_batch
from xtuner.v1.rl.agent_loop_manager.producer import ProduceProgress
from xtuner.v1.rl.distillation.trainer_adapter import DistillationTrainerAdapter
from xtuner.v1.rl.replay_buffer import SyncReplayBufferConfig
from xtuner.v1.rl.trainer.controller import TrainingController
from xtuner.v1.rl.trainer.pack import RankPlan
from xtuner.v1.rl.trainer.train_batch import PackSpec, TrainBatch
from xtuner.v1.train.rl_trainer import BaseRLTrainer


def canonical_state(uid=1):
    state = RolloutState(
        rollout_id=uid,
        group_id=uid,
        message=[{"role": "user", "content": "prompt"}],
        prompt_ids=[10, 11],
        response_ids=[20, 21, 22, 23],
        input_ids=[10, 11, 20, 21, 22, 23],
        labels=[-100, -100, 20, -100, 22, 23],
        response="answer",
        status=Status.COMPLETED,
        reward={"score": 1.0},
    )
    state.response_model_steps = [1] * 4
    state.set_training_fields(input_ids=state.input_ids, labels=state.labels, logprobs=state.logprobs)
    return state


class TestTrainFields(unittest.TestCase):
    def admit(self, group):
        return validate_rollout_group(group, task_name="math")

    def test_optional_logprobs(self):
        state = canonical_state()
        validate_train_group([state], task_name="math")
        state.logprobs = [0.0] * 6
        state.set_training_fields(input_ids=state.input_ids, labels=state.labels, logprobs=state.logprobs)
        validate_train_group([state], task_name="math")

    def test_invalid_training_fields_include_context(self):
        for field, value in (
            ("input_ids", None),
            ("input_ids", [1]),
            ("labels", None),
            ("labels", [1]),
            ("logprobs", [0.0]),
        ):
            with self.subTest(field=field):
                state = canonical_state()
                setattr(state, field, value)
                self.admit([state])
                with self.assertRaisesRegex(ValueError, f"task='math'.*rollout_id=1.*{field}"):
                    validate_train_group([state], task_name="math")

    def test_public_validation_does_not_fill_versions(self):
        state = canonical_state()
        state.response_model_steps = [0]
        self.assertIsNone(self.admit([state]))
        self.assertEqual(state.response_model_steps, [0])

    def test_training_validation_does_not_infer_missing_historical_versions(self):
        state = canonical_state()
        state.response_model_steps = [0]
        with self.assertRaisesRegex(ValueError, "response_model_steps length"):
            validate_train_group([state], task_name="math")
        self.assertEqual(state.response_model_steps, [0])

    def test_eval_and_partial_results_need_no_train_payload(self):
        for status in (Status.COMPLETED, Status.ABORTED, Status.EXPIRED):
            with self.subTest(status=status):
                state = RolloutState(message=[], status=status, response_ids=[1])
                self.admit([state])
                self.assertIsNone(state.input_ids)
                self.assertIsNone(state.response_model_steps)

    def test_producer_rejects_inactive_result_without_mutating_it(self):
        for status in (Status.INIT, Status.ARCHIVED):
            state = RolloutState(message=[], status=status, response_ids=[1])
            with self.assertRaisesRegex(ValueError, "invalid generated status"):
                self.admit([state])
            self.assertEqual(state.status, status)
            self.assertIsNone(state.response_model_steps)

    def test_training_validation_rejects_missing_or_stale_metadata(self):
        for key, invalid in (
            ("prompt_length", -1),
            ("response_length", 100),
            ("supervised_tokens", 100),
            ("position_layout", "mrope_3d"),
            ("has_rollout_logprobs", True),
            ("has_routed_experts", True),
        ):
            for missing in (False, True):
                with self.subTest(key=key, missing=missing):
                    state = canonical_state()
                    if missing:
                        state.train_meta = None
                    else:
                        assert state.train_meta is not None
                        state.train_meta = replace(state.train_meta, **{key: invalid})
                    self.admit([state])
                    with self.assertRaisesRegex(
                        ValueError, "must be present|prompt_length|Response suffix|inconsistent"
                    ):
                        validate_train_group([state], task_name="math")

    def test_training_validation_rejects_stale_token_count(self):
        state = canonical_state()
        state.num_tokens += 1
        with self.assertRaisesRegex(ValueError, "inconsistent"):
            validate_train_group([state], task_name="math")

    def test_public_validation_rejects_versions_longer_than_response(self):
        state = canonical_state()
        state.response_model_steps = [1] * 5
        with self.assertRaisesRegex(ValueError, "response_model_steps length=5.*response_ids=4"):
            self.admit([state])
        self.assertEqual(state.response_model_steps, [1] * 5)


class _FakeSPMesh:
    """Single-process stand-in for one rank of a one-dimension SP device mesh."""

    def __init__(self, size: int, rank: int) -> None:
        self._size = size
        self._rank = rank

    def size(self) -> int:
        return self._size

    def get_local_rank(self) -> int:
        return self._rank


def _fake_split_for_sequence_parallel(input, dim, sp_mesh, split_size=None):
    """Replica of ``data_proto.utils.split_for_sequence_parallel`` without a process group."""
    sp_size = sp_mesh.size()
    if sp_size == 1:
        return input
    rank = sp_mesh.get_local_rank()
    if split_size is None:
        split_size = (input.size(dim) + sp_size - 1) // sp_size
    start = min(rank * split_size, input.size(dim))
    return input.narrow(dim, start, min(split_size, input.size(dim) - start)).clone()


class TestTrainBatchContract(unittest.IsolatedAsyncioTestCase):
    async def take(self, buffer, threshold):
        runner = _TaskRunner(
            task_name="math",
            agent_loop=MagicMock(),
            sampler=MagicMock(),
            produce_strategy=SimpleNamespace(token_stale_threshold=threshold),
        )
        result = await take_train_batch(
            task_runners=[runner],
            replay_buffer=buffer,
            logger=MagicMock(),
            manager_name="test",
            task_batch_sizes={"math": 1},
            progress=ProduceProgress.build(task_names=["math"], target_samples={"math": 1}),
            current_train_step=2,
        )

        trainer = SimpleNamespace(logger=MagicMock())
        await BaseRLTrainer._prepare_train_batch(trainer, result.rollout_states, 2, result)
        return result

    async def test_staleness_refreshes_only_supervision_count_idempotently(self):
        buffer = SyncReplayBufferConfig().build()
        state = canonical_state()
        # Two fresh supervised tokens, one stale token, and one existing semantic hole.
        state.response_model_steps = [0, 0, 2, 2]
        old_meta = state.train_meta
        old_length = state.num_tokens
        for _ in range(2):
            await buffer.put([state], "math")
            result = await self.take(buffer, 1)
            state = result.rollout_states[0][0]
            self.assertEqual(state.labels, [-100, -100, -100, -100, 22, 23])
            assert state.train_meta is not None and old_meta is not None
            self.assertEqual(state.train_meta.supervised_tokens, 2)
            self.assertEqual(state.num_tokens, old_length)
            self.assertEqual(replace(state.train_meta, supervised_tokens=old_meta.supervised_tokens), old_meta)
            self.assertEqual(state.extra_fields, {})

    async def test_training_boundary_discards_entire_invalid_group(self):
        bad, sibling, good = canonical_state(1), canonical_state(2), canonical_state(3)
        bad.labels = [20]
        invalid_group = [bad, sibling]
        trainer = SimpleNamespace(logger=MagicMock())
        batch = [invalid_group, [good]]
        with patch("xtuner.v1.train.rl_trainer.release_and_discard_rollout_groups", new=AsyncMock()) as release:
            dropped = await BaseRLTrainer._prepare_train_batch(trainer, batch, 2)
        self.assertEqual(dropped, (1, 2))
        self.assertEqual(batch, [[good]])
        release.assert_awaited_once_with([invalid_group])
        trainer.logger.warning.assert_called_once()

    async def test_all_invalid_groups_are_released_before_empty_batch_error(self):
        state = canonical_state()
        state.num_tokens += 1
        trainer = SimpleNamespace(logger=MagicMock())
        batch = [[state]]
        with patch("xtuner.v1.train.rl_trainer.release_and_discard_rollout_groups", new=AsyncMock()) as release:
            with self.assertRaisesRegex(ValueError, "No valid training data"):
                await BaseRLTrainer._prepare_train_batch(trainer, batch, 2)
        release.assert_awaited_once()
        self.assertEqual(batch, [])

    async def test_training_check_preserves_existing_label_masks(self):
        state = canonical_state()
        state.task_name = "math"
        state.response_model_steps = [0, 0, 2, 2]
        state.labels = [-100, -100, -100, -100, 22, 23]
        state.set_training_fields(input_ids=state.input_ids, labels=state.labels, logprobs=state.logprobs)
        trainer = SimpleNamespace(logger=MagicMock())
        batch = [[state]]
        await BaseRLTrainer._prepare_train_batch(trainer, batch, 2)
        self.assertEqual(state.labels, [-100, -100, -100, -100, 22, 23])
        assert state.train_meta is not None
        self.assertEqual(state.train_meta.supervised_tokens, 2)

    async def test_invalid_groups_removed_from_task_results(self):
        bad, good = canonical_state(1), canonical_state(2)
        bad.labels = None
        result = ProduceBatchResult(
            rollout_states=[[bad], [good]],
            task_results={"math": ProduceBatchResult(rollout_states=[[bad], [good]])},
        )
        trainer = SimpleNamespace(logger=MagicMock())
        with patch("xtuner.v1.train.rl_trainer.release_and_discard_rollout_groups", new=AsyncMock()):
            await BaseRLTrainer._prepare_train_batch(trainer, result.rollout_states, 2, result)
        self.assertEqual(result.rollout_states, [[good]])
        self.assertEqual(result.task_results["math"].rollout_states, [[good]])

    async def test_shared_batch_retrieval_does_not_require_or_mutate_train_fields(self):
        buffer = SyncReplayBufferConfig().build()
        state = RolloutState(message=[], status=Status.COMPLETED, response_ids=[1])
        await buffer.put([state], "math", model_step=0)
        runner = _TaskRunner(
            task_name="math",
            agent_loop=MagicMock(),
            sampler=MagicMock(),
            produce_strategy=SimpleNamespace(token_stale_threshold=1),
        )
        result = await take_train_batch(
            task_runners=[runner],
            replay_buffer=buffer,
            logger=MagicMock(),
            manager_name="eval",
            task_batch_sizes={"math": 1},
            progress=ProduceProgress.build(task_names=["math"], target_samples={"math": 1}),
            current_train_step=2,
        )
        self.assertEqual(result.rollout_states, [[state]])
        self.assertIsNone(state.labels)
        self.assertEqual(state.extra_fields, {})

    async def test_replay_fills_partial_versions_before_validation(self):
        buffer = SyncReplayBufferConfig().build()
        state = canonical_state()
        state.response_model_steps = [0]
        await buffer.put([state], "math", model_step=2, current_train_step=2)
        self.assertEqual(state.response_model_steps, [0, 2, 2, 2])
        result = await self.take(buffer, None)
        self.assertEqual(result.rollout_states[0][0].response_model_steps, [0, 2, 2, 2])

    async def test_bad_versions_are_discarded_at_training_boundary(self):
        buffer = SyncReplayBufferConfig().build()
        state = canonical_state()
        state.response_model_steps = [2] * 5
        await buffer.put([state], "math", model_step=2, current_train_step=2)
        self.assertEqual(len(buffer), 1)
        with self.assertRaisesRegex(ValueError, "No valid training data"):
            await self.take(buffer, None)
        self.assertEqual(len(buffer), 0)


class TestBatchLifecycle(unittest.TestCase):
    @staticmethod
    def _batch_attr():
        return {
            "rollout_idx": 0,
            "use_3d_position_ids": False,
            "pack_loss_keys": [],
            "has_routed_experts": False,
        }

    def test_loaded_batch_maps_states_per_rank_and_releases(self):
        from xtuner.v1.rl.trainer.pack import PackPlan, RankPlan

        workers = [SimpleNamespace(), SimpleNamespace()]
        calls = {"load": [], "release": 0}
        for worker in workers:
            worker.load_train_batch = SimpleNamespace(
                remote=lambda refs, rank, attr: calls["load"].append((refs, rank))
            )

        def release():
            calls["release"] += 1

        for worker in workers:
            worker.release_train_batch = SimpleNamespace(remote=release)

        controller = TrainingController.__new__(TrainingController)
        controller.workers = workers
        controller.logger = MagicMock()
        states = [object(), object(), object()]
        plan = PackPlan(
            ranks=(
                RankPlan(global_indices=(2, 0), steps=(((0, 1),),)),
                RankPlan(global_indices=(1,), steps=(((0,),),)),
            ),
            metrics={},
        )

        with (
            patch("xtuner.v1.rl.trainer.controller.ray.put", side_effect=lambda value: ("put", value)),
            patch("xtuner.v1.rl.trainer.controller.ray.get", side_effect=lambda value, timeout=None: value),
        ):
            with controller._loaded_batch(states, plan, self._batch_attr(), data_replicate_size=1):
                pass

        self.assertEqual(calls["release"], 2)
        self.assertEqual([rank.global_indices for _, rank in calls["load"]], [(2, 0), (1,)])
        self.assertEqual(calls["load"][0][0], [("put", [states[2], states[0]])])

    def test_loaded_batch_releases_on_failure(self):
        from xtuner.v1.rl.trainer.pack import PackPlan, RankPlan

        worker = SimpleNamespace()
        released = []
        worker.load_train_batch = SimpleNamespace(remote=lambda *args: None)
        worker.release_train_batch = SimpleNamespace(remote=lambda: released.append(True))
        controller = TrainingController.__new__(TrainingController)
        controller.workers = [worker]
        controller.logger = MagicMock()
        plan = PackPlan(ranks=(RankPlan(global_indices=(0,), steps=(((0,),),)),), metrics={})

        with (
            patch("xtuner.v1.rl.trainer.controller.ray.put", side_effect=lambda value: value),
            patch("xtuner.v1.rl.trainer.controller.ray.get", side_effect=lambda value, timeout=None: value),
            self.assertRaises(RuntimeError),
        ):
            with controller._loaded_batch([object()], plan, self._batch_attr(), data_replicate_size=1):
                raise RuntimeError("boom")

        self.assertEqual(released, [True])

    def test_release_train_batch_resources_skips_trace_owned_routed_refs(self):
        from unittest.mock import patch as mock_patch

        import ray

        from xtuner.v1.train.rl_trainer import BaseRLTrainer

        trainer = BaseRLTrainer.__new__(BaseRLTrainer)
        trainer.logger = MagicMock()
        trace_ref = ray.ObjectRef(b"a" * 28)
        plain_ref = ray.ObjectRef(b"b" * 28)
        pixel_ref = ray.ObjectRef(b"c" * 28)
        video_ref = ray.ObjectRef(b"d" * 28)
        traced = canonical_state(1)
        traced.session_id = 7
        traced.routed_experts = trace_ref
        plain = canonical_state(2)
        plain.routed_experts = [plain_ref]
        plain.mm_info = {"pixel_values": pixel_ref, "pixel_values_videos": video_ref}

        with (
            mock_patch.object(BaseRLTrainer, "_release_trace_sessions", return_value={"7"}),
            mock_patch("xtuner.v1.train.rl_trainer.free_object_refs") as free_refs,
        ):
            trainer._release_train_batch_resources([[traced], [plain]])

        freed = free_refs.call_args.args[0]
        self.assertIn(plain_ref, freed)
        self.assertIn(pixel_ref, freed)
        self.assertIn(video_ref, freed)
        self.assertNotIn(trace_ref, freed)


class TestPackSpecMaterialization(unittest.TestCase):
    """PackSpec 声明与 TrainBatch 成品物化契约：空调度 pack、分块 dummy、视觉裁剪与模态补齐。"""

    @staticmethod
    def _state(
        *,
        uid: int = 1,
        prompt: tuple[int, ...] = (10, 11),
        response: tuple[int, ...] = (20, 21, 22),
        mm_info: dict | None = None,
        logprobs: list[float] | None = None,
    ) -> RolloutState:
        state = RolloutState(
            rollout_id=uid,
            group_id=1,
            message=[],
            prompt_ids=list(prompt),
            response_ids=list(response),
            status=Status.COMPLETED,
            mm_info=mm_info,
        )
        if logprobs is not None:
            logprobs = [0.0] * len(prompt) + logprobs
        state.set_training_fields(
            input_ids=list(prompt) + list(response),
            labels=[-100] * len(prompt) + list(response),
            logprobs=logprobs,
        )
        return state

    def _batch(
        self,
        states: list[RolloutState],
        *,
        pack_max_length: int,
        use_3d: bool = False,
        model_cfg: SimpleNamespace | None = None,
        pack_loss_keys: tuple[str, ...] = (),
        has_routed_experts: bool = False,
    ) -> TrainBatch:
        return TrainBatch(
            states,
            RankPlan(global_indices=tuple(range(len(states))), steps=((tuple(range(len(states))),),)),
            {
                "rollout_idx": 0,
                "use_3d_position_ids": use_3d,
                "pack_loss_keys": list(pack_loss_keys),
                "has_routed_experts": has_routed_experts,
            },
            DistillationTrainerAdapter(None),
            pack_max_length=pack_max_length,
            model_cfg=model_cfg or SimpleNamespace(n_routed_experts=0),  # type: ignore[arg-type]
            teacher_loss_keys=[],
            distillation_config=None,
        )

    def test_from_model_cfg_covers_only_llm_forward(self):
        # 行为：只接受真实 Pydantic config；组合模型按 only_llm_forward 推导 need_visual，
        # 非视觉 consumer 统一收敛 2d，非法类型直接 TypeError。
        composed = Qwen3VLDense4BConfig()
        only_llm = Qwen3VLDense4BConfig(only_llm_forward=True)

        self.assertTrue(PackSpec.from_model_cfg(composed).need_visual)
        self.assertFalse(PackSpec.from_model_cfg(only_llm).need_visual)
        self.assertEqual(PackSpec.from_model_cfg(only_llm, position_layout="mrope_3d").position_layout, "2d")
        plain_text = PackSpec.from_model_cfg(Qwen3Dense0P6BConfig(), position_layout="mrope_3d")
        self.assertFalse(plain_text.need_visual)
        self.assertEqual(plain_text.position_layout, "2d")
        # 纯文本 config 即使带 mrope_section 也不跑视觉，布局统一收敛 2d。
        mrope_text = PackSpec.from_model_cfg(
            Qwen3Dense0P6BConfig(rope_parameters_cfg=RopeParametersConfig(mrope_section=[4, 3, 3])),
            position_layout="mrope_3d",
        )
        self.assertEqual(mrope_text.position_layout, "2d")
        for invalid in (SimpleNamespace(), None, MagicMock()):
            with self.assertRaisesRegex(TypeError, "from_model_cfg expects"):
                PackSpec.from_model_cfg(invalid)  # type: ignore[arg-type]

    def test_only_llm_forward_pack_strips_visual_payloads(self):
        # 行为：need_visual=False 的 pack 不解析像素并清空模态标记，避免 only_llm_forward 模型断言。
        pixels = torch.ones(2, 3)
        state = self._state(mm_info={"pixel_values": pixels, "mm_token_type_ids": np.array([[0, 1]])})
        batch = self._batch([state], pack_max_length=6)
        composed_only_llm = Qwen3VLDense4BConfig(only_llm_forward=True)
        stripped = next(
            batch.iter_packs(
                [(0,)],
                PackSpec.from_model_cfg(composed_only_llm, device="cpu"),
            )
        )

        self.assertIsNone(stripped.seq_ctx.pixel_values)
        self.assertIsNone(stripped.seq_ctx.mm_token_type_ids)

        visual = next(
            batch.iter_packs(
                [(0,)],
                PackSpec.from_model_cfg(Qwen3VLDense4BConfig(), device="cpu"),
            )
        )
        torch.testing.assert_close(visual.seq_ctx.pixel_values, pixels)
        # Prompt-only modality flags are extended with text/padding zeros.
        self.assertEqual(visual.seq_ctx.mm_token_type_ids.tolist(), [[0, 1, 0, 0, 0, 0]])

    def test_empty_schedule_pack_materializes_chunked_padding(self):
        # 行为：RLDataPacker 的空调度 pack () 物化为满长、1024 分块的全 padding pack。
        batch = self._batch([self._state()], pack_max_length=2048)
        spec = PackSpec(need_visual=False, need_routed_experts=False, loss_keys=("advantages",), device="cpu")

        (pack,) = list(batch.iter_packs([()], spec))

        self.assertEqual(pack.indices, ())
        self.assertEqual(pack.seq_ctx.input_ids.shape, (1, 2048))
        self.assertEqual(pack.seq_ctx.cu_seq_lens_q.tolist(), [0, 1024, 2048])
        self.assertEqual(pack.seq_ctx.num_padding, 2048)
        self.assertTrue(pack.loss_fields["shifted_labels"].eq(-100).all())
        self.assertTrue(pack.loss_fields["advantages"].eq(0).all())

    def test_dummy_pack_matches_position_layout_and_chunking(self):
        # 行为：make_dummy_pack 按 1024-token 分块并精确匹配 2D / 3D MRoPE 位置布局。
        batch = self._batch([self._state()], pack_max_length=8)
        pack_3d = batch.make_dummy_pack(
            PackSpec(need_visual=True, need_routed_experts=False, position_layout="mrope_3d", device="cpu"),
            length=2050,
        )
        self.assertEqual(pack_3d.seq_ctx.cu_seq_lens_q.tolist(), [0, 1024, 2048, 2050])
        self.assertEqual(pack_3d.seq_ctx.position_ids.shape, (3, 1, 2050))
        self.assertTrue(torch.equal(pack_3d.seq_ctx.position_ids[0], pack_3d.seq_ctx.position_ids[2]))
        self.assertEqual(pack_3d.seq_ctx.position_ids[0, 0, 1024].item(), 0)
        self.assertEqual(pack_3d.seq_ctx.position_ids[0, 0, 2049].item(), 1)
        # Dummy packs have no pixels: never allocate all-zero modality IDs.
        self.assertIsNone(pack_3d.seq_ctx.mm_token_type_ids)

        pack_2d = batch.make_dummy_pack(
            PackSpec(need_visual=False, need_routed_experts=False, device="cpu"), length=2050
        )
        self.assertEqual(pack_2d.seq_ctx.position_ids.shape, (1, 2050))
        self.assertIsNone(pack_2d.seq_ctx.mm_token_type_ids)
        self.assertEqual(pack_2d.seq_ctx.position_ids[0, 1024].item(), 0)

    def test_mixed_multimodal_and_text_pack_keeps_zero_modality_ids(self):
        # 行为：混合图文/纯文本 pack 中纯文本段与 padding 段补 TEXT_MODALITY_ID=0。
        mm_state = self._state(uid=1, mm_info={"mm_token_type_ids": np.array([[0, 1]])})
        text_state = self._state(uid=2, prompt=(30, 31), response=(40,))
        batch = self._batch([mm_state, text_state], pack_max_length=8)
        spec = PackSpec(need_visual=True, need_routed_experts=False, device="cpu")

        (pack,) = list(batch.iter_packs([(0, 1)], spec))

        self.assertEqual(pack.seq_ctx.mm_token_type_ids.tolist(), [[0, 1, 0, 0, 0, 0, 0, 0]])

    def test_require_teacher_targets_fails_fast(self):
        # 行为：仅有 teacher_indices 而无实际 Teacher 目标键时，物化前直接报错。
        batch = self._batch([self._state()], pack_max_length=6)
        batch._samples[0].teacher_targets = {"teacher_indices": torch.zeros(1, 4, dtype=torch.long)}
        spec = PackSpec(
            need_visual=False,
            need_routed_experts=False,
            require_teacher_targets=True,
            device="cpu",
        )

        with self.assertRaisesRegex(ValueError, "missing Teacher targets"):
            list(batch.iter_packs([(0,)], spec))

        batch._samples[0].teacher_targets["teacher_logprobs"] = torch.zeros(1, 4)
        (pack,) = list(batch.iter_packs([(0,)], spec))
        self.assertEqual(pack.indices, (0,))

    def test_empty_pack_optional_loss_keys_follow_batch(self):
        # 行为：空 pack 的 rollout_logprobs 严格跟随 batch 是否启用，禁用时为 None 而不是零张量。
        state = self._state()
        disabled = self._batch([state], pack_max_length=6)
        spec = PackSpec(
            need_visual=False,
            need_routed_experts=False,
            loss_keys=("advantages", "rollout_logprobs"),
            device="cpu",
        )
        real, empty = list(disabled.iter_packs([(0,), ()], spec))
        self.assertIsNone(real.loss_fields["rollout_logprobs"])
        self.assertIsNone(empty.loss_fields["rollout_logprobs"])

        enabled_state = self._state(logprobs=[-0.1, -0.2, -0.3])
        enabled = self._batch([enabled_state], pack_max_length=6, pack_loss_keys=("rollout_logprobs",))
        real, empty = list(enabled.iter_packs([(0,), ()], spec))
        self.assertIsNotNone(real.loss_fields["rollout_logprobs"])
        self.assertIsNotNone(empty.loss_fields["rollout_logprobs"])
        self.assertTrue(empty.loss_fields["rollout_logprobs"].eq(0).all())

        # Teacher keys not enabled by the batch stay None in empty packs.
        teacher_spec = replace(spec, loss_keys=("advantages", "teacher_logprobs"))
        (empty_teacher,) = list(disabled.iter_packs([()], teacher_spec))
        self.assertIsNone(empty_teacher.loss_fields["teacher_logprobs"])

    def test_2d_spec_rebuilds_3d_real_packs_and_dummy(self):
        # 行为：2D 角色（纯文本配置 / only_llm_forward）对 3D batch 的真实 pack 与 dummy pack 都输出 2D 位置。
        batch = self._batch([self._state()], pack_max_length=6, use_3d=True)
        plain_text_spec = PackSpec.from_model_cfg(Qwen3Dense0P6BConfig(), device="cpu")
        self.assertEqual(plain_text_spec.position_layout, "2d")

        (real,) = list(batch.iter_packs([(0,)], plain_text_spec))
        self.assertEqual(real.seq_ctx.position_ids.shape, (1, 6))
        self.assertEqual(batch.make_dummy_pack(plain_text_spec).seq_ctx.position_ids.shape, (1, 6))

        only_llm = Qwen3VLDense4BConfig(only_llm_forward=True)
        only_llm_spec = PackSpec.from_model_cfg(only_llm, position_layout="mrope_3d", device="cpu")
        self.assertEqual(only_llm_spec.position_layout, "2d")
        (real,) = list(batch.iter_packs([(0,)], only_llm_spec))
        self.assertEqual(real.seq_ctx.position_ids.shape, (1, 6))
        self.assertEqual(batch.make_dummy_pack(only_llm_spec).seq_ctx.position_ids.shape, (1, 6))

        mrope_spec = replace(plain_text_spec, position_layout="mrope_3d")
        (real,) = list(batch.iter_packs([(0,)], mrope_spec))
        self.assertEqual(real.seq_ctx.position_ids.shape, (3, 1, 6))

    def test_empty_pack_carries_zero_trial_grad_tokens_for_sample_reduction(self):
        # 行为：sample 归约的 trial_grad_tokens 在真实 pack 与空调度 pack () 上对称生成——
        # 默认 loss_keys=() 时两者都带（空 pack 全零 int32），显式只请求 shifted_labels 时空 pack 不得合成；
        # 且只有空 pack 的 DP rank 也能构建 GRPO loss 上下文（R2 + P1-1 回归）。
        from xtuner.v1.rl.loss import GRPOLossConfig

        state = self._state()
        batch = TrainBatch(
            [state],
            RankPlan(global_indices=(0,), steps=(((0,),),)),
            {
                "rollout_idx": 0,
                "use_3d_position_ids": False,
                "pack_loss_keys": [],
                "has_routed_experts": False,
                "trial_supervised_tokens": [3],
            },
            DistillationTrainerAdapter(None),
            pack_max_length=8,
            model_cfg=SimpleNamespace(n_routed_experts=0),  # type: ignore[arg-type]
            teacher_loss_keys=[],
            distillation_config=None,
        )

        def iter_packs(loss_keys: tuple[str, ...] | None):
            spec = PackSpec(
                need_visual=False,
                need_routed_experts=False,
                loss_keys=loss_keys,
                device="cpu",
            )
            return list(batch.iter_packs([(0,), ()], spec))

        # 默认 loss_keys=()：真实与空 pack 都只产 shifted_labels，不合成 trial_grad_tokens。
        real_default, empty_default = iter_packs(())
        for pack in (real_default, empty_default):
            self.assertNotIn("trial_grad_tokens", pack.loss_fields)
            self.assertEqual(
                set(pack.loss_fields),
                {"shifted_labels", "advantages", "rollout_logprobs", "returns", "old_values"},
            )
            self.assertIsNone(pack.loss_fields["advantages"])

        # 显式请求时两种 pack 都带 trial_grad_tokens，空 pack 为全零 int32 且可构建 GRPO 上下文。
        real_requested, empty_requested = iter_packs(("advantages", "trial_grad_tokens"))
        for pack in (real_requested, empty_requested):
            trial_grad_tokens = pack.loss_fields["trial_grad_tokens"]
            assert trial_grad_tokens is not None
            self.assertEqual(trial_grad_tokens.dtype, torch.int32)
            self.assertEqual(tuple(trial_grad_tokens.shape), (1, 8))
        self.assertTrue(empty_requested.loss_fields["trial_grad_tokens"].eq(0).all())
        loss_cfg = GRPOLossConfig(policy_loss_cfg={"loss_type": "vanilla"}, loss_reduction="sample")
        self.assertIsNotNone(loss_cfg.build(empty_requested.loss_fields, like=empty_requested.seq_ctx))

        # loss_keys=None 表示显式全量物化，同样带 trial_grad_tokens。
        _real_all, empty_all = iter_packs(None)
        self.assertIn("trial_grad_tokens", empty_all.loss_fields)

        # 无 trial_supervised_tokens 的 batch 即使显式请求 trial_grad_tokens，真实与空 pack 都不分配该字段
        # （只由 attr 单点条件生成，P2-1）。
        no_trial_batch = TrainBatch(
            [self._state()],
            RankPlan(global_indices=(0,), steps=(((0,),),)),
            {
                "rollout_idx": 0,
                "use_3d_position_ids": False,
                "pack_loss_keys": [],
                "has_routed_experts": False,
            },
            DistillationTrainerAdapter(None),
            pack_max_length=8,
            model_cfg=SimpleNamespace(n_routed_experts=0),  # type: ignore[arg-type]
            teacher_loss_keys=[],
            distillation_config=None,
        )
        spec = PackSpec(need_visual=False, need_routed_experts=False, loss_keys=("trial_grad_tokens",), device="cpu")
        real_no_trial, empty_no_trial = list(no_trial_batch.iter_packs([(0,), ()], spec))
        self.assertNotIn("trial_grad_tokens", real_no_trial.loss_fields)
        self.assertNotIn("trial_grad_tokens", empty_no_trial.loss_fields)

    def test_default_empty_loss_keys_skips_extra_loss_fields_for_critic(self):
        # 行为：CriticWorker.collect_values() 的默认 loss_keys=() 在真实与空 pack 上都只产 shifted_labels，
        # 不合成 rollout_logprobs / trial_grad_tokens / Teacher 张量（MF #2 回归）。
        state = self._state(logprobs=[-0.1, -0.2, -0.3])
        batch = TrainBatch(
            [state],
            RankPlan(global_indices=(0,), steps=(((0,),),)),
            {
                "rollout_idx": 0,
                "use_3d_position_ids": False,
                "pack_loss_keys": ["rollout_logprobs"],
                "has_routed_experts": False,
                "trial_supervised_tokens": [3],
            },
            DistillationTrainerAdapter(None),
            pack_max_length=8,
            model_cfg=SimpleNamespace(n_routed_experts=0),  # type: ignore[arg-type]
            teacher_loss_keys=["teacher_indices"],
            distillation_config=None,
        )
        spec = PackSpec(need_visual=False, need_routed_experts=False, device="cpu")

        real, empty = list(batch.iter_packs([(0,), ()], spec))
        for pack in (real, empty):
            self.assertEqual(
                set(pack.loss_fields),
                {"shifted_labels", "advantages", "rollout_logprobs", "returns", "old_values"},
            )
            self.assertIsNone(pack.loss_fields["rollout_logprobs"])
            self.assertNotIn("trial_grad_tokens", pack.loss_fields)
            self.assertNotIn("teacher_indices", pack.loss_fields)

    def test_sp_routed_experts_empty_and_real_pack_contract(self):
        # 行为：SP>1 下真实 pack 与空调度 pack 的路由表行数都等于本地 input_ids 宽度，
        # offload 标记透传，且 SequenceContext 全程不带任何半切分标志。
        routes = np.arange(16, dtype=np.uint16).reshape(4, 2, 2)
        state = self._state()
        state.routed_experts = ray.ObjectRef.from_random()
        batch = self._batch(
            [state],
            pack_max_length=8,
            model_cfg=SimpleNamespace(n_routed_experts=8, num_hidden_layers=2, num_experts_per_tok=2),
            has_routed_experts=True,
        )

        for offload in (False, True):
            spec = PackSpec(
                need_visual=False,
                need_routed_experts=True,
                offload_rollout_routed_experts=offload,
                sp_mesh=_FakeSPMesh(4, 1),
                device="cpu",
            )
            with (
                patch("xtuner.v1.rl.trainer.train_batch.ray.get", return_value=[routes]),
                patch.object(
                    sequence_context_module,
                    "split_for_sequence_parallel",
                    _fake_split_for_sequence_parallel,
                ),
            ):
                real, empty = list(batch.iter_packs([(0,), ()], spec))

            for pack in (real, empty):
                self.assertIsNotNone(pack.seq_ctx.rollout_routed_experts)
                self.assertEqual(pack.seq_ctx.rollout_routed_experts.size(0), pack.seq_ctx.input_ids.size(1))
                self.assertEqual(pack.seq_ctx.rollout_routed_experts.size(0), 2)
                self.assertIs(pack.seq_ctx.offload_rollout_routed_experts, offload)
                self.assertFalse(hasattr(pack.seq_ctx, "_rollout_routed_experts_sharded"))

        self.assertFalse(hasattr(SequenceContext, "_rollout_routed_experts_sharded"))
        raw = batch.materialize((0,)).full_data["seq_ctx"].rollout_routed_experts
        self.assertIs(raw[0], state.routed_experts)


class TestPackPlanDispatch(unittest.TestCase):
    def test_layout_maps_global_indices_to_local_packs(self):
        controller = TrainingController(workers=[object()] * 4)
        states = [canonical_state(i) for i in range(5)]
        for state, length in zip(states, [6, 4, 7, 3, 8]):
            state.num_tokens = length
        config = SimpleNamespace(
            optimizer_steps=2, pack_strategy="legacy", pack_seed=None, pack_extra_buffer_size=1000
        )
        with patch("xtuner.v1.rl.trainer.pack.XTUNER_DETERMINISTIC", True):
            plan = controller._build_pack_plan(states, 10, config, 2)
        self.assertEqual(plan.ranks[0].global_indices, (0, 1, 4))
        self.assertEqual(plan.ranks[0].steps, (((0, 1),), ((2,),)))
        self.assertEqual(plan.ranks[1].steps, (((0, 1),), ((),)))
        with patch("xtuner.v1.rl.trainer.pack.XTUNER_DETERMINISTIC", True):
            padding_plan = controller._build_pack_plan(states[:1], 10, config, 1)
        self.assertEqual(padding_plan.ranks[3].global_indices, ())
        self.assertEqual(padding_plan.ranks[3].steps, (((),),))

    def test_restore_rows_rebuilds_global_order(self):
        from xtuner.v1.rl.trainer.pack import PackPlan, RankPlan, TokenBatchProto

        plan = PackPlan(
            ranks=(
                RankPlan(global_indices=(2, 0), steps=(((0,), (1,)),)),
                RankPlan(global_indices=(1,), steps=(((0,),),)),
            ),
            metrics={},
        )
        rows = plan.restore_rows(
            [
                TokenBatchProto.concat([torch.tensor([2.0]), torch.tensor([0.0])]),
                TokenBatchProto.concat([torch.tensor([1.0])]),
            ]
        )
        self.assertEqual([row.tolist() for row in rows], [[0.0], [1.0], [2.0]])
