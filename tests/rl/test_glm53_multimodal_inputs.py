"""GLM53 RL media must survive sampler, packing, materialization, and teacher
construction."""

import asyncio
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pytest
import ray
import torch

from xtuner.v1.data_proto import SequenceContext
from xtuner.v1.data_proto.rl_data import RolloutState
from xtuner.v1.rl.agent_loop_manager.sampler import put_to_ray
from xtuner.v1.rl.distillation.rollout_teacher_manager import RolloutTeacherClient
from xtuner.v1.rl.distillation.trainer_adapter import DistillationTrainerAdapter
from xtuner.v1.rl.rollout.worker import RolloutWorker
from xtuner.v1.rl.trainer.pack import RankPlan
from xtuner.v1.rl.trainer.train_batch import PackSpec, TrainBatch, get_train_seq_ctx, resolve_mm_inputs
from xtuner.v1.rl.utils.misc import validate_image_only_rollout
from xtuner.v1.train.rl_trainer import BaseRLTrainer


def _pack(batch, indices):
    return batch.pack(
        indices,
        PackSpec(need_visual=True, need_routed_experts=False, loss_keys=None, device="cpu"),
    )


class TestMultimodalTrainingInputs:
    @pytest.mark.parametrize("response_length", [1, 3])
    def test_train_batch_uses_expanded_prompt_length_with_masked_response(self, response_length) -> None:
        prompt = [10, 99, 99, 11]
        response = [20, 21, 22][:response_length]
        labels = [-100] * len(prompt) + response
        if response_length == 3:
            labels[-2] = -100  # A response mask hole must not extend the prompt metadata.
        state = RolloutState(
            message=[],
            prompt_ids=[10, 99, 11],
            response_ids=response,
            extra_fields={"train_prompt_ids": prompt},
            mm_info={"mm_token_type_ids": np.array([[0, 1, 1, 0]])},
        )
        state.set_training_fields(input_ids=prompt + response, labels=labels, logprobs=None)
        batch = TrainBatch(
            [state],
            RankPlan(global_indices=(0,), steps=(((0,),),)),
            {"rollout_idx": 0, "use_3d_position_ids": False, "pack_loss_keys": [], "has_routed_experts": False},
            DistillationTrainerAdapter(None),
            pack_max_length=9,
            model_cfg=SimpleNamespace(),
            teacher_loss_keys=[],
            distillation_config=None,
        )
        batch.set_advantages([1.0])
        packed = _pack(batch, (0,))
        assert packed.seq_ctx.mm_token_type_ids.tolist() == [[0, 1, 1, 0, 0, 0, 0, 0, 0]]
        assert packed.loss_fields["shifted_labels"][0, : len(labels) - 1].tolist() == labels[1:]
        assert packed.loss_fields["advantages"][0, len(labels) - 1 :].eq(0).all()

    @pytest.mark.parametrize("response_length", [0, 1, 3])
    def test_response_and_pack_padding_are_text(self, response_length: int) -> None:
        info = {"mm_token_type_ids": np.array([[0, 1, 2, 0]])}
        response = [20, 21, 22][:response_length]
        # 末尾哨兵只用于 next-token shift，不会进入训练 pack；response_length=0 也走同一公开入口。
        state = RolloutState(
            message=[],
            prompt_ids=[10, 99, 11],
            response_ids=[*response, 999],
            extra_fields={"train_prompt_ids": [10, 99, 99, 11]},
            mm_info=info,
        )
        state.set_training_fields(
            input_ids=[10, 99, 99, 11, *response, 999],
            labels=[-100] * (4 + response_length + 1),
            logprobs=None,
        )
        batch = TrainBatch(
            [state],
            RankPlan(global_indices=(0,), steps=(((0,),),)),
            {"rollout_idx": 0, "use_3d_position_ids": False, "pack_loss_keys": [], "has_routed_experts": False},
            DistillationTrainerAdapter(None),
            pack_max_length=6 + response_length,
            model_cfg=SimpleNamespace(),
            teacher_loss_keys=[],
            distillation_config=None,
        )

        teacher = _pack(batch, (0,)).seq_ctx

        assert teacher.mm_token_type_ids.tolist() == [[0, 1, 2, 0] + [0] * (response_length + 2)]
        assert teacher.mm_token_type_ids.shape == teacher.input_ids.shape
        assert teacher.cu_seq_lens_q_cpu.tolist() == [0, 4 + response_length, 6 + response_length]
        np.testing.assert_array_equal(info["mm_token_type_ids"], [[0, 1, 2, 0]])

    @pytest.mark.parametrize("shape", [(4,), (1, 3), (1, 5), (2, 4)])
    def test_rejects_misaligned_prompt_metadata(self, shape: tuple[int, ...]) -> None:
        with pytest.raises(ValueError, match="training prompt shape"):
            get_train_seq_ctx(
                torch.arange(6).view(1, -1),
                multimodal_train_info={"mm_token_type_ids": np.zeros(shape)},
                prompt_length=4,
            )

    def test_full_sequence_mm_token_type_ids_cover_response_images(self) -> None:
        # Agentic tool results may carry images in the response region: the producer
        # marks them in a full-sequence mm_token_type_ids and it must pass through as-is.
        type_ids = np.array([[0, 1, 1, 0, 0, 1, 1, 0]])
        info = {"mm_token_type_ids": type_ids}
        ctx = get_train_seq_ctx(torch.arange(8).view(1, -1), multimodal_train_info=info, prompt_length=4)
        assert ctx.mm_token_type_ids.tolist() == type_ids.tolist()
        np.testing.assert_array_equal(info["mm_token_type_ids"], type_ids)

    def test_train_batch_accepts_full_sequence_mm_token_type_ids_with_padding_and_text_mix(self) -> None:
        def make_batch(states: list[RolloutState], pack_max_length: int) -> TrainBatch:
            indices = tuple(range(len(states)))
            batch = TrainBatch(
                states,
                RankPlan(global_indices=indices, steps=((indices,),)),
                {"rollout_idx": 0, "use_3d_position_ids": False, "pack_loss_keys": [], "has_routed_experts": False},
                DistillationTrainerAdapter(None),
                pack_max_length=pack_max_length,
                model_cfg=SimpleNamespace(),
                teacher_loss_keys=[],
                distillation_config=None,
            )
            batch.set_advantages([1.0] * len(states))
            return batch

        prompt = [10, 99, 99, 11]
        response = [20, 21, 22, 23]
        full_flags = np.array([[0, 1, 1, 0, 0, 1, 1]])
        mm_state = RolloutState(
            message=[],
            prompt_ids=[10, 99, 11],
            response_ids=response,
            extra_fields={"train_prompt_ids": prompt},
            mm_info={"mm_token_type_ids": full_flags},
        )
        labels = [-100] * len(prompt) + response
        mm_state.set_training_fields(input_ids=prompt + response, labels=labels, logprobs=None)

        padded_pack = _pack(make_batch([mm_state], pack_max_length=9), (0,))
        assert padded_pack.seq_ctx.mm_token_type_ids.tolist() == [[0, 1, 1, 0, 0, 1, 1, 0, 0]]
        assert padded_pack.loss_fields["shifted_labels"][0].tolist() == [*labels[1:], -100, -100]

        text_prompt = [30, 31]
        text_response = [40]
        text_labels = [-100, -100, 40]
        text_state = RolloutState(message=[], prompt_ids=text_prompt, response_ids=text_response)
        text_state.set_training_fields(input_ids=text_prompt + text_response, labels=text_labels, logprobs=None)

        mixed_pack = _pack(make_batch([mm_state, text_state], pack_max_length=11), (0, 1))
        assert mixed_pack.seq_ctx.mm_token_type_ids.tolist() == [[0, 1, 1, 0, 0, 1, 1, 0, 0, 0, 0]]
        assert mixed_pack.loss_fields["shifted_labels"][0].tolist() == [*labels[1:], *text_labels[1:], -100, -100]

    @pytest.mark.parametrize("with_mm_info", [False, True])
    @pytest.mark.parametrize("prompt_length", [10, -1])
    def test_rejects_prompt_length_outside_training_sequence(self, prompt_length: int, with_mm_info: bool) -> None:
        info = {"mm_token_type_ids": np.zeros((1, 8), dtype=np.int64)} if with_mm_info else None
        with pytest.raises(ValueError, match="prompt_length"):
            get_train_seq_ctx(
                torch.arange(8).view(1, -1),
                multimodal_train_info=info,
                prompt_length=prompt_length,
            )

    def test_rejects_full_sequence_flags_without_last_token_trim(self) -> None:
        with pytest.raises(ValueError, match="full sequence"):
            get_train_seq_ctx(
                torch.arange(7).view(1, -1),
                multimodal_train_info={"mm_token_type_ids": np.zeros((1, 8), dtype=np.int64)},
                prompt_length=4,
            )

    def test_media_refs_are_shared_resolved_and_freed(self, monkeypatch) -> None:
        # Real ObjectRef values with a fake object store avoid launching a Ray cluster in a unit test.
        store = {}

        def put(value):
            ref = ray.ObjectRef.from_random()
            store[ref] = value
            return ref

        monkeypatch.setattr(ray, "put", put)
        monkeypatch.setattr(ray, "get", lambda refs: [store[ref] for ref in refs])
        image = np.full((4, 3), 11, dtype=np.float32)
        video = np.full((8, 3), 22, dtype=np.float32)
        state = RolloutState(
            message=[],
            mm_info={
                "pixel_values": image,
                "image_grid_thw": np.array([[1, 2, 2]]),
                "pixel_values_videos": video,
                "video_grid_thw": np.array([[2, 2, 2]]),
                "mm_token_type_ids": np.array([[1, 2, 2, 0]]),
                "num_img_tokens": [4, 4, 4],
            },
        )
        put_to_ray(state)
        refs = [state.mm_info[name] for name in ("pixel_values", "pixel_values_videos")]
        assert all(isinstance(store[ref], torch.Tensor) and store[ref].dtype == torch.bfloat16 for ref in refs)
        put_to_ray(state)
        assert len(store) == 2  # No nested ObjectRefs if the sampler is called twice.
        state.set_training_fields(input_ids=[10, 99, 99, 11, 20], labels=[-100] * 5, logprobs=None)
        state.extra_fields["train_prompt_ids"] = [10, 99, 99, 11]
        batch = TrainBatch(
            [state, state],
            RankPlan(global_indices=(0, 1), steps=(((0, 1),),)),
            {"rollout_idx": 0, "use_3d_position_ids": False, "pack_loss_keys": [], "has_routed_experts": False},
            DistillationTrainerAdapter(None),
            pack_max_length=8,
            model_cfg=SimpleNamespace(),
            teacher_loss_keys=[],
            distillation_config=None,
        )
        teacher = _pack(batch, (0, 1)).seq_ctx
        torch.testing.assert_close(
            teacher.pixel_values, torch.from_numpy(np.concatenate([image, image])).to(torch.bfloat16)
        )
        torch.testing.assert_close(
            teacher.pixel_values_videos, torch.from_numpy(np.concatenate([video, video])).to(torch.bfloat16)
        )
        assert teacher.mm_token_type_ids.tolist() == [[1, 2, 2, 0] * 2]
        assert teacher.video_grid_thw.tolist() == [[2, 2, 2], [2, 2, 2]]
        with patch("xtuner.v1.rl.utils.ray_utils.ray._private.internal_api.free") as free:
            BaseRLTrainer._release_train_batch_resources(
                SimpleNamespace(_release_trace_sessions=Mock(return_value=set())), [[state, state]]
            )
        assert set(free.call_args.args[0]) == set(refs)
        assert len(free.call_args.args[0]) == 2
        assert state.mm_info["pixel_values"] is refs[0]
        assert state.mm_info["pixel_values_videos"] is refs[1]

    def test_resolve_skips_resolved_tensors_and_resolves_remaining_refs(self, monkeypatch) -> None:
        # 已解析为 torch.Tensor 的字段直接跳过，仅解析仍为 list[ObjectRef] 的字段。
        video = np.full((4, 3), 22.0, dtype=np.float32)
        video_ref = ray.ObjectRef.from_random()
        ray_get_calls: list[list[object]] = []

        def fake_get(refs):
            ray_get_calls.append(list(refs))
            return [video]

        monkeypatch.setattr(ray, "get", fake_get)
        ctx = SequenceContext.from_input_ids((torch.ones(1, 2, dtype=torch.long),), device="cpu")
        resolved_image = torch.full((2, 3), 11.0, dtype=torch.float32)
        ctx.pixel_values = resolved_image
        ctx.pixel_values_videos = [video_ref]  # type: ignore[assignment]

        resolve_mm_inputs(ctx)

        assert ctx.pixel_values is resolved_image
        assert ray_get_calls == [[video_ref]]
        torch.testing.assert_close(ctx.pixel_values_videos, torch.from_numpy(video))

    @pytest.mark.parametrize("field", ["pixel_values", "pixel_values_videos"])
    @pytest.mark.parametrize("bad_value", [np.ones((4, 3)), ray.ObjectRef.from_random()])
    def test_resolve_rejects_payloads_outside_ref_list_contract(self, field: str, bad_value: object) -> None:
        # 生产契约：未解析媒体字段须为 list[ObjectRef]（已解析则跳过 torch.Tensor）；直收 ndarray/裸 ref 一律拒绝。
        ctx = SequenceContext.from_input_ids((torch.ones(1, 2, dtype=torch.long),), device="cpu")
        setattr(ctx, field, bad_value)
        with pytest.raises(AssertionError, match="list of Ray ObjectRef"):
            resolve_mm_inputs(ctx)


class TestOnlineVideoGuard:
    @pytest.mark.parametrize("source", ["video_data", "video_pixels"])
    def test_rejects_video_before_backend_payload_construction(self, source: str) -> None:
        state = RolloutState(message=[])
        if source == "video_data":
            state.extra_fields["video_data"] = ["video.mp4"]
        else:
            state.mm_info = {"pixel_values_videos": np.ones((4, 3))}
        backend_payload = Mock()
        worker = SimpleNamespace(_get_request_payload=backend_payload)
        with pytest.raises(NotImplementedError, match="training replay only"):
            RolloutWorker._prepare_request_payload(worker, state, request_max_tokens=3)
        backend_payload.assert_not_called()

    def test_rollout_teacher_rejects_video_before_scoring_or_http(self) -> None:
        client = RolloutTeacherClient.__new__(RolloutTeacherClient)
        client._prepare_scoring_input = Mock()
        state = RolloutState(message=[], extra_fields={"video_data": ["video.mp4"]})
        with pytest.raises(NotImplementedError, match="training replay only"):
            asyncio.run(client.compute_logprobs(state))
        client._prepare_scoring_input.assert_not_called()

    def test_image_and_text_rollouts_are_unchanged(self) -> None:
        for info in (None, {"pixel_values": np.ones((4, 3))}):
            state = RolloutState(message=[], mm_info=info)
            validate_image_only_rollout(state)
