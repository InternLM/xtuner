"""Fresh samples own identities; replay keeps the existing Attempt identity.

覆盖的公开行为（一级为 TestClass，二级为 test 函数）：

- TestSamplerAttemptIdentity —— Sampler 派生尝试态：身份分配、只读载荷共享与回放/续训：
  - test_sampler_assigns_fresh_ids_and_preserves_replay_and_resume
  - test_sampler_shares_readonly_payload_and_isolates_attempt_state
  - test_sampler_public_entry_shares_pixels_and_isolates_attempts_across_replay_and_resume
- TestRolloutStateClone —— RolloutState.clone_for_attempt() 的共享/隔离契约、所有权校验与历史 pickle 兼容：
  - test_clone_for_attempt_isolates_identity_containers_and_marks_shared_pixels
  - test_clone_for_attempt_enforces_mm_ownership_and_unexecuted_source
  - test_legacy_pickle_without_mm_info_shared_defaults_false
- TestSharedMmInfoRefOwnership —— 共享像素 Ray Ref 的单份释放护栏：
  - test_single_discard_keeps_sibling_pixel_ref_and_private_sample_releases_its_own
  - test_k1_reused_source_discard_preserves_template_pixels
  - test_discarding_source_template_keeps_sibling_pixels
  - test_trace_segment_rebuild_replaces_shared_media_with_release_owned_pixels
"""

import asyncio
import json
from types import SimpleNamespace

import pytest
from tokenizers import Tokenizer
from tokenizers.models import WordLevel

from transformers import PreTrainedTokenizerFast
from xtuner.v1.data_proto.rl_data import RolloutState, Status, discard_rollout_state, free_rollout_state_refs
from xtuner.v1.datasets.config import DataloaderConfig, DatasetConfig
from xtuner.v1.datasets.rl_tokenize_fn import RLTextTokenizeFnConfig
from xtuner.v1.rl.agent_loop_manager import sampler as sampler_module
from xtuner.v1.rl.agent_loop_manager.sampler import SamplerConfig
from xtuner.v1.rl.replay_buffer import SyncReplayBufferConfig
from xtuner.v1.rl.utils.ray_utils import put_to_ray


class TestSamplerAttemptIdentity:
    """Sampler 派生尝试态的身份分配、只读载荷共享与回放/续训契约。"""

    @pytest.mark.parametrize("deterministic", [False, True])
    def test_sampler_assigns_fresh_ids_and_preserves_replay_and_resume(self, tmp_path, monkeypatch, deterministic):
        # 行为：Sampler 为每次尝试分配独立 rollout/session 身份，replay 复用既有身份，续训从 checkpoint 续号。
        # This flag is read from the environment once at import; select configuration,
        # while executing the real sampler, dataloader, buffer and checkpoint paths.
        monkeypatch.setattr(sampler_module, "XTUNER_DETERMINISTIC", deterministic)
        tokenizer = PreTrainedTokenizerFast(
            tokenizer_object=Tokenizer(WordLevel({"<unk>": 0, "<eos>": 1}, unk_token="<unk>")),
            unk_token="<unk>",
            eos_token="<eos>",
            chat_template="{% for m in messages %}{{ m['content'] }}{% endfor %}",
        )
        annotation = tmp_path / "samples.jsonl"
        annotation.write_text(
            "".join(
                json.dumps({"data_source": "test", "prompt": [{"role": "user", "content": text}]}) + "\n"
                for text in ("one", "two")
            )
        )
        config = SamplerConfig(
            prompt_repeat_k=2,
            dataloader_cfg=DataloaderConfig(
                num_workers=0,
                collator="fake_collator",
                pack_level="none",
                pack_max_length=128,
                dataset_config_list=[
                    {
                        "dataset": DatasetConfig(
                            anno_path=annotation, cache_dir=tmp_path / "cache", enable_sequential_sampler=True
                        ),
                        "tokenize_fn": RLTextTokenizeFnConfig(max_length=128),
                    }
                ],
            ),
        )

        async def scenario():
            buffer = SyncReplayBufferConfig().build()
            sampler = config.build(tokenizer, buffer)
            first, second = await sampler.sample("test"), await sampler.sample("test")
            assert [part.rollout_id for part in first + second] == [0, 1, 2, 3]
            assert len({part.session_id for part in first + second}) == 4
            assert all(isinstance(part.session_id, int) for part in first + second)
            if deterministic:
                assert [part.session_id for part in first + second] == [0, 1, 2, 3]
            else:
                assert all(part.session_id not in (0, 1, 2, 3) for part in first + second)
            for part in first:
                part.status = Status.COMPLETED
            await buffer.put(first, task_name="test")
            reused = await sampler.sample("test", group_status=[Status.COMPLETED])
            assert [part.session_id for part in reused] == [part.session_id for part in first]

            sampler.save(tmp_path)
            restored = config.build(tokenizer, SyncReplayBufferConfig().build())
            restored.resume(tmp_path)
            fresh = await restored.sample("test")
            assert [part.rollout_id for part in fresh] == [4, 5]
            assert not {part.session_id for part in fresh} & {part.session_id for part in first + second}
            if deterministic:
                assert [part.session_id for part in fresh] == [4, 5]

        asyncio.run(scenario())

    @pytest.mark.parametrize("prompt_repeat_k", [1, 3])
    def test_sampler_shares_readonly_payload_and_isolates_attempt_state(self, monkeypatch, prompt_repeat_k):
        # 行为：Sampler 只读共享 prompt 载荷，隔离每份身份/顶层 extra_fields/sample_params，且不改写源样本。
        import numpy as np
        import ray

        monkeypatch.setattr(ray, "put", lambda value: ray.ObjectRef.from_random())

        source = RolloutState(
            message=[{"role": "user", "content": [{"type": "text", "text": "shared-source"}]}],
            prompt_ids=[1, 2, 3],
            mm_info={
                "pixel_values": np.ones((2, 4), dtype=np.float32),
                "image_grid_thw": np.array([[1, 2, 2]], dtype=np.int64),
            },
            extra_fields={"train_prompt_ids": [1, 2, 3, 4], "meta": {"turn": 0}},
        )

        class _ReusingDataLoader:
            def __len__(self):
                return 2

            def __iter__(self):
                return iter([[source], [source]])

            def set_epoch(self, epoch):
                pass

        async def scenario():
            sampler = sampler_module.Sampler(
                dataloader=_ReusingDataLoader(),
                prompt_repeat_k=prompt_repeat_k,
                replay_buffer=SyncReplayBufferConfig().build(),
            )
            group1 = await sampler.sample("mm_task")
            assert [state.rollout_id for state in group1] == list(range(prompt_repeat_k))
            assert [state.group_id for state in group1] == [0] * prompt_repeat_k
            for idx, state in enumerate(group1):
                # 只读载荷按引用共享，克隆不为每份 Attempt 复制大对象。
                assert state is not source
                assert state.message is source.message
                assert state.prompt_ids is source.prompt_ids
                assert state.mm_info is source.mm_info
                # 源模板与 Attempt 同指一份 mm_info，因此任意 K 都必须保护源模板仍在用的 Ref。
                assert state.mm_info_shared is True
                assert state.extra_fields["train_prompt_ids"] is source.extra_fields["train_prompt_ids"]
                assert state.extra_fields["meta"] is source.extra_fields["meta"]
                # 身份与可变外层容器每份独立。
                assert state.session_id is not None
                assert state.extra_fields is not source.extra_fields
                assert state.sample_params is not source.sample_params
                state.extra_fields[f"attempt_{idx}"] = idx
                state.sample_params.temperature = 0.5 + idx

            # 源样本身份未被克隆改写，运行时元数据不回流；源模板与 Attempt 同步进入共享所有权态。
            assert source.group_id is None
            assert source.rollout_id is None
            assert source.mm_info_shared is True
            assert source.extra_fields == {"train_prompt_ids": [1, 2, 3, 4], "meta": {"turn": 0}}
            assert source.sample_params.temperature == 1.0

            # 同一源样本再次采样时，上一组的顶层写入不会污染新尝试。
            group2 = await sampler.sample("mm_task")
            for state in group2:
                assert state.message is source.message
                assert state.prompt_ids is source.prompt_ids
                assert state.mm_info is source.mm_info
                assert state.extra_fields == {"train_prompt_ids": [1, 2, 3, 4], "meta": {"turn": 0}}
                assert state.sample_params.temperature == 1.0

        asyncio.run(scenario())

    @pytest.mark.parametrize("prompt_repeat_k", [1, 3])
    def test_sampler_public_entry_shares_pixels_and_isolates_attempts_across_replay_and_resume(
        self, tmp_path, monkeypatch, prompt_repeat_k
    ):
        # 行为：Sampler 公开入口让同组 sibling 共享一份像素 Ray Ref，逐份隔离身份与顶层元数据，且回放/续训不串数据。
        import numpy as np
        import ray

        b64_uri = "data:image/png;base64," + "A" * 4096
        ray_store = {}

        def fake_ray_put(value):
            ref = ray.ObjectRef.from_random()
            ray_store[ref] = value
            return ref

        monkeypatch.setattr(ray, "put", fake_ray_put)

        class _FakeMMDataLoader:
            def __init__(self, samples):
                self._samples = samples
                self._idx = 0
                self._epoch = 0

            def __len__(self):
                return len(self._samples)

            def __iter__(self):
                return self

            def __next__(self):
                if self._idx >= len(self._samples):
                    raise StopIteration
                item = self._samples[self._idx]
                self._idx += 1
                # Mimic real JSONL/dataset __getitem__ returning a fresh RolloutState per sample.
                return [
                    RolloutState(
                        message=[
                            {
                                "role": "user",
                                "content": [
                                    {"type": "image_url", "image_url": {"url": b64_uri}},
                                    {"type": "text", "text": item},
                                ],
                            }
                        ],
                        prompt_ids=[10, 11, 12],
                        mm_info={
                            "pixel_values": np.ones((2, 4), dtype=np.float32),
                            "image_grid_thw": np.array([[1, 2, 2]], dtype=np.int64),
                        },
                        extra_fields={
                            "image_data": [b64_uri],
                            "train_prompt_ids": [10, 11, 12, 13],
                            "meta": {"turn": 0},
                        },
                    )
                ]

            def set_epoch(self, epoch):
                self._epoch = epoch
                self._idx = 0

            def get_state_dict(self):
                return {"sampler": {"step": self._idx, "epoch": self._epoch}}

            def load_state_dict(self, state):
                self._idx = state["sampler"]["step"]
                self._epoch = state["sampler"]["epoch"]

        async def scenario():
            buffer = SyncReplayBufferConfig().build()
            sampler = sampler_module.Sampler(
                dataloader=_FakeMMDataLoader(["sample-0", "sample-1"]),
                prompt_repeat_k=prompt_repeat_k,
                replay_buffer=buffer,
            )

            group = await sampler.sample("mm_task")
            assert len(group) == prompt_repeat_k
            assert all(isinstance(s.mm_info["pixel_values"], ray.ObjectRef) for s in group)
            # All K siblings share the same single ray.put ObjectRef for pixel_values.
            assert len({s.mm_info["pixel_values"] for s in group}) == 1
            assert len(ray_store) == 1
            # 只读载荷跨 sibling 共享同一对象，避免 K 份深拷贝。
            assert len({id(s.message) for s in group}) == 1
            assert len({id(s.prompt_ids) for s in group}) == 1
            assert len({id(s.mm_info) for s in group}) == 1
            assert len({id(s.extra_fields["image_data"]) for s in group}) == 1
            # 身份与可变外层容器逐份独立。
            assert [s.rollout_id for s in group] == list(range(prompt_repeat_k))
            assert len({id(s.extra_fields) for s in group}) == prompt_repeat_k
            assert len({id(s.sample_params) for s in group}) == prompt_repeat_k
            for idx, state in enumerate(group):
                state.extra_fields[f"attempt_{idx}"] = idx
            if prompt_repeat_k > 1:
                assert "attempt_0" not in group[1].extra_fields

            # Replay preserves group state & identities.
            for s in group:
                s.status = Status.COMPLETED
            await buffer.put(group, task_name="mm_task")
            replayed = await sampler.sample("mm_task", group_status=[Status.COMPLETED])
            assert [s.session_id for s in replayed] == [s.session_id for s in group]
            assert replayed[0].prompt_ids == group[0].prompt_ids
            assert replayed[0].extra_fields["attempt_0"] == 0

            # Save, resume, and verify next sample (and next epoch wrap) are clean & uncorrupted.
            sampler.save(tmp_path)
            restored = sampler_module.Sampler(
                dataloader=_FakeMMDataLoader(["sample-0", "sample-1"]),
                prompt_repeat_k=prompt_repeat_k,
                replay_buffer=SyncReplayBufferConfig().build(),
            )
            restored.resume(tmp_path)
            next_group = await restored.sample("mm_task")
            assert next_group[0].message[0]["content"][1]["text"] == "sample-1"
            assert next_group[0].prompt_ids == [10, 11, 12]
            assert [s.rollout_id for s in next_group] == list(range(prompt_repeat_k, 2 * prompt_repeat_k))
            assert all("attempt_0" not in s.extra_fields for s in next_group)

            # Epoch wraparound yields fresh uncorrupted sample-0.
            epoch2_group = await restored.sample("mm_task")
            assert restored.cur_epoch == 1
            assert epoch2_group[0].message[0]["content"][1]["text"] == "sample-0"
            assert epoch2_group[0].prompt_ids == [10, 11, 12]
            assert len(epoch2_group[0].message[0]["content"]) == 2

        asyncio.run(scenario())


class TestRolloutStateClone:
    """RolloutState.clone_for_attempt() 的共享/隔离契约、所有权校验与历史 pickle 兼容。"""

    def test_clone_for_attempt_isolates_identity_containers_and_marks_shared_pixels(self):
        # 行为：clone_for_attempt 共享只读载荷、隔离身份/顶层 extra_fields/sample_params，并同步标记源模板与克隆体共享像素。
        import numpy as np

        source = RolloutState(
            message=[{"role": "user", "content": "hi"}],
            prompt_ids=[1, 2, 3],
            position_ids=np.zeros((3, 1, 3)),
            mm_info={"pixel_values": np.ones((2, 4), dtype=np.float32)},
            extra_fields={"task": {"instruction": "read"}, "train_prompt_ids": [1, 2, 3]},
            sample_params={"stops": ["</s>"], "stop_token_ids": [2]},
        )
        first = source.clone_for_attempt(group_id=7, rollout_id=10, session_id=11)
        second = source.clone_for_attempt(group_id=7, rollout_id=12, session_id=13)

        # 共享 mm_info 也使源模板进入共享所有权态，丢弃模板不会误杀克隆体的像素。
        assert source.mm_info_shared is True
        for clone, rollout_id, session_id in ((first, 10, 11), (second, 12, 13)):
            assert (clone.group_id, clone.rollout_id, clone.uid, clone.session_id) == (
                7,
                rollout_id,
                rollout_id,
                session_id,
            )
            assert clone.mm_info_shared is True
            # 只读载荷零拷贝共享。
            assert clone.message is source.message
            assert clone.prompt_ids is source.prompt_ids
            assert clone.position_ids is source.position_ids
            assert clone.mm_info is source.mm_info
            assert clone.extra_fields["task"] is source.extra_fields["task"]
            assert clone.extra_fields["train_prompt_ids"] is source.extra_fields["train_prompt_ids"]
            # 可变外层容器与可变的采样列表逐份独立。
            assert clone.extra_fields is not source.extra_fields
            assert clone.sample_params is not source.sample_params
            assert clone.sample_params.stops is not source.sample_params.stops
            assert clone.sample_params.stop_token_ids is not source.sample_params.stop_token_ids
        assert first.extra_fields is not second.extra_fields
        assert first.sample_params.stops is not second.sample_params.stops

        first.extra_fields["attempt"] = 1
        first.sample_params.temperature = 0.3
        first.sample_params.stops.append("changed")
        first.sample_params.stop_token_ids.append(99)
        assert "attempt" not in source.extra_fields and "attempt" not in second.extra_fields
        assert source.sample_params.temperature == 1.0 and second.sample_params.temperature == 1.0
        assert source.sample_params.stops == ["</s>"] and source.sample_params.stop_token_ids == [2]
        assert second.sample_params.stops == ["</s>"] and second.sample_params.stop_token_ids == [2]
        assert source.group_id is None and source.rollout_id is None

    def test_clone_for_attempt_enforces_mm_ownership_and_unexecuted_source(self):
        # 行为：mm_info=None 传 share=True 收敛为 False；已共享源禁止降级；带 routed_experts 的已执行源拒绝克隆。
        import numpy as np

        text = RolloutState(message=[])
        assert (
            text.clone_for_attempt(group_id=0, rollout_id=0, session_id=0, share_mm_info=True).mm_info_shared is False
        )

        # 未共享的独占源允许显式派生非共享克隆，所有权随克隆体转移。
        unshared = RolloutState(message=[], mm_info={"pixel_values": np.ones((2, 4), dtype=np.float32)})
        private = unshared.clone_for_attempt(group_id=0, rollout_id=1, session_id=1, share_mm_info=False)
        assert private.mm_info_shared is False and unshared.mm_info_shared is False

        shared = RolloutState(message=[], mm_info={"pixel_values": np.ones((2, 4), dtype=np.float32)})
        shared.clone_for_attempt(group_id=0, rollout_id=2, session_id=2)
        with pytest.raises(ValueError, match="unshared Attempt"):
            shared.clone_for_attempt(group_id=0, rollout_id=3, session_id=3, share_mm_info=False)

        executed = RolloutState(message=[], routed_experts=np.ones((2, 2), dtype=np.float32))
        with pytest.raises(ValueError, match="without routed_experts"):
            executed.clone_for_attempt(group_id=0, rollout_id=4, session_id=4)

    def test_legacy_pickle_without_mm_info_shared_defaults_false(self):
        # 行为：旧版 pickle 缺少 mm_info_shared 字段，反序列化后默认 False 且清理/克隆路径不再抛 AttributeError。
        import pickle

        legacy = pickle.loads(pickle.dumps(RolloutState(message=[], prompt_ids=[1, 2])))
        legacy.__dict__.pop("mm_info_shared", None)
        restored = pickle.loads(pickle.dumps(legacy))

        assert restored.mm_info_shared is False
        free_rollout_state_refs(restored)
        clone = restored.clone_for_attempt(group_id=0, rollout_id=1, session_id=1)
        assert clone.mm_info_shared is False


class TestSharedMmInfoRefOwnership:
    """mm_info 共享/私有 Ray Ref 的释放护栏：单份 discard 不误杀 sibling，私有 Ref 正常释放。"""

    def test_single_discard_keeps_sibling_pixel_ref_and_private_sample_releases_its_own(self, monkeypatch):
        # 行为：同组 sibling 共享的像素 Ray Ref 不因单份 discard 被释放；独占 mm_info 的样本正常释放自己的 Ref。
        import numpy as np
        import ray

        freed: list[ray.ObjectRef] = []
        monkeypatch.setattr(ray, "put", lambda value: ray.ObjectRef.from_random())
        monkeypatch.setattr(ray._private.internal_api, "free", lambda refs, local_only=False: freed.extend(refs))

        class _OneShotDataLoader:
            def __len__(self):
                return 1

            def __iter__(self):
                return iter(
                    [
                        [
                            RolloutState(
                                message=[],
                                mm_info={
                                    "pixel_values": np.ones((2, 4), dtype=np.float32),
                                    "image_grid_thw": np.array([[1, 2, 2]], dtype=np.int64),
                                },
                            )
                        ]
                    ]
                )

            def set_epoch(self, epoch):
                pass

        async def scenario():
            sampler = sampler_module.Sampler(
                dataloader=_OneShotDataLoader(),
                prompt_repeat_k=2,
                replay_buffer=SyncReplayBufferConfig().build(),
            )
            group = await sampler.sample("mm_task")
            shared_ref = group[0].mm_info["pixel_values"]
            assert group[1].mm_info["pixel_values"] is shared_ref
            assert all(state.mm_info_shared for state in group)

            discard_rollout_state(group[0])
            # 仅解绑本份共享引用：既未显式释放 Ray Ref，也未清空 sibling 仍在使用的像素与网格。
            assert freed == []
            assert group[0].mm_info is None and group[0].mm_info_shared is False
            assert group[1].mm_info["pixel_values"] is shared_ref
            assert group[1].mm_info["image_grid_thw"].tolist() == [[1, 2, 2]]

            # 独占 mm_info 的样本在 discard 时正常释放自己的 ObjectRef。
            private = RolloutState(message=[], mm_info={"pixel_values": np.ones((2, 4), dtype=np.float32)})
            put_to_ray(private)
            private_ref = private.mm_info["pixel_values"]
            discard_rollout_state(private)
            assert freed == [private_ref]

        asyncio.run(scenario())

    def test_k1_reused_source_discard_preserves_template_pixels(self, monkeypatch):
        # K=1 且 dataloader 复用源模板时，丢弃 Attempt 不得释放源模板下一次采样仍要使用的像素 Ref。
        import numpy as np
        import ray

        freed: list[ray.ObjectRef] = []
        monkeypatch.setattr(ray, "put", lambda value: ray.ObjectRef.from_random())
        monkeypatch.setattr(ray._private.internal_api, "free", lambda refs, local_only=False: freed.extend(refs))
        source = RolloutState(message=[], mm_info={"pixel_values": np.ones((2, 4), dtype=np.float32)})

        class _ReusingDataLoader:
            def __len__(self):
                return 2

            def __iter__(self):
                return iter([[source], [source]])

            def set_epoch(self, epoch):
                pass

        async def scenario():
            sampler = sampler_module.Sampler(
                dataloader=_ReusingDataLoader(),
                prompt_repeat_k=1,
                replay_buffer=SyncReplayBufferConfig().build(),
            )
            [first] = await sampler.sample("mm_task")
            pixel_ref = first.mm_info["pixel_values"]
            assert first.mm_info_shared is True and source.mm_info_shared is True

            discard_rollout_state(first)

            assert freed == []
            assert source.mm_info["pixel_values"] is pixel_ref
            [second] = await sampler.sample("mm_task")
            assert second.mm_info["pixel_values"] is pixel_ref
            assert second.mm_info_shared is True

        asyncio.run(scenario())

    def test_discarding_source_template_keeps_sibling_pixels(self, monkeypatch):
        # 行为：克隆共享 mm_info 后丢弃源模板，只解绑模板引用而不释放或清空克隆体仍在使用的像素 Ref。
        import numpy as np
        import ray

        freed: list[ray.ObjectRef] = []
        monkeypatch.setattr(ray, "put", lambda value: ray.ObjectRef.from_random())
        monkeypatch.setattr(ray._private.internal_api, "free", lambda refs, local_only=False: freed.extend(refs))

        source = RolloutState(message=[], mm_info={"pixel_values": np.ones((2, 4), dtype=np.float32)})
        put_to_ray(source)
        shared_ref = source.mm_info["pixel_values"]
        group = [source.clone_for_attempt(group_id=0, rollout_id=i, session_id=i) for i in range(3)]
        assert source.mm_info_shared is True

        discard_rollout_state(source)
        assert source.mm_info is None and source.mm_info_shared is False
        assert freed == []
        assert all(clone.mm_info["pixel_values"] is shared_ref for clone in group)

    def test_trace_segment_rebuild_replaces_shared_media_with_release_owned_pixels(self, monkeypatch):
        # 行为：轨迹段重算私有 mm_info 后清除共享标记，discard 释放的是本段私有像素 Ref。
        import base64
        import io

        import ray
        import torch
        from PIL import Image

        from xtuner.v1.rl.agent_loop.trial_agent_loop.multimodal import attach_trace_multimodal_inputs

        freed: list[ray.ObjectRef] = []
        monkeypatch.setattr(ray, "put", lambda value: ray.ObjectRef.from_random())
        monkeypatch.setattr(ray._private.internal_api, "free", lambda refs, local_only=False: freed.extend(refs))

        buffer = io.BytesIO()
        Image.new("RGB", (8, 8), "red").save(buffer, format="PNG")
        uri = "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()

        class _ImageProcessor:
            merge_size = 2

            def __call__(self, *, images, return_tensors):
                return {
                    "pixel_values": torch.ones((4 * len(images), 3)),
                    "image_grid_thw": torch.tensor([[1, 2, 2]] * len(images)),
                }

        processor = SimpleNamespace(
            image_token_id=99,
            image_processor=_ImageProcessor(),
            create_mm_token_type_ids=lambda ids: [[int(token == 99) for token in ids[0]]],
        )
        dataset_ref = ray.ObjectRef.from_random()
        part = RolloutState(
            message=[],
            mm_info={"pixel_values": dataset_ref},
            mm_info_shared=True,
            extra_fields={"image_data": ["dataset-uri"], "train_prompt_ids": [10, 99, 11]},
        )

        attach_trace_multimodal_inputs(part, {"prompt_ids": [10, 99, 11], "image_data": [uri]}, processor)

        assert part.mm_info_shared is False
        assert part.mm_info["pixel_values"] is not dataset_ref
        private_ref = part.mm_info["pixel_values"]
        discard_rollout_state(part)
        assert freed == [private_ref]
