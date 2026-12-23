"""Fresh samples own identities; replay keeps the existing Attempt identity."""

import asyncio
import json

import pytest
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel

from transformers import PreTrainedTokenizerFast
from xtuner.v1.data_proto.rl_data import RolloutState, Status
from xtuner.v1.datasets.config import DataloaderConfig, DatasetConfig
from xtuner.v1.datasets.rl_tokenize_fn import RLTextTokenizeFnConfig
from xtuner.v1.rl.agent_loop_manager import sampler as sampler_module
from xtuner.v1.rl.agent_loop_manager.sampler import SamplerConfig
from xtuner.v1.rl.replay_buffer import SyncReplayBufferConfig


@pytest.mark.parametrize("deterministic", [False, True])
@pytest.mark.parametrize("legacy", [False, True])
def test_sampler_assigns_fresh_ids_and_preserves_replay_and_resume(tmp_path, monkeypatch, deterministic, legacy):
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
        assert restored.cur_epoch == 1
        # 轮末恢复后未消费新数据就再次存盘，不能把下一轮再跳过一次。
        restored.save(tmp_path)
        restored.resume(tmp_path)
        assert restored.cur_epoch == 1
        if legacy:
            # 旧快照没有逻辑轮次，整轮偏移取模后为零，首次取样仍应进入第二轮。
            state = torch.load(tmp_path / "dataloader", map_location="cpu")
            state.pop("rollout_next_epoch")
            state["sampler"].pop("at_epoch_start", None)
            state["sampler"].update(step=0, epoch=0)
            torch.save(state, tmp_path / "dataloader")
            restored.resume(tmp_path)
        fresh = await restored.sample("test")
        assert restored.cur_epoch == 1
        assert [part.rollout_id for part in fresh] == [4, 5]
        assert not {part.session_id for part in fresh} & {part.session_id for part in first + second}
        if deterministic:
            assert [part.session_id for part in fresh] == [4, 5]

    asyncio.run(scenario())


@pytest.mark.parametrize("prompt_repeat_k", [1, 3])
def test_sampler_does_not_mutate_reused_source_state(monkeypatch, prompt_repeat_k):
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
        for idx, state in enumerate(group1):
            assert state is not source
            state.message[0]["content"].append({"type": "text", "text": f"mutated-{idx}"})
            state.prompt_ids.append(100 + idx)
            state.extra_fields["train_prompt_ids"].append(200 + idx)
            state.extra_fields["meta"]["turn"] = idx + 1
            state.mm_info["image_grid_thw"][0, 0] = 50 + idx

        # Source state and subsequent groups remain completely uncontaminated.
        assert source.group_id is None
        assert source.rollout_id is None
        assert len(source.message[0]["content"]) == 1
        assert source.prompt_ids == [1, 2, 3]
        assert source.extra_fields["train_prompt_ids"] == [1, 2, 3, 4]
        assert source.extra_fields["meta"]["turn"] == 0
        assert int(source.mm_info["image_grid_thw"][0, 0]) == 1

        group2 = await sampler.sample("mm_task")
        for state in group2:
            assert len(state.message[0]["content"]) == 1
            assert state.prompt_ids == [1, 2, 3]
            assert state.extra_fields["train_prompt_ids"] == [1, 2, 3, 4]
            assert state.extra_fields["meta"]["turn"] == 0
            assert int(state.mm_info["image_grid_thw"][0, 0]) == 1

    asyncio.run(scenario())


@pytest.mark.parametrize("prompt_repeat_k", [1, 3])
def test_sampler_public_entry_isolates_siblings_with_put_to_ray_replay_and_resume(
    tmp_path, monkeypatch, prompt_repeat_k
):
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

        if prompt_repeat_k > 1:
            first, mid, last = group[0], group[1], group[-1]
            # Mutate both first and last siblings in place.
            first.message[0]["content"].append({"type": "text", "text": "first-turn2"})
            first.prompt_ids.append(901)
            first.extra_fields["train_prompt_ids"].append(902)
            first.extra_fields["image_data"].append("first-extra")
            first.extra_fields["meta"]["turn"] = 1
            first.mm_info["image_grid_thw"][0, 0] = 99

            last.message[0]["content"].append({"type": "text", "text": "last-turn2"})
            last.prompt_ids.append(801)
            last.extra_fields["train_prompt_ids"].append(802)
            last.extra_fields["image_data"].append("last-extra")
            last.extra_fields["meta"]["turn"] = 2
            last.mm_info["image_grid_thw"][0, 0] = 88

            # Middle sibling remains completely untouched.
            assert len(mid.message[0]["content"]) == 2
            assert mid.prompt_ids == [10, 11, 12]
            assert mid.extra_fields["train_prompt_ids"] == [10, 11, 12, 13]
            assert mid.extra_fields["image_data"] == [b64_uri]
            assert mid.extra_fields["meta"]["turn"] == 0
            assert int(mid.mm_info["image_grid_thw"][0, 0]) == 1
            # First and last did not alias each other either.
            assert first.prompt_ids == [10, 11, 12, 901]
            assert last.prompt_ids == [10, 11, 12, 801]
            assert first.extra_fields["meta"]["turn"] == 1
            assert last.extra_fields["meta"]["turn"] == 2
        else:
            group[0].message[0]["content"].append({"type": "text", "text": "single-turn2"})
            group[0].prompt_ids.append(777)

        # Replay preserves group state & identities.
        for s in group:
            s.status = Status.COMPLETED
        await buffer.put(group, task_name="mm_task")
        replayed = await sampler.sample("mm_task", group_status=[Status.COMPLETED])
        assert [s.session_id for s in replayed] == [s.session_id for s in group]
        assert replayed[0].prompt_ids == group[0].prompt_ids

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

        # Epoch wraparound yields fresh uncorrupted sample-0.
        epoch2_group = await restored.sample("mm_task")
        assert restored.cur_epoch == 1
        assert epoch2_group[0].message[0]["content"][1]["text"] == "sample-0"
        assert epoch2_group[0].prompt_ids == [10, 11, 12]
        assert len(epoch2_group[0].message[0]["content"]) == 2

    asyncio.run(scenario())
