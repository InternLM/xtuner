"""Fresh samples own identities; replay keeps the existing Attempt identity."""

import asyncio
import json

import pytest
from tokenizers import Tokenizer
from tokenizers.models import WordLevel

from transformers import PreTrainedTokenizerFast
from xtuner.v1.data_proto.rl_data import Status
from xtuner.v1.datasets.config import DataloaderConfig, DatasetConfig
from xtuner.v1.datasets.rl_tokenize_fn import RLTextTokenizeFnConfig
from xtuner.v1.rl.agent_loop_manager import sampler as sampler_module
from xtuner.v1.rl.agent_loop_manager.sampler import SamplerConfig
from xtuner.v1.rl.replay_buffer import SyncReplayBufferConfig


@pytest.mark.parametrize("deterministic", [False, True])
def test_sampler_assigns_fresh_ids_and_preserves_replay_and_resume(tmp_path, monkeypatch, deterministic):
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
