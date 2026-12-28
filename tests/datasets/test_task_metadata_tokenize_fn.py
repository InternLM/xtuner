"""Agent RL 轻量任务元数据 tokenizer 的公开行为。

TestTaskMetadataTokenizeCache
    test_cache_returns_placeholder_without_decoding_images   cache 阶段坏图路径零解码
TestTaskMetadataTokenizeRuntime
    test_runtime_passes_task_metadata_without_tokenizing      runtime 透传 task/extra_info，零分词
    test_data_source_mapping_is_applied                       数据源到评分器的映射可配置
    test_dict_prompt_with_tools_is_supported                  dict 形态 prompt/tools 深拷贝透传
    test_extra_info_none_and_invalid                          extra_info=None 归一为 {}，非 dict 报错
    test_missing_data_judger_mapping_key_raises               评分器映射缺 key 快速失败
TestTaskMetadataTokenizeProtocol
    test_declares_cachable_protocol_and_stable_hash           缓存协议与固定 hash
    test_config_forbids_unknown_fields                        配置 extra="forbid"
TestTaskMetadataTokenizeDataset
    test_vlm_jsonl_cache_and_runtime_never_decode             VLMJsonlDataset 端到端 cache+runtime 零解码
"""

import json
from unittest.mock import Mock

import pytest
from PIL import Image
from pydantic import ValidationError

from xtuner.v1.data_proto.rl_data import RolloutState
from xtuner.v1.datasets.rl_tokenize_fn import TaskMetadataTokenizeFnConfig
from xtuner.v1.datasets.utils import CachableTokenizeFunction
from xtuner.v1.datasets.vlm_jsonl import VLMJsonlDataset


@pytest.fixture
def tokenizer():
    return Mock()


def task_item() -> dict:
    return {
        "data_source": "gdp_pdf",
        "prompt": [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": {"url": "broken.png", "image_wh": [112, 112]}},
                    {"type": "text", "text": "solve"},
                ],
            }
        ],
        "reward_model": {"ground_truth": "x"},
        "extra_info": {
            "task": {"key": ["gdp", "1"], "instruction": "solve", "data": {}, "resources": None},
            "tag": 1,
        },
    }


class TestTaskMetadataTokenizeCache:
    def test_cache_returns_placeholder_without_decoding_images(self, tokenizer, monkeypatch) -> None:
        # cache 只返回可通过 num_tokens>0 过滤的占位长度；坏图路径不触发任何 PIL 解码。
        open_mock = Mock(side_effect=AssertionError("cache must not decode images"))
        monkeypatch.setattr(Image, "open", open_mock)
        fn = TaskMetadataTokenizeFnConfig().build(tokenizer)
        fn.set_state("cache")
        item = task_item()
        item["prompt"][0]["content"][0]["image"]["url"] = "data:image/png;base64,not-an-image"
        ret = fn(item)
        assert ret == {"num_tokens": 1, "proxy_attn_flops": 1.0}
        open_mock.assert_not_called()
        tokenizer.assert_not_called()


class TestTaskMetadataTokenizeRuntime:
    def test_runtime_passes_task_metadata_without_tokenizing(self, tokenizer, monkeypatch) -> None:
        # runtime 只把 task 与 extra_info 装进 RolloutState，prompt_ids/mm_info 留给在线分词。
        open_mock = Mock(side_effect=AssertionError("runtime must not decode images"))
        monkeypatch.setattr(Image, "open", open_mock)
        fn = TaskMetadataTokenizeFnConfig().build(tokenizer)
        fn.set_state("runtime")
        item = task_item()
        state = fn(item)
        assert isinstance(state, RolloutState)
        assert state.message == item["prompt"]
        assert state.data_source == "gdp_pdf"
        assert state.reward_model == {"ground_truth": "x"}
        assert state.extra_fields == {
            "task": item["extra_info"]["task"],
            "tag": 1,
            "origin_data_source": "gdp_pdf",
        }
        assert state.prompt_ids is state.mm_info is state.num_tokens is None
        open_mock.assert_not_called()
        tokenizer.assert_not_called()
        tokenizer.encode.assert_not_called()
        tokenizer.apply_chat_template.assert_not_called()

    def test_data_source_mapping_is_applied(self, tokenizer) -> None:
        # 配置评分器映射时，data_source 使用映射后的分支权重；原数据源仍保留在 extra_fields。
        fn = TaskMetadataTokenizeFnConfig(data_judger_mapping={"gdp_pdf": {"judge_a": 0.5}}).build(tokenizer)
        fn.set_state("runtime")
        state = fn(task_item())
        assert state.data_source == {"judge_a": 0.5}
        assert state.extra_fields["origin_data_source"] == "gdp_pdf"

    def test_dict_prompt_with_tools_is_supported(self, tokenizer) -> None:
        # XTuner 标准 dict prompt：messages/tools 均深拷贝透传，调用方数据行不被别名修改。
        fn = TaskMetadataTokenizeFnConfig().build(tokenizer)
        fn.set_state("runtime")
        tools = [{"type": "function", "function": {"name": "lookup"}}]
        messages = [{"role": "user", "content": "hi"}]
        item = task_item()
        item["prompt"] = {"messages": messages, "tools": tools}
        item["reward_model"] = {"ground_truth": "x"}
        state = fn(item)
        assert state.message == messages
        assert state.tools == tools
        assert state.reward_model == {"ground_truth": "x"}

        state.message.append({"role": "assistant", "content": "mutated"})
        state.tools[0]["function"]["name"] = "mutated"
        state.reward_model["ground_truth"] = "mutated"
        state.extra_fields["task"]["key"].append("mutated")
        assert item["prompt"] == {"messages": messages, "tools": tools}
        assert item["reward_model"] == {"ground_truth": "x"}
        assert item["extra_info"]["task"]["key"] == ["gdp", "1"]

    def test_extra_info_none_and_invalid(self, tokenizer) -> None:
        # JSONL 的 "extra_info": null 归一为 {}；其它非 dict 值必须暴露配置/数据错误。
        fn = TaskMetadataTokenizeFnConfig().build(tokenizer)
        fn.set_state("runtime")
        item = task_item()
        item["extra_info"] = None
        state = fn(item)
        assert state.extra_fields == {"origin_data_source": "gdp_pdf"}
        item["extra_info"] = ["not", "a", "dict"]
        with pytest.raises(TypeError, match="dict extra_info"):
            fn(item)

    def test_missing_data_judger_mapping_key_raises(self, tokenizer) -> None:
        # 配置了评分器映射却缺当前 data_source：必须在装载期快速失败，不能静默写 None。
        fn = TaskMetadataTokenizeFnConfig(data_judger_mapping={"other": {"judge": 1.0}}).build(tokenizer)
        fn.set_state("runtime")
        with pytest.raises(KeyError, match="data_judger_mapping"):
            fn(task_item())


class TestTaskMetadataTokenizeProtocol:
    def test_declares_cachable_protocol_and_stable_hash(self, tokenizer) -> None:
        # 与 JsonlDataset 的缓存协议兼容；输出为常量，hash 与 tokenizer/数据内容无关。
        fn = TaskMetadataTokenizeFnConfig().build(tokenizer)
        assert isinstance(fn, CachableTokenizeFunction)
        assert fn.supports_fake_data_fallback is False
        fn.set_state("cache")
        assert fn.state == "cache"
        assert fn.hash() == fn.hash() == "TaskMetadataTokenizeFn_v1"

    def test_config_forbids_unknown_fields(self) -> None:
        # 配置模型 extra="forbid"：拼写错误必须立刻暴露，不能静默忽略。
        with pytest.raises(ValidationError):
            TaskMetadataTokenizeFnConfig(unknown=1)


class TestTaskMetadataTokenizeDataset:
    def test_vlm_jsonl_cache_and_runtime_never_decode(self, tokenizer, monkeypatch, tmp_path) -> None:
        # 真实 VLMJsonlDataset 的 cache 构建与 runtime 取数都不得因坏图路径触发 PIL 解码。
        open_mock = Mock(side_effect=AssertionError("must not decode"))
        monkeypatch.setattr(Image, "open", open_mock)
        monkeypatch.setenv("XTUNER_TOKENIZE_WORKERS", "1")
        item = task_item()
        item["prompt"][0]["content"][0]["image"]["url"] = "missing-image.png"
        path = tmp_path / "samples.jsonl"
        path.write_text(json.dumps(item) + "\n")
        dataset = VLMJsonlDataset(
            anno_path=str(path),
            tokenize_fn=TaskMetadataTokenizeFnConfig().build(tokenizer),
            media_root=str(tmp_path),
        )
        assert len(dataset) == 1
        state = dataset[0]
        assert isinstance(state, RolloutState)
        assert state.extra_fields["task"] == item["extra_info"]["task"]
        open_mock.assert_not_called()
        tokenizer.assert_not_called()
