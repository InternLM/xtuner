"""Real-processor RL prompt production, including image/video modality IDs."""

import copy
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pytest
import ray
from PIL import Image

from transformers import AutoTokenizer
from xtuner.v1.data_proto.messages.glm53_chat import render_glm53_chat
from xtuner.v1.data_proto.rl_data import Status
from xtuner.v1.datasets.mllm_tokenize_fn.glm53_vl_tokenize_fn import Glm53VLTokenizeFnConfig
from xtuner.v1.datasets.rl_tokenize_fn import RLGlm53VLTokenizeFnConfig
from xtuner.v1.model.compose.glm53 import Glm53BaseConfig
from xtuner.v1.rl.agent_loop.agent_loop import AgentLoop
from xtuner.v1.rl.agent_loop_manager.sampler import put_to_ray
from xtuner.v1.rl.distillation import DistillationConfig, DistillationTrainerAdapter, TrainTeacherConfig
from xtuner.v1.rl.distillation.train_teacher_manager import TrainTeacherManager
from xtuner.v1.rl.loss import DistillationLossConfig
from xtuner.v1.rl.trainer.controller import TrainingController
from xtuner.v1.rl.trainer.pack import RankPlan
from xtuner.v1.rl.trainer.train_batch import TrainBatch, resolve_mm_inputs


@pytest.fixture(scope="module")
def tokenizer():
    model_path = os.environ.get("GLM_5_3_FLASH_PATH")
    if not model_path:
        pytest.skip("Set GLM_5_3_FLASH_PATH to test the real GLM53 processor")
    return AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)


class TestRLGlm53VLTokenize:
    @pytest.mark.parametrize("media", ["text", "image", "video"])
    def test_real_producer_to_teacher(self, media: str, tokenizer, tmp_path: Path, monkeypatch) -> None:
        image_path = tmp_path / "image.png"
        Image.new("RGB", (112, 112), (20, 50, 80)).save(image_path)
        content = [{"type": "text", "text": "Describe this."}]
        if media == "image":
            content.insert(0, {"type": "image", "image": {"url": image_path.name, "image_wh": [112, 112]}})
        elif media == "video":
            frames = tmp_path / "frames"
            frames.mkdir()
            for i in range(4):
                Image.new("RGB", (112, 112), (i * 30, 20, 50)).save(frames / f"{i:08d}.jpg")
            content.insert(
                0,
                {
                    "type": "video",
                    "video": {"url": "frames/", "image_wh": [112, 112], "origin_video_length": 4, "origin_fps": 2.0},
                },
            )
        item = {"prompt": [{"role": "user", "content": content}], "data_source": "vl", "extra_info": {"tag": 1}}
        original = copy.deepcopy(item)
        fn = RLGlm53VLTokenizeFnConfig(processor_path=os.environ["GLM_5_3_FLASH_PATH"]).build(tokenizer)
        fn.set_state("cache")
        cached = fn(item, media_root=str(tmp_path))
        fn.set_state("runtime")
        state = fn(item, media_root=str(tmp_path))
        assert item == original
        prompt = state.extra_fields["train_prompt_ids"]
        assert state.num_tokens == cached["num_tokens"] == len(prompt)
        mm_ids = state.mm_info["mm_token_type_ids"]
        assert mm_ids.shape == (1, len(prompt))
        expected_modality = {"text": 0, "image": 1, "video": 2}[media]
        assert int(mm_ids.max()) == expected_modality
        if media != "text":
            grid = state.mm_info["image_grid_thw" if media == "image" else "video_grid_thw"]
            assert (mm_ids == expected_modality).sum() == np.prod(grid, axis=1).sum() // fn.merge_unit
        state.status = Status.COMPLETED
        state.response = "fixed response"
        state.response_ids = [10, 11, 12]
        state.logprobs = [-0.1] * 3
        state.reward = {"score": 1.0}
        loop = SimpleNamespace(logger=Mock(), tokenizer=tokenizer)
        assert AgentLoop.canonicalize_train_fields(loop, [state]) == [state]
        assert state.status == Status.COMPLETED
        assert state.train_meta.prompt_length == len(prompt)
        assert state.num_tokens == len(prompt) + 2
        state.extra_fields["origin_data_source"] = "vl"
        adapter = DistillationTrainerAdapter(
            DistillationConfig(
                loss_config=DistillationLossConfig(policy_loss_cfg={"loss_type": "vanilla"}),
                teachers=[
                    TrainTeacherConfig(
                        name="teacher",
                        model_path=os.environ["GLM_5_3_FLASH_PATH"],
                        model_cfg=Glm53BaseConfig.from_hf(os.environ["GLM_5_3_FLASH_PATH"]),
                    )
                ],
                data_source_teacher_map={"vl": "teacher"},
            )
        )
        # Real ObjectRefs with an in-memory store exercise the current worker materialization path.
        store = {}

        def put(value):
            ref = ray.ObjectRef.from_random()
            store[ref] = value
            return ref

        monkeypatch.setattr(ray, "put", put)
        monkeypatch.setattr(ray, "get", lambda refs: [store[ref] for ref in refs])
        put_to_ray(state)
        prepared = TrainingController([], distillation=adapter)._prepare_rollout_items([[state]], rollout_idx=0)
        batch = TrainBatch(
            prepared["rollout_items"],
            RankPlan(global_indices=(0,), steps=(((0,),),)),
            prepared["batch_attr"],
            adapter,
            pack_max_length=len(prompt) + 5,
            model_cfg=SimpleNamespace(),
            teacher_loss_keys=["teacher_indices"],
            distillation_config=None,
        )
        packed_batch = batch.materialize((0,)).full_data
        packed = packed_batch["seq_ctx"]
        assert packed.input_ids.tolist() == [prompt + [10, 11, 0, 0, 0]]
        resolve_mm_inputs(packed)
        # Each worker stage must be able to re-materialize the same pristine source refs.
        repeated = batch.materialize((0,)).full_data["seq_ctx"]
        resolve_mm_inputs(repeated)
        for field in ("pixel_values", "pixel_values_videos"):
            values = getattr(packed, field)
            if values is not None:
                np.testing.assert_array_equal(getattr(repeated, field).numpy(), values.numpy())
        assert packed_batch["teacher_indices"][0, -3:].tolist() == [-1] * 3
        teacher = TrainTeacherManager.construct_teacher_seq_ctx(packed, is_composed=True)
        assert teacher.mm_token_type_ids.shape == teacher.input_ids.shape
        np.testing.assert_array_equal(teacher.mm_token_type_ids[0, : len(prompt)], mm_ids[0])
        assert teacher.mm_token_type_ids[0, -5:].tolist() == [0] * 5
        if media == "image":
            assert state.prompt_ids.count(fn.processor.image_token_id) == 1
            assert state.extra_fields["image_data"] == [str(image_path)]
        if media == "video":
            assert state.prompt_ids.count(fn.processor.video_token_id) == 1
            assert state.extra_fields["video_data"] == [str(tmp_path / "frames") + "/"]

    def test_cache_filters_full_prompt_instead_of_truncating(self, tokenizer) -> None:
        config = RLGlm53VLTokenizeFnConfig(processor_path=os.environ["GLM_5_3_FLASH_PATH"], max_length=2)
        fn = config.build(tokenizer)
        item = {"prompt": [{"role": "user", "content": "A long enough prompt."}], "data_source": "text"}
        fn.set_state("cache")
        assert fn(item)["num_tokens"] == 0
        fn.set_state("runtime")
        with pytest.raises(ValueError, match="exceeds max_length"):
            fn(item)

    def test_data_uri_end_to_end_valid_and_malformed(self, tokenizer) -> None:
        import base64
        import io

        buf = io.BytesIO()
        Image.new("RGB", (112, 112), (20, 50, 80)).save(buf, format="PNG")
        valid_uri = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
        malformed_uri = "data:image/png;base64,not_valid_base64!!!"
        fn = RLGlm53VLTokenizeFnConfig(processor_path=os.environ["GLM_5_3_FLASH_PATH"]).build(tokenizer)
        fn.set_state("runtime")

        def _make_item(uri: str) -> dict:
            return {
                "prompt": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image", "image": {"url": uri}},
                            {"type": "text", "text": "Describe this."},
                        ],
                    }
                ],
                "data_source": "vl",
            }

        ok_state = fn(_make_item(valid_uri))
        assert ok_state.status == Status.INIT
        assert ok_state.extra_fields["image_data"] == [valid_uri]
        bad_state = fn(_make_item(malformed_uri))
        assert bad_state.status == Status.FAILED
        assert "Invalid image data URI:" in bad_state.error_msg

    def test_rl_tokenize_renders_once_and_matches_baseline(self, tokenizer, tmp_path: Path) -> None:
        import xtuner.v1.datasets.mllm_tokenize_fn.glm53_vl_codec as codec_module

        image_path = tmp_path / "img.png"
        Image.new("RGB", (112, 112), (10, 20, 30)).save(image_path)
        frames = tmp_path / "frames"
        frames.mkdir()
        for i in range(4):
            Image.new("RGB", (112, 112), (i * 30, 20, 50)).save(frames / f"{i:08d}.jpg")

        tools = [
            {
                "type": "function",
                "function": {
                    "name": "lookup_weather",
                    "description": "Get weather for a city",
                    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
                },
            }
        ]
        samples = [
            {
                "prompt": [{"role": "user", "content": [{"type": "text", "text": "First text prompt."}]}],
                "data_source": "text",
            },
            {
                "prompt": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image", "image": {"url": image_path.name, "image_wh": [112, 112]}},
                            {"type": "text", "text": "Second image prompt."},
                        ],
                    }
                ],
                "data_source": "vl",
            },
            {
                "prompt": [
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "video",
                                "video": {
                                    "url": "frames/",
                                    "image_wh": [112, 112],
                                    "origin_video_length": 4,
                                    "origin_fps": 2.0,
                                },
                            },
                            {"type": "text", "text": "Third video prompt."},
                        ],
                    }
                ],
                "data_source": "vl",
            },
            {
                "prompt": {
                    "messages": [
                        {"role": "user", "content": "Check Shanghai weather."},
                        {"role": "assistant", "content": "Let me look it up."},
                        {"role": "user", "content": "Thanks, also check Beijing."},
                    ],
                    "tools": tools,
                },
                "data_source": "tool",
            },
        ]

        model_path = os.environ["GLM_5_3_FLASH_PATH"]
        fn = RLGlm53VLTokenizeFnConfig(processor_path=model_path).build(tokenizer)
        baseline = Glm53VLTokenizeFnConfig(processor_path=model_path, add_generation_prompt=True).build(tokenizer)
        baseline.set_state("runtime")

        seen_raw_prompts: list[str] = []
        for item in samples:
            # Interleave cache -> runtime on the same instance to ensure no stale raw_prompt capture leaks.
            fn.set_state("cache")
            cached = fn(item, media_root=str(tmp_path))

            fn.set_state("runtime")
            with patch.object(codec_module, "render_glm53_chat", wraps=render_glm53_chat) as spy:
                state = fn(item, media_root=str(tmp_path))
            assert spy.call_count == 1

            # Independent baseline via the public renderer on a fresh copy.
            prompt_copy = copy.deepcopy(item["prompt"])
            sft_item = (
                {"messages": prompt_copy["messages"], "tools": prompt_copy.get("tools")}
                if isinstance(prompt_copy, dict)
                else {"messages": prompt_copy, "tools": item.get("tools")}
            )
            expected_raw, _ = render_glm53_chat(
                copy.deepcopy(sft_item["messages"]), tools=sft_item.get("tools"), add_generation_prompt=True
            )
            expected_sft = baseline(copy.deepcopy(sft_item), media_root=str(tmp_path))

            assert state.extra_fields["raw_prompt"] == expected_raw
            assert state.prompt_ids == tokenizer.encode(expected_raw, add_special_tokens=False)
            assert state.extra_fields["train_prompt_ids"] == expected_sft["input_ids"]
            assert state.num_tokens == cached["num_tokens"] == expected_sft["num_tokens"]
            seen_raw_prompts.append(state.extra_fields["raw_prompt"])

        # All consecutive samples on the same instance produced distinct prompts.
        assert len(set(seen_raw_prompts)) == len(samples)

    def test_rl_tokenize_reentrant_calls_do_not_contaminate_raw_prompt(self, tokenizer) -> None:
        model_path = os.environ["GLM_5_3_FLASH_PATH"]
        fn = RLGlm53VLTokenizeFnConfig(processor_path=model_path).build(tokenizer)
        fn.set_state("runtime")

        item_a = {"prompt": [{"role": "user", "content": "Prompt Alpha"}], "data_source": "text"}
        item_b = {"prompt": [{"role": "user", "content": "Prompt Beta"}], "data_source": "text"}

        expected_a = fn(item_a).extra_fields["raw_prompt"]
        expected_b = fn(item_b).extra_fields["raw_prompt"]
        assert expected_a != expected_b

        inner_states = []
        reentered = False
        orig_render = fn.codec.render

        def reentrant_render(*args, **kwargs):
            nonlocal reentered
            if not reentered:
                reentered = True
                inner_states.append(fn(item_b))
            return orig_render(*args, **kwargs)

        with patch.object(fn.codec, "render", side_effect=reentrant_render):
            outer_state = fn(item_a)

        assert len(inner_states) == 1
        assert inner_states[0].extra_fields["raw_prompt"] == expected_b
        assert outer_state.extra_fields["raw_prompt"] == expected_a
        assert outer_state.prompt_ids == tokenizer.encode(expected_a, add_special_tokens=False)

    def test_rl_hash_matches_sft_across_options_and_explicit_override(self, tokenizer) -> None:
        # 覆盖所有影响 cache 的参数组合、显式 hash 以及状态切换下的 hash 幂等性。
        model_path = os.environ["GLM_5_3_FLASH_PATH"]
        option_sets = (
            {},
            {"min_pixels": 64, "max_pixels": 512, "max_length": 4096},
            {"fps": 4.0, "max_frames": 16},
            {
                "system_message": "sys",
                "max_length": 4096,
                "llm_pack_weight": 0.5,
                "visual_pack_weight": 2.0,
            },
            {"reasoning_effort": "low", "enable_thinking": False},
            {"hash": "explicit-tag"},
        )
        for options in option_sets:
            sft = Glm53VLTokenizeFnConfig(processor_path=model_path, add_generation_prompt=True, **options).build(
                tokenizer, tokenizer_hash="tok123"
            )
            rl = RLGlm53VLTokenizeFnConfig(processor_path=model_path, **options).build(
                tokenizer, tokenizer_hash="tok123"
            )
            assert rl.hash() == "rl_glm53_vl_v1_" + sft.hash()
            assert rl.hash() == rl.hash()
            rl.set_state("cache")
            assert rl.hash() == "rl_glm53_vl_v1_" + sft.hash()

    def test_cache_does_not_swallow_unexpected_not_implemented(self, tokenizer) -> None:
        # codec.inspect 内部未实现分支属于代码缺陷，cache 必须原样上抛而不是报 0 丢弃整条数据。
        fn = RLGlm53VLTokenizeFnConfig(processor_path=os.environ["GLM_5_3_FLASH_PATH"]).build(tokenizer)
        fn.set_state("cache")
        item = {"prompt": [{"role": "user", "content": "hi"}], "data_source": "text"}
        with patch.object(fn.codec, "inspect", side_effect=NotImplementedError("unexpected processor branch")):
            with pytest.raises(NotImplementedError, match="unexpected processor branch"):
                fn(item)

    def test_runtime_max_length_overflow_bypasses_failed_image_fallback(self, tokenizer, monkeypatch) -> None:
        # 超长是过滤契约错误，不是坏图：ValueError 必须绕过 failed_image_rollout 直接暴露。
        fn = RLGlm53VLTokenizeFnConfig(processor_path=os.environ["GLM_5_3_FLASH_PATH"], max_length=2).build(tokenizer)
        fn.set_state("runtime")
        fallback = Mock()
        monkeypatch.setattr("xtuner.v1.datasets.rl_tokenize_fn.glm53_vl_tokenize_fn.failed_image_rollout", fallback)
        item = {"prompt": [{"role": "user", "content": "A long enough prompt."}], "data_source": "text"}
        with pytest.raises(ValueError, match="exceeds max_length"):
            fn(item)
        fallback.assert_not_called()

    def test_rl_concurrent_calls_do_not_cross_contaminate(self, tokenizer, tmp_path: Path) -> None:
        # 同一 RL 实例并发渲染不同图片：raw_prompt/image_data/像素签名必须与各自输入一致。
        sizes = [(56, 84), (112, 56), (84, 112), (112, 112)]
        for index, (width, height) in enumerate(sizes):
            Image.new("RGB", (width, height), (index * 40, 20, 60)).save(tmp_path / f"img-{index}.png")

        def item(index: int) -> dict:
            return {
                "prompt": [
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "image",
                                "image": {"url": f"img-{index}.png", "image_wh": list(sizes[index])},
                            },
                            {"type": "text", "text": f"concurrent sample-{index}"},
                        ],
                    }
                ],
                "data_source": "vl",
            }

        fn = RLGlm53VLTokenizeFnConfig(processor_path=os.environ["GLM_5_3_FLASH_PATH"]).build(tokenizer)
        fn.set_state("runtime")
        expected = [fn(item(index), media_root=str(tmp_path)) for index in range(len(sizes))]

        with ThreadPoolExecutor(max_workers=8) as pool:
            results = list(
                pool.map(lambda index: fn(item(index), media_root=str(tmp_path)), list(range(len(sizes))) * 4)
            )

        for repeat in range(4):
            for index, reference in enumerate(expected):
                state = results[repeat * len(sizes) + index]
                assert state.extra_fields["raw_prompt"] == reference.extra_fields["raw_prompt"]
                assert f"concurrent sample-{index}" in state.extra_fields["raw_prompt"]
                assert state.extra_fields["image_data"] == [str(tmp_path / f"img-{index}.png")]
                assert state.prompt_ids == reference.prompt_ids
                assert state.extra_fields["train_prompt_ids"] == reference.extra_fields["train_prompt_ids"]
                np.testing.assert_array_equal(state.mm_info["pixel_values"], reference.mm_info["pixel_values"])

    def test_enable_thinking_false_rejected(self, tokenizer) -> None:
        # 官方模板会静默忽略 enable_thinking；RL 的 cache/runtime 都必须在渲染器断言处暴露。
        fn = RLGlm53VLTokenizeFnConfig(processor_path=os.environ["GLM_5_3_FLASH_PATH"], enable_thinking=False).build(
            tokenizer
        )
        item = {"prompt": [{"role": "user", "content": "hi"}], "data_source": "text"}
        for state in ("runtime", "cache"):
            fn.set_state(state)
            with pytest.raises(AssertionError, match="enable_thinking"):
                fn(item)
