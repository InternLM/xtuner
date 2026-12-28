"""GLM-5.3-Flash 的 VL TokenizeFn（cache/runtime 双路径），见设计文档 F1。

TestGlm53TokenizeCacheRuntimeParity
    test_glm53_tokenize_cache_runtime_image_parity  图像：cache 预测与 runtime 实算一致
    test_glm53_tokenize_cache_runtime_video_parity  视频：同上
    test_glm53_frame_folder_samples_the_processed_frames  帧文件夹按重采样后的帧取下标
TestGlm53ClearThinking
    test_clear_thinking_true_rejected    VL 链路暂不支持 clear_thinking：True 在构造期断言报错
TestGlm53VisualPlaceholderAndTokenSemantics
    test_glm53_visual_placeholder_count             占位符数量等于 patch 数 / merge_unit
    test_glm53_num_img_tokens_is_per_vit_sequence   num_img_tokens 按 ViT 序列计数
    test_glm53_mm_token_type_ids_alignment          mm_token_type_ids 与 input_ids 等长对齐
TestGlm53MmTokenTypeIdsMatchesProcessorGolden
    test_image_only                                 图像模态标记与 HF processor 一致
    test_video_only                                 视频模态标记与 HF processor 一致
TestGlm53NativeHFInputContract
    test_full_image_input_matches_native_template   完整图像输入与原生模板/processor 一致
    test_enable_thinking_false_rejected             enable_thinking=False 被显式拒绝（jinja 忽略该参数）
    test_video_pixels_and_timestamps_match_native_template  视频像素/时间戳与原生模板一致
TestGlm53MixedMediaAndTruncation
    test_glm53_mixed_media_is_discarded             图文混合视频未支持：cache 警告丢弃、runtime 占位，不中断训练
    test_glm53_visual_truncation_is_dropped         截断会切断视觉跨度时 cache 阶段就丢弃
TestGlm53SingleMediaTokenizeReuse
    test_single_image_reuses_processor_output       单图样本复用 processor 输出（零拷贝）
    test_single_video_reuses_processor_output       单视频样本同上
TestGlm53MediaRoleContract
    test_media_is_collected_from_all_roles           system/assistant/tool 角色的图片也会被收集
    test_media_collection_preserves_input_order     媒体按原始消息顺序收集，与 HF 一致
    test_tool_media_block_is_sorted_before_collection  逆序多媒体回归：收集视图内部按 tool_calls 顺序排序
    test_nested_tool_output_media_is_collected_in_tool_calls_order  嵌套 tool 输出媒体按 tool_calls 顺序收集（#2184 移植）
    test_string_content_parts_are_tolerated         content 列表混排纯字符串不崩溃
TestGlm53DirtyDataDoesNotHalt
    test_bad_image_wh_is_discarded                  image_wh 形状非法：cache 丢弃、runtime 抛错
    test_missing_video_metadata_is_discarded        视频缺元数据：cache 警告丢弃、不挂起 worker
    test_partial_video_metadata_is_discarded        视频只缺 origin_fps 单键：KeyError 走丢弃通道
    test_zero_origin_fps_is_discarded               origin_fps=0：ZeroDivisionError 不逃逸杀 worker
    test_image_geometry_type_error_is_discarded     image_wh 字符串数字：几何预测 TypeError 走丢弃通道
    test_non_mapping_media_value_is_discarded       image 值是字符串：collector TypeError 走丢弃通道
    test_config_error_still_raises_in_cache         配置错误（enable_thinking=False）不被丢弃通道吞掉
    test_non_positive_pixel_limits_rejected_at_config_build  max_pixels/min_pixels<=0 构造期拒绝，不进每样本丢弃通道
    test_literal_image_token_in_pure_text_is_preserved  正文字面标记按普通 BPE 保留
    test_literal_marker_before_media_does_not_capture_expansion  仅展开真实媒体，截断校验仍有效
    test_literal_marker_in_renderer_text_sources_is_preserved  工具和 reasoning 字面量不丢弃
TestGlm53LiteralTokens
    test_all_added_literals_with_media  36 个字面量在纯文本/图片/视频中的编码与 cache/runtime 一致
    test_literal_text_survives_mixed_pack  真实 collator 中只有媒体 patch 占位符被标记为视觉
TestGlm53CacheInvalidation
    test_glm53_cache_invalidates_on_processor_or_pack_change  processor/pack 变化使缓存失效
    test_glm53_hash_covers_every_init_parameter  逐参数 hash 失效 + __init__ 参数分类完备性
TestGlm53SingleRenderAndStatelessness
    test_single_chat_template_render_per_sample  单条样本只渲染一次 chat template
    test_concurrent_codec_renders_do_not_cross_contaminate  codec 并发调用无状态串扰
"""

import base64
import copy
import inspect
import json
import os
import weakref
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from PIL import Image
from pydantic import ValidationError
from tokenizers import Tokenizer

from transformers import AutoProcessor, AutoTokenizer, PreTrainedTokenizerBase
from transformers.video_utils import VideoMetadata
from xtuner.v1.data_proto.messages.glm53_chat import (
    _tokenize_with_loss_mask,
    glm53_tokenize_fn_fastspeed,
    glm53_tokenize_fn_slowspeed,
    render_glm53_chat,
)
from xtuner.v1.datasets.mllm_tokenize_fn import Glm53VLTokenizeFnConfig, Glm53VLTokenizeFunction
from xtuner.v1.datasets.mllm_tokenize_fn.base_mllm_tokenize_fn import collect_image_video_paths_and_extra
from xtuner.v1.datasets.mllm_tokenize_fn.glm53_vl_codec import _expand_marker
from xtuner.v1.datasets.mllm_tokenize_fn.qwen3_vl_utils import sort_frames


GLM_5_3_FLASH_PATH = os.environ["GLM_5_3_FLASH_PATH"]


@pytest.fixture(scope="module")
def ckpt_path():
    if not os.path.isdir(GLM_5_3_FLASH_PATH):
        pytest.fail(f"GLM_5_3_FLASH_PATH not found: {GLM_5_3_FLASH_PATH}")
    return GLM_5_3_FLASH_PATH


@pytest.fixture(scope="module")
def tokenizer(ckpt_path):
    return AutoTokenizer.from_pretrained(ckpt_path, trust_remote_code=True)


@pytest.fixture(scope="module")
def processor(ckpt_path):
    return AutoProcessor.from_pretrained(ckpt_path)


@pytest.fixture()
def tokenize_fn(ckpt_path, tokenizer):
    return Glm53VLTokenizeFnConfig(processor_path=ckpt_path).build(tokenizer, anno_name="test")


@pytest.fixture(scope="module")
def image_fixture(tmp_path_factory):
    path = tmp_path_factory.mktemp("glm53_img") / "img.png"
    Image.new("RGB", (448, 448), color=(120, 30, 200)).save(path)
    return str(path)


@pytest.fixture(scope="module")
def video_fixture(tmp_path_factory):
    video_dir = tmp_path_factory.mktemp("glm53_video") / "video1"
    video_dir.mkdir()
    for i in range(6):
        Image.fromarray(np.full((224, 224, 3), i * 30, dtype=np.uint8)).save(video_dir / f"{i + 1:08d}.jpg")
    return str(video_dir)


def _image_item(image_path: str, width: int = 448, height: int = 448):
    return {
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": {"url": image_path, "image_wh": [width, height]}},
                    {"type": "text", "text": "what is this?"},
                ],
            },
            {"role": "assistant", "content": "a color swatch"},
        ]
    }


def _video_item(
    video_dir: str,
    num_frames: int = 6,
    fps: float = 2.0,
    width: int = 224,
    height: int = 224,
    processed: tuple[int, float] | None = None,
):
    extra = {} if processed is None else {"processed_video_length": processed[0], "processed_fps": processed[1]}
    return {
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "video",
                        "video": {
                            "url": video_dir,
                            "image_wh": [width, height],
                            "origin_video_length": num_frames,
                            "origin_fps": fps,
                            **extra,
                        },
                    },
                    {"type": "text", "text": "describe"},
                ],
            },
            {"role": "assistant", "content": "a gradient video"},
        ]
    }


class TestGlm53TokenizeCacheRuntimeParity:
    def test_glm53_tokenize_cache_runtime_image_parity(self, tokenize_fn, image_fixture):
        item = _image_item(image_fixture)
        tokenize_fn.state = "cache"
        cache_ret = tokenize_fn(item)
        tokenize_fn.state = "runtime"
        runtime_ret = tokenize_fn(item)

        assert cache_ret["num_tokens"] == runtime_ret["num_tokens"] == len(runtime_ret["input_ids"])
        assert cache_ret["num_img_tokens"] == runtime_ret["num_img_tokens"]

    def test_glm53_tokenize_cache_runtime_video_parity(self, tokenize_fn, video_fixture):
        item = _video_item(video_fixture)
        tokenize_fn.state = "cache"
        cache_ret = tokenize_fn(item)
        tokenize_fn.state = "runtime"
        runtime_ret = tokenize_fn(item)

        assert cache_ret["num_tokens"] == runtime_ret["num_tokens"] == len(runtime_ret["input_ids"])
        assert cache_ret["num_img_tokens"] == runtime_ret["num_img_tokens"]

    def test_glm53_frame_folder_samples_the_processed_frames(self, tokenize_fn, video_fixture):
        # 帧文件夹里是重采样之后的视频（此处 6 帧 @2fps），元数据却同时描述了更长的原始视频
        # （180 帧 @30fps）——真实 VLM 数据就是这个形态。之前按原始视频算帧下标，runtime 直接越界，
        # 数据集静默换成 33 token 的假样本，而 cache 仍按原始视频预测长度，打包按错误长度装箱。
        item = _video_item(video_fixture.rstrip("/") + "/", num_frames=180, fps=30.0, processed=(6, 2.0))
        tokenize_fn.state = "cache"
        cache_ret = tokenize_fn(item)
        tokenize_fn.state = "runtime"
        runtime_ret = tokenize_fn(item)

        assert cache_ret["num_tokens"] == runtime_ret["num_tokens"] == len(runtime_ret["input_ids"])
        assert cache_ret["num_img_tokens"] == runtime_ret["num_img_tokens"]


class TestGlm53ClearThinking:
    def test_clear_thinking_true_rejected(self, ckpt_path, tokenizer):
        # VL 训练链路暂不支持 clear_thinking=True（config → fn → render 的接线与 hash 覆盖已
        # 就位，语义开放前以构造期断言守住取值）；render 层的 clear_thinking 语义由纯文本路径
        # 的测试覆盖。
        with pytest.raises(AssertionError, match="clear_thinking"):
            Glm53VLTokenizeFnConfig(processor_path=ckpt_path, clear_thinking=True).build(tokenizer, anno_name="test")


class TestGlm53OSSLoader:
    def test_oss_image_matches_local_and_cache(
        self,
        ckpt_path: str,
        tokenizer: PreTrainedTokenizerBase,
        image_fixture: str,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        client = Mock()
        backend = Mock(return_value=client)
        monkeypatch.setattr("xtuner.v1.datasets.mllm_tokenize_fn.qwen3_vl_utils.get_oss_backend", backend)
        fn = Glm53VLTokenizeFnConfig(
            processor_path=ckpt_path,
            oss_loader_cfg={"backend": "petrel", "backend_kwargs": {"conf_path": "test.conf"}},
        ).build(tokenizer, anno_name="test")
        backend.assert_called_once_with("petrel", conf_path="test.conf")

        local_item = _image_item(image_fixture)
        remote_item = _image_item("img.png")
        client.get.side_effect = {"s3://bucket/img.png": Path(image_fixture).read_bytes()}.__getitem__
        fn.state = "cache"
        cache = fn(remote_item, media_root="s3://bucket/")
        client.get.assert_not_called()
        fn.state = "runtime"
        local = fn(local_item)
        client.get.assert_not_called()
        remote = fn(remote_item, media_root="s3://bucket/")
        assert client.get.called
        assert cache["num_tokens"] == remote["num_tokens"] == local["num_tokens"]
        assert cache["num_img_tokens"] == remote["num_img_tokens"] == local["num_img_tokens"]
        for key in ("input_ids", "labels"):
            assert remote[key] == local[key]
        for key in ("pixel_values", "image_grid_thw", "mm_token_type_ids"):
            assert torch.equal(remote[key], local[key])

    def test_oss_image_requires_loader(self, tokenize_fn: Glm53VLTokenizeFunction) -> None:
        tokenize_fn.state = "runtime"
        with pytest.raises(AssertionError, match="oss_loader_cfg"):
            tokenize_fn(_image_item("s3://bucket/image.png"))

    def test_oss_loader_cfg_does_not_change_cache_hash(
        self, ckpt_path: str, tokenizer: PreTrainedTokenizerBase, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # The media backend only affects runtime reading, never cache-path geometry:
        # a differing hash would silently invalidate every cached length.
        monkeypatch.setattr(
            "xtuner.v1.datasets.mllm_tokenize_fn.qwen3_vl_utils.get_oss_backend", Mock(return_value=Mock())
        )
        plain = Glm53VLTokenizeFnConfig(processor_path=ckpt_path).build(tokenizer, anno_name="test")
        with_oss = Glm53VLTokenizeFnConfig(
            processor_path=ckpt_path,
            oss_loader_cfg={"backend": "petrel", "backend_kwargs": {"conf_path": "test.conf"}},
        ).build(tokenizer, anno_name="test")
        assert plain.hash() == with_oss.hash()


class TestFrameNamingConvention:
    def test_sort_frames_rejects_nonconforming_names(self) -> None:
        with pytest.raises(ValueError, match="naming convention"):
            sort_frames(["cluster:s3://bucket/frames/frame.0068.tonemap.jpg"])


class TestGlm53VisualPlaceholderAndTokenSemantics:
    def test_glm53_visual_placeholder_count(self, tokenize_fn, image_fixture):
        tokenize_fn.state = "runtime"
        ret = tokenize_fn(_image_item(image_fixture))
        image_token_id = tokenize_fn.processor.image_token_id
        placeholder_count = ret["input_ids"].count(image_token_id)
        merge_unit = tokenize_fn.merge_unit
        assert placeholder_count == sum(ret["num_img_tokens"]) // merge_unit

    def test_glm53_num_img_tokens_is_per_vit_sequence(self, tokenize_fn, video_fixture):
        tokenize_fn.state = "runtime"
        ret = tokenize_fn(_video_item(video_fixture))
        grid_t, grid_h, grid_w = ret["video_grid_thw"][0].tolist()
        assert ret["num_img_tokens"] == [grid_h * grid_w] * grid_t
        assert len(ret["num_img_tokens"]) == grid_t  # not one merged t*h*w entry

    def test_glm53_mm_token_type_ids_alignment(self, tokenize_fn, image_fixture):
        tokenize_fn.state = "runtime"
        ret = tokenize_fn(_image_item(image_fixture))
        assert ret["mm_token_type_ids"].shape[-1] == len(ret["input_ids"])
        image_token_id = tokenize_fn.processor.image_token_id
        is_placeholder = torch.tensor([tid == image_token_id for tid in ret["input_ids"]])
        assert (ret["mm_token_type_ids"][0] == 1).equal(is_placeholder & (ret["mm_token_type_ids"][0] == 1))
        assert (ret["mm_token_type_ids"][0][is_placeholder] == 1).all()
        assert (ret["mm_token_type_ids"][0][~is_placeholder] == 0).all()


class TestGlm53MmTokenTypeIdsMatchesProcessorGolden:
    def test_image_only(self, tokenize_fn, processor, image_fixture):
        item = _image_item(image_fixture)
        tokenize_fn.state = "runtime"
        ret = tokenize_fn(item)
        text, _ = render_glm53_chat(item["messages"])
        golden = processor(text=[text], images=[Image.open(image_fixture).convert("RGB")], return_tensors="pt")

        assert golden["input_ids"][0].tolist() == ret["input_ids"]
        assert golden["mm_token_type_ids"][0].tolist() == ret["mm_token_type_ids"][0].tolist()
        assert (golden["mm_token_type_ids"][0] == 2).sum().item() == 0  # image-only: no type-2

    def test_video_only(self, tokenize_fn, processor, video_fixture):
        item = _video_item(video_fixture)
        tokenize_fn.state = "runtime"
        ret = tokenize_fn(item)
        text, _ = render_glm53_chat(item["messages"])

        frames = [Image.open(os.path.join(video_fixture, f)).convert("RGB") for f in sorted(os.listdir(video_fixture))]
        video_tensor = torch.from_numpy(np.stack([np.array(f) for f in frames])).permute(0, 3, 1, 2)
        golden = processor(
            text=[text],
            videos=[video_tensor],
            video_metadata=[VideoMetadata(total_num_frames=6, fps=2.0)],
            return_tensors="pt",
            do_sample_frames=True,
        )

        assert golden["input_ids"][0].tolist() == ret["input_ids"]
        assert golden["mm_token_type_ids"][0].tolist() == ret["mm_token_type_ids"][0].tolist()
        assert (golden["mm_token_type_ids"][0] == 1).sum().item() == 0  # video-only: no type-1


class TestGlm53NativeHFInputContract:
    @pytest.mark.parametrize("media_count", [0, 1, 2])
    @pytest.mark.parametrize("generation", [False, True])
    def test_full_image_input_matches_native_template(
        self, tokenize_fn, processor, image_fixture, media_count: int, generation: bool
    ) -> None:
        item = _image_item(image_fixture)
        media = item["messages"][0]["content"][0]
        item["messages"][0]["content"] = [
            {"type": "text", "text": "比较图片：\n"},
            *[copy.deepcopy(media) for _ in range(media_count)],
            {"type": "text", "text": "\n请说明。"},
        ]
        if generation:
            item["messages"].pop()
        else:
            item["messages"] += [
                {"role": "user", "content": "再说一次"},
                {"role": "assistant", "content": "紫色。"},
            ]
        tokenize_fn.codec.add_generation_prompt = generation
        tokenize_fn.state = "runtime"
        actual = tokenize_fn(item)
        text = processor.apply_chat_template(
            item["messages"],
            tokenize=False,
            add_generation_prompt=generation,
            enable_thinking=True,
            reasoning_effort="max",
            clear_thinking=False,
        )
        # XTuner supervises the terminal stop token; HF renders the inference conversation without it.
        if not generation:
            text += processor.tokenizer.eos_token
        images = [Image.open(image_fixture).convert("RGB") for _ in range(media_count)]
        golden = processor(text=[text], images=images or None, return_tensors="pt", add_special_tokens=False)
        assert actual["input_ids"] == golden["input_ids"][0].tolist()
        assert torch.equal(actual["mm_token_type_ids"], golden["mm_token_type_ids"])
        if media_count:
            assert torch.equal(actual["image_grid_thw"], golden["image_grid_thw"])
            assert torch.equal(actual["pixel_values"], golden["pixel_values"])
        assert actual["labels"][0] == -100
        for index, token in enumerate(actual["input_ids"]):
            if token == processor.image_token_id:
                assert actual["labels"][index] == -100
        tokenize_fn.state = "cache"
        cached = tokenize_fn(item)
        assert cached["num_tokens"] == len(actual["input_ids"])
        assert cached["num_img_tokens"] == actual["num_img_tokens"]

    def test_enable_thinking_false_rejected(self, tokenize_fn, image_fixture) -> None:
        # 官方模板忽略 enable_thinking；False 会被静默忽略，xtuner 侧显式拒绝（cache/runtime 同）。
        tokenize_fn.codec.enable_thinking = False
        item = _image_item(image_fixture)
        for state in ("runtime", "cache"):
            tokenize_fn.state = state
            with pytest.raises(AssertionError, match="enable_thinking"):
                tokenize_fn(item)

    @pytest.mark.parametrize("source", ["padded", "numbered", "file"])
    def test_video_pixels_and_timestamps_match_native_template(
        self, tokenize_fn, processor, tmp_path: Path, source: str
    ) -> None:
        frames = []
        for index in range(12):
            frame = Image.new("RGB", (112, 112), (index * 20, 10, 200))
            name = f"frame_{index}.jpg" if source == "numbered" else f"{index:08d}.jpg"
            frame.save(tmp_path / name)
            frames.append(np.array(Image.open(tmp_path / name).convert("RGB")))
        video_path = str(tmp_path) + "/"
        if source == "file":
            import cv2

            from transformers.video_utils import load_video

            video_path = str(tmp_path / "video.mp4")
            writer = cv2.VideoWriter(video_path, cv2.VideoWriter_fourcc(*"mp4v"), 2.0, (112, 112))
            assert writer.isOpened()
            for frame in frames:
                writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
            writer.release()
            frames, _ = load_video(video_path, backend="decord")
        item = _video_item(video_path, num_frames=12, width=112, height=112)
        tokenize_fn.state = "runtime"
        actual = tokenize_fn(item)
        text = processor.apply_chat_template(item["messages"], tokenize=False) + processor.tokenizer.eos_token
        golden = processor(
            text=[text],
            videos=[np.stack(frames)],
            video_metadata=[VideoMetadata(total_num_frames=12, fps=2.0)],
            do_sample_frames=True,
            return_tensors="pt",
            add_special_tokens=False,
        )
        assert actual["input_ids"] == golden["input_ids"][0].tolist()
        assert torch.equal(actual["mm_token_type_ids"], golden["mm_token_type_ids"])
        assert torch.equal(actual["video_grid_thw"], golden["video_grid_thw"])
        assert torch.equal(actual["pixel_values_videos"], golden["pixel_values_videos"])
        tokenize_fn.state = "cache"
        assert tokenize_fn(item)["num_tokens"] == actual["num_tokens"]


class TestGlm53MixedMediaAndTruncation:
    def test_glm53_mixed_media_is_discarded(
        self, tokenize_fn: Glm53VLTokenizeFunction, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # 图文+视频混合样本是未支持边界：cache 阶段 log warning 并按损坏样本丢弃（num_tokens=0，
        # 打包前过滤），runtime 仍抛出、由上游数据集换成无 loss 占位样本——两种状态都不中断训练，
        # 且都必须发生在加载任何媒体之前。混合样本在基类 __call__ 的收集阶段被拒绝，下面的
        # load 断言保证拒绝发生在任何媒体加载之前。
        load = Mock(side_effect=AssertionError("Mixed samples must be discarded before loading media"))
        monkeypatch.setattr("xtuner.v1.datasets.mllm_tokenize_fn.glm53_vl_codec.load_image", load)
        logger_mock = Mock()
        monkeypatch.setattr("xtuner.v1.datasets.mllm_tokenize_fn.base_mllm_tokenize_fn.logger", logger_mock)
        item = {
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": {"url": "unused.jpg", "image_wh": [448, 448]}},
                        {
                            "type": "video",
                            "video": {
                                "url": "unused.mp4",
                                "image_wh": [224, 224],
                                "origin_video_length": 6,
                                "origin_fps": 2.0,
                            },
                        },
                    ],
                }
            ]
        }
        tokenize_fn.state = "cache"
        ret = tokenize_fn(item)
        assert ret["num_tokens"] == 0
        assert logger_mock.warning.called
        assert "Mixed image and video" in logger_mock.warning.call_args[0][0]
        load.assert_not_called()
        tokenize_fn.state = "runtime"
        with pytest.raises(NotImplementedError, match="Mixed image and video"):
            tokenize_fn(item)
        load.assert_not_called()

    def test_glm53_visual_truncation_is_dropped(self, ckpt_path, tokenizer, image_fixture):
        # max_length 短于样本、会切进 256 token 的图像跨度：cache 阶段就必须报 num_tokens=0，让
        # 数据集在打包前把它滤掉。只在 runtime 报错是不够的——数据集会吞掉异常换成假样本，而
        # packer 早已按 cache 报的截断长度给它留了位置。
        short_fn = Glm53VLTokenizeFnConfig(processor_path=ckpt_path, max_length=20).build(tokenizer, anno_name="test")
        short_fn.state = "cache"
        assert short_fn(_image_item(image_fixture))["num_tokens"] == 0
        # runtime 仍然拒绝，作为 cache 过滤漏掉时的最后一道防线。
        short_fn.state = "runtime"
        with pytest.raises(AssertionError):
            short_fn(_image_item(image_fixture))


class TestGlm53SingleMediaTokenizeReuse:
    def _recording_processor(self, original, recorded):
        # Spy that records each call's output and forwards everything else -- attributes
        # included, since the tokenize fn also reads geometry attrs off the processor.
        class Spy:
            def __call__(self, **kwargs):
                out = original(**kwargs)
                recorded.append(out)
                return out

            def __getattr__(self, name):
                return getattr(original, name)

        return Spy()

    def test_single_image_reuses_processor_output(self, tokenize_fn, image_fixture, monkeypatch):
        # 单图样本（最常见情形）的 pixel_values/image_grid_thw 应是 processor 原输出对象本身，
        # 而不是 cat 出来的全量拷贝（引用相等 = 零拷贝），且值与真实 processor 输出一致。
        original = tokenize_fn.image_processor
        recorded = []
        monkeypatch.setattr(tokenize_fn.codec, "image_processor", self._recording_processor(original, recorded))
        tokenize_fn.state = "runtime"
        actual = tokenize_fn(_image_item(image_fixture))

        # spy 顺带钉死 processor 只被调一次，防「逐图重复处理」回归。
        assert len(recorded) == 1
        assert actual["pixel_values"] is recorded[0]["pixel_values"]
        assert actual["image_grid_thw"] is recorded[0]["image_grid_thw"]

        monkeypatch.undo()
        from xtuner.v1.datasets.mllm_tokenize_fn import glm53_vl_codec as module

        image = module.apply_exif_orientation(module.load_image(image_fixture))
        expected = original(images=[image], return_tensors="pt")
        image.close()
        assert torch.equal(actual["pixel_values"], expected["pixel_values"])
        assert torch.equal(actual["image_grid_thw"], expected["image_grid_thw"])

    def test_single_video_reuses_processor_output(self, tokenize_fn, video_fixture, monkeypatch):
        # 单视频样本同上：pixel_values_videos 是 video processor 原输出对象本身（零拷贝），值逐位一致。
        original = tokenize_fn.video_processor
        recorded = []
        monkeypatch.setattr(tokenize_fn.codec, "video_processor", self._recording_processor(original, recorded))
        tokenize_fn.state = "runtime"
        actual = tokenize_fn(_video_item(video_fixture))

        # spy 顺带钉死 processor 只被调一次，防「逐视频重复处理」回归。
        assert len(recorded) == 1
        assert actual["pixel_values_videos"] is recorded[0]["pixel_values_videos"]

        # 去掉 spy 再跑一遍真实路径，值必须逐位一致。
        monkeypatch.undo()
        second = tokenize_fn(_video_item(video_fixture))
        assert torch.equal(actual["pixel_values_videos"], second["pixel_values_videos"])


class TestGlm53MediaRoleContract:
    @pytest.mark.parametrize("media", ["image", "video"])
    @pytest.mark.parametrize("literal", [None, "<|image|>", "<|video|>", "</think>"])
    def test_assistant_media_cache_runtime_preserves_literals_and_labels(
        self, tokenize_fn, tokenizer, image_fixture, video_fixture, media, literal
    ):
        item = _image_item(image_fixture) if media == "image" else _video_item(video_fixture.rstrip("/") + "/")
        part = item["messages"][0]["content"][0]
        prefix = " \n" if literal is None else f" \n前文 {literal} 中间 "
        suffix = " \t " if literal is None else f" 后文 {literal} 收尾 \t "
        item["messages"][0]["content"] = "please respond"
        item["messages"][1]["content"] = [
            {"type": "text", "text": prefix},
            part,
            {"type": "text", "text": suffix},
        ]

        spans = []
        rendered, mask = render_glm53_chat(item["messages"], _literal_spans=spans)
        assert (rendered, mask) == render_glm53_chat(item["messages"])
        assert glm53_tokenize_fn_fastspeed(tokenizer, item["messages"]) == glm53_tokenize_fn_slowspeed(
            tokenizer, item["messages"]
        )
        assert all(0 <= start < end <= len(rendered) for start, end in spans)
        for marker in (f"<|begin_of_{media}|>", f"<|{media}|>", f"<|end_of_{media}|>"):
            start = rendered.index(f"<|begin_of_{media}|>")
            start = rendered.index(marker, start)
            assert not any(left < start + len(marker) and right > start for left, right in spans)

        tokenize_fn.state = "cache"
        cached = tokenize_fn(item)
        tokenize_fn.state = "runtime"
        runtime = tokenize_fn(item)
        ids, labels = runtime["input_ids"], runtime["labels"]
        assert cached["num_tokens"] == runtime["num_tokens"] == len(ids) > 0
        assert cached["num_img_tokens"] == runtime["num_img_tokens"]
        image_id = tokenize_fn.processor.image_token_id
        expected_visual = sum(runtime["num_img_tokens"]) // tokenize_fn.merge_unit
        types = runtime["mm_token_type_ids"][0]
        assert ids.count(image_id) == int(types.ne(0).sum()) == expected_visual > 0
        for index, token_id in enumerate(ids):
            assert types[index] == ({"image": 1, "video": 2}[media] if token_id == image_id else 0)
            if types[index] != 0:
                assert labels[index] == -100
        for marker in (f"<|begin_of_{media}|>", f"<|end_of_{media}|>"):
            token_id = tokenizer.convert_tokens_to_ids(marker)
            assert ids.count(token_id) == 1
            assert labels[ids.index(token_id)] == token_id
        assert ids[-1] == labels[-1] == tokenizer.eos_token_id

        # Check trimmed text on both sides against independent contextual base BPE.
        serialized = json.loads(tokenizer.backend_tokenizer.to_str())
        serialized["added_tokens"] = []
        base = Tokenizer.from_str(json.dumps(serialized))
        expected_prefix = base.encode(prefix.lstrip(), add_special_tokens=False).ids
        start = ids.index(tokenizer.convert_tokens_to_ids("</think>")) + 1
        assert ids[start : start + len(expected_prefix)] == expected_prefix
        assert labels[start : start + len(expected_prefix)] == expected_prefix
        expected_suffix = base.encode(suffix.rstrip(), add_special_tokens=False).ids
        if expected_suffix:
            assert ids[-len(expected_suffix) - 1 : -1] == expected_suffix
            assert labels[-len(expected_suffix) - 1 : -1] == expected_suffix

    @pytest.mark.parametrize("role", ["system", "assistant", "tool"])
    def test_media_is_collected_from_all_roles(self, tokenize_fn: Glm53VLTokenizeFunction, role: str) -> None:
        image = {"type": "image", "image": {"url": "unused.jpg", "image_wh": [448, 448]}}
        messages = [
            {"role": "user", "content": "q"},
            {"role": "assistant", "content": "a"},
        ]
        if role == "system":
            messages.insert(0, {"role": "system", "content": [image, {"type": "text", "text": "policy"}]})
        elif role == "assistant":
            messages[1]["content"] = [image, {"type": "text", "text": "a"}]
        else:
            messages.insert(1, {"role": "tool", "content": [image], "tool_call_id": "t1"})

        image_paths, video_paths, extra = collect_image_video_paths_and_extra(
            messages, allow_all_roles=tokenize_fn.allow_all_roles
        )

        assert image_paths == ["unused.jpg"]
        assert video_paths == []
        assert extra["image_wh"] == [[448, 448]]

    def test_media_collection_preserves_input_order(self, tokenize_fn: Glm53VLTokenizeFunction) -> None:
        def image(url: str) -> dict:
            return {"type": "image", "image": {"url": url, "image_wh": [448, 448]}}

        messages = [
            {"role": "system", "content": [image("system.jpg")]},
            {"role": "user", "content": [image("user.jpg")]},
            {
                "role": "assistant",
                "content": [image("assistant.jpg")],
                "tool_calls": [{"id": "a"}, {"id": "b"}],
            },
            {"role": "tool", "content": [image("tool-b.jpg")], "tool_call_id": "b"},
            {"role": "tool", "content": [image("tool-a.jpg")], "tool_call_id": "a"},
        ]

        image_paths, _, _ = collect_image_video_paths_and_extra(messages, allow_all_roles=tokenize_fn.allow_all_roles)

        # HF apply_chat_template also collects media in input order before rendering the Jinja template.
        assert image_paths == ["system.jpg", "user.jpg", "assistant.jpg", "tool-b.jpg", "tool-a.jpg"]

    def test_tool_media_block_is_sorted_before_collection(self, tokenize_fn: Glm53VLTokenizeFunction) -> None:
        # 逆序多媒体回归：tool_calls=[a,b]、tool 消息按 b, a 输入时，收集视图
        # glm53_media_messages 内部按 tool_calls 顺序排序（sort_tool_messages，与渲染器
        # _render_tool_block 的 can_sort 重排同一规则），媒体收集顺序随之变为 [a 的图, b 的图]，
        # 与渲染文本中的 marker 顺序一致（对齐官方 jinja 与推理侧）。
        def image(url: str) -> dict:
            return {"type": "image", "image": {"url": url, "image_wh": [448, 448]}}

        item = {
            "messages": [
                {"role": "user", "content": "q"},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {"function": {"arguments": {}, "name": "a"}, "id": "a", "type": "function"},
                        {"function": {"arguments": {}, "name": "b"}, "id": "b", "type": "function"},
                    ],
                },
                {
                    "role": "tool",
                    "tool_call_id": "b",
                    "content": [{"type": "text", "text": "RESULT_B"}, image("tool-b.jpg")],
                },
                {
                    "role": "tool",
                    "tool_call_id": "a",
                    "content": [{"type": "text", "text": "RESULT_A"}, image("tool-a.jpg")],
                },
                {"role": "assistant", "content": "done"},
            ]
        }

        tokenize_fn.state = "cache"
        tokenize_fn(item)
        assert tokenize_fn._image_path == ["tool-a.jpg", "tool-b.jpg"]

    def test_nested_tool_output_media_is_collected_in_tool_calls_order(
        self, tokenize_fn: Glm53VLTokenizeFunction
    ) -> None:
        # 结构化 tool 输出（聚合 {"id": ..., "output": [...]} 条目）里嵌套的媒体：渲染层会为它们
        # 发射 placeholder marker（与官方 jinja 一致），收集层必须递归进 output、按渲染 marker
        # 顺序（tool_calls 顺序）提取 payload——否则 marker 已渲染却没有对应 payload，样本只能
        # 被计数校验当脏数据丢弃（#2192 评审意见；收集实现移植自 #2184 的 glm53_media_messages）。
        def image(url: str) -> dict:
            return {"type": "image", "image": {"url": url, "image_wh": [448, 448]}}

        item = {
            "messages": [
                {"role": "user", "content": "q"},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {"function": {"arguments": {}, "name": "a"}, "id": "a", "type": "function"},
                        {"function": {"arguments": {}, "name": "b"}, "id": "b", "type": "function"},
                    ],
                },
                {
                    "role": "tool",
                    "content": [
                        {"id": "b", "output": [{"type": "text", "text": "RESULT_B"}, image("nested-b.jpg")]},
                        {"id": "a", "output": [{"type": "text", "text": "RESULT_A"}, image("nested-a.jpg")]},
                    ],
                },
                {"role": "assistant", "content": "done"},
            ]
        }

        image_paths, video_paths, extra = tokenize_fn._collect_media(item)
        assert image_paths == ["nested-a.jpg", "nested-b.jpg"]
        assert video_paths == []
        assert extra["image_wh"] == [[448, 448], [448, 448]]

        # 端到端：cache 路径不再因 "渲染出 marker、却没有 payload" 把该形态误丢弃。
        tokenize_fn.state = "cache"
        assert tokenize_fn(item)["num_tokens"] > 0
        assert tokenize_fn._image_path == ["nested-a.jpg", "nested-b.jpg"]

    def test_string_content_parts_are_tolerated(self, tokenize_fn: Glm53VLTokenizeFunction) -> None:
        # content 列表允许纯字符串与 text 字典混排（官方 jinja 按文本原样渲染）；media collector
        # 不得对字符串块取 c["type"] 而崩溃（飞书报告 E01）。
        item = {
            "messages": [
                {"role": "user", "content": ["prefix", {"type": "text", "text": "正文"}, "suffix"]},
                {"role": "assistant", "content": "ASSISTANT_ANSWER"},
            ]
        }
        tokenize_fn.state = "cache"
        cache_ret = tokenize_fn(item)
        tokenize_fn.state = "runtime"
        runtime_ret = tokenize_fn(item)
        assert cache_ret["num_tokens"] == runtime_ret["num_tokens"] == len(runtime_ret["input_ids"])


class TestGlm53DirtyDataDoesNotHalt:
    """单条脏数据在 cache 阶段必须警告并丢弃（num_tokens=0），不能让异常逃逸——cache 构建跑在 worker
    子进程里（jsonl.py 的 tokenize_worker 没有异常捕获），逃逸的异常会杀死 worker 并让
    主进程永远阻塞在结果队列上，整个训练启动挂住。runtime 侧抛出即可，上游换成无 loss 占位样本。"""

    def test_bad_image_wh_is_discarded(
        self, tokenize_fn: Glm53VLTokenizeFunction, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # image_wh 形状非法（长度不是 2）：collector 抛 RuntimeError，cache 走统一丢弃通道。
        logger_mock = Mock()
        monkeypatch.setattr("xtuner.v1.datasets.mllm_tokenize_fn.base_mllm_tokenize_fn.logger", logger_mock)
        item = _image_item("unused.jpg")
        item["messages"][0]["content"][0]["image"]["image_wh"] = [448]
        tokenize_fn.state = "cache"
        assert tokenize_fn(item)["num_tokens"] == 0
        assert logger_mock.warning.called
        tokenize_fn.state = "runtime"
        with pytest.raises(RuntimeError, match="image_wh"):
            tokenize_fn(item)

    def test_missing_video_metadata_is_discarded(
        self, tokenize_fn: Glm53VLTokenizeFunction, video_fixture: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # 视频缺 origin_video_length/origin_fps 元数据：cache 阶段警告并丢弃，不能 assert 逃逸。
        logger_mock = Mock()
        monkeypatch.setattr("xtuner.v1.datasets.mllm_tokenize_fn.base_mllm_tokenize_fn.logger", logger_mock)
        item = _video_item(video_fixture)
        del item["messages"][0]["content"][0]["video"]["origin_video_length"]
        del item["messages"][0]["content"][0]["video"]["origin_fps"]
        tokenize_fn.state = "cache"
        assert tokenize_fn(item)["num_tokens"] == 0
        assert logger_mock.warning.called
        assert "origin_video_length" in logger_mock.warning.call_args[0][0]
        tokenize_fn.state = "runtime"
        with pytest.raises((RuntimeError, AssertionError), match="origin_video_length"):
            tokenize_fn(item)

    def test_partial_video_metadata_is_discarded(
        self, tokenize_fn: Glm53VLTokenizeFunction, video_fixture: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # 只缺 origin_fps 一个键：collector 的数量校验放行（extra 与视频数一致），
        # _video_frame_source 取键时才抛 KeyError——覆盖 video cache 分支 except 的 KeyError arm。
        logger_mock = Mock()
        monkeypatch.setattr("xtuner.v1.datasets.mllm_tokenize_fn.base_mllm_tokenize_fn.logger", logger_mock)
        item = _video_item(video_fixture)
        del item["messages"][0]["content"][0]["video"]["origin_fps"]
        tokenize_fn.state = "cache"
        assert tokenize_fn(item)["num_tokens"] == 0
        assert logger_mock.warning.called
        assert "origin_fps" in logger_mock.warning.call_args[0][0]
        tokenize_fn.state = "runtime"
        with pytest.raises(KeyError, match="origin_fps"):
            tokenize_fn(item)

    def test_zero_origin_fps_is_discarded(
        self, tokenize_fn: Glm53VLTokenizeFunction, video_fixture: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # origin_fps=0：时长计算 num_frames / fps 抛 ZeroDivisionError，必须在加载任何帧之前
        # 被捕获丢弃——此前它不在捕获集，会逃逸杀死 cache worker 并挂住主进程。
        logger_mock = Mock()
        monkeypatch.setattr("xtuner.v1.datasets.mllm_tokenize_fn.base_mllm_tokenize_fn.logger", logger_mock)
        item = _video_item(video_fixture, fps=0)
        tokenize_fn.state = "cache"
        assert tokenize_fn(item)["num_tokens"] == 0
        assert logger_mock.warning.called
        tokenize_fn.state = "runtime"
        with pytest.raises(ZeroDivisionError):
            tokenize_fn(item)

    def test_image_geometry_type_error_is_discarded(
        self, tokenize_fn: Glm53VLTokenizeFunction, image_fixture: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # image_wh 为字符串数字：collector 的 len==2 校验放行，几何预测（smart_resize 算术）才抛
        # TypeError——覆盖图片 cache 分支 except 的触达。runtime 用真实图片（wh 不参与 runtime
        # 图片路径），正常返回，证明 cache 预测丢弃不影响真实样本。
        logger_mock = Mock()
        monkeypatch.setattr("xtuner.v1.datasets.mllm_tokenize_fn.base_mllm_tokenize_fn.logger", logger_mock)
        item = _image_item(image_fixture)
        item["messages"][0]["content"][0]["image"]["image_wh"] = ["448", "448"]
        tokenize_fn.state = "cache"
        assert tokenize_fn(item)["num_tokens"] == 0
        assert logger_mock.warning.called
        tokenize_fn.state = "runtime"
        runtime_ret = tokenize_fn(item)
        assert runtime_ret["num_tokens"] == len(runtime_ret["input_ids"])

    def test_non_mapping_media_value_is_discarded(
        self, tokenize_fn: Glm53VLTokenizeFunction, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # "image" 值是字符串而非 dict：collector 内 c[key]["url"] 抛 TypeError——加宽后的
        # collector 捕获网按脏数据丢弃，此前该异常逃逸会杀死 cache worker。
        logger_mock = Mock()
        monkeypatch.setattr("xtuner.v1.datasets.mllm_tokenize_fn.base_mllm_tokenize_fn.logger", logger_mock)
        item = {
            "messages": [
                {
                    "role": "user",
                    "content": [{"type": "image", "image": "a.jpg"}, {"type": "text", "text": "x"}],
                },
                {"role": "assistant", "content": "y"},
            ]
        }
        tokenize_fn.state = "cache"
        assert tokenize_fn(item)["num_tokens"] == 0
        assert logger_mock.warning.called
        tokenize_fn.state = "runtime"
        with pytest.raises(RuntimeError, match="TypeError"):
            tokenize_fn(item)

    def test_config_error_still_raises_in_cache(self, tokenize_fn: Glm53VLTokenizeFunction) -> None:
        # 配置错误不是脏数据：enable_thinking=False 的 AssertionError 必须继续暴露（每条样本
        # 都会触发，若被丢弃通道吞掉会静默掏空整个数据集）。
        tokenize_fn.codec.enable_thinking = False
        tokenize_fn.state = "cache"
        with pytest.raises(AssertionError, match="enable_thinking"):
            tokenize_fn({"messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "ok"}]})

    @pytest.mark.parametrize(
        ("field", "value"),
        [("min_pixels", 0), ("max_pixels", 0), ("max_pixels", -1)],
    )
    def test_non_positive_pixel_limits_rejected_at_config_build(self, ckpt_path: str, field: str, value: int) -> None:
        # max_pixels=0 曾能构造：每张图都在 HF smart_resize 抛 ValueError——恰好落在
        # _DIRTY_DATA_ERRORS 里，cache 阶段被当成单条脏样本静默丢弃，所有图片样本无声消失。
        # 这类配置错误必须在构造期以 ValidationError 暴露，到不了每样本丢弃通道。
        with pytest.raises(ValidationError, match=field):
            Glm53VLTokenizeFnConfig(processor_path=ckpt_path, **{field: value})

    def test_literal_image_token_in_pure_text_is_preserved(self, tokenize_fn: Glm53VLTokenizeFunction) -> None:
        item = {
            "messages": [
                {"role": "user", "content": "How would you rate the quality of this image?\n<|image|>"},
                {"role": "assistant", "content": "There is no image attached."},
            ]
        }
        tokenize_fn.state = "cache"
        cached = tokenize_fn(item)
        tokenize_fn.state = "runtime"
        runtime = tokenize_fn(item)
        assert cached["num_tokens"] == runtime["num_tokens"] > 0
        assert tokenize_fn.processor.image_token_id not in runtime["input_ids"]
        assert not runtime["mm_token_type_ids"].any()
        assert "<|image|>" in tokenize_fn.tokenizer.decode(runtime["input_ids"], skip_special_tokens=False)

    def test_literal_marker_before_media_does_not_capture_expansion(
        self, tokenize_fn: Glm53VLTokenizeFunction, image_fixture: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # 字面 <|image|> 在真实媒体之前 + 真实标记被 max_length 截断：
        # _expand_marker 按首次出现位置展开，patch 会展开到字面字符串的位置，真实 <|image|> 保持
        # 字面残留；把截断点精确设在最后一个占位符之后——残留被切掉，占位符数量恰好等于 patch 数，
        # cache/runtime/collator 三层计数校验全部放行，而媒体绑定已经错位。新的展开跳过
        # 字面量，原截断点会切入真实媒体跨度，因此仍由已有的视觉计数校验安全丢弃。
        item = {
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "snippet:\n<|image|>\n"},
                        {"type": "image", "image": {"url": image_fixture, "image_wh": [448, 448]}},
                        {"type": "text", "text": "what is this?"},
                    ],
                },
                {"role": "assistant", "content": "a color swatch"},
            ]
        }
        image_token_id = tokenize_fn.processor.image_token_id
        # Deliberately omit literal spans here to reproduce the old first-match expansion.
        text, loss_mask = render_glm53_chat(item["messages"])
        grid = tokenize_fn.image_processor(images=[Image.open(image_fixture).convert("RGB")], return_tensors="pt")[
            "image_grid_thw"
        ][0].tolist()
        expansion = tokenize_fn.processor.replace_image_token({"image_grid_thw": torch.tensor([grid])}, 0)
        expanded_text, expanded_mask = _expand_marker(text, loss_mask, "<|image|>", [expansion])
        full_ids, _ = _tokenize_with_loss_mask(tokenize_fn.tokenizer, expanded_text, expanded_mask)
        cut = len(full_ids) - 1 - full_ids[::-1].index(image_token_id)
        # 逃逸前提自证：截掉真实标记后占位符数量与 patch 数相等，旧代码三层校验全部放行。
        assert full_ids[:cut].count(image_token_id) == (grid[1] * grid[2]) // tokenize_fn.merge_unit

        logger_mock = Mock()
        monkeypatch.setattr("xtuner.v1.datasets.mllm_tokenize_fn.glm53_vl_codec.logger", logger_mock)
        tokenize_fn.max_length = cut
        tokenize_fn.state = "cache"
        assert tokenize_fn(item)["num_tokens"] == 0
        assert logger_mock.warning.called
        assert "visual span" in logger_mock.warning.call_args[0][0]
        tokenize_fn.state = "runtime"
        with pytest.raises(AssertionError, match="placeholder count"):
            tokenize_fn(item)

    @pytest.mark.parametrize(
        "item",
        [
            pytest.param(
                {
                    "messages": [
                        {"role": "user", "content": "run the pipeline"},
                        {"role": "assistant", "content": "on it"},
                        {"role": "tool", "content": [{"output": "Traceback (most recent call last):\n<|image|>"}]},
                    ]
                },
                id="tool_output",
            ),
            pytest.param(
                {
                    "messages": [
                        {"role": "user", "content": "q"},
                        {"role": "assistant", "content": "a", "reasoning_content": "compare with <|image|> first"},
                    ]
                },
                id="reasoning_content",
            ),
            pytest.param(
                {
                    "messages": [
                        {"role": "user", "content": "q"},
                        {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [
                                {"function": {"name": "draw", "arguments": {"spec": {"img": "<|image|>"}}}}
                            ],
                        },
                    ]
                },
                id="tool_call_args",
            ),
            pytest.param(
                {
                    "tools": [
                        {"type": "function", "function": {"name": "draw", "description": "draw a <|video|> chart"}}
                    ],
                    "messages": [
                        {"role": "user", "content": "q"},
                        {"role": "assistant", "content": "a"},
                    ],
                },
                id="tools_definition",
            ),
        ],
    )
    def test_literal_marker_in_renderer_text_sources_is_preserved(
        self, tokenize_fn: Glm53VLTokenizeFunction, item: dict
    ) -> None:
        tokenize_fn.state = "cache"
        cached = tokenize_fn(item)
        tokenize_fn.state = "runtime"
        runtime = tokenize_fn(item)
        assert cached["num_tokens"] == runtime["num_tokens"] > 0
        assert tokenize_fn.processor.image_token_id not in runtime["input_ids"]
        assert not runtime["mm_token_type_ids"].any()
        text, _ = render_glm53_chat(item["messages"], tools=item.get("tools"))
        assert tokenize_fn.tokenizer.decode(runtime["input_ids"], skip_special_tokens=False) == text


class TestGlm53LiteralTokens:
    @pytest.mark.parametrize("media", ["image", "video"])
    @pytest.mark.parametrize("literal_only", [False, True])
    def test_marker_payload_mismatch_has_sample_context(
        self, tokenize_fn, image_fixture, video_fixture, media, literal_only, monkeypatch
    ):
        item = _image_item(image_fixture) if media == "image" else _video_item(video_fixture.rstrip("/") + "/")
        item["id"] = "marker-mismatch-42"
        marker = f"<|{media}|>"

        def render_without_real_marker(messages, tools=None, *, _literal_spans=None, **kwargs):
            text = marker if literal_only else "no media marker"
            if literal_only and _literal_spans is not None:
                _literal_spans.append((0, len(text)))
            return text, [False] * len(text)

        monkeypatch.setattr(
            "xtuner.v1.datasets.mllm_tokenize_fn.glm53_vl_codec.render_glm53_chat", render_without_real_marker
        )
        logger_mock = Mock()
        monkeypatch.setattr("xtuner.v1.datasets.mllm_tokenize_fn.base_mllm_tokenize_fn.logger", logger_mock)
        tokenize_fn.state = "cache"
        assert tokenize_fn(item)["num_tokens"] == 0
        cache_message = logger_mock.warning.call_args[0][0]
        tokenize_fn.state = "runtime"
        with pytest.raises(RuntimeError) as exc:
            tokenize_fn(item)
        for message in (cache_message, str(exc.value)):
            assert "marker/payload mismatch" in message
            assert marker in message
            assert "expansion 1/1" in message
            assert tokenize_fn.data_name in message
            assert item["id"] in message

    @pytest.mark.parametrize("marker", ["<|image|>", "<|video|>"])
    def test_expansion_skips_literals_and_shifts_spans(self, marker):
        literal = "中文 " + marker
        text = literal + "|" + marker + "|" + literal + "|" + marker + "|" + literal
        first = 0
        middle = len(literal) + len(marker) + 2
        last = middle + len(literal) + len(marker) + 2
        spans = [(start, start + len(literal)) for start in (first, middle, last)]
        original_spans = spans.copy()
        mask = [False] * len(text)
        for start, end in spans:
            mask[start:end] = [True] * (end - start)
        expanded, expanded_mask = _expand_marker(text, mask, marker, ["大图展开", "x"], spans)
        assert expanded == literal + "|大图展开|" + literal + "|x|" + literal
        assert spans == [
            original_spans[0],
            (middle + len("大图展开") - len(marker), middle + len("大图展开") - len(marker) + len(literal)),
            (len(expanded) - len(literal), len(expanded)),
        ]
        assert len(expanded_mask) == len(expanded)
        for start, end in spans:
            assert expanded[start:end] == literal
            assert all(expanded_mask[start:end])
        assert sum(expanded_mask) == len(literal) * 3
        with pytest.raises(RuntimeError, match="marker/payload mismatch"):
            _expand_marker(marker, [True] * len(marker), marker, ["patches"], [(0, len(marker))])
        with pytest.raises(RuntimeError, match="expansion 2/2"):
            _expand_marker(marker, [True] * len(marker), marker, ["first", "second"])

    @pytest.mark.parametrize("media", ["pure_text", "image", "video"])
    @pytest.mark.parametrize("added_index", range(36))
    def test_all_added_literals_with_media(
        self, tokenize_fn, tokenizer, image_fixture, video_fixture, media, added_index
    ):
        added = sorted(tokenizer.get_added_vocab())
        assert len(added) == 36
        literal = added[added_index]
        body = '中文 "' + literal + '" 继续'
        if media == "image":
            item = _image_item(image_fixture)
        elif media == "video":
            item = _video_item(video_fixture.rstrip("/") + "/")
        else:
            item = {"messages": [{"role": "user", "content": [{"type": "text", "text": "question"}]}]}
        item["messages"][0]["content"].insert(0, {"type": "text", "text": body})
        item["messages"][0]["content"].append({"type": "text", "text": body})
        item["messages"] = [
            {"role": "system", "content": body},
            item["messages"][0],
            {
                "role": "assistant",
                "content": body,
                "reasoning_content": body,
                "tool_calls": [{"function": {"name": literal, "arguments": {literal: {"value": body}}}}],
            },
            {"role": "tool", "content": [{"output": body}]},
            {"role": "assistant", "content": body},
        ]
        item["tools"] = [{"type": "function", "function": {"name": "lookup", "description": body}}]

        tokenize_fn.state = "cache"
        cached = tokenize_fn(item)
        tokenize_fn.state = "runtime"
        runtime = tokenize_fn(item)
        assert cached["num_tokens"] == runtime["num_tokens"] == len(runtime["input_ids"]) > 0
        assert cached["num_img_tokens"] == runtime["num_img_tokens"]
        image_id = tokenize_fn.processor.image_token_id
        expected_visual = sum(runtime["num_img_tokens"]) // tokenize_fn.merge_unit
        assert runtime["input_ids"].count(image_id) == expected_visual
        types = runtime["mm_token_type_ids"][0]
        expected_type = {"pure_text": 0, "image": 1, "video": 2}[media]
        assert int(types.ne(0).sum()) == expected_visual
        for index, token_id in enumerate(runtime["input_ids"]):
            assert types[index] == (expected_type if token_id == image_id else 0)
            if types[index] != 0:
                assert runtime["labels"][index] == -100

        # An independent tokenizer with no added registrations checks contextual BPE
        # and the shifted assistant loss mask after the expanded visual span.
        serialized = json.loads(tokenizer.backend_tokenizer.to_str())
        serialized["added_tokens"] = []
        base = Tokenizer.from_str(json.dumps(serialized))
        expected = base.encode(body, add_special_tokens=False).ids
        assert runtime["input_ids"][-len(expected) - 1 : -1] == expected
        assert runtime["labels"][-len(expected) - 1 : -1] == expected
        assert runtime["input_ids"][-1] == runtime["labels"][-1] == tokenizer.eos_token_id

        # Replacing content literals must leave every real control ID and label intact.
        def clean(value):
            if isinstance(value, str):
                return value.replace(literal, "ordinary")
            if isinstance(value, list):
                return [clean(v) for v in value]
            if isinstance(value, dict):
                return {clean(k): clean(v) for k, v in value.items()}
            return value

        clean_runtime = tokenize_fn(clean(item))
        added_ids = set(tokenizer.get_added_vocab().values())
        assert [(i, label) for i, label in zip(runtime["input_ids"], runtime["labels"]) if i in added_ids] == [
            (i, label) for i, label in zip(clean_runtime["input_ids"], clean_runtime["labels"]) if i in added_ids
        ]
        for key in ("pixel_values", "image_grid_thw", "pixel_values_videos", "video_grid_thw"):
            if key in runtime:
                assert torch.equal(runtime[key], clean_runtime[key])

    def test_multiple_images_keep_binding_and_literal_offsets(self, tokenize_fn, image_fixture, tmp_path):
        other = tmp_path / "other.png"
        Image.new("RGB", (224, 448), color=(20, 180, 40)).save(other)
        item = _image_item(image_fixture)
        parts = item["messages"][0]["content"]
        parts.insert(0, {"type": "text", "text": "before <|image|> 中文"})
        parts.extend(
            [
                {"type": "text", "text": "between <|image|><|video|>"},
                {"type": "image", "image": {"url": str(other), "image_wh": [224, 448]}},
                {"type": "text", "text": "after <|image|>"},
            ]
        )
        tokenize_fn.state = "cache"
        cached = tokenize_fn(item)
        tokenize_fn.state = "runtime"
        runtime = tokenize_fn(item)
        assert cached["num_tokens"] == runtime["num_tokens"]
        assert cached["num_img_tokens"] == runtime["num_img_tokens"]
        assert runtime["num_imgs"] == [2]
        grids = runtime["image_grid_thw"].tolist()
        assert grids == [
            tokenize_fn.image_processor(images=[Image.open(path).convert("RGB")], return_tensors="pt")[
                "image_grid_thw"
            ][0].tolist()
            for path in (image_fixture, str(other))
        ]
        expected_pixels = torch.cat(
            [
                tokenize_fn.image_processor(images=[Image.open(path).convert("RGB")], return_tensors="pt")[
                    "pixel_values"
                ]
                for path in (image_fixture, str(other))
            ],
            dim=0,
        )
        assert torch.equal(runtime["pixel_values"], expected_pixels)
        begin_image_id = tokenize_fn.tokenizer.convert_tokens_to_ids("<|begin_of_image|>")
        prefix = runtime["input_ids"][: runtime["input_ids"].index(begin_image_id)]
        assert "before <|image|> 中文" in tokenize_fn.tokenizer.decode(prefix, skip_special_tokens=False)

    def test_literal_text_survives_mixed_pack(self, tokenize_fn, image_fixture, video_fixture):
        from xtuner.v1.datasets.collator import glm53_vl_sft_collator

        items = [_image_item(image_fixture), _video_item(video_fixture.rstrip("/") + "/")]
        items.append(
            {
                "messages": [
                    {"role": "user", "content": "<|image|><|video|>"},
                    {"role": "assistant", "content": "</think>"},
                ]
            }
        )
        for item in items[:2]:
            item["messages"][0]["content"].insert(0, {"type": "text", "text": "<|image|><|video|>"})
        tokenize_fn.state = "runtime"
        runtime = [tokenize_fn(item) for item in items]
        total = sum(item["num_tokens"] for item in runtime)
        result = glm53_vl_sft_collator(
            [runtime],
            pack_max_length=total,
            padding_token_idx=tokenize_fn.tokenizer.pad_token_id,
            image_token_id=tokenize_fn.processor.image_token_id,
            merge_unit=tokenize_fn.merge_unit,
            pack_to_max_length=False,
        )[0]
        context = result["seq_ctx"]
        assert context.input_ids.numel() == total - 1
        assert len(context.cu_seq_lens_q) == 4
        types = context.mm_token_type_ids
        image_id = tokenize_fn.processor.image_token_id
        assert torch.equal(types.ne(0), context.input_ids.eq(image_id))
        assert int(types.eq(1).sum()) == sum(runtime[0]["num_img_tokens"]) // tokenize_fn.merge_unit
        assert int(types.eq(2).sum()) == sum(runtime[1]["num_img_tokens"]) // tokenize_fn.merge_unit
        assert torch.equal(
            result["shifted_labels"],
            torch.tensor([label for item in runtime for label in item["labels"]][1:]).unsqueeze(0),
        )

    def test_cache_version_and_explicit_override(self, ckpt_path, tokenizer, monkeypatch):
        fn = Glm53VLTokenizeFnConfig(processor_path=ckpt_path).build(tokenizer, anno_name="test")
        current_hash = fn.hash()
        assert "_literal_added_tokens_v2" in fn._hash_str
        fn._hash = None
        fn._hash_str = fn._hash_str.replace("_literal_added_tokens_v2", "")
        assert fn.hash() != current_hash
        warning = Mock()
        monkeypatch.setattr("xtuner.v1.datasets.mllm_tokenize_fn.glm53_vl_tokenize_fn.logger", warning)
        explicit = Glm53VLTokenizeFnConfig(processor_path=ckpt_path, hash="user-version").build(
            tokenizer, anno_name="test"
        )
        assert explicit.hash() == "user-version"
        assert warning.warning.call_count == 1
        assert "rebuild" in warning.warning.call_args[0][0]


class TestGlm53CacheInvalidation:
    def test_glm53_cache_invalidates_on_processor_or_pack_change(self, ckpt_path, tokenizer):
        base = Glm53VLTokenizeFnConfig(processor_path=ckpt_path).build(tokenizer, anno_name="test")
        changed_pixels = Glm53VLTokenizeFnConfig(processor_path=ckpt_path, max_pixels=1000).build(
            tokenizer, anno_name="test"
        )
        changed_fps = Glm53VLTokenizeFnConfig(processor_path=ckpt_path, fps=4.0).build(tokenizer, anno_name="test")
        changed_weight = Glm53VLTokenizeFnConfig(processor_path=ckpt_path, visual_pack_weight=0.5).build(
            tokenizer, anno_name="test"
        )

        assert base.hash() != changed_pixels.hash()
        assert base.hash() != changed_fps.hash()
        assert base.hash() != changed_weight.hash()

    def test_glm53_hash_covers_every_init_parameter(self, ckpt_path, tokenizer):
        params = set(inspect.signature(Glm53VLTokenizeFunction.__init__).parameters) - {"self"}
        classified = _HASH_PARAMS | _NON_HASH_PARAMS
        assert params == classified, (
            f"Glm53VLTokenizeFunction.__init__ params {sorted(params)} != classified "
            f"{sorted(classified)}; unclassified: {sorted(params ^ classified)}. If a new param "
            "can change cache output (num_tokens), add it to _hash_str and _HASH_PARAMS; "
            "otherwise add it to _NON_HASH_PARAMS with a reason."
        )
        # clear_thinking 在 _hash_str 里但构造期断言只支持 False，无法构造 True 变体，
        # 其 hash 覆盖由 _hash_str 的字段保证，不在 _ALT_VALUES 里实际变值。
        assert set(_ALT_VALUES) == _HASH_PARAMS - {"processor_path", "clear_thinking"}

        for name, override in _ALT_VALUES.items():
            base = Glm53VLTokenizeFnConfig(processor_path=ckpt_path).build(tokenizer, anno_name="test")
            variant = Glm53VLTokenizeFnConfig(processor_path=ckpt_path, **override).build(tokenizer, anno_name="test")
            assert base.hash() != variant.hash(), f"{name} changed but hash() did not -- stale cache entry"


# __init__ 参数中影响 cache 输出（每条样本 num_tokens）的，必须进 _hash_str。processor_path
# 也在 _hash_str 里，但换一个值需要磁盘上真实存在另一个 checkpoint，这里不实际变它。
_HASH_PARAMS = {
    "processor_path",
    "min_pixels",
    "max_pixels",
    "fps",
    "max_frames",
    "system_message",
    "max_length",
    "llm_pack_weight",
    "visual_pack_weight",
    "add_generation_prompt",
    "enable_thinking",
    "reasoning_effort",
    "clear_thinking",
}

# 不影响 cache 输出的参数：
#   tokenizer           -- 身份由基类 hash() 里的 tokenizer_xxhash 单独覆盖
#   anno_name           -- 数据文件本身；cache 目录按数据文件隔离，不跨文件共享
#   tokenizer_hash/hash -- 对 hash 结果的显式覆盖
#   debug / oss_time_log_thr / trim_memory_interval -- 运行期开关，不改变 token 数
#   oss_loader_cfg      -- 只控制 runtime 存储读取，另有 cache hash 一致性测试
_NON_HASH_PARAMS = {
    "tokenizer",
    "anno_name",
    "tokenizer_hash",
    "hash",
    "debug",
    "oss_time_log_thr",
    "trim_memory_interval",
    "oss_loader_cfg",
}

# _HASH_PARAMS（除 processor_path）逐参数构造变体用的 override。取值必须避开 processor 默认值
# （min=16 / max=8000 / fps=2 / max_frames=2048）和其他测试残留进共享 processor 的值
# （max_pixels=1000、fps=4.0）。
_ALT_VALUES = {
    "min_pixels": {"min_pixels": 1000},
    "max_pixels": {"max_pixels": 2000},
    "fps": {"fps": 8.0},
    "max_frames": {"max_frames": 8},
    "system_message": {"system_message": "You are a helpful assistant."},
    "max_length": {"max_length": 64},
    "llm_pack_weight": {"llm_pack_weight": 0.5},
    "visual_pack_weight": {"visual_pack_weight": 0.5},
    "add_generation_prompt": {"add_generation_prompt": True},
    "enable_thinking": {"enable_thinking": False},
    "reasoning_effort": {"reasoning_effort": "low"},
}


@pytest.mark.parametrize("use_oss", [False, True])
def test_images_processed_incrementally_match_batched(tokenize_fn, tmp_path, monkeypatch, use_oss):
    from xtuner.v1.datasets.mllm_tokenize_fn import glm53_vl_codec as module

    # Repeated shapes exercise grouping; the rotated long image checks EXIF and order.
    paths = []
    content = []
    rng = np.random.default_rng(42)
    for i, (width, height) in enumerate([(112, 84), (84, 560), (112, 84)]):
        path = tmp_path / f"image_{i}.png"
        image = Image.fromarray(rng.integers(0, 256, (height, width, 3), dtype=np.uint8))
        exif = Image.Exif()
        if i == 1:
            exif[274] = 6
        image.save(path, exif=exif)
        image.close()
        paths.append(path)
        url = f"s3://bucket/{path.name}" if use_oss else str(path)
        content.append({"type": "image", "image": {"url": url, "image_wh": [width, height]}})
    content.append({"type": "text", "text": "Describe these images in order."})
    item = {"messages": [{"role": "user", "content": content}, {"role": "assistant", "content": "Three images."}]}

    originals = [module.apply_exif_orientation(module.load_image(str(path))) for path in paths]
    expected = tokenize_fn.image_processor(images=originals, return_tensors="pt")
    for image in originals:
        image.close()
    del originals, image

    image_refs = []
    original_exif = module.apply_exif_orientation

    def track_image(image):
        image = original_exif(image)
        image_refs.append(weakref.ref(image))
        return image

    def check_previous_released():
        assert all(ref() is None for ref in image_refs), "Previous full-resolution image is still referenced"

    monkeypatch.setattr(module, "apply_exif_orientation", track_image)
    if use_oss:
        payloads = {f"s3://bucket/{path.name}": path.read_bytes() for path in paths}

        def get_image_bytes(url):
            check_previous_released()
            return payloads[url]

        tokenize_fn.codec.oss_loader = Mock(client=Mock(get=Mock(side_effect=get_image_bytes)))
    else:
        original_load = module.load_image

        def load_image(path):
            check_previous_released()
            return original_load(path)

        monkeypatch.setattr(module, "load_image", load_image)

    tokenize_fn.state = "runtime"
    actual = tokenize_fn(item)
    assert len(image_refs) == 3
    check_previous_released()
    assert actual["num_imgs"] == [3]
    for key in ("pixel_values", "image_grid_thw"):
        assert torch.equal(actual[key], expected[key]), key


class TestGlm53Base64Images:
    """Same bytes/messages via local, simulated OSS and inline image sources."""

    @staticmethod
    def _assert_equal(left, right):
        assert left.keys() == right.keys()
        for key in left:
            if isinstance(left[key], torch.Tensor):
                assert torch.equal(left[key], right[key]), key
            else:
                assert left[key] == right[key], key

    @pytest.mark.parametrize(
        "case", ["user_single", "user_multi", "tool_single", "tool_multi", "both", "reversed_tools"]
    )
    def test_source_parity(self, tokenize_fn, tmp_path, monkeypatch, case):
        module = "xtuner.v1.datasets.mllm_tokenize_fn.glm53_vl_codec"
        paths, uris, source_bytes = [], [], {}
        for index, (size, color) in enumerate([((56, 84), (220, 10, 30)), ((112, 56), (10, 80, 240))]):
            path = tmp_path / f"image{index}.png"
            Image.new("RGB", size, color).save(path)
            raw = path.read_bytes()
            paths.append(str(path))
            uris.append("data:image/png;base64," + base64.b64encode(raw).decode("ascii"))
            source_bytes[f"s3://test/image{index}.png"] = raw

        def image(index):
            return {"type": "image", "image": {"url": paths[index], "image_wh": [[56, 84], [112, 56]][index]}}

        def call(name):
            return {"type": "function", "id": name, "function": {"name": name, "arguments": {}}}

        def tool(name, content):
            return {"role": "tool", "tool_call_id": name, "name": name, "content": content}

        text = {"type": "text", "text": "between images"}
        messages = [{"role": "user", "content": "Describe the images."}]
        expected_order = [0]
        if case.startswith("user") or case == "both":
            messages[0]["content"] = [image(0)]
        if case == "user_multi":
            messages[0]["content"] += [text, image(1)]
            expected_order = [0, 1]
        if case.startswith("tool") or case in ("both", "reversed_tools"):
            names = ["a", "b"] if case == "reversed_tools" else ["a"]
            messages.append(
                {
                    "role": "assistant",
                    "content": "",
                    "reasoning_content": "Inspect images.",
                    "loss": False,
                    "tool_calls": [call(name) for name in names],
                }
            )
            if case == "reversed_tools":
                messages += [tool("b", [image(1)]), tool("a", [image(0)])]
                expected_order = [0, 1]
            elif case == "both":
                messages.append(tool("a", [text, image(1)]))
                expected_order = [0, 1]
            else:
                content = [image(0)]
                if case == "tool_multi":
                    content += [text, image(1)]
                    expected_order = [0, 1]
                messages.append(tool("a", content))
        messages.append(
            {
                "role": "assistant",
                "content": "The images have different colors.",
                "reasoning_content": "Compare visible content.",
                "loss": True,
            }
        )
        local = {"messages": messages}
        embedded, remote = copy.deepcopy(local), copy.deepcopy(local)
        for item, replacements in [(embedded, uris), (remote, [f"image{i}.png" for i in range(2)])]:
            for message in item["messages"]:
                if isinstance(message.get("content"), list):
                    for part in message["content"]:
                        if part.get("type") == "image":
                            part["image"]["url"] = replacements[paths.index(part["image"]["url"])]

        before = copy.deepcopy(embedded)
        tokenize_fn.state = "cache"
        with monkeypatch.context() as patch:
            no_decode = Mock(side_effect=AssertionError("cache must not decode images"))
            patch.setattr(f"{module}.load_image_data_uri", no_decode)
            local_cache, embedded_cache = tokenize_fn(local), tokenize_fn(embedded)
            self._assert_equal(local_cache, embedded_cache)
            no_decode.assert_not_called()
        tokenize_fn.state = "runtime"
        local_output = tokenize_fn(local)
        tokenize_fn.codec.oss_loader = Mock()
        client = tokenize_fn.codec.oss_loader.client
        client.get.side_effect = source_bytes.__getitem__
        remote_output = tokenize_fn(remote, media_root="s3://test/")
        assert [c.args[0] for c in client.get.call_args_list] == [f"s3://test/image{i}.png" for i in expected_order]
        client.get.reset_mock()
        with monkeypatch.context() as patch:
            path_loader = Mock(side_effect=AssertionError("embedded image must bypass media_root/path loader"))
            patch.setattr(f"{module}.get_image_path", path_loader)
            embedded_output = tokenize_fn(embedded, media_root="s3://test/")
            path_loader.assert_not_called()
        client.get.assert_not_called()
        self._assert_equal(local_output, remote_output)
        self._assert_equal(local_output, embedded_output)
        assert tokenize_fn._image_path == [uris[i] for i in expected_order]
        assert embedded == before
        assert embedded_cache["num_tokens"] == embedded_output["num_tokens"]
        assert embedded_cache["num_img_tokens"] == embedded_output["num_img_tokens"]
        assert any(label != -100 for label in embedded_output["labels"])

    @pytest.mark.parametrize("value", ["data:image/png;base64,@@@", "data:image/png;base64,YQ=="])
    def test_invalid_uri_does_not_try_path_or_oss(self, tokenize_fn, monkeypatch, value):
        path_loader = Mock(side_effect=AssertionError("unexpected path access"))
        monkeypatch.setattr("xtuner.v1.datasets.mllm_tokenize_fn.glm53_vl_codec.get_image_path", path_loader)
        tokenize_fn.codec.oss_loader = Mock()
        tokenize_fn.state = "runtime"
        with pytest.raises(ValueError, match="Invalid image data URI"):
            tokenize_fn(_image_item(value), media_root="s3://test/")
        path_loader.assert_not_called()
        tokenize_fn.codec.oss_loader.client.get.assert_not_called()

    @pytest.mark.parametrize("value", ["aGVsbG8=", " data:image/png;base64,YQ==", "DATA:image/png;base64,YQ=="])
    def test_non_data_prefix_uses_reference_loader(self, tokenize_fn, image_fixture, monkeypatch, value):
        loader = Mock(side_effect=lambda path: Image.open(image_fixture).convert("RGB"))
        monkeypatch.setattr("xtuner.v1.datasets.mllm_tokenize_fn.glm53_vl_codec.load_image", loader)
        tokenize_fn.state = "runtime"
        tokenize_fn(_image_item(value), media_root="/reference-root")
        loader.assert_called_once_with(f"/reference-root/{value}")

    def test_image_and_pure_text_pack_parity(self, tokenize_fn, image_fixture):
        from xtuner.v1.datasets.collator import glm53_vl_sft_collator

        local = _image_item(image_fixture)
        uri = "data:image/png;base64," + base64.b64encode(Path(image_fixture).read_bytes()).decode("ascii")
        embedded = _image_item(uri)
        text = {"messages": [{"role": "user", "content": "Hello"}, {"role": "assistant", "content": "Hi"}]}
        tokenize_fn.state = "runtime"
        text_output = tokenize_fn(text)
        local_output, embedded_output = tokenize_fn(local), tokenize_fn(embedded)
        packs = []
        for image_output in (local_output, embedded_output):
            pack = glm53_vl_sft_collator(
                [[copy.deepcopy(text_output), image_output, copy.deepcopy(text_output)]],
                pack_max_length=2 * text_output["num_tokens"] + image_output["num_tokens"] + 16,
                padding_token_idx=0,
                image_token_id=tokenize_fn.processor.image_token_id,
                merge_unit=tokenize_fn.merge_unit,
            )[0]
            packs.append(pack)
        assert torch.equal(packs[0]["shifted_labels"], packs[1]["shifted_labels"])
        for field in (
            "input_ids",
            "cu_seq_lens_q",
            "cu_seq_lens_k",
            "pixel_values",
            "image_grid_thw",
            "mm_token_type_ids",
            "num_img_tokens",
            "num_padding",
        ):
            expected, actual = (getattr(pack["seq_ctx"], field) for pack in packs)
            if isinstance(expected, torch.Tensor):
                assert torch.equal(expected, actual), field
            else:
                assert expected == actual, field
        assert packs[0]["seq_ctx"].pixel_values.dtype == torch.bfloat16


class TestGlm53SingleRenderAndStatelessness:
    @pytest.mark.parametrize("media", ["text", "image", "video"])
    def test_single_chat_template_render_per_sample(
        self, tokenize_fn, image_fixture: str, video_fixture: str, media: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # 单条样本只渲染一次 chat template：raw_prompt 与训练 token 共用同一次渲染结果。
        import xtuner.v1.datasets.mllm_tokenize_fn.glm53_vl_codec as codec_module

        if media == "image":
            item = _image_item(image_fixture)
        elif media == "video":
            item = _video_item(video_fixture.rstrip("/") + "/")
        else:
            item = {"messages": [{"role": "user", "content": "hello"}, {"role": "assistant", "content": "hi"}]}

        calls = []
        original = codec_module.render_glm53_chat

        def counting(*args, **kwargs):
            calls.append(1)
            return original(*args, **kwargs)

        monkeypatch.setattr(codec_module, "render_glm53_chat", counting)
        tokenize_fn.state = "runtime"
        tokenize_fn(item)
        assert len(calls) == 1

    def test_concurrent_codec_renders_do_not_cross_contaminate(
        self, tokenize_fn: Glm53VLTokenizeFunction, tmp_path: Path
    ) -> None:
        # codec 不保存逐样本状态：同一实例并发渲染不同图片，结果与串行逐条渲染逐位一致。
        codec = tokenize_fn.codec
        sizes = [(56, 84), (112, 56), (84, 112), (112, 112)]
        for index, (width, height) in enumerate(sizes):
            Image.new("RGB", (width, height), (index * 40, 20, 60)).save(tmp_path / f"img-{index}.png")

        def render(index: int):
            messages = [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image",
                            "image": {"url": f"img-{index}.png", "image_wh": list(sizes[index])},
                        },
                        {"type": "text", "text": f"image {index}"},
                    ],
                }
            ]
            media = codec.collect_media(messages)
            return codec.render(messages, media, str(tmp_path))

        expected = [render(index) for index in range(len(sizes))]
        with ThreadPoolExecutor(max_workers=4) as pool:
            results = list(pool.map(render, list(range(len(sizes))) * 3))
        for repeat in range(3):
            for index, reference in enumerate(expected):
                actual = results[repeat * len(sizes) + index]
                assert actual.raw_prompt == reference.raw_prompt
                assert actual.input_ids == reference.input_ids
                assert torch.equal(actual.pixel_values, reference.pixel_values)
