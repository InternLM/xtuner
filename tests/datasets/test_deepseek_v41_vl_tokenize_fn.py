# Copyright (c) OpenMMLab. All rights reserved.
"""DeepSeek-V4.1 VL tokenize function: the cache and the runtime paths of chats
with images.

The comparison with the preprocessor of the official inference code needs ``XTUNER_TEST_DEEPSEEK_V41_WEIGHTS`` (a
checkpoint directory); the one with the processor of the AutoModel recipes also needs a source checkout of AutoModel in
``XTUNER_TEST_AUTOMODEL_DIR``.

TestCachePath:
    test_cache_key_includes_media_root  切换图片根目录后重建长度缓存，复用字节偏移
    test_assistant_image_cutoff  助手图像各处截断均回退到前一条完整回复
    test_image_source_validation  校验内外层尺寸、空地址和原始占位符
    test_image_errors_hide_source  图片错误不包含签名或内嵌载荷
    test_supplied_sizes_skip_image_io  预填尺寸时不打开图片
    test_missing_size_reads_only_header  本地和内嵌图片只读文件头，计数与训练一致且每实例只告警一次
    test_mixed_sizes_in_dataset  数据集缓存保留混合尺寸样本，并按路径顺序验证已填尺寸
    test_unavailable_image_without_size_is_discarded  缺少尺寸且远程或不可读的图片按坏样本丢弃
    test_images_across_roles  缓存与运行时按消息顺序展开多角色图片
TestAgainstTheOfficialInferenceCode:
    test_system_and_assistant_image_ids  对照官方编码器检查图文、字面控制符和工具调用
"""

import base64
import importlib.util
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from PIL import Image, ImageFile
from pydantic import ValidationError
from tokenizers import Tokenizer, models

from transformers import AutoTokenizer, PreTrainedTokenizerFast
from xtuner._testing.deepseek_v41_automodel import automodel_deepseek_v41_available, load_automodel_deepseek_v41
from xtuner._testing.deepseek_v41_vision import tiny_tokenizer, write_checkpoint_config
from xtuner.v1.data_proto.messages.deepseek_v41_chat import (
    ASSISTANT_TOKEN,
    BOS,
    EOS,
    IMAGE,
    IMAGE_END,
    IMAGE_PLACEHOLDER,
    IMAGE_START,
    TEXT,
    USER,
    DeepseekV41ChatMessages,
    image_span,
)
from xtuner.v1.data_proto.templates import CHAT_TEMPLATE_MAP
from xtuner.v1.datasets.mllm_tokenize_fn import DeepseekV41VLTokenizeFnConfig, DeepseekV41VLTokenizeFunction
from xtuner.v1.datasets.mllm_tokenize_fn.deepseek_v41_image import plan_image_grid, preprocess_image
from xtuner.v1.datasets.vlm_jsonl import VLMJsonlDataset
from xtuner.v1.utils import IGNORE_INDEX, get_logger


CHECKPOINT = os.environ.get("XTUNER_TEST_DEEPSEEK_V41_WEIGHTS")


@pytest.fixture()
def tokenizer():
    return tiny_tokenizer()


@pytest.fixture()
def image_token_id(tokenizer):
    return tokenizer.convert_tokens_to_ids(IMAGE_PLACEHOLDER)


@pytest.fixture()
def model_path(tmp_path, image_token_id):
    """A checkpoint directory without the weights: its ``config.json`` carries
    the released image settings and the image token ID of the tiny
    tokenizer."""
    return write_checkpoint_config(tmp_path / "checkpoint", image_token_id=image_token_id)


def build(tokenizer, model_path, **kwargs):
    return DeepseekV41VLTokenizeFnConfig(model_path=str(model_path), **kwargs).build(tokenizer, anno_name="a.jsonl")


def _save_image(directory, name, size, generator):
    path = directory / f"{name}.png"
    width, height = size
    pixels = torch.randint(0, 256, (height, width, 3), dtype=torch.uint8, generator=generator)
    Image.fromarray(pixels.numpy()).save(path)
    return path


@pytest.fixture()
def images(tmp_path):
    """Images of 100 x 100, 896 x 672 and 1920 x 1080 pixels: one is enlarged,
    one is left alone and one is shrunk."""
    generator = torch.Generator().manual_seed(0)
    return {
        (100, 100): _save_image(tmp_path, "small", (100, 100), generator),
        (896, 672): _save_image(tmp_path, "plain", (896, 672), generator),
        (1920, 1080): _save_image(tmp_path, "wide", (1920, 1080), generator),
    }


def _text(text):
    return {"type": "text", "text": text}


def _image_block(path, size):
    """An image block: the file name, relative to its directory, and the pixel
    size of the image."""
    return {"type": "image_url", "image_url": {"url": Path(path).name, "image_wh": list(size)}}


def _item(paths=(), *, blocks_before=(), system=None, answer="Sure !"):
    """A question about the images, and its answer.

    Args:
        paths: ``(width, height, file)`` of the images.
    """
    blocks = [
        *blocks_before,
        *(_image_block(path, (width, height)) for width, height, path in paths),
        _text("What is this?"),
    ]
    messages = [] if system is None else [{"role": "system", "content": system}]
    messages.append({"role": "user", "content": blocks})
    messages.append({"role": "assistant", "content": answer})
    return {"id": 7, "messages": messages, "thinking_mode": "chat"}


def _discarded(cached):
    """Whether the cache path dropped the sample."""
    return cached["num_tokens"] == 0 and cached["num_img_tokens"] == [0]


def _tail(tokenizer, answer="Sure !"):
    """The tokens after the images: the question, the assistant prompt, the
    answer and its end."""
    return (
        tokenizer.encode("What is this?", add_special_tokens=False)
        + tokenizer.convert_tokens_to_ids([ASSISTANT_TOKEN, "</think>"])
        + tokenizer.encode(f"{answer}{EOS}", add_special_tokens=False)
    )


def _image_spans(token_types):
    """The image spans in the token types: each one begins at its
    ``IMAGE_START``."""
    spans = []
    for token_type in token_types:
        if token_type == IMAGE_START:
            spans.append([])
        if token_type != TEXT:
            spans[-1].append(token_type)
    return spans


def _check_item(item, tokenizer, image_token_id, sizes, *, prefix=(), answer="Sure !", tail=None):
    """Check the layout of a tokenized sample: the prompt, one image span per
    image in reading order, then the rest of the conversation.

    Only the answer and its end count towards the loss.
    """
    grids = [plan_image_grid(*size) for size in sizes]
    input_ids, labels = item["input_ids"], item["labels"]
    token_types = item["token_types"][0].tolist()
    tail = _tail(tokenizer, answer) if tail is None else tail
    assert item["num_tokens"] == len(input_ids) == len(labels) == len(token_types)
    assert item["token_types"].dtype == torch.long and item["token_types"].shape[0] == 1
    assert input_ids[: len(prefix)] == list(prefix) and token_types[: len(prefix)] == [TEXT] * len(prefix)
    assert _image_spans(token_types) == [image_span(grid.n_llm_h, grid.n_llm_w, image_token_id)[1] for grid in grids]
    assert input_ids.count(image_token_id) == sum(grid.num_tokens for grid in grids)
    if tail:
        assert input_ids[-len(tail) :] == tail and token_types[-len(tail) :] == [TEXT] * len(tail)
    kept = [token for token, label in zip(input_ids, labels) if label != IGNORE_INDEX]
    assert kept == tokenizer.encode(f"{answer}{EOS}", add_special_tokens=False)
    assert item["num_img_tokens"] == ([grid.num_patches for grid in grids] or [0])
    assert item["num_imgs"] == [len(sizes)]
    if grids:
        assert item["image_grid_thw"].tolist() == [[1, grid.n_vit_h, grid.n_vit_w] for grid in grids]
        assert item["pixel_values"].dtype == torch.bfloat16
        assert item["pixel_values"].shape == (sum(grid.num_patches for grid in grids), 3, 14, 14)
    else:
        assert "image_grid_thw" not in item and "pixel_values" not in item
    return grids


class TestRuntimeItem:
    def test_one_image(self, tokenizer, image_token_id, model_path, images):
        path = images[100, 100]
        item = build(tokenizer, model_path)(_item([(100, 100, path)]), media_root=str(path.parent))
        grids = _check_item(
            item,
            tokenizer,
            image_token_id,
            [(100, 100)],
            prefix=tokenizer.convert_tokens_to_ids([BOS, USER]),
        )
        # The patches are the preprocessing's own.
        with Image.open(path) as source:
            patches, _ = preprocess_image(source)
        assert torch.equal(item["pixel_values"], patches)
        assert item["num_tokens"] == 2 + grids[0].num_tokens + len(_tail(tokenizer))

    @pytest.mark.parametrize("size", [(896, 672), (1920, 1080)])
    def test_a_size_that_is_left_alone_or_shrunk(self, tokenizer, image_token_id, model_path, images, size):
        path = images[size]
        item = build(tokenizer, model_path)(_item([(*size, path)]), media_root=str(path.parent))
        _check_item(item, tokenizer, image_token_id, [size], prefix=tokenizer.convert_tokens_to_ids([BOS, USER]))

    def test_two_images_are_read_in_order(self, tokenizer, image_token_id, model_path, images):
        first, second = images[100, 100], images[896, 672]
        item = build(tokenizer, model_path)(
            _item([(100, 100, first), (896, 672, second)], blocks_before=[_text("Hello")]),
            media_root=str(first.parent),
        )
        grids = _check_item(
            item,
            tokenizer,
            image_token_id,
            [(100, 100), (896, 672)],
            prefix=tokenizer.convert_tokens_to_ids([BOS, USER]) + tokenizer.encode("Hello", add_special_tokens=False),
        )
        # The first image ends right where the second begins. This tokenizer drops the blank line
        # between the blocks; the released tokenizer keeps it as a token (see the tests against the
        # reference implementations).
        end = len(item["input_ids"]) - len(_tail(tokenizer)) - grids[1].num_tokens
        assert item["token_types"][0, end - 1 : end + 1].tolist() == [IMAGE_END, IMAGE_START]
        assert item["pixel_values"].shape[0] == grids[0].num_patches + grids[1].num_patches

    def test_pure_text(self, tokenizer, model_path):
        item = build(tokenizer, model_path)(_item())
        prefix = tokenizer.convert_tokens_to_ids([BOS, USER])
        _check_item(
            item, tokenizer, None, [], prefix=prefix + tokenizer.encode("What is this?", add_special_tokens=False)
        )
        assert (item["token_types"] == TEXT).all()
        assert item["num_img_tokens"] == [0] and item["num_imgs"] == [0]

    def test_a_system_message_from_the_config(self, tokenizer, image_token_id, model_path, images):
        path = images[100, 100]
        function = build(tokenizer, model_path)
        with_config = build(tokenizer, model_path, system_message="Be nice.")
        item = _item([(100, 100, path)])
        tokenized = with_config(item, media_root=str(path.parent))
        _check_item(
            tokenized,
            tokenizer,
            image_token_id,
            [(100, 100)],
            prefix=tokenizer.convert_tokens_to_ids([BOS, "<｜System｜>"])
            + tokenizer.encode("Be nice.", add_special_tokens=False)
            + tokenizer.convert_tokens_to_ids([USER]),
        )
        # It is the same as a conversation that starts with this system message, and a conversation
        # that has its own is left alone.
        assert (
            tokenized["input_ids"]
            == function(_item([(100, 100, path)], system="Be nice."), media_root=str(path.parent))["input_ids"]
        )
        own = _item([(100, 100, path)], system="Yours.")
        assert (
            with_config(own, media_root=str(path.parent))["input_ids"]
            == function(own, media_root=str(path.parent))["input_ids"]
        )

    def test_the_loss_can_be_kept_on_the_last_answer_only(
        self, tokenizer, image_token_id, model_path, images, monkeypatch
    ):
        monkeypatch.setitem(
            CHAT_TEMPLATE_MAP,
            "deepseek-v4.1",
            CHAT_TEMPLATE_MAP["deepseek-v4.1"].model_copy(update={"only_last_assistant_loss": True}),
        )
        path = images[100, 100]
        messages = [
            {"role": "user", "content": [_image_block(path, (100, 100)), _text("What is this?")]},
            {"role": "assistant", "content": "First ."},
            {"role": "user", "content": "Thanks"},
            {"role": "assistant", "content": "Last ."},
        ]
        item = build(tokenizer, model_path)(
            {"messages": messages, "thinking_mode": "chat"}, media_root=str(path.parent)
        )
        kept = [token for token, label in zip(item["input_ids"], item["labels"]) if label != IGNORE_INDEX]
        assert kept == tokenizer.encode(f"Last .{EOS}", add_special_tokens=False)
        assert item["num_img_tokens"] == [39 * 39]

    def test_an_image_embedded_as_a_data_uri(self, tokenizer, model_path, images):
        path = images[100, 100]
        item = _item([(100, 100, path)])
        data = base64.b64encode(path.read_bytes()).decode("ascii")
        item["messages"][0]["content"][0]["image_url"]["url"] = f"data:image/png;base64,{data}"
        from_file = build(tokenizer, model_path)(_item([(100, 100, path)]), media_root=str(path.parent))
        embedded = build(tokenizer, model_path)(item)
        assert embedded["input_ids"] == from_file["input_ids"]
        assert torch.equal(embedded["pixel_values"], from_file["pixel_values"])


class TestCachePath:
    """检查缓存计数与运行时图文展开的一致性。"""

    @pytest.mark.parametrize(
        "sizes",
        [((100, 100),), ((896, 672),), ((1920, 1080),), ((100, 100), (896, 672), (1920, 1080))],
    )
    def test_the_cache_counts_what_the_runtime_produces(self, tokenizer, model_path, images, sizes):
        function = build(tokenizer, model_path)
        item = _item([(*size, images[size]) for size in sizes])
        runtime = function(item, media_root=str(images[sizes[0]].parent))
        function.set_state("cache")
        cached = function(item)
        assert cached["num_tokens"] == runtime["num_tokens"]
        assert cached["num_img_tokens"] == runtime["num_img_tokens"]
        assert cached["proxy_attn_flops"] > 0

    def test_the_cache_of_a_sample_without_images(self, tokenizer, model_path):
        function = build(tokenizer, model_path)
        item = _item()
        runtime = function(item)
        function.set_state("cache")
        cached = function(item)
        assert cached["num_tokens"] == runtime["num_tokens"] and cached["num_img_tokens"] == [0]

    def test_supplied_sizes_skip_image_io(self, tokenizer, model_path):
        # 即使图片不存在或 URI 无法解码，预填尺寸也足以算出缓存长度。
        item = _item([(84, 42, "absent.png"), (42, 42, "embedded")])
        item["messages"][0]["content"][1]["image_url"]["url"] = "data:image/png;base64,invalid"
        function = build(tokenizer, model_path, min_pixels=1)
        function.set_state("cache")
        with patch.object(Image, "open", side_effect=AssertionError("unexpected image I/O")):
            assert function(item)["num_img_tokens"] == [18, 9]

    @pytest.mark.parametrize("embedded", [False, True])
    def test_missing_size_reads_only_header(self, tokenizer, model_path, tmp_path, embedded):
        # 非方形 JPEG 带旋转标记，缓存与训练均按 Pillow 原始宽高计数。
        path = tmp_path / "rotated.jpg"
        exif = Image.Exif()
        exif[274] = 6
        Image.new("RGB", (126, 42)).save(path, exif=exif)
        url = "data:image/jpeg;base64," + base64.b64encode(path.read_bytes()).decode() if embedded else path.name
        item = _item(blocks_before=[{"type": "image_url", "image_url": {"url": url}}])
        function = build(tokenizer, model_path, min_pixels=1)
        function.set_state("cache")
        warnings = []
        logger = get_logger()
        sink = logger.add(warnings.append, level="WARNING", filter=lambda record: "image_wh" in record["message"])
        try:
            with patch.object(ImageFile.ImageFile, "load", side_effect=AssertionError("decoded pixels")):
                cached = function(item, media_root=str(tmp_path))
                assert function(item, media_root=str(tmp_path)) == cached
        finally:
            logger.remove(sink)
        assert len(warnings) == 1
        function.set_state("runtime")
        runtime = function(item, media_root=str(tmp_path))
        assert cached["num_tokens"] == runtime["num_tokens"] == len(runtime["input_ids"]) > 0
        assert cached["num_img_tokens"] == runtime["num_img_tokens"] == [27]
        assert runtime["image_grid_thw"].tolist() == [[1, 3, 9]]

    @pytest.mark.parametrize("tag", [None, "fixed"])
    def test_cache_key_includes_media_root(self, tokenizer, model_path, tmp_path, monkeypatch, tag):
        # 同一份标注在 A 缺图，在 B 有图，两次切换均不能复用另一个根目录的过滤结果。
        monkeypatch.setenv("XTUNER_TOKENIZE_WORKERS", "1")
        empty, valid = tmp_path / "empty", tmp_path / "valid"
        empty.mkdir()
        valid.mkdir()
        Image.new("RGB", (84, 42)).save(valid / "a.png")
        annotation = tmp_path / "images.jsonl"
        row = _item(blocks_before=[{"type": "image_url", "image_url": "a.png"}])
        annotation.write_text(json.dumps(_item()) + "\n" + json.dumps(row) + "\n")
        cache = tmp_path / "cache"
        fn = build(tokenizer, model_path, min_pixels=1)

        def dataset(root):
            return VLMJsonlDataset(
                anno_path=annotation,
                tokenize_fn=fn,
                media_root=str(root),
                cache_dir=cache,
                cache_tag=tag,
                enable_mmap_shared=True,
            )

        monkeypatch.chdir(empty)
        assert len(dataset("")) == 1
        loaded = dataset(valid)
        assert len(loaded) == 2 and loaded.num_tokens[1] == loaded[1]["num_tokens"]
        assert loaded[1]["num_img_tokens"] == [18]
        assert len(dataset(empty)) == 1
        assert len(list(cache.glob("*/offsets.npy"))) == 1
        assert len(list(cache.glob("*/*/jsonl_meta"))) == 2

    def test_assistant_image_cutoff(self, tokenizer, model_path, tmp_path):
        # 图前、图内、图后和 EOS 前的上限都必须连同本轮文本和图像一起回退。
        Image.new("RGB", (42, 42)).save(tmp_path / "a.png")
        Image.new("RGB", (84, 42)).save(tmp_path / "b.png")
        first = _item([(42, 42, "a.png")])["messages"]
        second = [_text("Sure"), _image_block("b.png", (84, 42)), _text("world !")]
        row = {
            "messages": [*first, {"role": "user", "content": "Hello"}, {"role": "assistant", "content": second}],
            "drop_thinking": False,
        }
        fn = build(tokenizer, model_path, min_pixels=1)
        prefix = fn({**row, "messages": first}, media_root=str(tmp_path))
        full = fn(row, media_root=str(tmp_path))
        types = full["mm_token_type_ids"][0].tolist()
        start = types.index(IMAGE_START, prefix["num_tokens"])
        end = types.index(IMAGE_END, start) + 1
        for limit in (start, start + 1, end, full["num_tokens"] - 1):
            limited = build(tokenizer, model_path, min_pixels=1, max_length=limit)
            result = limited(row, media_root=str(tmp_path))
            for key in ("input_ids", "labels", "num_tokens", "num_imgs", "num_img_tokens"):
                assert result[key] == prefix[key]
            for key in ("mm_token_type_ids", "pixel_values", "image_grid_thw"):
                assert torch.equal(result[key], prefix[key])
            limited.set_state("cache")
            cached = limited(row)
            assert cached["num_tokens"] == prefix["num_tokens"] and cached["num_img_tokens"] == [9]

    def test_image_source_validation(self, tokenizer, model_path):
        # 内层空尺寸保留外层有效值，错误的地址、尺寸冲突及被覆盖的占位符必须拒绝。
        fn = build(tokenizer, model_path, min_pixels=1)
        fn.set_state("cache")
        source = {"url": "https://host/a.png", "image_wh": None}
        block = {"type": "image_url", "image_url": source, "image_wh": [[84, 42]]}
        row = _item(blocks_before=[block])
        assert fn(row)["num_img_tokens"] == [18]
        source["image_wh"] = [42, 42]
        assert _discarded(fn(row))
        source["image_wh"] = None
        for url in (None, "", "  "):
            source["url"] = url
            assert _discarded(fn(row))
        row["messages"][0] = {"role": "user", "content": IMAGE_PLACEHOLDER, "content_blocks": [_text("clean")]}
        assert _discarded(fn(row))

    def test_image_errors_hide_source(self, tokenizer, model_path, tmp_path):
        # 远程缺尺寸警告与内嵌图尺寸不符异常均不得泄露原始图片数据。
        fn = build(tokenizer, model_path)
        fn.set_state("cache")
        warnings = []
        logger = get_logger()
        sink = logger.add(warnings.append, level="WARNING")
        try:
            assert _discarded(
                fn(_item(blocks_before=[{"type": "image_url", "image_url": "https://host/a?sig=SECRET"}]))
            )
        finally:
            logger.remove(sink)
        assert "require image_wh" in "".join(warnings) and "SECRET" not in "".join(warnings)
        path = tmp_path / "a.png"
        Image.new("RGB", (42, 42)).save(path)
        payload = base64.b64encode(path.read_bytes()).decode()
        fn.set_state("runtime")
        block = {"type": "image", "data": payload, "image_wh": [84, 42]}
        with pytest.raises(RuntimeError, match="does not match") as error:
            fn(_item(blocks_before=[block]))
        assert payload not in str(error.value)

    def test_mixed_sizes_in_dataset(self, tokenizer, model_path, tmp_path, monkeypatch):
        # 前后两张缺尺寸时，中间一张仍按自己的尺寸校验，JSONL 缓存与训练复用相同的 media_root。
        monkeypatch.setenv("XTUNER_TOKENIZE_WORKERS", "1")
        paths = [(84, 42, "a.png"), (42, 42, "b.png"), (42, 126, "c.png")]
        for width, height, name in paths:
            Image.new("RGB", (width, height)).save(tmp_path / name)
        item = _item(paths)
        blocks = item["messages"][0]["content"]
        for index in (0, 2):
            del blocks[index]["image_url"]["image_wh"]
        annotation = tmp_path / "images.jsonl"
        annotation.write_text(json.dumps(item) + "\n")
        function = build(tokenizer, model_path, min_pixels=1)
        dataset = VLMJsonlDataset(anno_path=annotation, tokenize_fn=function, media_root=str(tmp_path))
        assert len(dataset) == 1
        runtime = dataset[0]
        assert dataset.num_tokens[0] == runtime["num_tokens"] > 0
        assert runtime["num_img_tokens"] == [18, 9, 27]
        blocks[1]["image_url"]["image_wh"] = [84, 42]
        with pytest.raises(RuntimeError, match="does not match"):
            function(item, media_root=str(tmp_path))

    @pytest.mark.parametrize(
        "url",
        ["s3://bucket/a", "http://host/a", "https://host/a", "absent.png", "broken.png", "data:image/png;base64,?"],
    )
    def test_unavailable_image_without_size_is_discarded(self, tokenizer, model_path, tmp_path, url):
        # 缺失尺寸的远端或损坏图片只丢弃当前样本，远端不尝试打开。
        (tmp_path / "broken.png").write_bytes(b"bad image")
        item = _item(blocks_before=[{"type": "image_url", "image_url": {"url": url}}])
        function = build(tokenizer, model_path)
        function.set_state("cache")
        with patch.object(Image, "open", wraps=Image.open) as opened:
            assert _discarded(function(item, media_root=str(tmp_path)))
            if "://" in url:
                opened.assert_not_called()

    def test_a_size_that_disagrees_with_the_image(self, tokenizer, model_path, images):
        """The cache counts from the size in the data; the runtime refuses an
        image of another size, which would train as a span of another
        length."""
        path = images[100, 100]
        item = _item([(896, 672, path)])
        function = build(tokenizer, model_path)
        function.set_state("cache")
        assert function(item)["num_tokens"] == 2 + 370 + len(_tail(tokenizer))
        function.set_state("runtime")
        with pytest.raises(RuntimeError, match="does not match"):
            function(item, media_root=str(path.parent))

    @pytest.mark.parametrize(
        "size",
        ["Infinity", "1e308", "1e200", "NaN", "100.5", "true", '"896"'],
    )
    def test_a_size_that_is_not_a_whole_number_of_pixels_is_discarded(self, tokenizer, model_path, size):
        """JSON takes ``Infinity``, ``1e308`` and ``NaN`` as they are.

        A size that is not a whole
        number of pixels is damaged data: refused with an error the cache workers survive, not with the
        overflow an infinite size met, and not taken for the plan of an image of no real size.
        """
        item = json.loads(
            '{"messages": [{"role": "user", "content": '
            '[{"type": "image_url", "image_url": {"url": "a.png", "image_wh": [' + size + ", 100]}}, "
            '{"type": "text", "text": "hi"}]}, {"role": "assistant", "content": "x"}]}'
        )
        function = build(tokenizer, model_path)
        function.set_state("cache")
        assert _discarded(function(item))

    def test_an_edge_no_image_can_have_is_discarded(self, tokenizer, model_path):
        """An edge of ``10**400`` pixels is a whole number, and larger than any
        image.

        Left in, it overflowed on its way to a float in the plan, with an error the cache workers do not survive. It is
        refused with one they do, like a size that is not a whole number of pixels.
        """
        with pytest.raises(ValueError, match="at most"):
            plan_image_grid(10**400, 100)
        item = json.loads(
            '{"messages": [{"role": "user", "content": '
            '[{"type": "image_url", "image_url": {"url": "a.png", "image_wh": [' + "1" + "0" * 400 + ", 100]}}, "
            '{"type": "text", "text": "hi"}]}, {"role": "assistant", "content": "x"}]}'
        )
        function = build(tokenizer, model_path)
        function.set_state("cache")
        assert _discarded(function(item))

    def test_a_cut_inside_an_image_span_discards_the_sample(self, tokenizer, model_path, images):
        path = images[100, 100]
        item = _item([(100, 100, path)])
        # The span of a 100 x 100 image is 184 tokens long and starts at token 2.
        for max_length in (100, 185):
            function = build(tokenizer, model_path, max_length=max_length)
            function.set_state("cache")
            assert _discarded(function(item))
            function.set_state("runtime")
            with pytest.raises(RuntimeError, match="cuts an image span"):
                function(item, media_root=str(path.parent))

    def test_a_cut_after_an_image_span_drops_the_images_behind_it(self, tokenizer, image_token_id, model_path, images):
        first, second = images[100, 100], images[896, 672]
        item = _item([(100, 100, first), (896, 672, second)])
        # The span of a 100 x 100 image is 184 tokens long and starts at token 2.
        function = build(tokenizer, model_path, max_length=2 + 184)
        runtime = function(item, media_root=str(first.parent))
        assert runtime["num_tokens"] == 2 + 184
        assert runtime["input_ids"].count(image_token_id) == 184
        assert _image_spans(runtime["token_types"][0].tolist()) == [image_span(13, 13, image_token_id)[1]]
        # The second image is gone with its patches, and with it the answer.
        assert runtime["image_grid_thw"].tolist() == [[1, 39, 39]]
        assert runtime["pixel_values"].shape == (39 * 39, 3, 14, 14)
        assert runtime["num_img_tokens"] == [39 * 39] and runtime["num_imgs"] == [1]
        assert all(label == IGNORE_INDEX for label in runtime["labels"])
        function.set_state("cache")
        cached = function(item)
        assert cached["num_tokens"] == runtime["num_tokens"]
        assert cached["num_img_tokens"] == runtime["num_img_tokens"]

    def test_a_cut_before_every_image_counts_zero_image_tokens(self, tokenizer, model_path, images):
        path = images[100, 100]
        item = _item([(100, 100, path)])
        function = build(tokenizer, model_path, max_length=2)
        runtime = function(item, media_root=str(path.parent))
        assert runtime["num_img_tokens"] == [0] and runtime["num_imgs"] == [0]
        assert "pixel_values" not in runtime
        function.set_state("cache")
        assert function(item)["num_img_tokens"] == [0]

    def test_a_video_is_discarded(self, tokenizer, model_path):
        """A video is damaged data for this model: an error the cache workers
        survive, and a sample the runtime refuses."""
        item = {"messages": [{"role": "user", "content": [{"type": "video", "video": {"url": "a.mp4"}}]}]}
        function = build(tokenizer, model_path)
        function.set_state("cache")
        assert _discarded(function(item))
        function.set_state("runtime")
        with pytest.raises(RuntimeError, match="not videos"):
            function(item)

    def test_a_string_in_a_content_list_is_discarded(self, tokenizer, model_path, images):
        """The chat template does not render a content list that holds a plain
        string.

        The refusal
        is one the cache workers survive: the sample is dropped there and refused at the runtime.
        """
        path = images[100, 100]
        item = _item([(100, 100, path)], blocks_before=["look"])
        function = build(tokenizer, model_path)
        function.set_state("cache")
        assert _discarded(function(item))
        function.set_state("runtime")
        with pytest.raises(NotImplementedError, match="renders text and image blocks"):
            function(item, media_root=str(path.parent))

    def test_a_message_that_is_not_an_object_is_discarded(self, tokenizer, model_path):
        """A message that is not an object is refused by the shared collector,
        with an error the cache workers survive."""
        item = {"messages": ["hi", {"role": "assistant", "content": "x"}]}
        function = build(tokenizer, model_path)
        function.set_state("cache")
        assert _discarded(function(item))
        function.set_state("runtime")
        with pytest.raises(RuntimeError, match="TypeError"):
            function(item)

    def test_a_placeholder_spelled_as_the_tokenizer_spells_it_is_discarded(self, tmp_path):
        """The placeholder is refused by the ID it is encoded to, whatever the
        spelling: a tokenizer that spells it otherwise than the release passes
        the check by name."""
        tokenizer = tiny_tokenizer(with_image_placeholder=False)
        spelling = "<｜another_image｜>"
        tokenizer.add_tokens([spelling])
        image_token_id = tokenizer.convert_tokens_to_ids(spelling)
        model_path = write_checkpoint_config(tmp_path / "checkpoint", image_token_id=image_token_id)
        function = build(tokenizer, model_path, literal_special_tokens=False)
        item = {"messages": [{"role": "user", "content": f"Look {spelling}"}, {"role": "assistant", "content": "x"}]}
        function.set_state("cache")
        assert _discarded(function(item))
        function.set_state("runtime")
        with pytest.raises(RuntimeError, match="spells the image placeholder"):
            function(item)

    def test_images_across_roles(self, tokenizer, image_token_id, model_path, images):
        # 三种尺寸分别来自系统、用户和助手，展开后的图片槽位全部屏蔽。
        sizes = [(100, 100), (896, 672), (1920, 1080)]
        system, user, assistant = sizes
        item = _item(
            [(*user, images[user])],
            system=[_image_block(images[system], system)],
            answer=[_text("Sure"), _image_block(images[assistant], assistant), _text("!")],
        )
        function = build(tokenizer, model_path)
        function.set_state("cache")
        cached = function(item)
        function.set_state("runtime")
        runtime = function(item, media_root=str(images[user].parent))
        _check_item(runtime, tokenizer, image_token_id, sizes, tail=[])
        assert cached["num_tokens"] == runtime["num_tokens"]
        assert cached["num_img_tokens"] == runtime["num_img_tokens"]
        for token, label in zip(runtime["input_ids"], runtime["labels"], strict=True):
            if token == image_token_id:
                assert label == IGNORE_INDEX

    @pytest.mark.parametrize("content", [f"Look {IMAGE_PLACEHOLDER}", [_text(f"Look {IMAGE_PLACEHOLDER}")]])
    def test_a_text_that_spells_the_placeholder_is_discarded(self, tokenizer, model_path, content):
        item = {"messages": [{"role": "user", "content": content}, {"role": "assistant", "content": "x"}]}
        function = build(tokenizer, model_path)
        function.set_state("cache")
        assert _discarded(function(item))
        function.set_state("runtime")
        with pytest.raises(ValueError, match="image placeholder"):
            function(item)


class TestConstruction:
    def test_the_config_builds_the_function(self, tokenizer, image_token_id, model_path):
        function = build(tokenizer, model_path, max_length=512)
        assert isinstance(function, DeepseekV41VLTokenizeFunction)
        assert function.sizing.patch_size == 14 and function.max_length == 512
        assert function.image_token_id == image_token_id and function.data_name == "a.jsonl"

    def test_a_tokenizer_that_spells_the_placeholder_differently_is_refused(self, tokenizer, tmp_path):
        model_path = write_checkpoint_config(tmp_path / "checkpoint", image_token_id=129264)
        with pytest.raises(ValueError, match="spells the image placeholder"):
            build(tokenizer, model_path)

    def test_a_tokenizer_that_does_not_know_the_placeholder_takes_the_checkpoints_id(self, tmp_path, images):
        tokenizer = tiny_tokenizer(with_image_placeholder=False)
        # A tokenizer that does not know the placeholder answers with its unknown token.
        assert tokenizer.convert_tokens_to_ids(IMAGE_PLACEHOLDER) == tokenizer.unk_token_id
        path = images[100, 100]
        item = build(tokenizer, write_checkpoint_config(tmp_path / "checkpoint"))(
            _item([(100, 100, path)]), media_root=str(path.parent)
        )
        _check_item(item, tokenizer, 129264, [(100, 100)], prefix=tokenizer.convert_tokens_to_ids([BOS, USER]))

    def test_a_tokenizer_without_the_chat_special_tokens_is_refused_at_construction(self, tmp_path):
        # 不带聊天特殊 token 的分词器在构造时就报错，而不是到第一条样本分词时才当作脏数据丢掉。
        plain = PreTrainedTokenizerFast(tokenizer_object=Tokenizer(models.WordLevel({"[UNK]": 0}, unk_token="[UNK]")))
        plain.unk_token = "[UNK]"
        with pytest.raises(ValueError, match="does not carry"):
            build(plain, write_checkpoint_config(tmp_path / "checkpoint"))

    def test_the_hash_covers_what_changes_the_token_count(self, tokenizer, model_path, tmp_path, image_token_id):
        reference = build(tokenizer, model_path).hash()
        assert build(tokenizer, model_path).hash() == reference
        for function in (
            build(tokenizer, model_path, max_length=512),
            build(tokenizer, model_path, system_message="Be nice."),
            build(tokenizer, write_checkpoint_config(tmp_path / "tokens", image_token_id, max_image_tokens=256)),
            build(tokenizer, write_checkpoint_config(tmp_path / "pixels", image_token_id, min_pixels=100000)),
        ):
            assert function.hash() != reference
        assert build(tokenizer, model_path, hash="mine").hash() == "mine"
        # The directory of the checkpoint is not part of it: a symlink to it changes nothing.
        link = tmp_path / "link"
        link.symlink_to(model_path)
        assert build(tokenizer, link).hash() == reference


# ---- the reference implementations ----

needs_checkpoint = pytest.mark.skipif(not CHECKPOINT, reason="set XTUNER_TEST_DEEPSEEK_V41_WEIGHTS")
needs_automodel = pytest.mark.skipif(
    not (CHECKPOINT and automodel_deepseek_v41_available()),
    reason="set XTUNER_TEST_DEEPSEEK_V41_WEIGHTS and XTUNER_TEST_AUTOMODEL_DIR",
)

# The images `small` (100 x 100), `plain` (896 x 672), `wide` (1920 x 1080) and `odd` (378 x 391):
# enlarged, left alone, shrunk, and padded on one edge.
REFERENCE_IMAGES = {"small": (100, 100), "plain": (896, 672), "wide": (1920, 1080), "odd": (378, 391)}
CONVERSATIONS = ("one_image", "system_and_text_around_the_image", "two_images_and_two_turns")


def _conversation(name, root):
    """A conversation about images given by their absolute paths, the form the
    reference implementations read."""

    def image(key):
        return {"type": "image_url", "image_url": {"url": str(root / f"{key}.png")}}

    def text(value):
        return {"type": "text", "text": value}

    return {
        "one_image": [
            {"role": "user", "content": [image("small"), text("What does this image show?")]},
            {"role": "assistant", "content": "A noise field."},
        ],
        "system_and_text_around_the_image": [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": [text("Look:"), image("wide"), text("Describe it.")]},
            {"role": "assistant", "content": "A wide noise field.\n\nWith two paragraphs."},
        ],
        "two_images_and_two_turns": [
            {"role": "user", "content": [image("small"), text(""), image("odd")]},
            {"role": "assistant", "content": "Two images, 3.14 and 中文。"},
            {"role": "user", "content": [text("And this one?"), image("plain"), text("")]},
            {"role": "assistant", "content": "Another one."},
        ],
    }[name]


@pytest.fixture()
def reference_images(tmp_path):
    generator = torch.Generator().manual_seed(0)
    return {name: _save_image(tmp_path, name, size, generator) for name, size in REFERENCE_IMAGES.items()}


def _with_sizes(messages, root):
    """The conversation in the form of the dataset: the image files by their
    name under ``root``, each with its pixel size."""
    messages = [dict(message) for message in messages]
    for message in messages:
        if isinstance(message.get("content"), list):
            content = []
            for block in message["content"]:
                if block["type"] == "image_url":
                    path = Path(block["image_url"]["url"])
                    with Image.open(path) as image:
                        block = _image_block(path, image.size)
                content.append(block)
            message["content"] = content
    return messages


def _ours(tokenizer, messages, root):
    function = DeepseekV41VLTokenizeFnConfig(model_path=CHECKPOINT).build(tokenizer, anno_name="a.jsonl")
    return function({"messages": messages, "thinking_mode": "chat"}, media_root=str(root))


def _check_against(ours, tokens, token_types, patches, grids):
    """Ours against a reference: the token IDs; the token types, ours being the
    reference's exact values; the patches; and the patch grids (rows,
    columns)."""
    assert ours["input_ids"] == tokens
    assert ours["token_types"][0].tolist() == token_types
    assert torch.equal(ours["pixel_values"], patches)
    assert ours["image_grid_thw"][:, 1:].tolist() == grids


@pytest.fixture()
def release():
    """The encoder and the image preprocessor of the release, read from the
    checkpoint directory.

    The preprocessor takes the spelling of the image placeholder from the encoder.
    """
    directory = Path(CHECKPOINT)
    encoding = importlib.util.spec_from_file_location("encoding", directory / "encoding" / "encoding.py")
    encoder = importlib.util.module_from_spec(encoding)
    # Put back what was there should the loading fail half way: a module left half initialized would
    # be imported by whatever comes next in this process.
    before = sys.modules.get("encoding")
    sys.modules["encoding"] = encoder
    try:
        encoding.loader.exec_module(encoder)
        spec = importlib.util.spec_from_file_location(
            "official_image_processor", directory / "inference" / "image_processor.py"
        )
        preprocessor = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(preprocessor)
        yield encoder, preprocessor
    finally:
        if before is None:
            sys.modules.pop("encoding", None)
        else:
            sys.modules["encoding"] = before


class TestAgainstTheOfficialInferenceCode:
    """The released ``encoding.py`` renders the conversation and the released
    ``inference/image_processor.py`` expands the images: token for token and
    patch for patch."""

    @needs_checkpoint
    def test_system_and_assistant_image_ids(self, release):
        # 直接对照 1214 的字面编码，图片后的工具调用和 EOS 仍参与监督。
        encoder, _ = release
        tokenizer = AutoTokenizer.from_pretrained(CHECKPOINT, trust_remote_code=False)
        messages = [
            {
                "role": "system",
                "content": [_text("<think>"), _image_block("ref.png", (100, 100)), _text("<｜ref｜>")],
                "tools": [{"type": "function", "function": {"name": "lookup", "parameters": {"type": "object"}}}],
            },
            {"role": "user", "content": "Compare <think> and <｜ref｜>:"},
            {
                "role": "assistant",
                "content": [_text("<think> <｜ref｜>"), _image_block("answer.png", (100, 100))],
                "tool_calls": [{"type": "function", "function": {"name": "lookup", "arguments": {}}}],
            },
        ]
        prompt, media = encoder.encode_messages(messages, thinking_mode="thinking", return_multi_modal_data=True)
        assert [image["url"] for image in media["images"]] == ["ref.png", "answer.png"]
        image_id = tokenizer.convert_tokens_to_ids(IMAGE_PLACEHOLDER)
        chat = DeepseekV41ChatMessages(messages=messages)
        assert (
            chat.get_prompt()
            == prompt
            == tokenizer.apply_chat_template(messages, tokenize=False, thinking_mode="thinking")
        )
        item = chat.tokenize_with_images(tokenizer, image_spans=[([image_id], [IMAGE])] * 2)
        assert item["input_ids"] == encoder.tokenize_prompt(prompt, tokenizer)
        first_image, last_image = [i for i, token in enumerate(item["input_ids"]) if token == image_id]
        assert item["labels"][first_image] == item["labels"][last_image] == IGNORE_INDEX
        assert item["labels"][last_image + 1 :] == item["input_ids"][last_image + 1 :]

    @needs_checkpoint
    @pytest.mark.parametrize("name", CONVERSATIONS)
    def test_matches_the_encoder_and_the_preprocessor(self, name, reference_images, release):
        encoder, preprocessor = release
        root = next(iter(reference_images.values())).parent
        tokenizer = AutoTokenizer.from_pretrained(CHECKPOINT, trust_remote_code=False)
        messages = _conversation(name, root)

        prompt, media = encoder.encode_messages(messages, thinking_mode="chat", return_multi_modal_data=True)
        assert prompt == DeepseekV41ChatMessages(messages=messages, thinking_mode="chat").get_prompt()
        arguments = SimpleNamespace(
            vision_patch_size=14,
            vision_max_wh_ratio=None,
            vision_min_pixels=295936,
            vision_downsample_ratio=3,
            vision_max_n_token=1024,
            image_token_id=129264,
            vision_enabled=True,
        )
        tokens, token_types, image_inputs = preprocessor.prepare_vl_inputs(
            prompt, media["images"], tokenizer, arguments
        )
        _check_against(
            _ours(tokenizer, _with_sizes(messages, root), root),
            tokens,
            token_types,
            torch.cat([image.patches for image in image_inputs]),
            [[image.n_vit_h, image.n_vit_w] for image in image_inputs],
        )


class TestAgainstTheAutoModelRecipes:
    """The processor the AutoModel recipes fine-tune with: the rendered prompt,
    the token IDs, the token types and the patches."""

    @needs_automodel
    @pytest.mark.parametrize("name", CONVERSATIONS)
    def test_matches_the_processor(self, name, reference_images):
        load_automodel_deepseek_v41()
        from nemo_automodel.components.models.deepseek_v41.config import DeepseekV41Config
        from nemo_automodel.components.models.deepseek_v41.processing import DeepseekV41Processor

        root = next(iter(reference_images.values())).parent
        tokenizer = AutoTokenizer.from_pretrained(CHECKPOINT, trust_remote_code=False)
        with open(Path(CHECKPOINT) / "config.json", encoding="utf-8") as file:
            theirs = DeepseekV41Processor(tokenizer, DeepseekV41Config(**json.load(file)))
        messages = _conversation(name, root)
        assert theirs.apply_chat_template(messages, tokenize=False, add_generation_prompt=False) == (
            DeepseekV41ChatMessages(messages=messages, thinking_mode="chat").get_prompt()
        )
        batch = theirs.apply_chat_template(messages, tokenize=True, return_dict=True, add_generation_prompt=False)
        _check_against(
            _ours(tokenizer, _with_sizes(messages, root), root),
            batch["input_ids"][0],
            batch["vision_token_types"][0],
            batch["pixel_values"],
            batch["image_grid_hws"].tolist(),
        )


class _RecordingOssLoader:
    """Stands in for the singleton loader: records the call and hands back a
    small image."""

    def __init__(self):
        self.calls = []

    def __call__(self, path, image_type="image", **kwargs):
        self.calls.append((path, image_type))
        return Image.new("RGB", (4, 4))


class TestS3ImagesAndTheIgnoredKnobs:
    def test_an_s3_read_goes_through_the_loaders_call(self, tokenizer, model_path):
        # 走 loader 的 __call__ 而不是直接摸它的 client：慢读的 debug 计时只在 call 里。
        fn = build(tokenizer, model_path)
        loader = _RecordingOssLoader()
        fn.oss_loader = loader
        image = fn._load_image("s3://bucket/img.png", "")
        assert loader.calls == [("s3://bucket/img.png", "image")]
        assert image.size == (4, 4)

    @pytest.mark.parametrize(
        "field,value",
        [("chat_template", "qwen"), ("add_bos_token", True), ("add_eos_token", False)],
    )
    def test_a_knob_the_chat_renderer_ignores_is_refused(self, model_path, field, value):
        # 基类带着给别的分词器用的三个旋钮；在这里它们不起作用，非默认值当场拒绝，不静默吞掉。
        with pytest.raises(ValidationError, match="no effect here"):
            DeepseekV41VLTokenizeFnConfig(model_path=str(model_path), **{field: value})

    def test_the_default_knobs_still_build(self, tokenizer, model_path):
        build(tokenizer, model_path)
