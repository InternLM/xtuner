"""RLQwen3VLTokenizeFunction 真实处理链路的超长过滤与缓存签名测试。

覆盖的行为（一级为 TestClass，二级为 test 函数）：

- TestRLQwen3VLTokenize —— 真实 Qwen3VLTokenizeFunction 路径下的超长过滤、边界放行与无截断语义：
  - test_pure_text_overlong_is_filtered_in_cache_and_rejected_in_runtime
  - test_multimodal_overlong_is_filtered_in_cache_and_rejected_in_runtime
  - test_exact_max_length_and_unbounded_prompts_succeed
- TestRLQwen3VLTokenizeHash —— 缓存签名覆盖模板、生成选项及父类处理器配置：
  - test_hash_tracks_config_and_differs_from_sft
"""

import pytest
from PIL import Image
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace

from transformers import PreTrainedTokenizerFast, Qwen2VLImageProcessor, Qwen3VLProcessor
from transformers.models.qwen3_vl.video_processing_qwen3_vl import Qwen3VLVideoProcessor
from xtuner.v1.data_proto.rl_data import Status
from xtuner.v1.datasets.mllm_tokenize_fn.qwen3_vl_tokenize_fn import Qwen3VLTokenizeFnConfig
from xtuner.v1.datasets.rl_tokenize_fn.qwen3_vl_tokenize_fn import (
    RLQwen3VLTokenizeFnConfig,
    replace_image_context_and_collect_media_data,
)


@pytest.fixture(scope="module")
def qwen_processor_env(tmp_path_factory):
    """Build a self-contained local Qwen3VLProcessor directory without mocking
    parent tokenization."""
    root = tmp_path_factory.mktemp("qwen3-vl-proc")
    vocab = {
        "<unk>": 0,
        "<|endoftext|>": 1,
        "<|im_start|>": 2,
        "<|im_end|>": 3,
        "<|vision_start|>": 4,
        "<|vision_end|>": 5,
        "<|image_pad|>": 6,
        "<|video_pad|>": 7,
        "<think>": 8,
        "</think>": 9,
        "user": 10,
        "assistant": 11,
        "system": 12,
        "hello": 13,
        "world": 14,
        "token": 15,
        "\n": 16,
    }
    tok_obj = Tokenizer(WordLevel(vocab, unk_token="<unk>"))
    tok_obj.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=tok_obj,
        unk_token="<unk>",
        eos_token="<|im_end|>",
        additional_special_tokens=[
            "<|im_start|>",
            "<|im_end|>",
            "<|vision_start|>",
            "<|vision_end|>",
            "<|image_pad|>",
            "<|video_pad|>",
            "<think>",
            "</think>",
        ],
    )
    proc = Qwen3VLProcessor(
        image_processor=Qwen2VLImageProcessor(
            patch_size=16,
            merge_size=2,
            min_pixels=4 * 32 * 32,
            max_pixels=16384 * 32 * 32,
        ),
        tokenizer=tokenizer,
        video_processor=Qwen3VLVideoProcessor(patch_size=16, merge_size=2),
    )
    proc_dir = root / "processor"
    proc.save_pretrained(proc_dir)

    img_a = root / "img_a.png"
    img_b = root / "img_b.png"
    Image.new("RGB", (64, 64), (20, 40, 60)).save(img_a)
    Image.new("RGB", (64, 64), (60, 40, 20)).save(img_b)
    return str(proc_dir), tokenizer, str(img_a), str(img_b)


def _text_item(words: int = 8) -> dict:
    return {
        "prompt": [{"role": "user", "content": " ".join(["hello"] * words)}],
        "data_source": "text",
    }


def _image_item(images: list[str], text: str = "hello") -> dict:
    content: list[dict] = [{"type": "image_url", "image_url": {"url": path, "image_wh": [64, 64]}} for path in images]
    placeholders = " ".join(["<IMG_CONTEXT>"] * len(images))
    content.append({"type": "text", "text": f"{placeholders} {text}"})
    return {"prompt": [{"role": "user", "content": content}], "data_source": "vl"}


class TestRLQwen3VLTokenize:
    """真实 Qwen3VLTokenizeFunction 路径下的超长过滤、边界放行与无截断语义。"""

    @pytest.mark.parametrize("chat_template", ["qwen3-vl", "qwen3.5-vl"])
    def test_pure_text_overlong_is_filtered_in_cache_and_rejected_in_runtime(
        self, qwen_processor_env, chat_template: str
    ) -> None:
        # 行为：纯文本超长样本走真实 calc_num_tokens_pure_text_get_item 与 pure_text_get_item，cache 返回 num_tokens=0、runtime 抛 ValueError。
        proc_dir, tokenizer, _, _ = qwen_processor_env
        item = _text_item(words=10)

        unbounded = RLQwen3VLTokenizeFnConfig(
            processor_path=proc_dir,
            chat_template=chat_template,
            add_generation_prompt=True,
            max_length=None,
        ).build(tokenizer)
        unbounded.set_state("runtime")
        full_len = len(unbounded(item).extra_fields["train_prompt_ids"])

        bounded = RLQwen3VLTokenizeFnConfig(
            processor_path=proc_dir,
            chat_template=chat_template,
            add_generation_prompt=True,
            max_length=full_len - 1,
        ).build(tokenizer)
        bounded.set_state("cache")
        assert bounded(item)["num_tokens"] == 0
        bounded.set_state("runtime")
        with pytest.raises(ValueError, match="exceeds max_length"):
            bounded(item)

    @pytest.mark.parametrize("chat_template", ["qwen3-vl", "qwen3.5-vl"])
    @pytest.mark.parametrize("image_count", [1, 2])
    def test_multimodal_overlong_is_filtered_in_cache_and_rejected_in_runtime(
        self, qwen_processor_env, chat_template: str, image_count: int
    ) -> None:
        # 行为：单图与多图超长样本经真实多模态路径在 cache 标记 num_tokens=0 过滤、runtime 拒绝截断并保留完整图片占位。
        proc_dir, tokenizer, img_a, img_b = qwen_processor_env
        item = _image_item([img_a, img_b][:image_count], text="hello world")

        unbounded = RLQwen3VLTokenizeFnConfig(
            processor_path=proc_dir,
            chat_template=chat_template,
            add_generation_prompt=True,
            max_length=None,
        ).build(tokenizer)
        unbounded.set_state("cache")
        cached_full = unbounded(item)
        unbounded.set_state("runtime")
        state_full = unbounded(item)
        full_len = len(state_full.extra_fields["train_prompt_ids"])
        assert cached_full["num_tokens"] == state_full.num_tokens == full_len
        assert state_full.extra_fields["train_prompt_ids"].count(unbounded.img_context_token_id) == 4 * image_count

        bounded = RLQwen3VLTokenizeFnConfig(
            processor_path=proc_dir,
            chat_template=chat_template,
            add_generation_prompt=True,
            max_length=full_len - 1,
        ).build(tokenizer)
        bounded.set_state("cache")
        assert bounded(item)["num_tokens"] == 0
        bounded.set_state("runtime")
        with pytest.raises(ValueError, match="exceeds max_length"):
            bounded(item)

    @pytest.mark.parametrize("chat_template", ["qwen3-vl", "qwen3.5-vl"])
    def test_exact_max_length_and_unbounded_prompts_succeed(self, qwen_processor_env, chat_template: str) -> None:
        # 行为：长度恰好等于 max_length 或 max_length=None 时，cache 与 runtime 均保留完整长度且不截断。
        proc_dir, tokenizer, img_a, _ = qwen_processor_env
        for item in (_text_item(words=4), _image_item([img_a], text="hello")):
            unbounded = RLQwen3VLTokenizeFnConfig(
                processor_path=proc_dir,
                chat_template=chat_template,
                add_generation_prompt=True,
                max_length=None,
            ).build(tokenizer)
            unbounded.set_state("runtime")
            exact_len = len(unbounded(item).extra_fields["train_prompt_ids"])

            exact_fn = RLQwen3VLTokenizeFnConfig(
                processor_path=proc_dir,
                chat_template=chat_template,
                add_generation_prompt=True,
                max_length=exact_len,
            ).build(tokenizer)
            exact_fn.set_state("cache")
            assert exact_fn(item)["num_tokens"] == exact_len
            exact_fn.set_state("runtime")
            state = exact_fn(item)
            assert state.num_tokens == len(state.extra_fields["train_prompt_ids"]) == exact_len


class TestRLQwen3VLTokenizeHash:
    """缓存签名覆盖模板、生成选项及父类处理器配置。"""

    def test_hash_tracks_config_and_differs_from_sft(self, qwen_processor_env) -> None:
        # 行为：RLQwen3VLTokenizeFunction.hash() 带版本前缀并随关键配置变化，且与 SFT 缓存键隔离。
        proc_dir, tokenizer, _, _ = qwen_processor_env
        base_cfg = RLQwen3VLTokenizeFnConfig(
            processor_path=proc_dir,
            chat_template="qwen3-vl",
            add_generation_prompt=True,
            enable_thinking=None,
            max_length=128,
            min_pixels=4 * 32 * 32,
            max_pixels=16384 * 32 * 32,
        )
        base_hash = base_cfg.build(tokenizer).hash()
        assert base_hash.startswith("rl_qwen3_vl_v1_")
        assert base_hash == base_cfg.build(tokenizer).hash()

        sft_hash = Qwen3VLTokenizeFnConfig(processor_path=proc_dir, max_length=128).build(tokenizer).hash()
        assert base_hash != sft_hash

        variants = [
            {"chat_template": "qwen3.5-vl"},
            {"add_generation_prompt": False},
            {"enable_thinking": True},
            {"max_length": 256},
            {"min_pixels": 8 * 32 * 32},
            {"max_pixels": 8192 * 32 * 32},
        ]
        seen = {base_hash}
        for overrides in variants:
            variant_hash = base_cfg.model_copy(update=overrides).build(tokenizer).hash()
            assert variant_hash not in seen, f"hash collision for {overrides}"
            seen.add(variant_hash)


class TestRLQwen3VLTokenizeParity:
    """Tools 透传、system_message 注入、URI 解析、坏图隔离及 Config 字段转发。"""

    def test_tools_and_system_message_forwarded_to_rollout_state(self, qwen_processor_env) -> None:
        proc_dir, tokenizer, _, _ = qwen_processor_env
        tools = [{"type": "function", "function": {"name": "calc", "parameters": {"type": "object"}}}]
        item = {
            "prompt": {
                "messages": [{"role": "user", "content": "hello world"}],
                "tools": tools,
            },
            "data_source": "text",
        }
        fn = RLQwen3VLTokenizeFnConfig(
            processor_path=proc_dir,
            chat_template="qwen3-vl",
            add_generation_prompt=True,
            system_message="hello",
        ).build(tokenizer)
        fn.set_state("runtime")
        state = fn(item)
        assert state.tools == tools
        assert state.message[0] == {"role": "system", "content": "hello"}

    def test_collect_media_data_preserves_data_https_and_s3_uris(self) -> None:
        data_uri = "data:image/png;base64,iVBORw0KGgo="
        https_uri = "https://example.com/a.png"
        s3_uri = "s3://bucket/a.png"
        rel_path = "sub/a.png"
        prompt = [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": data_uri}},
                    {"type": "image_url", "image_url": {"url": https_uri}},
                    {"type": "image_url", "image_url": {"url": s3_uri}},
                    {"type": "image_url", "image_url": {"url": rel_path}},
                ],
            }
        ]
        images, _ = replace_image_context_and_collect_media_data(prompt, "/media/root/", True)
        assert images == [data_uri, https_uri, "/media/root/s3://bucket/a.png", "/media/root/sub/a.png"]

    def test_extreme_aspect_ratio_image_routes_to_failed_rollout(self, qwen_processor_env, tmp_path) -> None:
        proc_dir, tokenizer, _, _ = qwen_processor_env
        extreme = tmp_path / "extreme.png"
        Image.new("RGB", (500, 2), (10, 20, 30)).save(extreme)
        item = {
            "prompt": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": str(extreme), "image_wh": [500, 2]}},
                        {"type": "text", "text": "<IMG_CONTEXT> hello"},
                    ],
                }
            ],
            "data_source": "vl",
        }
        fn = RLQwen3VLTokenizeFnConfig(
            processor_path=proc_dir,
            chat_template="qwen3-vl",
            add_generation_prompt=True,
        ).build(tokenizer)
        fn.set_state("runtime")
        state = fn(item)
        assert state.status == Status.FAILED
        assert "aspect ratio" in state.error_msg

    def test_data_uri_end_to_end_valid_malformed_and_unrelated_value_error(self, qwen_processor_env, monkeypatch):
        import base64
        import io

        proc_dir, tokenizer, _, _ = qwen_processor_env
        buf = io.BytesIO()
        Image.new("RGB", (64, 64), (20, 40, 60)).save(buf, format="PNG")
        valid_uri = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
        malformed_uri = "data:image/png;base64,not_valid_base64!!!"

        def _make_item(uri: str) -> dict:
            return {
                "prompt": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image_url", "image_url": {"url": uri}},
                            {"type": "text", "text": "<IMG_CONTEXT> hello"},
                        ],
                    }
                ],
                "data_source": "vl",
            }

        fn = RLQwen3VLTokenizeFnConfig(
            processor_path=proc_dir,
            chat_template="qwen3-vl",
            add_generation_prompt=True,
        ).build(tokenizer)
        fn.set_state("runtime")

        ok_state = fn(_make_item(valid_uri))
        assert ok_state.status == Status.INIT
        assert ok_state.extra_fields["image_data"] == [valid_uri]
        assert ok_state.mm_info is not None and "pixel_values" in ok_state.mm_info

        bad_state = fn(_make_item(malformed_uri))
        assert bad_state.status == Status.FAILED
        assert "Invalid image data URI:" in bad_state.error_msg

        monkeypatch.setattr(
            fn.image_processor,
            "preprocess",
            lambda *args, **kwargs: (_ for _ in ()).throw(ValueError("unrelated processor error")),
        )
        with pytest.raises(ValueError, match="unrelated processor error"):
            fn(_make_item(valid_uri))

    def test_config_build_forwards_parent_fields(self, qwen_processor_env) -> None:
        proc_dir, tokenizer, _, _ = qwen_processor_env
        fn = RLQwen3VLTokenizeFnConfig(
            processor_path=proc_dir,
            llm_pack_weight=2.5,
            visual_pack_weight=0.5,
            oss_time_log_thr=42,
            debug=True,
            trim_memory_interval=7,
            hash="custom_hash_override",
        ).build(tokenizer)
        assert fn.llm_pack_weight == 2.5
        assert fn.visual_pack_weight == 0.5
        assert fn.oss_time_log_thr == 42
        assert fn.debug is True
        assert fn._trim_memory_interval == 7
        assert fn._hash == "custom_hash_override"
