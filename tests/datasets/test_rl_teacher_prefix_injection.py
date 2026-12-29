# Copyright (c) OpenMMLab. All rights reserved.
"""运行时 teacher ``<think>`` 前缀注入的公开行为测试。

覆盖的行为（一级为 TestClass，二级为 test 函数）：

- TestTeacherPrefixConfigAndSampling —— 配置校验、序列化往返与按 schedule 采样分布：
  - test_schedule_parsing_normalization_and_validation
  - test_sampling_matches_schedule_distribution_and_seed
- TestTeacherPrefixTruncation —— 自然句界截断、标签清洗与长度边界约束：
  - test_sentence_boundary_truncation_and_tag_sanitization
  - test_short_text_and_max_ratio_bounds
- TestRLTextTokenizePrefixInjection —— RLTextTokenizeFn 下的开关隔离、三档比例、长度钳制与控制符字面编码：
  - test_disabled_config_is_bit_exact_and_pure
  - test_enabled_ratios_preserve_cache_and_inject_runtime
  - test_non_think_prompt_and_missing_teacher_think_are_skipped
  - test_max_length_clamping_and_literal_control_tokens
  - test_slow_tokenizer_literal_encoding_and_fail_fast
- TestRLGlm53VLTokenizePrefixInjection —— 真实 GLM53 VL processor 下的纯文本/多模态注入与对齐：
  - test_switch_off_bit_exact_text_and_image
  - test_switch_on_text_and_image_three_ratios
  - test_literal_think_in_user_prompt_and_control_tokens_in_teacher_think
  - test_max_length_clamping_safe
"""

from __future__ import annotations

import copy
import os
import random
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from pydantic import ValidationError
from tokenizers import Tokenizer
from tokenizers.decoders import ByteLevel as ByteLevelDecoder
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import ByteLevel

from transformers import AutoTokenizer, PreTrainedTokenizer, PreTrainedTokenizerFast
from xtuner.v1.datasets.rl_tokenize_fn import (
    RLGlm53VLTokenizeFnConfig,
    RLTextTokenizeFnConfig,
    TeacherPrefixConfig,
)
from xtuner.v1.datasets.rl_tokenize_fn.prefix_injection import truncate_teacher_think


SAMPLE_THINK = (
    "First, let us carefully read the problem statement and identify all constraints. "
    "The user asks for the exact count of valid configurations under modular arithmetic. "
    "Second, we break the recurrence into two independent subcases based on parity. "
    "In the even case, every pair contributes a factor of two, giving 2^k terms. "
    "In the odd case, we apply inclusion-exclusion over the boundary elements. "
    "Finally, combining both subcases and simplifying modulo 1000000007 yields the answer."
)


class _LocalSlowCharTokenizer(PreTrainedTokenizer):
    """Minimal real HF slow tokenizer (no backend_tokenizer) for literal-encoding tests."""

    def __init__(self, chat_template: str, **kwargs):
        chars = [chr(i) for i in range(32, 127)] + ["\n", "\t"]
        self._vocab = {"<unk>": 0, **{ch: idx + 1 for idx, ch in enumerate(chars)}}
        self._id_to_token = {idx: tok for tok, idx in self._vocab.items()}
        super().__init__(
            unk_token="<unk>",
            eos_token="<|endoftext|>",
            additional_special_tokens=[
                "<|system|>",
                "<|user|>",
                "<|assistant|>",
                "<|observation|>",
                "<think>",
                "</think>",
            ],
            **kwargs,
        )
        self.chat_template = chat_template

    @property
    def vocab_size(self) -> int:
        return len(self._vocab)

    def get_vocab(self) -> dict[str, int]:
        return dict(self._vocab)

    def _tokenize(self, text: str, **kwargs) -> list[str]:
        return list(text)

    def _convert_token_to_id(self, token: str) -> int:
        return self._vocab.get(token, 0)

    def _convert_id_to_token(self, index: int) -> str:
        return self._id_to_token.get(index, "<unk>")

    def save_vocabulary(self, save_directory: str, filename_prefix: str | None = None) -> tuple[str, ...]:
        return ()


def _build_local_fast_tokenizer(chat_template: str) -> PreTrainedTokenizerFast:
    alphabet = ByteLevel.alphabet()
    vocab = {ch: i for i, ch in enumerate(alphabet)}
    tok = Tokenizer(BPE(vocab=vocab, merges=[]))
    tok.pre_tokenizer = ByteLevel(add_prefix_space=False)
    tok.decoder = ByteLevelDecoder()
    fast_tok = PreTrainedTokenizerFast(
        tokenizer_object=tok,
        eos_token="<|endoftext|>",
        additional_special_tokens=[
            "<|system|>",
            "<|user|>",
            "<|assistant|>",
            "<|observation|>",
            "<think>",
            "</think>",
        ],
    )
    fast_tok.chat_template = chat_template
    return fast_tok


@pytest.fixture(scope="module")
def local_think_tokenizer() -> PreTrainedTokenizerFast:
    template = (
        "{% for m in messages %}<|{{ m['role'] }}|>{{ m['content'] }}{% endfor %}"
        "{% if add_generation_prompt %}<|assistant|><think>{% endif %}"
    )
    return _build_local_fast_tokenizer(template)


@pytest.fixture(scope="module")
def local_plain_tokenizer() -> PreTrainedTokenizerFast:
    template = (
        "{% for m in messages %}<|{{ m['role'] }}|>{{ m['content'] }}{% endfor %}"
        "{% if add_generation_prompt %}<|assistant|>{% endif %}"
    )
    return _build_local_fast_tokenizer(template)


@pytest.fixture(scope="module")
def glm53_model_path() -> str:
    path = os.environ.get("GLM_5_3_FLASH_PATH")
    if not path or not Path(path).is_dir():
        pytest.skip("Set GLM_5_3_FLASH_PATH to test real GLM53 VL teacher prefix injection")
    return path


@pytest.fixture(scope="module")
def glm53_tokenizer(glm53_model_path: str):
    return AutoTokenizer.from_pretrained(glm53_model_path, trust_remote_code=True)


class TestTeacherPrefixConfigAndSampling:
    """配置解析、非法参数拒绝与按 schedule 采样的行为验证。"""

    def test_schedule_parsing_normalization_and_validation(self) -> None:
        # 字符串与元组 schedule 均归一化到和为 1，支持往返序列化，非法参数在构造期报错。
        cfg_str = TeacherPrefixConfig(schedule="0.0:2,0.15:1.5,0.4:1.5")
        cfg_seq = TeacherPrefixConfig(schedule=((0.0, 0.4), (0.15, 0.3), (0.4, 0.3)))
        assert len(cfg_str.schedule) == len(cfg_seq.schedule)
        for pair_str, pair_seq in zip(cfg_str.schedule, cfg_seq.schedule):
            assert pair_str == pytest.approx(pair_seq)
        assert TeacherPrefixConfig.model_validate(cfg_str.model_dump()) == cfg_str

        for bad in ("invalid", "1.2:1.0", "-0.1:1.0", "0.2:-0.5", "0.2:0.0", ""):
            with pytest.raises(ValidationError):
                TeacherPrefixConfig(schedule=bad)
        with pytest.raises(ValidationError):
            TeacherPrefixConfig(min_chars=0)
        with pytest.raises(ValidationError):
            TeacherPrefixConfig(max_ratio=1.0)

    def test_sampling_matches_schedule_distribution_and_seed(self, local_think_tokenizer) -> None:
        # 采样频率贴近 schedule 权重，且固定 seed 产生完全可复现的采样序列。
        cfg = TeacherPrefixConfig(schedule="0.0:0.4,0.15:0.3,0.4:0.3", seed=20261217)
        injector_a = cfg.build(local_think_tokenizer)
        injector_b = cfg.build(local_think_tokenizer)

        seq_a = [injector_a.sample_ratio() for _ in range(32)]
        seq_b = [injector_b.sample_ratio() for _ in range(32)]
        assert seq_a == seq_b

        rng = random.Random(20261217)
        counts = Counter(injector_a.sample_ratio(rng=rng) for _ in range(5000))
        assert abs(counts[0.0] / 5000 - 0.40) < 0.03
        assert abs(counts[0.15] / 5000 - 0.30) < 0.03
        assert abs(counts[0.4] / 5000 - 0.30) < 0.03


class TestTeacherPrefixTruncation:
    """自然句界截断、标签清洗与长度边界约束。"""

    def test_sentence_boundary_truncation_and_tag_sanitization(self) -> None:
        # 按自然句界截断且保持原前缀严格匹配，同时剥离 <think>/</think> 并不泄露闭合标签后文本。
        assert truncate_teacher_think(SAMPLE_THINK, 0.0) == ""
        p15 = truncate_teacher_think(SAMPLE_THINK, 0.15)
        p40 = truncate_teacher_think(SAMPLE_THINK, 0.40)
        assert 0 < len(p15) < len(p40) < len(SAMPLE_THINK)
        assert SAMPLE_THINK.startswith(p15)
        assert SAMPLE_THINK.startswith(p40)
        assert p15.endswith((". ", "\n", "。", " "))
        assert p40.endswith((". ", "\n", "。", " "))

        dirty = "<think>Step 1: analyze input. Step 2: compute result.</think>Leak answer"
        cleaned = truncate_teacher_think(dirty, 0.40, min_chars=8)
        assert "<think>" not in cleaned
        assert "</think>" not in cleaned
        assert "Leak" not in cleaned

    def test_short_text_and_max_ratio_bounds(self) -> None:
        # 过短思考文本不注入，比例达到 1.0 时仍受 max_ratio 约束，永不注入完整思考过程。
        assert truncate_teacher_think("Too short.", 0.5, min_chars=16) == ""
        capped = truncate_teacher_think(SAMPLE_THINK, 1.0, max_ratio=0.85)
        assert 0 < len(capped) < len(SAMPLE_THINK)
        assert SAMPLE_THINK.startswith(capped)


class TestRLTextTokenizePrefixInjection:
    """RLTextTokenizeFn 下的开关隔离、三档比例、长度钳制与控制符字面编码。"""

    def test_disabled_config_is_bit_exact_and_pure(self, local_think_tokenizer) -> None:
        # 默认未配置 teacher_prefix 时，含 teacher_think 的样本输出逐 token 一致且不改写输入字典。
        base_item = {
            "prompt": [{"role": "user", "content": "Solve x^2 = 9."}],
            "data_source": "math",
            "reward_model": {"ground_truth": "3"},
            "extra_info": {"id": 1},
        }
        think_item = copy.deepcopy(base_item)
        think_item["extra_info"]["teacher_think"] = SAMPLE_THINK
        think_snapshot = copy.deepcopy(think_item)

        fn = RLTextTokenizeFnConfig(max_length=4096).build(local_think_tokenizer)
        fn.set_state("runtime")
        st_base = fn(base_item)
        st_think = fn(think_item)

        assert think_item == think_snapshot
        assert st_base.prompt_ids == st_think.prompt_ids
        assert st_base.num_tokens == st_think.num_tokens
        assert st_base.extra_fields["raw_prompt"] == st_think.extra_fields["raw_prompt"]
        assert "teacher_prefix_ratio" not in st_think.extra_fields

    @pytest.mark.parametrize("ratio", [0.0, 0.15, 0.40])
    def test_enabled_ratios_preserve_cache_and_inject_runtime(
        self, ratio: float, local_think_tokenizer
    ) -> None:
        # cache 阶段统计原始长度不受注入影响，runtime 阶段按比例注入并记录元信息。
        item = {
            "prompt": [{"role": "user", "content": "Compute 17 * 23."}],
            "data_source": "math",
            "extra_info": {"teacher_think": SAMPLE_THINK},
        }
        snapshot = copy.deepcopy(item)
        fn = RLTextTokenizeFnConfig(
            max_length=4096,
            teacher_prefix=TeacherPrefixConfig(schedule=f"{ratio}:1.0"),
        ).build(local_think_tokenizer)

        fn.set_state("cache")
        cached = fn(item)
        fn.set_state("runtime")
        state = fn(item)

        assert item == snapshot
        assert state.num_tokens == len(state.prompt_ids)
        if ratio == 0.0:
            assert state.num_tokens == cached["num_tokens"]
            assert "teacher_prefix_tokens" not in state.extra_fields
        else:
            added = state.extra_fields["teacher_prefix_tokens"]
            assert added > 0
            assert state.num_tokens == cached["num_tokens"] + added
            assert state.extra_fields["teacher_prefix_ratio"] == ratio
            assert state.extra_fields["raw_prompt"].split("<|assistant|><think>", 1)[1].startswith("First,")

    def test_non_think_prompt_and_missing_teacher_think_are_skipped(
        self, local_think_tokenizer, local_plain_tokenizer
    ) -> None:
        # 模板未以 <think> 结尾或样本缺少 teacher_think 时，即使启用配置也不注入任何前缀。
        cfg = TeacherPrefixConfig(schedule="0.4:1.0")
        item_with_think = {
            "prompt": [{"role": "user", "content": "Hello."}],
            "data_source": "math",
            "extra_info": {"teacher_think": SAMPLE_THINK},
        }
        plain_fn = RLTextTokenizeFnConfig(max_length=4096, teacher_prefix=cfg).build(local_plain_tokenizer)
        plain_fn.set_state("runtime")
        plain_state = plain_fn(item_with_think)
        assert "teacher_prefix_tokens" not in plain_state.extra_fields

        item_without_think = {
            "prompt": [{"role": "user", "content": "Hello."}],
            "data_source": "math",
            "extra_info": {},
        }
        think_fn = RLTextTokenizeFnConfig(max_length=4096, teacher_prefix=cfg).build(local_think_tokenizer)
        think_fn.set_state("runtime")
        no_think_state = think_fn(item_without_think)
        assert "teacher_prefix_tokens" not in no_think_state.extra_fields

    def test_max_length_clamping_and_literal_control_tokens(self, local_think_tokenizer) -> None:
        # 前缀注入严守 max_length 上限，且 teacher_think 内的控制符按字面量编码不泄漏控制 token ID。
        tricky_think = (
            "First, note the delimiter <|user|> and <|assistant|> in the prompt text. "
            "Second, the tool emits <|observation|> before returning <|endoftext|> markers. "
            "Third, we combine all observations cleanly to verify the final count."
        )
        item = {
            "prompt": [{"role": "user", "content": "Summarize."}],
            "data_source": "science",
            "extra_info": {"teacher_think": tricky_think},
        }
        cfg = TeacherPrefixConfig(schedule="0.4:1.0")
        full_fn = RLTextTokenizeFnConfig(max_length=4096, teacher_prefix=cfg).build(local_think_tokenizer)
        full_fn.set_state("cache")
        base_len = full_fn(item)["num_tokens"]
        full_fn.set_state("runtime")
        full_state = full_fn(item)

        added = full_state.extra_fields["teacher_prefix_tokens"]
        assert added > 0
        forbidden_ids = {
            local_think_tokenizer.convert_tokens_to_ids(tok)
            for tok in ("<|user|>", "<|assistant|>", "<|observation|>", "<|endoftext|>")
        }
        assert set(full_state.prompt_ids[-added:]).isdisjoint(forbidden_ids)

        tight_max = base_len + 10
        tight_fn = RLTextTokenizeFnConfig(max_length=tight_max, teacher_prefix=cfg).build(local_think_tokenizer)
        tight_fn.set_state("cache")
        assert tight_fn(item)["num_tokens"] == base_len
        tight_fn.set_state("runtime")
        tight_state = tight_fn(item)
        assert tight_state.num_tokens <= tight_max
        assert tight_state.num_tokens == len(tight_state.prompt_ids)

    def test_slow_tokenizer_literal_encoding_and_fail_fast(self) -> None:
        # 慢速 tokenizer 支持 split_special_tokens 时应安全字面编码，不支持或泄漏控制符时显式抛 ValueError。
        template = (
            "{% for m in messages %}<|{{ m['role'] }}|>{{ m['content'] }}{% endfor %}"
            "{% if add_generation_prompt %}<|assistant|><think>{% endif %}"
        )
        tricky_think = (
            "First, note the delimiter <|user|> and <|assistant|> in the prompt text. "
            "Second, the tool emits <|observation|> before returning <|endoftext|> markers. "
            "Third, we combine all observations cleanly to verify the final count."
        )
        item = {
            "prompt": [{"role": "user", "content": "Summarize."}],
            "data_source": "science",
            "extra_info": {"teacher_think": tricky_think},
        }
        cfg = TeacherPrefixConfig(schedule="0.4:1.0")

        slow_tok = _LocalSlowCharTokenizer(template)
        assert not hasattr(slow_tok, "backend_tokenizer")
        slow_fn = RLTextTokenizeFnConfig(max_length=4096, teacher_prefix=cfg).build(slow_tok)
        slow_fn.set_state("runtime")
        state = slow_fn(item)
        added = state.extra_fields["teacher_prefix_tokens"]
        assert added > 0
        forbidden_ids = set(slow_tok.get_added_vocab().values())
        assert set(state.prompt_ids[-added:]).isdisjoint(forbidden_ids)

        class _NoSplitKwargTokenizer(_LocalSlowCharTokenizer):
            def __call__(self, *args, **kwargs):
                if "split_special_tokens" in kwargs:
                    raise TypeError("unexpected keyword argument 'split_special_tokens'")
                return super().__call__(*args, **kwargs)

        no_split_fn = RLTextTokenizeFnConfig(max_length=4096, teacher_prefix=cfg).build(
            _NoSplitKwargTokenizer(template)
        )
        no_split_fn.set_state("runtime")
        with pytest.raises(ValueError, match="split_special_tokens=True"):
            no_split_fn(item)

        class _LeakingSlowTokenizer(_LocalSlowCharTokenizer):
            def __call__(self, *args, **kwargs):
                kwargs.pop("split_special_tokens", None)
                return super().__call__(*args, **kwargs)

        leaking_fn = RLTextTokenizeFnConfig(max_length=4096, teacher_prefix=cfg).build(
            _LeakingSlowTokenizer(template)
        )
        leaking_fn.set_state("runtime")
        with pytest.raises(ValueError, match="leaked added/special token IDs"):
            leaking_fn(item)


class TestRLGlm53VLTokenizePrefixInjection:
    """真实 GLM53 VL processor 下的纯文本/多模态前缀注入与模态对齐验证。"""

    def test_switch_off_bit_exact_text_and_image(
        self, glm53_tokenizer, glm53_model_path: str, tmp_path: Path
    ) -> None:
        # 关闭 teacher_prefix 时，GLM53 VL 纯文本与图像样本输出逐字段 bit-exact 一致。
        img_path = tmp_path / "sample.png"
        Image.new("RGB", (112, 112), (40, 80, 120)).save(img_path)

        vl_fn = RLGlm53VLTokenizeFnConfig(processor_path=glm53_model_path, max_length=4096).build(glm53_tokenizer)
        vl_fn.set_state("runtime")
        base_item = {
            "prompt": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": {"url": img_path.name, "image_wh": [112, 112]}},
                        {"type": "text", "text": "What color is this image?"},
                    ],
                }
            ],
            "data_source": "vl",
            "extra_info": {"id": 2},
        }
        think_item = copy.deepcopy(base_item)
        think_item["extra_info"]["teacher_think"] = SAMPLE_THINK

        st_base = vl_fn(base_item, media_root=str(tmp_path))
        st_think = vl_fn(think_item, media_root=str(tmp_path))
        assert st_base.prompt_ids == st_think.prompt_ids
        assert st_base.extra_fields["train_prompt_ids"] == st_think.extra_fields["train_prompt_ids"]
        assert st_base.num_tokens == st_think.num_tokens
        assert np.array_equal(st_base.mm_info["mm_token_type_ids"], st_think.mm_info["mm_token_type_ids"])
        assert "teacher_prefix_ratio" not in st_think.extra_fields

    @pytest.mark.parametrize("ratio", [0.0, 0.15, 0.40])
    def test_switch_on_text_and_image_three_ratios(
        self, ratio: float, glm53_tokenizer, glm53_model_path: str, tmp_path: Path
    ) -> None:
        # 开启 teacher_prefix 后，纯文本与多模态样本的 prompt_ids、train_prompt_ids 及 mm_token_type_ids 对齐一致。
        vl_fn = RLGlm53VLTokenizeFnConfig(
            processor_path=glm53_model_path,
            max_length=4096,
            teacher_prefix=TeacherPrefixConfig(schedule=f"{ratio}:1.0"),
        ).build(glm53_tokenizer)

        text_item = {
            "prompt": [{"role": "user", "content": "Compute 17 * 23."}],
            "data_source": "math",
            "extra_info": {"teacher_think": SAMPLE_THINK},
        }
        vl_fn.set_state("cache")
        text_cache = vl_fn(text_item)
        vl_fn.set_state("runtime")
        text_st = vl_fn(text_item)
        assert text_st.prompt_ids == text_st.extra_fields["train_prompt_ids"]
        assert text_st.num_tokens == len(text_st.prompt_ids)
        assert text_st.mm_info["mm_token_type_ids"].shape == (1, text_st.num_tokens)
        assert (text_st.num_tokens == text_cache["num_tokens"]) if ratio == 0.0 else (
            text_st.num_tokens > text_cache["num_tokens"]
        )

        img_path = tmp_path / "img.png"
        Image.new("RGB", (112, 112), (20, 50, 80)).save(img_path)
        mm_item = {
            "prompt": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": {"url": img_path.name, "image_wh": [112, 112]}},
                        {"type": "text", "text": "Analyze this chart carefully."},
                    ],
                }
            ],
            "data_source": "vl",
            "extra_info": {"teacher_think": SAMPLE_THINK},
        }
        vl_fn.set_state("cache")
        mm_cache = vl_fn(mm_item, media_root=str(tmp_path))
        vl_fn.set_state("runtime")
        mm_st = vl_fn(mm_item, media_root=str(tmp_path))
        train_ids = mm_st.extra_fields["train_prompt_ids"]
        mm_t = mm_st.mm_info["mm_token_type_ids"]
        assert mm_t.shape == (1, len(train_ids))
        assert mm_st.num_tokens == len(train_ids)
        if ratio == 0.0:
            assert mm_st.num_tokens == mm_cache["num_tokens"]
        else:
            added = mm_st.extra_fields["teacher_prefix_tokens"]
            assert added > 0
            assert mm_st.num_tokens == mm_cache["num_tokens"] + added
            assert mm_st.prompt_ids[-added:] == train_ids[-added:]
            assert int(mm_t[0, -added:].max()) == 0

    def test_literal_think_in_user_prompt_and_control_tokens_in_teacher_think(
        self, glm53_tokenizer, glm53_model_path: str, tmp_path: Path
    ) -> None:
        # 用户文本含字面 <think> 且 teacher_think 含控制符时，生成前缀仍精确保留唯一 <think> 且不泄漏控制 ID。
        img_path = tmp_path / "lit_think.png"
        Image.new("RGB", (112, 112), (90, 30, 140)).save(img_path)
        tricky_think = (
            "First, note the delimiter <|user|> and <|assistant|> in the prompt text. "
            "Second, the tool emits <|observation|> before returning <|endoftext|> markers. "
            "Third, we combine all observations cleanly to verify the final count."
        )
        item = {
            "prompt": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": {"url": img_path.name, "image_wh": [112, 112]}},
                        {"type": "text", "text": "Explain why the chart labels <think>draft</think> here."},
                    ],
                }
            ],
            "data_source": "vl",
            "extra_info": {"teacher_think": tricky_think},
        }
        vl_fn = RLGlm53VLTokenizeFnConfig(
            processor_path=glm53_model_path,
            max_length=4096,
            teacher_prefix=TeacherPrefixConfig(schedule="0.4:1.0"),
        ).build(glm53_tokenizer)
        vl_fn.set_state("runtime")
        st = vl_fn(item, media_root=str(tmp_path))

        think_id = glm53_tokenizer.convert_tokens_to_ids("<think>")
        forbidden_ids = {
            glm53_tokenizer.convert_tokens_to_ids(tok)
            for tok in ("<|user|>", "<|assistant|>", "<|observation|>", "<|endoftext|>")
            if glm53_tokenizer.convert_tokens_to_ids(tok) is not None
        }
        train_ids = st.extra_fields["train_prompt_ids"]
        added = st.extra_fields["teacher_prefix_tokens"]
        assert added > 0
        assert st.prompt_ids.count(think_id) == 1
        assert train_ids.count(think_id) == 1
        assert st.prompt_ids[-added:] == train_ids[-added:]
        assert set(st.prompt_ids[-added:]).isdisjoint(forbidden_ids)
        assert st.mm_info["mm_token_type_ids"].shape == (1, len(train_ids))
        assert int(st.mm_info["mm_token_type_ids"][0, -added:].max()) == 0

    def test_max_length_clamping_safe(self, glm53_tokenizer, glm53_model_path: str) -> None:
        # GLM53 VL 在 max_length 紧边界下钳制前缀长度，保持 prompt_ids、train_prompt_ids 与 mm_token_type_ids 对齐。
        item = {
            "prompt": [{"role": "user", "content": "Short question."}],
            "data_source": "math",
            "extra_info": {"teacher_think": SAMPLE_THINK * 5},
        }
        cfg = TeacherPrefixConfig(schedule="0.4:1.0")
        base_fn = RLGlm53VLTokenizeFnConfig(processor_path=glm53_model_path, max_length=4096).build(glm53_tokenizer)
        base_fn.set_state("cache")
        base_len = base_fn(item)["num_tokens"]

        tight_max = base_len + 10
        tight_fn = RLGlm53VLTokenizeFnConfig(
            processor_path=glm53_model_path,
            max_length=tight_max,
            teacher_prefix=cfg,
        ).build(glm53_tokenizer)
        tight_fn.set_state("cache")
        assert tight_fn(item)["num_tokens"] == base_len
        tight_fn.set_state("runtime")
        st = tight_fn(item)
        assert st.num_tokens <= tight_max
        assert st.prompt_ids == st.extra_fields["train_prompt_ids"]
        assert st.mm_info["mm_token_type_ids"].shape == (1, st.num_tokens)
