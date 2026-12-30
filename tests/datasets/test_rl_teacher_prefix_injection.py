# Copyright (c) OpenMMLab. All rights reserved.
"""运行时 teacher ``<think>`` 前缀注入的公开行为测试。

覆盖的行为（一级为 TestClass，二级为 test 函数）：

- TestTeacherPrefixConfigAndSampling —— 配置校验、多 worker fork 独立采样与 schedule 分布：
  - test_schedule_parsing_normalization_and_validation
  - test_sampling_matches_schedule_distribution_and_seed
  - test_fork_dataloader_workers_draw_distinct_reproducible_ratios
- TestTeacherPrefixTruncation —— 经公开 API 验证自然句界截断、标签清洗与边界约束：
  - test_sentence_boundary_truncation_and_tag_sanitization
  - test_short_text_max_ratio_and_double_newline_bounds
- TestRLTextTokenizePrefixInjection —— RLTextTokenizeFn 的开关隔离、剥离契约、UTF-8 钳制与字面编码：
  - test_disabled_config_is_bit_exact_and_preserves_source
  - test_enabled_ratios_preserve_cache_inject_runtime_and_strip_source
  - test_non_think_prompt_extra_info_null_and_invalid_teacher_think
  - test_max_length_utf8_clamping_room_zero_and_literal_control_tokens
  - test_slow_tokenizer_literal_encoding_and_fail_fast
- TestRLGlm53VLTokenizePrefixInjectionStub —— 无权重 CPU 桩验证 RLGlm53VLTokenizeFunction 纯文本与图像对齐：
  - test_stub_glm53_text_and_image_prefix_alignment_and_stripping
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
from unittest.mock import patch

import numpy as np
import pytest
import torch
from glm53_stub_utils import _FakeFastTokenizer, _StubGlm53Processor
from PIL import Image
from pydantic import ValidationError
from tokenizers import Tokenizer
from tokenizers.decoders import ByteLevel as ByteLevelDecoder
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import ByteLevel
from torch.utils.data import DataLoader, Dataset

from transformers import AutoTokenizer, PreTrainedTokenizer, PreTrainedTokenizerFast
from xtuner.v1.datasets.mllm_tokenize_fn import glm53_vl_codec as glm53_vl_codec_module
from xtuner.v1.datasets.mllm_tokenize_fn.glm53_vl_codec import Glm53VLCodec
from xtuner.v1.datasets.rl_tokenize_fn import (
    PrefixInjection,
    RLGlm53VLTokenizeFnConfig,
    RLTextTokenizeFnConfig,
    TeacherPrefixConfig,
)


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

    def __init__(self, chat_template: str, *, base_eos_token: str | None = None, **kwargs):
        chars = [chr(i) for i in range(32, 127)] + ["\n", "\t"]
        self._vocab = {"<unk>": 0, **{ch: idx + 1 for idx, ch in enumerate(chars)}}
        if base_eos_token is not None:
            self._vocab[base_eos_token] = len(self._vocab)
        self._id_to_token = {idx: tok for tok, idx in self._vocab.items()}
        super().__init__(
            unk_token="<unk>",
            eos_token=base_eos_token or "<|endoftext|>",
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


class _PrefixRatioDataset(Dataset):
    """Top-level dataset for fork DataLoader multi-worker seed regression."""

    def __init__(self, injector, size: int) -> None:
        self._injector = injector
        self._size = size

    def __len__(self) -> int:
        return self._size

    def __getitem__(self, idx: int) -> float:
        del idx
        return self._injector.sample_ratio()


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
def local_think_newline_tokenizer() -> PreTrainedTokenizerFast:
    template = (
        "{% for m in messages %}<|{{ m['role'] }}|>{{ m['content'] }}{% endfor %}"
        "{% if add_generation_prompt %}<|assistant|><think>\n{% endif %}"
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
    """配置解析、非法参数（含 inf/nan）拒绝、以及单/多进程采样分布验证。"""

    def test_schedule_parsing_normalization_and_validation(self) -> None:
        # 字符串与元组 schedule 均归一化到和为 1，支持往返序列化，非法参数及 inf/nan 在构造期报错。
        # 示例："0.0:2,0.15:1.5,0.4:1.5" -> ((0.0, 0.4), (0.15, 0.3), (0.4, 0.3))；"0.2:inf" -> ValidationError。
        cfg_str = TeacherPrefixConfig(schedule="0.0:2,0.15:1.5,0.4:1.5")
        cfg_seq = TeacherPrefixConfig(schedule=((0.0, 0.4), (0.15, 0.3), (0.4, 0.3)))
        assert len(cfg_str.schedule) == len(cfg_seq.schedule)
        for pair_str, pair_seq in zip(cfg_str.schedule, cfg_seq.schedule):
            assert pair_str == pytest.approx(pair_seq)
        assert TeacherPrefixConfig.model_validate(cfg_str.model_dump()) == cfg_str

        bad_schedules: list[object] = [
            "invalid",
            "1.2:1.0",
            "-0.1:1.0",
            "0.2:-0.5",
            "0.2:0.0",
            "",
            "0.2:inf",
            "inf:1.0",
            "nan:1.0",
            "0.2:nan",
            ((0.0, 0.5), (0.2, float("nan"))),
            ((0.0, 0.5), (0.2, float("inf"))),
        ]
        for bad in bad_schedules:
            with pytest.raises(ValidationError):
                TeacherPrefixConfig(schedule=bad)  # type: ignore[arg-type]
        with pytest.raises(ValidationError):
            TeacherPrefixConfig(min_chars=0)
        with pytest.raises(ValidationError):
            TeacherPrefixConfig(max_ratio=1.0)

    def test_sampling_matches_schedule_distribution_and_seed(self, local_think_tokenizer) -> None:
        # 采样频率贴近 schedule 权重，且固定 seed 在单进程下产生完全可复现的采样序列。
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

    def test_fork_dataloader_workers_draw_distinct_reproducible_ratios(self, local_think_tokenizer) -> None:
        # fork 多 worker DataLoader 下按 (seed, worker_id) 派生独立 RNG：重跑可复现，且跨 worker 不撞车。
        # 示例：num_workers=4, seed=42, 100 档 schedule -> 两次遍历序列全等，且前 4 个 worker 首抽互不全同。
        fine_schedule = tuple((i / 100.0, 1.0) for i in range(1, 101))
        cfg = TeacherPrefixConfig(schedule=fine_schedule, seed=42)

        def collect_once() -> list[float]:
            injector = cfg.build(local_think_tokenizer)
            # 先在主进程触发一次采样，模拟 fork 前主进程已初始化 RNG 的真实场景。
            _ = injector.sample_ratio()
            loader = DataLoader(
                _PrefixRatioDataset(injector, size=16),
                batch_size=None,
                num_workers=4,
                multiprocessing_context=torch.multiprocessing.get_context("fork"),
            )
            return [float(val) for val in loader]

        first_run = collect_once()
        second_run = collect_once()
        assert first_run == second_run
        assert len(set(first_run[:4])) > 1, f"All 4 fork workers drew the same ratio: {first_run[:4]}"
        assert len(set(first_run[4:8])) > 1, f"Second wave across 4 fork workers collided: {first_run[4:8]}"


class TestTeacherPrefixTruncation:
    """经公开 API 验证自然句界截断、标签清洗与长度边界约束。"""

    def test_sentence_boundary_truncation_and_tag_sanitization(self, local_think_tokenizer) -> None:
        # 通过公开 TeacherPrefixConfig.build(tokenizer).inject 验证句界截断与 <think>/</think> 清洗。
        # 示例："<think>Step 1. Step 2.</think>Leak" -> 前缀无 <think>/</think> 且不含 "Leak"。
        prompt = "<|user|>q<|assistant|><think>"
        inj0 = TeacherPrefixConfig(schedule="0.0:1.0").build(local_think_tokenizer)
        assert inj0.inject(prompt, {"teacher_think": SAMPLE_THINK}, current_num_tokens=8) is None

        p15 = TeacherPrefixConfig(schedule="0.15:1.0").build(local_think_tokenizer).inject(
            prompt, {"teacher_think": SAMPLE_THINK}, current_num_tokens=8
        )
        p40 = TeacherPrefixConfig(schedule="0.40:1.0").build(local_think_tokenizer).inject(
            prompt, {"teacher_think": SAMPLE_THINK}, current_num_tokens=8
        )
        assert isinstance(p15, PrefixInjection) and isinstance(p40, PrefixInjection)
        assert 0 < len(p15.text) < len(p40.text) < len(SAMPLE_THINK)
        assert SAMPLE_THINK.startswith(p15.text)
        assert SAMPLE_THINK.startswith(p40.text)
        assert p15.text.endswith((". ", "\n", "。", " "))
        assert p40.text.endswith((". ", "\n", "。", " "))

        dirty = "<think>Step 1: analyze input. Step 2: compute result.</think>Leak answer"
        cleaned = (
            TeacherPrefixConfig(schedule="0.40:1.0", min_chars=8)
            .build(local_think_tokenizer)
            .inject(prompt, {"teacher_think": dirty}, current_num_tokens=8)
        )
        assert cleaned is not None
        assert "<think>" not in cleaned.text
        assert "</think>" not in cleaned.text
        assert "Leak" not in cleaned.text

    def test_short_text_max_ratio_and_double_newline_bounds(self, local_think_tokenizer) -> None:
        # 过短文本跳过；短文本下严守 max_ratio 上限不被 min_chars 覆盖；段落 "\n\n" 不被单 "\n" 劈开；跨 lo 分隔符可命中。
        # 示例：len=20, min_chars=16, max_ratio=0.4, ratio=0.8 -> len(prefix) <= 8；"A"*50+"\n\n"+"B"*50 -> 以 "\n\n" 完整结尾。
        prompt = "<|user|>q<|assistant|><think>"
        short_inj = TeacherPrefixConfig(schedule="0.5:1.0", min_chars=16).build(local_think_tokenizer)
        assert short_inj.inject(prompt, {"teacher_think": "Too short."}, current_num_tokens=8) is None

        # F3-2: min_chars 不得突破 max_ratio 上限。
        short_20 = "abcdefghij1234567890"
        capped_inj = (
            TeacherPrefixConfig(schedule="0.8:1.0", min_chars=16, max_ratio=0.4)
            .build(local_think_tokenizer)
            .inject(prompt, {"teacher_think": short_20}, current_num_tokens=8)
        )
        assert capped_inj is not None
        assert len(capped_inj.text) <= int(len(short_20) * 0.4)

        # F3-3a: "\n" 不会在 "\n\n" 中间劈开段落空行。
        para_text = ("A" * 50) + "\n\n" + ("B" * 50)
        para_inj = (
            TeacherPrefixConfig(schedule="0.5:1.0", min_chars=8)
            .build(local_think_tokenizer)
            .inject(prompt, {"teacher_think": para_text}, current_num_tokens=8)
        )
        assert para_inj is not None
        assert para_inj.text == ("A" * 50) + "\n\n"

        # F3-3b: 始于 lo 之前、止于 lo 处的多字符分隔符 ". " 能被正常命中。
        # len=50, ratio=0.4 -> target=20, lo=13, hi=25；". " 位于索引 11..13（end_pos=13 == lo）。
        cross_lo_text = ("x" * 11) + ". " + ("y" * 37)
        cross_lo_inj = (
            TeacherPrefixConfig(schedule="0.4:1.0", min_chars=8)
            .build(local_think_tokenizer)
            .inject(prompt, {"teacher_think": cross_lo_text}, current_num_tokens=8)
        )
        assert cross_lo_inj is not None
        assert cross_lo_inj.text == ("x" * 11) + ". "


class TestRLTextTokenizePrefixInjection:
    """RLTextTokenizeFn 下的开关隔离、剥离契约、UTF-8 钳制与字面编码验证。"""

    def test_disabled_config_is_bit_exact_and_preserves_source(self, local_think_tokenizer) -> None:
        # 关闭态（teacher_prefix=None）输出逐 token 一致，原样保留 extra_fields["teacher_think"] 且不改写入参。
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
        assert st_think.extra_fields["teacher_think"] == SAMPLE_THINK
        assert "teacher_prefix_ratio" not in st_think.extra_fields

    @pytest.mark.parametrize("ratio", [0.0, 0.15, 0.40])
    def test_enabled_ratios_preserve_cache_inject_runtime_and_strip_source(
        self, ratio: float, local_think_tokenizer, local_think_newline_tokenizer
    ) -> None:
        # cache 阶段统计原始长度；runtime 按比例注入（支持 <think> 与 <think>\n 模板）并统一剥离源 teacher_think。
        # 示例：ratio=0.0 -> num_tokens==cached 且 extra_fields 无 teacher_think；ratio=0.4 -> 注入前缀且剥离 teacher_think。
        item = {
            "prompt": [{"role": "user", "content": "Compute 17 * 23."}],
            "data_source": "math",
            "extra_info": {"teacher_think": SAMPLE_THINK},
        }
        snapshot = copy.deepcopy(item)
        for tok, marker in (
            (local_think_tokenizer, "<|assistant|><think>"),
            (local_think_newline_tokenizer, "<|assistant|><think>\n"),
        ):
            fn = RLTextTokenizeFnConfig(
                max_length=4096,
                teacher_prefix=TeacherPrefixConfig(schedule=f"{ratio}:1.0"),
            ).build(tok)

            fn.set_state("cache")
            cached = fn(item)
            fn.set_state("runtime")
            state = fn(item)

            assert item == snapshot
            assert "teacher_think" not in state.extra_fields
            assert state.num_tokens == len(state.prompt_ids)
            if ratio == 0.0:
                assert state.num_tokens == cached["num_tokens"]
                assert "teacher_prefix_tokens" not in state.extra_fields
                assert "teacher_prefix_ratio" not in state.extra_fields
            else:
                added = state.extra_fields["teacher_prefix_tokens"]
                assert added > 0
                assert state.num_tokens == cached["num_tokens"] + added
                assert state.extra_fields["teacher_prefix_ratio"] == ratio
                assert state.extra_fields["raw_prompt"].split(marker, 1)[1].startswith("First,")

    def test_non_think_prompt_extra_info_null_and_invalid_teacher_think(
        self, local_think_tokenizer, local_plain_tokenizer
    ) -> None:
        # 非 <think> 模板跳过并剥离源 teacher_think；extra_info=None 兼容、非 dict 抛 TypeError；非 str teacher_think 立即 TypeError。
        # 示例：extra_info=None -> 正常返回；extra_info={"teacher_think": ["step1"]} -> TypeError。
        cfg = TeacherPrefixConfig(schedule="0.4:1.0")
        item_with_think = {
            "prompt": [{"role": "user", "content": "Hello."}],
            "data_source": "math",
            "extra_info": {"teacher_think": SAMPLE_THINK},
        }
        snapshot = copy.deepcopy(item_with_think)
        plain_fn = RLTextTokenizeFnConfig(max_length=4096, teacher_prefix=cfg).build(local_plain_tokenizer)
        plain_fn.set_state("runtime")
        plain_state = plain_fn(item_with_think)
        assert item_with_think == snapshot
        assert "teacher_prefix_tokens" not in plain_state.extra_fields
        assert "teacher_think" not in plain_state.extra_fields

        think_fn = RLTextTokenizeFnConfig(max_length=4096, teacher_prefix=cfg).build(local_think_tokenizer)
        think_fn.set_state("runtime")

        # F4: extra_info=None 允许，非 dict 立即报错。
        null_state = think_fn({"prompt": [{"role": "user", "content": "Hello."}], "data_source": "math", "extra_info": None})
        assert "teacher_prefix_tokens" not in null_state.extra_fields
        with pytest.raises(TypeError, match="expects dict extra_info"):
            think_fn({"prompt": [{"role": "user", "content": "Hello."}], "data_source": "math", "extra_info": "bad"})

        # F10: teacher_think 为 None 或空白串正常跳过并剥离；非字符串立即 TypeError。
        for empty_think in (None, "", "   "):
            st = think_fn(
                {
                    "prompt": [{"role": "user", "content": "Hello."}],
                    "data_source": "math",
                    "extra_info": {"teacher_think": empty_think},
                }
            )
            assert "teacher_prefix_tokens" not in st.extra_fields
            assert "teacher_think" not in st.extra_fields

        with pytest.raises(TypeError, match="extra_info\\['teacher_think'\\] must be str or None"):
            think_fn(
                {
                    "prompt": [{"role": "user", "content": "Hello."}],
                    "data_source": "math",
                    "extra_info": {"teacher_think": ["step1"]},
                }
            )

    def test_max_length_utf8_clamping_room_zero_and_literal_control_tokens(self, local_think_tokenizer) -> None:
        # 紧边界钳制对齐 UTF-8 字符边界不产生 \ufffd，room==0 跳过并剥离 teacher_think，控制符字面编码不泄漏控制 ID。
        # 示例：中文 "首先分析题目条件..." 在 max_length=base_len+4（劈中第 2 字）-> 回退至完整 "首"，无 "\ufffd"。
        zh_think = "首先分析题目条件。其次推导递推关系并验证边界。最后合并所有子情况得出结论。"
        zh_item = {
            "prompt": [{"role": "user", "content": "Q"}],
            "data_source": "math",
            "extra_info": {"teacher_think": zh_think},
        }
        cfg = TeacherPrefixConfig(schedule="0.4:1.0", min_chars=4)
        probe_fn = RLTextTokenizeFnConfig(max_length=4096, teacher_prefix=cfg).build(local_think_tokenizer)
        probe_fn.set_state("cache")
        base_len = probe_fn(zh_item)["num_tokens"]

        # F2: ByteLevel 单字节词表中每个汉字占 3 tokens；room=4 会把第 2 个汉字劈成 1 字节，必须回退到完整的 "首"（3 tokens）。
        tight_fn = RLTextTokenizeFnConfig(max_length=base_len + 4, teacher_prefix=cfg).build(local_think_tokenizer)
        tight_fn.set_state("runtime")
        tight_state = tight_fn(zh_item)
        assert "\ufffd" not in tight_state.extra_fields["raw_prompt"]
        assert tight_state.extra_fields["raw_prompt"].endswith("<think>首")
        assert tight_state.num_tokens == base_len + 3
        assert tight_state.num_tokens == len(tight_state.prompt_ids)
        assert "teacher_think" not in tight_state.extra_fields

        # F2: max_length == base_len（room == 0）跳过注入且剥离 teacher_think。
        zero_fn = RLTextTokenizeFnConfig(max_length=base_len, teacher_prefix=cfg).build(local_think_tokenizer)
        zero_fn.set_state("runtime")
        zero_state = zero_fn(zh_item)
        assert zero_state.num_tokens == base_len
        assert "teacher_prefix_tokens" not in zero_state.extra_fields
        assert "teacher_think" not in zero_state.extra_fields

        # 控制 token 字面编码不泄漏控制 ID。
        tricky_think = (
            "First, note the delimiter <|user|> and <|assistant|> in the prompt text. "
            "Second, the tool emits <|observation|> before returning <|endoftext|> markers. "
            "Third, we combine all observations cleanly to verify the final count."
        )
        tricky_item = {
            "prompt": [{"role": "user", "content": "Summarize."}],
            "data_source": "science",
            "extra_info": {"teacher_think": tricky_think},
        }
        full_fn = RLTextTokenizeFnConfig(max_length=4096, teacher_prefix=TeacherPrefixConfig(schedule="0.4:1.0")).build(
            local_think_tokenizer
        )
        full_fn.set_state("runtime")
        full_state = full_fn(tricky_item)
        added = full_state.extra_fields["teacher_prefix_tokens"]
        assert added > 0
        forbidden_ids = {
            local_think_tokenizer.convert_tokens_to_ids(tok)
            for tok in ("<|user|>", "<|assistant|>", "<|observation|>", "<|endoftext|>")
        }
        assert set(full_state.prompt_ids[-added:]).isdisjoint(forbidden_ids)

    def test_slow_tokenizer_literal_encoding_and_fail_fast(self) -> None:
        # 慢速 tokenizer 支持 split_special_tokens 时安全编码；不支持、backend_tokenizer=None 异常或泄漏 added/all_special_ids 时抛 ValueError。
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
        assert getattr(slow_tok, "backend_tokenizer", None) is None
        slow_fn = RLTextTokenizeFnConfig(max_length=4096, teacher_prefix=cfg).build(slow_tok)
        slow_fn.set_state("runtime")
        state = slow_fn(item)
        added = state.extra_fields["teacher_prefix_tokens"]
        assert added > 0
        forbidden_ids = set(slow_tok.get_added_vocab().values()) | (
            set(slow_tok.all_special_ids) - {slow_tok.unk_token_id}
        )
        assert set(state.prompt_ids[-added:]).isdisjoint(forbidden_ids)

        # backend_tokenizer 显式为 None 时不误走 fast 路径，正常走慢速安全校验路径。
        class _NullBackendSlowTokenizer(_LocalSlowCharTokenizer):
            backend_tokenizer = None

        null_backend_fn = RLTextTokenizeFnConfig(max_length=4096, teacher_prefix=cfg).build(
            _NullBackendSlowTokenizer(template)
        )
        null_backend_fn.set_state("runtime")
        assert null_backend_fn(item).extra_fields["teacher_prefix_tokens"] > 0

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

        # F5: 基础词表中的 special token（在 all_special_ids 中但不在 get_added_vocab()）泄漏也必须被拦截。
        class _BaseVocabSpecialLeakTokenizer(_LocalSlowCharTokenizer):
            def get_added_vocab(self) -> dict[str, int]:
                return {}

            def __call__(self, text, *args, **kwargs):
                if kwargs.get("split_special_tokens"):
                    return {"input_ids": [self._vocab["E"]]}
                return super().__call__(text, *args, **kwargs)

        base_eos_tok = _BaseVocabSpecialLeakTokenizer(template, base_eos_token="E")
        assert base_eos_tok.eos_token_id not in set(base_eos_tok.get_added_vocab().values())
        assert base_eos_tok.eos_token_id in set(base_eos_tok.all_special_ids)
        base_eos_fn = RLTextTokenizeFnConfig(max_length=4096, teacher_prefix=cfg).build(base_eos_tok)
        base_eos_fn.set_state("runtime")
        with pytest.raises(ValueError, match="leaked added/special token IDs"):
            base_eos_fn(item)


class TestRLGlm53VLTokenizePrefixInjectionStub:
    """无权重 CPU 桩验证 RLGlm53VLTokenizeFunction 纯文本与图像前缀注入及模态对齐。"""

    @staticmethod
    def _build_stub_rl_fn(**config):
        processor = _StubGlm53Processor()
        processor.image_processor.min_image_tokens = 4
        processor.image_processor.max_image_tokens = 64
        # 对图像展开占位符（token id 7 == "padpad"）标模态 1，其余标 0，验证前缀尾段补 0。
        processor.create_mm_token_type_ids = lambda ids: [[1 if tid == 7 else 0 for tid in ids[0]]]
        with patch.object(glm53_vl_codec_module.AutoProcessor, "from_pretrained", return_value=processor):
            return RLGlm53VLTokenizeFnConfig(processor_path="stub-processor", **config).build(_FakeFastTokenizer())

    def test_stub_glm53_text_and_image_prefix_alignment_and_stripping(self) -> None:
        # 离线无权重环境：验证 GLM53 VL 纯文本/图像样本关闭态保留 teacher_think，开启态对齐 prompt_ids/train_prompt_ids/mm_token_type_ids 并剥离源 teacher_think。
        # 示例：image 样本注入 k tokens -> prompt_ids[-k:]==train_prompt_ids[-k:]，mm_token_type_ids 尾段全 0，图像段仍为 1。
        stub_think = "hello literal keep tail between hello literal keep tail between hello literal keep tail."
        text_item = {
            "prompt": [{"role": "user", "content": "hello"}],
            "data_source": "math",
            "extra_info": {"teacher_think": stub_think},
        }
        img_item = {
            "prompt": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": {"url": "a.png", "image_wh": [56, 84]}},
                        {"type": "text", "text": "hello"},
                    ],
                }
            ],
            "data_source": "vl",
            "extra_info": {"teacher_think": stub_think},
        }

        off_fn = self._build_stub_rl_fn(max_length=4096)
        on_fn = self._build_stub_rl_fn(max_length=4096, teacher_prefix=TeacherPrefixConfig(schedule="0.4:1.0"))
        off_fn.set_state("runtime")
        on_fn.set_state("runtime")

        with patch.object(
            Glm53VLCodec,
            "_encode_images",
            return_value=(torch.zeros(4, 6), torch.tensor([[1, 2, 2]]), [4]),
        ):
            for item, expect_image_tokens in ((text_item, False), (img_item, True)):
                snapshot = copy.deepcopy(item)
                st_off = off_fn(item)
                st_on = on_fn(item)
                assert item == snapshot
                assert st_off.extra_fields["teacher_think"] == stub_think
                assert "teacher_think" not in st_on.extra_fields

                added = st_on.extra_fields["teacher_prefix_tokens"]
                assert added > 0
                assert st_on.extra_fields["teacher_prefix_ratio"] == 0.4
                train_off = st_off.extra_fields["train_prompt_ids"]
                train_on = st_on.extra_fields["train_prompt_ids"]
                assert st_on.num_tokens == len(train_on) == len(train_off) + added
                assert st_on.prompt_ids[-added:] == train_on[-added:]

                mm_t = st_on.mm_info["mm_token_type_ids"]
                assert mm_t.shape == (1, len(train_on))
                assert int(mm_t[0, -added:].max()) == 0
                if expect_image_tokens:
                    assert int(mm_t[0, :-added].max()) == 1


class TestRLGlm53VLTokenizePrefixInjection:
    """真实 GLM53 VL processor 下的纯文本/多模态前缀注入与模态对齐验证。"""

    def test_switch_off_bit_exact_text_and_image(
        self, glm53_tokenizer, glm53_model_path: str, tmp_path: Path
    ) -> None:
        # 关闭 teacher_prefix 时，GLM53 VL 纯文本与图像样本输出逐字段 bit-exact 一致且保留 teacher_think。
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
        assert st_think.extra_fields["teacher_think"] == SAMPLE_THINK
        assert "teacher_prefix_ratio" not in st_think.extra_fields

    @pytest.mark.parametrize("ratio", [0.0, 0.15, 0.40])
    def test_switch_on_text_and_image_three_ratios(
        self, ratio: float, glm53_tokenizer, glm53_model_path: str, tmp_path: Path
    ) -> None:
        # 开启 teacher_prefix 后，纯文本与多模态样本的 prompt_ids、train_prompt_ids 与 mm_token_type_ids 对齐且剥离 teacher_think。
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
        assert "teacher_think" not in text_st.extra_fields
        assert text_st.prompt_ids == text_st.extra_fields["train_prompt_ids"]
        assert text_st.num_tokens == len(text_st.prompt_ids)
        assert text_st.mm_info["mm_token_type_ids"].shape == (1, text_st.num_tokens)
        assert (
            (text_st.num_tokens == text_cache["num_tokens"])
            if ratio == 0.0
            else (text_st.num_tokens > text_cache["num_tokens"])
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
        assert "teacher_think" not in mm_st.extra_fields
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
