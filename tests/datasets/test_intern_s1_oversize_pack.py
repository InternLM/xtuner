"""InternS1 VL collator 遇到超长样本时的打包行为。"""

import torch

from xtuner.v1.datasets.collator import intern_s1_vl_sft_collator, qwen3_vl_sft_collator
from xtuner.v1.utils import IGNORE_INDEX


def _text_item(text_len: int):
    input_ids = list(range(1, text_len + 1))
    return {"input_ids": input_ids, "labels": list(input_ids), "num_tokens": text_len, "num_img_tokens": [0]}


def test_intern_s1_collator_truncates_single_oversize_sample():
    # 单条样本就超过 pack_max_length 时整包不能被丢空，截断后仍要产出一个 pack。
    item = _text_item(10)
    item["pixel_values"] = torch.randn(4, 8)

    ret = intern_s1_vl_sft_collator([[item]], pack_max_length=8, padding_token_idx=0)

    assert len(ret) == 1
    seq_ctx = ret[0]["seq_ctx"]
    assert seq_ctx.input_ids.shape == (1, 8)
    assert ret[0]["shifted_labels"].shape == (1, 8)
    assert seq_ctx.input_ids[0, :7].tolist() == list(range(1, 8))
    assert ret[0]["shifted_labels"][0, :7].tolist() == list(range(2, 9))
    assert ret[0]["shifted_labels"][0, 7].item() == IGNORE_INDEX
    assert seq_ctx.pixel_values is not None


def test_intern_s1_collator_matches_qwen3_vl_on_oversize_sample():
    # qwen3_vl 共用 build_text_ctx_labels，两者对超长样本的文本部分应当一致。
    intern_ret = intern_s1_vl_sft_collator([[_text_item(10)]], pack_max_length=8, padding_token_idx=0)
    qwen_ret = qwen3_vl_sft_collator([[_text_item(10)]], pack_max_length=8, padding_token_idx=0)

    assert intern_ret[0]["seq_ctx"].input_ids.tolist() == qwen_ret[0]["seq_ctx"].input_ids.tolist()
    assert intern_ret[0]["shifted_labels"].tolist() == qwen_ret[0]["shifted_labels"].tolist()


def test_intern_s1_collator_still_drops_trailing_samples():
    # 多条样本时仍按原行为从尾部丢弃，不触发截断分支。
    items = [_text_item(6), _text_item(6)]

    ret = intern_s1_vl_sft_collator([items], pack_max_length=8, padding_token_idx=0)

    assert ret[0]["seq_ctx"].input_ids.shape == (1, 8)
    # 丢掉第二条后只剩 6 个 token，右移一位后前 5 个是真实 token。
    assert ret[0]["seq_ctx"].input_ids[0, :5].tolist() == list(range(1, 6))
