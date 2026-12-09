# Copyright (c) OpenMMLab. All rights reserved.
"""Released-format checkpoints of a tiny DeepSeek-V4.1 for the tests.

The release stores most weights quantized: FP8 with a power-of-two scale per 32 by 32 block, the
routed experts as packed FP4 with one scale per row and 32 columns, the Engram tables as FP8 with
one scale per row. This module stores tensors that way, names them as the release does, and writes
the ``config.json`` and tokenizer a checkpoint directory needs, so that a test can hand XTuner a
checkpoint in the released layout without the released weights. The encoders are test oracles:
they decide each stored value on their own, in plain torch.
"""

import json
import re

import torch
from safetensors.torch import save_file
from tokenizers import Tokenizer, models

from transformers import PreTrainedTokenizerFast
from xtuner.v1.module.attention.csa2.config import DEFAULT_ROPE_SCALING


TINY_TOKENS = {"[UNK]": 0, " The": 1, "the": 2, "THE": 3, "é": 4, "E": 5, " ": 6, "x": 7, "\ufffd": 8}


def tiny_tokenizer():
    return PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(models.WordLevel(TINY_TOKENS, unk_token="[UNK]")), unk_token="[UNK]"
    )


QUANTIZED_WEIGHT = re.compile(
    r"^(?:layers\.\d+\.(?:attn\.(?:wq_a|wq_b|wkv|wo_a|wo_b|indexer\.wq_b)"
    r"|ffn\.(?:shared_experts|experts\.\d+)\.w[123]|engram\.(?:embed|wkv))"
    r"|mtp\.\d+\.(?:main_proj|attn\.(?:wq_a|wq_b|wkv|wo_a|wo_b)"
    r"|ffn\.(?:shared_experts|experts\.\d+)\.w[123]))\.weight$"
)


def power_of_two_ceiling(value):
    """The smallest power of two that is at least ``value``, for positive FP32
    values."""
    bits = value.contiguous().view(torch.int32)
    exponent = (bits >> 23) & 255
    increment = (bits & ((1 << 23) - 1)) != 0
    return ((exponent + increment.to(torch.int32)) << 23).view(torch.float32)


def e8m0(power_of_two):
    """The E8M0 code of powers of two given as FP32."""
    return (power_of_two.view(torch.int32) >> 23).to(torch.uint8).view(torch.float8_e8m0fnu)


def encode_fp8(matrix, row_block):
    """Store ``matrix`` in FP8, with one power-of-two scale per ``row_block x
    32`` block."""
    rows, columns = matrix.shape
    padded = torch.zeros(((rows + row_block - 1) // row_block * row_block, (columns + 31) // 32 * 32))
    padded[:rows, :columns] = matrix.float()
    blocks = padded.unflatten(0, (-1, row_block)).unflatten(2, (-1, 32))
    scale = power_of_two_ceiling(blocks.abs().amax(dim=(1, 3), keepdim=True).clamp_min(1e-4) / 448)
    weight = (blocks / scale).clamp(-448, 448).to(torch.float8_e4m3fn)
    weight = weight.flatten(0, 1)[:rows].flatten(1, 2)[:, :columns].contiguous()
    return weight, e8m0(scale.flatten(0, 1).flatten(1))


def encode_fp4(matrix):
    """Store ``matrix`` in packed FP4, with one power-of-two scale per row and
    32 columns."""
    rows, columns = matrix.shape
    padded = torch.zeros(rows, (columns + 31) // 32 * 32)
    padded[:, :columns] = matrix.float()
    groups = padded.unflatten(-1, (-1, 32))
    scale = power_of_two_ceiling(groups.abs().amax(-1, keepdim=True).clamp_min(6 * 2**-126) / 6)
    normalized = (groups / scale).clamp(-6, 6)
    levels = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
    code = (normalized.abs().unsqueeze(-1) - levels).abs().argmin(-1) + (normalized < 0).long() * 8
    code = code.flatten(-2)[:, :columns]
    return (code[:, 0::2] | (code[:, 1::2] << 4)).to(torch.uint8).view(torch.int8).contiguous(), e8m0(
        scale.squeeze(-1)
    )


def store_released(checkpoint, key, tensor):
    """Put one released-name tensor into ``checkpoint`` in the released
    format."""
    scale_key = key.removesuffix(".weight") + ".scale"
    if not QUANTIZED_WEIGHT.match(key):
        checkpoint[key] = tensor.to(torch.bfloat16).contiguous()
    elif ".ffn.experts." in key:
        checkpoint[key], checkpoint[scale_key] = encode_fp4(tensor)
    else:
        checkpoint[key], checkpoint[scale_key] = encode_fp8(tensor, 1 if ".engram.embed." in key else 32)


RELEASED_TEXT = {
    "max_position_embeddings": 64,
    "num_hidden_layers": 6,
    "hidden_size": 16,
    "moe_intermediate_size": 16,
    "rms_norm_eps": 1e-20,
    "swiglu_limit": 10.0,
    "num_attention_heads": 2,
    "head_dim": 8,
    "qk_rope_head_dim": 4,
    "q_lora_rank": 8,
    "o_lora_rank": 8,
    "o_groups": 1,
    "sliding_window": 128,
    "rope_theta": 10000.0,
    "rope_scaling": DEFAULT_ROPE_SCALING,
    "compress_ratios": [0, 0, 2, 2, 1, 1],
    "compress_rope_theta": 160000.0,
    "kv_source_layer_ids": [2, 4],
    "index_source_layer_ids": [2, 4, 5],
    "index_n_heads": 2,
    "index_head_dim": 8,
    "index_topk": 2,
    "candidate_source_layer_id": 4,
    "candidate_topk_blocks": 2,
    "candidate_block_size": 2,
    "n_routed_experts": 4,
    "n_shared_experts": 1,
    "num_experts_per_tok": 2,
    "scoring_func": "sqrtsoftplus",
    "norm_topk_prob": True,
    "routed_scaling_factor": 1.5,
    "tie_word_embeddings": False,
    "hc_mult": 4,
    "hc_eps": 1e-6,
    "hc_sinkhorn_iters": 20,
    "engram_max_ngram_size": 4,
    "engram_vocab_size": 11,
    "engram_n_heads": 2,
    "engram_head_dim": 4,
    "engram_pad_token_id": 2,
    "engram_compressed_vocab_size": 6,
    "initializer_range": 0.02,
}


def released_raw(vocab_size, *, with_engram, with_mtp=False):
    """A released-style ``config.json`` content, with or without Engram and native DSpark MTP.

    The text fields sit under ``text_config`` as in the release. The tokenizer loader reads this file
    too, and only the released layout parses with a ``model_type`` it does not know.
    """
    engram = {"engram_layer_ids": [1], "engram_num_embeddings": [113]} if with_engram else {}
    mtp = (
        {
            "compress_ratios": [*RELEASED_TEXT["compress_ratios"], 0, 0, 0],
            "num_nextn_predict_layers": 3,
            "dspark_block_size": 5,
            "dspark_noise_token_id": max(vocab_size - 1, 0),
            "dspark_target_layer_ids": [3, 4, 5],
            "dspark_markov_rank": 4,
            "dspark_n_routed_experts": 2,
            "dspark_num_experts_per_tok": 2,
        }
        if with_mtp
        else {}
    )
    return {
        "model_type": "deepseek_v41",
        "pad_token_id": 2,
        "eos_token_id": 1,
        "text_config": RELEASED_TEXT | {"vocab_size": vocab_size} | engram | mtp,
    }


def unbuilt_parts(experts, *, quantized, mtp_experts=None):
    """The tensors of a checkpoint that the text model does not build: the vision tower, the
    aligner, the image tokens, any unbuilt draft module, and the image-only router bias."""
    parts = {
        "vision.blocks.0.attn.wo.weight": torch.zeros(8, 8, dtype=torch.bfloat16),
        "aligner.w1.weight": torch.zeros(8, 8, dtype=torch.bfloat16),
        "image_start": torch.zeros(1, dtype=torch.bfloat16),
        "image_end": torch.zeros(1, dtype=torch.bfloat16),
        "image_newline": torch.zeros(1, dtype=torch.bfloat16),
        "layers.0.ffn.gate.bias_vl": torch.zeros(experts),
    }
    if mtp_experts is not None:
        parts["mtp.0.ffn.gate.bias_vl"] = torch.zeros(mtp_experts)
        return parts
    parts["mtp.0.norm.weight"] = torch.zeros(16, dtype=torch.bfloat16)
    parts["mtp.0.ffn.experts.0.w1.weight"] = torch.zeros(16, 8, dtype=torch.bfloat16)
    if quantized:
        parts["mtp.0.ffn.experts.0.w1.weight"] = torch.zeros(16, 8, dtype=torch.int8)
        parts["mtp.0.ffn.experts.0.w1.scale"] = torch.full((16, 1), 127, dtype=torch.uint8).view(torch.float8_e8m0fnu)
    return parts


def released_from_xtuner(model, *, quantized=True):
    """The released-name tensors of an XTuner model, stored the way the release
    stores them.

    Every parameter of ``model`` is cut into the pieces its released names stand for, in the order
    of ``model.to_hf_key_list``: a fused expert weight becomes one tensor per expert. The tensors
    XTuner does not build are added, so that strict loading has to tell them apart.
    """
    checkpoint = {}
    for name, parameter in model.state_dict().items():
        if name.startswith("engram_hash."):
            continue
        keys = model.to_hf_key_list(name)
        # The pieces of a fused parameter are equal blocks of its first axis, in the order of the keys.
        for key, piece in zip(keys, parameter.chunk(len(keys), dim=0)):
            if quantized:
                store_released(checkpoint, key, piece)
            else:
                checkpoint[key] = piece.to(torch.bfloat16).contiguous()
    mtp_experts = (
        model.config.dspark.n_routed_experts
        if getattr(model, "mtp", None) is not None and model.config.dspark is not None
        else None
    )
    checkpoint |= unbuilt_parts(model.config.n_routed_experts, quantized=quantized, mtp_experts=mtp_experts)
    return checkpoint


def released_directory(directory, *, vocab_size, with_engram, with_mtp=False):
    """A directory with the ``config.json`` and the tokenizer of a tiny
    released checkpoint."""
    directory.mkdir(parents=True)
    (directory / "config.json").write_text(
        json.dumps(released_raw(vocab_size, with_engram=with_engram, with_mtp=with_mtp))
    )
    tiny_tokenizer().save_pretrained(directory)
    return directory


def write_checkpoint(checkpoint, directory, *, vocab_size, with_engram, with_mtp=False):
    """Write ``checkpoint`` as a checkpoint directory a model can be loaded
    from."""
    released_directory(directory, vocab_size=vocab_size, with_engram=with_engram, with_mtp=with_mtp)
    save_file(checkpoint, directory / "model.safetensors")
    return directory
