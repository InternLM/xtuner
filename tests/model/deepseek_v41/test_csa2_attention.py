# Copyright (c) OpenMMLab. All rights reserved.
"""DeepSeek-V4.1 CSA² attention module: layer modes, shared state and the
compressor.

- TestCSA2AttentionZeroSyncAndACStack
  - test_attention_zero_tolist_with_aligned_and_partial_static_meta
  - test_reentrant_ac_full_reuse_reindex_stack_matches_eager_and_runs_indexer_once
  - test_torch_compile_full_layer_with_compressor_and_indexer_matches_eager
  - test_ac_chain_save_on_cpu_zero_bit_parity
  - test_ac_frame_save_pins_only_int64_topk_indices
  - test_shared_ac_frame_pair_block_and_domino_fifo_zero_bit
"""

import contextlib
from typing import cast
from unittest.mock import patch

import pytest
import torch
from torch.nn import functional as F

from xtuner.v1.data_proto import SequenceContext
from xtuner.v1.float8 import Float8Config, ScalingGranularity
from xtuner.v1.model.core import runtime_compile
from xtuner.v1.model.core.runtime_compile import apply_activation_checkpointing
from xtuner.v1.model.deepseek_v41.csa2 import indexer as indexer_mod
from xtuner.v1.model.deepseek_v41.csa2.attention import GroupedLinear
from xtuner.v1.model.deepseek_v41.csa2.config import DEFAULT_ROPE_SCALING, CSA2Config
from xtuner.v1.model.deepseek_v41.csa2.sequence import CSA2StaticMeta, compression_aligned_row
from xtuner.v1.model.deepseek_v41.csa2.sparse import sparse_attention
from xtuner.v1.module.decoder_layer.contract import AttentionOutput
from xtuner.v1.module.rope import RopeParametersConfig
from xtuner.v1.ops.base import OpBackendConfig


TINY = dict(
    num_attention_heads=2,
    head_dim=8,
    qk_rope_head_dim=4,
    q_lora_rank=8,
    o_lora_rank=8,
    o_groups=1,
    sliding_window=128,
    rms_norm_eps=1e-20,
    rope_theta=10000.0,
    rope_scaling=DEFAULT_ROPE_SCALING,
    compress_ratios=[0, 0, 2, 2, 1, 1],
    compress_rope_theta=160000.0,
    kv_source_layer_ids=[2, 4],
    index_source_layer_ids=[2, 4, 5],
    index_n_heads=2,
    index_head_dim=8,
    index_topk=2,
    candidate_source_layer_id=4,
    candidate_topk_blocks=2,
    candidate_block_size=2,
)
HIDDEN = 16


def build(layer_idx, **overrides):
    config = CSA2Config(**{**TINY, **overrides})
    attention = config.build(hidden_size=HIDDEN, layer_idx=layer_idx)
    with torch.no_grad():
        attention.attn_sink.copy_(torch.randn(attention.attn_sink.shape) * 0.3)
    return attention


def seq_ctx(sequence, padding=0):
    ids = (torch.arange(sequence).view(1, sequence) * 7) % 64
    ctx = SequenceContext.from_input_ids((ids,), device="cpu")
    ctx.num_padding = padding
    return ctx


def test_grouped_linear_is_block_diagonal():
    torch.manual_seed(0)
    layer = GroupedLinear(4, 3, 2)
    x = torch.randn(2, 5, 2, 4)
    out = layer(x)
    assert out.shape == (2, 5, 2, 3)
    weight = layer.weight.view(2, 3, 4)
    for group in range(2):
        torch.testing.assert_close(out[..., group, :], x[..., group, :] @ weight[group].T, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize(
    "layer_idx,compress_ratio,has_compressor,has_indexer",
    [
        (0, 0, False, False),
        (1, 0, False, False),
        (2, 2, True, True),
        (3, 2, False, False),
        (4, 1, True, True),
        (5, 1, False, True),
    ],
)
def test_layer_modes_follow_the_schedule(layer_idx, compress_ratio, has_compressor, has_indexer):
    attention = build(layer_idx)
    assert attention.compress_ratio == compress_ratio
    assert (attention.compressor is not None) == has_compressor
    assert (attention.indexer is not None) == has_indexer


def test_full_layer_returns_the_projection_and_the_shared_state():
    torch.manual_seed(0)
    attention = build(2)
    ctx = seq_ctx(12)
    out = attention(torch.randn(1, 12, HIDDEN), None, ctx)
    assert isinstance(out, AttentionOutput)
    assert out.projected_output.shape == (1, 12, HIDDEN)
    carry = out.layer_extra
    assert carry.compressed_kv.shape == (1, 6, 8)
    assert carry.index_keys.shape == (1, 6, 8)
    assert carry.topk_indices.shape == (1, 12, 2)
    assert carry.compressed_kv.requires_grad and carry.compressed_kv.grad_fn is not None


def test_more_than_one_row_is_refused():
    # 实现只处理一行：一次给两行就明确报错，不是悄悄只算第一行。
    attention = build(2)
    with pytest.raises(NotImplementedError, match="one row"):
        attention(torch.randn(2, 12, HIDDEN), None, seq_ctx(12))


def test_reuse_layer_consumes_the_same_main_kv_and_selection():
    torch.manual_seed(0)
    full, reuse = build(2), build(3)
    x = torch.randn(1, 12, HIDDEN)
    ctx = seq_ctx(12)
    shared = full(x, None, ctx).layer_extra
    out = reuse(x, None, ctx, carry=shared)
    assert out.layer_extra.compressed_kv is shared.compressed_kv
    assert out.layer_extra.topk_indices is shared.topk_indices
    assert out.layer_extra.index_keys is shared.index_keys
    assert out.projected_output.shape == (1, 12, HIDDEN)


def test_new_full_layer_replaces_the_main_kv_and_the_selection():
    torch.manual_seed(0)
    first, second = build(2), build(4)
    x = torch.randn(1, 12, HIDDEN)
    ctx = seq_ctx(12)
    shared = first(x, None, ctx).layer_extra
    replaced = second(x, None, ctx, carry=shared).layer_extra
    assert replaced.compressed_kv is not shared.compressed_kv
    assert replaced.compressed_kv.shape == (1, 12, 8)


def test_reuse_layer_without_a_full_layer_fails():
    attention = build(3)
    with pytest.raises(ValueError, match="preceding Full layer"):
        attention(torch.randn(1, 12, HIDDEN), None, seq_ctx(12))


def test_an_incomplete_trailing_group_gets_no_main_kv_slot():
    """The tokens of an incomplete last group keep their window and the
    complete groups before them."""
    torch.manual_seed(0)
    attention = build(2)
    x = torch.randn(1, 11, HIDDEN)
    out = attention(x, None, seq_ctx(11))
    carry = out.layer_extra
    assert carry.compressed_kv.shape == (1, 5, 8)
    assert carry.compressed_valid.tolist() == [[True] * 5]
    assert carry.topk_indices.shape == (1, 11, 2)
    assert bool((carry.topk_indices[0, 10] >= 0).all())
    # The complete groups are unaffected by the incomplete one.
    shorter = attention(x[:, :10], None, seq_ctx(10))
    torch.testing.assert_close(out.projected_output[0, :10], shorter.projected_output[0], rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(carry.compressed_kv, shorter.layer_extra.compressed_kv, rtol=1e-5, atol=1e-6)


def test_a_window_only_layer_after_a_full_layer_reads_no_main_kv():
    # 只看窗口的层排在 Full 层之后时，状态里带着上一层的选择：它没有主 KV 可读，输出要和空状态时一模一样。
    torch.manual_seed(0)
    schedule = CSA2Config(**{**TINY, "compress_ratios": [0, 0, 2, 0, 1, 1]})
    full = schedule.build(hidden_size=HIDDEN, layer_idx=2)
    window = schedule.build(hidden_size=HIDDEN, layer_idx=3)
    x, ctx = torch.randn(1, 12, HIDDEN), seq_ctx(12)
    carry = full(x, None, ctx).layer_extra
    assert carry.topk_indices is not None
    torch.testing.assert_close(
        window(x, None, ctx, carry=carry).projected_output,
        window(x, None, ctx).projected_output,
        rtol=0,
        atol=0,
    )


def test_padding_queries_return_zeros_and_no_slots():
    torch.manual_seed(0)
    attention = build(2)
    ctx = seq_ctx(12, padding=3)
    out = attention(torch.randn(1, 12, HIDDEN), None, ctx)
    assert torch.equal(out.projected_output[0, 9:], torch.zeros(3, HIDDEN))
    assert bool((out.layer_extra.topk_indices[0, 9:] == -1).all())
    assert out.layer_extra.compressed_valid.tolist() == [[True] * 4 + [False] * 2]


def test_gradient_reaches_the_full_layer_compressor_through_a_reuse_layer():
    torch.manual_seed(0)
    full, reuse = build(2), build(3)
    x = torch.randn(1, 12, HIDDEN, requires_grad=True)
    ctx = seq_ctx(12)
    shared = full(x, None, ctx).layer_extra
    reuse(x, None, ctx, carry=shared).projected_output.square().sum().backward()
    assert full.compressor.wkv.weight.grad is not None
    assert float(full.compressor.wkv.weight.grad.abs().sum()) > 0
    assert full.compressor.wgate.weight.grad is not None
    assert float(full.compressor.wgate.weight.grad.abs().sum()) > 0
    assert x.grad is not None


def test_sink_and_output_groups_receive_gradients():
    torch.manual_seed(0)
    attention = build(4, o_groups=2)
    out = attention(torch.randn(1, 12, HIDDEN), None, seq_ctx(12))
    out.projected_output.sum().backward()
    assert attention.attn_sink.grad is not None
    assert float(attention.attn_sink.grad.abs().sum()) > 0
    assert attention.wo_a.weight.grad is not None


def test_compressor_with_ratio_one_is_a_plain_projection():
    torch.manual_seed(0)
    attention = build(4)
    x = torch.randn(1, 12, HIDDEN)
    expected = F.rms_norm(x @ attention.compressor.wkv.weight.T, (8,), attention.compressor.norm.weight, 1e-20)
    torch.testing.assert_close(attention.compressor(x), expected, rtol=1e-5, atol=1e-6)


def test_compressor_pools_each_group_with_a_channelwise_softmax():
    torch.manual_seed(0)
    attention = build(2)
    x = torch.randn(1, 12, HIDDEN)
    values = x[0] @ attention.compressor.wkv.weight.T  # [12, 8]
    scores = x[0] @ attention.compressor.wgate.weight.T  # [12, 8]
    pooled = []
    for group in range(6):
        pair_values = values[2 * group : 2 * group + 2]  # [2, 8]
        pair_scores = scores[2 * group : 2 * group + 2]  # [2, 8]
        weights = torch.softmax(pair_scores, dim=0)  # over the two tokens, per channel
        pooled.append((pair_values * weights).sum(dim=0))
    pooled = torch.stack(pooled)
    expected = pooled * torch.rsqrt(pooled.square().mean(-1, keepdim=True) + 1e-20) * attention.compressor.norm.weight
    torch.testing.assert_close(attention.compressor(x)[0], expected, rtol=1e-5, atol=1e-6)


def test_indexer_stays_frozen():
    attention = build(2)
    assert not any(parameter.requires_grad for parameter in attention.indexer.parameters())


# --------------------------------------------------------------------------- configuration

# The configuration is what stands between a typo and a kernel: everything the attention cannot
# run is refused when the configuration is built, assigned to or read, not at the first forward.


def test_a_backend_assigned_after_construction_is_checked_again():
    config = CSA2Config(**TINY)
    with pytest.raises(ValueError, match="sparse_attn_backend"):
        config.sparse_attn_backend = "flash_mla"
    # Two heads of the tiny shape cannot run the kernel, which takes 64 at a time.
    with pytest.raises(ValueError, match="divisible by 64"):
        config.sparse_attn_backend = "flash_mla_cudnn"
    config.sparse_attn_backend = "torch"
    released = CSA2Config(**RELEASED)
    released.sparse_attn_backend = "flash_mla_cudnn"
    assert released.sparse_attn_backend == "flash_mla_cudnn"
    # Eight heads suit the eight output groups but not the kernel, which takes 64 at a time.
    with pytest.raises(ValueError, match="divisible by 64"):
        released.num_attention_heads = 8


def test_the_kernel_backend_needs_64_heads():
    with pytest.raises(ValueError, match="divisible by 64"):
        CSA2Config(**{**RELEASED, "num_attention_heads": 32}, sparse_attn_backend="flash_mla_cudnn")


def test_a_source_layer_must_compress_the_sequence():
    with pytest.raises(ValueError, match="must compress the sequence"):
        CSA2Config(**{**TINY, "index_source_layer_ids": [2, 4, 0]})
    with pytest.raises(ValueError, match="compress_ratios"):
        CSA2Config(**{**TINY, "kv_source_layer_ids": [2, 4], "compress_ratios": [0, 0, 2, 0, 0, 1]})


def test_dimensions_and_layer_numbers_are_non_negative():
    with pytest.raises(ValueError, match="non-negative"):
        CSA2Config(**{**TINY, "compress_ratios": [0, 0, -2, 2, 1, 1]})
    with pytest.raises(ValueError, match="non-negative"):
        CSA2Config(**{**TINY, "kv_source_layer_ids": [2, 4], "index_source_layer_ids": [2, 4, -5]})
    with pytest.raises(ValueError, match="positive integer"):
        CSA2Config(**{**TINY, "index_topk": 0})
    with pytest.raises(ValueError, match="positive integer"):
        CSA2Config(**{**TINY, "candidate_block_size": 0})
    with pytest.raises(ValueError, match="-1 or a layer index"):
        CSA2Config(**{**TINY, "candidate_source_layer_id": -2})


def test_a_kv_source_may_not_sit_after_the_candidate():
    # Layer 5 publishes keys that a selection made at layer 4 has never seen.
    with pytest.raises(ValueError, match="after candidate_source_layer_id"):
        CSA2Config(**{**TINY, "kv_source_layer_ids": [2, 4, 5], "index_source_layer_ids": [2, 4, 5]})
    # Moving the candidate up covers every source again.
    assert CSA2Config(
        **{
            **TINY,
            "kv_source_layer_ids": [2, 4, 5],
            "index_source_layer_ids": [2, 4, 5],
            "candidate_source_layer_id": 5,
        }
    )


def test_every_compressed_layer_has_a_same_ratio_source_at_or_before_it():
    # Ratio 3 first appears at layer 3 with no source of its own ratio at or before it.
    with pytest.raises(ValueError, match="same ratio"):
        CSA2Config(**{**TINY, "compress_ratios": [0, 0, 2, 3, 1, 1]})
    # The first layer compressed at a new ratio must itself be a source.
    assert CSA2Config(
        **{
            **TINY,
            "compress_ratios": [0, 0, 2, 3, 1, 1],
            "kv_source_layer_ids": [2, 3, 4],
            "index_source_layer_ids": [2, 3, 4, 5],
        }
    )
    # The source that counts is the nearest one before the layer: layer 5 compresses like layer
    # 2, but it reads the keys layer 4 published, at another ratio.
    with pytest.raises(ValueError, match="Compressed layer 5 .* same ratio"):
        CSA2Config(**{**TINY, "compress_ratios": [0, 0, 2, 2, 1, 2]})


def test_the_kernel_backend_takes_one_head_dimension():
    with pytest.raises(ValueError, match="requires head_dim"):
        CSA2Config(**{**RELEASED, "head_dim": 256}, sparse_attn_backend="flash_mla_cudnn")


def test_scaling_is_validated_by_the_rope_parameters():
    config = CSA2Config(**TINY)
    assert isinstance(config.rope_scaling, RopeParametersConfig)
    assert config.rope_scaling == RopeParametersConfig(**DEFAULT_ROPE_SCALING)
    # A type CSA² does not implement, and a key nobody knows, are refused when the file is read.
    with pytest.raises(NotImplementedError, match="YaRN only"):
        CSA2Config(**{**TINY, "rope_scaling": {"rope_type": "linear", "factor": 2}})
    with pytest.raises(ValueError, match="YaRN needs"):
        CSA2Config(**{**TINY, "rope_scaling": {"rope_type": "yarn"}})
    with pytest.raises(ValueError, match="attention_factor"):
        CSA2Config(**{**TINY, "rope_scaling": {**DEFAULT_ROPE_SCALING, "attention_factor": 0.1}})
    assert CSA2Config(**{**TINY, "rope_scaling": None}).rope_scaling is None


def test_build_refuses_what_the_attention_cannot_run():
    config = CSA2Config(**TINY)
    with pytest.raises(NotImplementedError, match="only supports training"):
        config.build(hidden_size=HIDDEN, layer_idx=0, generate_config=object())
    fp8 = Float8Config(scaling_granularity_gemm=ScalingGranularity.TILEWISE)
    with pytest.raises(NotImplementedError, match="no FP8 path"):
        config.build(hidden_size=HIDDEN, layer_idx=0, float8_cfg=fp8)
    # The shared calling convention passes these for every attention; here they are not used.
    attention = config.build(
        hidden_size=HIDDEN, layer_idx=0, rope_scaling_cfg=object(), layer_type="sliding_attention"
    )
    assert attention.layer_idx == 0


def test_the_kernel_backend_needs_its_runtime_and_a_nondeterministic_run(monkeypatch):
    import importlib

    import xtuner.v1.utils as utils

    # CSA2Config.build 经 resolve_sparse_mla_op("flash_mla_cudnn").require_available 调用该叶子模块检查。
    sparse_mla = importlib.import_module("xtuner.v1.ops.sparse_mla.flash_mla_cudnn")

    def missing(**kwargs):
        raise RuntimeError("FlashMLA is not installed")

    def build_kernel():
        return CSA2Config(**RELEASED, sparse_attn_backend="flash_mla_cudnn").build(
            hidden_size=RELEASED_HIDDEN, layer_idx=0
        )

    # CUDA_VISIBLE_DEVICES="" 下 get_device() 会返回 cpu，固定设备类型为 cuda 以专测 FlashMLA 运行时探测分支。
    monkeypatch.setattr("xtuner.v1.utils.device.get_device", lambda: "cuda")
    monkeypatch.setattr(sparse_mla, "ensure_flash_mla_cudnn_runtime_available", missing)
    # Fails where the configuration is built, not at the first forward inside the kernel.
    with pytest.raises(RuntimeError, match="FlashMLA is not installed"):
        build_kernel()
    monkeypatch.setattr(sparse_mla, "ensure_flash_mla_cudnn_runtime_available", lambda **kwargs: None)
    monkeypatch.setattr(utils, "XTUNER_DETERMINISTIC", True)
    # No deterministic backward exists for the sink: refused before the first backward.
    with pytest.raises(NotImplementedError, match="deterministic backward"):
        build_kernel()
    monkeypatch.setattr(utils, "XTUNER_DETERMINISTIC", False)
    assert build_kernel() is not None


def test_the_kernel_backend_builds_under_hf_oracle_even_when_deterministic(monkeypatch):
    import importlib

    import xtuner.v1.utils as utils

    # XTUNER_HF_IMPL=true 下 flash_mla_cudnn 解析回退 Torch oracle，即使确定性模式为真也无需探测 FlashMLA 运行时。
    sparse_mla = importlib.import_module("xtuner.v1.ops.sparse_mla.flash_mla_cudnn")
    monkeypatch.setenv("XTUNER_HF_IMPL", "true")
    monkeypatch.setattr(utils, "XTUNER_DETERMINISTIC", True)

    def _must_not_probe(**kwargs):
        raise AssertionError("HF oracle fallback must not probe the FlashMLA runtime")

    monkeypatch.setattr(sparse_mla, "ensure_flash_mla_cudnn_runtime_available", _must_not_probe)
    attention = CSA2Config(**RELEASED, sparse_attn_backend="flash_mla_cudnn").build(
        hidden_size=RELEASED_HIDDEN, layer_idx=0
    )
    assert attention.config.sparse_attn_backend == "flash_mla_cudnn"


def test_an_unknown_backend_stops_at_the_dispatch():
    query = torch.randn(1, 2, 2, 8)
    kv = torch.randn(1, 4, 8)
    slots = torch.tensor([[[0, 1], [1, 2]]])
    sinks = torch.zeros(2)
    with pytest.raises(NotImplementedError, match="Unknown CSA2 sparse attention backend"):
        sparse_attention(query, kv, slots, sinks, 8**-0.5, backend="flash_mla")
    output, lse = sparse_attention(query, kv, slots, sinks, 8**-0.5, backend="torch")
    assert output.shape == query.shape and lse.shape == (1, 2, 2)


# --------------------------------------------------------------------------- kernel backend (GPU)

needs_gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="the sparse attention kernels need a GPU")

# The released shape: 64 heads of width 512, a window of 128, top-512 keys and a compression ratio of 2.
RELEASED = dict(
    num_attention_heads=64,
    head_dim=512,
    qk_rope_head_dim=64,
    q_lora_rank=1280,
    o_lora_rank=1024,
    o_groups=8,
    sliding_window=128,
    rms_norm_eps=1e-20,
    rope_theta=10000.0,
    rope_scaling=DEFAULT_ROPE_SCALING,
    compress_ratios=[0, 0, 2],
    compress_rope_theta=160000.0,
    kv_source_layer_ids=[2],
    index_source_layer_ids=[2],
    index_n_heads=32,
    index_head_dim=128,
    index_topk=512,
    candidate_source_layer_id=2,
    candidate_topk_blocks=2,
    candidate_block_size=8,
)
RELEASED_HIDDEN = 5120

# Declared before the two backends were first compared, in BF16 on the released shape. The raw
# attention output keeps the limits of the kernel pair itself
# (tests/ops/test_flash_mla_cudnn_sparse_mla.py); what also passes through the BF16 projections gets a
# relative L2 limit, the gradients a looser one: they add up BF16-rounded terms.
KERNEL_OUTPUT_ATOL, KERNEL_OUTPUT_RTOL = 1e-2, 1.6e-2
KERNEL_MAX_RELATIVE_L2 = 1e-2
KERNEL_GRADIENT_MAX_RELATIVE_L2 = 5e-2


def build_released(layer_idx, backend):
    """One attention layer of the released shape on the GPU, stored as FSDP
    stores it: the parameters it would cast in BF16, the pinned ones in
    FP32."""
    attention = (
        CSA2Config(**RELEASED, sparse_attn_backend=backend)
        .build(hidden_size=RELEASED_HIDDEN, layer_idx=layer_idx)
        .cuda()
    )
    pinned = set()
    for module_name, module in attention.named_modules():
        prefix = f"{module_name}." if module_name else ""
        pinned.update(prefix + name for name in getattr(module, "fp32_param_names", ()))
    with torch.no_grad():
        for name, parameter in attention.named_parameters():
            if name not in pinned:
                parameter.data = parameter.data.to(torch.bfloat16)
        attention.attn_sink.copy_(torch.randn_like(attention.attn_sink) * 2)
    return attention


def relative_l2(actual, expected):
    return float((actual.float() - expected.float()).norm() / expected.float().norm().clamp_min(1e-12))


def _flash_mla_cudnn_available() -> bool:
    try:
        from xtuner.v1.ops.sparse_mla import ensure_flash_mla_cudnn_runtime_available

        ensure_flash_mla_cudnn_runtime_available(attn_sink=True)
        return True
    except Exception:
        return False


needs_kernel = pytest.mark.skipif(
    torch.cuda.is_available() and not _flash_mla_cudnn_available(), reason="FlashMLA or cuDNN's DSA is not installed"
)


@pytest.mark.gpu
@needs_gpu
@needs_kernel
@pytest.mark.parametrize("layer_idx", [0, 2])
def test_kernel_backend_matches_the_torch_backend(layer_idx, monkeypatch):
    """In BF16 on the released shape, the FlashMLA and cuDNN backend against
    the torch path."""
    import importlib

    from xtuner.v1.ops.sparse_mla import cudnn_dsa

    sparse_mla = importlib.import_module("xtuner.v1.ops.sparse_mla.flash_mla_cudnn")

    # The conftest default, deterministic mode, has no backward for a sink; the configuration
    # refuses the kernel backend under it, so lift it where both read it.
    monkeypatch.setattr(cudnn_dsa, "XTUNER_DETERMINISTIC", False)
    monkeypatch.setattr("xtuner.v1.utils.XTUNER_DETERMINISTIC", False)
    sparse_mla.ensure_flash_mla_cudnn_runtime_available(attn_sink=True)
    torch.manual_seed(0)
    reference = build_released(layer_idx, "torch")
    kernel = build_released(layer_idx, "flash_mla_cudnn")
    kernel.load_state_dict(reference.state_dict())
    sequence, padding = 512, 5
    ids = torch.randint(0, 1000, (1, sequence), device="cuda")
    ctx = SequenceContext.from_input_ids((ids,), device="cuda")
    ctx.num_padding = padding
    valid = ctx.mask
    inputs = torch.randn(1, sequence, RELEASED_HIDDEN, device="cuda", dtype=torch.bfloat16)
    theirs_input, mine_input = inputs.clone().requires_grad_(), inputs.clone().requires_grad_()
    theirs = reference(theirs_input, None, ctx)
    mine = kernel(mine_input, None, ctx)

    torch.testing.assert_close(
        mine.raw_output[valid], theirs.raw_output[valid], atol=KERNEL_OUTPUT_ATOL, rtol=KERNEL_OUTPUT_RTOL
    )
    torch.testing.assert_close(
        mine.softmax_lse[valid], theirs.softmax_lse[valid], atol=KERNEL_OUTPUT_ATOL, rtol=KERNEL_OUTPUT_RTOL
    )
    projected = relative_l2(mine.projected_output[valid], theirs.projected_output[valid])
    assert projected <= KERNEL_MAX_RELATIVE_L2, projected
    assert torch.equal(mine.projected_output[~valid], torch.zeros_like(mine.projected_output[~valid]))

    weights = torch.randn_like(theirs.projected_output)
    (theirs.projected_output * weights).sum().backward()
    (mine.projected_output * weights).sum().backward()
    parameters = ["wq_a.weight", "wq_b.weight", "wkv.weight", "wo_a.weight", "wo_b.weight", "attn_sink"]
    if layer_idx == 2:
        parameters += ["compressor.wkv.weight", "compressor.wgate.weight"]
    theirs_grads = {"input": theirs_input.grad, **{name: reference.get_parameter(name).grad for name in parameters}}
    mine_grads = {"input": mine_input.grad, **{name: kernel.get_parameter(name).grad for name in parameters}}
    errors = {name: relative_l2(mine_grads[name], theirs_grads[name]) for name in theirs_grads}
    for name, error in errors.items():
        assert error <= KERNEL_GRADIENT_MAX_RELATIVE_L2, (name, error)


class TestCSA2AttentionZeroSyncAndACStack:
    """CSA2Attention Full -> Reuse -> Reindex 跨层零 .tolist() 同步与重入 AC 梯度等价测试。"""

    @staticmethod
    def _build_l20_like_stack():
        # 4 层调度：L0=SWA, L1=Full(候选源, 类 L20), L2=Reuse(类 L21), L3=Reindex(类 L24)
        cfg = CSA2Config(
            **{
                **TINY,
                "compress_ratios": [0, 2, 2, 2],
                "kv_source_layer_ids": [1],
                "index_source_layer_ids": [1, 3],
                "candidate_source_layer_id": 1,
            }
        )
        torch_op_cfg = OpBackendConfig(rms_norm="torch", sparse_mla="torch")
        layers = [cfg.build(hidden_size=HIDDEN, layer_idx=i, op_cfg=torch_op_cfg) for i in (1, 2, 3)]
        with torch.no_grad():
            for layer in layers:
                layer.attn_sink.copy_(torch.randn_like(layer.attn_sink) * 0.3)
                if layer.indexer is not None:
                    for param in layer.indexer.parameters():
                        param.copy_(torch.randn_like(param) * 0.4)
        return layers

    @staticmethod
    def _packed_ctx() -> SequenceContext:
        cu = cast(torch.IntTensor, torch.tensor([0, 3, 11], dtype=torch.int32))
        return SequenceContext(
            input_ids=cast(torch.LongTensor, torch.arange(11).view(1, 11)),
            cu_seq_lens_q=cu,
            cu_seq_lens_k=cu,
            cu_seq_lens_q_cpu=cu,
            max_length_q=8,
            max_length_k=8,
            num_padding=3,
            device="cpu",
        )

    def test_attention_zero_tolist_with_aligned_and_partial_static_meta(self) -> None:
        # 验证 Full -> Reuse -> Reindex 三层消费预计算 doc_spans 时 0 次 Tensor.tolist()，且局部补全分支透传 doc_spans
        torch.manual_seed(3)
        full, reuse, reindex = self._build_l20_like_stack()
        layout = compression_aligned_row(self._packed_ctx(), alignment=2)
        assert layout is not None
        x = torch.randn(1, 12, HIDDEN)

        with patch.object(
            torch.Tensor, "tolist", side_effect=AssertionError("CSA2Attention forward must not call Tensor.tolist()")
        ):
            out1 = full(x, None, layout.context, static_meta=layout.state)
            out2 = reuse(out1.projected_output, None, layout.context, static_meta=layout.state, carry=out1.layer_extra)
            out3 = reindex(
                out2.projected_output, None, layout.context, static_meta=layout.state, carry=out2.layer_extra
            )

        assert out3.projected_output.shape == (1, 12, HIDDEN)
        assert torch.equal(out3.projected_output[0, 3], torch.zeros(HIDDEN))
        assert torch.equal(out3.projected_output[0, 9:], torch.zeros(3, HIDDEN))

        # 局部构造 CSA2StaticMeta(token_valid=ctx.mask) 时，CSA2Attention 补全分支同步透传 doc_spans
        plain_ctx = seq_ctx(12, padding=2)
        partial_meta = CSA2StaticMeta(token_valid=plain_ctx.mask)
        out_partial = full(x, None, plain_ctx, static_meta=partial_meta)
        assert torch.equal(out_partial.projected_output[0, 10:], torch.zeros(2, HIDDEN))

    def test_reentrant_ac_full_reuse_reindex_stack_matches_eager_and_runs_indexer_once(self) -> None:
        # 验证真实重入 AC 下单层 Full 输出/compressor 梯度逐位一致，且 Full(L20) -> Reuse(L21) -> Reindex(L24) 栈每层 indexer 仅调用 1 次
        # 示例:
        #   单层 Full AC: _csa2_select_indices == 1，输出与 compressor.{wkv,wgate}.grad 逐位等于无 AC (atol=0)
        #   三层 Full->Reuse->Reindex AC: _csa2_select_indices == 2（改前 4 次），前向逐位一致且跨层回传 compressor 梯度对齐
        torch.manual_seed(5)
        eager_layers = self._build_l20_like_stack()
        ckpt_raw_layers = self._build_l20_like_stack()
        for dst, src in zip(ckpt_raw_layers, eager_layers):
            dst.load_state_dict(src.state_dict())
        ckpt_layers = [apply_activation_checkpointing(layer) for layer in ckpt_raw_layers]

        layout = compression_aligned_row(self._packed_ctx(), alignment=2)
        assert layout is not None
        x_base = torch.randn(1, 12, HIDDEN)

        call_count = 0
        orig_select = indexer_mod._csa2_select_indices

        def _counting_select(*args, **kwargs):
            nonlocal call_count
            call_count += 1
            return orig_select(*args, **kwargs)

        # 1) 单层 Full 重入 AC：无跨层多路梯度求和重排，输出与 compressor 梯度严格逐位相等
        x_s_eager = x_base.clone().requires_grad_(True)
        x_s_ckpt = x_base.clone().requires_grad_(True)
        out_s_eager = eager_layers[0](x_s_eager, None, layout.context, static_meta=layout.state).projected_output
        out_s_eager.square().sum().backward()
        with patch.object(indexer_mod, "_csa2_select_indices", side_effect=_counting_select):
            out_s_ckpt = ckpt_layers[0](x_s_ckpt, None, layout.context, static_meta=layout.state).projected_output
            out_s_ckpt.square().sum().backward()
        assert call_count == 1
        torch.testing.assert_close(out_s_ckpt, out_s_eager, atol=0, rtol=0)
        torch.testing.assert_close(x_s_ckpt.grad, x_s_eager.grad, atol=0, rtol=0)
        for pname in ("wkv.weight", "wgate.weight"):
            g_e = eager_layers[0].compressor.get_parameter(pname).grad
            g_c = ckpt_raw_layers[0].compressor.get_parameter(pname).grad
            assert g_c is not None and g_e is not None and float(g_c.abs().sum()) > 0
            torch.testing.assert_close(g_c, g_e, atol=0, rtol=0)

        for layer in (*eager_layers, *ckpt_raw_layers):
            layer.zero_grad(set_to_none=True)

        # 2) 三层 Full(L20) -> Reuse(L21) -> Reindex(L24) 重入 AC：验证跨层 carry 梯度与零重算
        x_eager = x_base.clone().requires_grad_(True)
        x_ckpt = x_base.clone().requires_grad_(True)

        def _run_stack(layers, inp):
            h = inp
            carry = None
            for layer in layers:
                out = layer(h, None, layout.context, static_meta=layout.state, carry=carry)
                h = h + out.projected_output
                carry = out.layer_extra
            return h

        out_eager = _run_stack(eager_layers, x_eager)
        out_eager.square().sum().backward()

        call_count = 0
        with patch.object(indexer_mod, "_csa2_select_indices", side_effect=_counting_select):
            out_ckpt = _run_stack(ckpt_layers, x_ckpt)
            out_ckpt.square().sum().backward()

        # Full 层 1 次 + Reindex 层 1 次 = 2 次（重算阶段全部命中复用，不重复执行）
        assert call_count == 2
        torch.testing.assert_close(out_ckpt, out_eager, atol=0, rtol=0)
        # 多消费者跨层梯度汇入 compressed_kv 时，AC 与 eager 的 FP32 累加括号序存在 1-ULP (~1e-6) 舍入差
        torch.testing.assert_close(x_ckpt.grad, x_eager.grad, atol=1e-5, rtol=1e-5)
        full_eager, full_ckpt = eager_layers[0], ckpt_raw_layers[0]
        for pname in ("wkv.weight", "wgate.weight"):
            g_eager = full_eager.compressor.get_parameter(pname).grad
            g_ckpt = full_ckpt.compressor.get_parameter(pname).grad
            assert g_ckpt is not None and g_eager is not None
            assert float(g_ckpt.abs().sum()) > 0
            torch.testing.assert_close(g_ckpt, g_eager, atol=1e-5, rtol=1e-5)

    def test_torch_compile_full_layer_with_compressor_and_indexer_matches_eager(self) -> None:
        # Full 层同时含 compressor 与 @torch.compiler.disable indexer 时，torch.compile 跨断图不触发 Dynamo NamedTuple._replace 崩溃，且前反向梯度与 eager 一致
        # 示例:
        #   改前: carry = carry._replace(...) 在 self.indexer graph break 处抛 side_effects.py AssertionError
        #   改后: carry = CSA2Carry(...) 跨 graph break 正常编译，loss_diff 与全参数 grad_diff 匹配 eager
        torch.manual_seed(13)
        eager_layer = self._build_l20_like_stack()[0]
        comp_layer = self._build_l20_like_stack()[0]
        comp_layer.load_state_dict(eager_layer.state_dict())
        assert eager_layer.compressor is not None and eager_layer.indexer is not None

        layout = compression_aligned_row(self._packed_ctx(), alignment=2)
        assert layout is not None
        x_base = torch.randn(1, 12, HIDDEN)
        x_eager = x_base.clone().requires_grad_(True)
        x_comp = x_base.clone().requires_grad_(True)

        out_eager = eager_layer(x_eager, None, layout.context, static_meta=layout.state).projected_output
        loss_eager = out_eager.square().sum()
        loss_eager.backward()

        torch._dynamo.reset()

        def _entry(inp: torch.Tensor) -> torch.Tensor:
            return comp_layer(inp, None, layout.context, static_meta=layout.state).projected_output

        compiled_entry = torch.compile(_entry, fullgraph=False, dynamic=False, backend="aot_eager")
        try:
            out_comp = compiled_entry(x_comp)
            loss_comp = out_comp.square().sum()
            loss_comp.backward()
        finally:
            torch._dynamo.reset()

        torch.testing.assert_close(out_comp, out_eager, atol=1e-6, rtol=1e-5)
        torch.testing.assert_close(loss_comp, loss_eager, atol=1e-6, rtol=1e-5)
        assert x_comp.grad is not None and x_eager.grad is not None
        torch.testing.assert_close(x_comp.grad, x_eager.grad, atol=1e-5, rtol=1e-5)
        comp_params = dict(comp_layer.named_parameters())
        matched = 0
        for name, pe in eager_layer.named_parameters():
            pc = comp_params[name]
            if pe.grad is None:
                assert pc.grad is None, name
                continue
            assert pc.grad is not None, name
            torch.testing.assert_close(pc.grad, pe.grad, atol=1e-5, rtol=1e-5, msg=f"grad mismatch: {name}")
            matched += 1
        assert matched > 0

    @staticmethod
    def _build_full_chain():
        # Full(2, ratio=2) -> Reuse(3, ratio=2) -> Full+Cand(4, ratio=1, cand source) -> Reindex(5, ratio=1)
        op_cfg = OpBackendConfig(rms_norm="torch", sparse_mla="torch", sparse_indexer="torch")
        cfg = CSA2Config(**TINY)
        layers = [cfg.build(hidden_size=HIDDEN, layer_idx=i, op_cfg=op_cfg) for i in (2, 3, 4, 5)]
        with torch.no_grad():
            for layer in layers:
                layer.attn_sink.copy_(torch.randn_like(layer.attn_sink) * 0.3)
                if layer.indexer is not None:
                    for param in layer.indexer.parameters():
                        param.copy_(torch.randn_like(param) * 0.4)
        return layers

    def _run_full_chain(self, *, disable_reuse: bool, save_on_cpu: bool):
        torch.manual_seed(13)
        raw_layers = self._build_full_chain()
        ckpt_layers = [apply_activation_checkpointing(layer) for layer in raw_layers]
        x = torch.randn(1, 12, HIDDEN, requires_grad=True)
        ctx = seq_ctx(12)
        offload_ctx = torch.autograd.graph.save_on_cpu(pin_memory=False) if save_on_cpu else contextlib.nullcontext()
        reuse_ctx = (
            patch.object(indexer_mod, "reuse_during_recompute", side_effect=lambda fn, *a, **kw: fn(*a, **kw))
            if disable_reuse
            else contextlib.nullcontext()
        )
        orig_select = indexer_mod._csa2_select_indices
        select_calls: list[int] = []

        def _counted(indexer, *args, **kwargs):
            select_calls.append(id(indexer))
            return orig_select(indexer, *args, **kwargs)

        with offload_ctx, reuse_ctx, patch.object(indexer_mod, "_csa2_select_indices", new=_counted):
            h = x
            carry = None
            states = []
            for layer in ckpt_layers:
                out = layer(h, None, ctx, carry=carry)
                h = h + out.projected_output
                carry = out.layer_extra
                states.append(carry)
            h.square().sum().backward()

        indexer_ids = [id(raw_layers[i].indexer) for i in (0, 2, 3)]
        counts = {idx: select_calls.count(layer_id) for idx, layer_id in zip((2, 4, 5), indexer_ids)}
        assert x.grad is not None and x.grad.norm().item() > 0
        grads = {"input": x.grad.clone()}
        for idx, layer in zip((2, 3, 4, 5), raw_layers):
            for name, p in layer.named_parameters():
                if p.grad is not None:
                    grads[f"L{idx}.{name}"] = p.grad.clone()
        return counts, h.detach().clone(), states, grads

    @pytest.mark.parametrize("save_on_cpu", [False, True])
    def test_ac_chain_save_on_cpu_zero_bit_parity(self, save_on_cpu: bool) -> None:
        # 验证 Full->Reuse->Full+Cand->Reindex 全链 AC 在 save_on_cpu=False/True 下复用与重算 0-bit 前反向一致且梯度范数非零
        counts_reuse, out_reuse, states_reuse, grads_reuse = self._run_full_chain(
            disable_reuse=False, save_on_cpu=save_on_cpu
        )
        assert counts_reuse == {2: 1, 4: 1, 5: 1}
        counts_base, out_base, states_base, grads_base = self._run_full_chain(
            disable_reuse=True, save_on_cpu=save_on_cpu
        )
        assert counts_base == {2: 2, 4: 2, 5: 2}
        assert torch.equal(out_reuse, out_base)
        assert set(grads_reuse) == set(grads_base)
        for key in grads_base:
            assert torch.equal(grads_reuse[key], grads_base[key]), key
        for key in (0, 1, 2, 3):
            s_r, s_b = states_reuse[key], states_base[key]
            assert torch.equal(s_r.topk_indices, s_b.topk_indices)
            if s_b.index_keys is not None:
                assert s_r.index_keys is not None and torch.equal(s_r.index_keys, s_b.index_keys)
            if s_b.candidates is not None:
                assert s_r.candidates is not None and torch.equal(s_r.candidates, s_b.candidates)

    def test_ac_frame_save_pins_only_int64_topk_indices(self) -> None:
        # 拦截 _ActivationCheckpointFrame.save 验证 AC 帧只钉 3 个无梯度 torch.long topk_indices，不钉 index_keys/candidates
        saved_items: list[object] = []
        saved_funcs: list[object] = []
        orig_save = runtime_compile._ActivationCheckpointFrame.save

        def _recording_save(self, function, output):
            saved_funcs.append(function)
            saved_items.append(output)
            return orig_save(self, function, output)

        with patch.object(runtime_compile._ActivationCheckpointFrame, "save", _recording_save):
            counts, _, states, _ = self._run_full_chain(disable_reuse=False, save_on_cpu=False)
        assert counts == {2: 1, 4: 1, 5: 1}
        assert len(saved_items) == 3 and len(saved_funcs) == 3
        assert len(set(saved_funcs)) == 1 and callable(saved_funcs[0])
        pinned_ptrs = set()
        expected_topk = [states[i].topk_indices for i in (0, 2, 3)]
        for item in saved_items:
            assert isinstance(item, torch.Tensor)
            assert item.dtype == torch.long and not item.requires_grad
            assert item.shape == (1, 12, TINY["index_topk"])
            assert any(torch.equal(item, topk) for topk in expected_topk)
            pinned_ptrs.add(item.data_ptr())
        # index_keys / candidates / compressed_kv 的存储均不在帧内钉留（只钉 topk_indices 本体）
        for st in states:
            for tensor in (st.index_keys, st.candidates, st.compressed_kv):
                if tensor is not None and tensor.numel() > 0:
                    assert tensor.data_ptr() not in pinned_ptrs

    def test_shared_ac_frame_pair_block_and_domino_fifo_zero_bit(self) -> None:
        # 验证共享 AC 帧 _PairBlock(Full+Cand -> Reindex) 与 Domino 2 微批 FIFO 顺序复用与无复用基线 0-bit 等价
        class _PairBlock(torch.nn.Module):
            def __init__(self, full, reindex, ctx):
                super().__init__()
                self.full = full
                self.reindex = reindex
                self.ctx = ctx

            def forward(self, hidden: torch.Tensor) -> torch.Tensor:
                out_full = self.full(hidden, None, self.ctx)
                mid = hidden + out_full.projected_output
                out_reindex = self.reindex(mid, None, self.ctx, carry=out_full.layer_extra)
                return mid + out_reindex.projected_output

        class _DominoBlock(torch.nn.Module):
            def __init__(self, full, reindex, ctxs):
                super().__init__()
                self.full = full
                self.reindex = reindex
                self.ctxs = ctxs

            def forward(self, xs: list[torch.Tensor]) -> list[torch.Tensor]:
                outs = []
                for x, ctx in zip(xs, self.ctxs):
                    out_full = self.full(x, None, ctx)
                    mid = x + out_full.projected_output
                    out_reindex = self.reindex(mid, None, ctx, carry=out_full.layer_extra)
                    outs.append(mid + out_reindex.projected_output)
                return outs

        def _select_counts(spy, full, reindex) -> tuple[int, int]:
            return (
                sum(1 for c in spy.call_args_list if c.args[0] is full.indexer),
                sum(1 for c in spy.call_args_list if c.args[0] is reindex.indexer),
            )

        def _run_pair(disable_reuse: bool):
            torch.manual_seed(29)
            full, reindex = self._build_full_chain()[2:]  # L4 Full+Cand, L5 Reindex
            block = _PairBlock(full, reindex, seq_ctx(12))
            wrapped = apply_activation_checkpointing(block)
            x = torch.randn(1, 12, HIDDEN, requires_grad=True)
            reuse_ctx = (
                patch.object(indexer_mod, "reuse_during_recompute", side_effect=lambda fn, *a, **kw: fn(*a, **kw))
                if disable_reuse
                else contextlib.nullcontext()
            )
            with (
                reuse_ctx,
                patch.object(indexer_mod, "_csa2_select_indices", wraps=indexer_mod._csa2_select_indices) as spy,
            ):
                out = wrapped(x)
                out.square().sum().backward()
            assert x.grad is not None and x.grad.norm().item() > 0
            grads = {"input": x.grad.clone()}
            for n, p in block.named_parameters():
                if p.grad is not None:
                    grads[n] = p.grad.clone()
            return _select_counts(spy, full, reindex), out.detach().clone(), grads

        c_pair_r, o_pair_r, g_pair_r = _run_pair(False)
        c_pair_b, o_pair_b, g_pair_b = _run_pair(True)
        assert c_pair_r == (1, 1) and c_pair_b == (2, 2)
        assert torch.equal(o_pair_r, o_pair_b)
        for k in g_pair_b:
            assert torch.equal(g_pair_r[k], g_pair_b[k]), f"pair {k}"

        def _run_domino(disable_reuse: bool):
            torch.manual_seed(31)
            full, reindex = self._build_full_chain()[2:]
            ctxs = [seq_ctx(12), seq_ctx(12)]
            block = _DominoBlock(full, reindex, ctxs)
            wrapped = apply_activation_checkpointing(block)
            xs = [torch.randn(1, 12, HIDDEN, requires_grad=True) for _ in range(2)]
            reuse_ctx = (
                patch.object(indexer_mod, "reuse_during_recompute", side_effect=lambda fn, *a, **kw: fn(*a, **kw))
                if disable_reuse
                else contextlib.nullcontext()
            )
            with (
                reuse_ctx,
                patch.object(indexer_mod, "_csa2_select_indices", wraps=indexer_mod._csa2_select_indices) as spy,
            ):
                outs = wrapped(xs)
                sum(o.square().sum() for o in outs).backward()
            for t in xs:
                assert t.grad is not None and t.grad.norm().item() > 0
            grads: dict[str, torch.Tensor] = {}
            for i, t in enumerate(xs):
                if t.grad is not None:
                    grads[f"in{i}"] = t.grad.clone()
            for n, p in block.named_parameters():
                if p.grad is not None:
                    grads[n] = p.grad.clone()
            return _select_counts(spy, full, reindex), [o.detach().clone() for o in outs], grads

        c_dom_r, o_dom_r, g_dom_r = _run_domino(False)
        c_dom_b, o_dom_b, g_dom_b = _run_domino(True)
        assert c_dom_r == (2, 2) and c_dom_b == (4, 4)
        for a, b in zip(o_dom_r, o_dom_b):
            assert torch.equal(a, b)
        for k in g_dom_b:
            assert torch.equal(g_dom_r[k], g_dom_b[k]), f"domino {k}"
