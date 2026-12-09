# Copyright (c) OpenMMLab. All rights reserved.
"""DeepSeek-V4.1 CSA² attention module: layer modes, shared state and the compressor."""

import pytest
import torch
from torch.nn import functional as F

from xtuner.v1.data_proto import SequenceContext
from xtuner.v1.module.attention.csa2.attention import GroupedLinear
from xtuner.v1.module.attention.csa2.config import DEFAULT_ROPE_SCALING, CSA2Config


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
    assert out["projected_output"].shape == (1, 12, HIDDEN)
    state = out["csa2_state"]
    assert state.compressed_kv.shape == (1, 6, 8)
    assert state.index_keys.shape == (1, 6, 8)
    assert state.topk_indices.shape == (1, 12, 2)
    assert state.compression_ratio == 2
    assert state.compressed_kv.requires_grad and state.compressed_kv.grad_fn is not None


def test_reuse_layer_consumes_the_same_main_kv_and_selection():
    torch.manual_seed(0)
    full, reuse = build(2), build(3)
    x = torch.randn(1, 12, HIDDEN)
    ctx = seq_ctx(12)
    shared = full(x, None, ctx)["csa2_state"]
    out = reuse(x, None, ctx, csa2_state=shared)
    assert out["csa2_state"].compressed_kv is shared.compressed_kv
    assert out["csa2_state"].topk_indices is shared.topk_indices
    assert out["csa2_state"].index_keys is shared.index_keys
    assert out["projected_output"].shape == (1, 12, HIDDEN)


def test_new_full_layer_replaces_the_main_kv_and_the_selection():
    torch.manual_seed(0)
    first, second = build(2), build(4)
    x = torch.randn(1, 12, HIDDEN)
    ctx = seq_ctx(12)
    shared = first(x, None, ctx)["csa2_state"]
    replaced = second(x, None, ctx, csa2_state=shared)["csa2_state"]
    assert replaced.compressed_kv is not shared.compressed_kv
    assert replaced.compression_ratio == 1
    assert replaced.compressed_kv.shape == (1, 12, 8)


def test_reuse_layer_without_a_full_layer_fails():
    attention = build(3)
    with pytest.raises(ValueError, match="preceding Full layer"):
        attention(torch.randn(1, 12, HIDDEN), None, seq_ctx(12))


def test_an_incomplete_trailing_group_gets_no_main_kv_slot():
    """The tokens of an incomplete last group keep their window and the complete groups before them."""
    torch.manual_seed(0)
    attention = build(2)
    x = torch.randn(1, 11, HIDDEN)
    out = attention(x, None, seq_ctx(11))
    state = out["csa2_state"]
    assert state.compressed_kv.shape == (1, 5, 8)
    assert state.compressed_valid.tolist() == [[True] * 5]
    assert state.topk_indices.shape == (1, 11, 2)
    assert bool((state.topk_indices[0, 10] >= 0).all())
    # The complete groups are unaffected by the incomplete one.
    shorter = attention(x[:, :10], None, seq_ctx(10))
    torch.testing.assert_close(out["projected_output"][0, :10], shorter["projected_output"][0], rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(state.compressed_kv, shorter["csa2_state"].compressed_kv, rtol=1e-5, atol=1e-6)


def test_padding_queries_return_zeros_and_no_slots():
    torch.manual_seed(0)
    attention = build(2)
    ctx = seq_ctx(12, padding=3)
    out = attention(torch.randn(1, 12, HIDDEN), None, ctx)
    assert torch.equal(out["projected_output"][0, 9:], torch.zeros(3, HIDDEN))
    assert bool((out["csa2_state"].topk_indices[0, 9:] == -1).all())
    assert out["csa2_state"].compressed_valid.tolist() == [[True] * 4 + [False] * 2]


def test_gradient_reaches_the_full_layer_compressor_through_a_reuse_layer():
    torch.manual_seed(0)
    full, reuse = build(2), build(3)
    x = torch.randn(1, 12, HIDDEN, requires_grad=True)
    ctx = seq_ctx(12)
    shared = full(x, None, ctx)["csa2_state"]
    reuse(x, None, ctx, csa2_state=shared)["projected_output"].square().sum().backward()
    assert full.compressor.wkv.weight.grad is not None
    assert float(full.compressor.wkv.weight.grad.abs().sum()) > 0
    assert full.compressor.wgate.weight.grad is not None
    assert float(full.compressor.wgate.weight.grad.abs().sum()) > 0
    assert x.grad is not None


def test_sink_and_output_groups_receive_gradients():
    torch.manual_seed(0)
    attention = build(4, o_groups=2)
    out = attention(torch.randn(1, 12, HIDDEN), None, seq_ctx(12))
    out["projected_output"].sum().backward()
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
    """One attention layer of the released shape on the GPU, stored as FSDP stores it: the
    parameters it would cast in BF16, the pinned ones in FP32."""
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


@pytest.mark.gpu
@needs_gpu
@pytest.mark.parametrize("layer_idx", [0, 2])
def test_kernel_backend_matches_the_torch_backend(layer_idx, monkeypatch):
    """In BF16 on the released shape, the FlashMLA and cuDNN backend against the torch path."""
    from xtuner.v1.ops.sparse_mla import cudnn_dsa

    # The conftest default, deterministic mode, has no backward for a sink.
    monkeypatch.setattr(cudnn_dsa, "XTUNER_DETERMINISTIC", False)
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
        mine["raw_output"][valid], theirs["raw_output"][valid], atol=KERNEL_OUTPUT_ATOL, rtol=KERNEL_OUTPUT_RTOL
    )
    torch.testing.assert_close(
        mine["softmax_lse"][valid], theirs["softmax_lse"][valid], atol=KERNEL_OUTPUT_ATOL, rtol=KERNEL_OUTPUT_RTOL
    )
    projected = relative_l2(mine["projected_output"][valid], theirs["projected_output"][valid])
    assert projected <= KERNEL_MAX_RELATIVE_L2, projected
    assert torch.equal(mine["projected_output"][~valid], torch.zeros_like(mine["projected_output"][~valid]))
    # A Full layer selects the same keys on both sides; a window-only layer has no indexer.
    if layer_idx == 2:
        assert torch.equal(mine["csa2_state"].topk_indices, theirs["csa2_state"].topk_indices)

    weights = torch.randn_like(theirs["projected_output"])
    (theirs["projected_output"] * weights).sum().backward()
    (mine["projected_output"] * weights).sum().backward()
    parameters = ["wq_a.weight", "wq_b.weight", "wkv.weight", "wo_a.weight", "wo_b.weight", "attn_sink"]
    if layer_idx == 2:
        parameters += ["compressor.wkv.weight", "compressor.wgate.weight"]
    theirs_grads = {"input": theirs_input.grad, **{name: reference.get_parameter(name).grad for name in parameters}}
    mine_grads = {"input": mine_input.grad, **{name: kernel.get_parameter(name).grad for name in parameters}}
    errors = {name: relative_l2(mine_grads[name], theirs_grads[name]) for name in theirs_grads}
    print(f"layer {layer_idx}: kernel vs torch, projected output {projected:.3e}, gradients {errors}")
    for name, error in errors.items():
        assert error <= KERNEL_GRADIENT_MAX_RELATIVE_L2, (name, error)
