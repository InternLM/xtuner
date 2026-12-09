# Copyright (c) OpenMMLab. All rights reserved.
"""DeepSeek-V4.1 single-pass mHC coefficients, collapse and write-back, against
hand-written formulas."""

import torch

from xtuner.v1.module.decoder_layer.deepseek_v41.hc import (
    SinglePassHCConfig,
    hc_coefficients,
    hc_collapse,
    sinkhorn_normalize,
)
from xtuner.v1.module.decoder_layer.mhc import hc_post


def _params(streams, hc_mult, seed=0):
    torch.manual_seed(seed)
    hidden = streams.shape[-1]
    generator = torch.Generator().manual_seed(seed)
    fn = torch.randn((2 + hc_mult) * hc_mult, hc_mult * hidden, generator=generator) * 0.1
    base = torch.randn((2 + hc_mult) * hc_mult, generator=generator) * 0.1
    scale = torch.rand(3, generator=generator) + 0.5
    return fn, base, scale


def _sinkhorn_naive(logits, iters, eps):
    value = torch.softmax(logits, dim=-1) + eps
    value = value / (value.sum(dim=-2, keepdim=True) + eps)
    for _ in range(iters - 1):
        value = value / (value.sum(dim=-1, keepdim=True) + eps)
        value = value / (value.sum(dim=-2, keepdim=True) + eps)
    return value


def test_coefficients_match_the_projection_then_rms_formula():
    torch.manual_seed(0)
    streams = torch.randn(1, 7, 4, 16)
    fn, base, scale = _params(streams, 4, seed=1)
    mix = hc_coefficients(streams, fn, base, scale, hc_mult=4, norm_eps=1e-20, iters=20, eps=1e-6)
    flat = streams.flatten(2)
    logits = base + (flat @ fn.T) * torch.rsqrt(flat.square().mean(-1, keepdim=True) + 1e-20) * torch.cat(
        [scale[0].expand(4), scale[1].expand(4), scale[2].expand(16)]
    )
    assert mix.pre.dtype == mix.post.dtype == mix.comb.dtype == torch.float32
    assert mix.pre.shape == (1, 7, 4) and mix.post.shape == (1, 7, 4) and mix.comb.shape == (1, 7, 4, 4)
    torch.testing.assert_close(mix.pre, torch.sigmoid(logits[..., :4]) + 1e-6, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(mix.post, 2 * torch.sigmoid(logits[..., 4:8]), rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(
        mix.comb, _sinkhorn_naive(logits[..., 8:].unflatten(-1, (4, 4)), 20, 1e-6), rtol=1e-5, atol=1e-6
    )


BF16_RTOL = 2**-7  # outputs are rounded to BF16: allow one unit in the last place


def _doubly_stochastic_deviation(comb: torch.Tensor) -> float:
    return float((comb.sum(dim=-1) - 1).abs().max()) + float((comb.sum(dim=-2) - 1).abs().max())


def test_each_sinkhorn_round_ends_with_normalized_columns():
    torch.manual_seed(0)
    logits = torch.randn(1, 9, 4, 4) * 3
    comb = sinkhorn_normalize(logits, iters=20, eps=1e-6)
    # The last step of every round is the column normalization.
    torch.testing.assert_close(comb.sum(dim=-2), torch.ones(1, 9, 4), rtol=0, atol=1e-5)


def test_more_sinkhorn_rounds_bring_the_matrix_closer_to_doubly_stochastic():
    # Twenty rounds are the model's fixed schedule. They do not make an arbitrary logits matrix
    # exactly doubly stochastic: with peaked logits (near-permutation softmax rows) the row sums
    # are still visibly off. More rounds move closer, which is what the schedule relies on.
    torch.manual_seed(0)
    logits = torch.randn(1, 9, 4, 4) * 3
    deviation = {
        iters: _doubly_stochastic_deviation(sinkhorn_normalize(logits, iters=iters, eps=1e-6)) for iters in (2, 5, 20)
    }
    assert deviation[20] < deviation[5] < deviation[2], deviation
    print(f"row/column sum deviation after 2/5/20 rounds: {deviation}")


def test_sinkhorn_first_round_is_row_softmax_then_column_normalization():
    torch.manual_seed(0)
    logits = torch.randn(2, 3, 3)
    once = sinkhorn_normalize(logits, iters=1, eps=1e-6)
    expected = torch.softmax(logits, dim=-1) + 1e-6
    expected = expected / (expected.sum(dim=-2, keepdim=True) + 1e-6)
    torch.testing.assert_close(once, expected, rtol=1e-6, atol=0)


def test_collapse_is_the_pre_weighted_sum_of_the_streams():
    torch.manual_seed(0)
    streams = torch.randn(1, 5, 4, 16).bfloat16()
    pre = torch.rand(1, 5, 4)
    collapsed = hc_collapse(streams, pre)
    assert collapsed.shape == (1, 5, 16) and collapsed.dtype == torch.bfloat16
    expected = torch.zeros(1, 5, 16)
    for stream in range(4):
        expected += pre[..., stream, None] * streams[..., stream, :].float()
    torch.testing.assert_close(collapsed.float(), expected, rtol=BF16_RTOL, atol=1e-6)


def test_write_back_matches_the_loop_formula():
    torch.manual_seed(0)
    streams = torch.randn(1, 5, 4, 16).bfloat16()
    output = torch.randn(1, 5, 16).bfloat16()
    post, comb = torch.rand(1, 5, 4) * 2, torch.rand(1, 5, 4, 4)
    written = hc_post(output, streams, post, comb)
    assert written.shape == streams.shape and written.dtype == torch.bfloat16
    expected = torch.zeros(1, 5, 4, 16)
    for stream in range(4):
        expected[..., stream, :] = post[..., stream, None] * output.float()
        for source in range(4):
            expected[..., stream, :] += comb[..., source, stream, None] * streams[..., source, :].float()
    torch.testing.assert_close(written.float(), expected, rtol=BF16_RTOL, atol=1e-6)


def test_one_hot_pre_selects_a_single_stream():
    streams = torch.randn(1, 3, 4, 16)
    pre = torch.zeros(1, 3, 4)
    pre[..., 2] = 1.0
    assert torch.equal(hc_collapse(streams, pre), streams[..., 2, :])


def test_blocked_projection_is_the_plain_math_and_wires_through_the_builder():
    """With a projection block size the GEMMs have a fixed row count, so the
    coefficients do not depend on how many token rows a GPU holds; the values
    stay the plain formula's."""
    torch.manual_seed(0)
    streams = torch.randn(1, 131, 4, 16)  # 131 rows: not a multiple of the block, the last one is padded
    fn, base, scale = _params(streams, 4, seed=1)
    plain = hc_coefficients(streams, fn, base, scale, hc_mult=4, norm_eps=1e-20, iters=20, eps=1e-6)
    blocked = hc_coefficients(
        streams, fn, base, scale, hc_mult=4, norm_eps=1e-20, iters=20, eps=1e-6, projection_block_size=64
    )
    for name in ("pre", "post", "comb"):
        torch.testing.assert_close(getattr(blocked, name), getattr(plain, name), rtol=2e-5, atol=2e-5)
    # Rows in the middle of the row come out the same whether the row is projected whole or in
    # stretches: that is what sequence parallelism needs from it.
    middle = streams[:, 40:100]
    stretch = hc_coefficients(
        middle, fn, base, scale, hc_mult=4, norm_eps=1e-20, iters=20, eps=1e-6, projection_block_size=64
    )
    torch.testing.assert_close(stretch.pre, blocked.pre[:, 40:100], rtol=0, atol=0)
    torch.testing.assert_close(stretch.comb, blocked.comb[:, 40:100], rtol=0, atol=0)
    # Off by default: the released model's arithmetic is the plain projection.
    assert hc_coefficients.__kwdefaults__ == {"projection_block_size": 0}
    assert SinglePassHCConfig().projection_block_size == 0
