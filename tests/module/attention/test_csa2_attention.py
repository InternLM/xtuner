# Copyright (c) OpenMMLab. All rights reserved.
"""DeepSeek-V4.1 CSA² attention module: layer modes, shared state and the
compressor."""

import pytest
import torch
from torch.nn import functional as F

from xtuner.v1.data_proto import SequenceContext
from xtuner.v1.float8 import Float8Config, ScalingGranularity
from xtuner.v1.module.attention.csa2.attention import GroupedLinear
from xtuner.v1.module.attention.csa2.config import DEFAULT_ROPE_SCALING, CSA2Config
from xtuner.v1.module.attention.csa2.sparse import sparse_attention
from xtuner.v1.module.rope import RopeParametersConfig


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
    """The tokens of an incomplete last group keep their window and the
    complete groups before them."""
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


def test_a_window_only_layer_after_a_full_layer_reads_no_main_kv():
    # 只看窗口的层排在 Full 层之后时，状态里带着上一层的选择：它没有主 KV 可读，输出要和空状态时一模一样。
    torch.manual_seed(0)
    schedule = CSA2Config(**{**TINY, "compress_ratios": [0, 0, 2, 0, 1, 1]})
    full = schedule.build(hidden_size=HIDDEN, layer_idx=2)
    window = schedule.build(hidden_size=HIDDEN, layer_idx=3)
    x, ctx = torch.randn(1, 12, HIDDEN), seq_ctx(12)
    state = full(x, None, ctx)["csa2_state"]
    assert state.topk_indices is not None
    torch.testing.assert_close(
        window(x, None, ctx, csa2_state=state)["projected_output"],
        window(x, None, ctx)["projected_output"],
        rtol=0,
        atol=0,
    )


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

    # ``from xtuner.v1.ops import sparse_mla`` names the function the package exports; the module
    # itself, which holds the availability check, is taken from ``sys.modules``.
    sparse_mla = importlib.import_module("xtuner.v1.ops.sparse_mla")

    def missing(**kwargs):
        raise RuntimeError("FlashMLA is not installed")

    def build_kernel():
        return CSA2Config(**RELEASED, sparse_attn_backend="flash_mla_cudnn").build(
            hidden_size=RELEASED_HIDDEN, layer_idx=0
        )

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

    sparse_mla = importlib.import_module("xtuner.v1.ops.sparse_mla")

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
        mine["raw_output"][valid], theirs["raw_output"][valid], atol=KERNEL_OUTPUT_ATOL, rtol=KERNEL_OUTPUT_RTOL
    )
    torch.testing.assert_close(
        mine["softmax_lse"][valid], theirs["softmax_lse"][valid], atol=KERNEL_OUTPUT_ATOL, rtol=KERNEL_OUTPUT_RTOL
    )
    projected = relative_l2(mine["projected_output"][valid], theirs["projected_output"][valid])
    assert projected <= KERNEL_MAX_RELATIVE_L2, projected
    assert torch.equal(mine["projected_output"][~valid], torch.zeros_like(mine["projected_output"][~valid]))

    weights = torch.randn_like(theirs["projected_output"])
    (theirs["projected_output"] * weights).sum().backward()
    (mine["projected_output"] * weights).sum().backward()
    parameters = ["wq_a.weight", "wq_b.weight", "wkv.weight", "wo_a.weight", "wo_b.weight", "attn_sink"]
    if layer_idx == 2:
        parameters += ["compressor.wkv.weight", "compressor.wgate.weight"]
    theirs_grads = {"input": theirs_input.grad, **{name: reference.get_parameter(name).grad for name in parameters}}
    mine_grads = {"input": mine_input.grad, **{name: kernel.get_parameter(name).grad for name in parameters}}
    errors = {name: relative_l2(mine_grads[name], theirs_grads[name]) for name in theirs_grads}
    for name, error in errors.items():
        assert error <= KERNEL_GRADIENT_MAX_RELATIVE_L2, (name, error)


# --------------------------------------------------------------------------- activation checkpointing


def _run_checkpointed_csa2_chain(
    seed: int,
    *,
    save_on_cpu: bool = False,
) -> tuple[dict[int, int], torch.Tensor, dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """Run Full(2) -> Reuse(3) -> Full+Cand(4) -> Reindex(5) under
    ``apply_activation_checkpointing``."""
    import contextlib

    from xtuner.v1.model.utils.checkpointing import apply_activation_checkpointing

    torch.manual_seed(seed)
    layers = [build(layer_idx, sliding_window=4) for layer_idx in (2, 3, 4, 5)]
    counts: dict[int, int] = {}
    for layer_idx, layer in zip((2, 3, 4, 5), layers):
        if layer.indexer is not None:
            counts[layer_idx] = 0
            original = layer.indexer.forward

            def _counting(fn, idx):
                def _wrapped(*args, **kwargs):
                    counts[idx] += 1
                    return fn(*args, **kwargs)

                return _wrapped

            layer.indexer.forward = _counting(original, layer_idx)  # type: ignore[method-assign]

    wrapped = [apply_activation_checkpointing(layer) for layer in layers]
    x = torch.randn(1, 12, HIDDEN, requires_grad=True)
    ctx = seq_ctx(12)
    offload_ctx = torch.autograd.graph.save_on_cpu(pin_memory=False) if save_on_cpu else contextlib.nullcontext()
    with offload_ctx:
        hidden = x
        state = None
        states_by_layer: dict[int, object] = {}
        for layer_idx, layer in zip((2, 3, 4, 5), wrapped):
            out = layer(hidden, None, ctx, csa2_state=state)
            hidden = hidden + out["projected_output"]
            state = out["csa2_state"]
            states_by_layer[layer_idx] = state
        loss = hidden.square().sum()
        loss.backward()

    assert x.grad is not None
    grads = {"input": x.grad.clone()}
    for layer_idx, layer in zip((2, 3, 4, 5), layers):
        for name, param in layer.named_parameters():
            if param.grad is not None:
                grads[f"layer{layer_idx}.{name}"] = param.grad.clone()
    final_state = states_by_layer[5]
    state_tensors = {
        "layer4.index_keys": states_by_layer[4].index_keys.detach().clone(),  # type: ignore[attr-defined]
        "layer4.candidates": states_by_layer[4].candidates.detach().clone(),  # type: ignore[attr-defined]
        "layer4.topk_indices": states_by_layer[4].topk_indices.detach().clone(),  # type: ignore[attr-defined]
        "layer5.topk_indices": final_state.topk_indices.detach().clone(),  # type: ignore[attr-defined]
    }
    return counts, hidden.detach().clone(), state_tensors, grads


@pytest.mark.parametrize("save_on_cpu", [False, True])
def test_indexer_reuses_topk_during_activation_checkpoint_recompute(monkeypatch, save_on_cpu):
    """Full + Reuse + Full(candidate_source) + Reindex chain runs each indexer
    once under AC and matches recomputed gradients bit-for-bit."""
    from xtuner.v1.model.utils import checkpointing

    counts_reuse, out_reuse, states_reuse, grads_reuse = _run_checkpointed_csa2_chain(seed=13, save_on_cpu=save_on_cpu)
    assert counts_reuse == {2: 1, 4: 1, 5: 1}

    monkeypatch.setattr(checkpointing, "reuse_during_recompute", lambda fn, *args, **kwargs: fn(*args, **kwargs))
    counts_base, out_base, states_base, grads_base = _run_checkpointed_csa2_chain(seed=13, save_on_cpu=save_on_cpu)
    assert counts_base == {2: 2, 4: 2, 5: 2}

    assert torch.equal(out_reuse, out_base)
    assert set(states_reuse) == set(states_base)
    for key in states_base:
        assert torch.equal(states_reuse[key], states_base[key]), key
    assert set(grads_reuse) == set(grads_base)
    for key in grads_base:
        assert torch.equal(grads_reuse[key], grads_base[key]), key


def test_indexer_recompute_cache_pins_only_topk_indices(monkeypatch):
    """Only integer ``topk_indices`` are saved in the checkpoint frame; neither
    ``index_keys`` nor ``candidates`` are pinned."""
    from xtuner.v1.model.utils.checkpointing import _ActivationCheckpointFrame

    saved_items: list[object] = []
    orig_save = _ActivationCheckpointFrame.save

    def _recording_save(self, function, output):
        saved_items.append(output)
        return orig_save(self, function, output)

    monkeypatch.setattr(_ActivationCheckpointFrame, "save", _recording_save)
    counts, _, _, _ = _run_checkpointed_csa2_chain(seed=19)
    assert counts == {2: 1, 4: 1, 5: 1}
    assert len(saved_items) == 3
    for item in saved_items:
        assert isinstance(item, torch.Tensor)
        assert item.dtype == torch.long
        assert not item.requires_grad


def test_indexer_recompute_reuse_fifo_within_shared_checkpoint_frame(monkeypatch):
    """Multiple indexers inside a single checkpoint frame replay in FIFO order
    with 0-bit identical gradients."""
    from xtuner.v1.model.utils import checkpointing
    from xtuner.v1.model.utils.checkpointing import apply_activation_checkpointing

    class _PairBlock(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.full = build(4, sliding_window=4)
            self.reindex = build(5, sliding_window=4)

        def forward(self, hidden: torch.Tensor, ctx: SequenceContext) -> torch.Tensor:
            out_full = self.full(hidden, None, ctx)
            mid = hidden + out_full["projected_output"]
            out_reindex = self.reindex(mid, None, ctx, csa2_state=out_full["csa2_state"])
            return mid + out_reindex["projected_output"]

    def _run() -> tuple[dict[str, int], torch.Tensor, dict[str, torch.Tensor]]:
        torch.manual_seed(29)
        block = _PairBlock()
        counts = {"full": 0, "reindex": 0}
        for name, sub in (("full", block.full), ("reindex", block.reindex)):
            assert sub.indexer is not None
            orig = sub.indexer.forward

            def _wrap(fn, key):
                def _inner(*args, **kwargs):
                    counts[key] += 1
                    return fn(*args, **kwargs)

                return _inner

            sub.indexer.forward = _wrap(orig, name)  # type: ignore[method-assign]
        wrapped = apply_activation_checkpointing(block)
        x = torch.randn(1, 12, HIDDEN, requires_grad=True)
        out = wrapped(x, seq_ctx(12))
        out.square().sum().backward()
        assert x.grad is not None
        grads = {
            "input": x.grad.clone(),
            **{n: p.grad.clone() for n, p in block.named_parameters() if p.grad is not None},
        }
        return counts, out.detach().clone(), grads

    counts_reuse, out_reuse, grads_reuse = _run()
    assert counts_reuse == {"full": 1, "reindex": 1}

    monkeypatch.setattr(checkpointing, "reuse_during_recompute", lambda fn, *args, **kwargs: fn(*args, **kwargs))
    counts_base, out_base, grads_base = _run()
    assert counts_base == {"full": 2, "reindex": 2}
    assert torch.equal(out_reuse, out_base)
    assert set(grads_reuse) == set(grads_base)
    for key in grads_base:
        assert torch.equal(grads_reuse[key], grads_base[key]), key
