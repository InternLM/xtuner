# Copyright (c) OpenMMLab. All rights reserved.
"""DeepSeek-V4.1 Engram token map, N-gram hashing and gated memory, against
hand-written loops."""

import pytest
import torch
from tokenizers import Tokenizer, models
from torch.distributed.tensor import DTensor

from transformers import PreTrainedTokenizerFast
from xtuner.v1.model.deepseek_v41.engram import (
    DeepseekV41Engram,
    EngramConfig,
    EngramNgramHash,
    EngramTable,
    _engram_gate,
    compressed_token_map,
    load_token_map,
    shard_row_range,
)
from xtuner.v1.utils import default_init_weights


VOCAB = {"[UNK]": 0, " The": 1, "the": 2, "THE": 3, "é": 4, "E": 5, " ": 6, "x": 7, "\ufffd": 8}


def tiny_engram_config(**overrides):
    values = {
        "layer_ids": [1, 14],
        "num_embeddings": [113, 253],
        "max_ngram_size": 4,
        "vocab_size": 11,
        "n_heads": 2,
        "head_dim": 4,
        "pad_token_id": 2,
        "compressed_vocab_size": 6,
    }
    values.update(overrides)
    return EngramConfig(**values)


def tiny_tokenizer():
    return PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(models.WordLevel(VOCAB, unk_token="[UNK]")), unk_token="[UNK]"
    )


def test_token_map_collapses_case_and_accents():
    token_map, size = compressed_token_map(tiny_tokenizer())
    assert size == 6
    assert token_map[1] == token_map[2] == token_map[3]  # " The" / "the" / "THE"
    assert token_map[4] == token_map[5]  # "é" / "E"
    assert len({token_map[0], token_map[1], token_map[4], token_map[6], token_map[7], token_map[8]}) == 6


def test_config_without_a_token_source_is_rejected():
    with pytest.raises(ValueError, match="tokenizer path"):
        load_token_map(tiny_engram_config())


def test_mismatched_compressed_vocabulary_is_rejected():
    token_map, _ = compressed_token_map(tiny_tokenizer())
    with pytest.raises(ValueError, match="vocabulary mismatch"):
        EngramNgramHash(tiny_engram_config(compressed_vocab_size=5), token_map)
    assert EngramNgramHash(tiny_engram_config(compressed_vocab_size=6), token_map).pad_id == token_map[2]


def _hash_loop(hash_module, input_ids, token_mask, sequence_ids):
    """The hash formula written as plain loops over Python ints."""
    token_map = hash_module.token_map.tolist()
    primes = hash_module.primes.tolist()
    offsets = hash_module.offsets.tolist()
    multipliers = hash_module.multipliers.tolist()
    pad_id = token_map[2]
    batch, sequence = input_ids.shape
    heads, sizes = hash_module.n_heads, hash_module.max_ngram_size
    out = torch.zeros(batch, sequence, len(primes), (sizes - 1) * heads, dtype=torch.long)
    for b in range(batch):
        for position in range(sequence):
            for layer in range(len(primes)):
                for shift in range(1, sizes):
                    rolling = 0
                    # Once a token of the N-gram cannot be looked through, every token further
                    # back in the same N-gram is replaced by the pad token as well.
                    blocked = sequence_ids is not None and sequence_ids[b, position] == 0
                    for back in range(shift + 1):
                        source = position - back
                        reachable = source >= 0 and bool(token_mask[b, source])
                        if reachable and sequence_ids is not None:
                            reachable = sequence_ids[b, source] == sequence_ids[b, position]
                        blocked = blocked or not reachable
                        token = token_map[input_ids[b, source].item()] if source >= 0 else 0
                        rolling ^= (pad_id if blocked else token) * multipliers[layer][back]
                    head = (shift - 1) * heads
                    for h in range(heads):
                        out[b, position, layer, head + h] = (
                            rolling % primes[layer][head + h] + offsets[layer][head + h]
                        )
    return out


@pytest.mark.parametrize("with_documents", [False, True])
def test_hash_matches_a_loop_over_the_formula(with_documents):
    torch.manual_seed(0)
    hash_module = EngramNgramHash(tiny_engram_config(), compressed_token_map(tiny_tokenizer())[0])
    assert hash_module.token_map.device.type == "cpu"
    input_ids = torch.tensor([[1, 7, 2, 0, 8, 6, 3, 4, 5, 7, 1, 2]])
    token_mask = torch.ones(1, 12, dtype=torch.bool)
    token_mask[0, 4] = False  # an image or padding token in the middle
    sequence_ids = torch.tensor([[1, 1, 1, 1, 0, 2, 2, 2, 2, 2, 2, 2]]) if with_documents else None
    hashed = hash_module(input_ids, token_mask=token_mask, sequence_ids=sequence_ids)
    assert hashed.shape == (1, 12, 2, 6)  # [batch, sequence, engram_layers, hash_heads]
    assert torch.equal(hashed, _hash_loop(hash_module, input_ids, token_mask, sequence_ids))
    if with_documents:
        # The first token of the second document cannot look back into the padding/document before
        # it: its 2-gram hash is the one of the same token standing alone at a sequence start.
        alone = hash_module(torch.tensor([[6, 7]]), sequence_ids=torch.ones(1, 2, dtype=torch.long))
        assert torch.equal(hashed[0, 5, :, :2], alone[0, 0, :, :2])


def test_a_masked_out_position_may_carry_an_id_outside_the_table():
    torch.manual_seed(0)
    hash_module = EngramNgramHash(tiny_engram_config(), compressed_token_map(tiny_tokenizer())[0])
    input_ids = torch.tensor([[1, 7, 2, 0, 8, 6, 3, 4, 5, 7, 1, 2]])
    token_mask = torch.ones(1, 12, dtype=torch.bool)
    token_mask[0, 4] = False
    outside = input_ids.clone()
    outside[0, 4] = hash_module.token_map.shape[0] + 5  # anything may sit behind a mask
    hashed = hash_module(outside, token_mask=token_mask)
    assert torch.equal(hashed, _hash_loop(hash_module, input_ids, token_mask, None))


def test_hash_uses_every_hashed_row_as_a_valid_table_row():
    hash_module = EngramNgramHash(tiny_engram_config(), compressed_token_map(tiny_tokenizer())[0])
    input_ids = torch.randint(0, 9, (2, 64))
    hashed = hash_module(input_ids)
    assert int(hashed.min()) >= 0
    assert int(hashed[..., 0, :].max()) < 113 and int(hashed[..., 1, :].max()) < 253


def test_the_buffers_follow_the_input_when_they_were_left_behind():
    # 在 meta 设备上建出来、没跟着参数搬走的哈希表：第一次前向把 buffer 挪到输入所在的设备。
    hash_module = EngramNgramHash(tiny_engram_config(), compressed_token_map(tiny_tokenizer())[0])
    assert all(buffer.device.type == "cpu" for buffer in hash_module.buffers())
    hashed = hash_module(torch.tensor([[1, 7, 2, 0]], device="meta"))
    assert hashed.shape == (1, 4, 2, 6)
    assert {buffer.device.type for buffer in hash_module.buffers()} == {"meta"}


def test_table_lookup_is_a_dense_embedding():
    torch.manual_seed(0)
    table = EngramTable(7, 3)
    with torch.no_grad():
        table.weight.copy_(torch.randn(7, 3))
    rows = torch.tensor([[5, 0, 6]])
    assert torch.equal(table(rows), table.weight[rows])


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_a_whole_table_hands_out_rows_in_the_dtype_of_the_activations(dtype):
    """A table that is trained is stored in its master dtype; the rows leave in
    the forward dtype."""
    torch.manual_seed(0)
    table = EngramTable(7, 3)
    with torch.no_grad():
        table.weight.copy_(torch.randn(7, 3))
    rows = torch.tensor([[5, 0, 6]])
    looked_up = table(rows, dtype=dtype)
    assert looked_up.dtype == dtype
    assert torch.equal(looked_up, table.weight[rows].to(dtype))


def test_row_ranges_are_the_chunks_torch_chunk_takes():
    """The rows a rank owns are the chunk ``Shard(0)`` gives it: the
    initialization and the checkpoint code of XTuner cut a table with that
    layout."""
    for num_embeddings in range(1, 40):
        for world_size in range(1, 9):
            chunks = torch.chunk(torch.arange(num_embeddings), world_size)
            if len(chunks) < world_size:  # `torch.chunk` leaves a rank without a chunk
                with pytest.raises(ValueError, match="cannot give a row"):
                    shard_row_range(0, num_embeddings, world_size)
                continue
            expected = [(int(chunk[0]), int(chunk[-1]) + 1) for chunk in chunks]
            actual = [shard_row_range(rank, num_embeddings, world_size) for rank in range(world_size)]
            assert actual == expected, (num_embeddings, world_size)


def test_row_ranges_reject_a_rank_outside_the_group():
    with pytest.raises(ValueError, match="outside a group"):
        shard_row_range(3, 10, 3)


def test_the_released_tables_split_over_eight_ranks():
    """The first table of the release divides by eight; the second leaves the
    last rank with six rows fewer than the others."""
    first = [shard_row_range(rank, 384_006_168, 8) for rank in range(8)]
    second = [shard_row_range(rank, 384_016_682, 8) for rank in range(8)]
    assert [end - start for start, end in first] == [48_000_771] * 8
    assert [end - start for start, end in second] == [48_002_086] * 7 + [48_002_080]
    for ranges in (first, second):
        assert ranges[0][0] == 0 and ranges[-1][1] in (384_006_168, 384_016_682)
        assert all(before[1] == after[0] for before, after in zip(ranges, ranges[1:]))


def test_gate_matches_the_loop_formula():
    torch.manual_seed(0)
    hidden_states = torch.randn(1, 6, 2, 8).bfloat16()
    key = torch.randn(1, 6, 16)
    value = torch.randn(1, 6, 8)
    q_weight, k_weight = torch.rand(2, 8) + 0.5, torch.rand(2, 8) + 0.5
    token_mask = torch.ones(1, 6, dtype=torch.bool)
    token_mask[0, 3] = False
    out = _engram_gate(hidden_states, key, value, q_weight, k_weight, 1e-20, token_mask)
    assert out.shape == hidden_states.shape and out.dtype == torch.bfloat16
    expected = torch.zeros(1, 6, 2, 8)
    for stream in range(2):
        stream_hidden = hidden_states[0, :, stream].float()
        stream_key = key[0, :, stream * 8 : (stream + 1) * 8].float()
        rstd = torch.rsqrt(stream_hidden.square().mean(-1) + 1e-20) * torch.rsqrt(stream_key.square().mean(-1) + 1e-20)
        dot = (stream_hidden * q_weight[stream] * k_weight[stream] * stream_key).sum(-1) * rstd * 8**-0.5
        gate = torch.sigmoid(torch.copysign(dot.abs().clamp_min(1e-6).sqrt(), dot))
        gate = gate.masked_fill(~token_mask[0], 0.0)
        expected[0, :, stream] = stream_hidden + gate[:, None] * value[0].float()
    # The output is BF16: compare within one unit in the last place.
    torch.testing.assert_close(out.float(), expected, rtol=2**-7, atol=1e-6)
    # A masked position keeps its streams unchanged.
    torch.testing.assert_close(out[0, 3].float(), hidden_states[0, 3].float(), rtol=0, atol=0)


def test_module_splits_the_projection_into_per_stream_keys_and_one_value():
    torch.manual_seed(0)
    module = DeepseekV41Engram(8, 2, layer_idx=1, config=tiny_engram_config(), rms_norm_eps=1e-20)
    module.init_weights()
    default_init_weights(module)  # the table and the projection, as the model initializes them
    assert module.layer_hash_index == 0 and module.hash_heads == 6
    assert module.embed.weight.shape == (113, 4)
    assert module.wkv.weight.shape == (8 * 3, 6 * 4)
    assert torch.equal(module.q_weight, torch.ones(2, 8)) and torch.equal(module.k_weight, torch.ones(2, 8))
    hashes = torch.randint(0, 113, (1, 5, 6))
    out = module(torch.randn(1, 5, 2, 8), hashes)
    assert out.shape == (1, 5, 2, 8)
    out.sum().backward()
    for name, parameter in module.named_parameters():
        assert parameter.grad is not None and bool(torch.isfinite(parameter.grad).all()), name


def test_a_split_table_initializes_its_rows_without_gathering_them(tmp_path, monkeypatch: pytest.MonkeyPatch):
    # 通用初始化会先把 DTensor 参数的完整逻辑形状物化出来再填：在最大的发布表上是每卡
    # 732 GiB。表自己按块填本卡的行，不物化整张表；填出来的行和整表初始化留下的逐个相同。
    import torch.distributed as dist
    from torch.distributed.device_mesh import init_device_mesh

    from xtuner.v1.model.deepseek_v41 import engram_table

    # 块比表小：这张表跨四块，最后一块不满。
    monkeypatch.setattr(engram_table, "_ROWS_PER_BLOCK", 16, raising=False)
    torch.manual_seed(11)
    whole = EngramTable(64, 4, initializer_range=0.5)
    whole.init_weights()

    dist.init_process_group("gloo", init_method=f"file://{tmp_path / 'store'}", rank=0, world_size=1)
    try:
        table = EngramTable(64, 4, initializer_range=0.5)
        table.apply_routing_policy("direct_all2all", world_mesh=init_device_mesh("cpu", (1,), mesh_dim_names=("ep",)))
        assert table.is_sharded

        def gathered_anyway(self, *args, **kwargs):
            raise AssertionError("initializing the table gathered the full logical tensor")

        monkeypatch.setattr(DTensor, "full_tensor", gathered_anyway)
        # 遍历的根模块不走自己的 init_weights（那是给整模型留的），把表挂在父模块下走真实路径。
        parent = torch.nn.Sequential(table)
        assert isinstance(table.weight, DTensor)
        before = table.weight.to_local().clone()
        torch.manual_seed(11)
        default_init_weights(parent)
        rows = table.weight.to_local()
        assert rows.shape == (64, 4)
        assert not torch.equal(rows, before)  # 填过，不是留下的未初始化字节
        assert torch.equal(rows, whole.weight)
    finally:
        dist.destroy_process_group()


def test_a_table_split_again_keeps_its_rows_and_a_failed_split_leaves_no_trace(tmp_path):
    # 已经按行切过的表再切一次，会拿全局的 [start:end] 去切本卡已有的那一段，表就坏了。切到一半失败
    # 也不该留下"已切分"的标记，否则重试会静默跳过剩下的表。
    import torch.distributed as dist
    from torch.distributed.device_mesh import init_device_mesh

    dist.init_process_group("gloo", init_method=f"file://{tmp_path / 'store'}", rank=0, world_size=1)
    try:
        table = EngramTable(64, 4, initializer_range=0.5)
        table.init_weights()  # finite rows to compare: the table is uninitialized memory before
        with pytest.raises(ValueError, match="one-dimensional"):
            table.apply_routing_policy(
                "direct_all2all", world_mesh=init_device_mesh("cpu", (1, 1), mesh_dim_names=("dp", "ep"))
            )
        assert not table.split_by_rows and table.rows_per_rank == 64

        mesh = init_device_mesh("cpu", (1,), mesh_dim_names=("ep",))
        table.apply_routing_policy("direct_all2all", world_mesh=mesh)
        assert isinstance(table.weight, DTensor)
        rows, rows_ptr = table.weight.to_local(), table.weight.to_local().data_ptr()
        table.apply_routing_policy("direct_all2all", world_mesh=mesh)
        # The same storage, not a copy: nothing was cut again.
        assert table.weight.to_local().data_ptr() == rows_ptr and torch.equal(table.weight.to_local(), rows)
        assert table.split_by_rows
    finally:
        dist.destroy_process_group()


def test_engram_config_resolve_policy_splits_small_and_giant_tables():
    # 验证 EngramConfig.resolve_policy 对单卡、小集群、小表（<=2GiB owner 分片）与巨表（>2GiB）的自适应选路及非法组校验。
    dsv41_giant = tiny_engram_config(
        layer_ids=[1, 14],
        num_embeddings=[384_006_168, 384_016_682],
        head_dim=256,
    )
    qwen_small = tiny_engram_config(
        layer_ids=[1],
        num_embeddings=[24_000_000],
        head_dim=256,
    )
    assert dsv41_giant.auto_fsdp_max_owner_bytes == 2 * 1024**3
    assert dsv41_giant.grad_accum_dtype == "fp32"
    assert dsv41_giant.resolve_policy(world_size=1) == "replicated"
    assert dsv41_giant.resolve_policy(world_size=8) == "direct_all2all"
    assert dsv41_giant.resolve_policy(world_size=16) == "direct_all2all"
    assert dsv41_giant.resolve_policy(world_size=24, param_dtype=torch.bfloat16) == "hierarchical_all2all"
    assert dsv41_giant.resolve_policy(world_size=256, param_dtype=torch.bfloat16) == "hierarchical_all2all"
    assert qwen_small.resolve_policy(world_size=256, param_dtype=torch.bfloat16) == "intra_group_fsdp"
    assert qwen_small.resolve_policy(world_size=20) == "direct_all2all"  # 20 % 8 != 0
    assert tiny_engram_config(intra_group_size=1).resolve_policy(world_size=32) == "direct_all2all"
    assert (
        tiny_engram_config(
            layer_ids=[1], num_embeddings=[384_006_168], head_dim=256, intra_group_size=1
        ).resolve_policy(world_size=32)
        == "direct_all2all"
    )

    with pytest.raises(ValueError, match="intra_group_size"):
        tiny_engram_config(routing_policy="hierarchical_all2all", intra_group_size=8).resolve_policy(world_size=8)
    with pytest.raises(ValueError, match="intra_group_size"):
        tiny_engram_config(routing_policy="intra_group_fsdp", intra_group_size=3).resolve_policy(world_size=8)
    assert (
        tiny_engram_config(routing_policy="intra_group_fsdp", intra_group_size=2).resolve_policy(world_size=4)
        == "intra_group_fsdp"
    )
    assert tiny_engram_config(routing_policy="replicated").resolve_policy(world_size=64) == "replicated"


def test_engram_module_accepts_precomputed_embeddings():
    # 验证 DeepseekV41Engram 传入 precomputed_embeddings 时跳过 self.embed 且输出/梯度与直接查表一致。
    torch.manual_seed(0)
    module = DeepseekV41Engram(8, 2, layer_idx=1, config=tiny_engram_config(), rms_norm_eps=1e-20)
    module.init_weights()
    default_init_weights(module)
    hidden = torch.randn(1, 5, 2, 8)
    hashes = torch.randint(0, 113, (1, 5, 6))
    expected = module(hidden, hashes)
    module.embed.reset_diagnostics()
    precomputed = module.embed(hashes, dtype=hidden.dtype)
    assert module.embed.lookup_count == 1
    actual = module(hidden, hashes, precomputed_embeddings=precomputed)
    assert module.embed.lookup_count == 1  # 未再次触发查表
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    with pytest.raises(ValueError, match="precomputed_embeddings"):
        module(hidden, hashes, precomputed_embeddings=precomputed[..., :2])


class TestEngramMuonRouting:
    """Engram 与 XTuner MuonConfig 的参数分组、分块声明和真实单步更新契约。"""

    def test_muon_config_routes_and_steps_engram_parameters(self, tmp_path):
        # 表和两路增益进 AdamW，wkv 进 Muon 并按流拆成 (hidden_size,) * (hc_mult + 1) 块做正交化；
        # 在 DTensor 参数上跑通真实的 MuonConfig.build 与 optimizer.step()。
        from types import SimpleNamespace

        from torch.distributed.device_mesh import init_device_mesh
        from torch.distributed.tensor import DTensor, Replicate, Shard

        from xtuner.v1.config.optim import MuonConfig

        class _ModelShell(torch.nn.Module):
            def __init__(self, module):
                super().__init__()
                self.engram = module
                self.config = SimpleNamespace(n_routed_experts=1)

            def trainable_parameters(self):
                return list(self.named_parameters())

        import torch.distributed as dist

        dist.init_process_group("gloo", init_method=f"file://{tmp_path / 'store'}", rank=0, world_size=1)
        try:
            module = DeepseekV41Engram(8, 2, layer_idx=1, config=tiny_engram_config(head_dim=8), rms_norm_eps=1e-20)
            module.init_weights()
            module.embed.init_weights()
            mesh = init_device_mesh("cpu", (1,), mesh_dim_names=("fsdp",))
            module.wkv.weight = torch.nn.Parameter(
                DTensor.from_local(
                    module.wkv.weight.detach(), device_mesh=mesh, placements=(Shard(0),), run_check=False
                )
            )
            module.embed.weight = torch.nn.Parameter(
                DTensor.from_local(
                    module.embed.weight.detach(), device_mesh=mesh, placements=(Replicate(),), run_check=False
                ),
                requires_grad=True,
            )
            for name in ("q_weight", "k_weight"):
                param = getattr(module, name)
                setattr(
                    module,
                    name,
                    torch.nn.Parameter(
                        DTensor.from_local(
                            param.detach(), device_mesh=mesh, placements=(Replicate(),), run_check=False
                        ),
                        requires_grad=True,
                    ),
                )
            model = _ModelShell(module)
            optimizer = MuonConfig(lr=0.01).build(model)

            muon_params = [
                p for group in optimizer.param_groups if group["algorithm"] == "muon" for p in group["params"]
            ]
            adamw_params = [
                p for group in optimizer.param_groups if group["algorithm"] == "adamw" for p in group["params"]
            ]
            assert set(muon_params) == {module.wkv.weight}
            assert set(adamw_params) == {module.embed.weight, module.q_weight, module.k_weight}
            assert set(module.get_muon_excluded_params()) == {module.embed.weight, module.q_weight, module.k_weight}
            assert module.get_muon_split_sizes() == {module.wkv.weight: (8, 8, 8)}

            before = {}
            for name, param in module.named_parameters():
                assert isinstance(param, DTensor)
                before[name] = param.to_local().clone()
            out = module(torch.randn(1, 5, 2, 8), torch.randint(0, 113, (1, 5, 6)))
            out.square().sum().backward()
            optimizer.step()
            for name, param in module.named_parameters():
                assert isinstance(param, DTensor)
                local = param.to_local()
                assert bool(torch.isfinite(local).all()), name
                assert not torch.equal(local, before[name]), f"{name} was not updated by its optimizer group"
        finally:
            dist.destroy_process_group()
