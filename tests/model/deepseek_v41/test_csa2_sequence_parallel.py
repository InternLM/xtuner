# Copyright (c) OpenMMLab. All rights reserved.
"""The stretch of the aligned row a sequence-parallel rank runs on, and
gathering the stretches."""

import subprocess
import sys
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh

from xtuner.v1.data_proto import SequenceContext
from xtuner.v1.model.deepseek_v41.csa2.sequence import aligned_row_maps, shard_aligned_row
from xtuner.v1.model.deepseek_v41.csa2.sequence_parallel import all_gather_stretch


def row(lengths, padding=0):
    """One packed row of documents of the given lengths, right-padded with
    ``padding`` tokens."""
    ids = torch.arange(sum(lengths) + padding).view(1, -1)
    segments = [*lengths[:-1], lengths[-1] + padding] if padding else [*lengths]
    cu_seq_lens = torch.tensor([0, *torch.cumsum(torch.tensor(segments), 0).tolist()], dtype=torch.int32)
    return SequenceContext(
        input_ids=ids,
        cu_seq_lens_q=cu_seq_lens,
        cu_seq_lens_k=cu_seq_lens,
        cu_seq_lens_q_cpu=cu_seq_lens,
        max_length_q=max(segments),
        max_length_k=max(segments),
        num_padding=padding,
        device="cpu",
    )


def test_the_maps_keep_the_row_width_without_mapping_padding_to_tokens():
    # 补齐的槽位没有调用方位置，序列并行和单卡的有效 token 位置相同。
    context = row([3, 5], padding=3)
    maps = aligned_row_maps(context.cu_seq_lens_q_cpu, 11, 8, 2, torch.device("cpu"))
    assert maps.source.tolist() == [[0, 1, 2, -1, 3, 4, 5, 6, 7, -1, -1, -1]]
    assert maps.target.tolist() == [[0, 1, 2, 4, 5, 6, 7, 8, -1, -1, -1]]
    assert maps.cu_seq_lens.tolist() == [0, 4, 12]
    assert maps.offsets == (0, 4, 12) and maps.length == 12
    assert maps.documents == ((0, 0, 3), (3, 4, 5))


def _check_stretches(rank, world_size, store, output):
    """One process: its stretch of a few rows, and a gather with its gradient."""
    # A rank that fails leaves the others waiting in a collective: they give up after the timeout.
    dist.init_process_group(
        "gloo", init_method=f"file://{store}", rank=rank, world_size=world_size, timeout=timedelta(seconds=180)
    )
    try:
        mesh = init_device_mesh("cpu", (world_size,), mesh_dim_names=("sp",))
        weight_sum = sum(other + 1 for other in range(world_size))

        # Splitting leaves the context as it was: a second split gives the same shards. (The base
        # ``split`` used to write the shard's positions back into the context it split.)
        whole = row([3, 5], padding=3)
        positions = whole.position_ids.clone()
        first, second = whole.split(mesh), whole.split(mesh)
        assert torch.equal(whole.position_ids, positions) and whole.position_ids.shape == positions.shape
        assert torch.equal(first.input_ids, second.input_ids) and torch.equal(first.position_ids, second.position_ids)
        # Nor does it remember the mesh: it is still a whole row, whose raw ids are its own and which
        # ``cat`` takes back.
        assert whole.sequence_parallel_mesh is None and first.sequence_parallel_mesh is mesh
        assert whole.raw_input_ids is whole.input_ids
        whole = row([3, 5])
        whole.split(mesh)
        assert torch.equal(SequenceContext.cat([whole]).input_ids, whole.input_ids)
        # A row without input_ids has its inputs_embeds cut along the sequence; the row itself stays as it was.
        embeds = row([4]).copy(input_ids=None, inputs_embeds=torch.arange(12, dtype=torch.float32).view(1, 4, 3))
        shard = embeds.split(mesh)
        assert embeds.sequence_parallel_mesh is None and embeds.inputs_embeds.shape == (1, 4, 3)
        assert shard.sequence_parallel_mesh is mesh and shard.sp_rank == rank
        local_len = (4 + world_size - 1) // world_size
        padded_embeds = torch.nn.functional.pad(embeds.inputs_embeds, (0, 0, 0, local_len * world_size - 4))
        assert torch.equal(shard.inputs_embeds[0], padded_embeds[0, rank * local_len : (rank + 1) * local_len])
        # The second row's padding crosses into a shard that holds nothing else on four ranks; the
        # row's padding count is still the whole row's. The two short rows pin the extreme: with
        # two real tokens in twelve, a rank's whole shard is row padding — the split still hands it
        # its tokens (appended ones included), the stretch is never empty, and every index of
        # gather and restore stays inside it.
        for lengths, padding, alignment in (
            ([3, 5], 0, 2),
            ([5, 2, 7], 3, 2),
            ([4, 8], 0, 2),
            ([6, 1], 0, 4),
            ([5], 4, 2),
            ([2], 10, 2),
            ([1], 11, 2),
            ([1], 10, 4),
            ([1, 1, 1, 1, 1, 1], 2, 4),
            ([9], 15, 2),
        ):
            context = row(lengths, padding).split(mesh)
            shard = shard_aligned_row(context, alignment, mesh)
            maps = shard.maps
            assert (
                maps.length
                == aligned_row_maps(
                    context.cu_seq_lens_q_cpu,
                    context.raw_input_ids.shape[-1],
                    sum(lengths),
                    alignment,
                    torch.device("cpu"),
                    minimum_tail=shard.num_padding // context.input_ids.shape[-1],
                ).length
            )
            assert shard.num_padding == context.raw_input_ids.shape[-1] - sum(lengths)

            # The stretches partition the aligned row, and each is as long as the tokens of its shard
            # plus the padding inserted inside it.
            lengths_all = [torch.tensor(0) for _ in range(world_size)]
            dist.all_gather(lengths_all, torch.tensor(shard.length))
            assert sum(int(length) for length in lengths_all) == maps.length
            assert shard.length > 0 and shard.length == int(context.mask.sum()) + int(shard.inserted.sum())
            assert maps.target[0, sum(lengths) :].eq(-1).all()
            assert maps.length % alignment == 0

            # What the rank gathers from its shard is the aligned row over its stretch.
            source = maps.source[0]
            aligned_ids = torch.where(source >= 0, context.raw_input_ids[0, source.clamp_min(0)], 0)
            assert torch.equal(
                shard.gather(context.input_ids)[0], aligned_ids[shard.start : shard.start + shard.length]
            )
            assert torch.equal(
                shard.restore_tokens(aligned_ids[shard.start : shard.start + shard.length]),
                context.input_ids[0].masked_fill(~context.mask[0], 0),
            )
            # The split appends tokens with position 0; before them lie the row's own positions.
            full = row(lengths, padding)
            appended = context.raw_input_ids.shape[-1] - full.input_ids.shape[-1]
            full_positions = torch.nn.functional.pad(full.position_ids, (0, appended), value=0)
            aligned_positions = torch.where(source >= 0, full_positions[0, source.clamp_min(0)], 0)
            assert torch.equal(
                shard.gather(context.position_ids), aligned_positions[None, shard.start : shard.start + shard.length]
            )
            assert torch.equal(all_gather_stretch(shard.gather(context.position_ids), shard)[0], aligned_positions)

            # A gather returns the whole row, and the gradient of every rank reaches the owner of a token.
            value = (
                (shard.start + torch.arange(shard.length, dtype=torch.float32))
                .view(1, -1, 1)
                .expand(1, -1, 3)
                .clone()
                .requires_grad_()
            )
            gathered = all_gather_stretch(value, shard)
            expected = torch.arange(maps.length, dtype=torch.float32).view(1, -1, 1).expand(1, -1, 3)
            assert torch.equal(gathered, expected)
            expected_value_grad = weight_sum * torch.arange(
                shard.start, shard.start + shard.length, dtype=torch.float32
            )
            (gathered * (rank + 1) * expected).sum().backward()
            assert value.grad is not None
            if world_size == 3 and lengths == [9] and padding == 15 and alignment == 2:
                # world=3, lengths=[9], padding=15: shard_len=8, occupied=2, empty=1，末两卡均分而非末卡膨胀到 15。
                assert shard.length == 8 and shard.capacity == 8
                assert expected_value_grad.norm().item() > 0 and value.grad.norm().item() > 0
            assert torch.equal(value.grad[0, :, 0], expected_value_grad)
        dist.barrier()
        if rank == 0:
            Path(output).write_text("ok")
    finally:
        dist.destroy_process_group()


def test_stretches_partition_the_row_and_gather_with_their_gradients(tmp_path):
    # Each process is a fresh interpreter: a process forked after earlier tests already used torch's
    # threads can be left waiting on one of their locks.
    for world_size in (2, 3):
        store, output = tmp_path / f"store{world_size}", tmp_path / f"output{world_size}"
        processes = [
            subprocess.Popen(
                [sys.executable, __file__, str(rank), str(world_size), str(store), str(output)],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            for rank in range(world_size)
        ]
        try:
            outcomes = [process.communicate(timeout=600)[1] for process in processes]
        except subprocess.TimeoutExpired:
            for process in processes:
                process.kill()
            raise
        assert [process.returncode for process in processes] == [0] * world_size, outcomes
        assert output.read_text() == "ok"


if __name__ == "__main__" and len(sys.argv) == 5:
    # A process of the test above: `python test_csa2_sequence_parallel.py RANK WORLD_SIZE STORE OUTPUT`.
    _check_stretches(int(sys.argv[1]), int(sys.argv[2]), sys.argv[3], sys.argv[4])
