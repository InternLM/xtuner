"""Real CUDA/NCCL regressions for a75041f9 and b68d5983 (no mocked collectives).

Two-GPU regression, also runnable with ordinary pytest on a two-GPU host::

    torchrun --standalone --nproc-per-node=2 -m pytest -q -x \
        tests/model/test_conceptlm_ncp_dense_9b_head_padding_cuda.py

Production head-count acceptance: run the same command with 8, 16, and 32 ranks.
For multi-node jobs use torchrun's --nnodes/--node-rank/--rdzv-* options, with one
process per GPU. All ranks must collect the same tests; do not use pytest-xdist.
Two ranks use MLA=3 and GDN K/V=1/2 to exercise the *same* padding boundaries;
8/16/32 ranks use production MLA=24 and GDN K/V=16/32. Two GPUs do not certify
SP16/32. No checkpoint is needed. Missing CUDA kernels under torchrun are errors,
not skips. The BF16 tolerance budgets below must not be relaxed to hide failures.

Run this unchanged test against HEAD, a75041f9, and ae9d7fe1 in separate checkouts:
* a75041f9 must fail the head divisibility guard for padded MLA/GDN cases.
* ae9d7fe1 must fail packed MLA at SP16/32 and packed GDN at SP32 (and both
  reduced two-rank cases): MLA splits using the old head count; GDN launches
  QKV exchange before replication (its guard currently rejects this first).
  Non-packed/SP8 cases are controls.
* HEAD must pass outputs, all input/parameter gradients, and three SGD steps.
This test only checks the currently imported implementation; it does not
check out revisions or mark historical failures as xfail. Keep this test unchanged
when checking a historical implementation. Use SP2 to distinguish both pre-fix
versions from the fixed version; SP8 is a control and passes all three versions.
"""

import copy
import os
from collections.abc import Iterator
from datetime import timedelta
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import Tensor, nn
from torch.distributed.device_mesh import DeviceMesh, init_device_mesh
from torch.func import functional_call

from xtuner.v1.data_proto import SequenceContext
from xtuner.v1.module.attention.concept_ncp_dense_9b import NCPDense9BGatedDeltaNet, NCPDense9BMLA


pytestmark = pytest.mark.gpu


def _init_nccl(init_method: str = "env://", rank: int | None = None, world_size: int | None = None) -> DeviceMesh:
    local_rank = int(os.environ["LOCAL_RANK"]) if rank is None else rank
    if not torch.cuda.is_available() or local_rank >= torch.cuda.device_count():
        raise RuntimeError("This acceptance test requires one real CUDA GPU per rank")
    torch.cuda.set_device(local_rank)
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("BF16 CUDA support is required")
    # Never silently take the CPU/SDPA fallback or skip a missing production kernel.
    import causal_conv1d_cuda  # noqa: F401
    import fla  # noqa: F401

    from xtuner.v1.ops import flash_attn_varlen_func

    if flash_attn_varlen_func is None:
        raise RuntimeError("FlashAttention is required for the MLA GPU acceptance test")
    kwargs = {} if rank is None else {"rank": rank, "world_size": world_size}
    dist.init_process_group("nccl", init_method=init_method, timeout=timedelta(minutes=3), **kwargs)
    size = dist.get_world_size()
    if size not in (2, 8, 16, 32):
        raise ValueError(f"Use 2, 8, 16, or 32 ranks, got {size}")
    return init_device_mesh("cuda", (size,), mesh_dim_names=("sp",))


@pytest.fixture(scope="module")
def launched_mesh() -> Iterator[DeviceMesh | None]:
    if "LOCAL_RANK" not in os.environ:
        yield None
        return
    mesh = _init_nccl()
    try:
        yield mesh
    finally:
        dist.destroy_process_group()


def _configure(packed: bool) -> None:
    os.environ["XTUNER_HF_IMPL"] = "0"
    os.environ["NCP_DENSE_9B_PACKED_SP_COMM"] = str(int(packed))
    os.environ["XTUNER_GDN_CUSTOM_OP"] = "1"
    os.environ["XTUNER_GDN_FUSED_QK_L2"] = "1"
    os.environ["XTUNER_GDN_FUSED_NORM_GATE"] = "1"
    os.environ["NCP_DENSE_9B_GDN_MERGED_Q_PROJ"] = "1"
    os.environ["NCP_DENSE_9B_TORCH_RMS"] = "1"
    os.environ["NCP_DENSE_9B_TE_RMS"] = "0"
    torch.backends.cuda.matmul.allow_tf32 = False


@pytest.fixture(autouse=True)
def restore_kernel_environment() -> Iterator[None]:
    keys = (
        "XTUNER_HF_IMPL", "NCP_DENSE_9B_PACKED_SP_COMM", "XTUNER_GDN_CUSTOM_OP",
        "XTUNER_GDN_FUSED_QK_L2", "XTUNER_GDN_FUSED_NORM_GATE",
        "NCP_DENSE_9B_GDN_MERGED_Q_PROJ", "NCP_DENSE_9B_TORCH_RMS", "NCP_DENSE_9B_TE_RMS",
    )
    previous = {key: os.environ.get(key) for key in keys}
    tf32 = torch.backends.cuda.matmul.allow_tf32
    try:
        yield
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        torch.backends.cuda.matmul.allow_tf32 = tf32


def _model(kind: str, size: int) -> nn.Module:
    if kind == "mla":
        return NCPDense9BMLA(
            hidden_size=64,
            num_attention_heads=3 if size == 2 else 24,
            q_lora_rank=32,
            kv_lora_rank=32,
            qk_head_dim=32,
            qk_pos_emb_head_dim=16,
            v_head_dim=32,
            rotary_base=10000.0,
            rms_norm_eps=1e-6,
        ).cuda()
    return NCPDense9BGatedDeltaNet(
        hidden_size=64,
        num_key_heads=1 if size == 2 else 16,
        num_value_heads=2 if size == 2 else 32,
        key_head_dim=32,
        value_head_dim=32,
        conv_kernel_dim=4,
        hidden_act="silu",
        rms_norm_eps=1e-6,
    ).cuda()


def _context(lengths: list[int], mesh: DeviceMesh | None = None) -> SequenceContext:
    documents = tuple(torch.zeros(1, length, dtype=torch.long, device="cuda") for length in lengths)
    context = SequenceContext.from_input_ids(documents, device="cuda")
    return context if mesh is None else context.split(mesh)


def _gather_sequence(value: Tensor, mesh: DeviceMesh) -> Tensor:
    shards = [torch.empty_like(value) for _ in range(mesh.size())]
    dist.all_gather(shards, value.detach().contiguous(), group=mesh.get_group())
    return torch.cat(shards, dim=1)


def _require(condition: bool, message: str, mesh: DeviceMesh) -> None:
    # All ranks fail together, rather than leaving peers blocked in the next collective.
    failed = torch.tensor(int(not condition), device="cuda")
    dist.all_reduce(failed, op=dist.ReduceOp.MAX, group=mesh.get_group())
    assert failed.item() == 0, f"rank={mesh.get_local_rank()}: {message}"


def _close(actual: Tensor, expected: Tensor, label: str, mesh: DeviceMesh, atol: float) -> None:
    _require(actual.shape == expected.shape, f"{label}: shape {actual.shape} != {expected.shape}", mesh)
    actual, expected = actual.detach().float(), expected.detach().float()
    difference = actual - expected
    rms_error = difference.square().mean().sqrt().item()
    rms_reference = expected.square().mean().sqrt().item()
    max_error = difference.abs().max().item()
    max_reference = expected.abs().max().item()
    # BF16 GEMM/kernel reduction order differs with SP. Enforce BOTH an aggregate
    # 2% budget and a 5%-of-peak bound, including absolute bounds near zero.
    valid = bool(torch.isfinite(actual).all() and torch.isfinite(expected).all())
    valid = valid and rms_error <= 0.02 * rms_reference + atol
    valid = valid and max_error <= 0.05 * max_reference + atol
    _require(
        valid,
        f"{label}: rms_error={rms_error:.3e}, reference_rms={rms_reference:.3e}, "
        f"max_error={max_error:.3e}, reference_max={max_reference:.3e}, atol={atol:.1e}",
        mesh,
    )


def _forward(model: nn.Module, streams: list[Tensor], context: SequenceContext):
    # Differentiate through BF16 compute copies into FP32 master parameters,
    # as in mixed-precision training. In particular nn.RMSNorm needs BF16 weights:
    # FP32 weights would promote Q/K to FP32 while V remains BF16, breaking FA.
    # Keep GDN convolution weights in FP32, matching the production save policy.
    compute_parameters = {
        name: parameter if name == "conv1d.weight" else parameter.to(torch.bfloat16)
        for name, parameter in model.named_parameters()
    }
    with torch.autocast("cuda", dtype=torch.bfloat16):
        return functional_call(model, compute_parameters, (streams[0], None, context, tuple(streams)))


def _check_training(mesh: DeviceMesh, kind: str, packed: bool, documents: str) -> None:
    _configure(packed)
    torch.manual_seed(924)
    model = _model(kind, mesh.size())
    for parameter in model.parameters():
        dist.broadcast(parameter.data, src=0, group=mesh.get_group())
    reference = copy.deepcopy(model)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9)
    reference_optimizer = torch.optim.SGD(reference.parameters(), lr=0.1, momentum=0.9)
    initial = {name: p.detach().clone() for name, p in model.named_parameters()}
    # Boundary 35 lies INSIDE rank 1's 32-token shard, not at an SP boundary.
    length = mesh.size() * 32
    lengths = [length] if documents == "single" else [35, length - 35]
    local_context, reference_context = _context(lengths, mesh), _context(lengths)
    rank = mesh.get_local_rank()
    label = f"{kind}/SP{mesh.size()}/packed={packed}/{documents}"
    for step in range(3):
        optimizer.zero_grad(set_to_none=True)
        reference_optimizer.zero_grad(set_to_none=True)
        torch.manual_seed(1000 + step)
        full_streams = [torch.randn(1, length, 64, device="cuda") for _ in range(3)]
        target = torch.randn(1, length, 64, device="cuda")
        # Explicit broadcasts make the reference data identical across ranks.
        for value in [*full_streams, target]:
            dist.broadcast(value, src=0, group=mesh.get_group())
        reference_streams = [x.detach().clone().requires_grad_() for x in full_streams]
        local_streams = [x.chunk(mesh.size(), dim=1)[rank].clone().requires_grad_() for x in full_streams]
        expected = _forward(reference, reference_streams, reference_context)
        actual = _forward(model, local_streams, local_context)
        for key in ("raw_output", "projected_output"):
            full_output = _gather_sequence(actual[key], mesh)
            _close(full_output, expected[key], f"{label}/step{step}/{key}", mesh, atol=2e-5)
        # SUM local losses / GLOBAL element count. Parameter gradients must be
        # summed, not averaged: each rank contributes a different sequence shard.
        local_target = target.chunk(mesh.size(), dim=1)[rank]
        local_loss = (actual["projected_output"].float() - local_target).square().sum() / target.numel()
        reference_loss = (expected["projected_output"].float() - target).square().mean()
        loss = local_loss.detach().clone()
        dist.all_reduce(loss, group=mesh.get_group())
        _close(loss, reference_loss, f"{label}/step{step}/loss", mesh, atol=1e-6)
        local_loss.backward()
        reference_loss.backward()
        for index, (local, full) in enumerate(zip(local_streams, reference_streams, strict=True)):
            if kind == "mla" and index == 2:
                _require(local.grad is None and full.grad is None, "MLA unexpectedly uses V stream", mesh)
                continue
            _require(local.grad is not None and full.grad is not None, f"missing input gradient {index}", mesh)
            _close(
                _gather_sequence(local.grad, mesh), full.grad,
                f"{label}/step{step}/input{index}.grad", mesh, atol=1e-7,
            )
        for (name, parameter), (ref_name, ref_parameter) in zip(
            model.named_parameters(), reference.named_parameters(), strict=True
        ):
            assert name == ref_name
            _require(
                parameter.grad is not None and ref_parameter.grad is not None,
                f"{label}/step{step}/{name}: missing parameter gradient", mesh,
            )
            dist.all_reduce(parameter.grad, group=mesh.get_group())
            _close(parameter.grad, ref_parameter.grad, f"{label}/step{step}/{name}.grad", mesh, atol=1e-7)
        optimizer.step()
        reference_optimizer.step()
        total_update = 0.0
        for (name, parameter), (_, ref_parameter) in zip(
            model.named_parameters(), reference.named_parameters(), strict=True
        ):
            update = parameter.detach() - initial[name]
            expected_update = ref_parameter.detach() - initial[name]
            _close(update, expected_update, f"{label}/step{step}/{name}.update", mesh, atol=1e-8)
            total_update += expected_update.square().sum().item()
        _require(total_update > 0, f"{label}: vacuous optimizer check (no updates)", mesh)
    # A reference comparison alone would miss a boundary bug shared by both paths.
    if documents == "packed":
        changed = [x.detach().clone() for x in full_streams]
        for value in changed:
            value[:, : lengths[0]] += 3
        with torch.no_grad():
            before = _forward(model, [x.chunk(mesh.size(), dim=1)[rank] for x in full_streams], local_context)
            after = _forward(model, [x.chunk(mesh.size(), dim=1)[rank] for x in changed], local_context)
        for key in ("raw_output", "projected_output"):
            original = _gather_sequence(before[key], mesh)[:, lengths[0] :]
            perturbed = _gather_sequence(after[key], mesh)[:, lengths[0] :]
            _require(torch.equal(original, perturbed), f"{label}/{key}: cross-document leakage", mesh)
    torch.cuda.synchronize()


def _check_invalid_value_heads(mesh: DeviceMesh, packed: bool) -> None:
    _configure(packed)
    model = NCPDense9BGatedDeltaNet(
        hidden_size=64, num_key_heads=1, num_value_heads=mesh.size() + 1,
        key_head_dim=32, value_head_dim=32, conv_kernel_dim=4, hidden_act="silu", rms_norm_eps=1e-6,
    ).cuda()
    context = _context([32 * mesh.size()], mesh)
    streams = [torch.randn(1, 32, 64, device="cuda") for _ in range(3)]
    with pytest.raises(ValueError, match="value heads.*divisible"):
        _forward(model, streams, context)


def _spawn_worker(rank: int, rendezvous: str, kind: str, packed: bool, documents: str) -> None:
    mesh = _init_nccl(rendezvous, rank, 2)
    try:
        if kind == "invalid":
            _check_invalid_value_heads(mesh, packed)
        else:
            _check_training(mesh, kind, packed, documents)
    finally:
        dist.destroy_process_group()


def _run(mesh: DeviceMesh | None, tmp_path: Path, kind: str, packed: bool, documents: str) -> None:
    if mesh is not None:
        if kind == "invalid":
            _check_invalid_value_heads(mesh, packed)
        else:
            _check_training(mesh, kind, packed, documents)
        return
    if torch.cuda.device_count() < 2:
        pytest.skip("requires two CUDA GPUs, or torchrun with 8/16/32 ranks")
    mp.spawn(
        _spawn_worker, args=((tmp_path / "nccl").as_uri(), kind, packed, documents), nprocs=2, join=True,
    )


@pytest.mark.parametrize("kind", ["mla", "gdn"])
@pytest.mark.parametrize("packed", [False, True], ids=["unpacked_comm", "packed_comm"])
@pytest.mark.parametrize("documents", ["single", "packed"], ids=["single_doc", "packed_docs"])
def test_cuda_sp_matches_sp1_training(launched_mesh, tmp_path, kind, packed, documents):
    _run(launched_mesh, tmp_path, kind, packed, documents)


@pytest.mark.parametrize("packed", [False, True], ids=["unpacked_comm", "packed_comm"])
def test_cuda_sp_rejects_indivisible_value_heads(launched_mesh, tmp_path, packed):
    _run(launched_mesh, tmp_path, "invalid", packed, "single")
