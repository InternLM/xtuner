# Copyright (c) OpenMMLab. All rights reserved.
"""DeepSeek-V4.1 under sequence parallelism against the same row on one rank.

The limits for the CPU comparison in FP32 were declared before the first comparison; those for the GPUs in BF16 were
settled on measurement, see the comment above them. The per-token projections run on stretches of different lengths,
so a matrix product may sum in another order: the forward is held to a small tolerance and not to equality.
"""

import os
import subprocess
import sys
import unittest
from datetime import timedelta
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
from tokenizers import Tokenizer, models
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import DTensor
from torch.nn import functional as F

from tests.model.deepseek_v41._helpers.deepseek_v41_torch_moe import torch_moe_path
from transformers import PreTrainedTokenizerFast
from xtuner._testing import DeterministicDDPTestCase
from xtuner.v1.config import FSDPConfig
from xtuner.v1.data_proto import SequenceContext
from xtuner.v1.model.core.runtime_compile import apply_activation_checkpointing, clean_checkpoint_fqn
from xtuner.v1.model.deepseek_v41 import DeepseekV41Config
from xtuner.v1.model.deepseek_v41.csa2.config import DEFAULT_ROPE_SCALING, CSA2Config
from xtuner.v1.model.deepseek_v41.engram import EngramConfig, compressed_token_map
from xtuner.v1.model.deepseek_v41.router import DeepseekV41NoAuxRouterConfig
from xtuner.v1.utils.test_utils import init_data_mesh


# The limits on the CPUs, in FP32.
LOGITS_RTOL, LOGITS_ATOL = 1e-4, 1e-5
LOSS_RTOL, LOSS_ATOL = 1e-5, 1e-6
# A gradient passes when its difference is at most the relative limit on its norm plus the absolute one.
GRADIENT_RELATIVE, GRADIENT_ABSOLUTE = 1e-4, 1e-9
# The limits on the GPUs, in BF16 with the production expert path and FSDP, both sides recomputing every layer as the
# trainer does: a gradient tensor of norm 1e-3 or more passes on the relative limit and the cosine, a smaller one on
# the absolute bound. How they were settled is in the design note, section 5.9.
GPU_LOSS_RTOL = 1e-3
GPU_GRADIENT_RELATIVE, GPU_GRADIENT_COSINE = 2e-2, 0.9999
GPU_GRADIENT_NORM_FLOOR = 1e-3
GPU_GRADIENT_ABSOLUTE = 5e-5
GPU_LOGITS_RELATIVE_L2 = 1e-2
GPU_GRADIENT_NORM_RTOL = 1e-2


# The tiny model of ``test_deepseek_v41_moe.py``: six layers with every kind of layer and Engram on.
TINY_ATTENTION = {
    "num_attention_heads": 2,
    "head_dim": 8,
    "qk_rope_head_dim": 4,
    "q_lora_rank": 8,
    "o_lora_rank": 8,
    "o_groups": 1,
    "sliding_window": 128,
    "rms_norm_eps": 1e-20,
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
}
TINY_TOKENS = {"[UNK]": 0, " The": 1, "the": 2, "THE": 3, "\u00e9": 4, "E": 5, " ": 6, "x": 7, "\ufffd": 8}


def tiny_engram_config():
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(models.WordLevel(TINY_TOKENS, unk_token="[UNK]")), unk_token="[UNK]"
    )
    return EngramConfig(
        layer_ids=[1],
        num_embeddings=[113],
        max_ngram_size=4,
        vocab_size=11,
        n_heads=2,
        head_dim=4,
        pad_token_id=2,
        compressed_vocab_size=6,
        token_map=list(compressed_token_map(tokenizer)[0]),
    )


def build(router=None):
    config = DeepseekV41Config(
        vocab_size=64,
        max_position_embeddings=64,
        pad_token_id=2,
        eos_token_id=1,
        num_hidden_layers=6,
        hidden_size=16,
        intermediate_size=16,
        moe_intermediate_size=16,
        rms_norm_eps=1e-20,
        attention=CSA2Config(**TINY_ATTENTION),
        n_routed_experts=4,
        n_shared_experts=1,
        num_experts_per_tok=2,
        router=router if router is not None else DeepseekV41Config().router,
        engram=tiny_engram_config(),
    )
    with patch("torch.cuda.Stream"):
        model = config.build()
    model.to("cpu")
    model.init_weights()
    return model


def packed_row(ids, lengths, padding=0):
    """A context of one row holding documents of the given lengths, cut from
    ``ids`` in order."""
    segments = [*lengths[:-1], lengths[-1] + padding] if padding else [*lengths]
    cu_seq_lens = torch.tensor([0, *torch.cumsum(torch.tensor(segments), 0).tolist()], dtype=torch.int32)
    return SequenceContext(
        input_ids=ids[:, : sum(lengths) + padding],
        cu_seq_lens_q=cu_seq_lens,
        cu_seq_lens_k=cu_seq_lens,
        cu_seq_lens_q_cpu=cu_seq_lens,
        max_length_q=max(segments),
        max_length_k=max(segments),
        num_padding=padding,
        device="cpu",
    )


def _data(ids, lengths, padding):
    """A packed row of documents and the labels of its next tokens, ``-100``
    where there is none."""
    context = packed_row(ids, lengths, padding)
    # Position-aligned labels: a token predicts its successor while both are real; the last position
    # and the padding predict nothing.
    real = context.mask[0]
    labels = torch.where(real[1:] & real[:-1], context.input_ids[0, 1:], -100)
    labels = torch.cat((labels, torch.full((1,), -100, dtype=torch.long)))
    return {"seq_ctx": context, "shifted_labels": labels.view(1, -1)}


def _gradients(model, world_size):
    """The gradients of a model averaged over the ranks, as FSDP would leave
    them."""
    gradients = {}
    for name, parameter in model.named_parameters():
        if parameter.grad is not None:
            gradient = parameter.grad.detach().float().clone()
            dist.all_reduce(gradient)
            gradients[name] = gradient / world_size
    return gradients


def _compare(name, actual, expected):
    """Hold a tensor to the declared limits: the relative one on its size plus the absolute one.

    The rounding of a gradient does not shrink with the gradient, so a small tensor is held to the
    absolute limit and a little of the relative one, a large one to the relative one and a little of
    the absolute: at a norm of 1e-5 the absolute limit is one percent of the relative one.
    """
    difference = (actual - expected).norm()
    limit = GRADIENT_RELATIVE * expected.norm() + GRADIENT_ABSOLUTE
    assert difference <= limit, (
        f"{name}: L2 {float(difference):.3e} exceeds {float(limit):.3e}, the relative limit "
        f"{GRADIENT_RELATIVE} on a norm of {float(expected.norm()):.3e} plus the absolute {GRADIENT_ABSOLUTE}"
    )


def _run_on_cpu(rank, world_size, store, output):
    """One process: the whole row without sequence parallelism, then its stretch with it."""
    # A rank that fails leaves the others waiting in a collective: they give up after the timeout.
    dist.init_process_group(
        "gloo", init_method=f"file://{store}", rank=rank, world_size=world_size, timeout=timedelta(seconds=300)
    )
    try:
        sp_mesh = init_device_mesh("cpu", (world_size,), mesh_dim_names=("sp",))
        torch.manual_seed(23)
        baseline_model = build()
        sp_model = build()
        sp_model.load_state_dict(baseline_model.state_dict())
        baseline_model.train()
        sp_model.train()

        generator = torch.Generator().manual_seed(5)
        # Token ids stay inside the nine-token vocabulary of the tiny Engram tokenizer.
        ids = torch.randint(3, 9, (1, 20), generator=generator)
        # Four documents, three of them of odd length: the second starts off a compression boundary,
        # and the cuts of the row fall inside the third.
        for lengths, padding in (((5, 3, 7, 4), 1), ((5, 3, 7, 4), 0), ((9, 1, 4, 2), 4)):
            data = _data(ids, lengths, padding)
            with torch_moe_path():
                baseline_loss_ctx = baseline_model.build_loss_ctx_batch([data], sp_mesh=None)[0]
                baseline_output = baseline_model(seq_ctx=data["seq_ctx"], loss_ctx=baseline_loss_ctx)
                baseline_output["loss"].backward()
                sp_loss_ctx = sp_model.build_loss_ctx_batch([data], sp_mesh=sp_mesh)[0]
                sp_output = sp_model(seq_ctx=data["seq_ctx"].split(sp_mesh), loss_ctx=sp_loss_ctx)
                sp_output["loss"].backward()
            baseline_gradients = _gradients(baseline_model, world_size)
            sp_gradients = _gradients(sp_model, world_size)

            # The loss is the mean over the tokens of the whole row on both sides.
            torch.testing.assert_close(sp_output["loss"], baseline_output["loss"], rtol=LOSS_RTOL, atol=LOSS_ATOL)

            # Every real token's logits, from the stretch of the rank that holds it. The head returns
            # them flattened to ``[tokens, vocabulary]``.
            logits = [torch.empty_like(sp_output["logits"]) for _ in range(world_size)]
            dist.all_gather(logits, sp_output["logits"].contiguous(), group=sp_mesh.get_group())
            sp_logits = torch.cat(logits, dim=0)[: data["seq_ctx"].input_ids.shape[-1]]
            real = data["seq_ctx"].mask[0]
            torch.testing.assert_close(
                sp_logits[real], baseline_output["logits"][real], rtol=LOGITS_RTOL, atol=LOGITS_ATOL
            )

            assert sp_gradients.keys() == baseline_gradients.keys()
            for name, expected in baseline_gradients.items():
                _compare(name, sp_gradients[name], expected)
            baseline_model.zero_grad(set_to_none=True)
            sp_model.zero_grad(set_to_none=True)
        dist.barrier()
        if rank == 0:
            Path(output).write_text("ok")
    finally:
        dist.destroy_process_group()


def _spawn_cpu_processes(mode, world_size, store, output):
    """Run ``world_size`` fresh interpreters of this file and wait for all of
    them."""
    # Each process is a fresh interpreter: a process forked after earlier tests already used torch's
    # threads can be left waiting on one of their locks.
    repo_root = str(Path(__file__).resolve().parents[3])
    environment = {
        **os.environ,
        "CUDA_VISIBLE_DEVICES": "",
        "PYTHONPATH": f"{repo_root}:{os.environ.get('PYTHONPATH', '')}".rstrip(":"),
    }
    extra = [mode] if mode is not None else []
    processes = [
        subprocess.Popen(
            [sys.executable, __file__, str(rank), str(world_size), str(store), str(output), *extra],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=environment,
        )
        for rank in range(world_size)
    ]
    try:
        outcomes = [process.communicate(timeout=900)[1] for process in processes]
    except subprocess.TimeoutExpired:
        for process in processes:
            process.kill()
        raise
    assert [process.returncode for process in processes] == [0] * world_size, outcomes
    assert output.read_text() == "ok"


def test_sequence_parallel_matches_the_whole_row(tmp_path):
    for world_size in (2, 4):
        _spawn_cpu_processes(None, world_size, tmp_path / f"store{world_size}", tmp_path / f"output{world_size}")


def _run_vision_sp_on_cpu(rank, world_size, store, output):
    """One process: Engram with an image-bias router, image tokens across the SP shard boundary."""
    dist.init_process_group(
        "gloo", init_method=f"file://{store}", rank=rank, world_size=world_size, timeout=timedelta(seconds=300)
    )
    try:
        sp_mesh = init_device_mesh("cpu", (world_size,), mesh_dim_names=("sp",))
        router = DeepseekV41NoAuxRouterConfig(
            n_group=1,
            topk_group=1,
            scoring_func="sqrtsoftplus",
            norm_topk_prob=True,
            router_scaling_factor=1.5,
            router_bias_update_speed=0.0,
            vision_bias=True,
        )
        torch.manual_seed(23)
        baseline_model = build(router)
        sp_model = build(router)
        sp_model.load_state_dict(baseline_model.state_dict())
        for model in (baseline_model, sp_model):
            model.train()
            # A non-zero image bias makes vision_bias routing itself differ from text routing too.
            with torch.no_grad():
                for name, buffer in model.named_buffers():
                    if name.endswith("e_score_correction_bias_vl"):
                        buffer.copy_(torch.linspace(-0.5, 0.5, buffer.numel()))

        generator = torch.Generator().manual_seed(5)
        ids = torch.randint(3, 9, (1, 18), generator=generator)
        # Two documents of lengths 7 and 9 plus 2 padding tokens: caller shard boundary at 9. The
        # image tokens at 7..10 straddle that boundary; text at 3, 4 and 11..13 sits within n-gram
        # lookback of image tokens on this rank or the other.
        mm_token_type_ids = torch.zeros(1, 18, dtype=torch.long)
        mm_token_type_ids[0, [2, 7, 8, 9, 10]] = 1
        # 图像 span 行进入文本主干须带 inputs_embeds（与 VL 外层写入图像特征后的契约一致），input_ids 供 Engram 哈希。
        inputs_embeds = baseline_model.embed_tokens(ids).detach()
        context = packed_row(ids, (7, 9), padding=2).copy(
            mm_token_type_ids=mm_token_type_ids, inputs_embeds=inputs_embeds
        )
        real = context.mask[0]
        labels = torch.where(real[1:] & real[:-1], context.input_ids[0, 1:], -100)
        labels = torch.cat((labels, torch.full((1,), -100, dtype=torch.long))).view(1, -1)
        data = {"seq_ctx": context, "shifted_labels": labels}

        with torch_moe_path():
            baseline_loss_ctx = baseline_model.build_loss_ctx_batch([data], sp_mesh=None)[0]
            baseline_output = baseline_model(seq_ctx=data["seq_ctx"], loss_ctx=baseline_loss_ctx)
            baseline_output["loss"].backward()
            sp_loss_ctx = sp_model.build_loss_ctx_batch([data], sp_mesh=sp_mesh)[0]
            sp_output = sp_model(seq_ctx=data["seq_ctx"].split(sp_mesh), loss_ctx=sp_loss_ctx)
            sp_output["loss"].backward()

        baseline_gradients = _gradients(baseline_model, world_size)
        sp_gradients = _gradients(sp_model, world_size)
        torch.testing.assert_close(sp_output["loss"], baseline_output["loss"], rtol=LOSS_RTOL, atol=LOSS_ATOL)
        logits = [torch.empty_like(sp_output["logits"]) for _ in range(world_size)]
        dist.all_gather(logits, sp_output["logits"].contiguous(), group=sp_mesh.get_group())
        sp_logits = torch.cat(logits, dim=0)[: context.input_ids.shape[-1]]
        torch.testing.assert_close(
            sp_logits[real], baseline_output["logits"][real], rtol=LOGITS_RTOL, atol=LOGITS_ATOL
        )
        assert sp_gradients.keys() == baseline_gradients.keys()
        for name, expected in baseline_gradients.items():
            _compare(name, sp_gradients[name], expected)
        dist.barrier()
        if rank == 0:
            Path(output).write_text("ok")
    finally:
        dist.destroy_process_group()


def test_sequence_parallel_with_vision_bias_and_engram_matches_sp1(tmp_path):
    # vision_bias 开启且有 Engram 时，跨分片图像 token 也须从整行 Engram token_mask 排除，SP=2 与 SP=1 一致。
    _spawn_cpu_processes("vision", 2, tmp_path / "vision_store", tmp_path / "vision_output")


# ------------------------------------------------------------------ eight GPUs: FSDP, expert parallelism and NCCL


def _fsdp_model(ep_size):
    """The tiny model on the GPUs, sharded by FSDP and split over the expert
    ranks."""
    config = DeepseekV41Config(
        vocab_size=64,
        max_position_embeddings=64,
        pad_token_id=2,
        eos_token_id=1,
        num_hidden_layers=6,
        hidden_size=16,
        intermediate_size=16,
        moe_intermediate_size=16,
        rms_norm_eps=1e-20,
        attention=CSA2Config(**TINY_ATTENTION),
        # Eight experts: expert parallelism over eight ranks needs as many.
        n_routed_experts=8,
        n_shared_experts=1,
        num_experts_per_tok=2,
        engram=tiny_engram_config(),
    )
    config.ep_size = ep_size
    with torch.device("meta"):
        model = config.build()
    model.fully_shard(
        fsdp_config=FSDPConfig(
            param_dtype=torch.bfloat16, reduce_dtype=torch.float32, torch_compile=False, ep_size=ep_size
        )
    )
    model.init_weights()
    return model


def _plain(value):
    """The local tensor of a DTensor, or the value itself."""
    return value.to_local() if isinstance(value, DTensor) else value


def _summed_cross_entropy(logits, next_ids):
    """The cross-entropy of a stretch, summed over the positions that have a
    label."""
    return F.cross_entropy(logits[0].float(), next_ids, reduction="sum", ignore_index=-100)


def _reduced_gradients(model, world_size):
    """The gradient the optimizer would see for every parameter: averaged over the ranks for the
    parameters every rank holds whole, as the engine does before clipping; the local shard for the
    experts and the Engram table."""
    gradients = {}
    for name, parameter in model.named_parameters():
        if parameter.grad is None:
            continue
        # The checkpoint wrapper adds a level to the names; compare the parameters themselves.
        name = clean_checkpoint_fqn(name)
        gradient = _plain(parameter.grad).detach().float().clone()
        if ".experts." not in name and "engram.embed" not in name:
            dist.all_reduce(gradient)
            gradient /= world_size
        gradients[name] = gradient
    return gradients


@pytest.mark.gpu
@unittest.skipUnless(
    torch.cuda.device_count() >= int(os.getenv("XTUNER_TEST_WORLD_SIZE", "2")),
    "needs the GPUs of XTUNER_TEST_WORLD_SIZE",
)
class TestSequenceParallelUnderFSDP(DeterministicDDPTestCase):
    """Stretches of a row under FSDP and expert parallelism give the loss, the
    logits and the gradients of the whole row."""

    @property
    def world_size(self) -> int:
        return int(os.getenv("XTUNER_TEST_WORLD_SIZE", "2"))

    @staticmethod
    def _whole_row(model, context, next_ids, labels, world_size):
        """The loss and the gradients of the whole row on one rank, with the
        model's own recompute setting."""
        logits = _plain(model(context, None).logits)
        loss = _summed_cross_entropy(logits, next_ids) / labels
        loss.backward()
        gradients = _reduced_gradients(model, world_size)
        model.zero_grad(set_to_none=True)
        return logits, loss.detach(), gradients

    @staticmethod
    def _stretches(model, context, labels, sp_size, world_size, sp_mesh):
        """The loss and the gradients of the row run as stretches over the
        ranks, and this rank's stretch of the logits."""
        stretch = context.split(sp_mesh)
        logits = _plain(model(stretch, None).logits)
        # The label of a position is the real token that follows it on the whole padded row.
        raw, start = stretch.raw_input_ids[0], stretch.shard_start
        real = torch.zeros(raw.shape[0], dtype=torch.bool, device="cuda")
        real[: context.input_ids.shape[-1] - context.num_padding] = True
        following = torch.arange(1, logits.shape[1] + 1, device="cuda") + start
        inside = following < raw.shape[0]
        stretch_next = torch.where(
            real[following.clamp_max(raw.shape[0] - 1)] & inside, raw[following.clamp_max(raw.shape[0] - 1)], -100
        )
        counted = torch.tensor(int((stretch_next != -100).sum()), dtype=torch.long, device="cuda")
        dist.all_reduce(counted)
        assert int(counted) == labels * world_size // sp_size
        # Every row lies on sp_size ranks, each with one stretch of it, and the ranks hold
        # world_size / sp_size rows at once: the sums over the ranks are the row's sums that many
        # times over.
        rows = world_size // sp_size
        # A rank's share is weighed so that the mean of the ranks' gradients is the gradient of
        # the whole row.
        stretch_loss = _summed_cross_entropy(logits, stretch_next)
        (stretch_loss * sp_size / labels).backward()
        gradients = _reduced_gradients(model, world_size)
        model.zero_grad(set_to_none=True)
        total = stretch_loss.detach().clone()
        dist.all_reduce(total)
        return logits, total / rows / labels, gradients, stretch

    @staticmethod
    def _difference(actual, expected):
        actual, expected = actual.flatten(), expected.flatten()
        norm = float(expected.norm())
        cosine = float(F.cosine_similarity(actual, expected, dim=0)) if norm > 0 else 1.0
        return float((actual - expected).norm()), norm, cosine

    def _check(self, sp_size):
        self.create_pg("cuda")
        world_size = dist.get_world_size()
        sp_mesh = init_data_mesh("cuda", sp_size)["sp"]
        torch.manual_seed(23)
        # Three models of the same weights: the whole row on every rank, without and with the
        # recompute of every layer that the trainer applies, and its stretches with that recompute.
        eager_model = _fsdp_model(ep_size=world_size)
        baseline_model = _fsdp_model(ep_size=world_size)
        sp_model = _fsdp_model(ep_size=world_size)
        for model in (baseline_model, sp_model):
            model.load_state_dict(eager_model.state_dict())
            for index in model.layers:
                model.layers[index] = apply_activation_checkpointing(model.layers[index])

        generator = torch.Generator().manual_seed(5)
        ids = torch.randint(3, 9, (1, 20), generator=generator).to("cuda")
        for lengths, padding in (((5, 3, 7, 4), 1), ((9, 1, 4, 2), 4)):
            context = packed_row(ids, lengths, padding).to("cuda")
            real = context.mask[0]
            next_ids = torch.where(real[1:] & real[:-1], ids[0, 1:], -100)
            next_ids = torch.cat((next_ids, torch.full((1,), -100, dtype=torch.long, device="cuda")))
            labels = int((next_ids != -100).sum())
            real_length = context.input_ids.shape[-1] - context.num_padding

            _, _, eager_gradients = self._whole_row(eager_model, context, next_ids, labels, world_size)
            baseline_logits, baseline_loss, baseline_gradients = self._whole_row(
                baseline_model, context, next_ids, labels, world_size
            )
            logits, sp_loss, sp_gradients, stretch = self._stretches(
                sp_model, context, labels, sp_size, world_size, sp_mesh
            )
            # The logits of the real tokens, gathered over the ranks, against the whole row's. What
            # leaves the stack is back in the caller's shard, so the ranks' logits concatenate, in the
            # order of the ranks, into the padded row.
            with torch.no_grad():
                pieces = [torch.empty_like(logits) for _ in range(sp_size)]
                dist.all_gather(pieces, logits.detach().contiguous(), group=sp_mesh.get_group())
                row_logits = torch.cat(pieces, dim=1)[0, :real_length].float()
                expected = baseline_logits[0, :real_length].float()
                relative_l2 = float((row_logits - expected).norm() / expected.norm())
            assert relative_l2 <= GPU_LOGITS_RELATIVE_L2, f"logits of the real tokens: relative L2 {relative_l2:.3e}"

            torch.testing.assert_close(sp_loss, baseline_loss, rtol=GPU_LOSS_RTOL, atol=0)
            assert sp_gradients.keys() == baseline_gradients.keys(), (
                sorted(sp_gradients.keys() - baseline_gradients.keys()),
                sorted(baseline_gradients.keys() - sp_gradients.keys()),
            )
            for name, expected in baseline_gradients.items():
                norm = float(expected.norm())
                for what, gradients in (
                    ("the recomputation alone", eager_gradients),
                    ("sequence parallelism", sp_gradients),
                ):
                    difference, _, cosine = self._difference(gradients[name], expected)
                    if norm >= GPU_GRADIENT_NORM_FLOOR:
                        assert difference <= GPU_GRADIENT_RELATIVE * norm, (
                            f"{name}: {what} differs by {difference:.3e}, more than "
                            f"{GPU_GRADIENT_RELATIVE * norm:.3e} (norm {norm:.3e})"
                        )
                        assert cosine > GPU_GRADIENT_COSINE, f"{name}: {what} cosine {cosine:.6f}"
                    else:
                        assert difference <= GPU_GRADIENT_ABSOLUTE, (
                            f"{name}: {what} differs by {difference:.3e}, more than {GPU_GRADIENT_ABSOLUTE:.1e} "
                            f"(norm {norm:.3e})"
                        )
            baseline_norm = torch.sqrt(sum((gradient * gradient).sum() for gradient in baseline_gradients.values()))
            sp_norm = torch.sqrt(sum((gradient * gradient).sum() for gradient in sp_gradients.values()))
            torch.testing.assert_close(sp_norm, baseline_norm, rtol=GPU_GRADIENT_NORM_RTOL, atol=0)
        dist.barrier()

    def test_stretches_of_two_ranks_match_the_whole_row(self):
        self._check(sp_size=2)

    def test_stretches_of_eight_ranks_match_the_whole_row(self):
        # sp_size=8 needs eight SP ranks; on the 2-GPU world size skip cleanly while sp_size=2 runs.
        if int(os.getenv("XTUNER_TEST_WORLD_SIZE", "2")) < 8:
            self.skipTest("needs XTUNER_TEST_WORLD_SIZE >= 8 for sp_size=8")
        self._check(sp_size=8)


if __name__ == "__main__":
    # A process of the tests above: `python test_deepseek_v41_sequence_parallel.py RANK WORLD_SIZE STORE OUTPUT [MODE]`.
    if len(sys.argv) == 5:
        _run_on_cpu(int(sys.argv[1]), int(sys.argv[2]), sys.argv[3], sys.argv[4])
    elif len(sys.argv) == 6 and sys.argv[5] == "vision":
        _run_vision_sp_on_cpu(int(sys.argv[1]), int(sys.argv[2]), sys.argv[3], sys.argv[4])
