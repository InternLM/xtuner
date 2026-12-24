# Copyright (c) OpenMMLab. All rights reserved.
"""The released weights of DeepSeek-V4.1-Flash in XTuner: a strict load and a
forward pass, checked layer by layer.

The release has 748 billion parameters and does not fit eight H200. The first test takes what fits with both
Engram tables: the first fifteen layers, the embedding, the final norm and the head. The checkpoint is cropped
into a directory of symlinks whose index keeps the keys of those layers, so the load is a strict one. Nothing is
trained and nothing is saved.

The write-back audit also runs without a checkpoint:

* TestWriteBackAudit
  * test_write_back_is_checked_only_during_the_audited_forward covers both numerical paths on a tiny CPU model.

What is compared, and why not the logits. The released router picks six experts by scores that lie close together
for many tokens. A perturbation of the embedding at the level of BF16 rounding changes the six experts of 6 % of
the tokens at layer 0 and of 92 % by layer 14 (counted with their order), and the logits of the cropped model
follow: the first 170 tokens of a
2048-token sequence give logits at cosine 0.97 with those of the same 170 tokens on their own. At the logits no
number tells a wrong kernel from a right one. The forward is checked where a mistake shows and noise does not:

- what was loaded is what the release has, decoded here again;
- the same forward twice gives the same logits;
- in every layer, the kernel backend of the attention against the torch backend on the inputs the layer had;
- in every layer, the routed experts as dispatch, grouped GEMM and combine produce them, against a plain FP32 loop;
- in every layer, the fused mHC write-back against the eager formula.

The agreement of the two backends and of a prefix at two lengths is printed, not judged.

Two more tests compare with AutoModel in FP32 with the released weights, the tiny FP32 comparison of
``test_deepseek_v41_reference_parity.py`` at the released widths: layer 0 on one GPU, and four layers on the
CPU, every kind of layer once. The four layers are compared in three parts, because rounding that reaches
a quantizer or a router is decided one way or the other and the logits follow: on the same input the
routers and the quantizers of the cache give the same values; and with the experts given and the quantizers
bypassed, the layers give the same logits. The forwards with everything on are reported.

Opt in with the directory of the release on the shared disk and eight GPUs. Loading takes minutes, longer than the
300 s the harness of torch gives a test::

    DISTRIBUTED_TESTS_DEFAULT_TIMEOUT=1800 XTUNER_TEST_DEEPSEEK_V41_WEIGHTS=/path/to/DeepSeek-V4.1-Flash \\
        pytest -m gpu -s tests/model/test_deepseek_v41_released_weights.py

``XTUNER_TEST_DEEPSEEK_V41_EP_SIZE`` picks the layout of the routed experts of the first test: 8, split
by ID over the ranks (the default); 1, whole experts that FSDP gathers over the ranks. Fifteen layers do not
fit that way on an H200: the first forward runs out of memory at the all-gather of a layer. The tests against
AutoModel need ``XTUNER_TEST_AUTOMODEL_DIR``, the one on the CPU ``XTUNER_TEST_DEEPSEEK_V41_CPU_REFERENCE``
too.
"""  # noqa: E501

import gc
import importlib
import json
import os
import re
import shutil
import tempfile
import time
import traceback
import types
import unittest
from collections import Counter
from collections.abc import Callable
from contextlib import contextmanager, nullcontext
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.distributed.tensor import DTensor
from torch.distributed.tensor._utils import compute_local_shape_and_global_offset

from transformers import AutoTokenizer
from xtuner._testing import DeterministicDDPTestCase
from xtuner._testing.deepseek_v41_automodel import automodel_deepseek_v41_available
from xtuner._testing.deepseek_v41_torch_moe import plain_routed_experts, torch_moe_path
from xtuner.v1.config import FSDPConfig
from xtuner.v1.data_proto import SequenceContext
from xtuner.v1.model import DeepseekV41Config
from xtuner.v1.model.utils.checkpointing import apply_activation_checkpointing
from xtuner.v1.module.attention.csa2.config import CSA2Config
from xtuner.v1.module.decoder_layer.mhc import _hc_post_eager
from xtuner.v1.ops.kv_cache_quant import quantize_cache
from xtuner.v1.ops.weight_dequant import dequantize_released_weight
from xtuner.v1.utils.dtensor import is_sharded_placement
from xtuner.v1.utils.loader import HFCheckpointLoader


RELEASED_WEIGHTS = "XTUNER_TEST_DEEPSEEK_V41_WEIGHTS"
EP_SIZE = "XTUNER_TEST_DEEPSEEK_V41_EP_SIZE"
# Layer 14 holds the second Engram table: fifteen layers are the fewest that hold both.
LAYERS = 15
# The prompt on its own, up to this many tokens; and its tokens repeated to a length at which the
# attention selects its keys, past the window of 128 and the top-512.
MAX_SHORT, LONG = 256, 2048
TORCH, KERNEL = "torch", "flash_mla_cudnn"
# Limits declared before the first run. On the same inputs two BF16 kernels differ by a few 1e-3.
ATTENTION_BACKENDS_MAX_RELATIVE_L2 = 1e-2
ROUTED_EXPERTS_MAX_RELATIVE_L2 = 3e-2
WRITE_BACK_MAX_RELATIVE_L2 = 1e-3
# Against AutoModel in FP32 with the released weights: the limit of the tiny FP32 comparison.
REFERENCE_MAX_RELATIVE_L2 = 1e-4
# Under one perturbation, the same comparison.
PERTURBED_MAX_RELATIVE_L2 = 1e-3
# The comparison of four layers on the CPU takes half an hour and about 900 GB of memory.
CPU_REFERENCE = "XTUNER_TEST_DEEPSEEK_V41_CPU_REFERENCE"
# The CPU test reports its forwards again with these thread counts: the order of the reductions
# depends on the count, and with it the values that fall to one side of an edge of a quantizer.
CPU_THREADS_REPORTED = (1, 128)
# The perturbation of the embedding both implementations get, relative to its standard deviation.
PERTURBATION = 1e-3
# Internal names of parameters split by rows, and the released keys they load from.
SAMPLED = [
    ("embed_tokens.weight", "embed.weight"),
    ("layers.2.self_attn.wq_a.weight", "layers.2.attn.wq_a.weight"),
    ("layers.2.self_attn.wo_b.weight", "layers.2.attn.wo_b.weight"),
    ("layers.2.self_attn.indexer.wk.weight", "layers.2.attn.indexer.wk.weight"),
    ("layers.14.self_attn.wq_b.weight", "layers.14.attn.wq_b.weight"),
    ("layers.1.engram.wkv.weight", "layers.1.engram.wkv.weight"),
    ("layers.2.shared_experts.down_proj.weight", "layers.2.ffn.shared_experts.w2.weight"),
]
# Fused storage of the routed experts: the released projections of one expert, in the order of the rows.
PROJECTIONS = {"experts.fused_w1w3.weight": ("w1", "w3"), "experts.fused_w2.weight": ("w2",)}
PROMPT = (
    "DeepSeek-V4.1-Flash is a mixture-of-experts language model. Its attention reuses compressed keys and "
    "values across layers, and its Engram modules look up N-gram memory in large embedding tables. XTuner "
    "trains the text backbone: the weights are dequantized while they load, the tables are split by rows, "
    "and every rank answers the lookups of the others.\n\n"
    "Engram 的两张表各有三亿八千多万行，按行切分到八张卡上，每次查表通过 all-to-all 把行号送到属主那里。\n\n"
    "def shard_row_range(rank, rows, world_size):\n"
    "    rows_per_rank = -(-rows // world_size)\n"
    "    start = rank * rows_per_rank\n"
    "    return start, min(start + rows_per_rank, rows)\n"
)


def _crop(source, target, layers):
    """Crop the checkpoint in ``source`` into ``target``: symlinks to its
    files, an index with the keys of the first ``layers`` layers, the
    embedding, the final norm and the head, and a configuration with that many
    layers.

    Returns:
        int: Keys the cropped index keeps.
    """
    index = json.loads((source / "model.safetensors.index.json").read_text())

    def kept(key):
        match = re.match(r"layers\.(\d+)\.", key)
        if match is None:
            return key in ("embed.weight", "norm.weight", "head.weight")
        return int(match.group(1)) < layers

    weight_map = {key: shard for key, shard in index["weight_map"].items() if kept(key)}
    target.mkdir(parents=True)
    for name in source.iterdir():
        if name.name not in ("model.safetensors.index.json", "config.json"):
            (target / name.name).symlink_to(name)
    (target / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": index["metadata"], "weight_map": weight_map})
    )
    config = json.loads((source / "config.json").read_text())
    config["text_config"]["num_hidden_layers"] = layers
    (target / "config.json").write_text(json.dumps(config, indent=2))
    return len(weight_map)


def _released(loader, key, rows=None):
    """A released tensor decoded here again, whole or by rows.

    The scales of the rows come with them. A table and a packed expert have one scale row per weight row; the other FP8
    tensors have one per block of 32 rows and 32 columns.
    """
    weight = loader.load(key) if rows is None else loader.load_rows(key, *rows)
    scale_key = key.removesuffix(".weight") + ".scale"
    if not loader.is_key_exist(scale_key):
        return weight
    rowwise = ".engram.embed." in key or weight.dtype == torch.int8
    if rows is None:
        scale = loader.load(scale_key)
    else:
        scale_rows = rows if rowwise else (rows[0] // 32, -(-rows[1] // 32))
        scale = loader.load_rows(scale_key, *scale_rows)
    return dequantize_released_weight(weight, scale, rowwise=rowwise)


def _owned_rows(parameter):
    """The rows of a parameter this rank holds, and the tensor that holds them.

    The layout is the one torch records for the parameter, whatever its mesh: the model is split by rows over one
    dimension of a mesh of one or two. A parameter that is not split is whole here.
    """
    local = parameter.to_local() if isinstance(parameter, DTensor) else parameter
    if isinstance(parameter, DTensor) and any(is_sharded_placement(p) for p in parameter.placements):
        shape, offset = compute_local_shape_and_global_offset(
            tuple(parameter.shape), parameter.device_mesh, parameter.placements
        )
        assert tuple(local.shape) == tuple(shape), (tuple(local.shape), tuple(shape))
        return local, offset[0], offset[0] + shape[0]
    return local, 0, parameter.shape[0]


def _same(name, actual, expected):
    """Fail with the distance when two tensors of the same shape are not
    equal."""
    actual, expected = actual.detach().float().cpu(), expected.detach().float().cpu()
    if tuple(actual.shape) != tuple(expected.shape):
        raise AssertionError(f"{name}: shapes {tuple(actual.shape)} against {tuple(expected.shape)}")
    if not torch.equal(actual, expected):
        different = (actual != expected).flatten()
        raise AssertionError(
            f"{name}: {int(different.sum())} of {different.numel()} values differ, "
            f"max |difference| {float((actual - expected).abs().max()):.4g}"
        )


def _relative_l2(actual, expected):
    """Relative L2 per position of two tensors whose first axes are batch and
    sequence, or sequence."""
    actual, expected = actual.float(), expected.float()
    if actual.shape[0] == 1:
        actual, expected = actual[0], expected[0]
    return (actual - expected).flatten(1).norm(dim=-1) / expected.flatten(1).norm(dim=-1).clamp_min(1e-12)


def _check_rows(model, loader, name, key):
    """This rank compares its rows of a parameter with the released tensor."""
    local, start, end = _owned_rows(model.get_parameter(name))
    expected = _released(loader, key, rows=(start, end))
    _same(f"{name}, rows [{start}, {end})", local.detach().cpu(), expected)


def _check_expert(model, loader, expert):
    """Compare one expert of layer 2 with its released tensors, on the rank
    that holds its rows.

    Returns:
        int: 1 on the rank that compared the expert, 0 on the others.
    """
    layer, compared = 2, 0
    for name, projections in PROJECTIONS.items():
        parameter = model.get_parameter(f"layers.{layer}.{name}")
        local, start, end = _owned_rows(parameter)
        rows_per_expert = parameter.shape[0] // model.config.n_routed_experts
        first, last = expert * rows_per_expert, (expert + 1) * rows_per_expert
        if first < start or last > end:
            return 0  # the rows of this expert lie in the shard of another rank
        released = [_released(loader, f"layers.{layer}.ffn.experts.{expert}.{p}.weight") for p in projections]
        _same(
            f"layers.{layer}.{name}, expert {expert}, rows [{first}, {last})",
            local[first - start : last - start].detach().cpu(),
            torch.cat(released),
        )
        compared = 1
    return compared


def _check_engram_rows(model, loader, rank):
    """The rows of both Engram tables this rank owns are the released rows, at
    both ends of its range and in between."""
    for layer_id in model.config.engram.layer_ids:
        weight = model.layers[str(layer_id)].engram.embed.weight
        assert isinstance(weight, DTensor) and weight.placements[0].is_shard() and weight.dtype == torch.bfloat16
        local, start, end = _owned_rows(weight)
        key = f"layers.{layer_id}.engram.embed.weight"
        # Eight rows from the first to the last of the range, in integer arithmetic: the row numbers
        # are in the hundreds of millions, where a float32 `linspace` is off by more than one row.
        rows = [start + (end - 1 - start) * step // 7 for step in range(8)]
        assert rows[0] == start and rows[-1] == end - 1
        for row in rows:
            _same(f"{key}, row {row}", local[row - start].cpu(), _released(loader, key, rows=(row, row + 1))[0])
        sample = local[::997].float()
        print(
            f"[rank {rank}] layer {layer_id} Engram rows [{start}, {end}): mean {sample.mean():.5f}, "
            f"std {sample.std():.5f}, max |w| {sample.abs().max():.4f}",
            flush=True,
        )


def _plain(value):
    """The local tensor of a replicated DTensor, or the value itself."""
    return value.to_local() if isinstance(value, DTensor) else value


def _frozen_model(cropped, config):
    """The cropped checkpoint in a model on the GPUs, with nothing to train.

    XTuner builds in FP32 and keeps the FP32 copy of a frozen parameter; for the routed experts that does not fit. They
    are stored in BF16, and before the sharding: FSDP takes a copy of the shards when it shards a parameter.
    Prefetching keeps two layers unsharded at a time, 55 GB; one at a time is enough for a forward.
    """
    with torch.device("meta"):
        model = config.build()
    for name, parameter in model.named_parameters():
        if ".experts." in name:
            module_name, leaf = name.rsplit(".", 1)
            model.get_submodule(module_name).register_parameter(
                leaf, nn.Parameter(parameter.detach().to(torch.bfloat16), requires_grad=False)
            )
    model.fully_shard(
        fsdp_config=FSDPConfig(
            param_dtype=torch.bfloat16,
            reduce_dtype=torch.float32,
            torch_compile=False,
            requires_grad=False,
            ep_size=config.ep_size,
        )
    )
    for layer in model.layers.values():
        layer.set_modules_to_forward_prefetch([])
    model.set_modules_to_forward_prefetch([])
    started = time.perf_counter()
    loaded, unloaded, missing = model.from_hf(cropped, strict=True)
    print(
        f"[rank {dist.get_rank()}] loaded {len(loaded)} tensors strictly in {time.perf_counter() - started:.0f} s, "
        f"peak memory {torch.cuda.max_memory_allocated() / 2**30:.1f} GB",
        flush=True,
    )
    assert not unloaded and not missing, (sorted(unloaded)[:5], sorted(missing)[:5])
    return model


def _forward(model, ids, backend):
    """The logits of one sequence, from the torch path or from the kernel
    path."""
    for module in model.modules():
        if isinstance(getattr(module, "config", None), CSA2Config):
            module.config.sparse_attn_backend = backend
    context = SequenceContext.from_input_ids((torch.tensor([ids], device="cuda"),), device="cuda")
    torch.cuda.synchronize()
    started = time.perf_counter()
    with torch.no_grad():
        logits = model(context, None).logits
    torch.cuda.synchronize()
    if isinstance(logits, DTensor):
        logits = logits.to_local()
    print(
        f"[rank {dist.get_rank()}] forward {backend} on {len(ids)} tokens: {time.perf_counter() - started:.1f} s",
        flush=True,
    )
    return logits[0].float()


def _agree(left, right):
    """Cosine, relative L2 and top-1 agreement of two tensors of logits,
    compared on the CPU: in double precision they are several times the size of
    the GPU tensors."""
    left, right = left.cpu().double(), right.cpu().double()
    cosine = float(F.cosine_similarity(left.flatten(), right.flatten(), dim=0))
    relative = float((left - right).norm() / right.norm())
    same = float((left.argmax(-1) == right.argmax(-1)).double().mean())
    return cosine, relative, same


def _nll(logits, ids):
    """The mean negative log-likelihood of the tokens of a sequence, given the
    tokens before them."""
    return float(F.cross_entropy(logits[:-1], torch.tensor(ids[1:], device=logits.device)))


class _Audit:
    """What one forward hands to every layer and what the layer answers, for
    the layer-by-layer checks.

    Installed on a model with :meth:`install`, read while the forward's inputs are still there, and
    removed with :meth:`remove`. When a replay backend is specified, the attention of every layer
    is replayed on the same inputs inside its forward.
    """

    def __init__(self, model, replay_backend):
        self.model = model
        self.replay_backend = replay_backend
        self.gate = {}
        self.combined = {}
        self.attention = []
        self.write_back = []
        self.write_back_counts: Counter[int] = Counter()
        self._inside = False
        self._layers = []
        self._hooks = []

    def install(self):
        for index, wrapped in enumerate(self.model.layers.values()):
            # CheckpointWrapper forwards reads, but assigning _hc_post on it would shadow the decoder's function.
            layer = getattr(wrapped, "_checkpoint_wrapped_module", wrapped)
            original_gate = layer.gate.forward
            original_post = layer.dispatcher.combine_postprocess
            # Each layer selects its write-back function at construction time.
            original_hc_post = layer._hc_post

            def audited_hc_post(
                x: torch.Tensor,
                residual: torch.Tensor,
                post: torch.Tensor,
                comb: torch.Tensor,
                _index: int = index,
                _original: Callable[..., torch.Tensor] = original_hc_post,
            ) -> torch.Tensor:
                production = _original(x, residual, post, comb)
                reference = _hc_post_eager(x, residual, post, comb)
                self.write_back.append(float(_relative_l2(production, reference).max()))
                self.write_back_counts[_index] += 1
                return production

            def gate_forward(
                self_gate,
                hidden_states,
                rollout_routed_experts=None,
                image_mask=None,
                _index=index,
                _original=original_gate,
                **gate_kwargs,
            ):
                result = _original(hidden_states, rollout_routed_experts, image_mask=image_mask, **gate_kwargs)
                self.gate[_index] = (hidden_states, result)
                return result

            def combine_postprocess(*args, _index=index, _original=original_post, **kwargs):
                result = _original(*args, **kwargs)
                self.combined[_index] = result["hidden_states"]
                return result

            layer.gate.forward = types.MethodType(gate_forward, layer.gate)
            layer.dispatcher.combine_postprocess = combine_postprocess
            layer._hc_post = audited_hc_post
            self._layers.append((layer, original_gate, original_post, original_hc_post))
            if self.replay_backend is not None:
                self._hooks.append(layer.self_attn.register_forward_hook(self._replay, with_kwargs=True))
        return self

    def _replay(self, module, args, kwargs, output):
        """Run the attention of one layer again with the other backend, on the
        inputs it just had."""
        if self._inside:
            return None
        self._inside = True
        try:
            hidden_states = args[0] if args else kwargs["hidden_states"]
            call = dict(
                position_embeddings=kwargs["position_embeddings"],
                seq_ctx=kwargs["seq_ctx"],
                csa2_state=kwargs["csa2_state"],
            )
            values = {}
            for backend in (TORCH, self.replay_backend):
                module.config.sparse_attn_backend = backend
                replay = module(hidden_states, **call)
                values[backend] = {
                    key: _plain(replay[key]).detach().float() for key in ("projected_output", "raw_output")
                }
            module.config.sparse_attn_backend = TORCH
            reference = values[TORCH]
            moved = values[self.replay_backend]
            projected = float(
                (moved["projected_output"] - reference["projected_output"]).norm()
                / reference["projected_output"].norm()
            )
            raw = float((moved["raw_output"] - reference["raw_output"]).norm() / reference["raw_output"].norm())
            # With the torch backend the forward itself runs the reference: the replay has to repeat it.
            same = torch.equal(values[TORCH]["projected_output"], _plain(output["projected_output"]).float())
            self.attention.append((projected, raw, same))
        finally:
            self._inside = False
        return None

    def remove(self):
        for hook in self._hooks:
            hook.remove()
        for layer, original_gate, original_post, original_hc_post in self._layers:
            layer.gate.forward = original_gate
            layer.dispatcher.combine_postprocess = original_post
            layer._hc_post = original_hc_post
        self._hooks.clear()
        self._layers.clear()


class TestWriteBackAudit:
    """检查逐层 mHC 写回审计的覆盖范围和清理行为。"""

    @pytest.mark.parametrize("reference_numerics", [False, True])
    def test_write_back_is_checked_only_during_the_audited_forward(self, reference_numerics: bool) -> None:
        # 每层的注意力、前馈各写回一次，移除审计后再次前向不应产生新记录。
        from .test_deepseek_v41_moe import build, seq_ctx, tiny_config

        torch.manual_seed(0)
        model = build(tiny_config(reference_numerics=reference_numerics)).eval()
        # Match the released model: checkpoint every layer except the last.
        for key in list(model.layers)[:-1]:
            model.layers[key] = apply_activation_checkpointing(model.layers[key])
        context, _ = seq_ctx()
        with torch.no_grad(), torch_moe_path():
            audit = _Audit(model, replay_backend=None).install()
            try:
                logits = model(context, None).logits
            finally:
                audit.remove()
            assert len(audit.write_back) == 2 * len(model.layers)
            assert audit.write_back_counts == {i: 2 for i in range(len(model.layers))}
            assert max(audit.write_back) <= WRITE_BACK_MAX_RELATIVE_L2
            assert torch.equal(model(context, None).logits, logits)
            assert len(audit.write_back) == 2 * len(model.layers)


needs_release = unittest.skipUnless(os.environ.get(RELEASED_WEIGHTS), "needs the released weights on the shared disk")


@needs_release
@pytest.mark.gpu
class TestReleasedWeights(DeterministicDDPTestCase):
    """The first fifteen layers of the release load strictly and run a forward
    that is right layer by layer."""

    @property
    def world_size(self) -> int:
        return int(os.getenv("XTUNER_TEST_WORLD_SIZE", "8"))

    def test_fifteen_layers_load_and_forward(self):
        self.create_pg("cuda")
        rank = dist.get_rank()
        source = Path(os.environ[RELEASED_WEIGHTS])

        # Rank 0 crops the checkpoint; the others read the directory it names.
        cropped = [None]
        if rank == 0:
            cropped[0] = Path(tempfile.mkdtemp(prefix="deepseek_v41_cropped_")) / "crop"
            print(f"[rank 0] cropped {_crop(source, cropped[0], LAYERS)} keys of {LAYERS} layers", flush=True)
        dist.broadcast_object_list(cropped, src=0)
        # The barriers of the test go over gloo, with a timeout. A rank that fails inside a check then
        # leaves the others after that timeout, with its traceback printed, instead of leaving every rank
        # inside a collective of NCCL for ten minutes.
        rendezvous = dist.new_group(backend="gloo", timeout=timedelta(seconds=300))
        self._rendezvous(rendezvous)
        cropped = cropped[0]
        assert cropped is not None
        try:
            self._load_and_forward(cropped, rank, rendezvous)
        except BaseException:
            traceback.print_exc()
            raise
        finally:
            self._rendezvous(rendezvous)
            if rank == 0:
                shutil.rmtree(cropped.parent, ignore_errors=True)

    @staticmethod
    def _rendezvous(group):
        try:
            dist.barrier(group=group)
        except Exception as exc:  # noqa: BLE001
            print(f"[rank {dist.get_rank()}] barrier gave up: {type(exc).__name__}: {exc}", flush=True)

    def _load_and_forward(self, cropped, rank, rendezvous):
        config = DeepseekV41Config.from_hf(cropped)
        assert config.num_hidden_layers == LAYERS and config.attention.sparse_attn_backend == TORCH
        config.ep_size = int(os.environ.get(EP_SIZE, "8"))
        model = _frozen_model(cropped, config)

        # What was loaded is what the release has, decoded here again.
        loader = HFCheckpointLoader(str(cropped))
        for name, key in SAMPLED:
            _check_rows(model, loader, name, key)
        experts = torch.tensor(sum(_check_expert(model, loader, expert) for expert in (0, 191, 383)), device="cuda")
        dist.all_reduce(experts)
        assert int(experts) == 3, "each expert lies in the shard of one rank"
        _check_engram_rows(model, loader, rank)
        del loader
        print(f"[rank {rank}] the sampled tensors and the Engram rows equal the released ones", flush=True)

        # The forward: the prompt, and its tokens repeated to a length at which the attention is sparse.
        token_ids = AutoTokenizer.from_pretrained(str(cropped), trust_remote_code=False)(PROMPT)["input_ids"]
        short = token_ids[:MAX_SHORT]
        long = (token_ids * (LONG // len(token_ids) + 1))[:LONG]
        assert 0 < len(short) <= MAX_SHORT and len(long) == LONG and long[: len(short)] == short

        # The audited forward runs the torch backend; the routed experts are compared by a loop that is
        # collective under expert parallelism, on every rank, while the inputs are still there.
        audit = _Audit(model, KERNEL).install()
        try:
            torch_logits = _forward(model, short, TORCH)
        finally:
            audit.remove()
        self.assertEqual(len(audit.attention), LAYERS)
        self.assertEqual(len(audit.write_back), 2 * LAYERS)
        self.assertEqual(audit.write_back_counts, {i: 2 for i in range(LAYERS)})
        print(
            f"[rank {rank}] attention={len(audit.attention)} gate={len(audit.gate)} combined={len(audit.combined)} "
            f"write_back={len(audit.write_back)} max_write_back_relative_l2={max(audit.write_back):.6e}",
            flush=True,
        )
        routed = [
            plain_routed_experts(layer, audit.gate[index][0], audit.gate[index][1], reduce=config.ep_size > 1)
            for index, layer in enumerate(model.layers.values())
        ]

        # The same forward twice gives the same logits, and the logits are finite.
        _same(f"{TORCH}: the forward twice", _forward(model, short, TORCH), torch_logits)
        kernel_logits = _forward(model, short, KERNEL)
        _same(f"{KERNEL}: the forward twice", _forward(model, short, KERNEL), kernel_logits)
        for backend, value in ((TORCH, torch_logits), (KERNEL, kernel_logits)):
            assert bool(torch.isfinite(value).all()), backend

        # Every layer, the routed experts as produced against the plain loop.
        worst_routed, worst_attention = 0.0, 0.0
        for index, layer in enumerate(model.layers.values()):
            difference = _relative_l2(_plain(audit.combined[index]).cpu(), routed[index].cpu())
            worst_routed = max(worst_routed, float(difference.max()))
            projected, raw, same = audit.attention[index]
            worst_attention = max(worst_attention, projected)
            self.assertTrue(same, f"layer {index}: the torch replay is not the forward")
            if rank == 0:
                print(
                    f"layer {index:2d}: routed experts {float(difference.max()):.3e} / {float(difference.mean()):.3e} "
                    f"(max / mean over tokens); attention kernel against torch {projected:.3e} projected, "
                    f"{raw:.3e} raw",
                    flush=True,
                )
        self.assertLessEqual(worst_routed, ROUTED_EXPERTS_MAX_RELATIVE_L2, "routed experts against the plain loop")
        self.assertLessEqual(worst_attention, ATTENTION_BACKENDS_MAX_RELATIVE_L2, "attention kernel against torch")
        self.assertLessEqual(max(audit.write_back), WRITE_BACK_MAX_RELATIVE_L2, "fused mHC write-back against eager")

        # Reported, not judged: the router of the release is close to a tie for many tokens, so the two
        # backends and two lengths differ at the logits by the same amount as two runs of one backend
        # on inputs that differ by BF16 rounding. Every rank runs these forwards: the lookups and the
        # experts are collective.
        long_logits = {backend: _forward(model, long, backend) for backend in (TORCH, KERNEL)}
        short_logits = {TORCH: torch_logits, KERNEL: kernel_logits}
        if rank == 0:
            for backend in (TORCH, KERNEL):
                cosine, relative, same = _agree(long_logits[backend][: len(short)], short_logits[backend])
                print(
                    f"reported, prefix of {LONG} against {len(short)} tokens, {backend}: cosine {cosine:.6f}, "
                    f"relative L2 {relative:.2e}, same top-1 {same:.4f}",
                    flush=True,
                )
            for length, values in ((len(short), short_logits), (LONG, long_logits)):
                cosine, relative, same = _agree(values[KERNEL], values[TORCH])
                print(
                    f"reported, kernel against torch, {length} tokens: cosine {cosine:.6f}, "
                    f"relative L2 {relative:.2e}, same top-1 {same:.4f}",
                    flush=True,
                )
            # An observation, not a criterion: a model cut after fifteen layers is not the released model.
            chance = float(torch.log(torch.tensor(float(torch_logits.shape[-1]))))
            print(
                f"reported, mean NLL of the prompt over {len(short)} tokens: torch {_nll(torch_logits, short):.3f}, "
                f"kernel {_nll(kernel_logits, short):.3f}, chance {chance:.3f}; "
                f"peak memory {torch.cuda.max_memory_allocated() / 2**30:.1f} GB",
                flush=True,
            )
        del long_logits
        self._rendezvous(rendezvous)


def _reference_model(cropped, tokenizer):
    """AutoModel's model of the cropped checkpoint: eager, FP32, on the CPU,
    weights not loaded.

    Fewer layers with the released schedules as they are, the way both implementations read the
    file. The reference random-initializes the 98-billion-element Engram table twice, twenty minutes
    each on one CPU thread; the tables are copied from XTuner by :func:`_copy_tables`, so their
    initialization is switched off here.
    """
    import inspect

    import nemo_automodel.components.models.qwen3_8_flash_next.engram as reference_engram_tables
    from nemo_automodel.components.models.common import BackendConfig

    from xtuner._testing.deepseek_v41_automodel import load_automodel_deepseek_v41

    reference = load_automodel_deepseek_v41()
    backend = BackendConfig(
        attn="eager", linear="torch", rms_norm="torch_fp32", experts="torch_mm", dispatcher="torch"
    )
    text = json.loads((cropped / "config.json").read_text())["text_config"]
    parameters = inspect.signature(reference.config.DeepseekV41TextConfig.__init__).parameters
    known = {key: value for key, value in text.items() if key in parameters}
    table_class = reference_engram_tables.Qwen3_8_FlashNextOwnerShardedEmbedding
    original = table_class.reset_parameters
    table_class.reset_parameters = lambda self: None
    try:
        theirs = reference.model.DeepseekV41ForCausalLM(
            reference.config.DeepseekV41Config(
                vision_config=reference.config.DeepseekV41VisionConfig(num_hidden_layers=0),
                text_config=reference.config.DeepseekV41TextConfig(**known),
            ),
            backend=backend,
            tokenizer=tokenizer,
        )
        theirs.to_empty(device="cpu")
        theirs.initialize_weights(torch.device("cpu"), dtype=torch.float32)
    finally:
        table_class.reset_parameters = original
    return theirs


def _copy_tables(reference, mine):
    """Give the reference the Engram tables XTuner loaded, in BF16: the
    released values are exact in it, and the reference casts the rows it looks
    up to the dtype of the hidden states."""
    copied = 0
    for name, parameter in reference.named_parameters():
        if name.endswith("engram.embed.weight"):
            parameter.data = parameter.data.to(torch.bfloat16)
            parameter.data.copy_(mine.layers[name.split(".")[2]].engram.embed.weight.detach())
            copied += 1
    return copied


def _load_released(reference, cropped):
    """Load the cropped checkpoint into the reference through its own
    checkpoint adapter.

    Returns:
        list[str]: What the checkpoint did not have, the tables aside.
    """
    loader = HFCheckpointLoader(str(cropped))
    checkpoint = {
        key: loader.load(key)
        for key in loader.weight_map
        if not key.endswith(("engram.embed.weight", "engram.embed.scale"))
    }
    incompatible = reference.load_state_dict(reference.state_dict_adapter.from_hf(checkpoint), strict=False)
    assert not incompatible.unexpected_keys, incompatible.unexpected_keys
    others = [name for name in incompatible.missing_keys if not name.endswith(("engram.embed.weight", "bias_vl"))]
    assert not others, others  # the tables were copied by hand, the image-token bias is not built
    return incompatible.missing_keys


def _perturbed_embedding(module, noise):
    """A forward hook that adds a relative perturbation of ``noise`` to the
    output of an embedding, the same for the same seed."""
    generator = torch.Generator().manual_seed(1234)

    def hook(module, args, output):
        if noise:
            scale = output.float().std() * noise
            return (output.float() + scale * torch.randn(output.shape, generator=generator)).to(output.dtype)
        return None

    return hook


@needs_release
@unittest.skipUnless(automodel_deepseek_v41_available(), "the AutoModel DeepSeek-V4.1 reference is not importable")
@pytest.mark.gpu
class TestLayerZeroAgainstAutoModel(DeterministicDDPTestCase):
    """Layer 0 of the release against AutoModel in FP32, at the released
    widths."""

    @property
    def world_size(self) -> int:
        return 1

    def test_layer_zero_in_fp32(self):
        self.create_pg("cuda")
        source = Path(os.environ[RELEASED_WEIGHTS])
        root = Path(tempfile.mkdtemp(prefix="deepseek_v41_layer_zero_"))
        cropped = root / "crop"
        try:
            _crop(source, cropped, 1)
            self._compare(cropped)
        finally:
            shutil.rmtree(root, ignore_errors=True)

    def _compare(self, cropped):
        tokenizer = AutoTokenizer.from_pretrained(str(cropped), trust_remote_code=False, use_fast=True)
        ids = tokenizer(PROMPT)["input_ids"][:MAX_SHORT]
        context = SequenceContext.from_input_ids((torch.tensor([ids], device="cuda"),), device="cuda")

        # XTuner with plain parameters in FP32; the experts run their plain-torch loop, the only FP32
        # MoE path.
        config = DeepseekV41Config.from_hf(cropped)
        assert config.num_hidden_layers == 1 and config.engram.layer_ids[0] >= 1
        with patch("torch.cuda.Stream"), torch.device("meta"):
            mine = config.build()
        for module in mine.modules():
            if any(parameter.is_meta for parameter in module.parameters(recurse=False)):
                module.to_empty(device="cuda")
        loaded, unloaded, missing = mine.from_hf(cropped, strict=True)
        assert not unloaded and not missing
        with torch.no_grad(), torch_moe_path():
            mine_logits = mine(context, None).logits[0].float().cpu()
        del mine, loaded
        # The memory comes back with a collection: the modules hold each other in reference cycles.
        gc.collect()
        torch.cuda.empty_cache()

        # AutoModel, eager and FP32, from the released tensors through its own checkpoint adapter.
        theirs = _reference_model(cropped, tokenizer)
        _copy_tables(theirs, None)
        _load_released(theirs, cropped)
        theirs.to("cuda")
        with torch.no_grad():
            theirs_logits = theirs(
                torch.tensor([ids], device="cuda"),
                position_ids=context.position_ids,
                attention_mask=context.mask.long(),
            ).logits[0]
            theirs_logits = theirs_logits.float().cpu()

        # In double: twenty million logits of size 20 lose a 1e-4 to an FP32 norm.
        cosine, relative, _ = _agree(mine_logits, theirs_logits)
        print(
            f"layer 0 in FP32 against AutoModel, {len(ids)} tokens: relative L2 {relative:.3e}, cosine {cosine:.9f}, "
            f"largest |difference| {float((mine_logits - theirs_logits).abs().max()):.3e}; NLL XTuner "
            f"{_nll(mine_logits, ids):.3f}, AutoModel {_nll(theirs_logits, ids):.3f}",
            flush=True,
        )
        self.assertLessEqual(relative, REFERENCE_MAX_RELATIVE_L2)


@contextmanager
def _threads(count):
    """Run the block with ``count`` threads, then give the process its count
    back."""
    before = torch.get_num_threads()
    torch.set_num_threads(count)
    try:
        yield
    finally:
        torch.set_num_threads(before)


def _by_id(experts, weights):
    """The experts of every token in the order of their ID, and the weights in
    that order."""
    order = experts.sort(-1).indices
    return experts.gather(1, order), weights.gather(1, order)


def _moved(before, after):
    """Per layer, the tokens whose set of experts differs between two
    routings."""
    if before is None or after is None:
        return "not captured"
    return [int((a[0].sort(-1).values != b[0].sort(-1).values).any(-1).sum()) for a, b in zip(before, after)]


def _layer_distances(before, after):
    """Per layer, the relative L2 of the streams a layer was given and of the
    streams it left, and the tokens whose streams it left differ by more than
    1e-3."""
    rows = []
    for (mine_in, mine_out), (theirs_in, theirs_out) in zip(before, after):
        per_token = (mine_out.double() - theirs_out.double()).flatten(1).norm(dim=1)
        rows.append(
            [
                float((mine_in.double() - theirs_in.double()).norm() / theirs_in.double().norm()),
                float(per_token.norm() / theirs_out.double().flatten(1).norm(dim=1).norm()),
                int((per_token / theirs_out.double().flatten(1).norm(dim=1) > 1e-3).sum()),
            ]
        )
    return rows


def _experts_of(result):
    """The experts every router of a recorded forward selected, ``[tokens,
    topk]`` each."""
    return [route[0] for route in result.routes]


def _shown(rows):
    """Numbers for a line of output."""
    return [[f"{value:.1e}" if isinstance(value, float) else value for value in row] for row in rows]


@contextmanager
def _bypassed_quantizers():
    """Run the block with the quantizers of the KV cache replaced by the
    identity, on both sides.

    A quantizer rounds to a grid. A value that rounding moves across an edge of the grid changes by a whole step, so
    two forwards that differ by rounding alone differ in the values the attention reads.
    """
    import nemo_automodel.components.models.deepseek_v41.attention as reference_attention

    import xtuner.v1.module.attention.csa2.attention as xtuner_attention
    import xtuner.v1.module.attention.csa2.indexer as xtuner_indexer

    def bypass(values, *, format, block_size):
        return values

    modules = (reference_attention, xtuner_attention, xtuner_indexer)
    saved = [module.quantize_cache for module in modules]
    try:
        for module in modules:
            module.quantize_cache = bypass
        yield
    finally:
        for module, quantizer in zip(modules, saved):
            module.quantize_cache = quantizer


@contextmanager
def _recorded_quantizers(record):
    """Run the block with every call of a quantizer of the cache of AutoModel recorded: what it was
    given, in which format, and what it answered."""
    import nemo_automodel.components.models.deepseek_v41.attention as reference_attention

    original = reference_attention.quantize_cache

    def recording(values, *, format, block_size):
        answer = original(values, format=format, block_size=block_size)
        record.append((values.clone(), format, block_size, answer.clone()))
        return answer

    reference_attention.quantize_cache = recording
    try:
        yield
    finally:
        reference_attention.quantize_cache = original


class _Comparison:
    """The forwards that compare the two implementations on the CPU, and what
    they record.

    A recording forward leaves what the routers were given and what they selected, what the quantizers of AutoModel
    were given and what they answered, and the streams every layer was given and left. The hooks are put on for one
    forward and taken off after it; the test sees that a forward is the same without them.
    """

    def __init__(self, mine, theirs, ids, context):
        self.mine = mine
        self.theirs = theirs
        self.ids = ids
        self.context = context
        self.selected = {"xtuner": [], "reference": []}
        self.streams = {"xtuner": [], "reference": []}
        self.given = []
        self.quantized = []
        self._gate_forwards = {layer: layer.gate.forward for layer in mine.layers.values()}
        self._gate_own = [layer for layer in self._gate_forwards if "forward" in layer.gate.__dict__]
        self._handles = []

    def _xtuner_gate(self, layer):
        original = self._gate_forwards[layer]

        def forward(gate, hidden_states, rollout_routed_experts=None, image_mask=None, **gate_kwargs):
            result = original(hidden_states, rollout_routed_experts, image_mask=image_mask, **gate_kwargs)
            self.selected["xtuner"].append((result["topk_ids"].clone(), result["topk_weights"].clone()))
            return result

        return types.MethodType(forward, layer.gate)

    def _xtuner_layer(self, module, args, kwargs, output):
        given = args[0] if args else kwargs["hidden_states"]
        self.streams["xtuner"].append((given.clone(), output["hidden_states"].clone()))

    def _reference_gate_input(self, module, args, kwargs):
        self.given.append((args[0] if args else kwargs["x"]).clone())

    def _reference_gate_output(self, module, args, output):
        weights, experts = output[0], output[1]
        assert weights.is_floating_point() and not experts.is_floating_point()
        self.selected["reference"].append((experts.clone(), weights.clone()))

    def _reference_layer(self, module, args, output):
        self.streams["reference"].append((args[0].clone(), output[0].clone()))

    def _hooks(self, on):
        if on:
            for layer in self.mine.layers.values():
                layer.gate.forward = self._xtuner_gate(layer)
                self._handles.append(layer.register_forward_hook(self._xtuner_layer, with_kwargs=True))
            for block in self.theirs.model.layers.values():
                gate = block.ffn.gate
                self._handles.append(gate.register_forward_pre_hook(self._reference_gate_input, with_kwargs=True))
                self._handles.append(gate.register_forward_hook(self._reference_gate_output))
                self._handles.append(block.register_forward_hook(self._reference_layer))
        elif self._handles:  # nothing to take off when none was put on
            # The wrapper went into the dictionary of the instance: the gate is given back what it had.
            for layer, original in self._gate_forwards.items():
                if layer in self._gate_own:
                    layer.gate.forward = original
                else:
                    del layer.gate.forward
            for handle in self._handles:
                handle.remove()
            self._handles.clear()

    def forward(self, name, noise=0.0, capture=False, chosen=None, bypass=False, record=False):
        """One forward of one implementation.

        Args:
            name (str): ``"xtuner"`` or ``"reference"``.
            noise (float): A perturbation of the embedding, relative, see :func:`_perturbed_embedding`.
            capture (bool): Record the routings, the streams of every layer, and for AutoModel what
                its routers were given.
            chosen (list | None): The experts of every layer, ``[tokens, topk]`` each. The routers of
                XTuner are given them instead of selecting, the way the rollout of RL does.
            bypass (bool): Run with the quantizers of the cache replaced by the identity, on both
                sides.
            record (bool): For AutoModel, record what its quantizers were given and what they
                answered.

        Returns:
            types.SimpleNamespace: The logits and what was recorded; the count of threads.
        """
        mine = name == "xtuner"
        model = self.mine if mine else self.theirs
        embedding = self.mine.embed_tokens if mine else self.theirs.model.embed_tokens
        self.selected[name].clear()
        self.streams[name].clear()
        self.given.clear()
        self.quantized.clear()
        self._hooks(capture)
        handle = embedding.register_forward_hook(_perturbed_embedding(embedding, noise))
        self.context.rollout_routed_experts = None if chosen is None else torch.stack(chosen, dim=1).long()
        try:
            with (
                torch.no_grad(),
                _bypassed_quantizers() if bypass else nullcontext(),
                _recorded_quantizers(self.quantized) if record else nullcontext(),
            ):
                # XTuner's routed experts run their plain-torch loop: the only FP32 MoE path.
                if mine:
                    with torch_moe_path():
                        logits = model(self.context, None).logits[0]
                else:
                    logits = model(
                        self.ids, position_ids=self.context.position_ids, attention_mask=self.context.mask.long()
                    ).logits[0]
        finally:
            self.context.rollout_routed_experts = None
            handle.remove()
            self._hooks(False)
        routes = [tuple(value.clone() for value in route) for route in self.selected[name]] if capture else None
        return SimpleNamespace(
            logits=logits.float().clone(),
            routes=routes,
            inputs=list(self.given) if capture else None,
            layers=list(self.streams[name]) if capture else None,
            quantized=list(self.quantized),
            threads=torch.get_num_threads(),
        )

    def routers_on_the_inputs(self, reference):
        """The routers of XTuner on the inputs those of AutoModel were given in
        ``reference``.

        Returns:
            list: Per layer, the tokens whose set of experts differs and the relative L2 of the
            weights of the experts, each in the order of the expert ID.
        """
        router = []
        for index, layer in enumerate(self.mine.layers.values()):
            x = reference.inputs[index]
            assert x.ndim == 2 and x.dtype == torch.float32, x.shape
            with torch.no_grad():
                result = layer.gate(x.unsqueeze(0))
            mine_ids, mine_weights = _by_id(result["topk_ids"], result["topk_weights"])
            theirs_ids, theirs_weights = _by_id(*reference.routes[index])
            router.append(
                (
                    int((mine_ids != theirs_ids).any(-1).sum()),
                    float((mine_weights - theirs_weights).norm() / theirs_weights.norm()),
                )
            )
        return router

    def quantizers_on_the_inputs(self, reference):
        """The quantizers of XTuner on what those of AutoModel were given in
        ``reference``.

        Returns:
            list: Per call, the values that differ, how many values there are, the format and the
            block size.
        """
        quantizer = []
        for values, format, block_size, answer in reference.quantized:
            with torch.no_grad():
                mine_answer = quantize_cache(values, format=format, block_size=block_size)
            quantizer.append((int((mine_answer != answer).sum()), values.numel(), format, block_size))
        return quantizer


@needs_release
@unittest.skipUnless(automodel_deepseek_v41_available(), "the AutoModel DeepSeek-V4.1 reference is not importable")
@unittest.skipUnless(
    os.environ.get(CPU_REFERENCE), f"half an hour of CPU and about 900 GB of memory: set {CPU_REFERENCE}"
)
class TestFourLayersAgainstAutoModelOnCPU(unittest.TestCase):
    """Four layers of the release against AutoModel in FP32 on the CPU: the discrete parts on the same
    input, the rest given the same decisions.

    The layers are the window-only layer, the Engram layer, the first Full layer with its compressor,
    indexer and main KV, and the layer that reuses the index keys.

    A router and a quantizer decide on which side of an edge a value lies, and the logits follow
    that decision. So with the released weights two forwards that differ by rounding alone can
    differ at the logits by more than the limit of the tiny comparison: XTuner against AutoModel
    is 4.2e-4 with the default threads of the process and 1.1e-5 with 128 threads, with the same
    experts selected (reported). So the two are compared on the same input, and the rest is
    compared with the decisions given:

    - on the input AutoModel's router had, the router of XTuner selects the same experts with the
      same weights;
    - on what the quantizers of the cache of AutoModel were given, the quantizers of XTuner give
      the same values, bitwise: the FP8 of the window KV, the MXFP4 of the indexer, the NVFP4 of
      the main KV;
    - given the experts AutoModel selected, with the quantizers bypassed on both sides, the four
      layers of XTuner give logits within the limit of the tiny FP32 comparison of AutoModel's,
      without a perturbation and under one given to both.

    Reported, not judged: the forwards with everything on, with the distances of the streams layer
    by layer; the same with other thread counts; what the perturbation does to each implementation
    on its own. The hooks must not change a forward.
    """

    def test_four_layers_in_fp32(self):
        source = Path(os.environ[RELEASED_WEIGHTS])
        root = Path(tempfile.mkdtemp(prefix="deepseek_v41_four_layers_"))
        cropped = root / "crop"
        try:
            _crop(source, cropped, 4)
            self._compare(cropped)
        finally:
            shutil.rmtree(root, ignore_errors=True)

    def _compare(self, cropped):
        tokenizer = AutoTokenizer.from_pretrained(str(cropped), trust_remote_code=False, use_fast=True)
        short = tokenizer(PROMPT)["input_ids"][:MAX_SHORT]
        ids = torch.tensor([short])
        context = SequenceContext.from_input_ids((ids,), device="cpu")

        # XTuner on the CPU, plain parameters; the Engram tables in BF16, 196 GB instead of 393 GB.
        config = DeepseekV41Config.from_hf(cropped)
        assert config.num_hidden_layers == 4
        with patch("torch.cuda.Stream"), torch.device("meta"):
            mine = config.build()
        for layer_id in config.engram.layer_ids:
            if layer_id < 4:
                table = mine.layers[str(layer_id)].engram.embed
                table.register_parameter("weight", nn.Parameter(table.weight.detach().to(torch.bfloat16)))
        for module in mine.modules():
            if any(parameter.is_meta for parameter in module.parameters(recurse=False)):
                module.to_empty(device="cpu")
        with (
            patch("xtuner.v1.model.base.profile_time_and_memory", lambda *_args, **_kwargs: nullcontext()),
            patch("torch.accelerator.synchronize", lambda *_args, **_kwargs: None),
        ):
            loaded, unloaded, missing = mine.from_hf(cropped, strict=True)
        assert not unloaded and not missing
        theirs = _reference_model(cropped, tokenizer)
        assert _copy_tables(theirs, mine) == 1
        _load_released(theirs, cropped)
        compare = _Comparison(mine, theirs, ids, context)
        print(
            f"[cpu4] four layers on the CPU, {len(short)} tokens: {torch.get_num_threads()} threads, "
            f"deterministic algorithms {torch.are_deterministic_algorithms_enabled()}",
            flush=True,
        )

        # Everything on, each implementation with its own routing. Without and with the hooks.
        mine_plain = compare.forward("xtuner")
        theirs_plain = compare.forward("reference")
        mine_base = compare.forward("xtuner", capture=True)
        theirs_base = compare.forward("reference", capture=True, record=True)
        assert len(mine_base.routes) == len(theirs_base.routes) == len(theirs_base.inputs) == 4

        # The routers and the quantizers on the inputs AutoModel's were given.
        with torch.no_grad():
            router = compare.routers_on_the_inputs(theirs_base)
            quantizer = compare.quantizers_on_the_inputs(theirs_base)
        for index, (tokens, weights) in enumerate(router):
            print(
                f"[cpu4] router of layer {index} on the input AutoModel's had: tokens whose set of experts "
                f"differs {tokens}, weights relative L2 {weights:.3e}",
                flush=True,
            )
        kinds = Counter((kind, block) for _, _, kind, block in quantizer)
        print(
            f"[cpu4] quantizers of the cache on what AutoModel's were given: {len(quantizer)} calls, "
            f"{sum(values for _, values, _, _ in quantizer)} values; "
            + "; ".join(
                f"{kind} in blocks of {block}: {calls} calls" for (kind, block), calls in sorted(kinds.items())
            )
            + f"; values that differ {sum(different for different, *_ in quantizer)}",
            flush=True,
        )

        # Given the experts of AutoModel, the quantizers bypassed on both sides: without and under the
        # perturbation.
        theirs_smooth = compare.forward("reference", bypass=True, capture=True)
        mine_smooth = compare.forward("xtuner", bypass=True, chosen=_experts_of(theirs_smooth), capture=True)
        theirs_smooth_moved = compare.forward("reference", bypass=True, capture=True, noise=PERTURBATION)
        mine_smooth_moved = compare.forward(
            "xtuner", bypass=True, chosen=_experts_of(theirs_smooth_moved), noise=PERTURBATION
        )
        smooth_cosine, smooth, _ = _agree(mine_smooth.logits, theirs_smooth.logits)  # in double, see layer 0
        _, smooth_moved, _ = _agree(mine_smooth_moved.logits, theirs_smooth_moved.logits)
        smooth_distances = _shown(_layer_distances(mine_smooth.layers, theirs_smooth.layers))
        print(
            f"[cpu4] given the experts of AutoModel, quantizers bypassed: cosine {smooth_cosine:.9f}, relative L2 "
            f"{smooth:.3e}, largest |difference| "
            f"{float((mine_smooth.logits.double() - theirs_smooth.logits.double()).abs().max()):.3e}; "
            f"per layer [given, left, tokens past 1e-3] {smooth_distances}",
            flush=True,
        )
        print(
            f"[cpu4] the same under the perturbation: relative L2 {smooth_moved:.3e}; tokens of AutoModel whose "
            f"set of experts moved, per layer {_moved(theirs_smooth.routes, theirs_smooth_moved.routes)}",
            flush=True,
        )

        # Reported: everything on, under the perturbation; and with other thread counts.
        theirs_moved = compare.forward("reference", capture=True, noise=PERTURBATION)
        mine_moved = compare.forward("xtuner", capture=True, noise=PERTURBATION)

        def report(label, mine_result, theirs_result):
            """One line: two forwards with their own routing and quantizers, and where they part."""
            cosine, relative, same = _agree(mine_result.logits, theirs_result.logits)
            distances = (
                _shown(_layer_distances(mine_result.layers, theirs_result.layers))
                if mine_result.layers is not None
                else "not captured"
            )
            print(
                f"[cpu4] reported, {label}: XTuner against AutoModel, cosine {cosine:.6f}, relative L2 "
                f"{relative:.3e}, same top-1 {same:.4f}; tokens of {len(short)} whose set of experts differs, "
                f"per layer {_moved(mine_result.routes, theirs_result.routes)}; per layer [given, left, tokens "
                f"past 1e-3] {distances}; NLL XTuner {_nll(mine_result.logits, short):.3f}, "
                f"AutoModel {_nll(theirs_result.logits, short):.3f}",
                flush=True,
            )

        def report_own(name, before, after, label):
            """One line: a forward against another forward of the same implementation."""
            cosine, relative, same = _agree(after.logits, before.logits)
            print(
                f"[cpu4] reported, {name} {label} against its forward before: cosine {cosine:.6f}, relative L2 "
                f"{relative:.3e}, same top-1 {same:.4f}; tokens whose set of experts moved, per layer "
                f"{_moved(before.routes, after.routes)}",
                flush=True,
            )

        report(f"everything on, {torch.get_num_threads()} threads", mine_base, theirs_base)
        report("everything on, under the perturbation", mine_moved, theirs_moved)
        report_own("XTuner", mine_base, mine_moved, "under the perturbation")
        report_own("AutoModel", theirs_base, theirs_moved, "under the perturbation")
        for count in CPU_THREADS_REPORTED:
            with _threads(count):
                mine_again = compare.forward("xtuner", capture=True)
                theirs_again = compare.forward("reference", capture=True)
            report(f"everything on, {count} threads", mine_again, theirs_again)
            report_own("XTuner", mine_base, mine_again, f"with {count} threads")
            report_own("AutoModel", theirs_base, theirs_again, f"with {count} threads")

        # The criteria, declared before the run that judges them: the limits of the tiny FP32 comparison.
        self.assertEqual([tokens for tokens, _ in router], [0] * 4, "the routers select differently")
        self.assertLessEqual(max(weights for _, weights in router), REFERENCE_MAX_RELATIVE_L2, "the router weights")
        self.assertEqual({kind for _, _, kind, _ in quantizer}, {"fp8", "mxfp4", "nvfp4"}, "the formats covered")
        self.assertEqual(
            [different for different, *_ in quantizer], [0] * len(quantizer), "the quantizers of the cache"
        )
        self.assertLessEqual(smooth, REFERENCE_MAX_RELATIVE_L2, "given the experts, quantizers bypassed")
        self.assertLessEqual(smooth_moved, PERTURBED_MAX_RELATIVE_L2, "the same under the perturbation")
        # The hooks that record do not change a forward.
        self.assertTrue(torch.equal(mine_plain.logits, mine_base.logits), "the hooks change the forward of XTuner")
        self.assertTrue(
            torch.equal(theirs_plain.logits, theirs_base.logits), "the hooks change the forward of AutoModel"
        )


@unittest.skipUnless(automodel_deepseek_v41_available(), "the AutoModel DeepSeek-V4.1 reference is not importable")
class TestTheComparisonOnASmallModel(unittest.TestCase):
    """The comparison of the four layers, run on the tiny pair of the parity
    tests.

    The comparison needs the released weights for what it measures, not for running. On the tiny models, with weights
    that are the same on both sides and nothing close to a tie, every mode runs in seconds and has to give what it is
    meant to give.
    """

    def test_every_mode_runs_and_the_models_are_left_as_they_were(self):
        from nemo_automodel.components.models.common import BackendConfig

        # The parity test next to this file, under the name the runner gave it: the tests of this
        # directory are a package, so the file is not importable by its name alone.
        parity = importlib.import_module(".test_deepseek_v41_reference_parity", package=__package__)
        load_automodel_deepseek_v41, pair = parity.load_automodel_deepseek_v41, parity.pair

        backend = BackendConfig(
            attn="eager", linear="torch", rms_norm="torch_fp32", experts="torch_mm", dispatcher="torch"
        )
        theirs, mine, vocab = pair(load_automodel_deepseek_v41(), backend, True, seed=0)
        torch.manual_seed(0)
        ids = torch.randint(0, vocab, (1, 40))
        compare = _Comparison(mine, theirs, ids, SequenceContext.from_input_ids((ids,), device="cpu"))
        layers = len(mine.layers)

        plain = {name: compare.forward(name).logits for name in ("xtuner", "reference")}
        mine_base = compare.forward("xtuner", capture=True)
        theirs_base = compare.forward("reference", capture=True, record=True)
        self.assertEqual(
            (len(mine_base.routes), len(theirs_base.routes), len(theirs_base.inputs), len(mine_base.layers)),
            (layers,) * 4,
        )
        self.assertEqual(len(theirs_base.layers), layers)
        router = compare.routers_on_the_inputs(theirs_base)
        quantizer = compare.quantizers_on_the_inputs(theirs_base)
        self.assertEqual([tokens for tokens, _ in router], [0] * layers)
        self.assertEqual([different for different, *_ in quantizer], [0] * len(quantizer))
        self.assertEqual({kind for _, _, kind, _ in quantizer}, {"fp8", "mxfp4", "nvfp4"})
        self.assertEqual(_moved(mine_base.routes, theirs_base.routes), [0] * layers)
        self.assertEqual([row[2] for row in _layer_distances(mine_base.layers, theirs_base.layers)], [0] * layers)

        theirs_smooth = compare.forward("reference", bypass=True, capture=True)
        mine_smooth = compare.forward("xtuner", bypass=True, chosen=_experts_of(theirs_smooth), capture=True)
        theirs_moved = compare.forward("reference", capture=True, noise=PERTURBATION)
        mine_moved = compare.forward("xtuner", capture=True, noise=PERTURBATION)
        theirs_smooth_moved = compare.forward("reference", bypass=True, capture=True, noise=PERTURBATION)
        mine_smooth_moved = compare.forward(
            "xtuner", bypass=True, chosen=_experts_of(theirs_smooth_moved), capture=True, noise=PERTURBATION
        )
        for mine_result, theirs_result in (
            (mine_smooth, theirs_smooth),
            (mine_moved, theirs_moved),
            (mine_smooth_moved, theirs_smooth_moved),
        ):
            relative = _agree(mine_result.logits, theirs_result.logits)[1]
            self.assertLessEqual(relative, REFERENCE_MAX_RELATIVE_L2, relative)

        # The models are as they were: the logits of a forward without hooks again, no wrapper left
        # on a gate, the quantizers in place, the count of threads given back.
        for name in ("xtuner", "reference"):
            self.assertTrue(torch.equal(compare.forward(name).logits, plain[name]), name)
        self.assertEqual(compare._handles, [])
        self.assertTrue(all("forward" not in layer.gate.__dict__ for layer in mine.layers.values()))
        with _threads(1):
            compare.forward("xtuner", capture=True)
        self.assertEqual(torch.get_num_threads(), mine_base.threads)


if __name__ == "__main__":
    unittest.main()
