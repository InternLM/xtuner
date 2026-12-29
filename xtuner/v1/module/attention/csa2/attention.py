# Copyright (c) OpenMMLab. All rights reserved.
"""DeepSeek-V4.1 CSA² attention: own query and window KV, shared main KV, one
sink per head."""

from dataclasses import replace
from typing import Any, cast

import torch
import torch.nn as nn
import torch.nn.functional as F

from xtuner.v1.data_proto import SequenceContext
from xtuner.v1.module.attention.csa2.compressor import CSA2Compressor
from xtuner.v1.module.attention.csa2.config import CSA2Config
from xtuner.v1.module.attention.csa2.indexer import CSA2Indexer
from xtuner.v1.module.attention.csa2.rope import apply_tail_rope_cos_sin, rope_cos_sin
from xtuner.v1.module.attention.csa2.sequence import initial_state
from xtuner.v1.module.attention.csa2.sequence_parallel import all_gather_stretch
from xtuner.v1.module.attention.csa2.sparse import (
    compact_cudnn_topk_indices,
    plan_sparse_slots,
    sparse_attention,
)
from xtuner.v1.module.attention.csa2.state import CSA2State
from xtuner.v1.module.linear import build_linear
from xtuner.v1.module.rms_norm import RMSNorm
from xtuner.v1.ops.kv_cache_quant import quantize_cache
from xtuner.v1.utils.dtensor import materialize_full
from xtuner.v1.utils.init_weight import init_params


def _indexer_selection(indexer: "CSA2Indexer", hidden_states: torch.Tensor, **kwargs: Any) -> tuple[Any, ...]:
    """Run one frozen indexer call and return only its no-grad selection
    tensors.

    Used with :func:`reuse_during_recompute`: the frozen selection is identical on activation
    checkpoint replay, so it is computed once per forward instead of twice.
    """
    state = indexer(hidden_states, **kwargs)
    # Reindex layers receive index keys carried through the previous layer's checkpoint output,
    # which autograd wraps with requires_grad; the selection is frozen and non-differentiable, so
    # detach every selection tensor before returning it to the checkpoint frame.
    return tuple(
        tensor.detach() if isinstance(tensor, torch.Tensor) else tensor
        for tensor in (state.index_keys, state.topk_indices, state.candidates)
    )


def _plan_compact_slots(
    *,
    token_valid: torch.Tensor,
    seq_ids: torch.Tensor | None,
    position_ids: torch.Tensor,
    positions: torch.Tensor,
    window_size: int,
    window_length: int,
    topk_indices: torch.Tensor | None,
    kv_token_valid: torch.Tensor | None,
    kv_seq_ids: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Plan the sparse slots once per selection and compact them for cuDNN's
    backward."""
    slots = (
        plan_sparse_slots(
            token_valid=token_valid,
            seq_ids=seq_ids,
            position_ids=position_ids,
            positions=positions,
            window_size=window_size,
            window_length=window_length,
            topk_indices=topk_indices,
            kv_token_valid=kv_token_valid,
            kv_seq_ids=kv_seq_ids,
        )
        .to(torch.int32)
        .contiguous()
    )
    topk_idxs, topk_length = compact_cudnn_topk_indices(slots[0])
    return slots, topk_idxs, topk_length


class GroupedLinear(nn.Linear):
    """Block-diagonal grouped linear layer.

    The weight keeps the ``nn.Linear`` shape ``[n_groups * out_features_per_group,
    in_features_per_group]``; the forward runs one matmul per group.

    Args:
        in_features_per_group (int): Inputs of one group.
        out_features_per_group (int): Outputs of one group.
        n_groups (int): Number of groups.
    """

    def __init__(self, in_features_per_group: int, out_features_per_group: int, n_groups: int) -> None:
        super().__init__(in_features_per_group, n_groups * out_features_per_group, bias=False)
        self.n_groups = n_groups

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply the per-group projection.

        Args:
            x (torch.Tensor): Tensor of shape ``[..., n_groups, in_features_per_group]``.

        Returns:
            torch.Tensor: Tensor of shape ``[..., n_groups, out_features_per_group]``.
        """
        batch_shape = x.shape[:-2]
        d_in = x.shape[-1]
        d_out = self.out_features // self.n_groups
        weight = materialize_full(self.weight, name="wo_a").view(self.n_groups, d_out, d_in)
        y = torch.bmm(x.reshape(-1, self.n_groups, d_in).transpose(0, 1), weight.transpose(-1, -2))
        return y.transpose(0, 1).reshape(*batch_shape, self.n_groups, d_out)


class CSA2Attention(nn.Module):
    """Full-sequence CSA² attention of one decoder layer.

    The layer mode follows the layer schedule: a KV source computes the main KV of the following
    layers (Full mode), an index source replaces the selection, and every other layer reuses both
    (Reuse mode). A layer with compression ratio zero attends to its window only.

    Args:
        hidden_size (int): Model hidden size.
        layer_idx (int): Index of the decoder layer that owns the attention.
        config (CSA2Config): CSA² configuration of the stack.
    """

    def __init__(self, *, hidden_size: int, layer_idx: int, config: CSA2Config) -> None:
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.compress_ratio = config.compress_ratios[layer_idx]
        # One rotation per layer, shared by the queries, the window KV, the main KV and the
        # indexer. A compressed layer uses the compression base with the YaRN frequency
        # adjustment; a window-only layer uses the plain base without scaling.
        self.rope_theta = config.compress_rope_theta if self.compress_ratio else config.rope_theta
        self.rope_scaling = config.rope_scaling if self.compress_ratio else None
        self.num_heads = config.num_attention_heads
        self.head_dim = config.head_dim
        self.num_groups = config.o_groups
        self.window_size = config.sliding_window
        self.is_kv_source = layer_idx in config.kv_source_layer_ids
        self.is_index_source = layer_idx in config.index_source_layer_ids
        eps = config.rms_norm_eps
        self.wq_a = build_linear(hidden_size, config.q_lora_rank, bias=False)
        self.q_norm = RMSNorm(config.q_lora_rank, eps=eps)
        self.wq_b = build_linear(config.q_lora_rank, self.num_heads * self.head_dim, bias=False)
        self.wkv = build_linear(hidden_size, self.head_dim, bias=False)
        self.kv_norm = RMSNorm(self.head_dim, eps=eps)
        self.wo_a = GroupedLinear(
            self.num_heads * self.head_dim // self.num_groups, config.o_lora_rank, self.num_groups
        )
        self.wo_b = build_linear(self.num_groups * config.o_lora_rank, hidden_size, bias=False)
        # One learned logit per head, joined to the softmax denominator with a zero value vector.
        self.attn_sink = nn.Parameter(torch.zeros(self.num_heads, dtype=torch.float32))
        self.fp32_param_names = ("attn_sink",)
        self.compressor = (
            CSA2Compressor(hidden_size, self.head_dim, ratio=self.compress_ratio, eps=eps)
            if self.is_kv_source
            else None
        )
        self.indexer = CSA2Indexer(hidden_size, config, layer_idx=layer_idx) if self.is_index_source else None

    def get_muon_split_sizes(self) -> dict[nn.Parameter, tuple[int, ...]]:
        """The row blocks Muon is to treat as separate matrices.

        ``wq_b`` maps the query latent to every head and ``wo_a`` holds one matrix per group;
        taken whole, Muon would orthogonalize the heads of one against the others.

        Returns:
            dict[nn.Parameter, tuple[int, ...]]: ``wq_b`` with one block of ``head_dim`` rows per
            head, and ``wo_a`` with one block per group.
        """
        return {
            cast(nn.Parameter, self.wq_b.weight): (self.head_dim,) * self.num_heads,
            cast(nn.Parameter, self.wo_a.weight): (self.wo_a.out_features // self.num_groups,) * self.num_groups,
        }

    def init_weights(self) -> None:
        init_params(self.attn_sink, nn.init.zeros_)

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        seq_ctx: SequenceContext,
        *,
        csa2_state: CSA2State | None = None,
        reference_numerics: bool = False,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Attend and publish the CSA² state for the following layers.

        Args:
            hidden_states (torch.Tensor): Tensor of shape ``[batch, sequence, hidden_size]``.
            position_embeddings (tuple[torch.Tensor, torch.Tensor]): ``(cos, sin)`` of the shared
                calling convention; unused, the attention rotates the tail channels itself.
            seq_ctx (SequenceContext): Sequence context of the packed row.
            csa2_state (CSA2State | None): State published by the preceding layers; ``None``
                starts a new forward. Its ``position_ids`` overrides ``seq_ctx.position_ids`` when set.
            reference_numerics (bool): Match unsharded projection shapes, reproduce fused indexer
                scores with the cuDNN backend, and compact the valid sparse slots into ascending
                order for numerical comparisons.
            **kwargs (Any): Further arguments of the shared calling convention, unused.

        Returns:
            dict[str, Any]: ``projected_output`` of shape ``[batch, sequence, hidden_size]`` with
            padded queries zeroed, and ``csa2_state``, the state the following layers consume. Under
            sequence parallelism ``hidden_states`` is the rank's stretch of the row, the state carries
            the whole row's validity and the maps of the stretches, and the window K/V is gathered
            over the ranks; the main KV is the same on every rank.
        """
        batch, sequence, _ = hidden_states.shape
        if batch != 1:
            raise NotImplementedError(f"CSA² takes one row at a time, got a batch of {batch}")
        if csa2_state is None:
            csa2_state = initial_state(seq_ctx)
        if csa2_state.token_valid is None or csa2_state.seq_ids is None or csa2_state.doc_offsets is None:
            csa2_state = replace(csa2_state, **_row_fields(initial_state(seq_ctx)))
        token_valid = csa2_state.token_valid
        seq_ids = csa2_state.seq_ids
        offsets = csa2_state.doc_offsets
        assert token_valid is not None and seq_ids is not None and offsets is not None
        # Under sequence parallelism the rank holds a stretch of the row: its queries are the tokens
        # of the stretch, at their positions on the row, and the K/V they attend to is the row's.
        shard = csa2_state.shard
        parallel = shard is not None and shard.sp_mesh.size() > 1
        query_start = csa2_state.query_start
        positions = torch.arange(sequence, device=hidden_states.device) + query_start
        position_ids = csa2_state.position_ids if csa2_state.position_ids is not None else seq_ctx.position_ids
        assert position_ids is not None, "DeepSeek-V4.1 attention requires position_ids"
        rope_dim = self.config.qk_rope_head_dim
        # The stack precomputes both full-row cos/sin tables once per forward (window base with
        # theta=rope_theta, compressed base with compress_rope_theta+YaRN); fall back to a per-layer
        # computation only for directly constructed states (unit tests).
        if csa2_state.window_cos is not None and csa2_state.window_sin is not None:
            window_cos_full = csa2_state.window_cos
            window_sin_full = csa2_state.window_sin
        else:
            window_cos_full, window_sin_full = rope_cos_sin(
                position_ids, dim=rope_dim, theta=self.config.rope_theta, scaling=None
            )
        if self.compress_ratio:
            if csa2_state.row_cos is not None and csa2_state.row_sin is not None:
                row_cos_full = csa2_state.row_cos
                row_sin_full = csa2_state.row_sin
            else:
                row_position_ids = position_ids
                if parallel:
                    assert shard is not None
                    row_position_ids = all_gather_stretch(position_ids, shard)
                row_cos_full, row_sin_full = rope_cos_sin(
                    row_position_ids,
                    dim=rope_dim,
                    theta=self.config.compress_rope_theta,
                    scaling=self.config.rope_scaling,
                )
            query_cos = row_cos_full[:, query_start : query_start + sequence]
            query_sin = row_sin_full[:, query_start : query_start + sequence]
        else:
            row_cos_full = None
            row_sin_full = None
            query_cos = window_cos_full
            query_sin = window_sin_full
        query_latent = self.q_norm(self.wq_a(hidden_states))
        query = apply_tail_rope_cos_sin(
            self.wq_b(query_latent).unflatten(-1, (self.num_heads, self.head_dim)),
            query_cos,
            query_sin,
            inplace=True,
        )
        # The window KV keeps its FP8 quantize/dequantize boundary in training.
        projection_rows = shard.maps.length if (reference_numerics and shard is not None) else None
        projected_input = hidden_states
        if projection_rows is not None:
            projected_input = F.pad(hidden_states, (0, 0, 0, projection_rows - sequence))
        projected = self.wkv(projected_input)
        if projected_input is not hidden_states:
            projected = projected[:, :sequence].contiguous()
        window_kv = quantize_cache(
            apply_tail_rope_cos_sin(self.kv_norm(projected), query_cos, query_sin, inplace=True),
            format="fp8",
            block_size=32,
        )
        if parallel:
            assert shard is not None
            window_kv = all_gather_stretch(window_kv, shard)
        kv = window_kv
        if self.compress_ratio:
            # Tokens of an incomplete trailing group keep their window slot but get no main-KV slot.
            row_length = window_kv.shape[1]
            main_width = row_length // self.compress_ratio
            # The main KV rotates at the first token of every compression group.
            assert row_cos_full is not None and row_sin_full is not None
            compressed_cos = row_cos_full[:, : main_width * self.compress_ratio : self.compress_ratio]
            compressed_sin = row_sin_full[:, : main_width * self.compress_ratio : self.compress_ratio]
            latent = None
            if self.compressor is not None:
                if parallel:
                    # The projections are per token and stay local; the pooling sees the whole row on
                    # every rank and gives every rank the same main KV.
                    assert shard is not None
                    values, scores = self.compressor.project(projected_input)
                    if projected_input is not hidden_states:
                        values = values[:, :sequence].contiguous()
                        if scores is not None:
                            scores = scores[:, :sequence].contiguous()
                    latent = self.compressor.pool(
                        all_gather_stretch(values, shard),
                        all_gather_stretch(scores, shard) if scores is not None else None,
                        length=main_width * self.compress_ratio,
                        dtype=hidden_states.dtype,
                    )
                else:
                    latent = self.compressor(hidden_states)
                row_valid = csa2_state.row_token_valid if parallel else token_valid
                assert row_valid is not None
                complete_groups = row_valid[:, : main_width * self.compress_ratio]
                complete_groups = complete_groups.unflatten(1, (main_width, self.compress_ratio)).all(dim=-1)
                csa2_state = replace(
                    csa2_state,
                    compressed_valid=complete_groups,
                    compression_ratio=self.compress_ratio,
                    index_keys=None,
                    topk_indices=None,
                    candidates=None,
                )
            elif csa2_state.compressed_kv is None or csa2_state.compression_ratio != self.compress_ratio:
                raise ValueError("A CSA2 consumer requires a preceding Full layer with the same compression ratio")
            # The indexer reads the unrotated latent, so it runs before the in-place rotation of the
            # main-KV latent below (every compressor layer is also an index source).
            if self.indexer is not None:
                from xtuner.v1.model.utils.checkpointing import reuse_during_recompute

                index_keys, topk_indices, candidates = reuse_during_recompute(
                    _indexer_selection,
                    self.indexer,
                    hidden_states,
                    query_latent=query_latent,
                    latent=latent,
                    window_cos=query_cos,
                    window_sin=query_sin,
                    compressed_cos=compressed_cos,
                    compressed_sin=compressed_sin,
                    state=csa2_state,
                    positions=positions,
                    offsets=offsets,
                    real_spans=csa2_state.doc_real_spans,
                    query_start=csa2_state.query_start,
                    projection_rows=projection_rows,
                    match_fused_indexer=reference_numerics and self.config.sparse_attn_backend == "flash_mla_cudnn",
                )
                csa2_state = replace(
                    csa2_state, index_keys=index_keys, topk_indices=topk_indices, candidates=candidates
                )
            if self.compressor is not None:
                assert latent is not None
                csa2_state = replace(
                    csa2_state,
                    compressed_kv=quantize_cache(
                        apply_tail_rope_cos_sin(latent, compressed_cos, compressed_sin, inplace=True),
                        format="nvfp4",
                        block_size=16,
                    ),
                )
            if csa2_state.compressed_kv is None or csa2_state.topk_indices is None:
                raise ValueError("A Reuse CSA2 layer requires the main KV and a selection from a preceding layer")
            kv = torch.cat((window_kv, csa2_state.compressed_kv), dim=1)
        slots: torch.Tensor
        compacted_topk: tuple[torch.Tensor, torch.Tensor] | None = None
        slots_kwargs: dict[str, Any] = dict(
            token_valid=token_valid,
            seq_ids=seq_ids,
            position_ids=position_ids,
            positions=positions,
            window_size=self.window_size,
            window_length=window_kv.shape[1],
            # A layer that attends to its window only has no main K/V, whatever selection the layer
            # before it left in the state.
            topk_indices=csa2_state.topk_indices if self.compress_ratio else None,
            kv_token_valid=csa2_state.row_token_valid,
            kv_seq_ids=csa2_state.row_seq_ids,
        )
        if reference_numerics:
            slots = plan_sparse_slots(**slots_kwargs)
            # Empty slots between the window and the compressed keys change reduction tiles.
            sentinel = kv.size(1)
            slots = slots.masked_fill(slots < 0, sentinel).sort(dim=-1).values
            slots = slots.masked_fill(slots == sentinel, -1)
            slots = F.pad(slots, (0, -slots.size(-1) % 512), value=-1)
        elif not self.compress_ratio and csa2_state.window_slots is not None:
            # Window-only layers share one static slot plan precomputed in before_stack.
            slots = csa2_state.window_slots
            if csa2_state.window_compacted_topk_idxs is not None and csa2_state.window_topk_length is not None:
                compacted_topk = (csa2_state.window_compacted_topk_idxs, csa2_state.window_topk_length)
        elif self.compress_ratio and self.indexer is None and csa2_state.slots is not None:
            # Reuse layers share the selection and slot plan of the preceding index source layer.
            slots = csa2_state.slots
            if csa2_state.compacted_topk_idxs is not None and csa2_state.topk_length is not None:
                compacted_topk = (csa2_state.compacted_topk_idxs, csa2_state.topk_length)
        else:
            from xtuner.v1.model.utils.checkpointing import reuse_during_recompute

            slots, compacted_idxs, topk_length = reuse_during_recompute(_plan_compact_slots, **slots_kwargs)
            compacted_topk = (compacted_idxs, topk_length)
            csa2_state = replace(csa2_state, slots=slots, compacted_topk_idxs=compacted_idxs, topk_length=topk_length)
        attended, log_sum = sparse_attention(
            query,
            kv,
            slots,
            materialize_full(self.attn_sink, name="attn_sink"),
            self.head_dim**-0.5,
            backend=self.config.sparse_attn_backend,
            compacted_topk=compacted_topk,
            valid_query_rows=None if reference_numerics else csa2_state.valid_query_rows,
            has_invalid_query=None if reference_numerics else csa2_state.has_invalid_query,
            all_invalid_query=False if reference_numerics else csa2_state.all_invalid_query,
        )
        # `attended` is the raw_output saved by the sparse-attention backward; never mutate it.
        rotated = apply_tail_rope_cos_sin(attended, query_cos, query_sin, inverse=True, inplace=False)
        grouped = rotated.reshape(batch, sequence, self.num_groups, -1)
        output = self.wo_b(self.wo_a(grouped).flatten(2))
        return {
            "projected_output": output.masked_fill(~token_valid.unsqueeze(-1), 0),
            "raw_output": attended,
            # Read by monitoring only; detached as in the dense attentions, and the same on both backends.
            "softmax_lse": log_sum.detach(),
            "csa2_state": csa2_state,
        }


def _row_fields(state: CSA2State) -> dict[str, Any]:
    """Return the per-forward fields every layer of one stack shares."""
    return {"token_valid": state.token_valid, "seq_ids": state.seq_ids, "doc_offsets": state.doc_offsets}
