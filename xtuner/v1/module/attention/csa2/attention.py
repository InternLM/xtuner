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
from xtuner.v1.module.attention.csa2.rope import apply_tail_rope, rope_angles
from xtuner.v1.module.attention.csa2.sequence import initial_state
from xtuner.v1.module.attention.csa2.sequence_parallel import all_gather_stretch
from xtuner.v1.module.attention.csa2.sparse import plan_sparse_slots, sparse_attention
from xtuner.v1.module.attention.csa2.state import CSA2State
from xtuner.v1.module.linear import build_linear
from xtuner.v1.module.rms_norm import RMSNorm
from xtuner.v1.ops.kv_cache_quant import quantize_cache
from xtuner.v1.utils.dtensor import materialize_full
from xtuner.v1.utils.init_weight import init_params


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
        positions = torch.arange(sequence, device=hidden_states.device) + csa2_state.query_start
        position_ids = csa2_state.position_ids if csa2_state.position_ids is not None else seq_ctx.position_ids
        assert position_ids is not None, "DeepSeek-V4.1 attention requires position_ids"
        angles = rope_angles(
            position_ids, dim=self.config.qk_rope_head_dim, theta=self.rope_theta, scaling=self.rope_scaling
        )
        query_latent = self.q_norm(self.wq_a(hidden_states))
        query = apply_tail_rope(self.wq_b(query_latent).unflatten(-1, (self.num_heads, self.head_dim)), angles)
        # The window KV keeps its FP8 quantize/dequantize boundary in training.
        projection_rows = shard.maps.length if (reference_numerics and shard is not None) else None
        projected_input = hidden_states
        if projection_rows is not None:
            projected_input = F.pad(hidden_states, (0, 0, 0, projection_rows - sequence))
        projected = self.wkv(projected_input)
        if projected_input is not hidden_states:
            projected = projected[:, :sequence].contiguous()
        window_kv = quantize_cache(apply_tail_rope(self.kv_norm(projected), angles), format="fp8", block_size=32)
        if parallel:
            assert shard is not None
            window_kv = all_gather_stretch(window_kv, shard)
        kv = window_kv
        if self.compress_ratio:
            # Tokens of an incomplete trailing group keep their window slot but get no main-KV slot.
            row_length = window_kv.shape[1]
            main_width = row_length // self.compress_ratio
            # The main KV rotates at the first token of every compression group.
            row_position_ids: torch.Tensor = position_ids
            if parallel:
                assert shard is not None
                row_position_ids = all_gather_stretch(position_ids, shard)
            compressed_angles = rope_angles(
                row_position_ids[:, : main_width * self.compress_ratio : self.compress_ratio],
                dim=self.config.qk_rope_head_dim,
                theta=self.rope_theta,
                scaling=self.rope_scaling,
            )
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
                    compressed_kv=quantize_cache(
                        apply_tail_rope(latent, compressed_angles), format="nvfp4", block_size=16
                    ),
                    compressed_valid=complete_groups,
                    compression_ratio=self.compress_ratio,
                    index_keys=None,
                    topk_indices=None,
                    candidates=None,
                )
            elif csa2_state.compressed_kv is None or csa2_state.compression_ratio != self.compress_ratio:
                raise ValueError("A CSA2 consumer requires a preceding Full layer with the same compression ratio")
            if self.indexer is not None:
                from xtuner.v1.model.utils.checkpointing import reuse_during_recompute

                indexer_state: list[CSA2State] = []
                topk_indices = reuse_during_recompute(
                    _run_indexer_topk,
                    self.indexer,
                    hidden_states,
                    state_out=indexer_state,
                    query_latent=query_latent,
                    latent=latent,
                    angles=angles,
                    compressed_angles=compressed_angles,
                    state=csa2_state,
                    positions=positions,
                    offsets=offsets,
                    query_start=csa2_state.query_start,
                    projection_rows=projection_rows,
                    match_fused_indexer=reference_numerics and self.config.sparse_attn_backend == "flash_mla_cudnn",
                )
                csa2_state = indexer_state[0] if indexer_state else replace(csa2_state, topk_indices=topk_indices)
            if csa2_state.compressed_kv is None or csa2_state.topk_indices is None:
                raise ValueError("A Reuse CSA2 layer requires the main KV and a selection from a preceding layer")
            kv = torch.cat((window_kv, csa2_state.compressed_kv), dim=1)
        slots = plan_sparse_slots(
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
            # Empty slots between the window and the compressed keys change reduction tiles.
            sentinel = kv.size(1)
            slots = slots.masked_fill(slots < 0, sentinel).sort(dim=-1).values
            slots = slots.masked_fill(slots == sentinel, -1)
            slots = F.pad(slots, (0, -slots.size(-1) % 512), value=-1)
        attended, log_sum = sparse_attention(
            query,
            kv,
            slots,
            materialize_full(self.attn_sink, name="attn_sink"),
            self.head_dim**-0.5,
            backend=self.config.sparse_attn_backend,
        )
        rotated = apply_tail_rope(attended, angles, inverse=True)
        grouped = rotated.reshape(batch, sequence, self.num_groups, -1)
        output = self.wo_b(self.wo_a(grouped).flatten(2))
        return {
            "projected_output": output.masked_fill(~token_valid.unsqueeze(-1), 0),
            "raw_output": attended,
            # Read by monitoring only; detached as in the dense attentions, and the same on both backends.
            "softmax_lse": log_sum.detach(),
            "csa2_state": csa2_state,
        }


def _run_indexer_topk(
    indexer: CSA2Indexer,
    hidden_states: torch.Tensor,
    *,
    state_out: list[CSA2State],
    query_latent: torch.Tensor,
    latent: torch.Tensor | None,
    angles: torch.Tensor,
    compressed_angles: torch.Tensor,
    state: CSA2State,
    positions: torch.Tensor,
    offsets: tuple[int, ...],
    query_start: int,
    projection_rows: int | None,
    match_fused_indexer: bool,
) -> torch.Tensor:
    """Run ``CSA2Indexer`` once in forward and cache only ``topk_indices`` for
    checkpoint replay.

    Forward publishes the full ``CSA2State`` (including ``index_keys`` and
    ``candidates`` for downstream Reindex layers) via ``state_out``, while
    keeping only the integer ``topk_indices`` in the checkpoint frame so large
    ``index_keys`` / ``candidates`` tensors are never pinned across backward.
    """
    next_state = indexer(
        hidden_states,
        query_latent=query_latent,
        latent=latent,
        angles=angles,
        compressed_angles=compressed_angles,
        state=state,
        positions=positions,
        offsets=offsets,
        query_start=query_start,
        projection_rows=projection_rows,
        match_fused_indexer=match_fused_indexer,
    )
    assert next_state.topk_indices is not None
    state_out.append(next_state)
    return next_state.topk_indices


def _row_fields(state: CSA2State) -> dict[str, Any]:
    """Return the per-forward fields every layer of one stack shares."""
    return {"token_valid": state.token_valid, "seq_ids": state.seq_ids, "doc_offsets": state.doc_offsets}
