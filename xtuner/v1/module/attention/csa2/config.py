# Copyright (c) OpenMMLab. All rights reserved.
"""Configuration of the DeepSeek-V4.1 CSA² attention.

The configuration is kept free of ``xtuner`` imports so the model base class can name it in its
``attention`` union without an import cycle.
"""

from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel, ConfigDict, model_validator


if TYPE_CHECKING:
    from .attention import CSA2Attention

CSA2SparseAttnBackend = Literal["torch", "flash_mla_cudnn"]

# The released Flash configuration applies YaRN with these parameters to the query, window-KV and
# indexer rotations. Only the frequencies are adjusted; no attention factor multiplies the logits.
DEFAULT_ROPE_SCALING: dict[str, Any] = {
    "rope_type": "yarn",
    "factor": 16,
    "beta_fast": 32,
    "beta_slow": 1,
    "original_max_position_embeddings": 65536,
}


class CSA2Config(BaseModel):
    """DeepSeek-V4.1 CSA² attention.

    One instance describes every layer of the stack; the per-layer behaviour is selected by
    ``layer_idx`` through ``compress_ratios``, ``kv_source_layer_ids`` and
    ``index_source_layer_ids``.

    Args:
        num_attention_heads (int): Number of query heads.
        num_key_value_heads (int): Always one; every head shares a single 512-wide KV vector.
        head_dim (int): Width of one query head and of the shared KV vector.
        qk_rope_head_dim (int): Number of rotated channels at the end of each head (even).
        q_lora_rank (int): Rank of the query bottleneck.
        o_lora_rank (int): Output rank of each output group.
        o_groups (int): Number of block-diagonal groups of the output projection.
        sliding_window (int): Causal window width, including the query's own token.
        rms_norm_eps (float): Epsilon of every RMSNorm in the attention.
        rope_theta (float): Base of the query, window-KV and indexer rotation.
        rope_scaling (dict[str, Any] | None): YaRN parameters of that rotation. ``None`` disables
            scaling; the released configuration uses :data:`DEFAULT_ROPE_SCALING`.
        compress_ratios (list[int]): Tokens per main-KV position for every backbone layer. Zero
            marks a window-only layer.
        compress_rope_theta (float): Base of the main-KV rotation, applied at each group's first
            token without YaRN.
        kv_source_layer_ids (list[int]): Full-mode layers that publish a main KV.
        index_source_layer_ids (list[int]): Layers that run the indexer (Full or Reindex mode).
        index_n_heads (int): Indexer heads.
        index_head_dim (int): Indexer head width.
        index_topk (int): Main-KV positions selected per query.
        candidate_source_layer_id (int): Layer that builds the hierarchical candidate pool, or -1
            to disable the pool.
        candidate_topk_blocks (int): Candidate blocks kept per query.
        candidate_block_size (int): Main-KV positions per candidate block.
        sparse_attn_backend (Literal["torch", "flash_mla_cudnn"]): Kernel of the sparse attention
            core. ``"torch"`` is the reference path.
    """

    model_config = ConfigDict(extra="forbid")

    num_attention_heads: int
    num_key_value_heads: int = 1
    head_dim: int
    qk_rope_head_dim: int
    q_lora_rank: int
    o_lora_rank: int
    o_groups: int
    sliding_window: int
    rms_norm_eps: float
    rope_theta: float
    rope_scaling: dict[str, Any] | None = None
    compress_ratios: list[int]
    compress_rope_theta: float
    kv_source_layer_ids: list[int]
    index_source_layer_ids: list[int]
    index_n_heads: int
    index_head_dim: int
    index_topk: int
    candidate_source_layer_id: int
    candidate_topk_blocks: int
    candidate_block_size: int
    sparse_attn_backend: CSA2SparseAttnBackend = "torch"

    @model_validator(mode="after")
    def _validate(self) -> "CSA2Config":
        if self.num_key_value_heads != 1:
            raise ValueError("DeepSeek-V4.1 requires num_key_value_heads=1 for the shared KV vector")
        if self.num_attention_heads % self.o_groups:
            raise ValueError("num_attention_heads must be divisible by o_groups")
        if self.head_dim % self.o_groups:
            raise ValueError("head_dim must be divisible by o_groups")
        if self.qk_rope_head_dim <= 0 or self.qk_rope_head_dim % 2:
            raise ValueError("qk_rope_head_dim must be positive and even")
        if self.qk_rope_head_dim > min(self.head_dim, self.index_head_dim):
            raise ValueError("qk_rope_head_dim must not exceed head_dim or index_head_dim")
        if not set(self.kv_source_layer_ids) <= set(self.index_source_layer_ids):
            raise ValueError("Every KV source must also be an index source")
        if self.candidate_source_layer_id >= 0 and self.candidate_source_layer_id not in (self.kv_source_layer_ids):
            raise ValueError("candidate_source_layer_id must be -1 or a KV source layer")
        return self

    def build(
        self,
        *,
        hidden_size: int,
        layer_type: Literal["full_attention", "sliding_attention"] | None = None,
        layer_idx: int = 0,
        **kwargs: Any,
    ) -> "CSA2Attention":
        """Build the attention module of one decoder layer.

        Args:
            hidden_size (int): Model hidden size.
            layer_type (Literal["full_attention", "sliding_attention"] | None): Accepted for the
                shared decoder-layer calling convention and ignored; the window is part of the
                attention itself.
            layer_idx (int): Index of the decoder layer that owns the attention.
            **kwargs (Any): Further arguments of the shared calling convention, unused.

        Returns:
            CSA2Attention: The attention of decoder layer ``layer_idx``.

        Raises:
            NotImplementedError: If ``layer_idx`` is not covered by ``compress_ratios``.
        """
        from .attention import CSA2Attention

        if layer_idx >= len(self.compress_ratios):
            raise NotImplementedError(f"compress_ratios does not cover decoder layer {layer_idx}")
        return CSA2Attention(hidden_size=hidden_size, layer_idx=layer_idx, config=self)
