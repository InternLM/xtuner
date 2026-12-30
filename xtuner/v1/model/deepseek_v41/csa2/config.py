# Copyright (c) OpenMMLab. All rights reserved.
"""Configuration of the DeepSeek-V4.1 CSA² attention.

The configuration imports nothing from the model package and inherits the Rank-3 ``SelfAttentionConfig``
contract on ``TransformerConfig``; the rope parameters come from ``module/rope/protocol.py`` defaults.
"""

from typing import TYPE_CHECKING, Any, Literal

from pydantic import ConfigDict, model_validator

from xtuner.v1.module.decoder_layer.contract import SelfAttentionConfig
from xtuner.v1.module.rope import RopeParametersConfig
from xtuner.v1.ops.base import OpBackendConfig, SparseMLABackendName, resolve_backend_choice, use_hf_oracle
from xtuner.v1.ops.sparse_mla.flash_mla import _FLASH_MLA_HEAD_ALIGNMENT


if TYPE_CHECKING:
    from .attention import CSA2Attention


CSA2SparseAttnBackend = Literal["torch", "flash_mla_cudnn"]
CSA2CacheQuantProfile = Literal["automodel", "lmdeploy_sm90"]

# The kernel backend hands the head width to FlashMLA as the value width, and the kernel's value
# width is 512: a head with a rope tail on top is not this backend's arithmetic.
_FLASH_MLA_CUDNN_HEAD_DIM = 512

# The released Flash configuration applies YaRN with these parameters to the query, window-KV and
# indexer rotations. Only the frequencies are adjusted; no attention factor multiplies the logits.
DEFAULT_ROPE_SCALING: dict[str, Any] = {
    "rope_type": "yarn",
    "factor": 16,
    "beta_fast": 32,
    "beta_slow": 1,
    "original_max_position_embeddings": 65536,
}


class CSA2Config(SelfAttentionConfig):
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
        rope_scaling (RopeParametersConfig | None): YaRN parameters of that rotation; only the
            ``"yarn"`` and ``"default"`` types are implemented, and only the frequencies are
            scaled. ``None`` disables scaling; the released configuration uses
            :data:`DEFAULT_ROPE_SCALING`.
        compress_ratios (list[int]): Tokens per main-KV position for every backbone layer. Zero
            marks a window-only layer.
        compress_rope_theta (float): Base of the rotation of a layer that compresses the sequence
            (``compress_ratios`` above zero): its queries, window KV, main KV and indexer all use it
            with the ``rope_scaling`` frequency adjustment. A window-only layer uses ``rope_theta``
            without scaling.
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
            core. ``"torch"`` is the reference path. ``"flash_mla_cudnn"`` needs a head count that
            is a multiple of 64, FlashMLA and cuDNN's DSA, and has no deterministic backward for
            the attention sink.
    """

    # Backends are commonly selected from the environment after construction; without
    # ``validate_assignment`` the choice would not be checked again and a typo would surface
    # inside a kernel.
    model_config = ConfigDict(extra="forbid", validate_assignment=True)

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
    rope_scaling: RopeParametersConfig | None = None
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
    cache_quant_profile: CSA2CacheQuantProfile = "automodel"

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
        if any(ratio < 0 for ratio in self.compress_ratios):
            raise ValueError("compress_ratios must be non-negative")
        for name in ("kv_source_layer_ids", "index_source_layer_ids"):
            if any(layer < 0 for layer in getattr(self, name)):
                raise ValueError(f"{name} must be non-negative layer indices")
        for name in ("index_n_heads", "index_head_dim", "index_topk", "candidate_topk_blocks", "candidate_block_size"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.candidate_source_layer_id < -1:
            raise ValueError("candidate_source_layer_id must be -1 or a layer index")
        if not set(self.kv_source_layer_ids) <= set(self.index_source_layer_ids):
            raise ValueError("Every KV source must also be an index source")
        if self.candidate_source_layer_id >= 0 and self.candidate_source_layer_id not in (self.kv_source_layer_ids):
            raise ValueError("candidate_source_layer_id must be -1 or a KV source layer")
        # A layer that reuses the candidate selection reads keys published up to the candidate:
        # a KV source after it would publish keys the selection never saw.
        if self.candidate_source_layer_id >= 0 and any(
            source > self.candidate_source_layer_id for source in self.kv_source_layer_ids
        ):
            raise ValueError("kv_source_layer_ids must not name a layer after candidate_source_layer_id")
        # A source layer without compression has no main KV to publish or to index: its compressor
        # or indexer would be built and never run.
        for layer_idx in sorted(set(self.kv_source_layer_ids) | set(self.index_source_layer_ids)):
            if layer_idx >= len(self.compress_ratios) or self.compress_ratios[layer_idx] == 0:
                raise ValueError(
                    f"KV and index source layer {layer_idx} must compress the sequence: compress_ratios does "
                    "not cover it, or is 0 there"
                )
        # Every compressed layer reads the main KV that the source nearest before it published, and
        # compresses with that source's ratio. A source of the layer's own ratio further back does
        # not help: the attention would refuse the layer at its first forward.
        for layer_idx, ratio in enumerate(self.compress_ratios):
            if not ratio:
                continue
            source = max((candidate for candidate in self.kv_source_layer_ids if candidate <= layer_idx), default=None)
            if source is None or self.compress_ratios[source] != ratio:
                raise ValueError(
                    f"Compressed layer {layer_idx} (ratio {ratio}) has no source layer of the same ratio at "
                    "or before it"
                )
        if self.rope_scaling is not None:
            if self.rope_scaling.rope_type not in ("default", "yarn"):
                raise NotImplementedError(
                    "CSA² scales the frequencies with YaRN only; got "
                    f"rope_scaling.rope_type={self.rope_scaling.rope_type!r}"
                )
            if self.rope_scaling.rope_type == "yarn" and not (
                self.rope_scaling.factor and self.rope_scaling.original_max_position_embeddings
            ):
                raise ValueError("YaRN needs rope_scaling.factor and rope_scaling.original_max_position_embeddings")
        if self.sparse_attn_backend == "flash_mla_cudnn" and self.num_attention_heads % _FLASH_MLA_HEAD_ALIGNMENT != 0:
            raise ValueError(
                "sparse_attn_backend='flash_mla_cudnn' (FlashMLA forward) requires num_attention_heads "
                f"to be divisible by {_FLASH_MLA_HEAD_ALIGNMENT}, got {self.num_attention_heads}."
            )
        if self.sparse_attn_backend == "flash_mla_cudnn" and self.head_dim != _FLASH_MLA_CUDNN_HEAD_DIM:
            raise ValueError(
                "sparse_attn_backend='flash_mla_cudnn' (FlashMLA forward) requires head_dim "
                f"== {_FLASH_MLA_CUDNN_HEAD_DIM}, got {self.head_dim}."
            )
        return self

    def build(
        self,
        *,
        hidden_size: int,
        layer_type: Literal["full_attention", "sliding_attention"] | None = None,
        layer_idx: int = 0,
        rope_scaling_cfg: Any = None,
        generate_config: Any = None,
        float8_cfg: Any = None,
        op_cfg: OpBackendConfig | None = None,
    ) -> "CSA2Attention":
        """Build the attention module of one decoder layer.

        Args:
            hidden_size (int): Model hidden size.
            layer_type (Literal["full_attention", "sliding_attention"] | None): Accepted for the
                shared decoder-layer calling convention and ignored; the window is part of the
                attention itself.
            layer_idx (int): Index of the decoder layer that owns the attention.
            rope_scaling_cfg (Any): Accepted for the shared calling convention and ignored; the
                rotation takes its scaling from :attr:`rope_scaling`.
            generate_config (Any): Accepted for the shared calling convention; the attention has
                no generation path.
            float8_cfg (Any): Accepted for the shared calling convention; the attention's
                projections have no FP8 path.
            op_cfg (OpBackendConfig | None): Optional per-model backend override config.

        Returns:
            CSA2Attention: The attention of decoder layer ``layer_idx``.
        """
        from .attention import CSA2Attention

        del layer_type, rope_scaling_cfg
        if layer_idx >= len(self.compress_ratios):
            raise NotImplementedError(f"compress_ratios does not cover decoder layer {layer_idx}")
        if generate_config is not None:
            raise NotImplementedError("CSA² attention only supports training; generate_config must be None")
        if float8_cfg is not None and getattr(float8_cfg, "enable_float8", False):
            raise NotImplementedError(
                "CSA² attention has no FP8 path; only the experts would run in FP8. Set float8_cfg=None."
            )
        sparse_mla_op = resolve_csa2_sparse_mla_op(self, op_cfg=op_cfg)
        return CSA2Attention(
            hidden_size=hidden_size,
            layer_idx=layer_idx,
            config=self,
            op_cfg=op_cfg,
            sparse_mla_op=sparse_mla_op,
        )


def resolve_csa2_sparse_mla_op(config: CSA2Config, *, op_cfg: OpBackendConfig | None = None) -> Any:
    """Resolve and validate the CSA² ``SparseMLAOp`` under shape, sink, and
    determinism contracts."""
    from xtuner.v1.ops.sparse_mla import (
        FLASH_MLA_CUDNN_SPARSE_MLA,
        TORCH_SPARSE_MLA,
        SparseMLAOp,
        resolve_sparse_mla_op,
    )
    from xtuner.v1.utils import XTUNER_DETERMINISTIC

    resolved_backend: SparseMLABackendName = resolve_backend_choice(
        op_cfg,
        "sparse_mla",
        module_local_choice=config.sparse_attn_backend,
    )
    shape_ok_for_flash_mla = (
        config.num_attention_heads % _FLASH_MLA_HEAD_ALIGNMENT == 0 and config.head_dim == _FLASH_MLA_CUDNN_HEAD_DIM
    )
    if resolved_backend == "auto":
        sparse_mla_op: SparseMLAOp = resolve_sparse_mla_op("auto", with_sink=True, respect_hf_oracle=False)
        # auto 解析出 flash_mla_cudnn 但当前形状或确定性模式不满足约束时，自动回退 TORCH_SPARSE_MLA
        if sparse_mla_op is FLASH_MLA_CUDNN_SPARSE_MLA and (not shape_ok_for_flash_mla or XTUNER_DETERMINISTIC):
            return TORCH_SPARSE_MLA
        return sparse_mla_op

    if resolved_backend == "flash_mla_cudnn":
        if config.num_attention_heads % _FLASH_MLA_HEAD_ALIGNMENT != 0:
            raise ValueError(
                "sparse_attn_backend='flash_mla_cudnn' (FlashMLA forward) requires num_attention_heads "
                f"to be divisible by {_FLASH_MLA_HEAD_ALIGNMENT}, got {config.num_attention_heads}."
            )
        if config.head_dim != _FLASH_MLA_CUDNN_HEAD_DIM:
            raise ValueError(
                "sparse_attn_backend='flash_mla_cudnn' (FlashMLA forward) requires head_dim "
                f"== {_FLASH_MLA_CUDNN_HEAD_DIM}, got {config.head_dim}."
            )
        if use_hf_oracle():
            # XTUNER_HF_IMPL=true 构建期允许在不探测 FlashMLA 运行时及确定性模式下构造，同时保留生产算子以支持实时回切
            return FLASH_MLA_CUDNN_SPARSE_MLA

    sparse_mla_op = resolve_sparse_mla_op(resolved_backend, with_sink=True, respect_hf_oracle=False)
    if sparse_mla_op is FLASH_MLA_CUDNN_SPARSE_MLA:
        if config.num_attention_heads % _FLASH_MLA_HEAD_ALIGNMENT != 0:
            raise ValueError(
                "sparse_attn_backend='flash_mla_cudnn' (FlashMLA forward) requires num_attention_heads "
                f"to be divisible by {_FLASH_MLA_HEAD_ALIGNMENT}, got {config.num_attention_heads}."
            )
        if config.head_dim != _FLASH_MLA_CUDNN_HEAD_DIM:
            raise ValueError(
                "sparse_attn_backend='flash_mla_cudnn' (FlashMLA forward) requires head_dim "
                f"== {_FLASH_MLA_CUDNN_HEAD_DIM}, got {config.head_dim}."
            )
        if XTUNER_DETERMINISTIC:
            raise NotImplementedError(
                "flash_mla_cudnn has no deterministic backward for the attention sink; run with "
                "XTUNER_DETERMINISTIC=false or sparse_attn_backend='torch'."
            )
    return sparse_mla_op
