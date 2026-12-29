# Copyright (c) OpenMMLab. All rights reserved.
import math
from typing import Annotated, Literal, cast

import torch
from cyclopts import Parameter
from pydantic import ConfigDict
from torch import nn
from torch.distributed.tensor import DTensor
from torch.nn import functional as F
from typing_extensions import overload

from xtuner.v1.config import GenerateConfig
from xtuner.v1.data_proto import SequenceContext
from xtuner.v1.float8.config import Float8Config
from xtuner.v1.module.rope import RopeScalingConfig
from xtuner.v1.module_core.decoder_layer.contract import SelfAttentionConfig
from xtuner.v1.module_core.linear import build_linear
from xtuner.v1.module_core.rms_norm import RMSNorm
from xtuner.v1.ops import (
    AttnOp,
    RoPEOp,
    flash_attn_varlen_func,
    resolve_attn_op,
    resolve_rope_op,
    use_hf_oracle,
)
from xtuner.v1.ops_core.base import AttnBackendName, OpBackendConfig, resolve_backend_choice
from xtuner.v1.ops_core.comm.all_to_all import ulysses_all_to_all
from xtuner.v1.utils import XTUNER_DETERMINISTIC, get_logger

from .attn_outputs import AttentionOutput


logger = get_logger()


class MLAConfig(SelfAttentionConfig):
    """Base attention configuration for transformer attention mechanisms.

    This class defines the fundamental parameters for attention configurations
    in transformer models. It serves as a base class for specific attention
    implementations and provides common attention-related parameters.

    Attributes:
        num_attention_heads (int): Number of attention heads in the multi-head
            attention mechanism.
        head_dim (int): Dimension of each attention head.
        dropout (bool): Whether to apply dropout to attention weights.
            Defaults to False.
        qkv_bias (bool): Whether to use bias in the query, key, and value
            projection layers. Defaults to False.
        o_bias (bool): Whether to use bias in the output projection layer.
            Defaults to False.
        sliding_window (int | None): Size of the sliding window for local
            attention. Use -1 to disable sliding window attention. Defaults to -1.
    """

    model_config = ConfigDict(title="Base attention config for xtuner", extra="forbid")
    num_attention_heads: Annotated[int, Parameter(group="attention")]
    head_dim: Annotated[int, Parameter(group="attention")]
    dropout: Annotated[float, Parameter(group="attention")] = 0.0
    # casual: bool = True
    qkv_bias: Annotated[bool, Parameter(group="attention")] = False
    o_bias: Annotated[bool, Parameter(group="attention")] = False
    kv_lora_rank: int
    q_lora_rank: int | None
    qk_rope_head_dim: int
    qk_nope_head_dim: int
    v_head_dim: int
    qk_norm: bool = False
    rms_norm_eps: float = 1e-6
    sliding_window: int | None = -1
    op_backend: AttnBackendName = "auto"

    def build(
        self,
        hidden_size: int,
        layer_type: Literal["full_attention", "sliding_attention"] | None = None,
        layer_idx: int = 0,
        rope_scaling_cfg: RopeScalingConfig | None = None,
        generate_config: GenerateConfig | None = None,
        float8_cfg: Float8Config | None = None,
        op_backend: AttnBackendName | None = None,
        op_cfg: OpBackendConfig | None = None,
    ) -> "MultiLatentAttention":
        return MultiLatentAttention(
            self,
            hidden_size=hidden_size,
            layer_type=layer_type,
            layer_idx=layer_idx,
            rope_scaling_cfg=rope_scaling_cfg,
            generate_config=generate_config,
            float8_cfg=float8_cfg,
            op_backend=op_backend,
            op_cfg=op_cfg,
        )


@torch.library.custom_op("xtuner::flash_mla_decoding", mutates_args=())
def flash_mla_decoding(
    query_states: torch.Tensor,
    key_cache: torch.Tensor,
    softmax_scale: float,
    num_heads: int,
    head_dim_v: int,
    cache_seqlens: torch.Tensor,
    block_table: torch.Tensor,
) -> torch.Tensor:
    from flash_mla import flash_mla_with_kvcache, get_mla_metadata

    tile_scheduler_metadata, num_splits = get_mla_metadata(cache_seqlens, num_heads // 1, 1)

    attn_output, _ = flash_mla_with_kvcache(
        query_states,
        key_cache,
        cache_seqlens=cache_seqlens,
        tile_scheduler_metadata=tile_scheduler_metadata,
        num_splits=num_splits,
        softmax_scale=softmax_scale,
        causal=True,
        block_table=block_table,
        head_dim_v=head_dim_v,
    )
    return attn_output


@flash_mla_decoding.register_fake
def flash_mla_decoding_fake(
    query_states: torch.Tensor,
    key_cache: torch.Tensor,
    softmax_scale: torch.Tensor,
    num_heads: int,
    head_dim_v: int,
    cache_seqlens: torch.Tensor,
    block_table: torch.Tensor,
):
    b, s, h, d = query_states.shape
    return query_states.new_empty(b, s, h, head_dim_v)


def _mla_apply_rotary_pos_emb(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    *,
    unsqueeze_dim: int = 1,
    rope_op: RoPEOp | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """HF MLA interleaved-pair RoPE expressed through the resolved ``split_half`` RoPEOp."""
    b, h, s, d = q.shape
    q_perm = q.view(b, h, s, d // 2, 2).transpose(4, 3).reshape(b, h, s, d)
    bk, hk, sk, dk = k.shape
    k_perm = k.view(bk, hk, sk, dk // 2, 2).transpose(4, 3).reshape(bk, hk, sk, dk)
    op = resolve_rope_op("split_half") if rope_op is None else rope_op
    active = op.oracle_op() if use_hf_oracle() else op
    q_embed, k_embed = active(q_perm, k_perm, cos, sin, unsqueeze_dim=unsqueeze_dim)
    assert k_embed is not None
    return q_embed, k_embed


def mla_apply_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim=1):
    """Applies Rotary Position Embedding to the query and key tensors.

    Args:
        q (`torch.Tensor`): The query tensor.
        k (`torch.Tensor`): The key tensor.
        cos (`torch.Tensor`): The cosine part of the rotary embedding.
        sin (`torch.Tensor`): The sine part of the rotary embedding.
        unsqueeze_dim (`int`, *optional*, defaults to 1):
            Broadcast dimension for ``cos``/``sin``.
    Returns:
        Query and key tensors rotated with the interleaved-pair MLA RoPE layout.
    """
    return _mla_apply_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim=unsqueeze_dim)


def yarn_get_mscale(scale=1.0, mscale=1.0):
    if scale <= 1:
        return 1.0
    return 0.1 * mscale * math.log(scale) + 1.0


class MultiLatentAttention(nn.Module):
    """Multi-headed attention from 'Attention Is All You Need' paper."""

    def __init__(
        self,
        config: MLAConfig,
        *,
        hidden_size: int,
        layer_idx: int = 0,
        layer_type: Literal["full_attention", "sliding_attention"] | None = None,
        rope_scaling_cfg: RopeScalingConfig | None = None,
        float8_cfg: Float8Config | None = None,
        generate_config: GenerateConfig | None = None,
        op_backend: AttnBackendName | None = None,
        op_cfg: OpBackendConfig | None = None,
    ):
        super().__init__()
        head_dim = config.head_dim
        num_attention_heads = config.num_attention_heads
        kv_lora_rank = config.kv_lora_rank
        q_lora_rank = config.q_lora_rank
        qk_rope_head_dim = config.qk_rope_head_dim
        qk_nope_head_dim = config.qk_nope_head_dim
        v_head_dim = config.v_head_dim
        dropout = config.dropout
        qkv_bias = config.qkv_bias
        qk_norm = config.qk_norm
        o_bias = config.o_bias
        rms_norm_eps = config.rms_norm_eps
        sliding_window = config.sliding_window if config.sliding_window is not None else -1
        self.name = f"layers.{layer_idx}.self_attn"
        self.head_dim = head_dim
        self.hidden_size = hidden_size
        self.kv_lora_rank = kv_lora_rank
        self.qk_rope_head_dim = qk_rope_head_dim
        self.qk_nope_head_dim = qk_nope_head_dim
        self.v_head_dim = v_head_dim
        self.q_lora_rank = q_lora_rank
        self.dropout = dropout
        self.num_attention_heads = num_attention_heads
        # self.causal = casual
        self.qkv_bias = qkv_bias
        self.o_bias = o_bias
        self.qk_norm = qk_norm
        self.float8_cfg = float8_cfg
        self.generate_config = generate_config
        self.q_head_dim = qk_nope_head_dim + qk_rope_head_dim

        self.layer_idx = layer_idx

        if self.q_lora_rank is None:
            self.q_proj = build_linear(
                self.hidden_size,
                self.num_attention_heads * self.q_head_dim,
                bias=False,
                float8_cfg=self.float8_cfg,
            )
        else:
            self.q_a_proj = build_linear(
                self.hidden_size,
                self.q_lora_rank,
                bias=self.qkv_bias,
                float8_cfg=self.float8_cfg,
            )
            # The published GLM-5.3-Flash checkpoints carry rms_norm_eps=1e-5 for the
            # whole text stack; HF and Automodel build both a-layernorms from the text
            # config's eps. The RMSNorm class default (1e-6) is only a fallback for
            # callers without a config; GLM53 must pass the config value through.
            self.q_a_layernorm = RMSNorm(self.q_lora_rank, eps=rms_norm_eps, op_cfg=op_cfg)
            self.q_b_proj = build_linear(
                self.q_lora_rank,
                self.num_attention_heads * self.q_head_dim,
                bias=False,
                float8_cfg=self.float8_cfg,
            )

        self.kv_a_proj_with_mqa = build_linear(
            self.hidden_size,
            self.kv_lora_rank + self.qk_rope_head_dim,
            bias=self.qkv_bias,
            float8_cfg=self.float8_cfg,
        )
        self.kv_a_layernorm = RMSNorm(self.kv_lora_rank, eps=rms_norm_eps, op_cfg=op_cfg)
        self.kv_b_proj = build_linear(
            self.kv_lora_rank,
            self.num_attention_heads * (self.q_head_dim - self.qk_rope_head_dim + self.v_head_dim),
            bias=False,
            float8_cfg=self.float8_cfg,
        )

        self.o_proj = build_linear(
            self.num_attention_heads * self.v_head_dim,
            self.hidden_size,
            bias=self.o_bias,
            float8_cfg=self.float8_cfg,
        )

        self.softmax_scale = self.q_head_dim ** (-0.5)
        # 构造期解析生产 RoPE 算子；HF MLA 相邻对交织布局等价于偶数/奇数重排后的 split_half
        self.rope_op: RoPEOp = resolve_rope_op("split_half", respect_hf_oracle=False)
        # 构造期解析并预热生产注意力算子；XTUNER_HF_IMPL 仅在前向实时切回 oracle_op
        resolved_op_backend: AttnBackendName = resolve_backend_choice(
            op_cfg,
            "attn",
            op_override=op_backend,
            layer_type=layer_type,
            module_local_choice=config.op_backend,
        )
        self.op_backend: AttnBackendName = resolved_op_backend
        self.attn_op: AttnOp = resolve_attn_op(resolved_op_backend, respect_hf_oracle=False)

        if rope_scaling_cfg is not None:
            mscale_all_dim = rope_scaling_cfg.mscale_all_dim if rope_scaling_cfg.mscale_all_dim is not None else 0.0
            scaling_factor = rope_scaling_cfg.factor
            if mscale_all_dim:
                mscale = yarn_get_mscale(scaling_factor, mscale_all_dim)
                self.softmax_scale = self.softmax_scale * mscale * mscale

        self.window_size = (-1, -1)
        if layer_type == "sliding_attention":
            self.window_size = (sliding_window, sliding_window)

    def _apply_rotary_pos_emb(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        unsqueeze_dim: int = 1,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return _mla_apply_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim=unsqueeze_dim, rope_op=self.rope_op)

    def forward_training(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attn_meta: SequenceContext,
    ) -> torch.Tensor:
        bsz, q_len, _ = hidden_states.size()

        if self.q_lora_rank is None:
            q = self.q_proj(hidden_states)
        else:
            q = self.q_b_proj(self.q_a_layernorm(self.q_a_proj(hidden_states)))
        q = q.view(bsz, q_len, self.num_attention_heads, self.q_head_dim).transpose(1, 2)
        q_nope, q_pe = torch.split(q, [self.qk_nope_head_dim, self.qk_rope_head_dim], dim=-1)

        # Flash attention requires the input to have the shape
        # batch_size x seq_length x head_dim x hidden_dim
        # therefore we just need to keep the original shape
        compressed_kv = self.kv_a_proj_with_mqa(hidden_states)
        compressed_kv, k_pe = torch.split(compressed_kv, [self.kv_lora_rank, self.qk_rope_head_dim], dim=-1)
        k_pe = k_pe.view(bsz, q_len, 1, self.qk_rope_head_dim).transpose(1, 2)
        kv = (
            self.kv_b_proj(self.kv_a_layernorm(compressed_kv))
            .view(bsz, q_len, self.num_attention_heads, self.qk_nope_head_dim + self.v_head_dim)
            .transpose(1, 2)
        )

        k_nope, value_states = torch.split(kv, [self.qk_nope_head_dim, self.v_head_dim], dim=-1)

        cos, sin = position_embeddings
        q_pe, k_pe = self._apply_rotary_pos_emb(q_pe, k_pe, cos, sin)

        query_states = k_pe.new_empty(bsz, self.num_attention_heads, q_len, self.q_head_dim)
        query_states[:, :, :, : self.qk_nope_head_dim] = q_nope
        query_states[:, :, :, self.qk_nope_head_dim :] = q_pe

        key_states = k_pe.new_empty(bsz, self.num_attention_heads, q_len, self.q_head_dim)
        key_states[:, :, :, : self.qk_nope_head_dim] = k_nope
        key_states[:, :, :, self.qk_nope_head_dim :] = k_pe

        if self.q_head_dim != self.v_head_dim:
            value_states = F.pad(value_states, [0, self.q_head_dim - self.v_head_dim])

        assert query_states.size(0) == 1
        assert key_states.size(0) == 1
        assert value_states.size(0) == 1
        attn_output = flash_attn_varlen_func(
            query_states.transpose(1, 2).squeeze(0),
            key_states.transpose(1, 2).squeeze(0),
            value_states.transpose(1, 2).squeeze(0),
            cu_seqlens_q=attn_meta.cu_seq_lens_q,
            cu_seqlens_k=attn_meta.cu_seq_lens_k,
            max_seqlen_q=attn_meta.max_length_q,
            max_seqlen_k=attn_meta.max_length_k,
            dropout_p=self.dropout,
            window_size=self.window_size,
            softmax_scale=self.softmax_scale,
            causal=True,
            deterministic=XTUNER_DETERMINISTIC,
        )
        attn_output = cast(torch.Tensor, attn_output)
        if self.q_head_dim != self.v_head_dim:
            attn_output = attn_output[:, :, : self.v_head_dim]

        attn_output = attn_output.reshape(bsz, q_len, self.num_attention_heads * self.v_head_dim).contiguous()

        attn_output = self.o_proj(attn_output)

        return attn_output

    def prefilling(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        seq_ctx: SequenceContext,
        past_key_values: list[list[torch.Tensor]],
    ) -> torch.Tensor:
        bsz, q_len, _ = hidden_states.size()

        if self.q_lora_rank is None:
            q = self.q_proj(hidden_states)
        else:
            q = self.q_b_proj(self.q_a_layernorm(self.q_a_proj(hidden_states)))
        q = q.view(bsz, q_len, self.num_attention_heads, self.q_head_dim)
        q_nope, q_pe = torch.split(q, [self.qk_nope_head_dim, self.qk_rope_head_dim], dim=-1)

        # Flash attention requires the input to have the shape
        # batch_size x seq_length x head_dim x hidden_dim
        # therefore we just need to keep the original shape
        compressed_kv = self.kv_a_proj_with_mqa(hidden_states).view(
            bsz, q_len, -1, self.kv_lora_rank + self.qk_rope_head_dim
        )
        compressed_kv, k_pe = torch.split(compressed_kv, [self.kv_lora_rank, self.qk_rope_head_dim], dim=-1)

        compressed_kv = self.kv_a_layernorm(compressed_kv)
        k_pe = k_pe.view(bsz, q_len, -1, self.qk_rope_head_dim)

        # k_pe = k_pe.view(bsz, q_len, 1, self.qk_rope_head_dim).transpose(1, 2)
        kv = self.kv_b_proj(compressed_kv).view(
            bsz, q_len, self.num_attention_heads, self.qk_nope_head_dim + self.v_head_dim
        )

        compressed_kv = compressed_kv.view(bsz, q_len, -1, self.kv_lora_rank)

        k_nope, value_states = torch.split(kv, [self.qk_nope_head_dim, self.v_head_dim], dim=-1)

        cos, sin = position_embeddings
        q_pe = q_pe.transpose(1, 2)
        k_pe = k_pe.transpose(1, 2)
        q_pe, k_pe = self._apply_rotary_pos_emb(q_pe, k_pe, cos, sin)
        q_pe = q_pe.transpose(1, 2)
        k_pe = k_pe.transpose(1, 2)

        if isinstance(self.kv_b_proj.weight, DTensor):
            wkv_b = self.kv_b_proj.weight.to_local()
        else:
            wkv_b = cast(torch.Tensor, self.kv_b_proj.weight)

        wkv_b = wkv_b.view(self.num_attention_heads, -1, self.kv_lora_rank)

        query_states = k_pe.new_empty(bsz, q_len, self.num_attention_heads, self.q_head_dim)
        query_states[:, :, :, : self.qk_nope_head_dim] = q_nope
        query_states[:, :, :, self.qk_nope_head_dim :] = q_pe

        key_states = k_pe.new_empty(bsz, q_len, self.num_attention_heads, self.q_head_dim)
        key_states[:, :, :, : self.qk_nope_head_dim] = k_nope
        key_states[:, :, :, self.qk_nope_head_dim :] = k_pe

        if self.q_head_dim != self.v_head_dim:
            value_states = F.pad(value_states, [0, self.q_head_dim - self.v_head_dim])

        assert seq_ctx.block_table is not None
        bs = seq_ctx.block_table.size(0)
        from lmdeploy.pytorch.kernels import fill_kv_cache

        # TODO: support sliding attention in prefilling
        assert self.window_size == (-1, -1), "Sliding attention in prefilling is not supported yet."

        fill_kv_cache(
            torch.cat([compressed_kv, k_pe], dim=-1),
            k_pe.new_empty(bsz, q_len, 1, 0),
            past_key_values[self.layer_idx][0],
            past_key_values[self.layer_idx][1],
            seq_ctx.cu_seq_lens_q[:bs].cuda(),  # q_start_loc
            seq_ctx.seq_lens_q.cuda(),  # q_seq_length
            kv_seq_length=seq_ctx.seq_lens_k.cuda(),
            max_q_seq_length=seq_ctx.seq_lens_q.max().cuda(),
            block_offsets=seq_ctx.block_table,
        )  # type: ignore[assignment]

        attn_output = flash_attn_varlen_func(  # type: ignore
            query_states.squeeze(0),
            key_states.squeeze(0),
            value_states.squeeze(0),
            cu_seqlens_q=seq_ctx.cu_seq_lens_q,
            cu_seqlens_k=seq_ctx.cu_seq_lens_k,
            max_seqlen_q=seq_ctx.max_length_q,
            max_seqlen_k=seq_ctx.max_length_k,
            dropout_p=self.dropout,
            softmax_scale=self.softmax_scale,
            causal=True,
        )  # type: ignore[assignment]

        if self.q_head_dim != self.v_head_dim:
            attn_output = attn_output[:, :, : self.v_head_dim]

        attn_output = attn_output.reshape(bsz, q_len, self.num_attention_heads * self.v_head_dim).contiguous()

        attn_output = self.o_proj(attn_output)

        return attn_output

    def decoding(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        seq_ctx: SequenceContext,
        past_key_values: list[list[torch.Tensor]],
    ) -> torch.Tensor:
        bsz, q_len, _ = hidden_states.size()

        if self.q_lora_rank is None:
            q = self.q_proj(hidden_states)
        else:
            q = self.q_b_proj(self.q_a_layernorm(self.q_a_proj(hidden_states)))
        q = q.view(bsz, q_len, self.num_attention_heads, self.q_head_dim)
        # q_nope, q_pe = torch.split(
        #     q, [self.qk_nope_head_dim, self.qk_rope_head_dim], dim=-1
        # )

        q_nope = q[..., : self.qk_nope_head_dim]
        q_pe = q[..., self.qk_nope_head_dim :]

        # Flash attention requires the input to have the shape
        # batch_size x seq_length x head_dim x hidden_dim
        # therefore we just need to keep the original shape
        compressed_kv = self.kv_a_proj_with_mqa(hidden_states).view(
            bsz, q_len, -1, self.kv_lora_rank + self.qk_rope_head_dim
        )
        # compressed_kv, k_pe = torch.split(
        #     compressed_kv, [self.kv_lora_rank, self.qk_rope_head_dim], dim=-1
        # )

        _compressed_kv = compressed_kv[..., : self.kv_lora_rank]
        k_pe = compressed_kv[..., self.kv_lora_rank :]
        compressed_kv = _compressed_kv

        compressed_kv = self.kv_a_layernorm(compressed_kv).view(bsz, q_len, -1, self.kv_lora_rank)
        k_pe = k_pe.view(bsz, q_len, -1, self.qk_rope_head_dim)

        # k_pe = k_pe.view(bsz, q_len, 1, self.qk_rope_head_dim).transpose(1, 2)
        # kv = (
        #     self.kv_b_proj(self.kv_a_layernorm(compressed_kv))
        #     .view(bsz, q_len, self.num_heads, self.qk_nope_head_dim + self.v_head_dim)
        #     .transpose(1, 2)
        # )

        # k_nope, value_states = torch.split(
        #     kv, [self.qk_nope_head_dim, self.v_head_dim], dim=-1
        # )

        cos, sin = position_embeddings

        # cos = torch.load('cos.pth').cuda()
        # sin = torch.load('sin.pth').cuda()
        q_pe = q_pe.transpose(1, 2)
        k_pe = k_pe.transpose(1, 2)

        q_pe, k_pe = self._apply_rotary_pos_emb(q_pe, k_pe, cos, sin)
        q_pe = q_pe.transpose(1, 2)
        k_pe = k_pe.transpose(1, 2)

        if isinstance(self.kv_b_proj.weight, DTensor):
            wkv_b = self.kv_b_proj.weight.to_local()
        else:
            wkv_b = cast(torch.Tensor, self.kv_b_proj.weight)

        wkv_b = wkv_b.view(self.num_attention_heads, -1, self.kv_lora_rank)

        q_nope = torch.einsum("bshd,hdc->bshc", q_nope, wkv_b[:, : self.qk_nope_head_dim])

        query_states = torch.cat([q_nope, q_pe], dim=-1)

        assert seq_ctx.block_table is not None
        bs = seq_ctx.block_table.size(0)

        seq_lens_k = seq_ctx.seq_lens_k
        block_table = seq_ctx.block_table
        block_size = past_key_values[self.layer_idx][0].size(1)
        bs = block_table.size(0)

        assert seq_ctx.cu_seq_lens_k.numel() - 1 == bs, f"{seq_ctx.cu_seq_lens_k.numel()}, {bs}"

        block_index = block_table[:, 0] + (seq_lens_k[:bs] - 1) // block_size
        past_key_values[self.layer_idx][0][block_index, (seq_lens_k[:bs] - 1) % block_size] = torch.cat(
            [compressed_kv, k_pe], dim=-1
        )
        # past_key_values[self.layer_idx][0][block_index, (seq_lens_k[:bs] - 1) % block_size, :, self.kv_lora_rank:] = k_pe

        # TODO: support sliding attention in prefilling
        assert self.window_size == (-1, -1), "Sliding attention in prefilling is not supported yet."

        attn_output = flash_mla_decoding(
            query_states.view(q_len, bsz, self.num_attention_heads, -1),
            past_key_values[self.layer_idx][0],
            cache_seqlens=seq_ctx.seq_lens_k,
            softmax_scale=self.softmax_scale,
            block_table=seq_ctx.block_table,
            head_dim_v=self.kv_lora_rank,
            num_heads=self.num_attention_heads,
        )

        attn_output = torch.einsum("bshc,hdc->bshd", attn_output, wkv_b[:, -self.v_head_dim :])

        attn_output = attn_output.reshape(bsz, q_len, -1).contiguous()

        attn_output = self.o_proj(attn_output)

        return attn_output

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        seq_ctx: SequenceContext,
    ) -> AttentionOutput:
        bsz, q_len, _ = hidden_states.size()

        if self.q_lora_rank is None:
            q = self.q_proj(hidden_states)
        else:
            q = self.q_b_proj(self.q_a_layernorm(self.q_a_proj(hidden_states)))
        q = q.view(bsz, q_len, self.num_attention_heads, self.q_head_dim).transpose(1, 2)
        q_nope, q_pe = torch.split(q, [self.qk_nope_head_dim, self.qk_rope_head_dim], dim=-1)

        # Flash attention requires the input to have the shape
        # batch_size x seq_length x head_dim x hidden_dim
        # therefore we just need to keep the original shape
        compressed_kv = self.kv_a_proj_with_mqa(hidden_states)
        compressed_kv, k_pe = torch.split(compressed_kv, [self.kv_lora_rank, self.qk_rope_head_dim], dim=-1)
        k_pe = k_pe.view(bsz, q_len, 1, self.qk_rope_head_dim).transpose(1, 2)
        kv = (
            self.kv_b_proj(self.kv_a_layernorm(compressed_kv))
            .view(bsz, q_len, self.num_attention_heads, self.qk_nope_head_dim + self.v_head_dim)
            .transpose(1, 2)
        )

        k_nope, value_states = torch.split(kv, [self.qk_nope_head_dim, self.v_head_dim], dim=-1)

        cos, sin = position_embeddings
        # cos = torch.load('cos.pth').cuda()
        # sin = torch.load('sin.pth').cuda()
        q_pe, k_pe = self._apply_rotary_pos_emb(q_pe, k_pe, cos, sin)

        query_states = k_pe.new_empty(bsz, self.num_attention_heads, q_len, self.q_head_dim)
        query_states[:, :, :, : self.qk_nope_head_dim] = q_nope
        query_states[:, :, :, self.qk_nope_head_dim :] = q_pe

        key_states = k_pe.new_empty(bsz, self.num_attention_heads, q_len, self.q_head_dim)
        key_states[:, :, :, : self.qk_nope_head_dim] = k_nope
        key_states[:, :, :, self.qk_nope_head_dim :] = k_pe

        if self.q_head_dim != self.v_head_dim:
            value_states = F.pad(value_states, [0, self.q_head_dim - self.v_head_dim])

        assert query_states.size(0) == 1
        assert key_states.size(0) == 1
        assert value_states.size(0) == 1

        sp_mesh = seq_ctx.sequence_parallel_mesh
        sp_size = sp_mesh.size() if sp_mesh is not None else 1
        if sp_mesh is not None and sp_size > 1:
            if self.num_attention_heads % sp_size != 0:
                raise ValueError(
                    f"num_attention_heads ({self.num_attention_heads}) must be divisible by sp_size ({sp_size})"
                )
            query_states = ulysses_all_to_all(query_states, scatter_dim=1, gather_dim=2, mesh=sp_mesh)
            key_states = ulysses_all_to_all(key_states, scatter_dim=1, gather_dim=2, mesh=sp_mesh)
            value_states = ulysses_all_to_all(value_states, scatter_dim=1, gather_dim=2, mesh=sp_mesh)

        raw_output: torch.Tensor
        softmax_lse: torch.Tensor | None = None
        active_op = self.attn_op.oracle_op() if use_hf_oracle() else self.attn_op
        attn_op_outputs = active_op(
            query_states,
            key_states,
            value_states,
            cu_seqlens_q=seq_ctx.cu_seq_lens_q,
            cu_seqlens_k=seq_ctx.cu_seq_lens_k,
            cu_seqlens_q_cpu=seq_ctx.cu_seq_lens_q_cpu,
            max_seqlen_q=seq_ctx.max_length_q,
            max_seqlen_k=seq_ctx.max_length_k,
            window_size=self.window_size,
            dropout_p=self.dropout,
            softmax_scale=self.softmax_scale,
            causal=True,
            deterministic=XTUNER_DETERMINISTIC,
        )
        raw_output = attn_op_outputs["raw_output"]
        softmax_lse = attn_op_outputs["softmax_lse"]
        if softmax_lse is not None:
            softmax_lse = softmax_lse.detach()
        elif attn_op_outputs["attn_logits"] is not None:
            softmax_lse = torch.logsumexp(attn_op_outputs["attn_logits"], dim=-1).detach()

        if self.q_head_dim != self.v_head_dim:
            raw_output = raw_output[..., : self.v_head_dim]

        if sp_mesh is not None and sp_size > 1:
            raw_output = ulysses_all_to_all(raw_output, scatter_dim=1, gather_dim=2, mesh=sp_mesh)

        raw_output = raw_output.reshape(bsz, q_len, self.num_attention_heads * self.v_head_dim).contiguous()
        projected_output = self.o_proj(raw_output)

        # TODO: Apply the same output interface to decoding @nil0x9
        return AttentionOutput(
            projected_output=projected_output,
            raw_output=raw_output,
            softmax_lse=softmax_lse,
        )

    def build_kv_cache(
        self, max_batch_size: int | None = None, max_length: int | None = None, block_size: int | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        head_dim = self.kv_lora_rank + self.qk_rope_head_dim
        num_heads = 1

        generate_config = self.generate_config
        assert generate_config is not None, "Model configuration for generation is not set."

        max_length = max_length or generate_config.max_length
        block_size = block_size or generate_config.block_size
        max_batch_size = max_batch_size or generate_config.max_batch_size

        num_blocks = min(max_batch_size, max_length // block_size * max_batch_size)

        if generate_config.dtype == "bf16":
            dtype = torch.bfloat16
        else:
            raise ValueError(f"Unsupported dtype: {generate_config.dtype}")

        cache_k = torch.zeros(num_blocks, block_size, num_heads, head_dim, dtype=dtype, device="cuda")
        cache_v = torch.zeros(num_blocks, block_size, num_heads, head_dim, dtype=dtype, device="cuda")

        return cache_k, cache_v

    @overload  # type: ignore
    def __call__(  # type: ignore
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        seq_ctx: SequenceContext,
    ) -> AttentionOutput: ...

    __call__ = nn.Module.__call__
