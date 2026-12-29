# Copyright (c) OpenMMLab. All rights reserved.

from typing import Annotated, Literal, cast

import torch
from cyclopts import Parameter
from mmengine import is_installed
from pydantic import ConfigDict, model_validator
from torch import nn
from torch.distributed.tensor import DTensor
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
    AttnOpOutputs,
    OpBackendConfig,
    QueryScaleOp,
    RoPEOp,
    RoPEStyleName,
    flash_attn_varlen_func,
    resolve_attn_op,
    resolve_backend_choice,
    resolve_rope_op,
    slice_sinks_for_sp,
    use_hf_oracle,
)
from xtuner.v1.ops_core.base import AttnBackendName
from xtuner.v1.ops_core.comm.all_to_all import ulysses_all_to_all
from xtuner.v1.utils import XTUNER_DETERMINISTIC, get_device, get_logger, log_rank0

from .attn_outputs import AttentionOutput
from .kv_cache import fill_paged_kv_cache


logger = get_logger()


def repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    """Expand ``(batch, num_kv_heads, seqlen, head_dim)`` KV heads by ``n_rep`` repetitions."""
    batch, num_key_value_heads, slen, head_dim = hidden_states.shape
    if n_rep == 1:
        return hidden_states
    hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_key_value_heads, n_rep, slen, head_dim)
    return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)


class MHAConfig(SelfAttentionConfig):
    model_config = ConfigDict(title="Base attention config for xtuner", extra="forbid")
    num_attention_heads: Annotated[int, Parameter(group="attention")]
    num_key_value_heads: int
    head_dim: Annotated[int, Parameter(group="attention")]
    dropout: Annotated[float, Parameter(group="attention")] = 0.0
    # casual: bool = True
    qkv_bias: Annotated[bool, Parameter(group="attention")] = False
    qk_norm: bool = False
    rms_norm_eps: float = 1e-06
    rms_norm_type: Literal["default", "zero_centered"] = "default"
    o_bias: Annotated[bool, Parameter(group="attention")] = False
    sliding_window: Annotated[int | None, Parameter(group="attention")] = -1
    with_sink: Annotated[bool, Parameter(group="attention")] = False
    with_gate: Annotated[bool, Parameter(group="attention")] = False
    # 预留非对称 v_head_dim（如 MiMo QK=192, V=128）、per_head 标量门控、rope_style=None 纯 NoPE 槽位；默认沿用 head_dim 与无门控
    v_head_dim: int | None = None
    # 预留非对称 v_head_dim、per_head 门控、SSMax query_scale_op 与 L2 model/<family>/ops/ 直传槽位
    gate_mode: Literal["none", "elementwise", "per_head"] = "none"
    rope_style: RoPEStyleName | None = "split_half"
    attn_impl: Literal[
        "flash_attention",
        "flex_attention",
        "eager_attention",
        "auto",
        "torch",
        "flash_v2",
        "flash_v3",
        "flash_v4",
        "flex",
        "npu",
    ] = "flash_attention"

    @model_validator(mode="after")
    def _sync_gate_mode(self) -> "MHAConfig":
        if self.with_gate and self.gate_mode == "none":
            self.gate_mode = "elementwise"
        elif self.gate_mode == "elementwise":
            self.with_gate = True
        return self

    def model_post_init(self, _):
        if self.attn_impl == "flash_attention" and get_device() == "cuda":
            if not (is_installed("flash-attn") or is_installed("flash-attn-3")):
                log_rank0.warning("flash-attn is not installed, using `flex_attention` instead.")
                self.attn_impl = "flex_attention"
        return self

    def build(
        self,
        hidden_size: int,
        layer_type: Literal["full_attention", "sliding_attention"] | None = None,
        layer_idx: int = 0,
        rope_scaling_cfg: RopeScalingConfig | None = None,
        generate_config: GenerateConfig | None = None,
        float8_cfg: Float8Config | None = None,
        op_cfg: OpBackendConfig | None = None,
        query_scale_op: QueryScaleOp | None = None,
        attn_op_override: AttnOp | None = None,
        rope_op_override: RoPEOp | None = None,
    ) -> "MultiHeadAttention":
        # 预留 SSMax query_scale_op 与 L2 model/<family>/ops/ 注意力对象 1 跳直传；None 时按 attn_impl/op_cfg 解析
        return MultiHeadAttention(
            self,
            hidden_size=hidden_size,
            layer_type=layer_type,
            layer_idx=layer_idx,
            rope_scaling_cfg=rope_scaling_cfg,
            generate_config=generate_config,
            float8_cfg=float8_cfg,
            op_cfg=op_cfg,
            query_scale_op=query_scale_op,
            attn_op_override=attn_op_override,
            rope_op_override=rope_op_override,
        )


@torch.library.custom_op("xtuner::paged_attention_decoding", mutates_args=())
def paged_attention_decoding(
    query_states: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    cache_seqlens: torch.Tensor,
    block_table: torch.Tensor,
) -> torch.Tensor:
    from flash_attn import flash_attn_with_kvcache

    bs = block_table.size(0)
    attn_outputs = cast(
        torch.Tensor,
        flash_attn_with_kvcache(
            query_states.transpose(1, 2).transpose(0, 1)[:bs],
            key_cache,
            value_cache,
            cache_seqlens=cache_seqlens,
            block_table=block_table,
            causal=True,
        ),
    )
    return attn_outputs


@paged_attention_decoding.register_fake
def paged_attention_decoding_fake(
    query_states: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    cache_seqlens: torch.Tensor,
    block_table: torch.Tensor,
):
    bs = block_table.size(0)
    return torch.empty_like(query_states.transpose(1, 2).transpose(0, 1)[:bs])


_LEGACY_ATTN_BACKEND_MAP: dict[str, AttnBackendName] = {
    "flash_attention": "auto",
    "flex_attention": "flex",
    "eager_attention": "torch",
}


class MultiHeadAttention(nn.Module):
    """Multi-headed attention from 'Attention Is All You Need' paper."""

    # 预留非对称 v_head_dim、per_head 门控、SSMax query_scale_op 与 L2 model/<family>/ops/ 直传槽位
    def __init__(
        self,
        config: MHAConfig,
        *,
        hidden_size: int,
        layer_idx: int = 0,
        layer_type: Literal["full_attention", "sliding_attention"] | None = None,
        rope_scaling_cfg: RopeScalingConfig | None = None,
        float8_cfg: Float8Config | None = None,
        generate_config: GenerateConfig | None = None,
        op_cfg: OpBackendConfig | None = None,
        query_scale_op: QueryScaleOp | None = None,
        attn_op_override: AttnOp | None = None,
        rope_op_override: RoPEOp | None = None,
    ):
        super().__init__()
        head_dim = config.head_dim
        num_attention_heads = config.num_attention_heads
        num_key_value_heads = config.num_key_value_heads
        dropout = config.dropout
        qkv_bias = config.qkv_bias
        qk_norm = config.qk_norm
        rms_norm_eps = config.rms_norm_eps
        rms_norm_type = config.rms_norm_type
        o_bias = config.o_bias
        with_sink = config.with_sink
        with_gate = config.with_gate
        v_head_dim = config.v_head_dim
        gate_mode = config.gate_mode
        rope_style = config.rope_style
        attn_impl = config.attn_impl
        sliding_window = config.sliding_window
        self.name = f"layers.{layer_idx}.self_attn"
        self.head_dim = head_dim
        self.v_head_dim = v_head_dim or head_dim
        self.hidden_size = hidden_size
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.num_attention_groups = num_attention_heads // num_key_value_heads
        self.scaling = self.head_dim**-0.5
        self.dropout = dropout
        self.qkv_bias = qkv_bias
        self.qk_norm = qk_norm
        self.rms_norm_eps = rms_norm_eps
        self.rms_norm_type = rms_norm_type
        self.o_bias = o_bias
        self.generate_config = generate_config
        self.float8_cfg = float8_cfg
        self.layer_idx = layer_idx

        if gate_mode == "none" and with_gate:
            gate_mode = "elementwise"
        self.gate_mode = gate_mode
        self.with_gate = gate_mode == "elementwise"

        q_out = (
            self.num_attention_heads * (head_dim + self.v_head_dim)
            if gate_mode == "elementwise"
            else self.num_attention_heads * head_dim
        )
        q_float8_cfg = self.float8_cfg if q_out % 128 == 0 else None
        self.q_proj = build_linear(self.hidden_size, q_out, bias=self.qkv_bias, float8_cfg=q_float8_cfg)
        self.k_proj = build_linear(
            self.hidden_size,
            self.num_key_value_heads * self.head_dim,
            bias=self.qkv_bias,
            float8_cfg=self.float8_cfg,
        )
        self.v_proj = build_linear(
            self.hidden_size,
            self.num_key_value_heads * self.v_head_dim,
            bias=self.qkv_bias,
            float8_cfg=self.float8_cfg,
        )
        self.o_proj = build_linear(
            self.num_attention_heads * self.v_head_dim,
            self.hidden_size,
            bias=self.o_bias,
            float8_cfg=self.float8_cfg if (self.num_attention_heads * self.v_head_dim) % 128 == 0 else None,
        )
        # per_head 门控为每头独立标量，维度通常非 128 对齐，显式禁 FP8 防 TileWiseFloat8Linear 报错
        self.o_gate_proj: nn.Module | None = None
        if gate_mode == "per_head":
            gate_f8 = self.float8_cfg if (num_attention_heads % 128 == 0 and hidden_size % 128 == 0) else None
            self.o_gate_proj = build_linear(self.hidden_size, num_attention_heads, bias=False, float8_cfg=gate_f8)

        if self.qk_norm:
            self.q_norm = RMSNorm(self.head_dim, eps=self.rms_norm_eps, type=self.rms_norm_type, op_cfg=op_cfg)
            self.k_norm = RMSNorm(self.head_dim, eps=self.rms_norm_eps, type=self.rms_norm_type, op_cfg=op_cfg)

        self.with_sink = with_sink
        if self.with_sink:
            self.sinks = nn.Parameter(torch.empty(self.num_attention_heads))

        self.window_size = (-1, -1)
        if layer_type == "sliding_attention" and sliding_window is not None:
            self.window_size = (sliding_window, sliding_window)

        if rope_style == "split_half" and rope_scaling_cfg is not None:
            if rope_scaling_cfg.fope_sep_head:
                rope_style = "fope_sep_head"
            elif rope_scaling_cfg.partial_rotary_factor != 1.0:
                rope_style = "partial_split_half"
        self.rope_style = rope_style
        if rope_op_override is not None:
            rope_op_override.require_available(get_device())
            self.rope_op: RoPEOp | None = rope_op_override
        elif rope_style is not None:
            self.rope_op = resolve_rope_op(rope_style)
        else:
            self.rope_op = None
        self.apply_rotary_emb = self.rope_op

        local_backend: AttnBackendName = (
            _LEGACY_ATTN_BACKEND_MAP[attn_impl]
            if attn_impl in _LEGACY_ATTN_BACKEND_MAP
            else cast(AttnBackendName, attn_impl)
        )
        resolved_attn: AttnBackendName | AttnOp = resolve_backend_choice(
            op_cfg,
            "attn",
            op_override=attn_op_override,
            layer_type=layer_type,
            module_local_choice=local_backend,
        )
        # 在 __init__（torch.compile 外）预热并保存生产注意力算子；显式忽略瞬时 XTUNER_HF_IMPL 且不篡改进程环境变量
        if isinstance(resolved_attn, AttnOp):
            resolved_attn.require_available(get_device())
            self.attn_op: AttnOp = resolved_attn
        else:
            self.attn_op = resolve_attn_op(resolved_attn, respect_hf_oracle=False)
        self.supports_fullgraph_compile: bool = self.attn_op.supports_fullgraph_compile
        self.query_scale_op = query_scale_op
        self.attn_impl_func = self.attn_op

    def prefilling(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        seq_ctx: SequenceContext,
        past_key_values: list[list[torch.Tensor]],
    ) -> torch.Tensor:
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)
        v_shape = (*input_shape, -1, self.v_head_dim)

        query_states = self.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        key_states = self.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        value_states = self.v_proj(hidden_states).view(v_shape).transpose(1, 2)

        if self.qk_norm:
            query_states = self.q_norm(query_states)
            key_states = self.k_norm(key_states)

        if self.rope_op is not None and position_embeddings is not None:
            cos, sin = position_embeddings
            active_rope = self.rope_op.oracle_op() if use_hf_oracle() else self.rope_op
            q_rot, k_rot = active_rope(query_states, key_states, cos, sin)
            assert k_rot is not None
            query_states, key_states = q_rot, k_rot

        # TODO: support sliding attention in prefilling
        assert self.window_size == (-1, -1), "Sliding attention in prefilling is not supported yet."
        fill_paged_kv_cache(
            key_states,
            value_states,
            past_key_values[self.layer_idx][0],
            past_key_values[self.layer_idx][1],
            seq_ctx.cu_seq_lens_q,
            seq_ctx.cu_seq_lens_k,
            seq_ctx.max_length_q,
            seq_ctx.max_length_k,
            seq_ctx.block_table,
        )

        assert query_states.size(0) == 1
        assert key_states.size(0) == 1
        assert value_states.size(0) == 1

        attn_output = cast(
            torch.Tensor,
            flash_attn_varlen_func(
                query_states.transpose(1, 2).squeeze(0),
                key_states.transpose(1, 2).squeeze(0),
                value_states.transpose(1, 2).squeeze(0),
                cu_seqlens_q=seq_ctx.cu_seq_lens_q,
                cu_seqlens_k=seq_ctx.cu_seq_lens_k,
                max_seqlen_q=seq_ctx.max_length_q,
                max_seqlen_k=seq_ctx.max_length_k,
                dropout_p=self.dropout,
                causal=True,
            ),
        )

        attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        attn_output = self.o_proj(attn_output)
        return attn_output

    def decoding(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        seq_ctx: SequenceContext,
        past_key_values: list[list[torch.Tensor]],
    ) -> torch.Tensor:
        assert seq_ctx.block_table is not None
        assert self.layer_idx is not None

        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)
        v_shape = (*input_shape, -1, self.v_head_dim)

        query_states = self.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        key_states = self.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        value_states = self.v_proj(hidden_states).view(v_shape).transpose(1, 2)

        if self.qk_norm:
            query_states = self.q_norm(query_states)
            key_states = self.k_norm(key_states)

        if self.rope_op is not None and position_embeddings is not None:
            cos, sin = position_embeddings
            active_rope = self.rope_op.oracle_op() if use_hf_oracle() else self.rope_op
            q_rot, k_rot = active_rope(query_states, key_states, cos, sin)
            assert k_rot is not None
            query_states, key_states = q_rot, k_rot

        seq_lens_k = seq_ctx.seq_lens_k
        block_table = seq_ctx.block_table
        block_size = past_key_values[self.layer_idx][0].size(1)
        bs = block_table.size(0)

        assert seq_ctx.cu_seq_lens_k.numel() - 1 == bs, f"{seq_ctx.cu_seq_lens_k.numel()}, {bs}"

        _key_states = key_states.transpose(1, 2).squeeze(0)
        _value_states = value_states.transpose(1, 2).squeeze(0)

        block_index = block_table[:, 0] + (seq_lens_k[:bs] - 1) // block_size
        past_key_values[self.layer_idx][0][block_index, (seq_lens_k[:bs] - 1) % block_size] = _key_states
        past_key_values[self.layer_idx][1][block_index, (seq_lens_k[:bs] - 1) % block_size] = _value_states

        assert self.window_size == (-1, -1), "Sliding attention in prefilling is not supported yet."
        attn_output = paged_attention_decoding(
            query_states,
            past_key_values[self.layer_idx][0],
            past_key_values[self.layer_idx][1],
            seq_lens_k,
            block_table,
        )

        attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        attn_output = self.o_proj(attn_output)
        return attn_output

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None,
        seq_ctx: SequenceContext,
    ) -> AttentionOutput:
        """Forward pass for the Multi-Head Attention module.

        This method dispatches to specific forward implementations based on the
        attention context (training, prefilling, or decoding).

        Args:
            hidden_states (torch.Tensor): The input hidden states, typically of shape
                (batch_size, seq_len, hidden_size).
            position_embeddings (tuple[torch.Tensor, torch.Tensor] | None): Tuple containing
                positional embedding tensors for rotary position embeddings (cos, sin); None for NoPE.
            seq_ctx (SequenceContext): Context information about the sequences being processed,
                containing metadata like sequence lengths and attention masks.

        Returns:
            AttentionOutput: Projected output plus raw attention outputs.
        """
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)
        v_shape = (*input_shape, -1, self.v_head_dim)

        if self.gate_mode == "elementwise":
            q_view = self.q_proj(hidden_states).view(
                *input_shape, self.num_attention_heads, self.head_dim + self.v_head_dim
            )
            query_states, gate_v = torch.split(q_view, [self.head_dim, self.v_head_dim], dim=-1)
            gate: torch.Tensor | None = gate_v.reshape(*input_shape, -1)
            query_states = query_states.reshape(hidden_shape)
        elif self.gate_mode == "per_head":
            assert self.o_gate_proj is not None
            gate = self.o_gate_proj(hidden_states)
            query_states = self.q_proj(hidden_states).view(hidden_shape)
        else:
            gate = None
            query_states = self.q_proj(hidden_states).view(hidden_shape)
        key_states = self.k_proj(hidden_states).view(hidden_shape)
        value_states = self.v_proj(hidden_states).view(v_shape)

        if self.qk_norm:
            query_states = self.q_norm(query_states)
            key_states = self.k_norm(key_states)

        query_states = query_states.transpose(1, 2)  # [b, n_head, seq , head_dim]
        key_states = key_states.transpose(1, 2)
        value_states = value_states.transpose(1, 2)

        if self.rope_op is not None and position_embeddings is not None:
            cos, sin = position_embeddings
            active_rope = self.rope_op.oracle_op() if use_hf_oracle() else self.rope_op
            q_rot, k_rot = active_rope(query_states, key_states, cos, sin)
            assert k_rot is not None
            query_states, key_states = q_rot, k_rot

        if seq_ctx.sequence_parallel_mesh and seq_ctx.sequence_parallel_mesh.size() > 1:
            sp_size = seq_ctx.sequence_parallel_mesh.size()
            num_kv_heads = key_states.size(1)
            if sp_size > num_kv_heads:
                assert sp_size % num_kv_heads == 0
                key_states = repeat_kv(key_states, sp_size // num_kv_heads)
                value_states = repeat_kv(value_states, sp_size // num_kv_heads)

            query_states = ulysses_all_to_all(
                query_states,
                scatter_dim=1,
                gather_dim=2,
                mesh=seq_ctx.sequence_parallel_mesh,
            )
            key_states = ulysses_all_to_all(
                key_states,
                scatter_dim=1,
                gather_dim=2,
                mesh=seq_ctx.sequence_parallel_mesh,
            )
            value_states = ulysses_all_to_all(
                value_states,
                scatter_dim=1,
                gather_dim=2,
                mesh=seq_ctx.sequence_parallel_mesh,
            )

        assert query_states.size(0) == 1
        assert key_states.size(0) == 1
        assert value_states.size(0) == 1

        s_aux: torch.Tensor | None = None
        if self.with_sink:
            sinks = self.sinks.to_local() if isinstance(self.sinks, DTensor) else self.sinks
            sp_mesh = seq_ctx.sequence_parallel_mesh
            # Ulysses all-to-all 后本 rank 只持有 1/sp_size 的 Q 头，sink 必须同步切到对应本地头区间
            if sp_mesh is not None and sp_mesh.size() > 1:
                s_aux = slice_sinks_for_sp(sinks, sp_rank=sp_mesh.get_local_rank(), sp_size=sp_mesh.size())
            else:
                s_aux = sinks

        if self.query_scale_op is not None:
            query_states = self.query_scale_op(query_states, seq_ctx.cu_seq_lens_q)

        # XTUNER_HF_IMPL=true 时调用算子自决的 oracle_op()（如 L2 私有注意力回退到自身 Torch 参考实现）
        active_attn = self.attn_op.oracle_op() if use_hf_oracle() else self.attn_op
        attn_op_outputs: AttnOpOutputs = active_attn(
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
            softmax_scale=self.scaling,
            causal=True,
            deterministic=XTUNER_DETERMINISTIC,
            s_aux=s_aux,
        )

        raw_output = attn_op_outputs["raw_output"]
        if seq_ctx.sequence_parallel_mesh and seq_ctx.sequence_parallel_mesh.size() > 1:
            raw_output = ulysses_all_to_all(
                raw_output,
                scatter_dim=1,
                gather_dim=2,
                mesh=seq_ctx.sequence_parallel_mesh,
            )

        if self.gate_mode == "elementwise":
            assert gate is not None
            raw_output = raw_output.reshape(*input_shape, -1).contiguous() * torch.sigmoid(gate)
        elif self.gate_mode == "per_head":
            assert gate is not None and self.o_gate_proj is not None
            gated = raw_output.reshape(*input_shape, self.num_attention_heads, self.v_head_dim) * torch.sigmoid(
                gate
            ).unsqueeze(-1)
            raw_output = gated.reshape(*input_shape, -1).contiguous()
        else:
            raw_output = raw_output.reshape(*input_shape, -1).contiguous()

        projected_output = self.o_proj(raw_output)
        return AttentionOutput(
            projected_output=projected_output,
            raw_output=attn_op_outputs["raw_output"],
            softmax_lse=attn_op_outputs["softmax_lse"],
            attn_logits=attn_op_outputs["attn_logits"],
        )

    def build_kv_cache(
        self, max_batch_size: int | None = None, max_length: int | None = None, block_size: int | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        num_heads = self.num_key_value_heads

        generate_config = self.generate_config
        assert generate_config is not None, "Model configuration for generation is not set."

        max_length = max_length or generate_config.max_length
        block_size = block_size or generate_config.block_size
        max_batch_size = max_batch_size or generate_config.max_batch_size

        num_blocks = min(max_batch_size, max_length // block_size * max_batch_size)
        block_size = block_size or generate_config.block_size

        if generate_config.dtype == "bf16":
            dtype = torch.bfloat16
        else:
            raise ValueError(f"Unsupported dtype: {generate_config.dtype}")

        cache_k = torch.zeros(num_blocks, block_size, num_heads, self.head_dim, dtype=dtype, device="cuda")
        cache_v = torch.zeros(num_blocks, block_size, num_heads, self.v_head_dim, dtype=dtype, device="cuda")

        return cache_k, cache_v

    @overload  # type: ignore
    def __call__(  # type: ignore
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None,
        seq_ctx: SequenceContext,
    ) -> AttentionOutput: ...

    __call__ = nn.Module.__call__
