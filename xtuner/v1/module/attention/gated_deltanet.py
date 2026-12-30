# Copyright (c) OpenMMLab. All rights reserved.

from typing import Annotated, cast

import torch
import torch.nn.functional as F
from cyclopts import Parameter
from pydantic import BaseModel, ConfigDict
from torch import nn
from torch.distributed.tensor import DTensor
from typing_extensions import overload

from xtuner.v1.data_proto import SequenceContext
from xtuner.v1.float8.config import Float8Config
from xtuner.v1.ops.comm.all_to_all import ulysses_all_to_all
from xtuner.v1.utils import get_logger

from ...ops.gated_deltanet import _hf_impl_enabled, get_causal_conv1d_fn, get_chunk_gated_delta_rule_fn
from ...ops.gated_deltanet.gen_seq_idx import gen_seq_idx
from ...ops.tree_linear_attn import apply_tree_conv1d_boundary_patch, tree_chunk_linear_attn
from ..linear import build_linear
from .attn_outputs import AttnOutputs


class _TreeMetaRequiredError(NotImplementedError, ValueError):
    """Tree packing without ``tree_meta`` (e.g. a stray block_mask-only
    context).

    Inherits from both ``NotImplementedError`` (the Phase-1 guard contract) and ``ValueError``
    so callers expecting either fail-fast type receive a clear ``tree_meta`` requirement.
    """


def _require_tree_meta(seq_ctx: SequenceContext) -> None:
    if seq_ctx.tree_meta is None and seq_ctx.block_mask is not None:
        raise _TreeMetaRequiredError(
            "GatedDeltaNet tree packing requires SequenceContext.tree_meta; block_mask-only contexts are not supported"
        )


# Temporary solution: use separate function objects for each call site, Dynamo will cache them separately
def _all_to_all_conv_pre_qk(x, scatter_dim, gather_dim, mesh):
    return ulysses_all_to_all(x, scatter_dim=scatter_dim, gather_dim=gather_dim, mesh=mesh)


def _all_to_all_conv_pre_v(x, scatter_dim, gather_dim, mesh):
    return ulysses_all_to_all(x, scatter_dim=scatter_dim, gather_dim=gather_dim, mesh=mesh)


def _all_to_all_gb(x, scatter_dim, gather_dim, mesh):
    return ulysses_all_to_all(x, scatter_dim=scatter_dim, gather_dim=gather_dim, mesh=mesh)


def _all_to_all_out(x, scatter_dim, gather_dim, mesh):
    return ulysses_all_to_all(x, scatter_dim=scatter_dim, gather_dim=gather_dim, mesh=mesh)


_fused_rms_norm_gated_import_error: ImportError | None = None

try:
    from fla.modules import FusedRMSNormGated as FLA_FusedRMSNormGated

    class FusedRMSNormGated(FLA_FusedRMSNormGated):
        def forward(
            self,
            x: torch.Tensor,
            g: torch.Tensor,
            residual: torch.Tensor | None = None,
            prenorm: bool = False,
            residual_in_fp32: bool = False,
        ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
            from ...ops.gated_deltanet.rms_norm_gated import rms_norm_gated

            weight = self.weight
            if isinstance(weight, DTensor):
                weight = weight.to_local()

            if (
                _hf_impl_enabled()
                and self.activation in ("silu", "swish")
                and self.bias is None
                and residual is None
                and not prenorm
            ):
                # HF rounds the normalized value to the input dtype before multiplying by weight and gate.
                input_dtype = x.dtype
                x = x.float()
                x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
                x = weight * x.to(input_dtype)
                return (x * F.silu(g.float())).to(input_dtype)

            return rms_norm_gated(
                x,
                g,
                weight,
                self.bias,
                self.activation,
                residual=residual,
                eps=self.eps,
                prenorm=prenorm,
                residual_in_fp32=residual_in_fp32,
            )

except (ImportError, ModuleNotFoundError) as e:
    has_fused_rms_norm_gated = False
    FusedRMSNormGated = None  # type: ignore
    _fused_rms_norm_gated_import_error = e
else:
    has_fused_rms_norm_gated = True
    _fused_rms_norm_gated_import_error = None

logger = get_logger()


class GatedDeltaNetConfig(BaseModel):
    model_config = ConfigDict(title="Base attention config for xtuner", extra="forbid")
    num_value_heads: Annotated[int, Parameter(group="attention")]
    num_key_heads: Annotated[int, Parameter(group="attention")]
    key_head_dim: Annotated[int, Parameter(group="attention")]
    value_head_dim: Annotated[int, Parameter(group="attention")]
    conv_kernel_dim: Annotated[int, Parameter(group="attention")]
    hidden_act: Annotated[str, Parameter(group="model")]  # key defined in `transformers.activations.ACT2CLS`
    rms_norm_eps: Annotated[float, Parameter(group="attention")]

    def build(
        self,
        hidden_size: int,
        float8_cfg: Float8Config | None = None,
        **kwargs,
    ) -> "GatedDeltaNet":
        return GatedDeltaNet(
            **self.model_dump(),
            hidden_size=hidden_size,
            float8_cfg=float8_cfg,
        )


class GatedDeltaNet(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        num_value_heads: int,
        num_key_heads: int,
        key_head_dim: int,
        value_head_dim: int,
        conv_kernel_dim: int,
        hidden_act: str,
        rms_norm_eps: float,
        layer_idx: int = 0,
        float8_cfg: Float8Config | None = None,
    ) -> None:
        super().__init__()
        self.name = f"layers.{layer_idx}.gate_deltanet"
        self.float8_cfg = float8_cfg

        self.hidden_size = hidden_size
        self.num_v_heads = num_value_heads
        self.num_k_heads = num_key_heads
        self.head_k_dim = key_head_dim
        self.head_v_dim = value_head_dim
        self.key_dim = self.head_k_dim * self.num_k_heads
        self.value_dim = self.head_v_dim * self.num_v_heads

        self.conv_kernel_size = conv_kernel_dim
        self.layer_idx = layer_idx
        self.activation = hidden_act
        self.rms_norm_eps = rms_norm_eps

        # QKV
        self.conv_dim = self.key_dim * 2 + self.value_dim
        self.conv1d = nn.Conv1d(
            in_channels=self.conv_dim,
            out_channels=self.conv_dim,
            bias=False,
            kernel_size=self.conv_kernel_size,
            groups=self.conv_dim,
            padding=self.conv_kernel_size - 1,
        )

        # time step projection (discretization)
        # instantiate once and copy inv_dt in init_weights of PretrainedModel
        self.dt_bias = nn.Parameter(torch.ones(self.num_v_heads))

        A = torch.empty(self.num_v_heads).uniform_(0, 16)
        self.A_log = nn.Parameter(torch.log(A))
        # Qwen3.5 keeps the per-head decay and the gated-RMSNorm weight in fp32 upstream; read by
        # `BaseModel.precision`. Names are runtime names, so they do not follow the HF `linear_attn`
        # namespace this module maps to on save.
        self.fp32_param_names = ("A_log", "norm.weight")

        # Resolved at build time so `XTUNER_HF_IMPL` selects the HF-native fla call patterns
        # (same convention as `get_attn_impl_fn`).
        if not has_fused_rms_norm_gated:
            assert _fused_rms_norm_gated_import_error is not None
            raise _fused_rms_norm_gated_import_error
        assert FusedRMSNormGated is not None
        self.causal_conv1d_fn = get_causal_conv1d_fn()
        self.chunk_gated_delta_rule = get_chunk_gated_delta_rule_fn()
        self.norm = FusedRMSNormGated(self.head_v_dim, eps=self.rms_norm_eps, activation=self.activation)

        self.out_proj = build_linear(
            self.value_dim,
            self.hidden_size,
            bias=False,
            float8_cfg=self.float8_cfg,
        )

        self.in_proj_qkv = build_linear(
            self.hidden_size,
            self.key_dim * 2 + self.value_dim,
            bias=False,
            float8_cfg=self.float8_cfg,
        )
        self.in_proj_z = build_linear(
            self.hidden_size,
            self.value_dim,
            bias=False,
            float8_cfg=self.float8_cfg,
        )
        self.in_proj_b = build_linear(self.hidden_size, self.num_v_heads, bias=False)
        self.in_proj_a = build_linear(self.hidden_size, self.num_v_heads, bias=False)

    def get_muon_split_sizes(self) -> dict[nn.Parameter, tuple[int, ...]]:
        """Return the logical Q, K, and V row blocks for MuonSplit."""
        return {
            cast(nn.Parameter, self.in_proj_qkv.weight): (
                self.key_dim,
                self.key_dim,
                self.value_dim,
            )
        }

    def forward_for_sp(
        self,
        hidden_states: torch.Tensor,
        seq_ctx: SequenceContext,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,  # not used
    ) -> AttnOutputs:
        _require_tree_meta(seq_ctx)
        batch_size, seq_len, _ = hidden_states.shape
        assert batch_size == 1, "Only batch size of 1 is supported for now in GateDeltaNet"
        mixed_qkv = self.in_proj_qkv(hidden_states)

        z = self.in_proj_z(hidden_states)
        z = z.reshape(batch_size, seq_len, -1, self.head_v_dim)

        b = self.in_proj_b(hidden_states)
        a = self.in_proj_a(hidden_states)

        weight = self.conv1d.weight.squeeze(1)
        bias = self.conv1d.bias
        if isinstance(weight, DTensor):
            weight = weight.to_local()
        if bias and isinstance(bias, DTensor):
            bias = bias.to_local()

        assert seq_ctx.sequence_parallel_mesh is not None, "sequence_parallel_mesh is required for forward_for_sp"
        sp_rank = seq_ctx.sp_rank
        sp_size = seq_ctx.sequence_parallel_mesh.size()
        tree_meta = seq_ctx.tree_meta
        if tree_meta is not None:
            seq_idx = gen_seq_idx(seq_len * sp_size, tree_meta.all_seg_cu_seqlens.to(mixed_qkv.device))
        elif seq_ctx.seq_idx is None:
            # SP restores the full packed sequence before convolution, so seq_idx uses the global length.
            seq_idx = gen_seq_idx(seq_len * sp_size, seq_ctx.cu_seq_lens_q)
            seq_ctx.seq_idx = cast(torch.IntTensor, seq_idx)
        else:
            seq_idx = seq_ctx.seq_idx

        query, key, value = torch.split(
            mixed_qkv,  # (1, L/sp_size, 8192)
            [
                self.key_dim,
                self.key_dim,
                self.value_dim,
            ],
            dim=-1,
        )
        query = query.transpose(1, 2)  # (1, dim, L/sp_size)
        key = key.transpose(1, 2)
        value = value.transpose(1, 2)

        query = _all_to_all_conv_pre_qk(
            query,
            scatter_dim=1,
            gather_dim=2,
            mesh=seq_ctx.sequence_parallel_mesh,
        )
        key = _all_to_all_conv_pre_qk(
            key,
            scatter_dim=1,
            gather_dim=2,
            mesh=seq_ctx.sequence_parallel_mesh,
        )
        value = _all_to_all_conv_pre_v(
            value,
            scatter_dim=1,
            gather_dim=2,
            mesh=seq_ctx.sequence_parallel_mesh,
        )

        query_weight, key_weight, value_weight = torch.split(
            weight,  # (8192, 4)
            [
                self.key_dim,
                self.key_dim,
                self.value_dim,
            ],
            dim=0,
        )
        query_weight = query_weight.chunk(sp_size, dim=0)[sp_rank]
        key_weight = key_weight.chunk(sp_size, dim=0)[sp_rank]
        value_weight = value_weight.chunk(sp_size, dim=0)[sp_rank]
        if bias is not None:
            bias = bias.chunk(sp_size, dim=0)[sp_rank]

        # The local causal-conv custom op consumes channel-last tensors when seq_idx is set.
        query = query.transpose(1, 2).contiguous()
        key = key.transpose(1, 2).contiguous()
        value = value.transpose(1, 2).contiguous()
        if tree_meta is not None:
            query_base = self.causal_conv1d_fn(
                x=query, weight=query_weight, bias=bias, activation=self.activation, seq_idx=seq_idx
            )
            query = apply_tree_conv1d_boundary_patch(
                query_base, query, query_weight, bias, self.activation, tree_meta, inplace=True
            )
            key_base = self.causal_conv1d_fn(
                x=key, weight=key_weight, bias=bias, activation=self.activation, seq_idx=seq_idx
            )
            key = apply_tree_conv1d_boundary_patch(
                key_base, key, key_weight, bias, self.activation, tree_meta, inplace=True
            )
            value_base = self.causal_conv1d_fn(
                x=value, weight=value_weight, bias=bias, activation=self.activation, seq_idx=seq_idx
            )
            value = apply_tree_conv1d_boundary_patch(
                value_base, value, value_weight, bias, self.activation, tree_meta, inplace=True
            )
        else:
            query = self.causal_conv1d_fn(
                x=query,
                weight=query_weight,
                bias=bias,
                activation=self.activation,
                seq_idx=seq_idx,
            )
            key = self.causal_conv1d_fn(
                x=key,
                weight=key_weight,
                bias=bias,
                activation=self.activation,
                seq_idx=seq_idx,
            )
            value = self.causal_conv1d_fn(
                x=value,
                weight=value_weight,
                bias=bias,
                activation=self.activation,
                seq_idx=seq_idx,
            )

        beta = b.sigmoid()
        # If the model is loaded in fp16, without the .float() here, A might be -inf
        A_log = self.A_log
        dt_bias = self.dt_bias
        if isinstance(A_log, DTensor):
            A_log = A_log.to_local()
        if isinstance(dt_bias, DTensor):
            dt_bias = dt_bias.to_local()

        g = -A_log.float().exp() * F.softplus(a.float() + dt_bias)

        query = query.reshape(batch_size, seq_len * sp_size, -1, self.head_k_dim)
        key = key.reshape(batch_size, seq_len * sp_size, -1, self.head_k_dim)
        value = value.reshape(batch_size, seq_len * sp_size, -1, self.head_v_dim)

        if self.num_v_heads // self.num_k_heads > 1:
            query = query.repeat_interleave(self.num_v_heads // self.num_k_heads, dim=2)
            key = key.repeat_interleave(self.num_v_heads // self.num_k_heads, dim=2)

        if seq_ctx.sequence_parallel_mesh and seq_ctx.sequence_parallel_mesh.size() > 1:
            g = g.transpose(1, 2)
            beta = beta.transpose(1, 2)

            g = _all_to_all_gb(
                g,  # (1, num_v_heads, L/sp_size)
                scatter_dim=1,
                gather_dim=2,
                mesh=seq_ctx.sequence_parallel_mesh,
            )
            beta = _all_to_all_gb(
                beta,  # (1, num_v_heads, L/sp_size)
                scatter_dim=1,
                gather_dim=2,
                mesh=seq_ctx.sequence_parallel_mesh,
            )
            g = g.transpose(1, 2)
            beta = beta.transpose(1, 2)

        if tree_meta is not None:
            core_attn_out = tree_chunk_linear_attn(
                query,
                key,
                value,
                g=g,
                beta=beta,
                meta=tree_meta,
                chunk_fn=self.chunk_gated_delta_rule,
                use_qk_l2norm_in_kernel=True,
                transpose_state_layout=False,
            )
        else:
            core_attn_out, _ = self.chunk_gated_delta_rule(
                query,
                key,
                value,
                g=g,
                beta=beta,
                initial_state=None,
                output_final_state=False,
                use_qk_l2norm_in_kernel=True,
                cu_seqlens=seq_ctx.cu_seq_lens_q,
            )

        if seq_ctx.sequence_parallel_mesh and seq_ctx.sequence_parallel_mesh.size() > 1:
            core_attn_out = _all_to_all_out(
                core_attn_out,  # (1, L, num_v_head/sp_size, head_dim)
                scatter_dim=1,
                gather_dim=2,
                mesh=seq_ctx.sequence_parallel_mesh,
            )

        # reshape input data into 2D tensor
        core_attn_out = core_attn_out.reshape(-1, self.head_v_dim)
        z = z.reshape(-1, self.head_v_dim)

        core_attn_out = self.norm(core_attn_out, z)
        core_attn_out = core_attn_out.reshape(batch_size, seq_len, -1)

        output = self.out_proj(core_attn_out)
        attn_outputs: AttnOutputs = {
            "projected_output": output,
        }
        return attn_outputs

    def forward(
        self,
        hidden_states: torch.Tensor,
        seq_ctx: SequenceContext,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,  # not used
    ) -> AttnOutputs:
        _require_tree_meta(seq_ctx)
        if seq_ctx.sequence_parallel_mesh and seq_ctx.sequence_parallel_mesh.size() > 1:
            return self.forward_for_sp(hidden_states, seq_ctx, position_embeddings)

        tree_meta = seq_ctx.tree_meta
        batch_size, seq_len, _ = hidden_states.shape
        assert batch_size == 1, "Only batch size of 1 is supported for now in GateDeltaNet"
        mixed_qkv = self.in_proj_qkv(hidden_states)

        z = self.in_proj_z(hidden_states)
        z = z.reshape(batch_size, seq_len, -1, self.head_v_dim)

        b = self.in_proj_b(hidden_states)
        a = self.in_proj_a(hidden_states)

        weight = self.conv1d.weight.squeeze(1)
        bias = self.conv1d.bias
        if isinstance(weight, DTensor):
            weight = weight.to_local()
        if bias and isinstance(bias, DTensor):
            bias = bias.to_local()

        if tree_meta is not None:
            seq_idx = gen_seq_idx(seq_len, tree_meta.all_seg_cu_seqlens.to(mixed_qkv.device))
            conv_input = mixed_qkv
            mixed_qkv_base = self.causal_conv1d_fn(
                x=conv_input,
                weight=weight,
                bias=bias,
                activation=self.activation,
                seq_idx=seq_idx,
            )
            mixed_qkv = apply_tree_conv1d_boundary_patch(
                mixed_qkv_base, conv_input, weight, bias, self.activation, tree_meta, inplace=True
            )
        else:
            if seq_ctx.seq_idx is None:
                # Keep seq_idx generation in a custom op so full-graph compile avoids Python tensor construction.
                seq_idx = gen_seq_idx(seq_len, seq_ctx.cu_seq_lens_q)
                seq_ctx.seq_idx = cast(torch.IntTensor, seq_idx)
            else:
                seq_idx = seq_ctx.seq_idx

            mixed_qkv = self.causal_conv1d_fn(
                x=mixed_qkv,  # need non contiguous
                weight=weight,
                bias=bias,
                activation=self.activation,
                seq_idx=seq_idx,
            )
        # mixed_qkv = mixed_qkv.transpose(1, 2)
        query, key, value = torch.split(
            mixed_qkv,
            [
                self.key_dim,
                self.key_dim,
                self.value_dim,
            ],
            dim=-1,
        )
        query = query.reshape(batch_size, seq_len, -1, self.head_k_dim)
        key = key.reshape(batch_size, seq_len, -1, self.head_k_dim)
        value = value.reshape(batch_size, seq_len, -1, self.head_v_dim)

        beta = b.sigmoid()
        # If the model is loaded in fp16, without the .float() here, A might be -inf
        A_log = self.A_log
        dt_bias = self.dt_bias
        if isinstance(A_log, DTensor):
            A_log = A_log.to_local()
        if isinstance(dt_bias, DTensor):
            dt_bias = dt_bias.to_local()

        g = -A_log.float().exp() * F.softplus(a.float() + dt_bias)

        if self.num_v_heads // self.num_k_heads > 1:
            query = query.repeat_interleave(self.num_v_heads // self.num_k_heads, dim=2)
            key = key.repeat_interleave(self.num_v_heads // self.num_k_heads, dim=2)

        if tree_meta is not None:
            core_attn_out = tree_chunk_linear_attn(
                query,
                key,
                value,
                g=g,
                beta=beta,
                meta=tree_meta,
                chunk_fn=self.chunk_gated_delta_rule,
                use_qk_l2norm_in_kernel=True,
                transpose_state_layout=False,
            )
        else:
            core_attn_out, _ = self.chunk_gated_delta_rule(
                query,
                key,
                value,
                g=g,
                beta=beta,
                initial_state=None,
                output_final_state=False,
                use_qk_l2norm_in_kernel=True,
                cu_seqlens=seq_ctx.cu_seq_lens_q,
            )
        # reshape input data into 2D tensor
        core_attn_out = core_attn_out.reshape(-1, self.head_v_dim)
        z = z.reshape(-1, self.head_v_dim)

        core_attn_out = self.norm(core_attn_out, z)
        core_attn_out = core_attn_out.reshape(batch_size, seq_len, -1)

        output = self.out_proj(core_attn_out)
        attn_outputs: AttnOutputs = {
            "projected_output": output,
        }
        return attn_outputs

    @overload  # type: ignore
    def __call__(  # type: ignore
        self,
        hidden_states: torch.Tensor,
        seq_ctx: SequenceContext,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
    ) -> AttnOutputs: ...

    __call__ = nn.Module.__call__
