# Copyright (c) OpenMMLab. All rights reserved.

from typing import Annotated, Any, Literal, cast

import torch
import torch.nn.functional as F
from cyclopts import Parameter
from pydantic import ConfigDict
from torch import nn
from torch.distributed.tensor import DTensor
from typing_extensions import overload

from xtuner.v1.data_proto import SequenceContext
from xtuner.v1.float8.config import Float8Config
from xtuner.v1.module.decoder_layer.contract import AttentionConfig, AttentionOutput
from xtuner.v1.module.linear import build_linear
from xtuner.v1.ops import CausalConv1dOp, resolve_causal_conv1d_op, use_hf_oracle
from xtuner.v1.ops.base import Conv1dBackendName, OpBackendConfig, resolve_backend_choice
from xtuner.v1.ops.comm.all_to_all import ulysses_all_to_all
from xtuner.v1.ops.gated_deltanet import (
    FLA_CHUNK_GATED_DELTA_RULE,
    ChunkGatedDeltaRuleOp,
    get_chunk_gated_delta_rule_fn,
    resolve_chunk_gated_delta_rule_op,
)
from xtuner.v1.utils import get_logger

from .causal_conv import active_causal_conv1d_op, run_causal_conv1d


class FusedRMSNormGated(nn.Module):
    """Local gated RMSNorm matching FLA's parameter layout without importing
    `fla` at module load."""

    def __init__(
        self,
        hidden_size: int,
        elementwise_affine: bool = True,
        eps: float = 1e-5,
        activation: str = "swish",
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.elementwise_affine = elementwise_affine
        self.eps = eps
        self.activation = activation
        if self.activation not in ["swish", "silu", "sigmoid"]:
            raise ValueError(f"Unsupported activation: {self.activation}")
        if elementwise_affine:
            self.weight = nn.Parameter(torch.empty(hidden_size, device=device, dtype=dtype))
        else:
            self.register_parameter("weight", None)
        self.register_parameter("bias", None)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        if self.elementwise_affine:
            assert self.weight is not None
            nn.init.ones_(self.weight)

    def forward(
        self,
        x: torch.Tensor,
        g: torch.Tensor,
        residual: torch.Tensor | None = None,
        prenorm: bool = False,
        residual_in_fp32: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        weight: torch.Tensor = self.weight
        assert weight is not None
        if isinstance(weight, DTensor):
            weight = weight.to_local()

        # HF oracle 分支优先于 CPU 回退，保证 XTUNER_HF_IMPL=true 在 CPU 上也保持 HF 的 BF16 舍入顺序
        if (
            use_hf_oracle()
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

        if (
            (x.device.type != "cuda" or not FLA_CHUNK_GATED_DELTA_RULE.is_available("cuda"))
            and self.bias is None
            and residual is None
            and not prenorm
        ):
            # CPU 或无 fla 环境走纯 PyTorch gated RMSNorm，避免导入/调用 Triton 内核
            input_dtype = x.dtype
            x = x.float()
            x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
            x = weight.float() * x
            gf = g.float()
            act = torch.sigmoid(gf) if self.activation == "sigmoid" else F.silu(gf)
            return (x * act).to(input_dtype)

        from ...ops.gated_deltanet._rms_norm_gated import rms_norm_gated

        bias = self.bias
        return rms_norm_gated(
            x,
            g,
            weight,
            bias if isinstance(bias, torch.Tensor) else None,
            self.activation,
            residual=residual,
            eps=self.eps,
            prenorm=prenorm,
            residual_in_fp32=residual_in_fp32,
        )


logger = get_logger()


class GatedDeltaNetConfig(AttentionConfig):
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
        layer_idx: int = 0,
        op_cfg: OpBackendConfig | None = None,
        **kwargs: Any,
    ) -> "GatedDeltaNet":
        del kwargs
        return GatedDeltaNet(
            **self.model_dump(),
            hidden_size=hidden_size,
            float8_cfg=float8_cfg,
            layer_idx=layer_idx,
            op_cfg=op_cfg,
        )


class GatedDeltaNet(nn.Module):
    # FLA/Triton 核含动态分支与不可编译算子，告知 ModuleCompiler 对本层实例自动降级 fullgraph=False
    supports_fullgraph_compile: bool = False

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
        op_cfg: OpBackendConfig | None = None,
        causal_conv1d_backend: Conv1dBackendName | CausalConv1dOp = "auto",
        device: str | torch.device | None = None,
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
        if hidden_act == "silu":
            conv_activation: Literal["silu", "swish"] = "silu"
        elif hidden_act == "swish":
            conv_activation = "swish"
        else:
            raise ValueError(f"Unsupported GatedDeltaNet activation: {hidden_act!r}")
        self._conv_activation: Literal["silu", "swish"] = conv_activation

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

        # 构造期解析生产卷积与 ChunkGatedDeltaRule 算子（不烘焙 XTUNER_HF_IMPL）；前向实时按设备/可用性分发
        resolved_conv: Conv1dBackendName | CausalConv1dOp = (
            resolve_backend_choice(op_cfg, "causal_conv1d", module_local_choice=causal_conv1d_backend)
            if isinstance(causal_conv1d_backend, str)
            else causal_conv1d_backend
        )
        self.causal_conv1d_op: CausalConv1dOp = resolve_causal_conv1d_op(
            resolved_conv,
            kernel_size=conv_kernel_dim,
            device=device,
            respect_hf_oracle=False,
        )
        self.causal_conv1d_fn = self._causal_conv1d_forward
        self.chunk_gated_delta_rule_op: ChunkGatedDeltaRuleOp = resolve_chunk_gated_delta_rule_op(
            "auto", device=device, respect_hf_oracle=False
        )
        self._chunk_gated_delta_rule_override: Any = None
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

    @property
    def chunk_gated_delta_rule(self) -> Any:
        if self._chunk_gated_delta_rule_override is not None:
            return self._chunk_gated_delta_rule_override
        if use_hf_oracle():
            return get_chunk_gated_delta_rule_fn()
        from xtuner.v1.ops.gated_deltanet._chunk_gated_delta_rule import (
            chunk_gated_delta_rule as _prod_chunk_gated_delta_rule,
        )

        return _prod_chunk_gated_delta_rule

    @chunk_gated_delta_rule.setter
    def chunk_gated_delta_rule(self, fn: Any) -> None:
        self._chunk_gated_delta_rule_override = fn

    def _run_chunk_gated_delta_rule(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        *,
        g: torch.Tensor,
        beta: torch.Tensor,
        cu_seqlens: torch.Tensor | None,
    ) -> torch.Tensor:
        # 实例属性 chunk_gated_delta_rule = ... 的 monkeypatch 接缝优先（返回 (out, state) 元组）
        if self._chunk_gated_delta_rule_override is not None:
            out, _ = self._chunk_gated_delta_rule_override(
                query,
                key,
                value,
                g=g,
                beta=beta,
                initial_state=None,
                output_final_state=False,
                use_qk_l2norm_in_kernel=True,
                cu_seqlens=cu_seqlens,
            )
            return out
        # 已拿到 XTUNER_HF_IMPL 与运行设备/fla 可用性回执：仅 CUDA 且有 fla 时 HF oracle 走裸 fla 参考核
        if use_hf_oracle() and query.device.type == "cuda" and FLA_CHUNK_GATED_DELTA_RULE.is_available("cuda"):
            out, _ = get_chunk_gated_delta_rule_fn()(
                query,
                key,
                value,
                g=g,
                beta=beta,
                initial_state=None,
                output_final_state=False,
                use_qk_l2norm_in_kernel=True,
                cu_seqlens=cu_seqlens,
            )
            return out
        # 其余出口（默认生产路径，或 CPU/无 fla 的 oracle 回退）调用解析的 OpBackend；CPU 张量走其 oracle_op
        op = (
            self.chunk_gated_delta_rule_op.oracle_op()
            if query.device.type == "cpu"
            else self.chunk_gated_delta_rule_op
        )
        return op(query, key, value, g=g, beta=beta, use_qk_l2norm_in_kernel=True, cu_seqlens=cu_seqlens)

    def _causal_conv1d_forward(
        self,
        *,
        x: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None = None,
        activation: Literal["silu", "swish"] | None = None,
        cu_seqlens: torch.Tensor,
        cu_seqlens_cpu: torch.Tensor | None = None,
        sp_mesh=None,
        shard_start: int = 0,
    ) -> torch.Tensor:
        op = active_causal_conv1d_op(self.causal_conv1d_op)
        return run_causal_conv1d(
            op,
            x,
            weight,
            cu_seqlens=cu_seqlens,
            bias=bias,
            activation=self._conv_activation if activation is None else activation,
            cu_seqlens_cpu=cu_seqlens_cpu,
            sp_mesh=sp_mesh,
            shard_start=shard_start,
        )

    def forward_for_sp(
        self,
        hidden_states: torch.Tensor,
        seq_ctx: SequenceContext,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,  # not used
    ) -> AttentionOutput:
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
        if isinstance(bias, DTensor):
            bias = bias.to_local()

        assert seq_ctx.sequence_parallel_mesh is not None, "sequence_parallel_mesh is required for forward_for_sp"
        sp_mesh = seq_ctx.sequence_parallel_mesh
        sp_size = sp_mesh.size()

        # Local-shard causal conv with differentiable halo exchange, then Ulysses all-to-all
        # redistributes channel shards over the full sequence for the recurrent kernel.
        mixed_qkv = self.causal_conv1d_fn(
            x=mixed_qkv,
            weight=weight,
            bias=bias,
            activation=self._conv_activation,
            cu_seqlens=seq_ctx.cu_seq_lens_q,
            cu_seqlens_cpu=seq_ctx.cu_seq_lens_q_cpu,
            sp_mesh=sp_mesh,
            shard_start=seq_ctx.shard_start,
        )

        query, key, value = torch.split(
            mixed_qkv,  # (1, L/sp_size, 8192)
            [self.key_dim, self.key_dim, self.value_dim],
            dim=-1,
        )
        query = query.transpose(1, 2)  # (1, dim, L/sp_size)
        key = key.transpose(1, 2)
        value = value.transpose(1, 2)

        query = _all_to_all_conv_pre_qk(
            query,
            scatter_dim=1,
            gather_dim=2,
            mesh=sp_mesh,
        )
        key = _all_to_all_conv_pre_qk(
            key,
            scatter_dim=1,
            gather_dim=2,
            mesh=sp_mesh,
        )
        value = _all_to_all_conv_pre_v(
            value,
            scatter_dim=1,
            gather_dim=2,
            mesh=sp_mesh,
        )

        beta = b.sigmoid()
        # If the model is loaded in fp16, without the .float() here, A might be -inf
        A_log: torch.Tensor = self.A_log
        dt_bias: torch.Tensor = self.dt_bias
        if isinstance(A_log, DTensor):
            A_log = A_log.to_local()
        if isinstance(dt_bias, DTensor):
            dt_bias = dt_bias.to_local()

        g = -A_log.float().exp() * F.softplus(a.float() + dt_bias)

        query = query.transpose(1, 2).reshape(batch_size, seq_len * sp_size, -1, self.head_k_dim)
        key = key.transpose(1, 2).reshape(batch_size, seq_len * sp_size, -1, self.head_k_dim)
        value = value.transpose(1, 2).reshape(batch_size, seq_len * sp_size, -1, self.head_v_dim)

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

        core_attn_out = self._run_chunk_gated_delta_rule(
            query,
            key,
            value,
            g=g,
            beta=beta,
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
        return AttentionOutput(projected_output=output)

    def forward(
        self,
        hidden_states: torch.Tensor,
        seq_ctx: SequenceContext,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,  # not used
    ) -> AttentionOutput:
        if seq_ctx.sequence_parallel_mesh and seq_ctx.sequence_parallel_mesh.size() > 1:
            return self.forward_for_sp(hidden_states, seq_ctx, position_embeddings)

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
        if isinstance(bias, DTensor):
            bias = bias.to_local()

        mixed_qkv = self.causal_conv1d_fn(
            x=mixed_qkv,
            weight=weight,
            bias=bias,
            activation=self._conv_activation,
            cu_seqlens=seq_ctx.cu_seq_lens_q,
            cu_seqlens_cpu=seq_ctx.cu_seq_lens_q_cpu,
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
        A_log: torch.Tensor = self.A_log
        dt_bias: torch.Tensor = self.dt_bias
        if isinstance(A_log, DTensor):
            A_log = A_log.to_local()
        if isinstance(dt_bias, DTensor):
            dt_bias = dt_bias.to_local()

        g = -A_log.float().exp() * F.softplus(a.float() + dt_bias)

        if self.num_v_heads // self.num_k_heads > 1:
            query = query.repeat_interleave(self.num_v_heads // self.num_k_heads, dim=2)
            key = key.repeat_interleave(self.num_v_heads // self.num_k_heads, dim=2)

        core_attn_out = self._run_chunk_gated_delta_rule(
            query,
            key,
            value,
            g=g,
            beta=beta,
            cu_seqlens=seq_ctx.cu_seq_lens_q,
        )
        # reshape input data into 2D tensor
        core_attn_out = core_attn_out.reshape(-1, self.head_v_dim)
        z = z.reshape(-1, self.head_v_dim)

        core_attn_out = self.norm(core_attn_out, z)
        core_attn_out = core_attn_out.reshape(batch_size, seq_len, -1)

        output = self.out_proj(core_attn_out)
        return AttentionOutput(projected_output=output)

    @overload  # type: ignore
    def __call__(  # type: ignore
        self,
        hidden_states: torch.Tensor,
        seq_ctx: SequenceContext,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> AttentionOutput: ...

    __call__ = nn.Module.__call__


# Temporary solution: use separate function objects for each call site, Dynamo will cache them separately
def _all_to_all_conv_pre_qk(x, scatter_dim, gather_dim, mesh):
    return ulysses_all_to_all(x, scatter_dim=scatter_dim, gather_dim=gather_dim, mesh=mesh)


def _all_to_all_conv_pre_v(x, scatter_dim, gather_dim, mesh):
    return ulysses_all_to_all(x, scatter_dim=scatter_dim, gather_dim=gather_dim, mesh=mesh)


def _all_to_all_gb(x, scatter_dim, gather_dim, mesh):
    return ulysses_all_to_all(x, scatter_dim=scatter_dim, gather_dim=gather_dim, mesh=mesh)


def _all_to_all_out(x, scatter_dim, gather_dim, mesh):
    return ulysses_all_to_all(x, scatter_dim=scatter_dim, gather_dim=gather_dim, mesh=mesh)


has_fused_rms_norm_gated = True
