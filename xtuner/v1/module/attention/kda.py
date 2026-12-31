# Copyright (c) OpenMMLab. All rights reserved.
"""Kimi Delta Attention (KDA) for GLM-5.3-Flash.

Module structure and parameter names follow the published checkpoint layout (see
``doc/xtuner_glm5p3flash_design.md`` section 3.1/3.5.1): separate ``q/k/v_conv1d``, a
low-rank ``f_a_proj -> f_b_proj`` forget gate with fp32 ``A_log``/``dt_bias``, and a
low-rank ``g_a_proj -> g_b_proj`` output gate.

The installed ``fla`` package's ``chunk_kda`` (0.4.2) does **not** accept ``A_log`` /
``dt_bias`` / ``use_beta_sigmoid_in_kernel`` -- passing them (as e.g. an Automodel-style call
convention does) silently drops them into ``**kwargs`` and the gate ends up computed wrong
without raising. The gate must be computed *before* calling the kernel via
``fla.ops.kda.gate.fused_kda_gate``, and ``beta`` must be sigmoid'd explicitly. This matches
HF's own reference ``Glm5NextTextLinearAttention.forward``, which also precomputes the gate
via a separate ``forget_gate`` module before calling the (kernelizable) chunk/recurrent fns.
"""

from __future__ import annotations

import math
from typing import Annotated, Any, Literal, cast

import torch
import torch.nn as nn
import torch.nn.functional as F
from cyclopts import Parameter
from einops import rearrange
from pydantic import ConfigDict, Field

from xtuner.v1.data_proto import SequenceContext
from xtuner.v1.float8.config import Float8Config
from xtuner.v1.module.decoder_layer.contract import AttentionConfig, AttentionOutput
from xtuner.v1.module.linear import build_linear
from xtuner.v1.ops import CausalConv1dOp, resolve_causal_conv1d_op
from xtuner.v1.ops.base import Conv1dBackendName, OpBackendConfig, resolve_backend_choice, use_hf_oracle
from xtuner.v1.ops.comm.all_to_all import ulysses_all_to_all
from xtuner.v1.ops.fp32_linear import fp32_linear
from xtuner.v1.ops.kda import (
    FLA_CHUNK_KDA,
    TORCH_CHUNK_KDA,
    ChunkKDAOp,
    TorchChunkKDAOp,
    get_chunk_kda_fn,
    get_fused_kda_gate_fn,
    resolve_chunk_kda_op,
    torch_fused_kda_gate,
)
from xtuner.v1.utils.dtensor import materialize_full
from xtuner.v1.utils.init_weight import init_params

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

    def forward(  # type: ignore[override]
        self,
        x: torch.Tensor,
        g: torch.Tensor,
        residual: torch.Tensor | None = None,
        prenorm: bool = False,
        residual_in_fp32: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        weight = self.weight
        assert weight is not None
        bias = self.bias
        # CPU、无 fla 或 HF oracle 下走纯 PyTorch gated RMSNorm，避免导入/调用 Triton 内核
        if (
            (use_hf_oracle() or x.device.type != "cuda" or not FLA_CHUNK_KDA.is_available("cuda"))
            and residual is None
            and not prenorm
            and bias is None
        ):
            dtype = x.dtype
            xf = x.float()
            xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
            xf = materialize_full(weight).float() * xf
            gf = g.float()
            act = torch.sigmoid(gf) if self.activation == "sigmoid" else F.silu(gf)
            return (xf * act).to(dtype)
        from xtuner.v1.ops.gated_deltanet._rms_norm_gated import rms_norm_gated

        return rms_norm_gated(
            x,
            g,
            materialize_full(weight),
            materialize_full(bias) if isinstance(bias, torch.Tensor) else None,
            self.activation,
            residual=residual,
            eps=self.eps,
            prenorm=prenorm,
            residual_in_fp32=residual_in_fp32,
        )


class KDAShortConvolution(nn.Conv1d):
    """Depthwise causal conv parameter holder with an explicit weight/bias
    override for SP."""

    def __init__(
        self,
        hidden_size: int,
        kernel_size: int,
        bias: bool = False,
        activation: str | None = "silu",
        backend: str = "triton",
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
        *,
        op_cfg: OpBackendConfig | None = None,
        causal_conv1d_backend: Conv1dBackendName | CausalConv1dOp = "auto",
        causal_conv1d_op: CausalConv1dOp | None = None,
        **kwargs: Any,
    ) -> None:
        del kwargs
        super().__init__(
            hidden_size,
            hidden_size,
            kernel_size=kernel_size,
            groups=hidden_size,
            bias=bias,
            padding=kernel_size - 1,
            device=device,
            dtype=dtype,
        )
        self.hidden_size = hidden_size
        self.activation: Literal["silu", "swish"] | None = None
        if activation == "silu":
            self.activation = "silu"
        elif activation == "swish":
            self.activation = "swish"
        elif activation is not None:
            raise ValueError(f"Activation `{activation}` not supported yet.")
        self.backend = backend
        if causal_conv1d_op is not None:
            self.causal_conv1d_op: CausalConv1dOp = causal_conv1d_op
        else:
            resolved_conv: Conv1dBackendName | CausalConv1dOp = (
                resolve_backend_choice(op_cfg, "causal_conv1d", module_local_choice=causal_conv1d_backend)
                if isinstance(causal_conv1d_backend, str)
                else causal_conv1d_backend
            )
            self.causal_conv1d_op = resolve_causal_conv1d_op(
                resolved_conv,
                kernel_size=kernel_size,
                device=device,
                respect_hf_oracle=False,
            )

    def materialize_weight_bias(self) -> tuple[torch.Tensor, torch.Tensor | None]:
        weight = rearrange(materialize_full(self.weight), "d 1 w -> d w")
        bias = materialize_full(self.bias) if self.bias is not None else None
        return weight, bias

    def forward(  # type: ignore[override]
        self,
        x: torch.Tensor,
        cu_seqlens: torch.Tensor | None = None,
        weight: torch.Tensor | None = None,
        bias: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if weight is None:
            weight, bias = self.materialize_weight_bias()
        if cu_seqlens is None:
            cu_seqlens = torch.tensor([0, x.size(1)], dtype=torch.int32, device=x.device)
        active = active_causal_conv1d_op(self.causal_conv1d_op)
        out = active(
            x,
            weight,
            cu_seqlens=cu_seqlens,
            bias=bias,
            activation=self.activation,
            cu_seqlens_cpu=kwargs.get("cu_seqlens_cpu"),
        )
        return out, None


class KDAConfig(AttentionConfig):
    """Kimi Delta Attention config.

    Field names match the published checkpoint 1:1.
    """

    model_config = ConfigDict(title="Kimi Delta Attention config", extra="forbid")
    num_heads: Annotated[int, Parameter(group="attention")]
    head_dim: Annotated[int, Parameter(group="attention")]
    conv_kernel_size: Annotated[int, Parameter(group="attention")] = 4
    # GLM-5.3-Flash uses a low-rank g_a_proj -> g_b_proj output gate.
    use_full_rank_gate: Annotated[bool, Parameter(group="attention")] = False
    gate_lower_bound: Annotated[float | None, Parameter(group="attention")] = -5.0
    rms_norm_eps: Annotated[float, Parameter(group="attention")] = 1e-5
    # Both implementations use SequenceContext.sequence_parallel_mesh.
    # Preserve the original Ulysses default; FLA keeps projected tensors local.
    sp_impl: Literal["ulysses", "fla"] = "ulysses"
    # Opt-in: keep sensitive gate projections outside FP8 and fix their token-row shape.
    gate_projection_block_size: int = Field(default=0, ge=0)

    @property
    def min_sp_local_length(self) -> int:
        return max(1, self.conv_kernel_size - 1) if self.sp_impl == "fla" else 1

    def build(
        self,
        hidden_size: int,
        float8_cfg: Float8Config | None = None,
        layer_idx: int = 0,
        op_cfg: OpBackendConfig | None = None,
        **kwargs: Any,
    ) -> KimiDeltaAttention:
        del kwargs  # layer_type / rope_scaling_cfg / generate_config: KDA is NoPE, unused.
        return KimiDeltaAttention(
            **self.model_dump(),
            hidden_size=hidden_size,
            float8_cfg=float8_cfg,
            layer_idx=layer_idx,
            op_cfg=op_cfg,
        )


class KimiDeltaAttention(nn.Module):
    """Kimi Delta Attention matching HF ``Glm5NextTextLinearAttention``
    numerically.

    Parameter names match the published checkpoint's ``self_attn.*`` keys, which differ from
    HF's internal module layout (HF fuses ``q/k/v_conv1d`` into one ``conv1d``, and moves the
    forget-gate params under a ``forget_gate`` submodule); transformers' built-in conversion
    mapping bridges the two on load, so XTuner doesn't need a bridging module (design doc
    section 3.1).
    """

    # FLA/Triton 核含动态分支与不可编译算子，告知 ModuleCompiler 对本层实例自动降级 fullgraph=False
    supports_fullgraph_compile: bool = False

    def __init__(
        self,
        *,
        hidden_size: int,
        num_heads: int,
        head_dim: int,
        conv_kernel_size: int = 4,
        use_full_rank_gate: bool = False,
        gate_lower_bound: float | None = -5.0,
        rms_norm_eps: float = 1e-5,
        sp_impl: Literal["ulysses", "fla"] = "ulysses",
        gate_projection_block_size: int = 0,
        layer_idx: int = 0,
        float8_cfg: Float8Config | None = None,
        op_cfg: OpBackendConfig | None = None,
        causal_conv1d_backend: Conv1dBackendName | CausalConv1dOp = "auto",
        device: str | torch.device | None = None,
    ) -> None:
        super().__init__()
        # 构造期解析并持有生产 ChunkKDAOp（忽略瞬时 XTUNER_HF_IMPL）；无 fla 或 CPU 自动回退纯 Torch 实现
        self.chunk_kda_op: ChunkKDAOp = resolve_chunk_kda_op("auto", device=device, respect_hf_oracle=False)

        self.name = f"layers.{layer_idx}.self_attn"
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.conv_kernel_size = conv_kernel_size
        self.use_full_rank_gate = use_full_rank_gate
        self.gate_lower_bound = gate_lower_bound
        self.rms_norm_eps = rms_norm_eps
        self.layer_idx = layer_idx
        self.float8_cfg = float8_cfg
        if sp_impl not in ("ulysses", "fla"):
            raise ValueError(f"Unsupported KDA sp_impl: {sp_impl!r}")
        self.sp_impl = sp_impl
        self.gate_projection_block_size = gate_projection_block_size
        gate_float8_cfg = None if gate_projection_block_size else float8_cfg

        projection_size = head_dim * num_heads
        self.q_proj = build_linear(hidden_size, projection_size, bias=False, float8_cfg=float8_cfg)
        self.k_proj = build_linear(hidden_size, projection_size, bias=False, float8_cfg=float8_cfg)
        self.v_proj = build_linear(hidden_size, projection_size, bias=False, float8_cfg=float8_cfg)

        resolved_conv: Conv1dBackendName | CausalConv1dOp = (
            resolve_backend_choice(op_cfg, "causal_conv1d", module_local_choice=causal_conv1d_backend)
            if isinstance(causal_conv1d_backend, str)
            else causal_conv1d_backend
        )
        self.causal_conv1d_op: CausalConv1dOp = resolve_causal_conv1d_op(
            resolved_conv,
            kernel_size=conv_kernel_size,
            device=device,
            respect_hf_oracle=False,
        )
        self.q_conv1d = KDAShortConvolution(
            hidden_size=projection_size,
            kernel_size=conv_kernel_size,
            activation="silu",
            causal_conv1d_op=self.causal_conv1d_op,
        )
        self.k_conv1d = KDAShortConvolution(
            hidden_size=projection_size,
            kernel_size=conv_kernel_size,
            activation="silu",
            causal_conv1d_op=self.causal_conv1d_op,
        )
        self.v_conv1d = KDAShortConvolution(
            hidden_size=projection_size,
            kernel_size=conv_kernel_size,
            activation="silu",
            causal_conv1d_op=self.causal_conv1d_op,
        )

        self.f_a_proj = build_linear(hidden_size, head_dim, bias=False, float8_cfg=gate_float8_cfg)
        self.f_b_proj = build_linear(head_dim, projection_size, bias=False, float8_cfg=gate_float8_cfg)
        self.A_log = nn.Parameter(torch.empty(num_heads, dtype=torch.float32))
        self.dt_bias = nn.Parameter(torch.empty(projection_size, dtype=torch.float32))
        # Keep the forget gate in fp32 *compute*: `fused_kda_gate`'s exponentiated decay is bf16-unstable.
        # Convolution weights stay native dtype (matching the mounted GLM-5.3 checkpoint) while their kernels
        # still run in fp32. Read by `BaseModel.precision`; see `PrecisionPolicy`.
        self.fp32_param_names = ("A_log", "dt_bias")
        if not self.A_log.is_meta:
            self._init_forget_gate_params()
        self.b_proj = build_linear(hidden_size, num_heads, bias=False, float8_cfg=float8_cfg)

        if use_full_rank_gate:
            self.g_proj = build_linear(hidden_size, projection_size, bias=False, float8_cfg=gate_float8_cfg)
        else:
            self.g_a_proj = build_linear(hidden_size, head_dim, bias=False, float8_cfg=gate_float8_cfg)
            self.g_b_proj = build_linear(head_dim, projection_size, bias=False, float8_cfg=gate_float8_cfg)

        self.o_norm = FusedRMSNormGated(head_dim, eps=rms_norm_eps, activation="sigmoid")
        self.o_proj = build_linear(projection_size, hidden_size, bias=False, float8_cfg=float8_cfg)

    @property
    def _chunk_kda(self) -> Any:
        if chunk_kda is not _lazy_chunk_kda:
            return chunk_kda
        if use_hf_oracle():
            return get_chunk_kda_fn()
        from xtuner.v1.ops.kda._chunk_kda import chunk_kda as _prod_chunk_kda

        return _prod_chunk_kda

    @property
    def _fused_kda_gate(self) -> Any:
        if fused_kda_gate is not _lazy_fused_kda_gate:
            return fused_kda_gate
        if use_hf_oracle():
            return get_fused_kda_gate_fn()
        from xtuner.v1.ops.kda._fused_kda_gate import fused_kda_gate as _prod_fused_kda_gate

        return _prod_fused_kda_gate

    def _conv1d(
        self,
        conv: KDAShortConvolution,
        x: torch.Tensor,
        *,
        cu_seqlens: torch.Tensor,
        cu_seqlens_cpu: torch.Tensor | None,
        sp_mesh=None,
        shard_start: int = 0,
    ) -> torch.Tensor:
        weight, bias = conv.materialize_weight_bias()
        op = active_causal_conv1d_op(self.causal_conv1d_op)
        return run_causal_conv1d(
            op,
            x,
            weight,
            cu_seqlens=cu_seqlens,
            bias=bias,
            activation=conv.activation,
            cu_seqlens_cpu=cu_seqlens_cpu,
            sp_mesh=sp_mesh,
            shard_start=shard_start,
        )

    def init_weights(self) -> None:
        """Initialize the parameters ``default_init_weights`` cannot reach by
        name.

        ``A_log`` / ``dt_bias`` are neither ``weight`` nor ``bias``, and the ``__init__`` values
        above are lost when the module is built on the meta device.
        """
        self._init_forget_gate_params()

    @torch.no_grad()
    def _init_forget_gate_params(self) -> None:
        # Matches HF's `_init_weights` for `Glm5NextTextForgetGate`: A_log is zeroed when a
        # safe gate lower bound is set (GLM-5.3-Flash always sets one, -5.0), otherwise
        # log-uniform; dt_bias is always log-uniform(1e-3, 1e-1) regardless.
        if self.gate_lower_bound is not None:
            init_params(self.A_log, nn.init.zeros_)
        else:
            init_params(self.A_log, lambda t: t.uniform_(1.0, 16.0).log_())
        init_params(self.dt_bias, lambda t: t.uniform_(math.log(1e-3), math.log(1e-1)))

    def _run_kda(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        gate: torch.Tensor,
        beta: torch.Tensor,
        *,
        cu_seqlens: torch.Tensor | None,
        cu_seqlens_cpu: torch.Tensor | None,
    ) -> torch.Tensor:
        # 模块级 monkeypatch 接缝优先（外部替换核返回 (out, state) 元组）
        if chunk_kda is not _lazy_chunk_kda:
            out, _ = chunk_kda(
                q=q,
                k=k,
                v=v,
                g=gate,
                beta=beta,
                use_qk_l2norm_in_kernel=True,
                transpose_state_layout=not use_hf_oracle(),
                safe_gate=self.gate_lower_bound is not None and not use_hf_oracle(),
                cu_seqlens=cu_seqlens,
                cu_seqlens_cpu=cu_seqlens_cpu,
            )
            return out

        fla_cuda_ok = q.device.type == "cuda" and FLA_CHUNK_KDA.is_available("cuda")
        # A checkpoint's first pass uses no_grad even in eval mode. Reserve recurrent
        # dispatch for explicit inference on CUDA with fla so first-pass and replay computations agree.
        if (
            fla_cuda_ok
            and not self.training
            and not torch.is_grad_enabled()
            and torch.is_inference_mode_enabled()
            and q.shape[1] <= _CHUNK_KERNEL_MIN_SEQ_LEN
        ):
            out, _ = _run_recurrent_kda(
                q=q,
                k=k,
                v=v,
                g=gate,
                beta=beta,
                use_qk_l2norm_in_kernel=True,
                transpose_state_layout=not use_hf_oracle(),
                safe_gate=self.gate_lower_bound is not None and not use_hf_oracle(),
                cu_seqlens=cu_seqlens,
                cu_seqlens_cpu=cu_seqlens_cpu,
            )
            return out

        # 已拿到 XTUNER_HF_IMPL 与运行设备/fla 可用性回执：仅 CUDA 且有 fla 时 HF oracle 走裸 fla 参考核
        if use_hf_oracle():
            if fla_cuda_ok:
                out, _ = get_chunk_kda_fn()(
                    q=q,
                    k=k,
                    v=v,
                    g=gate,
                    beta=beta,
                    use_qk_l2norm_in_kernel=True,
                    transpose_state_layout=False,
                    safe_gate=False,
                    cu_seqlens=cu_seqlens,
                    cu_seqlens_cpu=cu_seqlens_cpu,
                )
                return out
            return TORCH_CHUNK_KDA(q, k, v, gate, beta, cu_seqlens=cu_seqlens, use_qk_l2norm_in_kernel=True)

        # 默认生产路径直调构造期持有的 ChunkKDAOp；CPU 张量切到其 oracle_op，杜绝 FLA 核跑 CPU 张量
        op = self.chunk_kda_op.oracle_op() if q.device.type == "cpu" else self.chunk_kda_op
        if isinstance(op, TorchChunkKDAOp):
            return op(q, k, v, gate, beta, cu_seqlens=cu_seqlens, use_qk_l2norm_in_kernel=True)
        return op(
            q,
            k,
            v,
            gate,
            beta,
            cu_seqlens=cu_seqlens,
            use_qk_l2norm_in_kernel=True,
            transpose_state_layout=True,
            safe_gate=self.gate_lower_bound is not None,
            cu_seqlens_cpu=cu_seqlens_cpu,
        )

    def _project_gate(self, layer: nn.Module, hidden_states: torch.Tensor) -> torch.Tensor:
        if not self.gate_projection_block_size:
            return layer(hidden_states)
        weight = materialize_full(cast(torch.Tensor, layer.weight), name="kda.gate.weight")
        return fp32_linear(hidden_states, weight, block_size=self.gate_projection_block_size)

    def _apply_forget_gate(
        self, g_raw: torch.Tensor, a_log: torch.Tensor, dt_bias: torch.Tensor | None
    ) -> torch.Tensor:
        if fused_kda_gate is not _lazy_fused_kda_gate:
            return fused_kda_gate(g_raw, a_log, dt_bias=dt_bias, lower_bound=self.gate_lower_bound)
        # 已确认无模块级 monkeypatch：CPU、无 fla 或 HF oracle 下用纯 PyTorch gate，其余走生产融合 gate
        if use_hf_oracle() or g_raw.device.type != "cuda" or not FLA_CHUNK_KDA.is_available("cuda"):
            return torch_fused_kda_gate(g_raw, a_log, dt_bias=dt_bias, lower_bound=self.gate_lower_bound)
        return self._fused_kda_gate(g_raw, a_log, dt_bias=dt_bias, lower_bound=self.gate_lower_bound)

    def _compute_gate_and_beta(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        batch_size, seq_len, _ = hidden_states.shape
        g_raw = self._project_gate(self.f_b_proj, self._project_gate(self.f_a_proj, hidden_states)).view(
            batch_size, seq_len, self.num_heads, self.head_dim
        )
        gate = self._apply_forget_gate(g_raw, _gate_param(self.A_log), _gate_param(self.dt_bias))
        beta = self.b_proj(hidden_states).float().sigmoid()
        return gate, beta

    def _gate_output(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if self.use_full_rank_gate:
            return self._project_gate(self.g_proj, hidden_states)
        return self._project_gate(self.g_b_proj, self._project_gate(self.g_a_proj, hidden_states))

    def forward(
        self,
        hidden_states: torch.Tensor,
        seq_ctx: SequenceContext,
        **kwargs: Any,
    ) -> AttentionOutput:
        # Decoder layers may still pass rotary kwargs used by MLA; KDA is NoPE and ignores them.
        del kwargs
        if seq_ctx.sequence_parallel_mesh is not None and seq_ctx.sequence_parallel_mesh.size() > 1:
            return self.forward_for_sp(hidden_states, seq_ctx)

        batch_size, seq_len, _ = hidden_states.shape
        assert batch_size == 1, "KDA currently supports packed batch size 1"

        cu_seqlens = seq_ctx.cu_seq_lens_q
        cu_seqlens_cpu = seq_ctx.cu_seq_lens_q_cpu
        q = self._conv1d(
            self.q_conv1d, self.q_proj(hidden_states), cu_seqlens=cu_seqlens, cu_seqlens_cpu=cu_seqlens_cpu
        )
        k = self._conv1d(
            self.k_conv1d, self.k_proj(hidden_states), cu_seqlens=cu_seqlens, cu_seqlens_cpu=cu_seqlens_cpu
        )
        v = self._conv1d(
            self.v_conv1d, self.v_proj(hidden_states), cu_seqlens=cu_seqlens, cu_seqlens_cpu=cu_seqlens_cpu
        )
        q = q.view(batch_size, seq_len, self.num_heads, self.head_dim)
        k = k.view(batch_size, seq_len, self.num_heads, self.head_dim)
        v = v.view(batch_size, seq_len, self.num_heads, self.head_dim)

        gate, beta = self._compute_gate_and_beta(hidden_states)

        o = self._run_kda(q, k, v, gate, beta, cu_seqlens=cu_seqlens, cu_seqlens_cpu=cu_seqlens_cpu)

        gate_out = self._gate_output(hidden_states).view(batch_size, seq_len, self.num_heads, self.head_dim)
        raw_output = self.o_norm(o, gate_out).reshape(batch_size, seq_len, -1)
        projected_output = self.o_proj(raw_output)
        return AttentionOutput(projected_output=projected_output, raw_output=raw_output)

    def forward_for_sp(self, hidden_states: torch.Tensor, seq_ctx: SequenceContext) -> AttentionOutput:
        if self.sp_impl == "fla":
            return self._forward_for_fla_sp(hidden_states, seq_ctx)
        return self._forward_for_ulysses_sp(hidden_states, seq_ctx)

    def _forward_for_fla_sp(self, hidden_states: torch.Tensor, seq_ctx: SequenceContext) -> AttentionOutput:
        """Keep all heads on the local sequence shard and exchange FLA boundary
        states.

        Convolution histories and recurrent states, including their backward gradients, use the existing SP process
        group. Global packed offsets delimit independent documents.
        """
        from xtuner.v1.ops.kda._sequence_parallel import sequence_chunk_kda

        batch_size, seq_len, _ = hidden_states.shape
        assert batch_size == 1, "KDA currently supports packed batch size 1"
        sp_mesh = seq_ctx.sequence_parallel_mesh
        assert sp_mesh is not None
        if seq_len < max(1, self.conv_kernel_size - 1):
            raise ValueError(
                "KDA FLA SP requires a nonempty local shard with at least conv_kernel_size - 1 "
                f"tokens; got {seq_len} tokens and kernel size {self.conv_kernel_size}."
            )
        seq_ctx.validate_equal_contiguous_sp_shard(seq_len)
        group_name = sp_mesh.get_group().group_name
        cu_seqlens = seq_ctx.cu_seq_lens_q
        qkv = []
        for conv, proj in ((self.q_conv1d, self.q_proj), (self.k_conv1d, self.k_proj), (self.v_conv1d, self.v_proj)):
            x = self._conv1d(
                conv,
                proj(hidden_states),
                cu_seqlens=cu_seqlens,
                cu_seqlens_cpu=seq_ctx.cu_seq_lens_q_cpu,
                sp_mesh=sp_mesh,
                shard_start=seq_ctx.shard_start,
            )
            qkv.append(x.view(batch_size, seq_len, self.num_heads, self.head_dim))
        gate, beta = self._compute_gate_and_beta(hidden_states)
        o = sequence_chunk_kda(
            q=qkv[0],
            k=qkv[1],
            v=qkv[2],
            g=gate,
            beta=beta,
            cu_seqlens=cu_seqlens,
            group_name=group_name,
            safe_gate=self.gate_lower_bound is not None and not use_hf_oracle(),
            transpose_state_layout=not use_hf_oracle(),
        )
        gate_out = self._gate_output(hidden_states).view(batch_size, seq_len, self.num_heads, self.head_dim)
        raw_output = self.o_norm(o, gate_out).reshape(batch_size, seq_len, -1)
        projected_output = self.o_proj(raw_output)
        return AttentionOutput(projected_output=projected_output, raw_output=raw_output)

    def _forward_for_ulysses_sp(self, hidden_states: torch.Tensor, seq_ctx: SequenceContext) -> AttentionOutput:
        """Ulysses SP: local-seq/all-heads -> all-to-all -> full-seq/head-shard, run KDA
        rank-local (no cross-rank recurrent state needed), then all-to-all back.

        Precondition (enforced by ``SequenceContext.split``, see design doc section 3.6.1):
        shards must be contiguous and non-empty. A future zigzag/load-balanced SP split would
        silently break both the short convolution and the recurrent state.
        """
        batch_size, seq_len, _ = hidden_states.shape
        assert batch_size == 1, "KDA currently supports packed batch size 1"
        sp_mesh = seq_ctx.sequence_parallel_mesh
        assert sp_mesh is not None
        sp_size = sp_mesh.size()
        sp_rank = seq_ctx.sp_rank
        assert self.num_heads % sp_size == 0, (
            f"KDA num_heads ({self.num_heads}) must be divisible by sp_size ({sp_size})"
        )

        cu_seqlens = seq_ctx.cu_seq_lens_q
        cu_seqlens_cpu = seq_ctx.cu_seq_lens_q_cpu
        projection_size = self.num_heads * self.head_dim

        q = self._sp_short_conv(
            self.q_conv1d,
            self.q_proj(hidden_states),
            _all_to_all_conv_pre_q,
            sp_mesh,
            sp_rank,
            sp_size,
            cu_seqlens,
            cu_seqlens_cpu,
        )
        k = self._sp_short_conv(
            self.k_conv1d,
            self.k_proj(hidden_states),
            _all_to_all_conv_pre_k,
            sp_mesh,
            sp_rank,
            sp_size,
            cu_seqlens,
            cu_seqlens_cpu,
        )
        v = self._sp_short_conv(
            self.v_conv1d,
            self.v_proj(hidden_states),
            _all_to_all_conv_pre_v,
            sp_mesh,
            sp_rank,
            sp_size,
            cu_seqlens,
            cu_seqlens_cpu,
        )

        # Local seq, full heads -> all_to_all -> full seq, head shard (same as GDN g/beta).
        g_raw = self._project_gate(self.f_b_proj, self._project_gate(self.f_a_proj, hidden_states))
        g_raw = g_raw.view(batch_size, seq_len, projection_size).transpose(1, 2)  # (B, H*D, L/sp)
        g_raw = _all_to_all_g(g_raw, scatter_dim=1, gather_dim=2, mesh=sp_mesh)
        g_raw = g_raw.transpose(1, 2).view(batch_size, seq_len * sp_size, self.num_heads // sp_size, self.head_dim)

        beta = self.b_proj(hidden_states).float().transpose(1, 2)  # (B, H, L/sp)
        beta = _all_to_all_beta(beta, scatter_dim=1, gather_dim=2, mesh=sp_mesh)
        beta = beta.transpose(1, 2).sigmoid()  # (B, L, H/sp)

        q = q.view(batch_size, seq_len * sp_size, self.num_heads // sp_size, self.head_dim)
        k = k.view(batch_size, seq_len * sp_size, self.num_heads // sp_size, self.head_dim)
        v = v.view(batch_size, seq_len * sp_size, self.num_heads // sp_size, self.head_dim)

        a_log = _gate_param(self.A_log).chunk(sp_size, dim=0)[sp_rank]
        dt_bias = (
            _gate_param(self.dt_bias).view(self.num_heads, self.head_dim).chunk(sp_size, dim=0)[sp_rank].reshape(-1)
        )
        gate = self._apply_forget_gate(g_raw, a_log, dt_bias)

        o = self._run_kda(q, k, v, gate, beta, cu_seqlens=cu_seqlens, cu_seqlens_cpu=cu_seqlens_cpu)

        # (B, L, H/sp, D) -> (B, L/sp, H, D)
        o = _all_to_all_out(o, scatter_dim=1, gather_dim=2, mesh=sp_mesh)

        gate_out = self._gate_output(hidden_states).view(batch_size, seq_len, self.num_heads, self.head_dim)
        raw_output = self.o_norm(o, gate_out).reshape(batch_size, seq_len, -1)
        projected_output = self.o_proj(raw_output)
        return AttentionOutput(projected_output=projected_output, raw_output=raw_output)

    def _sp_short_conv(
        self,
        conv: KDAShortConvolution,
        x_local: torch.Tensor,
        all_to_all_fn,
        sp_mesh,
        sp_rank: int,
        sp_size: int,
        cu_seqlens: torch.Tensor | None,
        cu_seqlens_cpu: torch.Tensor | None,
    ) -> torch.Tensor:
        """Gather the full sequence for a channel shard, then run the same conv
        entry as non-SP.

        Args:
            conv (KDAShortConvolution): Convolution applied to the local channel shard.
            x_local (torch.Tensor): Local activations [1, local_tokens, channels].
            all_to_all_fn: Per-call-site Ulysses redistribution wrapper.
            sp_mesh: Sequence-parallel mesh with contiguous token shards.
            sp_rank (int): Rank within the sequence-parallel mesh.
            sp_size (int): Number of sequence-parallel ranks.
            cu_seqlens (torch.Tensor | None): Global packed document boundaries [documents + 1].
            cu_seqlens_cpu (torch.Tensor | None): CPU copy of the same global boundaries.

        Returns:
            torch.Tensor: Convolution output [1, global_tokens, channels / sp_size].
        """
        x = all_to_all_fn(x_local, scatter_dim=2, gather_dim=1, mesh=sp_mesh)

        assert cu_seqlens is not None
        weight, bias = conv.materialize_weight_bias()
        weight = weight.chunk(sp_size, dim=0)[sp_rank]
        if bias is not None:
            bias = bias.chunk(sp_size, dim=0)[sp_rank]
        op = active_causal_conv1d_op(self.causal_conv1d_op)
        return run_causal_conv1d(
            op,
            x,
            weight,
            cu_seqlens=cu_seqlens,
            bias=bias,
            activation=conv.activation,
            cu_seqlens_cpu=cu_seqlens_cpu,
        )


# Separate call-site wrappers so Dynamo caches each SP collective independently.
def _all_to_all_conv_pre_q(x, scatter_dim, gather_dim, mesh):
    return ulysses_all_to_all(x, scatter_dim=scatter_dim, gather_dim=gather_dim, mesh=mesh)


def _all_to_all_conv_pre_k(x, scatter_dim, gather_dim, mesh):
    return ulysses_all_to_all(x, scatter_dim=scatter_dim, gather_dim=gather_dim, mesh=mesh)


def _all_to_all_conv_pre_v(x, scatter_dim, gather_dim, mesh):
    return ulysses_all_to_all(x, scatter_dim=scatter_dim, gather_dim=gather_dim, mesh=mesh)


def _all_to_all_g(x, scatter_dim, gather_dim, mesh):
    return ulysses_all_to_all(x, scatter_dim=scatter_dim, gather_dim=gather_dim, mesh=mesh)


def _all_to_all_beta(x, scatter_dim, gather_dim, mesh):
    return ulysses_all_to_all(x, scatter_dim=scatter_dim, gather_dim=gather_dim, mesh=mesh)


# At 512Ki/SP16, tensor_split/cat backward creates offsets beyond int32. Keep this
# redistribution outside compiled regions so Inductor cannot fuse its slice backward.
@torch._dynamo.disable
def _all_to_all_out(x, scatter_dim, gather_dim, mesh):
    return ulysses_all_to_all(x, scatter_dim=scatter_dim, gather_dim=gather_dim, mesh=mesh)


def _gate_param(param: torch.Tensor) -> torch.Tensor:
    """Unshard a forget-gate parameter and pin it to fp32 for the kernel.

    `KimiDeltaAttention.fp32_param_names` normally keeps `A_log`/`dt_bias` out of FSDP's
    mixed-precision cast, but a module built outside FSDP would otherwise feed bf16 into
    `fused_kda_gate`, where the exponentiated decay is precision-sensitive. `GatedDeltaNet`
    casts for the same reason.
    """
    return materialize_full(param).float()


# Custom ops keep the chunk, convolution, and forget-gate kernels traceable.
# XTUNER_HF_IMPL retains FLA's reference entrypoints for parity diagnostics.
# Only explicit short-sequence inference uses the untraceable recurrent kernel.
@torch._dynamo.disable
def _run_recurrent_kda(**kwargs):
    from fla.ops.kda import fused_recurrent_kda

    return fused_recurrent_kda(**kwargs)


# Explicit eval-mode inference at or below this length uses the recurrent kernel.
_CHUNK_KERNEL_MIN_SEQ_LEN = 64


def _lazy_chunk_kda(*args: Any, **kwargs: Any) -> Any:
    return get_chunk_kda_fn()(*args, **kwargs)


def _lazy_fused_kda_gate(*args: Any, **kwargs: Any) -> Any:
    return get_fused_kda_gate_fn()(*args, **kwargs)


chunk_kda = _lazy_chunk_kda
fused_kda_gate = _lazy_fused_kda_gate
