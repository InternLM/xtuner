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
from cyclopts import Parameter
from einops import rearrange
from pydantic import BaseModel, ConfigDict, Field

from xtuner.v1.data_proto import SequenceContext
from xtuner.v1.float8.config import Float8Config
from xtuner.v1.ops.comm.all_to_all import ulysses_all_to_all
from xtuner.v1.ops.fp32_linear import fp32_linear
from xtuner.v1.ops.kda import get_causal_conv1d_fn, get_chunk_kda_fn, get_fused_kda_gate_fn
from xtuner.v1.ops.tree_linear_attn import apply_tree_conv1d_boundary_patch, tree_chunk_linear_attn
from xtuner.v1.utils.dtensor import materialize_full
from xtuner.v1.utils.init_weight import init_params

from ..linear import build_linear
from .attn_outputs import AttnOutputs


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
    return fused_recurrent_kda(**kwargs)


# Explicit eval-mode inference at or below this length uses the recurrent kernel.
_CHUNK_KERNEL_MIN_SEQ_LEN = 64

_fla_kda_import_error: BaseException | None = None

try:
    from fla.modules import FusedRMSNormGated as _FLAFusedRMSNormGated
    from fla.modules import ShortConvolution as _FLAShortConvolution
    from fla.ops.kda import fused_recurrent_kda as _fused_recurrent_kda

    class FusedRMSNormGated(_FLAFusedRMSNormGated):
        """Overrides ``forward`` to unshard ``weight`` first.

        Unlike ``A_log``/``dt_bias``/the conv weight (all explicitly unsharded via
        ``materialize_full`` before use), this class's base ``forward`` reads ``self.weight``
        directly inside FLA's own code, so under EP it stays a DTensor with a null
        ``data_ptr()`` and the Triton kernel segfaults. Same fix, applied here instead.
        """

        def forward(  # type: ignore[override]
            self,
            x: torch.Tensor,
            g: torch.Tensor,
            residual: torch.Tensor | None = None,
            prenorm: bool = False,
            residual_in_fp32: bool = False,
        ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
            from xtuner.v1.ops.gated_deltanet.rms_norm_gated import rms_norm_gated

            return rms_norm_gated(
                x,
                g,
                materialize_full(self.weight),
                materialize_full(self.bias) if self.bias is not None else None,
                self.activation,
                residual=residual,
                eps=self.eps,
                prenorm=prenorm,
                residual_in_fp32=residual_in_fp32,
            )

    class KDAShortConvolution(_FLAShortConvolution):
        """Adds an explicit ``weight``/``bias`` override so SP can run the same
        conv entry with a per-rank channel slice instead of this module's own
        (full) parameters."""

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
            return causal_conv1d(
                x=x,
                weight=weight,
                bias=bias,
                activation=self.activation,
                backend=self.backend,
                cu_seqlens=cu_seqlens,
                **kwargs,
            )

    chunk_kda = get_chunk_kda_fn()
    causal_conv1d = get_causal_conv1d_fn()
    fused_recurrent_kda = _fused_recurrent_kda
    fused_kda_gate = get_fused_kda_gate_fn()
except (ImportError, ModuleNotFoundError) as e:
    has_fla_kda = False
    chunk_kda = None  # type: ignore[assignment]
    causal_conv1d = None  # type: ignore[assignment]
    fused_recurrent_kda = None  # type: ignore[assignment]
    fused_kda_gate = None  # type: ignore[assignment]
    FusedRMSNormGated = None  # type: ignore[assignment,misc]
    KDAShortConvolution = None  # type: ignore[assignment,misc]
    _fla_kda_import_error = e
else:
    has_fla_kda = True
    _fla_kda_import_error = None


class KDAConfig(BaseModel):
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
        **kwargs: Any,
    ) -> KimiDeltaAttention:
        del kwargs  # layer_type / rope_scaling_cfg / generate_config: KDA is NoPE, unused.
        return KimiDeltaAttention(
            **self.model_dump(),
            hidden_size=hidden_size,
            float8_cfg=float8_cfg,
            layer_idx=layer_idx,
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
    ) -> None:
        super().__init__()
        if not has_fla_kda:
            assert _fla_kda_import_error is not None
            raise ImportError("Please install fla (`pip install -U fla-core`)") from _fla_kda_import_error
        assert KDAShortConvolution is not None
        assert FusedRMSNormGated is not None
        assert chunk_kda is not None
        assert fused_recurrent_kda is not None
        assert fused_kda_gate is not None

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

        self.q_conv1d = KDAShortConvolution(
            hidden_size=projection_size, kernel_size=conv_kernel_size, activation="silu"
        )
        self.k_conv1d = KDAShortConvolution(
            hidden_size=projection_size, kernel_size=conv_kernel_size, activation="silu"
        )
        self.v_conv1d = KDAShortConvolution(
            hidden_size=projection_size, kernel_size=conv_kernel_size, activation="silu"
        )

        self.f_a_proj = build_linear(hidden_size, head_dim, bias=False, float8_cfg=gate_float8_cfg)
        self.f_b_proj = build_linear(head_dim, projection_size, bias=False, float8_cfg=gate_float8_cfg)
        self.A_log = nn.Parameter(torch.empty(num_heads, dtype=torch.float32))
        self.dt_bias = nn.Parameter(torch.empty(projection_size, dtype=torch.float32))
        # Keep the forget gate and the convolution masters in fp32 *compute*: `fused_kda_gate`'s
        # exponentiated decay is bf16-unstable, and fp32 convolution masters keep their gradients from
        # being rounded before the replicated-parameter reduction. The convolution forward still runs in
        # the activation dtype. Read by `BaseModel.precision`; see `PrecisionPolicy`.
        self.fp32_param_names = ("A_log", "dt_bias", "q_conv1d.weight", "k_conv1d.weight", "v_conv1d.weight")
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

    def _select_kernel(self, seq_len: int, cp_context: Any | None):
        # A checkpoint's first pass uses no_grad even in eval mode. Reserve recurrent
        # dispatch for explicit inference so first-pass and replay computations agree.
        if (
            self.training
            or torch.is_grad_enabled()
            or not torch.is_inference_mode_enabled()
            or cp_context is not None
            or seq_len > _CHUNK_KERNEL_MIN_SEQ_LEN
        ):
            return chunk_kda
        return _run_recurrent_kda

    def _project_gate(self, layer: nn.Module, hidden_states: torch.Tensor) -> torch.Tensor:
        if not self.gate_projection_block_size:
            return layer(hidden_states)
        weight = materialize_full(cast(torch.Tensor, layer.weight), name="kda.gate.weight")
        return fp32_linear(hidden_states, weight, block_size=self.gate_projection_block_size)

    def _compute_gate_and_beta(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        batch_size, seq_len, _ = hidden_states.shape
        g_raw = self._project_gate(self.f_b_proj, self._project_gate(self.f_a_proj, hidden_states)).view(
            batch_size, seq_len, self.num_heads, self.head_dim
        )
        gate = fused_kda_gate(
            g_raw,
            _gate_param(self.A_log),
            dt_bias=_gate_param(self.dt_bias),
            lower_bound=self.gate_lower_bound,
        )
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
    ) -> AttnOutputs:
        # Decoder layers may still pass rotary kwargs used by MLA; KDA is NoPE and ignores them.
        del kwargs
        if seq_ctx.sequence_parallel_mesh is not None and seq_ctx.sequence_parallel_mesh.size() > 1:
            return self.forward_for_sp(hidden_states, seq_ctx)

        batch_size, seq_len, _ = hidden_states.shape
        assert batch_size == 1, "KDA currently supports packed batch size 1"

        tree_meta = seq_ctx.tree_meta
        cu_seqlens = seq_ctx.cu_seq_lens_q
        cu_seqlens_cpu = seq_ctx.cu_seq_lens_q_cpu
        if tree_meta is not None:
            q = self._tree_short_conv(self.q_conv1d, self.q_proj(hidden_states), tree_meta)
            k = self._tree_short_conv(self.k_conv1d, self.k_proj(hidden_states), tree_meta)
            v = self._tree_short_conv(self.v_conv1d, self.v_proj(hidden_states), tree_meta)
        else:
            q, _ = self.q_conv1d(x=self.q_proj(hidden_states), cu_seqlens=cu_seqlens, cu_seqlens_cpu=cu_seqlens_cpu)
            k, _ = self.k_conv1d(x=self.k_proj(hidden_states), cu_seqlens=cu_seqlens, cu_seqlens_cpu=cu_seqlens_cpu)
            v, _ = self.v_conv1d(x=self.v_proj(hidden_states), cu_seqlens=cu_seqlens, cu_seqlens_cpu=cu_seqlens_cpu)
        q = q.view(batch_size, seq_len, self.num_heads, self.head_dim)
        k = k.view(batch_size, seq_len, self.num_heads, self.head_dim)
        v = v.view(batch_size, seq_len, self.num_heads, self.head_dim)

        gate, beta = self._compute_gate_and_beta(hidden_states)

        if tree_meta is not None:
            o = tree_chunk_linear_attn(
                q=q,
                k=k,
                v=v,
                g=gate,
                beta=beta,
                meta=tree_meta,
                chunk_fn=chunk_kda,
                use_qk_l2norm_in_kernel=True,
                transpose_state_layout=True,
                safe_gate=(self.gate_lower_bound is not None),
            )
        else:
            kernel = self._select_kernel(seq_len, cp_context=None)
            o, _ = kernel(
                q=q,
                k=k,
                v=v,
                g=gate,
                beta=beta,
                use_qk_l2norm_in_kernel=True,
                transpose_state_layout=True,
                safe_gate=(self.gate_lower_bound is not None),
                cu_seqlens=cu_seqlens,
                cu_seqlens_cpu=cu_seqlens_cpu,
            )

        gate_out = self._gate_output(hidden_states).view(batch_size, seq_len, self.num_heads, self.head_dim)
        raw_output = self.o_norm(o, gate_out).reshape(batch_size, seq_len, -1)
        projected_output = self.o_proj(raw_output)
        return {"raw_output": raw_output, "projected_output": projected_output, "softmax_lse": None}

    def forward_for_sp(self, hidden_states: torch.Tensor, seq_ctx: SequenceContext) -> AttnOutputs:
        if self.sp_impl == "fla":
            return self._forward_for_fla_sp(hidden_states, seq_ctx)
        return self._forward_for_ulysses_sp(hidden_states, seq_ctx)

    def _forward_for_fla_sp(self, hidden_states: torch.Tensor, seq_ctx: SequenceContext) -> AttnOutputs:
        """Keep all heads on the local sequence shard and exchange FLA boundary
        states.

        Convolution histories and recurrent states, including their backward gradients, use the existing SP process
        group. Global packed offsets delimit independent documents.
        """
        if seq_ctx.tree_meta is not None:
            raise NotImplementedError("Tree-Packing with KDA requires sp_impl='ulysses'")
        from xtuner.v1.ops.kda.sequence_parallel import sequence_causal_conv1d, sequence_chunk_kda

        batch_size, seq_len, _ = hidden_states.shape
        assert batch_size == 1, "KDA currently supports packed batch size 1"
        sp_mesh = seq_ctx.sequence_parallel_mesh
        assert sp_mesh is not None
        if seq_len < max(1, self.conv_kernel_size - 1):
            raise ValueError(
                "KDA FLA SP requires a nonempty local shard with at least conv_kernel_size - 1 "
                f"tokens; got {seq_len} tokens and kernel size {self.conv_kernel_size}."
            )
        if seq_ctx._shard_start != seq_ctx.sp_rank * seq_len or seq_ctx._shard_size != seq_len:
            raise ValueError("KDA FLA SP requires equal contiguous shards from SequenceContext.split().")
        group_name = sp_mesh.get_group().group_name
        cu_seqlens = seq_ctx.cu_seq_lens_q
        qkv = []
        for conv, proj in ((self.q_conv1d, self.q_proj), (self.k_conv1d, self.k_proj), (self.v_conv1d, self.v_proj)):
            weight, bias = conv.materialize_weight_bias()
            x = sequence_causal_conv1d(proj(hidden_states), weight, bias, conv.activation, cu_seqlens, group_name)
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
            safe_gate=self.gate_lower_bound is not None,
            transpose_state_layout=True,
        )
        gate_out = self._gate_output(hidden_states).view(batch_size, seq_len, self.num_heads, self.head_dim)
        raw_output = self.o_norm(o, gate_out).reshape(batch_size, seq_len, -1)
        projected_output = self.o_proj(raw_output)
        return {"raw_output": raw_output, "projected_output": projected_output, "softmax_lse": None}

    def _forward_for_ulysses_sp(self, hidden_states: torch.Tensor, seq_ctx: SequenceContext) -> AttnOutputs:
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

        tree_meta = seq_ctx.tree_meta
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
            tree_meta=tree_meta,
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
            tree_meta=tree_meta,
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
            tree_meta=tree_meta,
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
        gate = fused_kda_gate(g_raw, a_log, dt_bias=dt_bias, lower_bound=self.gate_lower_bound)

        if tree_meta is not None:
            o = tree_chunk_linear_attn(
                q=q,
                k=k,
                v=v,
                g=gate,
                beta=beta,
                meta=tree_meta,
                chunk_fn=chunk_kda,
                use_qk_l2norm_in_kernel=True,
                transpose_state_layout=True,
                safe_gate=(self.gate_lower_bound is not None),
            )
        else:
            kernel = self._select_kernel(seq_len * sp_size, cp_context=None)
            o, _ = kernel(
                q=q,
                k=k,
                v=v,
                g=gate,
                beta=beta,
                use_qk_l2norm_in_kernel=True,
                transpose_state_layout=True,
                safe_gate=(self.gate_lower_bound is not None),
                cu_seqlens=cu_seqlens,
                cu_seqlens_cpu=cu_seqlens_cpu,
            )

        # (B, L, H/sp, D) -> (B, L/sp, H, D)
        o = _all_to_all_out(o, scatter_dim=1, gather_dim=2, mesh=sp_mesh)

        gate_out = self._gate_output(hidden_states).view(batch_size, seq_len, self.num_heads, self.head_dim)
        raw_output = self.o_norm(o, gate_out).reshape(batch_size, seq_len, -1)
        projected_output = self.o_proj(raw_output)
        return {"raw_output": raw_output, "projected_output": projected_output, "softmax_lse": None}

    def _tree_short_conv(
        self,
        conv: KDAShortConvolution,
        x: torch.Tensor,
        tree_meta,
    ) -> torch.Tensor:
        weight, bias = conv.materialize_weight_bias()
        y_base, _ = conv(
            x,
            cu_seqlens=tree_meta.all_seg_cu_seqlens,
            cu_seqlens_cpu=tree_meta.all_seg_cu_seqlens_cpu,
            weight=weight,
            bias=bias,
        )
        return apply_tree_conv1d_boundary_patch(
            y_base,
            x,
            weight,
            bias,
            conv.activation,
            tree_meta,
            round_weight_dtype=True,
            inplace=True,
        )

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
        tree_meta=None,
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

        weight, bias = conv.materialize_weight_bias()
        weight = weight.chunk(sp_size, dim=0)[sp_rank]
        if bias is not None:
            bias = bias.chunk(sp_size, dim=0)[sp_rank]
        if tree_meta is not None:
            y_base, _ = conv(
                x,
                cu_seqlens=tree_meta.all_seg_cu_seqlens,
                cu_seqlens_cpu=tree_meta.all_seg_cu_seqlens_cpu,
                weight=weight,
                bias=bias,
            )
            return apply_tree_conv1d_boundary_patch(
                y_base,
                x,
                weight,
                bias,
                conv.activation,
                tree_meta,
                round_weight_dtype=True,
                inplace=True,
            )
        out, _ = conv(x, cu_seqlens=cu_seqlens, cu_seqlens_cpu=cu_seqlens_cpu, weight=weight, bias=bias)
        return out
