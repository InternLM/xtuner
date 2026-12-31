"""Rank-2 ``OpBackend`` classes and static resolver for chunked Kimi Delta
Attention (KDA)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import ClassVar, Literal, overload

import torch
import torch.nn.functional as F

from xtuner.v1.ops.base import OpBackend, OptionalDep, resolve_device_type, use_hf_oracle
from xtuner.v1.ops.fla_compat import install_fla_tilelang_guards


_FLA_KDA_DEP = OptionalDep("fla", install_hint="pip install flash-linear-attention")


def torch_fused_kda_gate(
    g: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor | None = None,
    lower_bound: float | None = None,
    **kwargs,
) -> torch.Tensor:
    """Pure-PyTorch KDA forget gate oracle matching HF
    ``Glm5NextTextForgetGate`` exactly (no ``fla`` import)."""
    _ = kwargs
    values = g.float()
    if dt_bias is not None:
        values = values + dt_bias.float().view(values.shape[-2:])
    decay = A_log.float().exp().view(-1, 1)
    if lower_bound is None:
        return -decay * F.softplus(values)
    return lower_bound * torch.sigmoid(decay * values)


class ChunkKDAOp(OpBackend, ABC):
    """L1 KDA backend contract over `[B, T, H, K]` queries/keys/gates and `[B,
    T, H]` betas."""

    @abstractmethod
    def oracle_op(self) -> ChunkKDAOp: ...

    @overload
    def __call__(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        *,
        scale: float | None = None,
        cu_seqlens: torch.Tensor | None = None,
        use_qk_l2norm_in_kernel: bool = True,
        output_final_state: Literal[False] = False,
        initial_state: torch.Tensor | None = None,
        transpose_state_layout: bool = False,
        safe_gate: bool = False,
        lower_bound: float | None = None,
        cu_seqlens_cpu: torch.Tensor | None = None,
    ) -> torch.Tensor: ...

    @overload
    def __call__(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        *,
        scale: float | None = None,
        cu_seqlens: torch.Tensor | None = None,
        use_qk_l2norm_in_kernel: bool = True,
        output_final_state: Literal[True],
        initial_state: torch.Tensor | None = None,
        transpose_state_layout: bool = False,
        safe_gate: bool = False,
        lower_bound: float | None = None,
        cu_seqlens_cpu: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]: ...

    @abstractmethod
    def __call__(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        *,
        scale: float | None = None,
        cu_seqlens: torch.Tensor | None = None,
        use_qk_l2norm_in_kernel: bool = True,
        output_final_state: bool = False,
        initial_state: torch.Tensor | None = None,
        transpose_state_layout: bool = False,
        safe_gate: bool = False,
        lower_bound: float | None = None,
        cu_seqlens_cpu: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor | None]: ...


class TorchChunkKDAOp(ChunkKDAOp):
    """Pure-PyTorch KDA recurrence reference: L2-normed Q/K, per-dim log decay `g`, packed doc reset."""

    name = "torch"
    device_types: ClassVar[tuple[str, ...]] = ("cpu", "cuda")

    def is_available(self, device: str = "cuda") -> bool:
        return device in self.device_types

    def oracle_op(self) -> TorchChunkKDAOp:
        return self

    @overload
    def __call__(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        *,
        scale: float | None = None,
        cu_seqlens: torch.Tensor | None = None,
        use_qk_l2norm_in_kernel: bool = True,
        output_final_state: Literal[False] = False,
        initial_state: torch.Tensor | None = None,
        transpose_state_layout: bool = False,
        safe_gate: bool = False,
        lower_bound: float | None = None,
        cu_seqlens_cpu: torch.Tensor | None = None,
    ) -> torch.Tensor: ...

    @overload
    def __call__(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        *,
        scale: float | None = None,
        cu_seqlens: torch.Tensor | None = None,
        use_qk_l2norm_in_kernel: bool = True,
        output_final_state: Literal[True],
        initial_state: torch.Tensor | None = None,
        transpose_state_layout: bool = False,
        safe_gate: bool = False,
        lower_bound: float | None = None,
        cu_seqlens_cpu: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]: ...

    def __call__(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        *,
        scale: float | None = None,
        cu_seqlens: torch.Tensor | None = None,
        use_qk_l2norm_in_kernel: bool = True,
        output_final_state: bool = False,
        initial_state: torch.Tensor | None = None,
        transpose_state_layout: bool = False,
        safe_gate: bool = False,
        lower_bound: float | None = None,
        cu_seqlens_cpu: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor | None]:
        if initial_state is not None:
            raise NotImplementedError("TorchChunkKDAOp does not support non-None initial_state")
        if transpose_state_layout:
            raise NotImplementedError("TorchChunkKDAOp does not transpose state layout")
        # cu_seqlens_cpu 仅是 host 镜像；safe_gate/lower_bound 在 gate 外置的参考递推中不改变数学结果
        _ = (safe_gate, lower_bound, cu_seqlens_cpu)
        orig_dtype = q.dtype
        acc_dtype = torch.float64 if orig_dtype == torch.float64 else torch.float32
        if scale is None:
            scale = q.shape[-1] ** -0.5
        q_f, k_f, v_f, g_f, b_f = (t.to(acc_dtype) for t in (q, k, v, g, beta))
        # FLA l2norm 口径为 rsqrt(sum(x^2) + 1e-6)；g 为自然对数衰减，beta 已完成 sigmoid
        if use_qk_l2norm_in_kernel:
            q_f = q_f * torch.rsqrt(q_f.square().sum(dim=-1, keepdim=True) + 1e-6)
            k_f = k_f * torch.rsqrt(k_f.square().sum(dim=-1, keepdim=True) + 1e-6)

        batch, seq_len, heads, k_dim = q_f.shape
        if cu_seqlens is not None and batch != 1:
            raise ValueError(f"cu_seqlens requires batch size 1, got {batch}")
        v_dim = v_f.shape[-1]
        state = q_f.new_zeros((batch, heads, k_dim, v_dim))
        if cu_seqlens is None:
            reset_mask = torch.zeros(seq_len, dtype=torch.bool, device=q.device)
        else:
            pos = torch.arange(seq_len, device=q.device)
            reset_mask = (cu_seqlens.to(q.device).reshape(-1, 1) == pos.reshape(1, -1)).any(dim=0)

        outputs = []
        state_snapshots: list[torch.Tensor] | None = [] if output_final_state and cu_seqlens is not None else None
        for t in range(seq_len):
            # 已拿到当前位置命中的文档起点掩码，因此在文档首 token 前清零 state，杜绝跨文档泄漏
            state = torch.where(reset_mask[t], torch.zeros_like(state), state)
            state = state * torch.exp(g_f[:, t]).unsqueeze(-1)
            v_err = v_f[:, t] - (state * k_f[:, t].unsqueeze(-1)).sum(dim=-2)
            delta = b_f[:, t].unsqueeze(-1) * v_err
            state = state + k_f[:, t].unsqueeze(-1) * delta.unsqueeze(-2)
            outputs.append(scale * (state * q_f[:, t].unsqueeze(-1)).sum(dim=-2))
            if state_snapshots is not None:
                state_snapshots.append(state)
        out = torch.stack(outputs, dim=1).to(orig_dtype) if outputs else v_f[:, :0].to(orig_dtype)
        if not output_final_state:
            return out
        if cu_seqlens is None:
            return out, state
        # packed 终态取每篇文档最后 token（end_i - 1）的 state；空文档（含 T=0）终态置零，杜绝空文档泄漏前一篇状态
        cu = cu_seqlens.to(device=q.device, dtype=torch.long)
        doc_lens = cu[1:] - cu[:-1]
        if not state_snapshots:
            return out, q_f.new_zeros((doc_lens.shape[0], heads, k_dim, v_dim))
        stacked_states = torch.stack(state_snapshots, dim=0)
        doc_states = stacked_states.index_select(0, (cu[1:] - 1).clamp_min(0))[:, 0]
        non_empty = (doc_lens > 0)[:, None, None, None]
        final_state = torch.where(non_empty, doc_states, torch.zeros_like(doc_states))
        return out, final_state


class FLAChunkKDAOp(ChunkKDAOp):
    """Production KDA wrapper explicitly invoking XTuner's
    `_chunk_kda.chunk_kda` with TileLang guards."""

    name = "fla"
    device_types: ClassVar[tuple[str, ...]] = ("cuda",)
    required_deps: ClassVar[tuple[OptionalDep, ...]] = (_FLA_KDA_DEP,)

    def is_available(self, device: str = "cuda") -> bool:
        return device in self.device_types and all(dep.is_available() for dep in self.required_deps)

    def require_available(self, device: str = "cuda") -> None:
        if device not in self.device_types:
            raise RuntimeError(f"{type(self).__name__} requires cuda, got {device!r}")
        for dep in self.required_deps:
            dep.require()

    def oracle_op(self) -> TorchChunkKDAOp:
        return TORCH_CHUNK_KDA

    @overload
    def __call__(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        *,
        scale: float | None = None,
        cu_seqlens: torch.Tensor | None = None,
        use_qk_l2norm_in_kernel: bool = True,
        output_final_state: Literal[False] = False,
        initial_state: torch.Tensor | None = None,
        transpose_state_layout: bool = False,
        safe_gate: bool = False,
        lower_bound: float | None = None,
        cu_seqlens_cpu: torch.Tensor | None = None,
    ) -> torch.Tensor: ...

    @overload
    def __call__(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        *,
        scale: float | None = None,
        cu_seqlens: torch.Tensor | None = None,
        use_qk_l2norm_in_kernel: bool = True,
        output_final_state: Literal[True],
        initial_state: torch.Tensor | None = None,
        transpose_state_layout: bool = False,
        safe_gate: bool = False,
        lower_bound: float | None = None,
        cu_seqlens_cpu: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]: ...

    def __call__(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        *,
        scale: float | None = None,
        cu_seqlens: torch.Tensor | None = None,
        use_qk_l2norm_in_kernel: bool = True,
        output_final_state: bool = False,
        initial_state: torch.Tensor | None = None,
        transpose_state_layout: bool = False,
        safe_gate: bool = False,
        lower_bound: float | None = None,
        cu_seqlens_cpu: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor | None]:
        self.require_available(q.device.type)
        install_fla_tilelang_guards()
        # 私有 JIT 叶子仅在函数体内懒导入；显式走 XTuner 生产 custom_op 封装，不随 XTUNER_HF_IMPL 切到裸 fla.ops
        from xtuner.v1.ops.kda._chunk_kda import chunk_kda as _xtuner_chunk_kda

        out, final_state = _xtuner_chunk_kda(
            q,
            k,
            v,
            g,
            beta,
            scale=scale,
            cu_seqlens=cu_seqlens,
            cu_seqlens_cpu=cu_seqlens_cpu,
            safe_gate=safe_gate,
            lower_bound=lower_bound,
            transpose_state_layout=transpose_state_layout,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
            output_final_state=output_final_state,
            initial_state=initial_state,
        )
        return (out, final_state) if output_final_state else out


TORCH_CHUNK_KDA = TorchChunkKDAOp()
FLA_CHUNK_KDA = FLAChunkKDAOp()


def resolve_chunk_kda_op(
    name: str = "auto",
    *,
    device: str | torch.device | None = None,
    respect_hf_oracle: bool = True,
) -> ChunkKDAOp:
    """Static resolver for KDA backends honoring `XTUNER_HF_IMPL` when
    `respect_hf_oracle=True`."""
    dev = resolve_device_type(device)
    if respect_hf_oracle and use_hf_oracle():
        return TORCH_CHUNK_KDA
    match name:
        case "torch":
            return TORCH_CHUNK_KDA
        case "fla":
            FLA_CHUNK_KDA.require_available(dev)
            return FLA_CHUNK_KDA
        case "auto":
            if dev == "cuda" and FLA_CHUNK_KDA.is_available(dev):
                return FLA_CHUNK_KDA
            return TORCH_CHUNK_KDA
        case _:
            raise ValueError(f"Unknown chunk KDA backend {name!r}; expected 'auto', 'torch', or 'fla'")


__all__ = [
    "ChunkKDAOp",
    "TorchChunkKDAOp",
    "FLAChunkKDAOp",
    "TORCH_CHUNK_KDA",
    "FLA_CHUNK_KDA",
    "resolve_chunk_kda_op",
    "torch_fused_kda_gate",
]
