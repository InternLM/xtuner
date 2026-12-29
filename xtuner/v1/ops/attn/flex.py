from __future__ import annotations

import torch

from xtuner.v1.ops_core.base import OptionalDep

from .protocol import AttnOp, AttnOpOutputs
from .torch_eager import TORCH_EAGER_ATTN, TorchEagerAttnOp


_FLEX_EXT = OptionalDep(
    "torch.nn.attention.flex_attention",
    install_hint="Upgrade PyTorch to >= 2.5 for FlexAttention",
)


class FlexAttnOp(AttnOp):
    """Thin wrapper over XTuner's compiled FlexAttention helper (graph-break isolated)."""

    name = "flex"
    supports_fullgraph_compile = False

    def is_available(self, device: str = "cuda") -> bool:
        return _FLEX_EXT.is_available()

    def require_available(self, device: str = "cuda") -> None:
        _FLEX_EXT.require()

    def oracle_op(self) -> TorchEagerAttnOp:
        return TORCH_EAGER_ATTN

    def __call__(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        cu_seqlens_q: torch.Tensor,
        cu_seqlens_k: torch.Tensor,
        max_seqlen_q: int | torch.Tensor,
        max_seqlen_k: int | torch.Tensor,
        softmax_scale: float | None = None,
        window_size: tuple[int, int] = (-1, -1),
        dropout_p: float = 0.0,
        causal: bool = True,
        deterministic: bool = False,
        s_aux: torch.Tensor | None = None,
        cu_seqlens_q_cpu: torch.Tensor | None = None,
    ) -> AttnOpOutputs:
        _ = (cu_seqlens_k, max_seqlen_q, max_seqlen_k, deterministic)
        self.require_available(q.device.type)
        from ..attn_imp import flex_attention

        out = flex_attention(
            q,
            k,
            v,
            cu_seqlens_q,
            softmax_scale=softmax_scale,
            window_size=window_size,
            dropout_p=dropout_p,
            s_aux=s_aux,
            causal=causal,
            cu_seqlens_q_cpu=cu_seqlens_q_cpu,
        )
        return {
            "raw_output": out["raw_output"],
            "softmax_lse": out["softmax_lse"],
            "attn_logits": out.get("attn_logits"),
        }
