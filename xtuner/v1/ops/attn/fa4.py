from __future__ import annotations

import torch

from xtuner.v1.ops_core.base import OptionalDep

from .protocol import AttnOp, AttnOpOutputs
from .torch_eager import TORCH_EAGER_ATTN, TorchEagerAttnOp


_FA4_EXT = OptionalDep(
    "flash_attn.cute",
    install_hint="Install FlashAttention-4 CuTe DSL wheel with matching nvidia-cutlass-dsl",
)


class FlashAttnV4Op(AttnOp):
    """Import-safe FA4 seam: exposes availability/install hint until FA4 CuTe entrypoint is wired."""

    name = "flash_v4"

    def is_available(self, device: str = "cuda") -> bool:
        return device == "cuda" and _FA4_EXT.is_available()

    def require_available(self, device: str = "cuda") -> None:
        if device != "cuda":
            raise RuntimeError(f"FlashAttnV4Op requires cuda, got {device}")
        _FA4_EXT.require()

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
    ) -> AttnOpOutputs:
        _ = (
            k,
            v,
            cu_seqlens_q,
            cu_seqlens_k,
            max_seqlen_q,
            max_seqlen_k,
            softmax_scale,
            window_size,
            dropout_p,
            causal,
            deterministic,
            s_aux,
        )
        self.require_available(q.device.type)
        raise NotImplementedError(
            "FlashAttnV4Op CuTe kernel call is not enabled in L1 yet; use FlashAttnV3Op or TorchEagerAttnOp"
        )
