from __future__ import annotations

import torch

from .protocol import AttnOp, AttnOpOutputs
from .torch_eager import TORCH_EAGER_ATTN, TorchEagerAttnOp


class FlashAttnV4Op(AttnOp):
    """Unwired FA4 seam: fails fast at build time (`is_available() == False`) until CuTe kernel is enabled."""

    name = "flash_v4"

    def is_available(self, device: str = "cuda") -> bool:
        return False

    def require_available(self, device: str = "cuda") -> None:
        raise RuntimeError(
            f"FlashAttnV4Op ('flash_v4') CuTe kernel call is not enabled in L1 yet (device={device!r}); "
            "use 'flash_v3', 'flash_v2', 'flex', or 'torch'."
        )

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
            cu_seqlens_q_cpu,
        )
        self.require_available(q.device.type)
        raise AssertionError("unreachable")
