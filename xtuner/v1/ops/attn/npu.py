from __future__ import annotations

import torch

from xtuner.v1.ops_core.base import OptionalDep

from .protocol import AttnOp, AttnOpOutputs
from .torch_eager import TORCH_EAGER_ATTN, TorchEagerAttnOp


_NPU_EXT = OptionalDep(
    "torch_npu",
    install_hint="Install Ascend torch_npu matching the PyTorch version",
)


class NPUPromptFlashAttnOp(AttnOp):
    """Thin wrapper around Ascend `npu_fusion_attention` via `flash_attn/npu.py`."""

    name = "npu"

    def is_available(self, device: str = "cuda") -> bool:
        return device == "npu" and _NPU_EXT.is_available()

    def require_available(self, device: str = "cuda") -> None:
        if device != "npu":
            raise RuntimeError(f"NPUPromptFlashAttnOp requires npu, got {device}")
        _NPU_EXT.require()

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
        if window_size != (-1, -1):
            raise NotImplementedError("NPUPromptFlashAttnOp does not support sliding window_size")
        if s_aux is not None:
            raise NotImplementedError("NPUPromptFlashAttnOp does not support attention sinks (s_aux)")
        _ = (max_seqlen_q, max_seqlen_k, deterministic, cu_seqlens_q_cpu)
        self.require_available(q.device.type)
        from ..flash_attn.npu import npu_flash_varlen_attn

        q3 = q.transpose(1, 2).reshape(-1, q.size(1), q.size(3)) if q.dim() == 4 else q
        k3 = k.transpose(1, 2).reshape(-1, k.size(1), k.size(3)) if k.dim() == 4 else k
        v3 = v.transpose(1, 2).reshape(-1, v.size(1), v.size(3)) if v.dim() == 4 else v
        out = npu_flash_varlen_attn(
            q3,
            k3,
            v3,
            cu_seqlens_q,
            cu_seqlens_k,
            max_seqlen_q,
            max_seqlen_k,
            dropout_p=dropout_p,
            softmax_scale=softmax_scale,
            causal=causal,
        )
        raw = out.unsqueeze(0) if out.dim() == 3 else out
        return {"raw_output": raw, "softmax_lse": None, "attn_logits": None}
