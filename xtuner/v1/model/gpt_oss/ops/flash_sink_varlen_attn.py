"""Import-safe L2 GPT-OSS Flash Sink attention op with lazy Triton kernel loading."""

from __future__ import annotations

import torch

from xtuner.v1.ops.attn.protocol import AttnOp, AttnOpOutputs
from xtuner.v1.ops.attn.torch_eager import TORCH_EAGER_ATTN, TorchEagerAttnOp
from xtuner.v1.ops_core.base import OptionalDep


_TRITON_EXT = OptionalDep("triton", install_hint="pip install triton")


def flash_sink_attn_varlen_func(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    sink: torch.Tensor,
    cu_seqlen: torch.Tensor,
    window_size: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Lazy entrypoint to the verbatim Triton sink varlen kernel."""
    _TRITON_EXT.require()
    from ._triton_sink_kernel import flash_sink_attn_varlen_func as _impl

    return _impl(q, k, v, sink, cu_seqlen, window_size)


class GptOssFlashSinkAttnOp(AttnOp):
    """GPT-OSS L2 Flash Sink attention backend injected via ``MHA(attn_op_override=...)``."""

    name = "gpt_oss_flash_sink"
    supports_fullgraph_compile = False

    def is_available(self, device: str = "cuda") -> bool:
        return str(device).split(":", 1)[0] == "cuda" and _TRITON_EXT.is_available()

    def require_available(self, device: str = "cuda") -> None:
        if str(device).split(":", 1)[0] != "cuda":
            raise RuntimeError(f"GptOssFlashSinkAttnOp requires cuda, got {device}")
        _TRITON_EXT.require()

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
            cu_seqlens_k,
            max_seqlen_q,
            max_seqlen_k,
            softmax_scale,
            dropout_p,
            causal,
            deterministic,
            cu_seqlens_q_cpu,
        )
        assert q.size(0) == 1, "GptOssFlashSinkAttnOp expects packed batch size 1 in [B, H, S, D]"
        if s_aux is None:
            raise ValueError("GptOssFlashSinkAttnOp requires s_aux attention sinks")
        self.require_available(q.device.type)

        q3 = q.transpose(1, 2).squeeze(0)
        k3 = k.transpose(1, 2).squeeze(0)
        v3 = v.transpose(1, 2).squeeze(0)
        out, lse = flash_sink_attn_varlen_func(q3, k3, v3, s_aux, cu_seqlens_q, window_size[0])
        return {
            "raw_output": out if out.dim() == 4 else out.unsqueeze(0),
            "softmax_lse": lse.detach() if lse is not None else None,
            "attn_logits": None,
        }


GPT_OSS_FLASH_SINK_ATTN = GptOssFlashSinkAttnOp()
