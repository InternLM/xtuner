from __future__ import annotations

import torch
import torch.nn.functional as F

from xtuner.v1.ops_core.base import OptionalDep

from .protocol import AttnOp, AttnOpOutputs, _as_seqlen_tensor
from .torch_eager import TORCH_EAGER_ATTN, TorchEagerAttnOp


_FA2_EXT = OptionalDep(
    "flash_attn.flash_attn_interface",
    install_hint="pip install flash-attn --no-build-isolation",
)


class FlashAttnV2Op(AttnOp):
    """Thin static wrapper around XTuner's existing FA2 custom-op varlen entrypoint."""

    name = "flash_v2"

    def is_available(self, device: str = "cuda") -> bool:
        return device == "cuda" and _FA2_EXT.is_available()

    def require_available(self, device: str = "cuda") -> None:
        if device != "cuda":
            raise RuntimeError(f"FlashAttnV2Op requires cuda, got {device}")
        _FA2_EXT.require()
        # 预热内部 custom_op 模块，避免在 fullgraph=True 前向中首次注册
        from ..flash_attn import _gpu as _gpu  # noqa: F401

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
        _ = cu_seqlens_q_cpu
        self.require_available(q.device.type)
        assert q.size(0) == 1, "FlashAttnV2Op expects packed batch size 1 in [B, H, S, D]"
        d_qk, d_v = q.shape[-1], v.shape[-1]
        scale = softmax_scale if softmax_scale is not None else d_qk**-0.5
        max_q = _as_seqlen_tensor(max_seqlen_q)
        max_k = _as_seqlen_tensor(max_seqlen_k)
        cu_q = cu_seqlens_q if cu_seqlens_q.dtype == torch.int32 else cu_seqlens_q.to(torch.int32)
        cu_k = cu_seqlens_k if cu_seqlens_k.dtype == torch.int32 else cu_seqlens_k.to(torch.int32)

        q3 = q.transpose(1, 2).squeeze(0).contiguous()
        k3 = k.transpose(1, 2).squeeze(0).contiguous()
        v3 = v.transpose(1, 2).squeeze(0).contiguous()

        if s_aux is not None:
            raise NotImplementedError(
                "s_aux is not supported by standard FlashAttention; pass a sink-capable AttnOp via "
                "attn_op_override or use TorchEagerAttnOp instead."
            )

        # 非对称 D_qk != D_v：补齐到公共维度后复用原 FA2 核，输出切回 D_v
        if d_v < d_qk:
            v3 = F.pad(v3, (0, d_qk - d_v))
        elif d_qk < d_v:
            q3 = F.pad(q3, (0, d_v - d_qk))
            k3 = F.pad(k3, (0, d_v - d_qk))

        from ..flash_attn._gpu import flash_attn_varlen_func_v2

        fla_out = flash_attn_varlen_func_v2(
            q3,
            k3,
            v3,
            cu_q,
            cu_k,
            max_q,
            max_k,
            dropout_p=dropout_p,
            softmax_scale=scale,
            causal=causal,
            window_size=window_size,
            deterministic=deterministic,
            return_attn_probs=True,
        )
        out, lse = fla_out[0], fla_out[1]
        # flash_attn/gpu.py 返回 [total_q, H, D_pad]；切回 [1, S, H, D_v]
        raw_output = out[..., :d_v].unsqueeze(0).contiguous()
        return {
            "raw_output": raw_output,
            "softmax_lse": lse.detach() if lse is not None else None,
            "attn_logits": None,
        }
