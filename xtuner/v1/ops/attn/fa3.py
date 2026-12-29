from __future__ import annotations

import torch
import torch.nn.functional as F

from xtuner.v1.ops_core.base import OptionalDep

from .protocol import AttnOp, AttnOpOutputs, _as_seqlen_tensor
from .torch_eager import TORCH_EAGER_ATTN, TorchEagerAttnOp


class FlashAttnV3Op(AttnOp):
    """Thin static wrapper around XTuner's existing FA3 custom-op varlen entrypoint."""

    name = "flash_v3"

    def is_available(self, device: str = "cuda") -> bool:
        return device == "cuda" and _FA3_EXT.is_available()

    def require_available(self, device: str = "cuda") -> None:
        if device != "cuda":
            raise RuntimeError(f"FlashAttnV3Op requires cuda, got {device}")
        _FA3_EXT.require()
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
        if dropout_p != 0.0:
            raise AssertionError("FlashAttention-3 varlen wrapper only supports dropout_p == 0.0")
        self.require_available(q.device.type)
        assert q.size(0) == 1, "FlashAttnV3Op expects packed batch size 1 in [B, H, S, D]"
        d_qk, d_v = q.shape[-1], v.shape[-1]
        scale = softmax_scale if softmax_scale is not None else d_qk**-0.5

        cu_q = cu_seqlens_q if cu_seqlens_q.dtype == torch.int32 else cu_seqlens_q.to(torch.int32)
        cu_k = cu_seqlens_k if cu_seqlens_k.dtype == torch.int32 else cu_seqlens_k.to(torch.int32)
        if s_aux is not None:
            raise NotImplementedError(
                "s_aux is not supported by standard FlashAttention; pass a sink-capable AttnOp via "
                "attn_op_override or use TorchEagerAttnOp instead."
            )

        q3 = q.transpose(1, 2).squeeze(0)
        k3 = k.transpose(1, 2).squeeze(0)
        v3 = v.transpose(1, 2).squeeze(0)
        if (d_qk, d_v) != (192, 128):
            # (192, 128) 原生支持无需 padding；其余非对称维度补齐到 8 的倍数公共维度后切回 D_v
            d_target = max(d_qk, d_v)
            if d_target % 8 != 0:
                d_target = ((d_target + 7) // 8) * 8
            if q3.shape[-1] != d_target:
                q3 = F.pad(q3, (0, d_target - q3.shape[-1]))
                k3 = F.pad(k3, (0, d_target - k3.shape[-1]))
            if v3.shape[-1] != d_target:
                v3 = F.pad(v3, (0, d_target - v3.shape[-1]))

        from ..flash_attn._gpu import gpu_flash_varlen_attn_v3

        fla_out = gpu_flash_varlen_attn_v3(
            q3,
            k3,
            v3,
            cu_q,
            cu_k,
            _as_seqlen_tensor(max_seqlen_q),
            _as_seqlen_tensor(max_seqlen_k),
            dropout_p=dropout_p,
            softmax_scale=scale,
            causal=causal,
            window_size=window_size,
            deterministic=deterministic,
            return_attn_probs=True,
        )
        out, lse = fla_out[0], fla_out[1]
        raw_output = out[..., :d_v].unsqueeze(0).contiguous()
        return {
            "raw_output": raw_output,
            "softmax_lse": lse.detach() if lse is not None else None,
            "attn_logits": None,
        }


def _validate_fa3(mod: object) -> None:
    if not (hasattr(mod, "flash_attn_3_gpu") or hasattr(mod, "flash_attn_3_cuda")):
        raise RuntimeError("flash_attn_interface lacks both flash_attn_3_gpu and flash_attn_3_cuda entrypoints")


_FA3_EXT = OptionalDep(
    "flash_attn_interface",
    install_hint="Install FlashAttention-3 for Hopper/Blackwell",
    validator=_validate_fa3,
)
