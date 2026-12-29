from __future__ import annotations

from typing import Literal

import torch
import torch.nn.functional as F

from ..attn.protocol import _doc_ids_from_cu_seqlens
from .protocol import CausalConv1dOp


class TorchCausalConv1dOp(CausalConv1dOp):
    """Pure-PyTorch causal depthwise conv oracle: arbitrary K, packed `cu_seqlens`, `halo_prefix`."""

    name = "torch"

    def oracle_op(self) -> TorchCausalConv1dOp:
        return self

    def __call__(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        *,
        cu_seqlens: torch.Tensor,
        bias: torch.Tensor | None = None,
        activation: Literal["silu", "swish"] | None = None,
        cu_seqlens_cpu: torch.Tensor | None = None,
        halo_prefix: torch.Tensor | None = None,
    ) -> torch.Tensor:
        _ = cu_seqlens_cpu
        if activation not in (None, "silu", "swish"):
            raise ValueError(f"Unsupported causal_conv1d activation: {activation!r}")
        _, seq_len, channels = x.shape
        kernel_size = weight.shape[-1]
        pad_len = kernel_size - 1
        cu = cu_seqlens.to(x.device)
        acc_dtype = torch.float32 if x.dtype in (torch.bfloat16, torch.float16) else x.dtype

        if halo_prefix is None and cu.shape[0] == 2 and seq_len > 0:
            # 单文档且无 halo 时直接走一次 F.conv1d，与 HF 外部 causal_conv1d 核的卷积归约顺序一致。
            # `cu_seqlens.shape[0] == 2` 是静态张量形状判断：零 `.item()` 主机同步，fullgraph 可编译。
            acc = F.conv1d(
                x.transpose(1, 2).to(acc_dtype),
                weight.to(acc_dtype).unsqueeze(1),
                padding=pad_len,
                groups=channels,
            )[:, :, :seq_len].transpose(1, 2)
        else:
            doc_ids = _doc_ids_from_cu_seqlens(cu, seq_len)
            if halo_prefix is not None:
                if halo_prefix.shape != (1, pad_len, channels):
                    raise ValueError(
                        f"halo_prefix must have shape (1, {pad_len}, {channels}), got {tuple(halo_prefix.shape)}"
                    )
                ext_x = torch.cat([halo_prefix.to(x.dtype), x], dim=1)
                halo_doc = (
                    doc_ids[:1].expand(pad_len)
                    if seq_len > 0
                    else torch.zeros(pad_len, dtype=doc_ids.dtype, device=doc_ids.device)
                )
                ext_doc = torch.cat([halo_doc, doc_ids], dim=0)
            else:
                ext_x = F.pad(x, (0, 0, pad_len, 0))
                ext_doc = F.pad(doc_ids, (pad_len, 0), value=-1)

            acc = torch.zeros((1, seq_len, channels), dtype=acc_dtype, device=x.device)
            ext_acc = ext_x.to(acc_dtype)
            for tap in range(kernel_size):
                # tap=0 对应最旧滞后 K-1，tap=K-1 对应当前 token；BF16/FP16 在 FP32 中累加后一次舍入
                slice_x = ext_acc[:, tap : tap + seq_len, :]
                slice_doc = ext_doc[tap : tap + seq_len]
                same_doc = (slice_doc == doc_ids).view(1, seq_len, 1)
                w_tap = weight[:, tap].to(acc_dtype).view(1, 1, channels)
                acc = acc + torch.where(same_doc, slice_x, torch.zeros_like(slice_x)) * w_tap

        if bias is not None:
            acc = acc + bias.to(acc_dtype).view(1, 1, channels)
        if activation in ("silu", "swish"):
            acc = F.silu(acc)
        return acc.to(x.dtype)


TORCH_CAUSAL_CONV1D = TorchCausalConv1dOp()
