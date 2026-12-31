from __future__ import annotations

import torch
import torch.nn.functional as F

from xtuner.v1.ops.base import use_hf_oracle

from .protocol import RMSNormOp


class TorchRMSNormOp(RMSNormOp):
    """Standard Llama RMSNorm preserving 2D `F.rms_norm` fold and mixed-dtype
    `out_dtype`."""

    name = "torch"

    def __init__(self, *, cast_before_affine: bool = False) -> None:
        # 仅部分 HF 模型（如 GLM-5.3 text）先 cast 归一化结果再乘 weight；默认单次 cast 对齐 majority HF/kernel。
        self.cast_before_affine = cast_before_affine

    def oracle_op(self) -> TorchRMSNormOp:
        return self

    def __call__(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        eps: float = 1e-6,
        *,
        out_dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        target_dtype = out_dtype or x.dtype
        if self.cast_before_affine and x.dtype in (torch.bfloat16, torch.float16):
            # 显式构造 cast_before_affine=True（挂在 RMSNorm._oracle_op）始终按先 cast 再乘 weight 计算；
            # 生产路径走 self.rms_norm_op（cast_before_affine=False），不进本分支。
            xf = x.float()
            normed = xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps)
            return (weight * normed.to(x.dtype)).to(target_dtype)
        if use_hf_oracle():
            # Oracle 模式：所有浮点 dtype 统一显式 FP32 归一化并在出口单次舍入，消除 CUDA F.rms_norm 归约树差异。
            xf = x.float()
            normed = xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps)
            return (weight.float() * normed).to(target_dtype)
        # 生产 Torch 快路径：2D 折叠保证 Inductor 权重梯度走连续两段归约（避免 3D dW 慢 14 倍）。
        flat_x = x.reshape(-1, *weight.shape)
        if flat_x.dtype != weight.dtype:
            normed = F.rms_norm(flat_x.float(), weight.shape, weight.float(), eps).view_as(x)
            return normed.to(target_dtype)
        normed = F.rms_norm(flat_x, weight.shape, weight, eps).view_as(x)
        return normed.to(target_dtype) if target_dtype != normed.dtype else normed


class ZeroCenteredRMSNormOp(RMSNormOp):
    """Zero-centered `(1 + w)` RMSNorm preserving FP32 multiplication and
    single cast order."""

    name = "zero_centered"

    def oracle_op(self) -> ZeroCenteredRMSNormOp:
        # 自决 Oracle：zero-centered 语义不能被标准 TorchRMSNormOp 覆盖
        return self

    def __call__(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        eps: float = 1e-6,
        *,
        out_dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        target_dtype = out_dtype or x.dtype
        xf = x.float()
        normed = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
        return (normed * (1.0 + weight.float())).to(target_dtype)


TORCH_RMS_NORM = TorchRMSNormOp()
ZERO_CENTERED_RMS_NORM = ZeroCenteredRMSNormOp()
