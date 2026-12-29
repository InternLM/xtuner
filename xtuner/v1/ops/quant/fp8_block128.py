from __future__ import annotations

from collections.abc import Callable, Mapping
from collections.abc import Set as AbstractSet

import torch

from xtuner.v1.ops_core.base import OpBackend, OptionalDep, use_hf_oracle
from xtuner.v1.ops_core.quant import WeightDequantizer


class FP8Block128Dequantizer(OpBackend, WeightDequantizer):
    """Streaming `*_scale_inv` 128x128 FP8 dequantizer: Triton CUDA fast path + pure-Torch CPU/Oracle path."""

    name = "fp8_block128"
    is_non_differentiable_selection = True

    def oracle_op(self) -> FP8Block128Dequantizer:
        return self

    def warmup(self) -> None:
        if not torch.compiler.is_compiling() and _TRITON_EXT.is_available():
            from xtuner.v1.float8.triton_kernels import warmup_triton_kernels

            warmup_triton_kernels()

    def require_available(self, device: str = "cuda") -> None:
        if str(device).split(":", 1)[0] == "cuda":
            self.warmup()

    def companion_keys(self, hf_key: str, present_keys: AbstractSet[str]) -> frozenset[str]:
        scale_key = f"{hf_key}_scale_inv"
        return frozenset({scale_key}) if scale_key in present_keys else frozenset()

    def dequantize(
        self,
        hf_key: str,
        get_tensor: Callable[[str], torch.Tensor | None] | Mapping[str, torch.Tensor],
        *,
        device: torch.device | str = "cpu",
        out_dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        w_raw = _fetch_tensor(hf_key, get_tensor)
        if w_raw is None:
            raise KeyError(hf_key)
        target_device = torch.device(device)
        s_raw = _fetch_tensor(f"{hf_key}_scale_inv", get_tensor)
        if s_raw is None:
            # 无 companion scale 或返回 None 视为非量化权重直接透传
            if out_dtype is None:
                return w_raw.to(device=target_device)
            return w_raw.to(device=target_device, dtype=out_dtype)

        target_dtype = out_dtype or torch.get_default_dtype()
        scale_rows = (w_raw.shape[0] + 127) // 128 if w_raw.ndim == 2 else -1
        scale_cols = (w_raw.shape[1] + 127) // 128 if w_raw.ndim == 2 else -1
        is_block2d = w_raw.ndim == 2 and s_raw.ndim == 2 and tuple(s_raw.shape) == (scale_rows, scale_cols)
        if (
            target_device.type == "cuda"
            and not use_hf_oracle()
            and w_raw.dtype == torch.float8_e4m3fn
            and is_block2d
            and _TRITON_EXT.is_available()
        ):
            # 直接复用现有 FP8 block-128 Triton 反量化核
            from xtuner.v1.float8.triton_kernels import per_block_dequant_gemm

            w_dev = w_raw.to(device=target_device).contiguous()
            s_dev = s_raw.to(device=target_device, dtype=torch.float32).contiguous()
            out = per_block_dequant_gemm(w_dev, s_dev, block_size=128)
            return out.to(out_dtype) if out_dtype is not None else out

        w = w_raw.to(device=target_device).float()
        s = s_raw.to(device=target_device).float()
        if s.ndim == 0:
            return (w * s.reshape(())).to(target_dtype)
        if not is_block2d:
            raise ValueError(
                f"Block-128 scale {tuple(s_raw.shape)} incompatible with weight shape {tuple(w_raw.shape)}"
            )
        expanded = s.repeat_interleave(128, dim=0).repeat_interleave(128, dim=1)[: w.shape[0], : w.shape[1]]
        return (w * expanded).to(target_dtype)


FP8_BLOCK128_DEQUANTIZER = FP8Block128Dequantizer()
_TRITON_EXT = OptionalDep("triton", install_hint="pip install triton")


def _fetch_tensor(
    key: str,
    get_tensor: Callable[[str], torch.Tensor | None] | Mapping[str, torch.Tensor],
) -> torch.Tensor | None:
    if isinstance(get_tensor, Mapping):
        return get_tensor.get(key)
    try:
        return get_tensor(key)
    except KeyError:
        return None
