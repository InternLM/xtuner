import os

import torch

from .protocol import RMSNormProtocol


def native_rms_norm(x: torch.Tensor, weight: torch.Tensor, epsilon: float) -> torch.Tensor:
    from torch.nn import functional as F

    # Flatten the leading dims: for a [1, S, H] input Inductor lowers the weight gradient to one program per hidden
    # column walking all S rows with an H stride (13.4 ms vs 0.93 ms at [1, 65536, 6144]), while a 2D input gets a
    # coalesced split reduction.
    return F.rms_norm(x.reshape(-1, *weight.shape), weight.shape, weight, epsilon).view_as(x)


def npu_rms_norm(x: torch.Tensor, weight: torch.Tensor, epsilon: float) -> torch.Tensor:
    import torch_npu

    return torch_npu.npu_rms_norm(x, weight, epsilon=epsilon)[0]


def _triton_rms_norm(x: torch.Tensor, weight: torch.Tensor, epsilon: float) -> torch.Tensor:
    from .gpu import rms_norm_fn

    return rms_norm_fn(x, weight, bias=None, eps=epsilon)


def _triton_zero_centered_rms_norm(x: torch.Tensor, weight: torch.Tensor, epsilon: float) -> torch.Tensor:
    from .gpu import rms_norm_fn

    return rms_norm_fn(x, weight, bias=None, eps=epsilon, zero_centered_weight=True)


def native_zero_centered_rms_norm(x: torch.Tensor, weight: torch.Tensor, epsilon: float) -> torch.Tensor:
    def _norm(x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + epsilon)

    output = _norm(x.float())
    # Llama does x.to(float16) * w whilst Qwen3_5Moe is (x * w).to(float16)
    # See https://github.com/huggingface/transformers/pull/29402
    output = output * (1.0 + weight.float())
    return output.type_as(x)


def _use_triton_norm(device: str) -> bool:
    # XTUNER_HF_IMPL forces the native torch path so the result matches HF bitwise.
    # TODO: control triton rmsnorm by model config rather than env var
    return (
        device == "cuda"
        and os.getenv("XTUNER_USE_NATIVE_RMSNORM", "1") == "0"
        and os.getenv("XTUNER_HF_IMPL") != "true"
    )


def get_rms_norm_fn() -> RMSNormProtocol:
    from xtuner.v1.utils import get_device

    device = get_device()
    if device in ["cpu", "cuda"]:
        if _use_triton_norm(device):
            return _triton_rms_norm
        else:
            return native_rms_norm
    elif device == "npu":
        return npu_rms_norm
    else:
        raise NotImplementedError(f"RMSNorm is not implemented on {device}")


def get_zero_centered_rms_norm_fn() -> RMSNormProtocol:
    from xtuner.v1.utils import get_device

    device = get_device()
    if device in ["cpu", "cuda"]:
        # The Triton kernel follows LMDeploy's inference RMSNorm, so the Qwen3.5 forward matches inference
        # bitwise; the native torch path keeps HF's rounding instead.
        if _use_triton_norm(device):
            return _triton_zero_centered_rms_norm
        else:
            return native_zero_centered_rms_norm
    elif device == "npu":

        def _not_implemented(*args, **kwargs):
            raise NotImplementedError("Zero-centered RMSNorm is not implemented on NPU")

        return _not_implemented
    else:
        raise NotImplementedError(f"RMSNorm is not implemented on {device}")


rms_norm = get_rms_norm_fn()
zero_centered_rms_norm = get_zero_centered_rms_norm_fn()
