import torch

from ..protocol import MINDSPEED_GMM_EXT as _MINDSPEED_GMM_EXT


def npu_group_gemm(x: torch.Tensor, weights: torch.Tensor, split_sizes: torch.Tensor) -> torch.Tensor:
    Ops = _MINDSPEED_GMM_EXT.require().Ops
    weights = weights.transpose(1, 2)
    return Ops.gmm(x, weights, split_sizes, trans_b=False)
