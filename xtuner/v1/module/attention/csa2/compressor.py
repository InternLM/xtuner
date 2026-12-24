# Copyright (c) OpenMMLab. All rights reserved.
"""Main-KV compressor of the DeepSeek-V4.1 CSA² attention."""

from typing import cast

import torch
import torch.nn as nn
from torch.nn import functional as F

from xtuner.v1.module.rms_norm import RMSNorm
from xtuner.v1.utils.dtensor import materialize_full


def linear_as_input(module: nn.Module, values: torch.Tensor) -> torch.Tensor:
    """Apply a bias-free linear layer in the dtype of its input, whatever dtype
    the weight is stored in.

    Args:
        module (nn.Module): Bias-free linear layer holding a ``weight``, an ``nn.Linear`` or the
            linear layer XTuner builds.
        values (torch.Tensor): Inputs of shape ``[..., in_features]``.

    Returns:
        torch.Tensor: Outputs of shape ``[..., out_features]`` in the dtype of ``values``.
    """
    weight = materialize_full(cast(torch.Tensor, getattr(module, "weight")), name="csa2_linear")
    with torch.autocast(device_type=values.device.type, enabled=False):
        return F.linear(values, weight.to(values.dtype))


class CSA2Compressor(nn.Module):
    """Pool ``ratio`` tokens into one main-KV position.

    With ``ratio > 1`` the pooling is a channelwise softmax over each group of tokens. With
    ``ratio == 1`` it is a plain projection. A trailing incomplete group contributes no output.

    Args:
        hidden_size (int): Model hidden size.
        head_dim (int): Width of the main-KV vector.
        ratio (int): Tokens per main-KV position.
        eps (float): RMSNorm epsilon.
    """

    def __init__(self, hidden_size: int, head_dim: int, *, ratio: int, eps: float) -> None:
        super().__init__()
        self.ratio = ratio
        # The pooling weights are reference-sensitive: keep them FP32 whatever the model dtype.
        self.wkv = nn.Linear(hidden_size, head_dim, bias=False, dtype=torch.float32)
        self.norm = RMSNorm(head_dim, eps=eps)
        if ratio > 1:
            self.wgate = nn.Linear(hidden_size, head_dim, bias=False, dtype=torch.float32)
            self.fp32_param_names: tuple[str, ...] = ("wkv.weight", "wgate.weight")
        else:
            self.fp32_param_names = ("wkv.weight",)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Return the complete compression groups, before the rotary embedding.

        Args:
            hidden_states (torch.Tensor): Tensor of shape ``[batch, sequence, hidden_size]``.

        Returns:
            torch.Tensor: Tensor of shape ``[batch, sequence // ratio, head_dim]`` in the input
            dtype.
        """
        if self.ratio == 1:
            return self.norm(linear_as_input(self.wkv, hidden_states))
        length = hidden_states.shape[1] // self.ratio * self.ratio
        tokens = hidden_states[:, :length].float()
        values = linear_as_input(self.wkv, tokens).unflatten(1, (-1, self.ratio))
        scores = linear_as_input(self.wgate, tokens).unflatten(1, (-1, self.ratio))
        pooled = (values * scores.softmax(dim=2)).sum(dim=2).to(hidden_states.dtype)
        return self.norm(pooled)
