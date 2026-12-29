# Copyright (c) OpenMMLab. All rights reserved.
"""Main-KV compressor of the DeepSeek-V4.1 CSA² attention."""

from typing import cast

import torch
import torch.nn as nn
from torch.nn import functional as F

from xtuner.v1.module_core.rms_norm import RMSNorm
from xtuner.v1.ops_core.base import OpBackendConfig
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

    def __init__(
        self,
        hidden_size: int,
        head_dim: int,
        *,
        ratio: int,
        eps: float,
        op_cfg: OpBackendConfig | None = None,
    ) -> None:
        super().__init__()
        self.ratio = ratio
        # The pooling weights are reference-sensitive: keep them FP32 whatever the model dtype.
        self.wkv = nn.Linear(hidden_size, head_dim, bias=False, dtype=torch.float32)
        self.norm = RMSNorm(head_dim, eps=eps, op_cfg=op_cfg)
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
        length = hidden_states.shape[1] // self.ratio * self.ratio
        values, scores = self.project(hidden_states[:, :length])
        return self.pool(values, scores, length=length, dtype=hidden_states.dtype)

    def project(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Project every token on its main-KV value and, above a ratio of one,
        on its gate.

        The projections are per token, so under sequence parallelism a rank runs them on its own
        stretch of the row and the stretches are gathered before the pooling.

        Args:
            hidden_states (torch.Tensor): Tensor of shape ``[batch, sequence, hidden_size]``.

        Returns:
            tuple[torch.Tensor, torch.Tensor | None]: Values of shape ``[batch, sequence, head_dim]``
            and gate scores of the same shape, or ``None`` with a ratio of one. Above a ratio of one
            both are FP32, as the pooling is.
        """
        if self.ratio == 1:
            return linear_as_input(self.wkv, hidden_states), None
        tokens = hidden_states.float()
        return linear_as_input(self.wkv, tokens), linear_as_input(self.wgate, tokens)

    def pool(
        self, values: torch.Tensor, scores: torch.Tensor | None, *, length: int, dtype: torch.dtype
    ) -> torch.Tensor:
        """Pool the projected tokens of a row into its complete compression
        groups.

        Args:
            values (torch.Tensor): Per-token values of shape ``[batch, row_length, head_dim]``.
            scores (torch.Tensor | None): Per-token gate scores of the same shape, or ``None``
                with a ratio of one.
            length (int): Number of tokens of the row that lie in complete groups.
            dtype (torch.dtype): Dtype of the result.

        Returns:
            torch.Tensor: Tensor of shape ``[batch, length // ratio, head_dim]`` in ``dtype``.
        """
        values = values[:, :length]
        if scores is None:
            return self.norm(values)
        values = values.unflatten(1, (-1, self.ratio))
        scores = scores[:, :length].unflatten(1, (-1, self.ratio))
        pooled = (values * scores.softmax(dim=2)).sum(dim=2).to(dtype)
        return self.norm(pooled)
