# Copyright (c) OpenMMLab. All rights reserved.
"""Self-contained residual connectors (ADR-0002).

Each connector is a real ``nn.Module`` mounted on a layer's residual slot that owns its own
parameters, ``norm_eps``, ``init_weights()`` and ``fp32_param_names`` (resolved recursively by
``PrecisionPolicy`` with zero ``attach_params`` injection), exposing a uniform 1-arg ``pre(x)``
and 2-arg ``post(delta, state)`` interface.
"""

from typing import Any

import torch
import torch.nn as nn


class ResidualConnector(nn.Module):
    """Base class of self-contained residual connectors."""

    fp32_param_names: tuple[str, ...] = ()

    def pre(self, x: torch.Tensor) -> tuple[torch.Tensor, Any]:
        """Reduce residual input ``x`` into sub-block input and opaque
        ``state``.

        Args:
            x (torch.Tensor): Residual stream or single-stream hidden states.

        Returns:
            tuple[torch.Tensor, Any]: ``(sub_block_input, state)``.
        """
        raise NotImplementedError

    def post(self, delta: torch.Tensor, state: Any) -> torch.Tensor:
        """Combine sub-block output ``delta`` with the residual ``state`` from
        ``pre``.

        Args:
            delta (torch.Tensor): Sub-block output.
            state (Any): State returned by ``pre``.

        Returns:
            torch.Tensor: Updated residual tensor.
        """
        raise NotImplementedError

    def init_weights(self) -> None:
        """Initialize locally owned parameters on materialized tensors."""

    def default_compile_targets(self) -> dict[Any, Any]:
        """Compile targets contributed by this residual connector to
        ``default_compile_cfg``."""
        return {}


class PlainResidual(ResidualConnector):
    """Standard pre-norm residual ``out = residual + delta`` (no
    parameters)."""

    def __init__(self) -> None:
        super().__init__()
        self.fp32_param_names = ()

    def pre(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return x, x

    def post(self, delta: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        return state + delta
