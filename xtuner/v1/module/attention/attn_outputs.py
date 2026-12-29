from typing import TypedDict

import torch

from xtuner.v1.module_core.decoder_layer.contract import AttentionOutput


class AttnOutputs(TypedDict, total=False):
    """Legacy dict attention output kept for transition callers; prefer ``AttentionOutput``."""

    projected_output: torch.Tensor
    raw_output: torch.Tensor
    softmax_lse: torch.Tensor | None
    attn_logits: torch.Tensor | None


__all__ = ["AttentionOutput", "AttnOutputs"]
