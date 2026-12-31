"""Pure-PyTorch RoPE contracts for Rank-3 ``module/rope/protocol.py`` (no
HuggingFace imports)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import torch
import torch.nn as nn
from pydantic import BaseModel, ConfigDict


class BaseRotaryEmbedding(nn.Module, ABC):
    """Rank-3 contract for rotary position embedding modules."""

    @abstractmethod
    def forward(self, x: torch.Tensor, position_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]: ...


class DefaultRotaryEmbedding(BaseRotaryEmbedding):
    """Standard pure-PyTorch RoPE (inv_freq / cos / sin) without any
    HuggingFace import."""

    inv_freq: torch.Tensor

    def __init__(
        self,
        config: Any,
        device: torch.device | str | None = None,
        *,
        rope_theta: float = 10000.0,
        partial_rotary_factor: float = 1.0,
    ) -> None:
        super().__init__()
        self.config = config
        self.max_seq_len_cached = getattr(config, "max_position_embeddings", None)
        self.original_max_seq_len = self.max_seq_len_cached
        self.rope_type = "default"
        self.rope_theta = rope_theta
        self.partial_rotary_factor = partial_rotary_factor
        head_dim = getattr(config, "head_dim", None)
        if head_dim is None:
            num_attention_heads = getattr(config, "num_attention_heads", None)
            hidden_size = getattr(config, "hidden_size", None)
            if not num_attention_heads or hidden_size is None:
                raise ValueError("RoPE config requires head_dim or both hidden_size and num_attention_heads")
            head_dim = hidden_size // num_attention_heads
        dim = int(head_dim * partial_rotary_factor)
        if dim <= 0 or dim % 2:
            raise ValueError(f"RoPE dimension must be a positive even integer, got {dim}")
        inv_freq = 1.0 / (rope_theta ** (torch.arange(0, dim, 2, dtype=torch.int64).float() / dim))
        if device is not None:
            inv_freq = inv_freq.to(device)
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    @torch.no_grad()
    def forward(self, x: torch.Tensor, position_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        inv_freq_expanded = self.inv_freq[None, :, None].float().expand(position_ids.shape[0], -1, 1)
        position_ids_expanded = position_ids[:, None, :].float()
        device_type = x.device.type
        device_type = device_type if isinstance(device_type, str) and device_type != "mps" else "cpu"
        with torch.autocast(device_type=device_type, enabled=False):
            freqs = (inv_freq_expanded.float().to(x.device) @ position_ids_expanded).transpose(1, 2)
            emb = torch.cat((freqs, freqs), dim=-1)
            cos = emb.cos()
            sin = emb.sin()
        return cos.to(dtype=x.dtype), sin.to(dtype=x.dtype)


class RoPEConfig(BaseModel, ABC):
    """Pydantic config contract for rotary embedding builders."""

    model_config = ConfigDict(extra="forbid")

    @abstractmethod
    def build(self, config: Any) -> BaseRotaryEmbedding: ...


class DefaultRoPEConfig(RoPEConfig):
    """Default pure-PyTorch RoPE config usable without HuggingFace."""

    rope_theta: float = 10000.0
    partial_rotary_factor: float = 1.0

    def build(self, config: Any) -> BaseRotaryEmbedding:
        return DefaultRotaryEmbedding(
            config,
            rope_theta=self.rope_theta,
            partial_rotary_factor=self.partial_rotary_factor,
        )
