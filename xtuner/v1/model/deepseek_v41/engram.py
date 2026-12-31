# Copyright (c) OpenMMLab. All rights reserved.
"""DeepSeek-V4.1 Engram: compressed-token N-gram hashing, adaptive routing
config, and gated memory."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any, ClassVar, Literal, cast

import numpy as np
import torch
import torch.nn as nn
from pydantic import BaseModel, ConfigDict, Field

from xtuner.v1.module.linear import build_linear
from xtuner.v1.utils.compile import maybe_compile
from xtuner.v1.utils.dtensor import materialize_full
from xtuner.v1.utils.init_weight import init_params

from .engram_table import (
    _ROWS_PER_BLOCK,
    ConcreteRoutingPolicy,
    EngramTable,
    LookupPrefetchHandle,
    TableRoutingPolicy,
    shard_row_range,
)


def _normalize_seq(value: Any) -> Any:
    return tuple(value) if isinstance(value, list) else value


class EngramConfig(BaseModel):
    """Engram conditional memory configuration of DeepSeek-V4.1 (Engram v2).

    Retains the authoritative HF ``engram_*`` addressing fields and adds orthogonal v2 routing
    and execution controls (adaptive small/giant table routing, hop coalescing, FP32 duplicate-row
    gradient accumulation, FSDP2 micro-batch unshard caching, AC lookup bypass, and async prefetch).
    """

    model_config = ConfigDict(extra="forbid")

    # 决定 N-gram 哈希寻址的不变字段（DCP 续训必须一致）
    layer_ids: list[int]
    num_embeddings: list[int]
    max_ngram_size: int = 4
    vocab_size: int
    n_heads: int = 8
    head_dim: int = 256
    pad_token_id: int = 2
    compressed_vocab_size: int
    initializer_range: float = 0.02
    tokenizer_path: str | None = None
    token_map: list[int] | None = None

    # 正交拓扑与运行期执行策略字段（允许跨 DCP 续训自由调整）
    routing_policy: TableRoutingPolicy = "auto"
    intra_group_size: int = Field(default=8, ge=1)
    auto_fsdp_max_owner_bytes: int = Field(default=2 * 1024**3, ge=1)
    coalesce_requests: bool = True
    grad_accum_dtype: Literal["fp32", "table"] = "fp32"
    cache_unsharded_across_microbatches: bool = True
    bypass_lookup_on_recompute: bool = True
    prefetch_across_layers: bool = True

    _ADDRESSING_INVARIANT_FIELDS: ClassVar[tuple[str, ...]] = (
        "layer_ids",
        "num_embeddings",
        "max_ngram_size",
        "vocab_size",
        "n_heads",
        "head_dim",
        "pad_token_id",
        "compressed_vocab_size",
    )

    def resolve_policy(
        self,
        *,
        world_size: int,
        table_idx: int = 0,
        param_dtype: torch.dtype = torch.bfloat16,
    ) -> ConcreteRoutingPolicy:
        """Resolve ``routing_policy`` statically for ``world_size`` and table
        ``table_idx``."""
        if world_size <= 1:
            return "replicated"
        if self.routing_policy != "auto":
            if self.routing_policy in ("hierarchical_all2all", "intra_group_fsdp"):
                if not (1 < self.intra_group_size < world_size and world_size % self.intra_group_size == 0):
                    raise ValueError(
                        f"routing_policy={self.routing_policy!r} requires 1 < intra_group_size "
                        f"({self.intra_group_size}) < world_size ({world_size}) dividing world_size evenly"
                    )
            return self.routing_policy

        # 单机/双机、intra_group_size <= 1 或无法整除机内组时优先 1 跳直达，避免二跳代理重排开销或非法分组。
        if (
            self.intra_group_size <= 1
            or world_size <= 16
            or world_size <= self.intra_group_size
            or world_size % self.intra_group_size != 0
        ):
            return "direct_all2all"

        # 大小表物理分水岭：机内 intra_group_size 卡分摊整表时，单卡 unshard 瞬态占 owner_shard_bytes；
        # <= auto_fsdp_max_owner_bytes（小表，如 Qwen 3.2B/9B）走 intra_group_fsdp 用跨机稠密 FSDP 通信，
        # > auto_fsdp_max_owner_bytes（巨表，如 DeepSeek-V4.1 183 GiB）走 hierarchical_all2all 防显存暴涨。
        owner_shard_bytes = math.ceil(
            self.num_embeddings[table_idx] * self.head_dim * param_dtype.itemsize / self.intra_group_size
        )
        if owner_shard_bytes <= self.auto_fsdp_max_owner_bytes:
            return "intra_group_fsdp"
        return "hierarchical_all2all"

    def validate_resume_compatibility(self, saved_engram: Mapping[str, Any]) -> None:
        """Fail fast before DCP load if any Engram hash-addressing invariant
        drifted."""
        current = self.model_dump()
        mismatched: list[str] = []
        for field in self._ADDRESSING_INVARIANT_FIELDS:
            if field in saved_engram and _normalize_seq(saved_engram[field]) != _normalize_seq(current[field]):
                mismatched.append(f"{field}: saved={saved_engram[field]!r} != current={current[field]!r}")
        if mismatched:
            raise ValueError(
                "Incompatible Engram addressing configuration on DCP resume:\n  " + "\n  ".join(mismatched)
            )


def compressed_token_map(tokenizer: Any) -> tuple[tuple[int, ...], int]:
    """Normalize a fast tokenizer's vocabulary into the released compressed
    vocabulary."""
    import tokenizers

    sentinel = "\ue000"
    normalizers = tokenizers.normalizers
    normalizer = normalizers.Sequence(
        [
            normalizers.NFKC(),
            normalizers.NFD(),
            normalizers.StripAccents(),
            normalizers.Lowercase(),
            normalizers.Replace(tokenizers.Regex(r"[ \t\r\n]+"), " "),
            normalizers.Replace(tokenizers.Regex(r"^ $"), sentinel),
            normalizers.Strip(),
            normalizers.Replace(sentinel, " "),
        ]
    )
    backend = tokenizer.backend_tokenizer
    key_to_id: dict[str, int] = {}
    token_map = []
    for token_id in range(len(tokenizer)):
        text = backend.decode([token_id], skip_special_tokens=False)
        if "\ufffd" in text:
            key = backend.id_to_token(token_id)
        else:
            normalized = normalizer.normalize_str(text)
            key = normalized if normalized else text
        if key not in key_to_id:
            key_to_id[key] = len(key_to_id)
        token_map.append(key_to_id[key])
    return tuple(token_map), len(key_to_id)


def load_token_map(config: EngramConfig) -> tuple[tuple[int, ...], int]:
    """Return the compressed token map an Engram configuration describes."""
    if config.token_map is not None:
        return tuple(config.token_map), len(set(config.token_map))
    if config.tokenizer_path is None:
        raise ValueError("DeepSeek-V4.1 Engram needs a tokenizer path or an explicit token_map")
    from transformers import AutoTokenizer, PreTrainedTokenizerFast

    tokenizer = AutoTokenizer.from_pretrained(config.tokenizer_path, trust_remote_code=False, use_fast=True)
    if not isinstance(tokenizer, PreTrainedTokenizerFast):
        raise TypeError("DeepSeek-V4.1 Engram requires the checkpoint's original fast tokenizer")
    return compressed_token_map(tokenizer)


def _next_prime(start: int, seen: set[int]) -> int:
    """Find the first unused prime above ``start``."""
    candidate = start + 1
    while True:
        is_prime = candidate >= 2 and (
            candidate == 2
            or (candidate % 2 != 0 and all(candidate % divisor for divisor in range(3, math.isqrt(candidate) + 1, 2)))
        )
        if is_prime and candidate not in seen:
            return candidate
        candidate += 1


class EngramNgramHash(nn.Module):
    """Hash the N-grams ending at every token into logical rows of each Engram
    table.

    Lookback never crosses a document, image, or padding boundary.
    """

    token_map: torch.Tensor
    primes: torch.Tensor
    offsets: torch.Tensor
    multipliers: torch.Tensor

    def __init__(self, config: EngramConfig, token_map: tuple[int, ...]) -> None:
        super().__init__()
        self.max_ngram_size = config.max_ngram_size
        self.n_heads = config.n_heads
        self.layer_ids = tuple(config.layer_ids)
        if not self.layer_ids or self.max_ngram_size < 2 or self.n_heads < 1 or config.vocab_size < 2:
            raise ValueError(
                "Engram hashing requires enabled layers, n-gram order >= 2, heads >= 1, and bucket size >= 2"
            )
        if len(self.layer_ids) != len(config.num_embeddings) or len(set(self.layer_ids)) != len(self.layer_ids):
            raise ValueError("Engram requires one table row count for each distinct layer ID")
        self._token_map_values = tuple(token_map)
        vocab_size = len(set(token_map))
        if vocab_size != config.compressed_vocab_size:
            raise ValueError(
                "Engram compressed tokenizer vocabulary mismatch: "
                f"got {vocab_size}, expected {config.compressed_vocab_size}; hash multipliers depend on this size"
            )
        if not 0 <= config.pad_token_id < len(self._token_map_values):
            raise ValueError(f"Engram pad token ID {config.pad_token_id} lies outside the tokenizer vocabulary")
        self.pad_id = self._token_map_values[config.pad_token_id]
        primes: list[tuple[int, ...]] = []
        offsets: list[tuple[int, ...]] = []
        multipliers: list[tuple[int, ...]] = []
        seen_primes: set[int] = set()
        multiplier_bound = max(1, (np.iinfo(np.int64).max // vocab_size) // 2)
        for layer_id, num_embeddings in zip(self.layer_ids, config.num_embeddings):
            layer_primes = []
            for _ in range(self.max_ngram_size - 1):
                current = config.vocab_size - 1
                for _ in range(self.n_heads):
                    current = _next_prime(current, seen_primes)
                    seen_primes.add(current)
                    layer_primes.append(current)
            if sum(layer_primes) > num_embeddings:
                raise ValueError(
                    f"Engram layer {layer_id} requires {sum(layer_primes)} rows for its hash buckets, "
                    f"but num_embeddings specifies {num_embeddings}"
                )
            primes.append(tuple(layer_primes))
            offsets.append(tuple(int(value) for value in np.cumsum([0, *layer_primes[:-1]])))
            generator = np.random.default_rng(10007 * layer_id)
            values = generator.integers(0, multiplier_bound, size=(self.max_ngram_size,), dtype=np.int64)
            multipliers.append(tuple(int(value) for value in values * 2 + 1))
        self._prime_values = tuple(primes)
        self._offset_values = tuple(offsets)
        self._multiplier_values = tuple(multipliers)
        self._register_buffers(torch.device("cpu"))

    def _register_buffers(self, device: torch.device) -> None:
        """Register derived integer buffers on ``device`` (non-persistent,
        rebuilt from tokenizer)."""
        values = {
            "token_map": self._token_map_values,
            "primes": self._prime_values,
            "offsets": self._offset_values,
            "multipliers": self._multiplier_values,
        }
        for name, raw in values.items():
            self.register_buffer(name, torch.tensor(raw, dtype=torch.long, device=device), persistent=False)

    def init_weights(self) -> None:
        """Restore derived integer buffers after meta-device
        materialization."""
        self._register_buffers(self.token_map.device)

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        *,
        token_mask: torch.Tensor | None = None,
        sequence_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Hash N-grams of an input sequence or SP halo window into logical
        table row IDs."""
        if input_ids.ndim != 2 or input_ids.dtype not in (torch.int32, torch.int64):
            raise ValueError("Engram input_ids must be an int32/int64 tensor of shape [batch, sequence]")
        if self.token_map.device != input_ids.device:
            self._register_buffers(input_ids.device)
        if token_mask is not None and (token_mask.shape != input_ids.shape or token_mask.dtype != torch.bool):
            raise ValueError("Engram token_mask must be bool with the same [batch, sequence] shape as input_ids")
        safe_ids = torch.where(token_mask, input_ids.long(), 0) if token_mask is not None else input_ids.long()
        compressed = self.token_map[safe_ids]
        if token_mask is not None:
            compressed = torch.where(token_mask, compressed, -1)
        batch, sequence = input_ids.shape
        positions = torch.arange(sequence, device=input_ids.device).expand(batch, sequence)
        if sequence_ids is not None and sequence_ids.shape != input_ids.shape:
            raise ValueError("Engram sequence_ids must have shape [batch, sequence]")
        blocked = torch.zeros_like(positions, dtype=torch.bool)
        tokens = []
        for shift in range(self.max_ngram_size):
            source_positions = positions - shift
            source = compressed.gather(1, source_positions.clamp_min(0))
            blocked = blocked | (source_positions < 0) | (source == -1)
            if sequence_ids is not None:
                source_ids = sequence_ids.gather(1, source_positions.clamp_min(0))
                blocked = blocked | (source_ids != sequence_ids) | (sequence_ids == 0)
            tokens.append(torch.where(blocked, self.pad_id, source))
        products = torch.stack(tokens, dim=-1).unsqueeze(2) * self.multipliers
        rolling, hashes = products[..., 0], []
        for shift in range(1, self.max_ngram_size):
            rolling = torch.bitwise_xor(rolling, products[..., shift])
            head_start = (shift - 1) * self.n_heads
            hashes.append(rolling.unsqueeze(-1) % self.primes[:, head_start : head_start + self.n_heads])
        return torch.cat(hashes, dim=-1) + self.offsets


@maybe_compile
def _engram_gate(
    hidden_states: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    eps: float,
    token_mask: torch.Tensor | None,
) -> torch.Tensor:
    """Inject the normalized, signed-square-root-gated memory value into the
    FP32 streams."""
    hc_mult, hidden_size = q_weight.shape
    key = key.float().unflatten(-1, (hc_mult, hidden_size))
    hidden = hidden_states.float()
    weights = q_weight.float() * k_weight.float()
    rstd = torch.rsqrt(hidden.square().mean(-1) + eps) * torch.rsqrt(key.square().mean(-1) + eps)
    dot = (hidden * weights * key).sum(-1) * rstd * hidden_size**-0.5
    gate = torch.sigmoid(torch.copysign(dot.abs().clamp_min(1e-6).sqrt(), dot))
    if token_mask is not None:
        gate = gate.masked_fill(~token_mask.unsqueeze(-1), 0)
    return (hidden + gate.unsqueeze(-1) * value.float().unsqueeze(-2)).to(hidden_states.dtype)


class DeepseekV41Engram(nn.Module):
    """Engram module of one decoder layer: a table read gated into every residual stream."""

    def __init__(
        self, hidden_size: int, hc_mult: int, *, layer_idx: int, config: EngramConfig, rms_norm_eps: float
    ) -> None:
        super().__init__()
        self.layer_hash_index = config.layer_ids.index(layer_idx)
        self.hidden_size = hidden_size
        self.hc_mult = hc_mult
        self.hash_heads = (config.max_ngram_size - 1) * config.n_heads
        self.eps = rms_norm_eps
        self.embed = EngramTable(
            config.num_embeddings[self.layer_hash_index],
            config.head_dim,
            initializer_range=config.initializer_range,
            coalesce_requests=config.coalesce_requests,
            grad_accum_dtype=config.grad_accum_dtype,
        )
        self.wkv = build_linear(self.hash_heads * config.head_dim, hidden_size * (hc_mult + 1), bias=False)
        self.q_weight = nn.Parameter(torch.empty((hc_mult, hidden_size)))
        self.k_weight = nn.Parameter(torch.empty((hc_mult, hidden_size)))

    def init_weights(self) -> None:
        """Start from unit branch-normalization weights."""
        init_params(self.q_weight, nn.init.ones_)
        init_params(self.k_weight, nn.init.ones_)

    def get_muon_split_sizes(self) -> dict[nn.Parameter, tuple[int, ...]]:
        """Row blocks Muon orthogonalizes independently: one per stream key plus one value."""
        return {cast(nn.Parameter, self.wkv.weight): (self.hidden_size,) * (self.hc_mult + 1)}

    def get_muon_excluded_params(self) -> tuple[nn.Parameter, ...]:
        """Parameters routed to AdamW rather than Muon: the embedding table and two stream gains."""
        return self.embed.weight, self.q_weight, self.k_weight

    def forward(
        self,
        hidden_states: torch.Tensor,
        hash_ids: torch.Tensor,
        *,
        token_mask: torch.Tensor | None = None,
        precomputed_embeddings: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Add the gated memory residual to every stream.

        When ``precomputed_embeddings`` is provided (hoisted outside AC by ``StackHooks``), skips
        ``self.embed(...)`` directly and recomputes only ``wkv`` and ``_engram_gate``.
        """
        if hidden_states.ndim != 4 or hidden_states.shape[-2:] != (self.hc_mult, self.hidden_size):
            raise ValueError("Engram hidden_states must have shape [batch, sequence, hc_mult, hidden_size]")
        if hash_ids.shape != (*hidden_states.shape[:2], self.hash_heads):
            raise ValueError("Engram hash_ids must have shape [batch, sequence, hash_heads] matching hidden_states")
        if precomputed_embeddings is not None:
            expected_shape = (*hidden_states.shape[:2], self.hash_heads, self.embed.embedding_dim)
            if precomputed_embeddings.shape != expected_shape:
                raise ValueError(
                    f"Engram precomputed_embeddings must have shape {expected_shape}, "
                    f"got {tuple(precomputed_embeddings.shape)}"
                )
            embeddings = precomputed_embeddings.to(dtype=hidden_states.dtype).flatten(-2)
        else:
            embeddings = self.embed(hash_ids, dtype=hidden_states.dtype).flatten(-2)
        key, value = self.wkv(embeddings).split((self.hc_mult * self.hidden_size, self.hidden_size), dim=-1)
        q_weight = materialize_full(self.q_weight, name="engram.q_weight")
        k_weight = materialize_full(self.k_weight, name="engram.k_weight")
        return _engram_gate(hidden_states, key, value, q_weight, k_weight, self.eps, token_mask)


__all__ = [
    "ConcreteRoutingPolicy",
    "DeepseekV41Engram",
    "EngramConfig",
    "EngramNgramHash",
    "EngramTable",
    "LookupPrefetchHandle",
    "TableRoutingPolicy",
    "_ROWS_PER_BLOCK",
    "_engram_gate",
    "compressed_token_map",
    "load_token_map",
    "shard_row_range",
]
