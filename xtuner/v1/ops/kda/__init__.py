"""Kimi Delta Attention kernels.

``chunk_kda`` is XTuner's compile-friendly wrap of FLA's chunked KDA kernels, mirroring what
``xtuner/v1/ops/gated_deltanet`` does for GatedDeltaNet. ``XTUNER_HF_IMPL=1`` falls back to FLA's
own entry point, which is the numerical reference but breaks the graph when compiled.
"""

from xtuner.v1.ops.base import use_hf_oracle
from xtuner.v1.ops.fla_compat import install_fla_tilelang_guards

from .backend import (
    FLA_CHUNK_KDA,
    TORCH_CHUNK_KDA,
    ChunkKDAOp,
    FLAChunkKDAOp,
    TorchChunkKDAOp,
    resolve_chunk_kda_op,
    torch_fused_kda_gate,
)


def _hf_impl_enabled() -> bool:
    return use_hf_oracle()


def get_fused_kda_gate_fn():
    if _hf_impl_enabled():
        return torch_fused_kda_gate
    from ._fused_kda_gate import fused_kda_gate as _xtuner_fused_kda_gate

    return _xtuner_fused_kda_gate


def get_chunk_kda_fn():
    install_fla_tilelang_guards()
    if _hf_impl_enabled():
        from fla.ops.kda import chunk_kda as _fla_chunk_kda

        return _fla_chunk_kda
    from ._chunk_kda import chunk_kda as _xtuner_chunk_kda

    return _xtuner_chunk_kda


__all__ = [
    "get_chunk_kda_fn",
    "get_fused_kda_gate_fn",
    "ChunkKDAOp",
    "TorchChunkKDAOp",
    "FLAChunkKDAOp",
    "TORCH_CHUNK_KDA",
    "FLA_CHUNK_KDA",
    "resolve_chunk_kda_op",
    "torch_fused_kda_gate",
]
