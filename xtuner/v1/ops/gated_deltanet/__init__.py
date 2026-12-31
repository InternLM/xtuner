"""GatedDeltaNet op-level dispatchers.

`XTUNER_HF_IMPL` controls which implementations XTuner's `GatedDeltaNet` module uses,
mirroring how `xtuner/v1/ops/attn_imp.py::get_attn_impl_fn` and the rms_norm selector
switch between fast / fused paths and HF-exact paths. Under `XTUNER_HF_IMPL=true`:

* `chunk_gated_delta_rule` is the canonical `fla.ops.gated_delta_rule.chunk_gated_delta_rule`
  (same callable HF's `Qwen3_5GatedDeltaNet` uses), bypassing XTuner's
  `torch.library.custom_op` wrap.
* Causal convolution is supplied by the unified L1 `CausalConv1dOp` resolver in
  `xtuner.v1.ops.causal_conv1d` (including `XTUNER_HF_IMPL=true` oracle selection).
* The gated RMSNorm module follows HF's explicit cast and multiplication order so bf16
  forward and backward comparisons use the same rounding points.

These switches are only meant for the bitwise-parity tests. Production / training stays on the
XTuner path (compile-friendly custom_op wraps).
"""

from xtuner.v1.ops.base import use_hf_oracle
from xtuner.v1.ops.fla_compat import install_fla_tilelang_guards

from .backend import (
    FLA_CHUNK_GATED_DELTA_RULE,
    TORCH_CHUNK_GATED_DELTA_RULE,
    ChunkGatedDeltaRuleOp,
    FLAChunkGatedDeltaRuleOp,
    TorchChunkGatedDeltaRuleOp,
    resolve_chunk_gated_delta_rule_op,
)


def _hf_impl_enabled() -> bool:
    return use_hf_oracle()


def get_chunk_gated_delta_rule_fn():
    install_fla_tilelang_guards()
    if _hf_impl_enabled():
        from fla.ops.gated_delta_rule import chunk_gated_delta_rule as _hf_chunk_gated_delta_rule

        return _hf_chunk_gated_delta_rule
    from ._chunk_gated_delta_rule import chunk_gated_delta_rule as _xtuner_chunk_gated_delta_rule

    return _xtuner_chunk_gated_delta_rule


__all__ = [
    "get_chunk_gated_delta_rule_fn",
    "ChunkGatedDeltaRuleOp",
    "TorchChunkGatedDeltaRuleOp",
    "FLAChunkGatedDeltaRuleOp",
    "TORCH_CHUNK_GATED_DELTA_RULE",
    "FLA_CHUNK_GATED_DELTA_RULE",
    "resolve_chunk_gated_delta_rule_op",
]
