"""Compatibility alias for
:mod:xtuner.v1.module.concept.ncp_dense_9b.attention."""

import sys

from xtuner.v1.module.concept.ncp_dense_9b import attention as _implementation
from xtuner.v1.module.concept.ncp_dense_9b.attention import NCPDense9BGatedDeltaNet as NCPDense9BGatedDeltaNet
from xtuner.v1.module.concept.ncp_dense_9b.attention import (
    NCPDense9BGatedDeltaNetConfig as NCPDense9BGatedDeltaNetConfig,
)
from xtuner.v1.module.concept.ncp_dense_9b.attention import NCPDense9BMLA as NCPDense9BMLA
from xtuner.v1.module.concept.ncp_dense_9b.attention import NCPDense9BMLAConfig as NCPDense9BMLAConfig
from xtuner.v1.module.concept.ncp_dense_9b.attention import _apply_partial_rope as _apply_partial_rope
from xtuner.v1.module.concept.ncp_dense_9b.attention import _causal_attention as _causal_attention
from xtuner.v1.module.concept.ncp_dense_9b.attention import _cpu_conv_documents as _cpu_conv_documents
from xtuner.v1.module.concept.ncp_dense_9b.attention import _cpu_delta_documents as _cpu_delta_documents
from xtuner.v1.module.concept.ncp_dense_9b.attention import _cpu_delta_rule as _cpu_delta_rule
from xtuner.v1.module.concept.ncp_dense_9b.attention import _delta_rule_cu_seqlens as _delta_rule_cu_seqlens
from xtuner.v1.module.concept.ncp_dense_9b.attention import _fused_zero_rms_norm_gate as _fused_zero_rms_norm_gate
from xtuner.v1.module.concept.ncp_dense_9b.attention import _gdn_beta_all_to_all as _gdn_beta_all_to_all
from xtuner.v1.module.concept.ncp_dense_9b.attention import _gdn_decay_all_to_all as _gdn_decay_all_to_all
from xtuner.v1.module.concept.ncp_dense_9b.attention import _gdn_key_all_to_all as _gdn_key_all_to_all
from xtuner.v1.module.concept.ncp_dense_9b.attention import _gdn_output_all_to_all as _gdn_output_all_to_all
from xtuner.v1.module.concept.ncp_dense_9b.attention import _gdn_query_all_to_all as _gdn_query_all_to_all
from xtuner.v1.module.concept.ncp_dense_9b.attention import _gdn_value_all_to_all as _gdn_value_all_to_all
from xtuner.v1.module.concept.ncp_dense_9b.attention import _mla_key_all_to_all as _mla_key_all_to_all
from xtuner.v1.module.concept.ncp_dense_9b.attention import _mla_output_all_to_all as _mla_output_all_to_all
from xtuner.v1.module.concept.ncp_dense_9b.attention import _mla_query_all_to_all as _mla_query_all_to_all
from xtuner.v1.module.concept.ncp_dense_9b.attention import _mla_value_all_to_all as _mla_value_all_to_all
from xtuner.v1.module.concept.ncp_dense_9b.attention import _production_feature_enabled as _production_feature_enabled


# Keep both paths identical, including private helpers and monkeypatch targets.
sys.modules[__name__] = _implementation
