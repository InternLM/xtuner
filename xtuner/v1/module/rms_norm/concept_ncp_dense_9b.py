"""Compatibility alias for :mod:xtuner.v1.module.concept.ncp_dense_9b.norm."""

import sys

from xtuner.v1.module.concept.ncp_dense_9b import norm as _implementation
from xtuner.v1.module.concept.ncp_dense_9b.norm import GatedDeltaNetInputRMSNorm as GatedDeltaNetInputRMSNorm
from xtuner.v1.module.concept.ncp_dense_9b.norm import MuddRMSNorm as MuddRMSNorm
from xtuner.v1.module.concept.ncp_dense_9b.norm import ZeroCenteredRMSNorm as ZeroCenteredRMSNorm
from xtuner.v1.module.concept.ncp_dense_9b.norm import _low_precision_rms_weight as _low_precision_rms_weight
from xtuner.v1.module.concept.ncp_dense_9b.norm import (
    _low_precision_rms_weight_backward as _low_precision_rms_weight_backward,
)
from xtuner.v1.module.concept.ncp_dense_9b.norm import _low_precision_rms_weight_fake as _low_precision_rms_weight_fake
from xtuner.v1.module.concept.ncp_dense_9b.norm import eager_zero_rms_norm as eager_zero_rms_norm
from xtuner.v1.module.concept.ncp_dense_9b.norm import effective_weight as effective_weight
from xtuner.v1.module.concept.ncp_dense_9b.norm import env_on as env_on
from xtuner.v1.module.concept.ncp_dense_9b.norm import mudd_rms_norm as mudd_rms_norm
from xtuner.v1.module.concept.ncp_dense_9b.norm import zero_rms_norm as zero_rms_norm


# Keep both paths identical, including private helpers and monkeypatch targets.
sys.modules[__name__] = _implementation
