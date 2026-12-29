# Copyright (c) OpenMMLab. All rights reserved.
"""Thin compatibility shell ``Dense`` over :class:`TransformerBackbone`."""

import torch.nn as nn

from xtuner.v1.model_core.backbone import TransformerBackbone
from xtuner.v1.model_core.types import TransformerConfig
from xtuner.v1.utils import get_device


DEVICE = get_device()


class Dense(TransformerBackbone):
    """Compatibility ``Dense`` subclass backed by ``TransformerBackbone``."""

    config: TransformerConfig
    replica_reduce_dtype = None

    __call__ = nn.Module.__call__
