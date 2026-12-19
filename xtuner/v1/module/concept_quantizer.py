"""Compatibility alias for :mod:xtuner.v1.module.concept.quantizer."""

import sys

from xtuner.v1.module.concept import quantizer as _implementation
from xtuner.v1.module.concept.quantizer import ConceptQuantizer as ConceptQuantizer
from xtuner.v1.module.concept.quantizer import QuantizedConcepts as QuantizedConcepts
from xtuner.v1.module.concept.quantizer import _quantize_concept_vectors as _quantize_concept_vectors
from xtuner.v1.module.concept.quantizer import quantize_concepts as quantize_concepts


# Keep both paths identical, including private helpers and monkeypatch targets.
sys.modules[__name__] = _implementation
