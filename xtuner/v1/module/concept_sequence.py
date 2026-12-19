"""Compatibility alias for :mod:xtuner.v1.module.concept.sequence."""

import sys

from xtuner.v1.module.concept import sequence as _implementation
from xtuner.v1.module.concept.sequence import ConceptChunkMerger as ConceptChunkMerger
from xtuner.v1.module.concept.sequence import _local_parameter as _local_parameter
from xtuner.v1.module.concept.sequence import _shift_chunks_by_one as _shift_chunks_by_one
from xtuner.v1.module.concept.sequence import build_concept_context as build_concept_context
from xtuner.v1.module.concept.sequence import concept_valid_mask as concept_valid_mask
from xtuner.v1.module.concept.sequence import document_lengths as document_lengths
from xtuner.v1.module.concept.sequence import expand_concepts as expand_concepts
from xtuner.v1.module.concept.sequence import merge_chunks as merge_chunks
from xtuner.v1.module.concept.sequence import next_concept_mse as next_concept_mse
from xtuner.v1.module.concept.sequence import padded_document_lengths as padded_document_lengths
from xtuner.v1.module.concept.sequence import shift_concepts_left as shift_concepts_left
from xtuner.v1.module.concept.sequence import successor_mask as successor_mask
from xtuner.v1.module.concept.sequence import token_valid_mask as token_valid_mask
from xtuner.v1.module.concept.sequence import validate_concept_documents as validate_concept_documents


# Keep both paths identical, including private helpers and monkeypatch targets.
sys.modules[__name__] = _implementation
