from typing import ClassVar

from xtuner.v1.model.intern_s1.projector import InternS1MultiModalProjector

from .config import InternVLProjectorConfig


class InternVLMultiModalProjector(InternS1MultiModalProjector):
    config: InternVLProjectorConfig  # type: ignore[assignment]
    _hf_prefix: ClassVar[str] = "multi_modal_projector."

    def __init__(self, config: InternVLProjectorConfig):
        super().__init__(config)  # type: ignore[arg-type]
