# Copyright (c) OpenMMLab. All rights reserved.
"""GLM-5.3-Flash vision configs, see doc/xtuner_glm5p3flash_design.md F2
§5.1/§3.7.4.

Field names/defaults are checked against the real checkpoint's ``vision_config`` (transformers
5.17.0, `zai-org/GLM-5.3-Flash`), not copied from the design doc's placeholder table:

- the checkpoint field is ``num_heads``, not ``num_attention_heads`` (HF aliases the latter via
  ``attribute_map``; XTuner has no such alias mechanism, so the field here is named to match the
  checkpoint directly);
- the checkpoint has no ``rope_parameters`` key at all -- HF's ``AutoConfig`` fills the default
  ``{"rope_theta": 10000.0, "rope_type": "axial"}`` when absent, so that's the default here too
  (declaring it required would block construction from the real config.json);
- the checkpoint field is ``out_hidden_size``, not ``text_hidden_size``.
"""

from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from pydantic import ConfigDict
from typing_extensions import Self

from xtuner.v1.model.core import XTunerBaseModelConfig
from xtuner.v1.model.core.compose import BaseComposeConfig
from xtuner.v1.model.hf import CheckpointIO

from .text import Glm53TextMoEConfig


if TYPE_CHECKING:
    from .modeling import Glm53ForConditionalGeneration
    from .projector import Glm53Projector
    from .vision import Glm53VisionModel


class Glm53VisionConfig(XTunerBaseModelConfig):
    model_config = ConfigDict(title="GLM-5.3-Flash vision config for xtuner", extra="forbid")

    in_channels: int = 3
    depth: int = 24
    hidden_size: int = 1024
    num_heads: int = 16
    intermediate_size: int = 4096
    patch_size: int = 14
    temporal_patch_size: int = 2
    spatial_merge_size: int = 2
    rms_norm_eps: float = 1e-5
    hidden_act: str = "silu"
    swiglu_limit: float = 10.0
    rope_parameters: dict = {"rope_theta": 10000.0, "rope_type": "axial"}
    attention_bias: bool = True
    attention_dropout: float = 0.0
    attn_impl: Literal["flash_attention", "flex_attention", "eager_attention"] = "flash_attention"
    fully_shard: bool = True

    def build(self) -> "Glm53VisionModel":
        from .vision import Glm53VisionModel

        return Glm53VisionModel(self)

    @property
    def hf_config(self):
        return None


class Glm53ProjectorConfig(XTunerBaseModelConfig):
    model_config = ConfigDict(title="GLM-5.3-Flash projector config for xtuner", extra="forbid")

    vision_hidden_size: int = 1024
    out_hidden_size: int = 4096
    spatial_merge_size: int = 2
    projection_intermediate_size: int = 10240
    hidden_act: str = "silu"
    swiglu_limit: float = 10.0
    fully_shard: bool = True

    def build(self) -> "Glm53Projector":
        from .projector import Glm53Projector

        return Glm53Projector(self)

    @property
    def hf_config(self):
        return None


class Glm53BaseConfig(BaseComposeConfig):
    """GLM-5.3-Flash compose config, see doc/xtuner_glm5p3flash_design.md F6.

    ``image_token_id``/``video_start_token_id``/``video_end_token_id`` are kept only for
    reference/debugging; the splice itself uses the global ``mm_token_type_ids`` (produced by
    ``Glm53VLTokenizeFunction`` via the real HF processor's own ``create_mm_token_type_ids``, see
    F1.b) to separate image (1) from video (2) positions, never
    ``input_ids == video_token_id`` -- that token never appears in the expanded sequence.
    """

    model_config = ConfigDict(title="GLM-5.3-Flash compose config for xtuner", extra="forbid")
    vision_config: Glm53VisionConfig = Glm53VisionConfig()
    projector_config: Glm53ProjectorConfig = Glm53ProjectorConfig()
    text_config: Glm53TextMoEConfig = Glm53TextMoEConfig()

    image_token_id: int = 154854
    video_token_id: int = 154855
    video_start_token_id: int = 154832
    video_end_token_id: int = 154833
    only_llm_forward: bool = False

    def build(self) -> "Glm53ForConditionalGeneration":
        from .modeling import Glm53ForConditionalGeneration

        return Glm53ForConditionalGeneration(self)

    @classmethod
    def from_hf(cls, hf_path: str | Path | Mapping[str, Any], *, source_dir: Path | None = None) -> Self:
        """Build the VL compose config from a published GLM-5.3-Flash
        checkpoint.

        The checkpoint carries one ``vision_config`` that covers both XTuner modules, because
        XTuner splits HF's single ``Glm5NextVisionModel`` into ``vision_tower`` +
        ``multi_modal_projector`` (§5.2); the fields are therefore read once and fanned out to
        both configs. ``rope_parameters`` is deliberately left at its default -- the published
        ``config.json`` has no such key and HF's ``AutoConfig`` fills the same default (§3.7.4).
        """
        raw, _ = CheckpointIO.load_raw_hf_config_with_dir(hf_path)
        vision = raw["vision_config"]
        return cls(
            vision_config=Glm53VisionConfig(
                in_channels=vision.get("in_channels", 3),
                depth=vision["depth"],
                hidden_size=vision["hidden_size"],
                num_heads=vision.get("num_heads", vision.get("num_attention_heads", 16)),
                intermediate_size=vision["intermediate_size"],
                patch_size=vision.get("patch_size", 14),
                temporal_patch_size=vision.get("temporal_patch_size", 2),
                spatial_merge_size=vision.get("spatial_merge_size", 2),
                rms_norm_eps=vision.get("rms_norm_eps", 1e-5),
                hidden_act=vision.get("hidden_act", "silu"),
                swiglu_limit=vision.get("swiglu_limit", 10.0),
                attention_bias=bool(vision.get("attention_bias", True)),
                attention_dropout=vision.get("attention_dropout", 0.0),
            ),
            projector_config=Glm53ProjectorConfig(
                vision_hidden_size=vision["hidden_size"],
                out_hidden_size=vision["out_hidden_size"],
                spatial_merge_size=vision.get("spatial_merge_size", 2),
                projection_intermediate_size=vision["projection_intermediate_size"],
                hidden_act=vision.get("hidden_act", "silu"),
                swiglu_limit=vision.get("swiglu_limit", 10.0),
            ),
            text_config=Glm53TextMoEConfig.from_hf(raw, source_dir=source_dir),
            image_token_id=raw.get("image_token_id", 154854),
            video_token_id=raw.get("video_token_id", 154855),
            video_start_token_id=raw.get("video_start_token_id", 154832),
            video_end_token_id=raw.get("video_end_token_id", 154833),
        )

    def patch_hf_config_for_export(self, raw_cfg: dict[str, Any], report: Any) -> None:
        """Delegate text MTP config alignment to the nested text config."""
        text_cfg = raw_cfg.get("text_config")
        if isinstance(text_cfg, dict):
            self.text_config.patch_hf_config_for_export(text_cfg, report)

    @property
    def hf_config(self):
        from xtuner.v1.utils import log_rank0

        log_rank0.warning(
            f"{type(self)} does not support conversion to HuggingFace config format. Only the "
            "original HuggingFace config will be retained in the saved HuggingFace format checkpoint."
        )
        return None
