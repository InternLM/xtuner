# Copyright (c) OpenMMLab. All rights reserved.
"""Configs of the DeepSeek-V4.1 vision tower, aligner and vision-language model.

The release has no transformers implementation, so the fields are read from the checkpoint's
``config.json`` directly and keep the names of its ``vision_config``. The sizing fields of the same
section (``max_image_tokens``, ``min_pixels``, ``max_wh_ratio``) belong to the data pipeline, which
reads them its own way.
"""

from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal

from pydantic import ConfigDict, Field, model_validator
from typing_extensions import Self

from xtuner.v1.model.core import XTunerBaseModelConfig
from xtuner.v1.model.core.compose import BaseComposeConfig
from xtuner.v1.model.hf import CheckpointIO

from .text import DeepseekV41Config


class DeepseekV41VisionConfig(XTunerBaseModelConfig):
    """The DeepSeek-ViT of a DeepSeek-V4.1 checkpoint.

    Args:
        num_hidden_layers (int): Blocks of the tower.
        hidden_size (int): Width of the tower.
        num_attention_heads (int): Attention heads; ``hidden_size`` is split evenly among them.
        intermediate_size (int): Width of the SwiGLU MLP of a block.
        patch_size (int): Edge of one patch, in pixels.
        rope_theta (float): Base of the 2D rotary embedding.
        rms_norm_eps (float): Epsilon of the RMSNorms.
        attn_impl (str): Attention implementation of the blocks. ``sdpa`` runs PyTorch attention
            separately on each unpadded image with the original bidirectional context.
        fully_shard (bool): Shard the tower with FSDP in ``fully_shard``. Off, the FSDP unit of a
            parent model that shards itself takes the tower's parameters over and casts them to the
            compute dtype; the tower's RMSNorms are declared fp32 and refuse to run in training then.
        shard_images_over_sequence_parallel (bool): Under sequence parallelism every rank of a group
            encodes a share of the images of a row and the ranks exchange what they made; off, every
            rank encodes all the images of the row.
    """

    model_config = ConfigDict(title="DeepSeek-V4.1 vision config for xtuner", extra="forbid")

    num_hidden_layers: int = Field(default=32, ge=1)
    hidden_size: int = Field(default=1024, gt=0)
    num_attention_heads: int = Field(default=16, gt=0)
    intermediate_size: int = Field(default=2816, gt=0)
    patch_size: int = Field(default=14, gt=0)
    rope_theta: float = Field(default=10000.0, gt=0)
    rms_norm_eps: float = 1e-6
    attn_impl: Literal["flash_attention", "flex_attention", "eager_attention", "sdpa"] = "flash_attention"
    fully_shard: bool = True
    shard_images_over_sequence_parallel: bool = True

    @model_validator(mode="after")
    def _check_dimensions(self) -> Self:
        # The rotary embedding pairs the first half of a head dimension with the second half, two
        # entries at a time.
        head_dim, remainder = divmod(self.hidden_size, self.num_attention_heads)
        if remainder or head_dim % 4:
            raise ValueError(
                "DeepSeek-V4.1 vision hidden_size must be a multiple of num_attention_heads that leaves a "
                f"head dimension divisible by 4, got hidden_size={self.hidden_size} and "
                f"num_attention_heads={self.num_attention_heads}"
            )
        return self

    @property
    def head_dim(self) -> int:
        """int: Width of one attention head."""
        return self.hidden_size // self.num_attention_heads

    @property
    def rope_dim(self) -> int:
        """int: Entries of the rotary embedding per head: half of the head dimension."""
        return self.head_dim // 2

    def build(self):
        from .vision import DeepseekV41VisionModel

        return DeepseekV41VisionModel(self)

    @property
    def hf_config(self):
        return None

    @classmethod
    def from_hf(
        cls,
        hf_path: str | Path | Mapping[str, Any],
        *,
        source_dir: Path | None = None,
    ) -> Self:
        """Read the vision config from the ``config.json`` of a DeepSeek-V4.1
        checkpoint.
        """
        config, _ = _load_checkpoint_config(hf_path, source_dir=source_dir)
        vision = config["vision_config"]
        return cls(
            num_hidden_layers=vision["num_hidden_layers"],
            hidden_size=vision["hidden_size"],
            num_attention_heads=vision["num_attention_heads"],
            intermediate_size=vision["intermediate_size"],
            patch_size=vision["patch_size"],
            rope_theta=vision["rope_theta"],
            # Checkpoints before the field appeared run with the class's default.
            rms_norm_eps=vision.get("rms_norm_eps", 1e-6),
        )


class DeepseekV41AlignerConfig(XTunerBaseModelConfig):
    """The aligner of a DeepSeek-V4.1 checkpoint.

    The aligner merges the patches of the vision tower into tokens of the width of the text backbone
    and carries the learned embeddings of the delimiters of an image span.

    Args:
        vision_hidden_size (int): Width of the vision tower whose patches the aligner reads.
        downsample_ratio (int): Edge of the patch square the aligner merges into one token.
        out_hidden_size (int): Width of the text backbone.
        fully_shard (bool): Shard the aligner with FSDP in ``fully_shard``.
    """

    model_config = ConfigDict(title="DeepSeek-V4.1 aligner config for xtuner", extra="forbid")

    vision_hidden_size: int = 1024
    downsample_ratio: int = Field(default=3, ge=1)
    out_hidden_size: int = 5120
    fully_shard: bool = True

    def build(self):
        from .aligner import DeepseekV41Aligner

        return DeepseekV41Aligner(self)

    @property
    def hf_config(self):
        return None

    @classmethod
    def from_hf(
        cls,
        hf_path: str | Path | Mapping[str, Any],
        *,
        source_dir: Path | None = None,
    ) -> Self:
        """Read the aligner config from the ``config.json`` of a DeepSeek-V4.1
        checkpoint.
        """
        config, _ = _load_checkpoint_config(hf_path, source_dir=source_dir)
        return cls(
            vision_hidden_size=config["vision_config"]["hidden_size"],
            downsample_ratio=config["vision_config"]["downsample_ratio"],
            out_hidden_size=config["text_config"]["hidden_size"],
        )


def _with_vision_router(text_config: DeepseekV41Config) -> DeepseekV41Config:
    """Return ``text_config`` with the image-token router bias enabled (``router.vision_bias=True``)."""
    router = text_config.router
    if getattr(router, "vision_bias", False):
        return text_config
    updated = text_config.model_copy(deep=False)
    # router 是 MoEConfig 的委托属性，赋值经 setter 写回 moe_ffn_cfg.router_config。
    updated.router = router.model_copy(update={"vision_bias": True})
    return updated


class DeepseekV41BaseConfig(BaseComposeConfig):
    """DeepSeek-V4.1-Flash with its vision tower, aligner and text backbone.

    Args:
        vision_config (DeepseekV41VisionConfig): The vision tower.
        projector_config (DeepseekV41AlignerConfig): The aligner, which also carries the learned
            embeddings of the delimiters of an image span.
        text_config (DeepseekV41Config): The text backbone. ``build`` enables its
            ``router.vision_bias``, so that the backbone routes image-span tokens with the image bias
            and excludes image spans from Engram; the row's native ``-1..3`` span markers (``TEXT=-1``
            on text and padding, ``0..3`` inside image spans) travel in ``extras["v41_image_markers"]``
            and ``mm_token_type_ids`` carries ``ModalityId`` values (``0`` on text and padding, ``1`` on image spans).
        freeze_vision (bool): Leave the vision tower out of training.
        freeze_projector (bool): Leave the aligner out of training.
        freeze_language (bool): Leave the text backbone out of training.
        image_token_id (int): Token every position of an image span carries.
    """

    model_config = ConfigDict(title="DeepSeek-V4.1 VL config for xtuner", extra="forbid")

    vision_config: DeepseekV41VisionConfig = DeepseekV41VisionConfig()
    projector_config: DeepseekV41AlignerConfig = DeepseekV41AlignerConfig()
    text_config: DeepseekV41Config = _with_vision_router(DeepseekV41Config())
    image_token_id: int = 129264

    @model_validator(mode="after")
    def _propagate_disable_compile_cfg(self) -> Self:
        # 顶层 VL 关闭编译（False）或传字典未指定语言塔编译项时，向浅拷贝透传 False，不改调用方原 text_config。
        if self.compile_cfg is False or (isinstance(self.compile_cfg, dict) and self.text_config.compile_cfg is None):
            self.text_config = self.text_config.model_copy(update={"compile_cfg": False})
        return self

    def build(self):
        from .modeling import DeepseekV41ForConditionalGeneration

        config = self.model_copy(update={"text_config": _with_vision_router(self.text_config)})
        return DeepseekV41ForConditionalGeneration(config)

    @classmethod
    def from_hf(
        cls,
        hf_path: str | Path | Mapping[str, Any],
        *,
        source_dir: Path | None = None,
        enable_mtp: bool = False,
    ) -> Self:
        """Read the ``config.json`` of a DeepSeek-V4.1 checkpoint.

        Args:
            hf_path (str | Path | Mapping[str, Any]): Directory, config file, JSON text or mapping.
            source_dir (Path | None): Persistent checkpoint directory for Engram tokenizer lookup.
            enable_mtp (bool): Load the parallel DSpark drafter together with the text backbone.

        Returns:
            Self: The config of the checkpoint's vision tower, aligner and text backbone.
        """
        raw, resolved_dir = _load_checkpoint_config(hf_path, source_dir=source_dir)
        if source_dir is None:
            source_dir = resolved_dir
        return cls(
            vision_config=DeepseekV41VisionConfig.from_hf(raw, source_dir=source_dir),
            projector_config=DeepseekV41AlignerConfig.from_hf(raw, source_dir=source_dir),
            text_config=_with_vision_router(
                DeepseekV41Config.from_hf(raw, source_dir=source_dir, enable_mtp=enable_mtp)
            ),
            image_token_id=raw.get("image_token_id", 129264),
        )

    def patch_hf_config_for_export(self, raw_cfg: dict[str, Any], report: Any) -> None:
        """Delegate text MTP config alignment to the nested text config."""
        text_cfg = raw_cfg.get("text_config")
        if isinstance(text_cfg, dict):
            self.text_config.patch_hf_config_for_export(text_cfg, report)

    @property
    def hf_config(self):
        return None


def _load_checkpoint_config(
    hf_path: str | Path | Mapping[str, Any],
    *,
    source_dir: Path | None = None,
) -> tuple[dict[str, Any], Path | None]:
    raw, resolved_dir = CheckpointIO.load_raw_hf_config_with_dir(hf_path)
    if source_dir is not None:
        resolved_dir = source_dir
    if raw.get("model_type") != "deepseek_v41":
        raise ValueError(f"Not a DeepSeek-V4.1 checkpoint: model_type={raw.get('model_type')!r}")
    return raw, resolved_dir
