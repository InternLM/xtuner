"""Configuration for Multi-Token Prediction (MTP)."""

from typing import Annotated, Any, Callable, Literal, Sequence

from cyclopts import Parameter
from pydantic import ConfigDict
from torch import nn

from xtuner.v1.float8.config import Float8Config
from xtuner.v1.module_core.decoder_layer.draft_head import DraftHead, DraftHeadConfig
from xtuner.v1.ops_core.base import OpBackendConfig


class MTPConfig(DraftHeadConfig):
    """Configuration for Multi-Token Prediction (MTP).

    MTP extends the prediction scope to multiple future tokens at each position,
    creating denser training signals and potentially improving data efficiency.

    This config only contains training-related hyperparameters. The actual
    construction of MTP layers (including choosing Dense vs MoE decoder layers)
    is handled by the model (Dense/MoE) which knows how to create the appropriate
    decoder layers.

    Args:
        num_layers (int): Number of MTP layers (prediction depths). Each layer
            predicts tokens at increasing future positions (i+1, i+2, ..., i+D).
        share_weights (bool): Whether to share the weights of the MTP layers.
            If True, the weights of the MTP layers are shared across all layers.
            Default: False.
        frozen (bool): Whether to retain MTP parameters for export and rollout weight updates without
            training them or executing the MTP training forward pass. Default: False.
        detach_mtp_lm_head_weight (bool): Whether to detach the LM head weight.
            This is used in RL training. Default is False.
        detach_mtp_inputs (bool): Whether to detach the input embeddings and hidden states.
            This is used in RL training. Default is False.
        loss_scaling_factor (float): Scaling factor for MTP loss. Per-depth CE is
            averaged across depths; e2e TV is already normalized by the configured
            speculative horizon. The selected objective is multiplied by this
            factor. Default: 0.1.
        loss_type (str): MTP training objective. ``"ce"`` preserves the existing
            per-depth cross-entropy objective. ``"e2e_tv"`` directly optimizes the
            expected multi-step rejection-sampling acceptance length. Default: ``"ce"``.
        tv_loss_chunk_size (int): Number of token positions processed together when
            computing the exact full-vocabulary TV overlap. Default: 128.
        use_local_future_embeddings (bool): Gather supplied embeddings once, then
            materialize only the local SP slice for each prediction depth. All depths
            reuse the unshifted sequence metadata; future tokens are passed explicitly
            via ``future_embeddings``. Token-ID-only inputs keep the rolling path.
            Default: True. Set False to restore the full-sequence rolling path.

    Example:
        >>> # In model config
        >>> config = TransformerConfig(
        ...     ...,
        ...     mtp_config=MTPConfig(
        ...         num_layers=2,
        ...         share_weights=True,
        ...         loss_scaling_factor=0.1,
        ...     ),
        ... )
    """

    model_config = ConfigDict(extra="forbid")

    num_layers: Annotated[int, Parameter(group="model")]
    share_weights: Annotated[bool, Parameter(group="model")] = False
    frozen: Annotated[bool, Parameter(group="model")] = False
    detach_mtp_lm_head_weight: Annotated[bool, Parameter(group="model")] = False
    detach_mtp_inputs: Annotated[bool, Parameter(group="model")] = False
    loss_scaling_factor: Annotated[float, Parameter(group="model")] = 0.1
    loss_type: Annotated[Literal["ce", "e2e_tv"], Parameter(group="model")] = "ce"
    tv_loss_chunk_size: Annotated[int, Parameter(group="model")] = 128
    use_local_future_embeddings: Annotated[bool, Parameter(group="model")] = True

    def validate_with_backbone(self, backbone_cfg: Any) -> None:
        """Validate generic Dense MTP constraints against the owning backbone config."""
        # Rank 4 module/ 不导入 Rank 5 model_core；按 MoEConfig 标志字段判定 Dense 与 MoE
        is_moe = getattr(backbone_cfg, "moe_ffn_cfg", None) is not None
        if not is_moe:
            if not self.frozen:
                raise ValueError("Dense MTP requires frozen=True")
            if self.num_layers < 1:
                raise ValueError("Dense MTP requires a positive num_layers")

    def build(
        self,
        config: Any = None,
        *,
        build_decoder_layer: Callable[[int], nn.Module] | None = None,
        mtp_layers: Sequence[nn.Module] | None = None,
        hidden_size: int | None = None,
        rms_norm_eps: float | None = None,
        rms_norm_type: Literal["default", "zero_centered"] | None = None,
        float8_cfg: Float8Config | None = None,
        mtp_layer_cls: type[nn.Module] | None = None,
        mtp_block_cls: type[nn.Module] | None = None,
        op_cfg: OpBackendConfig | None = None,
        **kwargs: Any,
    ) -> DraftHead:
        """Build an MTP block over decoder layers supplied by the backbone.

        The backbone owns decoder-layer construction (model overrides, layer type, MoE flag), so this
        config only assembles the physical MTP layers and mounts them on ``mtp_block_cls``. ``mtp_layer_cls``
        and ``mtp_block_cls`` keep model-specific overrides (e.g. GLM-5.2 DSA top-k sharing) intact.
        """
        from .mtp_block import MTPBlock
        from .mtp_layer import MTPLayer

        layer_cls = MTPLayer if mtp_layer_cls is None else mtp_layer_cls
        block_cls = MTPBlock if mtp_block_cls is None else mtp_block_cls
        resolved_hidden_size = hidden_size if hidden_size is not None else getattr(config, "hidden_size", None)
        resolved_rms_norm_eps = rms_norm_eps if rms_norm_eps is not None else getattr(config, "rms_norm_eps", 1e-6)
        resolved_rms_norm_type = (
            rms_norm_type if rms_norm_type is not None else getattr(config, "rms_norm_type", "default")
        )
        resolved_float8_cfg = float8_cfg if float8_cfg is not None else getattr(config, "float8_cfg", None)
        resolved_op_cfg = op_cfg if op_cfg is not None else getattr(config, "op_cfg", None)
        if resolved_hidden_size is None:
            raise ValueError("MTPConfig.build requires hidden_size or a config with hidden_size")

        resolved_layers: list[nn.Module] | None = list(mtp_layers) if mtp_layers is not None else None
        decoder_layers = kwargs.pop("decoder_layers", None)
        if resolved_layers is None and decoder_layers is not None:
            resolved_layers = [
                layer_cls(
                    hidden_size=resolved_hidden_size,
                    rms_norm_eps=resolved_rms_norm_eps,
                    rms_norm_type=resolved_rms_norm_type,
                    decoder_layer=decoder_layer,
                    float8_cfg=resolved_float8_cfg,
                    op_cfg=resolved_op_cfg,
                )
                for decoder_layer in decoder_layers
            ]
        if resolved_layers is None:
            if build_decoder_layer is None:
                for alias in ("decoder_layer_builder", "layer_builder", "build_layer", "decoder_layer_factory"):
                    candidate = kwargs.get(alias)
                    if candidate is not None:
                        build_decoder_layer = candidate
                        break
            if build_decoder_layer is None:
                raise ValueError("MTPConfig.build requires build_decoder_layer or prebuilt mtp_layers")
            num_physical_layers = 1 if self.share_weights else self.num_layers
            resolved_layers = [
                layer_cls(
                    hidden_size=resolved_hidden_size,
                    rms_norm_eps=resolved_rms_norm_eps,
                    rms_norm_type=resolved_rms_norm_type,
                    decoder_layer=build_decoder_layer(i),
                    float8_cfg=resolved_float8_cfg,
                    op_cfg=resolved_op_cfg,
                )
                for i in range(num_physical_layers)
            ]
        return block_cls(mtp_config=self, mtp_layers=resolved_layers)  # type: ignore[return-value]
