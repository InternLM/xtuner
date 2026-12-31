from typing import Any

import torch

from xtuner.v1.data_proto import DeepStackExtra, SequenceContext
from xtuner.v1.model.core import (
    Dense,
    StackHooks,
    TransformerConfig,
)
from xtuner.v1.model.hf import (
    StandardHFWeightAdapter,
    WeightDequantizer,
    bind_hf_checkpoint_io,
)
from xtuner.v1.model.qwen3 import Qwen3Dense2BConfig, Qwen3Dense4BConfig, Qwen3Dense8BConfig, Qwen3DenseConfig
from xtuner.v1.module.decoder_layer import LayerForwardOutput


class Qwen3VLDeepStackHooks(StackHooks[DeepStackExtra, None, None]):
    """Inject DeepStack visual embeddings after the corresponding text decoder
    layers."""

    def before_stack(
        self, hidden_states: torch.Tensor, seq_ctx: SequenceContext
    ) -> tuple[torch.Tensor, DeepStackExtra | None, None, None]:
        deepstack = seq_ctx.get_extra("deepstack", DeepStackExtra)
        return hidden_states, deepstack, None, None

    def on_layer_end(
        self,
        layer_idx: int,
        hidden_states: torch.Tensor,
        layer_out: LayerForwardOutput,
        static_meta: DeepStackExtra | None,
        carry: None,
        stack_acc: None,
    ) -> tuple[torch.Tensor, None]:
        del carry, stack_acc
        if static_meta is not None and layer_idx in range(len(static_meta.visual_embeds)):
            visual_embeds = static_meta.visual_embeds[layer_idx].to(hidden_states.device, hidden_states.dtype)
            if visual_embeds.shape == hidden_states.shape:
                # SP > 1 路径已在 compose 阶段通过零同步 splice_sharded_visual_features 对齐为本 rank 等形残差，直接相加。
                hidden_states = hidden_states + visual_embeds
            else:
                visual_pos_masks = static_meta.visual_pos_masks.to(hidden_states.device)
                hidden_states = hidden_states.clone()
                hidden_states[visual_pos_masks, :] = hidden_states[visual_pos_masks, :] + visual_embeds
        return hidden_states, layer_out.next_carry


def make_qwen3vl_deepstack_hooks() -> Qwen3VLDeepStackHooks:
    return Qwen3VLDeepStackHooks()


class Qwen3VLTextDense(Dense):
    def __init__(
        self,
        config: TransformerConfig,
        *,
        hf_weight_adapter: Any = None,
        weight_dequantizer: WeightDequantizer | None = None,
    ) -> None:
        if hf_weight_adapter is None:
            hf_weight_adapter = self._default_hf_weight_adapter(config)
        checkpoint_io = bind_hf_checkpoint_io(self, adapter=hf_weight_adapter, dequantizer=weight_dequantizer)
        super().__init__(config, checkpoint_io=checkpoint_io)

    def _default_hf_weight_adapter(self, config: TransformerConfig) -> StandardHFWeightAdapter:
        return StandardHFWeightAdapter(
            prefix="model.language_model.",
            tie_word_embeddings=config.tie_word_embeddings,
        )

    def _build_stack_hooks(self) -> StackHooks[Any, Any, Any]:
        return Qwen3VLDeepStackHooks()


class Qwen3VLTextDenseConfig(Qwen3DenseConfig):
    def build(self) -> Qwen3VLTextDense:  # type: ignore[override]
        return Qwen3VLTextDense(self)


class Qwen3VLTextDense2BConfig(Qwen3Dense2BConfig):
    def build(self) -> Qwen3VLTextDense:  # type: ignore[override]
        return Qwen3VLTextDense(self)


class Qwen3VLTextDense4BConfig(Qwen3Dense4BConfig):
    def build(self) -> Qwen3VLTextDense:  # type: ignore[override]
        return Qwen3VLTextDense(self)


class Qwen3VLTextDense8BConfig(Qwen3Dense8BConfig):
    def build(self) -> Qwen3VLTextDense:  # type: ignore[override]
        return Qwen3VLTextDense(self)
