from typing import Any

from xtuner.v1.model.qwen3 import Qwen3MoE30BA3Config, Qwen3MoE235BA22Config, Qwen3MoEConfig
from xtuner.v1.model_core import MoE, MoEConfig, StackHooks
from xtuner.v1.model_hf import StandardHFWeightAdapter, WeightDequantizer, bind_hf_checkpoint_io

from .text_dense import make_qwen3vl_deepstack_hooks


class Qwen3VLTextMoE(MoE):
    def __init__(
        self,
        config: MoEConfig,
        *,
        hf_weight_adapter: Any = None,
        weight_dequantizer: WeightDequantizer | None = None,
    ) -> None:
        if hf_weight_adapter is None:
            hf_weight_adapter = self._default_hf_weight_adapter(config)
        checkpoint_io = bind_hf_checkpoint_io(self, adapter=hf_weight_adapter, dequantizer=weight_dequantizer)
        super().__init__(config, checkpoint_io=checkpoint_io)

    def _default_hf_weight_adapter(self, config: MoEConfig) -> StandardHFWeightAdapter:
        return StandardHFWeightAdapter(
            prefix="model.language_model.",
            expert_layout="stacked_3d_in_out",
            n_routed_experts=config.n_routed_experts,
            tie_word_embeddings=config.tie_word_embeddings,
        )

    def _build_stack_hooks(self) -> StackHooks[Any, Any, Any]:
        return make_qwen3vl_deepstack_hooks()


class Qwen3VLTextMoEConfig(Qwen3MoEConfig):
    def build(self) -> Qwen3VLTextMoE:  # type: ignore[override]
        return Qwen3VLTextMoE(self)


class Qwen3VLTextMoE30BA3Config(Qwen3MoE30BA3Config):
    def build(self) -> Qwen3VLTextMoE:  # type: ignore[override]
        return Qwen3VLTextMoE(self)


class Qwen3VLTextMoE235BA22Config(Qwen3MoE235BA22Config):
    def build(self) -> Qwen3VLTextMoE:  # type: ignore[override]
        return Qwen3VLTextMoE(self)
