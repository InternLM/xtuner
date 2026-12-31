import os
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Literal, cast

import torch
from pydantic import Field, computed_field, model_validator
from typing_extensions import Self, override


try:
    from transformers.models.glm_moe_dsa import GlmMoeDsaConfig as HFGlmMoeDsaConfig
except ImportError:
    HFGlmMoeDsaConfig = None  # type: ignore[misc, assignment]

from xtuner.v1.data_proto import SequenceContext
from xtuner.v1.loss import BalancingLossConfig, ZLossConfig
from xtuner.v1.model.core import MoE, MoEConfig, StackHooks
from xtuner.v1.model.hf import (
    CheckpointIO,
    HFWeightAdapter,
    MTPKeyRule,
    StandardHFWeightAdapter,
    WeightDequantizer,
    bind_hf_checkpoint_io,
)
from xtuner.v1.module.decoder_layer import DenseMLPConfig, LayerForwardOutput, MoEFFNConfig
from xtuner.v1.module.mtp import MTPBlock, MTPConfig, MTPLayer
from xtuner.v1.module.mtp.mtp_block import MTPInternalOutput
from xtuner.v1.module.rms_norm import RMSNormConfig
from xtuner.v1.module.rope import RopeParametersConfig
from xtuner.v1.module.router.noaux_router import NoAuxRouterConfig

from .dsa_mla import DSAMLAConfig, Glm52DSACarry
from .dsa_topk_sharing import dsa_topk_source_layer, dsa_topk_source_layers


class Glm52StackHooks(StackHooks[None, Glm52DSACarry, None]):
    """Thread source layers' ``dsa_topk_ids`` to shared layers via
    ``before_layer`` and ``Glm52DSACarry``."""

    def __init__(self, source_layers: Sequence[int], *, dsa_topk_offload: bool | None = None) -> None:
        self.source_layers = tuple(source_layers)
        n = len(self.source_layers)
        self.last_consumers = frozenset(
            i for i, src in enumerate(self.source_layers) if i == n - 1 or self.source_layers[i + 1] != src
        )
        self._dsa_topk_offload_override = dsa_topk_offload
        self._dsa_topk_offload_step: bool | None = None

    def _resolve_dsa_topk_offload(self) -> bool:
        if self._dsa_topk_offload_override is not None:
            return self._dsa_topk_offload_override
        return int(os.getenv("XTUNER_DSA_TOPK_OFFLOAD", "0")) == 1

    @override
    def before_stack(
        self, hidden_states: torch.Tensor, seq_ctx: SequenceContext
    ) -> tuple[torch.Tensor, None, Glm52DSACarry, None]:
        # 每步入口解析一次环境变量（避免 78 层循环逐层 os.getenv），同时兼容步间动态切换。
        self._dsa_topk_offload_step = self._resolve_dsa_topk_offload()
        return hidden_states, None, Glm52DSACarry(), None

    @override
    def after_stack(
        self,
        hidden_states: torch.Tensor,
        static_meta: None,
        carry: Glm52DSACarry | None,
        stack_acc: None = None,
    ) -> torch.Tensor:
        del static_meta, carry, stack_acc
        self._dsa_topk_offload_step = None
        return hidden_states

    @override
    def before_layer(
        self,
        layer_idx: int,
        static_meta: None,
        carry: Glm52DSACarry | None,
        stack_acc: None,
    ) -> Glm52DSACarry | None:
        del static_meta, stack_acc
        # source 层自己跑 indexer；shared 层复用上一棒 carry 中携带的 source topk_ids
        if carry is None or self.source_layers[layer_idx] == layer_idx:
            return None
        return carry

    @override
    def offload_tensors_for_layer(
        self, layer_idx: int, hidden_states: torch.Tensor, carry: Glm52DSACarry | None
    ) -> list[torch.Tensor]:
        # 仅在最后消费层卸载跨层共享的 dsa_topk_ids，避免非末消费者 resize_(0) 释放下游仍读的张量
        offload_enabled = (
            self._dsa_topk_offload_step
            if self._dsa_topk_offload_step is not None
            else self._resolve_dsa_topk_offload()
        )
        if (
            offload_enabled
            and self.source_layers[layer_idx] != layer_idx
            and layer_idx in self.last_consumers
            and carry is not None
            and carry.dsa_topk_ids is not None
        ):
            return [carry.dsa_topk_ids]
        return []

    @override
    def on_layer_end(
        self,
        layer_idx: int,
        hidden_states: torch.Tensor,
        layer_out: LayerForwardOutput,
        static_meta: None,
        carry: Glm52DSACarry | None,
        stack_acc: None,
    ) -> tuple[torch.Tensor, Glm52DSACarry]:
        del layer_idx, static_meta, carry, stack_acc
        raw = layer_out.next_carry
        if isinstance(raw, Glm52DSACarry):
            return hidden_states, raw
        dsa_topk_ids = raw if isinstance(raw, torch.Tensor) else None
        return hidden_states, Glm52DSACarry(dsa_topk_ids=dsa_topk_ids)


class _Glm52MTPLayer(MTPLayer):
    """MTP layer threading ``dsa_topk_ids`` into its ``StandardDecoderLayer``
    via ``carry``."""

    @override
    def forward(
        self,
        hidden_states: torch.Tensor | list[torch.Tensor],
        *,
        future_embeddings: torch.Tensor | list[torch.Tensor],
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | list[tuple[torch.Tensor, torch.Tensor]] | None,
        seq_ctx: SequenceContext | list[SequenceContext],
        dsa_topk_ids: torch.Tensor | list[torch.Tensor] | None = None,
    ) -> Any:
        if isinstance(hidden_states, list):
            assert isinstance(future_embeddings, list)
            projected_list = [
                self._preprocess(hidden_states=h, future_embeddings=e)
                for h, e in zip(hidden_states, future_embeddings, strict=True)
            ]
            outs = self.decoder_layer(
                projected_list,
                position_embeddings=position_embeddings,
                seq_ctx=seq_ctx,
                carry=dsa_topk_ids,
            )
            rrs = [o.router_results for o in outs]
            return {
                "hidden_states": [self.final_layernorm(o.hidden_states) for o in outs],
                "router_logits": [rr["logits"] if rr is not None else None for rr in rrs],
                "router_weights": [rr["router_weights"] if rr is not None else None for rr in rrs],
                "router_topk_ids": [rr["topk_ids"] if rr is not None else None for rr in rrs],
                "dsa_topk_ids": [o.next_carry for o in outs],
            }

        assert isinstance(future_embeddings, torch.Tensor)
        projected = self._preprocess(hidden_states=hidden_states, future_embeddings=future_embeddings)
        layer_out = self.decoder_layer(
            projected,
            position_embeddings=position_embeddings,
            seq_ctx=seq_ctx,
            carry=dsa_topk_ids,
        )
        rr = layer_out.router_results
        return {
            "hidden_states": self.final_layernorm(layer_out.hidden_states),
            "router_logits": rr["logits"] if rr is not None else None,
            "router_weights": rr["router_weights"] if rr is not None else None,
            "router_topk_ids": rr["topk_ids"] if rr is not None else None,
            "dsa_topk_ids": layer_out.next_carry,
        }


class _Glm52MTPBlock(MTPBlock):
    """MTP block carrying each depth's ``dsa_topk_ids`` to the next depth
    (``index_share_for_mtp_iteration``)."""

    @override
    def _call_decoder_layer(
        self,
        layer: MTPLayer,
        hidden_states: torch.Tensor | list[torch.Tensor],
        *,
        previous_layer_results: MTPInternalOutput | None,
        future_embeddings: torch.Tensor | list[torch.Tensor],
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | list[tuple[torch.Tensor, torch.Tensor]] | None,
        seq_ctx: SequenceContext | list[SequenceContext],
    ) -> Any:
        # 从上一深度回执取回 dsa_topk_ids；深度 0 为 None，由 source MTP 层自算 indexer（保持完整 __call__ 触发 FSDP/AC 钩子）
        prev_results = cast(dict[str, Any] | None, previous_layer_results)
        prev_topk = prev_results.get("dsa_topk_ids") if prev_results is not None else None
        return layer(
            hidden_states,
            future_embeddings=future_embeddings,
            position_embeddings=position_embeddings,
            seq_ctx=seq_ctx,
            dsa_topk_ids=prev_topk,
        )


class Glm52MoE(MoE):
    config: "Glm52MoEConfig"
    mtp_layer_cls = _Glm52MTPLayer
    mtp_block_cls = _Glm52MTPBlock

    def __init__(
        self,
        config: "Glm52MoEConfig",
        *,
        hf_weight_adapter: HFWeightAdapter | None = None,
        weight_dequantizer: WeightDequantizer | None = None,
    ) -> None:
        if hf_weight_adapter is None:
            hf_weight_adapter = StandardHFWeightAdapter(
                prefix="model.",
                expert_layout="per_expert_split",
                n_routed_experts=config.n_routed_experts,
                tie_word_embeddings=config.tie_word_embeddings,
                literal_rewrites=(("router.e_score_correction_bias", "e_score_correction_bias"),),
                mtp_rule=MTPKeyRule("append_after_backbone", num_backbone_layers=config.num_hidden_layers),
            )
        checkpoint_io = bind_hf_checkpoint_io(self, adapter=hf_weight_adapter, dequantizer=weight_dequantizer)
        super().__init__(config, checkpoint_io=checkpoint_io)

    @override
    def _build_stack_hooks(self) -> Glm52StackHooks:
        attn_cfg = self.config.attention
        source_layers = dsa_topk_source_layers(
            num_layers=self.config.num_hidden_layers,
            indexer_types=attn_cfg.indexer_types,
            index_skip_topk_offset=attn_cfg.index_skip_topk_offset,
            index_topk_freq=attn_cfg.index_topk_freq,
        )
        return Glm52StackHooks(source_layers)


class Glm52MoEConfig(MoEConfig):
    model_type: str = "glm_moe_dsa"
    vocab_size: int = 154880
    max_position_embeddings: int = 1048576
    pad_token_id: int | None = 154820
    eos_token_id: int = 154820
    hf_eos_token_id: int | list[int] = Field(default_factory=lambda: [154820, 154827, 154829])
    num_hidden_layers: int = 78
    first_k_dense_replace: int = 3
    hidden_size: int = 6144
    norm_cfg: RMSNormConfig = Field(default_factory=lambda: RMSNormConfig(eps=1e-5, type="default"))
    mlp_cfg: DenseMLPConfig = Field(default_factory=lambda: DenseMLPConfig(intermediate_size=12288, hidden_act="silu"))
    moe_ffn_cfg: MoEFFNConfig = Field(
        default_factory=lambda: MoEFFNConfig(
            moe_intermediate_size=2048,
            n_routed_experts=256,
            n_shared_experts=1,
            num_experts_per_tok=8,
            hidden_act="silu",
            hidden_factor=1.0,
            router_config=NoAuxRouterConfig(
                n_group=1,
                topk_group=1,
                scoring_func="sigmoid",
                norm_topk_prob=True,
                router_scaling_factor=2.5,
            ),
        )
    )
    rope_parameters_cfg: RopeParametersConfig = Field(
        default_factory=lambda: RopeParametersConfig(rope_theta=8000000.0)
    )
    attention: DSAMLAConfig = DSAMLAConfig(
        kv_lora_rank=512,
        q_lora_rank=2048,
        qk_nope_head_dim=192,
        qk_rope_head_dim=64,
        v_head_dim=256,
        head_dim=64,
        num_attention_heads=64,
        qkv_bias=False,
        o_bias=False,
        index_topk=2048,
        index_head_dim=128,
        index_n_heads=32,
        index_topk_freq=4,
        index_skip_topk_offset=3,
        indexer_rope_interleave=True,
    )
    hf_head_dim: int = 192
    qk_head_dim: int = 256
    tie_word_embeddings: bool = False
    balancing_loss_cfg: BalancingLossConfig | None = None
    z_loss_cfg: ZLossConfig | None = None
    mlp_layer_types: list[Literal["dense", "sparse"]] | None = None
    index_share_for_mtp_iteration: bool = True
    num_nextn_predict_layers: int | None = 1
    mtp_config: MTPConfig | None = None

    @computed_field
    def num_key_value_heads(self) -> int:
        return self.attention.num_attention_heads

    @model_validator(mode="after")
    def _normalize_physical_mtp_indexer_types_on_init(self) -> Self:
        resolved = self._resolve_physical_mtp_indexer_types()
        if resolved is not None and resolved != self.attention.indexer_types:
            # 构造期通过新 attention 副本补齐物理 MTP indexer_types，避免原地篡改共享默认 DSAMLAConfig。
            self.attention = self.attention.model_copy(update={"indexer_types": resolved})
        return self

    def build(self) -> Glm52MoE:
        resolved = self._resolve_physical_mtp_indexer_types()
        if resolved is not None and resolved != self.attention.indexer_types:
            # 调用方在 Config 构造后才修改 mtp_config/indexer_types 时，仅对内部副本归一化，绝不原地篡改入参 Config。
            effective = self.model_copy(
                update={"attention": self.attention.model_copy(update={"indexer_types": resolved})}
            )
            return Glm52MoE(effective)
        return Glm52MoE(self)

    def _resolve_physical_mtp_indexer_types(self) -> list[Literal["full", "shared"]] | None:
        if self.mtp_config is None:
            return None

        indexer_types: list[Literal["full", "shared"]]
        if self.attention.indexer_types is None:
            indexer_types = [
                "full"
                if dsa_topk_source_layer(
                    layer_idx=layer_idx,
                    indexer_types=None,
                    index_skip_topk_offset=self.attention.index_skip_topk_offset,
                    index_topk_freq=self.attention.index_topk_freq,
                )
                == layer_idx
                else "shared"
                for layer_idx in range(self.num_hidden_layers)
            ]
        else:
            indexer_types = cast(list[Literal["full", "shared"]], list(self.attention.indexer_types))

        num_physical_mtp_layers = 1 if self.mtp_config.share_weights else self.mtp_config.num_layers
        expected_mtp_types: list[Literal["full", "shared"]] = cast(
            list[Literal["full", "shared"]], ["full"] + ["shared"] * (num_physical_mtp_layers - 1)
        )
        if len(indexer_types) == self.num_hidden_layers:
            indexer_types.extend(expected_mtp_types)
        elif (
            len(indexer_types) != self.num_hidden_layers + num_physical_mtp_layers
            or indexer_types[self.num_hidden_layers :] != expected_mtp_types
        ):
            raise ValueError(
                "GLM-5.2 physical MTP indexer_types must start with 'full' and share that indexer in any "
                f"remaining physical MTP layers; got {indexer_types[self.num_hidden_layers :]}."
            )

        # HF lists only the main stack. XTuner also builds the checkpoint-backed
        # physical MTP decoder, so attention construction needs its effective type.
        return indexer_types

    def patch_hf_config_for_export(self, raw_cfg: dict[str, Any], report: Any) -> None:
        """Set ``num_nextn_predict_layers`` from the exported MTP layer
        keys."""
        target = raw_cfg.get("text_config", raw_cfg)
        if not isinstance(target, dict):
            return
        weight_map = getattr(report, "weight_map", {})
        has_draft = any(
            (match := re.search(r"(?:^|\.)layers\.(\d+)\.", key)) is not None
            and int(match.group(1)) >= self.num_hidden_layers
            for key in weight_map
        )
        if has_draft:
            num_layers = (
                self.mtp_config.num_layers if self.mtp_config is not None else (self.num_nextn_predict_layers or 1)
            )
        else:
            num_layers = 0
        target["num_nextn_predict_layers"] = num_layers

    @classmethod
    def from_hf(cls, hf_path: str | Path | Mapping[str, Any], *, source_dir: Path | None = None) -> Self:
        raw, _ = CheckpointIO.load_raw_hf_config_with_dir(hf_path)
        rope_parameters_cfg = RopeParametersConfig.from_hf_config(
            SimpleNamespace(
                rope_parameters=raw.get("rope_parameters"),
                rope_scaling=raw.get("rope_scaling"),
                rope_theta=raw.get("rope_theta"),
            )
        )
        num_nextn_predict_layers = raw.get("num_nextn_predict_layers")
        index_share_raw = raw.get("index_share_for_mtp_iteration")
        index_share_for_mtp_iteration = True if index_share_raw is None else bool(index_share_raw)
        if num_nextn_predict_layers and not index_share_for_mtp_iteration:
            raise ValueError("GLM-5.2 MTP requires index_share_for_mtp_iteration=True.")
        eos_token_id = raw["eos_token_id"]
        indexer_types = raw.get("indexer_types")

        config = cls(  # type: ignore[call-arg]
            vocab_size=raw["vocab_size"],
            max_position_embeddings=raw["max_position_embeddings"],
            pad_token_id=raw.get("pad_token_id"),
            eos_token_id=cast(Any, eos_token_id[0] if isinstance(eos_token_id, list) else eos_token_id),
            hf_eos_token_id=cast(Any, eos_token_id),
            num_hidden_layers=raw["num_hidden_layers"],
            first_k_dense_replace=raw.get("first_k_dense_replace", 0),
            hidden_size=raw["hidden_size"],
            intermediate_size=raw["intermediate_size"],
            rms_norm_eps=raw["rms_norm_eps"],
            model_type=raw.get("model_type", "glm_moe_dsa"),
            rope_parameters_cfg=cast(RopeParametersConfig, rope_parameters_cfg),
            hidden_act=raw.get("hidden_act", "silu"),
            attention=DSAMLAConfig(
                kv_lora_rank=raw["kv_lora_rank"],
                q_lora_rank=raw["q_lora_rank"],
                qk_nope_head_dim=raw["qk_nope_head_dim"],
                qk_rope_head_dim=raw["qk_rope_head_dim"],
                v_head_dim=raw["v_head_dim"],
                head_dim=raw["qk_rope_head_dim"],
                num_attention_heads=raw["num_attention_heads"],
                qkv_bias=bool(raw.get("attention_bias", False)),
                o_bias=bool(raw.get("attention_bias", False)),
                dropout=raw.get("attention_dropout", 0.0),
                index_topk=raw["index_topk"],
                index_head_dim=raw["index_head_dim"],
                index_n_heads=raw["index_n_heads"],
                index_topk_freq=cast(int, raw.get("index_topk_freq", 1)),
                index_skip_topk_offset=cast(int, raw.get("index_skip_topk_offset", 0)),
                indexer_rope_interleave=cast(bool, raw.get("indexer_rope_interleave", True)),
                indexer_types=list(indexer_types) if indexer_types is not None else None,
            ),
            hf_head_dim=raw["head_dim"],
            qk_head_dim=raw["qk_head_dim"],
            tie_word_embeddings=bool(raw.get("tie_word_embeddings", False)),
            n_routed_experts=raw["n_routed_experts"],
            n_shared_experts=raw["n_shared_experts"],
            num_experts_per_tok=raw["num_experts_per_tok"],
            hidden_factor=1.0,
            moe_intermediate_size=raw["moe_intermediate_size"],
            router=NoAuxRouterConfig(
                n_group=raw["n_group"],
                topk_group=raw["topk_group"],
                scoring_func=raw.get("scoring_func") or "sigmoid",
                norm_topk_prob=bool(raw["norm_topk_prob"]),
                router_scaling_factor=raw["routed_scaling_factor"],
            ),
            balancing_loss_cfg=None,
            mlp_layer_types=cast(Any, raw.get("mlp_layer_types")),
            index_share_for_mtp_iteration=index_share_for_mtp_iteration,
            num_nextn_predict_layers=num_nextn_predict_layers,
            mtp_config=MTPConfig(
                num_layers=num_nextn_predict_layers,
                share_weights=True,
            )
            if num_nextn_predict_layers
            else None,
        )
        return config

    @property
    def hf_config(self) -> HFGlmMoeDsaConfig:
        """HuggingFace configuration."""
        assert isinstance(self.router, NoAuxRouterConfig), "Only support saving NoAuxRouter to HF GLM-5.2 format."
        attention = self.attention
        # The unified XTuner config covers every RoPE variant. Export only values
        # that differ from its defaults, plus the two keys required by HF.
        rope_parameters = self.rope_parameters_cfg.model_dump(exclude_none=True, exclude_defaults=True)
        rope_parameters.update(
            rope_theta=self.rope_parameters_cfg.rope_theta,
            rope_type=self.rope_parameters_cfg.rope_type,
        )

        return HFGlmMoeDsaConfig(  # type: ignore[call-arg]
            architectures=["GlmMoeDsaForCausalLM"],
            vocab_size=self.vocab_size,
            max_position_embeddings=self.max_position_embeddings,
            pad_token_id=self.pad_token_id,
            eos_token_id=self.hf_eos_token_id,
            num_hidden_layers=self.num_hidden_layers,
            first_k_dense_replace=self.first_k_dense_replace,
            moe_layer_freq=1,
            mlp_layer_types=cast(Any, self.mlp_layer_types),
            hidden_size=self.hidden_size,
            intermediate_size=self.intermediate_size,
            moe_intermediate_size=self.moe_intermediate_size,
            rms_norm_eps=self.rms_norm_eps,
            rope_parameters=rope_parameters,
            rope_interleave=True,
            hidden_act=self.hidden_act,
            num_attention_heads=attention.num_attention_heads,
            num_key_value_heads=attention.num_attention_heads,
            # Transformers 5.14 normalizes this to qk_rope_head_dim in
            # GlmMoeDsaConfig.__post_init__; keep that upstream behavior.
            head_dim=self.hf_head_dim,
            kv_lora_rank=cast(int, attention.kv_lora_rank),
            q_lora_rank=cast(int, attention.q_lora_rank),
            qk_nope_head_dim=attention.qk_nope_head_dim,
            qk_rope_head_dim=attention.qk_rope_head_dim,
            qk_head_dim=self.qk_head_dim,
            v_head_dim=attention.v_head_dim,
            attention_bias=attention.qkv_bias or attention.o_bias,
            attention_dropout=attention.dropout,
            n_routed_experts=self.n_routed_experts,
            n_shared_experts=self.n_shared_experts,
            num_experts_per_tok=self.num_experts_per_tok,
            n_group=self.router.n_group,
            topk_group=self.router.topk_group,
            scoring_func=self.router.scoring_func,
            norm_topk_prob=self.router.norm_topk_prob,
            routed_scaling_factor=self.router.router_scaling_factor,
            # vLLM 0.26 only registers gate.e_score_correction_bias for
            # noaux_tc. Omitting this field makes loading that checkpoint fail.
            topk_method="noaux_tc",
            tie_word_embeddings=self.tie_word_embeddings,
            ep_size=1,
            pretraining_tp=1,
            index_topk=attention.index_topk,
            index_head_dim=attention.index_head_dim,
            index_n_heads=attention.index_n_heads,
            index_topk_freq=attention.index_topk_freq,
            index_topk_pattern=None,
            index_skip_topk_offset=attention.index_skip_topk_offset,
            index_share_for_mtp_iteration=self.index_share_for_mtp_iteration,
            indexer_rope_interleave=attention.indexer_rope_interleave,
            indexer_types=(
                attention.indexer_types[: self.num_hidden_layers] if attention.indexer_types is not None else None
            ),
            num_nextn_predict_layers=self.num_nextn_predict_layers,
            dtype=torch.bfloat16,
        )
