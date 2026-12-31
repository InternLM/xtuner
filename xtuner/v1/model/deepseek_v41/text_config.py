# Copyright (c) OpenMMLab. All rights reserved.
"""Configuration and released Flash schedules of the DeepSeek-V4.1-Flash text
backbone."""

from __future__ import annotations

import re
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

from typing_extensions import Self, override

from xtuner.v1.loss import BalancingLossConfig
from xtuner.v1.model.core import MoEConfig
from xtuner.v1.model.hf import CheckpointIO
from xtuner.v1.module.decoder_layer.dense_mlp import DenseMLPConfig
from xtuner.v1.module.decoder_layer.moe_components import MoEActFnConfig
from xtuner.v1.module.decoder_layer.moe_ffn import MoEFFNConfig
from xtuner.v1.module.mtp import MTPConfig
from xtuner.v1.module.residual import SinglePassHCConfig
from xtuner.v1.module.rms_norm import RMSNormConfig

from .csa2.config import DEFAULT_ROPE_SCALING, CSA2Config
from .dspark import DeepseekV41MTPConfig
from .engram import EngramConfig
from .router import DeepseekV41NoAuxRouterConfig


if TYPE_CHECKING:
    from .text import DeepseekV41


# Attention schedule of the released Flash configuration. The last three zeros are the DSpark
# draft layers, not backbone layers.
FLASH_ATTENTION: dict = {
    "num_attention_heads": 64,
    "head_dim": 512,
    "qk_rope_head_dim": 64,
    "q_lora_rank": 1280,
    "o_lora_rank": 1024,
    "o_groups": 8,
    "sliding_window": 128,
    "rms_norm_eps": 1e-20,
    "rope_theta": 10000.0,
    "rope_scaling": dict(DEFAULT_ROPE_SCALING),
    "compress_ratios": [0, 0] + [2] * 18 + [1] * 20 + [0] * 3,
    "compress_rope_theta": 160000.0,
    "kv_source_layer_ids": [2, 8, 14, 20],
    "index_source_layer_ids": [2, 8, 14, 20, 24, 28, 32, 36],
    "index_n_heads": 32,
    "index_head_dim": 128,
    "index_topk": 512,
    "candidate_source_layer_id": 20,
    "candidate_topk_blocks": 2048,
    "candidate_block_size": 8,
}

FLASH_ENGRAM: dict = {
    "layer_ids": [1, 14],
    "num_embeddings": [384006168, 384016682],
    "max_ngram_size": 4,
    "vocab_size": 16000000,
    "n_heads": 8,
    "head_dim": 256,
    "pad_token_id": 2,
    "compressed_vocab_size": 99092,
    "initializer_range": 0.02,
}


class DeepseekV41Config(MoEConfig):
    """Configuration of the DeepSeek-V4.1-Flash text backbone.

    Defaults are the released Flash configuration.

    Args:
        swiglu_limit (float): Clamp of every SwiGLU, dense and routed alike.
        moe_act_fn_cfg (MoEActFnConfig): Activation of the routed experts; computes in FP32 with
            routing weights inside the activation and rounds once, like the shared experts.
        attention (CSA2Config): CSA² attention schedule.
        router (DeepseekV41NoAuxRouterConfig): ``sqrtsoftplus`` router whose correction bias stays
            frozen. The release routes without groups (``n_group=topk_group=1``).
        balancing_loss_cfg (BalancingLossConfig | None): The model is auxiliary-loss free.
        mtp_config (MTPConfig | None): Leave ``None``; sequential MTP is replaced by native DSpark.
        dspark (DeepseekV41MTPConfig | None): Native parallel DSpark draft stages (``mtp.*``).
        freeze_backbone (bool): Freeze embeddings, backbone layers, final norm and LM head so only
            the draft (and any unfrozen vision side feeding ``inputs_embeds``) trains.
        hc (SinglePassHCConfig): Single-pass mHC residual streams.
        engram (EngramConfig | None): Engram conditional memory; ``None`` disables it.
        freeze_engram_tables (bool): Leave the Engram tables out of training.
        dispatcher (str | None): Expert dispatcher; when unset, uses TorchAll2All (``"all2all"``,
            ``TorchAll2AllDispatcher``) for ``ep_size > 1`` — which supports ``router_weight_in_activation=True``
            with FP32 combine — and Naive for ``ep_size == 1``; ``"deepep"`` and ``"agrs"`` are opt-in.
        router_projection_block_size (int): Row count of every GEMM of the FP32 router projection;
            ``0`` keeps the native row count.
    """

    model_type: str = "deepseek_v41"
    vocab_size: int = 129280
    max_position_embeddings: int = 1048576
    pad_token_id: int | None = 2
    eos_token_id: int = 1
    num_hidden_layers: int = 40
    first_k_dense_replace: int = 0
    hidden_size: int = 5120
    norm_cfg: RMSNormConfig = RMSNormConfig(eps=1e-20)
    mlp_cfg: DenseMLPConfig = DenseMLPConfig(intermediate_size=2304, hidden_act="silu", swiglu_limit=10.0)
    moe_ffn_cfg: MoEFFNConfig = MoEFFNConfig(
        moe_intermediate_size=2304,
        n_routed_experts=384,
        num_experts_per_tok=6,
        n_shared_experts=1,
        swiglu_limit=10.0,
        act_in_fp32=True,
        router_config=DeepseekV41NoAuxRouterConfig(
            n_group=1,
            topk_group=1,
            scoring_func="sqrtsoftplus",
            norm_topk_prob=True,
            router_scaling_factor=1.5,
            router_bias_update_speed=0.0,
        ),
        moe_act_fn_cfg=MoEActFnConfig(act_type="clamped_swiglu_fp32", clip_limit=10.0),
        router_weight_in_activation=True,
    )
    attention: CSA2Config = CSA2Config(**FLASH_ATTENTION)
    tie_word_embeddings: bool = False
    balancing_loss_cfg: BalancingLossConfig | None = None
    mtp_config: MTPConfig | None = None
    dspark: DeepseekV41MTPConfig | None = None
    freeze_backbone: bool = False
    hc: SinglePassHCConfig = SinglePassHCConfig(hc_mult=4, hc_eps=1e-6, hc_sinkhorn_iters=20)
    engram: EngramConfig | None = EngramConfig(**FLASH_ENGRAM)
    freeze_engram_tables: bool = False
    initializer_range: float = 0.02

    @property
    def layers_type(self) -> list[str]:  # type: ignore[override]
        """Every backbone layer is an attention layer; the window is part of
        the attention."""
        return ["full_attention"] * self.num_hidden_layers

    @override
    def to_moe_ffn_config(self) -> MoEFFNConfig:
        # DeepSeek-V4.1 的共享与路由专家统一在 FP32 激活内吸收路由权重后单次舍入。
        return (
            super().to_moe_ffn_config().model_copy(update={"act_in_fp32": True, "router_weight_in_activation": True})
        )

    def build(self) -> DeepseekV41:
        """Validate the layer schedule and build the text backbone."""
        from .text import DeepseekV41

        attention = self.attention
        if len(attention.compress_ratios) < self.num_hidden_layers:
            raise ValueError("compress_ratios must cover every backbone layer")
        clip_limit = self.moe_act_fn_cfg.clip_limit
        if clip_limit is not None and clip_limit != self.swiglu_limit:
            raise ValueError("moe_act_fn_cfg.clip_limit must equal swiglu_limit: every SwiGLU clamps alike")
        if self.float8_cfg is not None and self.float8_cfg.enable_float8:
            raise NotImplementedError("FP8 training is not validated for DeepSeek-V4.1; set float8_cfg=None.")
        if self.mtp_config is not None:
            raise NotImplementedError(
                "DeepSeek-V4.1 uses native DSpark (`dspark=DeepseekV41MTPConfig(...)`) instead of "
                "sequential MTP `mtp_config`; set mtp_config=None."
            )
        if self.dspark is not None:
            if self.head_config.type == "value_head":
                raise ValueError(
                    "head_config.type='value_head' does not support DeepSeek-V4.1 DSpark; set dspark=None"
                )
            self.dspark.validate_for_backbone(
                num_hidden_layers=self.num_hidden_layers,
                compress_ratios=attention.compress_ratios,
                kv_source_layer_ids=attention.kv_source_layer_ids,
                index_source_layer_ids=attention.index_source_layer_ids,
                ep_size=self.ep_size if self.ep_size is not None else 1,
                vocab_size=self.vocab_size,
            )
        if self.first_k_dense_replace:
            raise NotImplementedError("Every layer of DeepSeek-V4.1 is sparse; first_k_dense_replace must be 0.")
        router = cast(DeepseekV41NoAuxRouterConfig, self.router)
        if router.n_group != 1 or router.topk_group != 1:
            raise NotImplementedError(
                "DeepSeek-V4.1 routes without groups; got router.n_group="
                f"{router.n_group}, router.topk_group={router.topk_group}."
            )
        # Source and Engram layers beyond the last backbone layer are not built: that is what a crop
        # of the first layers of the release looks like.
        engram = self.engram
        if engram is not None:
            if len(engram.layer_ids) != len(engram.num_embeddings):
                raise ValueError("engram.num_embeddings must contain one row count per engram.layer_ids entry")
            if engram.tokenizer_path is None and engram.token_map is None:
                raise ValueError(
                    "Engram hashes tokens with the checkpoint's tokenizer: set engram.tokenizer_path "
                    "(from_hf does) or engram.token_map, or pass engram=None for a model without Engram"
                )
        if self.return_hidden_states:
            raise NotImplementedError("DeepSeek-V4.1 does not return per-layer hidden states")
        return DeepseekV41(self)

    @classmethod
    def from_hf(
        cls,
        hf_path: str | Path | Mapping[str, Any],
        *,
        source_dir: Path | None = None,
        enable_mtp: bool = False,
        tokenizer_path: str | None = None,
    ) -> Self:
        """Read the released ``config.json`` directly (its ``model_type`` is
        unknown to pinned transformers).

        Args:
            hf_path (str | Path | Mapping[str, Any]): Model directory, config file, JSON text or mapping.
            source_dir (Path | None): Persistent checkpoint directory for Engram tokenizer lookup.
            enable_mtp (bool): Populate ``dspark`` from ``config.json`` when True; leave False for
                backbone-only crops that omit ``mtp.*`` weights.
            tokenizer_path (str | None): Explicit tokenizer location for Engram when not loading from a directory.
        """
        raw, resolved_dir = CheckpointIO.load_raw_hf_config_with_dir(hf_path)
        if source_dir is None:
            source_dir = resolved_dir
        if raw.get("model_type") != "deepseek_v41":
            raise ValueError(f"Not a DeepSeek-V4.1 checkpoint: model_type={raw.get('model_type')!r}")
        text = raw.get("text_config", raw)
        if text.get("scoring_func") != "sqrtsoftplus" or text.get("topk_method", "noaux_tc") != "noaux_tc":
            raise ValueError("DeepSeek-V4.1 requires the sqrtsoftplus noaux_tc router")
        engram_layer_ids = list(text.get("engram_layer_ids") or [])
        engram = None
        if engram_layer_ids:
            if tokenizer_path is None and source_dir is None:
                raise ValueError(
                    "DeepseekV41Config with engram_layer_ids requires a persistent checkpoint directory or explicit tokenizer_path"
                )
            engram = EngramConfig(
                layer_ids=engram_layer_ids,
                num_embeddings=list(text["engram_num_embeddings"]),
                max_ngram_size=text["engram_max_ngram_size"],
                vocab_size=text["engram_vocab_size"],
                n_heads=text["engram_n_heads"],
                head_dim=text["engram_head_dim"],
                pad_token_id=text["engram_pad_token_id"],
                compressed_vocab_size=text["engram_compressed_vocab_size"],
                initializer_range=text["initializer_range"],
                tokenizer_path=tokenizer_path if tokenizer_path is not None else str(source_dir),
            )
        # 边界 validator 将旧平铺字段折入 norm_cfg/mlp_cfg/moe_ffn_cfg，保留存量实验配置零感知构造。
        return cls(  # type: ignore[call-arg]
            vocab_size=text["vocab_size"],
            max_position_embeddings=text["max_position_embeddings"],
            pad_token_id=raw.get("pad_token_id", text.get("pad_token_id")),
            eos_token_id=raw.get("eos_token_id", text.get("eos_token_id")),
            num_hidden_layers=text["num_hidden_layers"],
            hidden_size=text["hidden_size"],
            intermediate_size=text["moe_intermediate_size"],
            rms_norm_eps=text["rms_norm_eps"],
            model_type=raw["model_type"],
            swiglu_limit=text["swiglu_limit"],
            moe_act_fn_cfg=MoEActFnConfig(act_type="clamped_swiglu_fp32", clip_limit=text["swiglu_limit"]),
            attention=CSA2Config(
                num_attention_heads=text["num_attention_heads"],
                num_key_value_heads=text.get("num_key_value_heads", 1),
                head_dim=text["head_dim"],
                qk_rope_head_dim=text["qk_rope_head_dim"],
                q_lora_rank=text["q_lora_rank"],
                o_lora_rank=text["o_lora_rank"],
                o_groups=text["o_groups"],
                sliding_window=text["sliding_window"],
                rms_norm_eps=text["rms_norm_eps"],
                rope_theta=text["rope_theta"],
                rope_scaling=text.get("rope_scaling"),
                compress_ratios=text["compress_ratios"],
                compress_rope_theta=text["compress_rope_theta"],
                kv_source_layer_ids=text["kv_source_layer_ids"],
                index_source_layer_ids=text["index_source_layer_ids"],
                index_n_heads=text["index_n_heads"],
                index_head_dim=text["index_head_dim"],
                index_topk=text["index_topk"],
                candidate_source_layer_id=text["candidate_source_layer_id"],
                candidate_topk_blocks=text["candidate_topk_blocks"],
                candidate_block_size=text["candidate_block_size"],
            ),
            tie_word_embeddings=text["tie_word_embeddings"],
            n_routed_experts=text["n_routed_experts"],
            n_shared_experts=text["n_shared_experts"],
            num_experts_per_tok=text["num_experts_per_tok"],
            moe_intermediate_size=text["moe_intermediate_size"],
            first_k_dense_replace=int(text.get("first_k_dense_replace", 0)),
            hidden_factor=float(text.get("hidden_factor", 1.0)),
            router=DeepseekV41NoAuxRouterConfig(
                n_group=int(text.get("n_group", 1)),
                topk_group=int(text.get("topk_group", 1)),
                scoring_func="sqrtsoftplus",
                norm_topk_prob=text["norm_topk_prob"],
                router_scaling_factor=text["routed_scaling_factor"],
                router_bias_update_speed=0.0,
            ),
            balancing_loss_cfg=None,
            hc=SinglePassHCConfig(
                hc_mult=text["hc_mult"],
                hc_eps=text["hc_eps"],
                hc_sinkhorn_iters=text["hc_sinkhorn_iters"],
            ),
            engram=engram,
            dspark=DeepseekV41MTPConfig.from_hf(raw, source_dir=source_dir) if enable_mtp else None,
            initializer_range=text["initializer_range"],
        )

    @override
    def validate_resume_compatibility(self, saved_model_cfg: Mapping[str, Any]) -> None:
        """Fail fast before DCP load when Engram hash-addressing invariants
        drifted across resume."""
        if "engram" not in saved_model_cfg:
            return
        saved_engram = saved_model_cfg.get("engram")
        if self.engram is None and saved_engram is None:
            return
        if self.engram is None or not isinstance(saved_engram, Mapping):
            raise ValueError(
                "Incompatible Engram configuration on DCP resume: "
                f"saved engram is {'enabled' if saved_engram is not None else 'disabled'}, "
                f"but current engram is {'enabled' if self.engram is not None else 'disabled'}"
            )
        self.engram.validate_resume_compatibility(saved_engram)

    def patch_hf_config_for_export(self, raw_cfg: dict[str, Any], report: Any) -> None:
        """Align exported draft metadata with the exported ``mtp.*`` weight
        keys."""
        text = raw_cfg.get("text_config", raw_cfg)
        if not isinstance(text, dict):
            return
        weight_map = getattr(report, "weight_map", {})
        stages = {int(match[1]) for key in weight_map if (match := re.match(r"^mtp\.(\d+)\.", key))}
        if stages != set(range(len(stages))):
            raise ValueError("Exported draft stages must be contiguous starting at mtp.0")
        if stages or "num_nextn_predict_layers" in text:
            text["num_nextn_predict_layers"] = len(stages)
        if not stages:
            for field in list(text):
                if field.startswith("dspark_"):
                    del text[field]

    @property
    def hf_config(self):
        """The source configuration is copied and aligned with the exported
        weights on save."""
        return None


__all__ = [
    "DeepseekV41Config",
    "FLASH_ATTENTION",
    "FLASH_ENGRAM",
]
