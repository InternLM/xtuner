# Copyright (c) OpenMMLab. All rights reserved.
"""Native DeepSeek-V4.1-Flash DSpark parallel draft module (``mtp.0`` ..
``mtp.2``).

Three-stage parallel five-token drafter: ``mtp.0`` projects multi-layer target features
(``main_proj`` + ``main_norm``), every stage attends ``[anchor, noise, ...]`` blocks over a
document-local SWA-128 target window + in-block draft slots through single-pass 4-stream mHC and
128-expert top-3 MoE, and ``mtp.2`` emits normalized states, Markov transition logits, and FP32
conditional acceptance confidence logits.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any, ClassVar, Literal, Mapping, NamedTuple, Sequence, cast

import torch
import torch.nn as nn
import torch.nn.functional as F
from pydantic import BaseModel, ConfigDict, Field
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.tensor import DTensor
from typing_extensions import Self

from xtuner.v1.data_proto import SequenceContext
from xtuner.v1.model.core.backbone import DTensorEmbedding
from xtuner.v1.model.hf import CheckpointIO
from xtuner.v1.module.decoder_layer.contract import PositionEmbeddings
from xtuner.v1.module.decoder_layer.draft_head import DraftFSDPGroupSpec, DraftHead, DraftHeadOutput
from xtuner.v1.module.linear import build_linear
from xtuner.v1.module.residual import hc_collapse
from xtuner.v1.module.rms_norm import RMSNorm
from xtuner.v1.ops.base import OpBackendConfig, use_hf_oracle
from xtuner.v1.utils import get_device
from xtuner.v1.utils.dtensor import materialize_full
from xtuner.v1.utils.init_weight import init_params
from xtuner.v1.utils.log_info import ModelForwardExtraLogInfo
from xtuner.v1.utils.router_offload import async_offload_to_cpu

from .csa2.attention import CSA2Attention
from .csa2.config import CSA2Config
from .csa2.rope import apply_tail_rope, rope_angles
from .decoder_layer import DeepseekV41DecoderLayer, build_v41_layer_components
from .dspark_loss import (
    DeepseekV41DSparkForwardOutput,
    DeepseekV41DSparkHeadInputs,
    DeepseekV41DSparkLossConfig,
    DeepseekV41DSparkLossContext,
    DeepseekV41DSparkLossKwargs,
    compute_dspark_loss_terms,
    compute_l1_dist_per_token,
    project_dspark_stage_logits,
)
from .dspark_schedule import (
    build_anchor_candidate_mask,
    build_dspark_attention_mask,
    build_dspark_position_ids,
    build_eval_mask,
    context_doc_ids,
    create_noise_embed,
    create_noise_ids,
    create_position_ids,
    derive_packing_and_loss_mask,
    gather_aligned_target_hidden,
    gather_sp_sequence,
    prepare_dspark_standalone_schedule,
    prepare_dspark_targets,
    sample_anchor_positions,
    validate_dspark_target_layer_ids,
)
from .ops import quantize_cache


DEVICE = get_device()


class DeepseekV41MTPConfig(BaseModel):
    """Configuration of the DeepSeek-V4.1-Flash native DSpark drafter
    (``mtp.*``)."""

    model_config = ConfigDict(extra="forbid", validate_assignment=True)

    num_layers: int = Field(default=3, gt=0)
    block_size: int = Field(default=5, gt=0)
    noise_token_id: int = Field(default=128799, ge=0)
    target_layer_ids: list[int] = Field(default_factory=lambda: [37, 38, 39])
    markov_rank: int = Field(default=256, gt=0)
    n_routed_experts: int = Field(default=128, gt=0)
    num_experts_per_tok: int = Field(default=3, gt=0)
    num_anchors: int = Field(default=16, gt=0)
    tokens_per_anchor: int | None = Field(default=None, gt=0)
    prioritize_spans: bool = False
    attn_backend: Literal["sdpa", "eager"] = "sdpa"
    enable_confidence_head: bool = True
    confidence_head_stop_gradient: bool = False
    detach_target_features: bool = True
    detach_embed_and_head: bool = True
    frozen: bool = False
    loss_scaling_factor: float = Field(default=1.0, ge=0.0)
    ce_loss_alpha: float = Field(default=1.0, ge=0.0)
    l1_loss_alpha: float = Field(default=1.0, ge=0.0)
    confidence_head_alpha: float = Field(default=1.0, ge=0.0)
    loss_decay_gamma: float | None = None
    probability_chunk_tokens: int = Field(default=128, gt=0)
    anchor_seed: int | None = None
    anchor_mode: Literal["fixed", "dynamic"] = "fixed"

    def anchor_generator(self, device: torch.device, global_row_index: int | None) -> torch.Generator | None:
        """Recreate the random stream for a packed training row."""
        seed = self.anchor_seed
        if self.anchor_mode == "dynamic":
            if seed is None or global_row_index is None or global_row_index < 0:
                raise ValueError("Dynamic DSpark sampling requires anchor_seed and a non-negative global_row_index")
            seed = (seed + global_row_index) % (1 << 64)
        # 保留未指定种子时使用 PyTorch 全局随机流的行为。
        return None if seed is None else torch.Generator(device=device).manual_seed(seed)

    def validate_for_backbone(
        self,
        *,
        num_hidden_layers: int,
        compress_ratios: Sequence[int],
        kv_source_layer_ids: Sequence[int],
        index_source_layer_ids: Sequence[int],
        ep_size: int,
        vocab_size: int,
    ) -> None:
        """Validate draft schedule, target capture layers, and expert
        parallelism."""
        validate_dspark_target_layer_ids(self.target_layer_ids, num_hidden_layers)
        if self.noise_token_id >= vocab_size:
            raise ValueError(f"dspark.noise_token_id ({self.noise_token_id}) must be < vocab_size ({vocab_size})")
        if self.num_experts_per_tok > self.n_routed_experts:
            raise ValueError(
                f"dspark.num_experts_per_tok ({self.num_experts_per_tok}) cannot exceed dspark.n_routed_experts ({self.n_routed_experts})"
            )
        if self.n_routed_experts % ep_size != 0:
            raise ValueError(
                f"dspark.n_routed_experts ({self.n_routed_experts}) must be divisible by ep_size ({ep_size})"
            )
        required = num_hidden_layers + self.num_layers
        if len(compress_ratios) < required:
            raise ValueError(
                f"DeepSeek-V4.1 DSpark requires compress_ratios for {required} backbone and draft layers, got {len(compress_ratios)}"
            )
        draft_ratios = compress_ratios[num_hidden_layers:required]
        if any(ratio != 0 for ratio in draft_ratios):
            raise ValueError(f"DeepSeek-V4.1 DSpark layers must have compress_ratio=0, got {list(draft_ratios)}")
        draft_indices = set(range(num_hidden_layers, required))
        if draft_indices.intersection(kv_source_layer_ids) or draft_indices.intersection(index_source_layer_ids):
            raise ValueError("DeepSeek-V4.1 DSpark layers must be SWA-only without KV compressor or sparse indexer")

    @classmethod
    def from_hf(
        cls, hf_path: str | Path | Mapping[str, Any], *, source_dir: Path | None = None, **overrides: Any
    ) -> Self:
        """Read DSpark fields from a released DeepSeek-V4.1 ``config.json``."""
        del source_dir
        raw, _ = CheckpointIO.load_raw_hf_config_with_dir(hf_path)
        if raw.get("model_type") != "deepseek_v41":
            raise ValueError(f"Not a DeepSeek-V4.1 checkpoint: model_type={raw.get('model_type')!r}")
        text = raw.get("text_config", raw)
        num_layers = int(text.get("num_nextn_predict_layers", 0))
        if num_layers <= 0 and "num_layers" not in overrides:
            raise ValueError("Checkpoint config.json has num_nextn_predict_layers <= 0")
        return cls(
            **{
                "num_layers": num_layers if num_layers > 0 else 3,
                "block_size": int(text.get("dspark_block_size", 5)),
                "noise_token_id": int(text.get("dspark_noise_token_id", 128799)),
                "target_layer_ids": list(text.get("dspark_target_layer_ids", [37, 38, 39])),
                "markov_rank": int(text.get("dspark_markov_rank", 256)),
                "n_routed_experts": int(text.get("dspark_n_routed_experts", 128)),
                "num_experts_per_tok": int(text.get("dspark_num_experts_per_tok", 3)),
                **overrides,
            }
        )


DeepseekV41DSparkConfig = DeepseekV41MTPConfig
DeepseekV41DSparkLossConfig.model_rebuild(_types_namespace={"DeepseekV41MTPConfig": DeepseekV41MTPConfig})


@dataclass(frozen=True)
class DeepseekV41DSparkBackboneOutput:
    """Outputs of the 3-stage DSpark backbone before projecting ``lm_head``."""

    normalized_hidden_states: torch.Tensor
    transition_logits: torch.Tensor | None = None
    confidence_pred: torch.Tensor | None = None
    router_logits: dict[str, torch.Tensor] | None = None


class DeepseekV41MTPStageOutput(NamedTuple):
    """Per-stage state kept PyTree-compatible across FSDP2 & activation
    checkpointing."""

    streams: torch.Tensor
    pre_mix: torch.Tensor
    target_hidden_states: torch.Tensor
    normalized_hidden_states: torch.Tensor | None = None
    transition_logits: torch.Tensor | None = None
    confidence_pred: torch.Tensor | None = None
    router_logits: torch.Tensor | None = None


class DeepseekV41DSparkAttention(CSA2Attention):
    """Cache-free SWA-only MLA attention over concatenated ``[target_kv,
    draft_kv]``."""

    def __init__(
        self,
        *,
        hidden_size: int,
        layer_idx: int,
        config: CSA2Config,
        attn_backend: Literal["sdpa", "eager"] = "sdpa",
        op_cfg: OpBackendConfig | None = None,
    ) -> None:
        if attn_backend not in ("sdpa", "eager"):
            raise ValueError(f"DeepSeek-V4.1 DSpark attention supports 'sdpa' or 'eager', got {attn_backend!r}")
        super().__init__(hidden_size=hidden_size, layer_idx=layer_idx, config=config, op_cfg=op_cfg)
        if self.compress_ratio != 0 or self.compressor is not None or self.indexer is not None:
            raise ValueError("DeepSeek-V4.1 DSpark layers must be SWA-only with compress_ratio=0")
        self.attn_backend = attn_backend

    def _encode_kv(self, states: torch.Tensor, angles: torch.Tensor) -> torch.Tensor:
        return quantize_cache(apply_tail_rope(self.kv_norm(self.wkv(states)), angles), format="fp8", block_size=32)

    def forward(  # type: ignore[override]
        self,
        hidden_states: torch.Tensor,
        target_hidden_states: torch.Tensor,
        *,
        position_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Attend draft queries ``[B, D, H]`` to target context ``[B, C, H]``
        and their own draft block."""
        batch, draft_seq, _ = hidden_states.shape
        ctx_seq = target_hidden_states.shape[1]
        if target_hidden_states.shape[0] != batch:
            raise ValueError("DSpark target and draft hidden states must have the same batch size")
        if position_ids.shape != (batch, ctx_seq + draft_seq):
            raise ValueError("DSpark position_ids must cover the concatenated target and draft sequences")
        expected_mask = (batch, 1, draft_seq, ctx_seq + draft_seq)
        if attention_mask.shape != expected_mask:
            raise ValueError(f"DSpark attention_mask must have shape {expected_mask}")

        all_angles = rope_angles(
            position_ids, dim=self.config.qk_rope_head_dim, theta=self.rope_theta, scaling=self.rope_scaling
        )
        target_angles, draft_angles = all_angles[:, :ctx_seq], all_angles[:, ctx_seq:]
        query_latent = self.q_norm(self.wq_a(hidden_states))
        query = apply_tail_rope(self.wq_b(query_latent).unflatten(-1, (self.num_heads, self.head_dim)), draft_angles)
        target_kv = self._encode_kv(target_hidden_states, target_angles)
        draft_kv = self._encode_kv(hidden_states, draft_angles)
        kv = torch.cat((target_kv, draft_kv, target_kv.new_zeros(batch, 1, self.head_dim)), dim=1)

        sink = materialize_full(self.attn_sink, name="attn_sink").float().view(1, self.num_heads, 1, 1)
        bias = torch.cat(
            (attention_mask.expand(-1, self.num_heads, -1, -1).float(), sink.expand(batch, -1, draft_seq, -1)), dim=-1
        )
        with torch.autocast(device_type=query.device.type, enabled=False):
            if self.attn_backend == "sdpa":
                # SDPA 使用原始激活精度，只有包含可学习 sink 的加性掩码保留 FP32。
                attended = F.scaled_dot_product_attention(
                    query.transpose(1, 2),
                    kv.unsqueeze(1),
                    kv.unsqueeze(1),
                    attn_mask=bias,
                    dropout_p=0.0,
                    scale=self.head_dim**-0.5,
                ).transpose(1, 2)
            else:
                logits = torch.einsum("bshd,btd->bhst", query.float(), kv.float()) * self.head_dim**-0.5
                attended = torch.einsum("bhst,btd->bshd", (logits + bias).softmax(dim=-1), kv.float()).to(query.dtype)

        rotated = apply_tail_rope(attended, draft_angles, inverse=True)
        return self.wo_b(self.wo_a(rotated.reshape(batch, draft_seq, self.num_groups, -1)).flatten(2))


class _NormalInitEmbedding(DTensorEmbedding):
    """Leaf embedding with explicit ``init_weights`` so
    ``default_init_weights`` uses ``initializer_range`` once."""

    def __init__(self, num_embeddings: int, embedding_dim: int, *, initializer_range: float) -> None:
        super().__init__(num_embeddings, embedding_dim)
        self._initializer_range = initializer_range

    def init_weights(self) -> None:
        init_params(self.weight, partial(nn.init.normal_, mean=0.0, std=self._initializer_range))


class _NormalInitLinear(nn.Linear):
    """Leaf linear with explicit ``init_weights`` so ``default_init_weights``
    uses ``initializer_range`` once."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        bias: bool = False,
        dtype: torch.dtype | None = None,
        initializer_range: float,
    ) -> None:
        super().__init__(in_features, out_features, bias=bias, dtype=dtype)
        self._initializer_range = initializer_range

    def init_weights(self) -> None:
        init_params(self.weight, partial(nn.init.normal_, mean=0.0, std=self._initializer_range))
        if self.bias is not None:
            init_params(self.bias, nn.init.zeros_)

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        weight = materialize_full(self.weight, name="dspark_linear.weight")
        bias = materialize_full(self.bias, name="dspark_linear.bias") if self.bias is not None else None
        return F.linear(input, weight, bias)


class DeepseekV41MarkovHead(nn.Module):
    """Rank-factorized first-order token-transition bias
    ``mtp.2.markov_head``."""

    def __init__(self, vocab_size: int, markov_rank: int, initializer_range: float = 0.02) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.markov_rank = markov_rank
        self.embed = _NormalInitEmbedding(vocab_size, markov_rank, initializer_range=initializer_range)
        self.head = _NormalInitLinear(markov_rank, vocab_size, bias=False, initializer_range=initializer_range)

    def forward(self, token_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        embedding = self.embed(token_ids)
        return self.head(embedding), embedding


class DeepseekV41ConfidenceHead(nn.Module):
    """FP32 conditional acceptance predictor ``mtp.2.confidence_head``."""

    fp32_param_names: ClassVar[tuple[str, ...]] = ("proj.weight",)

    def __init__(self, hidden_size: int, markov_rank: int, initializer_range: float = 0.02) -> None:
        super().__init__()
        self.proj = _NormalInitLinear(
            hidden_size + markov_rank, 1, bias=False, dtype=torch.float32, initializer_range=initializer_range
        )

    def forward(self, hidden_states: torch.Tensor, markov_embeddings: torch.Tensor) -> torch.Tensor:
        if hidden_states.shape[:-1] != markov_embeddings.shape[:-1]:
            raise ValueError("DSpark hidden states and Markov embeddings must have matching leading dimensions")
        with torch.autocast(device_type=hidden_states.device.type, enabled=False):
            weight = materialize_full(self.proj.weight, name="confidence_head.proj").float()
            features = torch.cat((hidden_states.float(), markov_embeddings.float()), dim=-1)
            return F.linear(features, weight).squeeze(-1)


class DeepseekV41MTPStage(DeepseekV41DecoderLayer):
    """One native DeepSeek-V4.1 DSpark stage (``mtp.{stage_idx}``) on Layer 4's
    composed decoder layer."""

    fsdp_cast_forward_inputs: ClassVar[bool] = False

    def __init__(
        self,
        *,
        stage_idx: int,
        dspark_cfg: DeepseekV41MTPConfig,
        vocab_size: int,
        config: Any,
        ep_mesh: DeviceMesh | None = None,
        expert_tp_mesh: DeviceMesh | None = None,
        ep_tp_mesh: DeviceMesh | None = None,
    ) -> None:
        layer_idx = config.num_hidden_layers + stage_idx
        dspark_attn = DeepseekV41DSparkAttention(
            hidden_size=config.hidden_size,
            layer_idx=layer_idx,
            config=config.attention,
            attn_backend=dspark_cfg.attn_backend,
            op_cfg=getattr(config, "op_cfg", None),
        )
        components = build_v41_layer_components(
            config,
            layer_idx,
            attention=dspark_attn,
            engram_cfg=None,
            num_experts_per_tok=dspark_cfg.num_experts_per_tok,
            n_routed_experts=dspark_cfg.n_routed_experts,
            ep_mesh=ep_mesh,
            expert_tp_mesh=expert_tp_mesh,
            ep_tp_mesh=ep_tp_mesh,
            layer_type="full_attention",
        )
        super().__init__(layer_idx, **components)
        self.stage_idx = stage_idx
        self.dspark_cfg = dspark_cfg
        is_first, is_last = stage_idx == 0, stage_idx == dspark_cfg.num_layers - 1
        self.main_proj: nn.Module | None = (
            build_linear(self.hidden_size * len(dspark_cfg.target_layer_ids), self.hidden_size, bias=False)
            if is_first
            else None
        )
        self.main_norm: RMSNorm | None = config.build_norm() if is_first else None
        self.norm: RMSNorm | None = config.build_norm() if is_last else None
        self.markov_head: DeepseekV41MarkovHead | None = (
            DeepseekV41MarkovHead(vocab_size, dspark_cfg.markov_rank, self.initializer_range) if is_last else None
        )
        self.confidence_head: DeepseekV41ConfidenceHead | None = (
            DeepseekV41ConfidenceHead(self.hidden_size, dspark_cfg.markov_rank, self.initializer_range)
            if is_last
            else None
        )
        if self.confidence_head is not None and not dspark_cfg.enable_confidence_head:
            self.confidence_head.requires_grad_(False)

    def get_muon_param_roles(self) -> dict[torch.Tensor, Literal["embedding", "lm_head", "adamw", "matrix"]]:
        """Match NeMo's embedding group, vocab head, and scalar confidence
        projection."""
        if self.markov_head is None or self.confidence_head is None:
            return {}
        return {
            self.markov_head.embed.weight: "embedding",
            cast(Any, self.markov_head.head).weight: "lm_head",
            self.confidence_head.proj.weight: "adamw",
        }

    def forward(  # type: ignore[override]
        self,
        hidden_states: torch.Tensor,
        pre_mix: torch.Tensor | None,
        target_hidden_states: torch.Tensor,
        *,
        position_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        previous_token_ids: torch.Tensor | None = None,
        enable_confidence_head: bool = True,
        confidence_head_stop_gradient: bool = False,
        keep_router: bool = False,
    ) -> DeepseekV41MTPStageOutput:
        """Apply one DSpark stage over draft streams and target context."""
        draft_target = target_hidden_states
        if self.main_proj is not None and self.main_norm is not None:
            draft_target = self.main_norm(self.main_proj(draft_target))

        # 内联直读调用单遍 mHC + DSpark 注意力 + MoEFFN（seq_ctx=None 跳过路由回放，零双轨包装）。
        projection_rows = 0 if use_hf_oracle() else None
        incoming_pre = self._default_pre_mix(hidden_states) if pre_mix is None else pre_mix
        attn_in, attn_state = self.attn_hc.pre(
            hidden_states, incoming_pre=incoming_pre, projection_block_size=projection_rows
        )
        attn_out = self.self_attn(
            self.input_layernorm(attn_in), draft_target, position_ids=position_ids, attention_mask=attention_mask
        )
        streams_mid = self.attn_hc.post(attn_out, attn_state)
        ffn_in, ffn_state = self.mlp_hc.pre(
            streams_mid, incoming_pre=attn_state.next_pre, projection_block_size=projection_rows
        )
        mlp_out, router_results = self.mlp(
            self.post_attention_layernorm(ffn_in), None, projection_block_size=projection_rows
        )
        streams = self.mlp_hc.post(mlp_out, ffn_state)
        ffn_pre = ffn_state.next_pre
        normalized, transition_logits, confidence_pred = None, None, None
        if self.norm is not None:
            normalized = self.norm(hc_collapse(streams, ffn_pre.float()))
            if previous_token_ids is not None:
                assert self.markov_head is not None
                transition_logits, markov_emb = self.markov_head(previous_token_ids)
                if enable_confidence_head and self.confidence_head is not None:
                    states = normalized.detach() if confidence_head_stop_gradient else normalized
                    emb = markov_emb.detach() if confidence_head_stop_gradient else markov_emb
                    confidence_pred = self.confidence_head(states, emb)

        return DeepseekV41MTPStageOutput(
            streams=streams,
            pre_mix=ffn_pre,
            target_hidden_states=draft_target,
            normalized_hidden_states=normalized,
            transition_logits=transition_logits,
            confidence_pred=confidence_pred,
            router_logits=router_results["logits"].detach() if keep_router else None,
        )


class DeepseekV41DSpark(nn.ModuleList, DraftHead):
    """Native DSpark draft head registered at ``DeepseekV41.mtp`` (inherits
    ``nn.ModuleList`` for ``mtp.*`` keys)."""

    def __init__(
        self,
        stages: Sequence[DeepseekV41MTPStage],
        *,
        dspark_cfg: DeepseekV41MTPConfig,
        hc_mult: int,
        sliding_window: int,
        router_async_offload: bool = False,
    ) -> None:
        super().__init__(stages)
        self.dspark_cfg = dspark_cfg
        self.hc_mult = hc_mult
        self.sliding_window = sliding_window
        self.router_async_offload = router_async_offload
        self._offload_stream: torch.cuda.Stream | None = None

    def iter_stages(self) -> Sequence[nn.Module]:
        return list(self)

    def fsdp_block_group(
        self,
        *,
        is_moe: bool,
        num_layers: int,
        stage_ac: frozenset[int],
        default_reshard: bool,
        compile_ac: bool,
        preserve_rng: bool,
    ) -> DraftFSDPGroupSpec | None:
        del is_moe
        if len(self) == 0:
            return None
        return DraftFSDPGroupSpec(
            blocks=self,
            recompute_block_indices=stage_ac,
            reshard_after_forward=default_reshard,
            last_block_reshard_after_forward=False,
            prefetch=True,
            compile_ac_fullgraph_false=compile_ac,
            preserve_rng_state=preserve_rng,
            layer_idx_offset=num_layers,
            replace_in_parent=False,
        )

    @property
    def training_enabled(self) -> bool:
        dspark = self.dspark_cfg
        return bool(
            len(self) > 0
            and not dspark.frozen
            and dspark.loss_scaling_factor > 0
            and (dspark.ce_loss_alpha > 0 or dspark.l1_loss_alpha > 0 or dspark.confidence_head_alpha > 0)
        )

    def forward_dspark_backbone(
        self,
        noise_embeddings: torch.Tensor,
        target_hidden_states: torch.Tensor,
        *,
        position_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        previous_token_ids: torch.Tensor | None = None,
        enable_confidence_head: bool | None = None,
        confidence_head_stop_gradient: bool | None = None,
        keep_router: bool = False,
    ) -> DeepseekV41DSparkBackboneOutput:
        """Run ``mtp.0`` ..

        ``mtp.{N-1}`` sequentially on prepared draft & target tensors.
        """
        dspark = self.dspark_cfg
        enable_conf = dspark.enable_confidence_head if enable_confidence_head is None else enable_confidence_head
        stop_grad = (
            dspark.confidence_head_stop_gradient
            if confidence_head_stop_gradient is None
            else confidence_head_stop_gradient
        )
        # F1: 当 tie_head+fp32_lm_head 将 embed_tokens pin 为 FP32 时，先对齐 target_hidden_states 精度再构造流，
        # 避免 fsdp_cast_forward_inputs=False 草稿阶段的首个 BF16 线性层报 dtype 不匹配。
        if noise_embeddings.is_floating_point() and noise_embeddings.dtype != target_hidden_states.dtype:
            noise_embeddings = noise_embeddings.to(dtype=target_hidden_states.dtype)
        streams = noise_embeddings.unsqueeze(2).expand(-1, -1, self.hc_mult, -1).contiguous()
        pre_mix = torch.zeros(*noise_embeddings.shape[:2], self.hc_mult, device=streams.device, dtype=torch.float32)
        pre_mix[..., 0] = 1.0
        router_logits: dict[str, torch.Tensor] | None = {} if keep_router else None

        stage_output: DeepseekV41MTPStageOutput | None = None
        for stage_idx, stage in enumerate(self):
            stage_output = stage(
                streams,
                pre_mix,
                target_hidden_states,
                position_ids=position_ids,
                attention_mask=attention_mask,
                previous_token_ids=previous_token_ids,
                enable_confidence_head=enable_conf,
                confidence_head_stop_gradient=stop_grad,
                keep_router=keep_router,
            )
            streams, pre_mix, target_hidden_states = (
                stage_output.streams,
                stage_output.pre_mix,
                stage_output.target_hidden_states,
            )
            if router_logits is not None and stage_output.router_logits is not None:
                router_logits[f"mtp_layer{stage_idx}"] = stage_output.router_logits

        if stage_output is None or stage_output.normalized_hidden_states is None:
            raise RuntimeError("The final DeepSeek-V4.1 DSpark stage did not produce output states")
        return DeepseekV41DSparkBackboneOutput(
            normalized_hidden_states=stage_output.normalized_hidden_states,
            transition_logits=stage_output.transition_logits,
            confidence_pred=stage_output.confidence_pred,
            router_logits=router_logits,
        )

    def _run_anchored_stages(
        self,
        embed_tokens: nn.Module,
        schedule: Any,
        target_hidden_states: torch.Tensor,
        *,
        keep_router: bool = False,
    ) -> tuple[Any, ...]:
        """Embed anchors, build positions/mask, run stages and reshape outputs
        to ``[B, A, K, ...]``."""
        dspark = self.dspark_cfg
        batch, ctx_seq = schedule.input_ids.shape
        num_blocks, block_size = schedule.anchor_positions.shape[1], dspark.block_size
        noise_embeddings = create_noise_embed(
            embed_tokens,
            schedule.input_ids,
            schedule.anchor_positions,
            schedule.block_keep_mask,
            mask_token_id=dspark.noise_token_id,
            block_size=block_size,
            detach_embed=dspark.detach_embed_and_head,
        )
        full_position_ids = build_dspark_position_ids(
            schedule.anchor_positions, ctx_seq, block_size, schedule.position_ids
        )
        attention_mask = build_dspark_attention_mask(
            schedule.anchor_positions,
            schedule.block_keep_mask,
            context_sequence=ctx_seq,
            block_size=block_size,
            sliding_window=self.sliding_window,
            dtype=noise_embeddings.dtype,
            context_doc_ids_tensor=schedule.doc_ids,
        )
        backbone_out = self.forward_dspark_backbone(
            noise_embeddings,
            target_hidden_states,
            position_ids=full_position_ids,
            attention_mask=attention_mask,
            previous_token_ids=schedule.previous_token_ids.reshape(batch, -1),
            keep_router=keep_router,
        )
        if backbone_out.transition_logits is None:
            raise RuntimeError("The final DSpark stage did not produce Markov transition logits")
        shape3 = (batch, num_blocks, block_size)
        return (
            backbone_out.normalized_hidden_states.reshape(*shape3, -1),
            backbone_out.transition_logits.reshape(*shape3, -1),
            backbone_out.confidence_pred.reshape(shape3) if backbone_out.confidence_pred is not None else None,
            backbone_out.router_logits,
        )

    def forward_dspark(
        self,
        *,
        embed_tokens: nn.Module,
        lm_head: nn.Module,
        input_ids: torch.Tensor,
        target_hidden_states: torch.Tensor,
        loss_mask: torch.Tensor,
        target_last_hidden_states: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        seq_lens: torch.Tensor | None = None,
        doc_remaining: torch.Tensor | None = None,
        anchor_positions: torch.Tensor | None = None,
        block_keep_mask: torch.Tensor | None = None,
        global_row_index: int | None = None,
    ) -> DeepseekV41DSparkForwardOutput:
        """Standalone DSpark forward aligned with AutoModel's
        ``DeepseekV41DSparkModel.forward``."""
        dspark = self.dspark_cfg
        if target_hidden_states.shape[:2] != input_ids.shape:
            raise ValueError("target_hidden_states must match input_ids [batch, sequence]")
        schedule = prepare_dspark_standalone_schedule(
            dspark,
            input_ids,
            loss_mask,
            position_ids=position_ids,
            seq_lens=seq_lens,
            doc_remaining=doc_remaining,
            anchor_positions=anchor_positions,
            block_keep_mask=block_keep_mask,
            global_row_index=global_row_index,
        )
        target_in = target_hidden_states.detach() if dspark.detach_target_features else target_hidden_states
        normalized, transition_logits, confidence_pred, _ = self._run_anchored_stages(
            embed_tokens, schedule, target_in
        )
        aligned_hidden: torch.Tensor | None = None
        if target_last_hidden_states is not None:
            if target_last_hidden_states.shape[:2] != input_ids.shape:
                raise ValueError("target_last_hidden_states must match input_ids [batch, sequence]")
            with torch.no_grad():
                aligned_hidden = gather_aligned_target_hidden(target_last_hidden_states, schedule.safe_label_indices)

        raw_weight = cast(torch.Tensor, cast(Any, lm_head).weight)
        lm_head_weight = raw_weight.to_local() if isinstance(raw_weight, DTensor) else raw_weight
        draft_logits, aligned_target_logits = project_dspark_stage_logits(
            normalized,
            transition_logits,
            lm_head_weight,
            detach_head=dspark.detach_embed_and_head,
            aligned_target_hidden_states=aligned_hidden,
        )
        return DeepseekV41DSparkForwardOutput(
            draft_logits=draft_logits,
            target_ids=schedule.target_ids,
            eval_mask=schedule.eval_mask,
            block_keep_mask=schedule.block_keep_mask,
            confidence_pred=confidence_pred,
            aligned_target_logits=aligned_target_logits,
        )

    def forward_draft(
        self,
        *,
        hidden_states: torch.Tensor | list[torch.Tensor],
        seq_ctx: SequenceContext | list[SequenceContext],
        loss_ctx: dict[str, Any] | list[dict[str, Any]] | None,
        draft_context: Any,
        embed_tokens: nn.Module,
        target_norm: nn.Module,
        lm_head: nn.Module,
        rotary_emb: nn.Module | None,
        position_embeddings: PositionEmbeddings | list[PositionEmbeddings] | None,
        aux_loss: Any = None,
        return_router_logits: bool = False,
    ) -> DraftHeadOutput:
        del rotary_emb, position_embeddings, aux_loss
        if isinstance(seq_ctx, list):
            if self.training_enabled:
                raise NotImplementedError("DeepSeek-V4.1 DSpark training runs single rows (intra_layer_micro_batch=1)")
            return DraftHeadOutput()
        assert isinstance(hidden_states, torch.Tensor)

        dspark_loss_ctx = loss_ctx.get("dspark") if isinstance(loss_ctx, Mapping) else None
        if not self.training_enabled or dspark_loss_ctx is None or draft_context is None:
            return DraftHeadOutput()
        assert isinstance(dspark_loss_ctx, DeepseekV41DSparkLossContext)

        dspark = self.dspark_cfg
        kwargs = dspark_loss_ctx.loss_kwargs
        sp_mesh = seq_ctx.sequence_parallel_mesh
        full_seq_len = kwargs.input_ids.shape[1]
        target_features = draft_context.detach() if dspark.detach_target_features else draft_context
        full_target_features = gather_sp_sequence(target_features, sp_mesh, full_seq_len)

        # 目标末层特征仅在 L1 / 置信度头消费时计算，且只在 no_grad 下跑一次，避免多余 FSDP 解分片与悬空计算图。
        aligned_target_hidden: torch.Tensor | None = None
        if dspark.l1_loss_alpha > 0 or dspark.enable_confidence_head:
            with torch.no_grad():
                full_target_last = gather_sp_sequence(target_norm(hidden_states.detach()), sp_mesh, full_seq_len)
                aligned_target_hidden = gather_aligned_target_hidden(full_target_last, kwargs.safe_label_indices)

        normalized, transition, confidence, r_logits = self._run_anchored_stages(
            embed_tokens, kwargs, full_target_features, keep_router=return_router_logits
        )
        head_inputs = DeepseekV41DSparkHeadInputs(normalized, transition, confidence, aligned_target_hidden)
        dspark_loss, (_, dspark_extra) = cast(Any, lm_head)(head_inputs, dspark_loss_ctx)
        return DraftHeadOutput(
            loss=cast(torch.Tensor, dspark_loss) * dspark.loss_scaling_factor,
            router_logits=self._offload_router_dict(r_logits) if return_router_logits else None,
            extra_log_info=ModelForwardExtraLogInfo(dspark_extra),
        )

    def _offload_router_dict(self, tensors: dict[str, torch.Tensor] | None) -> dict[str, torch.Tensor] | None:
        if tensors is None or not self.router_async_offload:
            return tensors
        if self._offload_stream is None and torch.cuda.is_available():
            self._offload_stream = torch.cuda.Stream()
        assert self._offload_stream is not None
        return {k: cast(torch.Tensor, async_offload_to_cpu(v, self._offload_stream)) for k, v in tensors.items()}


__all__ = [
    "DeepseekV41MTPConfig",
    "DeepseekV41DSparkConfig",
    "DeepseekV41DSpark",
    "DeepseekV41DSparkBackboneOutput",
    "DeepseekV41DSparkForwardOutput",
    "DeepseekV41DSparkHeadInputs",
    "DeepseekV41DSparkLossConfig",
    "DeepseekV41DSparkLossKwargs",
    "DeepseekV41DSparkLossContext",
    "DeepseekV41MTPStageOutput",
    "DeepseekV41DSparkAttention",
    "DeepseekV41MarkovHead",
    "DeepseekV41ConfidenceHead",
    "DeepseekV41MTPStage",
    "validate_dspark_target_layer_ids",
    "context_doc_ids",
    "create_position_ids",
    "build_dspark_position_ids",
    "build_dspark_attention_mask",
    "create_noise_ids",
    "create_noise_embed",
    "gather_sp_sequence",
    "build_anchor_candidate_mask",
    "sample_anchor_positions",
    "build_eval_mask",
    "derive_packing_and_loss_mask",
    "prepare_dspark_targets",
    "gather_aligned_target_hidden",
    "project_dspark_stage_logits",
    "compute_l1_dist_per_token",
    "compute_dspark_loss_terms",
]
