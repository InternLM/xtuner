# Copyright (c) OpenMMLab. All rights reserved.
from typing import ClassVar, Literal, NamedTuple, TypedDict, assert_never, cast

import torch
from torch import nn
from torch.distributed.tensor import DTensor
from typing_extensions import NotRequired, overload

from xtuner.v1.config import GenerateConfig
from xtuner.v1.data_proto import SequenceContext
from xtuner.v1.float8.config import Float8Config
from xtuner.v1.model_core import reuse_during_recompute
from xtuner.v1.module.attention.mla import MLAConfig, MultiLatentAttention, mla_apply_rotary_pos_emb
from xtuner.v1.module.rope import RopeScalingConfig
from xtuner.v1.module_core.decoder_layer.contract import AttentionOutput
from xtuner.v1.module_core.linear import build_linear
from xtuner.v1.module_core.rms_norm import LayerNorm
from xtuner.v1.ops.sparse_mla import (
    CUTE_DSL_INDEXER,
    DEEP_GEMM_FP8_INDEXER,
    TILELANG_DEEP_SELECT_INDEXER,
    TILELANG_DSA_INDEXER,
    TORCH_DSA_INDEXER,
    DSAIndexerBackend,
    DSATopKIndicesProtocol,
    SparseMLABackend,
    SparseMLAOp,
    SparseMLAProtocol,
    resolve_dsa_indexer_op,
    resolve_sparse_mla_op,
)
from xtuner.v1.ops_core.base import (
    AttnBackendName,
    OpBackendConfig,
    SparseMLABackendName,
    resolve_backend_choice,
    use_hf_oracle,
)
from xtuner.v1.ops_core.comm import gather_for_sequence_parallel

from .dsa_topk_sharing import dsa_topk_source_layer


class Glm52DSACarry(NamedTuple):
    """Tensor-only cross-layer DSA top-k carry (PyTree-safe for reentrant AC)."""

    dsa_topk_ids: torch.Tensor | None = None


class DSAIndexerOutput(TypedDict):
    """Frozen indexer result; logits are reserved for a future trainable
    path."""

    dsa_topk_ids: torch.Tensor
    dsa_topk_logits: NotRequired[torch.Tensor]


def _resolve_production_dsa_indexer_op(backend: DSAIndexerBackend) -> DSATopKIndicesProtocol:
    # 构造期固定生产后端（忽略瞬时 XTUNER_HF_IMPL）；前向按 use_hf_oracle() 实时切 oracle_op()
    match backend:
        case "torch":
            return TORCH_DSA_INDEXER
        case "tilelang" | "cudnn_dsa" | "flash_mla":
            TILELANG_DSA_INDEXER.require_available()
            return TILELANG_DSA_INDEXER
        case "tilelang_deepselect":
            TILELANG_DEEP_SELECT_INDEXER.require_available()
            return TILELANG_DEEP_SELECT_INDEXER
        case "deep_gemm_fp8":
            DEEP_GEMM_FP8_INDEXER.require_available()
            return DEEP_GEMM_FP8_INDEXER
        case "cute_dsl":
            CUTE_DSL_INDEXER.require_available()
            return CUTE_DSL_INDEXER
        case _:
            assert_never(backend)


def _resolve_production_sparse_mla_op(backend: SparseMLABackendName) -> SparseMLAOp:
    # 构造期固定生产后端（忽略瞬时 XTUNER_HF_IMPL）；前向按 use_hf_oracle() 实时切 oracle_op()
    return resolve_sparse_mla_op(backend, respect_hf_oracle=False)


def _validate_indexer_backend_config(
    indexer_backend: DSAIndexerBackend,
    *,
    index_head_dim: int,
    index_n_heads: int,
) -> None:
    """Validate the DeepGEMM FP8 Indexer contract."""

    if indexer_backend != "deep_gemm_fp8":
        return
    if index_head_dim != 128:
        raise ValueError(f"deep_gemm_fp8 GLM-5.2 Indexer requires index_head_dim=128, got {index_head_dim}")
    from xtuner.v1.ops.sparse_mla._lmdeploy_fp8_index import DEEPGEMM_MQA_SUPPORTED_HEADS

    if index_n_heads not in DEEPGEMM_MQA_SUPPORTED_HEADS:
        raise ValueError(
            "deep_gemm_fp8 Indexer requires a head count supported by DeepGEMM's contiguous MQA "
            f"({sorted(DEEPGEMM_MQA_SUPPORTED_HEADS)}), got {index_n_heads}"
        )


def _validate_query_chunk_size(value: int | None, backend: str, *, field_name: str) -> None:
    if value is not None and (isinstance(value, bool) or not isinstance(value, int) or value <= 0):
        raise ValueError(f"{field_name} must be a positive integer, got {value!r}")
    if value is not None and backend not in ("tilelang", "cudnn_dsa", "flash_mla", "tilelang_deepselect"):
        raise ValueError("query-chunk Indexer selection requires a TileLang selector")


class DSAIndexer(nn.Module):
    def __init__(
        self,
        *,
        hidden_size: int,
        q_lora_rank: int,
        qk_rope_head_dim: int,
        index_head_dim: int,
        index_n_heads: int,
        index_topk: int,
        indexer_backend: DSAIndexerBackend = "torch",
        topk_query_chunk_size: int | None = None,
    ):
        super().__init__()
        self.qk_rope_head_dim = qk_rope_head_dim
        self.index_head_dim = index_head_dim
        self.index_n_heads = index_n_heads
        self.index_topk = index_topk
        self.indexer_backend = indexer_backend
        _validate_query_chunk_size(topk_query_chunk_size, indexer_backend, field_name="topk_query_chunk_size")
        self.topk_query_chunk_size = topk_query_chunk_size
        self.dsa_topk_indices_func: DSATopKIndicesProtocol = _resolve_production_dsa_indexer_op(indexer_backend)
        # wq_b.weight: [index_n_heads * index_head_dim, q_lora_rank]
        self.wq_b = build_linear(q_lora_rank, index_n_heads * index_head_dim, bias=False)
        # wk.weight: [index_head_dim, hidden_size]
        self.wk = build_linear(hidden_size, index_head_dim, bias=False)
        self.k_norm = LayerNorm(index_head_dim, eps=1e-6)
        # weights_proj.weight: [index_n_heads, hidden_size]
        self.weights_proj = build_linear(hidden_size, index_n_heads, bias=False)

    def forward(
        self,
        hidden_states: torch.Tensor,
        q_resid: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        seq_ctx: SequenceContext,
    ) -> DSAIndexerOutput:
        """Compute DSA top-k indices for each local query token.

        Shapes use ``S`` for the local sequence length and ``S_g`` for the
        SP-gathered global KV length. Numbers below follow GLM-5.2 defaults
        (``q_lora_rank=2048``, ``hidden_size=6144``, ``index_n_heads=32``,
        ``index_head_dim=128``, ``index_topk=K``).

        Data flow::

            q_resid (1,S,2048) ──wq_b──► q (1,S,32,128) ──RoPE(pe)──► q
            hidden  (1,S,6144) ──wk+norm► k (1,S,128)   ──RoPE(pe)──► k
                                                                      │
                                                                      ├─SP gather──► k (1,S_g,128)
            hidden ──────────weights_proj─────────────────────────────► weights (1,S,32)
                                                                      │
                                                           dsa_topk(q, k, weights)
                                                                      │
                                                                      ▼
                                                           topk_indices (S, 1, K)
        """
        # hidden_states: [bsz, S, hidden_size]
        # q_resid: [bsz, S, q_lora_rank]
        bsz, seq_len, _ = hidden_states.shape

        # q: [bsz, S, Ni, Di]
        q = self.wq_b(q_resid).view(bsz, seq_len, self.index_n_heads, self.index_head_dim)
        # q_pe: [bsz, S, Ni, Dr] -> [bsz, Ni, S, Dr]; q_nope: [bsz, S, Ni, Di - Dr]
        q_pe, q_nope = torch.split(q, [self.qk_rope_head_dim, self.index_head_dim - self.qk_rope_head_dim], dim=-1)
        q_pe = q_pe.transpose(1, 2)

        # k: [bsz, S, Di]
        k = self.k_norm(self.wk(hidden_states))
        # k_pe: [bsz, S, Dr] -> [bsz, 1, S, Dr]; k_nope: [bsz, S, Di - Dr]
        k_pe, k_nope = torch.split(k, [self.qk_rope_head_dim, self.index_head_dim - self.qk_rope_head_dim], dim=-1)
        k_pe = k_pe.view(bsz, seq_len, 1, self.qk_rope_head_dim).transpose(1, 2)

        # GLM-MoE-DSA applies interleaved RoPE in the indexer, matching HF PR #46842.
        cos, sin = position_embeddings
        q_pe, k_pe = mla_apply_rotary_pos_emb(q_pe, k_pe, cos, sin)
        # q_pe: [bsz, S, Ni, Dr]; k_pe: [bsz, S, Dr]
        q_pe = q_pe.transpose(1, 2)
        k_pe = k_pe.transpose(1, 2).squeeze(2)

        # q: [bsz, S, Ni, Di]; k: [bsz, S, Di]
        q = torch.cat([q_pe, q_nope], dim=-1)
        k = torch.cat([k_pe, k_nope], dim=-1)
        # weights: [bsz, S, Ni]
        weights = self.weights_proj(hidden_states).float()

        # Index Q 按 query token 保持分片，只有 K 需要全局 gather。
        # k: [bsz, S_g, Di]
        k = gather_for_sequence_parallel(k, dim=1, sp_mesh=seq_ctx.sequence_parallel_mesh)
        # returns topk_indices: [S, 1, K]
        active_indexer = self.dsa_topk_indices_func
        if use_hf_oracle():
            oracle_op = getattr(active_indexer, "oracle_op", None)
            if callable(oracle_op):
                active_indexer = cast(DSATopKIndicesProtocol, oracle_op())
        dsa_topk_ids = active_indexer(
            q,
            k,
            weights,
            seq_ctx,
            index_head_dim=self.index_head_dim,
            index_topk=self.index_topk,
            query_chunk_size=self.topk_query_chunk_size,
        )
        dsa_topk_ids = dsa_topk_ids.to(torch.int32).contiguous()
        return {"dsa_topk_ids": dsa_topk_ids}


class DSAMLAConfig(MLAConfig):
    index_topk: int
    index_head_dim: int
    index_n_heads: int
    index_topk_freq: int = 1
    index_skip_topk_offset: int = 0
    indexer_rope_interleave: bool = True
    indexer_types: list[str] | None = None
    # The SparseMLA forward and the indexer are independent choices with different backend
    # vocabularies (``flash_mla_cudnn`` is SparseMLA-only), so neither defaults to the other.
    sparse_mla_backend: SparseMLABackend = "tilelang"
    # ``deep_gemm_fp8`` selects the DeepGEMM FP8 MQA score path.
    indexer_backend: DSAIndexerBackend = "tilelang"
    freeze_dsa_indexer: bool = True
    indexer_topk_query_chunk_size: int | None = None

    def build(
        self,
        hidden_size: int,
        layer_type: Literal["full_attention", "sliding_attention"] | None = None,
        layer_idx: int = 0,
        rope_scaling_cfg: RopeScalingConfig | None = None,
        generate_config: GenerateConfig | None = None,
        float8_cfg: Float8Config | None = None,
        op_backend: AttnBackendName | None = None,
        op_cfg: OpBackendConfig | None = None,
    ) -> "DSAMultiLatentAttention":
        if not self.freeze_dsa_indexer:
            raise ValueError("freeze_dsa_indexer=False is not supported until the indexer has a differentiable output")
        indexer_backend = self.indexer_backend
        _validate_indexer_backend_config(
            indexer_backend,
            index_head_dim=self.index_head_dim,
            index_n_heads=self.index_n_heads,
        )
        _validate_query_chunk_size(
            self.indexer_topk_query_chunk_size,
            indexer_backend,
            field_name="indexer_topk_query_chunk_size",
        )
        resolved_sparse_mla: SparseMLABackendName = resolve_backend_choice(
            op_cfg,
            "sparse_mla",
            module_local_choice=self.sparse_mla_backend,
        )
        resolve_dsa_indexer_op(indexer_backend, respect_hf_oracle=False).require_available()
        sparse_mla_op = resolve_sparse_mla_op(resolved_sparse_mla, respect_hf_oracle=False)
        sparse_mla_op.require_available()
        if sparse_mla_op.name in ("tilelang", "cudnn_dsa", "flash_mla"):
            resolve_sparse_mla_op("tilelang", respect_hf_oracle=False).require_available()

        return DSAMultiLatentAttention(
            self,
            hidden_size=hidden_size,
            layer_type=layer_type,
            layer_idx=layer_idx,
            rope_scaling_cfg=rope_scaling_cfg,
            generate_config=generate_config,
            float8_cfg=float8_cfg,
            op_backend=op_backend,
            op_cfg=op_cfg,
        )


class DSAMultiLatentAttention(MultiLatentAttention):
    # DSA indexer/top-k 与稀疏注意力内核在 Dynamo 下含不可追踪断点；由 CompileResolver 自动将外层降级 fullgraph=False
    supports_fullgraph_compile: bool = False
    accepts_carry: ClassVar[bool] = True

    def __init__(
        self,
        config: DSAMLAConfig,
        *,
        hidden_size: int,
        layer_idx: int = 0,
        layer_type: Literal["full_attention", "sliding_attention"] | None = None,
        rope_scaling_cfg: RopeScalingConfig | None = None,
        float8_cfg: Float8Config | None = None,
        generate_config: GenerateConfig | None = None,
        op_backend: AttnBackendName | None = None,
        op_cfg: OpBackendConfig | None = None,
    ):
        super().__init__(
            config,
            hidden_size=hidden_size,
            layer_idx=layer_idx,
            layer_type=layer_type,
            rope_scaling_cfg=rope_scaling_cfg,
            float8_cfg=float8_cfg,
            generate_config=generate_config,
            op_backend=op_backend,
            op_cfg=op_cfg,
        )
        index_topk = config.index_topk
        index_head_dim = config.index_head_dim
        index_n_heads = config.index_n_heads
        index_topk_freq = config.index_topk_freq
        index_skip_topk_offset = config.index_skip_topk_offset
        indexer_rope_interleave = config.indexer_rope_interleave
        indexer_types = config.indexer_types
        sparse_mla_backend: SparseMLABackendName = resolve_backend_choice(
            op_cfg,
            "sparse_mla",
            module_local_choice=config.sparse_mla_backend,
        )
        indexer_backend = config.indexer_backend
        freeze_dsa_indexer = config.freeze_dsa_indexer
        indexer_topk_query_chunk_size = config.indexer_topk_query_chunk_size

        # DSA absorbed MLA reads kv_b_proj.weight directly and reshapes it to
        # (num_heads, qk_nope + v_dim, kv_lora_rank) before two einsums. The
        # current FP8 tensor wrapper only supports views whose last two
        # dimensions are 128-aligned, while GLM-5.2 has qk_nope + v_dim = 448.
        # Keep this projection in bf16 until there is a fused FP8 absorbed MLA
        # path for the direct-weight computation below.
        if self.float8_cfg is not None:
            self.kv_b_proj = build_linear(
                self.kv_lora_rank,
                self.num_attention_heads * (self.q_head_dim - self.qk_rope_head_dim + self.v_head_dim),
                bias=False,
                float8_cfg=None,
            )

        self.index_topk = index_topk
        self.index_head_dim = index_head_dim
        self.index_n_heads = index_n_heads
        self.index_topk_freq = index_topk_freq
        self.index_skip_topk_offset = index_skip_topk_offset
        self.indexer_rope_interleave = indexer_rope_interleave
        self.indexer_types = indexer_types
        self.sparse_mla_backend = sparse_mla_backend
        self.indexer_backend = indexer_backend
        self.freeze_dsa_indexer = freeze_dsa_indexer
        _validate_query_chunk_size(
            indexer_topk_query_chunk_size,
            self.indexer_backend,
            field_name="indexer_topk_query_chunk_size",
        )
        self.indexer_topk_query_chunk_size = indexer_topk_query_chunk_size
        self.sparse_mla_func: SparseMLAProtocol = _resolve_production_sparse_mla_op(sparse_mla_backend)

        if self.q_lora_rank is None:
            raise ValueError("DSA MLA requires q_lora_rank because the indexer consumes q_a_layernorm output.")

        self.source_layer_idx = dsa_topk_source_layer(
            layer_idx=self.layer_idx,
            indexer_types=self.indexer_types,
            index_skip_topk_offset=self.index_skip_topk_offset,
            index_topk_freq=self.index_topk_freq,
        )
        if self.source_layer_idx != self.layer_idx:
            return

        self.indexer = DSAIndexer(
            hidden_size=self.hidden_size,
            q_lora_rank=self.q_lora_rank,
            qk_rope_head_dim=self.qk_rope_head_dim,
            index_head_dim=self.index_head_dim,
            index_n_heads=self.index_n_heads,
            index_topk=self.index_topk,
            indexer_backend=self.indexer_backend,
            topk_query_chunk_size=self.indexer_topk_query_chunk_size,
        )
        if self.freeze_dsa_indexer:
            self.indexer.requires_grad_(False)

    @property
    def sparse_mla_op(self) -> SparseMLAProtocol:
        return self.sparse_mla_func

    @sparse_mla_op.setter
    def sparse_mla_op(self, op: SparseMLAProtocol) -> None:
        self.sparse_mla_func = op

    def get_muon_split_sizes(self) -> dict[nn.Parameter, tuple[int, ...]]:
        """Return the logical row blocks used by GLM MuonSplit."""
        return {
            cast(nn.Parameter, self.q_b_proj.weight): (self.qk_nope_head_dim, self.qk_rope_head_dim)
            * self.num_attention_heads,
            cast(nn.Parameter, self.kv_a_proj_with_mqa.weight): (self.kv_lora_rank, self.qk_rope_head_dim),
            cast(nn.Parameter, self.kv_b_proj.weight): (self.qk_nope_head_dim, self.v_head_dim)
            * self.num_attention_heads,
        }

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        seq_ctx: SequenceContext,
        carry: Glm52DSACarry | torch.Tensor | None = None,
    ) -> AttentionOutput:
        """Absorbed DSA-MLA forward for packed training (``bsz == 1``).

        Shapes use ``S`` for the local sequence length and ``S_g`` for the
        SP-gathered global KV length. Numbers below follow GLM-5.2 defaults
        (``hidden_size=6144``, ``N=64``, ``Rq=2048``, ``Rkv=512``,
        ``Dn=192``, ``Dr=64``, ``Dv=256``, ``Dq=256``, ``K=index_topk``).

        Data flow::

            hidden (1,S,6144)
               ├─ Q-LoRA → q_nope(1,64,S,192), q_pe(1,64,S,64)
               │              │ absorb(w_kc)
               │              └─→ query (S,64,576)
               │
               ├─ KV-LoRA → kv_c(1,S,512), k_pe(1,1,S,64)
               │              └─→ key (S,1,576) ─SP gather→ (S_g,1,576)
               │
               └─ Indexer(q_resid, hidden) ─→ topk (S,1,K)
                                                  │
                                SparseMLA(q, key, topk) → (S,64,512)
                                                  │ absorb^{-1}(w_vc)
                                                  └─→ raw (1,S,16384) → o_proj → (1,S,6144)
        """
        # hidden_states: [bsz, S, hidden_size]
        bsz, q_len, _ = hidden_states.size()
        assert bsz == 1, "DSA MLA training path expects packed batch size 1."
        assert self.q_lora_rank is not None

        # q_a_proj.weight: [Rq, hidden_size]; q_resid: [bsz, S, Rq]
        q_resid = self.q_a_layernorm(self.q_a_proj(hidden_states))
        # q_b_proj.weight: [N * Dq, Rq]; q: [bsz, N, S, Dq]
        q = self.q_b_proj(q_resid).view(bsz, q_len, self.num_attention_heads, self.q_head_dim).transpose(1, 2)
        # q_nope: [bsz, N, S, Dn]; q_pe: [bsz, N, S, Dr]
        q_nope, q_pe = torch.split(q, [self.qk_nope_head_dim, self.qk_rope_head_dim], dim=-1)

        # kv_a_proj_with_mqa.weight: [Rkv + Dr, hidden_size]
        # compressed_kv: [bsz, S, Rkv + Dr]
        compressed_kv = self.kv_a_proj_with_mqa(hidden_states)
        compressed_kv, k_pe = torch.split(compressed_kv, [self.kv_lora_rank, self.qk_rope_head_dim], dim=-1)
        # kv_compressed: [bsz, S, Rkv]; k_pe: [bsz, 1, S, Dr]
        kv_compressed = self.kv_a_layernorm(compressed_kv)
        k_pe = k_pe.view(bsz, q_len, 1, self.qk_rope_head_dim).transpose(1, 2)

        cos, sin = position_embeddings
        q_pe, k_pe = mla_apply_rotary_pos_emb(q_pe, k_pe, cos, sin)

        # kv_b_proj.weight: [N * (Dn + Dv), Rkv]
        if isinstance(self.kv_b_proj.weight, DTensor):
            wkv_b = self.kv_b_proj.weight.to_local()
        else:
            wkv_b = cast(torch.Tensor, self.kv_b_proj.weight)
        # wkv_b: [N, Dn + Dv, Rkv]
        wkv_b = wkv_b.view(self.num_attention_heads, self.qk_nope_head_dim + self.v_head_dim, self.kv_lora_rank)
        # w_kc: [N, Dn, Rkv]; w_vc: [N, Dv, Rkv]
        w_kc, w_vc = torch.split(wkv_b, [self.qk_nope_head_dim, self.v_head_dim], dim=1)

        # query_states: [S, N, Rkv + Dr] = [absorb(q_nope, w_kc), q_pe]
        query_states = _absorbed_query(q_nope.squeeze(0).transpose(0, 1), q_pe.squeeze(0).transpose(0, 1), w_kc)
        # key_states: [bsz, S, Rkv + Dr] -> [S, 1, Rkv + Dr]
        key_states = torch.cat([kv_compressed, k_pe.transpose(1, 2).squeeze(2)], dim=-1)
        key_states = key_states.squeeze(0).unsqueeze(1).contiguous()

        # Keep queries sequence-sharded instead of using MHA's Ulysses layout.
        # DSA has only one compressed KV group, so head-to-sequence all-to-all
        # would first have to replicate that group and would not reduce KV memory.
        # Its top-k is also head-independent: every head shard would need the full
        # [global_seq, 1, topk] cache, plus query/output all-to-all. Gathering only
        # the small compressed KV keeps all heads and the large top-k cache local.
        # key_states: [S_g, 1, Rkv + Dr]
        key_states = gather_for_sequence_parallel(key_states, dim=0, sp_mesh=seq_ctx.sequence_parallel_mesh)

        # A source layer computes IDs once; shared layers receive the source's
        # explicit tensor reference via carry (threaded by Glm52StackHooks.before_layer).
        dsa_topk_ids = carry.dsa_topk_ids if isinstance(carry, Glm52DSACarry) else carry
        if dsa_topk_ids is None:
            if not hasattr(self, "indexer"):
                raise RuntimeError(f"DSA shared layer {self.layer_idx} requires dsa_topk_ids.")
            if self.freeze_dsa_indexer:
                with torch.no_grad():
                    indexer_output = reuse_during_recompute(
                        self.indexer,
                        hidden_states,
                        q_resid,
                        position_embeddings,
                        seq_ctx,
                    )
            else:
                indexer_output = self.indexer(
                    hidden_states,
                    q_resid,
                    position_embeddings,
                    seq_ctx,
                )
            dsa_topk_ids = indexer_output["dsa_topk_ids"]
        elif dsa_topk_ids.dtype != torch.int32 or not dsa_topk_ids.is_contiguous():
            raise RuntimeError("dsa_topk_ids must be a contiguous torch.int32 tensor.")

        active_sparse_mla = self.sparse_mla_func
        if use_hf_oracle():
            oracle_op = getattr(active_sparse_mla, "oracle_op", None)
            if callable(oracle_op):
                active_sparse_mla = cast(SparseMLAProtocol, oracle_op())
        sparse_mla_outputs = active_sparse_mla(
            query_states,
            key_states,
            dsa_topk_ids,
            self.softmax_scale,
            value_dim=self.kv_lora_rank,
        )
        # raw_output: [S, N, Rkv]; softmax_lse: [S, N]
        raw_output = sparse_mla_outputs.raw_output
        softmax_lse = sparse_mla_outputs.softmax_lse
        # raw_output: [S, N, Dv] -> [bsz, S, N * Dv]
        raw_output = torch.einsum("shm,hdm->shd", raw_output, w_vc)
        raw_output = raw_output.reshape(bsz, q_len, self.num_attention_heads * self.v_head_dim).contiguous()
        # o_proj.weight: [hidden_size, N * Dv]; projected_output: [bsz, S, hidden_size]
        projected_output = self.o_proj(raw_output)

        return AttentionOutput(
            projected_output=projected_output,
            raw_output=raw_output,
            softmax_lse=softmax_lse,
            layer_extra=dsa_topk_ids,
        )

    @overload  # type: ignore
    def __call__(  # type: ignore
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        seq_ctx: SequenceContext,
        carry: Glm52DSACarry | torch.Tensor | None = None,
    ) -> AttentionOutput: ...

    __call__ = nn.Module.__call__


# The absorbed query is written by opaque custom ops: under torch.compile a strided ``bmm(out=...)`` would be
# functionalized into a GEMM plus a copy, which is exactly the transpose this path avoids.
@torch.library.custom_op("glm52::absorbed_query", mutates_args=())
def _absorbed_query(q_nope: torch.Tensor, q_pe: torch.Tensor, w_kc: torch.Tensor) -> torch.Tensor:
    # q_nope: [S, N, Dn] (a view of q_b_proj's output); q_pe: [S, N, Dr]; w_kc: [N, Dn, Rkv] -> [S, N, Rkv + Dr]
    rank = w_kc.shape[-1]
    query = q_nope.new_empty(q_nope.shape[0], q_nope.shape[1], rank + q_pe.shape[-1])
    # cuBLAS reads each head of q_nope in place and writes it into the attention layout. The einsum + cat path wrote
    # [N, S, Rkv] and then transposed the whole 4.8 GB query at 512K/SP8 (11.2 ms per call, ~1.6 ms this way).
    torch.bmm(q_nope.transpose(0, 1), w_kc, out=query[..., :rank].transpose(0, 1))
    query[..., rank:] = q_pe
    return query


@_absorbed_query.register_fake
def _(q_nope: torch.Tensor, q_pe: torch.Tensor, w_kc: torch.Tensor) -> torch.Tensor:
    return q_nope.new_empty(q_nope.shape[0], q_nope.shape[1], w_kc.shape[-1] + q_pe.shape[-1])


@torch.library.custom_op("glm52::absorbed_query_backward", mutates_args=())
def _absorbed_query_backward(
    grad_query: torch.Tensor, q_nope: torch.Tensor, w_kc: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    grad_absorbed = grad_query[..., : w_kc.shape[-1]].transpose(0, 1)  # [N, S, Rkv]
    grad_q_nope = q_nope.new_empty(q_nope.shape)
    torch.bmm(grad_absorbed, w_kc.transpose(1, 2), out=grad_q_nope.transpose(0, 1))
    grad_w_kc = torch.bmm(q_nope.transpose(0, 1).transpose(1, 2), grad_absorbed)
    return grad_q_nope, grad_w_kc


@_absorbed_query_backward.register_fake
def _(grad_query: torch.Tensor, q_nope: torch.Tensor, w_kc: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    return q_nope.new_empty(q_nope.shape), w_kc.new_empty(w_kc.shape)


def _setup_absorbed_query_context(ctx, inputs, output) -> None:
    q_nope, _, w_kc = inputs
    ctx.save_for_backward(q_nope, w_kc)


def _absorbed_query_grad(ctx, grad_query: torch.Tensor):
    q_nope, w_kc = ctx.saved_tensors
    grad_q_nope, grad_w_kc = _absorbed_query_backward(grad_query, q_nope, w_kc)
    return grad_q_nope, grad_query[..., w_kc.shape[-1] :], grad_w_kc


_absorbed_query.register_autograd(_absorbed_query_grad, setup_context=_setup_absorbed_query_context)
