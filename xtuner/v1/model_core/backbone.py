"""Unified ``TransformerBackbone`` over ``BaseModel[ConfigT]``, ``StackHooks``, ``MoERuntime`` and ``DraftHead``."""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from contextlib import AbstractContextManager, nullcontext
from typing import Any, Literal, cast

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.tensor import DTensor
from typing_extensions import Generic, Self, TypeVar

from xtuner.v1.config import FSDPConfig
from xtuner.v1.data_proto import SequenceContext
from xtuner.v1.loss import AuxLossContext, LMHeadLossContext
from xtuner.v1.model_core.base import DEFAULT_FLOAT8_CFG, BaseModel, ModelOutputs, TorchCompileOption
from xtuner.v1.model_core.checkpointing import unwrap_checkpoint
from xtuner.v1.model_core.compile_resolver import CompileResolver
from xtuner.v1.model_core.moe_runtime import MoERuntime, iter_moe_blocks, iter_moe_ffns
from xtuner.v1.model_core.ports import CheckpointService
from xtuner.v1.model_core.stack_hooks import StackHooks
from xtuner.v1.model_core.types import (
    BalancingContext,
    BatchForwardInfo,
    DataBatchInfo,
    ModelItem,
    MoEConfig,
    MoEModelOutputs,
    TransformerConfig,
    ZContext,
)
from xtuner.v1.module_core.decoder_layer.contract import PositionEmbeddings, Router, RouterResults
from xtuner.v1.module_core.decoder_layer.draft_head import DraftHead, DraftHeadOutput
from xtuner.v1.module_core.decoder_layer.moe_ffn import LayerForwardOutput, MoEFFN, MoEMeshContext
from xtuner.v1.module_core.decoder_layer.residual_connector import ResidualConnector
from xtuner.v1.module_core.decoder_layer.standard_decoder_layer import StandardDecoderLayer
from xtuner.v1.module_core.grouped_linear import MoEBlock
from xtuner.v1.utils import get_device, log_rank0
from xtuner.v1.utils.activation_offload import async_save_on_cpu
from xtuner.v1.utils.dist_utils import get_device_mesh
from xtuner.v1.utils.log_info import ModelForwardExtraLogInfo
from xtuner.v1.utils.router_offload import async_offload_to_cpu


DEVICE = get_device()

ConfigT = TypeVar("ConfigT", bound=TransformerConfig, default=TransformerConfig)
StaticMetaT = TypeVar("StaticMetaT", default=None)
CarryT = TypeVar("CarryT", default=None)


class DecoderLayerDict(nn.ModuleDict):
    """Compact repr for homogeneous decoder stacks without mutating global ``nn.ModuleDict.__repr__``."""

    def __repr__(self) -> str:
        """Return a custom repr for ModuleList that compresses repeated module representations."""

        def _addindent(s_: str, num_spaces: int) -> str:
            split_lines = s_.split("\n")
            if len(split_lines) == 1:
                return s_
            first = split_lines.pop(0)
            indented = "\n".join((num_spaces * " ") + line for line in split_lines)
            return first + "\n" + indented

        list_of_reprs = [repr(item) for item in self.values()]
        if len(list_of_reprs) == 0:
            return self._get_name() + "()"

        start_end_indices = [[0, 0]]
        repeated_blocks = [list_of_reprs[0]]
        for i, r in enumerate(list_of_reprs[1:], 1):
            if r == repeated_blocks[-1]:
                start_end_indices[-1][1] += 1
                continue

            start_end_indices.append([i, i])
            repeated_blocks.append(r)

        lines = []
        main_str = self._get_name() + "("
        for (start_id, end_id), b in zip(start_end_indices, repeated_blocks):
            local_repr = f"({start_id}): {b}"
            if start_id != end_id:
                n = end_id - start_id + 1
                local_repr = f"({start_id}-{end_id}): {n} x {b}"
            local_repr = _addindent(local_repr, 2)
            lines.append(local_repr)

        main_str += "\n  " + "\n  ".join(lines) + "\n"
        main_str += ")"
        return main_str


class DTensorEmbedding(nn.Embedding):
    """FSDP2/EP-safe Embedding unwrapping sharded weight DTensor without runtime MethodType patching."""

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        weight = self.weight.to_local() if isinstance(self.weight, DTensor) else self.weight
        return F.embedding(
            input, weight, self.padding_idx, self.max_norm, self.norm_type, self.scale_grad_by_freq, self.sparse
        )


class TransformerBackbone(BaseModel[ConfigT], Generic[ConfigT, StaticMetaT, CarryT]):
    """Unified Dense / MoE transformer backbone with StackHooks, MoERuntime and DraftHead."""

    config: ConfigT
    layers: nn.ModuleDict
    mtp_block: DraftHead | None
    rotary_emb: nn.Module | nn.ModuleDict | None
    aux_loss: AuxLossContext | None
    moe_runtime: MoERuntime | None
    ep_mesh: DeviceMesh | None
    expert_tp_mesh: DeviceMesh | None
    ep_tp_mesh: DeviceMesh | None
    stack_hooks: StackHooks[StaticMetaT, CarryT]
    offload_stream: torch.cuda.Stream | None

    mtp_layer_cls: type[nn.Module] | None = None
    mtp_block_cls: type[nn.Module] | None = None
    mtp_decoder_layer_type: Literal["full_attention", "sliding_attention", "linear_attention"] | None = None
    mtp_require_share_weights = False
    mtp_require_single_physical = False
    replica_reduce_dtype: torch.dtype | None = None

    def __init__(
        self,
        config: ConfigT,
        *,
        checkpoint_io: CheckpointService | None = None,
    ) -> None:
        super().__init__(config, checkpoint_io=checkpoint_io)
        self._validate_moe_config(config)
        self._init_parallel_meshes(config)
        self.norm = config.build_norm()
        self.lm_head = config.build_head()
        self.layers = self.build_layers(config)
        self.rotary_emb = self.build_rotary_embedding(config)
        self.embed_tokens = self.build_embeddings(config)
        self.mtp_block = self._build_optional_mtp_block(config)
        self._configure_model_specific_layers()
        self.stack_hooks = self._build_stack_hooks()
        self.offload_stream = torch.cuda.Stream() if torch.cuda.is_available() else None
        if isinstance(config, MoEConfig):
            self.aux_loss = config.aux_loss_cfg.build(
                n_routed_experts=config.n_routed_experts,
                num_experts_per_tok=config.num_experts_per_tok,
            )
            self.moe_runtime = MoERuntime(self, ep_size=config.ep_size, expert_tp_size=config.expert_tp_size)
            self.moe_runtime.validate_ep_divisibility()
        else:
            self.aux_loss = None
            self.moe_runtime = MoERuntime(self) if (iter_moe_blocks(self) or iter_moe_ffns(self)) else None

        if config.tie_head:
            self.lm_head.weight = self.embed_tokens.weight
        if config.freeze_backbone:
            # 预留接缝：冻结主干草稿训练与多类型 DraftHead 扩展点（True 时冻结 embed/layers/norm/lm_head 并走 no_grad；默认 False 不冻结）
            for mod in (self.embed_tokens, self.layers, self.norm, self.lm_head):
                mod.requires_grad_(False)
        # BaseModel.__init__ 在 self.layers 构建前首次解析 _compile_cfg；layers 就绪后重解以纳入残差 default_compile_targets
        self._compile_cfg = self._compiler.resolve_compile_cfg(self.config)
        self._init_load_spec()
        self._maybe_enable_compile(self.compile_cfg)

    def _validate_moe_config(self, config: ConfigT) -> None:
        if not isinstance(config, MoEConfig) or config.dispatcher != "agrs":
            return
        if config.expert_tp_size > 1:
            raise NotImplementedError("AGRS with ExpertTP is not supported")
        assert getattr(config.router, "use_grouped_router", False), "AGRS dispatcher requires grouped router"
        assert config.ep_size == getattr(config.router, "router_n_groups", None) == 8, (
            "Currently, AGRS dispatcher requires ep_size and router_n_groups to be 8"
        )

    def _init_parallel_meshes(self, config: ConfigT) -> None:
        ep_size = getattr(config, "ep_size", 1) or 1
        expert_tp_size = getattr(config, "expert_tp_size", 1) or 1
        self.ep_mesh = None
        self.expert_tp_mesh = None
        self.ep_tp_mesh = None
        if ep_size <= 1 and expert_tp_size <= 1:
            return
        world_size = dist.get_world_size()
        fsdp_size = world_size // (ep_size * expert_tp_size)
        prefix = config.mesh_prefix
        if expert_tp_size > 1:
            mesh = get_device_mesh(
                DEVICE,
                (fsdp_size, ep_size, expert_tp_size),
                mesh_dim_names=(f"{prefix}.dp", f"{prefix}.ep", f"{prefix}.etp"),
            )
            self.ep_mesh = mesh[f"{prefix}.ep"]
            self.expert_tp_mesh = mesh[f"{prefix}.etp"]
            self.ep_tp_mesh = mesh[f"{prefix}.ep", f"{prefix}.etp"]
        else:
            mesh = get_device_mesh(
                DEVICE,
                (fsdp_size, ep_size),
                mesh_dim_names=(f"{prefix}.dp", f"{prefix}.ep"),
            )
            self.ep_mesh = mesh[f"{prefix}.ep"]

    def _build_optional_mtp_block(self, config: ConfigT) -> DraftHead | None:
        mtp_config = config.mtp_config
        if mtp_config is None:
            return None
        mtp_block = self.build_mtp_block(config)
        if not isinstance(config, MoEConfig) or bool(getattr(mtp_config, "frozen", False)):
            mtp_block.requires_grad_(False)
        return mtp_block

    def _configure_model_specific_layers(self) -> None:
        return None

    def _build_stack_hooks(self) -> StackHooks[Any, Any]:
        return StackHooks()

    def build_embeddings(self, config: ConfigT) -> nn.Embedding:
        return DTensorEmbedding(config.vocab_size, config.hidden_size, config.pad_token_id)

    def _build_layer_attention(self, config: TransformerConfig, layer_idx: int, layer_type: str) -> nn.Module:
        if layer_type == "linear_attention":
            attention_config = config.linear_attention
            assert attention_config is not None, (
                f"linear_attention config must be provided for linear_attention layer {layer_idx}"
            )
            return attention_config.build(
                hidden_size=config.hidden_size,
                layer_type=None,
                layer_idx=layer_idx,
                rope_scaling_cfg=config.rope_scaling_cfg,
                generate_config=config.generate_config,
                float8_cfg=config.float8_cfg,
                op_cfg=config.op_cfg,
            )
        if layer_type not in ("full_attention", "sliding_attention"):
            raise ValueError(f"Unsupported layer type {layer_type} at layer {layer_idx}")
        return config.attention.build(
            hidden_size=config.hidden_size,
            layer_type=layer_type,
            layer_idx=layer_idx,
            rope_scaling_cfg=config.rope_scaling_cfg,
            generate_config=config.generate_config,
            float8_cfg=config.float8_cfg,
            op_cfg=config.op_cfg,
        )

    def _build_layer_ffn(self, config: TransformerConfig, layer_idx: int, is_moe: bool) -> nn.Module:
        if not is_moe:
            return config.to_dense_mlp_config().build(float8_cfg=config.float8_cfg)
        mlp_cfg = config.to_moe_ffn_config() if isinstance(config, MoEConfig) else None
        assert mlp_cfg is not None, "MoE layer requires a MoEConfig"
        mlp = mlp_cfg.build(
            layer_idx=layer_idx,
            ep_mesh=self.ep_mesh,
            expert_tp_mesh=self.expert_tp_mesh,
            ep_tp_mesh=self.ep_tp_mesh,
            float8_cfg=config.float8_cfg,
            generate_config=config.generate_config,
            op_cfg=config.op_cfg,
        )
        if getattr(config, "freeze_routers", False):
            mlp.gate.requires_grad_(False)
            mlp.gate.eval()
        return mlp

    def _build_layer_residuals(
        self, config: TransformerConfig, layer_idx: int
    ) -> tuple[ResidualConnector | None, ResidualConnector | None]:
        return None, None

    def _uses_custom_layer_hooks(self) -> bool:
        return (
            type(self)._build_layer_attention is not TransformerBackbone._build_layer_attention
            or type(self)._build_layer_ffn is not TransformerBackbone._build_layer_ffn
            or type(self)._build_layer_residuals is not TransformerBackbone._build_layer_residuals
        )

    def _build_custom_decoder_layer(
        self, config: TransformerConfig, layer_idx: int, layer_type: str, *, is_moe: bool
    ) -> StandardDecoderLayer:
        # 兼容旧模型钩子覆写（GPT-OSS sink attention / GLM-5.3 mHC 残差），待 Wave 4 迁入 config.layer_config
        layer_config = config.layer_config(layer_idx, layer_type, is_moe=is_moe)
        attention = self._build_layer_attention(config, layer_idx, layer_type)
        mlp = self._build_layer_ffn(config, layer_idx, is_moe)
        attn_residual, ffn_residual = self._build_layer_residuals(config, layer_idx)
        return StandardDecoderLayer(
            layer_idx=layer_idx,
            layer_type=layer_type,
            attention=attention,
            mlp=mlp,
            input_layernorm=layer_config.norm_cfg.build(hidden_size=config.hidden_size, op_cfg=config.op_cfg),
            post_attention_layernorm=layer_config.norm_cfg.build(hidden_size=config.hidden_size, op_cfg=config.op_cfg),
            attn_residual=attn_residual,
            ffn_residual=ffn_residual,
        )

    def _build_decoder_layer(
        self,
        config: TransformerConfig,
        layer_idx: int,
        layer_type: str,
        *,
        is_moe: bool | None = None,
        is_mtp: bool = False,
    ) -> StandardDecoderLayer:
        if is_moe is None:
            is_moe = isinstance(config, MoEConfig) and (is_mtp or layer_idx >= config.first_k_dense_replace)
        if self._uses_custom_layer_hooks():
            return self._build_custom_decoder_layer(config, layer_idx, layer_type, is_moe=is_moe)
        layer_config = config.layer_config(layer_idx, layer_type, is_moe=is_moe)
        mesh_ctx = (
            MoEMeshContext(ep_mesh=self.ep_mesh, expert_tp_mesh=self.expert_tp_mesh, ep_tp_mesh=self.ep_tp_mesh)
            if is_moe
            else None
        )
        layer = layer_config.build(
            hidden_size=config.hidden_size,
            layer_idx=layer_idx,
            layer_type=layer_type,
            float8_cfg=config.float8_cfg,
            mesh_ctx=mesh_ctx,
            generate_config=config.generate_config,
            rope_scaling_cfg=config.rope_scaling_cfg,
            op_cfg=config.op_cfg,
        )
        if is_moe and getattr(config, "freeze_routers", False) and isinstance(layer.mlp, MoEFFN):
            layer.mlp.gate.requires_grad_(False)
            layer.mlp.gate.eval()
        return layer

    def build_layers(self, config: ConfigT) -> nn.ModuleDict:
        # 让 layers 是一个 nn.ModuleDict 方便做 pipeline parallel 的参数切分，
        # 这样可以保证部分 layer 被切掉后，idx 保持不变
        layers = DecoderLayerDict()
        layer_types = cast(list[str], config.layers_type)
        for layer_idx in range(config.num_hidden_layers):
            layer_type = layer_types[layer_idx]
            layers[str(layer_idx)] = self._build_decoder_layer(config, layer_idx, layer_type)
            if getattr(config, "freeze_routers", False) and (
                not isinstance(config, MoEConfig) or layer_idx >= config.first_k_dense_replace
            ):
                log_rank0.info(f"Freeze MoE Router in layer {layer_idx}")
        return layers

    def build_mtp_block(self, config: ConfigT) -> DraftHead:
        mtp_config = config.mtp_config
        assert mtp_config is not None, "mtp_config must be provided"
        is_moe = isinstance(config, MoEConfig)
        if not is_moe:
            if not bool(getattr(mtp_config, "frozen", False)):
                raise ValueError("Dense MTP requires frozen=True")
            if int(getattr(mtp_config, "num_layers", 0)) < 1:
                raise ValueError("Dense MTP requires a positive num_layers")
        if self.mtp_require_share_weights and not (
            bool(getattr(mtp_config, "share_weights", False)) and int(getattr(mtp_config, "num_layers", 0)) > 0
        ):
            raise ValueError(
                "GLM-5.3-Flash requires one shared physical MTP layer (layers.45) and positive logical depth."
            )
        if (
            self.mtp_require_single_physical
            and not bool(getattr(mtp_config, "share_weights", False))
            and int(getattr(mtp_config, "num_layers", 0)) > 1
        ):
            raise ValueError("MTP layout requires a single physical MTP layer")
        layer_types = cast(list[str], config.layers_type)
        layer_type = self.mtp_decoder_layer_type or layer_types[config.num_hidden_layers - 1]

        def _build_decoder_layer(layer_offset: int) -> nn.Module:
            return self._build_decoder_layer(
                config,
                config.num_hidden_layers + layer_offset,
                layer_type,
                is_moe=is_moe,
                is_mtp=True,
            )

        return mtp_config.build(
            config,
            build_decoder_layer=_build_decoder_layer,
            mtp_layer_cls=self.mtp_layer_cls,
            mtp_block_cls=self.mtp_block_cls,
            op_cfg=config.op_cfg,
        )

    def fully_shard(self, fsdp_config: FSDPConfig, *, materialize_device: torch.device | str | None = None) -> Self:
        return self._fsdp.shard_backbone(fsdp_config, materialize_device=materialize_device)

    @property
    def _mtp_training_enabled(self) -> bool:
        mtp_config = self.config.mtp_config
        return self.mtp_block is not None and mtp_config is not None and not bool(getattr(mtp_config, "frozen", False))

    def get_draft_head(self) -> DraftHead | None:
        # 预留接缝：冻结主干草稿训练与多类型 DraftHead 扩展点（统一串行 MTPBlock 与并行 DSpark 草稿头，经无状态 StackHooks.extract_draft_context 传递主干特征）
        return self.mtp_block

    def iter_moe_blocks(self, root: nn.Module | None = None) -> list[tuple[str, MoEBlock]]:
        return iter_moe_blocks(root if root is not None else self)

    def iter_moe_ffns(self, root: nn.Module | None = None) -> list[tuple[str, MoEFFN]]:
        return iter_moe_ffns(root if root is not None else self)

    def freeze_routers(self, freeze: bool = True) -> None:
        if self.moe_runtime is not None:
            self.moe_runtime.freeze_routers(freeze)
            return
        for module in self.modules():
            if isinstance(module, MoEFFN):
                module.gate.requires_grad_(not freeze)
                if freeze:
                    module.gate.eval()

    @torch.no_grad()
    def init_weights(self) -> None:
        super().init_weights()
        # This persistent buffer is loaded from pretrained checkpoints, but the
        # from-scratch path must initialize it after meta tensors are materialized.
        for module in self.modules():
            if isinstance(module, Router):
                module.reset_router_buffers()

    @property
    def need_update_bias(self) -> bool:
        return self.moe_runtime is not None and self.moe_runtime.need_update_bias(self)

    @torch.no_grad()
    def update_bias(self, total_expert_counts_pre_iter: torch.Tensor, expected_loads: torch.Tensor) -> None:
        """Implementation for the following paper:
        Auxiliary-Loss-Free Load Balancing Strategy for Mixture-of-Experts
        https://arxiv.org/abs/2408.15664
        """
        assert self.moe_runtime is not None
        self.moe_runtime.update_bias(total_expert_counts_pre_iter, expected_loads)

    def cal_grad_norm(self, grads: list[DTensor], dtype: torch.dtype = torch.float32):
        if getattr(self.config, "expert_tp_size", 1) <= 1:
            return super().cal_grad_norm(grads, dtype=dtype)
        return self._fsdp.cal_grad_norm_expert_tp(grads, dtype=dtype)

    @torch.no_grad()
    def scale_and_reduce_grad(self) -> None:
        if self.moe_runtime is not None:
            self.moe_runtime.scale_and_reduce_grad(self)
        else:
            super().scale_and_reduce_grad()

    def destroy_runtime_resources(self) -> None:
        if self.moe_runtime is not None:
            self.moe_runtime.destroy()

    def build_loss_ctx_batch(
        self, data_batch: list[dict[str, Any]], sp_mesh: DeviceMesh | None = None
    ) -> list[dict[str, Any]]:
        res = super().build_loss_ctx_batch(data_batch, sp_mesh)
        if self.aux_loss is None:
            return res
        assert self.moe_runtime is not None
        return cast(list[dict[str, Any]], self.moe_runtime.build_loss_ctx_batch(data_batch, sp_mesh, res))

    def pre_micro_batch_forward(self, data_batches: Sequence[ModelItem]) -> DataBatchInfo:
        # Record received tokens only between pre/post of a train step, so forward-only calls (e.g. RL logprob)
        # never leak into the next step's EP load metrics.
        if self.moe_runtime is not None:
            self.moe_runtime.begin_step_load_tracking()
        return super().pre_micro_batch_forward(data_batches)

    def post_micro_batch_forward(self, batch_outputs: Sequence[ModelOutputs]) -> BatchForwardInfo:
        base_info = super().post_micro_batch_forward(batch_outputs)
        if self.aux_loss is None or self.moe_runtime is None:
            return base_info
        return self.moe_runtime.finalize_step_metrics(cast(Sequence[MoEModelOutputs], batch_outputs), base_info)

    @property
    def default_compile_cfg(self) -> dict[str, TorchCompileOption]:
        raw: dict[Any, Any] = {
            StandardDecoderLayer._forward_non_moe: TorchCompileOption(fullgraph=True),
            StandardDecoderLayer._before_mlp: TorchCompileOption(fullgraph=True),
            StandardDecoderLayer._after_mlp: TorchCompileOption(fullgraph=True),
            MoEFFN.route: TorchCompileOption(fullgraph=True),
            MoEFFN.shared_experts_forward: TorchCompileOption(fullgraph=True),
            MoEFFN._combine_epilogue: TorchCompileOption(fullgraph=True),
            MoEBlock.forward: TorchCompileOption(fullgraph=True),
            **DEFAULT_FLOAT8_CFG,
        }
        layers = getattr(self, "layers", None)
        if layers is not None:
            for layer in layers.values():
                for res in (getattr(layer, "attn_residual", None), getattr(layer, "ffn_residual", None)):
                    if isinstance(res, ResidualConnector):
                        raw.update(res.default_compile_targets())
        return CompileResolver.normalize_compile_cfg(raw)

    def forward(
        self,
        seq_ctx: SequenceContext | list[SequenceContext],
        loss_ctx: Any = None,
        return_router_logits: bool = False,
    ) -> ModelOutputs:
        if isinstance(seq_ctx, SequenceContext):
            return self._forward(seq_ctx, loss_ctx, return_router_logits=return_router_logits)
        assert isinstance(loss_ctx, list) and len(loss_ctx) == len(seq_ctx), (
            "seq_ctx_list and loss_ctx_list must be lists of the same length"
        )
        return self._micro_batch_forward(
            seq_ctx_list=seq_ctx, loss_ctx_list=loss_ctx, return_router_logits=return_router_logits
        )

    def _forward(
        self,
        seq_ctx: SequenceContext,
        loss_ctx: Any,
        return_router_logits: bool = False,
    ) -> ModelOutputs:
        return self._forward_single(seq_ctx, loss_ctx, return_router_logits=return_router_logits)

    def _micro_batch_forward(
        self,
        seq_ctx_list: list[SequenceContext],
        loss_ctx_list: Any,
        return_router_logits: bool = False,
    ) -> ModelOutputs:
        return self._forward_domino(seq_ctx_list, loss_ctx_list, return_router_logits=return_router_logits)

    def _needs_isolated_embed_storage(
        self, seq_ctx: SequenceContext | None = None, *, is_domino: bool = False
    ) -> bool:
        del seq_ctx, is_domino
        return bool(int(os.getenv("XTUNER_ACTIVATION_OFFLOAD", "0")) == 1)

    def _embed_inputs(self, seq_ctx: SequenceContext, *, is_domino: bool = False) -> torch.Tensor:
        # 优先消费 inputs_embeds 同时保留 seq_ctx.input_ids；activation_offload 原地 resize_(0) 时必须 clone 隔离存储
        if seq_ctx.inputs_embeds is not None:
            hidden_states = (
                seq_ctx.inputs_embeds.clone()
                if self._needs_isolated_embed_storage(seq_ctx, is_domino=is_domino)
                else seq_ctx.inputs_embeds
            )
            return hidden_states
        if seq_ctx.input_ids is None:
            raise ValueError("Either input_ids or inputs_embeds must be provided in SequenceContext")
        return self.embed_tokens(seq_ctx.input_ids)

    def _resolve_pos_emb(
        self,
        layer_idx: int,
        hidden_states: torch.Tensor,
        seq_ctx: SequenceContext,
        cache: dict[str, PositionEmbeddings | None],
        layer: nn.Module | None = None,
    ) -> PositionEmbeddings | None:
        # 预留接缝：多套/无 RoPE 扩展点（支持单 RotaryEmbedding、按 layer_type 索引的 ModuleDict 或 None/NoPE，消除每层硬编码单 RoPE 假设）
        if self.rotary_emb is None:
            return None
        if isinstance(self.rotary_emb, nn.ModuleDict):
            raw_layer = unwrap_checkpoint(layer) if layer is not None else None
            ltype = getattr(raw_layer, "layer_type", None)
            layer_types = getattr(self.config, "layers_type", None)
            config_ltype = layer_types[layer_idx] if layer_types is not None and layer_idx < len(layer_types) else None
            explicit_type = ltype if ltype not in (None, "", "default") else config_ltype
            if explicit_type not in (None, "", "default"):
                key = cast(str, explicit_type)
                # 显式层类型为 NoPE 或未知类型时不得回退 default RoPE
                if key.lower() in ("nope", "none"):
                    return None
                if key not in self.rotary_emb:
                    return None
            elif "default" in self.rotary_emb:
                key = "default"
            else:
                return None
            if key not in cache:
                cache[key] = self.rotary_emb[key](hidden_states, seq_ctx.position_ids)
            return cache[key]
        if "default" not in cache:
            cache["default"] = self.rotary_emb(hidden_states, seq_ctx.position_ids)
        return cache["default"]

    def _saved_tensors_offload_ctx(self, block_idx: int, tensors: list[torch.Tensor]) -> AbstractContextManager[None]:
        if not tensors:
            return nullcontext()
        if self.offload_stream is None:
            self.offload_stream = torch.cuda.Stream()
        data_ptrs = {tensor.data_ptr() for tensor in tensors}
        return async_save_on_cpu(
            h2d_stream=self.offload_stream,
            d2h_stream=self.offload_stream,
            block_idx=block_idx,
            group="text",
            custom_check_fn=lambda tensor: tensor.data_ptr() in data_ptrs,
            prefetch=True,
            reserve_pin_memory=True,
        )

    def _layer_offload_tensors(
        self,
        layer_idx: int,
        hidden_states: torch.Tensor | list[torch.Tensor],
        extra_offload_tensors: list[torch.Tensor],
    ) -> list[torch.Tensor]:
        offload_tensors: list[torch.Tensor] = []
        first_k = getattr(self.config, "first_k_dense_replace", 0)
        if layer_idx >= first_k and int(os.getenv("XTUNER_ACTIVATION_OFFLOAD", "0")) == 1:
            offload_tensors.extend(hidden_states if isinstance(hidden_states, list) else [hidden_states])
        offload_tensors.extend(extra_offload_tensors)
        return offload_tensors

    def _maybe_offload_router(self, tensor: torch.Tensor) -> torch.Tensor:
        if getattr(self.config, "router_async_offload", False):
            if self.offload_stream is None and torch.cuda.is_available():
                self.offload_stream = torch.cuda.Stream()
            assert self.offload_stream is not None
            return async_offload_to_cpu(tensor, self.offload_stream)
        return tensor

    def _prepare_domino_inputs(
        self, seq_ctx_list: list[SequenceContext]
    ) -> tuple[list[torch.Tensor], list[PositionEmbeddings | None], list[dict[str, PositionEmbeddings | None]]]:
        inputs_embeds_first = seq_ctx_list[0].inputs_embeds is not None
        if inputs_embeds_first:
            cat_hidden_states = torch.cat([cast(torch.Tensor, ctx.inputs_embeds) for ctx in seq_ctx_list], dim=1)
        elif seq_ctx_list[0].input_ids is not None:
            cat_input_ids = torch.cat([cast(torch.Tensor, ctx.input_ids) for ctx in seq_ctx_list], dim=1)
            cat_hidden_states = self.embed_tokens(cat_input_ids)
        else:
            raise AssertionError("Either inputs_embeds or input_ids must be provided in SequenceContext")
        cat_position_ids = torch.cat([cast(torch.Tensor, ctx.position_ids) for ctx in seq_ctx_list], dim=-1)
        pos_caches: list[dict[str, PositionEmbeddings | None]] = [{} for _ in seq_ctx_list]
        if self.rotary_emb is not None and not isinstance(self.rotary_emb, nn.ModuleDict):
            cat_pos = self.rotary_emb(cat_hidden_states, cat_position_ids)
            position_embeddings_list: list[PositionEmbeddings | None] = list(
                zip(cat_pos[0].chunk(len(seq_ctx_list), dim=1), cat_pos[1].chunk(len(seq_ctx_list), dim=1))
            )
        else:
            position_embeddings_list = [
                self._resolve_pos_emb(0, h, ctx, pos_caches[mb])
                for mb, (h, ctx) in enumerate(zip(cat_hidden_states.chunk(len(seq_ctx_list), dim=1), seq_ctx_list))
            ]
        hidden_states_list = list(cat_hidden_states.chunk(len(seq_ctx_list), dim=1))
        first_k = getattr(self.config, "first_k_dense_replace", 0)
        if first_k == 0 or inputs_embeds_first or os.getenv("XTUNER_ACTIVATION_OFFLOAD", "0") == "1":
            hidden_states_list = [h.clone() for h in hidden_states_list]
        return hidden_states_list, position_embeddings_list, pos_caches

    def _backbone_no_grad_ctx(self, seq_ctx: SequenceContext | list[SequenceContext]) -> AbstractContextManager[Any]:
        """Disable gradients on the frozen backbone unless external inputs require them."""
        if not self.config.freeze_backbone:
            return nullcontext()
        backbone_params = (
            p for mod in (self.embed_tokens, self.layers, self.norm, self.lm_head) for p in mod.parameters()
        )
        if any(p.requires_grad for p in backbone_params):
            return nullcontext()
        ctxs = seq_ctx if isinstance(seq_ctx, list) else [seq_ctx]
        # 视觉/外部 inputs_embeds 需要梯度时必须保留主干反向通路（如 VL freeze_text=True, freeze_vision=False）
        if any(s.inputs_embeds is not None and s.inputs_embeds.requires_grad for s in ctxs):
            return nullcontext()
        return torch.no_grad()

    def _decoder_stack(
        self,
        *,
        hidden_states: torch.Tensor,
        position_embeddings: PositionEmbeddings | None,
        seq_ctx: SequenceContext,
        output: dict[str, Any],
        keep_router: bool,
        balancing_ctx: BalancingContext,
        z_ctx: ZContext,
        nonpad_indices: torch.Tensor | None,
        non_pad_token: int,
        num_tokens_global: torch.Tensor | None,
        z_world_size: int,
        pos_cache: dict[str, PositionEmbeddings | None] | None = None,
    ) -> tuple[torch.Tensor, StaticMetaT | None, CarryT | None]:
        hooks = self.stack_hooks
        hidden_states, static_meta, carry = hooks.before_stack(hidden_states, seq_ctx)
        offload_block_idx = 0
        pos_cache = pos_cache if pos_cache is not None else {}
        if position_embeddings is not None and not isinstance(self.rotary_emb, nn.ModuleDict):
            pos_cache["default"] = position_embeddings
        seen_keys: set[str] = set()

        for step_idx, key in enumerate(hooks.layer_schedule(list(self.layers.keys()))):
            decoder_layer = self.layers[key]
            layer_idx = int(key)
            r_key = f"layer{key}" if key not in seen_keys else f"layer{key}_step{step_idx}"
            seen_keys.add(key)
            l_ctx = hooks.build_layer_ctx(layer_idx, static_meta, carry)
            extra_offload = hooks.offload_tensors_for_layer(step_idx, hidden_states, carry)
            offload_tensors = self._layer_offload_tensors(step_idx, hidden_states, extra_offload)

            layer_pos_emb: PositionEmbeddings | None = position_embeddings
            if self.rotary_emb is None or isinstance(self.rotary_emb, nn.ModuleDict):
                layer_pos_emb = self._resolve_pos_emb(layer_idx, hidden_states, seq_ctx, pos_cache, decoder_layer)
            with self._saved_tensors_offload_ctx(offload_block_idx, offload_tensors):
                kwargs: dict[str, Any] = {"position_embeddings": layer_pos_emb, "seq_ctx": seq_ctx}
                if l_ctx is not None:
                    kwargs["layer_ctx"] = l_ctx
                raw_results = decoder_layer(hidden_states, **kwargs)
            if offload_tensors:
                # GetCnt 预取键写死 block_idx - 1，必须只在非空 offload 窗口后递增稠密 0-based 序号
                offload_block_idx += 1
            assert isinstance(raw_results, LayerForwardOutput), (
                f"Layer {key} must return LayerForwardOutput, got {type(raw_results)}"
            )
            out = raw_results
            hidden_states = out.hidden_states
            rr = out.router_results
            if rr is not None and self.aux_loss is not None:
                router_logits = rr["logits"]
                router_weights = rr["router_weights"]
                router_topk_ids = rr["topk_ids"]
                if keep_router and isinstance(output.get("router_logits"), dict):
                    output["router_logits"][r_key] = self._maybe_offload_router(router_logits)
                    if isinstance(output.get("router_weights"), dict):
                        output["router_weights"][r_key] = self._maybe_offload_router(router_weights)
                assert nonpad_indices is not None
                assert self.moe_runtime is not None
                hidden_states = self.moe_runtime.accumulate_layer_router(
                    hidden_states,
                    {"logits": router_logits, "router_weights": router_weights, "topk_ids": router_topk_ids},
                    nonpad_indices=nonpad_indices,
                    balancing_ctx=balancing_ctx,
                    z_ctx=z_ctx,
                    num_tokens_local=non_pad_token,
                    num_tokens_global=num_tokens_global,
                    world_size=z_world_size,
                )

            hidden_states, carry = hooks.after_layer(layer_idx, hidden_states, out, static_meta, carry)
            if self.config.return_hidden_states and "hidden_states" in output:
                output["hidden_states"].append(hidden_states)

        return hooks.after_stack(hidden_states, static_meta, carry), static_meta, carry

    def _micro_batch_decoder_stack(
        self,
        *,
        hidden_states_list: list[torch.Tensor],
        position_embeddings_list: list[PositionEmbeddings | None],
        seq_ctx_list: list[SequenceContext],
        router_logits_list: list[dict[str, torch.Tensor]],
        keep_router: bool,
        balancing_ctx: BalancingContext,
        z_ctx: ZContext,
        nonpad_indices: torch.Tensor,
        non_pad_token: int,
        num_tokens_global: torch.Tensor | None,
        z_world_size: int,
        pos_caches: list[dict[str, PositionEmbeddings | None]] | None = None,
    ) -> tuple[list[torch.Tensor], list[StaticMetaT | None], list[CarryT | None]]:
        hooks = self.stack_hooks
        metas: list[StaticMetaT | None] = []
        carries: list[CarryT | None] = []
        before_hiddens: list[torch.Tensor] = []
        for i in range(len(hidden_states_list)):
            h, meta, carry = hooks.before_stack(hidden_states_list[i], seq_ctx_list[i])
            before_hiddens.append(h)
            metas.append(meta)
            carries.append(carry)
        hidden_states_list = before_hiddens

        offload_block_idx = 0
        use_per_layer_pos = isinstance(self.rotary_emb, nn.ModuleDict) or self.rotary_emb is None
        if pos_caches is None:
            pos_caches = [{} for _ in hidden_states_list]
        seen_keys: set[str] = set()

        for step_idx, key in enumerate(hooks.layer_schedule(list(self.layers.keys()))):
            decoder_layer = self.layers[key]
            layer_idx = int(key)
            r_key = f"layer{key}" if key not in seen_keys else f"layer{key}_step{step_idx}"
            seen_keys.add(key)
            l_ctx_list = [
                hooks.build_layer_ctx(layer_idx, metas[i], carries[i]) for i in range(len(hidden_states_list))
            ]
            extra_offload: list[torch.Tensor] = []
            for i in range(len(hidden_states_list)):
                extra_offload.extend(hooks.offload_tensors_for_layer(step_idx, hidden_states_list[i], carries[i]))
            offload_tensors = self._layer_offload_tensors(step_idx, hidden_states_list, extra_offload)

            layer_pos_list: list[PositionEmbeddings | None] = position_embeddings_list
            if use_per_layer_pos:
                layer_pos_list = [
                    self._resolve_pos_emb(layer_idx, h, ctx, pos_caches[mb], decoder_layer)
                    for mb, (h, ctx) in enumerate(zip(hidden_states_list, seq_ctx_list))
                ]
            with self._saved_tensors_offload_ctx(offload_block_idx, offload_tensors):
                kwargs = {
                    "position_embeddings": layer_pos_list,
                    "seq_ctx": seq_ctx_list,
                }
                if any(c is not None for c in l_ctx_list):
                    kwargs["layer_ctx"] = l_ctx_list
                raw_results = decoder_layer(hidden_states_list, **kwargs)
            if offload_tensors:
                offload_block_idx += 1
            assert isinstance(raw_results, list) and all(isinstance(o, LayerForwardOutput) for o in raw_results), (
                f"Layer {key} micro-batch forward must return list[LayerForwardOutput]"
            )
            outs: list[LayerForwardOutput] = raw_results
            hidden_states_list = [o.hidden_states for o in outs]

            rrs: list[RouterResults] = [o.router_results for o in outs if o.router_results is not None]
            if rrs and len(rrs) == len(outs) and self.aux_loss is not None:
                for i, rr in enumerate(rrs):
                    if keep_router:
                        router_logits_list[i][r_key] = self._maybe_offload_router(rr["logits"])
                cat_router_weights = torch.cat([rr["router_weights"] for rr in rrs], dim=0)
                cat_router_logits = torch.cat([rr["logits"] for rr in rrs], dim=0)
                cat_router_topk_ids = torch.cat([rr["topk_ids"] for rr in rrs], dim=0)
                assert self.moe_runtime is not None
                hidden_states_list[0] = self.moe_runtime.accumulate_layer_router(
                    hidden_states_list[0],
                    {
                        "logits": cat_router_logits,
                        "router_weights": cat_router_weights,
                        "topk_ids": cat_router_topk_ids,
                    },
                    nonpad_indices=nonpad_indices,
                    balancing_ctx=balancing_ctx,
                    z_ctx=z_ctx,
                    num_tokens_local=non_pad_token,
                    num_tokens_global=num_tokens_global,
                    world_size=z_world_size,
                )

            after_hiddens: list[torch.Tensor] = []
            for i in range(len(hidden_states_list)):
                h_next, carries[i] = hooks.after_layer(layer_idx, hidden_states_list[i], outs[i], metas[i], carries[i])
                after_hiddens.append(h_next)
            hidden_states_list = after_hiddens

        final_hiddens = [
            hooks.after_stack(hidden_states_list[i], metas[i], carries[i]) for i in range(len(hidden_states_list))
        ]
        return final_hiddens, metas, carries

    def _forward_single(
        self,
        seq_ctx: SequenceContext,
        loss_ctx: Any,
        return_router_logits: bool = False,
    ) -> ModelOutputs:
        if self.moe_runtime is not None:
            self.moe_runtime.ep_runtime.prepare_forward(seq_ctx)
        is_moe = self.aux_loss is not None
        freeze = self.config.freeze_backbone
        keep_router = bool(getattr(self.config, "return_router_results", False) or return_router_logits)

        output: dict[str, Any] = {}
        if self.config.return_hidden_states:
            output["hidden_states"] = []
        if is_moe:
            output["router_logits"] = {} if keep_router else None
            output["router_weights"] = {} if keep_router else None
        self._mark_dynamic(seq_ctx)

        nonpad_indices = torch.nonzero(seq_ctx.mask, as_tuple=True)[1] if seq_ctx.mask is not None else None
        non_pad_token = int(nonpad_indices.numel()) if nonpad_indices is not None else 0
        mask_device = (
            seq_ctx.mask.device
            if seq_ctx.mask is not None
            else (seq_ctx.input_ids.device if seq_ctx.input_ids is not None else torch.device(DEVICE))
        )
        if is_moe:
            assert self.moe_runtime is not None
            balancing_ctx, z_ctx, num_tokens_global, z_world_size = self.moe_runtime.prepare_loss_contexts(
                loss_ctx, non_pad_token, mask_device
            )
        else:
            balancing_ctx, z_ctx, num_tokens_global, z_world_size = None, None, None, 1

        with self._backbone_no_grad_ctx(seq_ctx):
            hidden_states = self._embed_inputs(seq_ctx)
            pos_cache: dict[str, PositionEmbeddings | None] = {}
            first_layer = next(iter(self.layers.values())) if len(self.layers) > 0 else None
            position_embeddings = self._resolve_pos_emb(0, hidden_states, seq_ctx, pos_cache, first_layer)
            hidden_states, static_meta, carry = self._decoder_stack(
                hidden_states=hidden_states,
                position_embeddings=position_embeddings,
                seq_ctx=seq_ctx,
                output=output,
                keep_router=keep_router,
                balancing_ctx=balancing_ctx,
                z_ctx=z_ctx,
                nonpad_indices=nonpad_indices,
                non_pad_token=non_pad_token,
                num_tokens_global=num_tokens_global,
                z_world_size=z_world_size,
                pos_cache=pos_cache,
            )
            layer_hidden_states = hidden_states
            hidden_states = self.norm(hidden_states)

        draft_head = self.get_draft_head()
        lm_loss_ctx = loss_ctx.get("lm") if isinstance(loss_ctx, Mapping) else None
        if freeze and lm_loss_ctx is None:
            _, (logits, extra_info) = self.lm_head(hidden_states, None)
            output["logits"] = logits
            output["extra_info"] = extra_info
            output["loss"] = None
        elif not is_moe and loss_ctx is None:
            _, (logits, _) = self.lm_head(hidden_states, None)
            output["logits"] = logits
        else:
            loss, (logits, extra_info) = self.lm_head(hidden_states, lm_loss_ctx)
            output["loss"] = loss
            output["logits"] = logits
            output["extra_info"] = extra_info

        if draft_head is not None:
            draft_context = self.stack_hooks.extract_draft_context(static_meta, carry)
            draft_kwargs: dict[str, Any] = {
                "hidden_states": layer_hidden_states,
                "seq_ctx": seq_ctx,
                "loss_ctx": loss_ctx,
                "draft_context": draft_context,
                "embed_tokens": self.embed_tokens,
                "lm_head": self.lm_head,
                "rotary_emb": self.rotary_emb
                if isinstance(self.rotary_emb, nn.Module) and not isinstance(self.rotary_emb, nn.ModuleDict)
                else None,
                "position_embeddings": position_embeddings,
                "return_router_logits": keep_router,
                "return_router_weights": keep_router,
            }
            if isinstance(draft_head, DraftHead):
                draft_kwargs["target_norm"] = self.norm
                draft_kwargs["aux_loss"] = self.aux_loss
            draft_out = draft_head.forward_draft(**draft_kwargs)
            merge_draft_output(output, draft_out, is_moe=is_moe)

        if is_moe:
            assert self.aux_loss is not None
            balancing_loss, z_loss, tokens_per_expert_global = self.aux_loss.finalize(
                balancing_ctx=balancing_ctx,
                z_ctx=z_ctx,
                non_pad_token=non_pad_token,
            )
            if balancing_loss is not None:
                output["balancing_loss"] = balancing_loss
            if z_loss is not None:
                output["z_loss"] = z_loss
            output["tokens_per_expert_global"] = tokens_per_expert_global
            if keep_router and output.get("router_logits"):
                for layer_name, r_logits in list(output["router_logits"].items()):
                    if torch.is_tensor(r_logits) and r_logits.ndim == 2:
                        output["router_logits"][layer_name] = r_logits.detach().unsqueeze(0)
            return MoEModelOutputs(**output)
        return ModelOutputs(**output)

    def _forward_domino(
        self,
        seq_ctx_list: list[SequenceContext],
        loss_ctx_list: list[Any] | None,
        return_router_logits: bool = False,
    ) -> ModelOutputs:
        if self.moe_runtime is not None:
            self.moe_runtime.ep_runtime.prepare_forward(seq_ctx_list)
        if self.config.return_hidden_states:
            raise NotImplementedError
        is_moe = self.aux_loss is not None
        freeze = self.config.freeze_backbone
        if loss_ctx_list is None and is_moe and not freeze:
            raise NotImplementedError("loss_ctx must be provided for intra-layer bsz > 1")
        loss_ctx_list = [{} for _ in seq_ctx_list] if loss_ctx_list is None else loss_ctx_list
        assert len(seq_ctx_list) == len(loss_ctx_list), "seq_ctx and loss_ctx must have same length"
        first_position_ids = seq_ctx_list[0].position_ids
        assert first_position_ids is not None
        assert all(
            seq_ctx.position_ids is not None and seq_ctx.position_ids.shape[-1] == first_position_ids.shape[-1]
            for seq_ctx in seq_ctx_list
        ), "intra-layer micro-batches must have the same local sequence length"

        with self._backbone_no_grad_ctx(seq_ctx_list):
            hidden_states_list, position_embeddings_list, pos_caches = self._prepare_domino_inputs(seq_ctx_list)
            cat_mask = torch.cat([ctx.mask for ctx in seq_ctx_list], dim=1)

        nonpad_indices = torch.nonzero(cat_mask, as_tuple=True)[1]
        non_pad_token = nonpad_indices.numel()
        output: dict[str, Any] = {}
        keep_router = bool(getattr(self.config, "return_router_results", False) or return_router_logits)
        router_logits_list: list[dict[str, torch.Tensor]] = (
            [{} for _ in range(len(seq_ctx_list))] if keep_router else []
        )
        if is_moe:
            assert self.moe_runtime is not None
            balancing_ctx, z_ctx, num_tokens_global, z_world_size = self.moe_runtime.prepare_loss_contexts(
                loss_ctx_list, non_pad_token, cat_mask.device
            )
        else:
            balancing_ctx, z_ctx, num_tokens_global, z_world_size = None, None, None, 1
        for seq_ctx in seq_ctx_list:
            self._mark_dynamic(seq_ctx)

        with self._backbone_no_grad_ctx(seq_ctx_list):
            hidden_states_list, raw_metas, raw_carries = self._micro_batch_decoder_stack(
                hidden_states_list=hidden_states_list,
                position_embeddings_list=position_embeddings_list,
                seq_ctx_list=seq_ctx_list,
                router_logits_list=router_logits_list,
                keep_router=keep_router,
                balancing_ctx=balancing_ctx,
                z_ctx=z_ctx,
                nonpad_indices=nonpad_indices,
                non_pad_token=non_pad_token,
                num_tokens_global=num_tokens_global,
                z_world_size=z_world_size,
                pos_caches=pos_caches,
            )
        assert hidden_states_list, "XTuner Internal Error, found empty hidden states for domino EP"

        draft_head = self.get_draft_head()
        draft_out: DraftHeadOutput | None = None
        if draft_head is not None:
            draft_context = [
                self.stack_hooks.extract_draft_context(raw_metas[i], raw_carries[i]) for i in range(len(raw_metas))
            ]
            draft_kwargs = {
                "hidden_states": hidden_states_list,
                "seq_ctx": seq_ctx_list,
                "loss_ctx": loss_ctx_list,
                "draft_context": draft_context,
                "embed_tokens": self.embed_tokens,
                "lm_head": self.lm_head,
                "rotary_emb": self.rotary_emb
                if isinstance(self.rotary_emb, nn.Module) and not isinstance(self.rotary_emb, nn.ModuleDict)
                else None,
                "position_embeddings": cast(Any, position_embeddings_list),
                "return_router_logits": keep_router,
                "return_router_weights": keep_router,
            }
            if isinstance(draft_head, DraftHead):
                draft_kwargs["target_norm"] = self.norm
                draft_kwargs["aux_loss"] = self.aux_loss
            draft_out = draft_head.forward_draft(**draft_kwargs)

        if is_moe:
            assert self.aux_loss is not None
            cat_hidden_states = self.norm(torch.cat(hidden_states_list, dim=1))
            lm_loss_ctx_list = [loss_ctx_dict.get("lm") for loss_ctx_dict in loss_ctx_list]
            if all(lm is not None for lm in lm_loss_ctx_list):
                cat_loss_ctx = type(lm_loss_ctx_list[0]).cat(lm_loss_ctx_list)  # type: ignore[union-attr]
                loss, (logits, extra_info) = self.lm_head(cat_hidden_states, cast(LMHeadLossContext, cat_loss_ctx))
                output["loss"] = loss.sum()
                output["logits"] = logits
                moe_extra_info = ModelForwardExtraLogInfo()
                if extra_info:
                    moe_extra_info.append(extra_info)
                output["extra_info"] = moe_extra_info
            else:
                _, (logits, _) = self.lm_head(cat_hidden_states, None)
                output["logits"] = logits

            balancing_loss, z_loss, tokens_per_expert_global = self.aux_loss.finalize(
                balancing_ctx=balancing_ctx,
                z_ctx=z_ctx,
                non_pad_token=non_pad_token,
            )
            if balancing_loss is not None:
                output["balancing_loss"] = balancing_loss
            if z_loss is not None:
                output["z_loss"] = z_loss
            output["tokens_per_expert_global"] = tokens_per_expert_global
            if keep_router:
                router_logits_dict: dict[str, torch.Tensor] = {}
                if router_logits_list and router_logits_list[0]:
                    for layer_name in list(router_logits_list[0].keys()):
                        vals = [router_logits_list[mb][layer_name].detach() for mb in range(len(seq_ctx_list))]
                        router_logits_dict[layer_name] = torch.stack(vals, dim=0).unsqueeze(0)
                output["router_logits"] = router_logits_dict
            if draft_out is not None:
                merge_draft_output(output, draft_out, is_moe=True)
            return MoEModelOutputs(**output)

        cat_hidden_states = self.norm(torch.cat(hidden_states_list, dim=1))
        lm_loss_ctx_list = [d.get("lm") for d in loss_ctx_list if isinstance(d, Mapping) and d.get("lm") is not None]
        if lm_loss_ctx_list:
            cat_loss_ctx = type(lm_loss_ctx_list[0]).cat(lm_loss_ctx_list)
            loss, (logits, extra_info) = self.lm_head(cat_hidden_states, cast(LMHeadLossContext, cat_loss_ctx))
            output["loss"] = loss.sum()
            output["logits"] = logits
            if extra_info:
                info = ModelForwardExtraLogInfo()
                info.append(extra_info)
                output["extra_info"] = info
        else:
            _, (logits, _) = self.lm_head(cat_hidden_states, None)
            output["logits"] = logits
        if draft_out is not None:
            merge_draft_output(output, draft_out, is_moe=False)
        return ModelOutputs(**output)


def merge_draft_output(output: dict[str, Any], draft_out: DraftHeadOutput, *, is_moe: bool) -> None:
    """Merge a draft head's loss/router/log fields into the backbone output dict."""
    if draft_out.loss is not None:
        if is_moe:
            output["mtp_loss"] = draft_out.loss
        else:
            output["loss"] = draft_out.loss if output.get("loss") is None else output["loss"] + draft_out.loss
    if draft_out.extra_losses:
        extra_sum = sum(draft_out.extra_losses.values())
        output["loss"] = extra_sum if output.get("loss") is None else output["loss"] + extra_sum

    has_router_keys = is_moe or "router_logits" in output or "router_weights" in output
    if draft_out.router_logits and (is_moe or "router_logits" in output):
        output["router_logits"] = {**(output.get("router_logits") or {}), **draft_out.router_logits}
    if draft_out.router_weights and (is_moe or "router_weights" in output):
        output["router_weights"] = {**(output.get("router_weights") or {}), **draft_out.router_weights}

    info_updates: dict[str, Any] = {}
    if draft_out.extra_losses:
        info_updates.update(draft_out.extra_losses)
    if draft_out.extra_log_info:
        info_updates.update(draft_out.extra_log_info)
    if draft_out.router_logits and not has_router_keys and "router_logits" not in output:
        info_updates["router_logits"] = draft_out.router_logits
    if draft_out.router_weights and not has_router_keys and "router_weights" not in output:
        info_updates["router_weights"] = draft_out.router_weights
    if info_updates:
        prev = output.get("extra_info")
        merged = ModelForwardExtraLogInfo(dict(prev) if isinstance(prev, Mapping) else {})
        merged.update(info_updates)
        output["extra_info"] = merged
