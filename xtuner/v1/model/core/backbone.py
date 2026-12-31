"""Unified ``TransformerBackbone`` over ``BaseModel[ConfigT]``, ``StackHooks``,
``MoERuntime`` and ``DraftHead``."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from contextlib import AbstractContextManager, nullcontext
from typing import Any, Generic, Literal, cast

import torch
import torch.nn as nn
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.fsdp import FSDPModule
from torch.distributed.tensor import DTensor
from typing_extensions import Self, TypeVar

from xtuner.v1.config import FSDPConfig
from xtuner.v1.data_proto import SequenceContext
from xtuner.v1.loss import AuxLossContext, BalancingLossConfig, BalancingLossContext, LMHeadLossContext, ZLossConfig
from xtuner.v1.model.core.base import (
    DEFAULT_FLOAT8_CFG,
    BaseModel,
    CheckpointService,
    DecoderLayerDict,
    DTensorEmbedding,
    ModelOutputs,
    TorchCompileOption,
    resolve_rotary_pos_emb,
)
from xtuner.v1.model.core.fsdp import (
    FSDPBlockGroup,
    FSDPShardPlan,
    ParallelTopology,
    build_backbone_block_groups,
    ordered_moe_blocks,
)
from xtuner.v1.model.core.moe_runtime import MoERuntime, iter_moe_blocks, iter_moe_ffns
from xtuner.v1.model.core.outputs import assemble_backbone_outputs, merge_draft_output
from xtuner.v1.model.core.runtime_compile import ModuleCompiler, unwrap_checkpoint
from xtuner.v1.model.core.stack_hooks import StackHooks
from xtuner.v1.model.core.types import (
    BalancingContext,
    BatchForwardInfo,
    DataBatchInfo,
    ModelItem,
    MoEBatchForwardInfo,
    MoEConfig,
    MoELossContextDict,
    MoEModelOutputs,
    TransformerConfig,
    ZContext,
)
from xtuner.v1.module.decoder_layer import MoEActFnConfig, MoEGate
from xtuner.v1.module.decoder_layer.contract import LayerForwardOutput, PositionEmbeddings, Router, RouterResults
from xtuner.v1.module.decoder_layer.draft_head import DraftHead, DraftHeadOutput
from xtuner.v1.module.decoder_layer.moe_ffn import MoEFFN, MoEMeshContext
from xtuner.v1.module.decoder_layer.residual_connector import ResidualConnector
from xtuner.v1.module.decoder_layer.standard_decoder_layer import StandardDecoderLayer
from xtuner.v1.module.grouped_linear import MoEBlock
from xtuner.v1.utils import get_device, log_rank0
from xtuner.v1.utils.activation_offload import async_save_on_cpu
from xtuner.v1.utils.log_info import ModelForwardExtraLogInfo
from xtuner.v1.utils.router_offload import async_offload_to_cpu


DEVICE = get_device()
MOE_BLOCK_FORWARD = "xtuner.v1.module.grouped_linear.moe_block.MoEBlock.forward"

ConfigT = TypeVar("ConfigT", bound=TransformerConfig, default=TransformerConfig)
StaticMetaT = TypeVar("StaticMetaT", default=Any)
CarryT = TypeVar("CarryT", default=Any)
AccT = TypeVar("AccT", default=Any)


class TransformerBackbone(BaseModel[ConfigT], Generic[ConfigT, StaticMetaT, CarryT, AccT]):
    """Unified Dense / MoE transformer backbone with StackHooks, MoERuntime and
    DraftHead."""

    config: ConfigT
    mtp_layer_cls: type[nn.Module] | None = None
    mtp_block_cls: type[nn.Module] | None = None
    mtp_decoder_layer_type: Literal["full_attention", "sliding_attention", "linear_attention"] | None = None
    replica_reduce_dtype: torch.dtype | None = None

    def __init__(self, config: ConfigT, *, checkpoint_io: CheckpointService | None = None) -> None:
        super().__init__(config, checkpoint_io=checkpoint_io)
        is_moe_cfg = isinstance(config, MoEConfig)
        if is_moe_cfg and config.dispatcher == "agrs":
            if config.expert_tp_size > 1:
                raise NotImplementedError("AGRS with ExpertTP is not supported")
            assert getattr(config.router, "use_grouped_router", False), "AGRS dispatcher requires grouped router"
            assert config.ep_size == getattr(config.router, "router_n_groups", None) == 8
        self._init_parallel_meshes(config)
        self.norm, self.lm_head = config.build_norm(), config.build_head()
        self.layers: nn.ModuleDict = self.build_layers(config)
        self.rotary_emb: nn.Module | nn.ModuleDict | None = self.build_rotary_embedding(config)
        self.embed_tokens = self.build_embeddings(config)
        self.mtp_block: DraftHead | None = self._build_optional_mtp_block(config)
        self._configure_model_specific_layers()
        self.stack_hooks: StackHooks[StaticMetaT, CarryT, AccT] = self._build_stack_hooks()
        self.offload_stream: torch.cuda.Stream | None = torch.cuda.Stream() if torch.cuda.is_available() else None
        self._is_moe_arch = is_moe_cfg or any(
            getattr(unwrap_checkpoint(layer), "is_moe", False) for layer in self.layers.values()
        )
        self.aux_loss: AuxLossContext | None = (
            config.aux_loss_cfg.build(
                n_routed_experts=config.n_routed_experts, num_experts_per_tok=config.num_experts_per_tok
            )
            if is_moe_cfg and config.aux_loss_cfg is not None
            else None
        )
        self.moe_runtime: MoERuntime | None = (
            MoERuntime(ep_size=config.ep_size, expert_tp_size=config.expert_tp_size)
            if is_moe_cfg
            else (MoERuntime() if (self._is_moe_arch or iter_moe_blocks(self) or iter_moe_ffns(self)) else None)
        )
        if is_moe_cfg and self.moe_runtime is not None:
            self.moe_runtime.validate_ep_divisibility(self)
        if config.tie_head:
            self.lm_head.weight = self.embed_tokens.weight
        if config.freeze_backbone:
            # 预留接缝：冻结主干草稿训练与多类型 DraftHead 扩展点（True 时冻结主干并走 no_grad；默认 False）
            for mod in (self.embed_tokens, self.layers, self.norm, self.lm_head):
                mod.requires_grad_(False)
        # BaseModel.__init__ 在 self.layers 构建前首次解析 _compile_cfg；layers 就绪后重解以纳入残差 default_compile_targets
        self._compile_cfg = self._compiler.resolve(self.config, self.default_compile_cfg)
        self._notify_weights_rematerialized()
        self._maybe_enable_compile(self.compile_cfg)

    @property
    def is_moe(self) -> bool:
        """True for MoE configs/layers (even when aux_loss is None) or models
        with MoE aux_loss attached."""
        return self._is_moe_arch or self.aux_loss is not None

    def _init_parallel_meshes(self, config: ConfigT) -> None:
        ep, etp = getattr(config, "ep_size", 1) or 1, getattr(config, "expert_tp_size", 1) or 1
        self.ep_mesh = self.expert_tp_mesh = self.ep_tp_mesh = None
        if ep > 1 or etp > 1:
            # 单次通过 ParallelTopology 切分 (fsdp, ep[, etp])，消除构造期与 fully_shard 期双重网格构建。
            topo = ParallelTopology.build(is_moe=True, ep_size=ep, expert_tp_size=etp, mesh_prefix=config.mesh_prefix)
            self._topology = topo
            self.ep_mesh, self.expert_tp_mesh, self.ep_tp_mesh = topo.ep_mesh, topo.expert_tp_mesh, topo.ep_tp_mesh

    def _build_optional_mtp_block(self, config: ConfigT) -> DraftHead | None:
        if config.mtp_config is None:
            return None
        mtp_block = self.build_mtp_block(config)
        if not isinstance(config, MoEConfig) or bool(getattr(config.mtp_config, "frozen", False)):
            mtp_block.requires_grad_(False)
        return mtp_block

    def _configure_model_specific_layers(self) -> None:
        return None

    def _build_stack_hooks(self) -> StackHooks[Any, Any, Any]:
        return StackHooks()

    def build_embeddings(self, config: ConfigT) -> nn.Embedding:
        return DTensorEmbedding(config.vocab_size, config.hidden_size, config.pad_token_id)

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
        mesh_ctx = MoEMeshContext(self.ep_mesh, self.expert_tp_mesh, self.ep_tp_mesh) if is_moe else None
        layer = config.layer_config(layer_idx, layer_type, is_moe=is_moe).build(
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
        # 让 layers 是一个 nn.ModuleDict 方便做 pipeline parallel 的参数切分，保持 layer idx 不变
        layers, layer_types = DecoderLayerDict(), cast(list[str], config.layers_type)
        freeze_routers = bool(getattr(config, "freeze_routers", False))
        first_k_dense = config.first_k_dense_replace if isinstance(config, MoEConfig) else 0
        for layer_idx in range(config.num_hidden_layers):
            layers[str(layer_idx)] = self._build_decoder_layer(config, layer_idx, layer_types[layer_idx])
            if freeze_routers and layer_idx >= first_k_dense:
                log_rank0.info(f"Freeze MoE Router in layer {layer_idx}")
        return layers

    def build_mtp_block(self, config: ConfigT) -> DraftHead:
        mtp_config = config.mtp_config
        assert mtp_config is not None, "mtp_config must be provided"
        mtp_config.validate_with_backbone(config)
        config.validate_mtp_config(mtp_config)
        is_moe = isinstance(config, MoEConfig)
        layer_type = self.mtp_decoder_layer_type or cast(list[str], config.layers_type)[config.num_hidden_layers - 1]
        return mtp_config.build(
            config,
            build_decoder_layer=lambda off: self._build_decoder_layer(
                config, config.num_hidden_layers + off, layer_type, is_moe=is_moe, is_mtp=True
            ),
            mtp_layer_cls=self.mtp_layer_cls,
            mtp_block_cls=self.mtp_block_cls,
            op_cfg=config.op_cfg,
        )

    def iter_draft_stages(self) -> list[nn.Module]:
        # 活跃草稿/MTP 阶段统一经 DraftHead 暴露，供 AC 预算、FSDP 分片、预取与 MoERuntime 复用；Dense 冻结推理用 mtp_block 不计入
        draft_head = self.get_draft_head()
        if draft_head is None or (
            draft_head is self.mtp_block and not self.is_moe and bool(getattr(self.config.mtp_config, "frozen", False))
        ):
            return []
        return list(draft_head.iter_stages())

    def fsdp_block_groups(self, fsdp_config: FSDPConfig) -> Sequence[FSDPBlockGroup]:
        preserve_rng = fsdp_config.checkpoint_preserve_rng_state
        if not preserve_rng and getattr(getattr(self.config, "attention", None), "dropout", 0.0) > 0.0:
            preserve_rng = True
            log_rank0.warning("When using dropout, checkpoint_preserve_rng_state is set to True to avoid issues.")
        return build_backbone_block_groups(
            layers=self.layers,
            stages=self.iter_draft_stages(),
            draft_head=self.get_draft_head(),
            fsdp_config=fsdp_config,
            is_moe=self.is_moe,
            compile_ac=bool(self.compile_cfg),
            preserve_rng=preserve_rng,
            schedule_keys=tuple(self.stack_hooks.layer_schedule(list(self.layers.keys()))),
        )

    def _resolve_parallel_topology(self, fsdp_config: FSDPConfig) -> ParallelTopology:
        is_moe = self.is_moe
        kw: dict[str, Any] = dict(
            is_moe=is_moe,
            ep_size=fsdp_config.ep_size if is_moe else 1,
            expert_tp_size=getattr(self.config, "expert_tp_size", 1) if is_moe else 1,
            hsdp_sharding_size=fsdp_config.hsdp_sharding_size,
            mesh_prefix=getattr(self.config, "mesh_prefix", "default"),
        )
        topo = self._topology if (self._topology and self._topology.matches(**kw)) else ParallelTopology.build(**kw)
        self._apply_topology(topo)
        if is_moe:
            for attr in ("ep_mesh", "expert_tp_mesh"):
                existing, built = getattr(self, attr), getattr(topo, attr)
                if existing is not None and built is not None:
                    assert built.mesh_dim_names == existing.mesh_dim_names and torch.equal(existing.mesh, built.mesh)
                elif existing is None:
                    setattr(self, attr, built)
            self.ep_tp_mesh = self.ep_tp_mesh or topo.ep_tp_mesh
        return topo

    def fully_shard(self, fsdp_config: FSDPConfig, *, materialize_device: torch.device | str | None = None) -> Self:
        config, is_moe = self.config, self.is_moe
        if is_moe and fsdp_config.hsdp_sharding_size is not None and getattr(config, "expert_tp_size", 1) > 1:
            raise NotImplementedError("HSDP with ExpertTP is not supported")
        self.fsdp_config = fsdp_config
        self._lock_activation_offload(fsdp_config)
        self.before_fsdp_shard(fsdp_config)
        if isinstance(config, MoEConfig):
            assert fsdp_config.ep_size == config.ep_size
        if config.head_fp32(fsdp_config):
            self.precision.pin_unit(self.lm_head)
            if config.tie_head:
                self.precision.pin_unit(self.embed_tokens)

        topo, stages = self._resolve_parallel_topology(fsdp_config), self.iter_draft_stages()
        reshard = fsdp_config.reshard_after_forward
        embed_reshard = getattr(config, "embed_reshard_after_forward", reshard) if is_moe else reshard
        schedule_keys = list(self.stack_hooks.layer_schedule(list(self.layers.keys())))
        moe_blocks = (
            tuple(ordered_moe_blocks(self, layers=self.layers, layer_schedule=schedule_keys, draft_stages=stages))
            if self.moe_runtime is not None
            else ()
        )
        self._sharder.shard(
            self,
            FSDPShardPlan(
                fsdp_config=fsdp_config,
                topology=topo,
                precision=self.precision,
                block_groups=tuple(self.fsdp_block_groups(fsdp_config)),
                extra_units=(
                    (self.embed_tokens, embed_reshard),
                    (self.norm, reshard),
                    (self.lm_head, False if is_moe else reshard),
                ),
                ignored_params_fn=self.fsdp_ignored_params,
                activation_checkpoint_override=getattr(config, "activation_checkpoint_override", None),
                activation_checkpoint_policy_fn=getattr(self, "activation_checkpoint_policy_fn", None),
                ep_runtime=self.moe_runtime.ep_runtime if self.moe_runtime is not None else None,
                ordered_moe_blocks=moe_blocks,
                pad_float8=config.float8_cfg is not None,
                on_pad_callback=self._notify_weights_rematerialized,
                chain_groups_prefetch=True,
                root_prefetch_extra=(self.embed_tokens,),
                materialize_device=self.device if materialize_device is None else materialize_device,
                rebind_tied_head=bool(config.tie_head),
                on_rematerialized=self._notify_weights_rematerialized,
            ),
        )
        return self

    @property
    def _mtp_training_enabled(self) -> bool:
        mtp_config = self.config.mtp_config
        return self.mtp_block is not None and mtp_config is not None and not bool(getattr(mtp_config, "frozen", False))

    def get_draft_head(self) -> DraftHead | None:
        return self.mtp_block

    def iter_moe_blocks(self, root: nn.Module | None = None) -> list[tuple[str, MoEBlock]]:
        return iter_moe_blocks(self if root is None else root)

    def iter_moe_ffns(self, root: nn.Module | None = None) -> list[tuple[str, MoEFFN]]:
        return iter_moe_ffns(self if root is None else root)

    def freeze_routers(self, freeze: bool = True) -> None:
        for _, module in iter_moe_ffns(self):
            module.gate.requires_grad_(not freeze)
            if freeze:
                module.gate.eval()

    @torch.no_grad()
    def init_weights(self) -> None:
        super().init_weights()
        for module in self.modules():
            if isinstance(module, Router):
                module.reset_router_buffers()

    @property
    def need_update_bias(self) -> bool:
        return self.moe_runtime is not None and self.moe_runtime.need_update_bias(self.config)

    @torch.no_grad()
    def update_bias(self, total_expert_counts_pre_iter: torch.Tensor, expected_loads: torch.Tensor) -> None:
        """Auxiliary-Loss-Free Load Balancing Strategy for Mixture-of-Experts (https://arxiv.org/abs/2408.15664)."""
        assert self.moe_runtime is not None
        self.moe_runtime.update_bias(
            layers=self.layers,
            draft_head=self.get_draft_head(),
            config=self.config,
            total_expert_counts_pre_iter=total_expert_counts_pre_iter,
            expected_loads=expected_loads,
            mtp_training_enabled=self._mtp_training_enabled,
        )

    def cal_grad_norm(self, grads: list[DTensor], dtype: torch.dtype = torch.float32):
        if getattr(self.config, "expert_tp_size", 1) <= 1:
            return super().cal_grad_norm(grads, dtype=dtype)
        return self._sharder.cal_grad_norm_expert_tp(self, grads, dtype=dtype)

    @torch.no_grad()
    def scale_and_reduce_grad(self) -> None:
        ep_size = (self.ep_mesh.size() if self.ep_mesh is not None else 1) * getattr(self.config, "expert_tp_size", 1)
        self._sharder.reduce_gradients(
            self,
            topology=self._topology,
            precision=self.precision,
            is_moe=self.is_moe,
            ep_runtime=self.moe_runtime.ep_runtime if self.moe_runtime is not None else None,
            replica_reduce_dtype=self.replica_reduce_dtype,
            ep_size_override=ep_size,
        )

    def destroy_runtime_resources(self) -> None:
        if self.moe_runtime is not None:
            self.moe_runtime.destroy(self)

    def build_loss_ctx_batch(
        self, data_batch: list[dict[str, Any]], sp_mesh: DeviceMesh | None = None
    ) -> list[dict[str, Any]]:
        res = super().build_loss_ctx_batch(data_batch, sp_mesh)
        if not self.is_moe or self.moe_runtime is None:
            return res
        step_entries, aux_accum = self.moe_runtime.build_step_loss_contexts(
            config=self.config,
            data_batch=data_batch,
            sp_mesh=sp_mesh,
            mtp_training_enabled=self._mtp_training_enabled,
        )
        for i, entry in enumerate(step_entries):
            res[i].update(entry, **{name: ctxs[i] for name, ctxs in aux_accum.items()})
        return res

    def pre_micro_batch_forward(self, data_batches: Sequence[ModelItem]) -> DataBatchInfo:
        if self.moe_runtime is not None:
            self.moe_runtime.begin_step_load_tracking(self, ep_mesh=self.ep_mesh)
        return super().pre_micro_batch_forward(data_batches)

    def post_micro_batch_forward(self, batch_outputs: Sequence[ModelOutputs]) -> BatchForwardInfo:
        base_info = super().post_micro_batch_forward(batch_outputs)
        if self.moe_runtime is None:
            return base_info
        return self.moe_runtime.finalize_step_metrics(
            cast(Sequence[MoEModelOutputs], batch_outputs),
            base_info,
            root=self,
            layers=self.layers,
            draft_head=self.get_draft_head(),
            config=self.config,
            ep_mesh=self.ep_mesh,
            device=self.device,
            aux_loss=self.aux_loss,
            mtp_training_enabled=self._mtp_training_enabled,
        )

    @property
    def default_compile_cfg(self) -> dict[str, TorchCompileOption]:
        targets = (
            StandardDecoderLayer._forward_non_moe,
            StandardDecoderLayer._before_mlp,
            StandardDecoderLayer._after_mlp,
            MoEFFN.route,
            MoEFFN.shared_experts_forward,
            MoEFFN._combine_epilogue,
            MoEBlock.forward,
        )
        raw: dict[Any, Any] = {**{t: TorchCompileOption(fullgraph=True) for t in targets}, **DEFAULT_FLOAT8_CFG}
        for layer in (getattr(self, "layers", None) or {}).values():
            for res in (getattr(layer, "attn_residual", None), getattr(layer, "mlp_residual", None)):
                if isinstance(res, ResidualConnector):
                    raw.update(res.default_compile_targets())
        return ModuleCompiler.normalize_compile_cfg(raw)

    def forward(
        self,
        seq_ctx: SequenceContext | list[SequenceContext],
        loss_ctx: Any = None,
        return_router_logits: bool = False,
    ) -> ModelOutputs:
        if isinstance(seq_ctx, SequenceContext):
            return self._run_forward(seq_ctx, loss_ctx, is_domino=False, return_router_logits=return_router_logits)
        assert isinstance(loss_ctx, list), "seq_ctx_list and loss_ctx_list must be lists of the same length"
        return self._micro_batch_forward(seq_ctx, loss_ctx, return_router_logits=return_router_logits)

    def _micro_batch_forward(
        self, seq_ctx_list: list[SequenceContext], loss_ctx_list: list[Any] | None, return_router_logits: bool = False
    ) -> ModelOutputs:
        if self.config.return_hidden_states:
            raise NotImplementedError
        if loss_ctx_list is None and self.is_moe and not self.config.freeze_backbone:
            raise NotImplementedError("loss_ctx must be provided for intra-layer bsz > 1")
        loss_ctx_list = [{} for _ in seq_ctx_list] if loss_ctx_list is None else loss_ctx_list
        assert len(seq_ctx_list) == len(loss_ctx_list), "seq_ctx and loss_ctx must have same length"
        first_pos = seq_ctx_list[0].position_ids
        assert first_pos is not None and all(
            ctx.position_ids is not None and ctx.position_ids.shape[-1] == first_pos.shape[-1] for ctx in seq_ctx_list
        ), "intra-layer micro-batches must have the same local sequence length"
        return self._run_forward(
            seq_ctx_list, loss_ctx_list, is_domino=True, return_router_logits=return_router_logits
        )

    _forward_domino = _micro_batch_forward

    def _align_entry_dtype(self, hidden_states: torch.Tensor) -> torch.Tensor:
        # F1: 仅在实际 FSDP2 分片模型上，将 tie_head+fp32_lm_head 的 FP32 嵌入或外部 FP32 inputs_embeds 对齐到 param_dtype
        param_dtype = self.fsdp_config.param_dtype if self.fsdp_config is not None else None
        if param_dtype is None or not hidden_states.is_floating_point() or hidden_states.dtype == param_dtype:
            return hidden_states
        if isinstance(self, FSDPModule) or isinstance(next(iter(self.layers.values()), None), FSDPModule):
            return hidden_states.to(dtype=param_dtype)
        return hidden_states

    def _embed_inputs(self, seq_ctx: SequenceContext, *, is_domino: bool = False) -> torch.Tensor:
        del is_domino
        # 优先消费 inputs_embeds 同时保留 seq_ctx.input_ids；activation_offload 原地 resize_(0) 时必须 clone 隔离存储
        if seq_ctx.inputs_embeds is not None:
            hidden_states = seq_ctx.inputs_embeds.clone() if self.activation_offload_enabled else seq_ctx.inputs_embeds
        elif seq_ctx.input_ids is not None:
            hidden_states = self.embed_tokens(seq_ctx.input_ids)
        else:
            raise ValueError("Either input_ids or inputs_embeds must be provided in SequenceContext")
        return self._align_entry_dtype(hidden_states)

    def _saved_tensors_offload_ctx(self, block_idx: int, tensors: list[torch.Tensor]) -> AbstractContextManager[None]:
        if not tensors:
            return nullcontext()
        self.offload_stream = self.offload_stream or torch.cuda.Stream()
        ptrs = {t.data_ptr() for t in tensors}
        return async_save_on_cpu(
            h2d_stream=self.offload_stream,
            d2h_stream=self.offload_stream,
            block_idx=block_idx,
            group="text",
            custom_check_fn=lambda t: t.data_ptr() in ptrs,
            prefetch=True,
            reserve_pin_memory=True,
        )

    def _maybe_offload_router(self, tensor: torch.Tensor) -> torch.Tensor:
        if not getattr(self.config, "router_async_offload", False):
            return tensor
        self.offload_stream = self.offload_stream or (torch.cuda.Stream() if torch.cuda.is_available() else None)
        assert self.offload_stream is not None
        return async_offload_to_cpu(tensor, self.offload_stream)

    def _prepare_domino_inputs(
        self, seq_ctx_list: list[SequenceContext]
    ) -> tuple[list[torch.Tensor], list[PositionEmbeddings | None], list[dict[str, PositionEmbeddings | None]]]:
        has_embeds = any(c.inputs_embeds is not None for c in seq_ctx_list)
        if not has_embeds:
            ids_list = [cast(torch.Tensor, c.input_ids) for c in seq_ctx_list]
            lengths = [int(ids.shape[1]) for ids in ids_list]
            cat_h = self._align_entry_dtype(self.embed_tokens(torch.cat(ids_list, dim=1)))
        else:
            raw_hs: list[torch.Tensor] = []
            for c in seq_ctx_list:
                if c.inputs_embeds is not None:
                    raw_hs.append(self._align_entry_dtype(c.inputs_embeds))
                elif c.input_ids is not None:
                    raw_hs.append(self._align_entry_dtype(self.embed_tokens(c.input_ids)))
                else:
                    raise ValueError("Each SequenceContext must provide either inputs_embeds or input_ids")
            lengths = [int(h.shape[1]) for h in raw_hs]
            cat_h = torch.cat(raw_hs, dim=1)
        hs = list(torch.split(cat_h, lengths, dim=1))
        pos_caches: list[dict[str, PositionEmbeddings | None]] = [{} for _ in seq_ctx_list]
        if self.rotary_emb is not None and not isinstance(self.rotary_emb, nn.ModuleDict):
            c0, c1 = self.rotary_emb(cat_h, torch.cat([cast(torch.Tensor, c.position_ids) for c in seq_ctx_list], -1))
            c0s, c1s = torch.split(c0, lengths, dim=1), torch.split(c1, lengths, dim=1)
            pos_list: list[PositionEmbeddings | None] = list(zip(c0s, c1s))
        else:
            lt = getattr(self.config, "layers_type", None)
            pos_list = [
                resolve_rotary_pos_emb(self.rotary_emb, lt, 0, h, c.position_ids, pos_caches[i])
                for i, (h, c) in enumerate(zip(hs, seq_ctx_list))
            ]
        if getattr(self.config, "first_k_dense_replace", 0) == 0 or has_embeds or self.activation_offload_enabled:
            hs = [h.clone() for h in hs]
        return hs, pos_list, pos_caches

    def _backbone_no_grad_ctx(self, seq_ctx: SequenceContext | list[SequenceContext]) -> AbstractContextManager[Any]:
        """Disable gradients on the frozen backbone unless external inputs
        require them."""
        if not self.config.freeze_backbone or any(
            p.requires_grad for m in (self.embed_tokens, self.layers, self.norm, self.lm_head) for p in m.parameters()
        ):
            return nullcontext()
        ctxs = seq_ctx if isinstance(seq_ctx, list) else [seq_ctx]
        # 视觉/外部 inputs_embeds 需要梯度时必须保留主干反向通路（如 VL freeze_text=True, freeze_vision=False）
        return (
            nullcontext()
            if any(s.inputs_embeds is not None and s.inputs_embeds.requires_grad for s in ctxs)
            else torch.no_grad()
        )

    def _run_decoder_stack(
        self,
        *,
        hidden_states_list: list[torch.Tensor],
        position_embeddings_list: list[PositionEmbeddings | None],
        seq_ctx_list: list[SequenceContext],
        is_micro_batch: bool,
        keep_router: bool,
        balancing_ctx: BalancingContext,
        z_ctx: ZContext,
        nonpad_indices: torch.Tensor | None,
        non_pad_token: int,
        num_tokens_global: torch.Tensor | None,
        z_world_size: int,
        pos_caches: list[dict[str, PositionEmbeddings | None]] | None = None,
        output: dict[str, Any] | None = None,
        router_logits_list: list[dict[str, torch.Tensor]] | None = None,
    ) -> tuple[list[torch.Tensor], list[StaticMetaT | None], list[CarryT | None], list[AccT | None]]:
        hooks = self.stack_hooks
        before = [hooks.before_stack(h, ctx) for h, ctx in zip(hidden_states_list, seq_ctx_list)]
        hidden_states_list = [b[0] for b in before]
        metas = [b[1] for b in before]
        carries = [b[2] for b in before]
        accs = [b[3] for b in before]
        offload_block_idx, activation_offload = 0, self.activation_offload_enabled
        first_k_dense = getattr(self.config, "first_k_dense_replace", 0)
        layers_type = getattr(self.config, "layers_type", None)
        use_per_layer_pos = self.rotary_emb is None or isinstance(self.rotary_emb, nn.ModuleDict)
        pos_caches = pos_caches if pos_caches is not None else [{} for _ in hidden_states_list]
        if not is_micro_batch and not use_per_layer_pos and position_embeddings_list[0] is not None:
            pos_caches[0]["default"] = position_embeddings_list[0]
        seen_keys: set[str] = set()

        for step_idx, key in enumerate(hooks.layer_schedule(list(self.layers.keys()))):
            decoder_layer, layer_idx = self.layers[key], int(key)
            r_key = f"layer{key}" if key not in seen_keys else f"layer{key}_step{step_idx}"
            seen_keys.add(key)
            # before_layer 在 CheckpointWrapper 外部执行：可挂载仅本层消费的 PyTree 张量叶子（如 Engram 预查结果）或按层过滤 carry
            layer_carries = [hooks.before_layer(layer_idx, m, c, a) for m, c, a in zip(metas, carries, accs)]
            offload_tensors = (
                list(hidden_states_list) if step_idx >= first_k_dense and activation_offload else []
            ) + [
                t
                for h, c in zip(hidden_states_list, layer_carries)
                for t in hooks.offload_tensors_for_layer(step_idx, h, c)
            ]
            layer_pos_list = (
                [
                    resolve_rotary_pos_emb(
                        self.rotary_emb, layers_type, layer_idx, h, ctx.position_ids, pos_caches[mb], decoder_layer
                    )
                    for mb, (h, ctx) in enumerate(zip(hidden_states_list, seq_ctx_list))
                ]
                if use_per_layer_pos
                else position_embeddings_list
            )
            with self._saved_tensors_offload_ctx(offload_block_idx, offload_tensors):
                kw: dict[str, Any] = {
                    "position_embeddings": layer_pos_list if is_micro_batch else layer_pos_list[0],
                    "seq_ctx": seq_ctx_list if is_micro_batch else seq_ctx_list[0],
                }
                if any(m is not None for m in metas):
                    kw["static_meta"] = metas if is_micro_batch else metas[0]
                if any(c is not None for c in layer_carries):
                    kw["carry"] = layer_carries if is_micro_batch else layer_carries[0]
                raw = decoder_layer(hidden_states_list if is_micro_batch else hidden_states_list[0], **kw)
                outs: list[LayerForwardOutput] = raw if is_micro_batch else [raw]
                assert isinstance(outs, list) and all(isinstance(o, LayerForwardOutput) for o in outs)
            if offload_tensors:
                # GetCnt 预取键写死 block_idx - 1，必须只在非空 offload 窗口后递增稠密 0-based 序号
                offload_block_idx += 1

            hidden_states_list = [o.hidden_states for o in outs]
            rrs: list[RouterResults] = [o.router_results for o in outs if o.router_results is not None]
            if rrs and len(rrs) == len(outs):
                if keep_router:
                    if is_micro_batch and router_logits_list is not None:
                        for dst, rr in zip(router_logits_list, rrs):
                            dst[r_key] = self._maybe_offload_router(rr["logits"].detach())
                    elif not is_micro_batch and output and isinstance(output.get("router_logits"), dict):
                        output["router_logits"][r_key] = self._maybe_offload_router(rrs[0]["logits"].detach())
                if self.aux_loss is not None:
                    payload = {
                        k: torch.cat([rr[k] for rr in rrs], dim=0) if is_micro_batch else rrs[0][k]  # type: ignore[literal-required]
                        for k in ("logits", "router_weights", "topk_ids")
                    }
                    assert nonpad_indices is not None and self.moe_runtime is not None
                    hidden_states_list[0] = self.moe_runtime.accumulate_layer_router(
                        self.aux_loss,
                        hidden_states_list[0],
                        payload,
                        nonpad_indices=nonpad_indices,
                        balancing_ctx=balancing_ctx,
                        z_ctx=z_ctx,
                        num_tokens_local=non_pad_token,
                        num_tokens_global=num_tokens_global,
                        world_size=z_world_size,
                    )

            after = [
                hooks.on_layer_end(layer_idx, h, o, m, c, a)
                for h, o, m, c, a in zip(hidden_states_list, outs, metas, carries, accs)
            ]
            hidden_states_list, carries = [a[0] for a in after], [a[1] for a in after]
            if not is_micro_batch and self.config.return_hidden_states and output and "hidden_states" in output:
                output["hidden_states"].append(hidden_states_list[0])

        return (
            [hooks.after_stack(h, m, c, a) for h, m, c, a in zip(hidden_states_list, metas, carries, accs)],
            metas,
            carries,
            accs,
        )

    def _decoder_stack(
        self,
        *,
        hidden_states: torch.Tensor,
        position_embeddings: PositionEmbeddings | None,
        seq_ctx: SequenceContext,
        output: dict[str, Any],
        pos_cache: dict[str, PositionEmbeddings | None] | None = None,
        **stack_kwargs: Any,
    ) -> tuple[torch.Tensor, StaticMetaT | None, CarryT | None, AccT | None]:
        hs, ms, cs, accs = self._run_decoder_stack(
            hidden_states_list=[hidden_states],
            position_embeddings_list=[position_embeddings],
            seq_ctx_list=[seq_ctx],
            is_micro_batch=False,
            output=output,
            pos_caches=[{} if pos_cache is None else pos_cache],
            **stack_kwargs,
        )
        return hs[0], ms[0], cs[0], accs[0]

    def _micro_batch_decoder_stack(
        self, **stack_kwargs: Any
    ) -> tuple[list[torch.Tensor], list[StaticMetaT | None], list[CarryT | None], list[AccT | None]]:
        return self._run_decoder_stack(is_micro_batch=True, **stack_kwargs)

    def _run_forward(
        self,
        seq_ctx: SequenceContext | list[SequenceContext],
        loss_ctx: Any,
        *,
        is_domino: bool,
        return_router_logits: bool = False,
    ) -> ModelOutputs:
        if self.moe_runtime is not None:
            self.moe_runtime.ep_runtime.prepare_forward(seq_ctx)
        keep_router = bool(getattr(self.config, "return_router_results", False) or return_router_logits)
        seq_list = cast(list[SequenceContext], seq_ctx) if is_domino else [cast(SequenceContext, seq_ctx)]
        for ctx in seq_list:
            self._mark_dynamic(ctx)

        if self.aux_loss is not None and self.moe_runtime is not None:
            mask = torch.cat([ctx.mask for ctx in seq_list], dim=1) if is_domino else seq_list[0].mask
            nonpad_indices = torch.nonzero(mask, as_tuple=True)[1] if mask is not None else None
            non_pad_token = int(nonpad_indices.numel()) if nonpad_indices is not None else 0
            src = mask if mask is not None else seq_list[0].input_ids
            balancing_ctx, z_ctx, num_tokens_global, z_world_size = self.moe_runtime.prepare_loss_contexts(
                loss_ctx, non_pad_token, src.device if src is not None else torch.device(DEVICE)
            )
        else:
            nonpad_indices, non_pad_token = None, 0
            balancing_ctx, z_ctx, num_tokens_global, z_world_size = None, None, None, 1

        is_moe = self.is_moe
        router_logits_list: list[dict[str, torch.Tensor]] = [{} for _ in seq_list] if is_domino and keep_router else []
        output: dict[str, Any] = {}
        if not is_domino and self.config.return_hidden_states:
            output["hidden_states"] = []
        if not is_domino and is_moe:
            output["router_logits"] = {} if keep_router else None

        stack_kw = dict(
            keep_router=keep_router,
            balancing_ctx=balancing_ctx,
            z_ctx=z_ctx,
            nonpad_indices=nonpad_indices,
            non_pad_token=non_pad_token,
            num_tokens_global=num_tokens_global,
            z_world_size=z_world_size,
        )
        pos_emb: Any
        with self._backbone_no_grad_ctx(seq_ctx):
            if is_domino:
                h_in, pos_emb, pos_caches = self._prepare_domino_inputs(seq_list)
                layer_h_list, metas, carries, accs = self._micro_batch_decoder_stack(
                    hidden_states_list=h_in,
                    position_embeddings_list=pos_emb,
                    seq_ctx_list=seq_list,
                    router_logits_list=router_logits_list,
                    pos_caches=pos_caches,
                    **stack_kw,
                )
                assert layer_h_list, "XTuner Internal Error, found empty hidden states for domino EP"
            else:
                h0 = self._embed_inputs(seq_list[0])
                pos_cache: dict[str, PositionEmbeddings | None] = {}
                lt, first_l = getattr(self.config, "layers_type", None), next(iter(self.layers.values()), None)
                pos_emb = resolve_rotary_pos_emb(
                    self.rotary_emb, lt, 0, h0, seq_list[0].position_ids, pos_cache, first_l
                )
                lh0, m0, c0, a0 = self._decoder_stack(
                    hidden_states=h0,
                    position_embeddings=pos_emb,
                    seq_ctx=seq_list[0],
                    output=output,
                    pos_cache=pos_cache,
                    **stack_kw,
                )
                layer_h_list, metas, carries, accs = [lh0], [m0], [c0], [a0]
            normed = self.norm(torch.cat(layer_h_list, dim=1) if is_domino else layer_h_list[0])

        if is_domino:
            lms = [d["lm"] for d in cast(list[Any], loss_ctx) if isinstance(d, Mapping) and d.get("lm") is not None]
            lm_loss_ctx = (
                cast(Any, type(lms[0])).cat(lms) if lms and (len(lms) == len(loss_ctx) or not is_moe) else None
            )
        else:
            lm_loss_ctx = loss_ctx.get("lm") if isinstance(loss_ctx, Mapping) else None

        loss, (logits, extra_info) = self.lm_head(normed, cast(LMHeadLossContext | None, lm_loss_ctx))
        output["logits"] = logits
        if is_domino and lm_loss_ctx is not None:
            output["loss"] = loss.sum()
            if is_moe or extra_info:
                output["extra_info"] = ModelForwardExtraLogInfo()
                if extra_info:
                    output["extra_info"].append(extra_info)
        elif not is_domino and (is_moe or loss_ctx is not None or self.config.freeze_backbone):
            output["extra_info"] = extra_info
            output["loss"] = None if (self.config.freeze_backbone and lm_loss_ctx is None) else loss

        # 草稿头必须在 assemble_backbone_outputs 之前运行，确保 MTP/DSpark MoE 层先累积进 self.aux_loss
        draft_head = self.get_draft_head()
        draft_out: DraftHeadOutput | None = None
        if draft_head is not None:
            draft_ctxs = [
                self.stack_hooks.extract_draft_context(h, m, c, a)
                for h, m, c, a in zip(layer_h_list, metas, carries, accs)
            ]
            single_rope = (
                self.rotary_emb
                if isinstance(self.rotary_emb, nn.Module) and not isinstance(self.rotary_emb, nn.ModuleDict)
                else None
            )
            extra_kw: dict[str, Any] = (
                {"target_norm": self.norm, "aux_loss": self.aux_loss} if isinstance(draft_head, DraftHead) else {}
            )
            draft_out = draft_head.forward_draft(
                hidden_states=layer_h_list if is_domino else layer_h_list[0],
                seq_ctx=seq_ctx,
                loss_ctx=loss_ctx,
                draft_context=draft_ctxs if is_domino else draft_ctxs[0],
                embed_tokens=self.embed_tokens,
                lm_head=self.lm_head,
                rotary_emb=single_rope,
                position_embeddings=cast(Any, pos_emb),
                return_router_logits=keep_router,
                **extra_kw,
            )

        return assemble_backbone_outputs(
            output,
            draft_out=draft_out,
            aux_loss=self.aux_loss,
            aux_args=(balancing_ctx, z_ctx, non_pad_token),
            router_logits_list=router_logits_list,
            is_moe=is_moe,
            is_domino=is_domino,
            keep_router=keep_router,
        )


class Dense(TransformerBackbone):
    """Compatibility ``Dense`` subclass backed by ``TransformerBackbone``."""

    config: TransformerConfig
    __call__ = nn.Module.__call__


class MoE(TransformerBackbone):
    """Compatibility ``MoE`` subclass backed by ``TransformerBackbone``."""

    config: MoEConfig
    aux_loss: AuxLossContext
    __call__ = nn.Module.__call__


__all__ = [
    "BalancingLossConfig", "BalancingLossContext", "DEFAULT_FLOAT8_CFG", "DEVICE", "DTensorEmbedding",
    "DecoderLayerDict", "Dense", "MOE_BLOCK_FORWARD", "MoE", "MoEActFnConfig", "MoEBatchForwardInfo",
    "MoEBlock", "MoEConfig", "MoEFFN", "MoEGate", "MoELossContextDict", "MoEModelOutputs", "SequenceContext",
    "TransformerBackbone", "TransformerConfig", "ZLossConfig", "iter_moe_blocks", "iter_moe_ffns",
    "merge_draft_output",
]  # fmt: skip
