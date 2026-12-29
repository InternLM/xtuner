# Copyright (c) OpenMMLab. All rights reserved.
import contextlib
import os
import types
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any, Callable, Literal, Self, Sequence, TypedDict, cast

import torch
import torch.distributed as dist
import torch.nn.functional as F
from cyclopts import Parameter
from pydantic import ConfigDict, model_validator
from torch import nn
from torch.distributed._functional_collectives import all_reduce
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.fsdp import (
    CPUOffloadPolicy,
    MixedPrecisionPolicy,
)
from torch.distributed.tensor import DTensor, Replicate, distribute_tensor
from tqdm import tqdm
from typing_extensions import overload, override

from xtuner.v1.config import FSDPConfig
from xtuner.v1.data_proto import SequenceContext
from xtuner.v1.float8.float8_handler import Float8Handler
from xtuner.v1.loss import (
    AuxLossConfig,
    AuxLossContext,
    BalancingLossConfig,
    BalancingLossContext,
    BaseLossContext,
    LMHeadLossContext,
    MTPE2ETVLossContext,
    MTPLossContext,
    ZLossConfig,
    ZLossContext,
)
from xtuner.v1.loss.mtp_loss import MTPE2ETVLossConfig, MTPLossConfig
from xtuner.v1.model.base import (
    DEFAULT_FLOAT8_CFG,
    BaseModel,
    BatchForwardInfo,
    DataBatchInfo,
    ModelItem,
    ModelOutputs,
    TorchCompileOption,
    TransformerConfig,
    reduce_replicated_grads,
)
from xtuner.v1.model.moe.stack_hooks import StackHooks
from xtuner.v1.model.utils import (
    ModelForwardExtraLogInfo,
    apply_activation_checkpointing,
    is_checkpoint_replay,
    module_dict_repr,
)
from xtuner.v1.module import (
    GreedyRouterConfig,
    NoAuxRouter,
    NoAuxRouterConfig,
    RMSNorm,
)
from xtuner.v1.module.decoder_layer.dense_decoder_layer import (
    DenseDecoderLayer,
    DenseDecoderLayerMicroBatchOutput,
    DenseDecoderLayerOutput,
)
from xtuner.v1.module.decoder_layer.moe_decoder_layer import (
    MoEActFnConfig,
    MoEBlock,
    MoEDecoderLayer,
    MoEDecoderLayerMicroBatchOutput,
    MoEDecoderLayerOutput,
    MoEGate,
)
from xtuner.v1.module.decoder_layer.moe_ffn import LayerForwardOutput, MoEFFN
from xtuner.v1.module.mtp import MTPBlock, MTPLayer
from xtuner.v1.module.mtp import MTPConfig as MTPConfig
from xtuner.v1.module.router import RouterResults
from xtuner.v1.utils import (
    get_device,
    get_logger,
    is_sharded_placement,
    log_rank0,
)
from xtuner.v1.utils.activation_offload import async_save_on_cpu
from xtuner.v1.utils.dist_utils import get_device_mesh
from xtuner.v1.utils.router_offload import async_offload_to_cpu


if TYPE_CHECKING:
    from xtuner.v1.datasets.collator import ColateItem


DEVICE = get_device()
logger = get_logger()


MOE_BLOCK_FORWARD = "xtuner.v1.module.decoder_layer.moe_decoder_layer.MoEBlock.forward"
MOE_NON_EP_COMPILE_CFG: dict[str, TorchCompileOption] = {
    MOE_BLOCK_FORWARD: TorchCompileOption(fullgraph=True),
    "xtuner.v1.module.decoder_layer.moe_decoder_layer.MoEDecoderLayer.forward": TorchCompileOption(fullgraph=True),
    "xtuner.v1.module.decoder_layer.moe_decoder_layer.MoEDecoderLayer._pre_moe_forward": TorchCompileOption(
        fullgraph=True
    ),
    "xtuner.v1.module.decoder_layer.moe_decoder_layer.MoEDecoderLayer._shared_experts_forward": TorchCompileOption(
        fullgraph=True
    ),
    "xtuner.v1.module.decoder_layer.moe_decoder_layer.MoEDecoderLayer._post_moe_forward": TorchCompileOption(
        fullgraph=True
    ),
    "xtuner.v1.module.decoder_layer.dense_decoder_layer.DenseDecoderLayer.forward": TorchCompileOption(fullgraph=True),
    **DEFAULT_FLOAT8_CFG,
}

MOE_EP_COMPILE_CFG = MOE_NON_EP_COMPILE_CFG.copy()
MOE_EP_COMPILE_CFG.pop("xtuner.v1.module.decoder_layer.moe_decoder_layer.MoEDecoderLayer.forward")


class MoEModelOutputs(ModelOutputs):
    router_logits: dict[str, torch.Tensor] | None = None
    router_weights: dict[str, torch.Tensor] | None = None
    balancing_loss: torch.Tensor | None = None
    z_loss: torch.Tensor | None = None
    tokens_per_expert_global: torch.Tensor
    mtp_loss: torch.Tensor | None = None

    def free_nongrad_feature(self):
        """Release large intermediate tensors not needed for backward or
        logging.

        This method is called immediately after forward() in the micro-batch loop.
        It releases large tensors (logits, hidden_states) while keeping:
        - loss: needed for backward pass
        - extra_info: lightweight logging info needed by post_micro_batch_forward()
        """
        super().free_nongrad_feature()
        self.router_logits = None
        self.router_weights = None


class MoEBatchForwardInfo(BatchForwardInfo):
    step_balancing_loss: float
    z_loss: float
    tokens_per_expert_global: int
    maxvio: float


class MoELossContextDict(TypedDict):
    lm: BaseLossContext
    balancing: BalancingLossContext | None
    z_loss: ZLossContext | None
    mtp: list[BaseLossContext] | None
    mtp_e2e_tv: BaseLossContext | None


class MoEConfig(TransformerConfig):
    model_config = ConfigDict(arbitrary_types_allowed=True, extra="forbid")
    n_routed_experts: Annotated[int, Parameter(group="moe")]
    n_shared_experts: Annotated[int, Parameter(group="moe")]
    with_shared_expert_gate: bool = False  # enable when n_shared_experts > 0
    num_experts_per_tok: Annotated[int, Parameter(group="moe")]
    first_k_dense_replace: Annotated[int, Parameter(group="moe")] = 0
    hidden_factor: Annotated[float, Parameter(group="moe")] = 1.0
    moe_intermediate_size: Annotated[int, Parameter(group="moe")]
    ep_size: Annotated[int, Parameter(group="moe")] = 1
    expert_tp_size: Annotated[int, Parameter(group="moe")] = 1
    dispatcher: Annotated[Literal["deepep", "all2all", "agrs"] | None, Parameter(group="moe")] = None
    router: GreedyRouterConfig | NoAuxRouterConfig
    balancing_loss_cfg: BalancingLossConfig | None = BalancingLossConfig()
    z_loss_cfg: ZLossConfig | None = None
    return_router_results: bool = False
    gate_bias: bool = False
    router_compute_dtype: Literal["float32", "native"] = "float32"
    moe_bias: bool = False
    moe_act_fn_cfg: MoEActFnConfig = MoEActFnConfig()
    freeze_routers: bool = False
    router_async_offload: bool = False
    aux_loss_cfg: AuxLossConfig = AuxLossConfig()
    # TODO: `FSDPConfig` should be model-specific; temporarily keep
    # `embed_reshard_after_forward` here until per-submodule FSDP config is supported.
    # Compose models call `self.embed_tokens` multiple times per step, so default to
    # keeping it unsharded after forward to avoid repeated all-gathers.
    embed_reshard_after_forward: bool = True

    @model_validator(mode="after")
    def _validate_critic_head(self) -> Self:
        """Reject MTP on value-head (critic) models."""
        if self.head_config.type == "value_head" and self.mtp_config is not None:
            raise ValueError("head_config.type='value_head' does not support MTP; set mtp_config=None")
        return self

    def build(self) -> "MoE":
        from xtuner.v1.model.moe.moe import MoE

        return MoE(self)


def use_moe_ep_compile_cfg(config: MoEConfig) -> bool:
    # 中文注释：ExpertTP 也会跨 rank 进入 dispatcher 通信段，compile 边界应和 EP 路径一致。
    return config.ep_size > 1 or config.expert_tp_size > 1


def _router_gate_of(module: nn.Module) -> nn.Module | None:
    """Locate the router gate on a legacy ``MoEDecoderLayer`` or a ``MoEFFN``
    (itself or ``layer.mlp``)."""
    if isinstance(module, (MoEDecoderLayer, MoEFFN)):
        return module.gate
    mlp = getattr(module, "mlp", None)
    if isinstance(mlp, MoEFFN):
        return mlp.gate
    gate = getattr(module, "gate", None)
    return gate if isinstance(gate, nn.Module) else None


def iter_moe_blocks(root: nn.Module) -> list[tuple[str, MoEBlock]]:
    """Return all ``(fqn, MoEBlock)`` pairs under ``root`` by module type,
    independent of layer class."""
    return [(fqn, mod) for fqn, mod in root.named_modules() if isinstance(mod, MoEBlock)]


def iter_moe_ffns(root: nn.Module) -> list[tuple[str, MoEFFN]]:
    """Return all ``(fqn, MoEFFN)`` pairs under ``root`` by module type,
    independent of layer class."""
    return [(fqn, mod) for fqn, mod in root.named_modules() if isinstance(mod, MoEFFN)]


_LEGACY_LAYER_KEYS = frozenset({"hidden_states", "router_logits", "router_weights", "router_topk_ids"})


def normalize_stage1_layer_output(raw: LayerForwardOutput | Mapping[str, Any]) -> LayerForwardOutput:
    """Stage-1 transition adapter: unify legacy dict outputs and ``LayerForwardOutput``."""
    if isinstance(raw, LayerForwardOutput):
        return raw
    router = (
        cast(
            RouterResults,
            {
                "logits": raw["router_logits"],
                # aux_loss 消费全专家概率 [N, E] 的 router_weights，严禁误用 [N, K] 的 topk_weights
                "router_weights": raw["router_weights"],
                "topk_ids": raw["router_topk_ids"],
            },
        )
        if "router_logits" in raw
        else None
    )
    extra = {k: v for k, v in raw.items() if k not in _LEGACY_LAYER_KEYS} or None
    return LayerForwardOutput(hidden_states=raw["hidden_states"], router_results=router, layer_extra=extra)


def normalize_stage1_micro_batch_outputs(
    raw: Sequence[LayerForwardOutput] | Mapping[str, Sequence[Any]],
) -> list[LayerForwardOutput]:
    """Stage-1 transition adapter: unify legacy columnar ``dict[str, list]`` and ``list[LayerForwardOutput]``."""
    if isinstance(raw, Sequence):
        return list(raw)
    n = len(raw["hidden_states"])
    has_rt = "router_logits" in raw
    extra_keys = [k for k in raw if k not in _LEGACY_LAYER_KEYS]
    return [
        LayerForwardOutput(
            hidden_states=raw["hidden_states"][i],
            router_results=(
                cast(
                    RouterResults,
                    {
                        "logits": raw["router_logits"][i],
                        "router_weights": raw["router_weights"][i],
                        "topk_ids": raw["router_topk_ids"][i],
                    },
                )
                if has_rt
                else None
            ),
            layer_extra=({k: raw[k][i] if isinstance(raw[k], list) else raw[k] for k in extra_keys} or None),
        )
        for i in range(n)
    ]


class MoE(BaseModel):
    """Transformer decoder consisting of *config.num_hidden_layers* layers.
    Each layer is a [`InternLM3DecoderLayer`]

    Args:
        config: MoEModelConfig
    """

    config: MoEConfig
    ep_mesh: DeviceMesh | None = None
    expert_tp_mesh: DeviceMesh | None = None
    ep_tp_mesh: DeviceMesh | None = None
    dense_decoder_layer_cls = DenseDecoderLayer
    replica_reduce_dtype: torch.dtype | None = None
    moe_decoder_layer_cls = MoEDecoderLayer
    mtp_layer_cls = MTPLayer
    mtp_block_cls = MTPBlock

    def __init__(self, config: MoEConfig):
        # Concrete MoE configs override build(), so validate dispatcher support
        # at the shared model-construction boundary.
        if config.dispatcher == "agrs":
            if config.expert_tp_size > 1:
                raise NotImplementedError("AGRS with ExpertTP is not supported")
            assert config.router.use_grouped_router, "AGRS dispatcher requires grouped router"
            assert config.ep_size == config.router.router_n_groups == 8, (
                "Currently, AGRS dispatcher requires ep_size and router_n_groups to be 8"
            )

        super().__init__(config)
        ep_size = config.ep_size if config.ep_size is not None else 1
        expert_tp_size = config.expert_tp_size if config.expert_tp_size > 1 else 1
        if ep_size > 1 or expert_tp_size > 1:
            world_size = dist.get_world_size()
            fsdp_size = world_size // (ep_size * expert_tp_size)
            if expert_tp_size > 1:
                # 中文注释：即使不开 EP，也保留 size=1 的 expert ownership 维度，
                # 这样 routed experts 和 expert TP 仍然使用同一套 mesh 语义。
                _init_mesh = get_device_mesh(
                    DEVICE,
                    (fsdp_size, ep_size, expert_tp_size),
                    mesh_dim_names=(
                        f"{self.config.mesh_prefix}.dp",
                        f"{self.config.mesh_prefix}.ep",
                        f"{self.config.mesh_prefix}.etp",
                    ),
                )
                self.ep_mesh = _init_mesh[f"{self.config.mesh_prefix}.ep"]
                self.expert_tp_mesh = _init_mesh[f"{self.config.mesh_prefix}.etp"]
                # 2D (ep, etp) sub-mesh used by GroupedLinear for per-expert column-parallel weights.
                # LoadSpec records both placements so HF plans can load and reconstruct the layout.
                self.ep_tp_mesh = _init_mesh[f"{self.config.mesh_prefix}.ep", f"{self.config.mesh_prefix}.etp"]
            else:
                _init_mesh = get_device_mesh(
                    DEVICE,
                    (fsdp_size, ep_size),
                    mesh_dim_names=(f"{self.config.mesh_prefix}.dp", f"{self.config.mesh_prefix}.ep"),
                )
                self.ep_mesh = _init_mesh[f"{self.config.mesh_prefix}.ep"]
                self.expert_tp_mesh = None
                self.ep_tp_mesh = None
        else:
            self.ep_mesh = None
            self.expert_tp_mesh = None
            self.ep_tp_mesh = None

        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps, type=config.rms_norm_type)
        self.lm_head = config.build_head()

        self.layers = self.build_layers(config)
        self.rotary_emb = self.build_rotary_embedding(config)
        self.embed_tokens = self.build_embeddings(config)
        self.mtp_block = self.build_mtp_block(config) if config.mtp_config is not None else None
        if self.mtp_block is not None and not self._mtp_training_enabled:
            self.mtp_block.requires_grad_(False)
        self._configure_model_specific_layers()
        self.stack_hooks: StackHooks[Any, Any] = self._build_stack_hooks()
        # Per-dispatch grouped-GEMM row counts of the current train step; None outside one.
        self._ep_recv_tokens: list[int] | None = None

        # TODO(@yehaochen): 把这两行移除 _maybe_compile_layers 要把 compile 相关的 setting 放到 fsdp_config 之外
        # _init_load_spec 放到 post init 里
        self._init_load_spec()
        self._maybe_enable_compile(self.compile_cfg)

        self.offload_stream = torch.cuda.Stream()
        self.aux_loss: AuxLossContext = self.config.aux_loss_cfg.build(
            n_routed_experts=self.config.n_routed_experts,
            num_experts_per_tok=self.config.num_experts_per_tok,
        )

    @override
    @torch.no_grad()
    def init_weights(self) -> None:
        super().init_weights()
        # This persistent buffer is loaded from pretrained checkpoints, but the
        # from-scratch path must initialize it after meta tensors are materialized.
        for module in self.modules():
            if isinstance(module, NoAuxRouter):
                module.e_score_correction_bias.zero_()

    def _maybe_offload_router(self, tensor: torch.Tensor) -> torch.Tensor:
        if self.config.router_async_offload:
            return async_offload_to_cpu(tensor, self.offload_stream)
        return tensor

    def _configure_model_specific_layers(self) -> None:
        return

    def _build_stack_hooks(self) -> StackHooks[Any, Any]:
        """Build the cross-layer ``StackHooks`` adapter (default: zero-behavior
        passthrough)."""
        return StackHooks()

    def iter_moe_blocks(self, root: nn.Module | None = None) -> list[tuple[str, MoEBlock]]:
        """Find all ``MoEBlock`` units under ``root`` (default ``self``)
        regardless of layer class."""
        return iter_moe_blocks(root if root is not None else self)

    def iter_moe_ffns(self, root: nn.Module | None = None) -> list[tuple[str, MoEFFN]]:
        """Find all ``MoEFFN`` units under ``root`` (default ``self``)."""
        return iter_moe_ffns(root if root is not None else self)

    def freeze_routers(self, freeze: bool = True) -> None:
        """Freeze or unfreeze router gates on both legacy ``MoEDecoderLayer``
        and ``MoEFFN``."""
        for module in self.modules():
            if isinstance(module, (MoEDecoderLayer, MoEFFN)):
                module.gate.requires_grad_(not freeze)
                if freeze:
                    module.gate.eval()

    @property
    def _mtp_training_enabled(self) -> bool:
        return self.mtp_block is not None and self.config.mtp_config is not None and not self.config.mtp_config.frozen

    def _saved_tensors_offload_ctx(
        self,
        block_idx: int,
        tensors: list[torch.Tensor],
    ) -> contextlib.AbstractContextManager:
        """Build one policy-neutral saved-tensor offload window.

        The decoder-stack caller decides which tensors belong to the current
        window and advances ``block_idx`` only when the list is non-empty.
        """
        if not tensors:
            return contextlib.nullcontext()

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

    def _z_loss_dist_token_count(
        self,
        z_ctx: list[ZLossContext] | ZLossContext | None,
        num_tokens_local: int,
        device: torch.device | str | int,
    ) -> tuple[torch.Tensor | None, int]:
        """Compute the cross-rank non-padding token count needed by the z-loss
        inline path.

        Returns ``(num_tokens_global, world_size)``. ``num_tokens_global`` is ``None`` (i.e. skip
        global averaging) when there is no z-loss context, when the configured z-loss is not
        global-average, or when no process group is initialized.
        """
        if z_ctx is None:
            return None, 1
        first = z_ctx[0] if isinstance(z_ctx, list) else z_ctx
        if not first.loss_cfg.z_loss_global_average or not dist.is_initialized():
            return None, 1
        n = torch.tensor(num_tokens_local, device=device, dtype=torch.int64)
        group = dist.group.WORLD
        assert group is not None
        n_global = all_reduce(n, "sum", group)
        return n_global, dist.get_world_size()

    def _extract_aux_loss_ctx(
        self,
        loss_ctx: list[MoELossContextDict] | MoELossContextDict | None,
    ) -> tuple[
        list[BalancingLossContext] | BalancingLossContext | None,
        list[ZLossContext] | ZLossContext | None,
    ]:
        if loss_ctx is None:
            return None, None

        if isinstance(loss_ctx, list):
            balancing_ctx: list[BalancingLossContext] = []
            z_ctx: list[ZLossContext] = []
            for ctx in loss_ctx:
                ctx_bal = ctx.get("balancing")
                if ctx_bal is not None:
                    balancing_ctx.append(ctx_bal)
                ctx_z = ctx.get("z_loss")
                if ctx_z is not None:
                    z_ctx.append(ctx_z)
            # Collapse empty fan-out lists to None so downstream guards
            # (`if ctx is None`, `_z_loss_dist_token_count`, AuxLoss.accumulate fan-out)
            # can treat "no context across any micro-batch" as the no-op case.
            return (balancing_ctx or None), (z_ctx or None)

        return loss_ctx.get("balancing"), loss_ctx.get("z_loss")

    @torch.no_grad()
    def update_bias(self, total_expert_counts_pre_iter, expected_loads):
        """Implementation for the following paper:
        Auxiliary-Loss-Free Load Balancing Strategy for Mixture-of-Experts
        https://arxiv.org/abs/2408.15664

        TODO: refactor it later.
        """
        if self.config.freeze_routers:
            return

        first_k_dense_replace = self.config.first_k_dense_replace
        bias_update_speed = cast(NoAuxRouterConfig, self.config.router).router_bias_update_speed
        n_layer, _ = total_expert_counts_pre_iter.size()

        # AuxLoss accumulates MoE stats in forward order: main MoE layers first,
        # then logical MTP depths. Shared-weight MTP has one physical gate for
        # several rows, so aggregate those rows before updating that gate once.
        gate_loads: list[tuple[MoEGate, torch.Tensor, torch.Tensor]] = []
        stats_idx = 0
        for layer_idx, layer in self.layers.items():
            if int(layer_idx) < first_k_dense_replace:
                continue
            gate = _router_gate_of(layer)
            if gate is None:
                continue
            gate_loads.append(
                (
                    cast(MoEGate, gate),
                    total_expert_counts_pre_iter[stats_idx],
                    expected_loads[stats_idx],
                )
            )
            stats_idx += 1

        if self._mtp_training_enabled:
            assert self.mtp_block is not None and self.config.mtp_config is not None
            mtp_config = self.config.mtp_config
            if mtp_config.share_weights:
                end = stats_idx + mtp_config.num_layers
                mtp_gate = _router_gate_of(self.mtp_block.layers[0].decoder_layer)
                assert mtp_gate is not None
                gate_loads.append(
                    (
                        cast(MoEGate, mtp_gate),
                        total_expert_counts_pre_iter[stats_idx:end].sum(dim=0),
                        expected_loads[stats_idx:end].sum(dim=0),
                    )
                )
                stats_idx = end
            else:
                for mtp_layer in self.mtp_block.layers:
                    mtp_gate = _router_gate_of(mtp_layer.decoder_layer)
                    assert mtp_gate is not None
                    gate_loads.append(
                        (
                            cast(MoEGate, mtp_gate),
                            total_expert_counts_pre_iter[stats_idx],
                            expected_loads[stats_idx],
                        )
                    )
                    stats_idx += 1

        if stats_idx != n_layer:
            raise RuntimeError(f"MoE bias update expected {n_layer} routed layers, but consumed {stats_idx} rows.")

        for gate, current_loads, expected_load in gate_loads:
            e_score_correction_bias = cast(NoAuxRouter, gate.router).e_score_correction_bias

            load_diff = current_loads - expected_load
            update_mask = load_diff != 0  # 只更新需要调整的专家
            updates = torch.where(load_diff > 0, -bias_update_speed, bias_update_speed) * update_mask.float()

            e_score_correction_bias.add_(updates)

    def build_loss_ctx_batch(  # type: ignore[override]
        self,
        data_batch: list["ColateItem"],
        sp_mesh: DeviceMesh | None = None,
    ) -> list[MoELossContextDict]:  # type: ignore[override]
        """Build and calibrate loss contexts for MoE model.

        Args:
            data_batch (list[dict]): All microbatch data
            sp_mesh (DeviceMesh | None): Sequence parallel mesh
            cu_seq_lens_list (list[torch.IntTensor] | None): For calibration

        Returns:
            list[dict]: Loss context dict for each microbatch.
                Each dict contains:
                - "lm": LM loss context
                - "balancing": Balancing loss context (if configured)
                - "z_loss": Z-loss context (if configured)
                - "mtp": Per-depth MTP loss contexts (if configured)
                - "mtp_e2e_tv": Joint multi-depth MTP TV loss context (if configured)

        Note:
            Auxiliary loss contexts are built without parameters.
            All data is passed to forward() at runtime:
            - balancing_ctx(router_weights, n_routed_experts, num_experts_per_tok)
            - z_loss_ctx(router_logits)
        """
        # Build LM loss context
        _data_batch: list[dict] = data_batch  # type: ignore[assignment]
        res: list[dict] = super().build_loss_ctx_batch(_data_batch, sp_mesh)
        cu_seq_lens_list = [data["seq_ctx"].cu_seq_lens_k for data in data_batch]

        # Add auxiliary losses
        self._add_auxiliary_loss("balancing", self.config.balancing_loss_cfg, _data_batch, res)
        self._add_auxiliary_loss("z_loss", self.config.z_loss_cfg, _data_batch, res)

        # Add MTP loss contexts if MTP training is enabled.
        if self._mtp_training_enabled:
            mtp_config = self.config.mtp_config
            assert mtp_config is not None
            if mtp_config.loss_type == "e2e_tv":
                tv_loss_cfg = MTPE2ETVLossConfig(
                    ignore_idx=self.config.lm_loss_cfg.ignore_idx,
                    mode="chunk",
                    chunk_size=mtp_config.tv_loss_chunk_size,
                    loss_reduction=self.config.lm_loss_cfg.loss_reduction,
                    num_steps=mtp_config.num_layers,
                    detach_mtp_lm_head_weight=mtp_config.detach_mtp_lm_head_weight,
                )
                tv_loss_ctx_list = self._build_loss_ctx(tv_loss_cfg, _data_batch, sp_mesh)
                if tv_loss_ctx_list is not None:
                    tv_loss_ctx_list = MTPE2ETVLossContext.build_batches(  # type: ignore[assignment]
                        cast(list[MTPE2ETVLossContext], tv_loss_ctx_list),  # type: ignore[arg-type]
                        cu_seq_lens_list=cu_seq_lens_list,
                        sp_mesh=sp_mesh,
                    )
                    for i, tv_loss_ctx in enumerate(tv_loss_ctx_list):
                        res[i]["mtp_e2e_tv"] = tv_loss_ctx
                for loss_ctx_dict in res:
                    loss_ctx_dict["mtp"] = None
                    if "mtp_e2e_tv" not in loss_ctx_dict:
                        loss_ctx_dict["mtp_e2e_tv"] = None
            else:
                for mtp_idx in range(mtp_config.num_layers):
                    mtp_loss_cfg = MTPLossConfig(
                        **self.config.lm_loss_cfg.model_dump(),
                        mtp_depth=mtp_idx + 1,
                        detach_mtp_lm_head_weight=mtp_config.detach_mtp_lm_head_weight,
                    )
                    mtp_loss_ctx_list = self._build_loss_ctx(mtp_loss_cfg, _data_batch, sp_mesh)
                    if mtp_loss_ctx_list is not None:
                        mtp_loss_ctx_list = MTPLossContext.build_batches(  # type: ignore[assignment]
                            cast(list[MTPLossContext], mtp_loss_ctx_list),  # type: ignore[arg-type]
                            cu_seq_lens_list=cu_seq_lens_list,
                            sp_mesh=sp_mesh,
                        )
                        for i, mtp_loss_ctx in enumerate(mtp_loss_ctx_list):
                            if "mtp" not in res[i]:
                                res[i]["mtp"] = []
                            res[i]["mtp"].append(mtp_loss_ctx)  # type: ignore[union-attr]

                # Ensure all microbatches have both MTP keys.
                for loss_ctx_dict in res:
                    if "mtp" not in loss_ctx_dict:
                        loss_ctx_dict["mtp"] = None
                    loss_ctx_dict["mtp_e2e_tv"] = None
        else:
            for loss_ctx_dict in res:
                loss_ctx_dict["mtp"] = None
                loss_ctx_dict["mtp_e2e_tv"] = None

        return res  # type: ignore[return-value]

    def forward(
        self,
        seq_ctx: list[SequenceContext] | SequenceContext,
        loss_ctx: list[MoELossContextDict] | MoELossContextDict | None,
        return_router_logits: bool = False,
    ):
        # TODO: caoweihan: Recover this assertion after the refactor of LossContext
        if isinstance(seq_ctx, SequenceContext):
            # assert isinstance(loss_ctx, (CELossContext, LossContext)) or loss_ctx is None, (
            #     f"If seq_ctx_list is a single SequenceContext, loss_ctx_list must be a single CELossContext or None, but got {type(loss_ctx)}"
            # )
            # NOTE: @caoweihan, this type ignore should be remove after the refactor of LossContext
            return self._forward(
                seq_ctx=seq_ctx,
                loss_ctx=loss_ctx,  # type: ignore
                return_router_logits=return_router_logits,
            )
        else:
            assert isinstance(loss_ctx, list) and len(loss_ctx) == len(seq_ctx), (
                "seq_ctx_list and loss_ctx_list must be lists of the same length"
            )
            if loss_ctx is None:
                raise NotImplementedError("loss_ctx must be provided for intra-layer bsz > 1")

            return self._micro_batch_forward(
                seq_ctx_list=seq_ctx,
                loss_ctx_list=loss_ctx,
                return_router_logits=return_router_logits,
            )

    @override
    def pre_micro_batch_forward(self, data_batches: Sequence[ModelItem]) -> DataBatchInfo:
        # Record received tokens only between pre/post of a train step, so forward-only calls (e.g. RL logprob)
        # never leak into the next step's EP load metrics.
        if self.ep_mesh is not None and self.ep_mesh.size() > 1:
            self._ep_recv_tokens = []
            self._set_recv_tokens_hook(self._record_ep_recv_tokens)
        return super().pre_micro_batch_forward(data_batches)

    def post_micro_batch_forward(self, batch_outputs: Sequence[MoEModelOutputs]) -> MoEBatchForwardInfo:
        base_info = super().post_micro_batch_forward(batch_outputs)
        logs_info = base_info["logs_info"]
        logs_info.update(self._ep_load_info())

        first_tokens_per_expert = batch_outputs[0]["tokens_per_expert_global"]
        tokens_per_expert_global = torch.zeros_like(first_tokens_per_expert)
        for output in batch_outputs:
            tokens_per_expert_global += output["tokens_per_expert_global"]

        avg_count_load = tokens_per_expert_global.float().mean(1)
        max_load_i, _ = torch.max(tokens_per_expert_global, dim=1)
        maxvio_all_layers = (max_load_i - avg_count_load) / avg_count_load
        maxvio = maxvio_all_layers.mean()
        logs_info["maxvio"] = maxvio.item()

        if self.need_update_bias:
            self.update_bias(tokens_per_expert_global, avg_count_load)  # type: ignore

        moe_info = cast(MoEBatchForwardInfo, base_info)
        return moe_info

    def _record_ep_recv_tokens(self, num_tokens: int) -> None:
        # Activation checkpointing replays the dispatch during backward; count only the original forward.
        if self._ep_recv_tokens is not None and not is_checkpoint_replay():
            self._ep_recv_tokens.append(num_tokens)

    def _set_recv_tokens_hook(self, hook: Callable[[int], None] | None) -> None:
        for module in self.modules():
            if isinstance(module, (MoEDecoderLayer, MoEFFN)):
                module.recv_tokens_hook = hook

    def _ep_load_info(self) -> dict[str, float]:
        # EP load imbalance, measured on what each rank actually computes: the grouped-GEMM rows (routed token
        # copies, padding included) that land on its local experts after every dispatch. The balanced share of a
        # dispatch is the mean over the rank's EP group, which equals n_tokens * topk for fixed-length packs.
        #   ep_load_ratio       step-summed rows / balanced share -> expert compute time of this rank
        #   ep_load_peak_ratio  max per-dispatch rows / balanced share -> transient dispatch buffers (memory)
        #   ep_straggler_ratio  sum over dispatches of the EP-group max / balanced share -> the all-to-all waits
        #                       for the busiest rank at every layer, so this is the step slowdown from imbalance
        # Each ranges from 1.0 (balanced) to ep_size (the whole EP group routed to one rank).
        recv_tokens = self._ep_recv_tokens
        if recv_tokens is None:
            return {}
        self._ep_recv_tokens = None
        self._set_recv_tokens_hook(None)
        assert self.ep_mesh is not None
        ep_size = self.ep_mesh.size()

        # One all_gather per step. Every rank dispatches equally often: the dispatch collectives force it inside
        # an EP group, and the per-forward WORLD all-reduce of aux-loss expert counts forces equal micro-batch
        # counts across groups. Column 0 identifies the EP group by its lowest global rank.
        ep_group_id = min(dist.get_process_group_ranks(self.ep_mesh.get_group()))
        local = torch.tensor([ep_group_id, *recv_tokens], dtype=torch.int64, device=DEVICE)
        gathered = local.new_empty(dist.get_world_size(), local.numel())
        dist.all_gather_into_tensor(gathered, local)
        gathered = gathered.cpu()

        _, group_idx = gathered[:, 0].unique(return_inverse=True)  # [world]
        recv = gathered[:, 1:].double()  # [world, n_dispatch]
        n_groups = int(group_idx.max()) + 1
        group_sum = recv.new_zeros(n_groups, recv.shape[1]).index_add_(0, group_idx, recv)
        group_max = recv.new_zeros(n_groups, recv.shape[1]).index_reduce_(0, group_idx, recv, "amax")
        fair_share = group_sum / ep_size  # [n_groups, n_dispatch]

        load_ratio = recv.sum(dim=1) / fair_share.sum(dim=1)[group_idx]
        peak_ratio = (recv / fair_share[group_idx]).amax(dim=1)
        straggler_ratio = group_max.sum(dim=1) / fair_share.sum(dim=1)
        rank = dist.get_rank()
        return {
            "ep_load_ratio": load_ratio[rank].item(),
            "ep_load_ratio_max": load_ratio.max().item(),
            "ep_load_ratio_max_rank": float(load_ratio.argmax()),
            "ep_load_peak_ratio": peak_ratio[rank].item(),
            "ep_load_peak_ratio_max": peak_ratio.max().item(),
            "ep_load_peak_ratio_max_rank": float(peak_ratio.argmax()),
            "ep_straggler_ratio": straggler_ratio.max().item(),
        }

    def _micro_batch_forward(
        self,
        seq_ctx_list: list[SequenceContext],
        loss_ctx_list: list[MoELossContextDict],
        return_router_logits: bool = False,
    ) -> MoEModelOutputs:
        """Micro-batch forward pass for MoE model.

        This method processes multiple micro-batches in parallel, similar to how MoEDecoderLayer handles micro-batching
        at the layer level.
        """
        if self.config.return_hidden_states:
            raise NotImplementedError

        assert len(seq_ctx_list) == len(loss_ctx_list), "seq_ctx and loss_ctx must have same length"
        first_position_ids = seq_ctx_list[0].position_ids
        assert first_position_ids is not None
        assert all(
            seq_ctx.position_ids is not None and seq_ctx.position_ids.shape[-1] == first_position_ids.shape[-1]
            for seq_ctx in seq_ctx_list
        ), "intra-layer micro-batches must have the same local sequence length"

        # Prepare input embeddings for all micro-batches: 优先 inputs_embeds，同时保留 seq_ctx.input_ids
        inputs_embeds_first = seq_ctx_list[0].inputs_embeds is not None
        if inputs_embeds_first:
            cat_hidden_states = torch.cat([cast(torch.Tensor, ctx.inputs_embeds) for ctx in seq_ctx_list], dim=1)
        elif seq_ctx_list[0].input_ids is not None:
            cat_input_ids = torch.cat([cast(torch.Tensor, ctx.input_ids) for ctx in seq_ctx_list], dim=1)
            cat_hidden_states = self.embed_tokens(cat_input_ids)
        else:
            raise AssertionError("Either inputs_embeds or input_ids must be provided in SequenceContext")
        # M-RoPE position_ids are 3D [axes, batch, seq] for VL while text-only ones are 2D
        # [batch, seq]; -1 selects the seq dim in both cases. Hard-coded dim=1 was a text-only
        # assumption and produced a wrong-length cos/sin for VL under intra_layer_micro_batch.
        cat_position_ids = torch.cat([ctx.position_ids for ctx in seq_ctx_list], dim=-1)  # type: ignore
        cat_position_embeddings = self.rotary_emb(cat_hidden_states, cat_position_ids)  # type: ignore
        position_embeddings_list = list(
            zip(
                cat_position_embeddings[0].chunk(len(seq_ctx_list), dim=1),
                cat_position_embeddings[1].chunk(len(seq_ctx_list), dim=1),
            )
        )
        hidden_states_list = list(cat_hidden_states.chunk(len(seq_ctx_list), dim=1))
        if self.config.first_k_dense_replace == 0 or inputs_embeds_first:
            # Activation offload resizes saved tensors after D2H. A chunk view
            # cannot release its shared embedding storage independently.
            hidden_states_list = [hidden_states.clone() for hidden_states in hidden_states_list]
        cat_mask = torch.cat([ctx.mask for ctx in seq_ctx_list], dim=1)
        # Hoisted out of the per-layer accumulate path: mask is constant across layers,
        # so the non-pad index lookup runs once per forward instead of once per (layer, ctx).
        nonpad_indices = torch.nonzero(cat_mask, as_tuple=True)[1]
        non_pad_token = nonpad_indices.numel()

        # Initialize output containers
        output: dict = {}

        # Only the logits side is ever exposed to callers in the micro-batch path; the
        # weights side is not part of the returned schema, so we never accumulate it.
        keep_router = self.config.return_router_results or return_router_logits
        router_logits_list: list[dict[str, torch.Tensor]] = (
            [{} for _ in range(len(seq_ctx_list))] if keep_router else []
        )
        balancing_ctx, z_ctx = self._extract_aux_loss_ctx(loss_ctx_list)
        num_tokens_global, z_world_size = self._z_loss_dist_token_count(z_ctx, non_pad_token, cat_mask.device)

        for seq_ctx in seq_ctx_list:
            self._mark_dynamic(seq_ctx)

        hidden_states_list = self._micro_batch_decoder_stack(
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
        )

        assert hidden_states_list, "XTuner Internal Error, found empty hidden states for domino EP"

        if self._mtp_training_enabled:
            assert self.mtp_block is not None and self.config.mtp_config is not None

            # Build a per-microbatch SequenceContext clone for MTP. We always run the MTP
            # block on every micro-batch so domino EP can overlap dispatch/combine across
            # micro-batches at each MTP depth; per-microbatch loss aggregation below skips
            # the ones whose loss context is absent.
            mtp_seq_ctx_list: list[SequenceContext] = []
            for seq_ctx in seq_ctx_list:
                assert seq_ctx.position_ids is not None
                mtp_seq_ctx_list.append(
                    seq_ctx.copy(
                        input_ids=seq_ctx.input_ids.clone() if seq_ctx.input_ids is not None else None,
                        position_ids=seq_ctx.position_ids.clone(),
                        inputs_embeds=seq_ctx.inputs_embeds.clone() if seq_ctx.inputs_embeds is not None else None,
                    )
                )

            mtp_outputs_per_mb = self.mtp_block(
                hidden_states_list,
                embed_tokens_fn=self.embed_tokens,
                position_embeddings=position_embeddings_list,
                seq_ctx=mtp_seq_ctx_list,
            )

            mtp_losses = torch.tensor(0.0, device=DEVICE)
            has_mtp_loss = False
            for micro_batch_idx, (loss_ctx_dict, mtp_outputs) in enumerate(zip(loss_ctx_list, mtp_outputs_per_mb)):
                mtp_loss_ctx_list = loss_ctx_dict.get("mtp")
                mtp_tv_loss_ctx = loss_ctx_dict.get("mtp_e2e_tv")
                for mtp_idx, mtp_hidden in enumerate(mtp_outputs):
                    if keep_router:
                        router_logits_list[micro_batch_idx][f"mtp_layer{mtp_idx}"] = mtp_hidden["router_logits"]

                if mtp_tv_loss_ctx is not None:
                    # The target branch is detached by the TV loss context. Keep the
                    # original, unnormalized hidden_states_list untouched so the main
                    # loss can still carry the MTP auxiliary loss below.
                    target_hidden_states = self.norm(hidden_states_list[micro_batch_idx])
                    draft_hidden_states = [mtp_hidden["hidden_states"] for mtp_hidden in mtp_outputs]
                    mtp_loss, _ = self.lm_head(
                        (target_hidden_states, draft_hidden_states),
                        cast(MTPE2ETVLossContext, mtp_tv_loss_ctx),
                    )
                    mtp_losses += mtp_loss
                    has_mtp_loss = True
                elif mtp_loss_ctx_list is not None:
                    micro_batch_mtp_losses = torch.tensor(0.0, device=DEVICE)
                    for mtp_hidden, mtp_ctx in zip(mtp_outputs, mtp_loss_ctx_list):
                        mtp_loss, _ = self.lm_head(mtp_hidden["hidden_states"], cast(MTPLossContext, mtp_ctx))
                        micro_batch_mtp_losses += mtp_loss

                    mtp_losses += micro_batch_mtp_losses / len(mtp_loss_ctx_list)
                    has_mtp_loss = True

            if has_mtp_loss:
                # MTP routed experts feed the same balancing / z aux loss as the main MoE layers
                # (mirrors the single-microbatch path in `_forward`); without this they are silently
                # excluded from the aux loss and from `tokens_per_expert` in this path. Unlike the LM
                # loss above, balancing cannot be summed per micro-batch: it must combine all micro-
                # batches into one row per MTP depth, because `finalize` multiplies tokens_per_expert
                # by the router-weight mean per row and that product over a combined token pool
                # differs from the sum of per-microbatch products (it would also drift with
                # intra_layer_micro_batch, a perf knob). So we concatenate the per-microbatch router
                # results per depth and accumulate once, exactly like the main layer loop above does
                # per layer. MTP shares the main micro-batch masks (mtp_seq_ctx_list is copied from
                # seq_ctx_list), so the main nonpad indices and token counts apply directly. The
                # z-loss carrier is hidden_states_list[0], the same main-loss path the per-layer aux
                # loss already rides on, so backward traverses each MTP aux node exactly once.
                for mtp_idx in range(self.config.mtp_config.num_layers):
                    cat_mtp_router_weights = torch.cat(
                        [mb_outputs[mtp_idx]["router_weights"] for mb_outputs in mtp_outputs_per_mb], dim=0
                    )
                    cat_mtp_router_logits = torch.cat(
                        [mb_outputs[mtp_idx]["router_logits"] for mb_outputs in mtp_outputs_per_mb], dim=0
                    )
                    cat_mtp_router_topk_ids = torch.cat(
                        [mb_outputs[mtp_idx]["router_topk_ids"] for mb_outputs in mtp_outputs_per_mb], dim=0
                    )
                    hidden_states_list[0] = self.aux_loss.accumulate(
                        selected_router_weights=cat_mtp_router_weights.index_select(0, nonpad_indices)
                        .contiguous()
                        .float(),
                        selected_router_logits=cat_mtp_router_logits.index_select(0, nonpad_indices)
                        .contiguous()
                        .float(),
                        selected_experts=cat_mtp_router_topk_ids.index_select(0, nonpad_indices).contiguous(),
                        hidden_states=hidden_states_list[0],
                        balancing_ctx=balancing_ctx,
                        z_ctx=z_ctx,
                        num_tokens_local=non_pad_token,
                        num_tokens_global=num_tokens_global,
                        world_size=z_world_size,
                    )

                output["mtp_loss"] = mtp_losses * self.config.mtp_config.loss_scaling_factor

        # Apply final norm to all micro-batches
        cat_hidden_states = torch.cat(hidden_states_list, dim=1)
        cat_hidden_states = self.norm(cat_hidden_states)

        # Process final outputs for each micro-batch
        # Extract LM loss context from dict
        lm_loss_ctx_list = [loss_ctx_dict["lm"] for loss_ctx_dict in loss_ctx_list]
        cat_loss_ctx = type(lm_loss_ctx_list[0]).cat(lm_loss_ctx_list)
        loss, (logits, extra_info) = self.lm_head(cat_hidden_states, cast(LMHeadLossContext, cat_loss_ctx))

        # Aggregate losses (mean across micro-batches)
        output["loss"] = loss.sum()
        moe_extra_info = ModelForwardExtraLogInfo()
        if extra_info:
            moe_extra_info.append(extra_info)
        output["extra_info"] = moe_extra_info

        split_aux_output = self.aux_loss.finalize(
            balancing_ctx=balancing_ctx,
            z_ctx=z_ctx,
            non_pad_token=non_pad_token,
        )
        balancing_loss, z_loss, tokens_per_expert_global = split_aux_output
        if balancing_loss is not None:
            output["balancing_loss"] = balancing_loss
        if z_loss is not None:
            output["z_loss"] = z_loss
        output["tokens_per_expert_global"] = tokens_per_expert_global

        if keep_router:
            # TODO: Returning router logits is costly.
            router_logits_dict: dict[str, torch.Tensor] = {}
            layer_names = list(router_logits_list[0].keys())

            for layer_name in layer_names:
                layer_router_logits_list: list[torch.Tensor] = []
                for micro_batch_idx in range(len(seq_ctx_list)):
                    layer_router_logits_list.append(router_logits_list[micro_batch_idx][layer_name].detach())
                router_logits_dict[layer_name] = torch.stack(layer_router_logits_list, dim=0).unsqueeze(0)

            output["router_logits"] = router_logits_dict

        return MoEModelOutputs(**output, logits=logits)

    def _micro_batch_decoder_stack(
        self,
        *,
        hidden_states_list: list[torch.Tensor],
        position_embeddings_list: list[tuple[torch.Tensor, torch.Tensor]],
        seq_ctx_list: list[SequenceContext],
        router_logits_list: list[dict[str, torch.Tensor]],
        keep_router: bool,
        balancing_ctx: list[BalancingLossContext] | BalancingLossContext | None,
        z_ctx: list[ZLossContext] | ZLossContext | None,
        nonpad_indices: torch.Tensor,
        non_pad_token: int,
        num_tokens_global: torch.Tensor | None,
        z_world_size: int,
    ) -> list[torch.Tensor]:
        """Run the main decoder stack for intra-layer micro-batches."""
        hooks = self.stack_hooks
        metas: list[Any] = []
        carries: list[Any] = []
        before_hiddens: list[torch.Tensor] = []
        for i in range(len(hidden_states_list)):
            h, meta, carry = hooks.before_stack(hidden_states_list[i], seq_ctx_list[i])
            before_hiddens.append(h)
            metas.append(meta)
            carries.append(carry)
        hidden_states_list = before_hiddens

        previous_layer_results: Any = None
        offload_block_idx = 0
        overrides_call_layer = type(self)._call_decoder_layer is not MoE._call_decoder_layer

        for idx in hooks.layer_schedule(list(self.layers.keys())):
            decoder_layer = self.layers[idx]
            layer_idx = int(idx)
            l_ctx_list = [
                hooks.build_layer_ctx(layer_idx, metas[i], carries[i]) for i in range(len(hidden_states_list))
            ]
            extra_offload: list[torch.Tensor] = []
            for i in range(len(hidden_states_list)):
                extra_offload.extend(hooks.offload_tensors_for_layer(layer_idx, hidden_states_list[i], carries[i]))
            offload_tensors = self._layer_offload_tensors(layer_idx, hidden_states_list, extra_offload)

            if overrides_call_layer:
                # 已拿到存量覆写子类（如 Glm52MoE）的 6 参契约：原样传 6 参并透传原始字典 previous_layer_results，由其自管跨层状态与 offload
                raw_results: Any = self._call_decoder_layer(
                    decoder_layer=decoder_layer,
                    layer_idx=layer_idx,
                    hidden_states=hidden_states_list,
                    position_embeddings=position_embeddings_list,
                    seq_ctx=seq_ctx_list,
                    previous_layer_results=previous_layer_results,
                )
            else:
                # 默认路径直接调层 forward：仅任一微批 layer_ctx 非 None 时传 layer_ctx=，兼容无该形参的存量层
                with self._saved_tensors_offload_ctx(offload_block_idx, offload_tensors):
                    if any(c is not None for c in l_ctx_list):
                        raw_results = decoder_layer(
                            hidden_states_list,
                            position_embeddings=position_embeddings_list,
                            seq_ctx=seq_ctx_list,
                            layer_ctx=l_ctx_list,
                        )
                    else:
                        raw_results = decoder_layer(
                            hidden_states_list,
                            position_embeddings=position_embeddings_list,
                            seq_ctx=seq_ctx_list,
                        )
                if offload_tensors:
                    offload_block_idx += 1
            previous_layer_results = raw_results
            outs = normalize_stage1_micro_batch_outputs(raw_results)
            hidden_states_list = [o.hidden_states for o in outs]

            rrs: list[RouterResults] = []
            for o in outs:
                rr = o.router_results
                if rr is not None:
                    rrs.append(rr)
            if rrs and len(rrs) == len(outs):
                # Router weights are consumed immediately by aux loss; only logits
                # requested by the caller are retained per micro-batch.
                for i, rr in enumerate(rrs):
                    if keep_router:
                        router_logits_list[i][f"layer{idx}"] = self._maybe_offload_router(rr["logits"])

                cat_router_weights = torch.cat([rr["router_weights"] for rr in rrs], dim=0)
                cat_router_logits = torch.cat([rr["logits"] for rr in rrs], dim=0)
                cat_router_topk_ids = torch.cat([rr["topk_ids"] for rr in rrs], dim=0)
                hidden_states_list[0] = self.aux_loss.accumulate(
                    selected_router_weights=cat_router_weights.index_select(0, nonpad_indices).contiguous().float(),
                    selected_router_logits=cat_router_logits.index_select(0, nonpad_indices).contiguous().float(),
                    selected_experts=cat_router_topk_ids.index_select(0, nonpad_indices).contiguous(),
                    hidden_states=hidden_states_list[0],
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

        return [hooks.after_stack(hidden_states_list[i], metas[i], carries[i]) for i in range(len(hidden_states_list))]

    def _forward(
        self,
        seq_ctx: SequenceContext,  # todo(@yehaochen): support intra layer micro-batch
        loss_ctx: MoELossContextDict | None,
        return_router_logits: bool = False,
    ) -> MoEModelOutputs:
        input_ids = seq_ctx.input_ids
        position_ids = seq_ctx.position_ids

        # 优先消费 inputs_embeds，同时保持 seq_ctx.input_ids 不变（供 Engram、MTP 或路由回放继续读取）
        if seq_ctx.inputs_embeds is not None:
            # The clone here is mainly for ActivationOffload. The current offload implementation modifies
            # the input tensor in-place, causing subsequent accesses to input_embeds to get a tensor with
            # empty storage and trigger errors. So we clone here to ensure later accesses to input_embeds
            # won't fail. However, there are two remaining caveats:
            # 1. The extra clone may introduce a slight performance overhead.
            # 2. hidden_states itself still cannot be reused, as offload will leave it with empty storage.
            hidden_states = seq_ctx.inputs_embeds.clone()
        else:
            assert input_ids is not None, "input_ids should not be None when inputs_embeds is None"
            hidden_states = self.embed_tokens(input_ids)

        # create position embeddings to be shared across the decoder layers
        assert position_ids is not None
        position_embeddings = self.rotary_emb(hidden_states, position_ids)

        output: dict = {}  # type: ignore
        if self.config.return_hidden_states:
            output["hidden_states"] = []

        # Router logits / weights are only retained when a downstream consumer
        # (config flag or per-call kwarg) asked for them; otherwise we skip the
        # per-layer dict population and the optional D2H offload entirely.
        keep_router = self.config.return_router_results or return_router_logits
        if keep_router:
            output["router_logits"] = {}
            output["router_weights"] = {}
        else:
            output["router_logits"] = None
            output["router_weights"] = None
        self._mark_dynamic(seq_ctx)
        balancing_ctx, z_ctx = self._extract_aux_loss_ctx(loss_ctx)
        balancing_ctx = cast(BalancingLossContext | None, balancing_ctx)
        z_ctx = cast(ZLossContext | None, z_ctx)
        # Hoisted out of the per-layer accumulate path: mask is constant across layers.
        nonpad_indices = torch.nonzero(seq_ctx.mask, as_tuple=True)[1]
        non_pad_token = nonpad_indices.numel()
        num_tokens_global, z_world_size = self._z_loss_dist_token_count(z_ctx, non_pad_token, seq_ctx.mask.device)

        hidden_states = self._decoder_stack(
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
        )

        layer_hidden_states = hidden_states
        hidden_states = self.norm(hidden_states)

        # Get LM loss context from dict
        lm_loss_ctx = loss_ctx["lm"] if loss_ctx is not None else None
        loss, (logits, extra_info) = self.lm_head(hidden_states, lm_loss_ctx)  # type: ignore
        output["loss"] = loss
        output["logits"] = logits
        output["extra_info"] = extra_info

        # MTP forward pass and loss computation
        mtp_loss_ctx_list = loss_ctx.get("mtp") if loss_ctx is not None else None
        mtp_tv_loss_ctx = loss_ctx.get("mtp_e2e_tv") if loss_ctx is not None else None
        if (
            self._mtp_training_enabled
            and loss_ctx is not None
            and (mtp_loss_ctx_list is not None or mtp_tv_loss_ctx is not None)
        ):
            assert self.mtp_block is not None
            mtp_seq_ctx = seq_ctx.copy(
                input_ids=input_ids.clone() if input_ids is not None else None,
                position_ids=position_ids.clone(),
                inputs_embeds=seq_ctx.inputs_embeds.clone() if seq_ctx.inputs_embeds is not None else None,
            )
            # MTP uses its own mask; main mask's non-pad indices do not apply.
            mtp_nonpad_indices = torch.nonzero(mtp_seq_ctx.mask, as_tuple=True)[1]
            mtp_non_pad_token = mtp_nonpad_indices.numel()
            mtp_num_tokens_global, mtp_z_world_size = self._z_loss_dist_token_count(
                z_ctx, mtp_non_pad_token, mtp_seq_ctx.mask.device
            )

            # Forward through MTP block
            mtp_outputs = self.mtp_block(
                layer_hidden_states,
                embed_tokens_fn=self.embed_tokens,
                position_embeddings=position_embeddings,
                seq_ctx=mtp_seq_ctx,
            )

            # Accumulate MTP auxiliary losses and collect every recurrent step.
            draft_hidden_states: list[torch.Tensor] = []
            for idx, mtp_hidden in enumerate(mtp_outputs):
                mtp_hidden_states = mtp_hidden["hidden_states"]
                mtp_router_logits = mtp_hidden["router_logits"]
                mtp_router_weights = mtp_hidden["router_weights"]
                mtp_router_topk_ids = mtp_hidden["router_topk_ids"]

                if keep_router:
                    output["router_logits"][f"mtp_layer{idx}"] = mtp_router_logits
                    output["router_weights"][f"mtp_layer{idx}"] = mtp_router_weights
                # Inject this MTP layer's z-loss before lm_head so backward through mtp_loss
                # traverses the AuxLossScaler node and releases this layer's logsumexp activations.
                mtp_hidden_states = self.aux_loss.accumulate(
                    selected_router_weights=mtp_router_weights.index_select(0, mtp_nonpad_indices)
                    .contiguous()
                    .float(),
                    selected_router_logits=mtp_router_logits.index_select(0, mtp_nonpad_indices).contiguous().float(),
                    selected_experts=mtp_router_topk_ids.index_select(0, mtp_nonpad_indices).contiguous(),
                    hidden_states=mtp_hidden_states,
                    balancing_ctx=balancing_ctx,
                    z_ctx=z_ctx,
                    num_tokens_local=mtp_non_pad_token,
                    num_tokens_global=mtp_num_tokens_global,
                    world_size=mtp_z_world_size,
                )
                draft_hidden_states.append(mtp_hidden_states)

            if mtp_tv_loss_ctx is not None:
                # One joint call is required: the acceptance products in Eq. 13
                # couple all recurrent MTP steps.
                mtp_losses, _ = self.lm_head(
                    (hidden_states, draft_hidden_states),
                    cast(MTPE2ETVLossContext, mtp_tv_loss_ctx),
                )
            else:
                assert mtp_loss_ctx_list is not None
                mtp_losses = torch.tensor(0.0, device=DEVICE)
                for mtp_hidden_states, mtp_ctx in zip(draft_hidden_states, mtp_loss_ctx_list):
                    mtp_loss, _ = self.lm_head(mtp_hidden_states, cast(MTPLossContext, mtp_ctx))
                    mtp_losses += mtp_loss
                mtp_losses = mtp_losses / len(mtp_loss_ctx_list)

            # Both objectives are normalized over MTP depth internally; scale once.
            scaled_mtp_loss = mtp_losses * self.config.mtp_config.loss_scaling_factor  # type: ignore

            # Add to total loss
            output["mtp_loss"] = scaled_mtp_loss

        split_aux_output = self.aux_loss.finalize(
            balancing_ctx=balancing_ctx,
            z_ctx=z_ctx,
            non_pad_token=non_pad_token,
        )
        balancing_loss, z_loss, tokens_per_expert_global = split_aux_output
        if balancing_loss is not None:
            output["balancing_loss"] = balancing_loss
        if z_loss is not None:
            output["z_loss"] = z_loss
        output["tokens_per_expert_global"] = tokens_per_expert_global

        if keep_router:
            # TODO: Moving router logits to CPU is costly.
            for layer_name, router_logits in output["router_logits"].items():
                output["router_logits"][layer_name] = router_logits.detach().unsqueeze(0)

        return MoEModelOutputs(**output)

    def _decoder_stack(
        self,
        *,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        seq_ctx: SequenceContext,
        output: dict,
        keep_router: bool,
        balancing_ctx: BalancingLossContext | None,
        z_ctx: ZLossContext | None,
        nonpad_indices: torch.Tensor,
        non_pad_token: int,
        num_tokens_global: torch.Tensor | None,
        z_world_size: int,
    ) -> torch.Tensor:
        """Run the main decoder stack for one sequence context."""
        hooks = self.stack_hooks
        hidden_states, static_meta, carry = hooks.before_stack(hidden_states, seq_ctx)
        hooks.configure_router_restore(
            keep_logits=keep_router or z_ctx is not None,
            keep_weights=keep_router or balancing_ctx is not None,
        )
        previous_layer_results: Any = None
        offload_block_idx = 0
        overrides_call_layer = type(self)._call_decoder_layer is not MoE._call_decoder_layer

        for idx in hooks.layer_schedule(list(self.layers.keys())):
            decoder_layer = self.layers[idx]
            layer_idx = int(idx)
            l_ctx = hooks.build_layer_ctx(layer_idx, static_meta, carry)
            extra_offload = hooks.offload_tensors_for_layer(layer_idx, hidden_states, carry)
            offload_tensors = self._layer_offload_tensors(layer_idx, hidden_states, extra_offload)

            if overrides_call_layer:
                # 已拿到存量覆写子类（如 Glm52MoE）的 6 参契约：原样传 6 参并透传原始字典 previous_layer_results
                raw_results: Any = self._call_decoder_layer(
                    decoder_layer=decoder_layer,
                    layer_idx=layer_idx,
                    hidden_states=hidden_states,
                    position_embeddings=position_embeddings,
                    seq_ctx=seq_ctx,
                    previous_layer_results=previous_layer_results,
                )
            else:
                # 默认路径直接调层 forward：仅 l_ctx 非 None 时传 layer_ctx=，兼容无该形参的存量层
                with self._saved_tensors_offload_ctx(offload_block_idx, offload_tensors):
                    if l_ctx is not None:
                        raw_results = decoder_layer(
                            hidden_states,
                            position_embeddings=position_embeddings,
                            seq_ctx=seq_ctx,
                            layer_ctx=l_ctx,
                        )
                    else:
                        raw_results = decoder_layer(
                            hidden_states,
                            position_embeddings=position_embeddings,
                            seq_ctx=seq_ctx,
                        )
                if offload_tensors:
                    # GetCnt 预取键写死 block_idx - 1，必须只在非空 offload 窗口后递增稠密 0-based 序号
                    offload_block_idx += 1
            previous_layer_results = raw_results
            out = normalize_stage1_layer_output(raw_results)
            hidden_states = out.hidden_states
            rr = out.router_results
            if rr is not None:
                router_logits = rr["logits"]
                router_weights = rr["router_weights"]
                router_topk_ids = rr["topk_ids"]
                if keep_router:
                    assert router_logits is not None and router_weights is not None
                    output["router_logits"][f"layer{idx}"] = self._maybe_offload_router(router_logits)
                    output["router_weights"][f"layer{idx}"] = self._maybe_offload_router(router_weights)
                # Only slice the full-expert probabilities/logits for the loss that consumes them:
                # auxiliary-loss-free DeepSeek-V4.1 runs have neither balancing nor z-loss contexts
                # and skipped these copies only for nothing.
                selected_router_weights = (
                    router_weights.index_select(0, nonpad_indices).contiguous().float()
                    if balancing_ctx is not None
                    else None
                )
                selected_router_logits = (
                    router_logits.index_select(0, nonpad_indices).contiguous().float() if z_ctx is not None else None
                )
                hidden_states = self.aux_loss.accumulate(
                    selected_router_weights=selected_router_weights,
                    selected_router_logits=selected_router_logits,
                    selected_experts=router_topk_ids.index_select(0, nonpad_indices).contiguous(),
                    hidden_states=hidden_states,
                    balancing_ctx=balancing_ctx,
                    z_ctx=z_ctx,
                    num_tokens_local=non_pad_token,
                    num_tokens_global=num_tokens_global,
                    world_size=z_world_size,
                )

            hidden_states, carry = hooks.after_layer(layer_idx, hidden_states, out, static_meta, carry)
            if self.config.return_hidden_states:
                output["hidden_states"].append(hidden_states)

        # after_stack 在 final norm 与 MTPBlock 之前执行（两者共享 _decoder_stack 的返回张量）
        return hooks.after_stack(hidden_states, static_meta, carry)

    def _layer_offload_tensors(
        self,
        layer_idx: int,
        hidden_states: torch.Tensor | list[torch.Tensor],
        extra_offload_tensors: list[torch.Tensor],
    ) -> list[torch.Tensor]:
        """Combine default activation-offload tensors with ``StackHooks`` extra
        offload tensors."""
        offload_tensors: list[torch.Tensor] = []
        if layer_idx >= self.config.first_k_dense_replace and int(os.getenv("XTUNER_ACTIVATION_OFFLOAD", "0")) == 1:
            offload_tensors.extend(hidden_states if isinstance(hidden_states, list) else [hidden_states])
        offload_tensors.extend(extra_offload_tensors)
        return offload_tensors

    def _call_decoder_layer(
        self,
        *,
        decoder_layer: nn.Module,
        layer_idx: int,
        hidden_states: torch.Tensor | list[torch.Tensor],
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | list[tuple[torch.Tensor, torch.Tensor]],
        seq_ctx: SequenceContext | list[SequenceContext],
        previous_layer_results: (
            DenseDecoderLayerOutput
            | DenseDecoderLayerMicroBatchOutput
            | MoEDecoderLayerOutput
            | MoEDecoderLayerMicroBatchOutput
            | None
        ),
    ) -> (
        DenseDecoderLayerOutput
        | DenseDecoderLayerMicroBatchOutput
        | MoEDecoderLayerOutput
        | MoEDecoderLayerMicroBatchOutput
    ):
        """Call one decoder layer with the original 6-argument signature and
        contain its offload window.

        ``previous_layer_results`` is kept for subclasses overriding this method (e.g. ``Glm52MoE``);
        the default stack loop calls ``decoder_layer`` directly so ``layer_ctx`` is only passed when non-``None``.
        """
        offload_tensors = self._layer_offload_tensors(layer_idx, hidden_states, [])
        offload_block_idx = sum(
            self.config.first_k_dense_replace <= int(previous_idx) < layer_idx for previous_idx in self.layers
        )
        with self._saved_tensors_offload_ctx(
            offload_block_idx,
            offload_tensors,
        ):
            return decoder_layer(
                hidden_states,
                position_embeddings=position_embeddings,
                seq_ctx=seq_ctx,
            )

    def build_embeddings(self, config: MoEConfig):
        return nn.Embedding(config.vocab_size, config.hidden_size, config.pad_token_id)

    def build_layers(self, config: MoEConfig) -> nn.ModuleDict:
        # 让 layers 是一个 nn.ModuleDict 方便做 pipeline parallel 的参数切分，
        # 这样可以保证部分 layer 被切掉后，idx 保持不变
        layers = nn.ModuleDict()
        attention_config: Any = None
        for layer_idx in range(config.num_hidden_layers):
            if config.layers_type[layer_idx] in ["full_attention", "sliding_attention"]:
                attention_config = config.attention
            elif config.layers_type[layer_idx] == "linear_attention":
                attention_config = config.linear_attention
                assert attention_config is not None, (
                    "linear_attention config must be provided for linear_attention layer"
                )
            else:
                raise ValueError(
                    f"Unsupported layer type {config.layers_type[layer_idx]} at layer {layer_idx}. Only 'full_attention', 'sliding_attention' and 'linear_attention' are supported."
                )

            if layer_idx < config.first_k_dense_replace:
                layers[str(layer_idx)] = self.dense_decoder_layer_cls(
                    hidden_size=config.hidden_size,
                    intermediate_size=config.intermediate_size,
                    mlp_bias=config.mlp_bias,
                    hidden_act=config.hidden_act,
                    rms_norm_eps=config.rms_norm_eps,
                    rms_norm_type=config.rms_norm_type,
                    attention_config=attention_config,
                    layer_type=config.layers_type[layer_idx],
                    rope_scaling_cfg=config.rope_scaling_cfg,
                    generate_config=config.generate_config,
                    float8_cfg=config.float8_cfg,
                    layer_idx=layer_idx,
                )
            else:
                layers[str(layer_idx)] = self.moe_decoder_layer_cls(
                    hidden_size=config.hidden_size,
                    intermediate_size=config.intermediate_size,
                    moe_intermediate_size=config.moe_intermediate_size,
                    mlp_bias=config.mlp_bias,
                    gate_bias=config.gate_bias,
                    moe_bias=config.moe_bias,
                    hidden_act=config.hidden_act,
                    rms_norm_eps=config.rms_norm_eps,
                    rms_norm_type=config.rms_norm_type,
                    num_experts_per_tok=config.num_experts_per_tok,
                    n_routed_experts=config.n_routed_experts,
                    n_shared_experts=config.n_shared_experts,
                    with_shared_expert_gate=config.with_shared_expert_gate,
                    hidden_factor=config.hidden_factor,
                    layer_type=config.layers_type[layer_idx],
                    attention_config=attention_config,
                    rope_scaling_cfg=config.rope_scaling_cfg,
                    generate_config=config.generate_config,
                    router_config=config.router,
                    router_compute_dtype=config.router_compute_dtype,
                    moe_act_fn_cfg=config.moe_act_fn_cfg,
                    float8_cfg=config.float8_cfg,
                    layer_idx=layer_idx,
                    dispatcher=config.dispatcher,
                    ep_mesh=self.ep_mesh,
                    expert_tp_mesh=self.expert_tp_mesh,
                    ep_tp_mesh=self.ep_tp_mesh,
                )
                if self.config.freeze_routers:
                    gate = _router_gate_of(layers[str(layer_idx)])
                    if gate is not None:
                        gate.requires_grad_(False)
                        gate.eval()
                    log_rank0.info(f"Freeze MoE Router in layer {layer_idx}")

        layers.__class__.__repr__ = module_dict_repr  # type: ignore[method-assign]
        return layers

    def build_mtp_block(self, config: MoEConfig) -> MTPBlock:
        """Build MTP block with MoE decoder layers.

        Args:
            config (MoEConfig): Model configuration.

        Returns:
            MTPBlock: Constructed MTP block.
        """
        mtp_config = config.mtp_config
        assert mtp_config is not None, "mtp_config must be provided"

        mtp_layers = []
        # Get attention config for MTP layers (use last layer's config)
        last_layer_idx = config.num_hidden_layers - 1
        layers_type_list = config.layers_type
        attention_config: Any
        if layers_type_list[last_layer_idx] in ["full_attention", "sliding_attention"]:
            attention_config = config.attention
        elif layers_type_list[last_layer_idx] == "linear_attention":
            assert config.linear_attention is not None, (
                "linear_attention config must be provided for linear_attention layer"
            )
            attention_config = config.linear_attention
        else:
            raise ValueError(f"Unsupported layer type {layers_type_list[last_layer_idx]}")

        num_physical_layer = 1 if mtp_config.share_weights else mtp_config.num_layers
        for i in range(num_physical_layer):
            # Build MoE decoder layer for MTP
            decoder_layer = self.moe_decoder_layer_cls(
                hidden_size=config.hidden_size,
                intermediate_size=config.intermediate_size,
                moe_intermediate_size=config.moe_intermediate_size,
                mlp_bias=config.mlp_bias,
                gate_bias=config.gate_bias,
                moe_bias=config.moe_bias,
                hidden_act=config.hidden_act,
                rms_norm_eps=config.rms_norm_eps,
                rms_norm_type=config.rms_norm_type,
                num_experts_per_tok=config.num_experts_per_tok,
                n_routed_experts=config.n_routed_experts,
                n_shared_experts=config.n_shared_experts,
                with_shared_expert_gate=config.with_shared_expert_gate,
                hidden_factor=config.hidden_factor,
                layer_type=layers_type_list[last_layer_idx],
                attention_config=attention_config,
                rope_scaling_cfg=config.rope_scaling_cfg,
                generate_config=config.generate_config,
                router_config=config.router,
                router_compute_dtype=config.router_compute_dtype,
                moe_act_fn_cfg=config.moe_act_fn_cfg,
                float8_cfg=config.float8_cfg,
                layer_idx=config.num_hidden_layers + i,
                dispatcher=config.dispatcher,
                ep_mesh=self.ep_mesh,
                expert_tp_mesh=self.expert_tp_mesh,
                ep_tp_mesh=self.ep_tp_mesh,
            )

            # Wrap decoder layer in MTPLayer
            mtp_layer = self.mtp_layer_cls(
                hidden_size=config.hidden_size,
                rms_norm_eps=config.rms_norm_eps,
                rms_norm_type=config.rms_norm_type,
                decoder_layer=decoder_layer,
                float8_cfg=config.float8_cfg,
            )
            mtp_layers.append(mtp_layer)

        return self.mtp_block_cls(
            mtp_config=mtp_config,
            mtp_layers=mtp_layers,
        )

    @override
    def from_hf(
        self,
        hf_path: str | Path,
        strict: bool = True,
        *,
        load_device: torch.device | str | None = None,
    ) -> tuple:
        # If model is built on meta device, we need to rebuild rotary embedding since from_hf will not
        # load the `inv_freq` of RotaryEmbedding which is a inpersisitent buffer.
        # This is used for training without FSDP.
        # remove this because init with actual device already
        # For FoPE, the rotary_emb parameters (such as sin_coef) were already sharded by full_shard previously.
        # However, rebuilding them here would revert sin_coef back to its pre-sharded state, causing issues like dimension mismatches during loading.
        # self.rotary_emb = self.build_rotary_embedding(self.config).to(self.device)

        # logger.debug(f"before load hf: self.rotary_emb.sin_coef = {self.rotary_emb.sin_coef}, self.rotary_emb.cos_coef = {self.rotary_emb.cos_coef}")
        loaded_keys, unloaded_keys, missing_keys = super().from_hf(hf_path, strict, load_device=load_device)
        # logger.debug(f"after load hf: self.rotary_emb.sin_coef = {self.rotary_emb.sin_coef}, self.rotary_emb.cos_coef = {self.rotary_emb.cos_coef}")

        return loaded_keys, unloaded_keys, missing_keys

    @override
    def fully_shard(
        self,
        fsdp_config: FSDPConfig,
        *,
        materialize_device: torch.device | str | None = None,
    ) -> Self:
        if fsdp_config.hsdp_sharding_size is not None and self.config.expert_tp_size > 1:
            raise NotImplementedError("HSDP with ExpertTP is not supported")

        self.fsdp_config = fsdp_config
        assert self.fsdp_config.ep_size == self.config.ep_size
        if self.config.head_fp32(self.fsdp_config):
            self.precision.pin_unit(self.lm_head)
        self._init_device_mesh(fsdp_config)

        if self.config.float8_cfg is not None:
            # As we modify the shape of the model's parameters,
            # we need to reinitialize the load spec mapping.
            Float8Handler.pad_for_fsdp(self, cast(DeviceMesh, self.fsdp_mesh), callback_after_pad=self._init_load_spec)

        # Just for narrowing the type of self.fsdp_mesh and self.ep_mesh
        assert self.fsdp_mesh is not None
        assert self.ep_mesh is not None
        assert self.fsdp_config is not None

        if self.fsdp_config.requires_grad:
            for module in self.modules():
                for p_name, param in module.named_parameters(recurse=False):
                    if param.requires_grad:
                        param_fp32 = torch.nn.Parameter(param.to(dtype=torch.float32))
                        setattr(module, p_name, param_fp32)
        else:
            for param in self.parameters():
                param.requires_grad = False

        tp_enabled = self.expert_tp_mesh is not None and self.expert_tp_mesh.size() > 1
        if self.ep_mesh.size() > 1 or tp_enabled:
            # 中文注释：不开 EP 但开启 expert TP 时，非 expert 参数仍是 TP rank 间的逻辑副本，
            # 需要显式放到 Replicate DTensor 上，后续梯度才会跨 expert TP 平均。
            self._replicate_other_params(self)

        # Although rotary_emb was already constructed in __init__, it was built on the meta device.
        # Here we need to rebuild it on the actual device to calculate coefficients like inv_freq.
        # xTODO: remove this because init with actual device already, Check it
        # self.rotary_emb = self.build_rotary_embedding(self.config).to(self.device)

        mp_policy = MixedPrecisionPolicy(
            param_dtype=self.fsdp_config.param_dtype, reduce_dtype=fsdp_config.reduce_dtype
        )
        self.precision.set_default_mp_policy(mp_policy)
        checkpoint_preserve_rng_state = fsdp_config.checkpoint_preserve_rng_state

        for layer_idx, layer in tqdm(self.layers.items(), desc="[FSDP Sharding]"):
            layer_idx = int(layer_idx)
            if self._should_recompute(
                layer_idx=layer_idx,
                mtp_idx=None,
            ):
                layer = apply_activation_checkpointing(
                    layer,
                    preserve_rng_state=checkpoint_preserve_rng_state,
                )

            self.layers[str(layer_idx)] = layer
            if layer_idx >= len(self.layers) - 1 and self.mtp_block is None:
                reshard_after_forward = False
            else:
                reshard_after_forward = self.fsdp_config.reshard_after_forward

            self._fully_shard(
                mesh=self.fsdp_mesh if self.hsdp_mesh is None else self.hsdp_mesh,
                reshard_after_forward=reshard_after_forward,
                offload_policy=CPUOffloadPolicy() if self.fsdp_config.cpu_offload else None,
                module=layer,
            )

        for layer_cur, layer_next in zip(
            list(self.layers.values())[:-1],
            list(self.layers.values())[1:],
        ):
            layer_cur.set_modules_to_forward_prefetch([layer_next])  # type: ignore

        self._fully_shard(
            mesh=self.fsdp_mesh if self.hsdp_mesh is None else self.hsdp_mesh,
            reshard_after_forward=self.config.embed_reshard_after_forward,
            offload_policy=CPUOffloadPolicy() if self.fsdp_config.cpu_offload else None,
            module=self.embed_tokens,
        )

        self._fully_shard(
            mesh=self.fsdp_mesh if self.hsdp_mesh is None else self.hsdp_mesh,
            reshard_after_forward=self.fsdp_config.reshard_after_forward,
            offload_policy=CPUOffloadPolicy() if self.fsdp_config.cpu_offload else None,
            module=self.norm,
        )

        self._fully_shard(
            mesh=self.fsdp_mesh if self.hsdp_mesh is None else self.hsdp_mesh,
            reshard_after_forward=False,
            offload_policy=CPUOffloadPolicy() if self.fsdp_config.cpu_offload else None,
            module=self.lm_head,
        )

        # Shard MTP block if it exists
        if self.mtp_block is not None:
            for mtp_idx, mtp_layer in enumerate(self.mtp_block.layers):
                if self._should_recompute(None, mtp_idx=mtp_idx) or (
                    self.config.mtp_config is not None and self.config.mtp_config.share_weights
                ):  # share mtp head must recompute
                    mtp_layer = apply_activation_checkpointing(
                        mtp_layer,
                        preserve_rng_state=checkpoint_preserve_rng_state,
                    )
                self.mtp_block.layers[mtp_idx] = mtp_layer

                reshard_after_forward = mtp_idx != len(self.mtp_block.layers) - 1
                self._fully_shard(
                    mesh=self.fsdp_mesh if self.hsdp_mesh is None else self.hsdp_mesh,
                    reshard_after_forward=reshard_after_forward,
                    offload_policy=CPUOffloadPolicy() if self.fsdp_config.cpu_offload else None,
                    module=mtp_layer,
                )
                if mtp_idx == 0:
                    layer_next.set_modules_to_forward_prefetch([mtp_layer])  # type: ignore

            if self.config.mtp_config is not None and self.config.mtp_config.num_layers > 0:
                for prev_mtp_layer, next_mtp_layer in zip(
                    list(self.mtp_block.layers)[:-1],
                    list(self.mtp_block.layers)[1:],
                ):
                    prev_mtp_layer.set_modules_to_forward_prefetch([next_mtp_layer])  # type: ignore

        self._fully_shard(
            mesh=self.fsdp_mesh if self.hsdp_mesh is None else self.hsdp_mesh,
            reshard_after_forward=self.fsdp_config.reshard_after_forward,
            offload_policy=CPUOffloadPolicy() if self.fsdp_config.cpu_offload else None,
        )
        self.set_modules_to_forward_prefetch([self.embed_tokens, self.layers["0"]])  # type: ignore

        for _, module in self.named_modules():
            if isinstance(module, nn.Embedding):
                module.forward = types.MethodType(self.patched_emb_forward, module)  # type: ignore

        self._init_load_spec()
        self._to_empty_meta(materialize_device)
        return self

    @property
    @override
    def default_compile_cfg(self) -> dict[str, TorchCompileOption]:
        if use_moe_ep_compile_cfg(self.config):
            return MOE_EP_COMPILE_CFG
        return MOE_NON_EP_COMPILE_CFG

    @property
    def need_update_bias(self) -> bool:
        router_config = self.config.router
        return isinstance(router_config, NoAuxRouterConfig) and router_config.router_bias_update_speed > 0

    @torch.no_grad  # type: ignore
    def scale_and_reduce_grad(self):
        # Deliberately not calling `super()`: the selection below already covers every pinned FP32
        # parameter (they are DTensors with a Replicate dimension), and reducing them twice would
        # square the mean.
        expert_parallel_size = (self.ep_mesh.size() if self.ep_mesh is not None else 1) * self.config.expert_tp_size
        # 按 MoEBlock 组件身份识别专家参数，同时兼容挂在新 MoEFFN(layer.mlp.experts) 或自定义槽位下的 MoEBlock
        expert_param_ids = {id(p) for _, blk in self.iter_moe_blocks() for p in blk.parameters()}

        def jobs():
            for name, param in self.trainable_parameters():
                if param.grad is None:
                    continue
                # 中文注释：expert 参数会在 EP 和 expert TP 维度上看到全量 token 梯度和，
                # 需要按参与该 expert 计算的 rank 数平均，才能对齐普通 DP/FSDP baseline。
                if expert_parallel_size > 1 and (id(param) in expert_param_ids or ".experts" in name):
                    param.grad.div_(expert_parallel_size)  # type: ignore
                    continue
                yield name, param

        reduce_replicated_grads(jobs(), accumulation_dtype=self.replica_reduce_dtype)

    def cal_grad_norm(self, grads: list[DTensor], dtype=torch.float32):
        # Keep the established reduction order (and therefore FP8 training
        # baseline) when Expert TP is disabled. The custom path below is only
        # needed for Expert TP's additional interleaved shard placement.
        if self.config.expert_tp_size <= 1:
            return super().cal_grad_norm(grads, dtype=dtype)

        from xtuner.v1.utils.grad_norm import group_tensors_by_device_mesh_and_placements

        grouped_grads = group_tensors_by_device_mesh_and_placements(grads)
        if len(grads) == 0:
            return torch.tensor(0.0, dtype=dtype), grouped_grads

        total_norm_squared = torch.zeros((), dtype=dtype, device=grads[0].device)
        for name, param in self.trainable_parameters():
            grad = param.grad
            if grad is None:
                continue

            local_grad = grad.to_local() if isinstance(grad, DTensor) else grad
            local_norm_squared = torch.linalg.vector_norm(local_grad, ord=2.0, dtype=dtype) ** 2
            if isinstance(grad, DTensor):
                for i, placement in enumerate(grad.placements):
                    if is_sharded_placement(placement):
                        dist.all_reduce(local_norm_squared, group=grad.device_mesh.get_group(i))
                    elif isinstance(placement, Replicate):
                        pass
                    else:
                        raise ValueError(f"Unsupported placement type {placement} in clip_grad_norm")

            total_norm_squared += local_norm_squared

        grad_norm = total_norm_squared**0.5
        grad_norm = grad_norm.to(grads[0].dtype)
        return grad_norm, grouped_grads

    def _init_device_mesh(self, fsdp_config: FSDPConfig):
        self.fsdp_config = fsdp_config

        device = DEVICE
        world_size = dist.get_world_size()
        expert_tp_size = self.config.expert_tp_size if self.config.expert_tp_size > 1 else 1
        experts_fsdp_size = world_size // (self.fsdp_config.ep_size * expert_tp_size)

        if self.fsdp_config.hsdp_sharding_size is None:
            if expert_tp_size > 1:
                model_mesh = get_device_mesh(
                    device,
                    (experts_fsdp_size, self.fsdp_config.ep_size, expert_tp_size),
                    mesh_dim_names=(
                        f"{self.config.mesh_prefix}.fsdp",
                        f"{self.config.mesh_prefix}.ep",
                        f"{self.config.mesh_prefix}.etp",
                    ),
                )
            else:
                model_mesh = get_device_mesh(
                    device,
                    (experts_fsdp_size, self.fsdp_config.ep_size),
                    mesh_dim_names=(f"{self.config.mesh_prefix}.fsdp", f"{self.config.mesh_prefix}.ep"),
                )
            self._world_mesh = model_mesh
            if self.ep_mesh is not None:
                # WARN: This assertion is **VERY** important.
                # FSDP requires that `device_mesh` shares the same root mesh across all mesh dimensions.
                # If not, it will raise an AssertionError:
                # "FSDP requires the DP and TP mesh to have the same parent mesh but got:
                #  DP's global mesh: {dp_global_mesh}\nTP's global mesh: {tp_global_mesh}"
                # ...
                # For MoE models that can perform inference independently without FSDP,
                # they build their own `ep_mesh`, which may not initially share the same root mesh
                # as `fsdp_mesh`. However, PyTorch's mesh management uses global logic: when a
                # submesh with an existing name is accessed (e.g., `model_mesh[f"{self.config.mesh_prefix}.ep"]`),
                # it creating a new submesh with the same **hash** as the existing `ep_mesh`
                # ...
                # FSDP's mesh manage the parent-child mapping by _mesh_resources, of which the key is the child mesh
                # and the value is the parent mesh, then, something interesting happened:
                # >>> print(id(old_ep_mesh), hash(old_ep_mesh))
                # 9753864, 6644214454873602895
                # >>> print(id(new_ep_mesh), hash(new_ep_mesh))
                # 9753878, 6644214454873602895
                # >>> _mesh_resources.get_root_mesh(old_ep_mesh) == _mesh_resources.get_root_mesh(new_ep_mesh)
                # True
                # Aha, although `old_ep_mesh` and `new_ep_mesh` are two different mesh, but `_mesh_resources` think
                # they share the same root mesh, which follows FSDP's assumption.
                # ...
                # Although I think it is an unexpected behavior of PyTorch's mesh management, but we can take
                # advantage of it to satisfy FSDP's requirement without changing the original `ep_mesh`.
                _new_created_ep_mesh = model_mesh[f"{self.config.mesh_prefix}.ep"]
                assert _new_created_ep_mesh.mesh_dim_names == self.ep_mesh.mesh_dim_names, (
                    f"FSDP enabled, it requires the name of new created `ep_mesh`: {_new_created_ep_mesh.mesh_dim_names}"  # noqa: E501
                    f"equals to the origin one: {self.ep_mesh.mesh_dim_names}"
                )
                assert torch.equal(self.ep_mesh.mesh, model_mesh[f"{self.config.mesh_prefix}.ep"].mesh), (
                    "FSDP enabled, it requires the `ep_size` of model config equals to the `ep_size` of FSDPConfig."
                )
            else:
                self.ep_mesh = model_mesh[f"{self.config.mesh_prefix}.ep"]

            if expert_tp_size > 1:
                new_expert_tp_mesh = model_mesh[f"{self.config.mesh_prefix}.etp"]
                if self.expert_tp_mesh is not None:
                    assert new_expert_tp_mesh.mesh_dim_names == self.expert_tp_mesh.mesh_dim_names
                    assert torch.equal(self.expert_tp_mesh.mesh, new_expert_tp_mesh.mesh)
                else:
                    self.expert_tp_mesh = new_expert_tp_mesh

            self.fsdp_mesh = model_mesh[f"{self.config.mesh_prefix}.fsdp"]
        else:
            assert self.fsdp_config.ep_size == 1, "Currently, HSDP requires expert parallel size to be 1"
            ep_mesh = get_device_mesh(device, (world_size, 1), mesh_dim_names=("_", f"{self.config.mesh_prefix}.ep"))[
                f"{self.config.mesh_prefix}.ep"
            ]
            if self.ep_mesh is not None:
                assert self.ep_mesh == ep_mesh, "ep_mesh should be the same as the previous one"
            self.ep_mesh = ep_mesh
            self.hsdp_mesh = get_device_mesh(
                device,
                (
                    experts_fsdp_size // self.fsdp_config.hsdp_sharding_size,
                    self.fsdp_config.hsdp_sharding_size,
                ),
                mesh_dim_names=(
                    f"{self.config.mesh_prefix}.hsdp_replicate",
                    f"{self.config.mesh_prefix}.hsdp_shard",
                ),
            )
            self.fsdp_mesh = self.hsdp_mesh[f"{self.config.mesh_prefix}.hsdp_shard"]

    def _replicate_other_params(self, model: nn.Module):
        def traverse(module: nn.Module) -> None:
            if isinstance(module, MoEBlock):
                # Expert params are already partitioned by build_grouped_linear.
                return
            for name, param in module.named_parameters(recurse=False):
                assert self.ep_mesh is not None
                replicate_mesh = self.ep_mesh
                placements = [Replicate()]
                if self.expert_tp_mesh is not None and self.expert_tp_mesh.size() > 1:
                    assert self._world_mesh is not None
                    # Keep both model-parallel dimensions attached to the FSDP
                    # root mesh. A separately flattened mesh is cached globally
                    # by PyTorch and can lose that parent on a later model build.
                    replicate_mesh = self._world_mesh[
                        (f"{self.config.mesh_prefix}.ep", f"{self.config.mesh_prefix}.etp")
                    ]
                    placements = [Replicate(), Replicate()]
                dist_param = nn.Parameter(
                    distribute_tensor(param, replicate_mesh, placements),
                    requires_grad=param.requires_grad,
                )
                module.register_parameter(name, dist_param)
            for child in module.children():
                traverse(child)

        traverse(model)

    @staticmethod
    def patched_emb_forward(self, input):
        if isinstance(self.weight, DTensor):
            w = self.weight.to_local()
        else:
            w = self.weight
        return F.embedding(
            input,
            w,
            self.padding_idx,
            self.max_norm,
            self.norm_type,
            self.scale_grad_by_freq,
            self.sparse,
        )

    def _should_recompute(
        self,
        layer_idx: int | None,
        mtp_idx: int | None,
    ) -> bool:
        """Determine if a layer should use gradient checkpointing
        (recomputation).

        The recomputation strategy treats decoder layers and MTP layers as a single
        sequence. The recompute_ratio is applied to the total layer count. The last
        layer in the entire model is never recomputed to avoid unnecessary overhead.

        Args:
            layer_idx (int | None): Index of the decoder layer (0-based). None if this
                is an MTP layer.
            mtp_idx (int | None): Index of the MTP layer (0-based). None if this is a
                decoder layer.

        Returns:
            bool: True if the layer should use gradient checkpointing, False otherwise.

        Example:
            Configuration: 7 decoder layers, 3 MTP layers, recompute_ratio=0.8
            - Total layers: 10
            - Recompute layers: int(10 * 0.8) = 8
            - Layer mapping:
                * Decoder 0-6 → global index 0-6 (7 layers)
                * MTP 0-2 → global index 7-9 (3 layers)
            - Recomputation decision:
                * Global 0-7 (decoder 0-6, MTP 0): recompute ✓
                * Global 8 (MTP 1): no recompute
                * Global 9 (MTP 2, last layer): no recompute (forced)
        """
        num_layers = self.config.num_hidden_layers
        if self.config.mtp_config is not None:
            mtp_layers = 1 if self.config.mtp_config.share_weights else self.config.mtp_config.num_layers
        else:
            mtp_layers = 0
        recompute_ratio = self.fsdp_config.recompute_ratio if self.fsdp_config is not None else 0.0

        total_layers = num_layers + mtp_layers
        num_recompute_layers = int(total_layers * recompute_ratio)

        # Determine the global layer index (0-based)
        if layer_idx is not None:
            # This is a decoder layer
            global_idx = layer_idx
        else:
            # This is an MTP layer (comes after all decoder layers)
            assert mtp_idx is not None, "Either layer_idx or mtp_idx must be provided"
            global_idx = num_layers + mtp_idx

        # Last layer is never recomputed
        if global_idx == total_layers - 1:
            return False

        # Recompute if within the recompute range
        return global_idx < num_recompute_layers

    # NOTE: Add this overload for inferring the return type for easier type checking and using
    @overload  # type: ignore
    def __call__(  # type: ignore
        self,
        seq_ctx: SequenceContext,
        loss_ctx: MoELossContextDict | None,
    ) -> MoEModelOutputs: ...

    @overload  # type: ignore
    def __call__(  # type: ignore
        self,
        seq_ctx: list[SequenceContext],
        loss_ctx: list[MoELossContextDict],
    ) -> MoEModelOutputs: ...

    __call__ = nn.Module.__call__
