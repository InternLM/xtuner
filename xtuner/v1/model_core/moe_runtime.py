"""Pluggable ``MoERuntime`` and 5-stage ``EPExecutionRuntime`` lifecycle seam."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING, Any, cast

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.distributed._functional_collectives import all_reduce

from xtuner.v1.config import FSDPConfig
from xtuner.v1.data_proto import SequenceContext
from xtuner.v1.loss import (
    AuxLossContext,
    BalancingLossContext,
    MTPE2ETVLossContext,
    MTPLossContext,
    ZLossContext,
)
from xtuner.v1.loss.mtp_loss import MTPE2ETVLossConfig, MTPLossConfig
from xtuner.v1.model_core.checkpointing import is_checkpoint_replay
from xtuner.v1.model_core.types import (
    BalancingContext,
    BatchForwardInfo,
    MoEBatchForwardInfo,
    MoELossContextDict,
    MoEModelOutputs,
    ZContext,
)
from xtuner.v1.module_core.decoder_layer.contract import Router, RouterConfig
from xtuner.v1.module_core.decoder_layer.moe_components import MoEGate
from xtuner.v1.module_core.decoder_layer.moe_ffn import MoEFFN
from xtuner.v1.module_core.grouped_linear import MoEBlock


if TYPE_CHECKING:
    from xtuner.v1.model_core.backbone import TransformerBackbone


def iter_moe_blocks(root: nn.Module) -> list[tuple[str, MoEBlock]]:
    """Return all ``(fqn, MoEBlock)`` pairs under ``root`` by module type."""
    return [(fqn, mod) for fqn, mod in root.named_modules() if isinstance(mod, MoEBlock)]


def iter_moe_ffns(root: nn.Module) -> list[tuple[str, MoEFFN]]:
    """Return all ``(fqn, MoEFFN)`` pairs under ``root`` by module type."""
    return [(fqn, mod) for fqn, mod in root.named_modules() if isinstance(mod, MoEFFN)]


def _router_gate_of(module: nn.Module) -> nn.Module | None:
    if isinstance(module, MoEFFN):
        return module.gate
    mlp = getattr(module, "mlp", None)
    if isinstance(mlp, MoEFFN):
        return mlp.gate
    gate = getattr(module, "gate", None)
    return gate if isinstance(gate, nn.Module) else None


# 预留接缝：EP 执行运行时 5 阶段生命周期（register_moe_blocks / shard_and_attach / prepare_forward / scale_and_reduce_grad / destroy），为未来 HybridEP/DeepEP 缓冲管理与通信重叠留出无侵入替换口
class EPExecutionRuntime:
    """Replaceable 5-stage EP execution lifecycle."""

    def register_moe_blocks(self, blocks: Sequence[tuple[str, MoEBlock]]) -> None:
        raise NotImplementedError

    def shard_and_attach(
        self, model: TransformerBackbone[Any, Any, Any], fsdp_config: FSDPConfig, **kwargs: Any
    ) -> None:
        raise NotImplementedError

    def prepare_forward(self, seq_ctx: SequenceContext | list[SequenceContext]) -> None:
        raise NotImplementedError

    def scale_and_reduce_grad(self, model: TransformerBackbone[Any, Any, Any]) -> None:
        raise NotImplementedError

    def destroy(self) -> None:
        """Release EP runtime-owned buffers/handles (never destroy cached ``DeviceMesh`` process groups)."""
        return None


class DefaultEPExecutionRuntime(EPExecutionRuntime):
    """Default EP lifecycle preserving current XTuner EP/ETP setup and grad reduction."""

    def __init__(self) -> None:
        self.blocks: list[tuple[str, MoEBlock]] = []
        self.exec_order: list[str] = []

    def register_moe_blocks(self, blocks: Sequence[tuple[str, MoEBlock]]) -> None:
        self.blocks = list(blocks)
        self.exec_order = [fqn for fqn, _ in self.blocks]

    def shard_and_attach(
        self, model: TransformerBackbone[Any, Any, Any], fsdp_config: FSDPConfig, **kwargs: Any
    ) -> None:
        del fsdp_config
        blocks = kwargs.get("moe_blocks")
        if blocks is None:
            blocks = iter_moe_blocks(model)
        self.register_moe_blocks(blocks)

    def prepare_forward(self, seq_ctx: SequenceContext | list[SequenceContext]) -> None:
        return None

    def scale_and_reduce_grad(self, model: TransformerBackbone[Any, Any, Any]) -> None:
        # 梯度缩放与复制参数归约由 FSDPSharder.reduce_gradients 单跳线性执行；此处留作自定义 EP 运行时扩展钩子。
        del model
        return None

    def destroy(self) -> None:
        self.blocks.clear()
        self.exec_order.clear()


# 预留接缝：异构 MoE 层扩展点——按 MoEBlock 独立校验 n_experts % ep_size == 0，并按层动态 (n_experts, top_k) 分桶累计跨微批 AuxLoss（支持主干 384 专家与草稿 128 专家共存）
class MoERuntime:
    """Model-scoped MoE block discovery, EP validation, router control, and aux-loss accounting."""

    def __init__(
        self,
        model: TransformerBackbone[Any, Any, Any] | None = None,
        *,
        ep_size: int | None = None,
        expert_tp_size: int | None = None,
        intra_layer_micro_batch: int = 1,
        ep_runtime: EPExecutionRuntime | None = None,
    ) -> None:
        self._model = model
        config = getattr(model, "config", None)
        self.ep_size = int(ep_size if ep_size is not None else getattr(config, "ep_size", 1) or 1)
        self.expert_tp_size = int(
            expert_tp_size if expert_tp_size is not None else getattr(config, "expert_tp_size", 1) or 1
        )
        self.intra_layer_micro_batch = intra_layer_micro_batch
        self.ep_runtime = ep_runtime if ep_runtime is not None else DefaultEPExecutionRuntime()
        self._ep_recv_tokens: list[int] | None = None

    def _resolve_model(
        self, model: TransformerBackbone[Any, Any, Any] | None = None
    ) -> TransformerBackbone[Any, Any, Any]:
        target = model if model is not None else self._model
        if target is None:
            raise RuntimeError("MoERuntime has no bound model")
        return target

    # 预留接缝：异构 MoE 层扩展点——按 MoEBlock 独立校验 n_experts % ep_size == 0，并按层动态 (n_experts, top_k) 分桶累计跨微批 AuxLoss（支持主干 384 专家与草稿 128 专家共存）
    def validate_ep_divisibility(self, root: nn.Module | None = None, ep_size: int | None = None) -> None:
        root = root if root is not None else self._model
        ep = int(ep_size if ep_size is not None else self.ep_size)
        if ep < 1:
            raise ValueError(f"ep_size must be >= 1, got {ep}")
        if root is None:
            return
        blocks = iter_moe_blocks(root)
        if blocks:
            self.ep_runtime.register_moe_blocks(blocks)
        for fqn, block in blocks:
            n_experts = int(getattr(block, "num_routed_experts", getattr(block, "n_experts", 0)))
            if n_experts % ep != 0:
                raise ValueError(
                    f"MoEBlock {fqn!r} has n_experts={n_experts} which is not divisible by ep_size={ep}. "
                    "Each MoEBlock is validated independently to support heterogeneous expert counts."
                )

    def iter_moe_blocks(self, root: nn.Module | None = None) -> list[tuple[str, MoEBlock]]:
        root = root if root is not None else self._model
        return iter_moe_blocks(root) if root is not None else []

    def iter_moe_ffns(self, root: nn.Module | None = None) -> list[tuple[str, MoEFFN]]:
        root = root if root is not None else self._model
        return iter_moe_ffns(root) if root is not None else []

    def freeze_routers(self, freeze: bool = True, root: nn.Module | None = None) -> None:
        root = root if root is not None else self._model
        if root is None:
            return
        for module in root.modules():
            if isinstance(module, MoEFFN):
                module.gate.requires_grad_(not freeze)
                if freeze:
                    module.gate.eval()

    def set_recv_tokens_hook(self, hook: Callable[[int], None] | None, root: nn.Module | None = None) -> None:
        root = root if root is not None else self._model
        if root is None:
            return
        for module in root.modules():
            if isinstance(module, MoEFFN):
                module.recv_tokens_hook = hook

    def begin_step_load_tracking(self) -> None:
        """Start collecting per-dispatch local token rows for one training step."""
        target = self._resolve_model()
        ep_mesh = getattr(target, "ep_mesh", None)
        if ep_mesh is None or ep_mesh.size() <= 1:
            return
        self._ep_recv_tokens = []
        self.set_recv_tokens_hook(self._record_ep_recv_tokens)

    def _record_ep_recv_tokens(self, num_tokens: int) -> None:
        # Activation checkpointing replays the dispatch during backward; count only the original forward.
        if self._ep_recv_tokens is not None and not is_checkpoint_replay():
            self._ep_recv_tokens.append(num_tokens)

    def _extract_aux_loss_ctx(
        self, loss_ctx: list[Any] | Any
    ) -> tuple[list[BalancingLossContext] | BalancingLossContext | None, list[ZLossContext] | ZLossContext | None]:
        if loss_ctx is None:
            return None, None
        if isinstance(loss_ctx, list):
            balancing_ctx: list[BalancingLossContext] = []
            z_ctx: list[ZLossContext] = []
            for ctx in loss_ctx:
                if ctx is None:
                    continue
                ctx_bal = ctx.get("balancing")
                if ctx_bal is not None:
                    balancing_ctx.append(ctx_bal)
                ctx_z = ctx.get("z_loss")
                if ctx_z is not None:
                    z_ctx.append(ctx_z)
            return (balancing_ctx or None), (z_ctx or None)
        return loss_ctx.get("balancing"), loss_ctx.get("z_loss")

    def _z_loss_dist_token_count(
        self,
        z_ctx: list[ZLossContext] | ZLossContext | None,
        num_tokens_local: int,
        device: torch.device | str | int,
    ) -> tuple[torch.Tensor | None, int]:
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

    def prepare_loss_contexts(
        self,
        loss_ctx: list[Any] | Any,
        num_tokens_local: int,
        device: torch.device | str | int,
    ) -> tuple[
        list[BalancingLossContext] | BalancingLossContext | None,
        list[ZLossContext] | ZLossContext | None,
        torch.Tensor | None,
        int,
    ]:
        balancing_ctx, z_ctx = self._extract_aux_loss_ctx(loss_ctx)
        num_tokens_global, world_size = self._z_loss_dist_token_count(z_ctx, num_tokens_local, device)
        return balancing_ctx, z_ctx, num_tokens_global, world_size

    def accumulate_layer_router(
        self,
        hidden_states: torch.Tensor,
        router_results: Mapping[str, torch.Tensor],
        *,
        nonpad_indices: torch.Tensor | None,
        balancing_ctx: BalancingContext = None,
        z_ctx: ZContext = None,
        num_tokens_local: int = 0,
        num_tokens_global: torch.Tensor | None = None,
        world_size: int = 1,
    ) -> torch.Tensor:
        target = self._resolve_model()
        aux_loss: AuxLossContext | None = target.aux_loss
        if aux_loss is None:
            return hidden_states
        router_weights = router_results["router_weights"]
        router_logits = router_results["logits"]
        topk_ids = router_results["topk_ids"]
        if nonpad_indices is not None:
            router_weights = router_weights.index_select(0, nonpad_indices).contiguous()
            router_logits = router_logits.index_select(0, nonpad_indices).contiguous()
            topk_ids = topk_ids.index_select(0, nonpad_indices).contiguous()
        return aux_loss.accumulate(
            selected_router_weights=router_weights.float(),
            selected_router_logits=router_logits.float(),
            selected_experts=topk_ids,
            hidden_states=hidden_states,
            balancing_ctx=balancing_ctx,
            z_ctx=z_ctx,
            num_tokens_local=num_tokens_local,
            num_tokens_global=num_tokens_global,
            world_size=world_size,
            n_routed_experts=int(router_weights.shape[-1]),
            num_experts_per_tok=int(topk_ids.shape[-1]),
        )

    def need_update_bias(self, model: TransformerBackbone[Any, Any, Any] | None = None) -> bool:
        target = self._resolve_model(model)
        router_config = cast(RouterConfig | None, getattr(target.config, "router", None))
        if router_config is None or not router_config.supports_bias_update:
            return False
        return float(getattr(router_config, "router_bias_update_speed", 0.0)) > 0

    @torch.no_grad()
    def update_bias(self, total_expert_counts_pre_iter: torch.Tensor, expected_loads: torch.Tensor) -> None:
        """Auxiliary-Loss-Free Load Balancing bias update (https://arxiv.org/abs/2408.15664)."""
        target = self._resolve_model()
        config = target.config
        if config.freeze_routers:
            return
        router_config = cast(RouterConfig, config.router)
        bias_update_speed = float(getattr(router_config, "router_bias_update_speed", 0.0))
        first_k_dense_replace = getattr(config, "first_k_dense_replace", 0)
        n_layer, _ = total_expert_counts_pre_iter.size()

        # AuxLoss accumulates MoE stats in forward order: main MoE layers first,
        # then logical MTP depths. Shared-weight MTP has one physical gate for
        # several rows, so aggregate those rows before updating that gate once.
        gate_loads: list[tuple[MoEGate, torch.Tensor, torch.Tensor]] = []
        stats_idx = 0
        for layer_idx, layer in target.layers.items():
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

        if target._mtp_training_enabled:
            assert target.mtp_block is not None and config.mtp_config is not None
            mtp_config = config.mtp_config
            mtp_layers = cast(Any, target.mtp_block).layers
            if mtp_config.share_weights:
                end = stats_idx + mtp_config.num_layers
                mtp_gate = _router_gate_of(mtp_layers[0].decoder_layer)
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
                for mtp_layer in mtp_layers:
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
            load_diff = current_loads - expected_load
            update_mask = load_diff != 0  # 只更新需要调整的专家
            updates = torch.where(load_diff > 0, -bias_update_speed, bias_update_speed) * update_mask.float()
            cast(Router, gate.router).update_bias(updates=updates)

    def build_loss_ctx_batch(
        self, data_batch: list[Any], sp_mesh: Any, res: list[dict[str, Any]]
    ) -> list[MoELossContextDict]:
        """Build and calibrate MoE auxiliary and MTP loss contexts on top of LM contexts."""
        model = self._resolve_model()
        config = model.config
        cu_seq_lens_list = [data["seq_ctx"].cu_seq_lens_k for data in data_batch]

        model._add_auxiliary_loss("balancing", getattr(config, "balancing_loss_cfg", None), data_batch, res)
        model._add_auxiliary_loss("z_loss", getattr(config, "z_loss_cfg", None), data_batch, res)

        if model._mtp_training_enabled:
            mtp_config = config.mtp_config
            assert mtp_config is not None
            if mtp_config.loss_type == "e2e_tv":
                tv_loss_cfg = MTPE2ETVLossConfig(
                    ignore_idx=config.lm_loss_cfg.ignore_idx,
                    mode="chunk",
                    chunk_size=mtp_config.tv_loss_chunk_size,
                    loss_reduction=cast(Any, config.lm_loss_cfg).loss_reduction,
                    num_steps=mtp_config.num_layers,
                    detach_mtp_lm_head_weight=mtp_config.detach_mtp_lm_head_weight,
                )
                tv_loss_ctx_list = model._build_loss_ctx(tv_loss_cfg, data_batch, sp_mesh)
                if tv_loss_ctx_list is not None:
                    tv_loss_ctx_list = MTPE2ETVLossContext.build_batches(  # type: ignore[assignment]
                        cast(Any, tv_loss_ctx_list),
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
                        **config.lm_loss_cfg.model_dump(),
                        mtp_depth=mtp_idx + 1,
                        detach_mtp_lm_head_weight=mtp_config.detach_mtp_lm_head_weight,
                    )
                    mtp_loss_ctx_list = model._build_loss_ctx(mtp_loss_cfg, data_batch, sp_mesh)
                    if mtp_loss_ctx_list is not None:
                        mtp_loss_ctx_list = MTPLossContext.build_batches(  # type: ignore[assignment]
                            cast(Any, mtp_loss_ctx_list),
                            cu_seq_lens_list=cu_seq_lens_list,
                            sp_mesh=sp_mesh,
                        )
                        for i, mtp_loss_ctx in enumerate(mtp_loss_ctx_list):
                            if "mtp" not in res[i]:
                                res[i]["mtp"] = []
                            res[i]["mtp"].append(mtp_loss_ctx)  # type: ignore[union-attr]

                for loss_ctx_dict in res:
                    if "mtp" not in loss_ctx_dict:
                        loss_ctx_dict["mtp"] = None
                    loss_ctx_dict["mtp_e2e_tv"] = None
        else:
            for loss_ctx_dict in res:
                loss_ctx_dict["mtp"] = None
                loss_ctx_dict["mtp_e2e_tv"] = None

        return cast(list[MoELossContextDict], res)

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
        target = self._resolve_model()
        self._ep_recv_tokens = None
        self.set_recv_tokens_hook(None)
        assert target.ep_mesh is not None
        ep_size = target.ep_mesh.size()

        # One all_gather per step. Every rank dispatches equally often: the dispatch collectives force it inside
        # an EP group, and the per-forward WORLD all-reduce of aux-loss expert counts forces equal micro-batch
        # counts across groups. Column 0 identifies the EP group by its lowest global rank.
        ep_group_id = min(dist.get_process_group_ranks(target.ep_mesh.get_group()))
        local = torch.tensor([ep_group_id, *recv_tokens], dtype=torch.int64, device=target.device)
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

    def finalize_step_metrics(
        self, batch_outputs: Sequence[MoEModelOutputs], base_info: BatchForwardInfo
    ) -> MoEBatchForwardInfo:
        logs_info = base_info["logs_info"]
        logs_info.update(self._ep_load_info())

        tpe_list = [
            tpe for output in batch_outputs if (tpe := getattr(output, "tokens_per_expert_global", None)) is not None
        ]
        if not tpe_list:
            return cast(MoEBatchForwardInfo, base_info)

        tokens_per_expert_global = torch.zeros_like(tpe_list[0])
        for tpe in tpe_list:
            tokens_per_expert_global += tpe

        avg_count_load = tokens_per_expert_global.float().mean(1)
        max_load_i, _ = torch.max(tokens_per_expert_global, dim=1)
        maxvio_all_layers = (max_load_i - avg_count_load) / avg_count_load
        maxvio = maxvio_all_layers.mean()
        logs_info["maxvio"] = maxvio.item()

        if self.need_update_bias():
            self.update_bias(tokens_per_expert_global, avg_count_load)

        return cast(MoEBatchForwardInfo, base_info)

    def scale_and_reduce_grad(self, model: TransformerBackbone[Any, Any, Any] | None = None) -> None:
        target = self._resolve_model(model)
        self.ep_runtime.scale_and_reduce_grad(target)

    def destroy(self) -> None:
        """Release EP runtime resources and clear token hooks without touching cached DeviceMeshes."""
        self._ep_recv_tokens = None
        self.set_recv_tokens_hook(None)
        self.ep_runtime.destroy()
