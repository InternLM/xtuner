"""Zero-backpointer ``MoERuntime`` and 5-stage ``EPExecutionRuntime`` lifecycle
seam."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any, cast

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.distributed.device_mesh import DeviceMesh

from xtuner.v1.config import FSDPConfig
from xtuner.v1.data_proto import SequenceContext
from xtuner.v1.loss import (
    AuxLossContext,
    BalancingLossContext,
    BaseLossConfig,
    BaseLossContext,
    MTPE2ETVLossContext,
    MTPLossContext,
    ZLossContext,
)
from xtuner.v1.loss.aux_loss import extract_aux_loss_ctx, z_loss_dist_token_count
from xtuner.v1.loss.mtp_loss import MTPE2ETVLossConfig, MTPLossConfig
from xtuner.v1.model.core.runtime_compile import is_checkpoint_replay, unwrap_checkpoint
from xtuner.v1.model.core.types import (
    BalancingContext,
    BatchForwardInfo,
    MoEBatchForwardInfo,
    MoEModelOutputs,
    ZContext,
)
from xtuner.v1.module.decoder_layer.contract import Router, RouterConfig
from xtuner.v1.module.decoder_layer.draft_head import DraftHead
from xtuner.v1.module.decoder_layer.moe_components import MoEGate
from xtuner.v1.module.decoder_layer.moe_ffn import MoEFFN
from xtuner.v1.module.grouped_linear import MoEBlock
from xtuner.v1.utils.dist_utils import get_cpu_world_group


def iter_moe_blocks(root: nn.Module) -> list[tuple[str, MoEBlock]]:
    """Return all ``(fqn, MoEBlock)`` pairs under ``root`` by module type."""
    return [(fqn, mod) for fqn, mod in root.named_modules() if isinstance(mod, MoEBlock)]


def iter_moe_ffns(root: nn.Module) -> list[tuple[str, MoEFFN]]:
    """Return all ``(fqn, MoEFFN)`` pairs under ``root`` by module type."""
    return [(fqn, mod) for fqn, mod in root.named_modules() if isinstance(mod, MoEFFN)]


def _router_gate_of(module: nn.Module) -> nn.Module | None:
    raw = unwrap_checkpoint(module)
    if isinstance(raw, MoEFFN):
        return raw.gate
    decoder_layer = getattr(raw, "decoder_layer", None)
    if isinstance(decoder_layer, nn.Module):
        found = _router_gate_of(decoder_layer)
        if found is not None:
            return found
    mlp = getattr(raw, "mlp", None)
    if isinstance(mlp, MoEFFN):
        return mlp.gate
    gate = getattr(raw, "gate", None)
    return gate if isinstance(gate, nn.Module) else None


def _gate_spec(gate: nn.Module) -> tuple[int, int]:
    n_exp = int(getattr(gate, "n_routed_experts", 0))
    router = getattr(gate, "router", None)
    top_k = int(getattr(router, "top_k", getattr(gate, "num_experts_per_tok", 0)))
    return n_exp, top_k


def _build_batch_loss_ctx(
    loss_cfg: BaseLossConfig | None,
    data_batch: list[dict[str, Any]],
    sp_mesh: DeviceMesh | None,
) -> list[BaseLossContext] | None:
    if loss_cfg is None or not data_batch:
        return None
    first = loss_cfg.build(data=data_batch[0], sp_mesh=sp_mesh)
    if first is None:
        return None
    return [first] + [loss_cfg.build(data=data, sp_mesh=sp_mesh) for data in data_batch[1:]]  # type: ignore[misc]


# 预留接缝：EP 执行运行时 5 阶段生命周期（register_moe_blocks / shard_and_attach / prepare_forward / scale_and_reduce_grad / destroy），为未来 HybridEP/DeepEP 缓冲管理与通信重叠留出无侵入替换口
class EPExecutionRuntime:
    """Replaceable 5-stage EP execution lifecycle."""

    def register_moe_blocks(self, blocks: Sequence[tuple[str, MoEBlock]]) -> None:
        raise NotImplementedError

    def shard_and_attach(self, root: nn.Module, fsdp_config: FSDPConfig, **kwargs: Any) -> None:
        raise NotImplementedError

    def prepare_forward(self, seq_ctx: SequenceContext | list[SequenceContext]) -> None:
        raise NotImplementedError

    def scale_and_reduce_grad(self, root: nn.Module) -> None:
        raise NotImplementedError

    def destroy(self) -> None:
        """Release EP runtime-owned buffers/handles (never destroy cached
        ``DeviceMesh`` process groups)."""
        return None


class DefaultEPExecutionRuntime(EPExecutionRuntime):
    """Default EP lifecycle preserving current XTuner EP/ETP setup and grad
    reduction."""

    def __init__(self) -> None:
        self.blocks: list[tuple[str, MoEBlock]] = []
        self.exec_order: list[str] = []

    def register_moe_blocks(self, blocks: Sequence[tuple[str, MoEBlock]]) -> None:
        self.blocks = list(blocks)
        self.exec_order = [fqn for fqn, _ in self.blocks]

    def shard_and_attach(self, root: nn.Module, fsdp_config: FSDPConfig, **kwargs: Any) -> None:
        del fsdp_config
        blocks = kwargs.get("moe_blocks")
        if blocks is None:
            blocks = iter_moe_blocks(root)
        self.register_moe_blocks(blocks)

    def prepare_forward(self, seq_ctx: SequenceContext | list[SequenceContext]) -> None:
        return None

    def scale_and_reduce_grad(self, root: nn.Module) -> None:
        # 梯度缩放与复制参数归约由 FSDPSharder.reduce_gradients 单跳线性执行；此处留作自定义 EP 运行时扩展钩子。
        del root
        return None

    def destroy(self) -> None:
        self.blocks.clear()
        self.exec_order.clear()


# 预留接缝：异构 MoE 层扩展点——按 MoEBlock 独立校验 n_experts % ep_size == 0，并按层动态 (n_experts, top_k) 分桶累计跨微批 AuxLoss（支持主干 384 专家与草稿 128 专家共存）
class MoERuntime:
    """Zero-backpointer MoE block discovery, EP validation, router control, and
    aux-loss accounting."""

    def __init__(
        self,
        *,
        ep_size: int = 1,
        expert_tp_size: int = 1,
        intra_layer_micro_batch: int = 1,
        ep_runtime: EPExecutionRuntime | None = None,
    ) -> None:
        self.ep_size = int(ep_size or 1)
        self.expert_tp_size = int(expert_tp_size or 1)
        self.intra_layer_micro_batch = intra_layer_micro_batch
        self.ep_runtime = ep_runtime if ep_runtime is not None else DefaultEPExecutionRuntime()
        self._ep_recv_tokens: list[int] | None = None

    # 预留接缝：异构 MoE 层扩展点——按 MoEBlock 独立校验 n_experts % ep_size == 0，并按层动态 (n_experts, top_k) 分桶累计跨微批 AuxLoss（支持主干 384 专家与草稿 128 专家共存）
    def validate_ep_divisibility(self, root: nn.Module, ep_size: int | None = None) -> None:
        ep = int(ep_size if ep_size is not None else self.ep_size)
        if ep < 1:
            raise ValueError(f"ep_size must be >= 1, got {ep}")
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

    def iter_moe_blocks(self, root: nn.Module) -> list[tuple[str, MoEBlock]]:
        return iter_moe_blocks(root)

    def iter_moe_ffns(self, root: nn.Module) -> list[tuple[str, MoEFFN]]:
        return iter_moe_ffns(root)

    def freeze_routers(self, root: nn.Module, freeze: bool = True) -> None:
        for module in root.modules():
            if isinstance(module, MoEFFN):
                module.gate.requires_grad_(not freeze)
                if freeze:
                    module.gate.eval()

    def set_recv_tokens_hook(self, hook: Callable[[int], None] | None, root: nn.Module) -> None:
        for module in root.modules():
            if isinstance(module, MoEFFN):
                module.recv_tokens_hook = hook

    def begin_step_load_tracking(self, root: nn.Module, *, ep_mesh: DeviceMesh | None) -> None:
        """Start collecting per-dispatch local token rows for one training
        step."""
        if ep_mesh is None or ep_mesh.size() <= 1:
            return
        self._ep_recv_tokens = []
        self.set_recv_tokens_hook(self._record_ep_recv_tokens, root)

    def _record_ep_recv_tokens(self, num_tokens: int) -> None:
        # Activation checkpointing replays the dispatch during backward; count only the original forward.
        if self._ep_recv_tokens is not None and not is_checkpoint_replay():
            self._ep_recv_tokens.append(num_tokens)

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
        balancing_ctx, z_ctx = extract_aux_loss_ctx(loss_ctx)
        num_tokens_global, world_size = z_loss_dist_token_count(z_ctx, num_tokens_local, device)
        return balancing_ctx, z_ctx, num_tokens_global, world_size

    def accumulate_layer_router(
        self,
        aux_loss: AuxLossContext | None,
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

    def need_update_bias(self, config: Any) -> bool:
        router_config = cast(RouterConfig | None, getattr(config, "router", None))
        if router_config is None or not router_config.supports_bias_update:
            return False
        return float(getattr(router_config, "router_bias_update_speed", 0.0)) > 0

    @torch.no_grad()
    def update_bias(
        self,
        *,
        layers: nn.ModuleDict,
        draft_head: DraftHead | None,
        config: Any,
        total_expert_counts_pre_iter: torch.Tensor,
        expected_loads: torch.Tensor,
        tokens_per_expert_by_spec: Mapping[tuple[int, int], torch.Tensor] | None = None,
        mtp_training_enabled: bool = False,
    ) -> None:
        """Auxiliary-Loss-Free Load Balancing bias update (https://arxiv.org/abs/2408.15664)."""
        if getattr(config, "freeze_routers", False):
            return
        router_config = cast(RouterConfig, config.router)
        bias_update_speed = float(getattr(router_config, "router_bias_update_speed", 0.0))
        first_k_dense_replace = getattr(config, "first_k_dense_replace", 0)

        use_spec_buckets = bool(tokens_per_expert_by_spec)
        buckets: dict[tuple[int, int] | None, tuple[torch.Tensor, torch.Tensor]] = (
            {spec: (counts, counts.float().mean(dim=1)) for spec, counts in tokens_per_expert_by_spec.items()}
            if tokens_per_expert_by_spec
            else {None: (total_expert_counts_pre_iter, expected_loads)}
        )
        cursors: dict[tuple[int, int] | None, int] = {}

        def _consume(
            gate: nn.Module, n_rows: int = 1, *, optional: bool = False
        ) -> tuple[torch.Tensor, torch.Tensor] | None:
            key: tuple[int, int] | None = _gate_spec(gate) if use_spec_buckets else None
            bucket = buckets.get(key)
            if bucket is None:
                if optional:
                    return None
                raise RuntimeError(f"MoE bias update found no routing statistics bucket for spec {key}.")
            counts, exp = bucket
            start = cursors.get(key, 0)
            end = start + n_rows
            if end > counts.size(0):
                if optional and start == counts.size(0):
                    return None
                raise RuntimeError(
                    f"MoE bias update expected {counts.size(0)} routed layers for spec {key}, "
                    f"but requested rows [{start}:{end})."
                )
            cursors[key] = end
            if n_rows > 1:
                return counts[start:end].sum(dim=0), exp[start:end].sum(dim=0)
            return counts[start], exp[start]

        # AuxLoss accumulates MoE stats in forward order: main MoE layers first,
        # then active draft stages. Frozen gates still consume their stats rows
        # without mutating router bias; heterogeneous draft heads read their own (E, k) bucket.
        gate_loads: list[tuple[MoEGate, torch.Tensor, torch.Tensor]] = []
        for layer_idx, layer in layers.items():
            if int(layer_idx) < first_k_dense_replace:
                continue
            gate = _router_gate_of(layer)
            if gate is None:
                continue
            consumed = _consume(gate, 1)
            assert consumed is not None
            if gate.weight.requires_grad:
                gate_loads.append((cast(MoEGate, gate), consumed[0], consumed[1]))

        mtp_config = getattr(config, "mtp_config", None)
        if draft_head is not None and not (mtp_config is not None and not mtp_training_enabled):
            stages = list(draft_head.iter_stages())
            # 非 MTPConfig 的草稿头（如独立前向不累加主干 aux_loss 的 DSpark）若未写入对应分桶则安全跳过
            draft_optional = mtp_config is None
            if mtp_config is not None and mtp_config.share_weights and len(stages) == 1:
                mtp_gate = _router_gate_of(stages[0])
                if mtp_gate is not None:
                    consumed = _consume(mtp_gate, mtp_config.num_layers, optional=draft_optional)
                    if consumed is not None and mtp_gate.weight.requires_grad:
                        gate_loads.append((cast(MoEGate, mtp_gate), consumed[0], consumed[1]))
            else:
                for stage in stages:
                    stage_gate = _router_gate_of(stage)
                    if stage_gate is None:
                        continue
                    consumed = _consume(stage_gate, 1, optional=draft_optional)
                    if consumed is not None and stage_gate.weight.requires_grad:
                        gate_loads.append((cast(MoEGate, stage_gate), consumed[0], consumed[1]))

        for key, (counts, _) in buckets.items():
            consumed_rows = cursors.get(key, 0)
            if consumed_rows != counts.size(0):
                raise RuntimeError(
                    f"MoE bias update expected {counts.size(0)} routed layers for spec {key}, "
                    f"but consumed {consumed_rows} rows."
                )

        for gate, current_loads, expected_load in gate_loads:
            load_diff = current_loads - expected_load
            update_mask = load_diff != 0  # 只更新需要调整的专家
            updates = torch.where(load_diff > 0, -bias_update_speed, bias_update_speed) * update_mask.float()
            cast(Router, gate.router).update_bias(updates=updates)

    def build_step_loss_contexts(
        self,
        *,
        config: Any,
        data_batch: list[dict[str, Any]],
        sp_mesh: DeviceMesh | None,
        mtp_training_enabled: bool,
    ) -> tuple[list[dict[str, Any]], dict[str, list[Any]]]:
        """Build MTP loss contexts and MoE auxiliary loss contexts without
        calling back into the model."""
        cu_seq_lens_list = [data["seq_ctx"].cu_seq_lens_k for data in data_batch]
        aux_accum: dict[str, list[Any]] = {}
        for loss_name, cfg_attr in (("balancing", "balancing_loss_cfg"), ("z_loss", "z_loss_cfg")):
            loss_cfg = getattr(config, cfg_attr, None)
            if loss_cfg is None:
                continue
            ctx_list = [loss_cfg.build() for _ in data_batch]
            aux_accum[loss_name] = ctx_list[0].__class__.build_batches(ctx_list)

        step_entries: list[dict[str, Any]] = [{"mtp": None, "mtp_e2e_tv": None} for _ in data_batch]
        if mtp_training_enabled:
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
                tv_list = _build_batch_loss_ctx(tv_loss_cfg, data_batch, sp_mesh)
                if tv_list is not None:
                    tv_list = MTPE2ETVLossContext.build_batches(  # type: ignore[assignment]
                        cast(Any, tv_list), cu_seq_lens_list=cu_seq_lens_list, sp_mesh=sp_mesh
                    )
                    for i, tv_ctx in enumerate(tv_list):
                        step_entries[i]["mtp_e2e_tv"] = tv_ctx
            else:
                for mtp_idx in range(mtp_config.num_layers):
                    mtp_loss_cfg = MTPLossConfig(
                        **config.lm_loss_cfg.model_dump(),
                        mtp_depth=mtp_idx + 1,
                        detach_mtp_lm_head_weight=mtp_config.detach_mtp_lm_head_weight,
                    )
                    mtp_list = _build_batch_loss_ctx(mtp_loss_cfg, data_batch, sp_mesh)
                    if mtp_list is not None:
                        mtp_list = MTPLossContext.build_batches(  # type: ignore[assignment]
                            cast(Any, mtp_list), cu_seq_lens_list=cu_seq_lens_list, sp_mesh=sp_mesh
                        )
                        for i, mtp_ctx in enumerate(mtp_list):
                            if step_entries[i]["mtp"] is None:
                                step_entries[i]["mtp"] = []
                            step_entries[i]["mtp"].append(mtp_ctx)
        return step_entries, aux_accum

    def _ep_load_info(self, root: nn.Module, *, ep_mesh: DeviceMesh | None) -> dict[str, float]:
        # EP load imbalance, measured on what each rank actually computes: the grouped-GEMM rows (routed token
        # copies, padding included) that land on its local experts after every dispatch.
        # Gather the small int64 payload strictly on CPU via Gloo so reporting never touches the full-world GPU
        # NCCL communicator (avoiding lazy ncclTransportRingConnect memory spikes under default NCCL_RUNTIME_CONNECT).
        recv_tokens = self._ep_recv_tokens
        if recv_tokens is None:
            return {}
        self._ep_recv_tokens = None
        self.set_recv_tokens_hook(None, root)
        assert ep_mesh is not None
        ep_size = ep_mesh.size()

        if not dist.is_initialized() or dist.get_world_size() == 1:
            gathered = torch.tensor([[0, *recv_tokens]], dtype=torch.int64, device="cpu")
            rank = 0
        else:
            ep_group_id = min(dist.get_process_group_ranks(ep_mesh.get_group()))
            local = torch.tensor([ep_group_id, *recv_tokens], dtype=torch.int64, device="cpu")
            gathered = local.new_empty(dist.get_world_size(), local.numel())
            # 使用 CPU gloo 组 + list-view all_gather，规避 Gloo 对 1D->2D all_gather_into_tensor 的形状校验差异
            dist.all_gather(list(gathered.unbind(0)), local, group=get_cpu_world_group())
            rank = dist.get_rank()

        _, group_idx = gathered[:, 0].unique(return_inverse=True)  # [world]
        recv = gathered[:, 1:].double()  # [world, n_dispatch]
        n_groups = int(group_idx.max()) + 1
        group_sum = recv.new_zeros(n_groups, recv.shape[1]).index_add_(0, group_idx, recv)
        group_max = recv.new_zeros(n_groups, recv.shape[1]).index_reduce_(0, group_idx, recv, "amax")
        fair_share = group_sum / ep_size  # [n_groups, n_dispatch]

        load_ratio = recv.sum(dim=1) / fair_share.sum(dim=1)[group_idx]
        peak_ratio = (recv / fair_share[group_idx]).amax(dim=1)
        straggler_ratio = group_max.sum(dim=1) / fair_share.sum(dim=1)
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
        self,
        batch_outputs: Sequence[MoEModelOutputs],
        base_info: BatchForwardInfo,
        *,
        root: nn.Module,
        layers: nn.ModuleDict,
        draft_head: DraftHead | None,
        config: Any,
        ep_mesh: DeviceMesh | None,
        device: torch.device,
        aux_loss: AuxLossContext | None = None,
        mtp_training_enabled: bool = False,
    ) -> MoEBatchForwardInfo:
        del device
        logs_info = base_info["logs_info"]
        logs_info.update(self._ep_load_info(root, ep_mesh=ep_mesh))

        tpe_list = [
            tpe for output in batch_outputs if (tpe := getattr(output, "tokens_per_expert_global", None)) is not None
        ]
        if not tpe_list:
            return cast(MoEBatchForwardInfo, base_info)

        tokens_per_expert_global = torch.zeros_like(tpe_list[0])
        for tpe in tpe_list:
            tokens_per_expert_global += tpe

        counts_by_spec: dict[tuple[int, int], torch.Tensor] = {}
        for output in batch_outputs:
            by_spec = getattr(output, "tokens_per_expert_by_spec", None)
            if not by_spec:
                continue
            for spec, counts in by_spec.items():
                counts_by_spec[spec] = counts.clone() if spec not in counts_by_spec else counts_by_spec[spec] + counts
        if (
            not counts_by_spec
            and len(batch_outputs) == 1
            and aux_loss is not None
            and aux_loss.tokens_per_expert_by_spec
        ):
            counts_by_spec = dict(aux_loss.tokens_per_expert_by_spec)

        avg_count_load = tokens_per_expert_global.float().mean(1)
        max_load_i, _ = torch.max(tokens_per_expert_global, dim=1)
        maxvio_all_layers = (max_load_i - avg_count_load) / avg_count_load
        maxvio = maxvio_all_layers.mean()
        logs_info["maxvio"] = maxvio.item()

        if self.need_update_bias(config):
            self.update_bias(
                layers=layers,
                draft_head=draft_head,
                config=config,
                total_expert_counts_pre_iter=tokens_per_expert_global,
                expected_loads=avg_count_load,
                tokens_per_expert_by_spec=counts_by_spec or None,
                mtp_training_enabled=mtp_training_enabled,
            )

        return cast(MoEBatchForwardInfo, base_info)

    def scale_and_reduce_grad(self, root: nn.Module) -> None:
        self.ep_runtime.scale_and_reduce_grad(root)

    def destroy(self, root: nn.Module | None = None) -> None:
        """Release EP runtime resources and clear token hooks without touching
        cached DeviceMeshes."""
        self._ep_recv_tokens = None
        if root is not None:
            self.set_recv_tokens_hook(None, root)
        self.ep_runtime.destroy()
