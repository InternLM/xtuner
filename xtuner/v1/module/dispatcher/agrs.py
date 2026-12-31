from typing import Any, Literal, TypeAlias, cast

import torch
import torch.distributed as dist
from torch.autograd.function import Function
from torch.distributed._functional_collectives import (
    AsyncCollectiveTensor,
    all_gather_tensor,
    all_gather_tensor_autograd,
    reduce_scatter_tensor_autograd,
)
from typing_extensions import override

from xtuner.v1.ops import MoEPermuteOp
from xtuner.v1.ops.base import MoEPermuteBackendName
from xtuner.v1.utils import copy_method_signature, get_device, get_logger

from . import XTUNER_DISPATCHER_DEBUG
from .base import (
    CombineResult,
    DispatchResult,
    GenericDispatcher,
    PostCombineResult,
    PostDispatchResult,
    PreCombineResult,
    PreDispatchResult,
)


DEVICE = get_device()
logger = get_logger()


MoEAGRSHandle = tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]


# MoEAGRS handle include 6 tensor:
# (rank_prefix_matrix, channel_prefix_matrix, recv_channel_prefix_matrix, recv_src_idx, is_token_in_rank, send_head)
class MoEAGRSPreDispatchResult(PreDispatchResult):
    backward_previous_event: torch.cuda.Event | None
    forward_finished_event: torch.cuda.Event | None


class MoEAGRSDispatchResult(DispatchResult):
    topk_ids: torch.Tensor
    forward_finished_event: torch.cuda.Event | None
    backward_previous_event: torch.cuda.Event | None


class MoEAGRSPostDispatchResult(PostDispatchResult):
    row_ids_map: torch.Tensor


class MoEAGRSPreCombineResult(PreCombineResult):
    backward_previous_event: torch.cuda.Event | None
    forward_finished_event: torch.cuda.Event | None


class MoEAGRSCombineResult(CombineResult):
    forward_finished_event: torch.cuda.Event | None
    backward_previous_event: torch.cuda.Event | None


MoEAGRSPostCombineResult = PostCombineResult


HiddenStates: TypeAlias = torch.Tensor


def get_backward_pre_hook(backward_previous_event: torch.cuda.Event, name: str | None = None, debug: bool = False):
    def _backward_pre_hook(*_):
        # if name == "TorchAll2AllDispatcher.dispatch_preprocess":
        #     torch.cuda.synchronize()
        if debug:
            logger.info(f"[{name}] backward pre hook")
        if backward_previous_event is not None:
            torch.cuda.current_stream().wait_event(backward_previous_event)

    return _backward_pre_hook


def get_backward_hook(backward_finished_event: torch.cuda.Event, name: str | None = None, debug: bool = False):
    def _backward_hook(*_):
        if debug:
            logger.info(f"[{name}] backward hook")
        if backward_finished_event is not None:
            backward_finished_event.record()

    return _backward_hook


class _WeightsAllToAll(Function):
    """Differentiable equal-split ``all_to_all_single`` for 1D ``topk_weights``
    payloads."""

    @staticmethod
    def forward(ctx: Any, weights: torch.Tensor, process_group: dist.ProcessGroup) -> torch.Tensor:
        ctx.process_group = process_group
        out = torch.empty_like(weights)
        dist.all_to_all_single(out, weights.contiguous(), group=process_group)
        return out

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor) -> tuple[torch.Tensor, None]:
        grad_input = torch.empty_like(grad_output)
        dist.all_to_all_single(grad_input, grad_output.contiguous(), group=ctx.process_group)
        return grad_input, None


class _AsyncDispatch(Function):
    @staticmethod
    def forward(
        ctx: Any,
        hidden_states: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        forward_previous_event: torch.cuda.Event,
        forward_finished_event: torch.cuda.Event,
        backward_previous_event: torch.cuda.Event,
        backward_finished_event: torch.cuda.Event,
        comm_stream: torch.cuda.Stream,
        process_group: dist.ProcessGroup,
    ):
        with torch.cuda.stream(comm_stream):
            comm_stream.wait_event(forward_previous_event)
            # 原始 compute stream 输入张量在重绑定/视图切片前先 record_stream，防止分配器提前复用存储
            hidden_states.record_stream(comm_stream)
            topk_ids.record_stream(comm_stream)
            topk_weights.record_stream(comm_stream)

            dispatched_hidden_states = all_gather_tensor_autograd(hidden_states, gather_dim=0, group=process_group)
            if isinstance(dispatched_hidden_states, AsyncCollectiveTensor):
                dispatched_hidden_states = dispatched_hidden_states.wait()

            # topk_ids (seq, topk)
            topk_ids = topk_ids.T.flatten()
            dispatched_topk_ids = torch.empty_like(topk_ids)
            dist.all_to_all_single(
                dispatched_topk_ids,
                topk_ids,
                group=process_group,
            )
            dispatched_topk_ids = dispatched_topk_ids.view(-1, 1)
            # 与 forward 的 (K, S) 转置拉平保持严格互逆，backward 用反向 all_to_all + view(K, S).t() 还原
            topk_weights_flat = topk_weights.T.flatten().contiguous()
            dispatched_topk_weights = torch.empty_like(topk_weights_flat)
            dist.all_to_all_single(
                dispatched_topk_weights,
                topk_weights_flat,
                group=process_group,
            )
            dispatched_topk_weights = dispatched_topk_weights.view(-1, 1)

            dispatched_hidden_states.record_stream(comm_stream)
            dispatched_topk_ids.record_stream(comm_stream)
            dispatched_topk_weights.record_stream(comm_stream)
            forward_finished_event.record(comm_stream)

        ctx.backward_previous_event = backward_previous_event
        ctx.backward_finished_event = backward_finished_event
        ctx.process_group = process_group
        ctx.comm_stream = comm_stream
        ctx.topk_weights_shape = topk_weights.shape
        return dispatched_hidden_states, dispatched_topk_ids, dispatched_topk_weights

    @staticmethod
    def backward(
        ctx: Any,
        grad_hidden_states: torch.Tensor | None,
        grad_topk_ids: torch.Tensor | None,
        grad_topk_weights: torch.Tensor | None,
    ) -> tuple[torch.Tensor | None, None, torch.Tensor | None, None, None, None, None, None, None]:
        seq_len, topk = ctx.topk_weights_shape
        world_size = dist.get_world_size(group=ctx.process_group)
        if world_size == 1:
            grad_w = grad_topk_weights.reshape(-1).view(topk, seq_len).t() if grad_topk_weights is not None else None
            return grad_hidden_states, None, grad_w, None, None, None, None, None, None

        # 反向与正向同样走 comm_stream，反向 all_to_all_single 把 expert 侧 topk_weights 梯度送回源 rank
        compute_stream = torch.cuda.current_stream()
        grad_ready_event = torch.cuda.Event()
        grad_ready_event.record(compute_stream)
        combined_grad_output = None
        grad_topk_out = None
        with torch.cuda.stream(ctx.comm_stream):
            if ctx.backward_previous_event is not None:
                ctx.comm_stream.wait_event(ctx.backward_previous_event)
            ctx.comm_stream.wait_event(grad_ready_event)
            # 传入梯度是 compute stream 张量，contiguous/reshape 前对原张量 record_stream 保活
            if grad_hidden_states is not None:
                grad_hidden_states.record_stream(ctx.comm_stream)
                grad_h_send = grad_hidden_states.contiguous()
                combined_grad_output = torch.empty(
                    (grad_h_send.shape[0] // world_size, *grad_h_send.shape[1:]),
                    dtype=grad_h_send.dtype,
                    device=grad_h_send.device,
                )
                dist.reduce_scatter_tensor(
                    combined_grad_output, grad_h_send, op=dist.ReduceOp.SUM, group=ctx.process_group
                )
                grad_h_send.record_stream(ctx.comm_stream)
                combined_grad_output.record_stream(ctx.comm_stream)
                combined_grad_output.record_stream(compute_stream)
            if grad_topk_weights is not None:
                grad_topk_weights.record_stream(ctx.comm_stream)
                grad_w_send = grad_topk_weights.reshape(-1).contiguous()
                grad_w_recv = torch.empty_like(grad_w_send)
                dist.all_to_all_single(grad_w_recv, grad_w_send, group=ctx.process_group)
                grad_w_send.record_stream(ctx.comm_stream)
                grad_w_recv.record_stream(ctx.comm_stream)
                grad_w_recv.record_stream(compute_stream)
                grad_topk_out = grad_w_recv.view(topk, seq_len).t()
            if ctx.backward_finished_event is not None:
                ctx.backward_finished_event.record(ctx.comm_stream)
        return combined_grad_output, None, grad_topk_out, None, None, None, None, None, None


_async_dispatch = copy_method_signature(_AsyncDispatch.forward)(_AsyncDispatch.apply)


class _AsyncCombine(Function):
    @staticmethod
    def forward(
        ctx,
        hidden_states: torch.Tensor,
        forward_previous_event: torch.cuda.Event,
        forward_finished_event: torch.cuda.Event,
        backward_previous_event: torch.cuda.Event,
        backward_finished_event: torch.cuda.Event,
        comm_stream: torch.cuda.Stream,
        process_group: dist.ProcessGroup,
    ):
        with torch.cuda.stream(comm_stream):
            comm_stream.wait_event(forward_previous_event)

            combined_hidden_states = reduce_scatter_tensor_autograd(
                hidden_states, reduceOp="sum", scatter_dim=0, group=process_group
            )
            if isinstance(combined_hidden_states, AsyncCollectiveTensor):
                combined_hidden_states = combined_hidden_states.wait()

            forward_finished_event.record(comm_stream)

        ctx.comm_stream = comm_stream
        ctx.process_group = process_group

        ctx.backward_previous_event = backward_previous_event
        ctx.backward_finished_event = backward_finished_event
        return combined_hidden_states

    @staticmethod
    def backward(
        ctx, grad_output: torch.Tensor, *args
    ) -> tuple[torch.Tensor | None, None, None, None, None, None, None]:
        world_size = dist.get_world_size(group=ctx.process_group)
        if world_size == 1:
            return grad_output, None, None, None, None, None, None

        with torch.cuda.stream(ctx.comm_stream):
            if ctx.backward_previous_event is not None:
                ctx.comm_stream.wait_event(ctx.backward_previous_event)
            combined_grad_output = all_gather_tensor(grad_output, gather_dim=0, group=ctx.process_group)
            grad_output.record_stream(ctx.comm_stream)
            combined_grad_output.record_stream(ctx.comm_stream)

            if ctx.backward_finished_event is not None:
                ctx.backward_finished_event.record(ctx.comm_stream)
        return combined_grad_output, None, None, None, None, None, None


_async_combine = copy_method_signature(_AsyncCombine.forward)(_AsyncCombine.apply)


class MoEAGRSDispatcher(
    GenericDispatcher[
        MoEAGRSPreDispatchResult,
        MoEAGRSDispatchResult,
        MoEAGRSPostDispatchResult,
        MoEAGRSPreCombineResult,
        MoEAGRSCombineResult,
        MoEAGRSPostCombineResult,
    ]
):
    _comm_stream = None
    _process_group: dist.ProcessGroup

    def __init__(
        self,
        *,
        n_routed_experts: int,
        process_group: torch.distributed.ProcessGroup,
        training_dtype: Literal["fp8", "bf16"] = "bf16",
        generate_dtype: Literal["fp8", "bf16"] = "bf16",
        router_weight_in_activation: bool = False,
        moe_permute_backend: MoEPermuteBackendName | MoEPermuteOp = "auto",
        device: str | torch.device | None = None,
    ):
        super().__init__(
            n_routed_experts=n_routed_experts,
            process_group=process_group,
            training_dtype=training_dtype,
            generate_dtype=generate_dtype,
            router_weight_in_activation=router_weight_in_activation,
            moe_permute_backend=moe_permute_backend,
            device=device,
        )
        assert self._process_group is not None, (
            "Process group must be provided for `DeepEPDispatcher`. "
            "If you are training a MoE model, it means that `expert parallel` is not enabled in the config."
        )
        self._experts_per_rank = self._n_routed_experts // self._process_group.size()
        if MoEAGRSDispatcher._comm_stream is None:
            MoEAGRSDispatcher._comm_stream = cast(torch.cuda.Stream, torch.cuda.Stream(device=DEVICE))

    @override
    def dispatch_preprocess(
        self,
        *,
        hidden_states: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        async_op: bool = False,
    ) -> MoEAGRSPreDispatchResult:
        if async_op:
            forward_finished_event = cast(torch.cuda.Event, torch.cuda.Event())
            forward_finished_event.record()
            backward_previous_event = cast(torch.cuda.Event, torch.cuda.Event())

            if hidden_states.grad_fn is not None:
                hidden_states.grad_fn.register_prehook(
                    get_backward_pre_hook(
                        backward_previous_event=backward_previous_event,
                        name="AGRSDispatcher.dispatch_preprocess.hidden_states",
                        debug=XTUNER_DISPATCHER_DEBUG,
                    )
                )
            if topk_weights.grad_fn is not None:
                # 同步等待仅挂在消费方 prehook 上（覆盖 hidden_states 与 topk_weights 两条反向入口），保持 Domino 重叠
                topk_weights.grad_fn.register_prehook(
                    get_backward_pre_hook(
                        backward_previous_event=backward_previous_event,
                        name="AGRSDispatcher.dispatch_preprocess.topk_weights",
                        debug=XTUNER_DISPATCHER_DEBUG,
                    )
                )
        else:
            forward_finished_event = None
            backward_previous_event = None

        return MoEAGRSPreDispatchResult(
            hidden_states=hidden_states,
            topk_ids=topk_ids.to(torch.int64),
            backward_previous_event=backward_previous_event,
            forward_finished_event=forward_finished_event,
        )

    @override
    def dispatch(
        self,
        *,
        pre_dispatched: MoEAGRSPreDispatchResult,
        topk_weights: torch.Tensor,
        async_op: bool = False,
        decoding: bool = False,
    ) -> MoEAGRSDispatchResult:
        if not async_op:
            hidden_states = pre_dispatched["hidden_states"]
            topk_ids = pre_dispatched["topk_ids"]

            dispatched_hidden_states = all_gather_tensor_autograd(
                hidden_states, gather_dim=0, group=self._process_group
            )
            if isinstance(dispatched_hidden_states, AsyncCollectiveTensor):
                dispatched_hidden_states = dispatched_hidden_states.wait()

            # topk_ids (seq, topk)
            topk_ids = topk_ids.T.flatten()
            dispatched_topk_ids = torch.empty_like(topk_ids)
            dist.all_to_all_single(
                dispatched_topk_ids,
                topk_ids,
                group=self._process_group,
            )
            dispatched_topk_ids = dispatched_topk_ids.view(-1, 1)
            topk_weights_flat = topk_weights.T.flatten().contiguous()
            dispatched_topk_weights = _WeightsAllToAll.apply(topk_weights_flat, self._process_group).view(-1, 1)

            return MoEAGRSDispatchResult(
                hidden_states=cast(HiddenStates, dispatched_hidden_states),
                topk_weights=dispatched_topk_weights,
                topk_ids=dispatched_topk_ids,
                forward_finished_event=None,
                backward_previous_event=None,
            )
        else:
            forward_previous_event = pre_dispatched["forward_finished_event"]
            forward_finished_event = cast(torch.cuda.Event, torch.cuda.Event())
            backward_finished_event = pre_dispatched["backward_previous_event"]
            backward_previous_event = cast(torch.cuda.Event, torch.cuda.Event())

            dispatched_hidden_states, dispatched_topk_idx, dispatched_topk_weights = _async_dispatch(
                pre_dispatched["hidden_states"],
                pre_dispatched["topk_ids"],
                topk_weights,
                forward_previous_event,
                forward_finished_event,
                backward_previous_event,
                backward_finished_event,
                self._comm_stream,
                self._process_group,
            )
            return MoEAGRSDispatchResult(
                hidden_states=cast(HiddenStates, dispatched_hidden_states),
                topk_weights=dispatched_topk_weights,
                topk_ids=dispatched_topk_idx,
                forward_finished_event=forward_finished_event,
                backward_previous_event=backward_previous_event,
            )

    @override
    def dispatch_postprocess(
        self,
        *,
        pre_dispatched: MoEAGRSPreDispatchResult,
        dispatched: MoEAGRSDispatchResult,
        async_op: bool = False,
        decoding: bool = False,
    ) -> MoEAGRSPostDispatchResult:
        if async_op:
            assert dispatched["forward_finished_event"] is not None, "Please use `async_op=True` for dispatch!"
            self.wait_comm_stream(dispatched["forward_finished_event"])

        permute_op = self._active_permute_op(dispatched["hidden_states"])
        permuted_ids = dispatched["topk_ids"].to(torch.int32)
        permuted_hidden_states, permuted_weights, row_ids_map = permute_op.permute(
            dispatched["hidden_states"],
            permuted_ids,
            topk_weights=dispatched["topk_weights"] if self._router_weight_in_activation else None,
            num_out_tokens=permuted_ids.numel(),
            num_negative_one_in_indices=0,
        )
        assert row_ids_map is not None

        topk_ids = dispatched["topk_ids"]
        rank = dist.get_rank(group=self._process_group)
        # CPU torch.histc 不支持 int64；转 float 计数后转回原 dtype，与 CUDA 区间边界语义一致
        tokens_per_expert = torch.histc(
            topk_ids.float() if topk_ids.device.type == "cpu" else topk_ids,
            bins=self._experts_per_rank,
            min=rank * self._experts_per_rank,
            max=(rank + 1) * self._experts_per_rank,
        ).to(topk_ids.dtype)

        if async_op:
            assert dispatched["backward_previous_event"] is not None, "Please use `async_op=True` for dispatch!"
            if permuted_hidden_states.grad_fn is not None:
                permuted_hidden_states.grad_fn.register_hook(
                    get_backward_hook(
                        dispatched["backward_previous_event"],
                        name="TorchAll2AllDispatcher.dispatch_posAGRSrocess",
                        debug=XTUNER_DISPATCHER_DEBUG,
                    )
                )

        return MoEAGRSPostDispatchResult(
            hidden_states=permuted_hidden_states,
            row_ids_map=cast(torch.Tensor, row_ids_map),
            tokens_per_expert=tokens_per_expert,
            permuted_weights=permuted_weights,
        )

    @override
    def combine_preprocess(
        self,
        *,
        hidden_states: torch.Tensor,
        pre_dispatched: MoEAGRSPreDispatchResult,
        dispatched: MoEAGRSDispatchResult,
        post_dispatched: MoEAGRSPostDispatchResult,
        async_op: bool = False,
        decoding: bool = False,
    ) -> MoEAGRSPreCombineResult:
        permute_op = self._active_permute_op(hidden_states)
        if self._router_weight_in_activation:
            # 权重已在激活内乘入，在 FP32 中求和；AGRS 此处 row_ids_map 对应 [num_recv, 1] 单列索引
            hidden_states = permute_op.unpermute(
                hidden_states,
                post_dispatched["row_ids_map"],
                num_tokens=dispatched["topk_weights"].shape[0],
                topk=dispatched["topk_weights"].shape[1],
                sum_fp32=True,
                expert_order=self._use_expert_order(),
            )
        else:
            hidden_states = permute_op.unpermute(
                hidden_states,
                post_dispatched["row_ids_map"],
                num_tokens=dispatched["topk_weights"].shape[0],
                topk=dispatched["topk_weights"].shape[1],
                probs=dispatched["topk_weights"],
            )

        if async_op:
            backward_previous_event = cast(torch.cuda.Event, torch.cuda.Event())
            forward_finished_event = cast(torch.cuda.Event, torch.cuda.Event())
            forward_finished_event.record()
            if hidden_states.grad_fn is not None:
                hidden_states.grad_fn.register_prehook(
                    get_backward_pre_hook(
                        backward_previous_event=backward_previous_event,
                        name="TorchAll2AllDispatcher.combine_preprocess",
                        debug=XTUNER_DISPATCHER_DEBUG,
                    )
                )
        else:
            forward_finished_event = None
            backward_previous_event = None

        return MoEAGRSPreCombineResult(
            hidden_states=hidden_states,
            forward_finished_event=forward_finished_event,
            backward_previous_event=backward_previous_event,
        )

    @override
    def combine(
        self,
        *,
        pre_dispatched: MoEAGRSPreDispatchResult,
        dispatched: MoEAGRSDispatchResult,
        post_dispatched: MoEAGRSPostDispatchResult,
        pre_combined: MoEAGRSPreCombineResult,
        async_op: bool = False,
        decoding: bool = False,
    ) -> CombineResult:
        if async_op:
            forward_previous_event = pre_combined["forward_finished_event"]
            forward_finished_event = cast(torch.cuda.Event, torch.cuda.Event())
            backward_previous_event = cast(torch.cuda.Event, torch.cuda.Event())
            backward_finished_event = pre_combined["backward_previous_event"]
            assert forward_previous_event is not None, "Please use `async_op=True` for combine_preprocess!"
            assert backward_finished_event is not None, "Please use `async_op=True` for combine_preprocess!"

            combined_hidden_states = _async_combine(
                pre_combined["hidden_states"],
                forward_previous_event,
                forward_finished_event,
                backward_previous_event,
                backward_finished_event,
                self._comm_stream,
                self._process_group,
            )
        else:
            forward_finished_event = None
            backward_previous_event = None
            hidden_states = pre_combined["hidden_states"]  # .float()
            combined_hidden_states = reduce_scatter_tensor_autograd(
                hidden_states, reduceOp="sum", scatter_dim=0, group=self._process_group
            )
            if isinstance(combined_hidden_states, AsyncCollectiveTensor):
                combined_hidden_states = combined_hidden_states.wait()
            # combined_hidden_states = combined_hidden_states.bfloat16()

        return MoEAGRSCombineResult(
            hidden_states=combined_hidden_states,
            forward_finished_event=forward_finished_event,
            backward_previous_event=backward_previous_event,
        )

    @override
    def combine_postprocess(
        self,
        *,
        pre_dispatched: MoEAGRSPreDispatchResult,
        dispatched: MoEAGRSDispatchResult,
        post_dispatched: MoEAGRSPostDispatchResult,
        pre_combined: MoEAGRSPreCombineResult,
        combined: MoEAGRSCombineResult,
        async_op: bool = False,
    ) -> PostCombineResult:
        hidden_states = combined["hidden_states"]

        if async_op:
            forward_previous_event = combined["forward_finished_event"]
            backward_finished_event = combined["backward_previous_event"]
            assert forward_previous_event is not None, "Please use `async_op=True` for combine!"
            assert backward_finished_event is not None, "Please use `async_op=True` for combine!"
            self.wait_comm_stream(forward_previous_event)

            hidden_states = hidden_states.view_as(hidden_states)

            if hidden_states.grad_fn is not None:
                hidden_states.grad_fn.register_hook(
                    get_backward_hook(
                        backward_finished_event=cast(torch.cuda.Event, combined["backward_previous_event"]),
                        name="DeeEPDispatcher.combine_postprocess",
                        debug=XTUNER_DISPATCHER_DEBUG,
                    )
                )

        return PostCombineResult(hidden_states=hidden_states)

    def wait_comm_stream(self, event: torch.cuda.Event):
        torch.cuda.current_stream().wait_event(event)
