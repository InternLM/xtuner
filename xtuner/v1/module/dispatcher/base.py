from abc import ABC, abstractmethod
from typing import (
    Generic,
    Literal,
    TypeAlias,
    TypeVar,
)

import torch
from typing_extensions import TypedDict, override

from xtuner.v1.ops import permute, unpermute
from xtuner.v1.ops.moe.cuda.permute_unpermute import cuda_token_permute_torch, token_unpermute_sum_fp32

from .expert_tp import ExpertTP


HiddenStates: TypeAlias = torch.Tensor


def _get_backward_pre_hook(backward_previous_event: torch.cuda.Event):
    def _backward_pre_hook(*_):
        torch.cuda.current_stream().wait_event(backward_previous_event)

    return _backward_pre_hook


def _get_backward_hook(backward_finished_event: torch.cuda.Event):
    def _backward_hook(*_):
        backward_finished_event.record()

    return _backward_hook


class PreDispatchResult(TypedDict):
    hidden_states: torch.Tensor
    topk_ids: torch.Tensor


class DispatchResult(TypedDict):
    hidden_states: torch.Tensor
    topk_weights: torch.Tensor


class PostDispatchResult(TypedDict):
    """Result of the dispatch operation during prefilling phase.

    This class holds the dispatched result during the prefilling phase. `hidden_states` and
    `tokens_per_expert` are used for the experts forwarding. `topk_weights` contains the
    routing weights. Some dispatcher could apply weighted sum during combining to reduce the communication,
    `handle` is used to facilitate the combination of expert outputs after processing.

    Attributes:
        hidden_states: The hidden states after expert token routing and dispatching.
        tokens_per_expert: Count of tokens assigned to each expert in the current batch.
        permuted_weights: Routing weights permuted into expert-sorted row order for in-activation
            scaling, or `None` when `router_weight_in_activation=False`.
    """

    hidden_states: torch.Tensor
    tokens_per_expert: torch.Tensor
    # 中文注释：必须为必填非 optional 键；torch.compile(Dynamo) 不支持 optional-key TypedDict。
    permuted_weights: torch.Tensor | None


def _permute_topk_weights(
    topk_weights: torch.Tensor,
    row_ids_map: torch.Tensor | None,
    num_out_tokens: int,
) -> torch.Tensor:
    """Align ``topk_weights`` with permuted rows by reusing ``row_ids_map`` (no
    extra argsort)."""
    if num_out_tokens == 0 or row_ids_map is None:
        # 切片保留 autograd 连接，避免 0-token 时下游反向与 topk_weights 断链
        return topk_weights.reshape(-1)[:0]
    w_flat = topk_weights.reshape(-1)
    if getattr(permute, "__name__", "") == "cuda_token_permute":
        # grouped_gemm 的 row_ids_map 按 k-major (m = k*N + n) 存放原槽位的置换行号，-1 表示 DeepEP 丢弃槽位
        w_km = topk_weights.t().reshape(-1) if topk_weights.dim() == 2 else w_flat
        if row_ids_map.numel() != num_out_tokens:
            # 将 -1 丢弃槽位重定向到尾部 1 个哨兵位再切片丢弃，避开布尔掩码的 aten::nonzero / IndexBackward0 同步
            idx = row_ids_map.reshape(-1).to(torch.int64)
            safe_idx = torch.where(idx >= 0, idx, num_out_tokens)
            return w_km.new_zeros(num_out_tokens + 1).scatter(0, safe_idx, w_km)[:num_out_tokens]
        return torch.index_copy(w_km.new_zeros(num_out_tokens), 0, row_ids_map.to(torch.int64), w_km)
    # 纯 torch fallback / NPU 的 row_ids_map[p] 是置换第 p 行对应的原行主序扁平槽位号
    return w_flat.index_select(0, row_ids_map.to(torch.int64))


def _row_of_slot_from_row_ids_map(
    row_ids_map: torch.Tensor, num_tokens: int, topk: int, *, torch_permuted: bool
) -> torch.Tensor:
    """Invert ``permute``'s ``row_ids_map`` to ``row_of_slot`` without re-
    sorting ``topk_ids``.

    For torch permute ``row_ids_map[p]`` is the flat row-major slot at permuted row ``p``; for
    grouped_gemm ``row_ids_map[k * N + n]`` is already the permuted row of slot ``(n, k)``.
    """
    if torch_permuted or getattr(permute, "__name__", "") != "cuda_token_permute":
        return row_ids_map.argsort()
    return row_ids_map.view(topk, num_tokens).t().reshape(-1)


class PreCombineResult(TypedDict):
    hidden_states: torch.Tensor


class CombineResult(TypedDict):
    hidden_states: torch.Tensor


class PostCombineResult(TypedDict):
    hidden_states: torch.Tensor


PreDispatch = TypeVar("PreDispatch")
Dispatch = TypeVar("Dispatch")
PostDispatch = TypeVar("PostDispatch")
PreCombine = TypeVar("PreCombine")
Combine = TypeVar("Combine")
PostCombine = TypeVar("PostCombine")
# TODO: add DecodingPostDispatch if needed.


# Not using Protocol here since `__init__` is shared for all dispatchers.
class GenericDispatcher(
    ABC,
    Generic[
        PreDispatch,
        Dispatch,
        PostDispatch,
        PreCombine,
        Combine,
        PostCombine,
    ],
):
    _n_routed_experts: int
    _process_group: torch.distributed.ProcessGroup | None
    # 仅作用于激活内加权路径：按全局专家 ID 顺序做 FP32 求和（参考实现对齐模式）。
    sum_in_expert_order: bool = False

    def __init__(
        self,
        *,
        n_routed_experts: int,
        process_group: torch.distributed.ProcessGroup | None = None,
        training_dtype: Literal["fp8", "bf16"] = "bf16",
        generate_dtype: Literal["fp8", "bf16"] = "bf16",
        router_weight_in_activation: bool = False,
    ):
        self._process_group = process_group
        self._n_routed_experts = n_routed_experts
        self._training_dtype = training_dtype
        self._generate_dtype = generate_dtype
        self._router_weight_in_activation = router_weight_in_activation

    @abstractmethod
    def dispatch(
        self,
        *,
        pre_dispatched: PreDispatch,
        topk_weights: torch.Tensor,
        async_op: bool = False,
        decoding: bool = False,
    ) -> Dispatch: ...

    @abstractmethod
    def dispatch_postprocess(
        self,
        *,
        pre_dispatched: PreDispatch,
        dispatched: Dispatch,
        async_op: bool = False,
    ) -> PostDispatch: ...

    @abstractmethod
    def dispatch_preprocess(
        self,
        *,
        hidden_states: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        async_op: bool = False,
    ) -> PreDispatch: ...

    @abstractmethod
    def combine_preprocess(
        self,
        *,
        hidden_states: torch.Tensor,
        pre_dispatched: PreDispatch,
        dispatched: Dispatch,
        post_dispatched: PostDispatch,
        async_op: bool = False,
        decoding: bool = False,
    ) -> PreCombine: ...

    @abstractmethod
    def combine(
        self,
        *,
        pre_dispatched: PreDispatch,
        dispatched: Dispatch,
        post_dispatched: PostDispatch,
        pre_combined: PreCombine,
        async_op: bool = False,
        decoding: bool = False,
    ) -> CombineResult: ...

    @abstractmethod
    def combine_postprocess(
        self,
        *,
        pre_dispatched: PreDispatch,
        dispatched: Dispatch,
        post_dispatched: PostDispatch,
        pre_combined: PreCombine,
        combined: Combine,
        async_op: bool = False,
    ) -> PostCombine: ...


class DispacherInterface(
    GenericDispatcher[
        PreDispatchResult,
        DispatchResult,
        PostDispatchResult,
        PreCombineResult,
        CombineResult,
        PostCombineResult,
    ],
): ...


class NaivePreDispatchResult(PreDispatchResult):
    # 中文注释：这些 key 必须始终存在；torch.compile 不支持 optional-key TypedDict。
    forward_finished_event: torch.cuda.Event | None
    backward_previous_event: torch.cuda.Event | None


class NaiveDispatchResult(DispatchResult):
    topk_ids: torch.Tensor
    tp_rank_row_counts: list[int]
    forward_finished_event: torch.cuda.Event | None
    backward_previous_event: torch.cuda.Event | None
    topk_weights_backward_previous_event: torch.cuda.Event | None


class NaivePostDispatchResult(PostDispatchResult):
    row_ids_map: torch.Tensor


class NaivePreCombineResult(PreCombineResult):
    forward_finished_event: torch.cuda.Event | None
    backward_previous_event: torch.cuda.Event | None


class NaiveCombineResult(CombineResult):
    forward_finished_event: torch.cuda.Event | None
    backward_previous_event: torch.cuda.Event | None


class NaivePostCombineResult(PostCombineResult): ...


class NaiveDispatcher(
    GenericDispatcher[
        NaivePreDispatchResult,
        NaiveDispatchResult,
        NaivePostDispatchResult,
        NaivePreCombineResult,
        NaiveCombineResult,
        NaivePostCombineResult,
    ]
):
    _comm_stream: torch.cuda.Stream | None = None

    def __init__(
        self,
        *,
        n_routed_experts: int,
        process_group: torch.distributed.ProcessGroup | None = None,
        tp_group: torch.distributed.ProcessGroup | None = None,
        training_dtype: Literal["fp8", "bf16"] = "bf16",
        generate_dtype: Literal["fp8", "bf16"] = "bf16",
        router_weight_in_activation: bool = False,
    ):
        super().__init__(
            n_routed_experts=n_routed_experts,
            process_group=process_group,
            training_dtype=training_dtype,
            generate_dtype=generate_dtype,
            router_weight_in_activation=router_weight_in_activation,
        )
        if self._process_group is not None:
            assert self._process_group.size() == 1, "Naive dispatcher is only for ep=1."
        self._expert_tp = ExpertTP(tp_group) if tp_group is not None and tp_group.size() > 1 else None
        if self._expert_tp is not None and NaiveDispatcher._comm_stream is None:
            NaiveDispatcher._comm_stream = torch.cuda.Stream()

    @override
    def dispatch_preprocess(
        self,
        *,
        hidden_states: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        async_op: bool = False,
    ) -> NaivePreDispatchResult:
        if async_op:
            if self._expert_tp is None:
                raise NotImplementedError("Naive dispatcher async_op=True requires ExpertTP.")

            forward_finished_event = torch.cuda.Event()
            forward_finished_event.record()
            backward_previous_event = torch.cuda.Event()
            if hidden_states.grad_fn is not None:
                hidden_states.grad_fn.register_prehook(_get_backward_pre_hook(backward_previous_event))

            return NaivePreDispatchResult(
                hidden_states=hidden_states,
                topk_ids=topk_ids,
                forward_finished_event=forward_finished_event,
                backward_previous_event=backward_previous_event,
            )

        return NaivePreDispatchResult(
            hidden_states=hidden_states,
            topk_ids=topk_ids,
            forward_finished_event=None,
            backward_previous_event=None,
        )

    @override
    def dispatch(
        self,
        *,
        pre_dispatched: NaivePreDispatchResult,
        topk_weights: torch.Tensor,
        async_op: bool = False,
        decoding: bool = False,
    ) -> NaiveDispatchResult:
        if async_op:
            if self._expert_tp is None:
                raise NotImplementedError("Naive dispatcher async_op=True requires ExpertTP.")

            forward_previous_event = pre_dispatched["forward_finished_event"]
            backward_finished_event = pre_dispatched["backward_previous_event"]
            assert forward_previous_event is not None, "Use async_op=True for dispatch_preprocess!"
            assert backward_finished_event is not None, "Use async_op=True for dispatch_preprocess!"
            assert self._comm_stream is not None

            tp_rank_row_counts = self._expert_tp.gather_tp_rank_row_counts(pre_dispatched["hidden_states"])
            # 中文注释：dispatch 内部的 TP AllGather 都排在同一个 comm stream，
            # 互相不需要 event 串行化；只在 dispatch 阶段边界记录最终完成事件。
            forward_finished_event = torch.cuda.Event()
            hidden_backward_previous_event = torch.cuda.Event()
            topk_weights_backward_previous_event = torch.cuda.Event()
            topk_weights_backward_finished_event = torch.cuda.Event()
            if topk_weights.grad_fn is not None:
                topk_weights.grad_fn.register_prehook(_get_backward_pre_hook(topk_weights_backward_finished_event))

            hidden_states = self._expert_tp.async_all_gather_rows(
                pre_dispatched["hidden_states"],
                tp_rank_row_counts=tp_rank_row_counts,
                forward_previous_event=forward_previous_event,
                forward_finished_event=None,
                backward_previous_event=hidden_backward_previous_event,
                backward_finished_event=backward_finished_event,
                comm_stream=self._comm_stream,
            )
            topk_ids = self._expert_tp.async_all_gather_row_metadata(
                pre_dispatched["topk_ids"],
                tp_rank_row_counts=tp_rank_row_counts,
                forward_previous_event=None,
                forward_finished_event=None,
                comm_stream=self._comm_stream,
            )
            topk_weights = self._expert_tp.async_all_gather_rows(
                topk_weights,
                tp_rank_row_counts=tp_rank_row_counts,
                forward_previous_event=None,
                forward_finished_event=forward_finished_event,
                backward_previous_event=topk_weights_backward_previous_event,
                backward_finished_event=topk_weights_backward_finished_event,
                comm_stream=self._comm_stream,
            )

            return NaiveDispatchResult(
                hidden_states=hidden_states,
                topk_ids=topk_ids,
                topk_weights=topk_weights,
                tp_rank_row_counts=tp_rank_row_counts,
                forward_finished_event=forward_finished_event,
                backward_previous_event=hidden_backward_previous_event,
                topk_weights_backward_previous_event=topk_weights_backward_previous_event,
            )

        if self._expert_tp is not None:
            hidden_states, tp_rank_row_counts = self._expert_tp.all_gather_rows(pre_dispatched["hidden_states"])
            topk_ids = self._expert_tp.all_gather_row_metadata(pre_dispatched["topk_ids"], tp_rank_row_counts)
            topk_weights = self._expert_tp.all_gather_row_metadata(topk_weights, tp_rank_row_counts)
            return NaiveDispatchResult(
                hidden_states=hidden_states,
                topk_ids=topk_ids,
                topk_weights=topk_weights,
                tp_rank_row_counts=tp_rank_row_counts,
                forward_finished_event=None,
                backward_previous_event=None,
                topk_weights_backward_previous_event=None,
            )

        return NaiveDispatchResult(
            hidden_states=pre_dispatched["hidden_states"],
            topk_ids=pre_dispatched["topk_ids"],
            topk_weights=topk_weights,
            tp_rank_row_counts=[],
            forward_finished_event=None,
            backward_previous_event=None,
            topk_weights_backward_previous_event=None,
        )

    @override
    def dispatch_postprocess(
        self,
        *,
        pre_dispatched: NaivePreDispatchResult,
        dispatched: NaiveDispatchResult,
        async_op: bool = False,
        decoding: bool = False,
    ) -> NaivePostDispatchResult:
        if async_op:
            if self._expert_tp is None:
                raise NotImplementedError("Naive dispatcher async_op=True requires ExpertTP.")
            forward_finished_event = dispatched["forward_finished_event"]
            assert forward_finished_event is not None, "Use async_op=True for dispatch!"
            torch.cuda.current_stream().wait_event(forward_finished_event)

        topk_ids = dispatched["topk_ids"] if self._expert_tp is not None else pre_dispatched["topk_ids"]
        torch_permuted = (
            self.sum_in_expert_order
            and self._router_weight_in_activation
            and dispatched["hidden_states"].requires_grad
        )
        if torch_permuted:
            hidden_states, row_id_maps = cuda_token_permute_torch(
                dispatched["hidden_states"], topk_ids.to(torch.int32), expert_ordered_backward=True
            )
        else:
            hidden_states, row_id_maps = permute(
                dispatched["hidden_states"],
                topk_ids.to(torch.int32),
            )
        tokens_per_expert = torch.histc(topk_ids, bins=self._n_routed_experts, min=0, max=self._n_routed_experts)
        if async_op:
            backward_previous_event = dispatched["backward_previous_event"]
            assert backward_previous_event is not None, "Use async_op=True for dispatch!"
            if hidden_states.grad_fn is not None:
                hidden_states.grad_fn.register_hook(_get_backward_hook(backward_previous_event))

        if decoding:
            raise NotImplementedError
        else:
            permuted_weights: torch.Tensor | None
            if not self._router_weight_in_activation:
                permuted_weights = None
            elif torch_permuted:
                # torch permute 的 row_id_maps 直接给出每个置换行对应的扁平槽位号
                permuted_weights = dispatched["topk_weights"].reshape(-1).index_select(0, row_id_maps)
            else:
                permuted_weights = _permute_topk_weights(
                    dispatched["topk_weights"], row_id_maps, hidden_states.shape[0]
                )
            if async_op and permuted_weights is not None and permuted_weights.grad_fn is not None:
                # 激活内加权时 topk_weights 梯度来自 experts 反向，需在 permuted_weights 完成反向后释放 TP 事件
                topk_weights_backward_previous_event = dispatched["topk_weights_backward_previous_event"]
                if topk_weights_backward_previous_event is not None:
                    permuted_weights.grad_fn.register_hook(_get_backward_hook(topk_weights_backward_previous_event))
            return NaivePostDispatchResult(
                hidden_states=hidden_states,
                row_ids_map=row_id_maps,
                tokens_per_expert=tokens_per_expert,
                permuted_weights=permuted_weights,
            )

    @override
    def combine_preprocess(
        self,
        *,
        hidden_states: torch.Tensor,
        pre_dispatched: NaivePreDispatchResult,
        dispatched: NaiveDispatchResult,
        post_dispatched: NaivePostDispatchResult,
        async_op: bool = False,
        decoding: bool = False,
    ) -> NaivePreCombineResult:
        if async_op:
            if self._expert_tp is None:
                raise NotImplementedError("Naive dispatcher async_op=True requires ExpertTP.")

        row_ids_map = post_dispatched["row_ids_map"]
        topk = dispatched["topk_weights"].shape[-1]
        num_slots = row_ids_map.numel() if row_ids_map is not None else 0
        if not self._router_weight_in_activation:
            hidden_states = unpermute(
                input_act=hidden_states, row_id_map=row_ids_map, probs=dispatched["topk_weights"]
            )
        elif num_slots == 0:
            # 0-token 切片保留 grad_fn，避免空输入走 unpermute 或全 1 probs 兜底
            hidden_states = hidden_states[:0]
        elif (
            row_ids_map is not None
            and num_slots % topk == 0
            and num_slots == hidden_states.shape[0]
            and num_slots == dispatched["topk_weights"].numel()
        ):
            # 路由权重已由 MoEBlock 在激活内按 out.dtype 乘入；此处仅在 FP32 中合并各专家输出并舍入一次。
            torch_permuted = self.sum_in_expert_order and dispatched["hidden_states"].requires_grad
            row_of_slot = _row_of_slot_from_row_ids_map(
                row_ids_map, num_slots // topk, topk, torch_permuted=torch_permuted
            )
            hidden_states = token_unpermute_sum_fp32(
                hidden_states, row_of_slot, topk, expert_order=self.sum_in_expert_order
            )
        else:
            hidden_states = unpermute(
                input_act=hidden_states,
                row_id_map=row_ids_map,
                probs=torch.ones_like(dispatched["topk_weights"]),
            )
        if async_op:
            backward_previous_event = torch.cuda.Event()
            forward_finished_event = torch.cuda.Event()
            forward_finished_event.record()
            if hidden_states.grad_fn is not None:
                hidden_states.grad_fn.register_prehook(_get_backward_pre_hook(backward_previous_event))
                if not self._router_weight_in_activation:
                    topk_weights_backward_previous_event = dispatched["topk_weights_backward_previous_event"]
                    assert topk_weights_backward_previous_event is not None, "Use async_op=True for dispatch!"
                    hidden_states.grad_fn.register_hook(_get_backward_hook(topk_weights_backward_previous_event))
        else:
            backward_previous_event = None
            forward_finished_event = None

        if decoding:
            raise NotImplementedError("NaiveDispatcher does not support decoding.")
        else:
            return NaivePreCombineResult(
                hidden_states=hidden_states,
                backward_previous_event=backward_previous_event,
                forward_finished_event=forward_finished_event,
            )

    @override
    def combine(
        self,
        *,
        pre_dispatched: NaivePreDispatchResult,
        dispatched: NaiveDispatchResult,
        post_dispatched: NaivePostDispatchResult,
        pre_combined: NaivePreCombineResult,
        async_op: bool = False,
        decoding: bool = False,
    ) -> NaiveCombineResult:
        if async_op:
            if self._expert_tp is None:
                raise NotImplementedError("Naive dispatcher async_op=True requires ExpertTP.")

        if decoding:
            raise NotImplementedError
        else:
            if self._expert_tp is not None:
                if async_op:
                    forward_previous_event = pre_combined["forward_finished_event"]
                    backward_finished_event = pre_combined["backward_previous_event"]
                    assert forward_previous_event is not None, "Use async_op=True for combine_preprocess!"
                    assert backward_finished_event is not None, "Use async_op=True for combine_preprocess!"
                    assert self._comm_stream is not None

                    forward_finished_event = torch.cuda.Event()
                    backward_previous_event = torch.cuda.Event()
                    hidden_states = self._expert_tp.async_reduce_scatter_rows_sum(
                        pre_combined["hidden_states"],
                        tp_rank_row_counts=dispatched["tp_rank_row_counts"],
                        forward_previous_event=forward_previous_event,
                        forward_finished_event=forward_finished_event,
                        backward_previous_event=backward_previous_event,
                        backward_finished_event=backward_finished_event,
                        comm_stream=self._comm_stream,
                    )
                    return NaiveCombineResult(
                        hidden_states=hidden_states,
                        forward_finished_event=forward_finished_event,
                        backward_previous_event=backward_previous_event,
                    )

                hidden_states = self._expert_tp.reduce_scatter_rows_sum(
                    pre_combined["hidden_states"],
                    dispatched["tp_rank_row_counts"],
                )
                return NaiveCombineResult(
                    hidden_states=hidden_states,
                    forward_finished_event=None,
                    backward_previous_event=None,
                )

            return NaiveCombineResult(
                hidden_states=pre_combined["hidden_states"],
                forward_finished_event=None,
                backward_previous_event=None,
            )

    @override
    def combine_postprocess(
        self,
        *,
        pre_dispatched: NaivePreDispatchResult,
        dispatched: NaiveDispatchResult,
        post_dispatched: NaivePostDispatchResult,
        pre_combined: NaivePreCombineResult,
        combined: NaiveCombineResult,
        async_op: bool = False,
    ) -> PostCombineResult:
        if async_op:
            if self._expert_tp is None:
                raise NotImplementedError("Naive dispatcher async_op=True requires ExpertTP.")
            forward_finished_event = combined["forward_finished_event"]
            backward_previous_event = combined["backward_previous_event"]
            assert forward_finished_event is not None, "Use async_op=True for combine!"
            assert backward_previous_event is not None, "Use async_op=True for combine!"
            torch.cuda.current_stream().wait_event(forward_finished_event)
            hidden_states = combined["hidden_states"].view_as(combined["hidden_states"])
            if hidden_states.grad_fn is not None:
                hidden_states.grad_fn.register_hook(_get_backward_hook(backward_previous_event))
            return PostCombineResult(hidden_states=hidden_states)

        return PostCombineResult(hidden_states=combined["hidden_states"])
