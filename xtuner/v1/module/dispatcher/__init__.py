import os
from typing import Literal


XTUNER_DISPATCHER_DEBUG = os.getenv("XTUNER_DISPATCHER_DEBUG", "0") == "1"

import torch.distributed as dist

from xtuner.v1.utils import get_logger, log_rank0

from .agrs import MoEAGRSDispatcher
from .base import (
    CombineResult,
    DispacherInterface,
    DispatchResult,
    NaiveDispatcher,
    PostCombineResult,
    PostDispatchResult,
    PreCombineResult,
    PreDispatchResult,
)
from .torch_all2all import TorchAll2AllDispatcher


logger = get_logger()


# TODO: (yehaochen) This interface declaration does not follow the Liskov Substitution Principle.
# Maybe we should find a better way to handle the dispatchers.
def build_dispatcher(
    dispatcher: Literal["deepep", "all2all", "agrs"] | None,
    n_routed_experts: int,
    ep_group: dist.ProcessGroup | None = None,
    tp_group: dist.ProcessGroup | None = None,
    ep_tp_group: dist.ProcessGroup | None = None,
    training_dtype: Literal["bf16", "fp8"] = "bf16",
    generate_dtype: Literal["bf16", "fp8"] = "bf16",
    router_weight_in_activation: bool = False,
) -> DispacherInterface:
    """Build the dispatcher of the experts.

    Args:
        dispatcher (Literal["deepep", "all2all", "agrs"] | None): Which one; ``None`` is ``all2all``.
        n_routed_experts (int): Number of routed experts over all the ranks.
        ep_group (torch.distributed.ProcessGroup | None): The expert-parallel group.
        tp_group (torch.distributed.ProcessGroup | None): The expert-tensor-parallel group.
        ep_tp_group (torch.distributed.ProcessGroup | None): The flattened expert × tensor parallel group.
        training_dtype (Literal["bf16", "fp8"]): Dtype of the activations while training.
        generate_dtype (Literal["bf16", "fp8"]): Dtype of the activations while generating.
        router_weight_in_activation (bool): Have the routing weights applied in the experts'
            activation and the experts' outputs added in float32 (the naive and the all2all dispatchers).

    Returns:
        DispacherInterface: The dispatcher.
    """
    if router_weight_in_activation and tp_group is not None and tp_group.size() > 1:
        raise NotImplementedError("router_weight_in_activation is not implemented with expert tensor parallelism")
    if ep_group is None or ep_group.size() == 1:
        if dispatcher is not None:
            log_rank0.warning(f"{dispatcher} will not be used because the ep group is None.")
        return NaiveDispatcher(
            n_routed_experts=n_routed_experts,
            process_group=ep_group,
            tp_group=tp_group,
            training_dtype=training_dtype,
            generate_dtype=generate_dtype,
            router_weight_in_activation=router_weight_in_activation,
        )  # type: ignore[return-value]

    if dispatcher is None:
        dispatcher = "all2all"

    if router_weight_in_activation and dispatcher != "all2all":
        raise NotImplementedError("router_weight_in_activation needs the all2all dispatcher")

    if dispatcher == "deepep":
        # TODO: remove ignore
        from .deepep import DeepEPDispatcher  # type: ignore[attr-defined]

        assert ep_group is not None, "DeepEPDispatcher requires a non-null process group."
        # When expert TP is enabled, fuse EP dispatch + TP replication into a single DeepEP
        # collective: the dispatcher operates on the combined (ep × tp) group with each
        # physical expert virtualized into ``tp_size`` copies (see ``DeepEPDispatcher``).
        tp_size = tp_group.size() if tp_group is not None else 1
        if tp_size > 1:
            assert ep_tp_group is not None, (
                "DeepEPDispatcher with expert TP requires the combined (ep × tp) process group; "
                "pass ``ep_tp_group`` from ``ep_tp_mesh._flatten().get_group()``."
            )
            process_group = ep_tp_group
        else:
            process_group = ep_group
        # TODO: remove type ignore here
        return DeepEPDispatcher(
            n_routed_experts=n_routed_experts,
            process_group=process_group,
            tp_size=tp_size,
            training_dtype=training_dtype,
            generate_dtype=generate_dtype,
        )  # type: ignore
    elif dispatcher == "all2all":
        assert ep_group is not None, "TorchAll2AllDispatcher requires a non-null ep_group."
        return TorchAll2AllDispatcher(
            n_routed_experts=n_routed_experts,
            process_group=ep_group,
            tp_group=tp_group,
            training_dtype=training_dtype,
            generate_dtype=generate_dtype,
            router_weight_in_activation=router_weight_in_activation,
        )  # type: ignore[return-value]
    elif dispatcher == "agrs":
        assert ep_group is not None, "MoEAGRSDispatcher requires a non-null process group."
        return MoEAGRSDispatcher(
            n_routed_experts=n_routed_experts,
            process_group=ep_group,
            training_dtype=training_dtype,
            generate_dtype=generate_dtype,
        )  # type: ignore[return-value]
    else:
        raise ValueError(f"Unknown dispatcher name: {dispatcher}, name must be one of 'deepep' or 'all2all'.")


__all__ = [
    "DispacherInterface",
    "NaiveDispatcher",
    "TorchAll2AllDispatcher",
    "MoEAGRSDispatcher",
    "build_dispatcher",
    "PreDispatchResult",
    "DispatchResult",
    "PostDispatchResult",
    "PreCombineResult",
    "CombineResult",
    "PostCombineResult",
]
