# ================================================================
# Copyright (c) 2026 InternLM. All rights reserved.
#
# This file is developed based on and inspired by the following projects:
#
# 1. Muon Optimizer
#    Author: Keller Jordan
#    Blog: https://kellerjordan.github.io/posts/muon/
#
# 2. Moonlight
#    https://github.com/MoonshotAI/Moonlight
#    Licensed under the MIT License
#    Copyright (c) 2025 Moonshot AI
#
# 3. DION
#    https://github.com/microsoft/dion
#    Licensed under the MIT License
#    Copyright (c) 2025 Microsoft
#
# Portions of this code are adapted from the above projects.
# All rights and licenses of the original works are respected.
# ================================================================


import math
from collections import defaultdict
from dataclasses import dataclass
from functools import partial
from itertools import chain, product
from typing import Any, Callable, Generator, Iterator, Literal, Sequence, cast, overload

import torch
import torch.distributed as dist
from torch import Tensor
from torch.distributed import ProcessGroup
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.tensor import DTensor
from torch.distributed.tensor.placement_types import Placement, Shard
from torch.optim.optimizer import Optimizer as TorchOptimizer
from torch.optim.optimizer import ParamsT

from xtuner.v1.utils import dtensor as _dtensor_utils
from xtuner.v1.utils import get_torch_device_module
from xtuner.v1.utils.dtensor import (
    SAFE_FOREACH_NUMEL,
    group_tensors_by_device_mesh_and_placements,
    needs_chunked_foreach,
)

from .optimizer import Optimizer


DEVICE_MODULE = get_torch_device_module()
_DEFAULT_SAFE_FOREACH_NUMEL: int = SAFE_FOREACH_NUMEL
_ADAMW_CHUNK_MAX_BYTES: int = 256 * 1024 * 1024  # Cap peak scratch buffers at <= 256 MiB.


def _safe_foreach_numel() -> int:
    if SAFE_FOREACH_NUMEL != _DEFAULT_SAFE_FOREACH_NUMEL:
        return SAFE_FOREACH_NUMEL
    return _dtensor_utils.SAFE_FOREACH_NUMEL


def _local_tensor(value: Tensor) -> Tensor:
    return value.to_local() if isinstance(value, DTensor) else value


def maybe_to_local(tensor: list[Tensor]) -> list[Tensor]:
    return [_local_tensor(t) for t in tensor]


def _moment_keys(algorithm: str) -> tuple[str, ...]:
    return ("momentum", "variance") if algorithm == "adamw" else ("momentum",)


def _empty_host_moment(param: Tensor) -> Tensor:
    # As in SwapAdamW, empty_like preserves DTensor placement without a temporary device allocation.
    return torch.empty_like(param, device="cpu", memory_format=torch.preserve_format, pin_memory=True)


def create_param_batches(
    params: Sequence[Tensor],
    batch_size: int,
    extra_group_key: Callable[[Tensor], object] | None = None,
) -> Generator[list[Tensor], None, None]:
    """Batch parameters into groups of size `batch_size`.

    Tensors in each batch will have identical shape, sharding, and dtype.
    """
    # Group parameters by shape, sharding, and dtype
    groups = defaultdict(list)
    for p in params:
        sharding = p.placements if isinstance(p, DTensor) else None
        extra_key = extra_group_key(p) if extra_group_key is not None else None
        groups[(p.shape, sharding, p.dtype, extra_key)].append(p)

    # Create batches from grouped parameters
    for group in groups.values():
        for i in range(0, len(group), batch_size):
            batch = group[i : i + batch_size]
            yield batch


def _get_muon_lr_ratio(
    fan_out: int,
    fan_in: int,
    adjust_lr: Literal["rms_norm", "spectral_norm", "none"],
) -> float:
    if adjust_lr == "none":
        return 1.0
    if adjust_lr == "spectral_norm":
        return math.sqrt(fan_out / fan_in)
    return 0.2 * math.sqrt(max(fan_out, fan_in))


def _muon_matrix_shape(
    shape: tuple[int, ...],
    *,
    flatten: bool,
    num_experts: int,
) -> tuple[int, ...]:
    """Return the Newton-Schulz layout: 2D or 3D.

    This is the single source of truth for both orthogonalization and ``lr_ratio``.
    ``rows`` / ``cols`` are always the last two entries of the returned shape.

    Returns:
        - 2D ``(rows, cols)``: one independent matrix, when ``num_experts == 1``
          and either ``flatten`` is True or the parameter is already 2D.
        - 3D ``(batch, rows, cols)``: a batch of independent matrices, when
          ``num_experts > 1`` (concatenated experts as
          ``[num_experts * rows, cols]``) or when ``flatten`` is False and the
          parameter has leading batch dims (``ndim >= 3``).

    Precedence: ``num_experts > 1``, then ``flatten`` or already-2D, otherwise
    batch-over-last-two-dims.
    """
    if num_experts > 1:
        # Concatenated 2D expert layout -> batch of expert matrices.
        # Production GroupedLinear weights are always 2D [E * rows, cols]. Reject
        # higher-D tensors so a bad group config cannot silently drop trailing dims.
        assert len(shape) == 2, (
            f"num_experts={num_experts} requires a concatenated 2D expert layout "
            f"[num_experts * rows, cols], got shape={shape}"
        )
        assert shape[0] % num_experts == 0, f"expert dim {shape[0]} is not divisible by num_experts={num_experts}"
        return num_experts, shape[0] // num_experts, shape[1]

    if flatten or len(shape) == 2:
        # One matrix: plain 2D, or flatten higher-D weights (e.g. conv) to 2D.
        # For already-2D shapes, prod(shape[1:]) == shape[1].
        return shape[0], math.prod(shape[1:])

    # Preserve independent matrices in the leading batch dimensions.
    return math.prod(shape[:-2]), shape[-2], shape[-1]


def pad_batch(batch: list[Tensor], batch_size: int) -> list[Tensor]:
    """Insert dummy tensors so the batch has exactly `batch_size` elements."""
    assert len(batch) > 0
    assert len(batch) <= batch_size
    while len(batch) < batch_size:
        batch.append(torch.zeros_like(batch[0]))
    return batch


class AsyncTask:
    """AsyncTask wraps a Python generator to run until the next yield
    statement.

    This is used to allow other tasks to run while waiting for distributed operations.
    """

    def __init__(self, generator: Generator[None, None, None]):
        self._generator = generator
        self.run()  # Start running the generator

    def run(self) -> bool:
        # Run the next step of the async task.
        # Returns True if the task is still running and False if completed.
        try:
            next(self._generator)
            return True
        except StopIteration:
            pass
        return False


class AsyncRuntime:
    """Event loop for running multiple async tasks concurrently."""

    def __init__(self, task_gen: Iterator["AsyncTask"], max_concurrent_tasks: int):
        # Initialize runtime with a generator that produces AsyncTask objects
        if max_concurrent_tasks <= 0:
            raise ValueError(f"{max_concurrent_tasks=} cannot be <= 0")
        self._task_gen = task_gen
        self._max_concurrent_tasks = max_concurrent_tasks

    def _get_next_task(self) -> "AsyncTask | None":
        try:
            task = next(self._task_gen)
            return task
        except StopIteration:
            return None

    def run(self):
        # Run the event loop until all tasks are completed
        have_new_tasks = True
        previous_tasks: list["AsyncTask"] = []

        while have_new_tasks or previous_tasks:
            # See if we can add another task
            running_tasks = []
            if have_new_tasks and len(previous_tasks) < self._max_concurrent_tasks:
                new_task = self._get_next_task()
                if new_task is not None:
                    # Add new task to the queue
                    running_tasks.append(new_task)
                else:
                    # No more tasks left
                    have_new_tasks = False

            # Run all previous tasks for one step
            for task in previous_tasks:
                still_running = task.run()
                if still_running:
                    running_tasks.append(task)

            # Update task list for next iteration
            previous_tasks = running_tasks


def adamw_update(
    X: Tensor,  # Model weights (modified in place)
    G: Tensor,  # Gradient
    M: Tensor,  # Momentum buffer (modified in place)
    V: Tensor,  # Variance buffer (modified in place)
    lr: Tensor,  # Learning rate (scalar tensor)
    beta1: Tensor,  # Beta 1 (scalar tensor)
    beta2: Tensor,  # Beta 2 (scalar tensor)
    weight_decay: Tensor,  # Weight decay (scalar tensor)
    step: int,
    epsilon: float,
):
    """AdamW optimizer algorithm."""
    assert X.shape == G.shape
    assert X.shape == M.shape
    assert X.shape == V.shape

    # Match adamw_update_foreach dtype promotion and rounding (e.g. BF16 grad + FP32 moments).
    g_m = G.to(dtype=M.dtype)
    M.lerp_(g_m, 1 - beta1)
    g_square = (g_m * g_m).to(dtype=V.dtype)
    del g_m
    V.lerp_(g_square, 1 - beta2)
    del g_square

    # Bias correction
    bias_correction1 = 1 - beta1**step
    bias_correction2 = 1 - beta2**step
    bias_correction2_sqrt = bias_correction2.sqrt()

    # sqrt(V / bias_correction2) = sqrt(V) / sqrt(bias_correction2)
    denom = V.sqrt().div_(bias_correction2_sqrt).add_(epsilon)

    # Adjust learning rate to include bias correction 1
    adj_lr = lr / bias_correction1

    # Apply weight decay
    X.mul_(1 - lr * weight_decay)

    # Weight update: X = X - adj_lr * M / denom (reuse denom buffer in place)
    update = torch.div(M, denom, out=denom)
    update.mul_(adj_lr)
    X.sub_(update)


def _adamw_update_chunked(
    X: Tensor,
    G: Tensor,
    M: Tensor,
    V: Tensor,
    lr: Tensor,
    beta1: Tensor,
    beta2: Tensor,
    weight_decay: Tensor,
    step: int,
    epsilon: float,
    *,
    limit: int | None = None,
) -> None:
    """Apply ``adamw_update`` in bounded-memory chunks when ``X.numel()``
    exceeds ``limit``."""
    if X.numel() == 0:
        return
    effective_limit = _safe_foreach_numel() if limit is None else limit
    if effective_limit <= 0:
        raise ValueError(f"limit must be positive, got {effective_limit}")
    if X.numel() <= effective_limit or X.ndim == 0:
        adamw_update(X, G, M, V, lr, beta1, beta2, weight_decay, step, epsilon)
        return

    elem_bytes = max(X.element_size(), M.element_size(), V.element_size(), 4)
    max_chunk_numel = max(1, min(effective_limit, _ADAMW_CHUNK_MAX_BYTES // (2 * elem_bytes)))

    row_numel = X.numel() // X.shape[0]
    if row_numel <= max_chunk_numel:
        chunk_rows = max_chunk_numel // row_numel
        for start in range(0, X.shape[0], chunk_rows):
            rows = min(chunk_rows, X.shape[0] - start)
            adamw_update(
                X.narrow(0, start, rows),
                G.narrow(0, start, rows),
                M.narrow(0, start, rows),
                V.narrow(0, start, rows),
                lr,
                beta1,
                beta2,
                weight_decay,
                step,
                epsilon,
            )
        return

    dim = max(range(X.ndim), key=X.size)
    half = (X.size(dim) + 1) // 2
    for x_sub, g_sub, m_sub, v_sub in zip(
        X.split(half, dim=dim),
        G.split(half, dim=dim),
        M.split(half, dim=dim),
        V.split(half, dim=dim),
        strict=True,
    ):
        _adamw_update_chunked(
            x_sub,
            g_sub,
            m_sub,
            v_sub,
            lr,
            beta1,
            beta2,
            weight_decay,
            step,
            epsilon,
            limit=max_chunk_numel,
        )


def adamw_update_foreach(  # type: ignore
    X: list[Tensor],  # Model weights (modified in place)
    G: list[Tensor],  # Gradient
    M: list[Tensor],  # Momentum buffer (modified in place)
    V: list[Tensor],  # Variance buffer (modified in place)
    lr: Tensor,  # Learning rate (scalar tensor)
    beta1: Tensor,  # Beta 1 (scalar tensor)
    beta2: Tensor,  # Beta 2 (scalar tensor)
    weight_decay: Tensor,  # Weight decay (scalar tensor)
    step: int,
    epsilon: float,
):
    """AdamW optimizer algorithm (foreach implementation)."""
    batch_size = len(X)
    assert batch_size == len(G)
    assert batch_size == len(M)
    assert batch_size == len(V)

    M_dtype = M[0].dtype
    V_dtype = V[0].dtype

    # Update momentum and variance
    # M = beta1 * M + (1 - beta1) * G
    G = [g.to(dtype=M_dtype) for g in G]
    torch._foreach_lerp_(M, G, [1 - beta1] * batch_size)

    # V = beta2 * V + (1 - beta2) * G * G
    G_square = torch._foreach_mul(G, G)
    G_square_v = [g.to(dtype=V_dtype) for g in G_square]
    del G  # the cast copies, if there were any, are not needed any more
    torch._foreach_lerp_(V, G_square_v, [1 - beta2] * batch_size)
    del G_square, G_square_v

    # Bias correction
    bias_correction1 = 1 - beta1**step
    bias_correction2 = 1 - beta2**step
    bias_correction2_sqrt = bias_correction2.sqrt()

    # The goal is to compute the following in-place:
    # M = M / bias_correction1
    # V = V / bias_correction2
    # X = X - lr * M / (sqrt(V) + epsilon)

    # Compute the denominator for the weight update
    # sqrt(V / bias_correction2) = sqrt(V) / sqrt(bias_correction2)
    denom = torch._foreach_sqrt(V)
    torch._foreach_div_(denom, bias_correction2_sqrt)
    torch._foreach_add_(denom, [epsilon] * batch_size)

    # Adjust learning rate to include bias correction 1
    adj_lr = lr / bias_correction1

    # Apply weight decay
    torch._foreach_mul_(X, 1 - lr * weight_decay)

    # Weight update
    # X = X - adj_lr * M / denom
    # M / denom is written into denom, which is not read again: the momentum M is, by the next
    # step. A second list of the batch's size beside the first is what does not fit when the batch
    # is the embedding or the head, a few GiB each.
    update = [torch.div(buffer, denominator, out=denominator) for buffer, denominator in zip(M, denom)]
    torch._foreach_mul_(update, adj_lr)
    torch._foreach_sub_(X, update)


# "ragged_all_to_all" is chosen per batch, not per mesh group; every other value can come
# from either the mesh plan or a per-batch override.
MuonCommStrategy = Literal["agrs", "subgroup_allgather", "all_to_all", "ragged_all_to_all", "local"]


@dataclass(frozen=True)
class _MuonMeshCommPlan:
    """Communication plan shared by every shape-homogeneous batch drawn from
    one (device_mesh, placements) group of Muon parameters."""

    comm_strategy: MuonCommStrategy
    comm_pg: ProcessGroup | None
    world_size: int
    sharded_tensor_dim: int | None
    # Factor by which the DTensor's global size along `sharded_tensor_dim` must be
    # divided to get the FSDP-visible size (non-1 only when EP shards that same dim).
    non_fsdp_shard_factor: int
    num_experts: int  # Local expert count after accounting for EP sharding.


# Local views of weights, gradients, first moments and second moments, in matching order.
_AdamWBatch = tuple[list[Tensor], list[Tensor], list[Tensor], list[Tensor]]


def _swapped_adamw_batches(batch: _AdamWBatch) -> Iterator[_AdamWBatch]:
    """Stage about 64 MiB per moment at a time, with at least one row per
    update.

    AdamW is elementwise. Splitting all four local tensors at the same row boundaries preserves parameter storage, bias
    correction and pinned state layout, including on uneven FSDP shards.
    """
    limit = 64 * 2**20
    if sum(m.nbytes for m in batch[2] if m.is_cpu) <= limit:
        yield batch
        return

    pending: _AdamWBatch = ([], [], [], [])
    staged = 0
    for weight, grad, momentum, variance in zip(*batch, strict=True):
        size = momentum.nbytes if momentum.is_cpu else 0
        if pending[0] and staged + size > limit:
            yield pending
            pending = ([], [], [], [])
            staged = 0
        if size > limit:
            # 词嵌入与输出头的单个状态就可能有数 GiB，必须在搬入显卡前切分。
            rows = max(1, momentum.size(0) * limit // size)
            for x, g, m, v in zip(
                weight.split(rows), grad.split(rows), momentum.split(rows), variance.split(rows), strict=True
            ):
                yield [x], [g], [m], [v]
            continue
        for items, value in zip(pending, (weight, grad, momentum, variance), strict=True):
            items.append(value)
        staged += size
    if pending[0]:
        yield pending


def _swap_in(host: list[Tensor], targets: list[Tensor]) -> tuple[list[Tensor], list[Tensor]]:
    """Stage one batch and retain its pinned destinations for asynchronous
    copy-back."""
    return host, [m.to(t.device, non_blocking=True) for m, t in zip(host, targets, strict=True)]


def _local_expert_batches(
    weights: list[Tensor], grads: list[Tensor], moments: list[Tensor], plan: _MuonMeshCommPlan
) -> Iterator[tuple[list[Tensor], list[Tensor], list[Tensor], int]]:
    """Bound device staging for a host momentum containing multiple complete
    local experts."""
    limit = 256 * 2**20
    if plan.comm_strategy != "local" or plan.world_size != 1 or plan.num_experts <= 1 or not moments[0].is_cpu:
        yield weights, grads, moments, plan.num_experts
        return
    state = maybe_to_local(moments)[0]
    if weights[0].is_cpu or state.nbytes <= limit:
        yield weights, grads, moments, plan.num_experts
        return

    # 每个专家独立正交化。只在完整专家边界切分，保留原始学习率和全局参数布局。
    assert state.ndim == 2 and state.shape[0] % plan.num_experts == 0
    rows = state.shape[0] // plan.num_experts
    batch_rows = rows * max(1, plan.num_experts * limit // state.nbytes)
    weight, grad = maybe_to_local([weights[0], grads[0]])
    for x, g, m in zip(weight.split(batch_rows), grad.split(batch_rows), state.split(batch_rows), strict=True):
        yield [x], [g], [m], x.shape[0] // rows


class Muon(Optimizer):
    """Distributed Muon optimizer for PyTorch FSDP2.

    All parameters must be DTensors. The optimizer extracts device mesh and process group
    information directly from DTensor metadata.

    Args:
        params (ParamsT): Parameters for the optimizer. Can be a list of parameters or a list
            of parameter groups. Each parameter group can specify 'num_experts' to enable
            per-expert orthogonalization for MoE models.
        lr (float): Base learning rate. For Muon, this will be scaled based on the matrix dimensions.
            For element-wise update rules, this is the actual learning rate and no additional scaling is done.
        mu (float): Momentum factor for Muon algorithm.
        betas (tuple[float, float]): tuple of (beta1, beta2) for AdamW algorithms.
        weight_decay (float): Weight decay factor.
        epsilon (float): Small value to avoid division by zero.
        nesterov (bool): Whether to use Nesterov momentum.
        adjust_lr (str): How to adjust the learning rate for Muon updates ("spectral_norm", "rms_norm", or "none").
            "spectral_norm": Adjust based on spectral norm, for learning rate transfer across model scale.
            "rms_norm": Adjust based on RMS norm, for learning rate compatibility with Adam/AdamW.
            "none": Do not adjust the learning rate.
        flatten (bool): Whether to flatten 3D+ tensors to 2D for Muon updates.
            True: Tensors with 3+ dimensions are flattened to 2D. Use this for convolutional layers.
            False: Tensors are not flattened. 3D+ tensors are treated as batches of 2D matrices.
        use_triton (bool): Whether to use Triton kernel for Newton-Schulz. Ignored if custom function is provided.
        newton_schulz_func (Callable | None): Use a custom Newton-Schulz function for orthogonalization.
            Signature is `func(input: Tensor, epsilon: float) -> Tensor`, where ``input`` is already
            reshaped to 2D ``[rows, cols]`` or 3D ``[batch, rows, cols]`` by
            :func:`muon_update_newton_schulz`.
        enable_all2all (bool): Whether to allow the all-to-all communication strategy. Set to False to
            force the all-gather + reduce-scatter (AGRS) path for all sharded batches. Useful on cluster
            topologies where all-to-all is unreliable.
        remainder_strategy (str): Communication strategy for parameter batches smaller than world size.
            ``"pad_all2all"`` (default) zero-pads the batch up to world size and uses a uniform all-to-all,
            so every rank receives one matrix and the padded ranks orthogonalize zeros.
            ``"ragged_all_to_all"`` sends only the real matrices, using all-to-all split sizes: the ranks
            without a matrix stay idle instead of orthogonalizing zeros, and uneven shards need no padding.
            ``"agrs"`` uses all-gather + reduce-scatter, which gathers every matrix of the batch onto every
            rank, so both its time and its peak memory grow linearly with the batch size (measured at world
            size 8 on 96MB matrices: 14.9ms/624MB at 1 param rising to 20.1ms/2016MB at 7, against a flat
            ~15.2ms for the all-to-all strategies).
            Ignored when ``enable_all2all`` is False, where AGRS is the only available path.
        muon_split_sizes (dict[Tensor, tuple[int, ...]] | None): Logical row blocks that Muon should
            orthogonalize and scale independently. Used by GLM MuonSplit attention projections.
        swap_optimizer (bool): Keep Muon momentum and AdamW momentum and variance in pinned host memory.
            Copy states to the device for each step and write updated states back before the step returns.

    Muon optimizer algorithm by Keller Jordan: https://kellerjordan.github.io/posts/muon/
    FSDP2 Muon uses all-to-all communications: https://www.essential.ai/blog/infra
    """

    def __init__(
        self,
        params: ParamsT,
        lr: float = 0.01,
        mu: float = 0.95,
        betas: tuple[float, float] = (0.9, 0.95),
        weight_decay: float = 0.01,
        epsilon: float = 1e-8,
        nesterov: bool = False,
        adjust_lr: Literal["rms_norm", "spectral_norm", "none"] = "rms_norm",
        flatten: bool = False,
        use_triton: bool = False,
        newton_schulz_func: Callable | None = None,
        enable_all2all: bool = True,
        remainder_strategy: Literal["agrs", "pad_all2all", "ragged_all_to_all"] = "pad_all2all",
        muon_split_sizes: dict[Tensor, tuple[int, ...]] | None = None,
        swap_optimizer: bool = False,
    ):
        # Check hyperparameters
        if lr < 0.0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if mu < 0.0:
            raise ValueError(f"Invalid momentum factor (mu): {mu}")
        if len(betas) != 2 or betas[0] < 0.0 or betas[1] < 0.0:
            raise ValueError(f"Invalid betas: {betas}")
        if adjust_lr not in ("spectral_norm", "rms_norm", "none"):
            raise ValueError(f"Invalid adjust_lr value: {adjust_lr}. Must be 'spectral_norm', 'rms_norm', or 'none'.")
        if remainder_strategy not in ("agrs", "pad_all2all", "ragged_all_to_all"):
            raise ValueError(
                f"Invalid remainder_strategy: {remainder_strategy!r}; "
                f"expected 'agrs', 'pad_all2all' or 'ragged_all_to_all'."
            )
        if not enable_all2all:
            remainder_strategy = "agrs"

        # Default arguments for each param group
        defaults = dict(
            lr=lr,
            mu=mu,
            beta1=betas[0],
            beta2=betas[1],
            weight_decay=weight_decay,
            algorithm="muon",
            step=0,
            epsilon=epsilon,
            nesterov=nesterov,
            flatten=flatten,
            adjust_lr=adjust_lr,
            num_experts=1,  # Default: no MoE expert handling
        )
        super().__init__(params, defaults)
        # Keep fresh state lazy until training starts or DCP needs destination shards.
        self._enable_all2all = enable_all2all
        self._remainder_strategy = remainder_strategy
        self._muon_split_sizes = muon_split_sizes or {}
        self._swap_optimizer = swap_optimizer
        self.register_state_dict_post_hook(self._remove_clip_grad_policy)
        self.register_load_state_dict_pre_hook(self._restore_clip_grad_policy)

        # Validate MuonSplit before any optimizer update or collective.
        for group in self.param_groups:
            if group["algorithm"] != "muon":
                continue
            ne = group.get("num_experts", 1)
            for p in group["params"]:
                split_sizes = self._muon_split_sizes.get(p)
                if split_sizes is not None:
                    if p.ndim != 2 or ne != 1:
                        raise ValueError("MuonSplit only supports regular 2D Muon parameters.")
                    if not split_sizes or any(size <= 0 for size in split_sizes):
                        raise ValueError(f"Invalid MuonSplit sizes: {split_sizes}")
                    if sum(split_sizes) > p.shape[-2]:
                        raise ValueError(f"MuonSplit sizes {split_sizes} exceed parameter shape {tuple(p.shape)}")

        # Newton-Schulz configuration
        if newton_schulz_func is not None:
            if not callable(newton_schulz_func):
                raise TypeError(f"newton_schulz_func must be a callable function, got {type(newton_schulz_func)}")
            self._newton_schulz_func = newton_schulz_func
        elif use_triton:
            from .newton_schulz_triton import newton_schulz_triton

            self._newton_schulz_func = newton_schulz_triton
        else:
            self._newton_schulz_func = zeropower_via_newtonschulz5

        # Pre-create sub-group process groups for MoE sub-group all-gather optimization.
        # This must happen in __init__ so that all ranks call dist.new_group collectively.
        self._subgroup_cache: dict[tuple[int, int, int], ProcessGroup] = {}
        self._init_moe_subgroups()

    def add_param_group(self, param_group: dict[str, Any]) -> None:
        param_group.setdefault("clip_grad", param_group.get("algorithm", "muon") != "muon")
        super().add_param_group(param_group)

    @staticmethod
    def _remove_clip_grad_policy(_optimizer: TorchOptimizer, state_dict: dict[str, Any]) -> dict[str, Any]:
        for group in state_dict["param_groups"]:
            group.pop("clip_grad", None)
        return state_dict

    @staticmethod
    def _restore_clip_grad_policy(optimizer: TorchOptimizer, state_dict: dict[str, Any]) -> dict[str, Any]:
        if len(state_dict["param_groups"]) != len(optimizer.param_groups):
            return state_dict

        state_dict = state_dict.copy()
        state_dict["param_groups"] = [group.copy() for group in state_dict["param_groups"]]
        for loaded_group, current_group in zip(state_dict["param_groups"], optimizer.param_groups):
            loaded_group["clip_grad"] = current_group.get("clip_grad", True)
        return state_dict

    def put_state_to_device(self, device: torch.device | str) -> bool:
        """Move existing state unless it is kept in pinned host memory for
        swapping."""
        if self._swap_optimizer:
            return False
        return super().put_state_to_device(device)

    @overload
    def step(self, closure: None = None) -> None: ...

    @overload
    def step(self, closure: Callable[[], float]) -> float: ...

    @torch.no_grad()
    def step(self, closure: Callable[[], float] | None = None) -> float | None:
        """Perform a single optimization step."""
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        muon_groups = []
        adamw_groups = []

        for group in self.param_groups:
            # Increment step
            group["step"] += 1

            # Split parameter groups by algorithm
            algo = group["algorithm"]
            if algo == "muon":
                muon_groups.append(group)
            elif algo == "adamw":
                adamw_groups.append(group)
            else:
                raise ValueError(f"Unknown algorithm: {algo}")

        # Create async tasks for each algorithm
        muon_tasks = self._create_muon_tasks(muon_groups)
        adamw_tasks = self._create_adamw_tasks(adamw_groups)

        all_tasks = chain(muon_tasks, adamw_tasks)
        runtime = AsyncRuntime(all_tasks, max_concurrent_tasks=3)
        runtime.run()

        if self._swap_optimizer:
            # Non-blocking device-to-host copies must finish before checkpointing or the next step.
            DEVICE_MODULE.synchronize()

        return loss

    def _get_or_initialize_state(self, param: Tensor, algo: str) -> dict:
        """Get optimizer state for the given parameter tensor, or lazy-
        initialize it if it doesn't exist."""
        state = self.state[param]
        if "momentum" not in state:
            for key in _moment_keys(algo):
                if self._swap_optimizer:
                    state[key] = _empty_host_moment(param)
                    _local_tensor(state[key]).zero_()
                else:
                    state[key] = torch.zeros_like(param)
        return state

    @torch.no_grad()
    def prepare_for_dcp_load(self) -> bool:
        """Prepare swapped optimizer shards for a direct DCP restore.

        Returns:
            bool: Whether DCP can fill the existing model and optimizer shards in place.
        """
        if not self._swap_optimizer:
            return False
        # get_optimizer_state_dict otherwise runs a dummy zero-gradient optimizer step. Construct the
        # same state layout directly, without gradients, temporary device copies or a group step.
        for group in self.param_groups:
            algorithm = group["algorithm"]
            for param in group["params"]:
                if not param.requires_grad:
                    continue
                state = self._get_or_initialize_state(param, algorithm)
                if algorithm == "muon":
                    state.setdefault("lr_ratio", self._param_lr_ratio(param, group))
        return True

    @torch.no_grad()
    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        """Reuse swapped moments when restoring optimizer state.

        Args:
            state_dict (dict[str, Any]): Serialized optimizer state and parameter groups.
        """
        if not self._swap_optimizer:
            super().load_state_dict(state_dict)
            return

        # Torch loads the parameter groups and scalar metadata. Its default cast would move all
        # moments to the parameter device, so set them aside until the cast is complete.
        pending: list[tuple[Tensor, str, Tensor, Tensor | None]] = []

        def take_host_moments(optimizer: TorchOptimizer, saved: dict[str, Any]) -> dict[str, Any]:
            states = saved["state"].copy()
            for current, loaded in zip(optimizer.param_groups, saved["param_groups"]):
                for param, index in zip(current["params"], loaded["params"]):
                    if not states.get(index):
                        continue
                    entry = states[index] = states[index].copy()
                    previous = self.state.get(param, {})
                    for key in _moment_keys(loaded.get("algorithm", current["algorithm"])):
                        source = entry.pop(key, None)
                        if not isinstance(source, Tensor):
                            raise ValueError(f"Missing Muon {key} tensor for parameter {index}")
                        expected = _local_tensor(param).shape
                        actual = _local_tensor(source).shape
                        if actual != expected:
                            raise ValueError(
                                f"Muon {key} for parameter {index} has shape {actual}, expected {expected}"
                            )
                        pending.append((param, key, source, previous.get(key)))
            return {**saved, "state": states}

        def restore_host_moments(optimizer: TorchOptimizer) -> None:
            for param, key, source, target in pending:
                if target is None:
                    target = _empty_host_moment(param)
                # DCP already wrote into these tensors. Independent state dicts need a real copy.
                if source is not target:
                    _local_tensor(target).copy_(_local_tensor(source))
                optimizer.state[param][key] = target

        # User pre-hooks see the complete incoming state, and post-hooks see its final placement.
        # The scoped handles also release the saved tensors on validation errors.
        with (
            self.register_load_state_dict_pre_hook(take_host_moments),
            self.register_load_state_dict_post_hook(restore_host_moments, prepend=True),
        ):
            super().load_state_dict(state_dict)

    @staticmethod
    def _find_fsdp_mesh_dim(device_mesh: DeviceMesh) -> int | None:
        # NOTE: When Expert Parallelism (EP) is enabled, the mesh dimension name
        # is expected to contain "fsdp" (e.g., "default.fsdp").
        # TODO:@nil0x9 Consider refactoring this to make the FSDP mesh dimension
        # identification more generic and less reliant on string matching.
        for dim, name in enumerate(device_mesh.mesh_dim_names or ()):
            if "fsdp" in name:
                return dim
        return None

    def _init_moe_subgroups(self) -> None:
        """Pre-create sub-group process groups for MoE parameters needing sub-
        group all-gather.

        When ``fsdp_size % ns_num_experts == 0``, each expert is split across
        ``fsdp_size // ns_num_experts`` FSDP ranks.  Instead of a padded all-to-all
        over all FSDP ranks, we can do a small all-gather within the sub-group that
        shares each expert, dramatically reducing communication volume.

        This method is called once in ``__init__`` so that all ranks participate in
        the collective ``dist.new_group`` calls together.
        """
        for group in self.param_groups:
            if group["algorithm"] != "muon":
                continue

            num_experts = group.get("num_experts", 1)

            if num_experts <= 1:
                continue

            mesh_groups = group_tensors_by_device_mesh_and_placements(group["params"])

            for (device_mesh, placements), _ in mesh_groups.items():
                shard_placements = [
                    (i, p) for i, p in enumerate(placements) if p.is_shard() and device_mesh.size(i) > 1
                ]

                if not shard_placements:
                    continue

                ns_num_experts = num_experts
                sharded_mesh_dim: int

                if len(shard_placements) == 1:
                    sharded_mesh_dim = shard_placements[0][0]

                elif len(shard_placements) == 2:
                    fsdp_mesh_dim = self._find_fsdp_mesh_dim(device_mesh)

                    if fsdp_mesh_dim is None:
                        continue

                    sharded_mesh_dim = fsdp_mesh_dim
                    sharded_tensor_dim = cast(Shard, placements[fsdp_mesh_dim]).dim

                    for i, p in shard_placements:
                        if i != fsdp_mesh_dim and cast(Shard, p).dim == sharded_tensor_dim:
                            assert ns_num_experts % device_mesh.size(i) == 0
                            ns_num_experts = ns_num_experts // device_mesh.size(i)
                else:
                    # >2 shard dims will be caught as error in _create_muon_tasks
                    continue

                fsdp_size = device_mesh.size(sharded_mesh_dim)

                # Case A: each rank holds complete experts → no sub-groups needed
                if ns_num_experts % fsdp_size == 0:
                    continue

                # Case B: sub-group all-gather
                if fsdp_size % ns_num_experts == 0:
                    subgroup_size = fsdp_size // ns_num_experts
                    self._create_subgroup_pgs(device_mesh, sharded_mesh_dim, subgroup_size)

    def _create_subgroup_pgs(
        self,
        device_mesh: DeviceMesh,
        sharded_mesh_dim: int,
        subgroup_size: int,
    ) -> None:
        """Create and cache sub-group process groups for a given mesh
        dimension.

        Every rank in the world must participate in ``dist.new_group`` calls, so
        this iterates over *all* sub-groups across all non-FSDP dimension
        combinations and creates them collectively.
        """
        cache_key = (id(device_mesh), sharded_mesh_dim, subgroup_size)

        if cache_key in self._subgroup_cache:
            return

        fsdp_size = device_mesh.size(sharded_mesh_dim)
        mesh_tensor = device_mesh.mesh
        ndim = mesh_tensor.ndim

        other_dims = [d for d in range(ndim) if d != sharded_mesh_dim]
        other_dim_ranges = [range(mesh_tensor.size(d)) for d in other_dims]

        current_rank = dist.get_rank()
        my_pg: ProcessGroup | None = None

        for combo in product(*other_dim_ranges):
            idx: list[int | slice] = [slice(None)] * ndim
            for d, c in zip(other_dims, combo):
                idx[d] = c
            fsdp_ranks = mesh_tensor[tuple(idx)].tolist()

            for base in range(0, fsdp_size, subgroup_size):
                sg_ranks = fsdp_ranks[base : base + subgroup_size]
                pg = dist.new_group(sg_ranks)
                if current_rank in sg_ranks:
                    my_pg = pg

        assert my_pg is not None, f"Rank {current_rank} not found in any sub-group"

        self._subgroup_cache[cache_key] = my_pg

    def _create_muon_tasks(
        self,
        param_groups: list[dict],
        algo_name: str = "muon",
    ) -> Generator["AsyncTask", None, None]:
        """Helper function to create batches of Muon matrices and generate
        AsyncTask objects so we can process multiple batches concurrently.

        This is the top-level, linear business flow: per param group, split parameters into (device_mesh, placements)
        groups, resolve each group's communication plan once, then build one task per shape-homogeneous batch.
        """
        for group in param_groups:
            assert group["algorithm"] == algo_name
            assert all(p.ndim >= 2 for p in group["params"]), "Muon optimizer only supports matrix parameters."

            group_params = [p for p in group["params"] if p.grad is not None]
            if not group_params:
                continue

            num_experts = group.get("num_experts", 1)
            mesh_groups = group_tensors_by_device_mesh_and_placements(group_params)

            for (device_mesh, placements), mesh_params in mesh_groups.items():
                plan = self._resolve_mesh_comm_plan(device_mesh, placements, num_experts)

                for params in create_param_batches(
                    mesh_params,
                    batch_size=plan.world_size,
                    extra_group_key=self._muon_split_sizes.get,
                ):
                    yield AsyncTask(self._build_muon_task(group, params, plan, algo_name))

    def _resolve_mesh_comm_plan(
        self,
        device_mesh: DeviceMesh,
        placements: tuple[Placement, ...],
        num_experts: int,
    ) -> _MuonMeshCommPlan:
        """Resolve the sharding topology and communication strategy shared by
        every batch drawn from this (device_mesh, placements) group.

        This mesh-topology metadata is independent of parameter shape, so it is
        resolved once per group; shape-dependent metadata is resolved per batch
        in `_build_muon_task`.
        """
        # Step 1: locate the sharded mesh dim(s) and the tensor dim(s) they shard.
        # Skip any Shard() placements on size-1 mesh dimension = Replicate()
        shard_placements = [(i, p) for i, p in enumerate(placements) if p.is_shard() and device_mesh.size(i) > 1]

        if not shard_placements:
            # Nothing is effectively sharded (e.g. a single-rank FSDP mesh): every rank owns
            # the whole parameter, so orthogonalize locally without any communication.
            return _MuonMeshCommPlan(
                comm_strategy="local",
                comm_pg=None,
                world_size=1,
                sharded_tensor_dim=None,
                non_fsdp_shard_factor=1,
                num_experts=num_experts,
            )

        if len(shard_placements) > 2:
            raise NotImplementedError(
                f"Muon optimizer supports at most 2 active shard dimensions (EP + FSDP), "
                f"got {len(shard_placements)}. Tensor parallelism is not yet supported."
            )

        ns_num_experts = num_experts
        # AGRS/all-to-all run inside the FSDP group, so their global shard dimension
        # must exclude any other mesh dimension that shards the same tensor dimension
        # (EP in the MoE case).
        non_fsdp_shard_factor = 1

        if len(shard_placements) == 1:
            # Standard case: single shard dim (FSDP only, or FSDP+EP with Replicate on EP)
            sharded_mesh_dim, shard_placement = shard_placements[0]
            sharded_tensor_dim = cast(Shard, shard_placement).dim
        else:
            # Multi-shard case: FSDP + EP for MoE params.
            # Identify FSDP mesh dim by name and use it for all-to-all.
            fsdp_mesh_dim = self._find_fsdp_mesh_dim(device_mesh)
            if fsdp_mesh_dim is None:
                raise RuntimeError(
                    "Could not identify FSDP mesh dimension for multi-shard DTensor. "
                    "Ensure the DTensor device mesh has a dimension named 'fsdp'."
                )

            sharded_mesh_dim = fsdp_mesh_dim
            sharded_tensor_dim = cast(Shard, placements[fsdp_mesh_dim]).dim

            # Exactly 2 shard placements are validated above, and one of them is
            # `fsdp_mesh_dim`, so the other is the EP mesh dim, found by elimination.
            ep_mesh_dim, ep_placement = next((i, p) for i, p in shard_placements if i != fsdp_mesh_dim)

            # Newton-Schulz needs the LOCAL number of experts after EP sharding, so each
            # block corresponds to one complete expert. The DTensor dimension itself is
            # shape-dependent and resolved per batch in `_build_muon_task`.
            if cast(Shard, ep_placement).dim == sharded_tensor_dim:
                # EP shards the same tensor dimension as FSDP: fold its size into the
                # factor used to recover the FSDP-visible (as opposed to global) size.
                non_fsdp_shard_factor = device_mesh.size(ep_mesh_dim)
                assert ns_num_experts % non_fsdp_shard_factor == 0
                ns_num_experts //= non_fsdp_shard_factor

        # Step 2: expert-locality optimizations — when an FSDP rank already holds complete
        # experts (or a whole expert is shared by just a few ranks), the full-group
        # all-to-all of step 3 can be replaced by something cheaper.
        #
        # Strategy cost, on GLM-5.2 (78 layers - 3 dense + 1 MTP = 76 fused expert weights,
        # 256 experts, hidden 6144, moe_intermediate 2048) with fsdp_size=64 and EP=16: the
        # w1w3 group counts num_experts = 2 * 256, so E = 512 / EP = 32 local experts, hence
        # sub-groups of sg = fsdp_size / E = 2 ranks, one expert block = 2048x6144 = 25 MB in
        # bf16 and a full FSDP-visible matrix M = E * block = 806 MB. Each entry is the
        # transient allocated on *every* rank, and AsyncRuntime keeps 3 tasks in flight:
        #
        #   strategy            batch  transient per rank                       GLM-5.2
        #   agrs (remainder)    R=12   ~4 * R * M (all-gather, reconstruct,     ~30-40 GB
        #                              zeros_like per non-owned matrix,
        #                              reduce-scatter copy)
        #   all_to_all          64     ~4 * M + Newton-Schulz intermediates     ~3.2 GB
        #   subgroup_allgather  1      ~4 * block                               ~100 MB
        #
        # E * sg == fsdp_size, so the sub-group path pays sg x the Newton-Schulz FLOPs
        # (~0.1 s/step here) to save E x the memory — the compute penalty is smallest exactly
        # where the memory pressure is highest.
        fsdp_size = device_mesh.size(sharded_mesh_dim)

        if ns_num_experts > 1 and ns_num_experts % fsdp_size == 0:
            # Each rank holds complete experts → zero communication, and each task batches
            # a single param (world_size=1) holding `ns_num_experts // fsdp_size` experts.
            return _MuonMeshCommPlan(
                comm_strategy="local",
                comm_pg=None,
                world_size=1,
                sharded_tensor_dim=None,
                non_fsdp_shard_factor=1,
                num_experts=ns_num_experts // fsdp_size,
            )

        if ns_num_experts > 1 and fsdp_size % ns_num_experts == 0:
            # Each expert spans a sub-group of ranks → sub-group all-gather, after which
            # every rank holds exactly 1 complete expert. This is the intended MoE path no
            # matter how many params the group holds: a rank only ever reconstructs a single
            # expert, so peak memory stays bounded, whereas the step-3 all-to-all would
            # reconstruct the whole multi-expert matrix. Tasks still batch a single param
            # (world_size=1) but communicate within the sub-group, not the whole FSDP group.
            subgroup_size = fsdp_size // ns_num_experts
            return _MuonMeshCommPlan(
                comm_strategy="subgroup_allgather",
                comm_pg=self._subgroup_cache[(id(device_mesh), sharded_mesh_dim, subgroup_size)],
                world_size=1,
                sharded_tensor_dim=sharded_tensor_dim,
                non_fsdp_shard_factor=non_fsdp_shard_factor,
                num_experts=1,
            )

        # Step 3: general case — every rank holds a shard of each matrix, so they are
        # exchanged across the sharded (FSDP) group. The group size is also the batching
        # target, the padding target and the remainder threshold in `_build_muon_task`.
        comm_pg = device_mesh.get_group(sharded_mesh_dim)
        return _MuonMeshCommPlan(
            comm_strategy="all_to_all",
            comm_pg=comm_pg,
            world_size=comm_pg.size(),
            sharded_tensor_dim=sharded_tensor_dim,
            non_fsdp_shard_factor=non_fsdp_shard_factor,
            num_experts=ns_num_experts,
        )

    def _param_lr_ratio(self, param: Tensor, group: dict[str, Any]) -> float:
        # MuonSplit scales each logical block inside its orthogonalization callback.
        if param in self._muon_split_sizes:
            return 1.0

        matrix_shape = _muon_matrix_shape(
            tuple(param.shape),
            flatten=group["flatten"],
            num_experts=group.get("num_experts", 1),
        )
        return _get_muon_lr_ratio(matrix_shape[-2], matrix_shape[-1], group["adjust_lr"])

    def _build_muon_task(
        self,
        group: dict,
        params: list[Tensor],
        plan: _MuonMeshCommPlan,
        algo_name: str,
    ) -> Generator[None, None, None]:
        """Run one shape-homogeneous batch of Muon parameters, yielding at
        communication points."""
        # Step 1: resolve the FSDP-visible shard dimension for this batch's shape
        # (the EP-adjusted `non_fsdp_shard_factor` itself is shape-independent).
        # None when this mesh group isn't sharded on a tensor dim ("local" strategy);
        # required whenever the batch communicates via "agrs" or "all_to_all".
        global_shard_dim_size: int | None = None
        if plan.sharded_tensor_dim is not None:
            full_shard_dim_size = params[0].size(plan.sharded_tensor_dim)
            assert full_shard_dim_size % plan.non_fsdp_shard_factor == 0
            global_shard_dim_size = full_shard_dim_size // plan.non_fsdp_shard_factor

        # Step 2: gather this batch's gradients and per-parameter optimizer state.
        gradients: list[Tensor] = [g for p in params if (g := p.grad) is not None]
        assert len(gradients) == len(params), "Some gradients became None after filtering"

        states = [self._get_or_initialize_state(p, algo_name) for p in params]
        momentums = [s["momentum"] for s in states]
        # Use original global shapes before communication or to_local(), and the
        # current group configuration (including values restored from a checkpoint).
        lr_ratios = [self._param_lr_ratio(p, group) for p in params]
        assert len(set(lr_ratios)) == 1, f"Found different lr_ratios: {set(lr_ratios)}"
        for state, lr_ratio in zip(states, lr_ratios):
            # Keep the saved ratio aligned with the value used for this update.
            state["lr_ratio"] = lr_ratio

        # Step 3: pick the Newton-Schulz callback — MuonSplit parameters orthogonalize
        # each logical row block independently, everything else uses the plain callback.
        split_sizes = self._muon_split_sizes.get(params[0])
        assert all(self._muon_split_sizes.get(p) == split_sizes for p in params)
        newton_schulz_func = self._newton_schulz_func
        if split_sizes is not None:
            newton_schulz_func = partial(
                _muonsplit_newton_schulz,
                newton_schulz_func=self._newton_schulz_func,
                split_sizes=split_sizes,
                adjust_lr=group["adjust_lr"],
            )

        # Step 4: re-route a remainder (or all-to-all-disabled) batch away from all_to_all,
        # and pick the padding target — only strategies that map one matrix onto every rank
        # need the batch padded up to the group size.
        is_remainder = len(params) < plan.world_size
        batch_comm_strategy: MuonCommStrategy = plan.comm_strategy
        if plan.comm_strategy == "all_to_all":
            if not self._enable_all2all:
                batch_comm_strategy = "agrs"
            elif is_remainder and self._remainder_strategy != "pad_all2all":
                # Only "pad_all2all" pads a partial batch out to the group size; the other two
                # strategies name a batch strategy that takes the batch as it stands.
                batch_comm_strategy = self._remainder_strategy
        batch_size = None if batch_comm_strategy in ("agrs", "ragged_all_to_all") else plan.world_size

        # Stage each local expert batch just before its update. Communication plans keep the full batch.
        for weights, grads, moments, experts in _local_expert_batches(params, gradients, momentums, plan):
            host_momentums = None
            if self._swap_optimizer:
                host_momentums, moments = _swap_in(maybe_to_local(moments), grads)
            yield from muon_update_batch_async(
                X=weights,
                G=grads,
                M=moments,
                batch_size=batch_size,
                lr=torch.tensor(group["lr"]),
                lr_ratio=lr_ratios[0],
                momentum=torch.tensor(group["mu"]),
                weight_decay=torch.tensor(group["weight_decay"]),
                epsilon=torch.tensor(group["epsilon"]),
                nesterov=group["nesterov"],
                flatten=group["flatten"],
                newton_schulz_func=newton_schulz_func,
                comm_strategy=batch_comm_strategy,
                shard_dim=plan.sharded_tensor_dim,
                process_group=plan.comm_pg,
                num_experts=experts,
                global_shard_dim_size=global_shard_dim_size,
                M_host=host_momentums,
            )

    def _create_adamw_tasks(
        self,
        param_groups: list[dict],
        algo_name: str = "adamw",
    ) -> Generator["AsyncTask", None, None]:
        """Helper function to generate AsyncTask objects for AdamW updates."""
        for group in param_groups:
            assert group["algorithm"] == algo_name

            # Get parameters and optimizer states
            params = [p for p in group["params"] if p.grad is not None]

            if not params:
                continue

            states = [self._get_or_initialize_state(p, algo_name) for p in params]
            batch: _AdamWBatch = (
                maybe_to_local(params),
                maybe_to_local([p.grad for p in params]),
                maybe_to_local([s["momentum"] for s in states]),
                maybe_to_local([s["variance"] for s in states]),
            )
            lr = torch.tensor(group["lr"])
            beta1 = torch.tensor(group["beta1"])
            beta2 = torch.tensor(group["beta2"])
            weight_decay = torch.tensor(group["weight_decay"])
            batches = _swapped_adamw_batches(batch) if self._swap_optimizer else (batch,)
            for weights, grads, momentums, variances in batches:
                host_momentums = host_variances = None
                if self._swap_optimizer:
                    host_momentums, momentums = _swap_in(momentums, weights)
                    host_variances, variances = _swap_in(variances, weights)
                update_fn = (
                    adamw_update_serial_async
                    if needs_chunked_foreach(weights, limit=_safe_foreach_numel())
                    else adamw_update_foreach_async
                )
                yield AsyncTask(
                    update_fn(
                        X=weights,
                        G=grads,
                        M=momentums,
                        V=variances,
                        lr=lr,
                        beta1=beta1,
                        beta2=beta2,
                        weight_decay=weight_decay,
                        step=group["step"],
                        epsilon=group["epsilon"],
                        M_host=host_momentums,
                        V_host=host_variances,
                    )
                )


def muon_update_batch_async(
    X: list[Tensor],  # Model weights (modified in place)
    G: list[Tensor],  # Gradient
    M: list[Tensor],  # Momentum buffer (modified in place)
    lr: Tensor,  # Learning rate (scalar tensor)
    lr_ratio: float,  # Pre-computed lr adjustment ratio
    momentum: Tensor,  # Momentum factor (scalar tensor)
    weight_decay: Tensor,  # Weight decay (scalar tensor)
    epsilon: Tensor,  # Epsilon (scalar tensor)
    nesterov: bool,  # Whether to use Nesterov momentum
    flatten: bool,  # Whether to flatten 3D+ tensors to 2D
    newton_schulz_func: Callable,  # Newton-Schulz function for orthogonalization
    comm_strategy: MuonCommStrategy,
    shard_dim: int | None = None,  # Shard dimension for DTensor (if applicable)
    process_group: ProcessGroup | None = None,  # Unified process group for communication
    num_experts: int = 1,  # Number of experts for MoE models
    batch_size: int | None = None,  # If set, pad X/G/M to this size with zeros
    global_shard_dim_size: int | None = None,  # FSDP-visible shard dim; required for "agrs"/"all_to_all"
    M_host: list[Tensor] | None = None,  # Authoritative pinned host momentum when swapping
) -> Generator[None, None, None]:
    """Batched version of Muon update.

    Batch size should be equal to number of GPUs. All tensors in a batch should have identical shape, sharding, and
    dtype. Identical hyperparameters are used for all tensors in the batch.

    The ``comm_strategy`` parameter determines the communication pattern:
    - ``"agrs"``: All-Gather + Reduce-Scatter. Handles partial batches (fewer params than ranks) and
      full batches when all-to-all is disabled (``enable_all2all=False``).
    - ``"subgroup_allgather"``: Sub-group all-gather for MoE experts spanning a sub-group of ranks.
    - ``"all_to_all"``: All-to-all exchange for evenly/unevenly sharded tensors.
    - ``"local"``: No sharding; each rank orthogonalizes locally and optionally all-gathers.
    """
    if batch_size is not None:
        X = pad_batch(X, batch_size)
        G = pad_batch(G, batch_size)
        M = pad_batch(M, batch_size)

    world_size = process_group.size() if process_group is not None else 1

    assert len(X) == len(G)
    assert len(X) == len(M)
    if comm_strategy in ("agrs", "ragged_all_to_all"):
        assert len(X) <= world_size, f"{comm_strategy} requires batch size <= world_size, got {len(X)} > {world_size}"
    elif comm_strategy == "subgroup_allgather":
        assert len(X) == 1, "subgroup_allgather expects a single-element batch"
    else:
        assert len(X) == world_size

    # Update momentum and compute the inputs for orthogonalization
    U = muon_update_pre_orthogonalize(
        G=maybe_to_local(G),
        M=maybe_to_local(M),
        momentum=momentum,
        nesterov=nesterov,
    )
    if M_host is not None:
        # Orthogonalization only reads U; copy momentum back while communication runs.
        for host, updated in zip(M_host, maybe_to_local(M)):
            host.copy_(updated, non_blocking=True)

    # Orthogonalize — dispatch to the appropriate communication strategy
    if comm_strategy == "agrs":
        assert shard_dim is not None, "shard_dim must be provided for AGRS path"
        assert process_group is not None, "process_group must be provided for AGRS path"
        assert global_shard_dim_size is not None, "global_shard_dim_size must be provided for AGRS path"
        assert isinstance(X[0], DTensor), "X should contain DTensors"
        assert not isinstance(U[0], DTensor), "U should contain local shards"
        U = yield from _agrs_orthogonalize(
            U,
            shard_dim,
            global_shard_dim_size,
            process_group,
            newton_schulz_func,
            flatten,
            epsilon,
            num_experts,
        )
    elif comm_strategy == "subgroup_allgather":
        assert shard_dim is not None, "shard_dim must be provided for subgroup_allgather path"
        assert process_group is not None, "process_group must be provided for subgroup_allgather path"
        assert isinstance(X[0], DTensor), "X should contain DTensors"
        assert not isinstance(U[0], DTensor), "U should contain local shards"
        U = yield from _subgroup_orthogonalize(
            U,
            shard_dim,
            process_group,
            newton_schulz_func,
            flatten,
            epsilon,
            num_experts,
        )
    elif comm_strategy == "ragged_all_to_all":
        assert shard_dim is not None, "shard_dim must be provided for ragged_all_to_all path"
        assert process_group is not None, "process_group must be provided for ragged_all_to_all path"
        assert global_shard_dim_size is not None, "global_shard_dim_size must be provided for ragged_all_to_all path"
        assert isinstance(X[0], DTensor), "X should contain DTensors"
        assert not isinstance(U[0], DTensor), "U should contain local shards"
        U = yield from _ragged_all_to_all_orthogonalize(
            U,
            shard_dim,
            global_shard_dim_size,
            process_group,
            newton_schulz_func,
            flatten,
            epsilon,
            num_experts,
        )
    elif comm_strategy == "all_to_all":
        assert shard_dim is not None, "shard_dim must be provided for all_to_all path"
        assert process_group is not None, "process_group must be provided for all_to_all path"
        assert global_shard_dim_size is not None, "global_shard_dim_size must be provided for all_to_all path"
        assert isinstance(X[0], DTensor), "X should contain DTensors"
        assert not isinstance(U[0], DTensor), "U should contain local shards"
        U = yield from _all_to_all_orthogonalize(
            U,
            global_shard_dim_size,
            shard_dim,
            process_group,
            newton_schulz_func,
            flatten,
            epsilon,
            num_experts,
        )
    else:  # "local"
        U = yield from _local_orthogonalize(
            U,
            process_group,
            newton_schulz_func,
            flatten,
            epsilon,
            num_experts,
        )

    # Compute adjusted learning rate
    adjusted_lr = lr * lr_ratio

    # Update model parameters with orthogonalized output
    muon_update_post_orthogonalize(
        X=maybe_to_local(X),
        U=U,
        base_lr=lr,
        adjusted_lr=adjusted_lr,
        weight_decay=weight_decay,
    )


def _shard_sizes(global_shard_dim_size: int, world_size: int) -> list[int]:
    # DTensor splits a dimension into chunks of ceil(size / world_size), so trailing ranks can
    # own a short shard or none at all.
    chunk = (global_shard_dim_size + world_size - 1) // world_size
    return [max(0, min((r + 1) * chunk, global_shard_dim_size) - r * chunk) for r in range(world_size)]


def _agrs_orthogonalize(
    U: list[Tensor],
    shard_dim: int,
    global_shard_dim_size: int,
    process_group: ProcessGroup,
    newton_schulz_func: Callable,
    flatten: bool,
    epsilon: Tensor,
    num_experts: int,
) -> Generator[None, None, list[Tensor]]:
    R = len(U)
    W = process_group.size()
    device_rank = process_group.rank()

    my_local_size = U[0].size(shard_dim)
    padded_shard_size = (global_shard_dim_size + W - 1) // W

    # Phase 1: All-Gather — pad local shards to uniform size, then gather.
    need_pad = my_local_size < padded_shard_size
    if need_pad:
        pad_amount = padded_shard_size - my_local_size
        pad_shape = list(U[0].shape)
        pad_shape[shard_dim] = pad_amount
        padding = torch.zeros(pad_shape, dtype=U[0].dtype, device=U[0].device)
        U_padded = [torch.cat([u, padding], dim=shard_dim) for u in U]
    else:
        U_padded = U

    padded_shard_shape = list(U[0].shape)
    padded_shard_shape[shard_dim] = padded_shard_size

    U_stacked = torch.stack(U_padded)  # (R, *padded_shard_shape)
    ag_output = torch.empty((W * R,) + tuple(padded_shard_shape), dtype=U[0].dtype, device=U[0].device)

    work = dist.all_gather_into_tensor(ag_output, U_stacked.contiguous(), group=process_group, async_op=True)
    yield  # Yield point 1: overlap with other async work
    work.wait()  # type: ignore[union-attr]
    del U_stacked, U_padded

    # Reconstruct R full parameters from gathered shards.
    ag_reshaped = ag_output.view(W, R, *padded_shard_shape)

    if shard_dim == 0:
        # (W, R, padded_shard_size, ...) → (R, W, padded_shard_size, ...) → (R, W*padded_shard_size, ...)
        full_params = ag_reshaped.permute(1, 0, *range(2, ag_reshaped.ndim)).flatten(1, 2)
    else:
        perm = list(range(ag_reshaped.ndim))
        perm.remove(0)
        perm.insert(shard_dim + 1, 0)
        full_params = ag_reshaped.permute(perm).flatten(shard_dim + 1, shard_dim + 2)
    # full_params shape: (R, *full_padded_shape) — may include trailing padding

    # Strip padding to get the true global size
    full_params = full_params.narrow(shard_dim + 1, 0, global_shard_dim_size)
    del ag_reshaped, ag_output

    # Phase 2: Selective Newton-Schulz — each rank orthogonalizes a subset.
    ns_results = []
    for i in range(R):
        if i % W == device_rank:
            ns_results.append(
                muon_update_newton_schulz(
                    full_params[i],
                    newton_schulz_func=newton_schulz_func,
                    flatten=flatten,
                    epsilon=epsilon,
                    num_experts=num_experts,
                )
            )
        else:
            ns_results.append(torch.zeros_like(full_params[i]))

    del full_params

    # Phase 3: Reduce-Scatter — pad NS results back to W * padded_shard_size,
    # then reduce-scatter into equal chunks.
    ns_stacked = torch.stack(ns_results)  # (R, *full_shape)
    del ns_results

    # Pad back along shard_dim to make it divisible into W equal chunks
    pad_total = W * padded_shard_size - global_shard_dim_size
    if pad_total > 0:
        pad_shape = list(ns_stacked.shape)
        pad_shape[shard_dim + 1] = pad_total  # +1 because dim 0 is R
        padding = torch.zeros(pad_shape, dtype=ns_stacked.dtype, device=ns_stacked.device)
        ns_stacked = torch.cat([ns_stacked, padding], dim=shard_dim + 1)

    # Split the padded full dimension into (W, padded_shard_size) for reduce-scatter
    new_shape = list(ns_stacked.shape)
    new_shape[shard_dim + 1 : shard_dim + 2] = [W, padded_shard_size]
    rs_input = ns_stacked.view(new_shape)

    # Move the W dimension to front for reduce_scatter_tensor
    w_pos = shard_dim + 1
    perm = [w_pos] + list(range(0, w_pos)) + list(range(w_pos + 1, rs_input.ndim))
    rs_input = rs_input.permute(perm).contiguous()
    del ns_stacked

    # Flatten trailing dims: (W, R*padded_shard_numel) for reduce_scatter
    rs_flat_in = rs_input.reshape(W, -1)
    rs_flat_out = torch.empty(rs_flat_in.shape[1], dtype=rs_flat_in.dtype, device=rs_flat_in.device)

    work = dist.reduce_scatter_tensor(
        rs_flat_out,
        rs_flat_in,
        op=dist.ReduceOp.SUM,
        group=process_group,
        async_op=True,
    )
    yield  # Yield point 2: overlap with other async work
    work.wait()  # type: ignore[union-attr]

    # Unpack and strip padding to get true local shards
    result = list(rs_flat_out.view(R, *padded_shard_shape).unbind(0))
    if need_pad:
        result = [r.narrow(shard_dim, 0, my_local_size) for r in result]
    return result


def _subgroup_orthogonalize(
    U: list[Tensor],
    shard_dim: int,
    process_group: ProcessGroup,
    newton_schulz_func: Callable,
    flatten: bool,
    epsilon: Tensor,
    num_experts: int,
) -> Generator[None, None, list[Tensor]]:
    # Sub-group all-gather path: reconstruct a complete expert from a small
    # group of FSDP ranks that together hold all shards of one expert, then
    # orthogonalize locally and slice back.  No global all-to-all needed.
    subgroup_size = process_group.size()
    subgroup_rank = process_group.rank()
    assert len(U) == 1, "Sub-group all-gather expects world_size=1 (no batch padding)"
    local_shard = U[0]

    # All-gather within sub-group to reconstruct full expert
    gathered = torch.empty(
        (subgroup_size,) + local_shard.shape,
        dtype=local_shard.dtype,
        device=local_shard.device,
    )

    work = dist.all_gather_into_tensor(gathered, local_shard.contiguous(), group=process_group, async_op=True)
    yield
    work.wait()  # type: ignore[union-attr]

    # Reconstruct full expert along shard_dim
    if shard_dim == 0:
        full_expert = gathered.flatten(0, 1)
    else:
        full_expert = torch.cat(gathered.unbind(0), dim=shard_dim)

    # Orthogonalize (num_experts=1: we reconstructed exactly one expert)
    full_expert = muon_update_newton_schulz(
        full_expert,
        newton_schulz_func=newton_schulz_func,
        flatten=flatten,
        epsilon=epsilon,
        num_experts=num_experts,
    )

    # Slice back to local shard — no reverse communication needed
    shard_size = full_expert.size(shard_dim) // subgroup_size
    return [full_expert.narrow(shard_dim, subgroup_rank * shard_size, shard_size)]


def _all_to_all_orthogonalize(
    U: list[Tensor],
    global_shard_dim_size: int,
    shard_dim: int,
    process_group: ProcessGroup,
    newton_schulz_func: Callable,
    flatten: bool,
    epsilon: Tensor,
    num_experts: int,
) -> Generator[None, None, list[Tensor]]:
    world_size = process_group.size()
    device_rank = process_group.rank()
    if global_shard_dim_size >= world_size and global_shard_dim_size % world_size == 0:
        # Standard path: use all-to-all for evenly sharded tensors
        # Pack the list of shards into a single contiguous tensor
        # U is currently [Shard_for_Rank0, Shard_for_Rank1, ...]
        # Stack creates shape: (World_Size, *Shard_Shape)
        U_packed = torch.stack(U)

        # Allocate buffer to receive parts of the "Single Matrix"
        # Shape: (World_Size, *Shard_Shape)
        single_matrix_parts = torch.empty_like(U_packed)

        # Perform optimized All-to-All
        # This sends one large contiguous buffer instead of many small ones
        work = dist.all_to_all_single(single_matrix_parts, U_packed, group=process_group, async_op=True)
        yield
        work.wait()  # type: ignore[union-attr]
        del U_packed

        # Reconstruct the full matrix
        # single_matrix_parts has shape (World_Size, D0, D1...)
        if shard_dim == 0:
            # Optimization: If sharded on dim 0, we can simply flatten the batch dim
            # to reconstruct the full matrix. This is a Zero-Copy View.
            single_matrix = single_matrix_parts.flatten(0, 1)
        else:
            # General case (e.g., Col-wise sharding): We must concatenate along shard_dim.
            # This requires a memory copy.
            single_matrix = torch.cat(single_matrix_parts.unbind(0), dim=shard_dim)

        # 5. Perform Newton-Schulz Orthogonalization
        single_matrix = muon_update_newton_schulz(
            single_matrix,
            newton_schulz_func=newton_schulz_func,
            flatten=flatten,
            epsilon=epsilon,
            num_experts=num_experts,
        )
        del single_matrix_parts

        # Prepare to scatter results back
        if shard_dim == 0:
            # Optimization: View back to (World_Size, Shard_Size, ...)
            # This is a Zero-Copy View.
            single_matrix_shards_packed = single_matrix.view(world_size, -1, *single_matrix.shape[1:])
        else:
            # General case: Split back into chunks and stack them.
            # We use stack to ensure the output is contiguous (World_Size, ...) for NCCL
            single_matrix_shards_packed = torch.stack(single_matrix.chunk(world_size, dim=shard_dim))

        # Ensure contiguity is preserved (crucial for NCCL)
        if not single_matrix_shards_packed.is_contiguous():
            single_matrix_shards_packed = single_matrix_shards_packed.contiguous()

        # Allocate buffer for receiving updated gradients
        U_packed_back = torch.empty_like(single_matrix_shards_packed)

        # Perform optimized All-to-All (Scatter back)
        work = dist.all_to_all_single(U_packed_back, single_matrix_shards_packed, group=process_group, async_op=True)
        yield
        work.wait()  # type: ignore[union-attr]

        # Unpack back to list form for the post-processing function
        # unbind(0) is a view operation (slicing)
        return list(U_packed_back.unbind(0))

    else:
        # Uneven sharding path: use all-to-all with padding to handle uneven shards.
        # Each rank still only orthogonalizes one matrix (no redundant computation).

        # Calculate padded shard size (ceil division) so all ranks have same-sized tensors
        padded_shard_size = (global_shard_dim_size + world_size - 1) // world_size

        local_sizes = _shard_sizes(global_shard_dim_size, world_size)

        # Pad all local shards to the same size for uniform all-to-all
        U_padded = []
        for u in U:
            current_size = u.size(shard_dim)

            if current_size < padded_shard_size:
                pad_size = padded_shard_size - current_size
                pad_shape = list(u.shape)
                pad_shape[shard_dim] = pad_size
                padding = torch.zeros(pad_shape, dtype=u.dtype, device=u.device)
                u_padded = torch.cat([u, padding], dim=shard_dim)

            else:
                u_padded = u

            U_padded.append(u_padded)

        # Stack into single tensor: (world_size, padded_shard_size, ...)
        U_packed = torch.stack(U_padded)
        del U_padded
        single_matrix_parts = torch.empty_like(U_packed)

        # All-to-all: each rank sends its shard of each matrix, receives all shards of one matrix
        work = dist.all_to_all_single(single_matrix_parts, U_packed, group=process_group, async_op=True)
        yield
        work.wait()  # type: ignore[union-attr]
        del U_packed

        # Reconstruct the full matrix by unpadding and concatenating
        if shard_dim == 0:
            # Flatten then unpad: total padded size = world_size * padded_shard_size
            single_matrix = single_matrix_parts.flatten(0, 1).narrow(0, 0, global_shard_dim_size)

        else:
            # General case: unpad each shard then concatenate
            shards = []
            for r in range(world_size):
                true_size = local_sizes[r]

                if true_size > 0:
                    shards.append(single_matrix_parts[r].narrow(shard_dim, 0, true_size))

            single_matrix = torch.cat(shards, dim=shard_dim)

        # Orthogonalize
        single_matrix = muon_update_newton_schulz(
            single_matrix,
            newton_schulz_func=newton_schulz_func,
            flatten=flatten,
            epsilon=epsilon,
            num_experts=num_experts,
        )
        del single_matrix_parts

        # Split back into padded shards for all-to-all scatter
        if shard_dim == 0:
            # Pad back to world_size * padded_shard_size, then view
            pad_total = world_size * padded_shard_size - global_shard_dim_size

            if pad_total > 0:
                pad_shape = list(single_matrix.shape)
                pad_shape[0] = pad_total
                padding = torch.zeros(pad_shape, dtype=single_matrix.dtype, device=single_matrix.device)
                single_matrix_padded = torch.cat([single_matrix, padding], dim=0)

            else:
                single_matrix_padded = single_matrix

            single_matrix_shards_packed = single_matrix_padded.view(
                world_size, padded_shard_size, *single_matrix.shape[1:]
            )

        else:
            # General case: split and pad each shard
            shards_padded = []
            offset = 0

            for r in range(world_size):
                true_size = local_sizes[r]

                if true_size > 0:
                    shard = single_matrix.narrow(shard_dim, offset, true_size)
                    offset += true_size

                    # Pad to padded_shard_size if needed
                    if true_size < padded_shard_size:
                        pad_shape = list(shard.shape)
                        pad_shape[shard_dim] = padded_shard_size - true_size
                        padding = torch.zeros(pad_shape, dtype=shard.dtype, device=shard.device)
                        shard = torch.cat([shard, padding], dim=shard_dim)

                else:
                    # Create zero-padded shard
                    shape = list(single_matrix.shape)
                    shape[shard_dim] = padded_shard_size
                    shard = torch.zeros(shape, dtype=single_matrix.dtype, device=single_matrix.device)

                shards_padded.append(shard)

            single_matrix_shards_packed = torch.stack(shards_padded)

        if not single_matrix_shards_packed.is_contiguous():
            single_matrix_shards_packed = single_matrix_shards_packed.contiguous()

        U_packed_back = torch.empty_like(single_matrix_shards_packed)

        # All-to-all scatter back
        work = dist.all_to_all_single(U_packed_back, single_matrix_shards_packed, group=process_group, async_op=True)
        yield
        work.wait()  # type: ignore[union-attr]

        # Unpad and unpack to list form
        my_size = local_sizes[device_rank]
        U_result = []
        for i in range(world_size):
            shard = U_packed_back[i]

            if my_size > 0 and my_size < padded_shard_size:
                shard = shard.narrow(shard_dim, 0, my_size)

            elif my_size == 0:
                shape = list(shard.shape)
                shape[shard_dim] = 0
                shard = torch.empty(shape, dtype=shard.dtype, device=shard.device)

            U_result.append(shard)

        return U_result


def _ragged_all_to_all_orthogonalize(
    U: list[Tensor],
    shard_dim: int,
    global_shard_dim_size: int,
    process_group: ProcessGroup,
    newton_schulz_func: Callable,
    flatten: bool,
    epsilon: Tensor,
    num_experts: int,
) -> Generator[None, None, list[Tensor]]:
    # Remainder batch of R < world_size matrices. The split sizes route every rank's shards to
    # the R ranks that assemble a matrix, so — unlike the padded all-to-all — no zero shards are
    # exchanged and the remaining ranks neither hold a full matrix nor orthogonalize one. Every
    # rank still enters both collectives, the idle ones with empty buffers. Uneven sharding needs
    # no special case either: the split sizes carry each rank's true shard length.
    world_size = process_group.size()
    busy = process_group.rank() < len(U)
    shard_sizes = _shard_sizes(global_shard_dim_size, world_size)
    my_shard_size = shard_sizes[process_group.rank()]

    # all_to_all_single splits along dim 0, so the sharded dimension has to lead. FSDP shards
    # dim 0, which makes every movedim here a no-op view.
    send = torch.cat([u.movedim(shard_dim, 0) for u in U]).contiguous()
    tail_shape = send.shape[1:]
    send_splits = [my_shard_size] * len(U) + [0] * (world_size - len(U))
    recv_splits = shard_sizes if busy else [0] * world_size

    recv = torch.empty((global_shard_dim_size if busy else 0, *tail_shape), dtype=send.dtype, device=send.device)
    work = dist.all_to_all_single(recv, send, recv_splits, send_splits, group=process_group, async_op=True)
    yield
    work.wait()  # type: ignore[union-attr]

    if busy:
        # Shards arrive in rank order, which is exactly their order along the sharded dimension.
        single_matrix = muon_update_newton_schulz(
            recv.movedim(0, shard_dim).contiguous(),
            newton_schulz_func=newton_schulz_func,
            flatten=flatten,
            epsilon=epsilon,
            num_experts=num_experts,
        )
        send_back = single_matrix.movedim(shard_dim, 0).contiguous()
    else:
        send_back = recv

    # Mirror image of the forward exchange: what each rank received it now sends back.
    result = torch.empty_like(send)
    work = dist.all_to_all_single(result, send_back, send_splits, recv_splits, group=process_group, async_op=True)
    yield
    work.wait()  # type: ignore[union-attr]

    shards = result.view(len(U), my_shard_size, *tail_shape).unbind(0)
    return [shard.movedim(0, shard_dim) for shard in shards]


def _local_orthogonalize(
    U: list[Tensor],
    process_group: ProcessGroup | None,
    newton_schulz_func: Callable,
    flatten: bool,
    epsilon: Tensor,
    num_experts: int,
) -> Generator[None, None, list[Tensor]]:
    world_size = process_group.size() if process_group is not None else 1
    device_rank = process_group.rank() if process_group is not None else 0
    # Matrices are not sharded, so we can directly orthogonalize
    # Get a single matrix corresponding to this device
    single_matrix = U[device_rank]
    assert not isinstance(single_matrix, DTensor)

    single_matrix = muon_update_newton_schulz(
        single_matrix,
        newton_schulz_func=newton_schulz_func,
        flatten=flatten,
        epsilon=epsilon,
        num_experts=num_experts,
    )

    if process_group is not None and process_group.size() > 1:
        # Ensure input is contiguous
        input_tensor = single_matrix.contiguous()

        # Create output buffer
        gathered_U = torch.empty(
            (world_size,) + input_tensor.shape, dtype=input_tensor.dtype, device=input_tensor.device
        )

        # Use efficient all_gather
        work = dist.all_gather_into_tensor(gathered_U, input_tensor, group=process_group, async_op=True)
        yield
        work.wait()  # type: ignore[union-attr]

        # Unbind to list for compatibility
        return list(gathered_U.unbind(0))

    else:
        # Single GPU case, no need to gather
        assert world_size == 1
        return [single_matrix]


def adamw_update_foreach_async(
    X: list[Tensor],  # Model weights (modified in place)
    G: list[Tensor],  # Gradient
    M: list[Tensor],  # Momentum buffer (modified in place)
    V: list[Tensor],  # Variance buffer (modified in place)
    lr: Tensor,  # Learning rate (scalar tensor)
    beta1: Tensor,  # Beta 1 (scalar tensor)
    beta2: Tensor,  # Beta 2 (scalar tensor)
    weight_decay: Tensor,  # Weight decay (scalar tensor)
    step: int,
    epsilon: float,
    M_host: list[Tensor] | None = None,
    V_host: list[Tensor] | None = None,
) -> Generator[None, None, None]:
    """Async wrapper around foreach AdamW update."""
    adamw_update_foreach(X, G, M, V, lr, beta1, beta2, weight_decay, step, epsilon)
    if M_host is not None:
        for host, updated in zip(M_host, M):
            host.copy_(updated, non_blocking=True)
    if V_host is not None:
        for host, updated in zip(V_host, V):
            host.copy_(updated, non_blocking=True)
    yield


def adamw_update_serial_async(
    X: list[Tensor],  # Model weights (modified in place)
    G: list[Tensor],  # Gradient
    M: list[Tensor],  # Momentum buffer (modified in place)
    V: list[Tensor],  # Variance buffer (modified in place)
    lr: Tensor,  # Learning rate (scalar tensor)
    beta1: Tensor,  # Beta 1 (scalar tensor)
    beta2: Tensor,  # Beta 2 (scalar tensor)
    weight_decay: Tensor,  # Weight decay (scalar tensor)
    step: int,
    epsilon: float,
    M_host: list[Tensor] | None = None,
    V_host: list[Tensor] | None = None,
) -> Generator[None, None, None]:
    """Async wrapper around serial/chunked AdamW updates for oversized
    shards."""
    assert len(X) == len(G) == len(M) == len(V)
    for idx, (x, g, m, v) in enumerate(zip(X, G, M, V, strict=True)):
        _adamw_update_chunked(x, g, m, v, lr, beta1, beta2, weight_decay, step, epsilon)
        if M_host is not None:
            M_host[idx].copy_(m, non_blocking=True)
        if V_host is not None:
            V_host[idx].copy_(v, non_blocking=True)
    yield


def muon_update_pre_orthogonalize(
    G: list[Tensor],
    M: list[Tensor],
    momentum: Tensor,
    nesterov: bool,
) -> list[Tensor]:
    """Update momentum with gradient and compute the input to
    orthogonalization."""
    dtype = M[0].dtype
    G = [g.to(dtype=dtype) for g in G]

    # Update momentum with new gradient
    torch._foreach_mul_(M, momentum)
    torch._foreach_add_(M, G)

    U: Sequence[Tensor]
    if nesterov:
        U = torch._foreach_mul(M, momentum)
        torch._foreach_add_(U, G)
    else:
        U = M

    # Convert to bfloat16 before communication
    U = [u.to(dtype=torch.bfloat16) for u in U]

    return U


def muon_update_post_orthogonalize(
    X: list[Tensor],
    U: list[Tensor],
    base_lr: Tensor,
    adjusted_lr: Tensor,
    weight_decay: Tensor,
):
    """Apply weight decay and weight update after orthogonalization."""
    # Apply weight decay
    torch._foreach_mul_(X, 1 - base_lr * weight_decay)

    # Weight update
    torch._foreach_mul_(U, adjusted_lr)
    torch._foreach_sub_(X, U)


def muon_update_newton_schulz(
    X: Tensor,
    newton_schulz_func: Callable,
    flatten: bool,
    epsilon: Tensor,
    num_experts: int = 1,
) -> Tensor:
    """Reshape ``X`` to 2D/3D via :func:`_muon_matrix_shape` and call Newton-
    Schulz.

    The NS callback receives either one matrix ``[rows, cols]`` or a batch
    ``[batch, rows, cols]``, and must not reinterpret the tensor through
    ``num_experts``.
    """
    original_shape = X.shape
    matrix_shape = _muon_matrix_shape(
        tuple(X.shape),
        flatten=flatten,
        num_experts=num_experts,
    )
    matrices = X.reshape(matrix_shape)
    return newton_schulz_func(matrices, epsilon=epsilon).reshape(original_shape)


def _muonsplit_newton_schulz(
    X: Tensor,
    epsilon: float | Tensor,
    *,
    newton_schulz_func: Callable,
    split_sizes: tuple[int, ...],
    adjust_lr: Literal["rms_norm", "spectral_norm", "none"],
) -> Tensor:
    """Orthogonalize and scale unequal logical row blocks independently.

    Matches the NS callback contract used by :func:`muon_update_newton_schulz`:
    ``func(matrices, epsilon=...)`` with no ``num_experts`` argument. MuonSplit is
    only registered for regular 2D params (``num_experts == 1``) at ``Muon`` init.
    """
    if X.ndim != 2:
        raise ValueError(f"MuonSplit expects one 2D matrix, got shape={tuple(X.shape)}")

    logical_rows = sum(split_sizes)
    if logical_rows > X.size(-2):
        raise ValueError(f"MuonSplit sizes {split_sizes} exceed input shape {tuple(X.shape)}")

    chunks = X.narrow(-2, 0, logical_rows).split(split_sizes, dim=-2)
    chunks_by_size: dict[int, list[tuple[int, Tensor]]] = defaultdict(list)
    for index, (size, chunk) in enumerate(zip(split_sizes, chunks)):
        chunks_by_size[size].append((index, chunk))

    results: dict[int, Tensor] = {}
    for size, indexed_chunks in chunks_by_size.items():
        batch = torch.stack([chunk for _, chunk in indexed_chunks], dim=0)
        batch = newton_schulz_func(batch, epsilon=epsilon)
        lr_ratio = _get_muon_lr_ratio(size, X.size(-1), adjust_lr)
        if lr_ratio != 1.0:
            batch.mul_(lr_ratio)
        for (index, _), result in zip(indexed_chunks, batch.unbind(0)):
            results[index] = result

    output = torch.cat([results[index] for index in range(len(split_sizes))], dim=-2)
    if logical_rows < X.size(-2):
        padding = torch.zeros_like(X.narrow(-2, logical_rows, X.size(-2) - logical_rows))
        output = torch.cat([output, padding], dim=-2)
    return output


def zeropower_via_newtonschulz5(G: Tensor, epsilon: float = 1e-7):
    """Newton-Schulz iteration to approximate the orthogonalization of ``G``.

    Handles both a single matrix and a batch of matrices. For MoE / MuonSplit,
    each logical matrix is orthogonalized independently rather than treating a
    concatenated wide/tall tensor as one matrix. Layout is decided upstream by
    :func:`_muon_matrix_shape` (or an explicit 2D/3D caller); this function does
    not take ``num_experts`` and never reinterprets the leading dimension.

    Algorithm:
    1. Accept ``G`` as ``[rows, cols]`` (one matrix) or ``[batch, rows, cols]``
       (batch of independent matrices). 4D+ is not supported. A 2D input is
       temporarily viewed as ``[1, rows, cols]`` inside this function only, so
       the batched kernel path is shared by both ranks; the returned tensor
       matches the input rank.
    2. Optionally transpose each matrix when ``rows > cols`` for cheaper Gram
       products, then normalize so each matrix has spectral norm at most 1.
    3. Run the fixed 5-step Newton-Schulz polynomial with batched matmul ``@``,
       which applies independently on each batch element.
    4. Undo the optional transpose and return a tensor with the same shape as
       ``G``.

    Equivalence:
    - 2D input: NS on that one matrix.
    - 3D input ``[B, M, N]``: equivalent to stacking ``B`` independent 2D NS
      results; each slice has its own spectral-norm scaling.

    Args:
        G: Tensor of shape ``[rows, cols]`` or ``[batch, rows, cols]``.
        epsilon: Small value to avoid division by zero.
    """
    # Newton-Schulz constants - fixed coefficients for 5th order iteration
    ns_consts = [
        (4.0848, -6.8946, 2.9270),
        (3.9505, -6.3029, 2.6377),
        (3.7418, -5.5913, 2.3037),
        (2.8769, -3.1427, 1.2046),
        (2.8366, -3.0525, 1.2012),
    ]

    squeeze_batch = False
    if G.ndim == 2:
        G = G.unsqueeze(0)
        squeeze_batch = True

    X = G.to(dtype=torch.bfloat16)

    # Transpose if needed (when rows > cols) for numerical stability in NS iteration
    # This ensures X @ X.mT produces a smaller square matrix
    need_transpose = X.size(-2) > X.size(-1)
    if need_transpose:
        X = X.mT

    # Ensure spectral norm is at most 1 for each matrix independently
    X = X / (X.norm(dim=(-2, -1), keepdim=True) + epsilon)

    # Newton-Schulz iteration over independent batch matrices via `@`. Every product and sum here
    # is the one of ``B = b * A + c * (A @ A)`` and ``X = a * X + B @ X``, rounded once as before;
    # they are written into the buffers that are not read again (``A``, ``A @ A`` and the old ``X``),
    # which halves what the iteration needs on top of its input: for a batch of 48 expert matrices of
    # 4608 x 5120 in bfloat16, 6 GiB instead of 12.
    for a, b, c in ns_consts:
        A = X @ X.mT
        A2 = A @ A
        A *= b
        A2 *= c
        A += A2
        del A2
        A2 = A @ X
        del A
        X *= a
        X += A2
        del A2

    if need_transpose:
        X = X.mT
    if squeeze_batch:
        X = X.squeeze(0)
    return X
