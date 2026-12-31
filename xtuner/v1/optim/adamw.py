from collections.abc import Iterator, Sequence
from contextlib import nullcontext

import torch
from torch.distributed.tensor import DTensor
from torch.optim.adam import adam as torch_adam

from xtuner.v1.utils import dtensor as _dtensor_utils
from xtuner.v1.utils.dtensor import SAFE_FOREACH_NUMEL, needs_chunked_foreach

from .optimizer import Optimizer


_DEFAULT_SAFE_FOREACH_NUMEL: int = SAFE_FOREACH_NUMEL


def _safe_foreach_numel() -> int:
    if SAFE_FOREACH_NUMEL != _DEFAULT_SAFE_FOREACH_NUMEL:
        return SAFE_FOREACH_NUMEL
    return _dtensor_utils.SAFE_FOREACH_NUMEL


def _to_local_tensor(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.to_local() if isinstance(tensor, DTensor) else tensor


def _iter_strided_chunks(tensors: Sequence[torch.Tensor], limit: int) -> Iterator[tuple[torch.Tensor, ...]]:
    first = tensors[0]
    if first.numel() <= limit or first.ndim == 0:
        yield tuple(tensors)
        return
    dim = max(range(first.ndim), key=first.size)
    dim_size = first.size(dim)
    if dim_size <= 1:
        yield tuple(tensors)
        return
    half = (dim_size + 1) // 2
    splits = [t.split(half, dim=dim) for t in tensors]
    for sub in zip(*splits):
        yield from _iter_strided_chunks(sub, limit)


def _iter_aligned_chunks(tensors: Sequence[torch.Tensor], limit: int) -> Iterator[tuple[torch.Tensor, ...]]:
    """Yield in-place view tuples whose element count is bounded by
    ``limit``."""
    numel = tensors[0].numel()
    if numel <= limit:
        yield tuple(tensors)
        return
    if all(t.is_contiguous() for t in tensors):
        flats = [t.view(-1) for t in tensors]
        for start in range(0, numel, limit):
            size = min(limit, numel - start)
            yield tuple(f.narrow(0, start, size) for f in flats)
        return
    yield from _iter_strided_chunks(tensors, limit)


class AdamW(torch.optim.AdamW, Optimizer):
    """AdamW with the shared state-device interface and ``SAFE_FOREACH_NUMEL``
    chunking.

    Training, constructor arguments, and checkpoint schema match ``torch.optim.AdamW``. When any
    parameter group's local shard elements exceed ``SAFE_FOREACH_NUMEL`` (avoiding 32-bit CUDA
    ``_foreach`` index overflow on giant tables), updates fall back to element-bounded batches and
    chunked local views with bitwise-identical step semantics.
    """

    def step(self, closure=None):
        limit = _safe_foreach_numel()
        if not any(
            needs_chunked_foreach([p for p in group["params"] if p.grad is not None], limit=limit)
            for group in self.param_groups
        ):
            return super().step(closure)

        self._cuda_graph_capture_health_check()
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            ctx = nullcontext() if group["differentiable"] else torch.no_grad()
            with ctx:
                params_with_grad: list[torch.Tensor] = []
                grads: list[torch.Tensor] = []
                exp_avgs: list[torch.Tensor] = []
                exp_avg_sqs: list[torch.Tensor] = []
                max_exp_avg_sqs: list[torch.Tensor] = []
                state_steps: list[torch.Tensor] = []
                amsgrad = bool(group["amsgrad"])
                beta1, beta2 = group["betas"]
                has_complex = self._init_group(
                    group,
                    params_with_grad,
                    grads,
                    exp_avgs,
                    exp_avg_sqs,
                    max_exp_avg_sqs,
                    state_steps,
                )
                if not params_with_grad:
                    continue

                adam_kwargs = dict(
                    amsgrad=amsgrad,
                    has_complex=has_complex,
                    beta1=beta1,
                    beta2=beta2,
                    lr=group["lr"],
                    weight_decay=group["weight_decay"],
                    eps=group["eps"],
                    maximize=group["maximize"],
                    foreach=group["foreach"],
                    capturable=group["capturable"],
                    differentiable=group["differentiable"],
                    fused=group["fused"],
                    grad_scale=getattr(self, "grad_scale", None),
                    found_inf=getattr(self, "found_inf", None),
                    decoupled_weight_decay=group.get("decoupled_weight_decay", True),
                )
                if not needs_chunked_foreach(params_with_grad, limit=limit):
                    torch_adam(
                        params_with_grad,
                        grads,
                        exp_avgs,
                        exp_avg_sqs,
                        max_exp_avg_sqs,
                        state_steps,
                        **adam_kwargs,
                    )
                    continue

                batch_idx: list[int] = []
                batch_numel = 0

                def _flush_batch() -> None:
                    nonlocal batch_numel
                    if not batch_idx:
                        return
                    torch_adam(
                        [params_with_grad[j] for j in batch_idx],
                        [grads[j] for j in batch_idx],
                        [exp_avgs[j] for j in batch_idx],
                        [exp_avg_sqs[j] for j in batch_idx],
                        [max_exp_avg_sqs[j] for j in batch_idx] if amsgrad else [],
                        [state_steps[j] for j in batch_idx],
                        **adam_kwargs,
                    )
                    batch_idx.clear()
                    batch_numel = 0

                for i, param in enumerate(params_with_grad):
                    local_numel = _to_local_tensor(param).numel()
                    if local_numel <= limit:
                        if batch_numel > 0 and batch_numel + local_numel > limit:
                            _flush_batch()
                        batch_idx.append(i)
                        batch_numel += local_numel
                        continue

                    _flush_batch()
                    local_p = _to_local_tensor(param)
                    local_g = _to_local_tensor(grads[i])
                    local_m = _to_local_tensor(exp_avgs[i])
                    local_v = _to_local_tensor(exp_avg_sqs[i])
                    chunk_inputs: tuple[torch.Tensor, ...] = (
                        (local_p, local_g, local_m, local_v, _to_local_tensor(max_exp_avg_sqs[i]))
                        if amsgrad
                        else (local_p, local_g, local_m, local_v)
                    )
                    step_tensor = state_steps[i]
                    # Snapshot step before chunking: torch_adam increments step in-place on every call.
                    step_before = step_tensor.clone()
                    for chunk in _iter_aligned_chunks(chunk_inputs, limit):
                        chunk_kwargs = adam_kwargs
                        if adam_kwargs["fused"] and not all(t.is_contiguous() for t in chunk):
                            chunk_kwargs = {**adam_kwargs, "fused": False}
                        torch_adam(
                            [chunk[0]],
                            [chunk[1]],
                            [chunk[2]],
                            [chunk[3]],
                            [chunk[4]] if amsgrad else [],
                            [step_before.clone()],
                            **chunk_kwargs,
                        )
                    step_tensor.add_(1)

                _flush_batch()

        return loss
