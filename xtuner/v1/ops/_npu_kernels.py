"""Direct-launch helpers shared by NPU Triton kernels."""

from typing import Any

import torch


# Compiled-kernel direct-launch cache. The Triton JIT run path costs ~55us of host time per call on this stack
# (argument binding, specialization hashing, backend lookup). Once a kernel is compiled for a specialization,
# re-launching it through ``CompiledKernel.__getitem__``'s runner costs ~30us and is bitwise identical (same
# binary, same arguments). The key mirrors the JIT's specialization surface (int ==1/%16 divisibility, i32/i64
# value-range width, pointer 16B alignment, dtype, device) so a cache hit always replays the exact binary the
# JIT path would have chosen; any other shape falls through to the JIT path, compiles, and joins the cache.
_DIRECT_LAUNCH_CACHE: dict[tuple, Any] = {}


def _fused_device_ok(t: torch.Tensor) -> bool:
    """Return whether an operand resides on an NPU device.

    Per-tensor device gating keeps CPU-resident tensors on an NPU host from reaching the Triton NPU backend
    with a host pointer.

    Args:
        t (torch.Tensor): Candidate operand.

    Returns:
        bool: Whether ``t`` lives on an NPU device.
    """
    return t.device.type == "npu"


def _int_spec(v: int) -> tuple[bool, bool, bool]:
    return (v == 1, v % 16 == 0, -(2**31) <= v <= 2**31 - 1)


def _direct_launch(jit_fn: Any, tag: str, nprogs: int, *args: Any, **constexprs: Any) -> None:
    """Launch a compiled Triton kernel through the specialization cache.

    Triton picks the launch device from ``torch.npu.current_device()`` rather than the operands. Pin each launch
    to the first operand's device so kernel execution follows tensor device semantics even before distributed
    process initialization pins the local rank.

    Args:
        jit_fn (Any): Triton JIT function.
        tag (str): Cache namespace for the kernel.
        nprogs (int): Number of programs in the launch grid.
        *args (Any): Kernel arguments.
        **constexprs (Any): Kernel constexpr arguments.
    """
    key_parts: list[Any] = [tag, nprogs]
    for a in args:
        if isinstance(a, torch.Tensor):
            key_parts.extend((a.device.index, a.dtype, a.data_ptr() % 16 == 0))
        else:
            key_parts.extend(_int_spec(a))
    key_parts.extend(sorted(constexprs.items()))
    runner = _DIRECT_LAUNCH_CACHE.get(tuple(key_parts))
    dev = next(a.device for a in args if isinstance(a, torch.Tensor))
    with torch.npu.device(dev):  # type: ignore[attr-defined]
        if runner is None:
            compiled = jit_fn[(nprogs,)](*args, **constexprs)
            _DIRECT_LAUNCH_CACHE[tuple(key_parts)] = compiled[(nprogs, 1, 1)]
            return
        runner(*args)
