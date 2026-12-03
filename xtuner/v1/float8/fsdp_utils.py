import math
import os
from typing import Any, Dict, List, Optional, Tuple, cast

import torch
import torch.nn as nn
import torch.utils._pytree as pytree
from torch._prims_common import suggest_memory_format
from torch.distributed._functional_collectives import AsyncCollectiveTensor, all_reduce
from torch.distributed._tensor import DTensor
from torch.distributed.device_mesh import DeviceMesh

from xtuner.v1.float8.float8_tensor import Float8Tensor, ScalingGranularity
from xtuner.v1.float8.float8_utils import (
    EPS,
    to_fp8_saturated,
)
from xtuner.v1.utils import get_device, get_logger, get_torch_device_module, maybe_compile


logger = get_logger()
DEVICE = get_device()
DEVICE_MODULE = get_torch_device_module()

_RL_FP8_QUANTIZE_IN_BF16_ENV = "XTUNER_RL_FP8_QUANTIZE_IN_BF16"

# `precompute_tilewise_float8_scale_for_fsdp` stacks all same-shape weights into a
# single tensor to compute their per-block scales in one shot. The stack peak memory
# grows linearly with the total size of the shape group and can OOM on large MoE
# models (e.g. a 10 GiB spike for 35B-A3B). Scales of each weight only depend on its
# own elements (amax is reduced within each 128x128 block and across `reduce_mesh`,
# never across the stacked dim), so processing the group in chunks bounded by this
# byte budget yields bitwise-identical results with a bounded peak. Passing
# `max_stack_bytes=None` disables chunking and stacks each shape group in one shot.
_PRECOMPUTE_SCALE_STACK_BYTES = 1 << 30  # 1 GiB


def _rl_bf16_roundtrip(stack: torch.Tensor) -> torch.Tensor:
    # 因为当前RL用bf16参数传输到推理引擎,这里为了训推一致做类似处理
    return stack.bfloat16().float()


def _rl_bf16_roundtrip_peak_bytes(dtype: torch.dtype) -> int:
    # 与 _rl_bf16_roundtrip 同改:赋值完成前原 stack、bf16 副本、fp32 副本三者同时存活;
    # 源已是 bf16 时 .bfloat16() 返回自身,不产生副本
    return dtype.itemsize + (0 if dtype == torch.bfloat16 else 2) + 4


def _stack_and_precompute_tilewise_scales(
    weights: List["WeightWithDynamicTilewiseFloat8CastTensor"],
    local_shape: Tuple[int, int],
    reduce_mesh: Optional[DeviceMesh],
    reduce_mesh_devided_64: Optional[DeviceMesh],
    rl_bf16: bool,
) -> None:
    # 供整组(不分 chunk)与逐 chunk 两条路径复用:stack -> 按需 roundtrip -> kernel 算 scale -> 写回
    dim = local_shape[0]
    weights_stack = torch.stack(weights, dim=0)  # type: ignore
    if rl_bf16:
        weights_stack = _rl_bf16_roundtrip(weights_stack)
    if dim >= 128 and dim % 128 == 64:
        assert reduce_mesh_devided_64 is not None, (
            f"reduce_mesh_devided_64 should not be None for local_shape {local_shape}."
        )
        w_scales = tensor_to_per_block_fp8_devided_64_scales(weights_stack, reduce_mesh_devided_64)  # type: ignore
    else:
        w_scales = tensor_to_per_block_fp8_scales(weights_stack, reduce_mesh)  # type: ignore

    for i, w in enumerate(weights):
        # torch compile 在处理 storage_offset 不是 0 的 tensor 的时候可能会出现结果错误的问题
        # 参考 https://github.com/pytorch/pytorch/issues/155690
        # 虽然 clone 操作会带来一些额外耗时（几毫秒不等），但可以保证后续结果的正确性
        w._precomputed_scale = w_scales[i].clone()


def tensor_to_per_block_fp8_devided_64_scales(
    tensor: "WeightWithDynamicTilewiseFloat8CastTensor",
    reduce_mesh_devided_64: Optional[DeviceMesh] = None,
    float8_dtype: torch.dtype = torch.float8_e4m3fn,
    block_size=128,
):
    nw, dout, din = tensor.shape
    assert dout % block_size == 64, f"tensor.shape = {tensor.shape}"
    dout_0 = dout // block_size * block_size
    # dout_1 = 64
    if reduce_mesh_devided_64 is None:
        rank = 0
    else:
        rank = reduce_mesh_devided_64.get_local_rank()
    if rank % 2 == 0:
        w0 = tensor[:, :dout_0]
        w1 = tensor[:, dout_0:]
    else:
        w0 = tensor[:, 64:]
        w1 = tensor[:, :64]
    w0 = (
        w0.view(nw, dout_0 // block_size, block_size, din // block_size, block_size)
        .transpose(2, 3)
        .reshape(-1, block_size * block_size)
    )
    w1 = w1.view(nw, 64, din // block_size, block_size).transpose(1, 2).reshape(nw * din // block_size, -1)
    # torch.compile and eager show different numerics for 1.0 / float32,
    # upcast to float64 to ensure same numeric between compile and eager
    w0_amax = w0.abs().amax(-1, True).to(torch.float64)
    w1_amax = w1.abs().amax(-1, True)
    if reduce_mesh_devided_64 is not None:
        w1_amax = all_reduce(w1_amax, "MAX", reduce_mesh_devided_64)
        if isinstance(w1_amax, AsyncCollectiveTensor):
            w1_amax = w1_amax.wait()
    w1_amax = w1_amax.to(torch.float64)
    w0_scales = torch.clamp(w0_amax, min=EPS) / torch.finfo(float8_dtype).max
    w1_scales = torch.clamp(w1_amax, min=EPS) / torch.finfo(float8_dtype).max
    w0_scales = w0_scales.to(torch.float32)
    w1_scales = w1_scales.to(torch.float32)
    w0_scales = w0_scales.view(nw, dout_0 // block_size, din // block_size).contiguous()
    w1_scales = w1_scales.view(nw, 1, din // block_size).contiguous()

    if rank % 2 == 0:
        w_scales = torch.cat([w0_scales, w1_scales], dim=1)
    else:
        w_scales = torch.cat([w1_scales, w0_scales], dim=1)
    return w_scales


@maybe_compile
def tensor_to_per_block_fp8_scales(
    tensor: "WeightWithDynamicTilewiseFloat8CastTensor",
    reduce_mesh: Optional[DeviceMesh] = None,
    float8_dtype: torch.dtype = torch.float8_e4m3fn,
    block_size=128,
):
    nw, dout, din = tensor.shape
    if dout >= block_size:
        assert dout % block_size == 0, (
            f"dout = {dout}, block_size = {block_size}. \n"
            f"1. dout % 128 == 64, we need to use precompute_tilewise_devided_64, \n"
            f"2. dout % 128 equals to other number, something is wrong and contact us."
        )
        assert reduce_mesh is None, (
            f"We do not need reduce max for dout >= block_size ({block_size}), but got reduce_mesh = {reduce_mesh}"
        )
        w = (
            tensor.view(nw, dout // block_size, block_size, din // block_size, block_size)
            .transpose(2, 3)
            .reshape(-1, block_size * block_size)
        )
        w_amax = w.abs().amax(-1, True)
    else:
        assert reduce_mesh is not None, (
            f"We need to do reduce max for dout < block_size ({block_size}), but got reduce_mesh = {reduce_mesh}"
        )
        w = tensor.view(nw, dout, din // block_size, block_size).transpose(1, 2).reshape(-1, dout * block_size)
        w_amax = w.abs().amax(-1, True)
        w_amax = all_reduce(w_amax, "MAX", reduce_mesh)
        if isinstance(w_amax, AsyncCollectiveTensor):
            w_amax = w_amax.wait()
    # torch.compile and eager show different numerics for 1.0 / float32,
    # upcast to float64 to ensure same numeric between compile and eager
    w_amax = w_amax.to(torch.float64)
    w_scales = torch.clamp(w_amax, min=EPS) / torch.finfo(float8_dtype).max
    w_scales = w_scales.to(torch.float32)

    if dout >= block_size:
        w_scales = w_scales.view(nw, dout // block_size, din // block_size).contiguous()
    else:
        w_scales = w_scales.view(nw, 1, din // block_size).contiguous()
    return w_scales


@torch.no_grad()
def precompute_tilewise_float8_scale_for_fsdp(
    module: nn.Module,
    reduce_mesh_mapping: Dict[Tuple[int, int], DeviceMesh],  # absmax need to be reduced in this group
    reduce_mesh_devided_64: Optional[DeviceMesh] = None,  # All params share the same reduce mesh
    max_stack_bytes: Optional[int] = _PRECOMPUTE_SCALE_STACK_BYTES,
) -> None:
    from xtuner.v1.float8 import TileWiseFloat8GroupedLinear, TileWiseFloat8Linear

    weights: List[WeightWithDynamicTilewiseFloat8CastTensor] = []
    for m in module.modules():
        if (
            isinstance(m, (TileWiseFloat8Linear, TileWiseFloat8GroupedLinear))
            and isinstance(m.weight, DTensor)
            and isinstance(m.weight._local_tensor, WeightWithDynamicTilewiseFloat8CastTensor)
        ):
            m.weight._local_tensor._precomputed_scale = None  # reset old scale
            m.weight._local_tensor._precomputed_w = None  # reset old fp8 weight
            weights.append(m.weight._local_tensor)

    if not weights:
        return

    shape_grouped_weights: Dict[Tuple[int, int], List[WeightWithDynamicTilewiseFloat8CastTensor]] = {}
    for weight in weights:
        # 不同 rank 的 local Tensor shape 是一样的，因为做过 pad
        shape: Tuple[int, int] = cast(Tuple[int, int], tuple(weight.shape))
        if shape in shape_grouped_weights:
            shape_grouped_weights[shape].append(weight)
        else:
            shape_grouped_weights[shape] = [weight]

    rl_bf16 = os.environ.get(_RL_FP8_QUANTIZE_IN_BF16_ENV, "0") == "1"
    for local_shape, weights_same_shape in shape_grouped_weights.items():
        # ori_shape = weights_same_shape[0]._ori_shape
        dim = local_shape[0]
        reduce_mesh = reduce_mesh_mapping.get(local_shape, None)
        if dim >= 128:
            assert dim % 128 in (0, 64), (
                f"Currently only dout % 128 == 0 or dout % 128 == 64 is supported. Local shape: {local_shape}, shard shape: {weights_same_shape[0].shape}"
            )
            assert reduce_mesh is None, f"local_shape {local_shape}, dim0 {dim}"
        else:
            assert reduce_mesh is not None, f"local_shape {local_shape}, dim0 {dim}"
            assert reduce_mesh.ndim == 1, (
                f"Currently only reduce_mesh.ndim should equal to 1, got reduce_mesh.ndim = {reduce_mesh.ndim} for local_shape {local_shape}"
            )
        if max_stack_bytes is None:
            # 不分 chunk:整组一次 stack,与未引入 chunk 前的原实现一致
            _stack_and_precompute_tilewise_scales(
                weights_same_shape, local_shape, reduce_mesh, reduce_mesh_devided_64, rl_bf16
            )
            continue
        # Chunk the stack so its peak memory stays within the budget. The weights are
        # traversed in a deterministic order and padded to identical shapes on every
        # rank, so all ranks derive the same chunk boundaries; chunking only adds
        # extra `reduce_mesh` collectives (one per chunk) without changing results.
        # 按每元素瞬态峰值估计 chunk 预算:不开 env 时就是 stack 本身;开 env 时还要
        # 计入 bf16 roundtrip 期间共存的副本(见 _rl_bf16_roundtrip_peak_bytes)。
        elem_bytes = weights_same_shape[0].element_size()
        peak_bytes_per_elem = _rl_bf16_roundtrip_peak_bytes(weights_same_shape[0].dtype) if rl_bf16 else elem_bytes
        bytes_per_weight = weights_same_shape[0].numel() * peak_bytes_per_elem
        chunk_size = max(1, max_stack_bytes // bytes_per_weight)
        for chunk_start in range(0, len(weights_same_shape), chunk_size):
            _stack_and_precompute_tilewise_scales(
                weights_same_shape[chunk_start : chunk_start + chunk_size],
                local_shape,
                reduce_mesh,
                reduce_mesh_devided_64,
                rl_bf16,
            )


# FSDP pads its local tensor on dim-0. The subclass should be preserved such
# that the padded local tensor (and any transformations like copying to GPU)
# is of the subclass as well.
_ops_to_preserve_subclass = {
    torch.ops.aten.empty_like.default,
    torch.ops.aten.new_zeros.default,
    torch.ops.aten.slice.Tensor,
    torch.ops.aten.copy_.default,
    torch.ops.aten.view.default,
    torch.ops.aten.as_strided.default,
    torch.ops.aten._to_copy.default,
    torch.ops.aten._pin_memory.default,
    torch.ops.aten.split.Tensor,
    torch.ops.aten.clone.default,
}


@maybe_compile
def cast_to_per_block_fp8_with_scales(
    tensor: torch.Tensor, scales: torch.Tensor, block_size=128, float8_dtype=torch.float8_e4m3fn
):
    dout, din = tensor.shape

    if dout < block_size:
        tensor = tensor.view(dout, din // block_size, block_size).transpose(0, 1).reshape(din // block_size, -1)
    else:
        tensor = (
            tensor.view(dout // block_size, block_size, din // block_size, block_size)
            .transpose(1, 2)
            .reshape(-1, block_size * block_size)
        )
    scales = scales.view(-1, 1)

    # cast to fp8
    tensor_scaled = tensor.to(torch.float32) / scales
    tensor_bits_fp8 = to_fp8_saturated(tensor_scaled, float8_dtype)

    if dout < block_size:
        tensor_bits_fp8 = tensor_bits_fp8.view(din // block_size, dout, block_size).transpose(0, 1).reshape(dout, din)
    else:
        tensor_bits_fp8 = (
            tensor_bits_fp8.view(dout // block_size, din // block_size, block_size, block_size)
            .transpose(1, 2)
            .reshape(dout, din)
        )
    return tensor_bits_fp8


def cast_to_per_block_fp8_devided_64_with_scales(
    tensor: torch.Tensor,
    scales: torch.Tensor,
    fsdp_mesh: DeviceMesh,
    block_size: int = 128,
    float8_dtype: torch.dtype = torch.float8_e4m3fn,
):
    dout, din = tensor.shape
    assert dout % block_size == 64
    dout_0 = dout // block_size * block_size
    # dout_1 = 64
    rank = fsdp_mesh.get_local_rank()

    if rank % 2 == 0:
        # 最后的 64 个 dim 属于一个 block
        tensor0 = tensor[:dout_0]
        tensor1 = tensor[dout_0:]
    else:
        # 前 64 个 dim 属于一个 block
        tensor0 = tensor[64:]
        tensor1 = tensor[:64]
    tensor0 = (
        tensor0.view(dout_0 // block_size, block_size, din // block_size, block_size)
        .transpose(1, 2)
        .reshape(-1, block_size * block_size)
    )
    tensor1 = tensor1.view(64, din // block_size, block_size).transpose(0, 1).reshape(din // block_size, -1)

    if rank % 2 == 0:
        tensor0_scales = scales[:-1]
        tensor1_scales = scales[-1:]
    else:
        tensor0_scales = scales[1:]
        tensor1_scales = scales[:1]
    tensor0_scales = tensor0_scales.view(-1, 1)
    tensor1_scales = tensor1_scales.view(-1, 1)

    # cast to fp8
    tensor0_scaled = tensor0.to(torch.float32) / tensor0_scales
    tensor1_scaled = tensor1.to(torch.float32) / tensor1_scales
    tensor0_bits_fp8 = to_fp8_saturated(tensor0_scaled, float8_dtype)
    tensor1_bits_fp8 = to_fp8_saturated(tensor1_scaled, float8_dtype)

    tensor0_bits_fp8 = (
        tensor0_bits_fp8.view(dout_0 // block_size, din // block_size, block_size, block_size)
        .transpose(1, 2)
        .reshape(dout_0, din)
    )
    tensor1_bits_fp8 = tensor1_bits_fp8.view(din // block_size, 64, block_size).transpose(0, 1).reshape(64, din)

    if rank % 2 == 0:
        tensor_bits_fp8 = torch.cat([tensor0_bits_fp8, tensor1_bits_fp8], dim=0)
    else:
        tensor_bits_fp8 = torch.cat([tensor1_bits_fp8, tensor0_bits_fp8], dim=0)

    return tensor_bits_fp8


def _maybe_to_copy_like(src: Optional[torch.Tensor], ref: torch.Tensor) -> Optional[torch.Tensor]:
    """Move cached metadata tensor (`src`) to match `ref`'s device (and dtype
    when needed).

    This is used only for value-preserving ops (e.g., `.to()/.cpu()/.cuda()`), so the cache remains valid but must
    follow the underlying storage move.
    """
    if src is None:
        return None
    if src.device == ref.device:
        return src
    # Use aten._to_copy to mimic Tensor.to/cpu/cuda semantics and avoid autograd tracking.
    return torch.ops.aten._to_copy.default(
        src,
        device=ref.device,
        dtype=src.dtype,
        layout=src.layout,
        pin_memory=False,
        non_blocking=False,
        memory_format=torch.preserve_format,
    )


class WeightWithDynamicTilewiseFloat8CastTensor(torch.Tensor):
    def __new__(
        cls,
        tensor: torch.Tensor,
        dtype: torch.dtype,
        ori_shape: Tuple[int, int],
        precomputed_scale: Optional[torch.Tensor] = None,
        precomputed_w: Optional[torch.Tensor] = None,
    ):
        return torch.Tensor._make_wrapper_subclass(  # type: ignore
            cls,
            tensor.size(),
            strides=tensor.stride(),
            storage_offset=tensor.storage_offset(),
            memory_format=suggest_memory_format(tensor),
            dtype=tensor.dtype,
            layout=tensor.layout,
            device=tensor.device,
            pin_memory=tensor.is_pinned(),
            requires_grad=tensor.requires_grad,
        )

    def __init__(
        self,
        tensor: torch.Tensor,
        dtype: torch.dtype,
        ori_shape: Tuple[int, int],
        precomputed_scale: Optional[torch.Tensor] = None,
        precomputed_w: Optional[torch.Tensor] = None,
    ):
        self._tensor = tensor
        self._dtype = dtype
        # Useful for load and save
        self._ori_shape = ori_shape
        # for dynamic scaling
        # `precompute_float8_dynamic_scale_for_fsdp` calculates scales
        # for all float8 parameters after optimizer step
        self._precomputed_scale = precomputed_scale
        self._precomputed_w = precomputed_w

    @classmethod
    def __torch_dispatch__(cls, func, types, args, kwargs=None):
        if func == torch.ops.aten.detach.default:
            return WeightWithDynamicTilewiseFloat8CastTensor(
                args[0]._tensor,
                args[0]._dtype,
                args[0]._ori_shape,
                args[0]._precomputed_scale,
                args[0]._precomputed_w,
            )
        dtype: Optional[torch.dtype] = None  # type: ignore
        ori_shape: Optional[tuple[int, int]] = None  # type: ignore
        precomputed_scale: Optional[torch.Tensor] = None
        precomputed_w: Optional[torch.Tensor] = None

        def unwrap(t):
            nonlocal dtype, ori_shape, precomputed_scale, precomputed_w
            if dtype is None:
                dtype = t._dtype
            else:
                assert t._dtype == dtype
            ori_shape = t._ori_shape

            # When a preserved op involves multiple wrapper inputs,
            # assert that their cached metadata is either all None or identical/equal;
            # otherwise the output cache would be ambiguous/incorrect.
            if precomputed_scale is None:
                precomputed_scale = t._precomputed_scale
            else:
                assert (
                    (precomputed_scale is None and t._precomputed_scale is None)
                    or (precomputed_scale is t._precomputed_scale)
                    or (
                        precomputed_scale is not None
                        and t._precomputed_scale is not None
                        and torch.equal(precomputed_scale, t._precomputed_scale)
                    )
                )

            if precomputed_w is None:
                precomputed_w = t._precomputed_w
            else:
                assert (
                    (precomputed_w is None and t._precomputed_w is None)
                    or (precomputed_w is t._precomputed_w)
                    or (
                        precomputed_w is not None
                        and t._precomputed_w is not None
                        and torch.equal(precomputed_w, t._precomputed_w)
                    )
                )

            return t._tensor

        args, kwargs = pytree.tree_map_only(WeightWithDynamicTilewiseFloat8CastTensor, unwrap, (args, kwargs or {}))
        out = func(*args, **kwargs)

        # Do not preserve precomputed metadata for arbitrary arithmetic/transform ops
        # (e.g., add with a regular Tensor), because the underlying values change
        # and the cached scale becomes stale; in those cases we return a plain Tensor (no subclass),
        # which naturally drops the cache.
        if func not in _ops_to_preserve_subclass:
            return out

        def rewrap(x: torch.Tensor) -> "WeightWithDynamicTilewiseFloat8CastTensor":
            # Keep cache valid by moving it together with the underlying value-preserving op output.
            moved_scale = _maybe_to_copy_like(precomputed_scale, x)
            moved_w = _maybe_to_copy_like(precomputed_w, x)
            return WeightWithDynamicTilewiseFloat8CastTensor(
                x,
                cast(torch.dtype, dtype),
                cast(tuple[int, int], ori_shape),
                moved_scale,
                moved_w,
            )

        # Preserve _precomputed_scale / _precomputed_w only for ops in _ops_to_preserve_subclass
        # (e.g., .cpu()/.cuda()/.to() -> aten._to_copy), because these ops do not change
        # tensor values and thus should not invalidate precomputed metadata.
        return pytree.tree_map_only(torch.Tensor, rewrap, out)

    def __tensor_flatten__(self):
        tensors = ["_tensor"]
        if self._precomputed_scale is not None:
            tensors.append("_precomputed_scale")
        if self._precomputed_w is not None:
            tensors.append("_precomputed_w")
        return tensors, {
            "dtype": self._dtype,
            "ori_shape": self._ori_shape,
        }

    @staticmethod
    def __tensor_unflatten__(inner_tensors, flatten_spec, outer_size, outer_stride):
        return WeightWithDynamicTilewiseFloat8CastTensor(
            inner_tensors["_tensor"],
            flatten_spec["dtype"],
            flatten_spec["ori_shape"],
            getattr(inner_tensors, "_precomputed_scale", None),
            getattr(inner_tensors, "_precomputed_w", None),
        )

    def __repr__(self):
        return f"WeightWithDynamicTilewiseFloat8CastTensor(\n\ttensor={self._tensor}, \n\tdtype={self._dtype}, \n\tori_shape={self._ori_shape})"

    def fsdp_pre_all_gather(self, mesh):
        if self._precomputed_w is not None:
            if mesh.size() == 1:
                # FSDP2 bypasses the collective when shard mesh size is 1 and only
                # copies all_gather_inputs[0] into all_gather_outputs. Keep scale in
                # metadata so post_all_gather can recover the full Float8Tensor.
                return (self._precomputed_w,), (self._precomputed_scale,)
            return (self._precomputed_w, self._precomputed_scale), None
        assert self._precomputed_scale is not None
        quant_source = self._tensor
        if os.environ.get(_RL_FP8_QUANTIZE_IN_BF16_ENV, "0") == "1":
            quant_source = _rl_bf16_roundtrip(quant_source)
        if self._tensor.shape[0] >= 128 and self._tensor.shape[0] % 128 == 64:
            w_fp8_data = cast_to_per_block_fp8_devided_64_with_scales(
                tensor=quant_source,
                scales=self._precomputed_scale,
                fsdp_mesh=mesh,
                block_size=128,
                float8_dtype=self._dtype,
            )
        else:
            w_fp8_data = cast_to_per_block_fp8_with_scales(
                tensor=quant_source,
                scales=self._precomputed_scale,
                block_size=128,
                float8_dtype=self._dtype,
            )

        # FSDP2 bypasses the collective when shard mesh size is 1 and only
        # copies all_gather_inputs[0] into all_gather_outputs. Keep scale in
        # metadata so post_all_gather can recover the full Float8Tensor.
        if mesh.size() == 1:
            return (w_fp8_data,), (self._precomputed_scale,)
        return (w_fp8_data, self._precomputed_scale), None

    def fsdp_post_all_gather(
        self,
        all_gather_outputs: Tuple[torch.Tensor, ...],
        metadata: Any,
        param_dtype: torch.dtype,
        *,
        out: Optional[torch.Tensor] = None,
    ):
        scale_from_metadata = len(all_gather_outputs) == 1
        if scale_from_metadata:
            (data,) = all_gather_outputs
            (scale,) = metadata
        else:
            data, scale = all_gather_outputs
        dim0, dim1 = data.shape
        assert dim1 == self._tensor.shape[1], (
            f"Expected data.shape[1] == self._tensor[1], got data.shape = {data.shape}, self._tensor.shape = {self._tensor.shape}"
        )
        if (self._tensor.shape[0] >= 128) and (self._tensor.shape[0] % 128 == 64):
            dim = math.ceil(self._tensor.shape[0] / 128)
            scale = scale.view(-1, 2, dim, scale.shape[-1])
            # 需要 slice 掉两个 64 对应的 scale（重复的）
            scale0 = scale[:, 0]
            scale1 = scale[:, 1]

            # 得到的 scale 是基于 fsdp_mesh all_gather 的结果。fsdp rank0 的后 64 个 dim
            # 跟 rank1 的前 64 个 dim 对应的 scale 理论上是完全一样的。除非 reduce max 有误差。
            # if not torch.equal(scale0[:, -1], scale1[:, 0]):
            #     logger.info(
            #         f'absmax = {(scale0[:, -1] - scale1[:, 0]).abs().max()}, '
            #         f'absmean = {(scale0[:, -1] - scale1[:, 0]).abs().mean()}'
            #     )

            scale = torch.cat([scale0[:, :-1], scale1], dim=1)
            scale = scale.view(-1, scale.shape[-1])
        elif self._tensor.shape[0] < 128:
            # 因为我们已经把 dim0 pad 到 128 的倍数了，这里可以直接取 dim0 // 128
            # dim1 在 from_float 的时候也 assert 过是 128 的整数倍
            # 算 amax 的时候已经做了 reduce max，all gather 得到了不同 rank 上重复的 scales
            # 需要 slice 掉
            scale = scale.view(dim0 // 128, -1, dim1 // 128)
            scale = scale[:, 0]
        scale = scale.contiguous()
        # pad weight 和 scale 会在
        # _xtuner/xtuner/_lite/accelerate/float8_gmm/float8_gmm_tile_wise.py 和
        # _xtuner/xtuner/_lite/accelerate/float8_gmm/float8_linear_tile_wise.py
        # 中的 slice_weight autograd 中处理

        if out is not None:
            from torch.distributed._tensor import DTensor

            if isinstance(out, Float8Tensor):
                out._scale = scale
            elif isinstance(out, DTensor) and isinstance(out._local_tensor, Float8Tensor):
                out._local_tensor._scale = scale
            else:
                raise RuntimeError(f"out must be a Float8Tensor or DTensor(_local_tensor=Float8Tensor), but got {out}")
            return
        # FSDP frees tensors returned as unsharded inner_tensors after reshard.
        # If scale came from metadata, it aliases persistent _precomputed_scale
        # that the next pre_all_gather will reuse. The Python Tensor reference
        # still exists, but FSDP frees by resizing the backing storage to 0.
        # Returning (data, scale) here would let FSDP free that persistent
        # storage after the first reshard, and the next quant cast may read
        # freed CUDA memory.
        inner_tensors = (data,) if scale_from_metadata else (data, scale)
        return Float8Tensor(
            data,
            scale,
            param_dtype,
            scaling_granularity=ScalingGranularity.BLOCKWISE,  # tilewise fp8: weight is blockwise quantized
            group_size=128,
        ), inner_tensors  # afterwards will be freed


def tensor_to_per_tensor_fp8_scales(
    tensor_list: List["WeightWithDynamicTensorWiseFloat8CastTensor"],
    reduce_mesh: DeviceMesh,
    float8_dtype: torch.dtype = torch.float8_e4m3fn,
):
    # inf-norm is equivalent to max(abs(w))
    max_weight = torch._foreach_norm(tuple(tensor_list), ord=math.inf)
    amax_tensor = torch.stack(max_weight)
    # reduce max across all ranks
    amax_tensor = all_reduce(amax_tensor, "MAX", reduce_mesh)
    amax_tensor = torch.clamp(amax_tensor, EPS)
    # torch.compile and eager show different numerics for 1.0 / float32,
    # upcast to float64 to ensure same numeric between compile and eager
    amax_tensor = amax_tensor.to(torch.float64)
    scale_tensor = amax_tensor / torch.finfo(float8_dtype).max
    scale_tensor = scale_tensor.to(torch.float32)
    return scale_tensor


@torch.no_grad()
def precompute_tensorwise_float8_scale_for_fsdp(module: nn.Module, reduce_mesh: DeviceMesh) -> None:
    from xtuner.v1.float8.float8_linear_tensor_wise import TensorWiseFloat8Linear

    weights: List[WeightWithDynamicTensorWiseFloat8CastTensor] = []
    for m in module.modules():
        if (
            isinstance(m, TensorWiseFloat8Linear)
            and isinstance(m.weight, DTensor)
            and isinstance(m.weight._local_tensor, WeightWithDynamicTensorWiseFloat8CastTensor)
        ):
            weights.append(m.weight._local_tensor)

    if not weights:
        return

    float8_dtype = weights[0]._dtype

    scale_tensor = tensor_to_per_tensor_fp8_scales(weights, reduce_mesh, float8_dtype=float8_dtype)
    for i, weight in enumerate(weights):
        # torch compile 在处理 storage_offset 不是 0 的 tensor 的时候可能会出现结果错误的问题
        # 参考 https://github.com/pytorch/pytorch/issues/155690
        # 虽然 clone 操作会带来一些额外耗时（几毫秒不等），但可以保证后续结果的正确性
        weight._precomputed_scale = scale_tensor[i].clone()


@maybe_compile
def cast_to_per_tensor_fp8_with_scales(tensor: torch.Tensor, scales: torch.Tensor, float8_dtype=torch.float8_e4m3fn):
    # Note: when the line below is compiled with `torch.compile`, `tensor` is automatically
    # upcasted to `float32` to multiply with the scale
    # In order to match numerics between eager and compile, we upcast manually here.
    tensor_scaled = tensor.to(torch.float32) / scales
    tensor_bits_fp8 = to_fp8_saturated(tensor_scaled, float8_dtype)
    return tensor_bits_fp8


class WeightWithDynamicTensorWiseFloat8CastTensor(torch.Tensor):
    def __new__(
        cls,
        tensor: torch.Tensor,
        dtype: torch.dtype,
        ori_shape: Tuple[int, int],
        precomputed_scale: Optional[torch.Tensor] = None,
        precomputed_w: Optional[torch.Tensor] = None,
    ):
        return torch.Tensor._make_wrapper_subclass(  # type: ignore
            cls,
            tensor.size(),
            strides=tensor.stride(),
            storage_offset=tensor.storage_offset(),
            memory_format=suggest_memory_format(tensor),
            dtype=tensor.dtype,
            layout=tensor.layout,
            device=tensor.device,
            pin_memory=tensor.is_pinned(),
            requires_grad=tensor.requires_grad,
        )

    def __init__(
        self,
        tensor: torch.Tensor,
        dtype: torch.dtype,
        ori_shape: Tuple[int, int],
        precomputed_scale: Optional[torch.Tensor] = None,
        precomputed_w: Optional[torch.Tensor] = None,
    ):
        self._tensor = tensor
        self._dtype = dtype
        # Useful for load and save
        self._ori_shape = ori_shape
        # for dynamic scaling
        # `precompute_float8_dynamic_scale_for_fsdp` calculates scales
        # for all float8 parameters after optimizer step
        self._precomputed_scale = precomputed_scale
        self._precomputed_w = precomputed_w

    @classmethod
    def __torch_dispatch__(cls, func, types, args, kwargs=None):
        if func == torch.ops.aten.detach.default:
            return WeightWithDynamicTensorWiseFloat8CastTensor(
                args[0]._tensor,
                args[0]._dtype,
                args[0]._ori_shape,
            )
        dtype: Optional[torch.dtype] = None  # type: ignore
        ori_shape: Optional[tuple] = None  # type: ignore

        def unwrap(t):
            nonlocal dtype
            if dtype is None:
                dtype = t._dtype
            else:
                assert t._dtype == dtype
            nonlocal ori_shape
            ori_shape = t._ori_shape
            return t._tensor

        args, kwargs = pytree.tree_map_only(WeightWithDynamicTensorWiseFloat8CastTensor, unwrap, (args, kwargs or {}))
        out = func(*args, **kwargs)
        if func not in _ops_to_preserve_subclass:
            return out
        return pytree.tree_map_only(
            torch.Tensor,
            lambda x: WeightWithDynamicTensorWiseFloat8CastTensor(x, dtype, ori_shape),
            out,
        )

    def __tensor_flatten__(self):
        tensors = ["_tensor"]
        if self._precomputed_scale is not None:
            tensors.append("_precomputed_scale")
        if self._precomputed_w is not None:
            tensors.append("_precomputed_w")
        return tensors, {
            "dtype": self._dtype,
            "ori_shape": self._ori_shape,
        }

    @staticmethod
    def __tensor_unflatten__(inner_tensors, flatten_spec, outer_size, outer_stride):
        return WeightWithDynamicTensorWiseFloat8CastTensor(
            inner_tensors["_tensor"],
            flatten_spec["dtype"],
            flatten_spec["ori_shape"],
            getattr(inner_tensors, "_precomputed_scale", None),
            getattr(inner_tensors, "_precomputed_w", None),
        )

    def __repr__(self):
        return f"WeightWithDynamicTensorWiseFloat8CastTensor(\n\ttensor={self._tensor}, \n\tdtype={self._dtype}, \n\tori_shape={self._ori_shape})"

    def fsdp_pre_all_gather(self, mesh):
        if self._precomputed_w is not None:
            return (self._precomputed_w, self._precomputed_scale), None
        assert self._precomputed_scale is not None
        float8_tensor = cast_to_per_tensor_fp8_with_scales(
            self._tensor,
            self._precomputed_scale,
            float8_dtype=self._dtype,
        )

        return (float8_tensor,), (self._precomputed_scale,)

    def fsdp_post_all_gather(
        self,
        all_gather_outputs: Tuple[torch.Tensor, ...],
        metadata: Any,
        param_dtype: torch.dtype,
        *,
        out: Optional[torch.Tensor] = None,
    ):
        (data,) = all_gather_outputs
        (scale,) = metadata
        if out is not None:
            from torch.distributed._tensor import DTensor

            if isinstance(out, Float8Tensor):
                out._scale = scale
            elif isinstance(out, DTensor) and isinstance(out._local_tensor, Float8Tensor):
                out._local_tensor._scale = scale
            else:
                raise RuntimeError(f"out must be a Float8Tensor or DTensor(_local_tensor=Float8Tensor), but got {out}")
            return
        return Float8Tensor(
            data,
            scale,
            param_dtype,
            scaling_granularity=ScalingGranularity.TENSORWISE,
        ), (data,)
