# Copyright (c) OpenMMLab. All rights reserved.
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Annotated, Any, Literal, TypeVar

import torch
import torch.nn as nn
from cyclopts import Parameter
from pydantic import BaseModel, ConfigDict
from torch.distributed.device_mesh import DeviceMesh


if TYPE_CHECKING:
    from xtuner.v1.data_proto.sequence_context import SequenceContext


# Do loss calibration among dp, sp and grad accumulation:
# Suppose we have sp = 2, grad acc = 2
#                             rank0         rank1
# iter0 loss                 l00, l01      l02, l03
#       loss weight          w00, w01      w02, w03
#       loss mask (0 or 1)   m00, m01      m02, m03
# iter1 loss                 l10, l11      l12, l13
#       loss weight          w10, w11      w12, w13
#       loss mask (0 or 1)   m10, m11      m12, m13
# There are 3 steps to compute the calibrated loss:
# 1. Compute the global loss mask sum among dp, sp and grad accumulation:
#    global_loss_mask_sum = all_reduce(sum([loss_mask.sum() for loss_mask in loss_masks_grad_acc]), op=dist.ReduceOp.SUM, group=world)
#                           = (m00 + m01 + m02 + m03 + m10 + m11 + m12 + m13)
# 2. Compute the iter loss, take rank0 iter0 as an example:
#    a. loss_{rank0iter0} = (l00 * w00 * m00 + l01 * w01 * m01)
#    b. loss_{rank0iter0} = loss_{rank0iter0} / global_loss_mask_sum
#                         = (l00 * w00 * m00 + l01 * w01 * m01) /
#                           (m00 + m01 + m02 + m03 + m10 + m11 + m12 + m13)
#    c. loss_{rank0iter0} = all_reduce_autograd(loss_{rank0iter0}, op=dist.ReduceOp.SUM, group=world)
#                         = (l00 * w00 * m00 + l01 * w01 * m01 + l02 * w02 * m02 + l03 * w03 * m03) /
#                           (m00 + m01 + m02 + m03 + m10 + m11 + m12 + m13)
# 3. Compute the step loss:
#    step_loss = loss_{rank0iter0} + loss_{rank0iter1}
#              = (l00 * w00 * m00 + l01 * w01 * m01 + l02 * w02 * m02 + l03 * w03 * m03 +
#                 l10 * w10 * m10 + l11 * w11 * m11 + l12 * w12 * m12 + l13 * w13 * m13) /
#                (m00 + m01 + m02 + m03 + m10 + m11 + m12 + m13)
#    It's equivalent to loss calculation in sp1, dp1 and grad acc 1.


class BaseLossKwargs(BaseModel):
    """Everything needed to compute the loss.

    Subclasses should implement sp_split() and to() methods if they contain tensors that need to be split across
    sequence parallel mesh or moved to device.
    """

    model_config = ConfigDict(title="loss keyword arguments", extra="forbid", arbitrary_types_allowed=True)

    def chunk(self, chunk_size) -> list["BaseLossKwargs"]:
        tensor_fields: dict[str, tuple[torch.Tensor, ...]] = {}
        non_tensor_fields: dict[str, Any] = {}
        for field_name, field_value in self.__dict__.items():
            if isinstance(field_value, torch.Tensor) and field_value.dim() > 0:
                tensor_fields[field_name] = torch.split(field_value, chunk_size, dim=1)
            else:  # scalar or 0-dim tensor such as global_grad_tokens
                non_tensor_fields[field_name] = field_value

        assert len(tensor_fields) > 0, "At least one field should be a tensor to chunk."

        num_chunks = len(next(iter(tensor_fields.values())))
        chunks = []
        for i in range(num_chunks):
            chunk_dict = {}
            for field_name, splits in tensor_fields.items():
                chunk_dict[field_name] = splits[i]
            for field_name, field_value in non_tensor_fields.items():
                chunk_dict[field_name] = field_value
            chunks.append(type(self)(**chunk_dict))
        return chunks

    def select_tokens(self, indices: torch.Tensor | slice) -> "BaseLossKwargs":
        """Keep only the given positions along the sequence dimension
        (``dim=1``).

        Every tensor field with ``dim() > 0`` is sliced or indexed along ``dim=1`` so per-token
        labels, weights, and teacher targets stay aligned with a compacted ``hidden_states``
        tensor; scalar or non-tensor fields (such as a global token denominator) are preserved
        unchanged.

        Args:
            indices (torch.Tensor | slice): 1-D long tensor of positions or ``slice`` along
                ``dim=1`` to keep.

        Returns:
            BaseLossKwargs: A new kwargs instance holding the selected positions.
        """
        selected: dict[str, Any] = {}
        for field_name, field_value in self.__dict__.items():
            if isinstance(field_value, torch.Tensor) and field_value.dim() > 0:
                if isinstance(indices, slice):
                    selected[field_name] = field_value[:, indices]
                else:
                    selected[field_name] = field_value.index_select(1, indices.to(field_value.device))
            else:  # scalar, None, or 0-dim tensor such as global_grad_tokens
                selected[field_name] = field_value
        return type(self)(**selected)

    @classmethod
    def cat(cls, chunks: list["BaseLossKwargs"]) -> "BaseLossKwargs":
        assert len(chunks) > 0, "chunks must not be empty."

        # Collect all tensor field names (based on chunk[0]'s fields; pydantic extra=forbid also requires fields to be consistent)
        first = chunks[0]
        tensor_field_names: list[str] = []
        non_tensor_fields: dict[str, Any] = {}
        for field_name, field_value in first.__dict__.items():
            if isinstance(field_value, torch.Tensor) and field_value.dim() > 0:
                tensor_field_names.append(field_name)
            else:
                non_tensor_fields[field_name] = field_value

        assert len(tensor_field_names) > 0, "At least one field should be a tensor to cat."

        cat_dict: dict[str, torch.Tensor] = {}
        for field_name in tensor_field_names:
            tensors = [getattr(c, field_name) for c in chunks]
            cat_dict[field_name] = torch.cat(tensors, dim=1)

        cat_dict.update(non_tensor_fields)

        return cls(**cat_dict)


class BaseLossConfig(BaseModel):
    model_config = ConfigDict(title="BaseLossConfig", extra="forbid", arbitrary_types_allowed=True)
    ignore_idx: Annotated[int, Parameter(help="ignore index for loss calculation")] = -100
    mode: Annotated[Literal["eager", "chunk"], Parameter(help="loss calculation mode")] = "eager"
    chunk_size: Annotated[int | None, Parameter(help="chunk size when mode is chunk")] = 1024

    @property
    @abstractmethod
    def loss_ctx_cls(self) -> type["BaseLossContext"]:
        raise NotImplementedError

    # TODO: private property maybe not a good idea
    @property
    @abstractmethod
    def _loss_kwargs_cls(self) -> type["BaseLossKwargs"]:
        raise NotImplementedError

    @abstractmethod
    def build(
        self,
        data: dict,
        sp_mesh: "DeviceMesh | None" = None,
        device: torch.device | str | None = None,
        *,
        like: "SequenceContext | None" = None,
    ) -> "BaseLossContext | None":
        """Build a local loss context from complete, unsplit data.

        Subclasses extract their required fields, compute full-sample weights,
        then split the loss kwargs for sequence parallelism before moving them
        to the target device. ``build_batches`` only calibrates weights across
        the optimizer step; it must not split the inputs again.

        Args:
            data (dict): Complete data dict containing all loss-related fields.
            sp_mesh (DeviceMesh | None): Sequence parallel mesh.
            device (torch.device | str | None): Target device for tensor loss
                kwargs. ``None`` resolves the implementation's current default device.
            like (SequenceContext | None): Already split context of the pack being
                trained. When given it supplies ``sp_mesh``, ``device`` and, where a
                loss needs packed boundaries, the ``seq_ctx`` itself. The split is
                always done on CPU before the local slice moves to ``device``.

        Returns:
            BaseLossContext: The local loss context for this rank.
        """
        ...

    @staticmethod
    def _resolve_build_target(
        sp_mesh: "DeviceMesh | None",
        device: torch.device | str | None,
        like: "SequenceContext | None",
        default_device: torch.device | str,
    ) -> tuple["DeviceMesh | None", torch.device | str]:
        """Resolve the mesh and device a loss context is built for.

        Args:
            sp_mesh (DeviceMesh | None): Explicit sequence-parallel mesh.
            device (torch.device | str | None): Explicit target device.
            like (SequenceContext | None): Already split pack context.
            default_device (torch.device | str): Fallback device when none is given.

        Returns:
            tuple[DeviceMesh | None, torch.device | str]: The resolved mesh and device.
        """
        if like is not None:
            if sp_mesh is not None and sp_mesh is not like.sequence_parallel_mesh:
                raise ValueError("Conflicting sp_mesh and like.sequence_parallel_mesh passed to LossConfig.build")
            sp_mesh = like.sequence_parallel_mesh
            if device is None:
                device = like.device
        return sp_mesh, default_device if device is None else device


# NOTE: Self type for BaseLossContext subclasses (F-bounded polymorphism)
_BaseLossContextT = TypeVar("_BaseLossContextT", bound="BaseLossContext")


class BaseLossContext(nn.Module, ABC):
    def __init__(self, loss_cfg: BaseLossConfig, loss_kwargs: BaseLossKwargs):
        # LossContext需要负责几个功能：
        # 1. sequence parallel, 借助LossKwargs.sp_split 实现
        # 2. batch内的loss全局校准, 借助 LossContext.build_batches 实现
        # 3. chunk loss计算，借助 LossKwargs.chunk 实现
        # 其中，因为LossContext负责batch内的loss 全局校准，提供 build_batches接口，
        # 在build_batches中统计batch内的loss 全局校准参数（例如global_grad_tokens）
        super().__init__()
        self.loss_cfg = loss_cfg
        self.loss_kwargs = loss_kwargs
        self._batch_size = 1

    @staticmethod
    def build_batches(loss_ctx_list: list[_BaseLossContextT], *args, **kwargs) -> list[_BaseLossContextT]:
        for ctx in loss_ctx_list:
            ctx._batch_size = len(loss_ctx_list)
        return loss_ctx_list

    @classmethod
    def cat(cls: type[_BaseLossContextT], chunks: list[_BaseLossContextT]) -> _BaseLossContextT:
        assert len(chunks) > 0, "chunks must not be empty."

        first = chunks[0]
        loss_cfg = first.loss_cfg
        loss_kwargs_chunks = [c.loss_kwargs for c in chunks]
        loss_kwargs = type(first.loss_kwargs).cat(loss_kwargs_chunks)

        return cls(loss_cfg, loss_kwargs)

    @property
    def batch_size(self) -> int:
        return self._batch_size
