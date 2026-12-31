# Copyright (c) OpenMMLab. All rights reserved.
from __future__ import annotations

from collections.abc import Mapping, Sequence
from enum import IntEnum
from typing import Any, ClassVar, Literal, NamedTuple, Protocol, TypeVar, cast, runtime_checkable

import torch
import torch.distributed as dist
from torch.distributed._functional_collectives import all_gather_tensor_autograd
from torch.distributed.device_mesh import DeviceMesh
from typing_extensions import Self

from .utils import gather_for_sequence_parallel, pad_to_multiple_of, split_for_sequence_parallel


PayloadT = TypeVar("PayloadT")


class ModalityId(IntEnum):
    """Frozen repository-wide semantics for
    ``SequenceContext.mm_token_type_ids``."""

    TEXT = 0
    IMAGE = 1
    VIDEO = 2
    # AUDIO = 3 为未来 Omni 音频模态预留，冻结整数值以避免后续私有模态 ID 与之冲突。
    AUDIO = 3


@runtime_checkable
class ContextExtra(Protocol):
    """Lifecycle contract for model-private payloads stored in
    ``SequenceContext.extras``.

    Implementations MUST be plain ``__slots__`` classes (never ``@dataclass``) so PyTorch 2.8+ FSDP2
    ``_apply_to_tensors`` does not call ``dataclasses.replace``, and implement broadcast payload hooks so
    ``sp_batch_broadcast.py`` sends embedded tensors over NCCL instead of pickling them as metadata.

    Optional class hooks (queried via ``getattr`` so existing implementations stay compatible):
      - ``fill_missing(seq_ctx, reference)``: classmethod building a default payload for segments missing
        this extra key during ``SequenceContext.cat``; absent hook keeps mixed-key ``cat`` strict (``ValueError``).
      - ``is_visual: ClassVar[bool]`` (default ``False``): when ``True``, ``TrainTeacherManager`` strips the
        payload for plain-text teachers while composed/VLM teachers keep it (derived DeepStackExtra is always stripped).
    """

    def to(self, device: torch.device | str) -> Self: ...

    def split_sp(self, sp_mesh: DeviceMesh, *, pad_len: int) -> Self: ...

    def to_broadcast_payload(self) -> dict[str, Any]: ...

    @classmethod
    def from_broadcast_payload(cls, payload: Mapping[str, Any]) -> Self: ...

    @classmethod
    def cat(cls, extras: Sequence[Self], seq_ctxs: Sequence[SequenceContext]) -> Self: ...


class DeepStackExtra:
    """Qwen3-VL DeepStack private payload carried in ``SequenceContext.extras``
    as a plain ``__slots__`` class.

    Args:
        visual_embeds (Sequence[torch.Tensor]): Per-DeepStack-layer visual embeddings.
        visual_pos_masks (torch.Tensor): Mask of visual token positions in the local sequence.
    """

    is_visual: ClassVar[bool] = True

    __slots__ = ("visual_embeds", "visual_pos_masks")

    def __init__(self, visual_embeds: Sequence[torch.Tensor], visual_pos_masks: torch.Tensor) -> None:
        self.visual_embeds = tuple(visual_embeds)
        self.visual_pos_masks = visual_pos_masks

    def to(self, device: torch.device | str) -> Self:
        """Move all tensors to ``device`` without mutating the source object.

        Args:
            device (torch.device | str): Target device.

        Returns:
            DeepStackExtra: New instance with tensors on ``device``.
        """
        return type(self)(
            visual_embeds=tuple(t.to(device) for t in self.visual_embeds),
            visual_pos_masks=self.visual_pos_masks.to(device),
        )

    def split_sp(self, sp_mesh: DeviceMesh, *, pad_len: int) -> Self:
        """Refuse pass-through on SP > 1 because DeepStack embeds are built
        per-rank after SP splitting.

        Args:
            sp_mesh (DeviceMesh): Sequence-parallel mesh.
            pad_len (int): Global sequence tail padding added for SP divisibility (unused).

        Returns:
            DeepStackExtra: ``self`` when ``sp_mesh`` does not shard sequences.
        """
        if sp_mesh.size() > 1:
            raise RuntimeError("DeepStackExtra is constructed post-SP and cannot be passed through split_sp().")
        return self

    def to_broadcast_payload(self) -> dict[str, Any]:
        """Pack payload for recursive tensor extraction during SP broadcast.

        Returns:
            dict[str, Any]: Serializable container holding raw tensors and ordinary values.
        """
        return {"visual_embeds": self.visual_embeds, "visual_pos_masks": self.visual_pos_masks}

    @classmethod
    def from_broadcast_payload(cls, payload: Mapping[str, Any]) -> Self:
        """Rebuild ``DeepStackExtra`` from a restored broadcast payload.

        Args:
            payload (Mapping[str, Any]): Payload restored by ``sp_batch_broadcast``.

        Returns:
            DeepStackExtra: Reconstructed instance.
        """
        return cls(visual_embeds=tuple(payload["visual_embeds"]), visual_pos_masks=payload["visual_pos_masks"])

    @classmethod
    def cat(cls, extras: Sequence[Self], seq_ctxs: Sequence[SequenceContext]) -> Self:
        """Concatenate visual embeddings and position masks across packed
        segments.

        Args:
            extras (Sequence[Self]): Per-segment ``DeepStackExtra`` payloads.
            seq_ctxs (Sequence[SequenceContext]): Packed source contexts (unused by DeepStack).

        Returns:
            DeepStackExtra: Merged payload.
        """
        if not extras:
            raise ValueError("Cannot concatenate empty DeepStackExtra sequence")
        depth = len(extras[0].visual_embeds)
        if any(len(e.visual_embeds) != depth for e in extras[1:]):
            raise ValueError("DeepStackExtra.cat requires matching visual_embeds depth across extras")
        merged_embeds = tuple(torch.cat([e.visual_embeds[d] for e in extras], dim=0) for d in range(depth))
        merged_masks = torch.cat([e.visual_pos_masks for e in extras], dim=-1)
        return cls(visual_embeds=merged_embeds, visual_pos_masks=merged_masks)


TransferPolicy = Literal["eager", "keep_cpu_for_sp", "npu_cpu", "unless_offloaded", "meta"]
CatPolicy = Literal["cat1", "cat_last", "cat0", "cu", "max", "sum", "or", "mm", "list", "extend", "skip"]


class _FieldSpec(NamedTuple):
    """Single-source field declaration driving ``data`` / ``copy`` / ``to`` /
    ``cat``."""

    arg: str  # Constructor and copy(**overrides) keyword name
    transfer: TransferPolicy
    cat: CatPolicy = "skip"
    attr: str = ""  # Attribute name when different from constructor keyword

    @property
    def attr_name(self) -> str:
        return self.attr or self.arg


# Avoid using dataclass decorator here to get rid of extra ops called in pytorch 2.8 and above
# The extra ops is introduced by function _apply_to_tensors in
# https://github.com/pytorch/pytorch/blob/v2.8.0/torch/distributed/fsdp/_fully_shard/_fsdp_state.py
# Due to dataclasses.replace is called in _apply_to_tensors that triggering SequenceContext.__init__
class SequenceContext:
    """Keyword arguments for Flash Attention with Compile.

    Attributes:
        cu_seq_lens_q (`torch.LongTensor`, *optional*)
            Gets cumulative sequence length for query state.
        cu_seq_lens_k (`torch.LongTensor`, *optional*)
            Gets cumulative sequence length for key state.
        cu_seq_lens_q_cpu (`torch.IntTensor | None`):
            CPU source of query offsets, kept for packed KDA chunk tables.
        max_length_q (`torch.Tensor | int`, *optional*):
            Maximum sequence length for query state.
        max_length_k (`torch.Tensor | int`, *optional*):
            Maximum sequence length for key state.
    """

    TEXT_MODALITY_ID = int(ModalityId.TEXT)

    # 单一字段表统一驱动 .data / .copy() / .to() / .cat()，显式声明 H2D 策略避免新增字段时漏改或误搬媒体大张量。
    _FIELD_REGISTRY: tuple[_FieldSpec, ...] = (
        _FieldSpec("input_ids", "eager", "cat1"),
        _FieldSpec("inputs_embeds", "eager", "cat1"),
        _FieldSpec("position_ids", "eager", "cat_last"),
        _FieldSpec("cu_seq_lens_q", "npu_cpu", "cu"),
        _FieldSpec("cu_seq_lens_k", "npu_cpu", "cu"),
        _FieldSpec("cu_seq_lens_q_cpu", "meta", "cu"),
        _FieldSpec("max_length_q", "meta", "max"),
        _FieldSpec("max_length_k", "meta", "max"),
        _FieldSpec("num_padding", "meta", "sum"),
        _FieldSpec("raw_num_padding", "meta"),
        _FieldSpec("sequence_parallel_mesh", "meta"),
        _FieldSpec("block_table", "eager"),
        _FieldSpec("device", "meta"),
        # image_grid_thw / video_grid_thw 与 pixel_values* 均留 CPU：
        # 像素供 Vision SP 切分防 4-5GB H2D，网格留 CPU 避免视觉塔与特征拼接反向 D2H 同步。
        _FieldSpec("image_grid_thw", "keep_cpu_for_sp", "cat0"),
        _FieldSpec("pixel_values", "keep_cpu_for_sp", "cat0"),
        _FieldSpec("pixel_values_videos", "keep_cpu_for_sp", "cat0"),
        _FieldSpec("video_grid_thw", "keep_cpu_for_sp", "cat0"),
        _FieldSpec("num_img_tokens", "meta", "extend"),
        _FieldSpec("mm_token_type_ids", "eager", "mm"),
        _FieldSpec("rollout_routed_experts", "unless_offloaded", "list"),
        _FieldSpec("offload_rollout_routed_experts", "meta", "or"),
        _FieldSpec("global_seq_len", "meta", attr="_global_seq_len"),
        _FieldSpec("raw_input_ids", "eager", attr="_raw_input_ids"),
        _FieldSpec("raw_inputs_embeds", "eager", attr="_raw_inputs_embeds"),
        _FieldSpec("shard_start", "meta", attr="_shard_start"),
        _FieldSpec("shard_size", "meta", attr="_shard_size"),
        _FieldSpec("extras", "meta"),
    )

    input_ids: torch.LongTensor | None  # shape (1, seq_len)
    cu_seq_lens_q: torch.IntTensor
    cu_seq_lens_k: torch.IntTensor
    cu_seq_lens_q_cpu: torch.IntTensor | None
    max_length_q: torch.Tensor
    max_length_k: torch.Tensor
    num_padding: int
    raw_num_padding: (
        int  # Global tail padding (collator + SP alignment); local num_padding only masks this rank's tail.
    )
    sequence_parallel_mesh: DeviceMesh | None
    block_table: torch.Tensor | None
    device: str | torch.device  # TODO: 这个地方有点乱，到处是 device
    position_ids: torch.LongTensor | None
    seq_idx: torch.IntTensor | None
    extras: dict[str, ContextExtra]

    # Qwen3VL
    image_grid_thw: torch.Tensor | None
    # mllm model
    pixel_values: torch.FloatTensor | None
    inputs_embeds: torch.FloatTensor | None
    num_img_tokens: list[list[int]] | None

    # Glm53VL
    pixel_values_videos: torch.FloatTensor | None
    video_grid_thw: torch.Tensor | None
    mm_token_type_ids: torch.Tensor | None  # ModalityId: 0=text, 1=image, 2=video, 3=audio; same layout as input_ids

    # moe routed_experts
    rollout_routed_experts: torch.Tensor | None
    offload_rollout_routed_experts: bool

    # Private backing attributes for SP shard reconstruction
    _raw_input_ids: torch.LongTensor | None
    _raw_inputs_embeds: torch.FloatTensor | None
    _shard_start: int
    _shard_size: int
    # Length of the sequence before ``split`` added SP padding. Required to trim
    # gathered tensors back to the original layout, because ``cu_seq_lens`` is
    # rewritten to global *padded* coordinates during the split.
    _global_seq_len: int | None

    def __init__(
        self,
        input_ids: torch.LongTensor | None,  # shape (1, seq_len)
        cu_seq_lens_q: torch.IntTensor,
        cu_seq_lens_k: torch.IntTensor,
        max_length_q: torch.Tensor | int,
        max_length_k: torch.Tensor | int,
        num_padding: int = 0,
        sequence_parallel_mesh: DeviceMesh | None = None,
        block_table: torch.Tensor | None = None,
        device: str | torch.device = "cpu",  # TODO: 这个地方有点乱，到处是 device
        position_ids: torch.LongTensor | None = None,
        # Qwen3VL
        image_grid_thw: torch.Tensor | None = None,
        # mllm model
        pixel_values: torch.FloatTensor | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
        num_img_tokens: list[list[int]] | None = None,
        # Glm53VL
        pixel_values_videos: torch.FloatTensor | None = None,
        video_grid_thw: torch.Tensor | None = None,
        mm_token_type_ids: torch.Tensor | None = None,
        rollout_routed_experts: torch.Tensor | None = None,
        offload_rollout_routed_experts: bool = False,
        # SP shard metadata: private, accessed via properties below
        raw_input_ids: torch.LongTensor | None = None,
        raw_inputs_embeds: torch.FloatTensor | None = None,
        shard_start: int = 0,
        shard_size: int = 0,
        cu_seq_lens_q_cpu: torch.IntTensor | None = None,
        global_seq_len: int | None = None,
        extras: Mapping[str, ContextExtra] | None = None,
        raw_num_padding: int | None = None,
    ):
        # Only to distinguish parameters accepted by the constructor from attributes. For example, for `max_length_q`,
        # the argument can be an int, but as an attribute it can only be a tensor
        self.input_ids = input_ids
        self.cu_seq_lens_q = cu_seq_lens_q
        self.cu_seq_lens_k = cu_seq_lens_k
        # Data collators build packed offsets on CPU; retain that source when the
        # GPU copy is made so KDA need not synchronize to read document lengths.
        self.cu_seq_lens_q_cpu = cu_seq_lens_q if cu_seq_lens_q.device.type == "cpu" else cu_seq_lens_q_cpu
        # force max_length_q and max_length_k be cpu tensors to avoid cuda synchronization
        # max_length_q and max_length_k should be unpacked to int in attention implementation
        if isinstance(max_length_q, int):
            self.max_length_q = torch.tensor(max_length_q, device="cpu")
        else:
            self.max_length_q = max_length_q
        if isinstance(max_length_k, int):
            self.max_length_k = torch.tensor(max_length_k, device="cpu")
        else:
            self.max_length_k = max_length_k
        self.num_padding = num_padding
        self.raw_num_padding = num_padding if raw_num_padding is None else raw_num_padding
        self.sequence_parallel_mesh = sequence_parallel_mesh
        self.block_table = block_table
        self.device = device
        self.position_ids = position_ids
        self.image_grid_thw = image_grid_thw
        self.pixel_values = pixel_values
        self.inputs_embeds = inputs_embeds
        self.num_img_tokens = num_img_tokens
        self.pixel_values_videos = pixel_values_videos
        self.video_grid_thw = video_grid_thw
        self.mm_token_type_ids = mm_token_type_ids
        self.rollout_routed_experts = rollout_routed_experts
        self.offload_rollout_routed_experts = offload_rollout_routed_experts
        self._raw_input_ids = raw_input_ids
        self._raw_inputs_embeds = raw_inputs_embeds
        self._shard_start = shard_start
        self._shard_size = shard_size
        self._global_seq_len = global_seq_len
        self.seq_idx = None
        self.extras = dict(extras) if extras is not None else {}

        # `DeviceMesh.get_local_rank` is not compatible with `torch.compile`, we calculate `_sp_rank` in
        # `SequenceContext`
        if sequence_parallel_mesh is not None:
            self._sp_rank = sequence_parallel_mesh.get_local_rank()
        else:
            self._sp_rank = 0

        seq_lens_k = self.cu_seq_lens_k[1:] - self.cu_seq_lens_k[:-1]
        seq_lens_q = self.cu_seq_lens_q[1:] - self.cu_seq_lens_q[:-1]

        if position_ids is None:
            _position_ids = [torch.arange(k - q, k) for q, k in zip(seq_lens_q, seq_lens_k)]
            position_ids = torch.cat(_position_ids).unsqueeze(0).to(self.device)  # type: ignore[assignment]

            if self.sequence_parallel_mesh is not None:
                position_ids = split_for_sequence_parallel(position_ids, dim=1, sp_mesh=self.sequence_parallel_mesh)  # type: ignore

        self.position_ids = position_ids

    @classmethod
    def from_broadcast_dict(
        cls,
        fields: Mapping[str, Any],
        *,
        device: torch.device | str = "cpu",
        sequence_parallel_mesh: DeviceMesh | None = None,
    ) -> Self:
        """Explicit SP broadcast deserialization entry point (encapsulates raw
        ``__dict__`` restoration)."""
        ctx = cls.__new__(cls)
        # 广播恢复直接回填已广播字段，不重算 position/offset，保留张量引用共享；mesh/device 为各 rank 本地状态。
        ctx.__dict__.update(fields)
        ctx.sequence_parallel_mesh = sequence_parallel_mesh
        ctx._sp_rank = sequence_parallel_mesh.get_local_rank() if sequence_parallel_mesh is not None else 0
        ctx.device = device
        return ctx

    @property
    def sp_rank(self):
        return self._sp_rank

    @property
    def sp_mesh(self) -> DeviceMesh | None:
        """Sequence-parallel mesh this context was split on, if any.

        Returns:
            DeviceMesh | None: The SP mesh, or ``None`` without sequence parallelism.
        """
        return self.sequence_parallel_mesh

    @property
    def global_seq_len(self) -> int:
        """Sequence length before :meth:`split` added SP padding.

        Returns:
            int: The un-padded global sequence length.
        """
        if self._global_seq_len is not None:
            return self._global_seq_len
        if self.input_ids is not None:
            return int(self.input_ids.shape[-1])
        assert self.inputs_embeds is not None, "input_ids or inputs_embeds must be provided"
        return int(self.inputs_embeds.shape[-2])

    def gather_sequence(self, local: torch.Tensor, *, dim: int = 1) -> torch.Tensor:
        """Gather one SP-local tensor back to the pre-split global layout.

        This is the inverse of :meth:`split` for tensors produced by a model run on
        the split context: without sequence parallelism it only trims the tensor to
        :attr:`global_seq_len`; with SP it runs one all-gather and then trims the
        trailing SP padding, so callers never track lengths or padding themselves.

        Args:
            local (torch.Tensor): This rank's SP-local tensor.
            dim (int): Sequence dimension of ``local``. Defaults to 1.

        Returns:
            torch.Tensor: The full-length tensor covering the original sequence.
        """
        mesh = self.sequence_parallel_mesh
        if mesh is None or mesh.size() <= 1:
            gathered = local
        else:
            # Same all-gather as ``loss.utils.sp_gather``; kept generic so CPU
            # process groups work in distributed tests.
            shards = [torch.empty_like(local) for _ in range(mesh.size())]
            dist.all_gather(shards, local.contiguous(), group=mesh.get_group())
            gathered = torch.cat(shards, dim=dim)
        if gathered.shape[dim] < self.global_seq_len:
            raise ValueError(
                f"Gathered tensor length {gathered.shape[dim]} along dim={dim} is shorter than "
                f"global_seq_len={self.global_seq_len}; the tensor does not belong to this context"
            )
        if gathered.shape[dim] > self.global_seq_len:
            return gathered.narrow(dim, 0, self.global_seq_len)
        return gathered

    @property
    def shard_start(self) -> int:
        """Global position of this rank's first local token.

        ``split()`` keeps ``cu_seq_lens_q`` in **global** coordinates and records the local
        shard's offset here, so anything mapping local positions onto document boundaries must
        add it -- see :meth:`packed_causal_query_ranges`. ``0`` without sequence parallelism.
        """
        return self._shard_start

    @property
    def shard_size(self) -> int:
        """Local token count of this rank's SP shard (``0`` without sequence
        parallelism)."""
        return self._shard_size

    def slice_sp_tokens(self, unsharded: torch.Tensor, *, seq_dim: int = 1) -> torch.Tensor:
        """Slice the local rank's SP token range from an unsharded tensor along
        ``seq_dim``."""
        if self.sequence_parallel_mesh is None or self.sequence_parallel_mesh.size() <= 1:
            return unsharded
        return unsharded.narrow(seq_dim, self._shard_start, self._shard_size)

    def validate_equal_contiguous_sp_shard(self, local_seq_len: int) -> None:
        """Fail fast unless this context carries equal contiguous SP shards
        produced by ``split()``."""
        if self._shard_start != self.sp_rank * local_seq_len or self._shard_size != local_seq_len:
            raise ValueError("Requires equal contiguous shards from SequenceContext.split().")

    def packed_causal_query_ranges(
        self,
        query_len: int,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return global ``[start, end)`` KV ranges for local packed
        queries."""
        cu_seq_lens = self.cu_seq_lens_q.to(device)
        query_positions = torch.arange(query_len, device=device) + self._shard_start
        sequence_indices = torch.searchsorted(cu_seq_lens, query_positions, right=True) - 1

        # Keep range construction tensorized because DSA indexers may run under
        # torch.compile and cannot read CUDA sequence boundaries as Python scalars.
        starts = cu_seq_lens[sequence_indices]
        ends = query_positions + 1
        return starts.to(torch.int32), ends.to(torch.int32)

    @classmethod
    def from_input_ids(
        cls,
        input_ids: tuple[torch.Tensor, ...],
        block_table: torch.Tensor | None = None,
        sp_mesh: DeviceMesh | None = None,
        device: str | torch.device = "cuda",
    ) -> Self:
        assert isinstance(input_ids, (list, tuple))
        for ids in input_ids:
            assert ids.shape[0] == 1, "input_ids must have batch size of 1"
        num_tokens = [x.numel() for x in input_ids]

        cu_seq_lens_cpu = cast(torch.IntTensor, torch.cumsum(torch.LongTensor([0] + num_tokens), dim=0).int())
        cu_seq_lens = cast(torch.IntTensor, cu_seq_lens_cpu.to(device))
        return cls(
            input_ids=cast(torch.LongTensor, torch.cat(input_ids, dim=1).to(device)),
            cu_seq_lens_k=cu_seq_lens,
            cu_seq_lens_q=cu_seq_lens,
            max_length_q=max(num_tokens),
            max_length_k=max(num_tokens),
            block_table=block_table,
            sequence_parallel_mesh=sp_mesh,
            device=device,
            cu_seq_lens_q_cpu=cu_seq_lens_cpu,
        )

    def split(self, sequence_parallel_mesh: DeviceMesh | None = None) -> Self:
        """Split sequence-aligned fields across ``sequence_parallel_mesh``
        without mutating ``self``.

        Args:
            sequence_parallel_mesh (DeviceMesh | None): Target SP mesh; falls back to ``self.sequence_parallel_mesh``.

        Returns:
            Self: Local SP shard context with tail-only ``num_padding`` and bound ``sp_rank`` metadata.
        """
        if sequence_parallel_mesh is None:
            sequence_parallel_mesh = self.sequence_parallel_mesh
        # ``cu_seq_lens`` is rewritten to padded coordinates below, so the original
        # length must be remembered to gather SP outputs back to the real layout.
        global_seq_len = self._global_seq_len
        if global_seq_len is None:
            if self.input_ids is not None:
                global_seq_len = int(self.input_ids.shape[-1])
            elif self.inputs_embeds is not None:
                global_seq_len = int(self.inputs_embeds.shape[-2])

        # No SP (or a size-1 mesh) is a true no-op: zero cloning, zero device sync,
        # and ``gather_sequence`` shares the same predicate.
        if sequence_parallel_mesh is None or sequence_parallel_mesh.size() <= 1:
            self.sequence_parallel_mesh = sequence_parallel_mesh
            self._sp_rank = 0
            self._global_seq_len = global_seq_len
            return self

        sp_size = sequence_parallel_mesh.size()
        local_rank = sequence_parallel_mesh.get_local_rank()
        seq_tensor = self.input_ids if self.input_ids is not None else self.inputs_embeds
        assert seq_tensor is not None, "SequenceContext.split requires input_ids or inputs_embeds"
        seq_len = seq_tensor.shape[1]
        pad_len = (-seq_len) % sp_size
        shard_size = (seq_len + pad_len) // sp_size
        start = shard_size * local_rank
        end = start + shard_size
        # 尾部 padding 只落在覆盖全局序列末尾的分片上，前部 SP rank 的 num_padding 必须为 0。
        num_non_padding = seq_len - self.num_padding
        sp_num_padding = max(0, min(shard_size, end - num_non_padding))

        pad_input_ids = pad_to_multiple_of(self.input_ids, 0, sp_size, 1) if self.input_ids is not None else None
        sp_input_ids = (
            cast(torch.LongTensor, split_for_sequence_parallel(pad_input_ids, dim=1, sp_mesh=sequence_parallel_mesh))
            if pad_input_ids is not None
            else None
        )
        # 偏移与最大长度对任意序列载体（input_ids 或 inputs_embeds）统一按 pad_len 更新，不依赖 input_ids。
        if pad_len > 0:
            if self.num_padding > 0:
                new_cu_seq_lens = self.cu_seq_lens_q.clone()
                new_cu_seq_lens[-1] += pad_len
            else:
                new_cu_seq_lens = torch.ones(
                    self.cu_seq_lens_q.numel() + 1, dtype=torch.int32, device=self.cu_seq_lens_q.device
                )
                new_cu_seq_lens[: self.cu_seq_lens_q.numel()] = self.cu_seq_lens_q.clone()
                new_cu_seq_lens[-1] = self.cu_seq_lens_q[-1] + pad_len
        else:
            new_cu_seq_lens = self.cu_seq_lens_q.clone()
        new_cu_seq_lens = cast(torch.IntTensor, new_cu_seq_lens)
        new_cu_seq_lens_cpu = self.cu_seq_lens_q_cpu
        if new_cu_seq_lens_cpu is not None and pad_len > 0:
            if self.num_padding > 0:
                new_cu_seq_lens_cpu = cast(torch.IntTensor, new_cu_seq_lens_cpu.clone())
                new_cu_seq_lens_cpu[-1] += pad_len
            else:
                new_cu_seq_lens_cpu = cast(
                    torch.IntTensor, torch.cat((new_cu_seq_lens_cpu, new_cu_seq_lens_cpu[-1:] + pad_len))
                )
        lengths = (
            new_cu_seq_lens_cpu[1:] - new_cu_seq_lens_cpu[:-1]
            if new_cu_seq_lens_cpu is not None
            else new_cu_seq_lens[1:] - new_cu_seq_lens[:-1]
        )
        new_max_length: torch.Tensor | int = int(max(lengths.max().item(), pad_len))

        pad_inputs_embeds = (
            pad_to_multiple_of(self.inputs_embeds, 0, sp_size, 1) if self.inputs_embeds is not None else None
        )
        sp_inputs_embeds = (
            cast(
                torch.FloatTensor,
                split_for_sequence_parallel(pad_inputs_embeds, dim=1, sp_mesh=sequence_parallel_mesh),
            )
            if pad_inputs_embeds is not None
            else None
        )
        local_position_ids = self.position_ids
        if local_position_ids is not None:
            # 与 input_ids 走同一套 pad/split，且不原地改写 self.position_ids。
            local_position_ids = cast(
                torch.LongTensor,
                split_for_sequence_parallel(
                    pad_to_multiple_of(local_position_ids, 0, sp_size, -1), dim=-1, sp_mesh=sequence_parallel_mesh
                ),
            )
        local_mm_token_type_ids = self.mm_token_type_ids
        if local_mm_token_type_ids is not None:
            # Must use the same pad/split as input_ids (§8.3): modality can't be re-derived
            # from a local shard's begin/end tokens alone.
            local_mm_token_type_ids = cast(
                torch.Tensor,
                split_for_sequence_parallel(
                    pad_to_multiple_of(local_mm_token_type_ids, 0, sp_size, -1), dim=-1, sp_mesh=sequence_parallel_mesh
                ),
            )

        sp_rollout_routed_experts = self.rollout_routed_experts
        if sp_rollout_routed_experts is not None:
            assert isinstance(sp_rollout_routed_experts, torch.Tensor), (
                f"rollout_routed_experts must be a tensor, but got {type(sp_rollout_routed_experts)}"
            )
            pad_rollout_routed_experts = pad_to_multiple_of(sp_rollout_routed_experts, 0, sp_size, 0)
            sp_rollout_routed_experts = split_for_sequence_parallel(
                pad_rollout_routed_experts, dim=0, sp_mesh=sequence_parallel_mesh
            )

        split_extras = {k: v.split_sp(sequence_parallel_mesh, pad_len=pad_len) for k, v in self.extras.items()}
        sp_seq_ctx = self.copy(
            input_ids=sp_input_ids,
            inputs_embeds=sp_inputs_embeds,
            position_ids=local_position_ids,
            cu_seq_lens_q=new_cu_seq_lens,
            cu_seq_lens_k=new_cu_seq_lens,
            cu_seq_lens_q_cpu=new_cu_seq_lens_cpu,
            max_length_q=new_max_length,
            max_length_k=new_max_length,
            num_padding=sp_num_padding,
            raw_num_padding=self.num_padding + pad_len,
            device=seq_tensor.device,
            mm_token_type_ids=local_mm_token_type_ids,
            rollout_routed_experts=sp_rollout_routed_experts,
            raw_input_ids=pad_input_ids,
            raw_inputs_embeds=pad_inputs_embeds,
            shard_start=start,
            shard_size=shard_size,
            global_seq_len=global_seq_len,
            extras=split_extras,
        ).set_sp_mesh(sequence_parallel_mesh)
        return sp_seq_ctx

    @classmethod
    def cat(cls, sequence_context_list: Sequence[SequenceContext]) -> Self:
        """Pack multiple sequence contexts along the sequence dimension.

        Args:
            sequence_context_list (Sequence[SequenceContext]): Contexts to concatenate.

        Returns:
            Self: Packed context with merged modality ids, offsets, and ``extras``.
        """
        assert sequence_context_list, "SequenceContext.cat requires at least one sequence context"
        for seq_ctx in sequence_context_list:
            assert seq_ctx.sequence_parallel_mesh is None

        devices = {torch.device(seq_ctx.device) for seq_ctx in sequence_context_list}
        assert len(devices) == 1, f"All sequence contexts must be on the same device. Got {devices}"

        # 提前找到首个非空模态标记张量：pack 开头也可能是纯文本或 padding。
        # 后续补零沿用它的 dtype/device；若整个 pack 都没有模态标记，则保持原行为。
        mm_reference = next(
            (ctx.mm_token_type_ids for ctx in sequence_context_list if ctx.mm_token_type_ids is not None), None
        )
        packed: dict[str, Any] = {"device": next(iter(devices))}
        for spec in cls._FIELD_REGISTRY:
            values = [getattr(ctx, spec.attr_name) for ctx in sequence_context_list]
            non_none = [v for v in values if v is not None]
            if spec.cat == "cat1":
                packed[spec.arg] = torch.cat(non_none, dim=1) if non_none else None
            elif spec.cat == "cat_last":
                packed[spec.arg] = torch.cat(non_none, dim=-1) if non_none else None
            elif spec.cat == "cat0":
                if not non_none:
                    packed[spec.arg] = None
                elif isinstance(non_none[0], torch.Tensor):
                    packed[spec.arg] = torch.cat(non_none, dim=0)
                else:
                    flat: list[Any] = []
                    for item in non_none:
                        if isinstance(item, list):
                            flat.extend(item)
                        else:
                            flat.append(item)
                    packed[spec.arg] = flat if flat else None
            elif spec.cat == "cu":
                if len(non_none) != len(values):
                    packed[spec.arg] = None
                else:
                    cu_offsets: list[torch.Tensor] = []
                    for cu in non_none:
                        cu_offsets.append(cu if not cu_offsets else (cu + cu_offsets[-1][-1])[1:])
                    packed[spec.arg] = torch.cat(cu_offsets, dim=0)
            elif spec.cat == "max":
                packed[spec.arg] = max(values)
            elif spec.cat == "sum":
                packed[spec.arg] = sum(values)
            elif spec.cat == "or":
                packed[spec.arg] = any(values)
            elif spec.cat == "extend":
                extended: list[Any] = []
                for item in non_none:
                    extended.extend(item)
                packed[spec.arg] = extended if extended else None
            elif spec.cat == "mm":
                packed[spec.arg] = (
                    torch.cat(
                        [cls._pack_mm_token_type_ids(ctx, mm_reference) for ctx in sequence_context_list],  # type: ignore[arg-type]
                        dim=-1,
                    )
                    if mm_reference is not None
                    else None
                )
            elif spec.cat == "list":
                packed[spec.arg] = non_none if non_none else None

        # extras 按键并集合并：缺 key 的分段仅在类型声明 fill_missing 时补齐，否则保持严格报错。
        extra_keys = sorted({k for ctx in sequence_context_list for k in ctx.extras})
        extras: dict[str, ContextExtra] = {}
        for key in extra_keys:
            ref_extra = next(ctx.extras[key] for ctx in sequence_context_list if key in ctx.extras)
            extra_cls: Any = type(ref_extra)
            if any(type(ctx.extras[key]) is not extra_cls for ctx in sequence_context_list if key in ctx.extras):
                raise TypeError(f"SequenceContext.cat requires matching ContextExtra types for key {key!r}")
            if all(key in ctx.extras for ctx in sequence_context_list):
                items = [ctx.extras[key] for ctx in sequence_context_list]
            else:
                fill_fn = getattr(extra_cls, "fill_missing", None)
                if fill_fn is None:
                    raise ValueError("SequenceContext.cat requires matching extras keys across packed contexts")
                items = [
                    ctx.extras[key] if key in ctx.extras else fill_fn(ctx, ref_extra) for ctx in sequence_context_list
                ]
            extras[key] = extra_cls.cat(items, list(sequence_context_list))
        packed["extras"] = extras
        return cls(**packed)

    @classmethod
    def from_list(cls, sequence_context_list: Sequence[SequenceContext]) -> Self:
        """Concatenate a sequence of contexts (alias entry for ``cat``).

        Args:
            sequence_context_list (Sequence[SequenceContext]): Contexts to concatenate.

        Returns:
            Self: Packed context.
        """
        return cls.cat(sequence_context_list)

    def get_extra(self, key: str, expected_type: type[PayloadT]) -> PayloadT | None:
        """Read a typed private payload from ``extras``, failing fast on type
        mismatch.

        Args:
            key (str): Extra key.
            expected_type (type[PayloadT]): Expected payload class.

        Returns:
            PayloadT | None: Stored payload, or ``None`` if absent.
        """
        val = self.extras.get(key)
        if val is not None and not isinstance(val, expected_type):
            raise TypeError(
                f"SequenceContext.extras[{key!r}] expected {expected_type.__name__}, got {type(val).__name__}"
            )
        return cast(PayloadT | None, val)

    def with_extra(self, key: str, value: ContextExtra) -> Self:
        """Return a shallow copy with ``extras[key] = value`` (source context
        is unchanged).

        Args:
            key (str): Extra key.
            value (ContextExtra): Payload implementing the ``ContextExtra`` protocol.

        Returns:
            Self: New context carrying the updated ``extras`` dict.
        """
        return self.copy(extras={**self.extras, key: value})

    @property
    def mask(self) -> torch.BoolTensor:
        mask: torch.BoolTensor
        if self.input_ids is not None:
            mask = cast(torch.BoolTensor, torch.ones_like(self.input_ids, dtype=torch.bool))
        else:
            assert self.inputs_embeds is not None, "input_ids or inputs_embeds must be provided"
            # NOTE:
            # In some distributed / optimization settings, inputs_embeds can be a tensor
            # whose .storage() has size 0 (fake / sharded view), which breaks operations
            # like torch.ones_like that rely on the underlying storage layout.
            # Here we only care about the (batch, seq_len) shape, so construct the mask
            # directly from the logical shape instead of using ones_like on the tensor.
            seq_shape = self.inputs_embeds.shape[:-1]
            mask = cast(
                torch.BoolTensor,
                torch.ones(seq_shape, dtype=torch.bool, device=self.inputs_embeds.device),
            )
        if self.num_padding > 0:
            mask[..., -self.num_padding :] = False
        return mask

    @property
    def seq_lens_q(self) -> torch.LongTensor:
        return self.cu_seq_lens_q[1:] - self.cu_seq_lens_q[:-1]  # type: ignore

    @property
    def seq_lens_k(self) -> torch.LongTensor:
        return self.cu_seq_lens_k[1:] - self.cu_seq_lens_k[:-1]  # type: ignore

    @property
    def local_raw_input_ids(self) -> torch.LongTensor | None:
        """Cached full ``input_ids`` already available on this rank without
        triggering SP communication."""
        return self._raw_input_ids

    @property
    def raw_input_ids(self) -> torch.LongTensor | None:
        """Full (un-split) input_ids across all SP ranks.

        In non-SP mode, returns ``input_ids`` directly. In SP mode, returns the
        pre-stored full tensor if available; otherwise triggers an allgather and
        caches the result for subsequent calls.

        Returns:
            torch.LongTensor | None: The full input_ids tensor, or ``None`` if
                ``input_ids`` is ``None``.
        """
        if self._raw_input_ids is not None:
            return self._raw_input_ids
        if self.sequence_parallel_mesh is None or self.sequence_parallel_mesh.size() == 1:
            return self.input_ids
        assert self.input_ids is not None
        gathered = gather_for_sequence_parallel(
            self.input_ids, dim=1, sp_group=self.sequence_parallel_mesh.get_group()
        )
        self._raw_input_ids = cast(torch.LongTensor, gathered)
        return self._raw_input_ids

    @property
    def raw_inputs_embeds(self) -> torch.FloatTensor | None:
        """Full (un-split) inputs_embeds across all SP ranks.

        In non-SP mode, returns ``inputs_embeds`` directly. In SP mode, triggers
        a single allgather on first access and caches the result for subsequent
        calls, so the communication cost is paid at most once.

        Returns:
            torch.FloatTensor | None: The full inputs_embeds tensor, or ``None`` if
                ``inputs_embeds`` is ``None``.
        """
        if self._raw_inputs_embeds is not None:
            return self._raw_inputs_embeds
        if self.inputs_embeds is None:
            return None
        if self.sequence_parallel_mesh is None or self.sequence_parallel_mesh.size() == 1:
            return self.inputs_embeds
        # MTP rolls these embeddings to construct its future-token input. Unlike
        # integer input_ids, this gather must reduce-scatter gradients back to
        # their owners, including gradients crossing an SP shard boundary.
        gathered = all_gather_tensor_autograd(
            self.inputs_embeds.contiguous(), gather_dim=1, group=self.sequence_parallel_mesh
        )
        self._raw_inputs_embeds = cast(torch.FloatTensor, gathered)
        return self._raw_inputs_embeds

    def clear_raw_inputs_embeds_cache(self) -> None:
        """Drop the cached SP-gathered full embeddings while preserving
        autograd edges."""
        self._raw_inputs_embeds = None

    @property
    def raw_position_ids(self) -> torch.LongTensor | None:
        """Full (un-split) position_ids across all SP ranks.

        Returns:
            torch.LongTensor | None: The full position_ids tensor.
        """
        raise NotImplementedError("raw_position_ids is not yet implemented")

    @property
    def raw_rollout_routed_experts(self) -> torch.Tensor | None:
        """Full (un-split) rollout_routed_experts across all SP ranks.

        Returns:
            torch.Tensor | None: The full rollout_routed_experts tensor.
        """
        raise NotImplementedError("raw_rollout_routed_experts is not yet implemented")

    # TODO: 暂时没有用到，可能要删掉
    def chunk(self, num_chunks: int) -> list[Self]:
        n = self.seq_lens_q.numel()
        assert n // num_chunks
        n_per_chunk = n // num_chunks

        q_lens_chunks = torch.chunk(self.seq_lens_q, chunks=num_chunks, dim=0)
        k_lens_chunks = torch.chunk(self.seq_lens_k, chunks=num_chunks, dim=0)

        lens_per_chunk = [chunk.sum() for chunk in q_lens_chunks]
        input_ids_chunks = torch.split(self.input_ids, lens_per_chunk, dim=1)  # type: ignore

        attn_meta_list: list[Self] = []
        for i in range(num_chunks):
            if self.block_table is not None:
                block_table = self.block_table[i * n_per_chunk : (i + 1) * n_per_chunk]
            else:
                block_table = None
            # fmt: off
            _meta = self.__class__(
                input_ids=input_ids_chunks[i],  # type: ignore
                cu_seq_lens_q=self.cu_seq_lens_q[i * n_per_chunk : (i + 1) * n_per_chunk + 1] - self.cu_seq_lens_q[i * n_per_chunk],  # type: ignore
                cu_seq_lens_k=self.cu_seq_lens_k[i * n_per_chunk : (i + 1) * n_per_chunk + 1] - self.cu_seq_lens_k[i * n_per_chunk],  # type: ignore
                max_length_q=q_lens_chunks[i].max(), # type: ignore
                max_length_k=k_lens_chunks[i].max(), # type: ignore
                block_table=block_table,
                device=self.device,
                sequence_parallel_mesh=self.sequence_parallel_mesh,
            )
            # fmt: on
            attn_meta_list.append(_meta)
        return attn_meta_list

    def set_sp_mesh(self, sp_mesh: DeviceMesh) -> Self:
        """Set the sequence parallel mesh."""
        self.sequence_parallel_mesh = sp_mesh
        self._sp_rank = sp_mesh.get_local_rank()
        return self

    def copy(self, **overrides: Any) -> Self:
        """Create a shallow copy of the SequenceContext with optional attribute
        overrides.

        Args:
            overrides (Any): Keyword arguments overriding constructor fields. Overriding ``input_ids`` or
                ``inputs_embeds`` invalidates the matching raw cache unless explicitly supplied.

        Returns:
            Self: A new SequenceContext instance with copied fields and a shallow-copied ``extras`` dict.
        """
        payload = self.data
        if "input_ids" in overrides and "raw_input_ids" not in overrides:
            payload["raw_input_ids"] = None
        if "inputs_embeds" in overrides and "raw_inputs_embeds" not in overrides:
            payload["raw_inputs_embeds"] = None
        if "cu_seq_lens_q" in overrides and "cu_seq_lens_q_cpu" not in overrides:
            payload["cu_seq_lens_q_cpu"] = None
        # 非 SP 上下文 num_padding 被覆盖且未显式传 raw_num_padding 时，重置 None 让 __init__ 与 num_padding 对齐；
        # SP 分片上 num_padding 只是本 rank 尾部掩码，不能覆盖全局 raw_num_padding。
        sp_mesh = overrides.get("sequence_parallel_mesh", self.sequence_parallel_mesh)
        if (
            "num_padding" in overrides
            and "raw_num_padding" not in overrides
            and (sp_mesh is None or sp_mesh.size() <= 1)
        ):
            payload["raw_num_padding"] = None
        payload.update(overrides)
        return self.__class__(**payload)

    def to(self, device: torch.device | str) -> Self:
        """Move tensors to ``device`` in place according to each field's
        transfer policy.

        ``pixel_values``, ``pixel_values_videos``, ``image_grid_thw``, and ``video_grid_thw`` intentionally stay on
        CPU so Vision SP sharding can slice full-batch media before paying H2D cost and vision towers/splicers can
        read grid metadata without D2H syncs; NPU keeps ``cu_seq_lens_q/k`` on CPU with shared identity.

        Args:
            device (torch.device | str): The target device to move tensors to.

        Returns:
            Self: The same context instance with tensors moved according to policy.
        """
        is_npu = device == "npu" or (isinstance(device, torch.device) and device.type == "npu")
        shared_cu_seq_lens = self.cu_seq_lens_q is not None and self.cu_seq_lens_q is self.cu_seq_lens_k
        for spec in self._FIELD_REGISTRY:
            val = getattr(self, spec.attr_name)
            if val is None or spec.transfer in ("meta", "keep_cpu_for_sp"):
                continue
            if spec.transfer == "unless_offloaded":
                if not self.offload_rollout_routed_experts and hasattr(val, "to"):
                    setattr(self, spec.attr_name, val.to(device))
                continue
            if spec.transfer == "npu_cpu":
                if spec.attr_name == "cu_seq_lens_k" and shared_cu_seq_lens:
                    continue
                moved = val.cpu() if is_npu else val.to(device)
                setattr(self, spec.attr_name, moved)
                if spec.attr_name == "cu_seq_lens_q":
                    if shared_cu_seq_lens:
                        self.cu_seq_lens_k = moved
                    if moved.device.type == "cpu":
                        self.cu_seq_lens_q_cpu = moved
                continue
            if hasattr(val, "to"):
                setattr(self, spec.attr_name, val.to(device))

        self.extras = {key: extra.to(device) for key, extra in self.extras.items()}
        self.device = device
        return self

    @property
    def data(self) -> dict[str, Any]:
        """Export fields as a constructor-compatible dictionary (round-trips
        via ``SequenceContext(**ctx.data)``).

        Returns:
            dict[str, Any]: Mapping from constructor keyword names to current field values.
        """
        out = {spec.arg: getattr(self, spec.attr_name) for spec in self._FIELD_REGISTRY}
        out["extras"] = dict(self.extras)
        return out

    @classmethod
    def _pack_mm_token_type_ids(cls, seq_ctx: SequenceContext, mm_reference: torch.Tensor) -> torch.Tensor:
        if seq_ctx.input_ids is not None:
            token_shape = seq_ctx.input_ids.shape
        elif seq_ctx.inputs_embeds is not None:
            token_shape = seq_ctx.inputs_embeds.shape[:-1]
        else:
            raise ValueError("Packing modality IDs requires input_ids or inputs_embeds for every sequence")

        local_mm_token_type_ids = seq_ctx.mm_token_type_ids
        if local_mm_token_type_ids is None:
            if seq_ctx.pixel_values is not None or seq_ctx.pixel_values_videos is not None:
                raise ValueError("Cannot pack a visual sequence without mm_token_type_ids")
            # 纯文本和 padding 也占 token 位置，按该段完整长度补文本模态标记。
            # 保留这些位置，才能让拼接后的模态标记与 input_ids/inputs_embeds 同长、同序。
            return mm_reference.new_full(token_shape, cls.TEXT_MODALITY_ID)
        if local_mm_token_type_ids.shape != token_shape:
            raise ValueError(
                f"mm_token_type_ids shape {local_mm_token_type_ids.shape} does not match token shape {token_shape}"
            )
        return local_mm_token_type_ids
