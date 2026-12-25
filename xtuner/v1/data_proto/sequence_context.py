# Copyright (c) OpenMMLab. All rights reserved.
from typing import Literal, NamedTuple, cast

import torch
from torch.distributed._functional_collectives import all_gather_tensor_autograd
from torch.distributed.device_mesh import DeviceMesh
from typing_extensions import Self

from .utils import gather_for_sequence_parallel, pad_to_multiple_of, split_for_sequence_parallel


class _TokenTypeFieldSpec(NamedTuple):
    attr: Literal["mm_token_type_ids", "token_types"]
    text_value: int


_TOKEN_TYPE_FIELDS: tuple[_TokenTypeFieldSpec, ...] = (
    _TokenTypeFieldSpec("mm_token_type_ids", 0),  # GLM-5.3: 0=text, 1=image, 2=video
    _TokenTypeFieldSpec("token_types", -1),  # DeepSeek-V4.1: -1=text, 0..3=START/IMAGE/NEWLINE/END
)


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

    TEXT_MODALITY_ID = 0

    input_ids: torch.LongTensor | None  # shape (1, seq_len)
    cu_seq_lens_q: torch.IntTensor
    cu_seq_lens_k: torch.IntTensor
    cu_seq_lens_q_cpu: torch.IntTensor | None
    max_length_q: torch.Tensor
    max_length_k: torch.Tensor
    num_padding: int
    sequence_parallel_mesh: DeviceMesh | None
    block_table: torch.Tensor | None
    device: str | torch.device  # TODO: 这个地方有点乱，到处是 device
    position_ids: torch.LongTensor | None
    seq_idx: torch.IntTensor | None

    # Qwen3VL
    image_grid_thw: torch.Tensor | None
    deepstack_visual_embeds: list[torch.Tensor] | None
    visual_pos_masks: torch.Tensor | None
    # mllm model
    pixel_values: torch.FloatTensor | None
    inputs_embeds: torch.FloatTensor | None
    num_img_tokens: list[list[int]] | None

    # Glm53VL
    pixel_values_videos: torch.FloatTensor | None
    video_grid_thw: torch.Tensor | None
    mm_token_type_ids: torch.Tensor | None  # 0=text, 1=image, 2=video; same layout as input_ids.

    # DeepSeek-V4.1: official token_types (-1=text, 0=IMAGE_START, 1=IMAGE, 2=IMAGE_NEW_LINE, 3=IMAGE_END)
    token_types: torch.Tensor | None

    # moe routed_experts
    rollout_routed_experts: torch.Tensor | None
    offload_rollout_routed_experts: bool
    _rollout_routed_experts_sp_meta: tuple[int, int] | None

    # Private backing attributes for SP shard reconstruction
    _raw_input_ids: torch.LongTensor | None
    _raw_inputs_embeds: torch.FloatTensor | None
    _raw_mm_token_type_ids: torch.Tensor | None
    _shard_start: int
    _shard_size: int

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
        deepstack_visual_embeds: list[torch.Tensor] | None = None,
        visual_pos_masks: torch.Tensor | None = None,
        # mllm model
        pixel_values: torch.FloatTensor | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
        num_img_tokens: list[list[int]] | None = None,
        # Glm53VL
        pixel_values_videos: torch.FloatTensor | None = None,
        video_grid_thw: torch.Tensor | None = None,
        mm_token_type_ids: torch.Tensor | None = None,
        # DeepSeek-V4.1
        token_types: torch.Tensor | None = None,
        rollout_routed_experts: torch.Tensor | None = None,
        offload_rollout_routed_experts: bool = False,
        rollout_routed_experts_sp_meta: tuple[int, int] | None = None,
        # SP shard metadata: private, accessed via properties below
        raw_input_ids: torch.LongTensor | None = None,
        raw_inputs_embeds: torch.FloatTensor | None = None,
        raw_mm_token_type_ids: torch.Tensor | None = None,
        shard_start: int = 0,
        shard_size: int = 0,
        cu_seq_lens_q_cpu: torch.IntTensor | None = None,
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
        self.sequence_parallel_mesh = sequence_parallel_mesh
        self.block_table = block_table
        self.device = device
        self.position_ids = position_ids
        self.image_grid_thw = image_grid_thw
        self.deepstack_visual_embeds = deepstack_visual_embeds
        self.visual_pos_masks = visual_pos_masks
        self.pixel_values = pixel_values
        self.inputs_embeds = inputs_embeds
        self.num_img_tokens = num_img_tokens
        self.pixel_values_videos = pixel_values_videos
        self.video_grid_thw = video_grid_thw
        self.mm_token_type_ids = mm_token_type_ids
        self.token_types = token_types
        self.rollout_routed_experts = rollout_routed_experts
        self.offload_rollout_routed_experts = offload_rollout_routed_experts
        assert rollout_routed_experts_sp_meta is None or rollout_routed_experts is not None
        self._rollout_routed_experts_sp_meta = rollout_routed_experts_sp_meta
        self._raw_input_ids = raw_input_ids
        self._raw_inputs_embeds = raw_inputs_embeds
        self._raw_mm_token_type_ids = raw_mm_token_type_ids
        self._shard_start = shard_start
        self._shard_size = shard_size
        self.seq_idx = None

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

    @property
    def sp_rank(self):
        return self._sp_rank

    @property
    def shard_start(self) -> int:
        """Global position of this rank's first local token.

        ``split()`` keeps ``cu_seq_lens_q`` in **global** coordinates and records the local
        shard's offset here, so anything mapping local positions onto document boundaries must
        add it -- see :meth:`packed_causal_query_ranges`. ``0`` without sequence parallelism.
        """
        return self._shard_start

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
        input_ids: tuple[torch.LongTensor, ...],
        block_table: torch.Tensor | None = None,
        sp_mesh: DeviceMesh | None = None,
        device: str = "cuda",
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
        """This rank's shard of the row as a new context; the context itself is
        left as it is, so it can be split again.

        A context without ``input_ids`` has nothing to cut: its shard is a
        copy of it that remembers the mesh.
        """
        if sequence_parallel_mesh is None:
            sequence_parallel_mesh = self.sequence_parallel_mesh

        if sequence_parallel_mesh is None:
            assert self._rollout_routed_experts_sp_meta is None, (
                "Pre-sharded rollout_routed_experts requires a matching sequence_parallel_mesh in split()"
            )
            return self

        multiple_of = sequence_parallel_mesh.size()
        if self.input_ids is not None:
            pad_input_ids = pad_to_multiple_of(self.input_ids, 0, multiple_of, 1)
            sp_input_ids = cast(
                torch.LongTensor, split_for_sequence_parallel(pad_input_ids, dim=1, sp_mesh=sequence_parallel_mesh)
            )
            new_padding = pad_input_ids.numel() - self.input_ids.numel()
            if new_padding > 0:
                if self.num_padding > 0:
                    new_cu_seq_lens = self.cu_seq_lens_q.clone()
                    new_cu_seq_lens[-1] += new_padding
                else:
                    new_cu_seq_lens = torch.ones(self.cu_seq_lens_q.numel() + 1, dtype=torch.int32, device=self.device)
                    new_cu_seq_lens[: self.cu_seq_lens_q.numel()] = self.cu_seq_lens_q.clone()
                    new_cu_seq_lens[-1] = self.cu_seq_lens_q[-1] + new_padding
            else:
                new_cu_seq_lens = self.cu_seq_lens_q.clone()
            new_cu_seq_lens = cast(torch.IntTensor, new_cu_seq_lens)
            new_cu_seq_lens_cpu = self.cu_seq_lens_q_cpu
            if new_cu_seq_lens_cpu is not None and new_padding > 0:
                if self.num_padding > 0:
                    new_cu_seq_lens_cpu = cast(torch.IntTensor, new_cu_seq_lens_cpu.clone())
                    new_cu_seq_lens_cpu[-1] += new_padding
                else:
                    new_cu_seq_lens_cpu = cast(
                        torch.IntTensor, torch.cat((new_cu_seq_lens_cpu, new_cu_seq_lens_cpu[-1:] + new_padding))
                    )
            lengths = (
                new_cu_seq_lens_cpu[1:] - new_cu_seq_lens_cpu[:-1]
                if new_cu_seq_lens_cpu is not None
                else self.seq_lens_q
            )
            new_max_length = cast(int, max(lengths.max().item(), new_padding))
            num_non_padding = self.input_ids.shape[1] - self.num_padding
            start = sp_input_ids.shape[1] * sequence_parallel_mesh.get_local_rank()
            end = start + sp_input_ids.shape[1]
            sp_num_padding = max(0, min(sp_input_ids.shape[1], end - num_non_padding))
            shard_size = sp_input_ids.shape[1]
            position_ids = self.position_ids

            if self.position_ids is not None:
                pad_position_ids = pad_to_multiple_of(self.position_ids, 0, multiple_of, -1)
                position_ids = cast(
                    torch.LongTensor,
                    split_for_sequence_parallel(pad_position_ids, dim=-1, sp_mesh=sequence_parallel_mesh),
                )

            split_type_fields = self._split_token_type_fields(multiple_of, sequence_parallel_mesh)

            sp_rollout_routed_experts = self.rollout_routed_experts
            sp_routed_meta: tuple[int, int] | None = None
            if sp_rollout_routed_experts is not None:
                assert isinstance(sp_rollout_routed_experts, torch.Tensor), (
                    f"rollout_routed_experts must be a tensor, but got {type(sp_rollout_routed_experts)}"
                )
                expected_meta = (multiple_of, sequence_parallel_mesh.get_local_rank())
                if self._rollout_routed_experts_sp_meta is not None:
                    assert self._rollout_routed_experts_sp_meta == expected_meta, (
                        f"Pre-sharded rollout_routed_experts SP meta {self._rollout_routed_experts_sp_meta} "
                        f"!= expected {expected_meta}"
                    )
                    assert sp_rollout_routed_experts.size(0) == shard_size, (
                        f"Pre-sharded rollout_routed_experts.size(0) {sp_rollout_routed_experts.size(0)} "
                        f"!= SP shard_size {shard_size}"
                    )
                    sp_routed_meta = expected_meta
                else:
                    pad_rollout_routed_experts = pad_to_multiple_of(sp_rollout_routed_experts, 0, multiple_of, 0)
                    sp_rollout_routed_experts = split_for_sequence_parallel(
                        pad_rollout_routed_experts, dim=0, sp_mesh=sequence_parallel_mesh
                    )
                    sp_routed_meta = expected_meta if multiple_of > 1 else None
            else:
                assert self._rollout_routed_experts_sp_meta is None, (
                    "Pre-sharded rollout_routed_experts metadata set without rollout_routed_experts"
                )

            sp_seq_ctx = self.__class__(
                input_ids=sp_input_ids,
                cu_seq_lens_q=new_cu_seq_lens,
                cu_seq_lens_k=new_cu_seq_lens,
                cu_seq_lens_q_cpu=new_cu_seq_lens_cpu,
                max_length_q=new_max_length,
                max_length_k=new_max_length,
                num_padding=sp_num_padding,
                position_ids=position_ids,
                block_table=self.block_table,
                device=sp_input_ids.device,
                sequence_parallel_mesh=sequence_parallel_mesh,
                pixel_values=self.pixel_values,
                image_grid_thw=self.image_grid_thw,
                inputs_embeds=self.inputs_embeds,
                num_img_tokens=self.num_img_tokens,
                pixel_values_videos=self.pixel_values_videos,
                video_grid_thw=self.video_grid_thw,
                mm_token_type_ids=split_type_fields["mm_token_type_ids"],
                token_types=split_type_fields["token_types"],
                rollout_routed_experts=sp_rollout_routed_experts,
                offload_rollout_routed_experts=self.offload_rollout_routed_experts,
                rollout_routed_experts_sp_meta=sp_routed_meta,
                raw_input_ids=cast(torch.LongTensor, pad_input_ids),
                raw_mm_token_type_ids=split_type_fields.get("raw_mm_token_type_ids"),
                shard_start=start,
                shard_size=shard_size,
            )
            return sp_seq_ctx
        else:
            assert self._rollout_routed_experts_sp_meta is None, (
                "Pre-sharded rollout_routed_experts requires input_ids in split()"
            )
            # Nothing to cut: the shard is a copy of the row that remembers the mesh and its rank in it.
            return self.copy().set_sp_mesh(sequence_parallel_mesh)

    @classmethod
    def cat(cls, sequence_context_list: list["SequenceContext"]) -> "SequenceContext":
        packed_input_ids: list[torch.Tensor] = []
        cu_seq_lens_q: list[torch.IntTensor] = []
        cu_seq_lens_k: list[torch.IntTensor] = []
        max_length_q = 0
        max_length_k = 0
        num_padding = 0
        device = []
        inputs_embeds = []

        pixel_values: list | torch.Tensor | None
        pixel_values = []

        image_grid_thw = []
        num_img_tokens = []
        position_ids = []
        rollout_routed_experts = []
        offload_rollout_routed_experts = False

        pixel_values_videos: list | torch.Tensor | None
        pixel_values_videos = []
        video_grid_thw = []
        packed_type_fields = cls._cat_token_type_fields(sequence_context_list)

        for seq_ctx in sequence_context_list:
            assert seq_ctx.sequence_parallel_mesh is None
            assert seq_ctx._rollout_routed_experts_sp_meta is None
            if seq_ctx.input_ids is not None:
                packed_input_ids.append(seq_ctx.input_ids)
            cu_seq_lens_q.append(
                seq_ctx.cu_seq_lens_q  # type: ignore
                if len(cu_seq_lens_q) == 0
                else (seq_ctx.cu_seq_lens_q + cu_seq_lens_q[-1][-1])[1:]
            )
            cu_seq_lens_k.append(
                seq_ctx.cu_seq_lens_k  # type: ignore
                if len(cu_seq_lens_k) == 0
                else (seq_ctx.cu_seq_lens_k + cu_seq_lens_k[-1][-1])[1:]
            )
            max_length_q = max(max_length_q, seq_ctx.max_length_q)  # type: ignore[call-overload]
            max_length_k = max(max_length_k, seq_ctx.max_length_k)  # type: ignore[call-overload]
            num_padding += seq_ctx.num_padding
            device.append(torch.device(seq_ctx.device))
            if seq_ctx.inputs_embeds is not None:
                inputs_embeds.append(seq_ctx.inputs_embeds)
            if seq_ctx.pixel_values is not None:
                pixel_values.append(seq_ctx.pixel_values)
            if seq_ctx.image_grid_thw is not None:
                image_grid_thw.append(seq_ctx.image_grid_thw)
            if seq_ctx.num_img_tokens is not None:
                num_img_tokens.extend(seq_ctx.num_img_tokens)
            if seq_ctx.pixel_values_videos is not None:
                pixel_values_videos.append(seq_ctx.pixel_values_videos)
            if seq_ctx.video_grid_thw is not None:
                video_grid_thw.append(seq_ctx.video_grid_thw)
            if seq_ctx.rollout_routed_experts is not None:
                rollout_routed_experts.append(seq_ctx.rollout_routed_experts)
            offload_rollout_routed_experts = offload_rollout_routed_experts or seq_ctx.offload_rollout_routed_experts
            position_ids.append(seq_ctx.position_ids)
        assert len(set(device)) == 1, f"All sequence contexts must be on the same device. Got {set(device)}"

        if pixel_values:
            if isinstance(pixel_values[0], torch.Tensor):
                pixel_values = torch.cat(pixel_values, dim=0)
        else:
            pixel_values = None

        if pixel_values_videos:
            if isinstance(pixel_values_videos[0], torch.Tensor):
                pixel_values_videos = torch.cat(pixel_values_videos, dim=0)
        else:
            pixel_values_videos = None

        return cls(
            input_ids=torch.cat(packed_input_ids, dim=1) if len(packed_input_ids) > 0 else None,  # type: ignore
            cu_seq_lens_q=torch.cat(cu_seq_lens_q, dim=0),  # type: ignore
            cu_seq_lens_k=torch.cat(cu_seq_lens_k, dim=0),  # type: ignore
            max_length_q=max_length_q,
            max_length_k=max_length_k,
            num_padding=num_padding,
            device=device[0],
            inputs_embeds=torch.cat(inputs_embeds, dim=1) if inputs_embeds else None,  # type: ignore
            pixel_values=pixel_values,  # type: ignore
            image_grid_thw=torch.cat(image_grid_thw, dim=0) if image_grid_thw else None,  # type: ignore
            num_img_tokens=num_img_tokens if num_img_tokens else None,
            pixel_values_videos=pixel_values_videos,  # type: ignore
            video_grid_thw=torch.cat(video_grid_thw, dim=0) if video_grid_thw else None,  # type: ignore
            mm_token_type_ids=packed_type_fields["mm_token_type_ids"],
            token_types=packed_type_fields["token_types"],
            position_ids=torch.cat(position_ids, dim=-1) if position_ids else None,  # type: ignore
            rollout_routed_experts=rollout_routed_experts if len(rollout_routed_experts) > 0 else None,  # type: ignore
            offload_rollout_routed_experts=offload_rollout_routed_experts,
        )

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
    def raw_mm_token_type_ids(self) -> torch.Tensor | None:
        """The token types of the whole row, split and padding included.

        In non-SP mode, returns ``mm_token_type_ids`` directly. In SP mode, returns the types
        the split kept before cutting the row, or gathers them from the ranks when the context
        arrived shard by shard; ``None`` when the row has none.

        Returns:
            torch.Tensor | None: The token types of the whole row, or ``None`` when there are none.
        """
        if self._raw_mm_token_type_ids is not None:
            return self._raw_mm_token_type_ids
        if self.mm_token_type_ids is None:
            return None
        if self.sequence_parallel_mesh is None or self.sequence_parallel_mesh.size() == 1:
            return self.mm_token_type_ids
        # A context rebuilt from a shard (`SequenceContext(**ctx.data)` and friends) arrives with
        # the types of its shard only: gather the row back, as raw_input_ids does.
        gathered = gather_for_sequence_parallel(
            self.mm_token_type_ids, dim=1, sp_group=self.sequence_parallel_mesh.get_group()
        )
        self._raw_mm_token_type_ids = gathered
        return self._raw_mm_token_type_ids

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
            if self.block_table:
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

    def set_rollout_routed_experts(
        self,
        routed_experts: torch.Tensor | None,
        *,
        sp_meta: tuple[int, int] | None = None,
    ) -> None:
        """Update rollout_routed_experts and its SP shard metadata together."""
        assert sp_meta is None or routed_experts is not None
        self.rollout_routed_experts = routed_experts
        self._rollout_routed_experts_sp_meta = sp_meta

    def copy(self, **overrides) -> Self:
        """Create a shallow copy of the SequenceContext with optional attribute
        overrides.

        Args:
            **overrides: Keyword arguments to override specific attributes in the copy.

        Returns:
            Self: A new SequenceContext instance with copied attributes.
        """
        return self.__class__(
            input_ids=overrides.get("input_ids", self.input_ids),
            cu_seq_lens_q=overrides.get("cu_seq_lens_q", self.cu_seq_lens_q),
            cu_seq_lens_k=overrides.get("cu_seq_lens_k", self.cu_seq_lens_k),
            cu_seq_lens_q_cpu=overrides.get(
                "cu_seq_lens_q_cpu", self.cu_seq_lens_q_cpu if "cu_seq_lens_q" not in overrides else None
            ),
            max_length_q=overrides.get("max_length_q", self.max_length_q),
            max_length_k=overrides.get("max_length_k", self.max_length_k),
            num_padding=overrides.get("num_padding", self.num_padding),
            sequence_parallel_mesh=overrides.get("sequence_parallel_mesh", self.sequence_parallel_mesh),
            block_table=overrides.get("block_table", self.block_table),
            device=overrides.get("device", self.device),
            position_ids=overrides.get("position_ids", self.position_ids),
            image_grid_thw=overrides.get("image_grid_thw", self.image_grid_thw),
            deepstack_visual_embeds=overrides.get("deepstack_visual_embeds", self.deepstack_visual_embeds),
            visual_pos_masks=overrides.get("visual_pos_masks", self.visual_pos_masks),
            pixel_values=overrides.get("pixel_values", self.pixel_values),
            inputs_embeds=overrides.get("inputs_embeds", self.inputs_embeds),
            num_img_tokens=overrides.get("num_img_tokens", self.num_img_tokens),
            pixel_values_videos=overrides.get("pixel_values_videos", self.pixel_values_videos),
            video_grid_thw=overrides.get("video_grid_thw", self.video_grid_thw),
            mm_token_type_ids=overrides.get("mm_token_type_ids", self.mm_token_type_ids),
            token_types=overrides.get("token_types", self.token_types),
            rollout_routed_experts=overrides.get("rollout_routed_experts", self.rollout_routed_experts),
            offload_rollout_routed_experts=overrides.get(
                "offload_rollout_routed_experts", self.offload_rollout_routed_experts
            ),
            rollout_routed_experts_sp_meta=overrides.get(
                "rollout_routed_experts_sp_meta",
                self._rollout_routed_experts_sp_meta if "rollout_routed_experts" not in overrides else None,
            ),
            raw_input_ids=overrides.get("raw_input_ids", self._raw_input_ids),
            raw_inputs_embeds=overrides.get("raw_inputs_embeds", self._raw_inputs_embeds),
            # The types of the whole row describe the types being replaced: an override drops
            # them, unless the caller says what the row's types now are.
            raw_mm_token_type_ids=overrides.get(
                "raw_mm_token_type_ids", None if "mm_token_type_ids" in overrides else self._raw_mm_token_type_ids
            ),
            shard_start=overrides.get("shard_start", self._shard_start),
            shard_size=overrides.get("shard_size", self._shard_size),
        )

    def to(self, device: torch.device | str):
        """Move all tensors in the context to the specified device.

        Args:
            device: The target device to move tensors to.

        Returns:
            Self: The context with tensors moved to the target device.
        """
        self.input_ids = self.input_ids.to(device)  # type: ignore
        # Keep shared training boundaries shared after transfer; the retained CPU
        # offsets then describe both query and key without a second GPU copy.
        shared_cu_seq_lens = self.cu_seq_lens_q is self.cu_seq_lens_k
        if device == "npu" or isinstance(device, torch.device) and device.type == "npu":
            self.cu_seq_lens_q = self.cu_seq_lens_q.cpu()  # type: ignore
            self.cu_seq_lens_k = self.cu_seq_lens_q if shared_cu_seq_lens else self.cu_seq_lens_k.cpu()  # type: ignore
        else:
            self.cu_seq_lens_q = self.cu_seq_lens_q.to(device)  # type: ignore
            self.cu_seq_lens_k = self.cu_seq_lens_q if shared_cu_seq_lens else self.cu_seq_lens_k.to(device)  # type: ignore
        if self.cu_seq_lens_q.device.type == "cpu":
            self.cu_seq_lens_q_cpu = self.cu_seq_lens_q

        if self.position_ids is not None and hasattr(self.position_ids, "to"):
            self.position_ids = self.position_ids.to(device)  # type: ignore

        if self.block_table is not None and hasattr(self.block_table, "to"):
            self.block_table = self.block_table.to(device)  # type: ignore

        #################################################################################################
        # Background:
        # `Trainer.fit` performs sequence-parallel slicing of the inputs. For text-only training this is
        # straightforward — just slice `input_ids`. For VL training, however, splitting `pixel_values` is
        # model-aware, so we deliberately do not slice it inside `SequenceContext`; the model handles it
        # downstream in its forward pass.

        # Given that, although `trainer` never slices `pixel_values`, it still calls `.to(device)` on it.
        # Because `pixel_values` here is the full, un-sliced tensor, image/video-heavy batches trigger a
        # single huge H2D — empirically up to 4–5 GB per step — which hurts both peak memory and step
        # time significantly. So we intentionally skip the device move here and keep `pixel_values` on
        # CPU; the model is responsible for moving its own slice to device after the SP split.

        # TODO: hardcoding this is obviously not a great fix. Leaving it to the next person to do better.

        # if self.pixel_values is not None and hasattr(self.pixel_values, "to"):
        #     self.pixel_values = self.pixel_values.to(device)  # type: ignore
        #################################################################################################

        if self.inputs_embeds is not None and hasattr(self.inputs_embeds, "to"):
            self.inputs_embeds = self.inputs_embeds.to(device)  # type: ignore

        if self.image_grid_thw is not None and hasattr(self.image_grid_thw, "to"):
            self.image_grid_thw = self.image_grid_thw.to(device)  # type: ignore

        if self.video_grid_thw is not None and hasattr(self.video_grid_thw, "to"):
            self.video_grid_thw = self.video_grid_thw.to(device)  # type: ignore

        for spec in _TOKEN_TYPE_FIELDS:
            value = getattr(self, spec.attr)
            if value is not None and hasattr(value, "to"):
                setattr(self, spec.attr, value.to(device))

        # The raw caches describe the same row as the tensors above: leaving them behind would hand
        # out a tensor of another device than the one the context says it is on.
        if self._raw_input_ids is not None:
            self._raw_input_ids = self._raw_input_ids.to(device)  # type: ignore
        if self._raw_inputs_embeds is not None:
            self._raw_inputs_embeds = self._raw_inputs_embeds.to(device)  # type: ignore[assignment]
        if self._raw_mm_token_type_ids is not None:
            self._raw_mm_token_type_ids = self._raw_mm_token_type_ids.to(device)  # type: ignore

        # pixel_values_videos intentionally stays on CPU, same rationale as pixel_values above.

        if (
            self.rollout_routed_experts is not None
            and not self.offload_rollout_routed_experts
            and hasattr(self.rollout_routed_experts, "to")
        ):
            self.rollout_routed_experts = self.rollout_routed_experts.to(device)  # type: ignore

        self.device = device

        return self

    @property
    def data(self) -> dict:
        """Export all attributes as a dictionary.

        Returns:
            dict: A dictionary containing all attributes of the SequenceContext.
        """
        return {
            "input_ids": self.input_ids,
            "cu_seq_lens_q": self.cu_seq_lens_q,
            "cu_seq_lens_k": self.cu_seq_lens_k,
            "cu_seq_lens_q_cpu": self.cu_seq_lens_q_cpu,
            "max_length_q": self.max_length_q,
            "max_length_k": self.max_length_k,
            "num_padding": self.num_padding,
            "sequence_parallel_mesh": self.sequence_parallel_mesh,
            "block_table": self.block_table,
            "device": self.device,
            "position_ids": self.position_ids,
            "image_grid_thw": self.image_grid_thw,
            "deepstack_visual_embeds": self.deepstack_visual_embeds,
            "visual_pos_masks": self.visual_pos_masks,
            "pixel_values": self.pixel_values,
            "inputs_embeds": self.inputs_embeds,
            "num_img_tokens": self.num_img_tokens,
            "pixel_values_videos": self.pixel_values_videos,
            "video_grid_thw": self.video_grid_thw,
            **{spec.attr: getattr(self, spec.attr) for spec in _TOKEN_TYPE_FIELDS},
            "rollout_routed_experts": self.rollout_routed_experts,
            "offload_rollout_routed_experts": self.offload_rollout_routed_experts,
            "rollout_routed_experts_sp_meta": self._rollout_routed_experts_sp_meta,
            # The shard's metadata: a context rebuilt from this dict is this rank's shard again, not a
            # row that starts at token zero.
            "raw_input_ids": self._raw_input_ids,
            "raw_inputs_embeds": self._raw_inputs_embeds,
            "raw_mm_token_type_ids": self._raw_mm_token_type_ids,
            "shard_start": self._shard_start,
            "shard_size": self._shard_size,
        }

    def _split_token_type_fields(
        self,
        multiple_of: int,
        sequence_parallel_mesh: DeviceMesh,
    ) -> dict[str, torch.Tensor | None]:
        result: dict[str, torch.Tensor | None] = {}
        for spec in _TOKEN_TYPE_FIELDS:
            value = getattr(self, spec.attr)
            if value is not None:
                # Must use the same pad/split as input_ids (§8.3): per-token types cannot be
                # re-derived from a local shard's boundary tokens alone.
                padded = pad_to_multiple_of(value, spec.text_value, multiple_of, -1)
                if spec.attr == "mm_token_type_ids":
                    result["raw_mm_token_type_ids"] = padded
                value = cast(
                    torch.Tensor,
                    split_for_sequence_parallel(padded, dim=-1, sp_mesh=sequence_parallel_mesh),
                )
            result[spec.attr] = value
        return result

    @classmethod
    def _cat_token_type_fields(cls, sequence_context_list: list["SequenceContext"]) -> dict[str, torch.Tensor | None]:
        result: dict[str, torch.Tensor | None] = {}
        for spec in _TOKEN_TYPE_FIELDS:
            reference = next(
                (getattr(ctx, spec.attr) for ctx in sequence_context_list if getattr(ctx, spec.attr) is not None),
                None,
            )
            if reference is not None:
                result[spec.attr] = torch.cat(
                    [cls._pack_type_field(ctx, spec, reference) for ctx in sequence_context_list], dim=-1
                )
            else:
                result[spec.attr] = None
        return result

    @classmethod
    def _pack_type_field(
        cls,
        seq_ctx: "SequenceContext",
        spec: _TokenTypeFieldSpec,
        reference: torch.Tensor,
    ) -> torch.Tensor:
        if seq_ctx.input_ids is not None:
            token_shape = seq_ctx.input_ids.shape
        elif seq_ctx.inputs_embeds is not None:
            token_shape = seq_ctx.inputs_embeds.shape[:-1]
        else:
            raise ValueError(f"Packing {spec.attr} requires input_ids or inputs_embeds for every sequence")

        local_types = getattr(seq_ctx, spec.attr)
        if local_types is None:
            if seq_ctx.pixel_values is not None or seq_ctx.pixel_values_videos is not None:
                raise ValueError(f"Cannot pack a visual sequence without {spec.attr}")
            # 纯文本和 padding 也占 token 位置，按该段完整长度补对应模型的文本标记值。
            return reference.new_full(token_shape, spec.text_value)
        if local_types.shape != token_shape:
            raise ValueError(f"{spec.attr} shape {local_types.shape} does not match token shape {token_shape}")
        return local_types
