"""Worker-local training batch: the single complete CPU sample source.

``TrainBatch`` owns the one-time next-token shift, the CPU sample records and the pack materialization round-trip. The
training worker only holds a ``TrainBatch | None``; roles and consumers borrow it through method arguments.
"""

from __future__ import annotations

import hashlib
from collections.abc import Hashable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Collection, Final, Iterator, Literal, Sequence, cast

import numpy as np
import ray
import torch
import torch.distributed as dist

from xtuner.v1.data_proto.rl_data import MM_PIXEL_FIELDS, RolloutState
from xtuner.v1.data_proto.sequence_context import SequenceContext
from xtuner.v1.model.base import TransformerConfig
from xtuner.v1.model.compose.base import BaseComposeConfig
from xtuner.v1.train.sp_batch_broadcast import broadcast_batch

from .compact_teacher_targets import CompactTeacherTargets
from .pack import RankPlan, TokenBatchProto, fold_tree_match_input_ids
from .routed_experts import (
    _build_routed_experts_shard,
    _language_cfg,
    _resolve_tree_pack_routed_experts,
    _RoutedExpertsPadding,
    _TreeRoutedExperts,
)
from .routed_experts import (
    _rollout_routed_experts_storage_dtype as _rollout_routed_experts_storage_dtype,
)
from .train_sample import TrainSample, get_train_seq_ctx


if TYPE_CHECKING:
    from torch.distributed.device_mesh import DeviceMesh

    from xtuner.v1.rl.distillation import DistillationConfig, DistillationTrainerAdapter

    from .worker import TrainBatchAttr


# One padded attention sequence per chunk: long all-padding packs must not become one
# 256K-512K FlashAttention call whose O(L^2) cost is pure waste.
PADDING_CHUNK_SIZE: Final = 1024
PositionLayout = Literal["2d", "mrope_3d"]
# Keys that always appear in a pack's loss-field dict (the value may be None). Empty
# scheduling packs mirror this set so every DP rank takes identical collective branches.
_ALWAYS_PRESENT_LOSS_KEYS: Final = ("shifted_labels", "advantages", "rollout_logprobs", "returns", "old_values")
# Optional fields that exist only when the batch enables them (controller-derived
# ``pack_loss_keys`` or the actor's teacher keys). Never synthesize zero tensors for
# disabled optional fields.
_BATCH_GATED_LOSS_KEYS: Final = frozenset(
    {"rollout_logprobs", "teacher_logprobs", "target_token_ids", "teacher_indices", "tool_protocol"}
)
# Critic target rows exist only when the batch collects them or a consumer asks for them.
_CRITIC_TARGET_LOSS_KEYS: Final = frozenset({"returns", "old_values"})
_VALID_LOSS_KEYS: Final = frozenset((*_ALWAYS_PRESENT_LOSS_KEYS, *_BATCH_GATED_LOSS_KEYS, "trial_grad_tokens"))
_TREE_PACK_LENGTH_LADDER: Final = (
    2048,
    3072,
    4096,
    6144,
    8192,
    12288,
    16384,
    24576,
    32768,
    49152,
    65536,
    98304,
    131072,
)


def select_tree_pack_length(num_real_tokens: int, *, pack_max_length: int, align: int) -> int:
    """Pick the coarse padded length bucket for one prefix-tree pack.

    Args:
        num_real_tokens (int): Unique real trie nodes of the pack.
        pack_max_length (int): Maximum pack capacity.
        align (int): Alignment multiple for the selected bucket.

    Returns:
        int: Coarse bucket length in ``[num_real_tokens, pack_max_length]`` aligned to ``align``
        when possible.
    """
    if type(num_real_tokens) is not int or num_real_tokens < 0:
        raise ValueError(f"num_real_tokens must be a non-negative int, got {num_real_tokens!r}")
    if type(pack_max_length) is not int or pack_max_length <= 0:
        raise ValueError(f"pack_max_length must be a positive int, got {pack_max_length!r}")
    if type(align) is not int or align <= 0:
        raise ValueError(f"align must be a positive int, got {align!r}")
    if num_real_tokens > pack_max_length:
        raise ValueError(f"num_real_tokens ({num_real_tokens}) exceeds pack_max_length ({pack_max_length})")
    target: int | None = None
    for bucket in _TREE_PACK_LENGTH_LADDER:
        if bucket >= num_real_tokens:
            target = bucket
            break
    if target is None:
        target = _TREE_PACK_LENGTH_LADDER[-1]
        use_half = True
        while target < num_real_tokens:
            target = target * 3 // 2 if use_half else target * 2
            use_half = not use_half
    rounded = ((target + align - 1) // align) * align
    if rounded <= pack_max_length:
        return rounded
    floor_aligned = (pack_max_length // align) * align
    if floor_aligned >= num_real_tokens:
        return floor_aligned
    return pack_max_length


def _sample_has_video(sample: TrainSample) -> bool:
    ctx = sample.seq_ctx
    return ctx.pixel_values_videos is not None or (ctx.video_grid_thw is not None and ctx.video_grid_thw.numel() > 0)


def _visual_token_spec(model_cfg: TransformerConfig | BaseComposeConfig | Any) -> tuple[int | None, int | None, int]:
    image_token_id = getattr(model_cfg, "image_token_id", None)
    video_token_id = getattr(model_cfg, "video_token_id", None)
    vision_cfg = getattr(model_cfg, "vision_config", None)
    merge_size = int(getattr(vision_cfg, "spatial_merge_size", 2)) if vision_cfg is not None else 2
    return (
        (int(image_token_id) if image_token_id is not None else None),
        (int(video_token_id) if video_token_id is not None else None),
        max(1, merge_size * merge_size),
    )


def _contiguous_mask_spans(mask: np.ndarray) -> list[tuple[int, int]]:
    if not bool(mask.any()):
        return []
    padded = np.concatenate(([False], mask, [False]))
    changes = np.flatnonzero(padded[1:] != padded[:-1])
    return [(int(changes[i]), int(changes[i + 1])) for i in range(0, len(changes), 2)]


def _hash_pixel_slice(pixels: torch.Tensor | np.ndarray, start: int, end: int) -> bytes:
    arr = pixels.detach().cpu().numpy() if isinstance(pixels, torch.Tensor) else np.asarray(pixels)
    part = np.ascontiguousarray(arr[start:end])
    return hashlib.blake2b(part.view(np.uint8).tobytes(), digest_size=16).digest()


def extract_image_spans_and_keys(
    input_ids_shifted: Sequence[int] | np.ndarray | torch.Tensor,
    *,
    pixel_values: Any,
    image_grid_thw: Any,
    mm_token_type_ids: Any = None,
    pixel_values_videos: Any = None,
    video_grid_thw: Any = None,
    image_token_id: int | None = None,
    video_token_id: int | None = None,
    merge_unit: int = 4,
    num_img_tokens: Any = None,
    prompt_length: int | None = None,
) -> list[tuple[int, int, Hashable, int]] | None:
    """Locate verified image placeholder spans and zero-I/O identity keys.

    Returns ``[]`` for pure-text samples, ``[(start, end, img_key, patches), ...]`` for
    image samples eligible for prefix-tree deduplication, or ``None`` when the sample
    must stay on linear LPT (videos or unverifiable span/grid alignment).
    """
    if pixel_values_videos is not None or (video_grid_thw is not None and np.asarray(video_grid_thw).size > 0):
        return None
    ids_arr = (
        input_ids_shifted.detach().cpu().numpy().reshape(-1)
        if isinstance(input_ids_shifted, torch.Tensor)
        else np.asarray(input_ids_shifted, dtype=np.int64).reshape(-1)
    )
    if mm_token_type_ids is None and video_token_id is not None and bool((ids_arr == video_token_id).any()):
        return None
    if pixel_values is None:
        if image_grid_thw is not None and np.asarray(image_grid_thw).size > 0:
            return None
        if num_img_tokens is not None:
            flat = [v for row in num_img_tokens for v in (row if isinstance(row, (list, tuple)) else [row])]
            if any(int(v) > 0 for v in flat):
                return None
        return []
    if image_grid_thw is None or merge_unit <= 0:
        return None
    grid = (
        image_grid_thw.detach().cpu().numpy()
        if isinstance(image_grid_thw, torch.Tensor)
        else np.asarray(image_grid_thw)
    )
    grid = np.asarray(grid, dtype=np.int64).reshape(-1, 3)
    num_imgs = int(grid.shape[0])
    if num_imgs == 0:
        return []

    patches_per_img = [int(t * h * w) for t, h, w in grid.tolist()]
    if any(p <= 0 or (p % merge_unit) != 0 for p in patches_per_img):
        return None
    expected_lens = [p // merge_unit for p in patches_per_img]

    num_edges = int(ids_arr.shape[0])
    if mm_token_type_ids is not None:
        mm_arr = (
            mm_token_type_ids.detach().cpu().numpy().reshape(-1)
            if isinstance(mm_token_type_ids, torch.Tensor)
            else np.asarray(mm_token_type_ids, dtype=np.int64).reshape(-1)
        )
        if mm_arr.shape[0] == num_edges:
            mm_prefix = mm_arr
        elif prompt_length is not None and 0 <= prompt_length <= num_edges and mm_arr.shape[0] == prompt_length:
            mm_prefix = mm_arr
        else:
            return None
        if bool((mm_prefix > 1).any()) or bool((mm_prefix < 0).any()):
            return None
        spans = _contiguous_mask_spans(mm_prefix == 1)
    elif image_token_id is not None:
        spans = _contiguous_mask_spans(ids_arr == image_token_id)
    else:
        return None

    if len(spans) != num_imgs or [e - s for s, e in spans] != expected_lens:
        return None

    px_source = (
        pixel_values[0] if isinstance(pixel_values, list) and len(pixel_values) == 1 and num_imgs > 1 else pixel_values
    )
    total_patches = sum(patches_per_img)
    out: list[tuple[int, int, Hashable, int]] = []
    patch_offset = 0
    for m, ((start, end), patches) in enumerate(zip(spans, patches_per_img)):
        grid_shape = tuple(int(v) for v in grid[m].tolist())
        key: Hashable
        if isinstance(px_source, list) and len(px_source) == num_imgs:
            elem = px_source[m]
            if hasattr(elem, "hex"):
                key = ("img_ref", elem.hex(), grid_shape)
            elif isinstance(elem, (torch.Tensor, np.ndarray)):
                if int(elem.shape[0]) != patches:
                    return None
                key = ("bytes", _hash_pixel_slice(elem, 0, patches), grid_shape)
            else:
                key = ("private", id(elem), m, grid_shape)
        elif hasattr(px_source, "hex"):
            key = ("sample_ref", px_source.hex(), m, grid_shape)
        elif isinstance(px_source, (torch.Tensor, np.ndarray)):
            if int(px_source.shape[0]) != total_patches:
                return None
            key = ("bytes", _hash_pixel_slice(px_source, patch_offset, patch_offset + patches), grid_shape)
        else:
            return None
        patch_offset += patches
        out.append((start, end, key, patches))
    return out


@dataclass(frozen=True)
class _SliceObjectRef:
    """Zero-copy patch-range view into a multi-image single Ray
    ``ObjectRef``."""

    ref: ray.ObjectRef
    patch_start: int
    patch_end: int


@dataclass(frozen=True)
class FullPack:
    """One internal CPU pack with unresolved refs kept off the public API."""

    indices: tuple[int, ...]
    lengths: tuple[int, ...]
    seq_ctx: SequenceContext
    loss_fields: dict[str, torch.Tensor | None]


@dataclass(frozen=True)
class PackSpec:
    """Immutable description of what one consumer needs from a training pack.

    Every role declares its exact requirements instead of resolving refs and moving
    tensors itself, so ``TrainBatch`` stays the single pack-materialization exit.

    Args:
        need_visual (bool): Resolve multimodal pixels and grids. False rejects samples
            carrying pixels and strips redundant modality metadata from pure-text samples.
        need_routed_experts (bool): Resolve MoE rollout routed experts. False drops them
            (critic and Teacher forwards route on their own).
        offload_rollout_routed_experts (bool): Keep the local routed-expert shard on CPU
            instead of moving it to ``device`` after the SP split.
        position_layout (Literal["2d", "mrope_3d"]): Position-id layout of dummy packs.
        loss_keys (tuple[str, ...] | None): Extra loss fields the consumer reads from every
            pack. ``()`` (default) materializes only ``shifted_labels``; ``None`` explicitly
            requests the batch's full loss-field set.
        require_teacher_targets (bool): Fail fast when a sample has no Teacher targets.
        sp_mesh (DeviceMesh | None): Sequence-parallel mesh, or None without SP.
        device (torch.device | str): Device the ready pack is moved to.
        dynamic_tree_pad_align (int | None): When set, prefix-tree packs pad to a coarse
            length bucket aligned to this multiple instead of full ``pack_max_length``; empty
            scheduling packs shrink to ``min(pack_max_length, dynamic_tree_pad_align)``.
            ``None`` keeps fixed ``pack_max_length`` padding.
    """

    need_visual: bool
    need_routed_experts: bool
    offload_rollout_routed_experts: bool = False
    position_layout: PositionLayout = "2d"
    loss_keys: tuple[str, ...] | None = ()
    require_teacher_targets: bool = False
    sp_mesh: DeviceMesh | None = None
    device: torch.device | str = "cuda"
    dynamic_tree_pad_align: int | None = None

    def __post_init__(self) -> None:
        if self.loss_keys is not None:
            unknown = set(self.loss_keys) - _VALID_LOSS_KEYS
            if unknown:
                raise ValueError(f"Unknown pack loss input keys: {sorted(unknown)}")
        if self.dynamic_tree_pad_align is not None and (
            type(self.dynamic_tree_pad_align) is not int or self.dynamic_tree_pad_align <= 0
        ):
            raise ValueError(f"dynamic_tree_pad_align must be a positive int, got {self.dynamic_tree_pad_align!r}")

    @classmethod
    def from_model_cfg(
        cls,
        model_cfg: TransformerConfig | BaseComposeConfig,
        *,
        need_routed_experts: bool = False,
        offload_rollout_routed_experts: bool = False,
        position_layout: PositionLayout = "2d",
        loss_keys: tuple[str, ...] | None = (),
        require_teacher_targets: bool = False,
        sp_mesh: DeviceMesh | None = None,
        device: torch.device | str = "cuda",
        dynamic_tree_pad_align: int | None = None,
    ) -> PackSpec:
        """Derive a pack spec from a role's model config.

        Composed models enable vision unless ``only_llm_forward`` is set. Consumers
        without vision always use 2D positions; other arguments pass through unchanged.
        """
        if isinstance(model_cfg, BaseComposeConfig):
            need_visual = not getattr(model_cfg, "only_llm_forward", False)
        elif isinstance(model_cfg, TransformerConfig):
            need_visual = False
        else:
            raise TypeError(
                f"PackSpec.from_model_cfg expects TransformerConfig or BaseComposeConfig, "
                f"got {type(model_cfg).__name__}"
            )
        if not need_visual:
            position_layout = "2d"
        return cls(
            need_visual=need_visual,
            need_routed_experts=need_routed_experts,
            offload_rollout_routed_experts=offload_rollout_routed_experts,
            position_layout=position_layout,
            loss_keys=loss_keys,
            require_teacher_targets=require_teacher_targets,
            sp_mesh=sp_mesh,
            device=device,
            dynamic_tree_pad_align=dynamic_tree_pad_align,
        )


@dataclass(frozen=True)
class ReadyPack:
    """One pack that is ready to be fed to a model forward.

    ``seq_ctx`` has every requested ref resolved, sits on ``PackSpec.device`` and is
    already split for sequence parallelism. ``loss_fields`` stay full-length on CPU so
    ``BaseLossConfig.build(..., like=seq_ctx)`` can shard them on CPU before moving the
    local slice to device.
    """

    indices: tuple[int, ...]
    seq_ctx: SequenceContext
    loss_fields: dict[str, torch.Tensor | None]
    lengths: tuple[int, ...]


class TrainBatch:
    """Own one local batch and expose only fully materialized ``ReadyPack``
    objects."""

    def __init__(
        self,
        states: list[RolloutState],
        rank_plan: RankPlan,
        attrs: TrainBatchAttr,
        teacher_adapter: DistillationTrainerAdapter,
        *,
        pack_max_length: int,
        model_cfg: TransformerConfig | BaseComposeConfig,
        teacher_loss_keys: list[str],
        distillation_config: DistillationConfig | None,
    ) -> None:
        self.plan = rank_plan
        self.attrs = attrs
        self.pack_max_length = pack_max_length
        self.model_cfg = model_cfg
        self.teacher_loss_keys = teacher_loss_keys
        self.distillation_config = distillation_config
        loss_config = None if distillation_config is None else distillation_config.loss_config
        self._teacher_ignore_idx = -100 if loss_config is None else loss_config.ignore_idx
        self._teacher_top_k = None if loss_config is None else loss_config.top_k
        self.tree_packing = bool(attrs.get("tree_packing", False))
        self._samples: list[TrainSample] = [
            self._build_sample(state, attrs["use_3d_position_ids"], teacher_adapter) for state in states
        ]
        if self.tree_packing:
            self._validate_tree_packing_batch()

        if "trial_supervised_tokens" in attrs:
            totals = attrs["trial_supervised_tokens"]
            for sample, index in zip(self._samples, rank_plan.global_indices, strict=True):
                if not 0 <= index < len(totals):
                    raise ValueError(f"Invalid global sample index {index} for trial_supervised_tokens")
                count = totals[index]
                if type(count) is not int or count < int(sample.shifted_labels.ne(-100).sum()):
                    raise ValueError(f"Invalid trial_supervised_tokens[{index}]={count!r}")

    def _validate_pad_to(self, *, total_tokens: int, pad_to: int | None, is_empty: bool) -> int:
        target_length = self.pack_max_length if pad_to is None else pad_to
        if type(target_length) is not int:
            raise ValueError(f"pad_to must be an int, got {type(target_length).__name__} ({target_length!r})")
        if target_length < total_tokens or target_length > self.pack_max_length:
            raise ValueError(f"pad_to ({target_length}) must be in [{total_tokens}, {self.pack_max_length}]")
        if is_empty and target_length == 0:
            return 1
        return target_length

    def _materialize_cpu(
        self,
        indices: tuple[int, ...],
        *,
        requested_keys: set[str] | None = None,
        pad_to: int | None = None,
        need_routed_experts: bool = False,
        dynamic_pad_align: int | None = None,
        sp_group: dist.ProcessGroup | None = None,
    ) -> FullPack:
        """Concatenate one pack's CPU samples and tail-pad it to capacity.

        Args:
            indices (tuple[int, ...]): Local sample indices of the pack.
            requested_keys (set[str] | None): Loss fields the consumer reads. ``None``
                keeps the batch's full field set; otherwise only ``shifted_labels`` and
                the requested keys are built. Standard keys that were not requested stay
                present with ``None`` so every rank keeps the same dict shape, while
                unrequested Teacher target keys are omitted and never expanded.
            pad_to (int | None): Optional packed length target within
                ``[sum(lengths), pack_max_length]`` (or ``[num_real_tokens, pack_max_length]``
                on a prefix-tree pack). Defaults to ``self.pack_max_length``.
                For an empty pack, ``pad_to=0`` is clamped to ``1``.
            need_routed_experts (bool): Whether the consumer requests MoE rollout routes.

        Returns:
            FullPack: The packed CPU sequence context and loss fields.
        """
        samples = [self._samples[index] for index in indices]
        lengths = tuple(sample.shifted_labels.shape[1] for sample in samples)
        total_tokens = sum(lengths)
        if self.tree_packing and len(samples) >= 2 and not any(_sample_has_video(sample) for sample in samples):
            target_length = self._validate_pad_to(total_tokens=0, pad_to=pad_to, is_empty=False)
            tree_pack = self._materialize_tree_pack(
                indices,
                samples,
                lengths,
                target_length,
                requested_keys=requested_keys,
                need_routed_experts=need_routed_experts,
                dynamic_pad_align=dynamic_pad_align,
                sp_group=sp_group,
            )
            if tree_pack is not None:
                return tree_pack
        if total_tokens > self.pack_max_length:
            raise ValueError(f"Pack tokens {total_tokens} exceed pack_max_length {self.pack_max_length}")
        target_length = self._validate_pad_to(total_tokens=total_tokens, pad_to=pad_to, is_empty=not samples)
        padding_len = target_length - total_tokens

        def _wanted(key: str) -> bool:
            return requested_keys is None or key in requested_keys

        fields: dict[str, torch.Tensor | None] = {}
        if samples:
            fields["shifted_labels"] = torch.cat([sample.shifted_labels for sample in samples], dim=1)
            if _wanted("advantages"):
                advantages = [sample.advantages for sample in samples]
                if any(value is None for value in advantages) and not all(value is None for value in advantages):
                    raise ValueError("advantages must be all-present or all-absent within a pack")
                if all(value is not None for value in advantages):
                    fields["advantages"] = torch.cat([cast(torch.Tensor, value) for value in advantages], dim=1)
                else:
                    fields["advantages"] = None
            else:
                fields["advantages"] = None
            if _wanted("rollout_logprobs"):
                rollout_logprobs = [sample.rollout_logprobs for sample in samples]
                if "rollout_logprobs" in self._loss_keys():
                    if not all(value is not None for value in rollout_logprobs):
                        raise ValueError("Required pack field rollout_logprobs must be present on every sample")
                    fields["rollout_logprobs"] = torch.cat(
                        [cast(torch.Tensor, value) for value in rollout_logprobs], dim=1
                    )
                else:
                    fields["rollout_logprobs"] = None
            else:
                fields["rollout_logprobs"] = None
            for name, attribute in (("returns", "returns"), ("old_values", "values")):
                if not _wanted(name):
                    fields[name] = None
                    continue
                rows = [getattr(sample, attribute) for sample in samples]
                if any(row is not None for row in rows) and not all(row is not None for row in rows):
                    raise ValueError(f"{name} must be all-present or all-absent within a pack")
                fields[name] = (
                    torch.cat([cast(torch.Tensor, row) for row in rows], dim=1)
                    if all(row is not None for row in rows)
                    else None
                )
            teacher_keys = [key for key in self.teacher_loss_keys if _wanted(key)]
            if teacher_keys:
                teacher_fields = [self._teacher_fields(sample, teacher_keys) for sample in samples]
                for key in teacher_keys:
                    values = [per_sample.get(key) for per_sample in teacher_fields]
                    if all(value is None for value in values):
                        # 该槽位由 Stage 3 Train Teacher 稍后写入；在写入之前的 pack 天然不带目标。
                        continue
                    if not all(value is not None for value in values):
                        raise ValueError(f"Required pack field {key} must be present on every sample: {key}")
                    fields[key] = torch.cat([cast(torch.Tensor, value) for value in values], dim=1)
        else:
            # Scheduling-only padding slot: the whole pack materializes as padding.
            fields = self._empty_loss_fields(padding_len, requested_keys=requested_keys)

        if samples and padding_len > 0:
            fields = {
                key: (
                    torch.cat([cast(torch.Tensor, value), self._padding_loss_input(key, padding_len)], dim=1)
                    if value is not None
                    else None
                )
                for key, value in fields.items()
            }

        if "trial_supervised_tokens" in self.attrs and _wanted("trial_grad_tokens"):
            # 每条 Trial 的监督 token 总数用于 sample 级归约，未监督位置清零。
            # 只有显式请求或默认全字段模式才生成,与空 pack 的 allowed_keys 判定保持一致。
            totals = self.attrs["trial_supervised_tokens"]
            counts = torch.zeros((1, target_length), dtype=torch.int32)
            offset = 0
            for index, length in zip(indices, lengths):
                counts[:, offset : offset + length] = totals[self.plan.global_indices[index]]
                offset += length
            labels = fields["shifted_labels"]
            assert labels is not None
            fields["trial_grad_tokens"] = counts.masked_fill_(labels.eq(-100), 0)

        seq_ctx_list = [sample.seq_ctx for sample in samples]
        pack_has_routes = (
            any(sample.seq_ctx.rollout_routed_experts is not None for sample in samples)
            if samples
            else bool(self.attrs["has_routed_experts"])
        )
        if padding_len > 0:
            seq_ctx_list.append(self._padding_seq_ctx(padding_len, with_routed_experts=pack_has_routes))
        seq_ctx = SequenceContext.cat(seq_ctx_list)
        assert seq_ctx.input_ids is not None
        seq_len = seq_ctx.input_ids.shape[1]
        for key, value in fields.items():
            if value is None:
                continue
            assert value.shape[1] == seq_len, f"{key}: {value.shape[1]} vs {seq_len}"
        return FullPack(indices=indices, lengths=lengths, seq_ctx=seq_ctx, loss_fields=fields)

    def pack(self, indices: Sequence[int], spec: PackSpec, *, pad_to: int | None = None) -> ReadyPack:
        """Materialize one fully resolved, device-placed and SP-split pack."""
        return self._materialize_pack(tuple(indices), spec, pad_to=pad_to)

    def iter_packs(
        self,
        pack_indices: Sequence[Sequence[int]],
        spec: PackSpec,
        *,
        pad_to: Sequence[int | None] | None = None,
    ) -> Iterator[ReadyPack]:
        """Materialize scheduled packs one at a time as ready forwards.

        Empty scheduling packs ``()`` materialize as full-length all-padding packs;
        they are never passed to ``SequenceContext.cat([])``.

        Args:
            pack_indices (Sequence[Sequence[int]]): Local sample indices of each pack.
            spec (PackSpec): The consumer's pack requirements.
            pad_to (Sequence[int | None] | None): Optional per-pack packed length targets
                aligned with ``pack_indices``; ``None`` keeps ``pack_max_length``.

        Yields:
            ReadyPack: Resolved, device-placed and SP-split packs.
        """
        if pad_to is not None and len(pad_to) != len(pack_indices):
            raise ValueError(f"pad_to has {len(pad_to)} entries but there are {len(pack_indices)} packs")
        for position, indices in enumerate(pack_indices):
            target_length = None if pad_to is None else pad_to[position]
            yield self.pack(indices, spec, pad_to=target_length)

    def make_dummy_pack(self, spec: PackSpec, *, length: int | None = None) -> ReadyPack:
        """Build an architecture-matched all-padding pack.

        Used by stages that must run a cross-rank forward even when this rank holds no
        matching sample (FSDP all-gather / MoE all-to-all / SP collectives still have to
        fire). The sequence is split into ``PADDING_CHUNK_SIZE`` attention segments so
        a 256K-512K dummy does not trigger one huge FlashAttention pass.

        Args:
            spec (PackSpec): The consumer's pack requirements.
            length (int | None): Pack length; defaults to ``pack_max_length``.

        Returns:
            ReadyPack: A full-padding pack with all-ignored labels.
        """
        dummy_len = self.pack_max_length if length is None else length
        if dummy_len <= 0:
            raise ValueError(f"Dummy pack length must be positive, got {dummy_len}")
        # No ``mm_token_type_ids``: a dummy pack has no pixels, GLM-5.3 returns before
        # reading the field, Qwen3-VL never uses it, and mixed real packs get text
        # zeros from ``SequenceContext.cat``.
        seq_ctx = _chunked_padding_seq_ctx(dummy_len, position_layout=spec.position_layout)
        # Routed experts are attached after the SP split so a 256K dummy never builds
        # a full-length route table; the length tick is filled as pack-level padding.
        ready_seq = seq_ctx.to(spec.device).split(spec.sp_mesh)
        self._attach_routed_experts_shard(ready_seq, (_RoutedExpertsPadding(dummy_len),), spec=spec)
        loss_fields: dict[str, torch.Tensor | None] = {
            "shifted_labels": torch.full((1, dummy_len), -100, dtype=torch.long)
        }
        return ReadyPack(indices=(), seq_ctx=ready_seq, loss_fields=loss_fields, lengths=())

    def indices_for_teacher(self, teacher_index: int) -> list[int]:
        """Return local sample indices routed to one training Teacher.

        Args:
            teacher_index (int): Configured training Teacher index.

        Returns:
            list[int]: Local sample indices in plan order.
        """
        return [index for index, sample in enumerate(self._samples) if sample.teacher_index == teacher_index]

    def sample_lengths(self, indices: Sequence[int]) -> list[int]:
        """Return the shifted-label token length of the given samples.

        Args:
            indices (Sequence[int]): Local sample indices.

        Returns:
            list[int]: Token count per sample, aligned with ``indices``.
        """
        return [self._samples[index].shifted_labels.shape[1] for index in indices]

    def set_teacher_targets(
        self,
        sample_idx: int,
        *,
        logprobs: torch.Tensor,
        token_ids: torch.Tensor | None = None,
    ) -> None:
        """Write one Train Teacher's gathered output into the shared Teacher
        slot.

        The Teacher output covers the sample's full token row; only supervised
        positions (``shifted_labels != ignore_idx``) are kept, so prompt and padding
        rows never reach Host RAM.

        Args:
            sample_idx (int): Local sample index.
            logprobs (torch.Tensor): Full-length ``[1, T]`` or ``[1, T, K]`` Teacher logprobs.
            token_ids (torch.Tensor | None): Full-length Top-K token ids, matching ``logprobs``.

        Returns:
            None
        """
        sample = self._samples[sample_idx]
        # ``from_dense`` owns the shape / dtype / width validation; add only the
        # sample context here so the same failure is traceable to one sample.
        try:
            sample.teacher_targets = CompactTeacherTargets.from_dense(
                sample.shifted_labels,
                logprobs,
                token_ids,
                ignore_idx=self._teacher_ignore_idx,
                expected_top_k=self._teacher_top_k,
            )
        except ValueError as exc:
            raise ValueError(f"Sample {sample_idx}: {exc}") from exc

    def unpack_rows(self, pack: FullPack | ReadyPack, full_rows: torch.Tensor) -> list[tuple[int, torch.Tensor]]:
        """Split full pack rows back into per-sample rows.

        Callers must already have removed any sequence-parallel padding; only pack
        padding is trimmed here.

        Args:
            pack (FullPack | ReadyPack): The pack the rows belong to.
            full_rows (torch.Tensor): Rows covering the full pack.

        Returns:
            list[tuple[int, torch.Tensor]]: ``(sample_index, row)`` pairs.
        """
        if pack.seq_ctx.tree_meta is not None:
            raise NotImplementedError("TrainBatch.unpack_rows does not support tree-packed packs")
        lengths = pack.lengths
        rows = full_rows[:, : sum(lengths)].detach().cpu()
        output: list[tuple[int, torch.Tensor]] = []
        offset = 0
        for sample_index, length in zip(pack.indices, lengths):
            output.append((sample_index, rows[:, offset : offset + length]))
            offset += length
        return output

    def set_advantages(self, payload: list[float] | TokenBatchProto) -> None:
        """Broadcast scalar advantages or set aligned token rows.

        Args:
            payload (list[float] | TokenBatchProto): One scalar per sample, or one
                shifted-token row per sample.

        Returns:
            None
        """
        rows = self._expand_rows(payload)
        for sample, row in zip(self._samples, rows):
            sample.advantages = row.masked_fill(sample.shifted_labels.eq(-100), 0.0)

    def set_old_values(self, rows: list[torch.Tensor]) -> None:
        """Set the complete frozen critic values of every sample.

        Args:
            rows (list[torch.Tensor]): One full token row per sample, in plan order.

        Returns:
            None
        """
        self._validate_full_rows(rows, "old_values")
        for sample, row in zip(self._samples, rows):
            sample.values = row.detach().reshape(1, -1).float().cpu()

    def set_ppo_targets(self, advantages: TokenBatchProto, returns: TokenBatchProto) -> None:
        """Set paired full-token PPO targets atomically.

        Both payloads are validated before any sample is written. Advantages are
        masked at ignored positions; returns keep their raw values.

        Args:
            advantages (TokenBatchProto): One full token row per sample.
            returns (TokenBatchProto): One full token row per sample.

        Returns:
            None
        """
        adv_rows = advantages.chunk()
        ret_rows = returns.chunk()
        self._validate_full_rows(adv_rows, "advantages")
        self._validate_full_rows(ret_rows, "returns")
        for sample, adv, ret in zip(self._samples, adv_rows, ret_rows):
            labels = sample.shifted_labels
            sample.advantages = adv.reshape_as(labels).masked_fill(labels.eq(-100), 0.0)
            sample.returns = ret.reshape_as(labels)

    def trajectory_data(self) -> dict[str, torch.Tensor]:
        """Return complete CPU trajectory data for the numerical estimator.

        No pack padding and no Ray handles are involved; empty local batches
        still return a valid ``cu_seq_lens`` so every rank can join the global
        reduction.

        Returns:
            dict[str, torch.Tensor]: ``values``, ``scores``, ``mask`` and
            ``cu_seq_lens`` over local samples.
        """
        if not self._samples:
            return {
                "values": torch.zeros(0, dtype=torch.float32),
                "scores": torch.zeros(0, dtype=torch.float32),
                "mask": torch.zeros(0, dtype=torch.bool),
                "cu_seq_lens": torch.zeros(1, dtype=torch.int32),
            }
        values: list[torch.Tensor] = []
        scores: list[float] = []
        masks: list[torch.Tensor] = []
        lengths: list[int] = []
        for sample in self._samples:
            if sample.values is None:
                raise ValueError("trajectory_data requires complete old_values")
            if sample.reward_score is None:
                raise ValueError("Segment GAE requires a reward score for every sample")
            flat_values = sample.values.detach().float().reshape(-1).cpu()
            flat_labels = sample.shifted_labels.reshape(-1).cpu()
            if flat_values.numel() != flat_labels.numel():
                raise ValueError("old_values length does not match shifted labels")
            values.append(flat_values)
            scores.append(float(sample.reward_score))
            masks.append(flat_labels.ne(-100))
            lengths.append(flat_labels.numel())
        cu_seq_lens = torch.zeros(len(lengths) + 1, dtype=torch.int32)
        cu_seq_lens[1:] = torch.tensor(lengths, dtype=torch.int32).cumsum(0)
        return {
            "values": torch.cat(values),
            "scores": torch.tensor(scores, dtype=torch.float32),
            "mask": torch.cat(masks),
            "cu_seq_lens": cu_seq_lens,
        }

    def require_targets(self, role: Literal["actor", "critic"]) -> None:
        """Fail fast when a role's targets are incomplete.

        Args:
            role (Literal["actor", "critic"]): Role whose required fields are checked.

        Returns:
            None
        """
        fields = ("advantages",) if role == "actor" else ("old_values", "returns")
        for sample in self._samples:
            for name in fields:
                # values are stored as ``values`` on the record; targets keep their public names.
                attribute = "values" if name == "old_values" else name
                if getattr(sample, attribute) is None:
                    raise ValueError(f"{role} requires complete {name} rows")

    def _validate_full_rows(self, rows: list[torch.Tensor], field: str) -> None:
        if len(rows) != len(self._samples):
            raise ValueError(f"{field} rows {len(rows)} do not match samples {len(self._samples)}")
        for index, (sample, row) in enumerate(zip(self._samples, rows)):
            if row.numel() != sample.shifted_labels.numel():
                raise ValueError(
                    f"{field} row {index} has {row.numel()} tokens, expected {sample.shifted_labels.numel()}"
                )

    def close(self) -> None:
        """Release the local CPU samples; remote refs are owned by the
        trainer."""
        self._samples.clear()

    def local_masked_token_count(self, packs: list[list[int]]) -> int:
        """Count trainable tokens of the given local packs before
        materialization.

        Args:
            packs (list[list[int]]): Local pack indices.

        Returns:
            int: Local masked-token count.
        """
        return sum(int(self._samples[index].shifted_labels.ne(-100).sum()) for pack in packs for index in pack)

    def _loss_keys(self) -> list[str]:
        keys = list(self.attrs["pack_loss_keys"])
        for key in self.teacher_loss_keys:
            if key not in keys:
                keys.append(key)
        return keys

    def _expand_rows(self, payload: list[float] | TokenBatchProto) -> list[torch.Tensor]:
        if isinstance(payload, TokenBatchProto):
            rows = payload.chunk()
            if len(rows) != len(self._samples):
                raise ValueError(f"rows {len(rows)} do not match samples {len(self._samples)}")
            expanded: list[torch.Tensor] = []
            for sample, row in zip(self._samples, rows):
                flat = row.detach().reshape(-1).float()
                if flat.numel() != sample.shifted_labels.shape[1]:
                    raise ValueError(
                        f"Token advantage length mismatch: {flat.numel()} does not match "
                        f"shifted labels length {sample.shifted_labels.shape[1]}"
                    )
                expanded.append(flat.unsqueeze(0))
            return expanded
        if len(payload) != len(self._samples):
            raise ValueError(f"rows {len(payload)} do not match samples {len(self._samples)}")
        return [
            torch.full(sample.shifted_labels.shape, float(scalar), dtype=torch.float32)
            for sample, scalar in zip(self._samples, payload)
        ]

    def _materialize_pack(self, indices: tuple[int, ...], spec: PackSpec, *, pad_to: int | None = None) -> ReadyPack:
        if not indices:
            return self._make_all_padding_pack(spec, length=pad_to)
        if spec.require_teacher_targets:
            required: tuple[str, ...] = ("teacher_logprobs",)
            if self.distillation_config is not None and self.distillation_config.loss_config.uses_topk_targets:
                required = ("teacher_logprobs", "target_token_ids")
            # ``teacher_indices`` 只负责路由，不能替代真实 Teacher 目标。
            for index in indices:
                targets = self._samples[index].teacher_targets
                available = (
                    {}
                    if targets is None
                    else {"teacher_logprobs": targets.logprobs, "target_token_ids": targets.token_ids}
                )
                missing = [key for key in required if available.get(key) is None]
                if missing:
                    raise ValueError(f"Sample {index} is missing Teacher targets {missing} before this stage")
        # ``loss_keys=()`` means "only shifted_labels"; ``None`` requests the full set.
        allowed_keys = None if spec.loss_keys is None else {"shifted_labels", *spec.loss_keys}
        sp_group = _get_sp_process_group(spec.sp_mesh)
        full_pack = self._materialize_cpu(
            indices,
            requested_keys=allowed_keys,
            pad_to=pad_to,
            need_routed_experts=spec.need_routed_experts,
            dynamic_pad_align=spec.dynamic_tree_pad_align if pad_to is None else None,
            sp_group=sp_group,
        )
        seq_ctx = full_pack.seq_ctx
        # 先暂存 raw refs 并置空：全长路由表不参与 to(device)/split(sp_mesh),
        # 避免 SequenceContext 出现「input_ids 未切、routed_experts 已切」的半切分态。
        # full_pack 是每次物化的新外层对象,TrainSample 缓存的原 Ref 不会被改动。
        raw_routed_experts: object = seq_ctx.rollout_routed_experts
        seq_ctx.rollout_routed_experts = None
        language_cfg = _language_cfg(self.model_cfg)
        n_routed_experts = getattr(language_cfg, "n_routed_experts", 0)
        if (
            sp_group is not None
            and spec.need_routed_experts
            and raw_routed_experts is not None
            and not isinstance(raw_routed_experts, _TreeRoutedExperts)
            and n_routed_experts
        ):
            raw_routed_experts = self._resolve_linear_routes_sp(
                raw_routed_experts,
                lengths=full_pack.lengths,
                total_len=seq_ctx.global_seq_len,
                sp_group=sp_group,
            )
        self._apply_visual_spec(seq_ctx, spec)
        # A 2D consumer (plain-text model or only_llm_forward) must see the same layout
        # on real packs as on dummy packs; position_ids=None rebuilds standard packed
        # 2D positions from cu_seq_lens inside SequenceContext.__init__.
        drop_3d_position_ids = (
            spec.position_layout == "2d" and seq_ctx.position_ids is not None and seq_ctx.position_ids.ndim == 3
        )
        if drop_3d_position_ids:
            # Preserve tree depths on non-root segments (position_ids=None would rebuild 0..seg_len-1).
            dropped_pos = (
                seq_ctx.position_ids[0]
                if (seq_ctx.tree_meta is not None and seq_ctx.position_ids is not None)
                else None
            )
            ready_seq_ctx = seq_ctx.copy(position_ids=dropped_pos)
        else:
            ready_seq_ctx = seq_ctx.copy()
        ready_seq_ctx = ready_seq_ctx.to(spec.device).split(spec.sp_mesh)
        self._attach_routed_experts_shard(ready_seq_ctx, raw_routed_experts, spec=spec)
        return ReadyPack(
            indices=full_pack.indices,
            seq_ctx=ready_seq_ctx,
            loss_fields=full_pack.loss_fields,
            lengths=full_pack.lengths,
        )

    def _make_all_padding_pack(self, spec: PackSpec, *, length: int | None = None) -> ReadyPack:
        # RLDataPacker emits () for DP ranks with fewer packs; those slots still have to
        # run a forward on every rank, so materialize them as a real padding pack.
        if length is None and spec.dynamic_tree_pad_align is not None:
            length = min(self.pack_max_length, spec.dynamic_tree_pad_align)
        target_len = self._validate_pad_to(total_tokens=0, pad_to=length, is_empty=True)
        pack = self.make_dummy_pack(spec, length=target_len)
        allowed_keys = None if spec.loss_keys is None else {"shifted_labels", *spec.loss_keys}
        loss_fields: dict[str, torch.Tensor | None] = dict(pack.loss_fields)
        loss_fields.update(
            self._empty_loss_fields(
                target_len,
                requested_keys=allowed_keys,
                explicit_keys=spec.loss_keys or (),
            )
        )
        return ReadyPack(
            indices=(),
            seq_ctx=pack.seq_ctx,
            loss_fields=loss_fields,
            lengths=(),
        )

    def _empty_loss_fields(
        self,
        target_len: int,
        *,
        requested_keys: set[str] | None,
        explicit_keys: Sequence[str] = (),
    ) -> dict[str, torch.Tensor | None]:
        """Build the loss fields of an all-padding pack.

        One key set serves both ``_materialize_cpu(())`` and empty scheduling slots: every
        always-present key stays in the dict (``None`` when not requested or disabled),
        while batch-gated Teacher keys appear only when this batch enables and the
        consumer requests them.
        """
        batch_keys = set(self._loss_keys())
        fields: dict[str, torch.Tensor | None] = {}
        for key in dict.fromkeys((*_ALWAYS_PRESENT_LOSS_KEYS, *batch_keys, *explicit_keys)):
            if key == "trial_grad_tokens":
                # 仅由下方 attr 单点条件生成，保证空调度 pack 与真实 pack 的字段集合一致。
                continue
            if requested_keys is not None and key not in requested_keys:
                if key in _ALWAYS_PRESENT_LOSS_KEYS:
                    fields[key] = None
                continue
            if key in _BATCH_GATED_LOSS_KEYS and key not in batch_keys:
                fields[key] = None
            elif key in _CRITIC_TARGET_LOSS_KEYS and key not in batch_keys and key not in explicit_keys:
                fields[key] = None
            else:
                fields[key] = self._padding_loss_input(key, target_len)
        if "trial_supervised_tokens" in self.attrs and (
            requested_keys is None or "trial_grad_tokens" in requested_keys
        ):
            # 空调度 pack 也必须带全零 int32 trial_grad_tokens,否则 sample 级归约在
            # BaseRLLossConfig.build() 里直接抛错。
            fields["trial_grad_tokens"] = self._padding_loss_input("trial_grad_tokens", target_len)
        return fields

    def _apply_visual_spec(self, seq_ctx: SequenceContext, spec: PackSpec) -> None:
        """Resolve or strip visual fields according to ``spec`` before device
        placement."""
        if spec.need_visual:
            resolve_mm_inputs(seq_ctx, sp_mesh=spec.sp_mesh)
        else:
            visual_fields = [name for name in MM_PIXEL_FIELDS if getattr(seq_ctx, name, None) is not None]
            if visual_fields:
                # 非视觉 consumer 收到真实像素属于配置错误；必须在 ray.get 之前对称 fail-fast。
                raise ValueError(f"A plain-text or only_llm_forward consumer cannot accept {visual_fields}")
            # 混合 VLM batch 的纯文本样本只清理冗余元数据，并在外层重建 2D 位置。
            seq_ctx.image_grid_thw = None
            seq_ctx.video_grid_thw = None
            seq_ctx.mm_token_type_ids = None
            seq_ctx.num_img_tokens = None
            seq_ctx.visual_feature_indices = None

    def _resolve_linear_routes_sp(
        self,
        raw_entries: object,
        *,
        lengths: tuple[int, ...],
        total_len: int,
        sp_group: dist.ProcessGroup,
    ) -> object:
        """Resolve linear-pack routes once on SP rank 0 and broadcast real
        rows."""
        if not isinstance(raw_entries, (list, tuple)):
            return raw_entries
        entries = list(raw_entries)
        sample_entries = [entry for entry in entries if not isinstance(entry, _RoutedExpertsPadding)]
        if not sample_entries or len(sample_entries) != len(lengths):
            return raw_entries
        rank = dist.get_rank(sp_group)
        leader_exc: Exception | None = None
        real_routes: torch.Tensor | None = None
        payload: dict[str, Any] | None = None
        if rank == 0:
            try:
                resolved = _resolve_tree_pack_routed_experts(
                    sample_entries,
                    lengths=lengths,
                    model_cfg=self.model_cfg,
                )
                if resolved is None:
                    payload = {"status": "skip"}
                else:
                    aligned_list, _ = resolved
                    real_routes = aligned_list[0] if len(aligned_list) == 1 else torch.cat(aligned_list, dim=0)
                    payload = {"status": "ok", "real_routes": real_routes}
            except Exception as exc:
                leader_exc = exc
                payload = {"status": "error", "error": f"{type(exc).__name__}: {exc}"}
        resolved_payload, _, _ = broadcast_batch(payload, sp_group)
        status = resolved_payload.get("status")
        if status == "error":
            if leader_exc is not None:
                raise leader_exc
            raise RuntimeError(f"SP rank 0 failed to resolve routed_experts: {resolved_payload.get('error')}")
        if status == "skip":
            return raw_entries
        if rank == 0:
            assert real_routes is not None
            return _TreeRoutedExperts(real_routes=real_routes, total_len=total_len)
        return _TreeRoutedExperts(real_routes=resolved_payload["real_routes"], total_len=total_len)

    def _attach_routed_experts_shard(
        self,
        ready_seq_ctx: SequenceContext,
        raw_routed_experts: object | None,
        *,
        spec: PackSpec,
    ) -> None:
        """Materialize only this SP rank's routed-experts shard onto an
        already-split context.

        ``ready_seq_ctx`` is the single source of truth for the SP coordinates: it
        records ``global_seq_len``, ``shard_start`` and the local ``input_ids`` width,
        so the shard arithmetic can never drift from ``SequenceContext.split()``.

        Args:
            ready_seq_ctx (SequenceContext): Pack already device-placed and split for SP.
            raw_routed_experts (object | None): Raw per-sample refs stashed before ``split()``.
            spec (PackSpec): The consumer's pack requirements.
        """
        ready_seq_ctx.offload_rollout_routed_experts = spec.offload_rollout_routed_experts
        if not spec.need_routed_experts or raw_routed_experts is None:
            return
        assert ready_seq_ctx.input_ids is not None
        local_experts = _build_routed_experts_shard(
            raw_routed_experts,
            total_len=ready_seq_ctx.global_seq_len,
            shard_start=ready_seq_ctx.shard_start,
            shard_size=ready_seq_ctx.input_ids.size(1),
            model_cfg=self.model_cfg,
        )
        if local_experts is None:
            return
        if not spec.offload_rollout_routed_experts:
            # 只有本地 1/sp_size 分片上卡; offload=False 也不再搬运全长路由表。
            local_experts = local_experts.to(spec.device)
        ready_seq_ctx.rollout_routed_experts = local_experts

    def _build_sample(
        self,
        state: RolloutState,
        use_3d_position_ids: bool,
        teacher_adapter: DistillationTrainerAdapter,
    ) -> TrainSample:
        input_ids = cast(list[int], state.input_ids)
        labels = cast(list[int], state.labels)
        shifted_labels = labels[1:]

        input_ids_t = cast(torch.LongTensor, torch.tensor(input_ids[:-1], dtype=torch.int64).unsqueeze(0))
        shifted_labels_t = torch.tensor(shifted_labels, dtype=torch.int64).unsqueeze(0)

        rollout_logprobs: torch.Tensor | None = None
        if state.logprobs is not None:
            rollout_logprobs = torch.tensor(state.logprobs[1:], dtype=torch.float32).unsqueeze(0)

        position_ids = state.position_ids
        if use_3d_position_ids and (position_ids is None or position_ids.ndim != 3):
            seq_len = input_ids_t.size(-1)
            text_position_ids = np.arange(seq_len, dtype=np.int64).reshape(1, 1, -1)
            # Mixed batches use three-axis MRoPE position IDs. Repeat the normal text
            # positions on every axis so text samples have the same rank as the VLM
            # samples when their sequence contexts are packed together.
            position_ids = np.broadcast_to(text_position_ids, (3, 1, seq_len)).copy()
        prompt_ids = state.extra_fields.get("train_prompt_ids") or state.prompt_ids
        prompt_length = state.train_meta.prompt_length if state.train_meta is not None else len(prompt_ids or [])
        seq_ctx = get_train_seq_ctx(
            input_ids_t, position_ids, cast(dict | None, state.mm_info), prompt_length=prompt_length
        )
        seq_ctx.rollout_routed_experts = state.routed_experts  # type: ignore[assignment] # n,layer*expert
        teacher_targets = teacher_adapter.rollout_teacher_targets(state, shifted_labels=shifted_labels)
        # Teacher routing is a per-sample scalar: ``DistillationConfig`` guarantees one
        # Teacher per sample, so keeping the full-length routing tensor is pure waste.
        teacher_indices = teacher_targets.pop("teacher_indices", None)
        # tool_protocol 独立存放：Stage 3 覆写 teacher_targets 时不能把它一起丢掉。
        tool_protocol = teacher_targets.pop("tool_protocol", None)
        teacher_index: int | None = None
        if teacher_indices is not None:
            flat_indices = teacher_indices.reshape(-1)
            if flat_indices.numel() == 0 or not bool(torch.all(flat_indices == flat_indices[0])):
                raise ValueError("Each sample must have one uniform training Teacher index")
            teacher_index = int(flat_indices[0])
            if teacher_index < 0:
                teacher_index = None
        compact_targets = None
        if "teacher_logprobs" in teacher_targets:
            compact_targets = CompactTeacherTargets.from_dense(
                shifted_labels_t,
                teacher_targets["teacher_logprobs"],
                teacher_targets.get("target_token_ids"),
                ignore_idx=self._teacher_ignore_idx,
                expected_top_k=self._teacher_top_k,
            )
        has_routed_experts = state.routed_experts is not None or (
            state.train_meta is not None and state.train_meta.has_routed_experts
        )
        return TrainSample(
            seq_ctx=seq_ctx,
            shifted_labels=shifted_labels_t,
            rollout_logprobs=rollout_logprobs,
            teacher_index=teacher_index,
            teacher_targets=compact_targets,
            tool_protocol=tool_protocol,
            reward_score=float(state.reward["score"])
            if state.reward is not None and "score" in state.reward
            else None,
            last_token_id=int(input_ids[-1]),
            route_block_hashes=state.route_block_hashes if has_routed_experts else None,
        )

    def _validate_tree_packing_batch(self) -> None:
        loss_keys = self._loss_keys()
        if "returns" in loss_keys or "old_values" in loss_keys:
            raise NotImplementedError("pack_strategy='tree' does not support critic targets (returns/old_values)")
        if self.teacher_loss_keys or self.distillation_config is not None:
            raise NotImplementedError("pack_strategy='tree' does not support distillation teacher loss fields")
        for sample in self._samples:
            if (
                sample.teacher_targets is not None
                or sample.teacher_index is not None
                or sample.tool_protocol is not None
            ):
                raise NotImplementedError("pack_strategy='tree' does not support distillation teacher loss fields")

    def _materialize_tree_pack(
        self,
        indices: tuple[int, ...],
        samples: list[TrainSample],
        lengths: tuple[int, ...],
        target_length: int,
        *,
        requested_keys: set[str] | None,
        need_routed_experts: bool,
        dynamic_pad_align: int | None = None,
        sp_group: dist.ProcessGroup | None = None,
    ) -> FullPack | None:
        if self.teacher_loss_keys:
            raise NotImplementedError("pack_strategy='tree' does not support distillation teacher loss fields")
        if any(sample.returns is not None or sample.values is not None for sample in samples):
            raise NotImplementedError("pack_strategy='tree' does not support critic targets (returns/old_values)")

        loss_keys = self._loss_keys()
        batch_has_logprobs = "rollout_logprobs" in loss_keys
        adv_present = [sample.advantages is not None for sample in samples]
        if any(adv_present) and not all(adv_present):
            raise ValueError("advantages must be all-present or all-absent within a pack")
        lp_present = [sample.rollout_logprobs is not None for sample in samples]
        if batch_has_logprobs and not all(lp_present):
            raise ValueError("Required pack field rollout_logprobs must be present on every sample")
        if any(lp_present) and not all(lp_present):
            raise ValueError("rollout_logprobs must be all-present or all-absent within a pack")

        full_tokens: list[torch.Tensor] = []
        for sample in samples:
            assert sample.seq_ctx.input_ids is not None and sample.last_token_id is not None
            full_tokens.append(
                torch.cat(
                    [sample.seq_ctx.input_ids.reshape(-1), torch.tensor([sample.last_token_id], dtype=torch.int64)],
                    dim=0,
                )
            )
        full_labels = [
            torch.cat([torch.full((1,), -100, dtype=torch.int64), sample.shifted_labels.reshape(-1).cpu()], dim=0)
            for sample in samples
        ]

        r3_flags = [sample.seq_ctx.rollout_routed_experts is not None for sample in samples]
        if any(r3_flags) and not all(r3_flags):
            raise ValueError("routed_experts must be all-present or all-absent within a pack")

        def build() -> FullPack | None:
            return self._build_tree_pack_from_tokens(
                indices,
                samples,
                lengths,
                target_length,
                full_tokens=full_tokens,
                full_labels=full_labels,
                all_adv_present=all(adv_present),
                all_lp_present=all(lp_present),
                batch_has_logprobs=batch_has_logprobs,
                requested_keys=requested_keys,
                need_routed_experts=need_routed_experts and all(r3_flags),
                dynamic_pad_align=dynamic_pad_align,
            )

        if sp_group is None or not need_routed_experts or not all(r3_flags):
            return build()

        rank = dist.get_rank(sp_group)
        leader_exc: Exception | None = None
        full_pack: FullPack | None = None
        payload: dict[str, Any] | None = None
        if rank == 0:
            try:
                full_pack = build()
                if full_pack is None:
                    payload = {"status": "fallback"}
                else:
                    # Resolve pixel refs on SP rank 0 before broadcast so no Ray ObjectRef
                    # enters broadcast_batch and leaders fetch every media ref only once.
                    resolve_mm_inputs(full_pack.seq_ctx, sp_mesh=None)
                    payload = {
                        "status": "ok",
                        "pack": (
                            full_pack.seq_ctx,
                            full_pack.loss_fields,
                            full_pack.indices,
                            full_pack.lengths,
                        ),
                    }
            except Exception as exc:
                leader_exc = exc
                payload = {"status": "error", "error": f"{type(exc).__name__}: {exc}"}
        resolved, _, _ = broadcast_batch(payload, sp_group)
        status = resolved.get("status")
        if status == "error":
            if leader_exc is not None:
                raise leader_exc
            raise RuntimeError(f"SP rank 0 failed to materialize tree pack: {resolved.get('error')}")
        if status == "fallback":
            return None
        if rank == 0:
            assert full_pack is not None
            return full_pack
        seq_ctx, loss_fields, indices_out, lengths_out = resolved["pack"]
        return FullPack(indices=indices_out, lengths=lengths_out, seq_ctx=seq_ctx, loss_fields=loss_fields)

    def _build_tree_pack_from_tokens(
        self,
        indices: tuple[int, ...],
        samples: list[TrainSample],
        lengths: tuple[int, ...],
        target_length: int,
        *,
        full_tokens: list[torch.Tensor],
        full_labels: list[torch.Tensor],
        all_adv_present: bool,
        all_lp_present: bool,
        batch_has_logprobs: bool,
        requested_keys: set[str] | None,
        need_routed_experts: bool,
        dynamic_pad_align: int | None,
    ) -> FullPack | None:
        from xtuner.v1.ops.tree_packing import pack_samples_to_tree

        def _wanted(key: str) -> bool:
            return requested_keys is None or key in requested_keys

        routed_experts_list: list[torch.Tensor] | None = None
        storage_dtype: torch.dtype | None = None
        r3_flags = [sample.seq_ctx.rollout_routed_experts is not None for sample in samples]
        if need_routed_experts and all(r3_flags):
            resolved = _resolve_tree_pack_routed_experts(
                [sample.seq_ctx.rollout_routed_experts for sample in samples],
                lengths=lengths,
                model_cfg=self.model_cfg,
            )
            if resolved is not None:
                routed_experts_list, storage_dtype = resolved

        image_token_id, video_token_id, merge_unit = _visual_token_spec(self.model_cfg)
        sample_img_specs: list[list[tuple[int, int, Hashable, int]]] = []
        total_input_images = 0
        for sample in samples:
            spec_imgs = extract_image_spans_and_keys(
                sample.seq_ctx.input_ids,
                pixel_values=sample.seq_ctx.pixel_values,
                image_grid_thw=sample.seq_ctx.image_grid_thw,
                mm_token_type_ids=sample.seq_ctx.mm_token_type_ids,
                pixel_values_videos=sample.seq_ctx.pixel_values_videos,
                video_grid_thw=sample.seq_ctx.video_grid_thw,
                image_token_id=image_token_id,
                video_token_id=video_token_id,
                merge_unit=merge_unit,
                num_img_tokens=sample.seq_ctx.num_img_tokens,
            )
            if spec_imgs is None:
                return None
            sample_img_specs.append(spec_imgs)
            total_input_images += len(spec_imgs)

        has_images = total_input_images > 0
        use_3d_pos = bool(self.attrs.get("use_3d_position_ids", False))
        position_ids_list: list[torch.Tensor | None] | None = None
        if use_3d_pos and has_images:
            if any(sample.seq_ctx.position_ids is None or sample.seq_ctx.position_ids.ndim != 3 for sample in samples):
                return None
            position_ids_list = [sample.seq_ctx.position_ids for sample in samples]

        has_mm_type = has_images and any(sample.seq_ctx.mm_token_type_ids is not None for sample in samples)
        if has_mm_type and any(
            sample_img_specs[i] and samples[i].seq_ctx.mm_token_type_ids is None for i in range(len(samples))
        ):
            raise ValueError("Cannot pack a visual sequence without mm_token_type_ids")
        mm_token_type_ids_list = [sample.seq_ctx.mm_token_type_ids for sample in samples] if has_mm_type else None

        match_input_ids_list: list[tuple[int, ...] | torch.Tensor] | None = None
        folded_matches: list[tuple[int, ...] | torch.Tensor] = []
        key_to_neg: dict[Any, int] = {}
        any_folded = False
        for sample, tokens, spans in zip(samples, full_tokens, sample_img_specs):
            match_ids, _, _, unsupported_position_layout = fold_tree_match_input_ids(
                tokens.tolist(),
                spans,
                sample.route_block_hashes,
                sample.seq_ctx.position_ids,
                key_to_neg,
            )
            if unsupported_position_layout:
                return None
            if match_ids is not None:
                any_folded = True
                folded_matches.append(match_ids)
            else:
                folded_matches.append(tokens)
        if any_folded:
            match_input_ids_list = folded_matches

        # Always keep RL fork-on-dual-supervision semantics even when a stage requests
        # loss_keys=() (no advantages), so the packed sequence layout matches RLDataPacker.
        tree_advantages: Sequence[float | torch.Tensor | None] = (
            [sample.advantages for sample in samples] if all_adv_present else [0.0] * len(samples)
        )
        language_cfg = _language_cfg(self.model_cfg)
        attention_cfg = getattr(language_cfg, "attention", None)
        index_kpool = int(getattr(attention_cfg, "index_kpool", 4))
        pad_to_length_fn = None
        if dynamic_pad_align is not None:
            pad_to_length_fn = lambda n: select_tree_pack_length(  # noqa: E731
                n, pack_max_length=target_length, align=dynamic_pad_align
            )
        out = pack_samples_to_tree(
            full_tokens,
            full_labels,
            target_length,
            advantages_list=tree_advantages,
            rollout_logprobs_list=([sample.rollout_logprobs for sample in samples] if all_lp_present else None),
            routed_experts_list=routed_experts_list,
            match_input_ids_list=match_input_ids_list,
            image_spans_list=[[(s, e, k) for s, e, k, _ in imgs] for imgs in sample_img_specs] if has_images else None,
            position_ids_list=position_ids_list,
            mm_token_type_ids_list=mm_token_type_ids_list,
            loss_reduction="token",
            index_kpool=index_kpool,
            pad_to_length_fn=pad_to_length_fn,
        )
        total_tokens = sum(lengths)
        unique_surviving_keys = {sample_img_specs[src_b][src_m][2] for _, src_b, src_m in out.surviving_images}
        has_image_dedup = len(unique_surviving_keys) < total_input_images
        if (
            not has_image_dedup
            and total_tokens <= target_length
            and (out.suggest_fallback or out.num_real_tokens == total_tokens)
        ):
            return None
        if out.num_real_tokens > target_length:
            raise ValueError(f"Tree pack tokens ({out.num_real_tokens}) exceed pack_max_length ({target_length})")
        out_length = int(out.input_ids.shape[1])
        if out_length != out.num_real_tokens + out.num_padding:
            raise RuntimeError(
                f"Tree pack output length ({out_length}) != real tokens ({out.num_real_tokens}) "
                f"+ padding ({out.num_padding})"
            )

        meta = out.tree_meta
        cu = cast(torch.IntTensor, meta.all_seg_cu_seqlens.clone())
        seg_lens = cu[1:] - cu[:-1]
        max_seg_len = int(seg_lens.max().item()) if seg_lens.numel() > 0 else 1
        position_ids = cast(torch.LongTensor, out.position_ids)
        if use_3d_pos and position_ids.ndim == 2:
            position_ids = cast(torch.LongTensor, position_ids.unsqueeze(0).expand(3, -1, -1).contiguous())

        pixel_values_out: Any = None
        image_grid_thw_out: torch.Tensor | None = None
        num_img_tokens_out: list[list[int]] | None = None
        visual_feature_indices: torch.LongTensor | None = None
        mm_token_type_ids_out = out.mm_token_type_ids
        if out.surviving_images:
            grids: list[torch.Tensor] = []
            selected_refs: list[Any] = []
            selected_tensors: list[torch.Tensor] = []
            unique_key_to_span: dict[Hashable, tuple[int, int]] = {}
            gather_indices: list[int] = []
            unique_feat_total = 0
            uses_refs = False
            uses_tensors = False
            for _, src_b, src_m in out.surviving_images:
                src_ctx = samples[src_b].seq_ctx
                assert src_ctx.image_grid_thw is not None
                num_src_imgs = int(src_ctx.image_grid_thw.shape[0])
                grid_row = src_ctx.image_grid_thw[src_m]
                img_key = sample_img_specs[src_b][src_m][2]
                span = unique_key_to_span.get(img_key)
                if span is None:
                    feat_len = int(grid_row.prod().item()) // merge_unit
                    span = (unique_feat_total, feat_len)
                    unique_key_to_span[img_key] = span
                    unique_feat_total += feat_len
                    grids.append(grid_row)
                    raw_px = src_ctx.pixel_values
                    src_px = (
                        raw_px[0] if isinstance(raw_px, list) and len(raw_px) == 1 and num_src_imgs > 1 else raw_px
                    )
                    if isinstance(src_px, list):
                        elem = src_px[src_m]
                        if isinstance(elem, (torch.Tensor, np.ndarray)):
                            uses_tensors = True
                            selected_tensors.append(torch.as_tensor(elem))
                        else:
                            uses_refs = True
                            selected_refs.append(elem)
                    elif isinstance(src_px, ray.ObjectRef):
                        uses_refs = True
                        if num_src_imgs == 1:
                            selected_refs.append(src_px)
                        else:
                            row_patches = src_ctx.image_grid_thw.prod(dim=-1).tolist()
                            p0 = int(sum(row_patches[:src_m]))
                            p1 = p0 + int(row_patches[src_m])
                            selected_refs.append(_SliceObjectRef(src_px, p0, p1))
                    elif isinstance(src_px, (torch.Tensor, np.ndarray)):
                        uses_tensors = True
                        px_tensor = torch.as_tensor(src_px)
                        row_patches = src_ctx.image_grid_thw.prod(dim=-1).tolist()
                        p0 = int(sum(row_patches[:src_m]))
                        p1 = p0 + int(row_patches[src_m])
                        selected_tensors.append(px_tensor[p0:p1])
                    else:
                        raise TypeError(f"Unsupported pixel_values type in tree pack: {type(src_px)}")
                gather_indices.extend(range(span[0], span[0] + span[1]))
            if uses_refs and uses_tensors:
                raise TypeError("Cannot mix Ray ObjectRef and Tensor pixel_values in one tree pack")
            image_grid_thw_out = torch.stack(grids, dim=0)
            num_img_tokens_out = [[int(g.prod().item()) for g in image_grid_thw_out]]
            pixel_values_out = selected_refs if uses_refs else torch.cat(selected_tensors, dim=0)
            if len(grids) < len(out.surviving_images):
                visual_feature_indices = cast(torch.LongTensor, torch.tensor(gather_indices, dtype=torch.long))
            # Fail loudly before model forward (prevents Qwen3VL's silent except swallow).
            if visual_feature_indices is not None:
                expected_vis_toks = int(visual_feature_indices.numel())
            else:
                expected_vis_toks = int((image_grid_thw_out.prod(dim=-1) // merge_unit).sum().item())
            if mm_token_type_ids_out is not None:
                actual_vis_toks = int((mm_token_type_ids_out == 1).sum().item())
            elif image_token_id is not None:
                vis_mask = out.input_ids == image_token_id
                if video_token_id is not None:
                    vis_mask = vis_mask | (out.input_ids == video_token_id)
                actual_vis_toks = int(vis_mask.sum().item())
            else:
                actual_vis_toks = expected_vis_toks
            if actual_vis_toks != expected_vis_toks:
                raise RuntimeError(
                    f"Tree pack visual placeholder mismatch: actual={actual_vis_toks} != expected={expected_vis_toks}"
                )

        seq_ctx = SequenceContext(
            input_ids=cast(torch.LongTensor, out.input_ids),
            cu_seq_lens_q=cu,
            cu_seq_lens_k=cu,
            max_length_q=max_seg_len,
            max_length_k=max_seg_len,
            num_padding=out.num_padding,
            device="cpu",
            position_ids=position_ids,
            pixel_values=pixel_values_out,
            image_grid_thw=cast(torch.LongTensor | None, image_grid_thw_out),
            num_img_tokens=num_img_tokens_out,
            visual_feature_indices=visual_feature_indices,
            mm_token_type_ids=cast(torch.LongTensor | None, mm_token_type_ids_out),
            block_mask=None,
            tree_attn_area=out.visible_kv_area,
            tree_meta=meta,
        )
        if routed_experts_list is not None:
            assert out.routed_experts is not None and storage_dtype is not None
            real_routes = out.routed_experts[: out.num_real_tokens].to(storage_dtype).contiguous()
            seq_ctx.rollout_routed_experts = _TreeRoutedExperts(  # type: ignore[assignment]
                real_routes=real_routes,
                total_len=out_length,
            )

        fields: dict[str, torch.Tensor | None] = {
            "shifted_labels": out.shifted_labels,
            "advantages": (out.advantages if all_adv_present else None) if _wanted("advantages") else None,
            "rollout_logprobs": (out.rollout_logprobs if batch_has_logprobs else None)
            if _wanted("rollout_logprobs")
            else None,
            "returns": None,
            "old_values": None,
        }
        if "trial_supervised_tokens" in self.attrs and _wanted("trial_grad_tokens"):
            totals = self.attrs["trial_supervised_tokens"]
            per_sample = [totals[self.plan.global_indices[index]] for index in indices]
            src_sample, _ = out.tree_node_source
            counts = torch.zeros((1, out_length), dtype=torch.int32)
            valid = src_sample >= 0
            if bool(valid.any().item()):
                sample_counts = torch.tensor(per_sample, dtype=torch.int32)
                counts[0, valid] = sample_counts[src_sample[valid]]
            counts.masked_fill_(out.shifted_labels.eq(-100), 0)
            fields["trial_grad_tokens"] = counts
        seq_len = seq_ctx.input_ids.shape[1] if seq_ctx.input_ids is not None else out_length
        for key, value in fields.items():
            if value is None:
                continue
            if value.shape[1] != seq_len:
                raise ValueError(f"{key}: {value.shape[1]} vs {seq_len}")
        return FullPack(indices=indices, lengths=lengths, seq_ctx=seq_ctx, loss_fields=fields)

    def _teacher_fields(self, sample: TrainSample, keys: Collection[str]) -> dict[str, torch.Tensor]:
        """Resolve one sample's dense Teacher fields on demand.

        Args:
            sample (TrainSample): Source sample.
            keys (Collection[str]): Teacher fields this consumer reads. Dense target
                expansion, ``teacher_indices`` allocation and ``tool_protocol`` binding
                only run when the matching key is requested.

        Returns:
            dict[str, torch.Tensor]: Requested dense Teacher fields.
        """
        targets = sample.teacher_targets
        fields: dict[str, torch.Tensor] = {}
        if targets is not None and ("teacher_logprobs" in keys or "target_token_ids" in keys):
            fields.update(targets.expand_fields(sample.shifted_labels, ignore_idx=self._teacher_ignore_idx))
        if "tool_protocol" in keys and sample.tool_protocol is not None:
            fields["tool_protocol"] = sample.tool_protocol
        if "teacher_indices" in keys and sample.teacher_index is not None:
            fields["teacher_indices"] = torch.full(sample.shifted_labels.shape, sample.teacher_index, dtype=torch.long)
        return fields

    def _padding_loss_input(self, key: str, padding_len: int) -> torch.Tensor:
        if key == "shifted_labels":
            return torch.full((1, padding_len), -100, dtype=torch.long)
        if key in ("advantages", "rollout_logprobs", "returns", "old_values"):
            return torch.zeros(1, padding_len, dtype=torch.float32)
        if key == "trial_grad_tokens":
            return torch.zeros((1, padding_len), dtype=torch.int32)
        if key == "tool_protocol":
            return torch.full((1, padding_len, 2), -1, dtype=torch.int32)
        if key == "teacher_indices":
            return torch.full((1, padding_len), -1, dtype=torch.long)
        if key in ("teacher_logprobs", "target_token_ids"):
            distillation_config = self.distillation_config
            assert distillation_config is not None, f"Padding {key} requires distillation_config"
            if key == "teacher_logprobs" and distillation_config.loss_config.uses_sampled_token_targets:
                return torch.zeros(1, padding_len, dtype=torch.float32)
            top_k = distillation_config.loss_config.top_k
            assert top_k is not None, f"Padding {key} requires loss_config.top_k"
            if key == "teacher_logprobs":
                return torch.zeros(1, padding_len, top_k, dtype=torch.float32)
            return torch.zeros(1, padding_len, top_k, dtype=torch.long)
        raise ValueError(f"Unknown pack loss input key: {key}")

    def _padding_seq_ctx(self, padding_len: int, *, with_routed_experts: bool | None = None) -> SequenceContext:
        pad_seq_ctx = _chunked_padding_seq_ctx(
            padding_len,
            position_layout="mrope_3d" if self.attrs["use_3d_position_ids"] else "2d",
        )
        attach_routes = self.attrs["has_routed_experts"] if with_routed_experts is None else with_routed_experts
        if attach_routes:
            # 显式哨兵只携带行数；SP 切分后按全局位置确定性填充，且不分配假路由张量。
            pad_seq_ctx.rollout_routed_experts = _RoutedExpertsPadding(padding_len)  # type: ignore[assignment]
        return pad_seq_ctx


def _get_sp_process_group(sp_mesh: DeviceMesh | None) -> dist.ProcessGroup | None:
    if sp_mesh is None or sp_mesh.size() <= 1:
        return None
    if not (dist.is_available() and dist.is_initialized()):
        return None
    group = sp_mesh.get_group()
    if not isinstance(group, dist.ProcessGroup):
        return None
    # broadcast_batch 仅对 nccl 选 CUDA、其余落 CPU；HCCL 等不支持的后端一致回退各 rank ray.get。
    backend = str(dist.get_backend(group)).lower()
    if "hccl" in backend or (backend != "nccl" and "gloo" not in backend):
        return None
    return group


def _fetch_unique_mm_refs(
    entries: list[ray.ObjectRef | _SliceObjectRef],
) -> tuple[list[torch.Tensor], list[int | tuple[int, int, int]]]:
    positions: dict[ray.ObjectRef, int] = {}
    order: list[int | tuple[int, int, int]] = []
    for entry in entries:
        if isinstance(entry, _SliceObjectRef):
            idx = positions.setdefault(entry.ref, len(positions))
            order.append((idx, entry.patch_start, entry.patch_end))
        else:
            idx = positions.setdefault(entry, len(positions))
            order.append(idx)
    return [torch.as_tensor(item) for item in ray.get(list(positions))], order


def _reassemble_mm_slices(views: Sequence[torch.Tensor], order: Sequence[int | tuple[int, int, int]]) -> torch.Tensor:
    parts = [views[item] if isinstance(item, int) else views[item[0]][item[1] : item[2]] for item in order]
    return torch.cat(parts, dim=0)


def resolve_mm_inputs(seq_ctx: SequenceContext, *, sp_mesh: DeviceMesh | None = None) -> None:
    """Resolve and deduplicate multimodal pixel refs into one CPU tensor.

    Under supported SP backends, rank 0 fetches and broadcasts one contiguous tensor plus restoration metadata; other
    backends fetch locally on every rank.
    """
    sp_group = _get_sp_process_group(sp_mesh)
    for name in MM_PIXEL_FIELDS:
        value = getattr(seq_ctx, name, None)
        if value is None or isinstance(value, torch.Tensor):
            continue
        assert isinstance(value, list) and all(isinstance(ref, (ray.ObjectRef, _SliceObjectRef)) for ref in value), (
            f"{name} must be a list of Ray ObjectRef, got {type(value)}"
        )
        if sp_group is None:
            items, order = _fetch_unique_mm_refs(value)
            setattr(seq_ctx, name, _reassemble_mm_slices(items, order))
            continue
        # 仅 SP rank 0 拉取并拼接；异常时广播错误文本（而非 tensor）唤醒 follower，防止通信死锁。
        leader_exc: Exception | None = None
        payload: torch.Tensor | tuple[torch.Tensor, list[int], list[int | tuple[int, int, int]]] | str | None = None
        if dist.get_rank(sp_group) == 0:
            try:
                items, order = _fetch_unique_mm_refs(value)
                packed = torch.cat(items, dim=0)
                needs_reassembly = len(items) < len(order) or any(not isinstance(item, int) for item in order)
                payload = (packed, [item.size(0) for item in items], order) if needs_reassembly else packed
            except Exception as exc:
                leader_exc = exc
                payload = f"{type(exc).__name__}: {exc}"
        resolved, _, _ = broadcast_batch(payload, sp_group)
        if isinstance(resolved, str):
            raise leader_exc or RuntimeError(f"SP rank 0 failed to resolve {name}: {resolved}")
        if isinstance(resolved, tuple):
            unique_cat, row_counts, order = resolved
            views = torch.split(unique_cat, row_counts, dim=0)
            resolved = _reassemble_mm_slices(views, order)
        setattr(seq_ctx, name, resolved)


def _chunked_padding_seq_ctx(length: int, *, position_layout: PositionLayout) -> SequenceContext:
    """Build an all-padding CPU context split into short attention segments.

    Args:
        length (int): Total padding tokens.
        position_layout (PositionLayout): 2D text or 3D MRoPE position IDs.

    Returns:
        SequenceContext: The CPU padding context.
    """
    chunk_lengths = [min(PADDING_CHUNK_SIZE, length - offset) for offset in range(0, length, PADDING_CHUNK_SIZE)]
    pad_tokens = tuple(torch.zeros(1, chunk_len, dtype=torch.long) for chunk_len in chunk_lengths)
    seq_ctx = SequenceContext.from_input_ids(pad_tokens, device="cpu")  # type: ignore[arg-type]
    seq_ctx.num_padding = length
    if position_layout == "mrope_3d":
        seq_ctx.position_ids = torch.cat(
            [torch.arange(chunk_len, dtype=torch.long).view(1, 1, -1).expand(3, 1, -1) for chunk_len in chunk_lengths],
            dim=-1,
        )  # type: ignore[assignment]
    return seq_ctx
