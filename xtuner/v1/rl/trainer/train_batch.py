"""Worker-local training batch: the single complete CPU sample source.

``TrainBatch`` owns the one-time next-token shift, the CPU sample records and the pack materialization round-trip. The
training worker only holds a ``TrainBatch | None``; roles and consumers borrow it through method arguments.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Collection, Final, Iterator, Literal, Mapping, Sequence, cast

import numpy as np
import ray
import torch
import torch.distributed as dist

from xtuner.v1.data_proto.rl_data import MM_PIXEL_FIELDS, RolloutState
from xtuner.v1.data_proto.sequence_context import SequenceContext
from xtuner.v1.model.base import TransformerConfig
from xtuner.v1.model.compose.base import BaseComposeConfig
from xtuner.v1.train.sp_batch_broadcast import broadcast_batch

from .pack import RankPlan, TokenBatchProto


if TYPE_CHECKING:
    from torch.distributed.device_mesh import DeviceMesh

    from xtuner.v1.rl.distillation import DistillationConfig, DistillationTrainerAdapter

    from .worker import TrainBatchAttr


_UINT16_CAPACITY = 1 << 16
# One padded attention sequence per chunk: long all-padding packs must not become one
# 256K-512K FlashAttention call whose O(L^2) cost is pure waste.
PADDING_CHUNK_SIZE: Final = 1024
# Teacher targets wider than this are full-vocabulary logits in disguise (a single
# 256K-token pack reaches 121 GiB), so they must never reach Host CPU caching.
MAX_CACHED_TEACHER_TOP_K: Final = 256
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


@dataclass(frozen=True)
class CompactTeacherTargets:
    """Teacher targets stored only at supervised positions of one sample.

    Prompt and padding positions carry no distillation signal, so keeping their
    ``-100`` rows is pure Host RAM: agent-style prompts mask 70%-95% of a long
    sequence. Only ``shifted_labels != -100`` positions are stored and the dense
    ``[1, T]`` / ``[1, T, K]`` view is rebuilt on CPU for one pack at a time.

    Args:
        logprobs (torch.Tensor): float32 CPU tensor of shape ``[N_valid]`` for
            sampled-token targets or ``[N_valid, K]`` for Top-K targets.
        token_ids (torch.Tensor | None): int32 CPU ``[N_valid, K]`` Top-K token
            ids; ``None`` for sampled-token targets. int32 halves the Host RAM
            and D2H/H2D traffic and safely covers vocabularies below ``2**31``.
    """

    logprobs: torch.Tensor
    token_ids: torch.Tensor | None = None

    @classmethod
    def from_dense(
        cls,
        shifted_labels: torch.Tensor,
        logprobs: torch.Tensor,
        token_ids: torch.Tensor | None = None,
        *,
        ignore_idx: int = -100,
    ) -> CompactTeacherTargets:
        """Compact one full-length sample row into its supervised positions.

        Args:
            shifted_labels (torch.Tensor): Full-length ``[1, T]`` labels of the sample.
            logprobs (torch.Tensor): Full-length ``[1, T]`` or ``[1, T, K]`` Teacher logprobs.
            token_ids (torch.Tensor | None): Full-length Top-K token ids, matching ``logprobs``.
            ignore_idx (int): Label value of unsupervised positions.

        Returns:
            CompactTeacherTargets: The supervised-position-only targets.
        """
        labels = shifted_labels.reshape(-1)
        seq_len = labels.numel()
        # All shape / width / dtype guards run before any D2H copy: a mistakenly
        # passed GPU full-vocab tensor must fail here instead of OOMing Host RAM.
        if logprobs.ndim not in (2, 3) or tuple(logprobs.shape[:2]) != (1, seq_len):
            raise ValueError(
                f"Teacher logprobs shape {tuple(logprobs.shape)} must be (1, {seq_len}) or (1, {seq_len}, K)"
            )
        if logprobs.ndim == 3 and logprobs.shape[-1] > MAX_CACHED_TEACHER_TOP_K:
            raise ValueError(
                f"Teacher target width K={logprobs.shape[-1]} exceeds the CPU cache guard "
                f"({MAX_CACHED_TEACHER_TOP_K}); full-vocab distillation must stream on GPU without CPU writeback"
            )
        if token_ids is not None:
            if logprobs.ndim != 3:
                raise ValueError("Teacher token ids are only valid for 3D Top-K logprobs")
            if tuple(token_ids.shape) != tuple(logprobs.shape):
                raise ValueError(
                    f"Teacher token ids shape {tuple(token_ids.shape)} must match logprobs {tuple(logprobs.shape)}"
                )
            if token_ids.is_floating_point() or token_ids.is_complex() or token_ids.dtype == torch.bool:
                raise ValueError(f"Teacher token ids must be integer tensors, got {token_ids.dtype}")

        # Slice the supervised positions on the source device first, then move only
        # the compact slice to CPU.
        mask = labels != ignore_idx
        mask_logprobs = mask.to(device=logprobs.device)
        compact_logprobs = logprobs.detach().reshape(seq_len, *logprobs.shape[2:])[mask_logprobs]
        compact_logprobs = compact_logprobs.to(device="cpu", dtype=torch.float32)
        compact_ids = None
        if token_ids is not None:
            mask_ids = mask.to(device=token_ids.device)
            selected_ids = token_ids.detach().reshape(seq_len, *token_ids.shape[2:])[mask_ids].to(device="cpu")
            if selected_ids.numel() and (
                int(selected_ids.min()) < 0 or int(selected_ids.max()) > torch.iinfo(torch.int32).max
            ):
                raise ValueError("Teacher token ids must fit int32")
            compact_ids = selected_ids.to(dtype=torch.int32).contiguous()
        return cls(logprobs=compact_logprobs.contiguous(), token_ids=compact_ids)

    def expand_fields(self, shifted_labels: torch.Tensor, *, ignore_idx: int = -100) -> dict[str, torch.Tensor]:
        """Rebuild one sample's dense CPU target fields for pack
        materialization.

        ``teacher_logprobs`` stays float32; ``target_token_ids`` widens to int64
        because downstream loss gathers index with long tensors.

        Args:
            shifted_labels (torch.Tensor): Full-length ``[1, T]`` labels of the sample.
            ignore_idx (int): Label value of unsupervised positions.

        Returns:
            dict[str, torch.Tensor]: Dense ``[1, T]`` / ``[1, T, K]`` target fields, zero on ignored positions.
        """
        mask = shifted_labels.reshape(-1) != ignore_idx
        if int(mask.sum()) != self.logprobs.shape[0]:
            raise ValueError(
                f"Compact Teacher targets hold {self.logprobs.shape[0]} supervised rows but the sample has "
                f"{int(mask.sum())}; the targets belong to a different label layout"
            )
        dense_shape = (1, mask.numel(), *self.logprobs.shape[1:])
        dense_logprobs = torch.zeros(dense_shape, dtype=torch.float32)
        dense_logprobs[0, mask] = self.logprobs
        fields = {"teacher_logprobs": dense_logprobs}
        if self.token_ids is not None:
            dense_ids = torch.zeros(dense_shape, dtype=torch.long)
            dense_ids[0, mask] = self.token_ids.long()
            fields["target_token_ids"] = dense_ids
        return fields


@dataclass
class TrainSample:
    """CPU training tensors of one rollout sample.

    ``values``, ``returns`` and ``advantages`` start as ``None`` and are filled by later stages. The source ``seq_ctx``
    keeps object refs unresolved; each pack resolves them again from the pristine cache. ``teacher_targets`` is the
    single Teacher slot: the Rollout Teacher adapter fills a field dict at construction, while the Train Teacher stage
    overwrites it with :class:`CompactTeacherTargets`. ``tool_protocol`` lives outside that slot so Stage 3 never drops
    the tool-call protocol audit rows.
    """

    seq_ctx: SequenceContext
    shifted_labels: torch.Tensor
    rollout_logprobs: torch.Tensor | None
    teacher_index: int | None
    teacher_targets: dict[str, torch.Tensor] | CompactTeacherTargets
    tool_protocol: torch.Tensor | None = None
    reward_score: float | None = None
    values: torch.Tensor | None = None
    returns: torch.Tensor | None = None
    advantages: torch.Tensor | None = None


@dataclass(frozen=True)
class FullPack:
    """One packed CPU training unit.

    ``indices`` address ``TrainBatch`` samples, ``lengths`` are their real (unpadded) token counts and ``full_data``
    holds the complete packed ``seq_ctx`` plus the aligned loss fields.
    """

    indices: tuple[int, ...]
    lengths: tuple[int, ...]
    full_data: dict


@dataclass(frozen=True)
class PackSpec:
    """Immutable description of what one consumer needs from a training pack.

    Every role declares its exact requirements instead of resolving refs and moving
    tensors itself, so ``TrainBatch`` stays the single pack-materialization exit.

    Args:
        need_visual (bool): Resolve multimodal pixels and grids. False strips every
            visual field, which is required when the model runs ``only_llm_forward``.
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
    """

    need_visual: bool
    need_routed_experts: bool
    offload_rollout_routed_experts: bool = False
    position_layout: PositionLayout = "2d"
    loss_keys: tuple[str, ...] | None = ()
    require_teacher_targets: bool = False
    sp_mesh: DeviceMesh | None = None
    device: torch.device | str = "cuda"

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
    ) -> PackSpec:
        """Derive a pack spec from a role's model config.

        ``need_visual`` is true only for a composed vision-language model that actually
        runs its vision tower. ``position_layout`` is forced to ``"2d"`` whenever the
        consumer does not run vision; otherwise the caller's layout is kept so real packs
        and dummy packs share one ``torch.compile`` shape.

        Args:
            model_cfg (TransformerConfig | BaseComposeConfig): Model config of the consumer.
            need_routed_experts (bool): Whether the consumer reads MoE routed experts.
            offload_rollout_routed_experts (bool): Keep routed experts on CPU.
            position_layout (Literal["2d", "mrope_3d"]): Position-id layout of real and
                dummy packs.
            loss_keys (tuple[str, ...] | None): Extra loss fields every pack must carry;
                ``()`` materializes only ``shifted_labels`` and ``None`` requests all fields.
            require_teacher_targets (bool): Fail fast on samples without Teacher targets.
            sp_mesh (DeviceMesh | None): Sequence-parallel mesh.
            device (torch.device | str): Device the ready pack is moved to.

        Returns:
            PackSpec: The consumer's exact pack requirements.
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
    """Validate, materialize and round-trip one local training batch.

    Args:
        states (list[RolloutState]): This DP rank's rollout states, in plan order.
        rank_plan (RankPlan): Local pack indices addressing ``states``.
        attrs (TrainBatchAttr): Batch-level attributes shared by all workers.
        teacher_adapter (DistillationTrainerAdapter): Rollout teacher target adapter.
        pack_max_length (int): Token capacity of one pack.
        model_cfg (TransformerConfig | BaseComposeConfig): Model config used for
            routed-expert padding.
        teacher_loss_keys (list[str]): Extra loss fields required on every pack.
        distillation_config (DistillationConfig | None): Distillation config used to
            size teacher padding fields.
    """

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
        self._samples: list[TrainSample] = [
            self._build_sample(state, attrs["use_3d_position_ids"], teacher_adapter) for state in states
        ]

        if "trial_supervised_tokens" in attrs:
            totals = attrs["trial_supervised_tokens"]
            for sample, index in zip(self._samples, rank_plan.global_indices, strict=True):
                if not 0 <= index < len(totals):
                    raise ValueError(f"Invalid global sample index {index} for trial_supervised_tokens")
                count = totals[index]
                if type(count) is not int or count < int(sample.shifted_labels.ne(-100).sum()):
                    raise ValueError(f"Invalid trial_supervised_tokens[{index}]={count!r}")

    def materialize(
        self,
        indices: tuple[int, ...],
        *,
        requested_keys: set[str] | None = None,
        pad_to: int | None = None,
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
                ``[sum(lengths), pack_max_length]``. Defaults to ``self.pack_max_length``.
                For an empty pack, ``pad_to=0`` is clamped to ``1``.

        Returns:
            FullPack: The packed CPU sequence context and loss fields.
        """
        samples = [self._samples[index] for index in indices]
        lengths = tuple(sample.shifted_labels.shape[1] for sample in samples)
        total_tokens = sum(lengths)
        if total_tokens > self.pack_max_length:
            raise ValueError(f"Pack tokens {total_tokens} exceed pack_max_length {self.pack_max_length}")
        target_length = self.pack_max_length if pad_to is None else pad_to
        if type(target_length) is not int:
            raise ValueError(f"pad_to must be an int, got {type(target_length).__name__} ({target_length!r})")
        if target_length < total_tokens or target_length > self.pack_max_length:
            raise ValueError(f"pad_to ({target_length}) must be in [{total_tokens}, {self.pack_max_length}]")
        if not samples and target_length == 0:
            target_length = 1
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
            # #2444: 每条 Trial 的监督 token 总数,用于 sample 级归约;未监督位置清零。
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
        if padding_len > 0:
            seq_ctx_list.append(self._padding_seq_ctx(padding_len))
        seq_ctx = SequenceContext.cat(seq_ctx_list)
        assert seq_ctx.input_ids is not None
        seq_len = seq_ctx.input_ids.shape[1]
        for key, value in fields.items():
            if value is None:
                continue
            assert value.shape[1] == seq_len, f"{key}: {value.shape[1]} vs {seq_len}"
        return FullPack(indices, lengths, {"seq_ctx": seq_ctx, **fields})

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
            yield self._materialize_pack(tuple(indices), spec, pad_to=target_length)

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
        self._attach_routed_experts_shard(ready_seq, (dummy_len,), spec=spec)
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
        positions (``shifted_labels != -100``) are kept, so prompt and padding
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
            sample.teacher_targets = CompactTeacherTargets.from_dense(sample.shifted_labels, logprobs, token_ids)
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
            # ``teacher_indices`` only routes samples, so it never satisfies a
            # target check on its own. Both target sources count: the Rollout
            # Teacher field dict and CompactTeacherTargets.
            for index in indices:
                targets = self._samples[index].teacher_targets
                available: Mapping[str, torch.Tensor | None]
                if isinstance(targets, CompactTeacherTargets):
                    available = {"teacher_logprobs": targets.logprobs, "target_token_ids": targets.token_ids}
                else:
                    available = targets
                missing = [key for key in required if available.get(key) is None]
                if missing:
                    raise ValueError(f"Sample {index} is missing Teacher targets {missing} before this stage")
        # ``loss_keys=()`` means "only shifted_labels"; ``None`` requests the full set.
        allowed_keys = None if spec.loss_keys is None else {"shifted_labels", *spec.loss_keys}
        full_pack = self.materialize(indices, requested_keys=allowed_keys, pad_to=pad_to)
        seq_ctx = full_pack.full_data["seq_ctx"]
        # 先暂存 raw refs 并置空：全长路由表不参与 to(device)/split(sp_mesh),
        # 避免 SequenceContext 出现「input_ids 未切、routed_experts 已切」的半切分态。
        # full_pack 是每次物化的新外层对象,TrainSample 缓存的原 Ref 不会被改动。
        raw_routed_experts = seq_ctx.rollout_routed_experts
        seq_ctx.rollout_routed_experts = None
        self._apply_visual_spec(seq_ctx, spec)
        # A 2D consumer (plain-text model or only_llm_forward) must see the same layout
        # on real packs as on dummy packs; position_ids=None rebuilds standard packed
        # 2D positions from cu_seq_lens inside SequenceContext.__init__.
        drop_3d_position_ids = (
            spec.position_layout == "2d" and seq_ctx.position_ids is not None and seq_ctx.position_ids.ndim == 3
        )
        ready_seq_ctx = seq_ctx.copy(position_ids=None) if drop_3d_position_ids else seq_ctx.copy()
        ready_seq_ctx = ready_seq_ctx.to(spec.device).split(spec.sp_mesh)
        self._attach_routed_experts_shard(ready_seq_ctx, raw_routed_experts, spec=spec)
        loss_fields = {key: value for key, value in full_pack.full_data.items() if key != "seq_ctx"}
        return ReadyPack(
            indices=full_pack.indices,
            seq_ctx=ready_seq_ctx,
            loss_fields=loss_fields,
            lengths=full_pack.lengths,
        )

    def _make_all_padding_pack(self, spec: PackSpec, *, length: int | None = None) -> ReadyPack:
        # RLDataPacker emits () for DP ranks with fewer packs; those slots still have to
        # run a forward on every rank, so materialize them as a real padding pack.
        target_len = self.pack_max_length if length is None else length
        if target_len == 0:
            target_len = 1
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

        One key set serves both ``materialize(())`` and empty scheduling slots: every
        always-present key stays in the dict (``None`` when not requested or disabled),
        while batch-gated Teacher keys appear only when this batch enables and the
        consumer requests them.
        """
        batch_keys = set(self._loss_keys())
        fields: dict[str, torch.Tensor | None] = {}
        for key in dict.fromkeys((*_ALWAYS_PRESENT_LOSS_KEYS, *batch_keys, *explicit_keys)):
            if key == "trial_grad_tokens":
                # 只由下方 attr 单点条件生成，避免无 trial_supervised_tokens 时空/真实 pack 分叉（P2-1）。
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
            # only_llm_forward models assert that no visual payload reaches them.
            seq_ctx.pixel_values = None
            seq_ctx.pixel_values_videos = None
            seq_ctx.image_grid_thw = None
            seq_ctx.video_grid_thw = None
            seq_ctx.mm_token_type_ids = None
            seq_ctx.num_img_tokens = None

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
        return TrainSample(
            seq_ctx=seq_ctx,
            shifted_labels=shifted_labels_t,
            rollout_logprobs=rollout_logprobs,
            teacher_index=teacher_index,
            teacher_targets=teacher_targets,
            tool_protocol=tool_protocol,
            reward_score=float(state.reward["score"])
            if state.reward is not None and "score" in state.reward
            else None,
        )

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
        if "teacher_logprobs" in keys or "target_token_ids" in keys:
            if isinstance(targets, CompactTeacherTargets):
                fields.update(targets.expand_fields(sample.shifted_labels))
            else:
                fields.update(targets)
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

    def _padding_seq_ctx(self, padding_len: int) -> SequenceContext:
        pad_seq_ctx = _chunked_padding_seq_ctx(
            padding_len,
            position_layout="mrope_3d" if self.attrs["use_3d_position_ids"] else "2d",
        )
        if self.attrs["has_routed_experts"]:
            # 占位张量只携带 padding 行数;真实路由值在 SP 切分后按全局位置确定性填充,
            # 这里绝不能调用 randint: 否则 materialize() 就会扰动全局 CPU RNG。
            pad_seq_ctx.rollout_routed_experts = torch.zeros((padding_len, 1, 1), dtype=torch.long)
        return pad_seq_ctx


def get_train_seq_ctx(
    input_ids: torch.LongTensor,
    position_ids: np.ndarray | None = None,
    multimodal_train_info: dict | None = None,
    *,
    prompt_length: int | None = None,
) -> SequenceContext:
    """Build a CPU ``SequenceContext`` for one training sample.

    Args:
        input_ids (torch.LongTensor): Model input tokens with shape ``(1, seq_len)``.
        position_ids (np.ndarray | None): Optional position ids. A 3D array triggers
            the VLM MRoPE layout; a prompt-only position segment is extended to cover
            the whole input.
        multimodal_train_info (dict | None): Optional multimodal payload with
            image/video pixels, grids and prompt modality IDs.
        prompt_length (int | None): Expanded prompt length before response tokens.
            Defaults to the whole input for prompt-only callers.

    Returns:
        SequenceContext: The CPU sequence context of the sample.
    """
    if prompt_length is not None and not 0 <= prompt_length <= input_ids.size(-1):
        raise ValueError(f"prompt_length {prompt_length} is outside training sequence length {input_ids.size(-1)}")
    seq_ctx = SequenceContext.from_input_ids((input_ids,), device="cpu")
    position_ids_t = _to_cpu_tensor(position_ids, dtype=torch.long)
    if position_ids_t is not None and len(position_ids_t.shape) == 3:
        # Match get_rope_index_3: response text continues from a single global
        # max(T, H, W), not per-axis maxima.
        num_extend = input_ids.size(-1) - position_ids_t.size(-1)
        if num_extend > 0:
            max_value = position_ids_t.amax()
            response_position_ids = (
                torch.arange(1, num_extend + 1, device=position_ids_t.device, dtype=position_ids_t.dtype)
                .view(1, 1, -1)
                .expand(3, 1, -1)
                + max_value
            )
            position_ids_t = torch.cat([position_ids_t, response_position_ids], dim=-1)
        seq_ctx.position_ids = position_ids_t  # type: ignore[assignment]
        assert position_ids_t.size(-1) == input_ids.size(-1)

    if multimodal_train_info:
        seq_ctx.pixel_values = multimodal_train_info.get("pixel_values")
        seq_ctx.image_grid_thw = _to_cpu_tensor(multimodal_train_info.get("image_grid_thw"), dtype=torch.long)
        seq_ctx.pixel_values_videos = multimodal_train_info.get("pixel_values_videos")
        seq_ctx.video_grid_thw = _to_cpu_tensor(multimodal_train_info.get("video_grid_thw"), dtype=torch.long)
        mm_token_type_ids = _to_cpu_tensor(multimodal_train_info.get("mm_token_type_ids"), dtype=torch.long)
        if mm_token_type_ids is not None:
            expected_prompt_length = input_ids.size(-1) if prompt_length is None else prompt_length
            if mm_token_type_ids.shape == (1, expected_prompt_length):
                # Prompt-only coverage: TrainBatch has already dropped the last input
                # token; response inputs are text, so the response region stays 0.
                seq_ctx.mm_token_type_ids = torch.nn.functional.pad(
                    mm_token_type_ids, (0, input_ids.size(-1) - expected_prompt_length), value=0
                )
            elif mm_token_type_ids.shape == (1, input_ids.size(-1)):
                # Full-sequence coverage: the producer (e.g. an agentic loop whose tool
                # results carry images) already marked visual tokens in the response region.
                seq_ctx.mm_token_type_ids = mm_token_type_ids
            else:
                raise ValueError(
                    f"mm_token_type_ids shape {tuple(mm_token_type_ids.shape)} does not match "
                    f"training prompt shape (1, {expected_prompt_length}) or full sequence "
                    f"shape (1, {input_ids.size(-1)})"
                )
        num_img_tokens = multimodal_train_info.get("num_img_tokens")
        if num_img_tokens is not None:
            seq_ctx.num_img_tokens = [num_img_tokens]
    return seq_ctx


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


def _fetch_unique_mm_refs(refs: list[ray.ObjectRef]) -> tuple[list[torch.Tensor], list[int]]:
    positions: dict[ray.ObjectRef, int] = {}
    order = [positions.setdefault(ref, len(positions)) for ref in refs]
    return [torch.as_tensor(item) for item in ray.get(list(positions))], order


def resolve_mm_inputs(seq_ctx: SequenceContext, *, sp_mesh: DeviceMesh | None = None) -> None:
    """Materialize multimodal pixel-value object refs into one CPU tensor.

    Repeated refs in one field are fetched once and expanded back in original
    order. Under SP (NCCL or Gloo), only ``sp_rank == 0`` calls ``ray.get`` and
    broadcasts one contiguous tensor (plus ``(row_counts, order)`` when refs
    repeat) via :func:`broadcast_batch`; unsupported backends fall back to
    per-rank ``ray.get``.

    Args:
        seq_ctx (SequenceContext): Packed CPU context whose pixel refs are resolved.
        sp_mesh (DeviceMesh | None): Optional sequence-parallel mesh.

    Returns:
        None
    """
    sp_group = _get_sp_process_group(sp_mesh)
    for name in MM_PIXEL_FIELDS:
        value = getattr(seq_ctx, name, None)
        if value is None or isinstance(value, torch.Tensor):
            continue
        assert isinstance(value, list) and all(isinstance(ref, ray.ObjectRef) for ref in value), (
            f"{name} must be a list of Ray ObjectRef, got {type(value)}"
        )
        if sp_group is None:
            items, order = _fetch_unique_mm_refs(value)
            setattr(seq_ctx, name, torch.cat([items[i] for i in order], dim=0))
            continue
        # 仅 SP rank 0 拉取并拼接；异常时广播错误文本（而非 tensor）唤醒 follower，防止通信死锁。
        leader_exc: Exception | None = None
        payload: torch.Tensor | tuple[torch.Tensor, list[int], list[int]] | str | None = None
        if dist.get_rank(sp_group) == 0:
            try:
                items, order = _fetch_unique_mm_refs(value)
                packed = torch.cat(items, dim=0)
                payload = (packed, [item.size(0) for item in items], order) if len(items) < len(order) else packed
            except Exception as exc:
                leader_exc = exc
                payload = f"{type(exc).__name__}: {exc}"
        resolved, _, _ = broadcast_batch(payload, sp_group)
        if isinstance(resolved, str):
            raise leader_exc or RuntimeError(f"SP rank 0 failed to resolve {name}: {resolved}")
        if isinstance(resolved, tuple):
            unique_cat, row_counts, order = resolved
            views = torch.split(unique_cat, row_counts, dim=0)
            resolved = torch.cat([views[i] for i in order], dim=0)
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


def _build_routed_experts_shard(
    raw_routed_experts: object,
    *,
    total_len: int,
    shard_start: int,
    shard_size: int,
    model_cfg: TransformerConfig | BaseComposeConfig,
) -> torch.Tensor | None:
    """Resolve the pack refs and stream-copy only this SP rank's route rows.

    Every rank fetches and validates the whole pack before clipping to
    ``[shard_start, shard_start + shard_size)``, so an out-of-range expert id or a
    row-count mismatch fails symmetrically on all SP ranks before any collective runs.
    A single ``1/sp_size`` output is allocated; the full-length table never exists.

    Args:
        raw_routed_experts (object): Raw per-sample refs (``ray.ObjectRef`` or
            ``list[ray.ObjectRef]``) or a padding placeholder.
        total_len (int): Un-padded global token count of the pack.
        shard_start (int): Global offset of this SP rank's first local token.
        shard_size (int): Local token count of this SP rank.
        model_cfg (TransformerConfig | BaseComposeConfig): Model config carrying the MoE sizes.

    Returns:
        torch.Tensor | None: Local routed-expert shard, or None for dense models.
    """
    language_cfg = _language_cfg(model_cfg)
    n_routed_experts = getattr(language_cfg, "n_routed_experts", 0)
    if not n_routed_experts:
        return None
    num_layers = language_cfg.num_hidden_layers
    num_experts = language_cfg.num_experts_per_tok
    storage_dtype = _rollout_routed_experts_storage_dtype(n_routed_experts)

    if not isinstance(raw_routed_experts, (list, tuple)):
        raise ValueError(f"Invalid rollout_routed_expert_refs type: {type(raw_routed_experts)}")
    entries: Sequence[object] = raw_routed_experts

    # 先把 pack 内所有 Ref 收齐并一次性 ray.get: 各 SP rank 拉取的条目集合完全一致,
    # 后续校验才能在进入任何集体通信前对称报错。
    pending_refs: list[ray.ObjectRef] = []
    for entry in entries:
        if isinstance(entry, ray.ObjectRef):
            pending_refs.append(entry)
        elif isinstance(entry, list):
            for ref in entry:
                if not isinstance(ref, ray.ObjectRef):
                    raise ValueError(f"Invalid rollout_routed_expert_refs element type: {type(ref)}")
                pending_refs.append(ref)
        elif isinstance(entry, bool) or not isinstance(entry, (int, torch.Tensor)):
            raise ValueError(f"Invalid rollout_routed_expert_refs type: {type(entry)}")

    resolved_refs = ray.get(pending_refs) if pending_refs else []
    shard_end = shard_start + shard_size
    out = torch.empty((shard_size, num_layers, num_experts), dtype=storage_dtype)

    pos = 0
    ref_idx = 0
    for entry in entries:
        step: int | None = None
        if isinstance(entry, int):
            step = entry
        elif isinstance(entry, torch.Tensor):
            step = entry.size(0)
        if step is not None:
            # Pack 内 padding 槽位: 用全局位置确定性路由填充, 保证 MoE EP 均衡。
            ov_start, ov_end = max(pos, shard_start), min(pos + step, shard_end)
            if ov_start < ov_end:
                _fill_padding_routed_experts(
                    out[ov_start - shard_start : ov_end - shard_start],
                    global_start=ov_start,
                    n_routed_experts=n_routed_experts,
                )
            pos += step
            continue
        # 多轮轨迹首行是 SessionServer 首轮前置的全零对齐行（见 session_server.py），打包前统一丢弃 1 行。
        if isinstance(entry, list):
            n_chunks, drop = len(entry), 1
        else:
            n_chunks, drop = 1, 0
        for chunk in resolved_refs[ref_idx : ref_idx + n_chunks]:
            arr: np.ndarray = np.asarray(chunk).reshape(-1, num_layers, num_experts)
            if drop:
                n_drop = min(drop, arr.shape[0])
                arr, drop = arr[n_drop:], drop - n_drop
            if arr.shape[0] == 0:
                continue
            # 越界校验先于区间裁剪: 坏样本即使落在别的 rank 分片内, 本 rank 也对称报错。
            if storage_dtype == torch.uint16:
                _validate_routed_experts_uint16_range(arr)
            ov_start, ov_end = max(pos, shard_start), min(pos + arr.shape[0], shard_end)
            if ov_start < ov_end:
                out[ov_start - shard_start : ov_end - shard_start].numpy()[:] = arr[ov_start - pos : ov_end - pos]
            pos += arr.shape[0]
        ref_idx += n_chunks

    del resolved_refs
    assert pos == total_len, f"rollout_routed_experts.size(0) {pos} != input_ids.size(1) {total_len}"
    if shard_end > total_len:
        # 非整除 SP 对齐尾与 SequenceContext.split() 的补零逐比特一致。
        out[max(0, total_len - shard_start) :].zero_()
    return out


def _fill_padding_routed_experts(dst: torch.Tensor, *, global_start: int, n_routed_experts: int) -> None:
    """Fill padding routes deterministically and evenly across experts.

    ``expert_id(g, l, k) = (g * num_experts_per_tok + l + k) % n_routed_experts`` is a
    pure function of the global token position, so every SP rank derives bit-identical
    padding rows without touching PyTorch's global CPU RNG, and DeepEP fans each padding
    token out across experts evenly instead of piling every row onto expert 0.

    Args:
        dst (torch.Tensor): Local ``(n_tokens, num_layers, num_experts)`` slice to fill.
        global_start (int): Global position of ``dst[0]``.
        n_routed_experts (int): Number of routed experts.
    """
    n_tokens, num_layers, num_experts = dst.shape
    if n_tokens == 0:
        return
    period = n_routed_experts // math.gcd(n_routed_experts, num_experts)
    layer_slot = torch.arange(num_layers, dtype=torch.int64).view(1, num_layers, 1) + torch.arange(
        num_experts, dtype=torch.int64
    ).view(1, 1, num_experts)
    if period <= 1024 and n_tokens > period:
        # 周期 tile 只有 (P, L, K), 大 pack padding 也能按 L1 缓存级小块平铺。
        offsets = (torch.arange(period, dtype=torch.int64) * num_experts).view(period, 1, 1)
        tile = ((offsets + layer_slot) % n_routed_experts).to(dst.dtype)
        phase = global_start % period
        if phase:
            tile = torch.roll(tile, shifts=-phase, dims=0)
        for start in range(0, n_tokens, period):
            end = min(start + period, n_tokens)
            dst[start:end].copy_(tile[: end - start])
        return
    for start in range(0, n_tokens, 256):
        end = min(start + 256, n_tokens)
        positions = (torch.arange(global_start + start, global_start + end, dtype=torch.int64) * num_experts).view(
            -1, 1, 1
        )
        dst[start:end].copy_(((positions + layer_slot) % n_routed_experts).to(dst.dtype))


def _validate_routed_experts_uint16_range(rollout_routed_experts: np.ndarray) -> None:
    """Verify non-compact routed-expert IDs fit uint16 before narrowing copy.

    Args:
        rollout_routed_experts (np.ndarray): One resolved chunk of expert ids.
    """
    if rollout_routed_experts.size == 0 or rollout_routed_experts.dtype in (np.uint8, np.uint16):
        # uint8/uint16 必然可表示, 跳过全表 min/max 扫描 (LMDeploy uint16 零开销)。
        return
    min_expert_id = rollout_routed_experts.min()
    max_expert_id = rollout_routed_experts.max()
    if min_expert_id < 0 or max_expert_id >= _UINT16_CAPACITY:
        raise ValueError(
            f"Routed-expert IDs cannot be represented as uint16: min={min_expert_id}, max={max_expert_id}"
        )


def _language_cfg(model_cfg: TransformerConfig | BaseComposeConfig):
    return model_cfg.text_config if isinstance(model_cfg, BaseComposeConfig) else model_cfg


def _to_cpu_tensor(value: np.ndarray | None, *, dtype: torch.dtype | None = None) -> torch.Tensor | None:
    if value is None:
        return None
    assert isinstance(value, np.ndarray), f"Expected np.ndarray, got {type(value)}"
    return torch.as_tensor(value, dtype=dtype, device="cpu")


def _rollout_routed_experts_storage_dtype(n_routed_experts: int) -> torch.dtype:
    """Choose a compact lossless dtype for stored routed-expert IDs."""
    if n_routed_experts <= _UINT16_CAPACITY:
        return torch.uint16
    return torch.long
