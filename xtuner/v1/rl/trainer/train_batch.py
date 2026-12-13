"""Worker-local training batch: the single complete CPU sample source.

``TrainBatch`` owns the one-time next-token shift, the CPU sample records and the pack materialization round-trip. The
training worker only holds a ``TrainBatch | None``; roles and consumers borrow it through method arguments.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Final, Iterator, Literal, Mapping, Sequence, cast

import numpy as np
import ray
import torch

from xtuner.v1.data_proto.rl_data import MM_PIXEL_FIELDS, RolloutState
from xtuner.v1.data_proto.sequence_context import SequenceContext
from xtuner.v1.model.base import TransformerConfig
from xtuner.v1.model.compose.base import BaseComposeConfig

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
# Fields emitted by every non-empty pack; empty scheduling packs mirror the same key set.
_STANDARD_PACK_LOSS_KEYS: Final = ("shifted_labels", "advantages", "rollout_logprobs", "returns", "old_values")
# Optional fields that exist only when the batch enables them (controller-derived
# ``pack_loss_keys`` or the actor's teacher keys). Empty scheduling packs must mirror
# the batch's choice (None when disabled) so every DP rank takes identical collective
# branches; never synthesize zero tensors for disabled optional fields.
_BATCH_ONLY_LOSS_KEYS: Final = frozenset(
    {"rollout_logprobs", "teacher_logprobs", "target_token_ids", "teacher_indices"}
)


def _is_composed_model_cfg(model_cfg: object | None) -> bool:
    """Return whether ``model_cfg`` is a composed vision-language config.

    Args:
        model_cfg: Model config of any consumer, possibly ``None`` or a test stub.

    Returns:
        bool: True when the config exposes both ``vision_config`` and ``text_config``.
    """
    return model_cfg is not None and hasattr(model_cfg, "vision_config") and hasattr(model_cfg, "text_config")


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
    overwrites it with :class:`CompactTeacherTargets`.
    """

    seq_ctx: SequenceContext
    shifted_labels: torch.Tensor
    rollout_logprobs: torch.Tensor | None
    teacher_index: int | None
    teacher_targets: dict[str, torch.Tensor] | CompactTeacherTargets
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
        offload_rollout_routed_experts (bool): Keep routed experts on CPU during
            :meth:`SequenceContext.to`; must be set before the device move.
        strip_mm_token_type_ids (bool): Drop ``mm_token_type_ids`` after resolving
            visuals, for models that do not accept modality IDs.
        position_layout (Literal["2d", "mrope_3d"]): Position-id layout of dummy packs.
        loss_keys (tuple[str, ...]): Extra loss fields the consumer reads from every pack;
            used to synthesize all-padding packs for empty scheduling slots.
        require_teacher_targets (bool): Fail fast when a sample has no Teacher targets.
        sp_mesh (DeviceMesh | None): Sequence-parallel mesh, or None without SP.
        device (torch.device | str): Device the ready pack is moved to.
    """

    need_visual: bool
    need_routed_experts: bool
    offload_rollout_routed_experts: bool = False
    strip_mm_token_type_ids: bool = False
    position_layout: PositionLayout = "2d"
    loss_keys: tuple[str, ...] = ()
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
        strip_mm_token_type_ids: bool = False,
        position_layout: PositionLayout = "2d",
        loss_keys: tuple[str, ...] = (),
        require_teacher_targets: bool = False,
        sp_mesh: DeviceMesh | None = None,
        device: torch.device | str = "cuda",
    ) -> PackSpec:
        """Derive a pack spec from a role's model config.

        ``need_visual`` is true only for a composed vision-language model that actually
        runs its vision tower. ``position_layout`` is forced to ``"2d"`` when the
        consumer is known to be text-only (``only_llm_forward=True`` or a plain-text
        ``TransformerConfig`` without MRoPE); otherwise the caller's layout is kept so
        that real packs and dummy packs share one ``torch.compile`` shape.

        Args:
            model_cfg (TransformerConfig | BaseComposeConfig): Model config of the consumer.
            need_routed_experts (bool): Whether the consumer reads MoE routed experts.
            offload_rollout_routed_experts (bool): Keep routed experts on CPU.
            strip_mm_token_type_ids (bool): Drop modality IDs after resolving visuals.
            position_layout (Literal["2d", "mrope_3d"]): Position-id layout of real and
                dummy packs.
            loss_keys (tuple[str, ...]): Extra loss fields every pack must carry.
            require_teacher_targets (bool): Fail fast on samples without Teacher targets.
            sp_mesh (DeviceMesh | None): Sequence-parallel mesh.
            device (torch.device | str): Device the ready pack is moved to.

        Returns:
            PackSpec: The consumer's exact pack requirements.
        """
        if _is_composed_model_cfg(model_cfg):
            need_visual = not getattr(model_cfg, "only_llm_forward", False)
            if not need_visual:
                position_layout = "2d"
        elif isinstance(model_cfg, TransformerConfig):
            # Real plain-text LLM config: only keep MRoPE when its rope config carries
            # an mrope_section (e.g. a Qwen3.5-VL text backbone).
            need_visual = False
            rope_cfg = getattr(model_cfg, "rope_parameters_cfg", None)
            if getattr(rope_cfg, "mrope_section", None) is None:
                position_layout = "2d"
        else:
            # ``None`` or a lightweight test stub: no evidence of a text-only model,
            # so preserve the caller's layout instead of silently crushing MRoPE.
            need_visual = False
        return cls(
            need_visual=need_visual,
            need_routed_experts=need_routed_experts,
            offload_rollout_routed_experts=offload_rollout_routed_experts,
            strip_mm_token_type_ids=strip_mm_token_type_ids,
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
    sample_lengths: tuple[int, ...]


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

    def materialize(self, indices: tuple[int, ...], *, requested_keys: set[str] | None = None) -> FullPack:
        """Concatenate one pack's CPU samples and tail-pad it to capacity.

        Args:
            indices (tuple[int, ...]): Local sample indices of the pack.
            requested_keys (set[str] | None): Loss fields this stage explicitly reads.
                ``None`` keeps legacy behavior and materializes every batch field;
                otherwise only ``shifted_labels`` and the requested keys are built.
                Standard keys that were not requested stay present with ``None`` so
                every rank keeps the same dict shape, while unrequested Teacher
                target keys are omitted and never expanded.

        Returns:
            FullPack: The packed CPU sequence context and loss fields.
        """
        samples = [self._samples[index] for index in indices]
        lengths = tuple(sample.shifted_labels.shape[1] for sample in samples)
        padding_len = self.pack_max_length - sum(lengths)
        if padding_len < 0:
            raise ValueError(f"Pack tokens {sum(lengths)} exceed pack_max_length {self.pack_max_length}")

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
                teacher_fields = [self._teacher_fields(sample) for sample in samples]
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
            fields["shifted_labels"] = self._padding_loss_input("shifted_labels", padding_len)
            fields["advantages"] = (
                self._padding_loss_input("advantages", padding_len) if _wanted("advantages") else None
            )
            fields["rollout_logprobs"] = (
                self._padding_loss_input("rollout_logprobs", padding_len)
                if _wanted("rollout_logprobs") and "rollout_logprobs" in self._loss_keys()
                else None
            )
            for key in ("returns", "old_values"):
                fields[key] = (
                    self._padding_loss_input(key, padding_len) if _wanted(key) and key in self._loss_keys() else None
                )
            for key in self.teacher_loss_keys:
                if _wanted(key):
                    fields[key] = self._padding_loss_input(key, padding_len)

        if samples and padding_len > 0:
            fields = {
                key: (
                    torch.cat([cast(torch.Tensor, value), self._padding_loss_input(key, padding_len)], dim=1)
                    if value is not None
                    else None
                )
                for key, value in fields.items()
            }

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
    ) -> Iterator[ReadyPack]:
        """Materialize scheduled packs one at a time as ready forwards.

        Empty scheduling packs ``()`` materialize as full-length all-padding packs;
        they are never passed to ``SequenceContext.cat([])``.

        Args:
            pack_indices (Sequence[Sequence[int]]): Local sample indices of each pack.
            spec (PackSpec): The consumer's pack requirements.

        Yields:
            ReadyPack: Resolved, device-placed and SP-split packs.
        """
        for indices in pack_indices:
            yield self._materialize_pack(tuple(indices), spec)

    def iter_chunks(
        self,
        chunks: Sequence[Sequence[int]],
        spec: PackSpec,
    ) -> Iterator[ReadyPack]:
        """Materialize Teacher-style chunks one at a time as ready forwards.

        Args:
            chunks (Sequence[Sequence[int]]): Local sample indices of each chunk.
            spec (PackSpec): The consumer's pack requirements.

        Yields:
            ReadyPack: Resolved, device-placed and SP-split chunks.
        """
        yield from self.iter_packs(chunks, spec)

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
        if spec.need_routed_experts:
            language_cfg = _language_cfg(self.model_cfg)
            n_routed_experts = getattr(language_cfg, "n_routed_experts", 0)
            if n_routed_experts:
                seq_ctx.rollout_routed_experts = torch.randint(
                    low=0,
                    high=n_routed_experts,
                    size=(dummy_len, language_cfg.num_hidden_layers, language_cfg.num_experts_per_tok),
                    dtype=_rollout_routed_experts_storage_dtype(n_routed_experts),
                )
        seq_ctx.offload_rollout_routed_experts = spec.offload_rollout_routed_experts
        ready_seq = seq_ctx.to(spec.device).split(spec.sp_mesh)
        loss_fields: dict[str, torch.Tensor | None] = {
            "shifted_labels": torch.full((1, dummy_len), -100, dtype=torch.long)
        }
        return ReadyPack(indices=(), seq_ctx=ready_seq, loss_fields=loss_fields, sample_lengths=())

    def teacher_ids(self) -> list[int]:
        """Return the training Teacher indices this rank's samples route to.

        Returns:
            list[int]: Sorted Teacher indices present in this batch.
        """
        return sorted({sample.teacher_index for sample in self._samples if sample.teacher_index is not None})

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
        lengths = pack.lengths if isinstance(pack, FullPack) else pack.sample_lengths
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

    @staticmethod
    def _requested_loss_keys(spec: PackSpec) -> set[str] | None:
        """Return the loss fields one stage explicitly asked for.

        An empty ``PackSpec.loss_keys`` keeps legacy behavior: materialize every
        batch field. A non-empty list constrains work to ``shifted_labels`` plus
        the requested keys, so Stage 1/2/3 never expand or synthesize Teacher
        targets they do not read.

        Args:
            spec (PackSpec): The consumer's pack requirements.

        Returns:
            set[str] | None: Allowed loss keys, or None for legacy materialization.
        """
        if not spec.loss_keys:
            return None
        return {"shifted_labels", *spec.loss_keys}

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

    def _materialize_pack(self, indices: tuple[int, ...], spec: PackSpec) -> ReadyPack:
        if not indices:
            return self._make_all_padding_pack(spec)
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
        full_pack = self.materialize(indices, requested_keys=self._requested_loss_keys(spec))
        seq_ctx = full_pack.full_data["seq_ctx"]
        self._apply_pack_spec(seq_ctx, spec)
        # A 2D consumer (plain-text model or only_llm_forward) must see the same layout
        # on real packs as on dummy packs; position_ids=None rebuilds standard packed
        # 2D positions from cu_seq_lens inside SequenceContext.__init__.
        drop_3d_position_ids = (
            spec.position_layout == "2d" and seq_ctx.position_ids is not None and seq_ctx.position_ids.ndim == 3
        )
        ready_seq_ctx = seq_ctx.copy(position_ids=None) if drop_3d_position_ids else seq_ctx.copy()
        loss_fields = {key: value for key, value in full_pack.full_data.items() if key != "seq_ctx"}
        return ReadyPack(
            indices=full_pack.indices,
            seq_ctx=ready_seq_ctx.to(spec.device).split(spec.sp_mesh),
            loss_fields=loss_fields,
            sample_lengths=full_pack.lengths,
        )

    def _make_all_padding_pack(self, spec: PackSpec) -> ReadyPack:
        # RLDataPacker emits () for DP ranks with fewer packs; those slots still have to
        # run a forward on every rank, so materialize them as a real padding pack.
        # Fields follow the same key set as non-empty packs: batch-level optional keys
        # stay None when the batch did not enable them (a synthesized tensor on only
        # some DP ranks would unbalance cross-rank collectives and flip MTP mode).
        pack = self.make_dummy_pack(spec)
        batch_keys = set(self._loss_keys())
        allowed_keys = self._requested_loss_keys(spec)
        loss_fields: dict[str, torch.Tensor | None] = dict(pack.loss_fields)
        for key in (*_STANDARD_PACK_LOSS_KEYS, *self._loss_keys(), *spec.loss_keys):
            if key in loss_fields:
                continue
            if allowed_keys is not None and key not in allowed_keys:
                # Standard keys keep dict-key parity with real packs; Teacher target
                # keys are omitted entirely so Stage 1/2 never synthesize 384 MiB
                # zero tensors on empty scheduling slots.
                if key in _STANDARD_PACK_LOSS_KEYS:
                    loss_fields[key] = None
                continue
            if key in _BATCH_ONLY_LOSS_KEYS and key not in batch_keys:
                loss_fields[key] = None
            elif key in ("returns", "old_values") and key not in batch_keys and key not in spec.loss_keys:
                loss_fields[key] = None
            else:
                loss_fields[key] = self._padding_loss_input(key, self.pack_max_length)
        return ReadyPack(
            indices=(),
            seq_ctx=pack.seq_ctx,
            loss_fields=loss_fields,
            sample_lengths=(),
        )

    def _apply_pack_spec(self, seq_ctx: SequenceContext, spec: PackSpec) -> None:
        """Resolve only the refs this consumer declares, then set device-
        transfer flags before ``to()``."""
        if spec.need_visual:
            resolve_mm_inputs(seq_ctx)
            if spec.strip_mm_token_type_ids:
                seq_ctx.mm_token_type_ids = None
        else:
            # only_llm_forward models assert that no visual payload reaches them.
            seq_ctx.pixel_values = None
            seq_ctx.pixel_values_videos = None
            seq_ctx.image_grid_thw = None
            seq_ctx.video_grid_thw = None
            seq_ctx.mm_token_type_ids = None
            seq_ctx.num_img_tokens = None
        if spec.need_routed_experts:
            _resolve_routed_experts(seq_ctx, model_cfg=self.model_cfg, pack_max_length=self.pack_max_length)
        else:
            seq_ctx.rollout_routed_experts = None
        seq_ctx.offload_rollout_routed_experts = spec.offload_rollout_routed_experts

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
            reward_score=float(state.reward["score"])
            if state.reward is not None and "score" in state.reward
            else None,
        )

    def _teacher_fields(self, sample: TrainSample) -> dict[str, torch.Tensor]:
        """Resolve one sample's dense Teacher fields from either target
        source."""
        targets = sample.teacher_targets
        if isinstance(targets, CompactTeacherTargets):
            fields = targets.expand_fields(sample.shifted_labels)
        else:
            fields = dict(targets)
        if sample.teacher_index is not None:
            fields["teacher_indices"] = torch.full(sample.shifted_labels.shape, sample.teacher_index, dtype=torch.long)
        return fields

    def _padding_loss_input(self, key: str, padding_len: int) -> torch.Tensor:
        if key == "shifted_labels":
            return torch.full((1, padding_len), -100, dtype=torch.long)
        if key in ("advantages", "rollout_logprobs", "returns", "old_values"):
            return torch.zeros(1, padding_len, dtype=torch.float32)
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
            language_cfg = _language_cfg(self.model_cfg)
            pad_seq_ctx.rollout_routed_experts = torch.randint(
                low=0, high=language_cfg.n_routed_experts, size=(padding_len, 1, 1)
            )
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


def resolve_mm_inputs(seq_ctx: SequenceContext) -> None:
    """Materialize multimodal pixel-value object refs into one CPU tensor.

    Args:
        seq_ctx (SequenceContext): Packed CPU context whose pixel refs are resolved.

    Returns:
        None
    """
    for name in MM_PIXEL_FIELDS:
        value = getattr(seq_ctx, name, None)
        if value is None or isinstance(value, torch.Tensor):
            continue
        assert isinstance(value, list) and all(isinstance(ref, ray.ObjectRef) for ref in value), (
            f"{name} must be a list of Ray ObjectRef, got {type(value)}"
        )
        setattr(seq_ctx, name, torch.cat([torch.as_tensor(item) for item in ray.get(value)], dim=0))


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


def _resolve_routed_experts(
    seq_ctx: SequenceContext,
    *,
    model_cfg: TransformerConfig | BaseComposeConfig,
    pack_max_length: int,
) -> None:
    rollout_routed_experts = seq_ctx.rollout_routed_experts
    if rollout_routed_experts is None:
        return
    language_cfg = _language_cfg(model_cfg)
    if not getattr(language_cfg, "n_routed_experts", 0):
        # Dense model with stale refs: drop them; the forward routes on its own.
        seq_ctx.rollout_routed_experts = None
        return
    storage_dtype = _rollout_routed_experts_storage_dtype(language_cfg.n_routed_experts)

    if not isinstance(rollout_routed_experts, list):
        # All-padding pack: rebuild dummy experts at the packed (l, e) shape.
        assert isinstance(rollout_routed_experts, torch.Tensor), (
            f"padding experts should be a dummy tensor, bug got {type(rollout_routed_experts)}"
        )
        seq_ctx.rollout_routed_experts = torch.randint(
            low=0,
            high=language_cfg.n_routed_experts,
            size=(pack_max_length, language_cfg.num_hidden_layers, language_cfg.num_experts_per_tok),
            dtype=storage_dtype,
        )
        return

    out_rollout_routed_expert = []
    for rollout_routed_expert in rollout_routed_experts:
        if isinstance(rollout_routed_expert, torch.Tensor):
            # Padding slot inside a mixed pack.
            out_rollout_routed_expert.append(
                torch.randint(
                    low=0,
                    high=language_cfg.n_routed_experts,
                    size=(
                        rollout_routed_expert.size(0),
                        language_cfg.num_hidden_layers,
                        language_cfg.num_experts_per_tok,
                    ),
                    dtype=storage_dtype,
                )
            )
            continue
        if isinstance(rollout_routed_expert, ray.ObjectRef):
            rollout_routed_expert = ray.get(rollout_routed_expert)
        elif isinstance(rollout_routed_expert, list):
            rollout_routed_expert = np.concatenate(
                [ray.get(rollout_routed_expert_ref) for rollout_routed_expert_ref in rollout_routed_expert],
                axis=0,
            )[1:, ...]
        else:
            raise ValueError(f"Invalid rollout_routed_expert_refs type: {type(rollout_routed_expert)}")
        rollout_routed_expert = _as_rollout_routed_experts_tensor(
            rollout_routed_expert,
            n_routed_experts=language_cfg.n_routed_experts,
        ).reshape(-1, language_cfg.num_hidden_layers, language_cfg.num_experts_per_tok)
        out_rollout_routed_expert.append(rollout_routed_expert)

    seq_ctx.rollout_routed_experts = torch.cat(out_rollout_routed_expert, dim=0)  # max_len,l,e
    assert seq_ctx.rollout_routed_experts.size(0) == seq_ctx.input_ids.size(1), (
        f"rollout_routed_experts.size(0) {seq_ctx.rollout_routed_experts.size(0)} "
        f"!= input_ids.size(1) {seq_ctx.input_ids.size(1)}"
    )


def _language_cfg(model_cfg: TransformerConfig | BaseComposeConfig):
    return cast(BaseComposeConfig, model_cfg).text_config if _is_composed_model_cfg(model_cfg) else model_cfg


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


def _as_rollout_routed_experts_tensor(
    rollout_routed_experts: np.ndarray,
    *,
    n_routed_experts: int,
) -> torch.Tensor:
    """Convert finalized routed-expert IDs to their CPU storage dtype."""
    storage_dtype = _rollout_routed_experts_storage_dtype(n_routed_experts)
    if storage_dtype == torch.uint16 and rollout_routed_experts.dtype != np.uint16:
        if rollout_routed_experts.size > 0:
            min_expert_id = rollout_routed_experts.min()
            max_expert_id = rollout_routed_experts.max()
            if min_expert_id < 0 or max_expert_id >= _UINT16_CAPACITY:
                raise ValueError(
                    f"Routed-expert IDs cannot be represented as uint16: min={min_expert_id}, max={max_expert_id}"
                )
    return torch.as_tensor(rollout_routed_experts, dtype=storage_dtype)
