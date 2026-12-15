"""Worker-local training batch: the single complete CPU sample source.

``TrainBatch`` owns the one-time next-token shift, the CPU sample records and the pack materialization round-trip. The
training worker only holds a ``TrainBatch | None``; roles and consumers borrow it through method arguments.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Iterator, Literal, Sequence, cast

import numpy as np
import ray
import torch
import torch.distributed as dist

from xtuner.v1.data_proto.rl_data import MM_PIXEL_FIELDS, RolloutState
from xtuner.v1.data_proto.sequence_context import SequenceContext
from xtuner.v1.model.compose.base import BaseComposeConfig
from xtuner.v1.train.sp_batch_broadcast import broadcast_batch

from .pack import RankPlan, TokenBatchProto


if TYPE_CHECKING:
    from torch.distributed.device_mesh import DeviceMesh

    from xtuner.v1.model.base import TransformerConfig
    from xtuner.v1.rl.distillation import DistillationConfig, DistillationTrainerAdapter

    from .worker import TrainBatchAttr


_UINT16_CAPACITY = 1 << 16


@dataclass
class TrainSample:
    """CPU training tensors of one rollout sample.

    ``values``, ``returns`` and ``advantages`` start as ``None`` and are filled by later stages. The source ``seq_ctx``
    keeps object refs unresolved; each pack resolves them again from the pristine cache.
    """

    seq_ctx: SequenceContext
    shifted_labels: torch.Tensor
    rollout_logprobs: torch.Tensor | None
    teacher_targets: dict[str, torch.Tensor]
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

    def materialize(self, indices: tuple[int, ...]) -> FullPack:
        """Concatenate one pack's CPU samples and tail-pad it to capacity.

        Args:
            indices (tuple[int, ...]): Local sample indices of the pack.

        Returns:
            FullPack: The packed CPU sequence context and loss fields.
        """
        samples = [self._samples[index] for index in indices]
        lengths = tuple(sample.shifted_labels.shape[1] for sample in samples)
        padding_len = self.pack_max_length - sum(lengths)
        if padding_len < 0:
            raise ValueError(f"Pack tokens {sum(lengths)} exceed pack_max_length {self.pack_max_length}")

        fields: dict[str, torch.Tensor | None] = {}
        if samples:
            fields["shifted_labels"] = torch.cat([sample.shifted_labels for sample in samples], dim=1)
            advantages = [sample.advantages for sample in samples]
            if any(value is None for value in advantages) and not all(value is None for value in advantages):
                raise ValueError("advantages must be all-present or all-absent within a pack")
            if all(value is not None for value in advantages):
                fields["advantages"] = torch.cat([cast(torch.Tensor, value) for value in advantages], dim=1)
            else:
                fields["advantages"] = None
            rollout_logprobs = [sample.rollout_logprobs for sample in samples]
            if "rollout_logprobs" in self._loss_keys():
                if not all(value is not None for value in rollout_logprobs):
                    raise ValueError("Required pack field rollout_logprobs must be present on every sample")
                fields["rollout_logprobs"] = torch.cat(
                    [cast(torch.Tensor, value) for value in rollout_logprobs], dim=1
                )
            else:
                fields["rollout_logprobs"] = None
            for name, attribute in (("returns", "returns"), ("old_values", "values")):
                rows = [getattr(sample, attribute) for sample in samples]
                if any(row is not None for row in rows) and not all(row is not None for row in rows):
                    raise ValueError(f"{name} must be all-present or all-absent within a pack")
                fields[name] = (
                    torch.cat([cast(torch.Tensor, row) for row in rows], dim=1)
                    if all(row is not None for row in rows)
                    else None
                )
            for key in self.teacher_loss_keys:
                values = [sample.teacher_targets.get(key) for sample in samples]
                if not all(value is not None for value in values):
                    raise ValueError(f"Required pack field {key} must be present on every sample: {key}")
                fields[key] = torch.cat([cast(torch.Tensor, value) for value in values], dim=1)
        else:
            # Scheduling-only padding slot: the whole pack materializes as padding.
            fields["shifted_labels"] = self._padding_loss_input("shifted_labels", padding_len)
            fields["advantages"] = self._padding_loss_input("advantages", padding_len)
            fields["rollout_logprobs"] = (
                self._padding_loss_input("rollout_logprobs", padding_len)
                if "rollout_logprobs" in self._loss_keys()
                else None
            )
            for key in ("returns", "old_values"):
                fields[key] = self._padding_loss_input(key, padding_len) if key in self._loss_keys() else None
            for key in self.teacher_loss_keys:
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

        if "trial_supervised_tokens" in self.attrs:
            totals = self.attrs["trial_supervised_tokens"]
            counts = torch.zeros((1, self.pack_max_length), dtype=torch.int32)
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

    def unpack_rows(self, pack: FullPack, full_rows: torch.Tensor) -> list[tuple[int, torch.Tensor]]:
        """Split full pack rows back into per-sample rows.

        Callers must already have removed any sequence-parallel padding; only pack
        padding is trimmed here.

        Args:
            pack (FullPack): The pack the rows belong to.
            full_rows (torch.Tensor): Rows covering the full pack.

        Returns:
            list[tuple[int, torch.Tensor]]: ``(sample_index, row)`` pairs.
        """
        rows = full_rows[:, : sum(pack.lengths)].detach().cpu()
        output: list[tuple[int, torch.Tensor]] = []
        offset = 0
        for sample_index, length in zip(pack.indices, pack.lengths):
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
        return TrainSample(
            seq_ctx=seq_ctx,
            shifted_labels=shifted_labels_t,
            rollout_logprobs=rollout_logprobs,
            teacher_targets=teacher_adapter.rollout_teacher_targets(state, shifted_labels=shifted_labels),
            reward_score=float(state.reward["score"])
            if state.reward is not None and "score" in state.reward
            else None,
        )

    def _padding_loss_input(self, key: str, padding_len: int) -> torch.Tensor:
        if key == "shifted_labels":
            return torch.full((1, padding_len), -100, dtype=torch.long)
        if key in ("advantages", "rollout_logprobs", "returns", "old_values"):
            return torch.zeros(1, padding_len, dtype=torch.float32)
        if key == "teacher_indices":
            return torch.full((1, padding_len), -1, dtype=torch.long)
        if key == "tool_protocol":
            return torch.full((1, padding_len, 2), -1, dtype=torch.int32)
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
        # Reduce the attention calculation time by using multiple short sequence packs.
        pad_tokens = tuple(torch.zeros(1, 1024, dtype=torch.long) for _ in range(padding_len // 1024))
        if padding_len % 1024 > 0:
            pad_tokens = pad_tokens + (torch.zeros(1, padding_len % 1024, dtype=torch.long),)
        pad_seq_ctx = SequenceContext.from_input_ids(pad_tokens, device="cpu")  # type: ignore[arg-type]
        pad_seq_ctx.num_padding = padding_len
        if self.attrs["use_3d_position_ids"]:
            position_ids_list = []
            for pad_token in pad_tokens:
                position_ids = torch.arange(pad_token.size(-1)).view(1, 1, -1).expand(3, 1, -1)
                position_ids_list.append(position_ids)
            pad_seq_ctx.position_ids = torch.cat(position_ids_list, dim=-1)  # type: ignore[assignment]
        if self.attrs["has_routed_experts"]:
            pad_seq_ctx.set_rollout_routed_experts(torch.zeros((padding_len, 1, 1), dtype=torch.long))
        return pad_seq_ctx


def iter_cpu_packs(
    batch: TrainBatch,
    indices: Sequence[Sequence[int]],
    resolve_refs,
) -> Iterator[FullPack]:
    """Materialize packs one at a time, resolving each pack's refs before
    yield.

    Args:
        batch (TrainBatch): Batch holding the CPU samples.
        indices (Sequence[Sequence[int]]): Local sample indices per pack.
        resolve_refs: Callback that materializes object refs on the pack's ``seq_ctx``.

    Yields:
        FullPack: The current pack.
    """
    for pack_indices in indices:
        pack = batch.materialize(tuple(pack_indices))
        resolve_refs(pack.full_data["seq_ctx"])
        yield pack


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
    return group if isinstance(group, dist.ProcessGroup) else None


def _scatter_cpu_tensor_over_sp(
    full_tensor: torch.Tensor | None,
    *,
    shard_shape: tuple[int, ...],
    dtype: torch.dtype,
    sp_group: dist.ProcessGroup,
) -> torch.Tensor:
    """Scatter a CPU tensor along dim 0 from SP rank 0 back to CPU on each SP
    rank."""
    comm_device = (
        torch.device("cuda", torch.cuda.current_device())
        if dist.get_backend(sp_group) == "nccl"
        else torch.device("cpu")
    )
    # NCCL/Gloo 的 scatter 不支持 torch.uint16（Gloo 亦不支持 int16），按零拷贝 uint8 字节视图完成 scatter 再恢复原 dtype。
    elem_bytes = torch.empty((), dtype=dtype).element_size()
    recv_buf = torch.empty((*shard_shape[:-1], shard_shape[-1] * elem_bytes), dtype=torch.uint8, device=comm_device)
    scatter_list: list[torch.Tensor] | None = None
    if dist.get_rank(sp_group) == 0:
        assert full_tensor is not None
        wire = full_tensor.contiguous().view(torch.uint8)
        if comm_device.type != "cpu":
            wire = wire.to(comm_device)
        scatter_list = list(wire.chunk(dist.get_world_size(sp_group), dim=0))
    dist.scatter(recv_buf, scatter_list=scatter_list, src=dist.get_process_group_ranks(sp_group)[0], group=sp_group)
    del scatter_list
    return (recv_buf.cpu() if comm_device.type != "cpu" else recv_buf).view(dtype)


def resolve_mm_inputs(seq_ctx: SequenceContext, *, sp_mesh: DeviceMesh | None = None) -> None:
    """Materialize multimodal pixel-value object refs into one CPU tensor.

    When ``sp_mesh`` has ``size() > 1`` and a live distributed process group,
    only ``sp_rank == 0`` calls ``ray.get`` and broadcasts the concatenated CPU
    tensor to the rest of the SP group via :func:`broadcast_batch`.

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
            setattr(seq_ctx, name, torch.cat([torch.as_tensor(item) for item in ray.get(value)], dim=0))
            continue
        # 仅 SP rank 0 从 Ray 拉取并拼接像素，其余 rank 通过 SP 广播接收。
        local_tensor = (
            torch.cat([torch.as_tensor(item) for item in ray.get(value)], dim=0)
            if dist.get_rank(sp_group) == 0
            else None
        )
        resolved, _, _ = broadcast_batch(local_tensor, sp_group)
        setattr(seq_ctx, name, resolved)


def _materialize_routed_experts(
    entries: Sequence[object],
    pending_refs: list[ray.ObjectRef],
    *,
    target_start: int,
    target_end: int,
    total_len: int,
    language_cfg: TransformerConfig,
    storage_dtype: torch.dtype,
) -> torch.Tensor:
    """Resolve ``pending_refs`` from Ray and assemble routed experts for
    ``[target_start, target_end)`` on CPU."""
    num_layers = language_cfg.num_hidden_layers
    num_experts = language_cfg.num_experts_per_tok
    n_routed_experts = language_cfg.n_routed_experts
    resolved_iter = iter(ray.get(pending_refs)) if pending_refs else iter(())
    out = torch.empty((target_end - target_start, num_layers, num_experts), dtype=storage_dtype)

    pos = 0
    for entry in entries:
        if isinstance(entry, (int, torch.Tensor)):
            # padding 段：int 表示全 padding pack 的长度，Tensor 表示混合 pack 中的 padding 占位张量。
            seg_len = entry if isinstance(entry, int) else entry.size(0)
            start, end = max(pos, target_start), min(pos + seg_len, target_end)
            if start < end:
                chunk_start, chunk_end = start - target_start, end - target_start
                out[chunk_start:chunk_end].random_(0, n_routed_experts)
            pos += seg_len
            continue

        # 真实样本段：单轮（ObjectRef）存入前已对齐 shift 偏移，这里只需对多轮（list[ObjectRef]）跳过开头多出的第 0 行。
        chunks = [next(resolved_iter) for _ in entry] if isinstance(entry, list) else [next(resolved_iter)]
        need_drop_first_row = isinstance(entry, list)
        for raw in chunks:
            arr = np.asarray(raw).reshape(-1, num_layers, num_experts)
            if arr.shape[0] == 0:
                continue
            if need_drop_first_row:
                arr = arr[1:]
                need_drop_first_row = False
                if arr.shape[0] == 0:
                    continue
            if storage_dtype == torch.uint16:
                _validate_routed_experts_uint16_range(arr)
            # 裁剪出落在目标区间 [target_start, target_end) 内的片段写入 out。
            start, end = max(pos, target_start), min(pos + arr.shape[0], target_end)
            if start < end:
                chunk_start, chunk_end = start - target_start, end - target_start
                out[chunk_start:chunk_end].numpy()[:] = arr[start - pos : end - pos]
            pos += arr.shape[0]

    del resolved_iter
    assert pos == total_len, f"rollout_routed_experts.size(0) {pos} != input_ids.size(1) {total_len}"
    if target_end > total_len:
        # 按 sp_size 向上对齐多出的尾部补 0，与 SequenceContext.split 保持一致。
        out[max(0, total_len - target_start) :].zero_()
    return out


def resolve_pack_refs(
    seq_ctx: SequenceContext,
    *,
    model_cfg: TransformerConfig | BaseComposeConfig,
    pack_max_length: int,
    sp_mesh: DeviceMesh | None = None,
) -> None:
    """Materialize multimodal and routed-expert refs of one pack on CPU.

    Never frees refs: every stage re-resolves from the pristine cache and the
    trainer releases the batch's remote resources after training.

    When ``sp_mesh`` has ``size() > 1``, only the local SP shard of
    ``rollout_routed_experts`` is materialized on CPU (aligned to a multiple of
    ``sp_mesh.size()`` with zero tail padding), and
    ``seq_ctx._rollout_routed_experts_sp_meta`` records ``(sp_size, sp_rank)``
    so :meth:`SequenceContext.split` verifies and preserves it as-is. When a
    live SP process group is active, only ``sp_rank == 0`` calls ``ray.get``
    and scatters each rank's shard over the SP group.

    Args:
        seq_ctx (SequenceContext): Packed CPU context whose refs are resolved.
        model_cfg (TransformerConfig | BaseComposeConfig): Model config.
        pack_max_length (int): Pack capacity for dummy routed-expert padding.
        sp_mesh (DeviceMesh | None): Optional sequence-parallel mesh. When
            provided with ``size() > 1``, only this rank's shard is resolved.

    Returns:
        None
    """
    resolve_mm_inputs(seq_ctx, sp_mesh=sp_mesh)

    rollout_routed_experts = seq_ctx.rollout_routed_experts
    if rollout_routed_experts is None:
        return
    language_cfg = _language_cfg(model_cfg)
    n_routed_experts = getattr(language_cfg, "n_routed_experts", 0)
    if not n_routed_experts:
        # Dense model with stale refs: drop them; the forward routes on its own.
        seq_ctx.set_rollout_routed_experts(None)
        return
    storage_dtype = _rollout_routed_experts_storage_dtype(n_routed_experts)

    pending_refs: list[ray.ObjectRef] = []
    if isinstance(rollout_routed_experts, list):
        assert seq_ctx.input_ids is not None
        total_len = seq_ctx.input_ids.size(1)
        entries: Sequence[object] = rollout_routed_experts
        for entry in entries:
            if isinstance(entry, ray.ObjectRef):
                pending_refs.append(entry)
            elif isinstance(entry, list):
                pending_refs.extend(entry)
            elif not isinstance(entry, torch.Tensor):
                raise ValueError(f"Invalid rollout_routed_expert_refs type: {type(entry)}")
    else:
        # All-padding pack: rebuild dummy experts at the packed (l, e) shape.
        assert isinstance(rollout_routed_experts, torch.Tensor), (
            f"padding experts should be a dummy tensor, but got {type(rollout_routed_experts)}"
        )
        total_len = pack_max_length
        entries = (pack_max_length,)

    if sp_mesh is not None and sp_mesh.size() > 1:
        sp_size = sp_mesh.size()
        sp_rank = sp_mesh.get_local_rank()
        shard_size = (total_len + sp_size - 1) // sp_size
        shard_start = sp_rank * shard_size
        sp_meta: tuple[int, int] | None = (sp_size, sp_rank)
    else:
        sp_size, sp_rank = 1, 0
        shard_size, shard_start, sp_meta = total_len, 0, None

    sp_group = _get_sp_process_group(sp_mesh)
    if sp_group is not None and pending_refs and shard_size > 0:
        # 仅 SP rank 0 从 Ray 拉取并拼出完整对齐张量，其余 rank 直接通过 scatter 接收本地分片。
        full = (
            _materialize_routed_experts(
                entries,
                pending_refs,
                target_start=0,
                target_end=sp_size * shard_size,
                total_len=total_len,
                language_cfg=language_cfg,
                storage_dtype=storage_dtype,
            )
            if sp_rank == 0
            else None
        )
        out = _scatter_cpu_tensor_over_sp(
            full,
            shard_shape=(shard_size, language_cfg.num_hidden_layers, language_cfg.num_experts_per_tok),
            dtype=storage_dtype,
            sp_group=sp_group,
        )
    else:
        out = _materialize_routed_experts(
            entries,
            pending_refs,
            target_start=shard_start,
            target_end=shard_start + shard_size,
            total_len=total_len,
            language_cfg=language_cfg,
            storage_dtype=storage_dtype,
        )
    seq_ctx.set_rollout_routed_experts(out, sp_meta=sp_meta)  # local shard or max_len,l,e


def _validate_routed_experts_uint16_range(rollout_routed_experts: np.ndarray) -> None:
    if rollout_routed_experts.size == 0 or rollout_routed_experts.dtype == np.uint16:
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
