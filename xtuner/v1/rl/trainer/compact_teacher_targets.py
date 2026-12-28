from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class CompactTeacherTargets:
    """Teacher targets stored only at supervised positions of one sample.

    Args:
        logprobs (torch.Tensor): float32 CPU tensor of shape ``[N_valid]`` for
            sampled-token targets or ``[N_valid, K]`` for Top-K targets.
        token_ids (torch.Tensor | None): int32 CPU ``[N_valid, K]`` Top-K token
            ids; ``None`` for sampled-token targets.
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
        expected_top_k: int | None = None,
    ) -> CompactTeacherTargets:
        """Compact one full-length sample row into its supervised positions.

        Args:
            shifted_labels (torch.Tensor): Full-length ``[1, T]`` labels of the sample.
            logprobs (torch.Tensor): Full-length ``[1, T]`` or ``[1, T, K]`` Teacher logprobs.
            token_ids (torch.Tensor | None): Full-length Top-K token ids, matching ``logprobs``.
            ignore_idx (int): Label value of unsupervised positions.
            expected_top_k (int | None): Configured Top-K width. Required for 3D targets;
                any larger configured width, including values above 256, remains valid.

        Returns:
            CompactTeacherTargets: The supervised-position-only targets.
        """
        labels = shifted_labels.reshape(-1)
        seq_len = labels.numel()
        # 所有形状、宽度与 dtype 护栏先于 D2H，避免错误的 full-vocab 张量先占满 Host RAM。
        if logprobs.ndim not in (2, 3) or tuple(logprobs.shape[:2]) != (1, seq_len):
            raise ValueError(
                f"Teacher logprobs shape {tuple(logprobs.shape)} must be (1, {seq_len}) or (1, {seq_len}, K)"
            )
        if expected_top_k is not None and logprobs.ndim != 3:
            raise ValueError(f"expected_top_k={expected_top_k} requires 3D Teacher targets, got {logprobs.ndim}D")
        if logprobs.ndim == 3:
            if expected_top_k is None:
                raise ValueError("expected_top_k is required for 3D Teacher targets")
            if logprobs.shape[-1] != expected_top_k:
                raise ValueError(
                    f"Teacher target width K={logprobs.shape[-1]} does not match configured "
                    f"top_k={expected_top_k}; full-vocab distillation must stream on GPU without CPU writeback"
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
