# Copyright (c) OpenMMLab. All rights reserved.
from typing import TYPE_CHECKING, Annotated, Any, Literal, Sequence, cast

import torch
import torch.distributed as dist
import torch.nn.functional as F
from cyclopts import Parameter
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.nn.functional import all_reduce

from xtuner.v1.utils.device import get_device

# from xtuner.v1.profiler.prober import ProberList
from .base_loss_ctx import BaseLossConfig, BaseLossContext, BaseLossKwargs
from .chunk_loss import ChunkLoss
from .utils import sp_split


if TYPE_CHECKING:
    from xtuner.v1.data_proto.sequence_context import SequenceContext


DEVICE = get_device()


class CELossConfig(BaseLossConfig):
    """Cross-entropy loss configuration.

    Args:
        ignore_idx (int): The index to ignore in the loss computation.
            Defaults to -100.
        mode (str): The mode for loss computation. Options are "eager" and "chunk".
            Defaults to "eager".
        chunk_size (int | None): The chunk size for "chunk" mode. Ignored if mode is "eager".
            Defaults to 1024.
        loss_reduction (str): The reduction mode for the loss. Options are "token", "sample", and "square".
    """

    mode: Annotated[Literal["eager", "chunk", "liger"], Parameter(help="loss calculation mode")] = "eager"  # type: ignore
    loss_reduction: Annotated[Literal["token", "sample", "square"], Parameter(help="loss reduction mode")] = "token"

    @property
    def loss_ctx_cls(self) -> type["CELossContext"]:
        return CELossContext

    @property
    def _loss_kwargs_cls(self) -> type["CELossKwargs"]:
        return CELossKwargs

    def model_post_init(self, _context: Any) -> None:
        if self.mode == "liger":
            assert self.loss_reduction == "token", "Currently, cannot use liger kernel with sample or square reduction"

    def build(
        self,
        data: dict,
        sp_mesh: DeviceMesh | None = None,
        device: str | torch.device | None = None,
        *,
        like: "SequenceContext | None" = None,
    ) -> "CELossContext | None":
        """Build CELossContext from full, unsplit data.

        Sample/square weights are computed on the complete samples and only then
        padded/split, so the returned context is the local shard this rank trains
        on. The input data is never modified.

        Args:
            data (dict): Data dict containing ``shifted_labels`` and, for
                sample/square reduction, ``seq_ctx`` with packed boundaries.
            sp_mesh (DeviceMesh | None): Sequence parallel mesh.
            device (str | torch.device): Device of the returned context.
            like (SequenceContext | None): Already split pack context; supplies the
                mesh and device, and packed boundaries when ``data`` has no ``seq_ctx``.

        Returns:
            CELossContext | None: Built loss context, or None if ``shifted_labels``
                is absent.
        """
        if "shifted_labels" not in data:
            return None
        sp_mesh, device = self._resolve_build_target(sp_mesh, device, like, DEVICE)
        shifted_labels = data["shifted_labels"]
        loss_weight = self._build_loss_weight(shifted_labels, data.get("seq_ctx") or like)
        loss_kwargs = CELossKwargs(shifted_labels=shifted_labels, loss_weight=loss_weight)
        if sp_mesh is not None and sp_mesh.size() > 1:
            loss_kwargs = loss_kwargs.sp_split(sp_mesh)
        return self.loss_ctx_cls(self, loss_kwargs.to(device))

    def _build_loss_weight(self, shifted_labels: torch.Tensor, seq_ctx) -> torch.Tensor:
        mask = shifted_labels.ne(self.ignore_idx)
        if self.loss_reduction == "token":
            return mask.to(torch.float32)
        if seq_ctx is None:
            raise ValueError(f"loss_reduction={self.loss_reduction!r} requires packed seq_ctx boundaries")
        cu_seq_lens = seq_ctx.cu_seq_lens_k
        cu_seq_lens_cpu = getattr(seq_ctx, "cu_seq_lens_q_cpu", None)
        if cu_seq_lens_cpu is not None and cu_seq_lens is getattr(seq_ctx, "cu_seq_lens_q", None):
            cu_seq_lens = cu_seq_lens_cpu
        boundaries = cu_seq_lens[1:].to(dtype=torch.long, device=shifted_labels.device)
        num_tokens = boundaries - cu_seq_lens[:-1].to(dtype=torch.long, device=shifted_labels.device)
        flat_mask = mask[0].int()
        num_grad_tokens = torch.zeros_like(boundaries)
        prev_idx = 0
        for index, boundary in enumerate(boundaries):
            num_grad_tokens[index] = flat_mask[prev_idx:boundary].sum()
            prev_idx = int(boundary)
        if self.loss_reduction == "sample":
            per_sample = 1.0 / num_grad_tokens
        elif self.loss_reduction == "square":
            per_sample = 1.0 / torch.sqrt(num_grad_tokens.float())
        else:
            raise NotImplementedError(self.loss_reduction)
        loss_weight = per_sample.repeat_interleave(num_tokens).unsqueeze(0)
        loss_weight = loss_weight.to(shifted_labels.device)
        if loss_weight.shape[1] < shifted_labels.shape[1]:
            # Sequence-parallel padding beyond the last packed boundary.
            pad = torch.zeros(
                (1, shifted_labels.shape[1] - loss_weight.shape[1]),
                dtype=loss_weight.dtype,
                device=loss_weight.device,
            )
            loss_weight = torch.cat([loss_weight, pad], dim=1)
        loss_weight = loss_weight[:, : shifted_labels.shape[1]]
        loss_weight = loss_weight.masked_fill(~mask, 0.0)
        if torch.isnan(loss_weight).any() or torch.isinf(loss_weight).any():
            raise AssertionError(
                "loss_weight contains NaN or Inf values. Please filter out samples with no valid tokens."
            )
        return loss_weight


class CELossKwargs(BaseLossKwargs):
    """Keyword arguments for cross-entropy loss computation.

    Args:
        shifted_labels (torch.Tensor): The shifted labels for the input sequences.
        loss_weight (torch.Tensor): The weight for each token in the loss computation.
    """

    shifted_labels: torch.Tensor
    loss_weight: torch.Tensor | None = None

    def sp_split(self, sp_mesh: DeviceMesh) -> "CELossKwargs":
        self.shifted_labels = sp_split(self.shifted_labels, sp_mesh=sp_mesh, split_dim=1, padding_value=-100)
        if self.loss_weight is not None:
            self.loss_weight = sp_split(self.loss_weight, sp_mesh=sp_mesh, split_dim=1, padding_value=0.0)
        return self

    def to(self, device: torch.device | str) -> "CELossKwargs":
        self.shifted_labels = self.shifted_labels.to(device)
        if self.loss_weight is not None:
            self.loss_weight = self.loss_weight.to(device)
        return self


class LMHeadLossContext(BaseLossContext):
    """Cross-entropy loss context for language models.

    Args:
        loss_cfg (CELossConfig): The configuration for the cross-entropy loss.
        loss_kwargs (CELossKwargs): The keyword arguments for the cross-entropy loss.
    """

    loss_cfg: CELossConfig
    loss_kwargs: CELossKwargs

    def __init__(self, loss_cfg: CELossConfig, loss_kwargs: CELossKwargs):
        super().__init__(loss_cfg, loss_kwargs)

        if loss_cfg.mode == "liger":
            from liger_kernel.transformers.fused_linear_cross_entropy import (
                LigerFusedLinearCrossEntropyLoss,
            )

            self.liger_loss_fct = LigerFusedLinearCrossEntropyLoss(
                reduction="sum",
                accum_dtype=torch.float32,
            )
        else:
            self.liger_loss_fct = None

    @staticmethod
    def build_batches(  # type: ignore[override]
        loss_ctx_list: list["CELossContext"],
        cu_seq_lens_list: Sequence[torch.IntTensor] | None = None,
        sp_mesh: DeviceMesh | None = None,
    ) -> list["CELossContext"]:
        """Calibrate one optimizer step's contexts with their full-token
        weights.

        Weights were computed on complete samples by ``CELossConfig.build``; this
        step only sums them across the step's microbatches and ranks.

        Args:
            loss_ctx_list (list[CELossContext]): Contexts of one optimizer step.
            cu_seq_lens_list (Sequence[torch.IntTensor] | None): Unused; kept for
                the shared build protocol.
            sp_mesh (DeviceMesh | None): Unused; kept for the shared build protocol.

        Returns:
            list[CELossContext]: The same contexts with calibrated weights.
        """
        del cu_seq_lens_list, sp_mesh
        assert len(loss_ctx_list) > 0, "loss_ctx_list can not be empty"

        loss_weight_list: list[torch.Tensor] = []
        for loss_ctx in loss_ctx_list:
            loss_weight = loss_ctx.loss_kwargs.loss_weight
            assert loss_weight is not None, "loss_weight must be built before batch calibration"
            loss_weight_list.append(loss_weight)

        rank_denominator = sum(weight.sum() for weight in loss_weight_list)
        rank_denominator = cast(torch.Tensor, rank_denominator)
        global_denominator = rank_denominator
        if dist.is_initialized():
            dist.all_reduce(global_denominator, op=dist.ReduceOp.SUM)

        for loss_ctx in loss_ctx_list:
            loss_ctx._batch_size = len(loss_ctx_list)
            assert loss_ctx.loss_kwargs.loss_weight is not None
            loss_ctx.loss_kwargs.loss_weight /= global_denominator + 1e-12
        return loss_ctx_list

    def loss_fn(
        self,
        hidden_states: torch.Tensor,
        head_weight: torch.Tensor,
        head_bias: torch.Tensor | None,
        loss_kwargs: CELossKwargs,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor | None, dict[str, Any]]]:
        # We do linear forward here to simplify the implementation of chunk loss (saving memory).
        logits = F.linear(hidden_states, head_weight, head_bias)
        logits = logits.float()  # (bs, seq_len, vocab_size)

        shifted_labels = loss_kwargs.shifted_labels  # (bs, seq_len)
        loss_weight = loss_kwargs.loss_weight  # (bs, seq_len)
        assert loss_weight is not None, "loss_weight can not be None"

        logits = logits.reshape(-1, logits.size(-1))  # (bs * seq_len, vocab_size)
        shifted_labels = shifted_labels.flatten()
        loss_weight = loss_weight.flatten()

        rank_grad_tokens = (shifted_labels != self.loss_cfg.ignore_idx).sum()
        if rank_grad_tokens == 0:
            loss = logits.sum() * 0
        else:
            loss = F.cross_entropy(logits, shifted_labels, reduction="none", ignore_index=self.loss_cfg.ignore_idx)
            # Step 2.b in the loss calculation: sum the loss over all tokens
            loss = (loss * loss_weight).sum()

        return loss, (logits, {})

    def eager_mode(
        self,
        hidden_states: torch.Tensor,
        head_weight: torch.Tensor,
        head_bias: torch.Tensor | None,
        loss_kwargs: CELossKwargs,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor | None, dict[str, Any]]]:
        return self.loss_fn(hidden_states, head_weight, head_bias, loss_kwargs)

    def chunk_mode(
        self,
        hidden_states: torch.Tensor,
        head_weight: torch.Tensor,
        head_bias: torch.Tensor | None,
        loss_kwargs: CELossKwargs,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor | None, dict[str, Any]]]:
        if self.loss_cfg.mode == "chunk":
            assert self.loss_cfg.chunk_size is not None, "chunk_size must be set in chunk mode"

            chunk_size = self.loss_cfg.chunk_size
            compact_hidden_states = hidden_states
            compact_kwargs = loss_kwargs
            # Skip compaction when step-0 old-logprob capture needs full-sequence outputs.
            if not getattr(self, "capture_start_logprobs", False):
                shifted_labels = loss_kwargs.shifted_labels
                # Long-context packs leave most positions unsupervised (`ignore_idx`: prompt/tool
                # spans and, under sequence parallel, whole early ranks). Drop them before the
                # LM-head GEMMs so fully masked chunks never execute. A rank with zero supervised
                # tokens keeps two masked chunks in the graph instead: `head_weight` stays in the
                # autograd graph on every rank (FSDP2 post-backward hooks for a sharded lm_head
                # must fire uniformly), and running two chunks keeps ChunkLoss's per-chunk
                # head-grad block pool warm so a later partially supervised micro-batch does not
                # split cached blocks under tight HBM headroom.
                supervised_positions = shifted_labels.ne(self.loss_cfg.ignore_idx).any(dim=0)
                valid_indices = torch.nonzero(supervised_positions, as_tuple=False).squeeze(-1)
                num_valid = valid_indices.numel()
                num_positions = shifted_labels.size(1)
                if num_valid == 0 and num_positions > 0:
                    dummy_slice = slice(0, min(2 * chunk_size, num_positions))
                    compact_hidden_states = hidden_states[:, dummy_slice]
                    compact_kwargs = loss_kwargs.select_tokens(dummy_slice)
                elif num_valid < num_positions:
                    start = int(valid_indices[0].item())
                    end = int(valid_indices[-1].item()) + 1
                    if end - start == num_valid:
                        keep_slice = slice(start, end)
                        compact_hidden_states = hidden_states[:, keep_slice]
                        compact_kwargs = loss_kwargs.select_tokens(keep_slice)
                    elif (num_valid + chunk_size - 1) // chunk_size < (num_positions + chunk_size - 1) // chunk_size:
                        # Only allocate a gathered copy for discontiguous spans when compaction
                        # drops at least one chunk (near-full packed pretraining skips the copy).
                        compact_hidden_states = hidden_states.index_select(1, valid_indices)
                        compact_kwargs = loss_kwargs.select_tokens(valid_indices)

            chunks = compact_kwargs.chunk(chunk_size)
            loss, extra_info = ChunkLoss.apply(
                compact_hidden_states, head_weight, head_bias, self.loss_fn, chunks, chunk_size
            )
            return loss, (None, extra_info)
        else:
            assert self.liger_loss_fct is not None, "liger_loss_fct must be initialized in liger mode"
            shifted_labels = loss_kwargs.shifted_labels  # (bs, seq_len)
            loss_weight = loss_kwargs.loss_weight  # (bs, seq_len)
            assert loss_weight is not None, "loss_weight can not be None"

            bs, seq, dim = hidden_states.shape
            hidden_states = hidden_states.reshape(bs * seq, dim)
            shifted_labels = shifted_labels.flatten()
            # liger kernel dont support reduction=="none"
            # step 2.b in the loss calculation: sum the loss over all tokens, then multiply the loss weight (i.e. divide by the global_denominator)
            loss = self.liger_loss_fct(head_weight, hidden_states, shifted_labels)
            # ProberList.record_tensor(loss, "[lm_head.ce_loss][before calibration]loss")
            mask = loss_weight != 0
            w = loss_weight.sum() / mask.sum()  # w equals to 1/global_denominator
            loss = loss * w
            return loss, (None, {})

    @property
    def batch_size(self) -> int:
        return self._batch_size

    def forward(
        self,
        hidden_states: torch.Tensor,
        head_weight: torch.Tensor,
        head_bias: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor | None, dict[str, Any]]]:
        from xtuner.v1.model.utils.misc import ModelForwardExtraLogInfo

        assert self.loss_kwargs is not None, "loss_kwargs must be set before calling forward"
        if head_bias is not None:
            raise NotImplementedError("Loss does not support head_bias yet.")

        if self.loss_cfg.mode == "eager":
            loss, (logits, extra_info) = self.eager_mode(hidden_states, head_weight, head_bias, self.loss_kwargs)
        else:
            loss, (logits, extra_info) = self.chunk_mode(hidden_states, head_weight, head_bias, self.loss_kwargs)

        # TODO: yanhuida, should be removed
        if not isinstance(extra_info, ModelForwardExtraLogInfo):
            extra_info = ModelForwardExtraLogInfo(extra_info)

        extra_info["local_base_loss"] = loss.detach().clone()

        # Step 2.c in the loss calculation: reduce the loss over all ranks using all_reduce with autograd support
        if dist.is_initialized():
            loss = all_reduce(loss, op=dist.ReduceOp.SUM, group=dist.group.WORLD)

        return loss, (logits, extra_info)


# Deprecated: Use LMHeadLossContext instead. Will be removed in version 1.1.0
CELossContext = LMHeadLossContext
