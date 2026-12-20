# Copyright (c) OpenMMLab. All rights reserved.
"""Product-vector quantizer for the ConceptLM concept stream.

Ported from the NCP Dense 9B ConceptLM reference implementation so the XTuner
ConceptLM recipe keeps the same concept quantisation contract:

* the hidden vector is split into ``num_codebooks`` heads of ``hidden / num_codebooks``;
* each head selects its nearest code in its own ``codebook_size`` entry table (plain L2);
* the loss is the standard VQ objective ``mse(q, sg(x)) + commitment * mse(sg(q), x)``
  reduced over the valid concept positions.

The codebooks are kept as a ``ParameterList`` of ``[codebook_size, head_dim]``
matrices (instead of one stacked tensor) so Muon keeps treating each codebook as
an independent matrix, which is what the reference implementation relies on.

Layout note: like the reference implementation this module works on
**sequence-major** tensors (``[S, B, hidden]`` / ``[S, B, num_codebooks, K]``).
XTuner models carry batch-major tensors (``[B, S, hidden]``), so callers
transpose around the quantizer calls.
"""

from dataclasses import dataclass
from typing import Literal, overload

import torch
from torch import Tensor, nn
from torch.distributed.tensor import DTensor

from xtuner.v1.module.concept_mse import auxiliary_chunk_size, chunked_masked_mse_sum


@dataclass
class QuantizedConcepts:
    """Result of product quantization."""

    vectors: Tensor
    code_ids: Tensor
    loss: Tensor
    numerator: Tensor
    count: Tensor


class ConceptQuantizer(nn.Module):
    """Per-head product quantizer with split codebooks."""

    def __init__(
        self,
        hidden_size: int,
        num_codebooks: int = 32,
        codebook_size: int = 128,
        commitment_cost: float = 0.25,
    ) -> None:
        super().__init__()
        if hidden_size <= 0 or num_codebooks <= 0 or codebook_size <= 0:
            raise ValueError("hidden_size, num_codebooks and codebook_size must be positive")
        if hidden_size % num_codebooks:
            raise ValueError(f"hidden_size ({hidden_size}) must be divisible by num_codebooks ({num_codebooks})")
        self.hidden_size = int(hidden_size)
        self.num_codebooks = int(num_codebooks)
        self.codebook_size = int(codebook_size)
        self.head_dim = self.hidden_size // self.num_codebooks
        self.commitment_cost = float(commitment_cost)
        self.codebook = nn.ParameterList(
            [nn.Parameter(torch.empty(self.codebook_size, self.head_dim)) for _ in range(self.num_codebooks)]
        )
        self.reset_parameters()

    def reset_parameters(self, std: float = 0.02, truncated: bool = False) -> None:
        for entry in self.codebook:
            if truncated:
                nn.init.trunc_normal_(entry, mean=0.0, std=std, a=-3.0 * std, b=3.0 * std)
            else:
                nn.init.normal_(entry, mean=0.0, std=std)

    def transformed_codebook(self) -> Tensor:
        return torch.stack(
            tuple(entry.full_tensor() if isinstance(entry, DTensor) else entry for entry in self.codebook), dim=0
        )

    def init_extra_weights(self) -> set[str]:
        """Register the split codebooks with XTuner's initializer contract.

        The codebooks are bare parameters inside a ``ParameterList``, which the
        generic initializer walk would not reach; XTuner requires every parameter
        to be covered either by that walk or by an ``init_extra_weights`` hook.

        Returns:
            set[str]: Names of the codebook parameters this hook initializes.
        """

        self.reset_parameters()
        return {f"codebook.{idx}" for idx in range(self.num_codebooks)}

    def decode_logits(self, logits: Tensor, mode: str = "raw_logits") -> Tensor:
        """Convert per-codebook logits ``[S, B, H, K]`` into concept
        vectors."""

        if logits.dim() != 4:
            raise ValueError(f"logits must have shape [S, B, num_codebooks, codebook_size], got {tuple(logits.shape)}")
        if logits.shape[2] != self.num_codebooks or logits.shape[3] != self.codebook_size:
            raise ValueError("logits codebook dimensions do not match the quantizer")
        codebook = self.transformed_codebook().to(device=logits.device, dtype=logits.dtype)
        mode = str(mode).lower()
        if mode == "raw_logits":
            weights = logits
        elif mode == "softmax":
            weights = logits.softmax(dim=-1)
        elif mode == "hard_top1":
            ids = logits.argmax(dim=-1, keepdim=True)
            weights = torch.zeros_like(logits).scatter_(-1, ids, 1.0)
        else:
            raise ValueError(f"unsupported concept merge mode: {mode!r}")
        vectors = torch.einsum("sbhn,hnd->sbhd", weights, codebook)
        return vectors.reshape(logits.shape[0], logits.shape[1], self.hidden_size)

    def quantize(self, concept_hidden: Tensor) -> tuple[Tensor, Tensor]:
        """Select codebook vectors without constructing the VQ objective."""
        return _quantize_concept_vectors(concept_hidden, self.transformed_codebook())

    @overload
    def forward(
        self, concept_hidden: Tensor, concept_mask: Tensor | None = None, *, quantize_only: Literal[False] = False
    ) -> QuantizedConcepts: ...

    @overload
    def forward(
        self, concept_hidden: Tensor, concept_mask: Tensor | None = None, *, quantize_only: Literal[True]
    ) -> tuple[Tensor, Tensor]: ...

    def forward(
        self, concept_hidden: Tensor, concept_mask: Tensor | None = None, *, quantize_only: bool = False
    ) -> QuantizedConcepts | tuple[Tensor, Tensor]:
        if quantize_only:
            return self.quantize(concept_hidden)
        return quantize_concepts(
            concept_hidden,
            self.transformed_codebook(),
            concept_mask,
            commitment_cost=self.commitment_cost,
        )


def quantize_concepts(
    concept_hidden: Tensor,
    codebook: Tensor,
    concept_mask: Tensor | None = None,
    *,
    commitment_cost: float = 0.25,
) -> QuantizedConcepts:
    """Quantize sequence-major concepts using an existing differentiable
    codebook.

    Shared by ConceptQuantizer.forward and models that already own codebook parameters. This function neither creates
    nor registers new parameters.
    """
    quantized, code_ids = _quantize_concept_vectors(concept_hidden, codebook)
    concept_seq, batch_size, _ = concept_hidden.shape
    if concept_mask is not None:
        if concept_mask.dtype != torch.bool or tuple(concept_mask.shape) != (concept_seq, batch_size):
            raise ValueError("concept_mask must be a bool tensor shaped [concept_seq, batch]")
    numerator = chunked_masked_mse_sum(
        quantized, concept_hidden.detach(), concept_mask, sequence_dim=0
    ) + commitment_cost * chunked_masked_mse_sum(quantized.detach(), concept_hidden, concept_mask, sequence_dim=0)
    count = (
        concept_hidden.new_tensor(concept_seq * batch_size, dtype=torch.float32)
        if concept_mask is None
        else concept_mask.sum().to(dtype=torch.float32)
    )
    loss = numerator / count.clamp_min(1.0)
    return QuantizedConcepts(quantized, code_ids, loss, numerator, count)


def _quantize_concept_vectors(concept_hidden: Tensor, codebook: Tensor) -> tuple[Tensor, Tensor]:
    """Nearest-code selection shared by the loss and quantize-only APIs."""
    if codebook.ndim != 3 or any(size <= 0 for size in codebook.shape):
        raise ValueError("codebook must have shape [num_codebooks, codebook_size, head_dim]")
    num_codebooks, codebook_size, head_dim = codebook.shape
    hidden_size = num_codebooks * head_dim
    if concept_hidden.dim() != 3 or concept_hidden.shape[-1] != hidden_size:
        raise ValueError(f"concept_hidden must have shape [S, B, {hidden_size}], got {tuple(concept_hidden.shape)}")
    concept_seq, batch_size, _ = concept_hidden.shape
    inputs = concept_hidden.reshape(concept_seq, batch_size, num_codebooks, head_dim)
    # Nearest-code selection is non-differentiable. Bound its FP32 workspace
    # rather than materializing distances for the entire concept sequence.
    with torch.no_grad():
        book = codebook.float()
        book_norm = book.square().sum(dim=-1).view(1, 1, num_codebooks, codebook_size)
        ids = []
        for piece in inputs.split(auxiliary_chunk_size(), dim=0):
            value = piece.float()
            distances = (
                value.square().sum(dim=-1, keepdim=True)
                - 2.0 * torch.einsum("sbhd,hkd->sbhk", value, book)
                + book_norm
            )
            ids.append(torch.argmin(distances, dim=-1))
        code_ids = torch.cat(ids, dim=0)
        del distances, value, book, book_norm
    heads = [
        codebook[idx].index_select(0, code_ids[..., idx].reshape(-1)).reshape(concept_seq, batch_size, head_dim)
        for idx in range(num_codebooks)
    ]
    quantized = torch.stack(heads, dim=2).reshape_as(concept_hidden).to(concept_hidden.dtype)
    return quantized, code_ids
