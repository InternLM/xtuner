# Copyright (c) OpenMMLab. All rights reserved.
"""Packed-sequence helpers for the ConceptLM concept stream.

XTuner keeps a packed batch as ``[1, total_tokens, hidden]`` plus
``cu_seq_lens_q`` document boundaries, so the token<->concept transforms have to
be document aware.  These helpers port the behaviour of the reference
implementation (``conceptlm/sequence.py``):

* ``merge_chunks`` reduces every ``chunk_size`` consecutive tokens of a document
  to one concept state (``meanpooling`` / ``first`` / ``last``).  XTuner's packed
  data does not guarantee chunk-aligned documents (e.g. ``[8191, 1]``), so like
  ``ConceptLMV22VQ`` the chunk-aligned prefix is pooled and the remainder tokens
  contribute no concept; documents shorter than one chunk collapse to their mean;
* ``expand_concepts`` repeats concepts back to token resolution and, with
  ``shift_feature``, shifts the block right by ``chunk_size - 1`` so a token only
  sees the *previous* chunk's concept (reference ``shift_sequences(right)``);
* ``shift_concepts_left`` / ``successor_mask`` define the HLM target: the target
  of concept ``c`` is concept ``c + 1`` of the same document.
"""

from itertools import accumulate
from typing import Literal, cast

import torch
from torch import Tensor, nn
from torch.distributed.tensor import DTensor

from xtuner.v1.data_proto import SequenceContext
from xtuner.v1.module.concept_mse import chunked_masked_mse_sum


def document_lengths(seq_ctx: SequenceContext) -> list[int]:
    """Per-document token counts of a packed batch."""
    if seq_ctx.cu_seq_lens_q.numel() == 2 and seq_ctx.num_padding == 0:
        return [int(seq_ctx.max_length_q.item())]
    lengths = seq_ctx.cu_seq_lens_q[1:] - seq_ctx.cu_seq_lens_q[:-1]
    return [int(length) for length in lengths.detach().cpu().tolist()]


def padded_document_lengths(lengths: list[int], chunk_size: int, sp_size: int = 1) -> list[int]:
    """Document lengths after concept-stream padding.

    Every document grows to at least two chunks and a chunk multiple so each
    document yields at least one concept-successor pair. Under sequence
    parallelism the final document additionally absorbs the tail padding that
    aligns the total to ``sp_size * chunk_size`` per shard.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    padded = [max(2 * chunk_size, -(-length // chunk_size) * chunk_size) for length in lengths]
    if sp_size > 1 and padded:
        padded[-1] += (-sum(padded)) % (sp_size * chunk_size)
    return padded


def validate_concept_documents(seq_ctx: SequenceContext, chunk_size: int) -> list[int]:
    """Validate the strict, chunk-aligned NCP input contract at its model
    boundary.

    Legacy dense models may continue to call the partial-tail helpers without this check.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if seq_ctx.sequence_parallel_mesh is not None and seq_ctx.sequence_parallel_mesh.size() > 1:
        raise ValueError("NCP currently requires sequence parallel size 1")
    boundaries = seq_ctx.cu_seq_lens_q
    if (
        boundaries.ndim != 1
        or boundaries.numel() < 2
        or not torch.equal(boundaries, seq_ctx.cu_seq_lens_k)
        or boundaries[0].item() != 0
    ):
        raise ValueError("NCP requires matching self-attention packed boundaries starting at zero")
    # Read the authoritative boundaries directly: the legacy single-document
    # helper trusts max_length_q, which is insufficient for strict validation.
    lengths = [int(length) for length in (boundaries[1:] - boundaries[:-1]).detach().cpu().tolist()]
    input_states = seq_ctx.input_ids if seq_ctx.input_ids is not None else seq_ctx.inputs_embeds
    if input_states is None or input_states.ndim not in (2, 3) or input_states.shape[0] != 1:
        raise ValueError("NCP requires packed inputs with batch size 1")
    if sum(lengths) != input_states.shape[1]:
        raise ValueError("packed document lengths must match the input sequence length")
    if any(length <= 0 or length % chunk_size for length in lengths):
        raise ValueError("each packed document must have a positive length divisible by chunk_size")
    if int(seq_ctx.max_length_q.item()) != max(lengths) or int(seq_ctx.max_length_k.item()) != max(lengths):
        raise ValueError("maximum sequence lengths must match the packed document boundaries")
    return lengths


def concept_valid_mask(token_valid_mask: Tensor, chunk_size: int, *, allow_partial: bool = True) -> Tensor:
    """Return which chunks can contribute VQ/HLM targets.

    Mean pooling can mask individual tokens and therefore accepts partial
    chunks. Targets without token-level masking must reject mixed chunks with
    ``allow_partial=False``.
    """
    if token_valid_mask.ndim != 2 or token_valid_mask.shape[0] != 1:
        raise ValueError("token_valid_mask must have shape [1, total_tokens]")
    if chunk_size <= 0 or token_valid_mask.shape[1] % chunk_size:
        raise ValueError("token_valid_mask length must be divisible by chunk_size")
    chunks = token_valid_mask.bool().reshape(1, -1, chunk_size)
    return chunks.any(dim=-1) if allow_partial else chunks.all(dim=-1)


def token_valid_mask(seq_ctx: SequenceContext, shifted_labels: Tensor | None = None, ignore_idx: int = -100) -> Tensor:
    """Exclude trailing padding and label-masked tokens, including internal
    pads."""
    mask: Tensor = seq_ctx.mask
    if shifted_labels is not None:
        if shifted_labels.shape != mask.shape:
            raise ValueError("shifted_labels must match the token sequence shape")
        mask = mask & (shifted_labels.to(device=mask.device) != ignore_idx)
    return mask


def merge_chunks(
    hidden_states: Tensor,
    doc_lengths: list[int],
    chunk_size: int,
    method: Literal["meanpooling", "first", "last"] = "meanpooling",
    *,
    valid_tokens: Tensor | None = None,
) -> tuple[Tensor, list[int]]:
    """Reduce token-resolution states to one state per ``chunk_size`` tokens.

    Documents that are not chunk aligned keep their chunk-aligned prefix; the
    trailing ``len % chunk_size`` tokens carry no concept feature (``expand_concepts``
    pads them with zeros), which mirrors ``ConceptLMV22VQ._merge_chunks``.
    ``valid_tokens`` optionally restricts mean pooling to objective-valid positions;
    an entirely masked chunk produces zero without changing the document layout.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if valid_tokens is not None:
        if method != "meanpooling":
            raise ValueError("Masked pooling requires meanpooling")
        if valid_tokens.shape != hidden_states.shape[:2] or valid_tokens.dtype != torch.bool:
            raise ValueError("valid_tokens must be a bool tensor matching the token dimensions")

    def mean(state: Tensor, mask: Tensor | None, dim: int) -> Tensor:
        if mask is None:
            return state.mean(dim=dim)
        mask = mask.reshape(*mask.shape, *((1,) * (state.ndim - mask.ndim)))
        total = state.float().masked_fill(~mask, 0).sum(dim=dim)
        return (total / mask.sum(dim=dim).clamp_min(1)).to(state.dtype)

    chunks: list[Tensor] = []
    concept_lengths: list[int] = []
    start = 0
    for seq_len in doc_lengths:
        state = hidden_states[:, start : start + seq_len]
        mask = valid_tokens[:, start : start + seq_len] if valid_tokens is not None else None
        start += seq_len
        if seq_len == 0:
            raise ValueError("empty packed documents are not supported")
        usable = (seq_len // chunk_size) * chunk_size
        if usable == 0:
            # Shorter than one chunk: keep the document as a single mean concept so
            # it still participates in the HLM objective.
            merged = mean(state, mask, 1).unsqueeze(1)
        else:
            reshaped = state[:, :usable].reshape(1, usable // chunk_size, chunk_size, *state.shape[2:])
            if method == "first":
                merged = reshaped[:, :, 0]
            elif method == "last":
                merged = reshaped[:, :, -1]
            else:
                chunk_mask = (
                    mask[:, :usable].reshape(1, usable // chunk_size, chunk_size) if mask is not None else None
                )
                merged = mean(reshaped, chunk_mask, 2)
        chunks.append(merged)
        concept_lengths.append(merged.shape[1])
    if len(chunks) == 1:
        return chunks[0].contiguous(), concept_lengths
    return torch.cat(chunks, dim=1), concept_lengths


ChunkMergeMethod = Literal["meanpooling", "first", "last", "conv", "csa"]

_STATELESS_METHODS: tuple[ChunkMergeMethod, ...] = ("meanpooling", "first", "last")
CHUNK_MERGE_METHODS: tuple[ChunkMergeMethod, ...] = ("meanpooling", "first", "last", "conv", "csa")


def _local_parameter(parameter: Tensor, dtype: torch.dtype) -> Tensor:
    return (parameter.to_local() if isinstance(parameter, DTensor) else parameter).to(dtype=dtype)


def _shift_chunks_by_one(chunked: Tensor) -> Tensor:
    """Shift a ``[num_chunks, ...]`` tensor one chunk to the right, zero
    filling chunk 0.

    Route B of the CSA merge reads the *previous* chunk; the first chunk of a document has no predecessor, so it
    receives zeros (its weights are dropped from the joint softmax by the caller).
    """

    shifted = torch.zeros_like(chunked)
    if chunked.shape[0] > 1:
        shifted[1:] = chunked[:-1]
    return shifted


class ConceptChunkMerger(nn.Module):
    """Token -> concept reduction with a pluggable, learnable merge.

    ``meanpooling`` / ``first`` / ``last`` are the reference recipes and keep no
    parameters.  ``conv`` and ``csa`` add a *zero initialised* learned term on
    top of the chunk mean, so at step 0 the concept stream is bit-identical to
    ``meanpooling`` (important when comparing merge strategies at equal compute):

    * ``conv``: one strided linear convolution over the sequence with kernel
      ``chunk_size`` and stride ``chunk_size``.  With chunked input
      ``x[n, c, b, h]`` it is ``mean_c + einsum('ncbd,cdh->nbh', x, W) + bias``
      with ``W`` shaped ``[chunk_size, hidden, hidden]`` (``4 * hidden**2``
      parameters for the default chunk size of 4), i.e. the "just run a
      convolution over it" reading of the pooling change.
    * ``csa``: the DeepSeek-V4 compressed-sparse-attention style merge.  Two
      routes read the current chunk (A) and the previous chunk (B) and are
      normalised by a *joint* softmax over the ``2 * chunk_size`` window with
      learnable per-position biases; the resulting weighted values are added to
      the chunk mean.  ``4 * hidden**2`` parameters plus ``2 * chunk_size *
      hidden`` biases.

    Learned methods require chunk-aligned documents. Stateless methods retain
    :func:`merge_chunks` partial-tail and short-document semantics unchanged.
    """

    def __init__(
        self,
        hidden_size: int,
        chunk_size: int,
        method: ChunkMergeMethod = "meanpooling",
        *,
        csa_overlap: bool = True,
    ) -> None:
        super().__init__()
        if hidden_size <= 0 or chunk_size <= 0:
            raise ValueError("hidden_size and chunk_size must be positive")
        if method not in CHUNK_MERGE_METHODS:
            raise ValueError(f"unsupported chunk merge method {method!r}; expected one of {CHUNK_MERGE_METHODS}")
        self.hidden_size = int(hidden_size)
        self.chunk_size = int(chunk_size)
        self.method: ChunkMergeMethod = method
        self.csa_overlap = bool(csa_overlap)

        if method == "conv":
            # Zero init keeps the learned term off at step 0.
            self.conv_weight = nn.Parameter(torch.zeros(self.chunk_size, self.hidden_size, self.hidden_size))
            self.conv_bias = nn.Parameter(torch.zeros(self.hidden_size))
        elif method == "csa":
            self.csa_weight_a = nn.Parameter(torch.zeros(self.hidden_size, self.hidden_size))
            self.csa_weight_b = nn.Parameter(torch.zeros(self.hidden_size, self.hidden_size))
            self.csa_value_a = nn.Parameter(torch.zeros(self.hidden_size, self.hidden_size))
            self.csa_value_b = nn.Parameter(torch.zeros(self.hidden_size, self.hidden_size))
            self.csa_bias_a = nn.Parameter(torch.zeros(self.chunk_size, self.hidden_size))
            self.csa_bias_b = nn.Parameter(torch.zeros(self.chunk_size, self.hidden_size))

    # ------------------------------------------------------------------ helpers
    def init_extra_weights(self) -> set[str]:
        """XTuner initializer contract: keep the learned merge term at exactly zero.

        ``conv`` / ``csa`` are ``chunk_mean + zero_init_delta``, so the reference
        behaviour at step 0 is meanpooling.  The parameters live directly on this
        module under non-``weight``/``bias`` names, which the generic initializer
        walk does not cover, so the hook reports (and re-zeroes) them here.
        """

        from xtuner.v1.utils.init_weight import init_params

        names = {name for name, _ in self.named_parameters(recurse=False)}
        for parameter in self.parameters(recurse=False):
            init_params(parameter, nn.init.zeros_)
        return names

    @property
    def extra_parameters(self) -> dict[str, int]:
        """Parameter count of the learned term, keyed by parameter name."""

        return {name: int(parameter.numel()) for name, parameter in self.named_parameters()}

    def _merge_conv(self, chunked: Tensor) -> Tensor:
        dtype = chunked.dtype
        weight = _local_parameter(self.conv_weight, dtype)
        bias = _local_parameter(self.conv_bias, dtype)
        mean = chunked.mean(dim=1)
        delta = torch.einsum("ncbd,cdh->nbh", chunked, weight)
        return mean + delta + bias

    def _merge_csa(self, chunked: Tensor) -> Tensor:
        dtype = chunked.dtype
        chunk_size = self.chunk_size
        num_chunks = chunked.shape[0]

        # [num_chunks, chunk_size, batch, hidden] @ [hidden, hidden]
        z_a = chunked @ _local_parameter(self.csa_weight_a, dtype)
        c_a = chunked @ _local_parameter(self.csa_value_a, dtype)

        if self.csa_overlap:
            z_b = _shift_chunks_by_one(chunked @ _local_parameter(self.csa_weight_b, dtype))
            c_b = _shift_chunks_by_one(chunked @ _local_parameter(self.csa_value_b, dtype))
            logits = torch.cat(
                (
                    z_b + _local_parameter(self.csa_bias_b, dtype)[None, :, None, :],
                    z_a + _local_parameter(self.csa_bias_a, dtype)[None, :, None, :],
                ),
                dim=1,
            )
            dropped = torch.zeros((num_chunks, 2 * chunk_size, 1, 1), dtype=torch.bool, device=logits.device)
            # Concept 0 has no previous chunk, so route B is dropped entirely there.
            dropped[0, :chunk_size] = True
            logits = logits.masked_fill(dropped, float("-inf"))
            weights = torch.softmax(logits.float(), dim=1).to(dtype=dtype)
            delta = (weights[:, :chunk_size] * c_b).sum(dim=1)
            delta = delta + (weights[:, chunk_size:] * c_a).sum(dim=1)
        else:
            logits = z_a + _local_parameter(self.csa_bias_a, dtype)[None, :, None, :]
            weights = torch.softmax(logits.float(), dim=1).to(dtype=dtype)
            delta = (weights * c_a).sum(dim=1)
        return chunked.mean(dim=1) + delta

    def _merge_one_document(self, state: Tensor) -> Tensor:
        """Treat optional residual streams as independent lanes with shared
        merge weights."""

        seq_len = state.shape[1]
        if seq_len <= 0 or seq_len % self.chunk_size:
            raise ValueError("each packed document must have a positive length divisible by chunk_size")
        reshaped = state.reshape(seq_len // self.chunk_size, self.chunk_size, -1, self.hidden_size)
        if self.method == "conv":
            merged = self._merge_conv(reshaped)
        else:
            merged = self._merge_csa(reshaped)
        return merged.reshape(1, merged.shape[0], *state.shape[2:])

    def forward(
        self,
        hidden_states: Tensor,
        doc_lengths: list[int],
    ) -> tuple[Tensor, list[int]]:
        """Reduce packed token states to concept states.

        The input and result share trailing dimensions ``[hidden]`` or
        ``[streams, hidden]``. Each document and stream is pooled independently.
        """

        if (
            hidden_states.ndim not in (3, 4)
            or hidden_states.shape[0] != 1
            or hidden_states.shape[-1] != self.hidden_size
        ):
            raise ValueError(f"expected packed states [1, tokens, (streams,) {self.hidden_size}]")
        if not doc_lengths or any(length <= 0 for length in doc_lengths) or sum(doc_lengths) != hidden_states.shape[1]:
            raise ValueError("positive document lengths must match the hidden sequence length")
        if self.method in _STATELESS_METHODS:
            return merge_chunks(
                hidden_states, doc_lengths, self.chunk_size, cast(Literal["meanpooling", "first", "last"], self.method)
            )
        if any(length % self.chunk_size for length in doc_lengths):
            raise ValueError("learned chunk mergers require document lengths divisible by chunk_size")
        chunks: list[Tensor] = []
        concept_lengths: list[int] = []
        start = 0
        for seq_len in doc_lengths:
            state = hidden_states[:, start : start + seq_len]
            start += seq_len
            merged = self._merge_one_document(state)
            chunks.append(merged)
            concept_lengths.append(merged.shape[1])
        if len(chunks) == 1:
            return chunks[0].contiguous(), concept_lengths
        return torch.cat(chunks, dim=1), concept_lengths


def shift_concepts_left(concept_states: Tensor, concept_lengths: list[int]) -> Tensor:
    """Target for the HLM objective: concept ``c + 1`` inside each document."""
    shifted: list[Tensor] = []
    start = 0
    for length in concept_lengths:
        state = concept_states[:, start : start + length]
        start += length
        if length == 1:
            document = state
        else:
            document = torch.cat((state[:, 1:], torch.zeros_like(state[:, :1])), dim=1)
        shifted.append(document)
    if len(shifted) == 1:
        return shifted[0].contiguous()
    return torch.cat(shifted, dim=1)


def successor_mask(concept_lengths: list[int], batch_size: int, device: torch.device) -> Tensor:
    """``True`` where a concept has a valid successor inside its document.

    Returned in XTuner's batch-major layout (``[batch, total_concepts]``) so it
    can be applied directly to concept tensors shaped ``[1, S, H]``.
    """
    mask: list[Tensor] = []
    for length in concept_lengths:
        valid = torch.zeros(batch_size, length, dtype=torch.bool, device=device)
        if length > 1:
            valid[:, :-1] = True
        mask.append(valid)
    if len(mask) == 1:
        return mask[0]
    return torch.cat(mask, dim=1)


def next_concept_mse(
    predicted: Tensor,
    target: Tensor,
    concept_lengths: list[int],
    valid_mask: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    """Sum next-concept MSE within documents and count valid successors.

    Callers own normalization and target detachment. An optional batch- major concept mask excludes invalid target
    concepts without crossing documents.
    """
    if predicted.shape != target.shape or predicted.ndim != 3:
        raise ValueError("HLM predictions and targets must have matching [B, S, H] shapes")
    if any(length <= 0 for length in concept_lengths) or sum(concept_lengths) != target.shape[1]:
        raise ValueError("Concept lengths must cover the HLM sequence")
    if valid_mask is not None:
        if valid_mask.dtype != torch.bool or valid_mask.shape != target.shape[:2]:
            raise ValueError("HLM valid_mask must be bool with shape [B, S]")
    # Views align successors within each document; no full shifted target copy.
    # The empty slices preserve a zero gradient path when no successor is valid.
    numerator = predicted[:, :0].float().sum() + target[:, :0].float().sum()
    count = predicted.new_zeros((), dtype=torch.float32)
    start = 0
    for length in concept_lengths:
        end = start + length
        if length > 1:
            valid = None if valid_mask is None else valid_mask[:, start + 1 : end]
            numerator = numerator + chunked_masked_mse_sum(
                predicted[:, start : end - 1],
                target[:, start + 1 : end],
                valid,
                sequence_dim=1,
            )
            count = count + (predicted.shape[0] * (length - 1) if valid is None else valid.sum().to(torch.float32))
        start = end
    return numerator, count


def expand_concepts(
    concept_states: Tensor,
    doc_lengths: list[int],
    concept_lengths: list[int],
    chunk_size: int,
    shift_feature: bool = True,
) -> Tensor:
    """Repeat concept states back to token resolution (see module
    docstring)."""
    repeated_docs: list[Tensor] = []
    start = 0
    for concept_len, seq_len in zip(concept_lengths, doc_lengths, strict=True):
        state = concept_states[:, start : start + concept_len]
        start += concept_len
        repeated = state.repeat_interleave(chunk_size, dim=1)
        if shift_feature and chunk_size > 1:
            shift = chunk_size - 1
            repeated = torch.cat((torch.zeros_like(repeated[:, :shift]), repeated[:, :-shift]), dim=1)
        if repeated.shape[1] < seq_len:
            # Trailing tokens of a non chunk-aligned document carry no concept.
            padding = repeated.new_zeros(1, seq_len - repeated.shape[1], *repeated.shape[2:])
            repeated = torch.cat((repeated, padding), dim=1)
        repeated_docs.append(repeated[:, :seq_len])
    if len(repeated_docs) == 1:
        return repeated_docs[0].contiguous()
    return torch.cat(repeated_docs, dim=1)


def build_concept_context(
    concept_hidden: Tensor,
    concept_lengths: list[int],
    chunk_size: int,
    token_position_ids: Tensor | None = None,
) -> SequenceContext:
    """Build concept metadata, retaining legacy positions when source positions
    are omitted.

    Legacy callers use token-scale positions ``0, chunk_size, ...`` within each document. NCP callers supply aligned
    source positions and use concept-scale positions ``source_position // chunk_size``.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    device = concept_hidden.device
    cu_seq_lens = torch.tensor([0, *accumulate(concept_lengths)], dtype=torch.int32).to(device)
    if token_position_ids is None:
        position_ids = torch.cat(
            [torch.arange(length, device=device) * chunk_size for length in concept_lengths], dim=0
        ).unsqueeze(0)
    else:
        if token_position_ids.shape != (1, concept_hidden.shape[1] * chunk_size):
            raise ValueError("token_position_ids must match the chunk-aligned token sequence")
        if (
            not concept_lengths
            or any(length <= 0 for length in concept_lengths)
            or sum(concept_lengths) != concept_hidden.shape[1]
        ):
            raise ValueError("concept lengths must match the concept sequence")
        if token_position_ids.device != device:
            raise ValueError("token_position_ids must be on the same device as concept_hidden")
        first_token_positions = token_position_ids[:, ::chunk_size]
        if torch.any(first_token_positions % chunk_size):
            raise ValueError("packed position_ids must restart at a concept chunk boundary")
        position_ids = first_token_positions // chunk_size
    return SequenceContext(
        input_ids=None,
        inputs_embeds=cast(torch.FloatTensor, concept_hidden),
        cu_seq_lens_q=cast(torch.IntTensor, cu_seq_lens),
        cu_seq_lens_k=cast(torch.IntTensor, cu_seq_lens),
        max_length_q=max(concept_lengths),
        max_length_k=max(concept_lengths),
        position_ids=cast(torch.LongTensor, position_ids),
        device=device,
        num_padding=0,
        sequence_parallel_mesh=None,
    )
