# Copyright (c) OpenMMLab. All rights reserved.
"""DeepSeek-V4.1 Engram: compressed-token N-gram hashing and the residual
memory lookup."""

import math
from typing import Any, NamedTuple, cast

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
from pydantic import BaseModel, ConfigDict, Field
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.tensor import DTensor, Shard
from torch.nn import functional as F

from xtuner.v1.module.linear import build_linear
from xtuner.v1.utils.compile import maybe_compile
from xtuner.v1.utils.dtensor import is_sharded_placement, materialize_full
from xtuner.v1.utils.init_weight import init_params


class EngramConfig(BaseModel):
    """Engram conditional memory of DeepSeek-V4.1.

    Args:
        layer_ids (list[int]): Decoder layers that own an Engram module.
        num_embeddings (list[int]): Rows of each layer's table; a row count per entry of
            ``layer_ids``.
        max_ngram_size (int): Largest N-gram order hashed; the orders 2 .. ``max_ngram_size``
            are used.
        vocab_size (int): Lower bound of the prime that sizes each hash bucket.
        n_heads (int): Hash buckets per N-gram order.
        head_dim (int): Width of one table row.
        pad_token_id (int): Token ID whose compressed form replaces blocked lookback.
        compressed_vocab_size (int): Number of distinct keys of the compressed vocabulary; the
            hash multipliers depend on it.
        initializer_range (float): Carried over from the released configuration, which also hands it to
            ``from_hf``; it is the standard deviation of a from-scratch table's rows, while the
            projection ``wkv`` takes the model's default initialization instead.
        tokenizer_path (str | None): Fast tokenizer whose normalized vocabulary builds the
            compressed token map. Required when ``token_map`` is not given.
        token_map (list[int] | None): Compressed ID of every tokenizer ID, when it is supplied
            directly instead of being derived from ``tokenizer_path``.
        shard_rows (bool): Split each table by rows over the ranks when the model is sharded, and
            route every lookup to the rank that owns the row. The release has two tables of 384
            million rows each, 98 GB as stored in FP8 and 197 GB in BF16, more than any rank holds
            next to the model. ``False`` keeps a whole copy of each table wherever the parameters of
            the model are kept whole: where FSDP splits them, the first lookup of such a table is
            refused.
        lookup_group_size (int | None): Ranks per contiguous lookup group.
            Set to the number of GPUs per host when ranks are host contiguous. Requires
            row sharding and at least two groups. By default requests go directly to owners.
        fsdp_shard_table (bool): With a lookup group size, shard each group-local owner table
            over hosts with FSDP2 instead of forwarding requests to the second group.
        fp32_row_accumulation (bool): Accumulate repeated rows in FP32 for BF16 row-sharded
            tables. Only requested rows need an FP32 buffer. The gradient remains dense BF16.
    """

    model_config = ConfigDict(extra="forbid")

    layer_ids: list[int]
    num_embeddings: list[int]
    max_ngram_size: int = 4
    vocab_size: int
    n_heads: int = 8
    head_dim: int = 256
    pad_token_id: int = 2
    compressed_vocab_size: int
    initializer_range: float = 0.02
    tokenizer_path: str | None = None
    token_map: list[int] | None = None
    shard_rows: bool = True
    lookup_group_size: int | None = Field(default=None, ge=2)
    fsdp_shard_table: bool = False
    fp32_row_accumulation: bool = False


def compressed_token_map(tokenizer: Any) -> tuple[tuple[int, ...], int]:
    """Normalize a fast tokenizer's vocabulary into the released compressed
    vocabulary.

    Args:
        tokenizer (Any): A ``PreTrainedTokenizerFast`` tokenizer.

    Returns:
        tuple[tuple[int, ...], int]: The compressed ID of every tokenizer ID, and the number of
        distinct compressed keys.
    """
    import tokenizers

    sentinel = "\ue000"
    normalizers = tokenizers.normalizers
    normalizer = normalizers.Sequence(
        [
            normalizers.NFKC(),
            normalizers.NFD(),
            normalizers.StripAccents(),
            normalizers.Lowercase(),
            normalizers.Replace(tokenizers.Regex(r"[ \t\r\n]+"), " "),
            normalizers.Replace(tokenizers.Regex(r"^ $"), sentinel),
            normalizers.Strip(),
            normalizers.Replace(sentinel, " "),
        ]
    )
    backend = tokenizer.backend_tokenizer
    key_to_id: dict[str, int] = {}
    token_map = []
    for token_id in range(len(tokenizer)):
        text = backend.decode([token_id], skip_special_tokens=False)
        if "\ufffd" in text:
            key = backend.id_to_token(token_id)
        else:
            normalized = normalizer.normalize_str(text)
            key = normalized if normalized else text
        if key not in key_to_id:
            key_to_id[key] = len(key_to_id)
        token_map.append(key_to_id[key])
    return tuple(token_map), len(key_to_id)


def load_token_map(config: EngramConfig) -> tuple[tuple[int, ...], int]:
    """Return the compressed token map an Engram configuration describes.

    Args:
        config (EngramConfig): Engram configuration with ``token_map`` or ``tokenizer_path``.

    Returns:
        tuple[tuple[int, ...], int]: The compressed ID of every tokenizer ID, and the number of
        distinct compressed keys. Neither a token map nor a tokenizer path configured raises
        ``ValueError``; a tokenizer path that resolves to a slow tokenizer, ``TypeError``.
    """
    if config.token_map is not None:
        return tuple(config.token_map), len(set(config.token_map))
    if config.tokenizer_path is None:
        raise ValueError("DeepSeek-V4.1 Engram needs a tokenizer path or an explicit token_map")
    from transformers import AutoTokenizer, PreTrainedTokenizerFast

    tokenizer = AutoTokenizer.from_pretrained(config.tokenizer_path, trust_remote_code=False, use_fast=True)
    if not isinstance(tokenizer, PreTrainedTokenizerFast):
        raise TypeError("DeepSeek-V4.1 Engram requires the checkpoint's original fast tokenizer")
    return compressed_token_map(tokenizer)


def _next_prime(start: int, seen: set[int]) -> int:
    """Find the first unused prime above ``start``."""
    candidate = start + 1
    while True:
        is_prime = candidate >= 2 and (
            candidate == 2
            or (candidate % 2 != 0 and all(candidate % divisor for divisor in range(3, math.isqrt(candidate) + 1, 2)))
        )
        if is_prime and candidate not in seen:
            return candidate
        candidate += 1


class EngramNgramHash(nn.Module):
    """Hash the N-grams ending at every token into logical rows of each Engram
    table.

    Lookback never crosses a document, image or padding boundary.

    Args:
        config (EngramConfig): Engram configuration.
        token_map (tuple[int, ...]): Compressed ID of every tokenizer ID.
    """

    # Derived integer buffers, registered in ``__init__`` and rebuilt by ``init_weights``.
    token_map: torch.Tensor
    primes: torch.Tensor
    offsets: torch.Tensor
    multipliers: torch.Tensor

    def __init__(self, config: EngramConfig, token_map: tuple[int, ...]) -> None:
        super().__init__()
        self.max_ngram_size = config.max_ngram_size
        self.n_heads = config.n_heads
        self.layer_ids = tuple(config.layer_ids)
        if not self.layer_ids or self.max_ngram_size < 2 or self.n_heads < 1 or config.vocab_size < 2:
            raise ValueError(
                "Engram hashing requires enabled layers, n-gram order >= 2, heads >= 1, and bucket size >= 2"
            )
        if len(self.layer_ids) != len(config.num_embeddings) or len(set(self.layer_ids)) != len(self.layer_ids):
            raise ValueError("Engram requires one table row count for each distinct layer ID")
        self._token_map_values = tuple(token_map)
        vocab_size = len(set(token_map))
        if vocab_size != config.compressed_vocab_size:
            raise ValueError(
                "Engram compressed tokenizer vocabulary mismatch: "
                f"got {vocab_size}, expected {config.compressed_vocab_size}; hash multipliers depend on this size"
            )
        if not 0 <= config.pad_token_id < len(self._token_map_values):
            raise ValueError(f"Engram pad token ID {config.pad_token_id} lies outside the tokenizer vocabulary")
        self.pad_id = self._token_map_values[config.pad_token_id]
        primes: list[tuple[int, ...]] = []
        offsets: list[tuple[int, ...]] = []
        multipliers: list[tuple[int, ...]] = []
        seen_primes: set[int] = set()
        multiplier_bound = max(1, (np.iinfo(np.int64).max // vocab_size) // 2)
        for layer_id, num_embeddings in zip(self.layer_ids, config.num_embeddings):
            layer_primes = []
            for _ in range(self.max_ngram_size - 1):
                current = config.vocab_size - 1
                for _ in range(self.n_heads):
                    current = _next_prime(current, seen_primes)
                    seen_primes.add(current)
                    layer_primes.append(current)
            if sum(layer_primes) > num_embeddings:
                raise ValueError(
                    f"Engram layer {layer_id} requires {sum(layer_primes)} rows for its hash buckets, "
                    f"but num_embeddings specifies {num_embeddings}"
                )
            primes.append(tuple(layer_primes))
            offsets.append(tuple(int(value) for value in np.cumsum([0, *layer_primes[:-1]])))
            generator = np.random.default_rng(10007 * layer_id)
            values = generator.integers(0, multiplier_bound, size=(self.max_ngram_size,), dtype=np.int64)
            multipliers.append(tuple(int(value) for value in values * 2 + 1))
        self._prime_values = tuple(primes)
        self._offset_values = tuple(offsets)
        self._multiplier_values = tuple(multipliers)
        self._register_buffers(torch.device("cpu"))

    def _register_buffers(self, device: torch.device) -> None:
        """Register the derived integer buffers on ``device``.

        The buffers are rebuilt from the tokenizer and never loaded from a checkpoint, so they are not persistent.
        """
        values = {
            "token_map": self._token_map_values,
            "primes": self._prime_values,
            "offsets": self._offset_values,
            "multipliers": self._multiplier_values,
        }
        for name, raw in values.items():
            self.register_buffer(name, torch.tensor(raw, dtype=torch.long, device=device), persistent=False)

    def init_weights(self) -> None:
        """Restore the derived integer buffers after a meta-device
        materialization."""
        self._register_buffers(self.token_map.device)

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        *,
        token_mask: torch.Tensor | None = None,
        sequence_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Hash the N-grams of a complete input sequence.

        Args:
            input_ids (torch.Tensor): Token IDs of shape ``[batch, sequence]``.
            token_mask (torch.Tensor | None): Bool tensor of shape ``[batch, sequence]``; ``False``
                marks image or padding tokens and blocks all lookback through them.
            sequence_ids (torch.Tensor | None): Document IDs of shape ``[batch, sequence]``, zero
                for padding.

        Returns:
            torch.Tensor: Logical table rows of shape ``[batch, sequence, engram_layers,
            hash_heads]``, where ``hash_heads`` orders the N-gram sizes from two up.
        """
        if input_ids.ndim != 2 or input_ids.dtype not in (torch.int32, torch.int64):
            raise ValueError("Engram input_ids must be an int32/int64 tensor of shape [batch, sequence]")
        if self.token_map.device != input_ids.device:
            # Built on the meta device and left there while the parameters moved: the buffers follow the input.
            self._register_buffers(input_ids.device)
        if token_mask is not None and (token_mask.shape != input_ids.shape or token_mask.dtype != torch.bool):
            raise ValueError("Engram token_mask must be bool with the same [batch, sequence] shape as input_ids")
        # A masked-out position may carry any id, one outside the table included: read the table
        # with a kept id there, then block the position as one without a compression.
        safe_ids = torch.where(token_mask, input_ids.long(), 0) if token_mask is not None else input_ids.long()
        compressed = self.token_map[safe_ids]
        if token_mask is not None:
            compressed = torch.where(token_mask, compressed, -1)
        batch, sequence = input_ids.shape
        positions = torch.arange(sequence, device=input_ids.device).expand(batch, sequence)
        if sequence_ids is not None and sequence_ids.shape != input_ids.shape:
            raise ValueError("Engram sequence_ids must have shape [batch, sequence]")
        blocked = torch.zeros_like(positions, dtype=torch.bool)
        tokens = []
        for shift in range(self.max_ngram_size):
            source_positions = positions - shift
            source = compressed.gather(1, source_positions.clamp_min(0))
            blocked = blocked | (source_positions < 0) | (source == -1)
            if sequence_ids is not None:
                source_ids = sequence_ids.gather(1, source_positions.clamp_min(0))
                blocked = blocked | (source_ids != sequence_ids) | (sequence_ids == 0)
            tokens.append(torch.where(blocked, self.pad_id, source))
        products = torch.stack(tokens, dim=-1).unsqueeze(2) * self.multipliers
        rolling, hashes = products[..., 0], []
        for shift in range(1, self.max_ngram_size):
            rolling = torch.bitwise_xor(rolling, products[..., shift])
            head_start = (shift - 1) * self.n_heads
            hashes.append(rolling.unsqueeze(-1) % self.primes[:, head_start : head_start + self.n_heads])
        return torch.cat(hashes, dim=-1) + self.offsets


def shard_row_range(rank: int, num_embeddings: int, world_size: int) -> tuple[int, int]:
    """Rows of an embedding table that one rank owns once the table is split by
    rows.

    The split is the one ``Shard(0)`` applies, which is ``torch.chunk``: the ranks take ``ceil`` of
    the rows over the ranks each, and the last rank takes what is left.

    Args:
        rank (int): Rank inside the group that splits the table.
        num_embeddings (int): Rows of the whole table.
        world_size (int): Size of the group that splits the table.

    Returns:
        tuple[int, int]: The half-open range of the rows the rank owns. A rank outside the group,
        or rows that do not reach every rank (with four rows over three ranks the last rank would
        be left without a row), raises ``ValueError``.
    """
    if not 0 <= rank < world_size:
        raise ValueError(f"Rank {rank} lies outside a group of {world_size} ranks")
    rows_per_rank = -(-num_embeddings // world_size)
    if (world_size - 1) * rows_per_rank >= num_embeddings:
        raise ValueError(
            f"An embedding table of {num_embeddings} rows cannot give a row to each of {world_size} ranks"
        )
    start = rank * rows_per_rank
    return start, min(start + rows_per_rank, num_embeddings)


class _RowRoute(NamedTuple):
    """Variable splits for one hop, shared by requests, replies and
    gradients."""

    group: dist.ProcessGroup
    send: list[int]
    recv: list[int]

    def exchange(self, data: torch.Tensor, *, reverse: bool = False) -> torch.Tensor:
        send, recv = (self.recv, self.send) if reverse else (self.send, self.recv)
        output = data.new_empty((sum(recv), *data.shape[1:]))
        dist.all_to_all_single(output, data, recv, send, group=self.group)
        return output


def _route_rows(
    requests: torch.Tensor, destination: torch.Tensor, group: dist.ProcessGroup, *, gather_counts: bool
) -> tuple[torch.Tensor, torch.Tensor, _RowRoute]:
    size = dist.get_world_size(group)
    order = torch.argsort(destination, stable=True)
    asked = torch.bincount(destination, minlength=size)
    if gather_counts:
        # Flat concatenation is supported by NCCL and Gloo. Each row is one sender.
        counts = asked.new_empty(size * size)
        dist.all_gather_into_tensor(counts, asked, group=group)
        incoming = counts.view(size, size)[:, dist.get_rank(group)].contiguous()
    else:
        incoming = torch.empty_like(asked)
        dist.all_to_all_single(incoming, asked, group=group)
    route = _RowRoute(group, asked.tolist(), incoming.tolist())
    return route.exchange(requests[order]), order, route


def _return_rows(values: torch.Tensor, order: torch.Tensor, route: _RowRoute) -> torch.Tensor:
    received = route.exchange(values, reverse=True)
    result = torch.empty_like(received)
    result[order] = received
    return result


class _OwnerShardedEmbedding(torch.autograd.Function):
    """Exchange requests, return embeddings on the inverse route and replay
    requests for gradients.

    With a two-dimensional lookup mesh, route to the destination lane inside the source node first, then to the owner
    node within that lane. Table ownership stays one-dimensional.
    """

    @staticmethod
    @torch.compiler.disable
    def forward(
        ctx,
        weight: torch.Tensor,
        rows: torch.Tensor,
        rows_per_rank: int,
        dtype: torch.dtype,
        group: dist.ProcessGroup | DeviceMesh,
        fp32_row_accumulation: bool,
    ) -> torch.Tensor:
        requests = rows.reshape(-1).long()
        routes: list[_RowRoute] = []
        orders: list[torch.Tensor] = []
        if isinstance(group, DeviceMesh):
            nodes, lanes = group.shape
            node, lane = group.get_local_rank(0), group.get_local_rank(1)
            rank, world_size = node * lanes + lane, nodes * lanes
            owner = torch.div(requests, rows_per_rank, rounding_mode="floor").clamp_(max=world_size - 1)
            requests, order, route = _route_rows(requests, owner % lanes, group.get_group(1), gather_counts=True)
            routes.append(route)
            orders.append(order)
            destination = torch.div(requests, rows_per_rank * lanes, rounding_mode="floor").clamp_(max=nodes - 1)
            incoming_rows, order, route = _route_rows(requests, destination, group.get_group(0), gather_counts=True)
        else:
            world_size, rank = dist.get_world_size(group), dist.get_rank(group)
            owner = torch.div(requests, rows_per_rank, rounding_mode="floor").clamp_(max=world_size - 1)
            incoming_rows, order, route = _route_rows(requests, owner, group, gather_counts=False)
        routes.append(route)
        orders.append(order)
        ctx.local_rows = rank * rows_per_rank
        values = F.embedding(incoming_rows - ctx.local_rows, weight).to(dtype)
        for order, route in zip(reversed(orders), reversed(routes), strict=True):
            values = _return_rows(values, order, route)
        ctx.save_for_backward(incoming_rows, *orders)
        ctx.routes = routes
        ctx.world_size = world_size
        ctx.weight_shape = tuple(weight.shape)
        ctx.weight_dtype = weight.dtype
        ctx.fp32_row_accumulation = fp32_row_accumulation and weight.dtype == torch.bfloat16
        return values.reshape(*rows.shape, weight.shape[1])

    @staticmethod
    def backward(ctx, gradient: torch.Tensor) -> tuple[torch.Tensor, None, None, None, None, None]:
        incoming_rows, *orders = ctx.saved_tensors
        owned = gradient.reshape(-1, gradient.shape[-1])
        # Routing only permutes rows. Keep BF16 gradients narrow on every hop and
        # widen once at the owner, before adding duplicate rows into the FP32 table.
        if owned.element_size() > ctx.weight_dtype.itemsize:
            owned = owned.to(ctx.weight_dtype)
        for order, route in zip(orders, ctx.routes, strict=True):
            owned = route.exchange(owned.index_select(0, order))
        owned = owned.to(ctx.weight_dtype)
        local_ids = incoming_rows - ctx.local_rows
        weight_gradient = owned.new_zeros(ctx.weight_shape)
        # Average once over owners. With outer FSDP, reduce-scatter averages across groups.
        if ctx.fp32_row_accumulation:
            rows, inverse = torch.unique(local_ids, return_inverse=True)
            sums = owned.new_zeros((rows.numel(), owned.size(1)), dtype=torch.float32)
            sums.index_add_(0, inverse, owned.float())
            weight_gradient.index_copy_(0, rows, sums.div_(ctx.world_size).to(ctx.weight_dtype))
        else:
            weight_gradient.index_add_(0, local_ids, owned).div_(ctx.world_size)
        return weight_gradient, None, None, None, None, None


# Rows a table draws at a time when it initializes itself: a block is what a rank materializes instead of the table.
_ROWS_PER_BLOCK = 1 << 16


def table_row_range(weight: DTensor, logical_rows: int) -> tuple[int, int]:
    """Locate the logical rows of a direct or FSDP2-sharded owner."""
    mesh = weight.device_mesh
    if mesh.ndim == 1 and weight.placements == (Shard(0),):
        rank = mesh.get_local_rank()
    elif (
        mesh.ndim == 2
        and getattr(weight.placements[0], "split_factor", None) == mesh.size(1)
        and getattr(weight.placements[0], "dim", None) == 0
        and weight.placements[1] == Shard(0)
    ):
        # FSDP2 prepends a strided shard. The inner lookup dimension split the table first.
        rank = mesh.get_local_rank(1) * mesh.size(0) + mesh.get_local_rank(0)
    else:
        raise ValueError(f"Unexpected Engram row placements: {weight.placements}")
    start, end = shard_row_range(rank, weight.size(0), mesh.size())
    if not start < logical_rows <= weight.size(0) or weight.to_local().size(0) != end - start:
        raise ValueError(f"Invalid Engram shard [{start}, {end}) for {logical_rows} rows")
    return start, min(end, logical_rows)


def _first_row(weight: torch.Tensor) -> int:
    """First of the rows of a table that the shard on this rank holds.

    Args:
        weight (torch.Tensor): The parameter of the table, whole or a ``DTensor`` split as
            :func:`shard_row_range` splits, which is what ``Shard(0)`` applies.

    Returns:
        int: The first row. A parameter that is not split by rows starts at the first row of the table.
    """
    if isinstance(weight, DTensor):
        if weight.device_mesh.ndim == 2 and getattr(weight.placements[0], "split_factor", None) is not None:
            return table_row_range(weight, weight.size(0))[0]
        mesh = weight.device_mesh
        for dim, placement in enumerate(weight.placements):
            if is_sharded_placement(placement) and placement.dim == 0:
                rank, world_size = mesh.get_local_rank(dim), mesh.size(dim)
                assert rank is not None
                return shard_row_range(rank, weight.shape[0], world_size)[0]
    return 0


class EngramTable(nn.Module):
    """One Engram embedding table.

    Whole on every rank until :meth:`shard_rows` splits it by rows over a group of ranks.

    Args:
        num_embeddings (int): Logical rows of the table.
        embedding_dim (int): Width of one row.
        initializer_range (float): Standard deviation of the from-scratch initialization of one
            row; the released configuration carries the field.
        fp32_row_accumulation (bool): Sum duplicate BF16 row gradients in FP32 before averaging.
    """

    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        initializer_range: float = 0.02,
        *,
        fp32_row_accumulation: bool = False,
    ) -> None:
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.initializer_range = initializer_range
        self.fp32_row_accumulation = fp32_row_accumulation
        self.weight = nn.Parameter(torch.empty((num_embeddings, embedding_dim)))
        # Rows each rank of the group that splits the table takes; the whole table until then.
        self.rows_per_rank = num_embeddings
        # Whether :meth:`shard_rows` split the table. A sharded weight that it did not split was
        # split by something else, FSDP, which the lookup cannot serve.
        self.split_by_rows = False
        self.lookup_mesh: DeviceMesh | None = None

    def init_weights(self) -> None:
        """Fill the rows this rank owns with the rows a whole fill leaves,
        without gathering the table.

        The generic initializer materializes a sharded parameter's full logical shape before filling it, which for the
        largest released table is 732 GiB per rank that tries. The table draws its rows in blocks instead, every block
        from a generator of its own seeded with the seed of the run and the first row of the block, and a rank draws
        the blocks its rows lie in, whole, and keeps its rows of them. A row is the same whichever rank holds it; drawn
        from the generator of the run alone, every rank's rows would be the rows at the head of its stream.
        """
        weight = self.weight
        local = weight.to_local() if isinstance(weight, DTensor) else weight
        first_row = _first_row(weight)
        row, stop = first_row, min(first_row + local.shape[0], self.num_embeddings)
        generator = torch.Generator(device=local.device)
        seed = torch.initial_seed()
        with torch.no_grad():
            local[stop - first_row :].zero_()
            while row < stop:
                first = row - row % _ROWS_PER_BLOCK
                last = min(stop, first + _ROWS_PER_BLOCK)
                generator.manual_seed((seed + first) % 2**64)
                # A whole block every time: its values depend on its shape too, on the host.
                block = torch.empty((_ROWS_PER_BLOCK, self.embedding_dim), device=local.device, dtype=local.dtype)
                block.normal_(mean=0.0, std=self.initializer_range, generator=generator)
                local[row - first_row : last - first_row].copy_(block[row - first : last - first])
                row = last

    @property
    def is_sharded(self) -> bool:
        """Whether the rows of the table are split over the ranks."""
        weight = self.weight
        return isinstance(weight, DTensor) and any(is_sharded_placement(p) for p in weight.placements)

    def shard_rows(self, device_mesh: DeviceMesh, *, dtype: torch.dtype | None = None, fsdp_size: int = 1) -> None:
        """Split the table by rows over ``device_mesh`` and keep the rows of
        this rank.

        The parameter becomes a ``Shard(0)`` DTensor on ``device_mesh``, split as :func:`shard_row_range`
        splits. Only the optional inter-host FSDP group may further shard this parameter.

        Splitting a table that is split already over the same mesh does nothing. A table whose split
        failed halfway is not marked as split: the next call splits what is left.

        Args:
            device_mesh (DeviceMesh): One-dimensional mesh of the ranks that split the table.
            fsdp_size (int): Number of outer shards per owner. Pad only the last owner for FSDP.
            dtype (torch.dtype | None): Storage dtype of a table that is not trained, which has no
                master weights. A table that is trained keeps the dtype it has. Rows of the table
                that do not reach every rank of the mesh raise ``ValueError``.
        """
        if device_mesh.ndim != 1:
            raise ValueError(f"shard_rows takes a one-dimensional mesh, got one of {device_mesh.ndim} dimensions")
        if self.split_by_rows:
            # The weight holds this rank's rows only now: cutting it again would take them for the table.
            if not torch.equal(device_mesh.mesh, cast(DTensor, self.weight).device_mesh.mesh):
                raise RuntimeError("This Engram table is split by rows over another mesh already.")
            return
        world_size = device_mesh.size()
        storage_rows = self.num_embeddings
        if fsdp_size > 1:
            # Equal slices keep the FSDP2 strided layout and DCP offsets unambiguous.
            shards = world_size * fsdp_size
            shard_row_range(shards - 1, self.num_embeddings, shards)
            storage_rows = -(-self.num_embeddings // shards) * shards
        start, end = shard_row_range(device_mesh.get_local_rank(), storage_rows, world_size)
        full = self.weight.to_local() if isinstance(self.weight, DTensor) else self.weight
        local = full[start:end].detach().clone()
        if dtype is not None and not self.weight.requires_grad:
            local = local.to(dtype)
        if end > self.num_embeddings:
            local = F.pad(local, (0, 0, 0, end - self.num_embeddings))
        self.register_parameter(
            "weight",
            nn.Parameter(
                DTensor.from_local(
                    # A copy, not a view: the parameter owns its rows and nothing of the rest.
                    local,
                    device_mesh=device_mesh,
                    placements=(Shard(0),),
                    run_check=False,
                    shape=torch.Size((storage_rows, self.embedding_dim)),
                    stride=(self.embedding_dim, 1),
                ),
                requires_grad=self.weight.requires_grad,
            ),
        )
        self.rows_per_rank = -(-storage_rows // world_size)
        self.split_by_rows = True

    def forward(self, rows: torch.Tensor, *, dtype: torch.dtype | None = None) -> torch.Tensor:
        """Look up table rows.

        Args:
            rows (torch.Tensor): Logical row IDs of shape ``[...]``.
            dtype (torch.dtype | None): Dtype of the activations the rows feed. A table that is
                trained is stored in its master dtype and its rows are cast on the way out, as the
                parameters FSDP manages are cast.

        Returns:
            torch.Tensor: Rows of shape ``[..., embedding_dim]``.
        """
        weight = self.weight
        if isinstance(weight, DTensor) and any(is_sharded_placement(p) for p in weight.placements):
            if not self.split_by_rows and weight.device_mesh.size() > 1:
                raise RuntimeError(
                    "The rows of this Engram table are split over the ranks, but not by `shard_rows`: "
                    "`shard_rows` is off in the Engram configuration, and what sharded the parameters of the "
                    "model split the table, which the lookup cannot serve. A whole table on every rank is for "
                    "the ranks where those parameters stay whole, as with the expert parallelism over every "
                    "rank; turn `shard_rows` on otherwise."
                )
            return _OwnerShardedEmbedding.apply(
                weight.to_local(),
                rows,
                self.rows_per_rank,
                dtype or weight.dtype,
                self.lookup_mesh if self.lookup_mesh is not None else weight.device_mesh.get_group(),
                self.fp32_row_accumulation,
            )
        return F.embedding(rows, materialize_full(weight, name="engram.embed")).to(dtype=dtype)


@maybe_compile
def _engram_gate(
    hidden_states: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    eps: float,
    token_mask: torch.Tensor | None,
) -> torch.Tensor:
    """Inject the normalized, signed-square-root-gated memory value into the
    FP32 streams."""
    hc_mult, hidden_size = q_weight.shape
    key = key.float().unflatten(-1, (hc_mult, hidden_size))
    hidden = hidden_states.float()
    weights = q_weight.float() * k_weight.float()
    rstd = torch.rsqrt(hidden.square().mean(-1) + eps) * torch.rsqrt(key.square().mean(-1) + eps)
    dot = (hidden * weights * key).sum(-1) * rstd * hidden_size**-0.5
    gate = torch.sigmoid(torch.copysign(dot.abs().clamp_min(1e-6).sqrt(), dot))
    if token_mask is not None:
        gate = gate.masked_fill(~token_mask.unsqueeze(-1), 0)
    return (hidden + gate.unsqueeze(-1) * value.float().unsqueeze(-2)).to(hidden_states.dtype)


class DeepseekV41Engram(nn.Module):
    """Engram module of one decoder layer: a table read gated into every residual stream.

    Args:
        hidden_size (int): Model hidden size.
        hc_mult (int): Number of residual streams the module writes into.
        layer_idx (int): Decoder layer that owns the module; it must be listed in
            ``config.layer_ids``.
        config (EngramConfig): Engram configuration.
        rms_norm_eps (float): Epsilon of the two RMS rescales of the gate.
    """

    def __init__(
        self, hidden_size: int, hc_mult: int, *, layer_idx: int, config: EngramConfig, rms_norm_eps: float
    ) -> None:
        super().__init__()
        self.layer_hash_index = config.layer_ids.index(layer_idx)
        self.hidden_size = hidden_size
        self.hc_mult = hc_mult
        self.hash_heads = (config.max_ngram_size - 1) * config.n_heads
        self.eps = rms_norm_eps
        self.embed = EngramTable(
            config.num_embeddings[self.layer_hash_index],
            config.head_dim,
            initializer_range=config.initializer_range,
            fp32_row_accumulation=config.fp32_row_accumulation,
        )
        self.wkv = build_linear(self.hash_heads * config.head_dim, hidden_size * (hc_mult + 1), bias=False)
        self.q_weight = nn.Parameter(torch.empty((hc_mult, hidden_size)))
        self.k_weight = nn.Parameter(torch.empty((hc_mult, hidden_size)))

    def init_weights(self) -> None:
        """Start from unit branch-normalization weights."""
        init_params(self.q_weight, nn.init.ones_)
        init_params(self.k_weight, nn.init.ones_)

    def get_muon_split_sizes(self) -> dict[nn.Parameter, tuple[int, ...]]:
        """The row blocks Muon is to treat as separate matrices.

        ``wkv`` reads the same concatenated hash-head rows into a key for every stream and one
        value; taken whole, Muon would orthogonalize the streams' keys against one another.

        Returns:
            dict[nn.Parameter, tuple[int, ...]]: ``wkv`` with one block of ``hidden_size`` rows
            per stream key and one for the value.
        """
        return {cast(nn.Parameter, self.wkv.weight): (self.hidden_size,) * (self.hc_mult + 1)}

    def get_muon_excluded_params(self) -> tuple[nn.Parameter, ...]:
        """The parameters that take AdamW although they are stored in two
        dimensions.

        Returns:
            tuple[nn.Parameter, ...]: The table, which is a lookup like the embeddings, and the
            two gains, which scale the streams channel by channel.
        """
        return self.embed.weight, self.q_weight, self.k_weight

    def forward(
        self,
        hidden_states: torch.Tensor,
        hash_ids: torch.Tensor,
        *,
        token_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Add the gated memory residual to every stream.

        Args:
            hidden_states (torch.Tensor): Residual streams of shape ``[batch, sequence, hc_mult,
                hidden_size]``.
            hash_ids (torch.Tensor): Logical rows of this layer's table, shape ``[batch, sequence,
                hash_heads]``.
            token_mask (torch.Tensor | None): Bool tensor of shape ``[batch, sequence]``;
                ``False`` for positions that must stay unchanged.

        Returns:
            torch.Tensor: Tensor of shape ``[batch, sequence, hc_mult, hidden_size]`` in the input
            dtype. A shape that does not match the module raises ``ValueError``.
        """
        if hidden_states.ndim != 4 or hidden_states.shape[-2:] != (self.hc_mult, self.hidden_size):
            raise ValueError("Engram hidden_states must have shape [batch, sequence, hc_mult, hidden_size]")
        if hash_ids.shape != (*hidden_states.shape[:2], self.hash_heads):
            raise ValueError("Engram hash_ids must have shape [batch, sequence, hash_heads] matching hidden_states")
        embeddings = self.embed(hash_ids, dtype=hidden_states.dtype).flatten(-2)
        key, value = self.wkv(embeddings).split((self.hc_mult * self.hidden_size, self.hidden_size), dim=-1)
        # Expert parallelism replicates the parameters on its mesh; the activations stay plain.
        q_weight = materialize_full(self.q_weight, name="engram.q_weight")
        k_weight = materialize_full(self.k_weight, name="engram.k_weight")
        return _engram_gate(hidden_states, key, value, q_weight, k_weight, self.eps, token_mask)
