from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.distributed._functional_collectives import all_to_all_single, all_to_all_single_autograd, wait_tensor
from torch.distributed.device_mesh import DeviceMesh


def build_sp_causal_halos(
    shards: Sequence[torch.Tensor],
    global_cu_seqlens: torch.Tensor,
    *,
    kernel_size: int,
) -> list[torch.Tensor | None]:
    """Local differentiable multi-shard halo builder with cross-document
    zeroing."""
    pad_len = kernel_size - 1
    if len(shards) <= 1 or pad_len <= 0:
        return [None for _ in shards]
    total_tokens = sum(s.size(1) for s in shards)
    device = shards[0].device
    cu = global_cu_seqlens.to(device)
    pos = torch.arange(total_tokens, device=device)
    if cu.numel() <= 2:
        global_docs = torch.zeros(total_tokens, dtype=torch.long, device=device)
    else:
        global_docs = (pos.unsqueeze(0) >= cu[1:-1].unsqueeze(1)).sum(dim=0)

    halos: list[torch.Tensor | None] = [None]
    offset = shards[0].size(1)
    for r in range(1, len(shards)):
        prev_shard = shards[r - 1]
        cur_shard_len = shards[r].size(1)
        if offset >= total_tokens or cur_shard_len == 0:
            halos.append(None)
            offset += cur_shard_len
            continue
        if prev_shard.size(1) >= pad_len:
            raw_halo = prev_shard[:, -pad_len:, :]
            halo_docs = global_docs[offset - pad_len : offset]
        else:
            need = pad_len - prev_shard.size(1)
            raw_halo = F.pad(prev_shard, (0, 0, need, 0))
            halo_docs = F.pad(global_docs[offset - prev_shard.size(1) : offset], (need, 0), value=-1)
        first_doc_on_r = global_docs[offset]
        same_doc_mask = (halo_docs == first_doc_on_r).view(1, pad_len, 1)
        halos.append(torch.where(same_doc_mask, raw_halo, torch.zeros_like(raw_halo)))
        offset += cur_shard_len
    return halos


def causal_halo_exchange(
    x_local: torch.Tensor,
    global_cu_seqlens: torch.Tensor,
    *,
    kernel_size: int,
    sp_mesh: DeviceMesh,
    shard_start: int,
) -> torch.Tensor | None:
    """Distributed differentiable P2P halo exchange across `sp_mesh` using
    `all_to_all_single_autograd`.

    Rank `r` sends its last `K-1` tokens to rank `r+1` and receives from rank `r-1`; `shard_start`
    is the global token index of `x_local[:, 0, :]`. Cross-document halo tokens are zeroed.
    Returns a `[1, K-1, C]` halo tensor on every rank (all zeros on rank 0 so collective backward stays symmetric).
    """
    pad_len = kernel_size - 1
    group = sp_mesh.get_group()
    world_size = sp_mesh.size()
    if world_size <= 1 or pad_len <= 0:
        return None
    if x_local.size(1) < pad_len:
        raise ValueError(f"causal_halo_exchange requires S_local >= K-1 ({pad_len}), got {x_local.size(1)}")

    rank = dist.get_rank(group)
    send_to = (rank + 1) % world_size
    recv_from = (rank - 1 + world_size) % world_size

    send_halo = x_local[:, -pad_len:, :].squeeze(0).contiguous()  # [pad_len, C]
    in_splits = [0] * world_size
    out_splits = [0] * world_size
    in_splits[send_to] = pad_len
    out_splits[recv_from] = pad_len
    if torch.is_grad_enabled():
        recv_halo = all_to_all_single_autograd(
            send_halo,
            group=group,
            input_split_sizes=in_splits,
            output_split_sizes=out_splits,
        )
    else:
        # no_grad/inference_mode strips the Autograd dispatch key; use the non-autograd collective
        recv_halo = wait_tensor(
            all_to_all_single(
                send_halo,
                group=group,
                input_split_sizes=in_splits,
                output_split_sizes=out_splits,
            )
        )
    recv_halo = recv_halo.unsqueeze(0)

    cu = global_cu_seqlens.to(x_local.device)
    positions = torch.arange(shard_start - pad_len, shard_start, device=x_local.device)
    halo_docs = torch.searchsorted(cu, positions, right=True) - 1
    first_pos = torch.tensor([shard_start], device=x_local.device, dtype=cu.dtype)
    first_doc = torch.searchsorted(cu, first_pos, right=True) - 1
    same_doc = (halo_docs == first_doc).view(1, pad_len, 1)
    return torch.where(same_doc, recv_halo.to(x_local.dtype), torch.zeros_like(recv_halo))
