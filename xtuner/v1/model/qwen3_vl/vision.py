import os
from functools import partial
from math import ceil
from pathlib import Path
from typing import Callable, cast

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from packaging.version import Version
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.fsdp import CPUOffloadPolicy, FSDPModule, MixedPrecisionPolicy
from tqdm import tqdm
from typing_extensions import override

from xtuner.v1.config import FSDPConfig
from xtuner.v1.data_proto.utils import pad_to_max_length, split_for_sequence_parallel
from xtuner.v1.model_core import (
    BaseModel,
    CompileResolver,
    TorchCompileOption,
    apply_activation_checkpointing,
)
from xtuner.v1.model_hf import bind_hf_checkpoint_io
from xtuner.v1.module_core.decoder_layer.contract import AttentionOutput
from xtuner.v1.ops import (
    AttnBackendName,
    AttnOp,
    AttnOpOutputs,
    get_act_fn,
    resolve_attn_op,
    ulysses_all_to_all,
    use_hf_oracle,
)
from xtuner.v1.utils import XTUNER_DETERMINISTIC, get_device, get_torch_device_module, init_params
from xtuner.v1.utils.activation_offload import async_save_on_cpu
from xtuner.v1.utils.dist_utils import get_device_mesh

from .config import Qwen3VLVisionConfig


DEVICE = get_device()
DEVICE_MODULE = get_torch_device_module()


def init_world_mesh():
    device = DEVICE
    world_size = dist.get_world_size()

    # TODO: Support hsdp_sharding_size
    fsdp_mesh = get_device_mesh(device, (world_size,))
    return fsdp_mesh


def repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    """Repeat KV heads ``n_rep`` times along the head dimension."""
    batch, num_key_value_heads, slen, head_dim = hidden_states.shape
    if n_rep == 1:
        return hidden_states
    hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_key_value_heads, n_rep, slen, head_dim)
    return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)


class Qwen3VLVisionMLP(nn.Module):
    def __init__(self, config: Qwen3VLVisionConfig):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.intermediate_size = config.intermediate_size
        self.linear_fc1 = nn.Linear(self.hidden_size, self.intermediate_size, bias=True)
        self.linear_fc2 = nn.Linear(self.intermediate_size, self.hidden_size, bias=True)
        self.act_fn = get_act_fn(config.hidden_act)

    def forward(self, hidden_state):
        return self.linear_fc2(self.act_fn(self.linear_fc1(hidden_state)))


class Qwen3VLVisionPatchEmbed(nn.Module):
    def __init__(self, config: Qwen3VLVisionConfig) -> None:
        super().__init__()
        self.patch_size = config.patch_size
        self.temporal_patch_size = config.temporal_patch_size
        self.in_channels = config.in_channels
        self.embed_dim = config.hidden_size

        kernel_size = (self.temporal_patch_size, self.patch_size, self.patch_size)
        self.proj = nn.Conv3d(self.in_channels, self.embed_dim, kernel_size=kernel_size, stride=kernel_size, bias=True)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        target_dtype = self.proj.weight.dtype
        hidden_states = hidden_states.to(dtype=target_dtype)
        if self.proj.weight.is_cuda and not use_hf_oracle():
            # Conv3d with kernel_size == stride == spatial dims is a single per-patch linear projection.
            # PyTorch's CUDA slow_conv3d fallback emits N * embed_dim 2-byte DtoD memcpys for bias,
            # stalling multi-image packs for tens of seconds; F.linear runs one cuBLAS GEMM instead.
            patch_dim = self.in_channels * self.temporal_patch_size * self.patch_size * self.patch_size
            return F.linear(
                hidden_states.reshape(-1, patch_dim),
                self.proj.weight.reshape(self.embed_dim, patch_dim),
                self.proj.bias,
            )
        hidden_states = hidden_states.view(
            -1, self.in_channels, self.temporal_patch_size, self.patch_size, self.patch_size
        )
        return self.proj(hidden_states).view(-1, self.embed_dim)


class Qwen3VLVisionRotaryEmbedding(nn.Module):
    inv_freq: torch.Tensor

    def __init__(self, dim: int, theta: float = 10000.0) -> None:
        super().__init__()
        # Mirror HF's Qwen3_5VisionRotaryEmbedding: keep `dim` and `theta` so the buffer can be
        # rebuilt after a meta-build → `to_empty` round-trip (the init-computed `inv_freq` would
        # otherwise be left garbage). See `DeterministicDDPTestCase.materialize_submodule`.
        self.dim = dim
        self.theta = theta
        inv_freq = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.float) / dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, seqlen: int) -> torch.Tensor:
        # Keep RoPE angles in fp32 when model.to(bfloat16) casts the nonpersistent buffer.
        seq = torch.arange(seqlen, device=self.inv_freq.device, dtype=torch.float32)
        freqs = torch.outer(seq, self.inv_freq.float()).to(self.inv_freq.device)
        return freqs


def rotate_half(x):
    """Rotates half the hidden dims of the input."""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb_vision(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    orig_q_dtype = q.dtype
    orig_k_dtype = k.dtype
    q, k = q.float(), k.float()
    cos, sin = cos.unsqueeze(-2).float(), sin.unsqueeze(-2).float()
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    q_embed = q_embed.to(orig_q_dtype)
    k_embed = k_embed.to(orig_k_dtype)
    return q_embed, k_embed


_LEGACY_ATTN_BACKEND_MAP: dict[str, AttnBackendName] = {
    "flash_attention": "auto",
    "flex_attention": "flex",
    "eager_attention": "torch",
}


class Qwen3VLVisionAttention(nn.Module):
    def __init__(self, config: Qwen3VLVisionConfig) -> None:
        super().__init__()
        self.dim = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.head_dim = self.dim // self.num_heads
        self.num_key_value_groups = 1  # needed for eager attention
        self.qkv = nn.Linear(self.dim, self.dim * 3, bias=True)
        self.proj = nn.Linear(self.dim, self.dim)
        self.scale = self.head_dim**-0.5
        self.config = config
        self.attention_dropout = 0.0
        # 构造期预热并缓存生产注意力算子（忽略瞬时 XTUNER_HF_IMPL），前向再实时决定是否切 oracle_op()
        mapped_backend = _LEGACY_ATTN_BACKEND_MAP[config.attn_impl]
        self.attn_op: AttnOp = resolve_attn_op(mapped_backend, respect_hf_oracle=False)
        self.attn_impl_func: Callable[..., AttnOpOutputs] = self.attn_op  # type: ignore[assignment]

    def get_muon_split_sizes(self) -> dict[nn.Parameter, tuple[int, ...]]:
        """Return the logical Q, K, and V row blocks for MuonSplit."""
        return {cast(nn.Parameter, self.qkv.weight): (self.dim, self.dim, self.dim)}

    def forward(
        self,
        hidden_states: torch.Tensor,
        cu_seqlens: torch.Tensor,
        max_seqlen: int,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        sequence_parallel_mesh: DeviceMesh | None = None,
    ) -> AttentionOutput:
        seq_length = hidden_states.shape[0]  # s, d
        query_states, key_states, value_states = (
            self.qkv(hidden_states).reshape(seq_length, 3, self.num_heads, -1).permute(1, 0, 2, 3).unbind(0)
        )
        cos, sin = position_embeddings
        query_states, key_states = apply_rotary_pos_emb_vision(query_states, key_states, cos, sin)

        query_states = query_states.transpose(0, 1).unsqueeze(0)
        key_states = key_states.transpose(0, 1).unsqueeze(0)
        value_states = value_states.transpose(0, 1).unsqueeze(0)

        if sequence_parallel_mesh and sequence_parallel_mesh.size() > 1:
            sp_size = sequence_parallel_mesh.size()
            num_kv_heads = key_states.size(1)
            if sp_size > num_kv_heads:
                assert sp_size % num_kv_heads == 0
                key_states = repeat_kv(key_states, sp_size // num_kv_heads)
                value_states = repeat_kv(value_states, sp_size // num_kv_heads)

            query_states = ulysses_all_to_all(
                query_states,
                scatter_dim=1,
                gather_dim=2,
                mesh=sequence_parallel_mesh,
            )
            key_states = ulysses_all_to_all(
                key_states,
                scatter_dim=1,
                gather_dim=2,
                mesh=sequence_parallel_mesh,
            )
            value_states = ulysses_all_to_all(
                value_states,
                scatter_dim=1,
                gather_dim=2,
                mesh=sequence_parallel_mesh,
            )

        active_attn = self.attn_op.oracle_op() if use_hf_oracle() else self.attn_op
        attn_op_outputs = active_attn(
            query_states,  # [b, n_head, seq, head_dim]
            key_states,
            value_states,
            cu_seqlens_q=cu_seqlens,
            cu_seqlens_k=cu_seqlens,
            max_seqlen_q=max_seqlen,
            max_seqlen_k=max_seqlen,
            dropout_p=0.0 if not self.training else self.attention_dropout,
            softmax_scale=self.scale,
            causal=False,
            deterministic=XTUNER_DETERMINISTIC,
        )  # [b, seq, n_head, head_dim]

        raw_output = attn_op_outputs["raw_output"]
        if sequence_parallel_mesh and sequence_parallel_mesh.size() > 1:
            raw_output = ulysses_all_to_all(
                raw_output,
                scatter_dim=1,
                gather_dim=2,
                mesh=sequence_parallel_mesh,
            )

        raw_output = raw_output[0].reshape(seq_length, -1).contiguous()  # s, d
        projected_output = self.proj(raw_output)
        return AttentionOutput(
            projected_output=projected_output,
            raw_output=attn_op_outputs["raw_output"],
            softmax_lse=attn_op_outputs.get("softmax_lse"),
            attn_logits=attn_op_outputs.get("attn_logits"),
        )


class Qwen3VLVisionLayer(nn.Module):
    def __init__(self, config: Qwen3VLVisionConfig) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(config.hidden_size, eps=1e-6)
        self.norm2 = nn.LayerNorm(config.hidden_size, eps=1e-6)
        self.attn = Qwen3VLVisionAttention(config=config)
        self.mlp = Qwen3VLVisionMLP(config=config)

    def forward(
        self,
        hidden_states: torch.Tensor,
        cu_seqlens: torch.Tensor,
        max_seqlen: int,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        sequence_parallel_mesh: DeviceMesh | None = None,
    ) -> torch.Tensor:
        hidden_states = (
            hidden_states
            + self.attn(
                self.norm1(hidden_states),
                cu_seqlens=cu_seqlens,
                max_seqlen=max_seqlen,
                position_embeddings=position_embeddings,
                sequence_parallel_mesh=sequence_parallel_mesh,
            ).projected_output
        )
        hidden_states = hidden_states + self.mlp(self.norm2(hidden_states))
        return hidden_states


class Qwen3VLVisionModel(BaseModel):
    config: Qwen3VLVisionConfig

    def __init__(self, config: Qwen3VLVisionConfig) -> None:
        super().__init__(config)
        self.spatial_merge_size = config.spatial_merge_size
        self.patch_size = config.patch_size
        self.spatial_merge_unit = self.spatial_merge_size * self.spatial_merge_size

        self.patch_embed = Qwen3VLVisionPatchEmbed(config=config)

        self.pos_embed = nn.Embedding(config.num_position_embeddings, config.hidden_size)
        self.num_grid_per_side = int(config.num_position_embeddings**0.5)

        self.rotary_pos_emb = self.build_rotary_embedding(config)

        self.blocks = nn.ModuleList([Qwen3VLVisionLayer(config) for _ in range(config.depth)])
        self.offload_stream = torch.cuda.Stream()

        self.deepstack_visual_indexes = config.deepstack_visual_indexes

        self._hf_prefix = "model.visual."
        bind_hf_checkpoint_io(self)
        self._init_load_spec()

    @property
    @override
    def default_compile_cfg(self) -> dict[str, TorchCompileOption]:
        if Version(torch.__version__) < Version("2.9.1"):
            return {}
        return CompileResolver.normalize_compile_cfg({Qwen3VLVisionLayer.forward: TorchCompileOption(fullgraph=True)})

    def build_rotary_embedding(self, config: Qwen3VLVisionConfig) -> Qwen3VLVisionRotaryEmbedding:
        # 视觉 RoPE 直接本地构造，避免 module.rope 反向依赖 model 包
        with torch.device("cpu"):
            return Qwen3VLVisionRotaryEmbedding(config.hidden_size // config.num_attention_heads // 2)

    @torch.no_grad()
    def init_weights(self):
        # If the model is trained from scratch, this will be triggered. It has not been strictly tested.
        initialized_params: set[str] = set()

        init_params(
            self.patch_embed.proj.weight, partial(torch.nn.init.normal_, mean=0.0, std=self.config.initializer_range)
        )
        initialized_params.add("patch_embed.proj.weight")
        if self.patch_embed.proj.bias is not None:
            init_params(self.patch_embed.proj.bias, torch.nn.init.zeros_)
            initialized_params.add("patch_embed.proj.bias")

        init_params(self.pos_embed.weight, partial(torch.nn.init.normal_, mean=0.0, std=self.config.initializer_range))
        initialized_params.add("pos_embed.weight")

        for layer_idx, layer in enumerate(self.blocks):
            for name, module in layer.named_modules():
                name = self._clean_param_name(name)
                if isinstance(module, nn.Linear):
                    init_params(
                        module.weight, partial(torch.nn.init.normal_, mean=0.0, std=self.config.initializer_range)
                    )
                    initialized_params.add(f"blocks.{layer_idx}.{name}.weight")
                    if module.bias is not None:
                        init_params(module.bias, torch.nn.init.zeros_)
                        initialized_params.add(f"blocks.{layer_idx}.{name}.bias")

                elif isinstance(module, nn.LayerNorm):
                    init_params(module.weight, torch.nn.init.ones_)
                    init_params(module.bias, torch.nn.init.zeros_)
                    initialized_params.add(f"blocks.{layer_idx}.{name}.weight")
                    initialized_params.add(f"blocks.{layer_idx}.{name}.bias")

        expected_param_name = {self._clean_param_name(name) for name, _ in self.named_parameters()}
        if missing := expected_param_name - initialized_params:
            raise RuntimeError(f"{missing} is not initialized")

    def _model_hf_keys(self, key: str) -> list[str]:
        return [self._hf_prefix + key]

    @override
    def from_hf(
        self,
        hf_path: str | Path,
        strict: bool = True,
        *,
        load_device: torch.device | str | None = None,
    ) -> tuple:
        loaded_keys, unloaded_keys, missing_keys = super().from_hf(hf_path, strict, load_device=load_device)
        # If model is built on meta device, we need to rebuild rotary embedding since from_hf will not
        # load the `inv_freq` of RotaryEmbedding which is a inpersisitent buffer.
        return loaded_keys, unloaded_keys, missing_keys

    @override
    def fully_shard(
        self,
        fsdp_config: FSDPConfig,
        *,
        materialize_device: torch.device | str | None = None,
    ):
        self.fsdp_config = fsdp_config

        mp_policy = MixedPrecisionPolicy(
            param_dtype=fsdp_config.param_dtype, reduce_dtype=fsdp_config.reduce_dtype, cast_forward_inputs=False
        )
        self.precision.set_default_mp_policy(mp_policy)

        # NOTE: 在 cpu_offload 模式下，mesh 应该是 cuda 的，在 meta fully_shard 后在调用 .to_empty(device=cpu)
        self.fsdp_mesh = init_world_mesh()
        assert self.fsdp_mesh is not None

        if fsdp_config.requires_grad:
            for module in self.modules():
                for p_name, param in module.named_parameters(recurse=False):
                    if param.requires_grad:
                        param_fp32 = torch.nn.Parameter(param.to(dtype=torch.float32))
                        setattr(module, p_name, param_fp32)
        else:
            for param in self.parameters():
                param.requires_grad = False

        checkpoint_preserve_rng_state = fsdp_config.checkpoint_preserve_rng_state
        num_recompute_layers = int(len(self.blocks) * fsdp_config.vision_recompute_ratio)
        for layer_idx in tqdm(list(range(len(self.blocks))), desc="[Vision Fully Shard]"):
            layer = self.blocks[layer_idx]

            if layer_idx < num_recompute_layers:
                layer = apply_activation_checkpointing(
                    layer,
                    preserve_rng_state=checkpoint_preserve_rng_state,
                )
                if self.compile_cfg:
                    # The PyTree checkpoint adapter is an intentional graph break; model compute
                    # inside it keeps the independently configured full-graph compilation.
                    compiled_forward = torch.compile(type(layer).forward, fullgraph=False)
                    layer.forward = compiled_forward.__get__(layer, type(layer))

            self.blocks[layer_idx] = layer

            if self.config.fully_shard:
                self._fsdp.shard_module(
                    mesh=self.fsdp_mesh,
                    reshard_after_forward=True,
                    offload_policy=CPUOffloadPolicy() if fsdp_config.cpu_offload else None,
                    module=layer,
                )

        if self.config.fully_shard:
            for layer_cur, layer_next in zip(self.blocks[:-1], self.blocks[1:]):
                cast(FSDPModule, layer_cur).set_modules_to_forward_prefetch([cast(FSDPModule, layer_next)])

            self._fsdp.shard_module(
                mesh=self.fsdp_mesh,
                reshard_after_forward=True,
                offload_policy=CPUOffloadPolicy() if fsdp_config.cpu_offload else None,
            )
        return self

    # copy from https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/models/qwen3_vl.py#L474
    def fast_pos_embed_interpolate(self, grid_thw: torch.Tensor) -> torch.Tensor:
        num_grid_per_side = self.num_grid_per_side
        m_size = self.spatial_merge_size
        hidden_dim = self.pos_embed.embedding_dim
        device = self.pos_embed.weight.device

        # 网格在 CPU 时零拷贝转为纯 Python 整数三元组，消除逐图多次隐式 .item() 同步。
        grid_cpu = grid_thw if grid_thw.device.type == "cpu" else grid_thw.detach().cpu()
        outputs = []
        for t, h, w in grid_cpu.tolist():
            t, h, w = int(t), int(h), int(w)
            h_idxs = torch.linspace(0, num_grid_per_side - 1, h, dtype=torch.float32, device=device)
            w_idxs = torch.linspace(0, num_grid_per_side - 1, w, dtype=torch.float32, device=device)

            h_floor = h_idxs.to(torch.long)
            w_floor = w_idxs.to(torch.long)
            h_ceil = torch.clamp(h_floor + 1, max=num_grid_per_side - 1)
            w_ceil = torch.clamp(w_floor + 1, max=num_grid_per_side - 1)

            dh = h_idxs - h_floor
            dw = w_idxs - w_floor

            # Create meshgrid view for all h, w vars
            dh_grid, dw_grid = torch.meshgrid(dh, dw, indexing="ij")
            h_floor_grid, w_floor_grid = torch.meshgrid(h_floor, w_floor, indexing="ij")
            h_ceil_grid, w_ceil_grid = torch.meshgrid(h_ceil, w_ceil, indexing="ij")

            # original computation of weights
            # w00 = (1 - dh_grid) * (1 - dw_grid)
            # w01 = (1 - dh_grid) * dw_grid
            # w10 = dh_grid * (1 - dw_grid)
            # w11 = dh_grid * dw_grid
            # we reuse w11 here to avoid duplicate
            # dh_grid * dw_grid computation
            w11 = dh_grid * dw_grid
            w10 = dh_grid - w11
            w01 = dw_grid - w11
            w00 = 1 - dh_grid - w01

            h_grid = torch.stack([h_floor_grid, h_floor_grid, h_ceil_grid, h_ceil_grid])
            w_grid = torch.stack([w_floor_grid, w_ceil_grid, w_floor_grid, w_ceil_grid])
            h_grid_idx = h_grid * num_grid_per_side

            indices = (h_grid_idx + w_grid).reshape(4, -1)
            weights = torch.stack([w00, w01, w10, w11], dim=0).reshape(4, -1, 1)
            weights = weights.to(dtype=self.pos_embed.weight.dtype, device=device)

            embeds = self.pos_embed(indices)
            embeds *= weights
            combined = embeds.sum(dim=0)

            combined = combined.reshape(h // m_size, m_size, w // m_size, m_size, hidden_dim)
            combined = combined.permute(0, 2, 1, 3, 4).reshape(1, -1, hidden_dim)
            repeated = combined.expand(t, -1, -1).reshape(-1, hidden_dim)
            outputs.append(repeated)

        return torch.cat(outputs, dim=0)

    def rot_pos_emb(self, grid_thw: torch.Tensor) -> torch.Tensor:
        merge_size = self.spatial_merge_size
        grid_cpu = grid_thw if grid_thw.device.type == "cpu" else grid_thw.detach().cpu()
        grid_rows = [(int(t), int(h), int(w)) for t, h, w in grid_cpu.tolist()]

        max_hw = max((max(h, w) for _, h, w in grid_rows), default=0)
        freq_table = self.rotary_pos_emb(max_hw)  # (max_hw, dim // 2)
        device = freq_table.device

        total_tokens = sum(t * h * w for t, h, w in grid_rows)
        pos_ids = torch.empty((total_tokens, 2), dtype=torch.long, device=device)

        offset = 0
        for num_frames, height, width in grid_rows:
            merged_h, merged_w = height // merge_size, width // merge_size

            block_rows = torch.arange(merged_h, device=device)  # block row indices
            block_cols = torch.arange(merged_w, device=device)  # block col indices
            intra_row = torch.arange(merge_size, device=device)  # intra-block row offsets
            intra_col = torch.arange(merge_size, device=device)  # intra-block col offsets

            # Compute full-resolution positions
            row_idx = block_rows[:, None, None, None] * merge_size + intra_row[None, None, :, None]
            col_idx = block_cols[None, :, None, None] * merge_size + intra_col[None, None, None, :]

            row_idx = row_idx.expand(merged_h, merged_w, merge_size, merge_size).reshape(-1)
            col_idx = col_idx.expand(merged_h, merged_w, merge_size, merge_size).reshape(-1)

            coords = torch.stack((row_idx, col_idx), dim=-1)

            if num_frames > 1:
                coords = coords.repeat(num_frames, 1)

            num_tokens = coords.shape[0]
            pos_ids[offset : offset + num_tokens] = coords
            offset += num_tokens

        embeddings = freq_table[pos_ids]  # lookup rotary embeddings
        embeddings = embeddings.flatten(1)
        return embeddings

    def forward(
        self, hidden_states: torch.Tensor, grid_thw: torch.Tensor, sequence_parallel_mesh: DeviceMesh | None = None
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        # 网格元数据统一保留在 CPU（CPU 时零拷贝），避免 CUDA FA 收到 CPU cu_seqlens 或触发 max_seqlen.item() 同步。
        grid_thw_cpu = grid_thw if grid_thw.device.type == "cpu" else grid_thw.detach().cpu()
        if sequence_parallel_mesh and sequence_parallel_mesh.size() > 1:
            # To ensure that the sequence length after sp split is divisible by 4,
            # we require that the sequence length before sp split is also divisible by 4.
            assert hidden_states.size(0) % 4 == 0, (
                f"pixel_values seqlen {hidden_states.size(0)} must be divisible by 4. Please check dataset setting."
            )
            div_num = sequence_parallel_mesh.size() * 4
            if hidden_states.size(0) % div_num != 0:
                pad_num = div_num - (hidden_states.size(0) % div_num)
                assert pad_num % 2 == 0, f"pad_num {pad_num} must be divisible by 2."
                pad_grid_thw = torch.tensor([[1, 2, pad_num // 2]], device="cpu", dtype=grid_thw_cpu.dtype)
                grid_thw_cpu = torch.cat((grid_thw_cpu, pad_grid_thw), dim=0)  # b, 3
            split_size = ceil(hidden_states.shape[0] / div_num) * div_num // sequence_parallel_mesh.size()
            total_pixels = sum(int(t) * int(h) * int(w) for t, h, w in grid_thw_cpu.tolist())
            assert split_size * sequence_parallel_mesh.size() == total_pixels, (
                f"total_pixels {total_pixels} must be equal to hidden_states seqlen {hidden_states.size(0)}. "
            )

            hidden_states = split_for_sequence_parallel(
                hidden_states,
                dim=0,
                sp_mesh=sequence_parallel_mesh,
                split_size=split_size,
            )
            hidden_states = hidden_states.to(self.patch_embed.proj.weight.device)
            hidden_states = pad_to_max_length(hidden_states, 0, split_size, 0)
        else:
            hidden_states = hidden_states.to(self.patch_embed.proj.weight.device)
        hidden_states = hidden_states.to(self.patch_embed.proj.weight.dtype)

        pos_embeds = self.fast_pos_embed_interpolate(grid_thw_cpu)
        rotary_pos_emb = self.rot_pos_emb(grid_thw_cpu)
        seqlens_list = [int(h) * int(w) for t, h, w in grid_thw_cpu.tolist() for _ in range(int(t))]
        cu_seqlens_cpu = torch.tensor([0, *seqlens_list], dtype=torch.int32, device="cpu").cumsum(
            dim=0,
            dtype=torch.int32,
        )
        max_seqlen = max(seqlens_list, default=0)
        cu_seqlens = cu_seqlens_cpu.to(hidden_states.device)

        if sequence_parallel_mesh and sequence_parallel_mesh.size() > 1:
            div_num = sequence_parallel_mesh.size() * 4
            assert pos_embeds.size(0) % div_num == 0, (
                f"pos_embeds seqlen {pos_embeds.size(0)} must be divisible by {div_num}."
            )
            assert rotary_pos_emb.size(0) % div_num == 0, (
                f"rotary_pos_emb seqlen {rotary_pos_emb.size(0)} must be divisible by {div_num}."
            )
            pos_embeds = split_for_sequence_parallel(pos_embeds, dim=0, sp_mesh=sequence_parallel_mesh)
            rotary_pos_emb = split_for_sequence_parallel(rotary_pos_emb, dim=0, sp_mesh=sequence_parallel_mesh)

        hidden_states = self.patch_embed(hidden_states)
        hidden_states = hidden_states + pos_embeds

        seq_len, _ = hidden_states.size()
        hidden_states = hidden_states.reshape(seq_len, -1)
        rotary_pos_emb = rotary_pos_emb.reshape(seq_len, -1)
        emb = torch.cat((rotary_pos_emb, rotary_pos_emb), dim=-1).to(hidden_states.device)
        position_embeddings = (emb.cos(), emb.sin())

        deepstack_feature_lists = []
        for layer_num, blk in enumerate(self.blocks):
            if int(os.getenv("VL_XTUNER_ACTIVATION_OFFLOAD", "0")) == 1:
                with async_save_on_cpu(
                    h2d_stream=self.offload_stream,
                    d2h_stream=self.offload_stream,
                    block_idx=int(layer_num),
                    group="vision",
                    custom_check_fn=lambda x: x.data_ptr() == hidden_states.data_ptr(),
                ):
                    hidden_states = blk(
                        hidden_states,
                        cu_seqlens,
                        max_seqlen,
                        position_embeddings,
                        sequence_parallel_mesh,
                    )
            else:
                hidden_states = blk(
                    hidden_states,
                    cu_seqlens,
                    max_seqlen,
                    position_embeddings,
                    sequence_parallel_mesh,
                )
            if layer_num in self.deepstack_visual_indexes:
                deepstack_feature = hidden_states
                deepstack_feature_lists.append(deepstack_feature)

        return hidden_states, deepstack_feature_lists
