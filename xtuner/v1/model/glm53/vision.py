# Copyright (c) OpenMMLab. All rights reserved.
"""GLM-5.3-Flash vision tower, see doc/xtuner_glm5p3flash_design.md F2 §4/§5.

``vision_tower`` (this file) covers HF `Glm5NextVisionModel` minus its `downsample`/`merger`,
which XTuner assigns to ``Glm53Projector`` instead (§5.2 module boundary; the HF checkpoint key
mapping in §6.1 confirms this is a deliberate XTuner-side split, not an HF module boundary).
"""

import os
from typing import Any, Callable, cast

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.fsdp import CPUOffloadPolicy, MixedPrecisionPolicy
from typing_extensions import override

from xtuner.v1.config import FSDPConfig
from xtuner.v1.data_proto.utils import pad_to_max_length, split_for_sequence_parallel
from xtuner.v1.model_core import BaseModel, CompileResolver, TorchCompileOption, apply_activation_checkpointing
from xtuner.v1.model_hf import bind_hf_checkpoint_io
from xtuner.v1.module_core.decoder_layer.contract import AttentionOutput
from xtuner.v1.ops import AttnBackendName, AttnOp, AttnOpOutputs, resolve_attn_op, use_hf_oracle
from xtuner.v1.ops.act_fn import get_act_fn
from xtuner.v1.ops_core.comm.all_to_all import ulysses_all_to_all
from xtuner.v1.utils import XTUNER_DETERMINISTIC, get_device, get_torch_device_module
from xtuner.v1.utils.dist_utils import get_device_mesh
from xtuner.v1.utils.init_weight import default_init_weights

from .config import Glm53VisionConfig


DEVICE = get_device()
DEVICE_MODULE = get_torch_device_module()


def _vision_embed_before_sp() -> bool:
    # Default 0: shard-then-embed. Set XTUNER_GLM53_VISION_EMBED_BEFORE_SP=1 for parity.
    return os.getenv("XTUNER_GLM53_VISION_EMBED_BEFORE_SP", "0") == "1"


# The block forward is the whole ViT layer (norm -> attn -> norm -> clamped-SwiGLU MLP); compiling
# it is what fuses the clamp/activation elementwise chain. `fullgraph=False`: the attention
# dispatches into a kernel (flash/eager) that dynamo cannot trace through, and under SP the block
# also contains all-to-all collectives.
def init_world_mesh() -> DeviceMesh:
    world_size = dist.get_world_size()
    return get_device_mesh(DEVICE, (world_size,))


def _get_vision_position_ids(grid_thw: torch.Tensor, spatial_merge_size: int) -> torch.Tensor:
    """Merge-block-major (h, w) position ids per patch; video rows repeat over
    `t` (§2.2/§4).

    Native port of `transformers.vision_utils.get_vision_position_ids(include_temporal=False)` --
    kept in-tree per the "native implementation, not an HF training-time dependency" principle
    (design doc §3.2), verified against that function bitwise in tests/model/test_glm53_vision.py.
    """
    device = grid_thw.device
    position_ids = []
    for t, h, w in grid_thw.tolist():
        hpos_ids, wpos_ids = torch.meshgrid(
            torch.arange(h, device=device), torch.arange(w, device=device), indexing="ij"
        )
        block_shape = (h // spatial_merge_size, spatial_merge_size, w // spatial_merge_size, spatial_merge_size)
        hpos_ids = hpos_ids.reshape(block_shape).transpose(1, 2).flatten()
        wpos_ids = wpos_ids.reshape(block_shape).transpose(1, 2).flatten()
        position_ids.append(torch.stack([hpos_ids, wpos_ids], dim=-1).repeat(t, 1))
    return torch.cat(position_ids, dim=0)


def _get_vision_seqlens(grid_thw_cpu: torch.Tensor, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-tubelet attention boundaries (`merge_temporal=False`, §2.2/§4).

    Returns `(cu_seqlens, max_seqlen)` with `cu_seqlens` on `device` and
    `max_seqlen` as a 0-d CPU int32 tensor (matching `SequenceContext.max_length_q`
    so FA2/FA3 `max_seqlen_{q,k}.item()` avoids per-layer GPU->CPU syncs).
    """
    seqlens = torch.repeat_interleave(grid_thw_cpu[:, 1] * grid_thw_cpu[:, 2], grid_thw_cpu[:, 0])
    max_seqlen = seqlens.max().to(torch.int32)
    cu_seqlens = F.pad(seqlens.cumsum(dim=0, dtype=torch.int32), (1, 0), value=0).to(device)
    return cu_seqlens, max_seqlen


class Glm53VisionRotaryEmbedding(nn.Module):
    """Axial 2D RoPE, no time axis: `[h, w, h, w]` frequency layout covering
    the whole head dim.

    Native port of `Glm5NextVisionRotaryEmbedding` (direct outer product per position, no
    embedding-table lookup -- GLM doesn't use qwen3_vl's freq-table + gather trick).
    """

    inv_freq: torch.Tensor

    def __init__(self, head_dim: int, theta: float = 10000.0) -> None:
        super().__init__()
        self.head_dim = head_dim
        self.theta = theta
        spatial_dim = head_dim // 2
        # Keep this non-persistent buffer real even when parameters are built on meta.
        # HF loading cannot restore it after to_empty(), since it is absent from the checkpoint.
        inv_freq = 1.0 / (theta ** (torch.arange(0, spatial_dim, 2, dtype=torch.float32, device="cpu") / spatial_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, position_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # position_ids: (N, 2), row = (h, w) index of that patch.
        freqs = position_ids[..., None].float() * self.inv_freq.float()  # (N, 2, spatial_dim // 2)
        cos, sin = self._recompose(freqs.cos()), self._recompose(freqs.sin())
        return cos, sin

    @staticmethod
    def _recompose(freq: torch.Tensor) -> torch.Tensor:
        freq_h, freq_w = freq[:, 0], freq[:, 1]
        freq_hw = torch.cat([freq_h, freq_w], dim=-1)
        return torch.cat([freq_hw, freq_hw], dim=-1)


class Glm53VisionRMSNorm(nn.Module):
    """Match HF/Automodel ``Glm5NextRMSNorm``: fp32 stats, cast, then affine.

    The shared XTuner RMSNorm multiplies the weight before the dtype cast (``(x * rstd * weight).to(dtype)``). That
    matches in fp32 and diverges in bf16.
    """

    def __init__(self, hidden_size: int, eps: float) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.float()
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        return self.weight * hidden_states.to(input_dtype)


def _shard_patches_for_sequence_parallel(
    hidden_states: torch.Tensor,
    grid_thw: torch.Tensor,
    spatial_merge_size: int,
    sequence_parallel_mesh: DeviceMesh,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Split a patch sequence across SP ranks on a merge-aligned boundary.

    Two constraints drive the layout (design doc F2 §9.3/§9.6):

    - **merge alignment.** The projector consumes patches in consecutive groups of
      ``spatial_merge_size ** 2`` (``downsample`` reshapes to ``[-1, m, m, C]``), so a shard
      boundary inside such a group would merge patches belonging to two different ranks. Every
      shard therefore holds a whole number of merge blocks, which is also what lets each rank run
      the projector on its own shard before the features are gathered.
    - **equal shard length.** Ulysses all-to-all inside the attention requires every rank to carry
      the same number of patches, so the global sequence is padded up to a multiple of
      ``sp_size * merge_unit``. The padding is declared as an extra ``grid_thw`` row rather than
      appended silently, which keeps it a separate ``cu_seqlens`` segment: padding patches can
      never attend to, or be attended by, a real image.

    Default order shards **raw** patches (lower memory). With
    ``XTUNER_GLM53_VISION_EMBED_BEFORE_SP=1`` call this **after** ``patch_embed`` so every rank
    runs the same full-sequence BF16 Conv3D as no-SP / AutoModel (parity; higher activation).

    Args:
        hidden_states (torch.Tensor): Raw patches ``[num_patches, patch_dim]`` by default, or
            embedded patches ``[num_patches, hidden_size]`` when embed-before-SP is enabled.
        grid_thw (torch.Tensor): Per-image ``[t, h, w]`` rows, already expanded for video.
        spatial_merge_size (int): Projector merge size ``m``; a merge block is ``m ** 2`` patches.
        sequence_parallel_mesh (DeviceMesh): The sequence-parallel mesh.

    Returns:
        tuple[torch.Tensor, torch.Tensor, int]: This rank's patches (padded to the common shard
        length), the ``grid_thw`` extended with the padding row, and that shard length.
    """
    sp_size = sequence_parallel_mesh.size()
    merge_unit = spatial_merge_size**2
    num_patches = hidden_states.shape[0]
    if num_patches % merge_unit != 0:
        raise ValueError(
            f"GLM-5.3-Flash vision SP needs a merge-aligned patch count: {num_patches} is not a "
            f"multiple of spatial_merge_size ** 2 ({merge_unit}). Every grid_thw row must have "
            "even h and w, which the HF image processor guarantees."
        )

    div_num = sp_size * merge_unit
    if num_patches % div_num != 0:
        pad_num = div_num - num_patches % div_num
        # `pad_num` is a multiple of `merge_unit`, so `[1, m, pad_num // m]` is a well-formed grid
        # row whose h and w are both multiples of `m` (what `_get_vision_position_ids` needs).
        pad_grid = torch.tensor(
            [[1, spatial_merge_size, pad_num // spatial_merge_size]], dtype=grid_thw.dtype, device=grid_thw.device
        )
        grid_thw = torch.cat([grid_thw, pad_grid], dim=0)

    split_size = -(-num_patches // div_num) * div_num // sp_size
    local_states = split_for_sequence_parallel(
        hidden_states, dim=0, sp_mesh=sequence_parallel_mesh, split_size=split_size
    )
    # Trailing ranks get a short (possibly empty) slice; pad them up to the common shard length.
    local_states = pad_to_max_length(local_states, 0, split_size, 0)
    return local_states, grid_thw, split_size


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb_vision(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    orig_q_dtype, orig_k_dtype = q.dtype, k.dtype
    q, k = q.float(), k.float()
    cos, sin = cos.unsqueeze(-2).float(), sin.unsqueeze(-2).float()
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed.to(orig_q_dtype), k_embed.to(orig_k_dtype)


class Glm53VisionMLP(nn.Module):
    def __init__(self, config: Glm53VisionConfig) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=config.attention_bias)
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=config.attention_bias)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=config.attention_bias)
        self.act_fn = get_act_fn(config.hidden_act)
        self.swiglu_limit = config.swiglu_limit

    def forward(self, hidden_state: torch.Tensor) -> torch.Tensor:
        gate = self.gate_proj(hidden_state).clamp(max=self.swiglu_limit)
        up = self.up_proj(hidden_state).clamp(min=-self.swiglu_limit, max=self.swiglu_limit)
        return self.down_proj(self.act_fn(gate) * up)


_LEGACY_ATTN_BACKEND_MAP: dict[str, AttnBackendName] = {
    "flash_attention": "auto",
    "flex_attention": "flex",
    "eager_attention": "torch",
}


class Glm53VisionAttention(nn.Module):
    def __init__(self, config: Glm53VisionConfig) -> None:
        super().__init__()
        self.dim = config.hidden_size
        self.num_heads = config.num_heads
        self.head_dim = self.dim // self.num_heads
        self.qkv = nn.Linear(self.dim, self.dim * 3, bias=config.attention_bias)
        self.proj = nn.Linear(self.dim, self.dim, bias=config.attention_bias)
        self.scale = self.head_dim**-0.5
        self.attention_dropout = config.attention_dropout
        self.q_norm = Glm53VisionRMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = Glm53VisionRMSNorm(self.head_dim, eps=config.rms_norm_eps)
        # 构造期预热并缓存生产注意力算子（忽略瞬时 XTUNER_HF_IMPL），前向再实时决定是否切 oracle_op()
        mapped_backend = _LEGACY_ATTN_BACKEND_MAP[config.attn_impl]
        self.attn_op: AttnOp = resolve_attn_op(mapped_backend, respect_hf_oracle=False)
        self.attn_impl_func: Callable[..., AttnOpOutputs] = self.attn_op  # type: ignore[assignment]

    def get_muon_split_sizes(self) -> dict[nn.Parameter, tuple[int, ...]]:
        return {cast(nn.Parameter, self.qkv.weight): (self.dim, self.dim, self.dim)}

    def forward(
        self,
        hidden_states: torch.Tensor,
        cu_seqlens: torch.Tensor,
        max_seqlen: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        sequence_parallel_mesh: DeviceMesh | None = None,
    ) -> AttentionOutput:
        # `hidden_states` is this rank's patch shard; `cu_seqlens`/`max_seqlen` describe the whole
        # (padded) global sequence, which is what the all-to-all below reassembles per head.
        seq_length = hidden_states.shape[0]
        query_states, key_states, value_states = (
            self.qkv(hidden_states).reshape(seq_length, 3, self.num_heads, -1).permute(1, 0, 2, 3).unbind(0)
        )
        query_states = self.q_norm(query_states)
        key_states = self.k_norm(key_states)

        cos, sin = position_embeddings
        query_states, key_states = apply_rotary_pos_emb_vision(query_states, key_states, cos, sin)

        query_states = query_states.transpose(0, 1).unsqueeze(0)
        key_states = key_states.transpose(0, 1).unsqueeze(0)
        value_states = value_states.transpose(0, 1).unsqueeze(0)

        sp_size = sequence_parallel_mesh.size() if sequence_parallel_mesh is not None else 1
        if sequence_parallel_mesh is not None and sp_size > 1:
            # `[b, heads, local_seq, dim]` -> `[b, heads/sp, global_seq, dim]`: each rank keeps a
            # slice of the heads but sees the whole sequence, so the attention below is exact
            # (GLM-5.3's vision attention is plain MHA -- q/k/v share `num_heads`, so unlike
            # qwen3_vl there is no GQA kv-repeat case to handle).
            if self.num_heads % sp_size != 0:
                raise ValueError(
                    f"GLM-5.3-Flash vision SP needs num_heads ({self.num_heads}) divisible by "
                    f"sp_size ({sp_size}) for the Ulysses head split."
                )
            query_states, key_states, value_states = (
                ulysses_all_to_all(states, scatter_dim=1, gather_dim=2, mesh=sequence_parallel_mesh)
                for states in (query_states, key_states, value_states)
            )

        active_attn = self.attn_op.oracle_op() if use_hf_oracle() else self.attn_op
        attn_op_outputs = active_attn(
            query_states,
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
        )

        raw_output = attn_op_outputs["raw_output"]
        if sequence_parallel_mesh is not None and sp_size > 1:
            # The attention returns `[b, seq, heads, dim]`, so the same (scatter_dim, gather_dim)
            # literals undo the split above: scatter the sequence, gather the heads back.
            raw_output = ulysses_all_to_all(raw_output, scatter_dim=1, gather_dim=2, mesh=sequence_parallel_mesh)
        raw_output = raw_output[0].reshape(seq_length, -1).contiguous()
        projected_output = self.proj(raw_output)
        return AttentionOutput(
            projected_output=projected_output,
            raw_output=attn_op_outputs["raw_output"],
            softmax_lse=attn_op_outputs.get("softmax_lse"),
            attn_logits=attn_op_outputs.get("attn_logits"),
        )


class Glm53VisionBlock(nn.Module):
    def __init__(self, config: Glm53VisionConfig) -> None:
        super().__init__()
        self.norm1 = Glm53VisionRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.norm2 = Glm53VisionRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.attn = Glm53VisionAttention(config)
        self.mlp = Glm53VisionMLP(config)

    def forward(
        self,
        hidden_states: torch.Tensor,
        cu_seqlens: torch.Tensor,
        max_seqlen: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        sequence_parallel_mesh: DeviceMesh | None = None,
    ) -> torch.Tensor:
        hidden_states = (
            hidden_states
            + self.attn(
                self.norm1(hidden_states), cu_seqlens, max_seqlen, position_embeddings, sequence_parallel_mesh
            ).projected_output
        )
        hidden_states = hidden_states + self.mlp(self.norm2(hidden_states))
        return hidden_states


class Glm53VisionPatchEmbed(nn.Module):
    def __init__(self, config: Glm53VisionConfig) -> None:
        super().__init__()
        self.patch_size = config.patch_size
        self.temporal_patch_size = config.temporal_patch_size
        self.in_channels = config.in_channels
        self.embed_dim = config.hidden_size
        kernel_size = (self.temporal_patch_size, self.patch_size, self.patch_size)
        self.proj = nn.Conv3d(self.in_channels, self.embed_dim, kernel_size=kernel_size, stride=kernel_size)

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


GLM53_VISION_COMPILE_CFG: dict[Any, TorchCompileOption] = {
    Glm53VisionBlock.forward: TorchCompileOption(fullgraph=False),
}


class Glm53VisionModel(BaseModel):
    config: Glm53VisionConfig

    def __init__(self, config: Glm53VisionConfig) -> None:
        checkpoint_io = bind_hf_checkpoint_io(self)
        super().__init__(config, checkpoint_io=checkpoint_io)
        self.spatial_merge_size = config.spatial_merge_size
        head_dim = config.hidden_size // config.num_heads

        self.patch_embed = Glm53VisionPatchEmbed(config)
        self.rotary_pos_emb = Glm53VisionRotaryEmbedding(head_dim, theta=config.rope_parameters["rope_theta"])
        self.blocks = nn.ModuleList([Glm53VisionBlock(config) for _ in range(config.depth)])
        self.post_layernorm = Glm53VisionRMSNorm(config.hidden_size, eps=config.rms_norm_eps)

        self._hf_prefix = "model.visual."
        self._init_load_spec()

    @property
    @override
    def default_compile_cfg(self) -> dict[str, TorchCompileOption]:
        return CompileResolver.normalize_compile_cfg(GLM53_VISION_COMPILE_CFG)

    def _model_hf_keys(self, key: str) -> list[str]:
        return [self._hf_prefix + key]

    @torch.no_grad()
    def init_weights(self) -> None:
        initialized = default_init_weights(self)
        if missing := {name for name, _ in self.named_parameters()} - initialized:
            raise RuntimeError(f"{missing} is not initialized")

    @override
    def fully_shard(
        self,
        fsdp_config: FSDPConfig,
        *,
        materialize_device: torch.device | str | None = None,
    ):
        self.fsdp_config = fsdp_config
        self.fsdp_mesh = init_world_mesh()

        if fsdp_config.requires_grad:
            for module in self.modules():
                for p_name, param in module.named_parameters(recurse=False):
                    if param.requires_grad:
                        setattr(module, p_name, torch.nn.Parameter(param.to(dtype=torch.float32)))
        else:
            for param in self.parameters():
                param.requires_grad = False

        mp_policy = MixedPrecisionPolicy(
            param_dtype=fsdp_config.param_dtype, reduce_dtype=fsdp_config.reduce_dtype, cast_forward_inputs=False
        )
        self.precision.set_default_mp_policy(mp_policy)
        # Recompute the ViT blocks, following `vision_recompute_ratio` exactly as qwen3_vl does.
        # The tower runs over *raw* patches, and a packed VL sample carries far more of them than
        # the LLM sequence has tokens (a 8192-token pack was measured at ~14.7k patches), so 24
        # blocks' worth of retained activations -- attention plus a 4096-wide MLP per block --
        # dominates the step's peak memory and OOMs long before the language tower does.
        num_recompute_layers = int(len(self.blocks) * fsdp_config.vision_recompute_ratio)
        for layer_idx in range(num_recompute_layers):
            self.blocks[layer_idx] = apply_activation_checkpointing(
                self.blocks[layer_idx],
                preserve_rng_state=fsdp_config.checkpoint_preserve_rng_state,
            )

        if self.config.fully_shard:
            for block in self.blocks:
                self._fsdp.shard_module(
                    mesh=self.fsdp_mesh,
                    reshard_after_forward=True,
                    offload_policy=CPUOffloadPolicy() if fsdp_config.cpu_offload else None,
                    module=block,
                )
            self._fsdp.shard_module(
                mesh=self.fsdp_mesh,
                reshard_after_forward=True,
                offload_policy=CPUOffloadPolicy() if fsdp_config.cpu_offload else None,
            )
        return self

    def forward(
        self,
        hidden_states: torch.Tensor,
        grid_thw: torch.Tensor,
        sequence_parallel_mesh: DeviceMesh | None = None,
    ) -> torch.Tensor:
        # `grid_thw` must already be expanded (video rows are [1, h, w], see vision_utils.py /
        # F1.d); the tower is t-aware regardless (repeats position ids/cu_seqlens over t), but
        # mixing representations silently changes num_img_tokens/feature-grouping downstream.
        sp_size = sequence_parallel_mesh.size() if sequence_parallel_mesh is not None else 1
        split_size: int | None = None
        embed_before_sp = _vision_embed_before_sp()
        # Move grid metadata to CPU once so position/seqlen metadata builds on
        # CPU and `max_seqlen` avoids repeated per-layer GPU->CPU syncs (FA2 and
        # FA3 both call `max_seqlen_{q,k}.item()` in forward and backward).
        grid_thw = grid_thw.cpu()

        if embed_before_sp:
            # Full-sequence Conv3D before any SP split matches no-SP / AutoModel CP batch shape.
            # ViT blocks below still run on the local shard only.
            # `SequenceContext` may leave `pixel_values` on CPU; follow the module device.
            hidden_states = self.patch_embed(hidden_states.to(self.patch_embed.proj.weight.device))
            if sp_size > 1:
                assert sequence_parallel_mesh is not None
                hidden_states, grid_thw, split_size = _shard_patches_for_sequence_parallel(
                    hidden_states, grid_thw, self.spatial_merge_size, sequence_parallel_mesh
                )
        else:
            if sp_size > 1:
                assert sequence_parallel_mesh is not None
                hidden_states, grid_thw, split_size = _shard_patches_for_sequence_parallel(
                    hidden_states, grid_thw, self.spatial_merge_size, sequence_parallel_mesh
                )
            hidden_states = self.patch_embed(hidden_states.to(self.patch_embed.proj.weight.device))

        # Both are derived from the padded global grid: position ids are sharded to match the
        # local patches below (RoPE is applied before the attention all-to-all), while cu_seqlens
        # stays global because the all-to-all hands attention the whole sequence.
        position_ids = _get_vision_position_ids(grid_thw, self.spatial_merge_size)
        cu_seqlens, max_seqlen = _get_vision_seqlens(grid_thw, hidden_states.device)

        cos, sin = self.rotary_pos_emb(position_ids.to(hidden_states.device))
        if sp_size > 1:
            assert sequence_parallel_mesh is not None
            cos = split_for_sequence_parallel(cos, dim=0, sp_mesh=sequence_parallel_mesh, split_size=split_size)
            sin = split_for_sequence_parallel(sin, dim=0, sp_mesh=sequence_parallel_mesh, split_size=split_size)
        position_embeddings = (cos, sin)

        for block in self.blocks:
            hidden_states = block(hidden_states, cu_seqlens, max_seqlen, position_embeddings, sequence_parallel_mesh)

        return self.post_layernorm(hidden_states)
