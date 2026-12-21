# Copyright (c) OpenMMLab. All rights reserved.
"""DeepSeek-V4.1 vision tower, a port of the released ``inference/vision.py``.

DeepSeek-ViT attends over every patch of an image in both directions and places each patch with a 2D
rotary embedding. The images of a pack are encoded together: the projections run once over all the
patches, while the attention and the rotary embedding stay inside each image. The tower ends with its
final norm; the aligner that merges the patches into tokens is
:class:`~xtuner.v1.model.compose.deepseek_v41.modeling_aligner.DeepseekV41Aligner`.
"""

from typing import Callable, cast

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributed.fsdp import CPUOffloadPolicy, MixedPrecisionPolicy
from torch.distributed.tensor import DTensor
from typing_extensions import override

from xtuner.v1.config import FSDPConfig
from xtuner.v1.model import BaseModel, TorchCompileOption
from xtuner.v1.model.utils.checkpointing import apply_activation_checkpointing
from xtuner.v1.ops.attn_imp import AttnOpOutputs, get_attn_impl_fn
from xtuner.v1.utils import XTUNER_DETERMINISTIC
from xtuner.v1.utils.init_weight import default_init_weights

from ..base import init_world_mesh
from .deepseek_v41_config import DeepseekV41VisionConfig
from .vision_utils import check_image_grid


# The block forward is the whole ViT layer (norm -> attention -> norm -> SwiGLU); compiling it fuses the
# elementwise chains. `fullgraph=False`: the attention dispatches into a kernel (flash/eager) that
# dynamo cannot trace through.
DEEPSEEK_V41_VISION_COMPILE_CFG: dict[str, TorchCompileOption] = {
    "xtuner.v1.model.compose.deepseek_v41.modeling_vision.DeepseekV41VisionBlock.forward": TorchCompileOption(
        fullgraph=False
    ),
}


def vision_cos_sin(
    n_h: int, n_w: int, rope_dim: int, theta: float, device: torch.device | str
) -> tuple[torch.Tensor, torch.Tensor]:
    """The 2D rotary table of one image.

    The table of a patch has two halves over the same frequencies: the angles of the first half
    grow with the row of the patch, those of the second half with its column. The table is laid on
    both halves of a head dimension, entry ``i`` with entry ``i + rope_dim``.

    Args:
        n_h (int): Patch rows of the image.
        n_w (int): Patch columns of the image.
        rope_dim (int): Entries of the table per patch: half of the head dimension.
        theta (float): Base of the rotary embedding.
        device (torch.device | str): Device of the table.

    Returns:
        tuple[torch.Tensor, torch.Tensor]: Cosines and sines, float32 of shape ``[n_h * n_w, 1,
        rope_dim]``; the middle axis broadcasts over the heads.
    """
    inv_freq = 1.0 / (theta ** (torch.arange(0, rope_dim, 2, dtype=torch.float32, device=device) / rope_dim))
    hpos = torch.arange(n_h, device=device).unsqueeze(1).expand(n_h, n_w)
    wpos = torch.arange(n_w, device=device).unsqueeze(0).expand(n_h, n_w)
    freqs = torch.stack([hpos, wpos], dim=-1).reshape(-1, 2, 1).float() * inv_freq
    freqs = freqs.flatten(1)
    return freqs.cos().unsqueeze(1), freqs.sin().unsqueeze(1)


def apply_vision_rotary(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Rotate the queries or the keys of every patch by its place in the image.

    A rotation pairs entry ``i`` of a head dimension with entry ``i + rope_dim``, and runs in
    float32.

    Args:
        x (torch.Tensor): Queries or keys, ``[patches, heads, head_dim]``.
        cos (torch.Tensor): Cosines of the patches, ``[patches, 1, head_dim / 2]``.
        sin (torch.Tensor): Sines of the patches, the shape of ``cos``.

    Returns:
        torch.Tensor: The rotated tensor, the shape and the dtype of ``x``.
    """
    dtype = x.dtype
    x1, x2 = x.float().chunk(2, dim=-1)
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1).to(dtype)


class DeepseekV41VisionRMSNorm(nn.Module):
    """The RMSNorm of the reference: the statistics and the scaling in float32, the result cast back
    to the dtype of the input.

    The weight is an fp32 parameter. Nine in ten entries of the released weights lie between 0.1
    and 0.42, where two neighbouring bfloat16 numbers are 4.9e-4 to 2e-3 apart: rounded to the
    compute dtype, the forward would not see an update until many steps had added up to half a
    gap. The recipes of AutoModel keep these norms in float32 too.
    """

    weight: torch.Tensor

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        # An fp32 parameter stays outside FSDP's param groups as a DTensor that is never unsharded.
        self.fp32_param_names = ("weight",)
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weight = self.weight.to_local() if isinstance(self.weight, DTensor) else self.weight
        dtype = x.dtype
        x = x.float()
        x = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + self.eps)
        return (weight * x).to(dtype)


class DeepseekV41VisionPatchEmbed(nn.Module):
    def __init__(self, config: DeepseekV41VisionConfig) -> None:
        super().__init__()
        self.proj = nn.Linear(3 * config.patch_size**2, config.hidden_size, bias=True)

    def forward(self, patches: torch.Tensor) -> torch.Tensor:
        return self.proj(patches.flatten(1).to(self.proj.weight.dtype))


def _sdpa_per_image(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, *, cu_seqlens_q: torch.Tensor, **kwargs: object
) -> AttnOpOutputs:
    """Run noncausal SDPA independently on the images of a packed row, without a dense mask."""
    lengths = cu_seqlens_q.diff().tolist()
    images = zip(*(t[0].split(lengths, dim=1) for t in (q, k, v)), strict=True)
    outputs = [F.scaled_dot_product_attention(qi, ki, vi).transpose(0, 1) for qi, ki, vi in images]
    return {"raw_output": torch.cat(outputs).unsqueeze(0)}


class DeepseekV41VisionAttention(nn.Module):
    def __init__(self, config: DeepseekV41VisionConfig) -> None:
        super().__init__()
        self.hidden_size = config.hidden_size
        self.n_heads = config.num_attention_heads
        self.head_dim = config.head_dim
        self.wqkv = nn.Linear(config.hidden_size, 3 * config.hidden_size, bias=True)
        self.wo = nn.Linear(config.hidden_size, config.hidden_size, bias=True)
        self.scale = self.head_dim**-0.5
        attn_impl_func = _sdpa_per_image if config.attn_impl == "sdpa" else get_attn_impl_fn(config.attn_impl)
        self.attn_impl_func: Callable[..., AttnOpOutputs] = attn_impl_func  # type: ignore[assignment]

    def get_muon_split_sizes(self) -> dict[nn.Parameter, tuple[int, ...]]:
        """The row blocks Muon is to treat as separate matrices.

        ``wqkv`` holds the query, key and value projections of every head one under the other; taken
        whole, Muon would orthogonalize them against each other.

        Returns:
            dict[nn.Parameter, tuple[int, ...]]: ``wqkv`` with one block per projection.
        """
        return {cast(nn.Parameter, self.wqkv.weight): (self.hidden_size, self.hidden_size, self.hidden_size)}

    def forward(
        self,
        hidden_states: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        cu_seqlens: torch.Tensor,
        max_seqlen: torch.Tensor,
    ) -> torch.Tensor:
        n_patches = hidden_states.size(0)
        q, k, v = (t.view(n_patches, self.n_heads, self.head_dim) for t in self.wqkv(hidden_states).chunk(3, dim=-1))
        q = apply_vision_rotary(q, cos, sin)
        k = apply_vision_rotary(k, cos, sin)
        # `[patches, heads, head_dim]` -> `[1, heads, patches, head_dim]`, the layout of the attention ops.
        q, k, v = (t.transpose(0, 1).unsqueeze(0) for t in (q, k, v))
        # `cu_seqlens` keeps the attention of every image inside that image.
        attn_op_outputs = self.attn_impl_func(
            q,
            k,
            v,
            cu_seqlens_q=cu_seqlens,
            cu_seqlens_k=cu_seqlens,
            max_seqlen_q=max_seqlen,
            max_seqlen_k=max_seqlen,
            dropout_p=0.0,
            softmax_scale=self.scale,
            causal=False,
            deterministic=XTUNER_DETERMINISTIC,
        )
        raw_output = attn_op_outputs["raw_output"][0].reshape(n_patches, -1)
        return self.wo(raw_output)


class DeepseekV41VisionMLP(nn.Module):
    def __init__(self, config: DeepseekV41VisionConfig) -> None:
        super().__init__()
        self.intermediate_size = config.intermediate_size
        self.w1 = nn.Linear(config.hidden_size, 2 * config.intermediate_size, bias=False)
        self.w2 = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)

    def get_muon_split_sizes(self) -> dict[nn.Parameter, tuple[int, ...]]:
        """The row blocks Muon is to treat as separate matrices.

        ``w1`` holds the gate and the up projections one under the other.

        Returns:
            dict[nn.Parameter, tuple[int, ...]]: ``w1`` with one block per projection.
        """
        return {cast(nn.Parameter, self.w1.weight): (self.intermediate_size, self.intermediate_size)}

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = self.w1(x).chunk(2, dim=-1)
        return self.w2(F.silu(gate) * up)


class DeepseekV41VisionBlock(nn.Module):
    def __init__(self, config: DeepseekV41VisionConfig) -> None:
        super().__init__()
        self.norm1 = DeepseekV41VisionRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.attn = DeepseekV41VisionAttention(config)
        self.norm2 = DeepseekV41VisionRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.mlp = DeepseekV41VisionMLP(config)

    def forward(
        self,
        hidden_states: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        cu_seqlens: torch.Tensor,
        max_seqlen: torch.Tensor,
    ) -> torch.Tensor:
        hidden_states = hidden_states + self.attn(self.norm1(hidden_states), cos, sin, cu_seqlens, max_seqlen)
        return hidden_states + self.mlp(self.norm2(hidden_states))


class DeepseekV41VisionModel(BaseModel):
    config: DeepseekV41VisionConfig

    def __init__(self, config: DeepseekV41VisionConfig) -> None:
        super().__init__(config)  # type: ignore[arg-type]
        self.patch_embed = DeepseekV41VisionPatchEmbed(config)
        self.blocks = nn.ModuleList([DeepseekV41VisionBlock(config) for _ in range(config.num_hidden_layers)])
        self.norm = DeepseekV41VisionRMSNorm(config.hidden_size, eps=config.rms_norm_eps)

        self._hf_prefix = "vision."
        self._init_load_spec()

    @property
    @override
    def default_compile_cfg(self) -> dict[str, TorchCompileOption]:
        return DEEPSEEK_V41_VISION_COMPILE_CFG

    def _model_hf_keys(self, key: str) -> list[str]:
        return [self._hf_prefix + key]

    @torch.no_grad()
    def init_weights(self) -> None:
        initialized = default_init_weights(self)
        # The blocks that `fully_shard` wrapped for their recomputation hold their parameters under
        # the name of the wrapper; what was initialized is reported without it.
        if missing := {self._clean_param_name(name) for name, _ in self.named_parameters()} - initialized:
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
        # Recompute the ViT blocks, following `vision_recompute_ratio` as the other vision towers do. A
        # pack carries far more patches than it has tokens, so the activations of the blocks would
        # dominate the peak memory of a step.
        num_recompute_layers = int(len(self.blocks) * fsdp_config.vision_recompute_ratio)
        for layer_idx in range(num_recompute_layers):
            self.blocks[layer_idx] = apply_activation_checkpointing(
                self.blocks[layer_idx],
                preserve_rng_state=fsdp_config.checkpoint_preserve_rng_state,
            )

        if self.config.fully_shard:
            for block in self.blocks:
                self._fully_shard(
                    mesh=self.fsdp_mesh,
                    reshard_after_forward=True,
                    offload_policy=CPUOffloadPolicy() if fsdp_config.cpu_offload else None,
                    module=block,
                )
            self._fully_shard(
                mesh=self.fsdp_mesh,
                reshard_after_forward=True,
                offload_policy=CPUOffloadPolicy() if fsdp_config.cpu_offload else None,
            )
        return self

    def forward(self, pixel_values: torch.Tensor, grid_thw: torch.Tensor) -> torch.Tensor:
        grids = check_image_grid(pixel_values.shape[0], grid_thw)
        # `SequenceContext` may leave the patches on the CPU: the tower follows its own device.
        device = self.patch_embed.proj.weight.device
        pixel_values = pixel_values.to(device)
        lengths_device = "cpu" if self.config.attn_impl == "sdpa" else device
        lengths = torch.tensor([height * width for height, width in grids], device=lengths_device)
        cu_seqlens = F.pad(lengths.cumsum(dim=0).to(torch.int32), (1, 0))
        # The grids are integers of the host, so the largest image is known there. The flash attention
        # takes the maximum as a tensor and turns it into an int with `.item()` in every block: on an
        # accelerator a tensor there would make the host wait for it each time.
        max_seqlen = torch.tensor(max(height * width for height, width in grids))

        hidden_states = self.patch_embed(pixel_values)
        # The rotary table restarts at the corner of every image.
        tables = [
            vision_cos_sin(height, width, self.config.rope_dim, self.config.rope_theta, device)
            for height, width in grids
        ]
        cos = torch.cat([table[0] for table in tables])
        sin = torch.cat([table[1] for table in tables])
        for block in self.blocks:
            hidden_states = block(hidden_states, cos, sin, cu_seqlens, max_seqlen)
        return self.norm(hidden_states)
