# Copyright (c) OpenMMLab. All rights reserved.
"""DeepSeek-V4.1 vision tower, a port of the released ``inference/vision.py``.

DeepSeek-ViT attends over every patch of an image in both directions and places each patch with a 2D
rotary embedding. The images of a pack are encoded together: the projections run once over all the
patches, while the attention and the rotary embedding stay inside each image. The tower ends with its
final norm; the aligner that merges the patches into tokens is
:class:`~xtuner.v1.model.deepseek_v41.aligner.DeepseekV41Aligner`.
"""

from collections.abc import Sequence
from typing import Callable, ClassVar, cast

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributed.tensor import DTensor
from typing_extensions import override

from xtuner.v1.config import FSDPConfig
from xtuner.v1.model.core import BaseModel, FSDPBlockGroup, TorchCompileOption
from xtuner.v1.model.hf import StandardHFWeightAdapter, bind_hf_checkpoint_io
from xtuner.v1.ops import AttnBackendName, AttnOp, AttnOpOutputs, resolve_attn_op, use_hf_oracle
from xtuner.v1.utils import XTUNER_DETERMINISTIC

from .config import DeepseekV41VisionConfig
from .vision_utils import check_image_grid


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
    gap. The recipes of AutoModel keep these norms in float32 too. A weight that is not float32 is
    refused rather than rounded while the tower is in training mode; a frozen tower is in evaluation
    mode and is not checked.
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
        if self.training and weight.dtype != torch.float32:
            raise RuntimeError(
                "The weight of a vision RMSNorm is not float32 in training: an FSDP unit took the tower over "
                "and cast it. Shard the tower itself to keep its fp32 parameters."
            )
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
    """Run noncausal SDPA separately for each image in the packed row."""
    lengths = cu_seqlens_q.diff().tolist()
    images = zip(*(t[0].split(lengths, dim=1) for t in (q, k, v)), strict=True)
    outputs = [F.scaled_dot_product_attention(qi, ki, vi).transpose(0, 1) for qi, ki, vi in images]
    return {"raw_output": torch.cat(outputs).unsqueeze(0), "softmax_lse": None, "attn_logits": None}


_LEGACY_ATTN_BACKEND_MAP: dict[str, AttnBackendName] = {
    "flash_attention": "auto",
    "flex_attention": "flex",
    "eager_attention": "torch",
}


class DeepseekV41VisionAttention(nn.Module):
    def __init__(self, config: DeepseekV41VisionConfig) -> None:
        super().__init__()
        self.hidden_size = config.hidden_size
        self.n_heads = config.num_attention_heads
        self.head_dim = config.head_dim
        self.wqkv = nn.Linear(config.hidden_size, 3 * config.hidden_size, bias=True)
        self.wo = nn.Linear(config.hidden_size, config.hidden_size, bias=True)
        self.scale = self.head_dim**-0.5
        # 构造期预热并缓存生产注意力算子（忽略瞬时 XTUNER_HF_IMPL），前向再实时决定是否切 oracle_op()
        self._use_sdpa = config.attn_impl == "sdpa"
        if self._use_sdpa:
            self.attn_op: AttnOp = resolve_attn_op("torch", respect_hf_oracle=False)
            self.attn_impl_func: Callable[..., AttnOpOutputs] = _sdpa_per_image
        else:
            mapped_backend = _LEGACY_ATTN_BACKEND_MAP[config.attn_impl]
            self.attn_op = resolve_attn_op(mapped_backend, respect_hf_oracle=False)
            self.attn_impl_func = self.attn_op  # type: ignore[assignment]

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
        max_seqlen: int | torch.Tensor,
    ) -> torch.Tensor:
        n_patches = hidden_states.size(0)
        q, k, v = (t.view(n_patches, self.n_heads, self.head_dim) for t in self.wqkv(hidden_states).chunk(3, dim=-1))
        q = apply_vision_rotary(q, cos, sin)
        k = apply_vision_rotary(k, cos, sin)
        # `[patches, heads, head_dim]` -> `[1, heads, patches, head_dim]`, the layout of the attention ops.
        q, k, v = (t.transpose(0, 1).unsqueeze(0) for t in (q, k, v))
        # `cu_seqlens` keeps the attention of every image inside that image.
        if use_hf_oracle():
            active_attn: Callable[..., AttnOpOutputs] = self.attn_op.oracle_op()
        elif self._use_sdpa:
            active_attn = _sdpa_per_image
        else:
            active_attn = self.attn_op
        attn_op_outputs = active_attn(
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
    # 保护 FP32 2D RoPE (cos, sin) 不被 FSDP2 pre_forward 截断为 BF16
    fsdp_cast_forward_inputs: ClassVar[bool] = False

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
        max_seqlen: int | torch.Tensor,
    ) -> torch.Tensor:
        hidden_states = hidden_states + self.attn(self.norm1(hidden_states), cos, sin, cu_seqlens, max_seqlen)
        return hidden_states + self.mlp(self.norm2(hidden_states))


class DeepseekV41VisionModel(BaseModel):
    config: DeepseekV41VisionConfig
    fsdp_cast_forward_inputs: ClassVar[bool] = False
    fsdp_root_reshard_after_forward: ClassVar[bool | None] = True
    _hf_prefix: ClassVar[str] = "vision."

    def __init__(self, config: DeepseekV41VisionConfig) -> None:
        super().__init__(config)
        bind_hf_checkpoint_io(
            self,
            adapter=StandardHFWeightAdapter(prefix=self._hf_prefix, unprefixed_roots=()),
        )
        self.patch_embed = DeepseekV41VisionPatchEmbed(config)
        self.blocks = nn.ModuleList([DeepseekV41VisionBlock(config) for _ in range(config.num_hidden_layers)])
        self.norm = DeepseekV41VisionRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self._notify_weights_rematerialized()

    @property
    @override
    def default_compile_cfg(self) -> dict[str, TorchCompileOption]:
        # Nothing by default: the patches change shape from image to image, and compiling swaps the
        # forward on the class, which reaches every tower built later in the process.
        return {}

    @override
    def fsdp_block_groups(self, fsdp_config: FSDPConfig) -> Sequence[FSDPBlockGroup]:
        return (
            FSDPBlockGroup(
                blocks=self.blocks,
                recompute_ratio=fsdp_config.vision_recompute_ratio,
                shard_each_block=bool(self.config.fully_shard),
                cast_forward_inputs=False,
                reshard_after_forward=True,
                prefetch=True,
            ),
        )

    def __call__(self, pixel_values: torch.Tensor, grid_thw: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
        # Narrow BaseModel's SequenceContext __call__ overloads to this tower's signature.
        return nn.Module.__call__(self, pixel_values, grid_thw)

    def forward(self, pixel_values: torch.Tensor, grid_thw: torch.Tensor) -> torch.Tensor:
        grids = check_image_grid(pixel_values.shape[0], grid_thw)
        # `SequenceContext` may leave the patches on the CPU: the tower follows its own device.
        device = self.patch_embed.proj.weight.device
        pixel_values = pixel_values.to(device)
        lengths_device = "cpu" if self.config.attn_impl == "sdpa" else device
        lengths = torch.tensor([height * width for height, width in grids], device=lengths_device)
        cu_seqlens = F.pad(lengths.cumsum(dim=0).to(torch.int32), (1, 0))
        # The grids are integers on the host, so pass the largest image length as a plain Python int
        # to avoid device->host `.item()` syncs in FA2/FA3 attention ops.
        max_seqlen = max(height * width for height, width in grids)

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
