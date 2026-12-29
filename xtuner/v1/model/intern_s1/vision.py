import os
from collections.abc import Sequence
from functools import partial
from typing import Callable, Optional, Self, Union, cast

import numpy as np
import torch
import torch.distributed as dist
from torch import nn
from torch.distributed.fsdp import CPUOffloadPolicy, MixedPrecisionPolicy
from tqdm import tqdm
from typing_extensions import override

from transformers.modeling_outputs import BaseModelOutput
from transformers.models.internvl.modeling_internvl import InternVLVisionEmbeddings
from xtuner.v1.config import FSDPConfig
from xtuner.v1.model_core import BaseModel, apply_activation_checkpointing
from xtuner.v1.model_hf import bind_hf_checkpoint_io
from xtuner.v1.module_core.decoder_layer.contract import AttentionOutput
from xtuner.v1.module_core.rms_norm import RMSNorm
from xtuner.v1.ops import AttnBackendName, AttnOp, AttnOpOutputs, resolve_attn_op, use_hf_oracle
from xtuner.v1.ops.act_fn import get_act_fn
from xtuner.v1.ops.others import dropout as functional_dropout
from xtuner.v1.utils import (
    XTUNER_DETERMINISTIC,
    get_device,
    get_logger,
    get_torch_device_module,
    init_params,
    log_rank0,
)
from xtuner.v1.utils.activation_offload import async_save_on_cpu
from xtuner.v1.utils.dist_utils import get_device_mesh

from .config import InternS1VisionConfig


_timm_import_error: ImportError | None = None

try:
    from timm.layers import DropPath
except (ImportError, ModuleNotFoundError) as e:
    has_timm = False
    DropPath = None  # type: ignore[misc, assignment]
    _timm_import_error = e
else:
    has_timm = True
    _timm_import_error = None


DEVICE = get_device()
DEVICE_MODULE = get_torch_device_module()
logger = get_logger()


def init_world_mesh():
    device = DEVICE
    world_size = dist.get_world_size()

    # TODO: Support hsdp_sharding_size
    fsdp_mesh = get_device_mesh(device, (world_size,))
    return fsdp_mesh


NORM2FN = {"layer_norm": nn.LayerNorm, "rms_norm": RMSNorm}


class _Dropout(nn.Dropout):
    """Thin nn.Dropout wrapper delegating to pure functional ``xtuner.v1.ops.others.dropout``."""

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        return functional_dropout(input, p=self.p, training=self.training, inplace=self.inplace)


_LEGACY_ATTN_BACKEND_MAP: dict[str, AttnBackendName] = {
    "flash_attention": "auto",
    "flex_attention": "flex",
    "eager_attention": "torch",
}


class InternS1VisionAttention(nn.Module):
    def __init__(self, config: InternS1VisionConfig):
        super().__init__()
        self.config = config
        self.embed_dim = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.head_dim = self.embed_dim // self.num_heads
        if self.head_dim * self.num_heads != self.embed_dim:
            raise ValueError(
                f"embed_dim must be divisible by num_heads (got `embed_dim`: {self.embed_dim} and `num_heads`:"
                f" {self.num_heads})."
            )
        self.scale = self.head_dim**-0.5
        self.attention_dropout = config.attention_dropout
        proj_dropout = config.projection_dropout
        qk_norm = config.use_qk_norm

        self.q_proj = nn.Linear(self.embed_dim, self.num_heads * self.head_dim, bias=config.attention_bias)
        self.k_proj = nn.Linear(self.embed_dim, self.num_heads * self.head_dim, bias=config.attention_bias)
        self.v_proj = nn.Linear(self.embed_dim, self.num_heads * self.head_dim, bias=config.attention_bias)
        self.projection_layer = nn.Linear(self.embed_dim, self.embed_dim)
        self.projection_dropout = _Dropout(proj_dropout) if proj_dropout > 0 else nn.Identity()

        self.q_norm = RMSNorm(self.embed_dim) if qk_norm else nn.Identity()
        self.k_norm = RMSNorm(self.embed_dim) if qk_norm else nn.Identity()

        # 构造期预热并缓存生产注意力算子（忽略瞬时 XTUNER_HF_IMPL），前向再实时决定是否切 oracle_op()
        mapped_backend = _LEGACY_ATTN_BACKEND_MAP[config.attn_impl]
        self.attn_op: AttnOp = resolve_attn_op(mapped_backend, respect_hf_oracle=False)
        self.attn_impl_func: Callable[..., AttnOpOutputs] = self.attn_op  # type: ignore[assignment]

    def forward(self, hidden_states: torch.Tensor) -> AttentionOutput:
        batch_size, seq_len, _ = hidden_states.size()
        seq_len_tensor = torch.tensor(seq_len, device="cpu")

        query_states = self.q_proj(hidden_states)
        key_states = self.k_proj(hidden_states)
        value_states = self.v_proj(hidden_states)

        query_states = self.q_norm(query_states)
        key_states = self.k_norm(key_states)

        query_states = query_states.reshape(batch_size, seq_len, self.num_heads, self.head_dim).flatten(0, 1)
        key_states = key_states.reshape(batch_size, seq_len, self.num_heads, self.head_dim).flatten(0, 1)
        value_states = value_states.view(batch_size, seq_len, self.num_heads, self.head_dim).flatten(0, 1)
        cu_seq_lens = torch.arange(
            0, (batch_size + 1) * seq_len, step=seq_len, dtype=torch.int32, device=hidden_states.device
        )

        active_attn = self.attn_op.oracle_op() if use_hf_oracle() else self.attn_op
        attn_op_outputs = active_attn(
            query_states[None].transpose(1, 2),  # [b, n_head, seq, head_dim]
            key_states[None].transpose(1, 2),
            value_states[None].transpose(1, 2),
            cu_seqlens_q=cu_seq_lens,
            cu_seqlens_k=cu_seq_lens,
            max_seqlen_q=seq_len_tensor,
            max_seqlen_k=seq_len_tensor,
            dropout_p=0.0 if not self.training else self.attention_dropout,
            softmax_scale=self.scale,
            causal=False,
            deterministic=XTUNER_DETERMINISTIC,
        )
        raw_output = attn_op_outputs["raw_output"]
        raw_output = raw_output.reshape(batch_size, seq_len, self.embed_dim)
        projected_output = self.projection_layer(raw_output)
        projected_output = self.projection_dropout(projected_output)
        return AttentionOutput(
            projected_output=projected_output,
            raw_output=attn_op_outputs["raw_output"],
            softmax_lse=attn_op_outputs.get("softmax_lse"),
            attn_logits=attn_op_outputs.get("attn_logits"),
        )


class InternS1VisionMLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.activation_fn = get_act_fn(config.hidden_act)
        self.fc1 = nn.Linear(config.hidden_size, config.intermediate_size)
        self.fc2 = nn.Linear(config.intermediate_size, config.hidden_size)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        hidden_states = self.fc1(hidden_states)
        hidden_states = self.activation_fn(hidden_states)
        hidden_states = self.fc2(hidden_states)
        return hidden_states


class InternS1VisionLayer(nn.Module):
    """This corresponds to the Block class in the timm implementation."""

    def __init__(self, config: InternS1VisionConfig, drop_path_rate: float) -> None:
        super().__init__()
        self.config = config
        self.seq_len_dim = 1
        self.attention = InternS1VisionAttention(config)
        self.mlp = InternS1VisionMLP(config)

        self.layernorm_before = NORM2FN[config.norm_type](config.hidden_size, eps=config.layer_norm_eps)
        self.layernorm_after = NORM2FN[config.norm_type](config.hidden_size, eps=config.layer_norm_eps)

        init_values = config.layer_scale_init_value
        self.lambda_1 = nn.Parameter(init_values * torch.ones(config.hidden_size), requires_grad=True)
        self.lambda_2 = nn.Parameter(init_values * torch.ones(config.hidden_size), requires_grad=True)
        self.dropout = _Dropout(config.hidden_dropout_prob)

        if drop_path_rate > 0.0:
            if not has_timm:
                assert _timm_import_error is not None
                raise _timm_import_error
            assert DropPath is not None
            self.drop_path1 = DropPath(drop_path_rate)
            self.drop_path2 = DropPath(drop_path_rate)
        else:
            self.drop_path1 = nn.Identity()  # type: ignore[assignment]
            self.drop_path2 = nn.Identity()  # type: ignore[assignment]

    @torch.no_grad()
    def init_weights(self):
        initialized_params: set[str] = set()
        for name, module in self.named_modules():
            if isinstance(module, (nn.Linear, nn.Conv2d)):
                init_params(module.weight, partial(torch.nn.init.normal_, mean=0.0, std=self.config.initializer_range))
                initialized_params.add(f"{name}.weight")
                if module.bias is not None:
                    init_params(module.bias, torch.nn.init.zeros_)
                    initialized_params.add(f"{name}.bias")

            elif isinstance(module, (nn.LayerNorm, RMSNorm)):
                init_params(module.weight, torch.nn.init.ones_)
                init_params(module.bias, torch.nn.init.zeros_)
                initialized_params.add(f"{name}.weight")
                initialized_params.add(f"{name}.bias")

        init_values = self.config.layer_scale_init_value
        init_params(self.lambda_1, lambda x: x.fill_(init_values))
        init_params(self.lambda_2, lambda x: x.fill_(init_values))
        initialized_params.add("lambda_1")
        initialized_params.add("lambda_2")

        if missing := {name for name, _ in self.named_parameters()} - initialized_params:
            raise RuntimeError(f"{missing} is not initialized")
        return initialized_params

    def attention_pre_forward(self, hidden_states):
        attn_outputs = self.attention(self.layernorm_before(hidden_states))
        attn_final_output = attn_outputs.projected_output
        attn_final_output = self.lambda_1 * attn_final_output
        return attn_final_output

    def attention_post_forward(self, hidden_states):
        layer_output = self.layernorm_after(hidden_states)
        layer_output = self.mlp(layer_output)
        return layer_output

    def forward(self, hidden_states: torch.Tensor) -> Union[tuple[torch.Tensor], tuple[torch.Tensor, torch.Tensor]]:
        attention_output = self.attention_pre_forward(hidden_states)
        hidden_states = self.drop_path1(attention_output) + hidden_states

        layer_output = self.attention_post_forward(hidden_states)
        layer_output = self.dropout(layer_output)

        if self.lambda_2 is not None:
            layer_output = self.lambda_2 * layer_output

        layer_output = self.drop_path2(layer_output) + hidden_states

        return layer_output


class InternS1VisionEncoder(nn.Module):
    def __init__(self, config: InternS1VisionConfig) -> None:
        super().__init__()
        self.config = config
        dpr = np.linspace(0.0, float(config.drop_path_rate), int(config.num_hidden_layers))
        self.layer = nn.ModuleList([InternS1VisionLayer(config, dpr[idx]) for idx in range(config.num_hidden_layers)])
        self.offload_stream: torch.cuda.Stream | None = None

    def forward(
        self,
        hidden_states: torch.Tensor,
        output_hidden_states: bool = False,
        *,
        activation_offload: bool | None = None,
    ) -> Union[tuple, BaseModelOutput]:
        all_hidden_states = () if output_hidden_states else None
        offload_enabled = (
            os.getenv("XTUNER_ACTIVATION_OFFLOAD", "0") == "1" if activation_offload is None else activation_offload
        )

        for i, layer_module in enumerate(self.layer):
            if output_hidden_states:
                all_hidden_states = all_hidden_states + (hidden_states,)  # type: ignore
            if offload_enabled:
                if self.offload_stream is None:
                    self.offload_stream = torch.cuda.Stream()
                with async_save_on_cpu(
                    h2d_stream=self.offload_stream,
                    d2h_stream=self.offload_stream,
                    block_idx=int(i),
                    group="vision",
                    custom_check_fn=lambda x: x.data_ptr() == hidden_states.data_ptr(),
                ):
                    hidden_states = layer_module(hidden_states)
            else:
                hidden_states = layer_module(hidden_states)

        if output_hidden_states:
            all_hidden_states = all_hidden_states + (hidden_states,)  # type: ignore

        return BaseModelOutput(last_hidden_state=hidden_states, hidden_states=all_hidden_states)  # type: ignore[arg-type]


class InternS1VisionEmbeddings(InternVLVisionEmbeddings):
    def __init__(self, config: InternS1VisionConfig) -> None:
        super().__init__(config)  # type: ignore[arg-type]
        self.dropout = _Dropout(config.hidden_dropout_prob)


class InternS1VisionModel(BaseModel):
    config: InternS1VisionConfig

    def __init__(self, config: InternS1VisionConfig) -> None:
        checkpoint_io = bind_hf_checkpoint_io(self)
        super().__init__(config, checkpoint_io=checkpoint_io)
        self.config = config

        self.embeddings = InternS1VisionEmbeddings(config)
        self.encoder = InternS1VisionEncoder(config)

        self.layernorm = (
            nn.Identity() if config.use_mean_pooling else nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        )

        self._hf_prefix = "model.vision_tower."
        self._init_load_spec()

    @torch.no_grad()
    def init_weights(self) -> None:
        initialized_params: set[str] = set()

        init_params(self.embeddings.cls_token, torch.nn.init.zeros_)
        initialized_params.add("embeddings.cls_token")
        if self.config.use_mask_token:
            init_params(self.embeddings.mask_token, torch.nn.init.zeros_)
            initialized_params.add("embeddings.mask_token")

        if self.config.use_absolute_position_embeddings:
            init_params(self.embeddings.position_embeddings, torch.nn.init.zeros_)
            initialized_params.add("embeddings.position_embeddings")

        for idx, layer in enumerate(self.encoder.layer):
            initialized_params |= {f"encoder.layer.{idx}.{name}" for name in layer.init_weights()}  # type: ignore[operator]

        for name, module in self.embeddings.named_modules():
            if isinstance(module, (nn.Linear, nn.Conv2d)):
                init_params(module.weight, partial(torch.nn.init.normal_, mean=0.0, std=self.config.initializer_range))
                initialized_params.add(f"embeddings.{name}.weight")
                if module.bias is not None:
                    init_params(module.bias, torch.nn.init.zeros_)
                    initialized_params.add(f"embeddings.{name}.bias")

            elif isinstance(module, (nn.LayerNorm, RMSNorm)):
                init_params(module.weight, torch.nn.init.ones_)
                initialized_params.add(f"embeddings.{name}.weight")
                if module.bias is not None:
                    init_params(module.bias, torch.nn.init.zeros_)  # type: ignore
                    initialized_params.add(f"embeddings.{name}.bias")

        expected_param_name = {self._clean_param_name(name) for name, _ in self.named_parameters()}
        if missing := expected_param_name - initialized_params:
            raise RuntimeError(f"{missing} is not initialized")

    def forward(
        self,
        pixel_values: torch.Tensor,
        bool_masked_pos: Optional[torch.BoolTensor] = None,
        output_hidden_states: Optional[bool] = None,
    ) -> Union[tuple, BaseModelOutput]:
        output_hidden_states = (
            output_hidden_states
            if output_hidden_states is not None
            else getattr(self.config, "output_hidden_states", False)
        )

        emb_out = self.embeddings(pixel_values, bool_masked_pos=bool_masked_pos)
        embedding_output = emb_out[0] if isinstance(emb_out, tuple) else emb_out

        encoder_outputs = self.encoder(
            embedding_output,
            output_hidden_states=output_hidden_states,
            activation_offload=self.activation_offload_enabled,
        )
        sequence_output = encoder_outputs[0]
        sequence_output = self.layernorm(sequence_output)

        return BaseModelOutput(
            last_hidden_state=sequence_output,
            hidden_states=encoder_outputs.hidden_states,
        )

    def _model_hf_keys(self, key: str) -> list[str]:
        return [self._hf_prefix + key]

    @override
    def iter_fsdp_blocks(self) -> Sequence[nn.Module]:
        return cast(Sequence[nn.Module], self.encoder.layer)

    @override
    def fully_shard(
        self,
        fsdp_config: FSDPConfig,
        *,
        materialize_device: torch.device | str | None = None,
    ) -> Self:
        self.fsdp_config = fsdp_config
        self._lock_activation_offload(fsdp_config)
        checkpoint_preserve_rng_state = fsdp_config.checkpoint_preserve_rng_state
        if not checkpoint_preserve_rng_state and self.config.drop_path_rate > 0.0:
            checkpoint_preserve_rng_state = True
            log_rank0.warning("When using drop_path, checkpoint_preserve_rng_state is set to True to avoid issues.")
        if not checkpoint_preserve_rng_state and self.config.dropout > 0.0:
            checkpoint_preserve_rng_state = True
            log_rank0.warning(
                f"When using dropout[{self.config.dropout}], checkpoint_preserve_rng_state is set to True to avoid issues."
            )
        if not checkpoint_preserve_rng_state and self.config.attention_dropout > 0.0:
            checkpoint_preserve_rng_state = True
            log_rank0.warning(
                f"When using dropout[{self.config.attention_dropout}], checkpoint_preserve_rng_state is set to True to avoid issues."
            )

        mp_policy = MixedPrecisionPolicy(param_dtype=fsdp_config.param_dtype, reduce_dtype=fsdp_config.reduce_dtype)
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

        recompute_ratio = fsdp_config.vision_recompute_ratio
        num_recompute_layers = int(len(self.encoder.layer) * recompute_ratio)

        generator = torch.Generator()
        generator.manual_seed(dist.get_rank())
        shuffled_layers_idxs = torch.randperm(len(self.encoder.layer), generator=generator)

        for layer_idx in tqdm(shuffled_layers_idxs, desc="[Vision Fully Shard]"):
            layer = self.encoder.layer[layer_idx]

            if layer_idx < num_recompute_layers:
                layer = apply_activation_checkpointing(
                    layer,
                    preserve_rng_state=checkpoint_preserve_rng_state,
                )
                if self.config.drop_path_rate == 0.0 and self.compile_cfg:
                    # The PyTree checkpoint adapter is an intentional graph break; model compute
                    # inside it keeps the independently configured full-graph compilation.
                    compiled_forward = torch.compile(type(layer).forward, fullgraph=False)
                    layer.forward = compiled_forward.__get__(layer, type(layer))

            self.encoder.layer[layer_idx] = layer

            self._fsdp.shard_module(
                mesh=self.fsdp_mesh,
                reshard_after_forward=True,
                offload_policy=CPUOffloadPolicy() if fsdp_config.cpu_offload else None,
                module=layer,
            )

        for layer_cur, layer_next in zip(self.encoder.layer[:-1], self.encoder.layer[1:]):
            layer_cur.set_modules_to_forward_prefetch([layer_next])  # type: ignore[operator]

        self._fsdp.shard_module(
            mesh=self.fsdp_mesh,
            reshard_after_forward=True,
            offload_policy=CPUOffloadPolicy() if fsdp_config.cpu_offload else None,
        )
        return self
