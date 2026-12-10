# Copyright (c) OpenMMLab. All rights reserved.
import re
from pathlib import Path
from typing import Literal, Self, cast

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn
from torch.distributed.device_mesh import DeviceMesh, init_device_mesh
from torch.distributed.fsdp import (
    CPUOffloadPolicy,
    MixedPrecisionPolicy,
)
from torch.distributed.tensor import DTensor
from tqdm import tqdm
from typing_extensions import overload, override

from xtuner.v1.config import FSDPConfig
from xtuner.v1.data_proto import SequenceContext
from xtuner.v1.float8.float8_handler import Float8Handler
from xtuner.v1.loss import BaseLossContext, CELossContext
from xtuner.v1.loss.mtp_loss import MTPE2ETVLossConfig, MTPE2ETVLossContext, MTPLossConfig, MTPLossContext
from xtuner.v1.model.base import (
    DEFAULT_FLOAT8_CFG,
    BaseModel,
    ModelOutputs,
    TorchCompileOption,
    TransformerConfig,
)
from xtuner.v1.model.utils import apply_activation_checkpointing
from xtuner.v1.module import (
    GatedDeltaNetConfig,
    KDAConfig,
    MHAConfig,
    MLAConfig,
    RMSNorm,
)
from xtuner.v1.module.decoder_layer.dense_decoder_layer import DenseDecoderLayer, DenseDecoderLayerOutput
from xtuner.v1.module.mtp import MTPBlock, MTPLayer
from xtuner.v1.module.mtp.config import MTPConfig
from xtuner.v1.utils import (
    get_device,
    get_logger,
    log_rank0,
)


DEVICE = get_device()
logger = get_logger()


DENSE_COMPILE_CFG: dict[str, TorchCompileOption] = {
    "xtuner.v1.module.decoder_layer.dense_decoder_layer.DenseDecoderLayer.forward": TorchCompileOption(fullgraph=True),
    **DEFAULT_FLOAT8_CFG,
}


def dense_mtp_hf_keys(key: str) -> list[str] | None:
    """Map a Dense-model MTP parameter (``mtp_block.*``) onto its HF keys
    (``mtp.*``).

    Returns ``None`` for every other parameter. This is the ``mtp_block`` branch of the MoE models'
    ``_model_hf_keys`` without the expert rules: a dense MTP layer keeps the ``self_attn`` / ``mlp``
    parameter names of the HF checkpoint. ``Dense.to_hf_key_list`` applies it to every dense model;
    a model family with its own MTP layout overrides ``Dense._mtp_hf_keys`` instead.
    """
    if not key.startswith("mtp_block."):
        return None
    key = key.replace("mtp_block.", "", 1)
    # xtuner: mtp_block.layers.{idx}.decoder_layer.{param} -> HF: mtp.layers.{idx}.{param}
    key = re.sub(r"layers\.(\d+)\.decoder_layer\.", r"layers.\1.", key)
    # xtuner: enorm / hnorm / eh_proj / final_layernorm -> HF: pre_fc_norm_* / fc / norm
    if ".enorm." in key:
        key = re.sub(r"layers\.\d+\.enorm\.", "pre_fc_norm_embedding.", key)
    elif ".hnorm." in key:
        key = re.sub(r"layers\.\d+\.hnorm\.", "pre_fc_norm_hidden.", key)
    elif ".final_layernorm." in key:
        key = re.sub(r"layers\.\d+\.final_layernorm\.", "norm.", key)
    elif ".eh_proj." in key:
        key = re.sub(r"layers\.\d+\.eh_proj\.", "fc.", key)
    return ["mtp." + key]


class DenseModelOutputs(ModelOutputs):
    mtp_loss: torch.Tensor | None = None


class Dense(BaseModel):
    config: TransformerConfig
    mtp_decoder_layer_type: Literal["full_attention", "sliding_attention", "linear_attention"] | None = None

    mtp_layer_cls = MTPLayer
    mtp_block_cls = MTPBlock

    def __init__(self, config: TransformerConfig):
        super().__init__(config)

        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps, type=config.rms_norm_type)
        self.lm_head = config.build_head()
        self.layers = self.build_layers(config)
        self.rotary_emb = self.build_rotary_embedding(config)
        self.embed_tokens = self.build_embeddings(config)
        self.mtp_block: MTPBlock | None = None
        if config.mtp_config is not None:
            # Register the MTP block before building the load specs used for checkpoints and rollout.
            self.mtp_block = self.build_mtp_block(config, config.mtp_config)
            if not self._mtp_training_enabled:
                self.mtp_block.requires_grad_(False)

        # Make sure it works properly when not using fsdp
        if config.tie_head:
            self.lm_head.weight = self.embed_tokens.weight

        # TODO(@yehaochen): 把这两行移除 _maybe_compile_layers 要把 compile 相关的 setting 放到 fsdp_config 之外
        # _init_load_spec 放到 post init 里
        self._init_load_spec()
        self._maybe_enable_compile(self.compile_cfg)

    @property
    def _mtp_training_enabled(self) -> bool:
        return self.mtp_block is not None and self.config.mtp_config is not None and not self.config.mtp_config.frozen

    def forward(
        self,
        seq_ctx: SequenceContext,  # todo(@yehaochen): support intra layer micro-batch
        loss_ctx: dict[str, BaseLossContext | list[BaseLossContext]] | None = None,
    ) -> ModelOutputs:
        input_ids = seq_ctx.input_ids
        position_ids = seq_ctx.position_ids

        if input_ids is not None:
            hidden_states = self.embed_tokens(input_ids)
        else:
            hidden_states = seq_ctx.inputs_embeds

        # create position embeddings to be shared across the decoder layers
        assert position_ids is not None
        position_embeddings = self.rotary_emb(hidden_states, position_ids)

        output: dict = {}
        if self.config.return_hidden_states:
            output["hidden_states"] = []

        self._mark_dynamic(seq_ctx)

        for idx, decoder_layer in self.layers.items():
            layer_results: DenseDecoderLayerOutput = decoder_layer(
                hidden_states,
                position_embeddings=position_embeddings,
                seq_ctx=seq_ctx,
            )
            hidden_states = layer_results["hidden_states"]

            if self.config.return_hidden_states:
                output["hidden_states"].append(hidden_states)

        # The MTP block consumes the last decoder layer's output before the final norm.
        layer_hidden_states = hidden_states
        hidden_states = self.norm(hidden_states)

        if loss_ctx is None:
            # Inference mode
            _, (logits, _) = self.lm_head(hidden_states, None)
            output["logits"] = logits
        else:
            # Training mode
            loss, (logits, extra_info) = self.lm_head(hidden_states, loss_ctx["lm"])  # type: ignore[call-overload]
            output["loss"] = loss
            output["logits"] = logits
            output["extra_info"] = extra_info
            if self._mtp_training_enabled:
                self._mtp_forward(layer_hidden_states, hidden_states, seq_ctx, position_embeddings, loss_ctx, output)

        return DenseModelOutputs(**output)

    def _mtp_forward(
        self,
        layer_hidden_states: torch.Tensor,
        hidden_states: torch.Tensor,
        seq_ctx: SequenceContext,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        loss_ctx: dict[str, BaseLossContext | list[BaseLossContext]],
        output: dict,
    ) -> None:
        """Run the MTP block and store the scaled MTP loss in
        ``output["mtp_loss"]``.

        The MTP depths predict tokens one position further than the LM loss, so the block rolls its own copy of the
        sequence context; the LM loss context is left untouched.
        """
        assert seq_ctx.position_ids is not None
        mtp_loss_ctx_list = loss_ctx.get("mtp")
        mtp_tv_loss_ctx = loss_ctx.get("mtp_e2e_tv")
        if not mtp_loss_ctx_list and mtp_tv_loss_ctx is None:
            return
        assert self.mtp_block is not None and self.config.mtp_config is not None
        mtp_seq_ctx = seq_ctx.copy(
            input_ids=seq_ctx.input_ids.clone() if seq_ctx.input_ids is not None else None,
            position_ids=seq_ctx.position_ids.clone(),
            inputs_embeds=seq_ctx.inputs_embeds.clone() if seq_ctx.inputs_embeds is not None else None,
        )
        mtp_outputs = self.mtp_block(
            layer_hidden_states,
            embed_tokens_fn=self.embed_tokens,
            position_embeddings=position_embeddings,
            seq_ctx=mtp_seq_ctx,
        )
        draft_hidden_states = [mtp_hidden["hidden_states"] for mtp_hidden in mtp_outputs]
        if mtp_tv_loss_ctx is not None:
            # One joint call is required: the acceptance products of the TV loss couple all MTP depths.
            mtp_losses, _ = self.lm_head(
                (hidden_states, draft_hidden_states), cast(MTPE2ETVLossContext, mtp_tv_loss_ctx)
            )
        else:
            mtp_losses = torch.tensor(0.0, device=DEVICE)
            for mtp_hidden_states, mtp_ctx in zip(draft_hidden_states, cast(list[MTPLossContext], mtp_loss_ctx_list)):
                mtp_loss, _ = self.lm_head(mtp_hidden_states, mtp_ctx)
                mtp_losses += mtp_loss
            mtp_losses = mtp_losses / len(mtp_loss_ctx_list)  # type: ignore[arg-type]

        # Both objectives are normalized over the MTP depth internally; scale once.
        output["mtp_loss"] = mtp_losses * self.config.mtp_config.loss_scaling_factor

    @override
    def build_loss_ctx_batch(
        self,
        data_batch: list[dict],
        sp_mesh: DeviceMesh | None = None,
    ) -> list[dict[str, dict]]:
        res: list[dict] = super().build_loss_ctx_batch(data_batch, sp_mesh)
        if not self._mtp_training_enabled:
            # A frozen or absent MTP block trains on the backbone loss only, as in the MoE models.
            return res
        for loss_ctx_dict in res:
            loss_ctx_dict["mtp"] = None
            loss_ctx_dict["mtp_e2e_tv"] = None

        mtp_config = self.config.mtp_config
        assert mtp_config is not None
        cu_seq_lens_list = [data["seq_ctx"].cu_seq_lens_k for data in data_batch]
        if mtp_config.loss_type == "e2e_tv":
            tv_loss_cfg = MTPE2ETVLossConfig(
                ignore_idx=self.config.lm_loss_cfg.ignore_idx,
                mode="chunk",
                chunk_size=mtp_config.tv_loss_chunk_size,
                loss_reduction=self.config.lm_loss_cfg.loss_reduction,
                num_steps=mtp_config.num_layers,
                detach_mtp_lm_head_weight=mtp_config.detach_mtp_lm_head_weight,
            )
            tv_loss_ctx_list = self._build_loss_ctx(tv_loss_cfg, data_batch, sp_mesh)
            if tv_loss_ctx_list is not None:
                tv_loss_ctx_list = MTPE2ETVLossContext.build_batches(  # type: ignore[assignment]
                    cast(list[MTPE2ETVLossContext], tv_loss_ctx_list),  # type: ignore[arg-type]
                    cu_seq_lens_list=cu_seq_lens_list,
                    sp_mesh=sp_mesh,
                )
                for i, tv_loss_ctx in enumerate(tv_loss_ctx_list):
                    res[i]["mtp_e2e_tv"] = tv_loss_ctx
        else:
            for mtp_idx in range(mtp_config.num_layers):
                mtp_loss_cfg = MTPLossConfig(
                    **self.config.lm_loss_cfg.model_dump(),
                    mtp_depth=mtp_idx + 1,
                    detach_mtp_lm_head_weight=mtp_config.detach_mtp_lm_head_weight,
                )
                mtp_loss_ctx_list = self._build_loss_ctx(mtp_loss_cfg, data_batch, sp_mesh)
                if mtp_loss_ctx_list is not None:
                    mtp_loss_ctx_list = MTPLossContext.build_batches(  # type: ignore[assignment]
                        cast(list[MTPLossContext], mtp_loss_ctx_list),  # type: ignore[arg-type]
                        cu_seq_lens_list=cu_seq_lens_list,
                        sp_mesh=sp_mesh,
                    )
                    for i, mtp_loss_ctx in enumerate(mtp_loss_ctx_list):
                        if not res[i]["mtp"]:
                            res[i]["mtp"] = []
                        res[i]["mtp"].append(mtp_loss_ctx)
        return res

    def build_embeddings(self, config: TransformerConfig):
        return nn.Embedding(config.vocab_size, config.hidden_size, config.pad_token_id)

    def build_layers(self, config: TransformerConfig) -> nn.ModuleDict:
        # 让 layers 是一个 nn.ModuleDict 方便做 pipeline parallel 的参数切分，
        # 这样可以保证部分 layer 被切掉后，idx 保持不变
        layers = nn.ModuleDict()
        layers_type = config.layers_type
        for layer_idx in range(config.num_hidden_layers):
            layers[str(layer_idx)] = self._build_decoder_layer(config, layer_idx, layers_type[layer_idx])
        return layers

    def _build_decoder_layer(
        self,
        config: TransformerConfig,
        layer_idx: int,
        layer_type: Literal["full_attention", "sliding_attention", "linear_attention"],
    ) -> DenseDecoderLayer:
        attention_config: GatedDeltaNetConfig | KDAConfig | MLAConfig | MHAConfig
        if layer_type in ("full_attention", "sliding_attention"):
            attention_config = config.attention
        elif layer_type == "linear_attention":
            assert config.linear_attention is not None, (
                "linear_attention config must be provided for linear_attention layer"
            )
            attention_config = config.linear_attention
        else:
            raise ValueError(
                f"Unsupported layer type {layer_type} at layer {layer_idx}. Only 'full_attention', 'sliding_attention' and 'linear_attention' are supported."
            )

        return DenseDecoderLayer(
            hidden_size=config.hidden_size,
            intermediate_size=config.intermediate_size,
            mlp_bias=config.mlp_bias,
            hidden_act=config.hidden_act,
            rms_norm_eps=config.rms_norm_eps,
            rms_norm_type=config.rms_norm_type,
            attention_config=attention_config,
            generate_config=config.generate_config,
            rope_scaling_cfg=config.rope_scaling_cfg,
            float8_cfg=config.float8_cfg,
            layer_type=None if layer_type == "linear_attention" else layer_type,
            layer_idx=layer_idx,
        )

    def build_mtp_block(self, config: TransformerConfig, mtp_config: MTPConfig) -> MTPBlock:
        """Build the MTP block with dense decoder layers.

        A frozen block only keeps the checkpoint parameters; otherwise the block is trained with the
        MTP loss (``_mtp_forward``).
        """
        if mtp_config.num_layers < 1:
            raise ValueError("Dense MTP requires a positive num_layers")

        # The MTP layers use the decoder type pinned by the model family, else the type of the last decoder
        # layer, so a checkpoint whose MTP layer is a full-attention layer needs a full-attention last
        # decoder layer, as Qwen3.5 / Qwen3.8 have.
        layer_type = self.mtp_decoder_layer_type or config.layers_type[-1]
        num_physical_layers = 1 if mtp_config.share_weights else mtp_config.num_layers
        mtp_layers = [
            self.mtp_layer_cls(
                hidden_size=config.hidden_size,
                rms_norm_eps=config.rms_norm_eps,
                rms_norm_type=config.rms_norm_type,
                decoder_layer=self._build_decoder_layer(config, config.num_hidden_layers + i, layer_type),
                float8_cfg=config.float8_cfg,
            )
            for i in range(num_physical_layers)
        ]
        return self.mtp_block_cls(mtp_config=mtp_config, mtp_layers=mtp_layers)

    def _mtp_hf_keys(self, key: str) -> list[str] | None:
        """Map ``mtp_block.*`` parameters onto the model family's MTP layout.

        ``None`` leaves them to the generic dense MTP layout (``dense_mtp_hf_keys``).
        """
        return None

    @override
    def to_hf_key_list(self, key: str) -> list[str]:
        # ``mtp_block.*`` parameters follow the model family's MTP layout where it defines one, else the
        # generic one; the ``_model_hf_keys`` rules (prefixes, layer renames) only describe the backbone.
        mtp_keys = self._mtp_hf_keys(key)
        if mtp_keys is None:
            mtp_keys = dense_mtp_hf_keys(key)
        if mtp_keys is not None:
            return mtp_keys
        return super().to_hf_key_list(key)

    @property
    @override
    def default_compile_cfg(self) -> dict[str, TorchCompileOption]:
        return DENSE_COMPILE_CFG

    # NOTE: Add this overload for inferring the return type for easier type checking and using
    @overload  # type: ignore
    def __call__(  # type: ignore
        self,
        seq_ctx: SequenceContext,
        loss_ctx: dict[str, CELossContext] | None = None,
    ) -> DenseModelOutputs: ...

    __call__ = nn.Module.__call__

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
        # xTODO: remove this line below when with torch.device(DEVICE) in __init__()
        # self.rotary_emb = self.build_rotary_embedding(self.config)
        return loaded_keys, unloaded_keys, missing_keys

    @override
    def fully_shard(
        self,
        fsdp_config: FSDPConfig,
        *,
        materialize_device: torch.device | str | None = None,
    ) -> Self:
        self.fsdp_config = fsdp_config
        self._init_device_mesh(fsdp_config)

        if self.config.float8_cfg is not None:
            # As we modify the shape of the model's parameters, we need to reinitialize the load spec mapping.
            Float8Handler.pad_for_fsdp(self, cast(DeviceMesh, self.fsdp_mesh), callback_after_pad=self._init_load_spec)

        checkpoint_preserve_rng_state = fsdp_config.checkpoint_preserve_rng_state
        if not checkpoint_preserve_rng_state and self.config.attention.dropout > 0.0:
            checkpoint_preserve_rng_state = True
            log_rank0.warning("When using dropout, checkpoint_preserve_rng_state is set to True to avoid issues.")

        # Just for narrowing the type of self.fsdp_mesh and self.ep_mesh
        assert self.fsdp_mesh is not None
        assert self.fsdp_config is not None

        if self.fsdp_config.requires_grad:
            for module in self.modules():
                for p_name, param in module.named_parameters(recurse=False):
                    if param.requires_grad:
                        param_fp32 = torch.nn.Parameter(param.to(dtype=torch.float32))
                        setattr(module, p_name, param_fp32)
        else:
            for param in self.parameters():
                param.requires_grad = False

        # xTODO: remove this line below when with torch.device(DEVICE) in __init__()
        # self.rotary_emb = self.build_rotary_embedding(self.config)

        mp_policy = MixedPrecisionPolicy(
            param_dtype=self.fsdp_config.param_dtype, reduce_dtype=fsdp_config.reduce_dtype
        )
        self.precision.set_default_mp_policy(mp_policy)
        if self.config.head_fp32(self.fsdp_config):
            self.precision.pin_unit(self.lm_head)
            if self.config.tie_word_embeddings:
                # Tied weights are the same tensor, so the embedding unit must compute in fp32 too.
                self.precision.pin_unit(self.embed_tokens)
        num_recompute_layers = int(self.config.num_hidden_layers * self.fsdp_config.recompute_ratio)

        generator = torch.Generator()
        generator.manual_seed(dist.get_rank())
        shuffled_layers_idxs = torch.randperm(len(self.layers), generator=generator)

        for layer_idx in tqdm(shuffled_layers_idxs, desc="[FSDP Sharding]"):
            layer = self.layers[str(int(layer_idx))]
            layer_idx = int(layer_idx)
            if layer_idx < num_recompute_layers:
                layer = apply_activation_checkpointing(
                    layer,
                    preserve_rng_state=checkpoint_preserve_rng_state,
                )
                if self.compile_cfg:
                    # Every checkpointed layer crosses the eager PyTree adapter, so the wrapper
                    # must allow a graph break regardless of its attention type. Model compute
                    # inside it keeps the independently configured full-graph compilation.
                    compiled_forward = torch.compile(type(layer).forward, fullgraph=False)
                    layer.forward = compiled_forward.__get__(layer, type(layer))

            self.layers[str(layer_idx)] = layer
            self._fully_shard(
                mesh=self.fsdp_mesh if self.hsdp_mesh is None else self.hsdp_mesh,
                reshard_after_forward=self.fsdp_config.reshard_after_forward,
                offload_policy=CPUOffloadPolicy() if self.fsdp_config.cpu_offload else None,
                module=layer,
            )

        for layer_cur, layer_next in zip(
            list(self.layers.values())[:-1],
            list(self.layers.values())[1:],
        ):
            layer_cur.set_modules_to_forward_prefetch([layer_next])  # type: ignore

        mtp_block = self.mtp_block
        if mtp_block is not None and not self._mtp_training_enabled:
            # Keep the frozen tensors sharded for export and rollout without gathering them in the backbone
            # forward: the block is never run, so it forms one unit and is not prefetched.
            self._fully_shard(
                mesh=self.fsdp_mesh if self.hsdp_mesh is None else self.hsdp_mesh,
                reshard_after_forward=self.fsdp_config.reshard_after_forward,
                offload_policy=CPUOffloadPolicy() if self.fsdp_config.cpu_offload else None,
                module=mtp_block,
            )

        self._fully_shard(
            mesh=self.fsdp_mesh if self.hsdp_mesh is None else self.hsdp_mesh,
            reshard_after_forward=self.fsdp_config.reshard_after_forward,
            offload_policy=CPUOffloadPolicy() if self.fsdp_config.cpu_offload else None,
            module=self.embed_tokens,
        )

        self._fully_shard(
            mesh=self.fsdp_mesh if self.hsdp_mesh is None else self.hsdp_mesh,
            reshard_after_forward=self.fsdp_config.reshard_after_forward,
            offload_policy=CPUOffloadPolicy() if self.fsdp_config.cpu_offload else None,
            module=self.norm,
        )

        self._fully_shard(
            mesh=self.fsdp_mesh if self.hsdp_mesh is None else self.hsdp_mesh,
            reshard_after_forward=self.fsdp_config.reshard_after_forward,
            offload_policy=CPUOffloadPolicy() if self.fsdp_config.cpu_offload else None,
            module=self.lm_head,
        )

        if mtp_block is not None and self._mtp_training_enabled:
            # The MTP layers run after the decoder layers and are the last units of the model. They are
            # not part of the recompute budget (the last layer is never recomputed); a shared-weight MTP
            # head must recompute, its single physical layer stands for every depth.
            last_layer = self.layers[str(self.config.num_hidden_layers - 1)]
            for mtp_idx, mtp_layer in enumerate(mtp_block.layers):
                if self.config.mtp_config is not None and self.config.mtp_config.share_weights:
                    mtp_layer = apply_activation_checkpointing(
                        mtp_layer,
                        preserve_rng_state=checkpoint_preserve_rng_state,
                    )
                mtp_block.layers[mtp_idx] = mtp_layer
                self._fully_shard(
                    mesh=self.fsdp_mesh if self.hsdp_mesh is None else self.hsdp_mesh,
                    reshard_after_forward=mtp_idx != len(mtp_block.layers) - 1,
                    offload_policy=CPUOffloadPolicy() if self.fsdp_config.cpu_offload else None,
                    module=mtp_layer,
                )
                if mtp_idx == 0:
                    last_layer.set_modules_to_forward_prefetch([mtp_layer])  # type: ignore
            for mtp_layer, next_mtp_layer in zip(
                list(mtp_block.layers)[:-1],
                list(mtp_block.layers)[1:],
            ):
                mtp_layer.set_modules_to_forward_prefetch([next_mtp_layer])  # type: ignore

        self._fully_shard(
            mesh=self.fsdp_mesh if self.hsdp_mesh is None else self.hsdp_mesh,
            reshard_after_forward=self.fsdp_config.reshard_after_forward,
            offload_policy=CPUOffloadPolicy() if self.fsdp_config.cpu_offload else None,
        )
        self.set_modules_to_forward_prefetch([self.embed_tokens, self.layers["0"]])  # type: ignore

        self._init_load_spec()
        self._to_empty_meta(materialize_device)

        # Make sure it works properly when using fsdp
        if self.config.tie_word_embeddings:
            self.lm_head.weight = self.embed_tokens.weight
        return self

    # TODO: 支持 tp
    def _init_device_mesh(self, fsdp_config: FSDPConfig):
        self.fsdp_config = fsdp_config

        device = DEVICE
        world_size = dist.get_world_size()

        if self.fsdp_config.hsdp_sharding_size is None:
            model_mesh = init_device_mesh(
                device,
                (world_size, 1),
                mesh_dim_names=(f"{self.config.mesh_prefix}.fsdp", f"{self.config.mesh_prefix}.others"),
            )
            self.fsdp_mesh = model_mesh[f"{self.config.mesh_prefix}.fsdp"]
        else:
            self.hsdp_mesh = init_device_mesh(
                device,
                (
                    world_size // self.fsdp_config.hsdp_sharding_size,
                    self.fsdp_config.hsdp_sharding_size,
                ),
                mesh_dim_names=(
                    f"{self.config.mesh_prefix}.hsdp_replicate",
                    f"{self.config.mesh_prefix}.hsdp_shard",
                ),
            )
            self.fsdp_mesh = self.hsdp_mesh[f"{self.config.mesh_prefix}.hsdp_shard"]

    # TODO: Remove patch before opensource
    @staticmethod
    def patched_rms_norm_forward(self, input):
        if hasattr(self, "weight"):
            if isinstance(self.weight, DTensor):
                w = self.weight.to_local()
            else:
                w = self.weight
        else:
            if isinstance(self.norm.weight, DTensor):
                w = self.norm.weight.to_local()
            else:
                w = self.norm.weight
        return F.rms_norm(input, w.shape, w, self.variance_epsilon)

    @staticmethod
    def patched_emb_forward(self, input):
        if isinstance(self.weight, DTensor):
            w = self.weight.to_local()
        else:
            w = self.weight
        return F.embedding(
            input,
            w,
            self.padding_idx,
            self.max_norm,
            self.norm_type,
            self.scale_grad_by_freq,
            self.sparse,
        )
