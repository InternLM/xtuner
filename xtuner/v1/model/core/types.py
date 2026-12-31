"""Core model configuration hierarchy and flat-field compatibility layer.

Single responsibility: host the ``XTunerBaseModelConfig`` / ``TransformerConfig`` / ``MoEConfig``
hierarchy (with shared head, save, and compile option configs) together with the compatibility
layer that folds legacy flat fields into nested decoder-layer configs and delegates properties.
Kept unsplit and unrenamed as the single source of truth for core model configs (D2).
"""

from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Annotated, Any, Literal, cast

import torch
import torch.nn as nn
from cyclopts import Parameter
from pydantic import BaseModel as PydanticBaseModel
from pydantic import ConfigDict, Field, computed_field, field_validator, model_validator
from pydantic_core import PydanticUndefined
from typing_extensions import NotRequired, Self, TypedDict

from xtuner.v1.config import FSDPConfig, GenerateConfig
from xtuner.v1.float8.config import Float8Config
from xtuner.v1.float8.fsdp_utils import (
    WeightWithDynamicTensorWiseFloat8CastTensor,
    WeightWithDynamicTilewiseFloat8CastTensor,
)
from xtuner.v1.loss import (
    AuxLossConfig,
    BalancingLossConfig,
    BalancingLossContext,
    BaseLossConfig,
    CELossConfig,
    ZLossConfig,
    ZLossContext,
)
from xtuner.v1.module.decoder_layer.contract import (
    AttentionConfig,
    PositionEmbeddings,
    RouterConfig,
    SelfAttentionConfig,
)
from xtuner.v1.module.decoder_layer.dense_mlp import DenseMLPConfig
from xtuner.v1.module.decoder_layer.draft_head import DraftHeadConfig
from xtuner.v1.module.decoder_layer.moe_components import MoEActFnConfig
from xtuner.v1.module.decoder_layer.moe_ffn import MoEFFNConfig
from xtuner.v1.module.decoder_layer.standard_decoder_layer import StandardDecoderLayerConfig
from xtuner.v1.module.rms_norm import RMSNorm, RMSNormConfig
from xtuner.v1.module.rope.protocol import DefaultRoPEConfig, RoPEConfig
from xtuner.v1.ops.base import OpBackendConfig
from xtuner.v1.utils import get_device, get_logger, get_torch_device_module, log_rank0

from .outputs import (
    BatchForwardInfo,
    DataBatchInfo,
    ModelItem,
    ModelOutputs,
    MoEBatchForwardInfo,
    MoELossContextDict,
    MoEModelOutputs,
)
from .runtime_compile import ModuleCompiler


__all__ = [
    "BatchForwardInfo",
    "DataBatchInfo",
    "DEFAULT_FLOAT8_CFG",
    "DEVICE",
    "DEVICE_MODULE",
    "HeadConfig",
    "HFSaveCfg",
    "MoEBatchForwardInfo",
    "MoEConfig",
    "MoELossContextDict",
    "MoEModelOutputs",
    "ModelItem",
    "ModelOutputs",
    "PositionEmbeddings",
    "TorchCompileOption",
    "TransformerConfig",
    "XTunerBaseModelConfig",
    "is_float8_weight",
]


logger = get_logger()
DEVICE_MODULE = get_torch_device_module()
DEVICE = get_device()

BalancingContext = BalancingLossContext | list[BalancingLossContext] | None
ZContext = ZLossContext | list[ZLossContext] | None


class TorchCompileOption(TypedDict):
    fullgraph: NotRequired[bool]
    dynamic: NotRequired[bool | None]
    mode: NotRequired[str | None]
    options: NotRequired[dict[str, int | bool | str] | None]


class HFSaveCfg(PydanticBaseModel):
    model_config = ConfigDict(extra="forbid")
    worker_per_rank: Annotated[int, Parameter(group="model")] = 16
    max_save_rank: Annotated[int, Parameter(group="model")] = 16
    bucket_size: Annotated[
        int,
        Parameter(
            group="model",
            help=(
                "Approximate maximum reconstruction bytes per HF save bucket. "
                "A single tensor item may exceed this limit."
            ),
        ),
    ] = 1024**3 * 4


class XTunerBaseModelConfig(PydanticBaseModel):
    model_config = ConfigDict(extra="forbid")
    hf_save_cfg: HFSaveCfg = HFSaveCfg()
    float8_cfg: Float8Config | None = None
    compile_cfg: Annotated[
        dict[str | Callable[..., Any], TorchCompileOption | dict[str, Any]] | bool | None,
        Parameter(
            group="model",
            help="The compile config of model. "
            "`None` | `True`: Use default compile config defined in model, "
            "`False`: Disable the compile"
            "`dict[str, TorchCompileOption]`: Customize the compile option",
        ),
    ] = None
    hf_key_mapping: Annotated[dict[str, str] | None, "Remapping hf key based on the `to_hf_key_list`"] = None
    dcp_ignore_frozen_params: bool = True
    lm_loss_cfg: BaseLossConfig = CELossConfig()
    # 预留接缝：Selective AC / 自定义重计算扩展点（当前仅整层 checkpoint；支持按层传入 policy_fn 或通过 activation_checkpoint_override 覆写为 SAC，切勿绕过此入口直接包 checkpoint_wrapper）
    activation_checkpoint_override: Callable[[int, nn.Module], nn.Module | bool | None] | None = None

    @field_validator("compile_cfg", mode="before")
    @classmethod
    def _normalize_compile_cfg_keys(cls, value: Any) -> Any:
        # 方法符号键统一转为可 JSON 序列化的点分字符串键，供 trainer/actor_worker json.dumps
        return ModuleCompiler.normalize_compile_cfg(value) if isinstance(value, dict) else value

    @property
    def hf_config(self) -> Any:
        return None

    def save_hf(self, hf_path: str | Path):
        if self.hf_config is None:
            raise NotImplementedError("The `hf_config` property must be implemented to save in HuggingFace format.")

        self.hf_config.save_pretrained(hf_path)

    def patch_hf_config_for_export(self, raw_cfg: dict[str, Any], report: Any) -> None:
        """Align an exported HF config dict in memory with the exported weights
        (default no-op)."""
        return None

    def validate_resume_compatibility(self, saved_model_cfg: Mapping[str, Any]) -> None:
        """Fail fast before DCP load when incompatible model config fields
        drifted across resume."""
        return None

    @classmethod
    def from_hf(cls, hf_path: str | Path) -> Self:
        """Build a config from a pre-trained HuggingFace checkpoint directory.

        This method creates a configuration object based on an HF config object loaded from the specified model path.
        If you want to use this method, you must implement it in a subclass to correctly extract and map configuration parameters.

        Note:
            The `hf_config` property needs to return the HF config object loaded from `hf_path`,
            otherwise it cannot be saved in HuggingFace format.

        Args:
            hf_path (str | Path): Path to the HuggingFace model.

        Returns:
            TransformerConfig: A configuration object populated with values from the pre-trained model.

        Raises:
            NotImplementedError: This method must be implemented by subclasses.
        """
        raise NotImplementedError

    def build(self):
        raise NotImplementedError


DEFAULT_FLOAT8_CFG = {
    "xtuner.v1.float8.fsdp_utils.tensor_to_per_block_fp8_scales": TorchCompileOption(fullgraph=True),
    "xtuner.v1.float8.fsdp_utils.cast_to_per_block_fp8_with_scales": TorchCompileOption(fullgraph=True),
    "xtuner.v1.float8.triton_kernels.per_block_quant_gemm.per_block_quant_torch": TorchCompileOption(fullgraph=True),
    "xtuner.v1.float8.fsdp_utils.cast_to_per_tensor_fp8_with_scales": TorchCompileOption(fullgraph=True),
    "xtuner.v1.float8.float8_linear_tensor_wise.per_tensor_fp8_quant": TorchCompileOption(fullgraph=True),
}


class HeadConfig(PydanticBaseModel):
    """Output head construction and checkpoint policy."""

    model_config = ConfigDict(title="Head config", extra="forbid", protected_namespaces=())

    type: Literal["lm_head", "value_head"] = "lm_head"

    def build(self, hidden_size: int, vocab_size: int | None = None) -> nn.Linear:
        from xtuner.v1.module.head import LMHead, ValueHead

        if self.type == "value_head":
            return ValueHead(hidden_size, bias=False)
        if vocab_size is None:
            raise ValueError("vocab_size is required to build an lm_head")
        return LMHead(hidden_size, vocab_size, bias=False)


_FLAT_TO_NORM: dict[str, str] = {"rms_norm_eps": "eps", "rms_norm_type": "type"}
_FLAT_TO_MLP: dict[str, str] = {
    "intermediate_size": "intermediate_size",
    "hidden_act": "hidden_act",
    "mlp_bias": "bias",
    "swiglu_limit": "swiglu_limit",
}
_FLAT_TO_MOE: dict[str, str] = {
    "n_routed_experts": "n_routed_experts",
    "n_shared_experts": "n_shared_experts",
    "with_shared_expert_gate": "with_shared_expert_gate",
    "num_experts_per_tok": "num_experts_per_tok",
    "moe_intermediate_size": "moe_intermediate_size",
    "hidden_factor": "hidden_factor",
    "hidden_act": "hidden_act",
    "mlp_bias": "mlp_bias",
    "swiglu_limit": "swiglu_limit",
    "gate_bias": "gate_bias",
    "moe_bias": "moe_bias",
    "router": "router_config",
    "router_compute_dtype": "router_compute_dtype",
    "moe_act_fn_cfg": "moe_act_fn_cfg",
    "dispatcher": "dispatcher",
    "act_in_fp32": "act_in_fp32",
    "router_projection_block_size": "router_projection_block_size",
    "router_weight_in_activation": "router_weight_in_activation",
}


def _flat_field_default(cls: type[PydanticBaseModel], key: str) -> Any:
    for base in cls.__mro__:
        pydantic_fields = getattr(base, "__pydantic_fields__", None)
        if not pydantic_fields or key not in pydantic_fields:
            continue
        default = pydantic_fields[key].get_default(call_default_factory=True)
        if default is PydanticUndefined or isinstance(default, property):
            continue
        return default
    return PydanticUndefined


def _model_field_values(model: PydanticBaseModel) -> dict[str, Any]:
    return {name: getattr(model, name) for name in type(model).model_fields}


def _component_default_dump(fields: Mapping[str, Any], name: str) -> dict[str, Any]:
    field = fields.get(name)
    if field is None:
        return {}
    default = field.get_default(call_default_factory=True)
    if isinstance(default, PydanticBaseModel):
        return _model_field_values(default)
    if isinstance(default, Mapping):
        return dict(default)
    return {}


def _merge_flat_updates(base: Any, updates: Mapping[str, Any]) -> Any:
    if not updates:
        return base
    if isinstance(base, Mapping):
        return {**base, **updates}
    if isinstance(base, PydanticBaseModel):
        merged = {**_model_field_values(base), **updates}
        return type(base).model_validate(merged)
    return base


def _fold_legacy_flat_component_kwargs(cls: type[PydanticBaseModel], data: Any) -> Any:
    """Fold legacy flat component kwargs into norm_cfg / mlp_cfg / moe_ffn_cfg
    at the API boundary."""
    if not isinstance(data, Mapping):
        return data
    d = dict(data)
    fields = cls.model_fields
    has_moe = "moe_ffn_cfg" in fields
    explicit_norm: dict[str, Any] = {}
    explicit_mlp: dict[str, Any] = {}
    explicit_moe: dict[str, Any] = {}
    default_norm: dict[str, Any] = {}
    default_mlp: dict[str, Any] = {}
    default_moe: dict[str, Any] = {}
    flat_keys = set(_FLAT_TO_NORM) | set(_FLAT_TO_MLP) | (set(_FLAT_TO_MOE) if has_moe else set())
    for key in flat_keys:
        if key in d:
            value = d.pop(key)
            if key in _FLAT_TO_NORM:
                explicit_norm[_FLAT_TO_NORM[key]] = value
            if key in _FLAT_TO_MLP:
                explicit_mlp[_FLAT_TO_MLP[key]] = value
            if has_moe and key in _FLAT_TO_MOE:
                explicit_moe[_FLAT_TO_MOE[key]] = value
            continue
        default = _flat_field_default(cls, key)
        if default is PydanticUndefined:
            continue
        if key in _FLAT_TO_NORM:
            default_norm[_FLAT_TO_NORM[key]] = default
        if key in _FLAT_TO_MLP:
            default_mlp[_FLAT_TO_MLP[key]] = default
        if has_moe and key in _FLAT_TO_MOE:
            default_moe[_FLAT_TO_MOE[key]] = default

    for name, enabled, explicit_updates, default_updates in (
        ("norm_cfg", True, explicit_norm, default_norm),
        ("mlp_cfg", True, explicit_mlp, default_mlp),
        ("moe_ffn_cfg", has_moe, explicit_moe, default_moe),
    ):
        if not enabled:
            continue
        if name in d:
            if explicit_updates:
                d[name] = _merge_flat_updates(d[name], explicit_updates)
        else:
            updates = {**default_updates, **explicit_updates}
            if updates:
                merged = _component_default_dump(fields, name)
                merged.update(updates)
                d[name] = merged
    return d


class TransformerConfig(XTunerBaseModelConfig):
    """Base transformer configuration with unified RoPE parameters.

    This config uses `rope_parameters_cfg` as the primary source of truth for all RoPE-related
    settings. The legacy fields `rope_theta` and `rope_scaling_cfg` are kept for backward
    compatibility and are synchronized with `rope_parameters_cfg` via model validator.

    For new code, use `rope_parameters_cfg` directly. For loading old configs or HF models,
    use `RopeParametersConfig.from_legacy_cfg()` or `RopeParametersConfig.from_hf_config()`.
    """

    model_config = ConfigDict(
        title="Base model config for xtuner",
        extra="forbid",
        protected_namespaces=(),
        arbitrary_types_allowed=True,
    )
    vocab_size: Annotated[int, Parameter(group="model")]
    max_position_embeddings: Annotated[int, Parameter(group="model")]
    eos_token_id: Annotated[int, Parameter(group="model")]
    pad_token_id: Annotated[int | None, Parameter(group="model")] = None
    num_hidden_layers: Annotated[int, Parameter(group="model")]
    hidden_size: Annotated[int, Parameter(group="model")]
    norm_cfg: RMSNormConfig = Field(default_factory=RMSNormConfig)
    mlp_cfg: DenseMLPConfig = Field(default_factory=lambda: DenseMLPConfig(intermediate_size=0))
    attention: SelfAttentionConfig
    linear_attention: Annotated[AttentionConfig | None, Parameter(group="model")] = None
    tie_word_embeddings: Annotated[bool, Parameter(group="model")] = False
    head_config: Annotated[HeadConfig, Parameter(group="model")] = Field(default_factory=HeadConfig)
    model_type: Annotated[str | None, Parameter(group="model")] = None  # TODO: yehaochen maybe should be removed
    generate_config: GenerateConfig | None = None
    return_hidden_states: Annotated[bool, Parameter(group="model")] = False
    use_sliding_window: Annotated[bool, Parameter(group="model")] = False
    max_window_layers: Annotated[int | None, Parameter(group="model")] = None
    rope_parameters_cfg: Annotated[RoPEConfig | None, Parameter(group="model")] = Field(
        default_factory=DefaultRoPEConfig
    )
    mesh_prefix: Annotated[str, Parameter(help="Prefix for device mesh configuration in distributed training")] = (
        "default"
    )
    mtp_config: DraftHeadConfig | None = None
    # 构建期算子后端覆写配置（三态 None 默认不覆盖模块局部声明；纯运行态配置，绝不写入 state_dict 或 HF config.json）
    op_cfg: OpBackendConfig | None = None
    # 预留冻结主干只训草稿头开关：服务 MTP/DSpark 等草稿微调场景；True 时主干走 no_grad 并交给 DraftHead，默认 False 正常训练主干
    freeze_backbone: bool = False

    @model_validator(mode="before")
    @classmethod
    def _fold_legacy_flat_kwargs(cls, data: Any) -> Any:
        return _fold_legacy_flat_component_kwargs(cls, data)

    @model_validator(mode="before")
    @classmethod
    def _handle_legacy_rope_params(cls, data: Any) -> Any:
        """Handle legacy rope_theta and rope_scaling_cfg construction
        parameters."""
        if not isinstance(data, Mapping):
            return data
        d = dict(data)
        legacy_rope_theta = d.pop("rope_theta", None)
        legacy_rope_scaling_cfg = d.pop("rope_scaling_cfg", None)
        rope_field = cls.model_fields.get("rope_parameters_cfg")
        default_cfg = rope_field.get_default(call_default_factory=True) if rope_field is not None else None
        base_cfg = default_cfg if isinstance(default_cfg, RoPEConfig) else DefaultRoPEConfig()
        explicit_cfg = d.get("rope_parameters_cfg")
        if explicit_cfg is not None:
            if isinstance(explicit_cfg, Mapping):
                explicit_cls = type(base_cfg)
                merged = {**_model_field_values(base_cfg), **dict(explicit_cfg)}
                d["rope_parameters_cfg"] = explicit_cls.model_validate(
                    {k: v for k, v in merged.items() if k in explicit_cls.model_fields}
                )
            return d
        if legacy_rope_theta is None and legacy_rope_scaling_cfg is None:
            return d

        updates: dict[str, Any] = {}
        if legacy_rope_theta is not None:
            updates["rope_theta"] = legacy_rope_theta
        target_cls: type[RoPEConfig] = type(base_cfg)
        if legacy_rope_scaling_cfg is not None:
            to_rope_config = getattr(legacy_rope_scaling_cfg, "to_rope_config", None)
            if callable(to_rope_config):
                converted = to_rope_config(rope_theta=legacy_rope_theta)
                if isinstance(converted, RoPEConfig):
                    target_cls = type(converted)
                    updates.update(converted.model_dump(include=converted.model_fields_set))
            else:
                scaling_data = (
                    legacy_rope_scaling_cfg.model_dump()
                    if isinstance(legacy_rope_scaling_cfg, PydanticBaseModel)
                    else dict(legacy_rope_scaling_cfg)
                    if isinstance(legacy_rope_scaling_cfg, Mapping)
                    else {}
                )
                for src_field, field_value in scaling_data.items():
                    dst_field = "rope_type" if src_field == "type" else src_field
                    if dst_field in target_cls.model_fields and field_value is not None:
                        updates[dst_field] = field_value
        merged = {**_model_field_values(base_cfg), **updates}
        d["rope_parameters_cfg"] = target_cls.model_validate(
            {k: v for k, v in merged.items() if k in target_cls.model_fields}
        )
        return d

    @property
    def intermediate_size(self) -> int:
        return self.mlp_cfg.intermediate_size

    @intermediate_size.setter
    def intermediate_size(self, value: int) -> None:
        self.mlp_cfg = self.mlp_cfg.model_copy(update={"intermediate_size": value})

    @property
    def hidden_act(self) -> str:
        return self.mlp_cfg.hidden_act

    @hidden_act.setter
    def hidden_act(self, value: str) -> None:
        self.mlp_cfg = self.mlp_cfg.model_copy(update={"hidden_act": value})

    @property
    def mlp_bias(self) -> bool:
        return self.mlp_cfg.bias

    @mlp_bias.setter
    def mlp_bias(self, value: bool) -> None:
        self.mlp_cfg = self.mlp_cfg.model_copy(update={"bias": value})

    @property
    def swiglu_limit(self) -> float | None:
        return self.mlp_cfg.swiglu_limit

    @swiglu_limit.setter
    def swiglu_limit(self, value: float | None) -> None:
        self.mlp_cfg = self.mlp_cfg.model_copy(update={"swiglu_limit": value})

    @property
    def rms_norm_eps(self) -> float:
        return self.norm_cfg.eps

    @rms_norm_eps.setter
    def rms_norm_eps(self, value: float) -> None:
        self.norm_cfg = self.norm_cfg.model_copy(update={"eps": value})

    @property
    def rms_norm_type(self) -> Literal["default", "zero_centered"]:
        return self.norm_cfg.type

    @rms_norm_type.setter
    def rms_norm_type(self, value: Literal["default", "zero_centered"]) -> None:
        self.norm_cfg = self.norm_cfg.model_copy(update={"type": value})

    @property
    def rope_theta(self) -> float | None:
        """Get rope_theta from rope_parameters_cfg (backward compatibility)."""
        cfg = self.rope_parameters_cfg
        return cast(float | None, getattr(cfg, "rope_theta", None)) if cfg is not None else None

    @rope_theta.setter
    def rope_theta(self, value: float | None) -> None:
        """Set rope_theta and update rope_parameters_cfg (backward
        compatibility)."""
        cfg = self.rope_parameters_cfg
        if cfg is None:
            if value is not None:
                self.rope_parameters_cfg = DefaultRoPEConfig(rope_theta=value)
            return
        self.rope_parameters_cfg = cfg.model_copy(update={"rope_theta": value})

    @property
    def rope_scaling_cfg(self) -> RoPEConfig | None:
        """Get the active RoPE scaling config (backward compatibility)."""
        cfg = self.rope_parameters_cfg
        if cfg is None:
            return None
        if getattr(cfg, "rope_type", "default") == "default" and not bool(getattr(cfg, "use_fope", False)):
            return None
        return cfg

    @rope_scaling_cfg.setter
    def rope_scaling_cfg(self, value: object | None) -> None:
        """Set rope_scaling_cfg and update rope_parameters_cfg (backward
        compatibility)."""
        cfg = self.rope_parameters_cfg or DefaultRoPEConfig()
        if value is None:
            updates: dict[str, Any] = {
                name: None for name in cfg.model_fields if name not in ("rope_theta", "rope_type")
            }
            updates["rope_type"] = "default"
            updates["partial_rotary_factor"] = 1.0
            updates["truncate"] = False
            self.rope_parameters_cfg = cfg.model_copy(
                update={k: v for k, v in updates.items() if k in cfg.model_fields}
            )
            return
        to_rope_config = getattr(value, "to_rope_config", None)
        if callable(to_rope_config):
            converted = to_rope_config(rope_theta=self.rope_theta)
            if isinstance(converted, RoPEConfig):
                self.rope_parameters_cfg = converted
                return
        scaling_data = (
            value.model_dump()
            if isinstance(value, PydanticBaseModel)
            else dict(value)
            if isinstance(value, Mapping)
            else {}
        )
        updates = {}
        for src_field, field_value in scaling_data.items():
            dst_field = "rope_type" if src_field == "type" else src_field
            if dst_field in cfg.model_fields and field_value is not None:
                updates[dst_field] = field_value
        self.rope_parameters_cfg = cfg.model_copy(update={k: v for k, v in updates.items() if k in cfg.model_fields})

    @computed_field  # type: ignore[misc]
    @property
    def rope_scaling(self) -> dict[str, object] | None:
        """Get rope_scaling dict for HF compatibility."""
        cfg = self.rope_parameters_cfg
        if cfg is None:
            return None
        to_dict = getattr(cfg, "to_rope_scaling_dict", None)
        return cast(dict[str, object] | None, to_dict()) if callable(to_dict) else None

    def standardize_rope_params(self):
        # This method is for compatibility with transformers 5.x rope_utils
        # XTuner now use rope_parameters_cfg as the single source of truth for all RoPE-related settings.
        # No need to standardize rope parameters

        # function call stack(typical path):
        # xtuner.v1.module.rope.RotaryEmbedding.__init__ ->
        # self.rope_init_fn = _ROPE_INIT_FUNCTIONS[self.rope_type]（module/rope/rope.py 本地纯 PyTorch 实现）->
        # _rope_init_parameters(config) 读取 config.rope_parameters，保持 HF 兼容字典视图。
        pass

    @computed_field  # type: ignore[misc]
    @property
    def rope_parameters(self) -> dict[str, object] | None:
        """Get rope_parameters for HF compatibility."""
        cfg = self.rope_parameters_cfg
        if cfg is None:
            return None
        to_dict = getattr(cfg, "to_rope_parameters_dict", None)
        if callable(to_dict):
            return cast(dict[str, object] | None, to_dict())
        return {"rope_theta": self.rope_theta, "rope_type": "default", "partial_rotary_factor": 1.0}

    @computed_field
    def num_attention_heads(self) -> int:
        return self.attention.num_attention_heads

    @computed_field
    def num_key_value_heads(self) -> int:
        return getattr(self.attention, "num_key_value_heads", self.attention.num_attention_heads)

    @computed_field
    def head_dim(self) -> int:
        return self.attention.head_dim

    @computed_field
    def layers_type(self) -> list[Literal["full_attention", "sliding_attention", "linear_attention"]]:
        if not self.use_sliding_window:
            return ["full_attention"] * self.num_hidden_layers
        else:
            if self.max_window_layers is None:
                return ["sliding_attention"] * self.num_hidden_layers
            return [
                "sliding_attention" if i >= self.max_window_layers else "full_attention"
                for i in range(self.num_hidden_layers)
            ]

    def to_dense_mlp_config(self) -> DenseMLPConfig:
        """Return the dense FFN config carried by this model config."""
        return self.mlp_cfg.model_copy(update={"hidden_size": self.hidden_size})

    def to_rms_norm_config(self) -> RMSNormConfig:
        """Return the per-layer RMSNorm config carried by this model config."""
        return self.norm_cfg.model_copy(update={"hidden_size": self.hidden_size})

    def build_norm(self) -> RMSNorm:
        return self.to_rms_norm_config().build(op_cfg=self.op_cfg)

    def validate_mtp_config(self, mtp_config: DraftHeadConfig) -> None:
        """Hook for model-specific MTP topology validation (default no-op)."""
        return None

    def layer_config(
        self,
        layer_idx: int,
        layer_type: str = "default",
        *,
        is_moe: bool | None = None,
    ) -> StandardDecoderLayerConfig:
        """Assemble the declarative StandardDecoderLayerConfig for one decoder
        layer."""
        if is_moe is None:
            is_moe = False
        attention = self.linear_attention if layer_type == "linear_attention" else self.attention
        return StandardDecoderLayerConfig(
            attention=attention,
            norm_cfg=self.to_rms_norm_config(),
            mlp_cfg=None if is_moe else self.to_dense_mlp_config(),
        )

    def build_head(self) -> nn.Linear:
        """Build the output head from ``head_config``.

        Returns:
            nn.Linear: LMHead for "lm_head", ValueHead (out_features=1) for "value_head".
        """
        return self.head_config.build(self.hidden_size, self.vocab_size)

    @property
    def tie_head(self) -> bool:
        """Whether the current output head can share embedding weights."""
        return self.head_config.type == "lm_head" and self.tie_word_embeddings

    @model_validator(mode="after")
    def _untie_value_head(self) -> Self:
        # ``tie_word_embeddings`` is the single source of truth for weight tying;
        # a value head can never tie with the embeddings, so normalize it here.
        if self.head_config.type == "value_head" and self.tie_word_embeddings:
            log_rank0.info(
                "head_config.type='value_head' can never tie with the embeddings; "
                "normalizing tie_word_embeddings=True to False."
            )
            self.tie_word_embeddings = False
        return self

    def head_fp32(self, fsdp_cfg: FSDPConfig) -> bool:
        """Whether the output head runs in float32 under FSDP.

        A value head reads the dedicated ``fp32_value_head`` switch instead of
        ``fp32_lm_head``.
        """
        return fsdp_cfg.fp32_value_head if self.head_config.type == "value_head" else fsdp_cfg.fp32_lm_head


class MoEConfig(TransformerConfig):
    model_config = ConfigDict(arbitrary_types_allowed=True, extra="forbid")
    moe_ffn_cfg: MoEFFNConfig = Field(
        default_factory=lambda: MoEFFNConfig(moe_intermediate_size=0, n_routed_experts=0)
    )
    first_k_dense_replace: Annotated[int, Parameter(group="moe")] = 0
    ep_size: Annotated[int, Parameter(group="moe")] = 1
    expert_tp_size: Annotated[int, Parameter(group="moe")] = 1
    balancing_loss_cfg: BalancingLossConfig | None = BalancingLossConfig()
    z_loss_cfg: ZLossConfig | None = None
    return_router_results: bool = False
    freeze_routers: bool = False
    router_async_offload: bool = False
    aux_loss_cfg: AuxLossConfig | None = AuxLossConfig()
    # TODO: `FSDPConfig` should be model-specific; temporarily keep
    # `embed_reshard_after_forward` here until per-submodule FSDP config is supported.
    # Compose models call `self.embed_tokens` multiple times per step, so default to
    # keeping it unsharded after forward to avoid repeated all-gathers.
    embed_reshard_after_forward: bool = True

    @model_validator(mode="before")
    @classmethod
    def _fold_legacy_moe_kwargs(cls, data: Any) -> Any:
        return _fold_legacy_flat_component_kwargs(cls, data)

    @property
    def hidden_act(self) -> str:
        return self.moe_ffn_cfg.hidden_act

    @hidden_act.setter
    def hidden_act(self, value: str) -> None:
        self.mlp_cfg = self.mlp_cfg.model_copy(update={"hidden_act": value})
        self.moe_ffn_cfg = self.moe_ffn_cfg.model_copy(update={"hidden_act": value})

    @property
    def mlp_bias(self) -> bool:
        return self.moe_ffn_cfg.mlp_bias

    @mlp_bias.setter
    def mlp_bias(self, value: bool) -> None:
        self.mlp_cfg = self.mlp_cfg.model_copy(update={"bias": value})
        self.moe_ffn_cfg = self.moe_ffn_cfg.model_copy(update={"mlp_bias": value})

    @property
    def swiglu_limit(self) -> float | None:
        return self.moe_ffn_cfg.swiglu_limit

    @swiglu_limit.setter
    def swiglu_limit(self, value: float | None) -> None:
        self.mlp_cfg = self.mlp_cfg.model_copy(update={"swiglu_limit": value})
        self.moe_ffn_cfg = self.moe_ffn_cfg.model_copy(update={"swiglu_limit": value})

    @property
    def n_routed_experts(self) -> int:
        return self.moe_ffn_cfg.n_routed_experts

    @n_routed_experts.setter
    def n_routed_experts(self, value: int) -> None:
        self.moe_ffn_cfg = self.moe_ffn_cfg.model_copy(update={"n_routed_experts": value})

    @property
    def n_shared_experts(self) -> int:
        return self.moe_ffn_cfg.n_shared_experts

    @n_shared_experts.setter
    def n_shared_experts(self, value: int) -> None:
        self.moe_ffn_cfg = self.moe_ffn_cfg.model_copy(update={"n_shared_experts": value})

    @property
    def with_shared_expert_gate(self) -> bool:
        return self.moe_ffn_cfg.with_shared_expert_gate

    @with_shared_expert_gate.setter
    def with_shared_expert_gate(self, value: bool) -> None:
        self.moe_ffn_cfg = self.moe_ffn_cfg.model_copy(update={"with_shared_expert_gate": value})

    @property
    def num_experts_per_tok(self) -> int:
        return self.moe_ffn_cfg.num_experts_per_tok

    @num_experts_per_tok.setter
    def num_experts_per_tok(self, value: int) -> None:
        self.moe_ffn_cfg = self.moe_ffn_cfg.model_copy(update={"num_experts_per_tok": value})

    @property
    def moe_intermediate_size(self) -> int:
        return self.moe_ffn_cfg.moe_intermediate_size

    @moe_intermediate_size.setter
    def moe_intermediate_size(self, value: int) -> None:
        self.moe_ffn_cfg = self.moe_ffn_cfg.model_copy(update={"moe_intermediate_size": value})

    @property
    def hidden_factor(self) -> float:
        return self.moe_ffn_cfg.hidden_factor

    @hidden_factor.setter
    def hidden_factor(self, value: float) -> None:
        self.moe_ffn_cfg = self.moe_ffn_cfg.model_copy(update={"hidden_factor": value})

    @property
    def gate_bias(self) -> bool:
        return self.moe_ffn_cfg.gate_bias

    @gate_bias.setter
    def gate_bias(self, value: bool) -> None:
        self.moe_ffn_cfg = self.moe_ffn_cfg.model_copy(update={"gate_bias": value})

    @property
    def moe_bias(self) -> bool:
        return self.moe_ffn_cfg.moe_bias

    @moe_bias.setter
    def moe_bias(self, value: bool) -> None:
        self.moe_ffn_cfg = self.moe_ffn_cfg.model_copy(update={"moe_bias": value})

    @property
    def router(self) -> RouterConfig:
        router = self.moe_ffn_cfg.router_config
        if router is None:
            raise AttributeError("MoEConfig.router requires a router configuration")
        return router

    @router.setter
    def router(self, value: RouterConfig) -> None:
        self.moe_ffn_cfg = self.moe_ffn_cfg.model_copy(update={"router_config": value})

    @property
    def router_compute_dtype(self) -> Literal["float32", "native"]:
        return self.moe_ffn_cfg.router_compute_dtype

    @router_compute_dtype.setter
    def router_compute_dtype(self, value: Literal["float32", "native"]) -> None:
        self.moe_ffn_cfg = self.moe_ffn_cfg.model_copy(update={"router_compute_dtype": value})

    @property
    def moe_act_fn_cfg(self) -> MoEActFnConfig:
        return self.moe_ffn_cfg.moe_act_fn_cfg

    @moe_act_fn_cfg.setter
    def moe_act_fn_cfg(self, value: MoEActFnConfig) -> None:
        self.moe_ffn_cfg = self.moe_ffn_cfg.model_copy(update={"moe_act_fn_cfg": value})

    @property
    def dispatcher(self) -> Literal["deepep", "all2all", "agrs"] | None:
        return self.moe_ffn_cfg.dispatcher

    @dispatcher.setter
    def dispatcher(self, value: Literal["deepep", "all2all", "agrs"] | None) -> None:
        self.moe_ffn_cfg = self.moe_ffn_cfg.model_copy(update={"dispatcher": value})

    @property
    def act_in_fp32(self) -> bool:
        return self.moe_ffn_cfg.act_in_fp32

    @act_in_fp32.setter
    def act_in_fp32(self, value: bool) -> None:
        self.moe_ffn_cfg = self.moe_ffn_cfg.model_copy(update={"act_in_fp32": value})

    @property
    def router_projection_block_size(self) -> int:
        return self.moe_ffn_cfg.router_projection_block_size

    @router_projection_block_size.setter
    def router_projection_block_size(self, value: int) -> None:
        self.moe_ffn_cfg = self.moe_ffn_cfg.model_copy(update={"router_projection_block_size": value})

    @property
    def router_weight_in_activation(self) -> bool:
        return self.moe_ffn_cfg.router_weight_in_activation

    @router_weight_in_activation.setter
    def router_weight_in_activation(self, value: bool) -> None:
        self.moe_ffn_cfg = self.moe_ffn_cfg.model_copy(update={"router_weight_in_activation": value})

    @model_validator(mode="after")
    def _validate_critic_head(self) -> Self:
        """Reject MTP on value-head (critic) models."""
        if self.head_config.type == "value_head" and self.mtp_config is not None:
            raise ValueError("head_config.type='value_head' does not support MTP; set mtp_config=None")
        return self

    def to_moe_ffn_config(self) -> MoEFFNConfig:
        """Return the routed/shared expert FFN config carried by this model
        config."""
        return self.moe_ffn_cfg.model_copy(update={"hidden_size": self.hidden_size})

    def layer_config(
        self,
        layer_idx: int,
        layer_type: str = "default",
        *,
        is_moe: bool | None = None,
    ) -> StandardDecoderLayerConfig:
        if is_moe is None:
            is_moe = layer_idx >= self.first_k_dense_replace
        base = super().layer_config(layer_idx, layer_type, is_moe=is_moe)
        if not is_moe:
            return base
        return base.model_copy(update={"mlp_cfg": None, "moe_ffn_cfg": self.to_moe_ffn_config()})

    def build(self) -> Any:
        from xtuner.v1.model.core.backbone import MoE

        return MoE(self)


def is_float8_weight(tensor: torch.Tensor) -> bool:
    return isinstance(tensor, (WeightWithDynamicTilewiseFloat8CastTensor, WeightWithDynamicTensorWiseFloat8CastTensor))
