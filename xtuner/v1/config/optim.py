import re
import warnings
from abc import abstractmethod
from typing import Literal, Optional, Tuple

import torch.distributed as dist
from cyclopts import Parameter
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from typing_extensions import Annotated

from xtuner.v1.optim import AdamW, ConceptMuon, LocalDTensorAdamW, Muon, SwapAdamW
from xtuner.v1.optim.param_policy import collect_adamw_policies
from xtuner.v1.utils import get_logger
from xtuner.v1.utils.misc import clean_param_name


logger = get_logger()


def _resolve_param_overrides(model, trainable_params, overrides):
    resolved = {}
    for name, param in model.named_parameters(remove_duplicate=False):
        if param not in trainable_params:
            continue
        canonical_name = clean_param_name(name)
        for pattern, override in overrides.items():
            if not re.search(pattern, name) and not re.search(pattern, canonical_name):
                continue
            previous = resolved.get(param)
            if previous is None:
                resolved[param] = override
                break
            updates = {}
            for field in ("algorithm", "weight_decay"):
                value = getattr(override, field)
                previous_value = getattr(previous, field)
                if value is not None and previous_value is not None and value != previous_value:
                    raise ValueError(
                        f"Conflicting parameter overrides for shared parameter at {name!r}: "
                        f"{field}={previous_value!r} versus {value!r}"
                    )
                if previous_value is None:
                    updates[field] = value
            resolved[param] = previous.model_copy(update=updates)
            break
    return resolved


class OptimConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    lr: Annotated[float, Parameter(help="Learning rate for optimization")] = 1e-5
    max_grad_norm: Annotated[float, Parameter(help="Maximum gradient norm for gradient clipping")] = 1.0
    skip_grad_norm_threshold: Annotated[
        float | None, Parameter(help="Gradient norm threshold for skipping optimizer step.")
    ] = None
    offload_non_blocking: Annotated[
        bool,
        Parameter(help="Use non-blocking optimizer state copies to CPU. Disable for pageable host memory on CUDA."),
    ] = True
    fused_grad_clip: Annotated[
        bool,
        Parameter(help="Fold gradient clipping and finite checks into a fused optimizer step."),
    ] = False

    @abstractmethod
    def build(self, params):
        pass


class AdamWConfig(OptimConfig):
    weight_decay: Annotated[float, Parameter(help="Weight decay coefficient for L2 regularization")] = 0.01
    betas: Annotated[Tuple[float, float], Parameter(help="Beta coefficients for Adam optimizer")] = (0.9, 0.95)
    eps: Annotated[float, Parameter(help="Epsilon value for numerical stability in Adam optimizer")] = 1e-8
    embedding_weight_decay: Annotated[
        Optional[float],
        Parameter(help="Weight decay for embedding parameters. None uses weight_decay."),
    ] = None
    lm_head_weight_decay: Annotated[
        float | None,
        Field(ge=0, allow_inf_nan=False),
        Parameter(help="Weight decay for the LM head (including a tied embedding). None inherits existing policy."),
    ] = None
    one_d_weight_decay: Annotated[
        Optional[float],
        Parameter(help="Weight decay for 1D / bias parameters. None uses weight_decay."),
    ] = None
    foreach: Annotated[Optional[bool], Parameter(help="Use foreach implementation for AdamW")] = None
    fused: Annotated[Optional[bool], Parameter(help="Use fused implementation for AdamW")] = None
    local_dtensor_step: Annotated[
        bool,
        Parameter(help="Dispatch fused AdamW directly on DTensor local shards."),
    ] = False
    swap_optimizer: Annotated[Optional[bool], Parameter(help="Swap optimizer states to host memory.")] = False

    param_overrides: dict[str, "ParamOverride"] = Field(default_factory=dict)

    @field_validator("param_overrides")
    @classmethod
    def _validate_param_overrides(cls, overrides):
        for pattern, override in overrides.items():
            try:
                re.compile(pattern)
            except re.error as error:
                raise ValueError(f"Invalid parameter override pattern {pattern!r}: {error}") from error
            if override.algorithm not in (None, "adamw"):
                raise ValueError("AdamWConfig overrides must use AdamW")
        return overrides

    def build(self, model):
        if self.swap_optimizer and self.local_dtensor_step:
            raise ValueError("swap_optimizer and local_dtensor_step are mutually exclusive")

        params = [p for p in model.parameters() if p.requires_grad]

        trainable_parameters_names = model.trainable_parameters()
        trainable_names = [name for name, _ in trainable_parameters_names]
        untrainable_names = []
        num_total_requires_grad = 0
        num_total = 0
        for name, params_ in model.named_parameters():
            num_total += params_.numel()
            num_total_requires_grad += params_.numel() if name in trainable_names else 0
            if name not in trainable_names:
                untrainable_names.append(name)

        if dist.get_rank() == 0:
            logger.info(
                f"Total trainable parameters: {num_total_requires_grad / 1e6:.2f}M, total parameters: {num_total / 1e6:.2f}M"
            )
            logger.info(f"Untrainable parameters names: {untrainable_names}")
        lm_head_params = {
            p
            for name, p in model.named_parameters(remove_duplicate=False)
            if self.lm_head_weight_decay is not None and "lm_head" in name
        }
        policies = collect_adamw_policies(model)
        overrides = _resolve_param_overrides(model, set(params), self.param_overrides)
        if policies or overrides:
            if self.swap_optimizer or self.local_dtensor_step:
                policy_type = "Module AdamW policies" if policies else "Parameter overrides"
                raise ValueError(f"{policy_type} are not supported with swap_optimizer or local_dtensor_step")
            grouped = {}
            for name, param in model.named_parameters():
                if name not in trainable_names:
                    continue
                policy = policies.get(param)
                override = overrides.get(param)
                if override is not None and override.weight_decay is not None:
                    decay = override.weight_decay
                elif policy is not None:
                    decay = self.weight_decay if policy.group == "default" else policy.weight_decay
                elif param in lm_head_params:
                    decay = self.lm_head_weight_decay
                elif (
                    "embed_tokens" in name or name.endswith("embeddings.weight")
                ) and self.embedding_weight_decay is not None:
                    decay = self.embedding_weight_decay
                elif (param.ndim < 2 or param.numel() in param.shape) and self.one_d_weight_decay is not None:
                    decay = self.one_d_weight_decay
                else:
                    decay = self.weight_decay
                grouped.setdefault(decay, []).append(param)
            params = [{"params": parameters, "weight_decay": decay} for decay, parameters in grouped.items()]
        if (
            not policies
            and not overrides
            and (
                self.embedding_weight_decay is not None
                or self.one_d_weight_decay is not None
                or self.lm_head_weight_decay is not None
            )
        ):
            if self.swap_optimizer or self.local_dtensor_step:
                raise ValueError(
                    "embedding/1D weight decay split is not supported with swap_optimizer or local_dtensor_step"
                )
            embed_wd = self.weight_decay if self.embedding_weight_decay is None else self.embedding_weight_decay
            one_d_wd = self.weight_decay if self.one_d_weight_decay is None else self.one_d_weight_decay
            decay_params, embed_params, one_d_params, head_params = [], [], [], []
            for name, param in model.named_parameters():
                if name not in trainable_names:
                    continue
                is_embed = "embed_tokens" in name or name.endswith("embeddings.weight")
                is_1d = param.ndim < 2 or param.numel() in param.shape
                if param in lm_head_params:
                    head_params.append(param)
                elif is_embed:
                    embed_params.append(param)
                elif is_1d:
                    one_d_params.append(param)
                else:
                    decay_params.append(param)
            if dist.get_rank() == 0:
                logger.info(
                    "AdamW groups: "
                    f"decay={sum(param.numel() for param in decay_params)} wd={self.weight_decay}, "
                    f"embed={sum(param.numel() for param in embed_params)} wd={embed_wd}, "
                    f"one_d={sum(param.numel() for param in one_d_params)} wd={one_d_wd}"
                )
            param_groups = []
            if decay_params:
                param_groups.append({"params": decay_params, "weight_decay": self.weight_decay})
            if embed_params:
                param_groups.append({"params": embed_params, "weight_decay": embed_wd})
            if one_d_params:
                param_groups.append({"params": one_d_params, "weight_decay": one_d_wd})
            if head_params:
                param_groups.append({"params": head_params, "weight_decay": self.lm_head_weight_decay})
            optimizer = AdamW(
                param_groups,
                lr=self.lr,
                betas=self.betas,
                eps=self.eps,
                foreach=self.foreach,
                fused=self.fused,
            )
            optimizer.offload_non_blocking = self.offload_non_blocking
            return optimizer
        if self.swap_optimizer:
            if self.fused:
                raise ValueError("fused AdamW is not supported together with optimizer-state swapping")
            optimizer = SwapAdamW(
                params,
                lr=self.lr,
                betas=self.betas,
                eps=self.eps,
                weight_decay=self.weight_decay,
                foreach=self.foreach,
            )
            optimizer.offload_non_blocking = self.offload_non_blocking
            return optimizer
        if self.local_dtensor_step and self.fused is not True:
            raise ValueError("local_dtensor_step requires fused=True")
        optimizer_cls = LocalDTensorAdamW if self.local_dtensor_step else AdamW
        optimizer = optimizer_cls(
            params,
            lr=self.lr,
            betas=self.betas,
            eps=self.eps,
            weight_decay=self.weight_decay,
            foreach=self.foreach,
            fused=self.fused,
        )
        optimizer.offload_non_blocking = self.offload_non_blocking
        return optimizer


class ParamOverride(BaseModel):
    """Configure optimizer and decay for regex-selected parameters.

    ``MuonConfig.param_overrides`` and ``AdamWConfig.param_overrides`` map ordered regex patterns to these settings.
    AdamWConfig accepts only the AdamW algorithm and uses the same decay precedence. A pattern that matches no
    trainable parameter is silently ignored; fields set to None leave inherited settings unchanged.
    Patterns match both registered names and canonical names without checkpoint/compile wrapper components.

    Rule ordering:
        For each parameter name, the first matching pattern wins; later patterns are not evaluated for that name.
        Put exact rules before broad rules. Repeating the exact same key in a Python dict is different: Python keeps
        only the last value before ``MuonConfig`` can validate it.

    Inheritance and precedence:
        ``algorithm=None`` inherits the model's ``param_options`` algorithm when ``concept_muon=True`` and the model
        provides it, or an always-on module-owned AdamWPolicy. Otherwise the default shape/name classification is used: non-degenerate 2D parameters other than
        embeddings and the LM head use Muon; all other parameters use AdamW.

        ``weight_decay=None`` inherits the first available value in this highest-to-lowest priority order:

        1. The ``weight_decay`` in the matching ``param_overrides`` entry.
        2. Module-owned AdamWPolicy decay, or model ``param_options`` when ``concept_muon=True``.
        3. ``lm_head_weight_decay`` for AdamW LM-head parameters, including tied embedding weights.
        4. ``embedding_weight_decay`` for embeddings or ``one_d_weight_decay`` for 1D/bias parameters in AdamW groups.
        5. The global ``weight_decay`` (default ``0.1``).

        Different values at different priority levels are intentional overrides, not errors. In particular, a user
        override may replace the model or category decay without changing the algorithm.

    Shared parameters:
        Aliases of one tied parameter are resolved separately and then merged field by field. One alias may supply the
        algorithm while another supplies decay. Conflicting non-None values for either field raise ``ValueError``;
        aliases cannot select independent algorithms or decay values for the same parameter object. An explicit
        ``lm_head_weight_decay`` category default applies once to a tied head/embedding parameter and takes precedence
        over embedding/1D category defaults, regardless of alias registration order. It does not change the algorithm.

    Validation errors:
        ``ValueError`` (including Pydantic validation errors) is raised for the following configurations:

        - Nonempty legacy ``weight_decay_overrides`` together with nonempty ``param_overrides``. Legacy overrides used
          alone are normalized to ``param_overrides`` with ``algorithm=None``.
        - Conflicting algorithm or decay values from aliases of a shared parameter.
        - A user algorithm that differs from the model's ``param_options`` algorithm.
        - An AdamW parameter that matches both embedding and 1D categories when their explicitly configured decay
          values differ and no higher-priority decay applies.
        - An invalid regex, an algorithm other than ``"muon"`` or ``"adamw"``, or unknown override fields.
        - An explicit Muon assignment for a parameter with fewer than two dimensions. ``ConceptMuon`` additionally
          requires 2D parameters and rejects higher-rank tensors during optimizer construction.

    Example:
        .. code-block:: python

            optim_cfg = MuonConfig(
                weight_decay=0.1,
                embedding_weight_decay=0.0,
                one_d_weight_decay=0.0,
                param_overrides={
                    r"^projection\\.weight$": {"algorithm": "adamw", "weight_decay": 0.03},
                    r"^projection\\.": {"weight_decay": 0.2},
                },
            )

        Here ``projection.weight`` uses AdamW with decay ``0.03``. Other projection parameters, including its bias,
        inherit their default algorithm and use decay ``0.2``. Parameters outside ``projection`` are unchanged.

    Inspecting effective settings:
        Configuration validation does not print the resolved groups. To verify the actual algorithm and decay after
        all inheritance and overrides, inspect ``optimizer.param_groups`` directly:

        .. code-block:: python

            optimizer = optim_cfg.build(model)
            groups = {id(p): group for group in optimizer.param_groups for p in group["params"]}
            for name, param in model.named_parameters():
                group = groups[id(param)]
                print(name, group["algorithm"], group["weight_decay"])
    """

    model_config = ConfigDict(extra="forbid")
    algorithm: Annotated[
        Literal["muon", "adamw"] | None,
        Parameter(help="Optimizer algorithm. None inherits model metadata or default shape/name classification."),
    ] = None
    weight_decay: Annotated[
        float | None,
        Parameter(help="Weight decay override. None inherits model, category, then global defaults."),
    ] = None


AdamWConfig.model_rebuild()


class MuonConfig(OptimConfig):
    swap_optimizer: Annotated[
        bool, Parameter(help="Keep Muon momentum and AdamW momentum and variance in pinned host memory")
    ] = False
    ns_cuda_graph: Annotated[
        bool, Parameter(help="Replay native BF16 Newton-Schulz on CUDA using per-signature graphs")
    ] = False
    momentum_type: Annotated[
        Literal["classical", "ema"],
        Parameter(help="Muon momentum convention; classical preserves accumulated momentum"),
    ] = "classical"
    ns_coeff_type: Annotated[
        Literal["bf16_quintic_5", "fp16_polar_express_5"],
        Parameter(help="Five-step NS coefficient/precision recipe, independent of momentum"),
    ] = "bf16_quintic_5"
    fp32_update_scaling: Annotated[
        bool, Parameter(help="Apply shape/extra/LR scaling sequentially in FP32; False preserves existing arithmetic")
    ] = False
    ns_epsilon: Annotated[
        float | None,
        Field(gt=0, allow_inf_nan=False),
        Parameter(
            help="NS norm floor; None inherits eps for BF16 or 1e-7 for FP16 Polar Express; independent of AdamW"
        ),
    ] = None
    legacy_momentum_policy: Annotated[
        Literal["error", "convert"], Parameter(help="Explicit classical-to-EMA momentum checkpoint migration")
    ] = "error"
    concept_muon: Annotated[
        bool,
        Parameter(
            help="Use EMA momentum, quintic Newton-Schulz and model-owned projection split "
            "layouts (ConceptMuon); FP32 optimizer state is kept while parameters stay low-precision"
        ),
    ] = False
    weight_decay: Annotated[float, Parameter(help="Weight decay coefficient for L2 regularization")] = 0.1
    adamw_params_lr: Annotated[
        float | None, Parameter(help="LR for ordinary AdamW parameters, excluding embedding/head; None inherits lr")
    ] = Field(default=None, ge=0)
    adamw_params_weight_decay: Annotated[
        float | None,
        Parameter(help="Decay for ordinary AdamW parameters, excluding embedding/head; None inherits weight_decay"),
    ] = Field(default=None, ge=0)
    embed_lr: Annotated[float | None, Parameter(help="Embedding LR; None inherits lr")] = Field(default=None, ge=0)
    embed_weight_decay: Annotated[float | None, Parameter(help="Embedding decay; None inherits weight_decay")] = Field(
        default=None, ge=0
    )
    lm_head_lr: Annotated[
        float | None, Parameter(help="LM head LR; None inherits lr (no automatic dimension scaling)")
    ] = Field(default=None, ge=0)
    momentum: Annotated[float, Parameter(help="Momentum coefficients for Muon optimizer")] = 0.95
    betas: Annotated[Tuple[float, float], Parameter(help="Beta coefficients for AdamW optimizer")] = (0.9, 0.95)
    eps: Annotated[float, Parameter(help="Epsilon value for numerical stability in Muon optimizer")] = 1e-8
    adjust_lr: Annotated[
        Literal["rms_norm", "spectral_norm", "none"], Parameter(help="Method for adjusting lr in Muon")
    ] = "rms_norm"
    use_triton: Annotated[
        bool, Parameter(help="Use the Triton Newton-Schulz kernel for Muon; faster on large matrices")
    ] = False
    remainder_strategy: Annotated[
        Literal["agrs", "pad_all2all", "ragged_all_to_all"],
        Parameter(help="Communication strategy for Muon parameter batches smaller than the FSDP group size"),
    ] = "pad_all2all"
    extra_scale_factor: Annotated[
        float,
        Parameter(help="Multiplier for rms_norm: scale * sqrt(max(rows, cols)); 0.2 keeps the historical RMS ratio."),
    ] = 0.2
    enable_all2all: Annotated[
        bool, Parameter(help="Allow all-to-all comm strategy; set False on topologies where all-to-all is unreliable")
    ] = True
    clip_grad_mode: Annotated[
        Literal["all", "adamw_only"],
        Parameter(help="Gradient clipping policy: clip all parameters or only the AdamW parameter groups"),
    ] = "adamw_only"
    adamw_foreach: Annotated[
        bool, Parameter(help="Use foreach updates for parameters handled by Muon's AdamW fallback")
    ] = True
    nesterov: Annotated[bool, Parameter(help="Use Nesterov momentum in Muon updates")] = True
    embedding_weight_decay: Annotated[
        float | None,
        Parameter(help="Default weight decay for embedding parameters; param_overrides takes precedence."),
    ] = None
    lm_head_weight_decay: Annotated[
        float | None,
        Parameter(
            help="Default decay for AdamW LM-head parameters, including tied embeddings. None keeps existing defaults; "
            "parameter overrides and model metadata take precedence."
        ),
    ] = None
    one_d_weight_decay: Annotated[
        float | None,
        Parameter(help="Default weight decay for 1D / bias parameters; param_overrides takes precedence."),
    ] = None
    param_overrides: Annotated[
        dict[str, ParamOverride],
        Parameter(
            help="Ordered regex-to-algorithm/weight-decay overrides. First match per name wins; "
            "see ParamOverride for inheritance, conflict rules, and resolved-group inspection."
        ),
    ] = {}

    @model_validator(mode="before")
    @classmethod
    def _normalize_config(cls, data):
        if isinstance(data, dict):
            if "numerical_version" in data:
                data = dict(data)
                version = data.pop("numerical_version")
                if version not in ("legacy", "qwen3_v2"):
                    raise ValueError(f"Unknown saved Muon numerical version: {version!r}")
                previous = {
                    "momentum_type": "ema" if version == "qwen3_v2" else "classical",
                    "ns_coeff_type": "fp16_polar_express_5" if version == "qwen3_v2" else "bf16_quintic_5",
                    "fp32_update_scaling": version == "qwen3_v2",
                }
                for key, value in previous.items():
                    if key in data and data[key] != value:
                        raise ValueError(f"Saved numerical_version conflicts with {key}")
                    data[key] = value
                if version == "legacy":
                    data.pop("ns_epsilon", None)  # The old default recipe ignored this field.
                warnings.warn(
                    "numerical_version is deprecated; use momentum_type, ns_coeff_type and fp32_update_scaling",
                    DeprecationWarning,
                    stacklevel=2,
                )
            legacy_overrides = data.get("weight_decay_overrides")
            if legacy_overrides:
                if data.get("param_overrides"):
                    raise ValueError("weight_decay_overrides and param_overrides cannot be used together")
                data = {
                    **data,
                    "param_overrides": {
                        pattern: {"weight_decay": decay} for pattern, decay in legacy_overrides.items()
                    },
                }
            if "weight_decay_overrides" in data:
                data = {key: value for key, value in data.items() if key != "weight_decay_overrides"}
            # The split-projection layout expects Muon-group gradients to be clipped
            # together with the AdamW groups; keep the historical default otherwise.
            if data.get("concept_muon") and "clip_grad_mode" not in data:
                data = {**data, "clip_grad_mode": "all"}
        return data

    @model_validator(mode="after")
    def _check_muon_options(self):
        if self.momentum_type == "ema" and not 0 <= self.momentum < 1:
            raise ValueError("EMA momentum requires momentum in [0, 1)")
        if self.concept_muon and (
            self.momentum_type != "classical" or self.ns_coeff_type != "bf16_quintic_5" or self.fp32_update_scaling
        ):
            raise ValueError("concept_muon has its own numerical recipe and cannot select named Muon options")
        return self

    @field_validator("param_overrides")
    @classmethod
    def _validate_param_override_patterns(cls, overrides):
        for pattern in overrides:
            try:
                re.compile(pattern)
            except re.error as error:
                raise ValueError(f"Invalid parameter override pattern {pattern!r}: {error}") from error
        return overrides

    def _resolve_param_overrides(self, model, trainable_params):
        return _resolve_param_overrides(model, trainable_params, self.param_overrides)

    def build(self, model):
        trainable_parameters_names = model.trainable_parameters()
        trainable_names = {name for name, _ in trainable_parameters_names}
        trainable_params = {param for _, param in trainable_parameters_names}

        muon_split_sizes = {}
        muon_qkv_split_shapes = {}
        metadata = {}
        if self.concept_muon:
            provider = getattr(model, "get_muon_metadata", None)
            if callable(provider):
                metadata = provider()
                muon_split_sizes.update(metadata.get("split_sizes", {}))
        param_options = dict(metadata.get("param_options", {}))
        param_overrides = self._resolve_param_overrides(model, trainable_params)
        # The usual named_parameters() iteration deduplicates tied weights.
        lm_head_params = set()
        if self.lm_head_weight_decay is not None:
            lm_head_params = {p for name, p in model.named_parameters(remove_duplicate=False) if "lm_head" in name}

        for parameter, policy in collect_adamw_policies(model).items():
            options = {
                "algorithm": "adamw",
                "weight_decay": self.weight_decay if policy.group == "default" else policy.weight_decay,
            }
            previous = param_options.get(parameter)
            if previous is not None and (
                previous.get("algorithm") not in (None, "adamw")
                or previous.get("weight_decay") not in (None, options["weight_decay"])
            ):
                raise ValueError("Conflicting explicit optimizer policies for one parameter")
            param_options[parameter] = options
        explicit_adamw_params = {}
        expert_counts = {}
        registered_parameters = set(model.parameters())
        for module in model.modules():
            provider = getattr(module, "get_muon_expert_counts", None)
            if callable(provider):
                for parameter, count in provider().items():
                    if parameter not in registered_parameters:
                        raise ValueError("Muon expert counts refer to an unregistered parameter")
                    if not isinstance(count, int) or isinstance(count, bool) or count < 1:
                        raise ValueError("Muon expert counts must be positive integers")
                    if parameter in expert_counts and expert_counts[parameter] != count:
                        raise ValueError("Conflicting expert counts for one parameter")
                    expert_counts[parameter] = count
            get_muon_split_sizes = getattr(module, "get_muon_split_sizes", None)
            if callable(get_muon_split_sizes):
                muon_split_sizes.update(get_muon_split_sizes())
            get_muon_qkv_split_shapes = getattr(module, "get_muon_qkv_split_shapes", None)
            if callable(get_muon_qkv_split_shapes):
                muon_qkv_split_shapes.update(get_muon_qkv_split_shapes())

        untrainable_names = []
        num_total = 0
        num_total_requires_grad = 0
        num_muon_regular = 0
        num_muon_moe = 0
        num_adamw = 0

        num_experts: int
        if hasattr(model.config, "text_config"):
            num_experts = getattr(model.config.text_config, "n_routed_experts", 1) or 1
        else:
            num_experts = getattr(model.config, "n_routed_experts", 1) or 1

        is_moe_model = num_experts > 1

        # Expert parameter patterns for MoE models
        # Note: fused_w1w3 contains both w1 and w3 weights, so num_experts = 2 * n_routed_experts
        fused_w1w3_patterns = ("fused_w1w3",)
        other_expert_patterns = ("fused_w2", "fused_w1", "fused_w3")

        # Separate Muon params into regular and MoE expert params
        # fused_w1w3 has 2 * num_experts (w1 and w3 each have num_experts)
        # other expert params have num_experts
        muon_params_regular = []
        muon_params_moe_fused_w1w3 = {}  # actual split count -> parameters
        muon_params_moe_other = {}  # actual split count -> parameters
        adamw_params = []
        adamw_embed_params = []
        adamw_1d_params = []

        weight_decays = {}
        learning_rates = {}
        embed_decay = (
            self.embedding_weight_decay if self.embedding_weight_decay is not None else self.embed_weight_decay
        )

        for name, p in model.named_parameters():
            n = p.numel()
            num_total += n
            if name not in trainable_names:
                untrainable_names.append(name)
                continue

            num_total_requires_grad += n
            options = param_options.get(p, {})
            algorithm = options.get("algorithm")
            if algorithm not in (None, "muon", "adamw"):
                raise ValueError(f"Invalid optimizer algorithm {algorithm!r} for {name!r} in model metadata")
            override = param_overrides.get(p)
            if override is not None and override.algorithm is not None:
                if algorithm is not None and override.algorithm != algorithm:
                    raise ValueError(
                        f"Conflicting optimizer algorithms for {name!r}: model metadata specifies "
                        f"{algorithm!r}, parameter override specifies {override.algorithm!r}"
                    )
                algorithm = override.algorithm

            decay = options.get("weight_decay")
            if override is not None and override.weight_decay is not None:
                decay = override.weight_decay
            if algorithm == "muon":
                if p.ndim < 2:
                    raise ValueError(
                        f"Cannot use Muon for {name!r} with shape {tuple(p.shape)}; "
                        "Muon requires at least 2D parameters"
                    )
                is_muon_tensor = True
            elif algorithm == "adamw":
                is_muon_tensor = False
            else:
                # By default, Muon only applies to non-degenerate 2D matrices. Higher-rank
                # tensors and effectively-1D tensors use AdamW unless explicitly overridden.
                is_muon_tensor = (
                    p.ndim == 2 and "embed_tokens" not in name and "lm_head" not in name and p.numel() not in p.shape
                )

            is_lm_head = not is_muon_tensor and p in lm_head_params
            if decay is None and is_lm_head:
                decay = self.lm_head_weight_decay
            if decay is not None:
                weight_decays[p] = decay

            is_embed = "embed_tokens" in name or name.endswith("embeddings.weight")
            if not is_muon_tensor:
                if is_embed:
                    group_lr = self.embed_lr
                elif "lm_head" in name:
                    group_lr = self.lm_head_lr
                else:
                    group_lr = self.adamw_params_lr
                if group_lr is not None:
                    learning_rates[p] = group_lr
            is_1d = p.ndim < 2 or p.numel() in p.shape
            if (
                not is_muon_tensor
                and not is_lm_head
                and is_embed
                and is_1d
                and embed_decay is not None
                and self.one_d_weight_decay is not None
                and embed_decay != self.one_d_weight_decay
            ):
                raise ValueError(
                    f"Conflicting weight decay defaults for {name!r}: it matches both embedding "
                    f"({embed_decay}) and 1D ({self.one_d_weight_decay}) defaults"
                )

            if p in param_options and algorithm == "adamw":
                if decay is None:
                    if embed_decay is not None and is_embed:
                        decay = embed_decay
                    elif self.one_d_weight_decay is not None and is_1d:
                        decay = self.one_d_weight_decay
                    else:
                        decay = self.weight_decay
                explicit_adamw_params.setdefault(decay, []).append(p)
                num_adamw += n
                continue

            if is_muon_tensor:
                if (is_moe_model or p in expert_counts) and any(pattern in name for pattern in fused_w1w3_patterns):
                    splits = expert_counts.get(p, 2 * num_experts)
                    muon_params_moe_fused_w1w3.setdefault(splits, []).append(p)
                    num_muon_moe += n
                    if dist.get_rank() == 0:
                        logger.info(f"Muon moe param: [{name}]: shape = {p.shape}")
                elif p in expert_counts or (
                    is_moe_model and any(pattern in name for pattern in other_expert_patterns)
                ):
                    splits = expert_counts.get(p, num_experts)
                    muon_params_moe_other.setdefault(splits, []).append(p)
                    num_muon_moe += n
                    if dist.get_rank() == 0:
                        logger.info(f"Muon moe param: [{name}]: shape = {p.shape}")
                else:
                    muon_params_regular.append(p)
                    num_muon_regular += n
                    if dist.get_rank() == 0:
                        logger.info(f"Muon regular param: [{name}]: shape = {p.shape}")
            else:
                if embed_decay is not None and is_embed:
                    adamw_embed_params.append(p)
                elif self.one_d_weight_decay is not None and is_1d:
                    adamw_1d_params.append(p)
                else:
                    adamw_params.append(p)
                num_adamw += n
                if dist.get_rank() == 0:
                    logger.info(f"AdamW param: [{name}]: shape = {p.shape}")

        # Build parameter groups
        clip_muon_grad = self.clip_grad_mode == "all"
        param_groups = []
        if muon_params_regular:
            param_groups.append(dict(params=muon_params_regular, clip_grad=clip_muon_grad))
        # fused_w1w3: w1 and w3 are fused, so num_experts = 2 * n_routed_experts
        for splits, parameters in muon_params_moe_fused_w1w3.items():
            param_groups.append(
                dict(
                    params=parameters,
                    num_experts=splits,
                    clip_grad=clip_muon_grad,
                )
            )
        # Other expert params: num_experts = n_routed_experts
        for splits, parameters in muon_params_moe_other.items():
            param_groups.append(dict(params=parameters, num_experts=splits, clip_grad=clip_muon_grad))
        if adamw_embed_params:
            param_groups.append(
                dict(
                    params=adamw_embed_params,
                    algorithm="adamw",
                    clip_grad=True,
                    adamw_foreach=self.adamw_foreach,
                    weight_decay=embed_decay,
                )
            )
        if adamw_1d_params:
            param_groups.append(
                dict(
                    params=adamw_1d_params,
                    algorithm="adamw",
                    clip_grad=True,
                    adamw_foreach=self.adamw_foreach,
                    weight_decay=self.one_d_weight_decay,
                )
            )
        if adamw_params:
            param_groups.append(
                dict(
                    params=adamw_params,
                    algorithm="adamw",
                    clip_grad=True,
                    adamw_foreach=self.adamw_foreach,
                    weight_decay=self.adamw_params_weight_decay
                    if self.adamw_params_weight_decay is not None
                    else self.weight_decay,
                )
            )

        # Sanity check: ensure all trainable parameters are assigned to optimizer
        for decay, parameters in explicit_adamw_params.items():
            param_groups.append(
                dict(
                    params=parameters,
                    algorithm="adamw",
                    clip_grad=True,
                    adamw_foreach=self.adamw_foreach,
                    weight_decay=decay,
                )
            )

        if weight_decays:
            resolved_param_groups = []
            for group in param_groups:
                params_by_decay = {}
                for p in group["params"]:
                    decay = weight_decays.get(p, group.get("weight_decay", self.weight_decay))
                    params_by_decay.setdefault(decay, []).append(p)
                for decay, parameters in params_by_decay.items():
                    resolved_param_groups.append({**group, "params": parameters, "weight_decay": decay})
            param_groups = resolved_param_groups

        if learning_rates:
            resolved_param_groups = []
            for group in param_groups:
                if group.get("algorithm") != "adamw":
                    resolved_param_groups.append(group)
                    continue
                params_by_lr = {}
                for p in group["params"]:
                    lr = learning_rates.get(p, group.get("lr", self.lr))
                    params_by_lr.setdefault(lr, []).append(p)
                for lr, parameters in params_by_lr.items():
                    resolved_param_groups.append({**group, "params": parameters, "lr": lr})
            param_groups = resolved_param_groups

        total_assigned = sum(len(group["params"]) for group in param_groups)
        total_trainable = len(trainable_names)
        assert total_assigned == total_trainable, (
            f"Parameter assignment mismatch: {total_assigned} assigned vs {total_trainable} trainable. "
            f"Some parameters may have their gradients not zeroed by optimizer.zero_grad()."
        )

        if dist.get_rank() == 0:
            logger.info(
                f"Total trainable parameters: {num_total_requires_grad / 1e6:.2f}M, total parameters: {num_total / 1e6:.2f}M"
            )
            if is_moe_model:
                logger.info(
                    f"Muon params: {(num_muon_regular + num_muon_moe) / 1e6:.2f}M "
                    f"(regular: {num_muon_regular / 1e6:.2f}M, MoE expert: {num_muon_moe / 1e6:.2f}M), "
                    f"AdamW params: {num_adamw / 1e6:.2f}M (counts by numel)"
                )
                logger.info(
                    f"Detected MoE model with {num_experts} routed experts, "
                    f"fused_w1w3 uses num_experts={2 * num_experts} (w1+w3), "
                    f"other expert params use num_experts={num_experts}"
                )
            else:
                logger.info(
                    f"Muon params: {num_muon_regular / 1e6:.2f}M, AdamW params: {num_adamw / 1e6:.2f}M (counts by numel)"
                )
            logger.info(f"Untrainable parameters names: {untrainable_names}")

        optimizer_cls = ConceptMuon if self.concept_muon else Muon
        optimizer_kwargs = {}
        if self.concept_muon:
            optimizer_kwargs["muon_adamw_ranges"] = metadata.get("adamw_ranges", {})
        optimizer = optimizer_cls(
            param_groups,
            lr=self.lr,
            mu=self.momentum,
            betas=self.betas,
            weight_decay=self.weight_decay,
            nesterov=self.nesterov,
            flatten=True,
            adjust_lr=self.adjust_lr,
            extra_scale_factor=self.extra_scale_factor,
            use_triton=self.use_triton,
            epsilon=self.eps,
            enable_all2all=self.enable_all2all,
            remainder_strategy=self.remainder_strategy,
            swap_optimizer=self.swap_optimizer,
            muon_split_sizes=muon_split_sizes,
            **optimizer_kwargs,
        )
        optimizer.offload_non_blocking = self.offload_non_blocking
        return optimizer


class LRConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    lr_type: Annotated[
        Literal["cosine", "linear", "constant", "wsd", "wsd_minus_sqrt"],
        Parameter(help="Type of learning rate schedule; wsd retains the cosine tail"),
    ] = "constant"
    initial_step: Annotated[
        Literal[0, 1],
        Parameter(
            help="Schedule position used by the first update; 0 preserves existing schedules, 1 starts at peak/warmup"
        ),
    ] = 0
    warmup_ratio: Annotated[float, Parameter(help="Ratio of warmup steps to total training steps")] = 0.03
    lr_min: Annotated[float, Parameter(help="Minimum learning rate for optimization")] = 1e-6

    warmup_steps: Annotated[int | None, Parameter(help="Explicit warmup updates; overrides warmup_ratio")] = None
    decay_steps: Annotated[int | None, Parameter(help="Full LR schedule updates, independent of run length")] = None
    wsd_decay_steps: Annotated[int | None, Parameter(help="Number of updates in the WSD decay tail")] = None
    wsd_min_lr_ratio: Annotated[
        float, Parameter(help="Terminal fraction of each peak LR for wsd_minus_sqrt only; lr_min is unused")
    ] = 0.1
