from abc import abstractmethod
from typing import Any, Literal, Optional, Tuple

import torch.distributed as dist
from cyclopts import Parameter
from pydantic import BaseModel, ConfigDict, Field
from torch import Tensor
from typing_extensions import Annotated

from xtuner.v1.optim import AdamW, Muon, Optimizer, SwapAdamW
from xtuner.v1.optim.muon import muon_state_bytes
from xtuner.v1.utils import get_logger


logger = get_logger()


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

    @abstractmethod
    def build(self, params) -> Optimizer:
        pass


class AdamWConfig(OptimConfig):
    weight_decay: Annotated[float, Parameter(help="Weight decay coefficient for L2 regularization")] = 0.01
    betas: Annotated[Tuple[float, float], Parameter(help="Beta coefficients for Adam optimizer")] = (0.9, 0.95)
    eps: Annotated[float, Parameter(help="Epsilon value for numerical stability in Adam optimizer")] = 1e-8
    foreach: Annotated[Optional[bool], Parameter(help="Use foreach implementation for AdamW")] = None
    swap_optimizer: Annotated[Optional[bool], Parameter(help="Swap optimizer states to host memory.")] = False

    def build(self, model) -> Optimizer:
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
        if self.swap_optimizer:
            return SwapAdamW(
                params,
                lr=self.lr,
                betas=self.betas,
                eps=self.eps,
                weight_decay=self.weight_decay,
                foreach=self.foreach,
            )
        optimizer = AdamW(
            params, lr=self.lr, betas=self.betas, eps=self.eps, weight_decay=self.weight_decay, foreach=self.foreach
        )
        optimizer.offload_non_blocking = self.offload_non_blocking
        return optimizer


class MuonConfig(OptimConfig):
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
    lm_head_weight_decay: Annotated[float | None, Parameter(help="LM head decay; None inherits weight_decay")] = Field(
        default=None, ge=0
    )
    momentum: Annotated[float, Parameter(help="Momentum coefficients for Muon optimizer")] = 0.95
    nesterov: Annotated[bool, Parameter(help="Use Nesterov momentum for Muon updates")] = True
    betas: Annotated[Tuple[float, float], Parameter(help="Beta coefficients for AdamW optimizer")] = (0.9, 0.95)
    eps: Annotated[float, Parameter(help="Epsilon value for numerical stability in Muon optimizer")] = 1e-8
    adjust_lr: Annotated[
        Literal["rms_norm", "spectral_norm", "none"], Parameter(help="Method for adjusting lr in Muon")
    ] = "rms_norm"
    use_triton: Annotated[
        bool, Parameter(help="Use the Triton Newton-Schulz kernel for Muon; faster on large matrices")
    ] = False
    enable_all2all: Annotated[
        bool, Parameter(help="Allow all-to-all comm strategy; set False on topologies where all-to-all is unreliable")
    ] = True
    remainder_strategy: Annotated[
        Literal["agrs", "pad_all2all", "ragged_all_to_all"],
        Parameter(help="Communication strategy for Muon parameter batches smaller than the FSDP group size"),
    ] = "pad_all2all"
    clip_grad_mode: Annotated[
        Literal["all", "adamw_only"],
        Parameter(help="Gradient clipping policy: clip all parameters or only the AdamW parameter groups"),
    ] = "adamw_only"
    swap_optimizer: Annotated[
        bool, Parameter(help="Keep Muon momentum and AdamW momentum and variance in pinned host memory")
    ] = False
    swap_optimizer_bytes: Annotated[
        Optional[int],
        Parameter(
            help="With swap_optimizer, keep on the host only the state of the largest parameters until it adds up "
            "to at least this many bytes; the rest stays on the device. None keeps all of it on the host"
        ),
    ] = None
    moe_gate_up_joint: Annotated[
        bool,
        Parameter(help="Orthogonalize each expert's fused gate and up projections as one matrix (default: two)"),
    ] = False
    split_fused_projections: Annotated[
        bool,
        Parameter(
            help="Orthogonalize the blocks a module declares in get_muon_split_sizes (per head, group or stream) "
            "separately; False takes every fused projection as one matrix"
        ),
    ] = True

    def build(self, model) -> Optimizer:
        trainable_parameters_names = model.trainable_parameters()
        trainable_names = {name for name, _ in trainable_parameters_names}

        # The blocks the modules declare for their fused projections; off, each fused projection is one matrix
        muon_split_sizes = {}
        if self.split_fused_projections:
            for module in model.modules():
                get_muon_split_sizes = getattr(module, "get_muon_split_sizes", None)
                if callable(get_muon_split_sizes):
                    muon_split_sizes.update(get_muon_split_sizes())

        # Parameters a module keeps in two dimensions without being one matrix, such as a lookup
        # table or per-channel gains: they take AdamW, as the embeddings do.
        muon_excluded: set[Tensor] = set()
        muon_roles: dict[Tensor, Literal["embedding", "matrix"]] = {}
        for module in model.modules():
            get_muon_excluded_params = getattr(module, "get_muon_excluded_params", None)
            if callable(get_muon_excluded_params):
                muon_excluded.update(get_muon_excluded_params())
            get_muon_param_roles = getattr(module, "get_muon_param_roles", None)
            if callable(get_muon_param_roles):
                muon_roles.update(get_muon_param_roles())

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

        # Submodules (e.g. DeepSeek-V4.1 DSpark `mtp.*` stages with 128 experts alongside a 384-expert
        # backbone) may declare their own `num_routed_experts` on each `GroupedLinear`.
        param_num_experts: dict[Tensor, int] = {}
        for module in model.modules():
            mod_experts = getattr(module, "num_routed_experts", None)
            if isinstance(mod_experts, int) and mod_experts > 1:
                for _, mod_param in module.named_parameters(recurse=False):
                    param_num_experts[mod_param] = mod_experts

        is_moe_model = num_experts > 1 or bool(param_num_experts)

        # Expert parameter patterns for MoE models
        # Note: fused_w1w3 contains both w1 and w3 weights: two matrices per expert by default, one
        # when ``moe_gate_up_joint`` is set
        fused_w1w3_patterns = ("fused_w1w3",)
        other_expert_patterns = ("fused_w2", "fused_w1", "fused_w3")

        # Separate Muon params into regular and MoE expert params grouped by their actual expert count
        muon_params_regular = []
        muon_params_moe_fused_w1w3: dict[int, list[Tensor]] = {}
        muon_params_moe_other: dict[int, list[Tensor]] = {}
        adamw_params = []
        embed_params = []
        lm_head_params = []

        for name, p in model.named_parameters():
            n = p.numel()
            num_total += n
            if name in trainable_names:
                num_total_requires_grad += n
                # 模块可标明词表查找和单输出投影的角色。其余参数沿用原有的名称与形状规则。
                role = muon_roles.get(p)
                is_embedding = role == "embedding" or "embed_tokens" in name
                is_muon_tensor = (
                    p not in muon_excluded
                    and p.ndim == 2
                    and not is_embedding
                    and "lm_head" not in name
                    and (role == "matrix" or p.numel() not in p.shape)
                )
                if is_muon_tensor:
                    p_experts = param_num_experts.get(p, num_experts)
                    if is_moe_model and p_experts > 1 and any(pattern in name for pattern in fused_w1w3_patterns):
                        muon_params_moe_fused_w1w3.setdefault(p_experts, []).append(p)
                        num_muon_moe += n
                        if dist.get_rank() == 0:
                            logger.info(f"Muon moe param (experts={p_experts}): [{name}]: shape = {p.shape}")
                    elif is_moe_model and p_experts > 1 and any(pattern in name for pattern in other_expert_patterns):
                        muon_params_moe_other.setdefault(p_experts, []).append(p)
                        num_muon_moe += n
                        if dist.get_rank() == 0:
                            logger.info(f"Muon moe param (experts={p_experts}): [{name}]: shape = {p.shape}")
                    else:
                        muon_params_regular.append(p)
                        num_muon_regular += n
                        if dist.get_rank() == 0:
                            logger.info(f"Muon regular param: [{name}]: shape = {p.shape}")
                else:
                    if is_embedding:
                        embed_params.append(p)
                    elif "lm_head" in name:
                        lm_head_params.append(p)
                    else:
                        adamw_params.append(p)
                    num_adamw += n
                    if dist.get_rank() == 0:
                        logger.info(f"AdamW param: [{name}]: shape = {p.shape}")
            else:
                untrainable_names.append(name)

        # Build parameter groups
        clip_muon_grad = self.clip_grad_mode == "all"
        param_groups: list[dict[str, Any]] = []
        if muon_params_regular:
            param_groups.append(dict(params=muon_params_regular, clip_grad=clip_muon_grad))
        # fused_w1w3 stacks each expert's w1 and w3: two matrices per expert, or one per expert when
        # ``moe_gate_up_joint`` is set, which is what AutoModel's Muon does.
        for group_experts, group_params in muon_params_moe_fused_w1w3.items():
            fused_w1w3_num_experts = group_experts if self.moe_gate_up_joint else 2 * group_experts
            param_groups.append(
                dict(
                    params=group_params,
                    num_experts=fused_w1w3_num_experts,
                    clip_grad=clip_muon_grad,
                )
            )
        # Other expert params: num_experts = routed expert count of that MoE block
        for group_experts, group_params in muon_params_moe_other.items():
            param_groups.append(dict(params=group_params, num_experts=group_experts, clip_grad=clip_muon_grad))
        if adamw_params:
            param_groups.append(
                dict(
                    params=adamw_params,
                    algorithm="adamw",
                    clip_grad=True,
                    lr=self.lr if self.adamw_params_lr is None else self.adamw_params_lr,
                    weight_decay=self.weight_decay
                    if self.adamw_params_weight_decay is None
                    else self.adamw_params_weight_decay,
                )
            )
        if embed_params:
            param_groups.append(
                dict(
                    params=embed_params,
                    algorithm="adamw",
                    clip_grad=True,
                    lr=self.lr if self.embed_lr is None else self.embed_lr,
                    weight_decay=self.weight_decay if self.embed_weight_decay is None else self.embed_weight_decay,
                )
            )
        if lm_head_params:
            param_groups.append(
                dict(
                    params=lm_head_params,
                    algorithm="adamw",
                    clip_grad=True,
                    lr=self.lr if self.lm_head_lr is None else self.lm_head_lr,
                    weight_decay=self.weight_decay if self.lm_head_weight_decay is None else self.lm_head_weight_decay,
                )
            )

        # Sanity check: ensure all trainable parameters are assigned to optimizer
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
                distinct_experts = sorted(set(muon_params_moe_fused_w1w3) | set(muon_params_moe_other)) or [
                    num_experts
                ]
                if len(distinct_experts) == 1:
                    single_experts = distinct_experts[0]
                    single_fused = single_experts if self.moe_gate_up_joint else 2 * single_experts
                    logger.info(
                        f"Detected MoE model with {single_experts} routed experts, "
                        f"fused_w1w3 uses num_experts={single_fused}"
                        f"{' (gate and up as one matrix)' if self.moe_gate_up_joint else ' (w1+w3)'}, "
                        f"other expert params use num_experts={single_experts}"
                    )
                else:
                    logger.info(
                        f"Detected MoE model with expert group sizes {distinct_experts} "
                        f"(moe_gate_up_joint={self.moe_gate_up_joint})"
                    )
            else:
                logger.info(
                    f"Muon params: {num_muon_regular / 1e6:.2f}M, AdamW params: {num_adamw / 1e6:.2f}M (counts by numel)"
                )
            if not self.split_fused_projections:
                logger.info("Fused projections are orthogonalized whole (split_fused_projections=False)")
            logger.info(f"Untrainable parameters names: {untrainable_names}")

        optimizer = Muon(
            param_groups,
            lr=self.lr,
            mu=self.momentum,
            betas=self.betas,
            weight_decay=self.weight_decay,
            nesterov=self.nesterov,
            flatten=True,
            adjust_lr=self.adjust_lr,
            use_triton=self.use_triton,
            epsilon=self.eps,
            enable_all2all=self.enable_all2all,
            remainder_strategy=self.remainder_strategy,
            muon_split_sizes=muon_split_sizes,
            swap_optimizer=self.swap_optimizer,
            swap_optimizer_bytes=self.swap_optimizer_bytes,
        )
        optimizer.offload_non_blocking = self.offload_non_blocking
        if self.swap_optimizer and dist.get_rank() == 0:
            # Each rank's own share: the budget applies to the local shards.
            params = [(group["algorithm"], p) for group in optimizer.param_groups for p in group["params"]]
            on_host = sum(muon_state_bytes(p, algo) for algo, p in params if optimizer.keeps_state_on_host(p))
            total = sum(muon_state_bytes(p, algo) for algo, p in params)
            logger.info(f"Optimizer state in pinned host memory: {on_host / 2**30:.2f} GiB of {total / 2**30:.2f} GiB")

        return optimizer


class LRConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    lr_type: Annotated[Literal["cosine", "linear", "constant"], Parameter(help="Type of learning rate schedule")] = (
        "constant"
    )
    warmup_ratio: Annotated[float, Parameter(help="Ratio of warmup steps to total training steps")] = 0.03
    lr_min: Annotated[float, Parameter(help="Minimum learning rate for optimization")] = 1e-6
