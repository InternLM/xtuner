# Copyright (c) OpenMMLab. All rights reserved.
import math
import re
from functools import partial
from typing import Annotated, Callable, Iterable, Literal, cast

import torch
from cyclopts import Parameter
from pydantic import BaseModel, ConfigDict, Field, field_validator
from torch import nn
from torch.distributed.tensor import DTensor, Replicate
from torch.nn import functional as F


# LoRA parameters are named ``lora_A`` / ``lora_B`` under the wrapped linear, as PEFT names them (up to its
# ``base_model.model.`` prefix), so an adapter converts between the two by renaming keys.
LORA_PARAM_NAMES = ("lora_A", "lora_B")


class LoRAConfig(BaseModel):
    """Low-rank adaptation of the linear layers built by ``build_linear``.

    Every matched linear gains ``lora_A`` (``rank x in_features``) and ``lora_B`` (``out_features x rank``)
    with PEFT's numerics: ``y = base(x) + (alpha / rank) * B(A(x))``, ``lora_B`` set to zero, so an
    untrained adapter is a no-op. Only the adapter is trained, plus the modules ``trainable_modules`` names.
    """

    model_config = ConfigDict(title="LoRA config for xtuner", extra="forbid")

    rank: Annotated[int, Parameter(group="model"), Field(gt=0)]
    lora_alpha: Annotated[int, Parameter(group="model"), Field(gt=0)]
    lora_dropout: Annotated[float, Parameter(group="model"), Field(ge=0, le=1)] = 0.0
    # Matched against the last component of the module name, as PEFT's ``target_modules``. The first seven
    # are PEFT's defaults (attention and MLP projections); the last three are the projections of the
    # linear-attention layers of hybrid models such as Qwen3.5, where three out of four layers are
    # linear attention.
    target_modules: Annotated[tuple[str, ...], Parameter(group="model")] = (
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
        "in_proj_qkv",
        "in_proj_z",
        "out_proj",
    )
    # ``lora_A`` init: "kaiming" is PEFT's (the ``nn.Linear`` default), "xavier" is Automodel's.
    lora_A_init: Annotated[Literal["kaiming", "xavier"], Parameter(group="model")] = "kaiming"
    # Modules (suffix match) whose own parameters stay trainable besides the adapter, e.g. "norm".
    trainable_modules: Annotated[tuple[str, ...], Parameter(group="model")] = ()

    @field_validator("target_modules", "trainable_modules")
    @classmethod
    def _validate_module_names(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        if any(not name for name in value):
            raise ValueError("LoRA module names must not be empty.")
        return value

    @property
    def scaling(self) -> float:
        return self.lora_alpha / self.rank


class _AdapterLinear(nn.Linear):
    """``lora_A`` / ``lora_B`` of a ``LoRALinear``: a bias-free linear whose
    weight ``init`` initializes.

    ``default_init_weights`` lets a module that defines ``init_weights`` initialize itself, which keeps an
    adapter from getting the plain ``N(0, 0.02)`` when a model is initialized from scratch.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        init: Callable[..., torch.Tensor],
        device=None,
        dtype=None,
    ):
        super().__init__(in_features, out_features, bias=False, device=device, dtype=dtype)
        self.init = init
        self.init(self.weight)

    def init_weights(self) -> None:
        self.init(self.weight)


class LoRALinear(nn.Module):
    """Wraps a linear built by ``build_linear`` and adds a low-rank update to
    its output.

    The wrapped layer keeps owning the base ``weight`` / ``bias``, so its float8 and ``DTensor`` handling
    are reused as is. The update is computed in the adapter weights' dtype.
    """

    def __init__(self, base: nn.Linear, config: LoRAConfig):
        super().__init__()
        self.base = base
        self.scaling = config.scaling

        # A model may be built on the meta device; the adapter parameters are materialized with it.
        weight = base.weight
        device = weight.device if weight.device.type == "meta" else None
        dtype = None if weight.device.type == "meta" else weight.dtype
        if config.lora_A_init == "xavier":
            init_lora_A = nn.init.xavier_uniform_
        else:
            init_lora_A = partial(nn.init.kaiming_uniform_, a=math.sqrt(5))  # the ``nn.Linear`` default
        self.lora_A = _AdapterLinear(base.in_features, config.rank, init_lora_A, device=device, dtype=dtype)
        self.lora_B = _AdapterLinear(config.rank, base.out_features, nn.init.zeros_, device=device, dtype=dtype)
        self.lora_dropout = nn.Dropout(config.lora_dropout) if config.lora_dropout > 0 else nn.Identity()

    def reset_parameters(self) -> None:
        for adapter in (self.lora_A, self.lora_B):
            adapter.init_weights()

    @property
    def weight(self) -> torch.Tensor:
        """The base weight, so that code reading ``module.weight`` of the
        wrapped linear (the Muon split hooks of the attention modules do) keeps
        working."""
        return self.base.weight

    def init_weights(self) -> None:
        """Initialize nothing: the base linear and the adapters initialize themselves.

        Declaring it keeps ``default_init_weights`` from initializing the base weight once more through
        ``weight``.
        """

    def _local(self, tensor: torch.Tensor) -> torch.Tensor:
        return tensor.to_local() if isinstance(tensor, DTensor) else tensor

    def lora_forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.lora_dropout(x)
        x = F.linear(x, self._local(self.lora_A.weight))
        return F.linear(x, self._local(self.lora_B.weight))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        result = self.base(x)
        return result + self.lora_forward(x.to(self.lora_A.weight.dtype)) * self.scaling

    @torch.no_grad()
    def merge_into_base(self) -> nn.Module:
        """Fold the adapter into the base weight and return the plain linear it
        wrapped.

        Float8 bases are not plain matrices and are rejected.
        """
        from xtuner.v1.module.linear.linear import _Linear

        if not isinstance(self.base, _Linear):
            raise NotImplementedError("Merging a LoRA adapter into a float8 linear is not supported.")
        weight = self.base.weight
        lora_A, lora_B = self.lora_A.weight, self.lora_B.weight
        # FSDP shards every matrix on dim 0, which cuts the rank dimension of A but not of B: multiply
        # them whole, then scatter the sum like the base weight.
        if isinstance(weight, DTensor):
            lora_A = cast(DTensor, lora_A).full_tensor()
            lora_B = cast(DTensor, lora_B).full_tensor()
        update = (lora_B @ lora_A).to(weight.dtype) * self.scaling
        if isinstance(weight, DTensor):
            mesh = weight.device_mesh
            update = DTensor.from_local(update, mesh, [Replicate()] * mesh.ndim, run_check=False)
            weight.to_local().add_(update.redistribute(placements=weight.placements).to_local())
        else:
            weight.data.add_(update)
        return self.base


def is_lora_param(name: str) -> bool:
    """Whether a parameter name belongs to a LoRA adapter (``...lora_A.weight``
    / ``...lora_B.weight``)."""
    return any(part in LORA_PARAM_NAMES for part in name.split("."))


def match_target_modules(named_modules: Iterable[tuple[str, nn.Module]], target_modules: tuple[str, ...]) -> list[str]:
    """Names whose final dot-separated component exactly matches one of
    ``target_modules``."""
    patterns = [rf"(?:^|\.){re.escape(target)}$" for target in target_modules]
    return [name for name, _ in named_modules if any(re.search(p, name) for p in patterns)]
