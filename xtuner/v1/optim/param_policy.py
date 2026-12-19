"""Typed AdamW policy shared by modules and optimizer parameter discovery."""

from dataclasses import dataclass
from typing import Literal

from torch import nn


@dataclass(frozen=True)
class AdamWPolicy:
    """Choose the original default group or an explicit weight-decay group.

    Args:
        group (Literal): 'default' preserves the existing default AdamW group;
            'explicit_decay' chooses a group with the given decay.
        weight_decay (float): Decay for explicit groups; zero when not specified.
    """

    group: Literal["default", "explicit_decay"]
    weight_decay: float = 0.0

    def __post_init__(self) -> None:
        if self.group not in ("default", "explicit_decay"):
            raise ValueError(f"Unknown AdamW group: {self.group}")
        if self.group == "default" and self.weight_decay != 0.0:
            raise ValueError("Default group inherits decay; do not supply explicit decay")


def collect_adamw_policies(model: nn.Module) -> dict[nn.Parameter, AdamWPolicy]:
    """Discover module-owned policies after parameter sharding or
    replacement."""
    registered = set(model.parameters())
    policies: dict[nn.Parameter, AdamWPolicy] = {}
    for module in model.modules():
        provider = getattr(module, "get_optimizer_param_options", None)
        if not callable(provider):
            continue
        for parameter, policy in provider().items():
            if parameter not in registered:
                raise ValueError("Module optimizer policy refers to an unregistered parameter")
            if not isinstance(policy, AdamWPolicy):
                raise TypeError("Module optimizer providers must return AdamWPolicy")
            if parameter in policies and policies[parameter] != policy:
                raise ValueError("Conflicting explicit optimizer policies for one parameter")
            policies[parameter] = policy
    return policies
