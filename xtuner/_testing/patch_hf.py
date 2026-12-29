from typing import Any

import torch.nn as nn

from xtuner.v1.module import RMSNorm


def patch_hf_rms_norm(module: nn.Module) -> None:
    replacements = []
    for name, submodule in module.named_modules():
        if "RMSNorm" in submodule.__class__.__name__ and isinstance(submodule, nn.Module):
            weight: Any = submodule.weight
            dim = int(weight.shape[0])
            device: Any = weight.device
            eps: Any = submodule.variance_epsilon
            new_submodule = RMSNorm(hidden_size=dim, eps=eps).to(device)
            new_submodule.load_state_dict(submodule.state_dict())
            parts = name.split(".")
            parent = module
            for part in parts[:-1]:
                parent = getattr(parent, part)
            replacements.append((parent, parts[-1], new_submodule))

    for parent, attr_name, new_submodule in replacements:
        setattr(parent, attr_name, new_submodule)
