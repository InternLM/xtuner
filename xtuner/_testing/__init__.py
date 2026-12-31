from __future__ import annotations

from typing import TYPE_CHECKING, Any

from .patch_hf import patch_hf_rms_norm
from .testcase import DeterministicDDPTestCase
from .utils import enable_full_determinism


if TYPE_CHECKING:
    from .hf_config import HFConfigFieldDependency, HFConfigSaveReport, check_hf_config_save

__all__ = [
    "DeterministicDDPTestCase",
    "HFConfigFieldDependency",
    "HFConfigSaveReport",
    "check_hf_config_save",
    "enable_full_determinism",
    "patch_hf_rms_norm",
]


def __getattr__(name: str) -> Any:
    match name:
        case "HFConfigFieldDependency":
            from .hf_config import HFConfigFieldDependency

            return HFConfigFieldDependency
        case "HFConfigSaveReport":
            from .hf_config import HFConfigSaveReport

            return HFConfigSaveReport
        case "check_hf_config_save":
            from .hf_config import check_hf_config_save

            return check_hf_config_save
        case _:
            raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
