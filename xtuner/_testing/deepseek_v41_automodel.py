# Copyright (c) OpenMMLab. All rights reserved.
"""Access to the reference DeepSeek-V4.1 training implementation for parity
tests.

The reference is NVIDIA NeMo AutoModel (``nemo_automodel.components.models.deepseek_v41``, Apache-2.0),
the implementation the later XTuner-vs-AutoModel alignment will compare against. It is not an
XTuner dependency: tests that compare against it skip when it cannot be imported. Point
``XTUNER_TEST_AUTOMODEL_DIR`` at a source checkout, or put one on ``PYTHONPATH``, to run them.

AutoModel declares ``torch>=2.10``; with an older torch only its pipeline-parallel import fails, on
two names that the DeepSeek-V4.1 text path never touches. :func:`load_automodel_deepseek_v41`
substitutes placeholders for those two names, and nothing else, before importing the package.
"""

import importlib
import os
import sys
from types import SimpleNamespace


_REFERENCE: SimpleNamespace | None = None
_LOAD_ERROR: Exception | None = None

# torch.distributed.pipelining names AutoModel imports that torch 2.9 does not define.
_PIPELINING_PLACEHOLDERS = ("BlockMask", "TensorChunkSpec")


def _import_reference() -> SimpleNamespace:
    automodel_dir = os.environ.get("XTUNER_TEST_AUTOMODEL_DIR")
    if automodel_dir and automodel_dir not in sys.path:
        sys.path.insert(0, automodel_dir)
    import torch.distributed.pipelining.microbatch as microbatch

    for name in _PIPELINING_PLACEHOLDERS:
        if not hasattr(microbatch, name):
            setattr(microbatch, name, type(name, (), {}))

    def module(name: str):
        return importlib.import_module(f"nemo_automodel.components.models.deepseek_v41.{name}")

    def spec_module(name: str):
        return importlib.import_module(f"nemo_automodel.components.speculative.dspark.{name}")

    return SimpleNamespace(
        attention=module("attention"),
        config=module("config"),
        dspark=module("dspark"),
        dspark_target_v41=module("dspark_target"),
        dspark_common=spec_module("common"),
        dspark_loss=spec_module("loss"),
        dspark_target=spec_module("target"),
        engram=module("engram"),
        layers=module("layers"),
        model=module("model"),
        quantization=module("quantization"),
        state_dict_adapter=module("state_dict_adapter"),
    )


def load_automodel_deepseek_v41() -> SimpleNamespace:
    """Import the reference DeepSeek-V4.1 modules once per process.

    Returns:
        SimpleNamespace: The ``attention``, ``config``, ``engram``, ``layers``, ``model``,
        ``quantization`` and ``state_dict_adapter`` modules of the reference implementation; not
        importable, it raises ``ImportError``.
    """
    global _REFERENCE, _LOAD_ERROR
    if _REFERENCE is None and _LOAD_ERROR is None:
        try:
            _REFERENCE = _import_reference()
        except Exception as error:  # noqa: BLE001 - surfaced to the caller as the skip reason
            _LOAD_ERROR = error
    if _REFERENCE is None:
        raise ImportError(f"The AutoModel DeepSeek-V4.1 reference is not importable: {_LOAD_ERROR}")
    return _REFERENCE


def automodel_deepseek_v41_available() -> bool:
    """Return whether the reference DeepSeek-V4.1 implementation is
    importable."""
    try:
        load_automodel_deepseek_v41()
    except ImportError:
        return False
    return True
