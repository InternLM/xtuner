"""CPU regressions for NCP export metadata and standalone HF RoPE."""

import ast
import json
import math
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from xtuner.v1.model.ncp_dense_9b_hf_export import finalize_ncp_dense_9b_hf_export
from xtuner.v1.module.attention.concept_ncp_dense_9b import _apply_partial_rope, _default_inv_freq, _yarn_inv_freq
from xtuner.v1.module.rope import RopeScalingConfig


def _source(directory: Path) -> Path:
    directory.mkdir()
    config = {
        "model_type": "ncp_dense_9b_v3",
        "max_position_embeddings": 8192,
        "rotary_base": 1e7,
        "rotary_percent": 0.25,
        "qk_pos_emb_head_dim": 256,
        "mla_rotary_percent": 0.25,
    }
    (directory / "config.json").write_text(json.dumps(config))
    (directory / "tokenizer_config.json").write_text(json.dumps({"model_max_length": 8192}))
    (directory / "configuration_ncp_dense_9b_v2.py").write_text(
        "class Parent:\n"
        "    def __init__(self, **kwargs): pass\n"
        "class NCPDense9BConfig(Parent):\n"
        "    def __init__(self, max_position_embeddings=8192, rotary_percent=.25, **kwargs):\n"
        "        super().__init__(**kwargs)\n"
    )
    (directory / "modeling_ncp_dense_9b_v2.py").write_text(
        "def _apply_partial_rope(x, positions, config):\n"
        "    raise RuntimeError('legacy RoPE')\n\n"
        "class MUDDQKNormedMLA:\n"
        "    pass\n"
    )
    return directory


def _rope(factor, mscale_all_dim=0.0):
    return {
        "rope_type": "yarn",
        "rope_theta": 1e7,
        "factor": factor,
        "original_max_position_embeddings": 8192,
        "beta_fast": 32.0,
        "beta_slow": 1.0,
        "mscale": 1.0,
        "mscale_all_dim": mscale_all_dim,
        "truncate": True,
        "partial_rotary_factor": 0.25,
    }


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("factor,mscale_all_dim", [(8, 0.0), (32, 0.0), (32, 1.0), (1, 0.0)])
def test_export_rope_matches_training_and_is_idempotent(tmp_path, factor, mscale_all_dim, dtype):
    directory = _source(tmp_path / "hf")
    maximum = 8192 * factor
    parameters = _rope(factor, mscale_all_dim) if factor != 1 else {"rope_type": "default", "rope_theta": 1e7}
    finalize_ncp_dense_9b_hf_export(directory, maximum, parameters)
    raw = json.loads((directory / "config.json").read_text())
    assert raw["max_position_embeddings"] == maximum
    assert json.loads((directory / "tokenizer_config.json").read_text())["model_max_length"] == maximum
    assert raw["rope_parameters"]["rope_type"] == parameters["rope_type"]
    if factor != 1:
        assert raw["rope_parameters"]["factor"] == factor
        assert raw["rope_parameters"]["original_max_position_embeddings"] == 8192
        assert raw["rope_scaling"] == raw["rope_parameters"]
    else:
        assert raw["rope_scaling"] is None

    parsed = ast.parse((directory / "modeling_ncp_dense_9b_v2.py").read_text())
    functions = [node for node in parsed.body if isinstance(node, ast.FunctionDef)]
    namespace = {
        "torch": torch,
        "Tensor": torch.Tensor,
        "math": math,
        "lru_cache": lru_cache,
        "NCPDense9BConfig": object,
    }
    exec(compile(ast.Module(body=functions, type_ignores=[]), "exported_rope", "exec"), namespace)
    if factor != 1:
        scaling = RopeScalingConfig(
            type="yarn",
            factor=factor,
            original_max_position_embeddings=8192,
            max_position_embeddings=maximum,
            beta_fast=32.0,
            beta_slow=1.0,
            mscale=1.0,
            mscale_all_dim=mscale_all_dim,
            truncate=True,
        )
        inverse, attention = _yarn_inv_freq(1e7, 64, scaling, torch.device("cpu"))
    else:
        inverse, attention = _default_inv_freq(1e7, 64, torch.device("cpu")), 1.0
    torch.manual_seed(41)
    inputs = torch.randn(1, 4, 2, 256, dtype=dtype)
    positions = torch.tensor([[0, 4095, 8191, maximum - 1]])
    expected = _apply_partial_rope(inputs, positions, inverse, attention, 64)
    actual = namespace["_apply_partial_rope"](inputs, positions, SimpleNamespace(**raw))
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    before = {path.name: path.read_bytes() for path in directory.iterdir()}
    finalize_ncp_dense_9b_hf_export(directory, maximum, parameters)
    assert {path.name: path.read_bytes() for path in directory.iterdir()} == before


@pytest.mark.parametrize(
    "parameters",
    [
        {"rope_type": "unsupported"},
        {"rope_type": "yarn", "factor": 0.5, "original_max_position_embeddings": 8192},
    ],
)
def test_invalid_rope_does_not_publish_changes(tmp_path, parameters):
    directory = _source(tmp_path / "hf")
    before = {path.name: path.read_bytes() for path in directory.iterdir()}
    with pytest.raises(ValueError):
        finalize_ncp_dense_9b_hf_export(directory, 65536, parameters)
    assert {path.name: path.read_bytes() for path in directory.iterdir()} == before
