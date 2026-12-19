"""Finalize custom NCP HF metadata using the effective training RoPE
contract."""

from __future__ import annotations

import json
import math
from pathlib import Path


_NCP_HF_ROPE_SNIPPET = """# NCP_YARN_EXPORT_V1
# This snippet is embedded in the standalone HF model at export time. Its
# imports (math, lru_cache, torch, Tensor) are already provided by that model.


@lru_cache(maxsize=32)
def _ncp_hf_rope_frequencies(
    base: float,
    width: int,
    factor: float,
    original_max: int,
    beta_fast: float,
    beta_slow: float,
    truncate: bool,
    attention_factor: float,
    device: torch.device,
) -> tuple[Tensor, float]:
    frequencies = base ** (torch.arange(0, width, 2, device=device, dtype=torch.float32) / width)
    extrapolated = 1.0 / frequencies
    if factor == 1.0:
        return extrapolated, attention_factor
    low = width * math.log(original_max / (beta_fast * 2 * math.pi)) / (2 * math.log(base))
    high = width * math.log(original_max / (beta_slow * 2 * math.pi)) / (2 * math.log(base))
    if truncate:
        low, high = math.floor(low), math.ceil(high)
    low, high = max(low, 0), min(high, width - 1)
    if low == high:
        high += 0.001
    ramp = ((torch.arange(width // 2, device=device, dtype=torch.float32) - low) / (high - low)).clamp(0, 1)
    extrapolation_weight = 1 - ramp
    interpolated = 1.0 / (factor * frequencies)
    return interpolated * (1 - extrapolation_weight) + extrapolated * extrapolation_weight, attention_factor


def _apply_partial_rope(x: Tensor, positions: Tensor, config: NCPDense9BConfig) -> Tensor:
    width = int(config.qk_pos_emb_head_dim * config.mla_rotary_percent)
    if width <= 0 or width % 2:
        raise ValueError("MLA rotary width must be positive and even")
    parameters = getattr(config, "rope_parameters", None) or getattr(config, "rope_scaling", None) or {}
    rope_type = parameters.get("rope_type", parameters.get("type", "default"))
    if rope_type not in {"default", "yarn"}:
        raise ValueError(f"Unsupported NCP MLA rope_type: {rope_type}")
    factor, original_max, beta_fast, beta_slow, truncate, scaling = 1.0, 8192, 32.0, 1.0, True, 1.0
    if rope_type == "yarn":
        factor = float(parameters["factor"])
        original_max = int(parameters["original_max_position_embeddings"])
        if factor < 1 or original_max <= 0:
            raise ValueError("YaRN requires factor >= 1 and a positive original window")
        beta_fast = float(parameters.get("beta_fast") or 32.0)
        beta_slow = float(parameters.get("beta_slow") or 1.0)
        truncate = bool(parameters.get("truncate", True))
        mscale, mscale_all_dim = parameters.get("mscale"), parameters.get("mscale_all_dim")
        scaling = parameters.get("attention_factor")
        if scaling is None:
            if mscale and mscale_all_dim:
                scaling = (1 + 0.1 * float(mscale) * math.log(factor)) / (
                    1 + 0.1 * float(mscale_all_dim) * math.log(factor)
                )
            else:
                scaling = 1 + 0.1 * math.log(factor)
    # The positional MLA slice is already 64 dimensions (a quarter of Q/K).
    # Applying partial_rotary_factor=0.25 to this slice again would be wrong.
    inv_freq, scaling = _ncp_hf_rope_frequencies(
        float(config.rotary_base), width, factor, original_max, beta_fast, beta_slow, truncate,
        float(scaling), x.device,
    )
    phase = positions.float().unsqueeze(-1) * inv_freq
    phase = torch.cat((phase, phase), dim=-1).unsqueeze(-2)
    part = x[..., :width]
    part = torch.cat((part[..., 0::2], part[..., 1::2]), dim=-1)
    first, second = part.chunk(2, dim=-1)
    rotated = (part * phase.cos().to(x.dtype) + torch.cat((-second, first), dim=-1) * phase.sin().to(x.dtype)) * scaling
    return torch.cat((rotated, x[..., width:]), dim=-1)
"""


def finalize_ncp_dense_9b_hf_export(hf_dir: Path, max_positions: int, rope_parameters: dict) -> None:
    """Update copied remote code and metadata without opening weight tensors.

    Args:
        hf_dir (Path): HF export containing the custom NCP config and model code.
        max_positions (int): Effective training context window.
        rope_parameters (dict): Effective training RoPE parameters.
    """
    hf_dir = Path(hf_dir)
    config_path = hf_dir / "config.json"
    config = json.loads(config_path.read_text())
    if config.get("model_type") not in {"ncp_dense_9b_v2", "ncp_dense_9b_v3"}:
        raise ValueError("Expected a custom NCP Dense 9B HF export")
    parameters = {key: value for key, value in rope_parameters.items() if value is not None}
    rope_type = parameters.get("rope_type", "default")
    if rope_type not in {"default", "yarn"}:
        raise ValueError(f"Unsupported NCP MLA RoPE: {rope_type}")
    if rope_type == "yarn":
        factor = float(parameters["factor"])
        if factor < 1 or int(parameters["original_max_position_embeddings"]) <= 0:
            raise ValueError("Invalid YaRN factor/original window")
        mscale, mscale_all_dim = parameters.get("mscale"), parameters.get("mscale_all_dim")
        attention_factor = 1 + 0.1 * math.log(factor)
        if mscale and mscale_all_dim:
            attention_factor = (1 + 0.1 * mscale * math.log(factor)) / (1 + 0.1 * mscale_all_dim * math.log(factor))
        parameters["attention_factor"] = attention_factor
    model_path = hf_dir / "modeling_ncp_dense_9b_v2.py"
    model_text = model_path.read_text()
    if "# NCP_YARN_EXPORT_V1" not in model_text:
        start = model_text.index("def _apply_partial_rope(")
        end = model_text.index("\n\nclass MUDDQKNormedMLA", start)
        snippet = _NCP_HF_ROPE_SNIPPET.rstrip()
        model_text = model_text[:start] + snippet + model_text[end:]
    compile(model_text, str(model_path), "exec")
    custom_config_path = hf_dir / "configuration_ncp_dense_9b_v2.py"
    custom_config_text = custom_config_path.read_text()
    if "# NCP_YARN_CONFIG_V1" not in custom_config_text:
        initialization = """        # NCP_YARN_CONFIG_V1: Transformers validates RoPE inside super().__init__.
        self.max_position_embeddings = int(max_position_embeddings)
        rope_parameters = kwargs.pop("rope_parameters", None)
        legacy_rope = kwargs.pop("rope_scaling", None)
        if rope_parameters or legacy_rope:
            self.rope_parameters = dict(rope_parameters or legacy_rope)
            self.partial_rotary_factor = float(kwargs.get("partial_rotary_factor", rotary_percent))
"""
        anchor = "        super().__init__(**kwargs)"
        if anchor not in custom_config_text:
            raise ValueError(
                f"Cannot patch {custom_config_path}: expected anchor {anchor!r} was not found"
            )
        custom_config_text = custom_config_text.replace(anchor, initialization + anchor, 1)
    if "# NCP_YARN_CONFIG_V1" not in custom_config_text:
        raise ValueError(f"HF config {custom_config_path} is missing the NCP_YARN_CONFIG_V1 patch")
    compile(custom_config_text, str(custom_config_path), "exec")
    config["max_position_embeddings"] = int(max_positions)
    config["rotary_base"] = float(parameters.get("rope_theta", config["rotary_base"]))
    config["rope_theta"] = config["rotary_base"]
    config["partial_rotary_factor"] = float(parameters.get("partial_rotary_factor", config["rotary_percent"]))
    config["rope_parameters"] = parameters
    config["rope_scaling"] = dict(parameters) if rope_type != "default" else None
    if "original_max_position_embeddings" in parameters:
        config["original_max_position_embeddings"] = parameters["original_max_position_embeddings"]
    tokenizer_path = hf_dir / "tokenizer_config.json"
    tokenizer = json.loads(tokenizer_path.read_text()) if tokenizer_path.exists() else None
    if tokenizer is not None:
        tokenizer["model_max_length"] = int(max_positions)
    # Validate all input/code before publishing any changes. Weights are never touched.
    model_path.write_text(model_text)
    custom_config_path.write_text(custom_config_text)
    config_path.write_text(json.dumps(config, indent=2, ensure_ascii=False) + "\n")
    if tokenizer is not None:
        tokenizer_path.write_text(json.dumps(tokenizer, indent=2, ensure_ascii=False) + "\n")
