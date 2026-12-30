# Copyright (c) OpenMMLab. All rights reserved.
"""Streaming row-wise Engram checkpoint IO of DeepSeek-V4.1 (1D and 2D/padded
safe)."""

from __future__ import annotations

import re
from collections.abc import Set as AbstractSet
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch
from torch.distributed.tensor import DTensor

from xtuner.v1.model.core import unwrap_checkpoint
from xtuner.v1.model.hf import CheckpointExtension, MTPKeyRule, StandardHFWeightAdapter
from xtuner.v1.utils.interleaved_shard import RuntimeLayout
from xtuner.v1.utils.load_spec import LoadSpec
from xtuner.v1.utils.loader import HFCheckpointLoader

from .engram import DeepseekV41Engram, EngramTable
from .engram_save import save_engram_rows
from .weight_dequant import dequantize_released_weight


if TYPE_CHECKING:
    from .text import DeepseekV41


# Checkpoint tensors without a counterpart in the text backbone: the vision tower, the aligner, the
# image tokens, the DSpark draft and the router bias that only image tokens use.
_UNBUILT_CHECKPOINT_KEY = re.compile(r"^(?:vision\.|aligner\.|image_(?:start|end|newline)$)")
_UNBUILT_IMAGE_BIAS_KEY = re.compile(r"^(?:layers|mtp)\.\d+\.ffn\.gate\.bias_vl$")

# The weights the release stores quantized, with a scale in a companion ``.scale`` tensor: the
# attention projections, the experts and the Engram tables, plus the draft's projections.
_QUANTIZED_WEIGHT = re.compile(
    r"^(?:layers\.\d+\.(?:attn\.(?:wq_a|wq_b|wkv|wo_a|wo_b|indexer\.wq_b)"
    r"|ffn\.(?:shared_experts|experts\.\d+)\.w[123]|engram\.(?:embed|wkv))"
    r"|mtp\.\d+\.(?:main_proj|attn\.(?:wq_a|wq_b|wkv|wo_a|wo_b)"
    r"|ffn\.(?:shared_experts|experts\.\d+)\.w[123]))\.weight$"
)


class DeepseekV41CheckpointExtension(CheckpointExtension):
    """DeepSeek-V4.1 checkpoint extension: Engram row streaming and released
    FP8 scales."""

    def __init__(self, model: DeepseekV41) -> None:
        self.model = model

    def _find_engram_table(self, param_name: str) -> EngramTable | None:
        match = re.search(r"layers\.(\d+)\.engram\.embed\.weight$", param_name)
        if match is None:
            return None
        layer_key = match.group(1)
        if layer_key not in self.model.layers:
            return None
        engram = getattr(unwrap_checkpoint(self.model.layers[layer_key]), "engram", None)
        return engram.embed if isinstance(engram, DeepseekV41Engram) else None

    def save_custom_param(
        self,
        param: torch.Tensor,
        spec: LoadSpec,
        *,
        hf_dir: Path,
        safetensors_prefix: str,
        save_dtype: torch.dtype,
    ) -> str | None:
        """Stream row-split Engram tables into one single-key file each; return
        ``None`` otherwise."""
        if not spec.name.endswith(".engram.embed.weight"):
            return None
        table = self._find_engram_table(spec.name)
        assert table is not None, f"Unexpected Engram weight name: {spec.name}"
        if not table.is_sharded:
            return None
        if not self.model.engram_tables_split:
            raise RuntimeError("Finish splitting the Engram tables before exporting the model")
        # A released table is ~183 GiB in BF16 and cannot be gathered whole. Write its logical row
        # shards straight into one single-key safetensors file before the ordinary snapshot is staged.
        (key,) = spec.global_hf_keys
        match = re.search(r"layers\.(\d+)\.engram\.embed\.weight$", spec.name)
        assert match is not None, f"Unexpected Engram weight name: {spec.name}"
        filename = f"{safetensors_prefix}-engram-{match.group(1)}.safetensors"
        save_engram_rows(
            hf_dir / filename,
            key,
            param,
            save_dtype,
            self.model.config.hf_save_cfg.bucket_size,
            logical_rows=table.num_embeddings,
        )
        return filename

    def _is_unbuilt_checkpoint_key(self, key: str) -> bool:
        """Whether a checkpoint key is legitimately omitted by this build."""
        if _UNBUILT_CHECKPOINT_KEY.match(key):
            return True
        if key.startswith("mtp."):
            if self.model.mtp is None:
                return True
            mtp_match = re.match(r"^mtp\.(\d+)\.", key)
            if mtp_match is not None and int(mtp_match.group(1)) >= len(self.model.mtp):
                return True
        if _UNBUILT_IMAGE_BIAS_KEY.match(key):
            if key.startswith("mtp.") and (self.model.mtp is None or int(key.split(".")[1]) >= len(self.model.mtp)):
                return True
            return not self.model._router_vision_bias
        return False

    def extra_tolerated_keys(
        self,
        checkpoint_loader: HFCheckpointLoader,
        expected_keys: AbstractSet[str],
    ) -> AbstractSet[str]:
        """Quantized ``.scale`` companions and unbuilt checkpoint keys to
        tolerate on strict load."""
        scales = {
            key.removesuffix(".weight") + ".scale"
            for key in expected_keys
            if _QUANTIZED_WEIGHT.match(key) and key.removesuffix(".weight") + ".scale" in checkpoint_loader.weight_map
        }
        unbuilt = {
            key
            for key in checkpoint_loader.weight_map
            if key not in expected_keys and self._is_unbuilt_checkpoint_key(key)
        }
        return scales | unbuilt

    def load_custom_param(
        self, param: torch.Tensor, load_spec: LoadSpec, checkpoint_loader: HFCheckpointLoader
    ) -> list[str] | None:
        """Load only this rank's owned logical runs of a split Engram table;
        return ``None`` otherwise."""
        table = self._find_engram_table(load_spec.name)
        if table is None or not table.is_sharded or not isinstance(param, DTensor):
            return None

        (hf_key,) = load_spec.global_hf_keys
        if not checkpoint_loader.is_key_exist(hf_key):
            return [hf_key]
        # 通过 RuntimeLayout.owned_runs 统一支持 1D Shard(0) 与 2D (_StridedShard, Shard)，裁剪至逻辑行数并清零尾部 padding。
        runs = RuntimeLayout.from_dtensor(param).owned_runs()
        local = param.to_local()
        with torch.no_grad():
            for run in runs:
                g_start = run.global_offset[0]
                valid_end = min(g_start + run.local_size, table.num_embeddings)
                valid_rows = max(0, valid_end - g_start)
                if valid_rows > 0:
                    raw = checkpoint_loader.load_rows(hf_key, g_start, valid_end)
                    if raw is None:
                        return [hf_key]
                    loaded = self.decode_loaded_tensor(hf_key, raw, checkpoint_loader, rows=(g_start, valid_end))
                    local.narrow(0, run.local_start, valid_rows).copy_(loaded)
                pad_rows = run.local_size - valid_rows
                if pad_rows > 0:
                    local.narrow(0, run.local_start + valid_rows, pad_rows).zero_()
        return []

    def decode_loaded_tensor(
        self,
        hf_key: str,
        tensor: torch.Tensor,
        checkpoint_loader: HFCheckpointLoader,
        *,
        rows: tuple[int, int] | None = None,
    ) -> torch.Tensor:
        """Decode the release's companion ``.scale`` tensor when quantized."""
        if not hf_key.endswith(".weight"):
            return tensor
        scale_key = hf_key.removesuffix(".weight") + ".scale"
        if not checkpoint_loader.is_key_exist(scale_key):
            if tensor.dtype in (torch.float8_e4m3fn, torch.int8):
                raise ValueError(f"Quantized checkpoint tensor {hf_key} has no scale tensor {scale_key}")
            return tensor
        scale = checkpoint_loader.load(scale_key) if rows is None else checkpoint_loader.load_rows(scale_key, *rows)
        if scale is None:
            raise RuntimeError(f"Failed to load scale tensor {scale_key} for {hf_key}")
        # The tables alone have a scale per row; every other quantized weight has one per block.
        return dequantize_released_weight(tensor, scale, rowwise=hf_key.endswith(".engram.embed.weight"))

    def include_in_weight_sync(
        self,
        param: torch.Tensor,
        spec: LoadSpec,
        *,
        trainable_names: AbstractSet[str],
    ) -> bool:
        """Drop frozen Engram tables from online RL weight sync; reject
        trainable sharded tables."""
        del param
        if not spec.name.endswith(".engram.embed.weight"):
            return True
        if spec.name not in trainable_names:
            return False
        table = self._find_engram_table(spec.name)
        if (table is not None and table.is_sharded) or self.model.engram_tables_split:
            raise NotImplementedError("Online weight sync of a trainable row-sharded Engram table is not supported")
        return True

    def validate_layer_weight_sync(self) -> None:
        raise NotImplementedError(
            "DeepSeek-V4.1 does not support layer-wise weight sync (`iter_layer_batches`): the "
            "row-sharded Engram tables and the shared CSA² layout are only exported by the HF path"
        )


def build_hf_weight_adapter(config: Any) -> StandardHFWeightAdapter:
    """Compose ``StandardHFWeightAdapter`` key rules with DeepSeek-V4.1's HF
    naming."""
    dspark = config.dspark
    return StandardHFWeightAdapter(
        prefix="",
        expert_proj_names=("w1", "w3", "w2"),
        n_routed_experts=config.n_routed_experts,
        mtp_rule=MTPKeyRule(
            "direct_mtp_stages",
            mtp_n_routed_experts=dspark.n_routed_experts if dspark is not None else None,
        ),
        literal_rewrites=(
            ("embed_tokens.weight", "embed.weight"),
            ("lm_head.weight", "head.weight"),
            ("attn_hc.", "hc_attn_"),
            ("mlp_hc.", "hc_ffn_"),
            ("input_layernorm.weight", "attn_norm.weight"),
            ("post_attention_layernorm.weight", "ffn_norm.weight"),
            ("self_attn.", "attn."),
            ("mlp.gate.router.e_score_correction_bias_vl", "ffn.gate.bias_vl"),
            ("mlp.gate.router.e_score_correction_bias", "ffn.gate.bias"),
            ("mlp.gate.weight", "ffn.gate.weight"),
            ("mlp.shared_experts.gate_proj.", "ffn.shared_experts.w1."),
            ("mlp.shared_experts.up_proj.", "ffn.shared_experts.w3."),
            ("mlp.shared_experts.down_proj.", "ffn.shared_experts.w2."),
            ("mlp.experts.", "ffn.experts."),
        ),
    )
