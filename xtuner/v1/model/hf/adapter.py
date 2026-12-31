"""HF checkpoint weight adapter, MTP key rules and output-head policy (Rank
6)."""

from __future__ import annotations

import multiprocessing.process
import re
from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import Literal, TypedDict

import torch
import torch.distributed as dist
import torch.nn as nn

from xtuner.v1.model.core.base import ExportedWeightReport, HeadLoadPlan, TowerExportReport
from xtuner.v1.model.core.types import HeadConfig as HeadConfig
from xtuner.v1.utils import log_rank0
from xtuner.v1.utils.load_spec import HFLoadPlan, LoadSpec


ExpertLayout = Literal[
    "per_expert_split",
    "stacked_3d_gate_up_down",
    "stacked_3d_in_out",
]


class HFWeightAdapter(ABC):
    """Abstract contract mapping runtime parameter names and tensors to HF
    format."""

    @abstractmethod
    def to_hf_key_list(self, key: str) -> list[str]: ...

    @abstractmethod
    def hf_tensor_to_canonical(self, name: str, loaded_tensor: torch.Tensor) -> torch.Tensor: ...

    @abstractmethod
    def param_to_safetensor(self, safetensor: torch.Tensor, hf_param_name: str) -> torch.Tensor: ...


@dataclass
class AsyncHFSaveHandle:
    process: multiprocessing.process.BaseProcess
    hf_dir: Path
    tmp_hf_dir: Path


@dataclass
class AsyncHFResources:
    finalize_pg: dist.ProcessGroup | None
    commit_executor: ThreadPoolExecutor


@dataclass
class PreparedHFParams:
    load_plans: dict[str, tuple[HFLoadPlan, list[torch.Tensor]]]
    loaded_keys: set[str]
    unloaded_keys: set[str]
    missing_keys: set[str]
    head_load: HeadLoadPlan
    deferred_custom_keys: set[str] = field(default_factory=set)
    hf_path: Path | None = None


class HFHeadPolicy:
    """HF checkpoint head policy derived from pure
    ``model.core.types.HeadConfig`` (D3)."""

    def __init__(self, head_config: HeadConfig | None = None) -> None:
        self.head_config = head_config or HeadConfig()
        self.type: Literal["lm_head", "value_head"] = self.head_config.type

    def map_hf_keys(self, runtime_name: str, family_keys: list[str]) -> list[str]:
        if self.type == "lm_head" or not runtime_name.startswith("lm_head"):
            return family_keys
        return [re.sub(r"(^|\.)lm_head(?=\.|$)", r"\1value_head", key) for key in family_keys]

    def validate_checkpoint(self, checkpoint_keys: set[str]) -> None:
        has_value_head = any(re.search(r"(^|\.)value_head(?=\.|$)", key) for key in checkpoint_keys)
        if self.type == "lm_head" and has_value_head:
            raise RuntimeError(
                "Cannot load a checkpoint containing value_head weights into an actor model: "
                "the critic checkpoint has no vocabulary head."
            )

    def load_exceptions(
        self,
        head_spec: LoadSpec | None,
        checkpoint_keys: set[str],
        actor_hf_keys: list[str],
    ) -> HeadLoadPlan:
        if self.type == "lm_head":
            return HeadLoadPlan(set(), set())
        if head_spec is None:
            raise ValueError(
                "Critic model has head_config.type='value_head' but no load spec for "
                "'lm_head.weight'. Check model initialization and init_load_spec()."
            )
        value_head_keys = set(head_spec.global_hf_keys)
        if value_head_keys <= checkpoint_keys:
            return HeadLoadPlan(set(), set())
        if value_head_keys & checkpoint_keys:
            raise RuntimeError("Checkpoint contains only part of the value head")
        return HeadLoadPlan(value_head_keys, set(actor_hf_keys))

    def init_missing_head(self, head: nn.Linear, hidden_size: int) -> None:
        from xtuner.v1.utils import init_params

        value_head_std = 1.0 / (hidden_size + 1)
        init_params(head.weight, partial(nn.init.normal_, mean=0.0, std=value_head_std))
        log_rank0.info(
            "Value head (runtime module lm_head) is initialized with "
            f"Normal(mean=0, std={value_head_std:.6g}) because the checkpoint has no value_head weights; "
            "the rest of the model is loaded from the checkpoint."
        )


# 预留接缝：声明式 HF 权重映射（3 种专家布局 + 自定义投影名 + 非门控 + 异构层专家数 + MTPKeyRule 覆盖串行/Qwen3.5/DSpark），特殊布局模型可独立实现 HFWeightAdapter
@dataclass(frozen=True)
class MTPKeyRule:
    """Declarative HF key mapping rule for MTP / draft stages."""

    # 预留三种 MTP 落盘约定（主干后追加层号 / Qwen3.5 mtp.* 前缀 / DSpark 原生 mtp.{k}.* 阶段）；默认不改写非 MTP 键
    mode: Literal[
        "append_after_backbone",
        "mtp_prefix",
        "direct_mtp_stages",
    ]
    num_backbone_layers: int = 0
    mtp_n_routed_experts: int | tuple[int, ...] | Callable[[int], int] | None = None
    mtp_expert_layout: ExpertLayout | None = None
    unwrap_decoder_layer: bool = True

    def __post_init__(self) -> None:
        if self.mtp_expert_layout is not None and self.mtp_expert_layout not in _VALID_EXPERT_LAYOUTS:
            raise ValueError(
                f"Unsupported expert_layout {self.mtp_expert_layout!r}; "
                f"expected one of {sorted(_VALID_EXPERT_LAYOUTS)}"
            )

    def rewrite_key(self, key: str) -> tuple[str, bool]:
        """Return ``(rewritten_runtime_key, is_mtp)`` before prefixing and
        expert expansion."""
        if self.mode == "direct_mtp_stages":
            if not key.startswith("mtp."):
                return key, False
            rest = key[len("mtp.") :]
            if self.unwrap_decoder_layer:
                rest = re.sub(r"^(\d+)\.decoder_layer\.", r"\1.", rest)
            return f"mtp.{rest}", True

        if not key.startswith("mtp_block."):
            return key, False
        m = re.match(r"mtp_block\.layers\.(\d+)\.(.+)", key)
        if m is None:
            raise ValueError(f"Unexpected MTP runtime key: {key!r}")
        idx, tail = int(m.group(1)), m.group(2)

        if self.mode == "append_after_backbone":
            rest = tail
            if self.unwrap_decoder_layer and rest.startswith("decoder_layer."):
                rest = rest[len("decoder_layer.") :]
            if rest.startswith("final_layernorm."):
                rest = "shared_head.norm." + rest[len("final_layernorm.") :]
            return f"layers.{self.num_backbone_layers + idx}.{rest}", True

        head, _, param = tail.partition(".")
        if head == "decoder_layer":
            return f"mtp.layers.{idx}.{tail if not self.unwrap_decoder_layer else param}", True
        shared_map = {
            "enorm": "pre_fc_norm_embedding",
            "hnorm": "pre_fc_norm_hidden",
            "final_layernorm": "norm",
            "eh_proj": "fc",
        }
        if head in shared_map:
            if idx != 0:
                raise ValueError(f"{self.mode} shares top-level norms/fc at idx=0, got layer idx={idx}")
            return f"mtp.{shared_map[head]}.{param}", True
        return f"mtp.layers.{idx}.{tail}", True

    def is_mtp_hf_key(self, hf_key: str, *, prefix: str = "model.") -> bool:
        if prefix and not hf_key.startswith(prefix):
            # Qwen3.5/DSpark 的 mtp.* 键可位于顶层（无 adapter prefix）；append_after_backbone 必须严格限定在 prefix 内
            if self.mode in ("mtp_prefix", "direct_mtp_stages"):
                return hf_key.startswith("mtp.")
            return False
        short = hf_key[len(prefix) :] if prefix else hf_key
        if self.mode in ("mtp_prefix", "direct_mtp_stages"):
            return short.startswith("mtp.") or hf_key.startswith("mtp.")
        m = re.match(r"layers\.(\d+)\.", short)
        return m is not None and int(m.group(1)) >= self.num_backbone_layers


@dataclass(frozen=True)
class StandardHFWeightAdapter(HFWeightAdapter):
    """Declarative HF <-> runtime adapter for post-3B keys (``.mlp.experts`` /
    ``.mlp.gate``)."""

    # 预留声明式 StandardHFWeightAdapter 与 MTPKeyRule 接缝（自定义投影命名、非门控单投影、按层异构专家数与三类 MTP 映射）；默认 gate/up/down + 门控 + 同构专家 + 主干后追加 MTP
    prefix: str = "model."
    expert_layout: ExpertLayout = "per_expert_split"
    # 预留自定义专家投影命名、非门控单投影及按层异构专家数元组；默认 gate/up/down + 门控 + 全层同构
    expert_proj_names: tuple[str, str, str] = ("gate_proj", "up_proj", "down_proj")
    is_gated: bool = True
    n_routed_experts: int | tuple[int, ...] | Callable[[int], int] = 0
    tie_word_embeddings: bool = False
    expert_bias_layout: Literal["match_weight", "stacked_gate_up_down"] = "match_weight"
    literal_rewrites: tuple[tuple[str, str], ...] = ()
    regex_rewrites: tuple[tuple[str, str], ...] = ()
    per_layer_rewrites: Callable[[int, str], str] | None = None
    mtp_rule: MTPKeyRule | None = None
    unprefixed_roots: tuple[str, ...] = ("lm_head.", "mtp.")

    def __post_init__(self) -> None:
        if self.expert_layout not in _VALID_EXPERT_LAYOUTS:
            raise ValueError(
                f"Unsupported expert_layout {self.expert_layout!r}; expected one of {sorted(_VALID_EXPERT_LAYOUTS)}"
            )
        if (
            self.mtp_rule is not None
            and self.mtp_rule.mtp_expert_layout is not None
            and self.mtp_rule.mtp_expert_layout not in _VALID_EXPERT_LAYOUTS
        ):
            raise ValueError(
                f"Unsupported expert_layout {self.mtp_rule.mtp_expert_layout!r}; "
                f"expected one of {sorted(_VALID_EXPERT_LAYOUTS)}"
            )

    def _effective_layout(self, *, is_mtp: bool) -> ExpertLayout:
        if is_mtp and self.mtp_rule is not None and self.mtp_rule.mtp_expert_layout is not None:
            return self.mtp_rule.mtp_expert_layout
        return self.expert_layout

    def _is_stacked_bias(self, *, is_mtp: bool) -> bool:
        return (
            self._effective_layout(is_mtp=is_mtp) != "per_expert_split"
            or self.expert_bias_layout == "stacked_gate_up_down"
        )

    @staticmethod
    def _layer_idx_for(key: str) -> int | None:
        m = re.search(r"(?:^|\.)layers\.(\d+)(?:\.|$)", key)
        if m is None:
            m = re.search(r"(?:^|\.)mtp\.(\d+)(?:\.|$)", key)
        return int(m.group(1)) if m is not None else None

    def _experts_for_key(self, key: str, *, is_mtp: bool = False, layer_idx: int | None = None) -> int:
        n: int | tuple[int, ...] | Callable[[int], int]
        if is_mtp and self.mtp_rule is not None and self.mtp_rule.mtp_n_routed_experts is not None:
            n = self.mtp_rule.mtp_n_routed_experts
        else:
            n = self.n_routed_experts
        if layer_idx is None:
            layer_idx = self._layer_idx_for(key)
        idx = layer_idx
        # append_after_backbone 落盘后层号偏移 num_backbone_layers，统一折算回相对 MTP 层号后再查 callable/tuple
        if is_mtp and self.mtp_rule is not None and self.mtp_rule.mode == "append_after_backbone":
            m_mtp = re.search(r"(?:^|\.)mtp\.(?:layers\.)?(\d+)\.", key)
            if m_mtp is not None:
                idx = int(m_mtp.group(1))
            elif layer_idx is not None and layer_idx >= self.mtp_rule.num_backbone_layers:
                idx = layer_idx - self.mtp_rule.num_backbone_layers
        if isinstance(n, int):
            count = n
        elif callable(n):
            assert idx is not None, f"Callable n_routed_experts requires a layer index in {key!r}"
            count = n(idx)
        else:
            assert idx is not None, f"Per-layer n_routed_experts requires a layer index in {key!r}"
            count = n[idx]
        if count <= 0:
            raise ValueError(f"Resolved n_routed_experts={count} for key {key!r}; expected positive expert count")
        return count

    def to_hf_key_list(self, key: str) -> list[str]:
        if self.tie_word_embeddings and "lm_head" in key:
            key = key.replace("lm_head", "embed_tokens")

        original_layer_idx = self._layer_idx_for(key)
        is_mtp = False
        if self.mtp_rule is not None:
            key, is_mtp = self.mtp_rule.rewrite_key(key)

        if (
            self.prefix
            and not key.startswith(self.prefix)
            and not (self.unprefixed_roots and key.startswith(self.unprefixed_roots))
        ):
            key = self.prefix + key

        if self.per_layer_rewrites is not None and not is_mtp:
            layer_idx = original_layer_idx if original_layer_idx is not None else self._layer_idx_for(key)
            if layer_idx is not None:
                key = self.per_layer_rewrites(layer_idx, key)

        for src, dst in self.literal_rewrites:
            key = key.replace(src, dst)
        for pattern, repl in self.regex_rewrites:
            key = re.sub(pattern, repl, key)

        layout = self._effective_layout(is_mtp=is_mtp)
        return self._expand_expert_key(key, layout, is_mtp=is_mtp, layer_idx=original_layer_idx)

    def _expand_expert_key(self, key: str, layout: ExpertLayout, *, is_mtp: bool, layer_idx: int | None) -> list[str]:
        gate_name, up_name, down_name = self.expert_proj_names
        down_bias_name = f"{down_name}_bias"
        if layout == "per_expert_split":
            if "fused_w1w3.weight" in key:
                n_exp = self._experts_for_key(key, is_mtp=is_mtp, layer_idx=layer_idx)
                projs = (gate_name, up_name) if self.is_gated else (up_name,)
                return [key.replace("fused_w1w3.weight", f"{i}.{p}.weight") for i in range(n_exp) for p in projs]
            if "fused_w1.weight" in key:
                n_exp = self._experts_for_key(key, is_mtp=is_mtp, layer_idx=layer_idx)
                return [key.replace("fused_w1.weight", f"{i}.{up_name}.weight") for i in range(n_exp)]
            if "fused_w2.weight" in key:
                n_exp = self._experts_for_key(key, is_mtp=is_mtp, layer_idx=layer_idx)
                return [key.replace("fused_w2.weight", f"{i}.{down_name}.weight") for i in range(n_exp)]
            if self.expert_bias_layout == "match_weight":
                if "fused_w1w3.bias" in key:
                    n_exp = self._experts_for_key(key, is_mtp=is_mtp, layer_idx=layer_idx)
                    projs = (gate_name, up_name) if self.is_gated else (up_name,)
                    return [key.replace("fused_w1w3.bias", f"{i}.{p}.bias") for i in range(n_exp) for p in projs]
                if "fused_w1.bias" in key:
                    n_exp = self._experts_for_key(key, is_mtp=is_mtp, layer_idx=layer_idx)
                    return [key.replace("fused_w1.bias", f"{i}.{up_name}.bias") for i in range(n_exp)]
                if "fused_w2.bias" in key:
                    n_exp = self._experts_for_key(key, is_mtp=is_mtp, layer_idx=layer_idx)
                    return [key.replace("fused_w2.bias", f"{i}.{down_name}.bias") for i in range(n_exp)]
            elif self.expert_bias_layout == "stacked_gate_up_down":
                if "fused_w1w3.bias" in key:
                    return [key.replace("fused_w1w3.bias", "gate_up_proj_bias")]
                if "fused_w2.bias" in key:
                    return [key.replace("fused_w2.bias", down_bias_name)]
                if "fused_w1.bias" in key:
                    return [key.replace("fused_w1.bias", f"{up_name}_bias")]
            return [key]

        if layout not in ("stacked_3d_gate_up_down", "stacked_3d_in_out"):
            raise ValueError(f"Unsupported expert_layout {layout!r}")
        if "fused_w1w3.weight" in key:
            return [key.replace("fused_w1w3.weight", "gate_up_proj")]
        if "fused_w1.weight" in key:
            return [key.replace("fused_w1.weight", up_name)]
        if "fused_w2.weight" in key:
            return [key.replace("fused_w2.weight", down_name)]

        if "fused_w1w3.bias" in key:
            return [key.replace("fused_w1w3.bias", "gate_up_proj_bias")]
        if "fused_w2.bias" in key:
            return [key.replace("fused_w2.bias", down_bias_name)]
        if "fused_w1.bias" in key:
            return [key.replace("fused_w1.bias", f"{up_name}_bias")]
        return [key]

    def hf_tensor_to_canonical(self, name: str, loaded_tensor: torch.Tensor) -> torch.Tensor:
        if not any(tok in name for tok in _FUSED_EXPERT_TOKENS):
            return loaded_tensor
        is_mtp = name.startswith(("mtp_block.", "mtp."))
        layout = self._effective_layout(is_mtp=is_mtp)
        is_bias = any(tok + "bias" in name for tok in _FUSED_EXPERT_TOKENS)

        if is_bias:
            if "fused_w2.bias" in name:
                # fused_w2.bias 在行并行分组线性中为 2D (E, H)；stacked bias 原样保留，per-expert 1D 拼接后恢复 (n_exp, H)
                if self._is_stacked_bias(is_mtp=is_mtp):
                    return loaded_tensor
                if loaded_tensor.ndim == 1:
                    n_exp = self._experts_for_key(name, is_mtp=is_mtp, layer_idx=self._layer_idx_for(name))
                    return loaded_tensor.reshape(n_exp, -1)
                return loaded_tensor
            # fused_w1w3.bias / fused_w1.bias（列并行）运行时恒为 1D (E*out,)
            if self._is_stacked_bias(is_mtp=is_mtp) and loaded_tensor.ndim > 1:
                return loaded_tensor.reshape(-1)
            return loaded_tensor

        if layout == "per_expert_split" or layout == "stacked_3d_gate_up_down":
            return loaded_tensor.flatten(0, 1) if loaded_tensor.ndim == 3 else loaded_tensor
        if layout == "stacked_3d_in_out":
            return loaded_tensor.transpose(1, 2).flatten(0, 1) if loaded_tensor.ndim == 3 else loaded_tensor
        raise ValueError(f"Unsupported expert_layout {layout!r}")

    def param_to_safetensor(self, safetensor: torch.Tensor, hf_param_name: str) -> torch.Tensor:
        if ".experts." not in hf_param_name or "shared_expert" in hf_param_name:
            return safetensor
        is_mtp = hf_param_name.startswith("mtp.") or (
            self.mtp_rule is not None and self.mtp_rule.is_mtp_hf_key(hf_param_name, prefix=self.prefix)
        )
        layout = self._effective_layout(is_mtp=is_mtp)
        _, up_name, down_name = self.expert_proj_names
        down_bias_name = f"{down_name}_bias"
        stacked_bias = self._is_stacked_bias(is_mtp=is_mtp)

        # stacked bias 在 HF 中以 [E, out] 2D 键（gate_up_proj_bias / down_proj_bias / {up_name}_bias）保存
        if hf_param_name.endswith("gate_up_proj_bias") or hf_param_name.endswith(down_bias_name):
            n_exp = self._experts_for_key(hf_param_name, is_mtp=is_mtp)
            return safetensor.reshape(n_exp, -1)
        if stacked_bias and hf_param_name.endswith(f".{up_name}_bias"):
            n_exp = self._experts_for_key(hf_param_name, is_mtp=is_mtp)
            return safetensor.reshape(n_exp, -1)

        if layout == "per_expert_split":
            # CheckpointIO 按 dim0 将 (E, H) 的 fused_w2.bias 切成 (1, H) 切片，落盘 HF per-expert bias 为 1D (H,)
            if hf_param_name.endswith(f".{down_name}.bias") and safetensor.ndim == 2 and safetensor.shape[0] == 1:
                return safetensor.squeeze(0)
            return safetensor

        n_exp = self._experts_for_key(hf_param_name, is_mtp=is_mtp)
        down_key = f".{down_name}"
        if layout == "stacked_3d_gate_up_down":
            if hf_param_name.endswith("gate_up_proj") or hf_param_name.endswith(down_key):
                return safetensor.reshape(n_exp, -1, safetensor.shape[-1])
            if not self.is_gated and hf_param_name.endswith(f".{up_name}"):
                return safetensor.reshape(n_exp, -1, safetensor.shape[-1])
            return safetensor
        if layout == "stacked_3d_in_out":
            if (
                hf_param_name.endswith("gate_up_proj")
                or hf_param_name.endswith(down_key)
                or (not self.is_gated and hf_param_name.endswith(f".{up_name}"))
            ):
                return safetensor.reshape(n_exp, -1, safetensor.shape[-1]).transpose(1, 2).contiguous()
            return safetensor
        raise ValueError(f"Unsupported expert_layout {layout!r}")


_ReportLike = ExportedWeightReport | TowerExportReport | Sequence[TowerExportReport]


_QUANTIZED_DTYPES: frozenset[torch.dtype] = frozenset(
    dt
    for _name in (
        "float8_e4m3fn",
        "float8_e4m3fnuz",
        "float8_e5m2",
        "float8_e5m2fnuz",
        "int8",
        "uint8",
        "qint8",
        "quint8",
    )
    if (dt := getattr(torch, _name, None)) is not None
)
_COMPANION_WEIGHT_SCALE_SUFFIXES: tuple[str, ...] = (
    ".scale",
    ".weight_scale",
    ".weight_scale_2",
    ".qscale_weight",
    ".weight_scale_inv",
)


class _HFSavePlan(TypedDict):
    hf_dir: Path
    save_tasks: list[tuple[str, dict[str, torch.Tensor]]]


_VALID_EXPERT_LAYOUTS: frozenset[str] = frozenset(("per_expert_split", "stacked_3d_gate_up_down", "stacked_3d_in_out"))

_FUSED_EXPERT_TOKENS = ("fused_w1w3.", "fused_w1.", "fused_w2.")
