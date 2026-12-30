"""Shared HF anti-corruption checkpoint service (Rank 6).

Owns all HuggingFace checkpoint state and logic for execution models, keeping
``model_core`` free of HF fields and ``transformers``/``safetensors`` imports.
"""

from __future__ import annotations

import copy
import json
import os
import re
from collections.abc import Callable, Iterable, Iterator, Mapping
from concurrent.futures import Future, ThreadPoolExecutor, wait
from contextlib import contextmanager, nullcontext
from dataclasses import replace
from functools import reduce
from itertools import chain
from pathlib import Path
from shutil import copy as shutil_copy
from shutil import copytree
from typing import AbstractSet, Annotated, Any, cast

import torch
import torch.distributed as dist
import torch.nn as nn
from safetensors.torch import save_file
from torch.distributed.tensor import DTensor

from xtuner.v1.model_core.base import BaseModel
from xtuner.v1.model_core.fsdp_topology import materialize_meta_preserving_ties
from xtuner.v1.model_core.ports import (
    CheckpointExtension,
    CheckpointService,
    ConfigQuantScope,
    ExportedWeightReport,
    HeadLoadPlan,
    TowerExportReport,
)
from xtuner.v1.model_core.types import DEVICE, DEVICE_MODULE, HeadConfig, is_float8_weight
from xtuner.v1.ops.quant import FP8Block128Dequantizer
from xtuner.v1.ops_core.quant import WeightDequantizer
from xtuner.v1.utils import profile_time_and_memory
from xtuner.v1.utils.load_spec import HFLoadPlan, LoadSpec
from xtuner.v1.utils.loader import HFCheckpointLoader

from .adapter import (
    _COMPANION_WEIGHT_SCALE_SUFFIXES,
    _QUANTIZED_DTYPES,
    AsyncHFResources,
    AsyncHFSaveHandle,
    HFHeadPolicy,
    HFWeightAdapter,
    PreparedHFParams,
    StandardHFWeightAdapter,
    _ReportLike,
)
from .async_save import _AsyncSaveMixin
from .save_buckets import (
    _apply_hf_config_export_patches,
    _apply_scoped_quantization_cleanup,
    _hf_config_to_dict,
    _SaveBucketMixin,
    export_hf_config_dict,
    update_weight_map_from_safetensors_index,
)


__all__ = [
    "CheckpointIO",
    "ComposeCheckpointIO",
    "FP8Block128Dequantizer",
    "WeightDequantizer",
    "assert_dcp_dir_not_pre_3b_legacy",
    "assert_dcp_not_pre_3b_legacy",
    "bind_compose_checkpoint_io",
    "bind_hf_checkpoint_io",
    "export_hf_config_dict",
    "update_weight_map_from_safetensors_index",
]


_PRE_3B_LEGACY_DCP_KEY_RE: re.Pattern[str] = re.compile(
    r"(^|\.)(layers\.\d+|decoder_layer)\.(experts|gate|shared_experts|shared_expert_gate)(\.|$)"
    r"|(^|\.)(layers\.\d+|decoder_layer)\.hc_(attn|ffn)_(fn|base|scale)(\.|$)"
)


def assert_dcp_not_pre_3b_legacy(checkpoint_keys: Iterable[str]) -> None:
    """Fail fast with an actionable message if a user passes a pre-3B DCP checkpoint."""
    legacy_hits = sorted(k for k in checkpoint_keys if _PRE_3B_LEGACY_DCP_KEY_RE.search(k))
    if legacy_hits:
        raise RuntimeError(
            f"Pre-3B DCP checkpoint format is no longer supported (found legacy key {legacy_hits[0]!r}); "
            "please load exported HuggingFace weights via from_hf instead."
        )


def assert_dcp_dir_not_pre_3b_legacy(weights_dir: str | os.PathLike[str]) -> None:
    """Fail fast before ``dcp.load`` when ``weights_dir`` is a pre-3B flat-MoE / flat-HC DCP directory."""
    from torch.distributed.checkpoint import FileSystemReader

    metadata = FileSystemReader(str(weights_dir)).read_metadata()
    assert_dcp_not_pre_3b_legacy(metadata.state_dict_metadata.keys())


def _save_file(tensors: dict[str, torch.Tensor], filename: Path | str, metadata: dict[str, str] | None = None) -> None:
    if not tensors:
        return
    save_file(tensors, filename, metadata=metadata)


class CheckpointIO(_AsyncSaveMixin, _SaveBucketMixin, CheckpointService):
    """Service owning HF checkpoint load/save, async staging, and F1/F2 validation."""

    def __init__(
        self,
        model: BaseModel[Any],
        *,
        hf_weight_adapter: HFWeightAdapter | None = None,
        weight_dequantizer: WeightDequantizer | None = None,
        hf_key_mapping: Mapping[str, str] | None = None,
        raw_hf_config: Mapping[str, Any] | None = None,
        head_policy: HFHeadPolicy | None = None,
        head_config: HeadConfig | None = None,
        config_scope: ConfigQuantScope = "text_config",
        tower_name: str | None = None,
        extension: CheckpointExtension | None = None,
    ) -> None:
        self.model = model
        self.hf_weight_adapter = hf_weight_adapter
        # 预留流式 get_tensor 伴生 scale 解量化协议以扩展 MXFP8/NVFP4；当前仅内置默认 FP8-128 解量化器
        self.weight_dequantizer: WeightDequantizer = weight_dequantizer or FP8Block128Dequantizer()
        self.hf_key_mapping: dict[str, str] | None = dict(hf_key_mapping) if hf_key_mapping is not None else None
        self.extension = extension
        self._head_policy_explicit: HFHeadPolicy | None = head_policy
        self._head_config_init: HeadConfig | None = head_config
        self._head_policy_cache: HFHeadPolicy | None = None
        self._head_cfg_snapshot: tuple[int, str | None] | None = None
        self.raw_hf_config: dict[str, Any] | None = (
            copy.deepcopy(dict(raw_hf_config)) if raw_hf_config is not None else None
        )
        self.config_scope: ConfigQuantScope = config_scope
        self.tower_name = tower_name or type(model).__name__
        self.load_spec_mapping: dict[str, LoadSpec] = {}
        self._load_spec_initialized = False
        self._read_device: torch.device | None = None
        self._hf_path: Path | None = None
        self._async_hf_tensor_cache: dict[tuple[object, ...], torch.Tensor] = {}
        self._pending_async_hf: AsyncHFSaveHandle | None = None
        self._async_hf_resources: AsyncHFResources | None = None
        self.last_export_report: TowerExportReport | ExportedWeightReport | None = None
        self._async_snapshot_dtypes: dict[str, torch.dtype] = {}

    def _async_runtime_io(self) -> tuple[str, Any, Callable[[dict[str, torch.Tensor], Path | str], None]]:
        return DEVICE, DEVICE_MODULE, _save_file

    @property
    def hf_path(self) -> Path | None:
        return self._hf_path

    @property
    def head_policy(self) -> HFHeadPolicy:
        if self._head_policy_explicit is not None:
            return self._head_policy_explicit
        # 延迟读取 model.config.head_config（兼容构造期早于 config 赋值及运行期 type 切换）
        cfg = getattr(self.model, "config", None)
        hc = self._head_config_init if self._head_config_init is not None else getattr(cfg, "head_config", None)
        snap = (id(hc), getattr(hc, "type", None))
        if self._head_policy_cache is None or self._head_cfg_snapshot != snap:
            self._head_policy_cache = HFHeadPolicy(hc)
            self._head_cfg_snapshot = snap
        return self._head_policy_cache

    @head_policy.setter
    def head_policy(self, value: object) -> None:
        self._head_policy_explicit = cast(HFHeadPolicy, value)

    def _clean_name(self, name: str) -> str:
        fn = getattr(self.model, "_clean_param_name", None)
        return fn(name) if callable(fn) else name.replace("_orig_mod.", "")

    def _sync_model_precision(self) -> None:
        sync_fn = getattr(self.model, "sync_precision", None)
        if callable(sync_fn):
            sync_fn()

    def _partition_save_params(
        self, hf_dir: Path, safetensors_prefix: str, save_dtype: torch.dtype
    ) -> tuple[list[tuple[torch.Tensor, LoadSpec]], dict[str, str], dict[str, torch.dtype]]:
        """Partition save params via ``CheckpointExtension.save_custom_param``, tracking custom keys and dtypes."""
        del save_dtype
        self._sync_model_precision()
        params = self._load_spec_params()
        if self.extension is None:
            return params, {}, {}
        buffer_names = {self._clean_name(name) for name, _ in self.model.named_buffers()}
        remaining: list[tuple[torch.Tensor, LoadSpec]] = []
        custom_weight_map: dict[str, str] = {}
        custom_dtypes: dict[str, torch.dtype] = {}
        for param, spec in params:
            actual_dtype = (
                self.model.precision.save_dtype(spec.name, param.dtype, is_buffer=spec.name in buffer_names)
                if param.is_floating_point()
                else param.dtype
            )
            filename = self.extension.save_custom_param(
                param,
                spec,
                hf_dir=hf_dir,
                safetensors_prefix=safetensors_prefix,
                save_dtype=actual_dtype,
            )
            if filename is None:
                remaining.append((param, spec))
            else:
                for hf_key in spec.global_hf_keys:
                    custom_weight_map[hf_key] = filename
                    custom_dtypes[hf_key] = actual_dtype
        return remaining, custom_weight_map, custom_dtypes

    def _iter_model_entries(self) -> Iterable[tuple[str, torch.Tensor]]:
        """Yield cleaned parameter/buffer names with tensors in module order (explicit stack, no recursion cycle)."""
        stack: list[tuple[str, nn.Module]] = [("", self.model)]
        while stack:
            prefix, module = stack.pop()
            for name, param in chain(
                module.named_parameters(recurse=False, prefix=prefix),
                module.named_buffers(recurse=False, prefix=prefix),
            ):
                yield self._clean_name(name), param
            for name, child in reversed(list(module.named_children())):
                stack.append((f"{prefix}.{name}" if prefix else name, child))

    @contextmanager
    def _materialize_and_sync(self, device: torch.device) -> Iterator[None]:
        to_empty = getattr(self.model, "_to_empty_meta", None)
        if to_empty is not None:
            to_empty(device)
        else:
            materialize_meta_preserving_ties(self.model, device)
        ctx = nullcontext() if device.type == "cpu" else profile_time_and_memory("[HF loading cost]")
        with torch.no_grad(), ctx:
            yield
            if device.type != "cpu":
                torch.accelerator.synchronize()
            torch.cpu.synchronize()

    def _require_load_spec(self, name: str) -> LoadSpec:
        load_spec = self.load_spec_mapping.get(name)
        if load_spec is None:
            raise RuntimeError(f"Internal Error. Parameter {name} not found in load_spec_mapping.")
        return load_spec

    @staticmethod
    def load_raw_hf_config(source: str | os.PathLike[str] | bytes | Mapping[str, Any]) -> dict[str, Any]:
        """Day-0 HF ``config.json`` reader supporting PathLike, dir, file, JSON text and Mapping (F4)."""
        if not isinstance(source, (str, bytes, os.PathLike, Mapping)):
            raise TypeError(f"Unsupported HF config source type: {type(source).__name__}")
        if isinstance(source, Mapping):
            return copy.deepcopy(dict(source))
        if isinstance(source, bytes):
            parsed: Any = json.loads(source.decode("utf-8"))
        elif isinstance(source, str) and source.strip().startswith("{"):
            parsed = json.loads(source)
        else:
            path = Path(source.strip() if isinstance(source, str) else source)
            cfg_path = path if path.is_file() else path / "config.json"
            with cfg_path.open(encoding="utf-8") as f:
                parsed = json.load(f)
        if not isinstance(parsed, dict):
            raise ValueError(f"HF config JSON must be an object, got {type(parsed).__name__}")
        return parsed

    @staticmethod
    def load_raw_hf_config_with_dir(
        source: str | os.PathLike[str] | bytes | Mapping[str, Any],
    ) -> tuple[dict[str, Any], Path | None]:
        """Parse raw HF config once and return its persistent source directory when the input was a path."""
        raw_cfg = CheckpointIO.load_raw_hf_config(source)
        if isinstance(source, (Mapping, bytes)) or (isinstance(source, str) and source.strip().startswith("{")):
            return raw_cfg, None
        path = Path(source.strip() if isinstance(source, str) else source)
        return raw_cfg, path if path.is_dir() else path.parent

    def _sync_raw_hf_config_from_path(self, path: Path) -> None:
        cfg_path = path if path.is_file() else path / "config.json"
        if cfg_path.is_file():
            self.raw_hf_config = self.load_raw_hf_config(cfg_path)

    def set_hf(self, hf_path: str | os.PathLike[str]) -> None:
        self._hf_path = Path(hf_path)
        self._sync_raw_hf_config_from_path(self._hf_path)

    def assert_load_spec_initialized(self) -> None:
        assert self._load_spec_initialized, (
            f"{type(self.model).__name__} init_load_spec() must run before HF I/O. "
            "See docs/design/load_spec_refactor.md §5.2."
        )

    def ensure_load_spec_initialized(self) -> None:
        if not self._load_spec_initialized:
            self.init_load_spec()

    def on_weights_rematerialized(self) -> None:
        self.init_load_spec()

    def init_load_spec(self) -> None:
        model = self.model
        load_spec_mapping: dict[str, LoadSpec] = {}
        for raw_name, param in model.state_dict().items():
            name = self._clean_name(raw_name)
            hf_keys = self._apply_hf_key_mapping(self.to_hf_key_list(name))
            runtime_tensor = param._local_tensor if isinstance(param, DTensor) else param
            runtime_is_float8 = is_float8_weight(runtime_tensor)
            origin_shape = tuple(cast(Any, runtime_tensor)._ori_shape) if runtime_is_float8 else None
            load_spec_mapping[name] = LoadSpec.from_tensor(
                name=name, hf_keys=hf_keys, tensor=param, origin_shape=origin_shape
            )
        # F1: 写入 self.load_spec_mapping 之前先做逐 slice 双射校验（meta 设备零显存）。
        self.validate_weight_mapping_bijection(load_spec_mapping)
        self.load_spec_mapping = load_spec_mapping
        self._load_spec_initialized = True

    def _apply_hf_key_mapping(self, hf_keys: list[str]) -> list[str]:
        cfg = getattr(self.model, "config", None)
        mapping = self.hf_key_mapping if self.hf_key_mapping is not None else getattr(cfg, "hf_key_mapping", None)
        if not mapping:
            return list(hf_keys)
        mapped: list[str] = []
        for key in hf_keys:
            best_pat: str | None = None
            best_len = -1
            for pattern in mapping:
                if (m := re.search(pattern, key)) is not None and (m.end() - m.start()) > best_len:
                    best_len, best_pat = m.end() - m.start(), pattern
            mapped.append(key if best_pat is None else re.sub(best_pat, mapping[best_pat], key))
        return mapped

    def to_hf_key_list(self, runtime_name: str) -> list[str]:
        clean_name = self._clean_name(runtime_name)
        adapter = cast(HFWeightAdapter | None, self.hf_weight_adapter)
        if adapter is not None:
            # value_head 绝不与 embedding 共享权重键：抑制 adapter 层 tie 改写后再映射到 value_head
            if self.head_policy.type == "value_head" and getattr(adapter, "tie_word_embeddings", False):
                if isinstance(adapter, StandardHFWeightAdapter):
                    hf_keys = replace(adapter, tie_word_embeddings=False).to_hf_key_list(clean_name)
                else:
                    hf_keys = [k.replace("embed_tokens", "value_head") for k in adapter.to_hf_key_list(clean_name)]
            else:
                hf_keys = adapter.to_hf_key_list(clean_name)
        else:
            hf_keys = [clean_name]
        return self.head_policy.map_hf_keys(clean_name, hf_keys)

    def hf_tensor_to_canonical(self, name: str, loaded_tensor: torch.Tensor) -> torch.Tensor:
        fn = getattr(self.hf_weight_adapter, "hf_tensor_to_canonical", None)
        return fn(name, loaded_tensor) if callable(fn) else loaded_tensor

    def param_to_safetensor(self, safetensor: torch.Tensor, hf_param_name: str) -> torch.Tensor:
        fn = getattr(self.hf_weight_adapter, "param_to_safetensor", None)
        return fn(safetensor, hf_param_name) if callable(fn) else safetensor

    def validate_weight_mapping_bijection(
        self,
        load_specs: Mapping[str, LoadSpec | list[str]] | None = None,
        params: Mapping[str, torch.Tensor] | None = None,
        tie_word_embeddings: bool | None = None,
    ) -> dict[str, tuple[str, int]]:
        """F1 per-slice bijection ``hf_key -> (runtime_name, slice_idx)`` check (0-VRAM meta-safe)."""
        specs = self.load_spec_mapping if load_specs is None else load_specs
        if params is not None:
            params_map: Mapping[str, torch.Tensor] = params
        elif hasattr(self.model, "named_parameters"):
            params_map = {self._clean_name(n): p for n, p in self.model.named_parameters(remove_duplicate=False)}
        else:
            params_map = {}
        if tie_word_embeddings is None:
            cfg = getattr(self.model, "config", None)
            tie_emb = bool(
                getattr(self.hf_weight_adapter, "tie_word_embeddings", False)
                or getattr(cfg, "tie_word_embeddings", False)
                or getattr(cfg, "tie_head", False)
            )
        else:
            tie_emb = tie_word_embeddings
        hf_to_source: dict[str, tuple[str, int]] = {}
        for runtime_name, spec in specs.items():
            hf_keys = spec.global_hf_keys if isinstance(spec, LoadSpec) else list(spec)
            if not hf_keys:
                if runtime_name in params_map:
                    raise ValueError(f"Parameter {runtime_name!r} mapped to empty HF key list []")
                continue
            for slice_idx, hk in enumerate(hf_keys):
                prev = hf_to_source.get(hk)
                if prev is not None and not (
                    tie_emb
                    and prev[0] != runtime_name
                    and prev[1] == slice_idx
                    and params_map.get(prev[0]) is not None
                    and params_map.get(prev[0]) is params_map.get(runtime_name)
                ):
                    raise ValueError(
                        f"HF weight key collision on {hk!r}: ({prev[0]!r}, slice={prev[1]}) "
                        f"collides with ({runtime_name!r}, slice={slice_idx})"
                    )
                hf_to_source[hk] = (runtime_name, slice_idx)
        return hf_to_source

    def validate_against_checkpoint_index(
        self,
        checkpoint_keys: AbstractSet[str],
        *,
        allowed_missing: AbstractSet[str] | None = None,
        allowed_extra: AbstractSet[str] | None = None,
    ) -> dict[str, tuple[str, int]]:
        """Validate bijection and completeness against on-disk HF index keys (F1)."""
        bijection = self.validate_weight_mapping_bijection()
        expected = set(bijection.keys())
        present = set(checkpoint_keys)
        missing = expected - present - set(allowed_missing or ())
        # 预留接缝：量化 companion_keys 自动在 strict=True 加载时豁免，避免模型私有量化格式侵入 BaseModel
        exempt = {c for hk in expected for c in self.weight_dequantizer.companion_keys(hk, present)}
        unexpected = present - expected - set(allowed_extra or ()) - exempt
        if missing or unexpected:
            raise RuntimeError(
                f"Missing keys in checkpoint: {sorted(missing) or '{}'} "
                f"(count={len(missing)}). Unexpected keys: {sorted(unexpected) or '{}'} (count={len(unexpected)})."
            )
        return bijection

    def from_hf(
        self, hf_path: str | os.PathLike[str], strict: bool = True, *, load_device: torch.device | str | None = None
    ) -> tuple[
        Annotated[set[str], "loaded keys"], Annotated[set[str], "unloaded keys"], Annotated[set[str], "missing keys"]
    ]:
        """Load checkpoint parameters with F1 bijection and strict index checks."""
        self.init_load_spec()
        self.assert_load_spec_initialized()
        self.set_hf(hf_path)
        hf_loader = HFCheckpointLoader(str(hf_path))
        head_load = self._prepare_head_load(hf_loader)
        loaded_keys, unloaded_keys, missing_keys = self._load_params(
            hf_loader, strict=strict, head_load=head_load, load_device=load_device
        )
        return self._finish_head_load(head_load, loaded_keys, unloaded_keys, missing_keys)

    def _prepare_head_load(self, checkpoint_loader: HFCheckpointLoader) -> HeadLoadPlan:
        """Validate checkpoint role and compute head-only strict exemptions via ``HFHeadPolicy``."""
        # 未显式指定 head_policy/head_config 且 config.head_config 为 None 的是非语言塔，不做 lm_head/value_head 角色校验
        if (
            self._head_policy_explicit is None
            and self._head_config_init is None
            and getattr(getattr(self.model, "config", None), "head_config", None) is None
        ) or getattr(self.head_policy, "type", "lm_head") is None:
            head_load = HeadLoadPlan(set(), set())
        else:
            checkpoint_keys = set(checkpoint_loader.weight_map)
            self.head_policy.validate_checkpoint(checkpoint_keys)
            adapter = cast(HFWeightAdapter | None, self.hf_weight_adapter)
            actor_hf_keys = self._apply_hf_key_mapping(
                adapter.to_hf_key_list("lm_head.weight") if adapter is not None else ["lm_head.weight"]
            )
            head_load = self.head_policy.load_exceptions(
                self.load_spec_mapping.get("lm_head.weight"), checkpoint_keys, actor_hf_keys
            )
            rule = adapter.mtp_rule if isinstance(adapter, StandardHFWeightAdapter) else None
            if (
                rule is not None
                and isinstance(adapter, StandardHFWeightAdapter)
                and getattr(self.model, "mtp_block", None) is None
                and getattr(self.model, "mtp", None) is None
                and (rule.mode != "append_after_backbone" or rule.num_backbone_layers > 0)
            ):
                # 未构建 MTP 时豁免 checkpoint 中合法的 MTP 键（append_after_backbone 仅豁免主干后追加层）
                unbuilt_mtp = {k for k in checkpoint_keys if rule.is_mtp_hf_key(k, prefix=adapter.prefix)}
                head_load = HeadLoadPlan(head_load.allowed_missing, head_load.allowed_extra | unbuilt_mtp)
        if self.extension is not None:
            expected_keys = {hk for spec in self.load_spec_mapping.values() for hk in spec.global_hf_keys}
            extra = self.extension.extra_tolerated_keys(checkpoint_loader, expected_keys)
            if extra:
                head_load = HeadLoadPlan(head_load.allowed_missing, head_load.allowed_extra | set(extra))
        return head_load

    @torch.no_grad()
    def _finish_head_load(
        self,
        head_load: HeadLoadPlan,
        loaded_keys: set[str],
        unloaded_keys: set[str],
        missing_keys: set[str],
    ) -> tuple[set[str], set[str], set[str]]:
        """Initialize an entirely absent critic head and reconcile key sets."""
        if not head_load.allowed_missing:
            return loaded_keys, unloaded_keys, missing_keys
        lm_head = getattr(self.model, "lm_head", None)
        if not isinstance(lm_head, nn.Linear):
            raise TypeError(
                "Cannot initialize critic value head: config has head_config.type='value_head' "
                "but model.lm_head is not nn.Linear."
            )
        self.head_policy.init_missing_head(lm_head, getattr(self.model.config, "hidden_size"))
        unloaded_keys.discard("lm_head.weight")
        missing_keys -= head_load.allowed_missing
        return loaded_keys, unloaded_keys, missing_keys

    def _require_hf_save_source(self) -> None:
        if (
            self._hf_path is None
            and getattr(self.model.config, "hf_config", None) is None
            and self.raw_hf_config is None
        ):
            raise NotImplementedError(
                "The model is not loaded from Huggingface, and the `hf_config` property is not implemented, "
                "so it cannot be saved in Huggingface format."
            )

    def save_hf(
        self,
        hf_dir: str | os.PathLike[str],
        save_dtype: torch.dtype = torch.bfloat16,
        safetensors_prefix: str = "model",
    ) -> TowerExportReport | ExportedWeightReport:
        """Save HF safetensors + config in a single tensor pass and return ``TowerExportReport`` (F2)."""
        self.init_load_spec()
        self.assert_load_spec_initialized()
        self._require_hf_save_source()
        hf_dir = Path(hf_dir)
        hf_dir.mkdir(parents=True, exist_ok=True)
        ctx = (
            profile_time_and_memory(f"[Saving HF to [{safetensors_prefix}]{hf_dir} cost]")
            if hasattr(DEVICE_MODULE, "reset_peak_memory_stats")
            else nullcontext()
        )
        with ctx:
            weight_map, report = self._write_shards_and_report(
                hf_dir, save_dtype=save_dtype, safetensors_prefix=safetensors_prefix, config_scope=self.config_scope
            )
            if not dist.is_initialized() or dist.get_rank() == 0:
                self._write_hf_index_and_config(hf_dir, weight_map, report)
            if dist.is_initialized():
                torch.distributed.barrier()
        self.last_export_report = report
        return report

    def save_hf_shard(
        self,
        hf_dir: str | os.PathLike[str],
        save_dtype: torch.dtype = torch.bfloat16,
        safetensors_prefix: str = "model",
        *,
        config_scope: ConfigQuantScope | None = None,
        tower_name: str | None = None,
    ) -> tuple[dict[str, str], TowerExportReport]:
        """Write safetensors shards only (no index/config.json) and record single-pass provenance."""
        self.init_load_spec()
        self.assert_load_spec_initialized()
        return self._write_shards_and_report(
            Path(hf_dir),
            save_dtype=save_dtype,
            safetensors_prefix=safetensors_prefix,
            config_scope=config_scope,
            tower_name=tower_name,
        )

    def _wait_save_task(self, tasks: list[Future[None]]) -> None:
        """Limit the number of concurrent save tasks to avoid OOM."""
        # The older version of xtuner does not have hf_save_worker attributes, using `getattr` avoid from unpickling
        # the old config for backward compatibility.
        if len(tasks) >= getattr(self.model.config, "hf_save_worker", 16):
            done, pending = wait(tasks)
            for future in done:
                if (exception := future.exception()) is not None:
                    raise exception
            tasks.clear()
            tasks.extend(pending)

    def _write_shards_and_report(
        self,
        hf_dir: Path,
        *,
        save_dtype: torch.dtype,
        safetensors_prefix: str,
        config_scope: ConfigQuantScope | None,
        tower_name: str | None = None,
    ) -> tuple[dict[str, str], TowerExportReport]:
        if hasattr(DEVICE_MODULE, "empty_cache"):
            DEVICE_MODULE.empty_cache()
        assert save_dtype in [torch.float8_e4m3fn, torch.bfloat16], f"save_dtype {save_dtype} is not supported"
        self.validate_weight_mapping_bijection()
        params, weight_map, exported_dtypes = self._partition_save_params(hf_dir, safetensors_prefix, save_dtype)
        save_executor = ThreadPoolExecutor(max_workers=self.model.config.hf_save_cfg.worker_per_rank)
        save_futures: list[Future[None]] = []
        try:
            for safetensor_name, names, tensors in self._iter_hf_save_chunks(
                params, save_dtype=save_dtype, safetensors_prefix=safetensors_prefix, skip_names=set(weight_map)
            ):
                pairs = dict(zip(names, tensors))
                weight_map.update(dict.fromkeys(names, safetensor_name))
                exported_dtypes.update({name: tensor.dtype for name, tensor in pairs.items()})
                save_futures.append(save_executor.submit(_save_file, pairs, hf_dir / safetensor_name))
                self._wait_save_task(save_futures)
            if save_futures:
                wait(save_futures)
                for future in save_futures:
                    future.result()
        finally:
            save_executor.shutdown(wait=True)
        if dist.is_initialized():
            world_size = dist.get_world_size()
            gathered_maps: list[dict[str, str]] = [{} for _ in range(world_size)]
            gathered_dtypes: list[dict[str, torch.dtype]] = [{} for _ in range(world_size)]
            dist.all_gather_object(gathered_maps, weight_map)
            dist.all_gather_object(gathered_dtypes, exported_dtypes)
        else:
            gathered_maps, gathered_dtypes = [weight_map], [exported_dtypes]
        merged_map: dict[str, str] = reduce(lambda x, y: x | y, gathered_maps, {})
        merged_dtypes: dict[str, torch.dtype] = reduce(lambda x, y: x | y, gathered_dtypes, {})
        return merged_map, self.build_tower_export_report(
            merged_map.keys(),
            weight_map=merged_map,
            key_dtypes=merged_dtypes,
            config_scope=config_scope,
            tower_name=tower_name,
        )

    def build_tower_export_report(
        self,
        exported_keys: Iterable[str],
        *,
        weight_map: Mapping[str, str] | None = None,
        key_dtypes: Mapping[str, torch.dtype] | None = None,
        config_scope: ConfigQuantScope | None = None,
        tower_name: str | None = None,
    ) -> TowerExportReport:
        """Build F2 provenance from actual exported dtypes and paired ``(base, scale)`` keys (no tensor pass)."""
        keys_set = frozenset(exported_keys)
        dtypes_map: dict[str, torch.dtype] = dict(key_dtypes or {})
        if (
            key_dtypes is None
            and self.load_spec_mapping
            and hasattr(self.model, "state_dict")
            and hasattr(self.model, "precision")
        ):
            self._sync_model_precision()
            buffer_names = (
                {self._clean_name(n) for n, _ in self.model.named_buffers()}
                if hasattr(self.model, "named_buffers")
                else set()
            )
            for raw_name, tensor in self.model.state_dict().items():
                clean = self._clean_name(raw_name)
                if (spec := self.load_spec_mapping.get(clean)) is not None:
                    dt = self.model.precision.save_dtype(clean, tensor.dtype, is_buffer=clean in buffer_names)
                    for hk in spec.global_hf_keys:
                        dtypes_map.setdefault(hk, dt)
        quant_keys = frozenset(k for k in keys_set if dtypes_map.get(k) in _QUANTIZED_DTYPES)
        declared_float = {
            hk
            for spec in self.load_spec_mapping.values()
            for hk in spec.global_hf_keys
            if dtypes_map.get(hk) not in _QUANTIZED_DTYPES
        }
        paired_scales: set[str] = set()
        present = set(keys_set)
        for base_k in sorted(keys_set):
            candidates = set(self.weight_dequantizer.companion_keys(base_k, present))
            if base_k.endswith(".weight"):
                stem = base_k[: -len(".weight")]
                candidates.update(stem + suf for suf in _COMPANION_WEIGHT_SCALE_SUFFIXES if stem + suf in present)
            paired_scales.update(
                sk for sk in candidates if sk != base_k and sk in present and sk not in declared_float
            )
        return TowerExportReport(
            tower_name=tower_name or self.tower_name,
            config_scope=config_scope or self.config_scope,
            weight_map=dict(weight_map) if weight_map is not None else {k: "" for k in sorted(keys_set)},
            quantized_keys=quant_keys,
            paired_scale_keys=frozenset(paired_scales),
            dtypes={k: str(dt) for k, dt in dtypes_map.items() if k in keys_set},
        )

    def export_hf_config_dict(
        self, report: _ReportLike | None = None, *, source_raw_config: Mapping[str, Any] | None = None
    ) -> dict[str, Any]:
        """Export HF ``config.json`` dict aligned with actual export report (F2)."""
        self.ensure_load_spec_initialized()
        base: Mapping[str, Any] | None = source_raw_config if source_raw_config is not None else self.raw_hf_config
        if base is None and (hf_cfg := getattr(getattr(self.model, "config", None), "hf_config", None)) is not None:
            base = _hf_config_to_dict(hf_cfg)
        cfg: dict[str, Any] = copy.deepcopy(dict(base)) if base is not None else {}
        rep = report or self.last_export_report
        if rep is None:
            planned_keys = [hk for spec in self.load_spec_mapping.values() for hk in spec.global_hf_keys]
            rep = self.build_tower_export_report(planned_keys)
        _apply_hf_config_export_patches(cfg, self.model, rep)
        return _apply_scoped_quantization_cleanup(cfg, rep)

    def _write_hf_index_and_config(
        self, hf_dir: Path | str, weight_map: Mapping[str, str], report: _ReportLike | None = None
    ) -> None:
        hf_dir = Path(hf_dir)
        hf_dir.mkdir(parents=True, exist_ok=True)
        cfg_dict: dict[str, Any] | None = None
        hf_cfg = getattr(self.model.config, "hf_config", None)
        if hf_cfg is not None:
            if hasattr(hf_cfg, "to_json_string"):
                cfg_dict = json.loads(hf_cfg.to_json_string(use_diff=True))
            else:
                cfg_dict = _hf_config_to_dict(hf_cfg)
        elif self._hf_path is not None or self.raw_hf_config is not None:
            for file in Path(self._hf_path).iterdir() if self._hf_path is not None else ():
                if file.name != "config.json" and file.suffix != ".safetensors":
                    target = hf_dir / file.name
                    if file.is_file():
                        shutil_copy(file, target)
                    elif file.is_dir():
                        copytree(file, target, ignore_dangling_symlinks=True, dirs_exist_ok=True)
            if self.raw_hf_config is not None:
                cfg_dict = copy.deepcopy(dict(self.raw_hf_config))
            elif self._hf_path is not None and (Path(self._hf_path) / "config.json").is_file():
                cfg_dict = copy.deepcopy(self.load_raw_hf_config(Path(self._hf_path)))
        else:
            raise RuntimeError("Internal Error, both config.hf_config, _hf_path and raw_hf_config are None")
        if cfg_dict is not None:
            rep = report or self.last_export_report
            patch_report = rep or TowerExportReport(
                tower_name=self.tower_name, config_scope=self.config_scope, weight_map=dict(weight_map)
            )
            cfg_dict = _apply_hf_config_export_patches(cfg_dict, self.model, patch_report)
            # F2: 依据真实导出报告清理残留 quantization_config（不触碰 MTP 对齐等其他字段）。
            if rep is not None:
                cfg_dict = _apply_scoped_quantization_cleanup(cfg_dict, rep)
            with open(hf_dir / "config.json", "w", encoding="utf-8") as f:
                json.dump(cfg_dict, f, indent=2, ensure_ascii=False)
        self._write_hf_index(hf_dir, weight_map)

    def _write_hf_index(self, hf_dir: Path, weight_map: Mapping[str, str]) -> None:
        with open(hf_dir / "model.safetensors.index.json", "w") as f:
            json.dump({"weight_map": dict(weight_map)}, f, indent=2, ensure_ascii=False)

    def _raise_on_unloaded_keys(
        self, missing_keys: set[str], unloaded_keys: set[str], allowed_missing: set[str]
    ) -> None:
        # Only value-head keys that will be randomly initialized are exempt; backbone gaps stay strict errors.
        bad_missing = missing_keys - allowed_missing
        bad_unloaded = {
            name for name in unloaded_keys if not set(self.load_spec_mapping[name].global_hf_keys) <= allowed_missing
        }
        if bad_missing or bad_unloaded:
            raise RuntimeError(
                f"Internal error, Missing keys in checkpoint: {bad_missing or '{}'}; "
                f"Unloaded keys in model: {bad_unloaded or '{}'}"
            )

    def prepare_hf(
        self, hf_path: str | os.PathLike[str], strict: bool = True
    ) -> PreparedHFParams | dict[str, PreparedHFParams]:
        """Read HF tensors into CPU memory without materializing the model."""
        self.init_load_spec()
        self.assert_load_spec_initialized()
        self.set_hf(hf_path)
        checkpoint_loader = HFCheckpointLoader(str(hf_path))
        head_load = self._prepare_head_load(checkpoint_loader)
        expected_keys = set(self.model.state_dict())
        if strict:
            self.validate_against_checkpoint_index(
                set(checkpoint_loader.weight_map),
                allowed_missing=head_load.allowed_missing,
                allowed_extra=head_load.allowed_extra,
            )
        missing_keys, loaded_keys = set[str](), set[str]()
        load_plans: dict[str, tuple[HFLoadPlan, list[torch.Tensor]]] = {}
        with torch.no_grad():
            for name, _ in self._iter_model_entries():
                if name not in expected_keys:
                    continue
                load_plan = self._require_load_spec(name).plan_hf_load()
                loaded_tensors, param_missing = self._read_hf_tensors(
                    load_plan.hf_keys, checkpoint_loader, device=torch.device("cpu")
                )
                if param_missing:
                    missing_keys.update(param_missing)
                else:
                    # Keep only the source regions owned by this rank.  This is
                    # important for CPU Teacher prefetch: retaining the full
                    # checkpoint tensor here defeats FSDP sharding and can
                    # multiply host-memory usage by the world size.
                    load_plans[name] = load_plan.localize_checkpoint(loaded_tensors, self.hf_tensor_to_canonical)
                    loaded_keys.add(name)
        unloaded_keys = expected_keys - loaded_keys
        if strict:
            self._raise_on_unloaded_keys(missing_keys, unloaded_keys, head_load.allowed_missing)
        return PreparedHFParams(load_plans, loaded_keys, unloaded_keys, missing_keys, head_load)

    def materialize_prepared_hf(
        self, prepared: object, *, device: torch.device | str | None = None
    ) -> tuple[set[str], set[str], set[str]] | None:
        """Materialize prepared CPU tensors into this rank's runtime parameters."""
        prepared_params = cast(PreparedHFParams, prepared)
        materialize_device = torch.device(DEVICE if device is None else device)
        with self._materialize_and_sync(materialize_device):
            for name, param in self._iter_model_entries():
                if name not in prepared_params.load_plans:
                    continue
                load_plan, loaded_tensors = prepared_params.load_plans[name]
                local_tensor = param._local_tensor if isinstance(param, DTensor) else param
                load_plan.load_into(loaded_tensors, local_tensor, canonicalize=self.hf_tensor_to_canonical)
        return self._finish_head_load(
            prepared_params.head_load,
            prepared_params.loaded_keys,
            prepared_params.unloaded_keys,
            prepared_params.missing_keys,
        )

    def _load_params(
        self,
        checkpoint_loader: HFCheckpointLoader,
        strict: bool = True,
        head_load: HeadLoadPlan | None = None,
        load_device: torch.device | str | None = None,
    ) -> tuple[set[str], set[str], set[str]]:
        materialize_device = torch.device(DEVICE if load_device is None else load_device)
        # The load spec (with hf_key_mapping applied) is the single source of truth
        # for the expected HF key set; strict checks and the copy loop below share it.
        present_hf_keys: set[str] = set(checkpoint_loader.weight_map)
        expected_keys = set(self.model.state_dict())
        if head_load is None:
            head_load = self._prepare_head_load(checkpoint_loader)
        if strict:
            self.validate_against_checkpoint_index(
                present_hf_keys, allowed_missing=head_load.allowed_missing, allowed_extra=head_load.allowed_extra
            )
        missing_keys, loaded_keys = set[str](), set[str]()
        with self._materialize_and_sync(materialize_device):
            for name, param in self._iter_model_entries():
                # Buffer like `rotary_emb.inv_freq` should not be loaded. However, it will be
                # transversed by `named_parameters` and `named_buffers`.
                if name not in expected_keys:
                    continue
                load_spec = self._require_load_spec(name)
                param_missing = (
                    self.extension.load_custom_param(param, load_spec, checkpoint_loader)
                    if self.extension is not None
                    else None
                )
                if param_missing is None:
                    param_missing = self._load_hf_param(param, load_spec, checkpoint_loader)
                missing_keys.update(param_missing)
                if not param_missing:
                    loaded_keys.add(name)
        unloaded_keys = expected_keys - loaded_keys
        if strict:
            self._raise_on_unloaded_keys(missing_keys, unloaded_keys, head_load.allowed_missing)
        return loaded_keys, unloaded_keys, missing_keys

    def _load_hf_param(
        self, param: torch.Tensor, load_spec: LoadSpec, checkpoint_loader: HFCheckpointLoader
    ) -> list[str]:
        """Unified HF load path for a single parameter / buffer (returns expected-but-missing hf_keys)."""
        local_tensor = param._local_tensor if isinstance(param, DTensor) else param
        load_plan = load_spec.plan_hf_load()
        loaded_tensors, missing_keys = self._read_hf_tensors(
            load_plan.hf_keys, checkpoint_loader, device=local_tensor.device
        )
        if missing_keys:
            return missing_keys
        load_plan.load_into(loaded_tensors, local_tensor, canonicalize=self.hf_tensor_to_canonical)
        return []

    def _load_spec_params(self) -> list[tuple[torch.Tensor, LoadSpec]]:
        ret: list[tuple[torch.Tensor, LoadSpec]] = []
        for name, param in self.model.state_dict().items():
            name = self._clean_name(name)
            load_spec = self.load_spec_mapping.get(name)
            if load_spec is None:
                raise ValueError(f"Internal Error. Parameter {name} not found in load_spec_mapping.")
            ret.append((param, load_spec))
        return ret

    def _read_hf_tensor(self, hf_key: str, checkpoint_loader: HFCheckpointLoader) -> torch.Tensor | None:
        dequantizer = self.weight_dequantizer
        tensor: torch.Tensor | None
        if isinstance(dequantizer, FP8Block128Dequantizer):
            if not (checkpoint_loader.is_key_exist(hf_key) and checkpoint_loader.is_key_exist(f"{hf_key}_scale_inv")):
                tensor = checkpoint_loader.load(hf_key)
            else:
                dev, dev_mod = DEVICE, DEVICE_MODULE
                if dev != "cuda" or not dev_mod.is_available() or dev_mod.get_device_capability() < (8, 9):
                    raise RuntimeError(
                        f"Float8 is not available on {dev}. Please convert the checkpoint from float8 "
                        "to bfloat16 on SM89 or later (H100+ GPUs)."
                    )
                tensor = dequantizer.dequantize(hf_key, checkpoint_loader.load, device=dev)
        elif not checkpoint_loader.is_key_exist(hf_key):
            return None
        else:
            target_device = self._read_device if self._read_device is not None else torch.device(DEVICE)
            tensor = dequantizer.dequantize(hf_key, checkpoint_loader.load, device=target_device)
        if tensor is None:
            return None
        if self.extension is not None:
            return self.extension.decode_loaded_tensor(hf_key, tensor, checkpoint_loader, rows=None)
        return tensor

    def _read_hf_tensors(
        self, hf_keys: list[str], checkpoint_loader: HFCheckpointLoader, *, device: torch.device
    ) -> tuple[list[torch.Tensor], list[str]]:
        """Read one plan's HF keys, dequantizing checkpoint FP8 via ``weight_dequantizer``."""
        loaded_tensors: list[torch.Tensor] = []
        missing_keys: list[str] = []
        dequantizer = self.weight_dequantizer
        present_keys: AbstractSet[str] = checkpoint_loader.weight_map.keys()
        prev_device, self._read_device = self._read_device, device
        try:
            for hf_key in hf_keys:
                if device.type == "cpu" and (
                    bool(dequantizer.companion_keys(hf_key, present_keys))
                    or checkpoint_loader.is_key_exist(f"{hf_key}_scale_inv")
                ):
                    raise NotImplementedError("Loading FP8 checkpoint tensors directly to CPU is not supported")
                tensor = self._read_hf_tensor(hf_key, checkpoint_loader)
                if tensor is None:
                    missing_keys.append(hf_key)
                else:
                    loaded_tensors.append(tensor.to(device))
        finally:
            self._read_device = prev_device
        return loaded_tensors, missing_keys

    def collect_full_state_dict(self, module: nn.Module) -> dict[str, torch.Tensor]:
        assert isinstance(module, (nn.Module,))
        ret: dict[str, torch.Tensor] = {}
        for name, param in module.state_dict().items():
            if isinstance(param, DTensor):
                from xtuner.v1.utils.interleaved_shard import RuntimeLayout, reconstruct_full_tensor

                param = (
                    reconstruct_full_tensor(param)
                    if RuntimeLayout.from_dtensor(param).is_interleaved
                    else param.full_tensor()
                )
            ret[name] = param
        return ret

    def read_hf_tensor(self, hf_key: str, checkpoint_loader: HFCheckpointLoader) -> torch.Tensor | None:
        return self._read_hf_tensor(hf_key, checkpoint_loader)

    def read_hf_tensors(
        self, hf_keys: list[str], checkpoint_loader: HFCheckpointLoader, *, device: torch.device
    ) -> tuple[list[torch.Tensor], list[str]]:
        return self._read_hf_tensors(hf_keys, checkpoint_loader, device=device)


def bind_hf_checkpoint_io(
    model: BaseModel[Any],
    *,
    adapter: HFWeightAdapter | None = None,
    dequantizer: WeightDequantizer | None = None,
    raw_hf_config: Mapping[str, Any] | None = None,
    hf_key_mapping: Mapping[str, str] | None = None,
    extension: CheckpointExtension | None = None,
) -> CheckpointIO:
    """Create and bind a ``CheckpointIO`` onto ``model`` and return the bound service."""
    io = CheckpointIO(
        model,
        hf_weight_adapter=adapter,
        weight_dequantizer=dequantizer,
        raw_hf_config=raw_hf_config,
        hf_key_mapping=hf_key_mapping,
        extension=extension,
    )
    model.bind_checkpoint_io(io)
    return io


from .compose_io import ComposeCheckpointIO, bind_compose_checkpoint_io  # noqa: E402
