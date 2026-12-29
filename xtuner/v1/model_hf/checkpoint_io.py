"""Shared HF anti-corruption checkpoint service (Rank 6).

Owns all HuggingFace checkpoint state and logic for execution models, keeping
``model_core`` free of HF fields and ``transformers``/``safetensors`` imports.
"""

import copy
import json
import multiprocessing as py_mp
import os
import re
from collections.abc import Iterable, Iterator, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor, wait
from contextlib import nullcontext
from dataclasses import replace
from functools import reduce
from itertools import chain
from math import prod
from pathlib import Path
from shutil import copy as shutil_copy
from shutil import copytree, rmtree
from typing import AbstractSet, Annotated, Any, Generator, NamedTuple, cast

import torch
import torch.distributed as dist
import torch.nn as nn
from safetensors.torch import save_file
from torch.distributed.tensor import DTensor

from xtuner.v1.model_core.base import BaseModel
from xtuner.v1.model_core.compose import BaseComposeModel, TowerSpec
from xtuner.v1.model_core.fsdp_topology import materialize_meta_preserving_ties
from xtuner.v1.model_core.ports import (
    CheckpointExtension,
    CheckpointService,
    ComposeCheckpointService,
    ConfigQuantScope,
    ExportedWeightReport,
    HeadLoadPlan,
    TowerExportReport,
)
from xtuner.v1.model_core.types import DEVICE, DEVICE_MODULE, HeadConfig, is_float8_weight
from xtuner.v1.ops.quant import FP8Block128Dequantizer
from xtuner.v1.ops_core.quant import WeightDequantizer
from xtuner.v1.utils import get_logger, log_rank0, profile_time_and_memory
from xtuner.v1.utils.load_spec import HFLoadPlan, HFSavePlan, LoadSpec, unshard_tensors_for_hf_save
from xtuner.v1.utils.loader import HFCheckpointLoader
from xtuner.v1.utils.process import (
    get_async_hf_save_file_lock_slots,
    get_async_hf_writer_join_timeout,
    set_async_save_process_qos,
)

from .adapter import (
    _COMPANION_WEIGHT_SCALE_SUFFIXES,
    _QUANTIZED_DTYPES,
    AsyncHFResources,
    AsyncHFSaveHandle,
    HFHeadPolicy,
    HFWeightAdapter,
    PreparedHFParams,
    StandardHFWeightAdapter,
    _HFSavePlan,
    _ReportLike,
)


logger = get_logger()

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


def _save_file(
    tensors: dict[str, torch.Tensor],
    filename: Path | str,
    metadata: dict[str, str] | None = None,
) -> None:
    if not tensors:
        return
    save_file(tensors, filename, metadata=metadata)


def update_weight_map_from_safetensors_index(weight_map: dict[str, str], hf_dir: Path | str) -> None:
    """Merge ``hf_dir/model.safetensors.index.json`` entries into ``weight_map``."""
    with open(Path(hf_dir) / "model.safetensors.index.json", encoding="utf-8") as f:
        weight_map.update(json.load(f)["weight_map"])


class _HFSaveBucketItem(NamedTuple):
    tensor: torch.Tensor
    save_plan: HFSavePlan
    runtime_is_float8: bool
    reconstruction_bytes: int


class CheckpointIO(CheckpointService):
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

    def _dispatch_hook(self, hook_name: str, *args: Any, **kwargs: Any) -> Any:
        extension = self.extension
        if extension is not None:
            method = getattr(extension, hook_name, None)
            if callable(method) and getattr(method, "__func__", None) is not getattr(
                CheckpointExtension, hook_name, None
            ):
                return method(*args, **kwargs)
        if hook_name == "read_hf_tensor":
            # 单键读取保留 BaseModel._read_hf_tensor 覆盖点（其默认实现回到本服务的 _read_hf_tensor）。
            return self.model._read_hf_tensor(*args, **kwargs)
        return getattr(self, f"_{hook_name}")(*args, **kwargs)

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

    def init_load_spec(self) -> None:
        model = self.model
        if (
            self.hf_weight_adapter is None
            and getattr(type(model), "_model_hf_keys", None) is BaseModel._model_hf_keys
            and type(model).to_hf_key_list is BaseModel.to_hf_key_list
            and "to_hf_key_list" not in getattr(model, "__dict__", {})
        ):
            self.load_spec_mapping = {}
            self._load_spec_initialized = True
            return
        load_spec_mapping: dict[str, LoadSpec] = {}
        for raw_name, param in model.state_dict().items():
            name = self._clean_name(raw_name)
            hf_keys = self._apply_hf_key_mapping(model.to_hf_key_list(name))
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
            hf_keys = self.model._model_hf_keys(clean_name)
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
        self,
        hf_path: str | os.PathLike[str],
        strict: bool = True,
        *,
        load_device: torch.device | str | None = None,
    ) -> tuple[
        Annotated[set[str], "loaded keys"], Annotated[set[str], "unloaded keys"], Annotated[set[str], "missing keys"]
    ]:
        """Load checkpoint parameters with F1 bijection and strict index checks."""
        self.init_load_spec()
        self.assert_load_spec_initialized()
        self.set_hf(hf_path)
        hf_loader = HFCheckpointLoader(str(hf_path))
        head_load = self._dispatch_hook("prepare_head_load", hf_loader)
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
            return HeadLoadPlan(set(), set())
        checkpoint_keys = set(checkpoint_loader.weight_map)
        self.head_policy.validate_checkpoint(checkpoint_keys)
        adapter = cast(HFWeightAdapter | None, self.hf_weight_adapter)
        actor_hf_keys = self._apply_hf_key_mapping(
            adapter.to_hf_key_list("lm_head.weight")
            if adapter is not None
            else self.model._model_hf_keys("lm_head.weight")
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
            return HeadLoadPlan(head_load.allowed_missing, head_load.allowed_extra | unbuilt_mtp)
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
        params, weight_map = self._dispatch_hook("prepare_hf_save_params", hf_dir, safetensors_prefix)
        weight_map = dict(weight_map)
        save_executor = ThreadPoolExecutor(max_workers=self.model.config.hf_save_cfg.worker_per_rank)
        save_futures: list[Future[None]] = []
        exported_dtypes: dict[str, torch.dtype] = {}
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
        rep = self.build_tower_export_report(
            merged_map.keys(),
            weight_map=merged_map,
            key_dtypes=merged_dtypes,
            config_scope=config_scope,
            tower_name=tower_name,
        )
        return merged_map, rep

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
        self,
        hf_dir: Path | str,
        weight_map: Mapping[str, str],
        report: _ReportLike | None = None,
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
        head_load = self._dispatch_hook("prepare_head_load", checkpoint_loader)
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
                load_spec = self.load_spec_mapping.get(name)
                if load_spec is None:
                    raise RuntimeError(f"Internal Error. Parameter {name} not found in load_spec_mapping.")
                load_plan = load_spec.plan_hf_load()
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
                    load_plans[name] = load_plan.localize_checkpoint(loaded_tensors, self.model.hf_tensor_to_canonical)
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
        to_empty = getattr(self.model, "_to_empty_meta", None)
        if to_empty is not None:
            to_empty(materialize_device)
        else:
            materialize_meta_preserving_ties(self.model, materialize_device)
        ctx = nullcontext() if materialize_device.type == "cpu" else profile_time_and_memory("[HF loading cost]")
        with torch.no_grad(), ctx:
            for name, param in self._iter_model_entries():
                if name not in prepared_params.load_plans:
                    continue
                load_plan, loaded_tensors = prepared_params.load_plans[name]
                local_tensor = param._local_tensor if isinstance(param, DTensor) else param
                load_plan.load_into(loaded_tensors, local_tensor, canonicalize=self.model.hf_tensor_to_canonical)
            if materialize_device.type != "cpu":
                torch.accelerator.synchronize()
            torch.cpu.synchronize()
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
            head_load = self._dispatch_hook("prepare_head_load", checkpoint_loader)
        if strict:
            self.validate_against_checkpoint_index(
                present_hf_keys, allowed_missing=head_load.allowed_missing, allowed_extra=head_load.allowed_extra
            )
        missing_keys, loaded_keys = set[str](), set[str]()
        to_empty = getattr(self.model, "_to_empty_meta", None)
        if to_empty is not None:
            to_empty(materialize_device)
        else:
            materialize_meta_preserving_ties(self.model, materialize_device)
        ctx = nullcontext() if materialize_device.type == "cpu" else profile_time_and_memory("[HF loading cost]")
        with torch.no_grad(), ctx:
            for name, param in self._iter_model_entries():
                # Buffer like `rotary_emb.inv_freq` should not be loaded. However, it will be
                # transversed by `named_parameters` and `named_buffers`.
                if name not in expected_keys:
                    continue
                load_spec = self.load_spec_mapping.get(name)
                if load_spec is None:
                    raise RuntimeError(f"Internal Error. Parameter {name} not found in load_spec_mapping.")
                param_missing = self._dispatch_hook("load_hf_param", param, load_spec, checkpoint_loader)
                missing_keys.update(param_missing)
                if not param_missing:
                    loaded_keys.add(name)
            if materialize_device.type != "cpu":
                torch.accelerator.synchronize()
            torch.cpu.synchronize()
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
        load_plan.load_into(loaded_tensors, local_tensor, canonicalize=self.model.hf_tensor_to_canonical)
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
        if isinstance(dequantizer, FP8Block128Dequantizer):
            if not (checkpoint_loader.is_key_exist(hf_key) and checkpoint_loader.is_key_exist(f"{hf_key}_scale_inv")):
                return checkpoint_loader.load(hf_key)
            dev, dev_mod = DEVICE, DEVICE_MODULE
            if dev != "cuda" or not dev_mod.is_available() or dev_mod.get_device_capability() < (8, 9):
                raise RuntimeError(
                    f"Float8 is not available on {dev}. Please convert the checkpoint from float8 "
                    "to bfloat16 on SM89 or later (H100+ GPUs)."
                )
            return dequantizer.dequantize(hf_key, checkpoint_loader.load, device=dev)
        if not checkpoint_loader.is_key_exist(hf_key):
            return None
        target_device = self._read_device if self._read_device is not None else torch.device(DEVICE)
        return dequantizer.dequantize(hf_key, checkpoint_loader.load, device=target_device)

    def _read_hf_tensors(
        self,
        hf_keys: list[str],
        checkpoint_loader: HFCheckpointLoader,
        *,
        device: torch.device,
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
                tensor = self._dispatch_hook("read_hf_tensor", hf_key, checkpoint_loader)
                if tensor is None:
                    missing_keys.append(hf_key)
                else:
                    loaded_tensors.append(tensor.to(device))
        finally:
            self._read_device = prev_device
        return loaded_tensors, missing_keys

    def _write_hf_index(self, hf_dir: Path, weight_map: Mapping[str, str]) -> None:
        with open(hf_dir / "model.safetensors.index.json", "w") as f:
            index = {"weight_map": dict(weight_map)}
            json.dump(index, f, indent=2, ensure_ascii=False)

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

    def get_hf_param(
        self,
        params: list[tuple[torch.Tensor, LoadSpec]],
        dtype: torch.dtype,
        device: torch.device | str = "cpu",
        bucket_size: int | None = None,
        distributed_save: bool = False,
        preserved_fused_shard_group: dist.ProcessGroup | None = None,
        target_fused_key_partition: tuple[int, int] | None = None,
    ) -> Iterator[tuple[list[str], list[torch.Tensor]]]:
        return self._get_hf_param(
            params,
            dtype=dtype,
            device=device,
            bucket_size=bucket_size,
            distributed_save=distributed_save,
            preserved_fused_shard_group=preserved_fused_shard_group,
            target_fused_key_partition=target_fused_key_partition,
        )

    def async_save_hf(
        self,
        hf_dir: str | os.PathLike[str],
        save_dtype: torch.dtype = torch.bfloat16,
        safetensors_prefix: str = "model",
    ) -> Future[Path]:
        hf_dir, tmp_hf_dir, rank = self._prepare_async_hf_target(hf_dir)
        file_to_names, weight_map = self._prepare_async_hf_snapshot(
            hf_dir=tmp_hf_dir,
            save_dtype=save_dtype,
            safetensors_prefix=safetensors_prefix,
            device=DEVICE,
        )
        merged_weight_map: dict[str, str] = {}
        merged_dtypes: dict[str, torch.dtype] = {}
        for rank_map, rank_dtypes in self._all_gather_async_hf_object((weight_map, self._async_snapshot_dtypes)):
            merged_weight_map.update(cast(dict[str, str], rank_map))
            merged_dtypes.update(cast(dict[str, torch.dtype], rank_dtypes))
        tower_report = self.build_tower_export_report(
            merged_weight_map.keys(),
            weight_map=merged_weight_map,
            key_dtypes=merged_dtypes,
            config_scope=self.config_scope,
        )
        self.last_export_report = tower_report
        if rank == 0:
            self._write_hf_index_and_config(hf_dir=tmp_hf_dir, weight_map=merged_weight_map, report=tower_report)
        self._barrier_async_hf()
        return self._start_async_hf_writer(
            hf_dir=hf_dir,
            tmp_hf_dir=tmp_hf_dir,
            target=self._run_async_hf_writer,
            args=(tmp_hf_dir, file_to_names),
        )

    def iter_hf_buckets(
        self,
        *,
        dtype: torch.dtype | None = None,
        device: torch.device | str = "cuda",
        bucket_size: int | None = None,
        preserved_fused_shard_group: dist.ProcessGroup | None = None,
        target_fused_key_partition: tuple[int, int] | None = None,
        language_only: bool = False,
    ) -> Iterator[tuple[dict[str, torch.Tensor], bool]]:
        del language_only
        if not self._load_spec_initialized:
            self.ensure_load_spec_initialized()
        dedup_params: list[tuple[torch.Tensor, LoadSpec]] = []
        seen_hf_keys: set[tuple[str, ...]] = set()
        for param, load_spec in self._load_spec_params():
            hf_keys = tuple(load_spec.global_hf_keys)
            if hf_keys in seen_hf_keys:
                continue
            seen_hf_keys.add(hf_keys)
            dedup_params.append((param, load_spec))
        fused_params = [pair for pair in dedup_params if pair[1].is_fused]
        other_params = [pair for pair in dedup_params if not pair[1].is_fused]
        effective_dtype = torch.bfloat16 if dtype is None else dtype
        fused_gen = self.get_hf_param(
            fused_params,
            dtype=effective_dtype,
            device=device,
            bucket_size=bucket_size,
            preserved_fused_shard_group=preserved_fused_shard_group,
            target_fused_key_partition=target_fused_key_partition,
        )
        other_gen = self.get_hf_param(
            other_params,
            dtype=effective_dtype,
            device=device,
            bucket_size=bucket_size,
        )
        for name_list, param_list in chain(fused_gen, other_gen):
            # FlattenedTensorBucket stores one dtype per payload; split mixed-dtype save buckets before transport.
            state_dicts: dict[torch.dtype, dict[str, torch.Tensor]] = {}
            for name, param in zip(name_list, param_list, strict=True):
                state_dicts.setdefault(param.dtype, {})[name] = param.detach()
            for state_dict in state_dicts.values():
                yield state_dict, True

    def iter_layer_hf_batches(self, *, save_dtype: torch.dtype) -> Iterator[dict[str, torch.Tensor]]:
        if not self._load_spec_initialized:
            self.ensure_load_spec_initialized()
        exported_clean_names: set[str] = set()
        layers = getattr(self.model, "layers", None) or {}
        for layer_key, layer in layers.items():
            entries = [
                (self._clean_name(f"layers.{layer_key}.{sub_name}"), param)
                for sub_name, param in layer.state_dict().items()
            ]
            exported_clean_names.update(name for name, _ in entries)
            state_dict = self._gather_entries_as_hf_dict(entries, save_dtype=save_dtype)
            if state_dict:
                yield state_dict
        remaining: list[tuple[str, torch.Tensor]] = []
        for raw_name, param in self.model.state_dict().items():
            clean_name = self._clean_name(raw_name)
            if clean_name not in exported_clean_names:
                remaining.append((clean_name, param))
        for entry in remaining:
            state_dict = self._gather_entries_as_hf_dict([entry], save_dtype=save_dtype)
            if state_dict:
                yield state_dict

    def _gather_entries_as_hf_dict(
        self, entries: list[tuple[str, torch.Tensor]], *, save_dtype: torch.dtype
    ) -> dict[str, torch.Tensor]:
        tensor_list: list[torch.Tensor] = []
        spec_list: list[LoadSpec] = []
        runtime_is_float8_list: list[bool] = []
        for clean_name, param in entries:
            load_spec = self.load_spec_mapping[clean_name]
            local_tensor = param._local_tensor if isinstance(param, DTensor) else param
            local_tensor = local_tensor.bfloat16()
            tensor_list.append(local_tensor)
            spec_list.append(load_spec)
            runtime_is_float8_list.append(is_float8_weight(local_tensor))
        full_tensors = self._fsdp_foreach_allgather(tensor_list, spec_list)
        name_list: list[str] = []
        hf_tensors: list[torch.Tensor] = []
        float8_flags: list[bool] = []
        for full_tensor, load_spec, runtime_is_float8 in zip(
            full_tensors, spec_list, runtime_is_float8_list, strict=True
        ):
            hf_keys = load_spec.global_hf_keys
            if not hf_keys:
                continue
            if len(hf_keys) == 1:
                hf_name = hf_keys[0]
                name_list.append(hf_name)
                hf_tensors.append(self.model.param_to_safetensor(full_tensor, hf_name))
                float8_flags.append(runtime_is_float8)
                continue
            fused_dim = load_spec.fused_dim
            assert fused_dim is not None, "fused_dim must be set when global_hf_keys has multiple entries"
            for hf_name, chunk in zip(hf_keys, full_tensor.chunk(len(hf_keys), dim=fused_dim), strict=True):
                name_list.append(hf_name)
                hf_tensors.append(self.model.param_to_safetensor(chunk, hf_name))
                float8_flags.append(runtime_is_float8)
        if save_dtype == torch.float8_e4m3fn:
            hf_tensors, name_list = self._to_float8(hf_tensors, name_list, float8_flags, save_dtype)
        return dict(zip(name_list, hf_tensors, strict=True))

    def _prepare_async_hf_target(self, hf_dir: str | os.PathLike[str]) -> tuple[Path, Path, int]:
        # Initializing resources before validation preserves process-group setup order.
        self._get_async_hf_resources()
        self._require_hf_save_source()
        # Async HF stages tensors in CPU memory before the writer process flushes them to disk.
        # Allowing multiple in-flight HF saves would make these staged tensors accumulate quickly
        # when background I/O cannot keep up with the training loop.
        if self._pending_async_hf is not None:
            raise RuntimeError(
                "Previous async HF save is still pending. Wait for the returned async HF handle before launching a new one."
            )
        rank = dist.get_rank() if dist.is_initialized() else 0
        hf_dir = Path(hf_dir)
        tmp_hf_dir = hf_dir.with_name(f".{hf_dir.name}.incomplete")
        if rank == 0:
            if tmp_hf_dir.exists():
                rmtree(tmp_hf_dir)
            tmp_hf_dir.mkdir(parents=True, exist_ok=True)
        return hf_dir, tmp_hf_dir, rank

    def _start_async_hf_writer(
        self,
        *,
        hf_dir: Path,
        tmp_hf_dir: Path,
        target: Any,
        args: tuple[Any, ...],
    ) -> Future[Path]:
        dev_mod = DEVICE_MODULE
        if hasattr(dev_mod, "synchronize"):
            dev_mod.synchronize()
        process = py_mp.get_context("fork").Process(target=target, args=args, daemon=False)
        process.start()
        handle = AsyncHFSaveHandle(process=process, hf_dir=hf_dir, tmp_hf_dir=tmp_hf_dir)
        commit_future: Future[Path] = self._get_async_hf_resources().commit_executor.submit(
            self._commit_async_hf_save, handle
        )
        self._pending_async_hf = handle
        commit_future.add_done_callback(lambda _: self._clear_pending_async_hf(handle))
        return commit_future

    def destroy_async_hf_resources(self) -> None:
        resources = self._async_hf_resources
        self._async_hf_resources = None
        self._async_hf_tensor_cache.clear()
        if hasattr(self.model, "modules"):
            for module in self.model.modules():
                cache = getattr(getattr(module, "_checkpoint_io", None), "_async_hf_tensor_cache", None)
                if isinstance(cache, dict):
                    cache.clear()
        if resources is None:
            return
        resources.commit_executor.shutdown(wait=True)
        if resources.finalize_pg is not None and dist.is_available() and dist.is_initialized():
            dist.destroy_process_group(resources.finalize_pg)

    def _all_gather_async_hf_object(self, local_obj: Any) -> list[Any]:
        gathered: list[Any] = [None for _ in range(dist.get_world_size())]
        dist.all_gather_object(gathered, local_obj, group=self._get_async_hf_resources().finalize_pg)
        return gathered

    def _allocate_async_hf_cpu_buffer_like(self, tensor: torch.Tensor) -> torch.Tensor:
        cpu_tensor = torch.empty_like(tensor, device="cpu")
        if tensor.is_cuda:
            cpu_tensor = cpu_tensor.pin_memory()
        return cpu_tensor

    def _barrier_async_hf(self) -> None:
        dist.barrier(group=self._get_async_hf_resources().finalize_pg)

    def _clear_pending_async_hf(self, handle: AsyncHFSaveHandle) -> None:
        if self._pending_async_hf is handle:
            self._pending_async_hf = None

    def _commit_async_hf_save(self, handle: AsyncHFSaveHandle) -> Path:
        process = handle.process
        hf_dir = handle.hf_dir
        local_ok, local_error = True, ""
        rank = dist.get_rank() if dist.is_initialized() else 0
        join_timeout = get_async_hf_writer_join_timeout()
        process.join(timeout=join_timeout)
        if process.is_alive():
            process.terminate()
            process.join()
            local_ok, local_error = False, f"child_timeout={join_timeout}"
        else:
            exit_code = process.exitcode
            if exit_code is None:
                local_ok, local_error = False, "async_hf_writer_exitcode_missing"
            elif exit_code != 0:
                local_ok, local_error = False, f"child_exit_code={exit_code}"

        local_status = {"rank": rank, "ok": local_ok, "error": local_error}
        all_status = cast(list[dict[str, Any]], self._all_gather_async_hf_object(local_status))
        if not all(status["ok"] for status in all_status):
            failed = ", ".join(
                f"rank={status['rank']}({status['error']})" for status in all_status if not status["ok"]
            )
            raise RuntimeError(f"Async HF save global consistency check failed: {failed}")
        if rank == 0:
            if hf_dir.exists():
                rmtree(hf_dir)
            handle.tmp_hf_dir.rename(hf_dir)
        self._barrier_async_hf()
        log_rank0.info(f"[Async saving HF to {hf_dir}] finalized")
        return hf_dir

    def _get_async_hf_resources(self) -> AsyncHFResources:
        if self._async_hf_resources is None:
            self._init_async_hf_resources()
        assert self._async_hf_resources is not None
        return self._async_hf_resources

    def _get_or_update_async_hf_cpu_tensor(
        self,
        tensor: torch.Tensor,
        cache: dict[tuple[Any, ...], torch.Tensor],
        path: tuple[Any, ...],
    ) -> torch.Tensor:
        detached = tensor.detach()
        cached = cache.get(path)
        if cached is None or (
            cached.shape != detached.shape
            or cached.dtype != detached.dtype
            or cached.layout != detached.layout
            or cached.stride() != detached.stride()
        ):
            cached = self._allocate_async_hf_cpu_buffer_like(detached)
            cache[path] = cached
        cached.copy_(detached, non_blocking=detached.is_cuda)
        return cached

    def _hf_save_file_lock_path(self, hf_dir: Path, lock_slot: int) -> Path:
        lock_dir = hf_dir.parent / ".async-hf-save-file-locks"
        lock_dir.mkdir(parents=True, exist_ok=True)
        hostname = re.sub(r"[^A-Za-z0-9_.-]", "_", os.uname().nodename)
        return lock_dir / f"async-hf-save-file-{hostname}-slot-{lock_slot:03d}.lock"

    def _init_async_hf_resources(self) -> None:
        if self._async_hf_resources is not None:
            return
        finalize_pg: dist.ProcessGroup | None = None
        try:
            if dist.is_initialized():
                finalize_pg = dist.new_group(backend="gloo")
                dist.barrier(group=finalize_pg)
                rank, world_size = dist.get_rank(), dist.get_world_size()
                gathered: list[Any] = [None for _ in range(world_size)]
                dist.all_gather_object(gathered, {"rank": rank, "ok": True}, group=finalize_pg)
            self._async_hf_resources = AsyncHFResources(
                finalize_pg=finalize_pg,
                commit_executor=ThreadPoolExecutor(max_workers=1, thread_name_prefix="async-hf-commit"),
            )
        except BaseException as exc:
            if finalize_pg is not None and dist.is_available() and dist.is_initialized():
                dist.destroy_process_group(finalize_pg)
            raise RuntimeError("Failed to initialize async HF resources") from exc

    def _prepare_hf_save_params(
        self, hf_dir: Path, safetensors_prefix: str
    ) -> tuple[list[tuple[torch.Tensor, LoadSpec]], dict[str, str]]:
        # Models can stream params that cannot be reconstructed on one device; return remaining params + index entries.
        return self._load_spec_params(), {}

    def _iter_hf_save_chunks(
        self,
        params: list[tuple[torch.Tensor, LoadSpec]],
        save_dtype: torch.dtype = torch.bfloat16,
        safetensors_prefix: str = "model",
        device: torch.device | str = "cpu",
        skip_names: set[str] | None = None,
    ) -> Generator[tuple[str, list[str], list[torch.Tensor]], None, None]:
        save_rank = dist.get_rank() if dist.is_initialized() else 0
        saved_names: set[str] = set(skip_names or ())
        safetensor_index = 0
        param_gen = self._get_hf_param(params, dtype=save_dtype, device=device, distributed_save=True)
        for name_list, hf_tensor_list in param_gen:
            if not name_list:
                continue
            unique_name_list: list[str] = []
            unique_hf_tensor_list: list[torch.Tensor] = []
            for name, hf_tensor in zip(name_list, hf_tensor_list):
                if name in saved_names:
                    continue
                saved_names.add(name)
                unique_name_list.append(name)
                unique_hf_tensor_list.append(hf_tensor)
            if unique_name_list:
                safetensor_index += 1
                safetensors_name = f"{safetensors_prefix}-{safetensor_index:04d}-save_rank{save_rank}.safetensors"
                yield safetensors_name, unique_name_list, unique_hf_tensor_list

    def _prepare_async_hf_snapshot(
        self,
        hf_dir: Path,
        save_dtype: torch.dtype = torch.bfloat16,
        safetensors_prefix: str = "model",
        device: torch.device | str | None = None,
    ) -> tuple[list[tuple[str, list[str]]], dict[str, str]]:
        # Compose models enter async save through their child modules directly.
        # Refresh here so every snapshot is planned from the post-FSDP runtime layout,
        # matching the public synchronous save path.
        self.init_load_spec()
        self.assert_load_spec_initialized()
        assert save_dtype in [torch.float8_e4m3fn, torch.bfloat16], f"save_dtype {save_dtype} is not supported"
        if device is None:
            device = DEVICE
        file_to_names: list[tuple[str, list[str]]] = []
        params, weight_map = self._dispatch_hook("prepare_hf_save_params", hf_dir, safetensors_prefix)
        exported_dtypes: dict[str, torch.dtype] = {}
        for safetensor_name, name_list, hf_tensor_list in self._iter_hf_save_chunks(
            params=params,
            save_dtype=save_dtype,
            safetensors_prefix=safetensors_prefix,
            device=device,
        ):
            cached_names: list[str] = []
            for name, hf_tensor in zip(name_list, hf_tensor_list):
                cache_key = (("root", "hf"), ("name", name))
                self._get_or_update_async_hf_cpu_tensor(
                    hf_tensor,
                    cache=self._async_hf_tensor_cache,
                    path=cache_key,
                )
                cached_names.append(name)
                weight_map[name] = safetensor_name
                exported_dtypes[name] = hf_tensor.dtype
            if cached_names:
                file_to_names.append((safetensor_name, cached_names))
            del hf_tensor_list
        for hk in weight_map:
            exported_dtypes.setdefault(hk, save_dtype)
        self._async_snapshot_dtypes = exported_dtypes
        return file_to_names, weight_map

    def _run_async_hf_writer(
        self,
        tmp_hf_dir: Path,
        file_to_names: list[tuple[str, list[str]]],
    ) -> None:
        log_rank0.info(f"[Async saving HF to {tmp_hf_dir} writer] started")
        try:
            set_async_save_process_qos()
            self._write_async_hf_snapshot(hf_dir=tmp_hf_dir, file_to_names=file_to_names)
            log_rank0.info(f"[Async saving HF to {tmp_hf_dir} writer] finished")
        except Exception as exc:
            log_rank0.error(f"[Async saving HF to {tmp_hf_dir} writer] failed: {exc}")
            raise

    def _save_hf_safetensors_file(self, tensors: dict[str, torch.Tensor], filename: Path, hf_dir: Path) -> None:
        if not tensors:
            return
        lock_slots = get_async_hf_save_file_lock_slots()
        if lock_slots <= 0:
            _save_file(tensors, filename)
            return

        import fcntl

        rank = dist.get_rank() if dist.is_initialized() else 0
        lock_path = self._hf_save_file_lock_path(hf_dir, rank % lock_slots)
        with lock_path.open("a") as lock_file:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
            try:
                _save_file(tensors, filename)
            finally:
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)

    def _wait_save_task(self, tasks: list[Future[None]]) -> None:
        "Limit the number of concurrent save tasks to avoid OOM."
        # The older version of xtuner does not have hf_save_worker attributes, using `getattr` avoid from unpickling
        # the old config for backward compatibility.
        if len(tasks) >= getattr(self.model.config, "hf_save_worker", 16):
            done, pending = wait(tasks)
            for future in done:
                if (exception := future.exception()) is not None:
                    raise exception
            tasks.clear()
            tasks.extend(pending)

    def _write_async_hf_snapshot(
        self,
        hf_dir: Path,
        file_to_names: list[tuple[str, list[str]]],
    ) -> None:
        for filename, names in file_to_names:
            tensors: dict[str, torch.Tensor] = {}
            for name in names:
                cache_key = (("root", "hf"), ("name", name))
                cached_tensor = cast(torch.Tensor | None, self._async_hf_tensor_cache.get(cache_key))
                if cached_tensor is None:
                    raise RuntimeError(f"Missing cached async HF tensor for key: {name}")
                tensors[name] = cached_tensor
            self._write_hf_save_plan({"hf_dir": hf_dir, "save_tasks": [(filename, tensors)]})

    def _write_hf_save_plan(self, save_plan: _HFSavePlan) -> list[str]:
        written_files: list[str] = []
        for safetensor_name, tensors in save_plan["save_tasks"]:
            filename = save_plan["hf_dir"] / safetensor_name
            self._save_hf_safetensors_file(tensors=tensors, filename=filename, hf_dir=save_plan["hf_dir"])
            if tensors:
                written_files.append(safetensor_name)
        return written_files

    def _fsdp_foreach_allgather(
        self, tensor_list: list[torch.Tensor], load_spec_list: list[LoadSpec]
    ) -> list[torch.Tensor]:
        if self.model.fsdp_mesh is None:
            return tensor_list
        fsdp_group = self.model.fsdp_mesh.get_group()
        save_plan_list = [load_spec.plan_hf_save(gather_process_group=fsdp_group) for load_spec in load_spec_list]
        return unshard_tensors_for_hf_save(list(tensor_list), save_plan_list)

    def _get_fused_save_ranks(self, hf_key_count: int) -> list[int]:
        world_size = dist.get_world_size()
        max_save_ranks = min(world_size, self.model.config.hf_save_cfg.max_save_rank, hf_key_count)
        for save_rank_count in range(max_save_ranks, 0, -1):
            if hf_key_count % save_rank_count == 0:
                return list(range(save_rank_count))
        raise RuntimeError(f"Unable to choose save ranks for {hf_key_count} fused HF keys")

    def _hf_save_key_range(self, save_plan: HFSavePlan) -> tuple[int, int]:
        if not dist.is_initialized():
            return 0, len(save_plan.hf_keys)
        current_rank = dist.get_rank()
        save_ranks = self._get_fused_save_ranks(len(save_plan.hf_keys))
        if current_rank not in save_ranks:
            return 0, 0
        key_per_rank = len(save_plan.hf_keys) // len(save_ranks)
        start = save_ranks.index(current_rank) * key_per_rank
        return start, start + key_per_rank

    def _build_hf_param_bucket(
        self,
        bucket: list[_HFSaveBucketItem],
        dtype: torch.dtype,
        device: torch.device | str,
    ) -> tuple[list[str], list[torch.Tensor]]:
        name_list: list[str] = []
        tensor_list: list[torch.Tensor] = []
        runtime_is_float8_list: list[bool] = []
        full_tensor_list = unshard_tensors_for_hf_save(
            [item.tensor for item in bucket],
            [item.save_plan for item in bucket],
        )
        for full_tensor, save_item in zip(full_tensor_list, bucket, strict=True):
            hf_names, hf_tensors = self._split_hf_tensors_for_save(full_tensor, save_item.save_plan)
            name_list.extend(hf_names)
            tensor_list.extend(hf_tensors)
            runtime_is_float8_list.extend([save_item.runtime_is_float8] * len(hf_tensors))
        if dtype == torch.float8_e4m3fn:
            tensor_list, name_list = self._to_float8(tensor_list, name_list, runtime_is_float8_list, dtype)
        tensor_list = [tensor.to(device=device) for tensor in tensor_list]
        return name_list, tensor_list

    def _get_hf_param(
        self,
        params: list[tuple[torch.Tensor, LoadSpec]],
        dtype: torch.dtype,
        device: torch.device | str = "cpu",
        bucket_size: int | None = None,
        distributed_save: bool = False,
        preserved_fused_shard_group: dist.ProcessGroup | None = None,
        target_fused_key_partition: tuple[int, int] | None = None,
    ) -> Generator[tuple[list[str], list[torch.Tensor]], None, None]:
        """Yield HF checkpoint tensors for runtime params (HF save and RL weight sync)."""
        assert not (distributed_save and preserved_fused_shard_group is not None), "conflicting save policies"
        assert not (preserved_fused_shard_group is not None and target_fused_key_partition is not None), "conflict"
        if not params:
            return
        if bucket_size is None:
            bucket_size = self.model.config.hf_save_cfg.bucket_size
        bucket_reconstruction_bytes = 0
        bucket: list[_HFSaveBucketItem] = []
        buffer_names = {self._clean_name(name) for name, _ in self.model.named_buffers()}
        for param, load_spec in params:
            save_item = self._make_hf_save_item(
                param,
                load_spec,
                is_buffer=load_spec.name in buffer_names,
                distributed_save=distributed_save,
                preserved_fused_shard_group=preserved_fused_shard_group,
                target_fused_key_partition=target_fused_key_partition,
            )
            if bucket_reconstruction_bytes + save_item.reconstruction_bytes > bucket_size and bucket:
                yield self._build_hf_param_bucket(bucket, dtype=dtype, device=device)
                bucket_reconstruction_bytes = 0
                bucket = []
            bucket_reconstruction_bytes += save_item.reconstruction_bytes
            bucket.append(save_item)
        if bucket:
            yield self._build_hf_param_bucket(bucket, dtype=dtype, device=device)

    def _make_hf_save_item(
        self,
        param: torch.Tensor,
        load_spec: LoadSpec,
        *,
        is_buffer: bool,
        distributed_save: bool,
        preserved_fused_shard_group: dist.ProcessGroup | None,
        target_fused_key_partition: tuple[int, int] | None,
    ) -> _HFSaveBucketItem:
        """Normalize one runtime parameter and compile its checkpoint save policy."""
        # LoadSpec records both continuous and interleaved shard history, so every
        # parameter enters the same SavePlan path from its runtime-local tensor.
        runtime_tensor = param._local_tensor if isinstance(param, DTensor) else param
        if runtime_tensor.is_floating_point():
            # Parameters and buffers share one declaration list, so a fused parameter writes all of its
            # HF keys with the same dtype instead of only the first one.
            save_dtype = self.model.precision.save_dtype(load_spec.name, runtime_tensor.dtype, is_buffer=is_buffer)
            checkpoint_tensor = runtime_tensor.to(dtype=save_dtype)
        else:
            checkpoint_tensor = runtime_tensor
        save_plan = load_spec.plan_hf_save(
            distributed_save=distributed_save,
            preserve_process_group=preserved_fused_shard_group,
            target_fused_key_partition=target_fused_key_partition,
        )
        # Account for the tensor materialized by unshard, before FP8 conversion
        # or checkpoint-visible padding trim. The save plan owns policy-specific
        # shape semantics, including preserved EP shards.
        reconstruction_bytes = prod(save_plan.runtime_output_shape) * checkpoint_tensor.element_size()
        return _HFSaveBucketItem(
            tensor=checkpoint_tensor,
            save_plan=save_plan,
            runtime_is_float8=is_float8_weight(runtime_tensor),
            reconstruction_bytes=reconstruction_bytes,
        )

    def _split_hf_tensors_for_save(
        self,
        full_tensor: torch.Tensor,
        save_plan: HFSavePlan,
    ) -> tuple[list[str], list[torch.Tensor]]:
        if not save_plan.hf_keys:
            return [], []
        if len(save_plan.hf_keys) == 1:
            if (
                not save_plan.preserves_shards
                and save_plan.distributed_save
                and dist.is_initialized()
                and dist.get_rank() != 0
            ):
                return [], []
            hf_name = save_plan.hf_keys[0]
            return [hf_name], [self.model.param_to_safetensor(full_tensor, hf_name)]

        dim = save_plan.fused_dim
        assert dim is not None, "fused_dim must be set when saving fused HF tensors"
        if save_plan.preserves_shards:
            hf_names = save_plan.hf_keys
            tensor_to_split = full_tensor
        else:
            hf_names = save_plan.hf_keys.copy()
            if save_plan.fused_key_range is not None:
                key_start, key_end = save_plan.fused_key_range
            elif save_plan.distributed_save:
                key_start, key_end = self._hf_save_key_range(save_plan)
            else:
                key_start, key_end = 0, len(hf_names)
            if key_start == key_end:
                return [], []
            hf_names = hf_names[key_start:key_end]
            key_size = full_tensor.shape[dim] / len(save_plan.hf_keys)
            assert key_size.is_integer(), (
                f"Fused dim size {full_tensor.shape[dim]} is not divisible by "
                f"{len(save_plan.hf_keys)} HF keys for {save_plan.name}"
            )
            key_size = int(key_size)
            # Keep the legacy save behavior here: fp8 per-block quant kernels have had correctness issues with
            # non-zero-storage-offset views, so materialize the save-rank slice before splitting HF keys.
            index = torch.arange(
                key_start * key_size, key_end * key_size, dtype=torch.int64, device=full_tensor.device
            )
            tensor_to_split = torch.index_select(full_tensor, dim=dim, index=index)
        if not hf_names:
            return [], []
        hf_tensor_size = tensor_to_split.shape[dim] / len(hf_names)
        assert hf_tensor_size.is_integer(), (
            f"Fused dim size {tensor_to_split.shape[dim]} is not divisible by "
            f"{len(hf_names)} HF keys for {save_plan.name}"
        )
        split_size = int(hf_tensor_size)
        hf_tensors = tensor_to_split.split([split_size] * len(hf_names), dim=dim)
        return (
            hf_names,
            [self.model.param_to_safetensor(safetensor, name) for safetensor, name in zip(hf_tensors, hf_names)],
        )

    def _to_float8(
        self,
        gathered_tensor_list: list[torch.Tensor],
        name_list: list[str],
        runtime_is_float8_list: list[bool],
        dtype: torch.dtype,
    ) -> tuple[list[torch.Tensor], list[str]]:
        assert len(gathered_tensor_list) == len(name_list) == len(runtime_is_float8_list), (
            "Internal error: float8 conversion metadata length does not match tensor list"
        )
        gathered_tensor_list_new, name_list_new = [], []
        for gathered_tensor, name, runtime_is_float8 in zip(gathered_tensor_list, name_list, runtime_is_float8_list):
            if not runtime_is_float8:
                gathered_tensor_list_new.append(gathered_tensor)
                name_list_new.append(name)
                continue
            from xtuner.v1.float8.triton_kernels.per_block_quant_gemm import per_block_quant_torch

            gathered_tensor_fp8, scale = per_block_quant_torch(gathered_tensor, block_size=128, float8_dtype=dtype)
            gathered_tensor_list_new.extend([gathered_tensor_fp8, scale])
            name_list_new.extend([name, f"{name}_scale_inv"])
        return gathered_tensor_list_new, name_list_new


def export_hf_config_dict(raw_config: Mapping[str, Any], report: _ReportLike) -> dict[str, Any]:
    """Return a deep-copied HF config dict with F2 scoped quantization cleanup applied."""
    return _apply_scoped_quantization_cleanup(copy.deepcopy(dict(raw_config)), report)


class ComposeCheckpointIO(CheckpointIO, ComposeCheckpointService):
    """Multi-tower checkpoint service implementing F2 merged export reports."""

    def set_hf(self, hf_path: str | os.PathLike[str]) -> None:
        path = Path(hf_path)
        super().set_hf(path)
        if hasattr(self.model, "named_towers"):
            for spec in self._tower_specs():
                self._tower_module(spec).set_hf(path)

    def init_load_spec(self) -> None:
        # Compose 根模型不建立扁平 load_spec（各塔由各自 CheckpointIO 管理）。
        self.load_spec_mapping = {}
        self._load_spec_initialized = True
        for spec in self._tower_specs():
            self._tower_cio(spec.module).init_load_spec()
        self._check_cross_tower_hf_key_collisions()

    def ensure_load_spec_initialized(self) -> None:
        if not self._load_spec_initialized:
            self.init_load_spec()
            return
        for spec in self._tower_specs():
            self._tower_cio(spec.module).ensure_load_spec_initialized()

    def to_hf_key_list(self, runtime_name: str) -> list[str]:
        return self._model_hf_keys_fallback(runtime_name)

    def from_hf(
        self,
        hf_path: str | os.PathLike[str],
        strict: bool = True,
        *,
        load_device: torch.device | str | None = None,
    ) -> tuple[
        Annotated[set[str], "loaded keys"], Annotated[set[str], "unloaded keys"], Annotated[set[str], "missing keys"]
    ]:
        self.init_load_spec()
        self.set_hf(hf_path)
        allowed_missing_by_tower = self._validate_compose_checkpoint_index(hf_path, strict=strict)
        loaded, unloaded, missing = set[str](), set[str](), set[str]()
        bad_missing, bad_unloaded = set[str](), set[str]()
        for spec in self._tower_specs():
            tower = self._tower_module(spec)
            tower_cio = self._tower_cio(tower)
            tower_loaded, tower_unloaded, tower_missing = tower.from_hf(
                str(hf_path), strict=False, load_device=load_device
            )
            loaded.update(f"{spec.name}.{name}" for name in tower_loaded)
            unloaded.update(f"{spec.name}.{name}" for name in tower_unloaded)
            missing |= tower_missing
            if strict:
                allowed_missing = allowed_missing_by_tower.get(spec.name, set())
                bad_missing |= tower_missing - allowed_missing
                bad_unloaded.update(
                    f"{spec.name}.{name}"
                    for name in tower_unloaded
                    if not set(tower_cio.load_spec_mapping[name].global_hf_keys) <= allowed_missing
                )
        if strict:
            self._raise_tower_gaps(bad_missing, bad_unloaded)
        return loaded, unloaded, missing

    def prepare_hf(self, hf_path: str | os.PathLike[str], strict: bool = True) -> dict[str, PreparedHFParams]:
        self.init_load_spec()
        self.set_hf(hf_path)
        allowed_missing_by_tower = self._validate_compose_checkpoint_index(hf_path, strict=strict)
        prepared: dict[str, PreparedHFParams] = {}
        bad_missing, bad_unloaded = set[str](), set[str]()
        for spec in self._tower_specs():
            tower_prepared = cast(
                PreparedHFParams, self._tower_cio(spec.module).prepare_hf(str(hf_path), strict=False)
            )
            prepared[spec.name] = tower_prepared
            if strict:
                allowed_missing = allowed_missing_by_tower.get(spec.name, set())
                bad_missing |= tower_prepared.missing_keys - allowed_missing
                tower_cio = self._tower_cio(spec.module)
                bad_unloaded.update(
                    f"{spec.name}.{name}"
                    for name in tower_prepared.unloaded_keys
                    if not set(tower_cio.load_spec_mapping[name].global_hf_keys) <= allowed_missing
                )
        if strict:
            self._raise_tower_gaps(bad_missing, bad_unloaded)
        return prepared

    def materialize_prepared_hf(
        self, prepared: object, *, device: torch.device | str | None = None
    ) -> tuple[set[str], set[str], set[str]] | None:
        assert isinstance(prepared, dict)
        for spec in self._tower_specs():
            self._tower_module(spec).materialize_prepared_hf(prepared[spec.name], device=device)
        return None

    def save_hf(
        self,
        hf_dir: str | os.PathLike[str],
        save_dtype: torch.dtype = torch.bfloat16,
        safetensors_prefix: str = "model",
    ) -> ExportedWeightReport:
        """Single-pass multi-tower save merging TowerExportReport into ExportedWeightReport (F2)."""
        self.init_load_spec()
        hf_dir = Path(hf_dir)
        hf_dir.mkdir(parents=True, exist_ok=True)
        merged_weight_map: dict[str, str] = {}
        owner_by_key: dict[str, str] = {}
        tower_reports: list[TowerExportReport] = []
        for spec in self._tower_specs():
            tower_cio = self._tower_cio(spec.module)
            t_map, t_rep = tower_cio.save_hf_shard(
                hf_dir,
                save_dtype=save_dtype,
                safetensors_prefix=spec.hf_save_prefix,
                config_scope=spec.config_scope,
                tower_name=spec.name,
            )
            for hk, shard_file in t_map.items():
                if hk in owner_by_key:
                    raise ValueError(
                        f"Cross-tower HF key collision: Duplicate HF weight key {hk!r} exported by both "
                        f"{owner_by_key[hk]!r} and {spec.name!r}"
                    )
                owner_by_key[hk] = spec.name
                merged_weight_map[hk] = shard_file
            tower_reports.append(t_rep)
        report = _merged_weight_report(merged_weight_map, tower_reports)
        self.last_export_report = report
        rank = dist.get_rank() if dist.is_initialized() else 0
        if rank == 0:
            has_cfg = (
                getattr(self.model.config, "hf_config", None) is not None
                or self._hf_path is not None
                or self.raw_hf_config is not None
            )
            if has_cfg:
                self._write_hf_index_and_config(hf_dir, merged_weight_map, report)
            else:
                self._write_hf_index(hf_dir, merged_weight_map)
        if dist.is_initialized():
            torch.distributed.barrier()
        return report

    def export_hf_config_dict(
        self, report: _ReportLike | None = None, *, source_raw_config: Mapping[str, Any] | None = None
    ) -> dict[str, Any]:
        self.ensure_load_spec_initialized()
        base: Mapping[str, Any] | None = source_raw_config if source_raw_config is not None else self.raw_hf_config
        if base is None:
            base = next(
                (
                    tower_cfg
                    for spec in self._tower_specs()
                    if (tower_cfg := getattr(self._tower_cio(spec.module), "raw_hf_config", None)) is not None
                ),
                None,
            )
        if base is None:
            hf_cfg = getattr(getattr(self.model, "config", None), "hf_config", None)
            if hf_cfg is not None:
                base = _hf_config_to_dict(hf_cfg)
        if base is None:
            for spec in self._tower_specs():
                hf_cfg = getattr(getattr(self._tower_module(spec), "config", None), "hf_config", None)
                if hf_cfg is not None:
                    base = _hf_config_to_dict(hf_cfg)
                    break
        cfg: dict[str, Any] = copy.deepcopy(dict(base)) if base is not None else {}
        rep = report or self.last_export_report
        if rep is None:
            tower_reports: list[TowerExportReport] = []
            weight_map: dict[str, str] = {}
            for spec in self._tower_specs():
                tower_cio = self._tower_cio(spec.module)
                tower_cio.ensure_load_spec_initialized()
                planned_keys = [hk for spec_ in tower_cio.load_spec_mapping.values() for hk in spec_.global_hf_keys]
                t_rep = tower_cio.build_tower_export_report(
                    planned_keys, config_scope=spec.config_scope, tower_name=spec.name
                )
                tower_reports.append(t_rep)
                weight_map.update(t_rep.weight_map)
            rep = _merged_weight_report(weight_map, tower_reports)
        _apply_hf_config_export_patches(cfg, self.model, rep)
        return _apply_scoped_quantization_cleanup(cfg, rep)

    def async_save_hf(
        self,
        hf_dir: str | os.PathLike[str],
        save_dtype: torch.dtype = torch.bfloat16,
        safetensors_prefix: str = "model",
    ) -> Future[Path]:
        hf_dir, tmp_hf_dir, rank = self._prepare_async_hf_target(hf_dir)
        specs = self._tower_specs()
        module_file_to_names: list[tuple[CheckpointIO, list[tuple[str, list[str]]]]] = []
        local_entries: list[tuple[dict[str, str], dict[str, torch.dtype]]] = []
        for spec in specs:
            tower_cio = self._tower_cio(spec.module)
            file_to_names, weight_map = tower_cio._prepare_async_hf_snapshot(
                hf_dir=tmp_hf_dir,
                save_dtype=save_dtype,
                safetensors_prefix=spec.hf_save_prefix,
                device=DEVICE,
            )
            module_file_to_names.append((tower_cio, file_to_names))
            local_entries.append((dict(weight_map), dict(tower_cio._async_snapshot_dtypes)))
        # 各 rank 汇总纯可序列化的权重表与 dtype，按塔构建新鲜 TowerExportReport 并合并（不上传 cio 对象）。
        gathered_entries = cast(
            list[list[tuple[dict[str, str], dict[str, torch.dtype]]]],
            self._all_gather_async_hf_object(local_entries),
        )
        tower_reports: list[TowerExportReport] = []
        owner_by_key: dict[str, str] = {}
        global_weight_map: dict[str, str] = {}
        for idx, spec in enumerate(specs):
            tw_map: dict[str, str] = {}
            tw_dtypes: dict[str, torch.dtype] = {}
            for r_map, r_dtypes in (entries[idx] for entries in gathered_entries):
                tw_map.update(r_map)
                tw_dtypes.update(r_dtypes)
            for hk in tw_map:
                if hk in owner_by_key:
                    raise ValueError(
                        f"Cross-tower HF key collision: Duplicate HF weight key {hk!r} exported by both "
                        f"{owner_by_key[hk]!r} and {spec.name!r}"
                    )
                owner_by_key[hk] = spec.name
                global_weight_map[hk] = tw_map[hk]
            tower_reports.append(
                module_file_to_names[idx][0].build_tower_export_report(
                    tw_map.keys(),
                    weight_map=tw_map,
                    key_dtypes=tw_dtypes,
                    config_scope=spec.config_scope,
                    tower_name=spec.name,
                )
            )
        report = _merged_weight_report(global_weight_map, tower_reports)
        self.last_export_report = report
        if rank == 0:
            self._write_hf_index_and_config(hf_dir=tmp_hf_dir, weight_map=global_weight_map, report=report)
        self._barrier_async_hf()
        return self._start_async_hf_writer(
            hf_dir=hf_dir,
            tmp_hf_dir=tmp_hf_dir,
            target=self._run_async_hf_compose_writer,
            args=(tmp_hf_dir, module_file_to_names),
        )

    def iter_hf_buckets(
        self,
        *,
        dtype: torch.dtype | None = None,
        device: torch.device | str = "cuda",
        bucket_size: int | None = None,
        preserved_fused_shard_group: dist.ProcessGroup | None = None,
        target_fused_key_partition: tuple[int, int] | None = None,
        language_only: bool = False,
    ) -> Iterator[tuple[dict[str, torch.Tensor], bool]]:
        model = cast(BaseComposeModel, self.model)
        towers = model.iter_weight_sync_towers(language_only=language_only)
        last_tower_idx = len(towers) - 1
        for tower_idx, (_, tower) in enumerate(towers):
            tower_cio = self._tower_cio(tower)
            for state_dict, _ in tower_cio.iter_hf_buckets(
                dtype=dtype,
                device=device,
                bucket_size=bucket_size,
                preserved_fused_shard_group=preserved_fused_shard_group,
                target_fused_key_partition=target_fused_key_partition,
                language_only=False,
            ):
                yield state_dict, tower_idx == last_tower_idx

    def iter_layer_hf_batches(self, *, save_dtype: torch.dtype) -> Iterator[dict[str, torch.Tensor]]:
        model = cast(BaseComposeModel, self.model)
        for spec in model.named_towers():
            if spec.module is None:
                continue
            tower_cio = self._tower_cio(spec.module)
            yield from tower_cio.iter_layer_hf_batches(save_dtype=save_dtype)

    def _tower_module(self, spec: TowerSpec) -> BaseModel[Any]:
        assert spec.module is not None
        return spec.module

    def _tower_cio(self, tower: BaseModel[Any] | None) -> CheckpointIO:
        assert tower is not None
        cio = getattr(tower, "_checkpoint_io", None)
        if isinstance(cio, CheckpointIO):
            return cio
        cio = CheckpointIO(tower, hf_weight_adapter=getattr(tower, "hf_weight_adapter", None))
        tower.bind_checkpoint_io(cio)
        return cio

    def _tower_specs(self) -> list[TowerSpec]:
        model = cast(BaseComposeModel, self.model)
        return [spec for spec in model.named_towers() if spec.module is not None]

    def _model_hf_keys_fallback(self, runtime_name: str) -> list[str]:
        fn = getattr(self.model, "_model_hf_keys", None)
        return fn(runtime_name) if callable(fn) else [runtime_name]

    def _check_cross_tower_hf_key_collisions(self) -> None:
        owner_by_key: dict[str, str] = {}
        for spec in self._tower_specs():
            tower_cio = self._tower_cio(spec.module)
            tower_cio.ensure_load_spec_initialized()
            for hf_key in tower_cio.validate_weight_mapping_bijection():
                previous = owner_by_key.get(hf_key)
                if previous is not None and previous != spec.name:
                    raise ValueError(
                        f"Cross-tower HF key collision: Duplicate HF weight key {hf_key!r} "
                        f"is produced by both towers {previous!r} and {spec.name!r}"
                    )
                owner_by_key[hf_key] = spec.name

    def _validate_compose_checkpoint_index(
        self, hf_path: str | os.PathLike[str], *, strict: bool
    ) -> dict[str, set[str]]:
        loader = HFCheckpointLoader(str(hf_path))
        present_hf_keys = set(loader.weight_map)
        expected_hf_all: set[str] = set()
        allowed_missing_all: set[str] = set()
        allowed_missing_by_tower: dict[str, set[str]] = {}
        allowed_extra_all: set[str] = set()
        exempt_hf_all: set[str] = set()
        owner_by_key: dict[str, str] = {}
        for spec in self._tower_specs():
            tower_cio = self._tower_cio(spec.module)
            tower_cio.ensure_load_spec_initialized()
            expected_hf = set(tower_cio.validate_weight_mapping_bijection())
            for hf_key in expected_hf:
                previous = owner_by_key.get(hf_key)
                if previous is not None and previous != spec.name:
                    raise ValueError(
                        f"Cross-tower HF key collision: Duplicate HF weight key {hf_key!r} "
                        f"is produced by both towers {previous!r} and {spec.name!r}"
                    )
                owner_by_key[hf_key] = spec.name
            expected_hf_all.update(expected_hf)
            head_load = tower_cio._dispatch_hook("prepare_head_load", loader)
            allowed_missing = set(head_load.allowed_missing)
            allowed_missing_by_tower[spec.name] = allowed_missing
            allowed_missing_all.update(allowed_missing)
            allowed_extra_all.update(head_load.allowed_extra)
            for hk in expected_hf:
                exempt_hf_all.update(tower_cio.weight_dequantizer.companion_keys(hk, present_hf_keys))
        missing = expected_hf_all - present_hf_keys - allowed_missing_all
        unexpected = present_hf_keys - expected_hf_all - allowed_extra_all - exempt_hf_all
        if strict and (missing or unexpected):
            raise RuntimeError(
                f"Missing parameters from {hf_path}: {sorted(missing) or '{}'} (count={len(missing)}). "
                f"Unexpected keys: {sorted(unexpected) or '{}'} (count={len(unexpected)})."
            )
        return allowed_missing_by_tower

    def _raise_tower_gaps(self, bad_missing: set[str], bad_unloaded: set[str]) -> None:
        if bad_missing or bad_unloaded:
            raise RuntimeError(
                f"Internal error, Missing keys in checkpoint: {bad_missing or '{}'}; "
                f"Unloaded keys in model: {bad_unloaded or '{}'}"
            )

    def _run_async_hf_compose_writer(
        self, tmp_hf_dir: Path, module_file_to_names: list[tuple[CheckpointIO, list[tuple[str, list[str]]]]]
    ) -> None:
        log_rank0.info(f"[Async saving HF to {tmp_hf_dir} writer] started")
        try:
            set_async_save_process_qos()
            for tower_cio, file_to_names in module_file_to_names:
                tower_cio._write_async_hf_snapshot(hf_dir=tmp_hf_dir, file_to_names=file_to_names)
            log_rank0.info(f"[Async saving HF to {tmp_hf_dir} writer] finished")
        except Exception as exc:
            log_rank0.error(f"[Async saving HF to {tmp_hf_dir} writer] failed: {exc}")
            raise


def bind_compose_checkpoint_io(
    model: BaseComposeModel, *, raw_hf_config: Mapping[str, Any] | None = None
) -> ComposeCheckpointIO:
    """Create and bind a ``ComposeCheckpointIO`` onto a multi-tower ``model``."""
    io = ComposeCheckpointIO(model, raw_hf_config=raw_hf_config)
    model.bind_checkpoint_io(io)
    return io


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


def _hf_config_to_dict(hf_cfg: object) -> dict[str, Any]:
    to_dict = getattr(hf_cfg, "to_dict", None)
    if callable(to_dict):
        return cast(dict[str, Any], copy.deepcopy(dict(to_dict())))
    if isinstance(hf_cfg, Mapping):
        return cast(dict[str, Any], copy.deepcopy(dict(hf_cfg)))
    raise TypeError(f"Unsupported hf_config type: {type(hf_cfg).__name__}")


def _normalize_export_report(report: _ReportLike) -> ExportedWeightReport | TowerExportReport:
    if isinstance(report, (TowerExportReport, ExportedWeightReport)):
        return report
    tower_reports = tuple(report)
    weight_map = {k: v for tr in tower_reports for k, v in tr.weight_map.items()}
    return ExportedWeightReport(weight_map=weight_map, tower_reports=tower_reports)


def _apply_scoped_quantization_cleanup(cfg_dict: dict[str, Any], report: _ReportLike) -> dict[str, Any]:
    """Strip stale ``quantization_config`` per config scope from verified export provenance (F2)."""
    if isinstance(report, TowerExportReport):
        towers: Sequence[TowerExportReport] = (report,)
    elif isinstance(report, ExportedWeightReport):
        towers = report.tower_reports
    else:
        towers = tuple(report)
    quantized = {rep.config_scope for rep in towers if rep.has_quantized_weights}
    present = {rep.config_scope for rep in towers}
    for scope in ("text_config", "vision_config", "audio_config"):
        if scope in present and scope not in quantized and isinstance(cfg_dict.get(scope), dict):
            cfg_dict[scope].pop("quantization_config", None)
    root_or_text = present & {"root", "text_config"}
    if root_or_text and not root_or_text & quantized:
        cfg_dict.pop("quantization_config", None)
    elif not root_or_text and towers and not quantized:
        cfg_dict.pop("quantization_config", None)
    return cfg_dict


def _apply_hf_config_export_patches(
    cfg_dict: dict[str, Any], model: BaseModel[Any], report: _ReportLike
) -> dict[str, Any]:
    """Invoke ``patch_hf_config_for_export`` on the model config and each compose tower config."""
    rep = _normalize_export_report(report)
    hook = getattr(getattr(model, "config", None), "patch_hf_config_for_export", None)
    if callable(hook):
        hook(cfg_dict, rep)
    named_towers = getattr(model, "named_towers", None)
    if not callable(named_towers):
        return cfg_dict
    tower_reports = rep.tower_reports if isinstance(rep, ExportedWeightReport) else ()
    for spec in named_towers():
        tower_module = spec.module
        tower_hook = (
            getattr(getattr(tower_module, "config", None), "patch_hf_config_for_export", None)
            if tower_module is not None
            else None
        )
        if not callable(tower_hook):
            continue
        target = cfg_dict if spec.config_scope == "root" else cfg_dict.get(spec.config_scope)
        if isinstance(target, dict):
            tower_hook(target, next((r for r in tower_reports if r.tower_name == spec.name), rep))
    return cfg_dict


def _merged_weight_report(
    weight_map: Mapping[str, str], tower_reports: Sequence[TowerExportReport]
) -> ExportedWeightReport:
    quantized_by_scope: dict[str, set[str]] = {}
    paired_by_scope: dict[str, set[str]] = {}
    merged_dtypes: dict[str, str] = {}
    for t_rep in tower_reports:
        quantized_by_scope.setdefault(t_rep.config_scope, set()).update(t_rep.quantized_keys)
        paired_by_scope.setdefault(t_rep.config_scope, set()).update(t_rep.paired_scale_keys)
        merged_dtypes.update(t_rep.dtypes)
    return ExportedWeightReport(
        weight_map=dict(weight_map),
        quantized_keys_by_scope={k: frozenset(v) for k, v in quantized_by_scope.items()},
        paired_scale_keys_by_scope={k: frozenset(v) for k, v in paired_by_scope.items()},
        dtypes=merged_dtypes,
        tower_reports=tuple(tower_reports),
    )
