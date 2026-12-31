"""HF save-bucket streaming, tensor sharding helpers, and F2 config export
cleanup (Rank 6)."""

from __future__ import annotations

import copy
import json
from collections.abc import Iterable, Iterator, Mapping, Sequence
from itertools import chain
from math import prod
from pathlib import Path
from shutil import copy as shutil_copy
from shutil import copytree
from typing import TYPE_CHECKING, Any, NamedTuple, cast

import torch
import torch.distributed as dist
from torch.distributed.tensor import DTensor

from xtuner.v1.model.core.base import (
    BaseModel,
    CheckpointExtension,
    ConfigQuantScope,
    ExportedWeightReport,
    TowerExportReport,
)
from xtuner.v1.model.core.types import is_float8_weight
from xtuner.v1.utils.load_spec import HFSavePlan, LoadSpec, unshard_tensors_for_hf_save

from .adapter import _COMPANION_WEIGHT_SCALE_SUFFIXES, _QUANTIZED_DTYPES, _ReportLike


__all__ = [
    "_HFSaveBucketItem",
    "_SaveBucketMixin",
    "_apply_hf_config_export_patches",
    "_apply_scoped_quantization_cleanup",
    "_hf_config_to_dict",
    "_normalize_export_report",
    "export_hf_config_dict",
    "update_weight_map_from_safetensors_index",
]


class _HFSaveBucketItem(NamedTuple):
    tensor: torch.Tensor
    save_plan: HFSavePlan
    runtime_is_float8: bool
    reconstruction_bytes: int


def update_weight_map_from_safetensors_index(weight_map: dict[str, str], hf_dir: Path | str) -> None:
    """Merge ``hf_dir/model.safetensors.index.json`` entries into
    ``weight_map``."""
    with open(Path(hf_dir) / "model.safetensors.index.json", encoding="utf-8") as f:
        weight_map.update(json.load(f)["weight_map"])


def export_hf_config_dict(
    raw_config: Mapping[str, Any],
    report: _ReportLike,
    *,
    model: BaseModel[Any] | None = None,
) -> dict[str, Any]:
    """Return a deep-copied HF config dict with export patches and F2 scoped
    quantization cleanup applied."""
    cfg = copy.deepcopy(dict(raw_config))
    if model is not None:
        _apply_hf_config_export_patches(cfg, model, report)
    return _apply_scoped_quantization_cleanup(cfg, report)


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
    """Strip stale ``quantization_config`` per config scope from verified
    export provenance (F2)."""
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
    """Invoke ``patch_hf_config_for_export`` on the model config and each
    compose tower config."""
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


class _SaveBucketMixin:
    """Mixin owning HF save-bucket streaming, shard chunking, and per-layer
    batch export."""

    if TYPE_CHECKING:
        model: BaseModel[Any]
        extension: CheckpointExtension | None
        load_spec_mapping: dict[str, LoadSpec]
        _load_spec_initialized: bool
        tower_name: str
        config_scope: ConfigQuantScope
        weight_dequantizer: Any
        raw_hf_config: dict[str, Any] | None
        _hf_path: Path | None
        last_export_report: TowerExportReport | ExportedWeightReport | None

        def ensure_load_spec_initialized(self) -> None: ...
        def _clean_name(self, name: str) -> str: ...
        def _load_spec_params(self) -> list[tuple[torch.Tensor, LoadSpec]]: ...
        def _sync_model_precision(self) -> None: ...
        def param_to_safetensor(self, safetensor: torch.Tensor, hf_param_name: str) -> torch.Tensor: ...
        @staticmethod
        def load_raw_hf_config(source: Any) -> dict[str, Any]: ...

    def build_tower_export_report(
        self,
        exported_keys: Iterable[str],
        *,
        weight_map: Mapping[str, str] | None = None,
        key_dtypes: Mapping[str, torch.dtype] | None = None,
        config_scope: ConfigQuantScope | None = None,
        tower_name: str | None = None,
    ) -> TowerExportReport:
        """Build F2 provenance from actual exported dtypes and paired ``(base,
        scale)`` keys (no tensor pass)."""
        keys_set = frozenset(exported_keys)
        dtypes_map: dict[str, torch.dtype] = dict(key_dtypes or {})
        if (
            key_dtypes is None
            and self.load_spec_mapping
            and hasattr(self.model, "state_dict")
            and hasattr(self.model, "precision")
        ):
            self._sync_model_precision()
            bufs = (
                {self._clean_name(n) for n, _ in self.model.named_buffers()}
                if hasattr(self.model, "named_buffers")
                else set()
            )
            for raw_name, tensor in self.model.state_dict().items():
                clean = self._clean_name(raw_name)
                if (spec := self.load_spec_mapping.get(clean)) is not None:
                    dt = self.model.precision.save_dtype(clean, tensor.dtype, is_buffer=clean in bufs)
                    for hk in spec.global_hf_keys:
                        dtypes_map.setdefault(hk, dt)
        quant_keys = frozenset(k for k in keys_set if dtypes_map.get(k) in _QUANTIZED_DTYPES)
        declared_float = {
            hk
            for spec in self.load_spec_mapping.values()
            for hk in spec.global_hf_keys
            if dtypes_map.get(hk) not in _QUANTIZED_DTYPES
        }
        present, paired_scales = set(keys_set), set[str]()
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
        """Export HF ``config.json`` dict aligned with actual export report
        (F2)."""
        self.ensure_load_spec_initialized()
        base: Mapping[str, Any] | None = source_raw_config if source_raw_config is not None else self.raw_hf_config
        if base is None and (hf_cfg := getattr(getattr(self.model, "config", None), "hf_config", None)) is not None:
            base = _hf_config_to_dict(hf_cfg)
        rep = (
            report
            or self.last_export_report
            or self.build_tower_export_report(
                hk for spec in self.load_spec_mapping.values() for hk in spec.global_hf_keys
            )
        )
        return export_hf_config_dict(base or {}, rep, model=self.model)

    def _write_hf_index_and_config(
        self, hf_dir: Path | str, weight_map: Mapping[str, str], report: _ReportLike | None = None
    ) -> None:
        hf_dir = Path(hf_dir)
        hf_dir.mkdir(parents=True, exist_ok=True)
        cfg_dict: dict[str, Any] | None = None
        hf_cfg = getattr(self.model.config, "hf_config", None)
        if hf_cfg is not None:
            cfg_dict = (
                json.loads(hf_cfg.to_json_string(use_diff=True))
                if hasattr(hf_cfg, "to_json_string")
                else _hf_config_to_dict(hf_cfg)
            )
        elif self._hf_path is not None or self.raw_hf_config is not None:
            self._copy_hf_aux_files(hf_dir)
            if self.raw_hf_config is not None:
                cfg_dict = copy.deepcopy(dict(self.raw_hf_config))
            elif self._hf_path is not None and (Path(self._hf_path) / "config.json").is_file():
                cfg_dict = self.load_raw_hf_config(Path(self._hf_path))
        else:
            raise RuntimeError("Internal Error, both config.hf_config, _hf_path and raw_hf_config are None")
        if cfg_dict is not None:
            rep = report or self.last_export_report
            cfg_dict = (
                export_hf_config_dict(cfg_dict, rep, model=self.model)
                if rep is not None
                else _apply_hf_config_export_patches(
                    cfg_dict,
                    self.model,
                    TowerExportReport(
                        tower_name=self.tower_name, config_scope=self.config_scope, weight_map=dict(weight_map)
                    ),
                )
            )
            with open(hf_dir / "config.json", "w", encoding="utf-8") as f:
                json.dump(cfg_dict, f, indent=2, ensure_ascii=False)
        self._write_hf_index(hf_dir, weight_map)

    def _copy_hf_aux_files(self, hf_dir: Path | str) -> None:
        """Copy auxiliary non-``config.json``/non-``.safetensors`` files from
        source ``_hf_path`` directory."""
        if self._hf_path is None:
            return
        if self._hf_path.is_dir():
            src_dir = self._hf_path
        elif self._hf_path.is_file():
            src_dir = self._hf_path.parent
        else:
            return
        hf_dir = Path(hf_dir)
        resolved_hf_dir = hf_dir.resolve()
        if src_dir.resolve() == resolved_hf_dir:
            return
        for file in src_dir.iterdir():
            if file.name != "config.json" and file.suffix != ".safetensors":
                if resolved_hf_dir.is_relative_to(file.resolve()):
                    continue
                target = hf_dir / file.name
                if file.is_file():
                    shutil_copy(file, target)
                elif file.is_dir():
                    copytree(file, target, ignore_dangling_symlinks=True, dirs_exist_ok=True)

    def _write_hf_index(self, hf_dir: Path, weight_map: Mapping[str, str]) -> None:
        with open(hf_dir / "model.safetensors.index.json", "w") as f:
            json.dump({"weight_map": dict(weight_map)}, f, indent=2, ensure_ascii=False)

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
        other_gen = self.get_hf_param(other_params, dtype=effective_dtype, device=device, bucket_size=bucket_size)
        for name_list, param_list in chain(fused_gen, other_gen):
            # FlattenedTensorBucket stores one dtype per payload; split mixed-dtype save buckets before transport.
            state_dicts: dict[torch.dtype, dict[str, torch.Tensor]] = {}
            for name, param in zip(name_list, param_list, strict=True):
                state_dicts.setdefault(param.dtype, {})[name] = param.detach()
            for state_dict in state_dicts.values():
                yield state_dict, True

    def iter_layer_hf_batches(self, *, save_dtype: torch.dtype) -> Iterator[dict[str, torch.Tensor]]:
        self.ensure_load_spec_initialized()
        # 自定义分片扩展大表（如 183 GiB EngramTable）严禁走整表 all_gather，须在产生任何批次前显式拒绝。
        if self.extension is not None:
            for param, load_spec in self._load_spec_params():
                if self.extension.uses_custom_load(param, load_spec):
                    raise NotImplementedError(
                        f"iter_layer_hf_batches cannot full-gather custom-sharded extension parameter "
                        f"{load_spec.name!r}; use save_hf / CheckpointExtension.save_custom_param chunked export instead."
                    )
        self._sync_model_precision()
        buffer_names = {self._clean_name(name) for name, _ in self.model.named_buffers()}
        exported_clean_names: set[str] = set()
        layers = getattr(self.model, "layers", None) or {}
        for layer_key, layer in layers.items():
            entries = [
                (self._clean_name(f"layers.{layer_key}.{sub_name}"), param)
                for sub_name, param in layer.state_dict().items()
            ]
            exported_clean_names.update(name for name, _ in entries)
            state_dict = self._gather_entries_as_hf_dict(entries, save_dtype=save_dtype, buffer_names=buffer_names)
            if state_dict:
                yield state_dict
        remaining = [
            (clean_name, param)
            for raw_name, param in self.model.state_dict().items()
            if (clean_name := self._clean_name(raw_name)) not in exported_clean_names
        ]
        for entry in remaining:
            state_dict = self._gather_entries_as_hf_dict([entry], save_dtype=save_dtype, buffer_names=buffer_names)
            if state_dict:
                yield state_dict

    def _gather_entries_as_hf_dict(
        self,
        entries: list[tuple[str, torch.Tensor]],
        *,
        save_dtype: torch.dtype,
        buffer_names: set[str],
    ) -> dict[str, torch.Tensor]:
        default_dtype = torch.bfloat16 if save_dtype == torch.float8_e4m3fn else save_dtype
        tensor_list: list[torch.Tensor] = []
        spec_list: list[LoadSpec] = []
        save_plan_list: list[HFSavePlan] = []
        runtime_is_float8_list: list[bool] = []
        for clean_name, param in entries:
            load_spec = self.load_spec_mapping[clean_name]
            runtime_tensor = param._local_tensor if isinstance(param, DTensor) else param
            runtime_is_float8_list.append(is_float8_weight(runtime_tensor))
            if runtime_tensor.is_floating_point():
                target_dtype = self.model.precision.save_dtype(
                    load_spec.name,
                    runtime_tensor.dtype,
                    is_buffer=load_spec.name in buffer_names,
                    default_dtype=default_dtype,
                )
                local_tensor = runtime_tensor.to(dtype=target_dtype)
            else:
                local_tensor = runtime_tensor
            tensor_list.append(local_tensor)
            spec_list.append(load_spec)
            save_plan_list.append(load_spec.plan_hf_save())
        # 按参数自身 LoadSpec/DTensor placements 完整聚合（覆盖 FSDP/EP/ETP/Engram 等任意网格，并裁剪 origin_shape）。
        full_tensors = unshard_tensors_for_hf_save(tensor_list, save_plan_list)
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
                hf_tensors.append(self.param_to_safetensor(full_tensor, hf_name))
                float8_flags.append(runtime_is_float8)
                continue
            fused_dim = load_spec.fused_dim
            assert fused_dim is not None, "fused_dim must be set when global_hf_keys has multiple entries"
            for hf_name, chunk in zip(hf_keys, full_tensor.chunk(len(hf_keys), dim=fused_dim), strict=True):
                name_list.append(hf_name)
                hf_tensors.append(self.param_to_safetensor(chunk, hf_name))
                float8_flags.append(runtime_is_float8)
        if save_dtype == torch.float8_e4m3fn:
            hf_tensors, name_list = self._to_float8(hf_tensors, name_list, float8_flags, save_dtype)
        return dict(zip(name_list, hf_tensors, strict=True))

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
        return name_list, [tensor.to(device=device) for tensor in tensor_list]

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
        """Yield HF checkpoint tensors for runtime params (HF save and RL
        weight sync)."""
        assert not (distributed_save and preserved_fused_shard_group is not None), "conflicting save policies"
        assert not (preserved_fused_shard_group is not None and target_fused_key_partition is not None), "conflict"
        if not params:
            return
        self._sync_model_precision()
        if bucket_size is None:
            bucket_size = self.model.config.hf_save_cfg.bucket_size
        bucket_reconstruction_bytes = 0
        bucket: list[_HFSaveBucketItem] = []
        buffer_names = {self._clean_name(name) for name, _ in self.model.named_buffers()}
        for param, load_spec in params:
            save_item = self._make_hf_save_item(
                param,
                load_spec,
                dtype=dtype,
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

    _get_hf_param = get_hf_param

    def _make_hf_save_item(
        self,
        param: torch.Tensor,
        load_spec: LoadSpec,
        *,
        dtype: torch.dtype = torch.bfloat16,
        is_buffer: bool,
        distributed_save: bool,
        preserved_fused_shard_group: dist.ProcessGroup | None,
        target_fused_key_partition: tuple[int, int] | None,
    ) -> _HFSaveBucketItem:
        """Normalize one runtime parameter and compile its checkpoint save
        policy."""
        # LoadSpec records both continuous and interleaved shard history, so every
        # parameter enters the same SavePlan path from its runtime-local tensor.
        runtime_tensor = param._local_tensor if isinstance(param, DTensor) else param
        if runtime_tensor.is_floating_point():
            # Parameters and buffers share one declaration list, so a fused parameter writes all of its
            # HF keys with the same dtype instead of only the first one.
            default_dtype = torch.bfloat16 if dtype == torch.float8_e4m3fn else dtype
            save_dtype = self.model.precision.save_dtype(
                load_spec.name, runtime_tensor.dtype, is_buffer=is_buffer, default_dtype=default_dtype
            )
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
        self, full_tensor: torch.Tensor, save_plan: HFSavePlan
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
            return [hf_name], [self.param_to_safetensor(full_tensor, hf_name)]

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
        hf_tensors = tensor_to_split.split([int(hf_tensor_size)] * len(hf_names), dim=dim)
        return (
            hf_names,
            [self.param_to_safetensor(safetensor, name) for safetensor, name in zip(hf_tensors, hf_names)],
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
