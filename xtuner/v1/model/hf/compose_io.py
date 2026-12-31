"""Multi-tower HuggingFace checkpoint service and merged export report
coordinator (Rank 6)."""

from __future__ import annotations

import json
import os
from collections.abc import Iterator, Mapping, Sequence
from concurrent.futures import Future
from pathlib import Path
from typing import Annotated, Any, cast

import torch
import torch.distributed as dist

from xtuner.v1.model.core.base import BaseModel, ComposeCheckpointService, ExportedWeightReport, TowerExportReport
from xtuner.v1.model.core.compose import BaseComposeModel, TowerSpec
from xtuner.v1.utils import log_rank0
from xtuner.v1.utils.loader import HFCheckpointLoader
from xtuner.v1.utils.process import set_async_save_process_qos

from .adapter import PreparedHFParams, _ReportLike
from .checkpoint_io import CheckpointIO
from .save_buckets import (
    _hf_config_to_dict,
    export_hf_config_dict,
)
from .stream_service import _SUPPORTED_HF_SAVE_DTYPES


__all__ = [
    "ComposeCheckpointIO",
    "_merged_weight_report",
    "bind_compose_checkpoint_io",
]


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


def _config_from_path(path: Path | None) -> dict[str, Any] | None:
    if path is None:
        return None
    cfg_file = path if path.is_file() else path / "config.json"
    return CheckpointIO.load_raw_hf_config(cfg_file) if cfg_file.is_file() else None


class ComposeCheckpointIO(CheckpointIO, ComposeCheckpointService):
    """Multi-tower checkpoint service implementing F2 merged export reports."""

    def set_hf(self, hf_path: str | os.PathLike[str]) -> None:
        path = Path(hf_path)
        super().set_hf(path)
        if hasattr(self.model, "named_towers"):
            for spec in self._tower_specs():
                self._tower_module(spec).set_hf(path)

    def on_weights_rematerialized(self) -> None:
        self.init_load_spec()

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
        return [self._clean_name(runtime_name)]

    def exported_hf_keys(self) -> set[str]:
        return {hk for spec in self._tower_specs() for hk in self._tower_cio(spec.module).exported_hf_keys()}

    def collect_merged_hf_keys(self) -> dict[str, str]:
        """Return merged HF key -> owning tower name, rejecting cross-tower
        duplicate HF keys (F2)."""
        merged: dict[str, str] = {}
        for spec in self._tower_specs():
            for hf_key in sorted(self._tower_cio(spec.module).exported_hf_keys()):
                if hf_key in merged:
                    raise ValueError(
                        f"Duplicate HF weight key {hf_key!r} exported by both {merged[hf_key]!r} and {spec.name!r}"
                    )
                merged[hf_key] = spec.name
        return merged

    def has_fused_specs(self) -> bool:
        return any(self._tower_cio(spec.module).has_fused_specs() for spec in self._tower_specs())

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
        """Single-pass multi-tower save merging TowerExportReport into
        ExportedWeightReport (F2)."""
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
            self._write_hf_index_and_config(hf_dir, merged_weight_map, report)
        if dist.is_initialized():
            torch.distributed.barrier()
        return report

    def _require_hf_save_source(self) -> None:
        """Compose allows index + shards export even when no HF config source
        exists (F6)."""

    def _resolve_hf_config_base(self, source_raw_config: Mapping[str, Any] | None = None) -> Mapping[str, Any] | None:
        """Resolve base HF config in strict root-first order shared by export
        and save (F6).

        Order: source_raw_config -> root raw_hf_config -> root config.hf_config -> root _hf_path/config.json
        -> tower raw_hf_config -> tower _hf_path/config.json. Sub-tower ``config.hf_config`` is intentionally
        excluded so from-scratch VLMs with root ``hf_config=None`` never emit a text-only ``config.json``.
        """
        if source_raw_config is not None:
            return source_raw_config
        if self.raw_hf_config is not None:
            return self.raw_hf_config
        if (hf_cfg := getattr(self.model.config, "hf_config", None)) is not None:
            return _hf_config_to_dict(hf_cfg)
        if (base := _config_from_path(self._hf_path)) is not None:
            return base
        for spec in self._tower_specs():
            if (raw := self._tower_cio(spec.module).raw_hf_config) is not None:
                return raw
        for spec in self._tower_specs():
            if (base := _config_from_path(self._tower_cio(spec.module)._hf_path)) is not None:
                return base
        return None

    def _has_hf_config_source(self) -> bool:
        return self._resolve_hf_config_base() is not None

    def _write_hf_index_and_config(
        self, hf_dir: Path | str, weight_map: Mapping[str, str], report: _ReportLike | None = None
    ) -> None:
        hf_dir = Path(hf_dir)
        hf_dir.mkdir(parents=True, exist_ok=True)
        base = self._resolve_hf_config_base()
        if base is not None:
            with open(hf_dir / "config.json", "w", encoding="utf-8") as f:
                json.dump(self.export_hf_config_dict(report, source_raw_config=base), f, indent=2, ensure_ascii=False)
        self._copy_hf_aux_files(hf_dir)
        self._write_hf_index(hf_dir, weight_map)

    def export_hf_config_dict(
        self, report: _ReportLike | None = None, *, source_raw_config: Mapping[str, Any] | None = None
    ) -> dict[str, Any]:
        self.ensure_load_spec_initialized()
        base = self._resolve_hf_config_base(source_raw_config)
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
        return export_hf_config_dict(base or {}, rep, model=self.model)

    def async_save_hf(
        self,
        hf_dir: str | os.PathLike[str],
        save_dtype: torch.dtype = torch.bfloat16,
        safetensors_prefix: str = "model",
    ) -> Future[Path]:
        if save_dtype not in _SUPPORTED_HF_SAVE_DTYPES:
            raise ValueError(f"save_dtype {save_dtype} is not supported")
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
                device=self._async_runtime_io()[0],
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
        cio = tower.checkpoint_io
        if isinstance(cio, CheckpointIO):
            return cio
        cio = CheckpointIO(tower)
        tower.bind_checkpoint_io(cio)
        return cio

    def _tower_specs(self) -> list[TowerSpec]:
        model = cast(BaseComposeModel, self.model)
        return [spec for spec in model.named_towers() if spec.module is not None]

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
            head_load = tower_cio._prepare_head_load(loader)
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
    """Create and bind a ``ComposeCheckpointIO`` onto a multi-tower
    ``model``."""
    io = ComposeCheckpointIO(model, raw_hf_config=raw_hf_config)
    model.bind_checkpoint_io(io)
    return io
