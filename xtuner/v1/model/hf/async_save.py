"""Multiprocess async HF snapshot staging, file-lock serialization, and Gloo finalize coordinator (Rank 6)."""

from __future__ import annotations

import multiprocessing as py_mp
import os
import re
from collections.abc import Callable, Generator, Iterable, Iterator, Mapping
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from shutil import rmtree
from typing import TYPE_CHECKING, Any, cast

import torch
import torch.distributed as dist
from safetensors.torch import save_file

from xtuner.v1.model.core.base import BaseModel, ConfigQuantScope, ExportedWeightReport, TowerExportReport
from xtuner.v1.model.core.types import DEVICE, DEVICE_MODULE
from xtuner.v1.utils import log_rank0
from xtuner.v1.utils.load_spec import LoadSpec
from xtuner.v1.utils.process import (
    get_async_hf_save_file_lock_slots,
    get_async_hf_writer_join_timeout,
    set_async_save_process_qos,
)

from .adapter import AsyncHFResources, AsyncHFSaveHandle, _HFSavePlan, _ReportLike
from .stream_service import _SUPPORTED_HF_SAVE_DTYPES


__all__ = ["_AsyncSaveMixin"]


class _AsyncSaveMixin:
    """Mixin coordinating forked async HF writers, pinned CPU snapshot caches, file locks, and Gloo commits."""

    if TYPE_CHECKING:
        model: BaseModel[Any]
        config_scope: ConfigQuantScope
        last_export_report: TowerExportReport | ExportedWeightReport | None
        _async_hf_tensor_cache: dict[tuple[object, ...], torch.Tensor]
        _pending_async_hf: AsyncHFSaveHandle | None
        _async_hf_resources: AsyncHFResources | None
        _async_snapshot_dtypes: dict[str, torch.dtype]

        def init_load_spec(self) -> None: ...
        def assert_load_spec_initialized(self) -> None: ...
        def _sync_model_precision(self) -> None: ...
        def _require_hf_save_source(self) -> None: ...
        def _partition_save_params(
            self, hf_dir: Path, safetensors_prefix: str, save_dtype: torch.dtype
        ) -> tuple[list[tuple[torch.Tensor, LoadSpec]], dict[str, str], dict[str, torch.dtype]]: ...
        def _get_hf_param(
            self,
            params: list[tuple[torch.Tensor, LoadSpec]],
            dtype: torch.dtype,
            device: torch.device | str = "cpu",
            bucket_size: int | None = None,
            distributed_save: bool = False,
            preserved_fused_shard_group: dist.ProcessGroup | None = None,
            target_fused_key_partition: tuple[int, int] | None = None,
        ) -> Iterator[tuple[list[str], list[torch.Tensor]]]: ...
        def build_tower_export_report(
            self,
            exported_keys: Iterable[str],
            *,
            weight_map: Mapping[str, str] | None = None,
            key_dtypes: Mapping[str, torch.dtype] | None = None,
            config_scope: ConfigQuantScope | None = None,
            tower_name: str | None = None,
        ) -> TowerExportReport: ...
        def _write_hf_index_and_config(
            self,
            hf_dir: Path | str,
            weight_map: Mapping[str, str],
            report: _ReportLike | None = None,
        ) -> None: ...

    def _async_runtime_io(self) -> tuple[str, Any, Callable[[dict[str, torch.Tensor], Path | str], None]]:
        def _default_save(tensors: dict[str, torch.Tensor], filename: Path | str) -> None:
            if tensors:
                save_file(tensors, filename)

        return DEVICE, DEVICE_MODULE, _default_save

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

    def async_save_hf(
        self,
        hf_dir: str | os.PathLike[str],
        save_dtype: torch.dtype = torch.bfloat16,
        safetensors_prefix: str = "model",
    ) -> Future[Path]:
        if save_dtype not in _SUPPORTED_HF_SAVE_DTYPES:
            raise ValueError(f"save_dtype {save_dtype} is not supported")
        hf_dir, tmp_hf_dir, rank = self._prepare_async_hf_target(hf_dir)
        file_to_names, weight_map = self._prepare_async_hf_snapshot(
            hf_dir=tmp_hf_dir,
            save_dtype=save_dtype,
            safetensors_prefix=safetensors_prefix,
            device=self._async_runtime_io()[0],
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

    def destroy_async_hf_resources(self) -> None:
        resources = self._async_hf_resources
        self._async_hf_resources = None
        self._async_hf_tensor_cache.clear()
        if hasattr(self.model, "modules"):
            for module in self.model.modules():
                if (
                    module is not self.model
                    and isinstance(module, BaseModel)
                    and module.checkpoint_io is not None
                    and module.checkpoint_io is not self
                ):
                    module.destroy_async_hf_resources()
        if resources is None:
            return
        resources.commit_executor.shutdown(wait=True)
        if resources.finalize_pg is not None and dist.is_available() and dist.is_initialized():
            dist.destroy_process_group(resources.finalize_pg)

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
        # 确保 rank 0 完成旧目录清理与创建后，其余 rank 才进入快照/流式写出阶段，消除并发目录竞态。
        self._barrier_async_hf()
        return hf_dir, tmp_hf_dir, rank

    def _start_async_hf_writer(
        self,
        *,
        hf_dir: Path,
        tmp_hf_dir: Path,
        target: Any,
        args: tuple[Any, ...],
    ) -> Future[Path]:
        dev_mod = self._async_runtime_io()[1]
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
        if dist.is_initialized():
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
        self._sync_model_precision()
        if save_dtype not in _SUPPORTED_HF_SAVE_DTYPES:
            raise ValueError(f"save_dtype {save_dtype} is not supported")
        if device is None:
            device = self._async_runtime_io()[0]
        file_to_names: list[tuple[str, list[str]]] = []
        params, weight_map, exported_dtypes = self._partition_save_params(hf_dir, safetensors_prefix, save_dtype)
        for safetensor_name, name_list, hf_tensor_list in self._iter_hf_save_chunks(
            params=params,
            save_dtype=save_dtype,
            safetensors_prefix=safetensors_prefix,
            device=device,
            skip_names=set(weight_map),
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
        save_fn = self._async_runtime_io()[2]
        lock_slots = get_async_hf_save_file_lock_slots()
        if lock_slots <= 0:
            save_fn(tensors, filename)
            return

        import fcntl

        rank = dist.get_rank() if dist.is_initialized() else 0
        lock_path = self._hf_save_file_lock_path(hf_dir, rank % lock_slots)
        with lock_path.open("a") as lock_file:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
            try:
                save_fn(tensors, filename)
            finally:
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)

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
