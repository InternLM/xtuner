from __future__ import annotations

import json
import os
import re
import struct
import time
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, Literal, Protocol, cast, runtime_checkable
from uuid import uuid4

import numpy as np
import ray
import torch
from pydantic import BaseModel, ConfigDict, Field, model_validator

from xtuner.v1.data_proto.payload_ref import (
    PayloadKind,
    PayloadRef,
    canonical_lease_key,
)
from xtuner.v1.rl.utils import free_object_refs


if TYPE_CHECKING:
    from xtuner.v1.data_proto.rl_data import RolloutState


MOONCAKE_MASTER_PORT = 50051
_MISSING = object()
_BUNDLE_HEADER_STRUCT = struct.Struct("<I")
_MM_BUNDLE_ARRAY_FIELDS = ("image_grid_thw", "video_grid_thw", "mm_token_type_ids")
_INT_SEQ_FIELDS = ("input_ids", "labels", "prompt_ids", "tokens", "response_ids", "response_model_steps")
_MOONCAKE_IMPORT_ERROR: ImportError | None = None

try:
    from mooncake.store import MooncakeDistributedStore, ReplicateConfig
    from mooncake.structured_object_store import FieldSchema, MooncakeBundleTransfer, export_ref, import_ref

    _MOONCAKE_AVAILABLE = True
except ImportError as exc:
    _MOONCAKE_AVAILABLE = False
    _MOONCAKE_IMPORT_ERROR = exc
    MooncakeDistributedStore = None
    ReplicateConfig = None
    FieldSchema = None
    MooncakeBundleTransfer = None
    export_ref = None
    import_ref = None


def parse_byte_size(value: int | str) -> int:
    """Parse an integer or human-readable byte size (e.g. ``'2gb'``)."""
    if isinstance(value, int):
        return value
    text = str(value).strip().lower()
    units = {
        "tb": 1024**4,
        "gb": 1024**3,
        "mb": 1024**2,
        "kb": 1024,
        "t": 1024**4,
        "g": 1024**3,
        "m": 1024**2,
        "k": 1024,
        "b": 1,
    }
    for suffix, multiplier in units.items():
        if text.endswith(suffix):
            return int(float(text[: -len(suffix)].strip()) * multiplier)
    return int(text)


def _default_local_hostname() -> str:
    env_host = os.environ.get("MOONCAKE_LOCAL_HOSTNAME")
    if env_host:
        return env_host
    try:
        if ray.is_initialized():
            return ray.util.get_node_ip_address()
    except Exception:
        pass
    return "127.0.0.1"


def _resolve_setting(configured: Any, env_var: str, default: Any, *, treats_falsy_as_unset: bool = True) -> Any:
    if configured is not None and (configured or not treats_falsy_as_unset):
        return configured
    env_val = os.environ.get(env_var, _MISSING)
    if env_val is not _MISSING and (env_val or not treats_falsy_as_unset):
        return env_val
    return default


def _parse_env_bool(env_var: str, raw: str) -> bool:
    normalized = raw.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"Invalid boolean value for {env_var}: {raw!r}")


class MooncakeStoreConfig(BaseModel):
    """Connection and buffer configuration for Mooncake Distributed Store."""

    model_config = ConfigDict(extra="forbid")

    master_server_address: str = ""
    metadata_server: str = "P2PHANDSHAKE"
    protocol: Literal["tcp", "rdma"] = "tcp"
    device_name: str = ""
    local_hostname: str | None = None
    global_segment_size: int | str = "4gb"
    local_buffer_size: int | str = "1gb"
    chunk_bytes: int | None = None
    replica_num: int = Field(default=1, ge=1)
    key_prefix: str = "xtuner-payload"
    run_id: str | None = None
    retry_total_seconds: float = Field(default=30.0, gt=0.0)

    @model_validator(mode="after")
    def _apply_env_fallbacks(self) -> MooncakeStoreConfig:
        fields_set = self.model_fields_set
        if "master_server_address" not in fields_set or not self.master_server_address:
            env_master = os.environ.get("MOONCAKE_MASTER", "").strip()
            if env_master:
                self.master_server_address = env_master
        if "metadata_server" not in fields_set or not self.metadata_server:
            env_meta = os.environ.get("MOONCAKE_TE_META_DATA_SERVER", "").strip()
            if env_meta:
                self.metadata_server = env_meta
            elif not self.metadata_server:
                self.metadata_server = "P2PHANDSHAKE"
        if "protocol" not in fields_set:
            env_proto = os.environ.get("MOONCAKE_PROTOCOL", "").strip().lower()
            if env_proto:
                if env_proto not in ("tcp", "rdma"):
                    raise ValueError(f"Unsupported MOONCAKE_PROTOCOL={env_proto!r}; expected 'tcp' or 'rdma'")
                self.protocol = cast(Literal["tcp", "rdma"], env_proto)
        if "global_segment_size" not in fields_set:
            env_seg = os.environ.get("MOONCAKE_GLOBAL_SEGMENT_SIZE", "").strip()
            if env_seg:
                parse_byte_size(env_seg)
                self.global_segment_size = env_seg
        if "local_buffer_size" not in fields_set:
            env_buf = os.environ.get("MOONCAKE_LOCAL_BUFFER_SIZE", "").strip()
            if env_buf:
                parse_byte_size(env_buf)
                self.local_buffer_size = env_buf
        if "chunk_bytes" not in fields_set:
            env_chunk = os.environ.get("MOONCAKE_CHUNK_BYTES", "").strip()
            if env_chunk:
                chunk_val = parse_byte_size(env_chunk)
                if chunk_val <= 0:
                    raise ValueError(f"MOONCAKE_CHUNK_BYTES must be positive, got {env_chunk!r}")
                self.chunk_bytes = chunk_val
        if "replica_num" not in fields_set:
            env_rep = os.environ.get("MOONCAKE_REPLICA_NUM", "").strip()
            if env_rep:
                rep_val = int(env_rep)
                if rep_val < 1:
                    raise ValueError(f"MOONCAKE_REPLICA_NUM must be >= 1, got {env_rep!r}")
                self.replica_num = rep_val
        if "key_prefix" not in fields_set:
            env_prefix = os.environ.get("MOONCAKE_KEY_PREFIX", "").strip()
            if env_prefix:
                self.key_prefix = env_prefix
        if "run_id" not in fields_set:
            env_run_id = os.environ.get("MOONCAKE_RUN_ID", "").strip()
            if env_run_id:
                self.run_id = env_run_id
        return self

    def run_key_prefix(self) -> str:
        """Return the key prefix scoped to ``run_id`` when set."""
        if self.run_id:
            return f"{self.key_prefix}/{self.run_id}"
        return self.key_prefix

    def to_mooncake_setup_config(
        self,
        *,
        contribute_segment: bool = True,
        zero_local_buffer: bool = False,
    ) -> dict[str, Any]:
        """Convert config to the dictionary expected by
        ``MooncakeDistributedStore.setup()``."""
        local_hostname = self.local_hostname if self.local_hostname is not None else _default_local_hostname()
        metadata_server = _resolve_setting(self.metadata_server, "MOONCAKE_TE_META_DATA_SERVER", "P2PHANDSHAKE")
        protocol = _resolve_setting(self.protocol, "MOONCAKE_PROTOCOL", "tcp")
        device_name = _resolve_setting(self.device_name, "MOONCAKE_DEVICE", "")
        master_addr = _resolve_setting(self.master_server_address, "MOONCAKE_MASTER", "")
        local_buf = 0 if zero_local_buffer else parse_byte_size(self.local_buffer_size)
        global_seg = 0 if not contribute_segment else parse_byte_size(self.global_segment_size)
        return {
            "local_hostname": str(local_hostname),
            "metadata_server": str(metadata_server),
            "local_buffer_size": int(local_buf),
            "protocol": str(protocol),
            "rdma_devices": str(device_name),
            "master_server_addr": str(master_addr),
            "global_segment_size": int(global_seg),
        }


class PayloadStoreConfig(BaseModel):
    """Pluggable storage backend configuration for rollout payloads."""

    model_config = ConfigDict(extra="forbid")

    backend: Literal["ray", "mooncake"] = "ray"
    offload_multimodal: bool = True
    offload_trajectory: bool = True
    mooncake: MooncakeStoreConfig = Field(default_factory=MooncakeStoreConfig)

    @model_validator(mode="after")
    def _apply_env_fallbacks(self) -> PayloadStoreConfig:
        fields_set = self.model_fields_set
        if "backend" not in fields_set:
            env_backend = os.environ.get("XTUNER_PAYLOAD_STORE_BACKEND", "").strip().lower()
            if env_backend:
                if env_backend not in ("ray", "mooncake"):
                    raise ValueError(
                        f"Unsupported XTUNER_PAYLOAD_STORE_BACKEND={env_backend!r}; expected 'ray' or 'mooncake'"
                    )
                self.backend = cast(Literal["ray", "mooncake"], env_backend)
        if "offload_multimodal" not in fields_set:
            env_mm = os.environ.get("XTUNER_OFFLOAD_MULTIMODAL", "").strip()
            if env_mm:
                self.offload_multimodal = _parse_env_bool("XTUNER_OFFLOAD_MULTIMODAL", env_mm)
        if "offload_trajectory" not in fields_set:
            env_traj = os.environ.get("XTUNER_OFFLOAD_TRAJECTORY", "").strip()
            if env_traj:
                self.offload_trajectory = _parse_env_bool("XTUNER_OFFLOAD_TRAJECTORY", env_traj)
        return self

    def resolved_run_id(self) -> str:
        """Return the run identifier used to isolate external store keys and
        lease actors."""
        return self.mooncake.run_id or ""


@runtime_checkable
class PayloadStore(Protocol):
    """Protocol for pluggable routed-experts and trajectory payload stores."""

    @property
    def backend(self) -> Literal["ray", "mooncake"]: ...

    def put(self, array: np.ndarray, *, key: str = "", session_id: str = "", request_id: str = "") -> Any: ...

    def put_payload(
        self,
        array: np.ndarray,
        *,
        kind: PayloadKind = "mm_pixel",
        key: str = "",
        session_id: str = "",
        request_id: str = "",
    ) -> PayloadRef: ...

    def put_bundle(
        self,
        bundle: dict[str, np.ndarray],
        *,
        kind: PayloadKind = "trajectory",
        key: str = "",
        session_id: str = "",
        request_id: str = "",
        teacher_kind: Literal["sampled", "topk"] | None = None,
    ) -> PayloadRef: ...

    def get(self, ref: Any) -> np.ndarray: ...

    def get_bundle(self, ref: Any) -> dict[str, np.ndarray]: ...

    def release(self, ref: Any) -> None: ...

    def sweep(self) -> int: ...

    def close(self) -> None: ...


class RayPayloadStore:
    """Default Ray ObjectStore implementation for rollout payloads."""

    backend: Literal["ray"] = "ray"
    _ready_owner_ids: set[Any] = set()

    def __init__(self, *, run_id: str = "") -> None:
        self._run_id = run_id

    def _put_owned(self, value: Any) -> ray.ObjectRef:
        if ray.is_initialized():
            from .lease import get_lease_manager

            owner = get_lease_manager(run_id=self._run_id or None)
            actor_id = getattr(owner, "_ray_actor_id", None)
            if actor_id is not None and actor_id not in self._ready_owner_ids:
                ray.get(owner.__ray_ready__.remote())
                self._ready_owner_ids.add(actor_id)
            try:
                return ray.put(value, _owner=owner)
            except TypeError:
                return ray.put(value)
        return ray.put(value)

    def put(self, array: np.ndarray, *, key: str = "", session_id: str = "", request_id: str = "") -> ray.ObjectRef:
        return ray.put(np.asarray(array))

    def put_payload(
        self,
        array: np.ndarray,
        *,
        kind: PayloadKind = "mm_pixel",
        key: str = "",
        session_id: str = "",
        request_id: str = "",
    ) -> PayloadRef:
        arr = np.asarray(array)
        obj_ref = self._put_owned(arr)
        return PayloadRef(
            backend="ray",
            kind=kind,
            payload=obj_ref,
            nbytes=int(arr.nbytes),
            dtype=str(arr.dtype),
            shape=tuple(int(dim) for dim in arr.shape),
            key=key,
            session_id=session_id,
            request_id=request_id,
            run_id=self._run_id,
            lease_key=canonical_lease_key(f"ray:{kind}", obj_ref),
        )

    def put_bundle(
        self,
        bundle: dict[str, np.ndarray],
        *,
        kind: PayloadKind = "trajectory",
        key: str = "",
        session_id: str = "",
        request_id: str = "",
        teacher_kind: Literal["sampled", "topk"] | None = None,
    ) -> PayloadRef:
        arrays = {field: np.asarray(value) for field, value in bundle.items()}
        obj_ref = self._put_owned(arrays)
        return PayloadRef(
            backend="ray",
            kind=kind,
            payload=obj_ref,
            nbytes=sum(int(arr.nbytes) for arr in arrays.values()),
            fields=tuple(arrays.keys()),
            teacher_kind=teacher_kind,
            key=key,
            session_id=session_id,
            request_id=request_id,
            run_id=self._run_id,
            lease_key=canonical_lease_key(f"ray:{kind}", obj_ref),
        )

    def get(self, ref: Any) -> np.ndarray:
        if isinstance(ref, ray.ObjectRef):
            return np.asarray(ray.get(ref))
        if isinstance(ref, PayloadRef):
            return np.asarray(ray.get(ref.to_ray_object_ref()))
        raise TypeError(f"Unsupported Ray payload ref type: {type(ref)!r}")

    def get_bundle(self, ref: Any) -> dict[str, np.ndarray]:
        if isinstance(ref, ray.ObjectRef):
            raw = ray.get(ref)
        elif isinstance(ref, PayloadRef):
            raw = ray.get(ref.to_ray_object_ref())
        else:
            raise TypeError(f"Unsupported Ray bundle ref type: {type(ref)!r}")
        if not isinstance(raw, dict):
            raise TypeError(f"Expected dict bundle from Ray ref, got {type(raw)!r}")
        return {field: np.asarray(value) for field, value in raw.items()}

    def release(self, ref: Any) -> None:
        if isinstance(ref, ray.ObjectRef):
            free_object_refs([ref])
            return
        if isinstance(ref, PayloadRef):
            free_object_refs([ref.to_ray_object_ref()])
            return
        raise TypeError(f"Unsupported Ray payload ref type: {type(ref)!r}")

    def sweep(self) -> int:
        return 0

    def close(self) -> None:
        return None


def _is_mooncake_transfer_error(error: Exception) -> bool:
    if isinstance(error, json.JSONDecodeError):
        return error.doc == ""
    if not isinstance(error, RuntimeError):
        return False
    message = str(error)
    return (
        message.startswith(("get_into_ranges failed for ", "batch_get_into failed for "))
        and message.endswith(("got -800", "got -703"))
    ) or (message.startswith(("put failed for ", "batch_put_from failed for ")) and message.endswith(": -800"))


def _retry_transfer(operation: Callable[[], Any], *, replica_num: int, total_seconds: float) -> Any:
    deadline = time.monotonic() + total_seconds
    delay = 0.05
    while True:
        try:
            return operation()
        except Exception as exc:
            if replica_num <= 1 or not _is_mooncake_transfer_error(exc):
                raise
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise
            time.sleep(min(delay, remaining))
            delay = min(delay * 2, 1.0)


def _pack_ndarray_bundle(bundle: dict[str, np.ndarray]) -> np.ndarray:
    """Serialize a heterogeneously shaped ndarray dict into one contiguous
    uint8 buffer."""
    manifest: list[list[Any]] = []
    arrays: list[np.ndarray] = []
    offset = 0
    for field, value in bundle.items():
        arr = np.ascontiguousarray(value)
        raw = arr.view(np.uint8).reshape(-1)
        nbytes = int(raw.nbytes)
        manifest.append([field, arr.dtype.str, list(arr.shape), offset, nbytes])
        arrays.append(raw)
        offset += nbytes

    header_bytes = json.dumps(manifest, separators=(",", ":")).encode("utf-8")
    total_size = _BUNDLE_HEADER_STRUCT.size + len(header_bytes) + offset
    packed = np.empty(total_size, dtype=np.uint8)
    _BUNDLE_HEADER_STRUCT.pack_into(packed, 0, len(header_bytes))
    cursor = _BUNDLE_HEADER_STRUCT.size
    packed[cursor : cursor + len(header_bytes)] = np.frombuffer(header_bytes, dtype=np.uint8)
    cursor += len(header_bytes)
    for raw in arrays:
        if raw.nbytes:
            packed[cursor : cursor + raw.nbytes] = raw
            cursor += raw.nbytes
    return packed


def _unpack_ndarray_bundle(packed: np.ndarray) -> dict[str, np.ndarray]:
    """Decode a buffer produced by :func:`_pack_ndarray_bundle` into copied
    arrays."""
    flat = np.ascontiguousarray(packed).view(np.uint8).reshape(-1)
    if flat.nbytes < _BUNDLE_HEADER_STRUCT.size:
        raise ValueError("Corrupted Mooncake bundle buffer: truncated header length")
    (header_len,) = _BUNDLE_HEADER_STRUCT.unpack_from(flat, 0)
    data_start = _BUNDLE_HEADER_STRUCT.size + header_len
    if data_start > flat.nbytes:
        raise ValueError("Corrupted Mooncake bundle buffer: truncated manifest")
    manifest = json.loads(bytes(flat[_BUNDLE_HEADER_STRUCT.size : data_start]).decode("utf-8"))
    out: dict[str, np.ndarray] = {}
    for field, dtype_str, shape, offset, nbytes in manifest:
        start = data_start + int(offset)
        end = start + int(nbytes)
        out[field] = flat[start:end].view(np.dtype(dtype_str)).reshape(tuple(shape)).copy()
    return out


class MooncakePayloadStore:
    """Mooncake-backed store for routed experts, multimodal tensors, and
    trajectory bundles."""

    backend: Literal["mooncake"] = "mooncake"

    def __init__(
        self,
        config: MooncakeStoreConfig | None = None,
        *,
        contribute_segment: bool = True,
        zero_local_buffer: bool = False,
        store: Any | None = None,
        transfer: Any | None = None,
        field_schema_cls: Any | None = None,
        replicate_config_cls: Any | None = None,
        export_ref_fn: Callable[[Any], Any] | None = None,
        import_ref_fn: Callable[[Any], Any] | None = None,
        release_result_fn: Callable[[Any], None] | None = None,
    ) -> None:
        self._config = config or MooncakeStoreConfig()
        self._replica_num = self._config.replica_num
        if self._replica_num < 1:
            raise ValueError("mooncake.replica_num must be >= 1")

        if (store is None or transfer is None) and not _MOONCAKE_AVAILABLE:
            raise ImportError(
                "payload_store.backend='mooncake' requires the mooncake package"
            ) from _MOONCAKE_IMPORT_ERROR

        if store is None:
            store = MooncakeDistributedStore()
            setup_error = store.setup(
                self._config.to_mooncake_setup_config(
                    contribute_segment=contribute_segment,
                    zero_local_buffer=zero_local_buffer,
                )
            )
            if setup_error:
                raise RuntimeError(f"Mooncake store setup failed: {setup_error}")
        self._store = store
        self._transfer = transfer or MooncakeBundleTransfer(store, key_prefix=self._config.run_key_prefix())
        self._field_schema_cls = field_schema_cls or FieldSchema
        self._replicate_config_cls = replicate_config_cls or ReplicateConfig
        self._export_ref = export_ref_fn or export_ref
        self._import_ref = import_ref_fn or import_ref
        self._release_result = release_result_fn or (
            MooncakeBundleTransfer.release_result if MooncakeBundleTransfer is not None else (lambda _res: None)
        )
        self._closed = False

    def _replicate_config(self) -> Any:
        if self._replica_num == 1 or self._replicate_config_cls is None:
            return None
        cfg = self._replicate_config_cls()
        cfg.replica_num = self._replica_num
        return cfg

    def _build_field_schemas(self, bundle: dict[str, np.ndarray]) -> dict[str, Any] | None:
        if self._field_schema_cls is None:
            return None
        return {
            field: self._field_schema_cls(
                codec="ndarray",
                nullable=False,
                metadata={"section": "non_tensor_batch", "dtype": str(arr.dtype)},
            )
            for field, arr in bundle.items()
        }

    def _put_bundle_dict(self, bundle: dict[str, Any], *, use_schemas: bool = True) -> Any:
        schemas = self._build_field_schemas(bundle) if use_schemas else None
        ref = _retry_transfer(
            lambda: self._transfer.put(
                bundle,
                type="dict",
                namespace="xtuner",
                chunk_bytes=self._config.chunk_bytes,
                config=self._replicate_config(),
                field_schemas=schemas,
            ),
            replica_num=self._replica_num,
            total_seconds=self._config.retry_total_seconds,
        )
        return self._export_ref(ref)

    def _get_bundle_dict(self, ref: PayloadRef) -> dict[str, np.ndarray]:
        remote_ref = self._import_ref(ref.payload)
        result = _retry_transfer(
            lambda: self._transfer.get(remote_ref, type="dict"),
            replica_num=self._replica_num,
            total_seconds=self._config.retry_total_seconds,
        )
        try:
            # Copy before release_result() frees Mooncake transfer buffers.
            copied: dict[str, np.ndarray] = {}
            for field, value in result.items():
                arr = value.detach().cpu().numpy() if torch.is_tensor(value) else value
                copied[field] = np.array(arr, copy=True)
            return copied
        finally:
            self._release_result(result)

    def put(self, array: np.ndarray, *, key: str = "", session_id: str = "", request_id: str = "") -> PayloadRef:
        return self.put_payload(array, kind="routed_experts", key=key, session_id=session_id, request_id=request_id)

    def put_payload(
        self,
        array: np.ndarray,
        *,
        kind: PayloadKind = "mm_pixel",
        key: str = "",
        session_id: str = "",
        request_id: str = "",
    ) -> PayloadRef:
        field_name = "routed_experts" if kind == "routed_experts" else "array"
        contiguous = np.ascontiguousarray(array)
        shape = tuple(int(dim) for dim in contiguous.shape)
        try:
            tensor_payload = torch.from_numpy(contiguous).unsqueeze(0)
        except TypeError:
            if kind != "routed_experts":
                return self.put_bundle(
                    {field_name: contiguous},
                    kind=kind,
                    key=key,
                    session_id=session_id,
                    request_id=request_id,
                )
            exported = self._put_bundle_dict({field_name: contiguous}, use_schemas=True)
        else:
            exported = self._put_bundle_dict({field_name: tensor_payload}, use_schemas=False)
        return PayloadRef(
            backend="mooncake",
            kind=kind,
            payload=exported,
            nbytes=int(contiguous.nbytes),
            dtype=str(contiguous.dtype),
            shape=shape,
            fields=(field_name,),
            key=key,
            session_id=session_id,
            request_id=request_id,
            run_id=self._config.run_id or "",
            lease_key=canonical_lease_key(f"mooncake:{kind}", exported),
        )

    def put_bundle(
        self,
        bundle: dict[str, np.ndarray],
        *,
        kind: PayloadKind = "trajectory",
        key: str = "",
        session_id: str = "",
        request_id: str = "",
        teacher_kind: Literal["sampled", "topk"] | None = None,
    ) -> PayloadRef:
        if not bundle:
            raise ValueError("Cannot persist an empty bundle to Mooncake store")
        packed = _pack_ndarray_bundle(bundle)
        tensor_blob = torch.from_numpy(packed).unsqueeze(0)
        exported = self._put_bundle_dict({"bundle": tensor_blob}, use_schemas=False)
        return PayloadRef(
            backend="mooncake",
            kind=kind,
            payload=exported,
            nbytes=int(packed.nbytes),
            fields=tuple(bundle.keys()),
            teacher_kind=teacher_kind,
            key=key,
            session_id=session_id,
            request_id=request_id,
            run_id=self._config.run_id or "",
            lease_key=canonical_lease_key(f"mooncake:{kind}", exported),
        )

    def get(self, ref: Any) -> np.ndarray:
        if not isinstance(ref, PayloadRef) or ref.backend != "mooncake":
            raise TypeError(f"Expected mooncake PayloadRef, got {type(ref)!r}")
        bundle = self._get_bundle_dict(ref)
        if "bundle" in bundle and ref.fields != ("bundle",):
            bundle = _unpack_ndarray_bundle(bundle["bundle"])
        if "routed_experts" in bundle:
            arr = bundle["routed_experts"]
        elif "array" in bundle:
            arr = bundle["array"]
        elif len(bundle) == 1:
            arr = next(iter(bundle.values()))
        else:
            raise KeyError(f"Unexpected bundle keys for single-array get(): {list(bundle.keys())}")
        if ref.shape is not None and arr.shape == (1, *ref.shape):
            return arr[0]
        return arr

    def get_bundle(self, ref: Any) -> dict[str, np.ndarray]:
        if not isinstance(ref, PayloadRef) or ref.backend != "mooncake":
            raise TypeError(f"Expected mooncake PayloadRef, got {type(ref)!r}")
        raw_dict = self._get_bundle_dict(ref)
        if "bundle" in raw_dict and ref.fields != ("bundle",):
            return _unpack_ndarray_bundle(raw_dict["bundle"])
        return raw_dict

    def release(self, ref: Any) -> None:
        if not isinstance(ref, PayloadRef) or ref.backend != "mooncake":
            raise TypeError(f"Expected mooncake PayloadRef, got {type(ref)!r}")
        self._transfer.cleanup_dataproto(self._import_ref(ref.payload))

    def sweep(self) -> int:
        prefix = self._config.run_key_prefix()
        removed = self._store.remove_by_regex(f"^{re.escape(prefix)}/", True)
        if removed < 0:
            raise RuntimeError(f"Mooncake remove_by_regex failed: {removed}")
        return int(removed)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        close_fn = getattr(self._store, "close", None)
        if callable(close_fn):
            close_fn()


def create_payload_store(
    config: PayloadStoreConfig | None = None,
    *,
    contribute_segment: bool = True,
    zero_local_buffer: bool = False,
) -> PayloadStore:
    """Create a ``PayloadStore`` instance from ``config``."""
    resolved = config or PayloadStoreConfig()
    if resolved.backend == "mooncake":
        return MooncakePayloadStore(
            resolved.mooncake,
            contribute_segment=contribute_segment,
            zero_local_buffer=zero_local_buffer,
        )
    if resolved.backend == "ray":
        return RayPayloadStore(run_id=resolved.resolved_run_id())
    raise ValueError(f"Unsupported payload_store backend: {resolved.backend!r}")


def _resolve_read_store(ref: PayloadRef, store: PayloadStore | None) -> PayloadStore:
    if store is not None:
        return store
    if ref.backend == "ray":
        return RayPayloadStore(run_id=ref.run_id)
    from .lease import get_configured_store_config, get_local_lease_manager, get_shared_payload_store

    cfg = get_configured_store_config(run_id=ref.run_id or None)
    if cfg is not None and cfg.backend == "mooncake":
        return get_shared_payload_store(cfg, contribute_segment=False, zero_local_buffer=True)
    deleter = getattr(get_local_lease_manager(), "_deleter", None)
    fallback_store = getattr(deleter, "__self__", None)
    if fallback_store is not None:
        return fallback_store
    raise RuntimeError("Hydrating a Mooncake PayloadRef requires an active Mooncake store config")


def externalize_rollout_state_trajectory(
    state: RolloutState,
    store: PayloadStore,
    *,
    owner_id: str | None = None,
    inplace: bool = True,
) -> RolloutState:
    """Offload heavy trajectory fields of ``state`` into ``store``."""
    if state.trajectory_ref is not None:
        return state

    bundle: dict[str, np.ndarray] = {}
    for field_name in _INT_SEQ_FIELDS:
        value = getattr(state, field_name)
        if value is not None:
            bundle[field_name] = np.asarray(value, dtype=np.int64)
    if state.logprobs is not None:
        bundle["logprobs"] = np.asarray(state.logprobs, dtype=np.float64)
    if state.position_ids is not None:
        bundle["position_ids"] = np.ascontiguousarray(state.position_ids)

    teacher_kind = None
    if state.teacher_targets is not None:
        teacher_kind = state.teacher_targets.kind
        bundle["teacher_tokens"] = np.asarray(state.teacher_targets.tokens, dtype=np.int64)
        bundle["teacher_logprobs"] = np.asarray(state.teacher_targets.logprobs, dtype=np.float64)

    mm_fields_present: list[str] = []
    if state.mm_info is not None:
        for mm_key in _MM_BUNDLE_ARRAY_FIELDS:
            mm_val = state.mm_info.get(mm_key)
            if mm_val is not None:
                bundle[f"mm_{mm_key}"] = np.ascontiguousarray(np.asarray(mm_val))
                mm_fields_present.append(mm_key)

    train_prompt_ids = state.extra_fields.get("train_prompt_ids") if state.extra_fields else None
    if train_prompt_ids is not None:
        bundle["extra_train_prompt_ids"] = np.asarray(train_prompt_ids, dtype=np.int64)

    if not bundle:
        return state

    min_step = state.min_response_model_step
    if min_step is None and state.response_model_steps:
        min_step = min(state.response_model_steps)

    response_supervision_mask = state.response_supervision_mask
    if state.labels is not None and state.train_meta is not None:
        response_len = state.train_meta.response_length
        start = len(state.labels) - response_len
        if start >= 0:
            response_supervision_mask = [
                (start + idx >= 1) and (state.labels[start + idx] != -100) for idx in range(response_len)
            ]

    key_suffix = str(state.rollout_id) if state.rollout_id is not None else uuid4().hex
    session_id = str(state.session_id) if state.session_id is not None else ""
    ref = store.put_bundle(
        bundle,
        kind="trajectory",
        key=f"trajectory:{key_suffix}",
        session_id=session_id,
        teacher_kind=teacher_kind,
    )
    from .lease import retain_payload_lease

    lease_owner = owner_id or state.trajectory_lease_owner or f"traj:{uuid4().hex}"
    retain_payload_lease([ref], owner_id=lease_owner)

    target = state if inplace else state.model_copy(deep=False)
    for field_name in _INT_SEQ_FIELDS:
        setattr(target, field_name, None)
    target.logprobs = None
    target.position_ids = None
    target.teacher_targets = None
    if target.mm_info is not None and mm_fields_present:
        mm_copy = dict(target.mm_info)
        for mm_key in mm_fields_present:
            mm_copy.pop(mm_key, None)
        target.mm_info = cast(Any, mm_copy)
    if train_prompt_ids is not None:
        extra_copy = dict(target.extra_fields)
        extra_copy.pop("train_prompt_ids", None)
        target.extra_fields = extra_copy
    target.min_response_model_step = min_step
    target.response_supervision_mask = response_supervision_mask
    target.trajectory_ref = ref
    target.trajectory_lease_owner = lease_owner
    return target


def hydrate_rollout_state_trajectory(
    state: RolloutState,
    store: PayloadStore | None = None,
    *,
    inplace: bool = False,
) -> RolloutState:
    """Restore offloaded trajectory fields from ``state.trajectory_ref``."""
    ref = state.trajectory_ref
    if ref is None:
        return state

    resolved_store = _resolve_read_store(ref, store)
    bundle = resolved_store.get_bundle(ref)
    target = state if inplace else state.model_copy(deep=False)

    for field_name in _INT_SEQ_FIELDS:
        if field_name in bundle and getattr(target, field_name) is None:
            setattr(target, field_name, bundle[field_name].tolist())
    if "logprobs" in bundle and target.logprobs is None:
        target.logprobs = bundle["logprobs"].tolist()
    if "position_ids" in bundle and target.position_ids is None:
        target.position_ids = bundle["position_ids"]

    if "teacher_tokens" in bundle and "teacher_logprobs" in bundle and target.teacher_targets is None:
        from xtuner.v1.data_proto.rl_data import TeacherTargets

        kind = ref.teacher_kind or ("topk" if bundle["teacher_tokens"].ndim == 2 else "sampled")
        target.teacher_targets = TeacherTargets(
            kind=kind,
            tokens=bundle["teacher_tokens"].tolist(),
            logprobs=bundle["teacher_logprobs"].tolist(),
        )

    mm_restored: dict[str, Any] = dict(target.mm_info) if target.mm_info is not None else {}
    has_mm_restored = False
    for mm_key in _MM_BUNDLE_ARRAY_FIELDS:
        bundle_key = f"mm_{mm_key}"
        if bundle_key in bundle and mm_key not in mm_restored:
            mm_restored[mm_key] = bundle[bundle_key]
            has_mm_restored = True
    if has_mm_restored:
        target.mm_info = cast(Any, mm_restored)
    if "extra_train_prompt_ids" in bundle and "train_prompt_ids" not in target.extra_fields:
        extra_copy = dict(target.extra_fields)
        extra_copy["train_prompt_ids"] = bundle["extra_train_prompt_ids"].tolist()
        target.extra_fields = extra_copy

    if target.deferred_response_mask is not None and target.labels is not None:
        mask = target.deferred_response_mask
        labels = list(target.labels)
        start = len(labels) - len(mask)
        if start >= 0:
            for index, keep in enumerate(mask):
                if not keep:
                    labels[start + index] = -100
        target.labels = labels
        if inplace:
            target.deferred_response_mask = None
            target.response_supervision_mask = None

    return target
