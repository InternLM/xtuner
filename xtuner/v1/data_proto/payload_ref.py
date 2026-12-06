from __future__ import annotations

import base64
import json
from typing import Any, Literal, TypeAlias

import ray
from pydantic import BaseModel, ConfigDict, field_serializer, model_validator


def canonical_lease_key(backend: str, payload: Any) -> str:
    """Build a deterministic identifier for lease reference counting."""
    if isinstance(payload, ray.ObjectRef):
        return f"{backend}:{payload.hex()}"
    try:
        serialized = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    except TypeError:
        serialized = repr(payload)
    return f"{backend}:{serialized}"


def encode_ray_object_ref(ref: ray.ObjectRef) -> str:
    """Serialize a Ray ObjectRef into a base64 string."""
    return base64.b64encode(ray.cloudpickle.dumps(ref)).decode("ascii")


def decode_ray_object_ref(payload: str) -> ray.ObjectRef:
    """Deserialize a Ray ObjectRef from a base64 string."""
    return ray.cloudpickle.loads(base64.b64decode(payload))


def _decode_ray_ref(backend: str, payload: Any) -> ray.ObjectRef:
    if backend != "ray":
        raise TypeError(f"Expected ray reference, got backend={backend!r}")
    if isinstance(payload, ray.ObjectRef):
        return payload
    return decode_ray_object_ref(payload)


PayloadKind: TypeAlias = Literal["routed_experts", "mm_pixel", "trajectory"]


class PayloadRef(BaseModel):
    """Serializable reference to an externalized rollout/multimodal payload."""

    model_config = ConfigDict(extra="forbid", frozen=True, arbitrary_types_allowed=True)

    backend: Literal["ray", "mooncake"]
    kind: PayloadKind = "routed_experts"
    payload: Any
    nbytes: int = 0
    dtype: str | None = None
    shape: tuple[int, ...] | None = None
    fields: tuple[str, ...] = ()
    teacher_kind: Literal["sampled", "topk"] | None = None
    key: str = ""
    session_id: str = ""
    request_id: str = ""
    run_id: str = ""
    lease_key: str = ""

    @field_serializer("payload", when_used="json")
    def _serialize_payload_json(self, value: Any) -> Any:
        if isinstance(value, ray.ObjectRef):
            return encode_ray_object_ref(value)
        return value

    @model_validator(mode="after")
    def _validate_kind_metadata(self) -> PayloadRef:
        if self.kind == "routed_experts" and (self.dtype is None or self.shape is None):
            raise ValueError("PayloadRef with kind='routed_experts' requires dtype and shape")
        return self

    def resolved_lease_key(self) -> str:
        """Return a stable lease key even when constructed without one."""
        return self.lease_key or canonical_lease_key(f"{self.backend}:{self.kind}", self.payload)

    def to_ray_object_ref(self) -> ray.ObjectRef:
        """Decode a Ray-backed reference into a ``ray.ObjectRef``."""
        return _decode_ray_ref(self.backend, self.payload)


def iter_external_refs(
    value: Any,
    *,
    kinds: tuple[PayloadKind, ...] | None = None,
) -> list[PayloadRef]:
    """Collect ``PayloadRef`` instances from nested containers."""
    refs: list[PayloadRef] = []

    def _collect(item: Any) -> None:
        if isinstance(item, PayloadRef):
            if kinds is None or item.kind in kinds:
                refs.append(item)
        elif isinstance(item, (list, tuple, set)):
            for elem in item:
                _collect(elem)
        elif isinstance(item, dict):
            for elem in item.values():
                _collect(elem)
        elif isinstance(item, BaseModel):
            for field_name in type(item).model_fields:
                _collect(getattr(item, field_name))

    _collect(value)
    return refs


def contains_external_ref(
    value: Any,
    *,
    kinds: tuple[PayloadKind, ...] | None = None,
) -> bool:
    """Return whether ``value`` contains any matching external payload
    reference."""
    return bool(iter_external_refs(value, kinds=kinds))


def iter_routed_experts_refs(value: Any) -> list[PayloadRef]:
    """Collect routed-experts ``PayloadRef`` instances from nested
    containers."""
    return iter_external_refs(value, kinds=("routed_experts",))


def contains_routed_experts_ref(value: Any) -> bool:
    """Return whether ``value`` contains at least one routed-experts
    ``PayloadRef``."""
    return contains_external_ref(value, kinds=("routed_experts",))
