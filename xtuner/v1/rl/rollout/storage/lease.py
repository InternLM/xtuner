from __future__ import annotations

import threading
import time
from collections.abc import Callable, Iterable
from typing import Any

import ray

from xtuner.v1.data_proto.payload_ref import PayloadRef, iter_external_refs
from xtuner.v1.utils import get_logger

from .payload_store import (
    PayloadStore,
    PayloadStoreConfig,
    create_payload_store,
    parse_byte_size,
)


_LEASE_MANAGER_NAME = "payload_lease_manager"
_LEASE_MANAGER_NAMESPACE = "xtuner_rollout"
_actor_handle_cache: Any = None
_local_fallback_manager: "LocalPayloadLeaseManager | None" = None
_local_lock = threading.Lock()
_shared_stores: dict[tuple[str, bool, bool], PayloadStore] = {}
_shared_store_lock = threading.Lock()


def get_shared_payload_store(
    config: PayloadStoreConfig | None = None,
    *,
    contribute_segment: bool = True,
    zero_local_buffer: bool = False,
) -> PayloadStore:
    """Return a process-wide cached store client for driver/worker reuse."""
    resolved = config or get_configured_store_config() or PayloadStoreConfig()
    cache_key = (resolved.model_dump_json(), contribute_segment, zero_local_buffer)
    with _shared_store_lock:
        store = _shared_stores.get(cache_key)
        if store is None:
            store = create_payload_store(
                resolved,
                contribute_segment=contribute_segment,
                zero_local_buffer=zero_local_buffer,
            )
            _shared_stores[cache_key] = store
        return store


def close_shared_payload_stores() -> None:
    """Close and evict all cached shared store clients in this process."""
    with _shared_store_lock:
        stores = list(_shared_stores.values())
        _shared_stores.clear()
    for store in stores:
        try:
            store.close()
        except Exception as exc:
            get_logger().warning(f"Failed to close shared payload store: {exc}")


class LocalPayloadLeaseManager:
    """In-process reference-counted lease table for external payload refs.

    Each owner (e.g. ``trace:{session_id}`` or ``state:{uuid}``) can idempotently
    retain and release references. A stored payload is deleted only when its last
    active owner releases it.
    """

    def __init__(
        self,
        store_config: PayloadStoreConfig | None = None,
        *,
        deleter: Callable[[PayloadRef], None] | None = None,
    ) -> None:
        self._lock = threading.RLock()
        self._owners_by_key: dict[str, set[str]] = {}
        self._keys_by_owner: dict[str, set[str]] = {}
        self._refs_by_key: dict[str, PayloadRef] = {}
        self._store_config = store_config
        self._deleter = deleter
        self._store: PayloadStore | None = None

    def configure(
        self,
        store_config: PayloadStoreConfig | None = None,
        *,
        deleter: Callable[[PayloadRef], None] | None = None,
    ) -> None:
        with self._lock:
            if store_config is not None:
                self._store_config = store_config
            if deleter is not None:
                self._deleter = deleter

    def _get_deleter(self) -> Callable[[PayloadRef], None] | None:
        if self._deleter is not None:
            return self._deleter
        if self._store is None and self._store_config is not None and self._store_config.backend == "mooncake":
            # cleanup_dataproto() reads each object manifest before removing keys, so the
            # lease deleter needs a small non-zero local transfer buffer.
            capped_bytes = min(parse_byte_size(self._store_config.mooncake.local_buffer_size), 64 * 1024 * 1024)
            if capped_bytes <= 0:
                capped_bytes = 64 * 1024 * 1024
            deleter_config = self._store_config.model_copy(
                update={
                    "mooncake": self._store_config.mooncake.model_copy(update={"local_buffer_size": int(capped_bytes)})
                }
            )
            self._store = create_payload_store(
                deleter_config,
                contribute_segment=False,
                zero_local_buffer=False,
            )
        if self._store is not None:
            return self._store.release
        return None

    def retain(self, refs: Iterable[PayloadRef], owner_id: str) -> int:
        """Idempotently attach ``owner_id`` to each external payload ref."""
        if not owner_id:
            raise ValueError("owner_id must be non-empty")
        with self._lock:
            added = 0
            owner_keys = self._keys_by_owner.setdefault(owner_id, set())
            for ref in refs:
                key = ref.resolved_lease_key()
                owners = self._owners_by_key.setdefault(key, set())
                self._refs_by_key.setdefault(key, ref)
                if owner_id not in owners:
                    owners.add(owner_id)
                    owner_keys.add(key)
                    added += 1
            return added

    def has_deleter(self) -> bool:
        with self._lock:
            return self._get_deleter() is not None

    def get_store_config(self) -> PayloadStoreConfig | None:
        with self._lock:
            return self._store_config

    def _delete_expired(self, expired: list[PayloadRef]) -> bool:
        if not expired:
            return True
        deleter = self._get_deleter()
        if deleter is None:
            return False
        for ref in expired:
            try:
                deleter(ref)
            except Exception as exc:
                get_logger().warning(f"Failed to delete released payload {ref.resolved_lease_key()}: {exc}")
        return True

    def release(
        self,
        refs: Iterable[PayloadRef],
        owner_id: str,
        *,
        delete: bool = True,
    ) -> list[PayloadRef]:
        """Release ``owner_id`` from ``refs``; returns refs whose count hit 0."""
        if not owner_id:
            return []
        expired: list[PayloadRef] = []
        with self._lock:
            owner_keys = self._keys_by_owner.get(owner_id)
            for ref in refs:
                key = ref.resolved_lease_key()
                owners = self._owners_by_key.get(key)
                if owners is None or owner_id not in owners:
                    continue
                owners.discard(owner_id)
                if owner_keys is not None:
                    owner_keys.discard(key)
                if not owners:
                    self._owners_by_key.pop(key, None)
                    tracked_ref = self._refs_by_key.pop(key, ref)
                    expired.append(tracked_ref)
            if owner_keys is not None and not owner_keys:
                self._keys_by_owner.pop(owner_id, None)
        if delete:
            self._delete_expired(expired)
        return expired

    def release_owner(self, owner_id: str, *, delete: bool = True) -> list[PayloadRef]:
        """Release every ref currently retained by ``owner_id``."""
        if not owner_id:
            return []
        expired: list[PayloadRef] = []
        with self._lock:
            owner_keys = self._keys_by_owner.pop(owner_id, None)
            if not owner_keys:
                return []
            for key in owner_keys:
                owners = self._owners_by_key.get(key)
                if owners is None:
                    continue
                owners.discard(owner_id)
                if not owners:
                    self._owners_by_key.pop(key, None)
                    tracked_ref = self._refs_by_key.pop(key, None)
                    if tracked_ref is not None:
                        expired.append(tracked_ref)
        if delete:
            self._delete_expired(expired)
        return expired

    def active_count(self) -> int:
        with self._lock:
            return len(self._owners_by_key)

    def owners_for(self, ref_or_key: PayloadRef | str) -> set[str]:
        key = ref_or_key.resolved_lease_key() if hasattr(ref_or_key, "resolved_lease_key") else ref_or_key
        with self._lock:
            return set(self._owners_by_key.get(key, set()))

    def clear(self, *, delete: bool = False) -> list[PayloadRef]:
        with self._lock:
            remaining = list(self._refs_by_key.values())
            self._owners_by_key.clear()
            self._keys_by_owner.clear()
            self._refs_by_key.clear()
        if delete:
            self._delete_expired(remaining)
        return remaining

    def close(self) -> None:
        with self._lock:
            if self._store is not None:
                self._store.close()
                self._store = None

    def reset(self) -> None:
        with self._lock:
            self._owners_by_key.clear()
            self._keys_by_owner.clear()
            self._refs_by_key.clear()
            self._store_config = None
            self._deleter = None
            if self._store is not None:
                self._store.close()
                self._store = None


@ray.remote(num_cpus=0)
class PayloadLeaseManagerActor:
    """Named Ray actor hosting ``LocalPayloadLeaseManager`` across workers."""

    def __init__(self, store_config: PayloadStoreConfig | None = None) -> None:
        self._manager = LocalPayloadLeaseManager(store_config=store_config)

    def configure(self, store_config: PayloadStoreConfig) -> None:
        self._manager.configure(store_config)

    def get_store_config(self) -> PayloadStoreConfig | None:
        return self._manager.get_store_config()

    def retain(self, refs: list[PayloadRef], owner_id: str) -> int:
        return self._manager.retain(refs, owner_id)

    def release(self, refs: list[PayloadRef], owner_id: str) -> list[PayloadRef]:
        return self._manager.release(refs, owner_id, delete=True)

    def release_with_status(self, refs: list[PayloadRef], owner_id: str) -> tuple[list[PayloadRef], bool]:
        has_deleter = self._manager.has_deleter()
        expired = self._manager.release(refs, owner_id, delete=has_deleter)
        return expired, has_deleter

    def release_owner(self, owner_id: str) -> list[PayloadRef]:
        return self._manager.release_owner(owner_id, delete=True)

    def active_count(self) -> int:
        return self._manager.active_count()

    def owners_for(self, lease_key: str) -> set[str]:
        return self._manager.owners_for(lease_key)

    def reset(self) -> None:
        self._manager.clear(delete=False)
        self._manager.close()


def get_local_lease_manager() -> LocalPayloadLeaseManager:
    global _local_fallback_manager
    with _local_lock:
        if _local_fallback_manager is None:
            _local_fallback_manager = LocalPayloadLeaseManager()
        return _local_fallback_manager


def get_lease_manager() -> Any:
    """Get or create the singleton ``PayloadLeaseManagerActor``."""
    global _actor_handle_cache
    if _actor_handle_cache is not None:
        return _actor_handle_cache

    try:
        _actor_handle_cache = ray.get_actor(_LEASE_MANAGER_NAME, namespace=_LEASE_MANAGER_NAMESPACE)
        return _actor_handle_cache
    except ValueError:
        pass

    for attempt in range(10):
        try:
            _actor_handle_cache = PayloadLeaseManagerActor.options(
                name=_LEASE_MANAGER_NAME,
                namespace=_LEASE_MANAGER_NAMESPACE,
            ).remote()
            return _actor_handle_cache
        except ValueError:
            try:
                _actor_handle_cache = ray.get_actor(_LEASE_MANAGER_NAME, namespace=_LEASE_MANAGER_NAMESPACE)
                return _actor_handle_cache
            except ValueError:
                time.sleep(0.2 * (attempt + 1))

    raise RuntimeError(
        f"Failed to acquire named actor {_LEASE_MANAGER_NAME!r} in namespace {_LEASE_MANAGER_NAMESPACE!r}"
    )


def get_existing_lease_manager() -> Any | None:
    """Return the existing lease manager actor without creating one."""
    global _actor_handle_cache
    if not ray.is_initialized():
        _actor_handle_cache = None
        return None
    if _actor_handle_cache is not None:
        return _actor_handle_cache
    try:
        _actor_handle_cache = ray.get_actor(_LEASE_MANAGER_NAME, namespace=_LEASE_MANAGER_NAMESPACE)
    except ValueError:
        return None
    return _actor_handle_cache


def configure_lease_manager(store_config: PayloadStoreConfig) -> None:
    """Ensure the active lease manager knows how to delete expired objects."""
    get_local_lease_manager().configure(store_config)
    if store_config.backend != "mooncake":
        return
    if ray.is_initialized():
        manager = get_lease_manager()
        ray.get(manager.configure.remote(store_config))


def get_configured_store_config() -> PayloadStoreConfig | None:
    """Return the configured external store config if any."""
    local_cfg = get_local_lease_manager().get_store_config()
    if local_cfg is not None:
        return local_cfg
    if ray.is_initialized():
        manager = get_existing_lease_manager()
        if manager is not None:
            return ray.get(manager.get_store_config.remote())
    return None


def _release_locally(
    refs: list[PayloadRef],
    owner_id: str,
    store: PayloadStore | None,
) -> list[PayloadRef]:
    expired = get_local_lease_manager().release(refs, owner_id, delete=store is None)
    if store is not None:
        for ref in expired:
            store.release(ref)
    return expired


def retain_payload_lease(value: Any, *, owner_id: str) -> int:
    """Retain ``owner_id`` on any external payload refs inside ``value``."""
    refs = iter_external_refs(value)
    if not refs:
        return 0
    if ray.is_initialized():
        return int(ray.get(get_lease_manager().retain.remote(refs, owner_id)))
    return get_local_lease_manager().retain(refs, owner_id)


async def async_retain_payload_lease(value: Any, *, owner_id: str) -> int:
    """Async variant of :func:`retain_payload_lease`."""
    refs = iter_external_refs(value)
    if not refs:
        return 0
    if ray.is_initialized():
        return int(await get_lease_manager().retain.remote(refs, owner_id))
    return get_local_lease_manager().retain(refs, owner_id)


def release_payload_lease(
    value: Any,
    *,
    owner_id: str,
    store: PayloadStore | None = None,
) -> list[PayloadRef]:
    """Release ``owner_id`` from external payload refs in ``value``."""
    refs = iter_external_refs(value)
    if not refs:
        return []
    if ray.is_initialized():
        manager = get_existing_lease_manager()
        if manager is not None:
            expired, deleted = ray.get(manager.release_with_status.remote(refs, owner_id))
            if not deleted and store is not None:
                for ref in expired:
                    store.release(ref)
            return list(expired)
    return _release_locally(refs, owner_id, store)


async def async_release_payload_lease(
    value: Any,
    *,
    owner_id: str,
    store: PayloadStore | None = None,
) -> list[PayloadRef]:
    """Async variant of :func:`release_payload_lease`."""
    refs = iter_external_refs(value)
    if not refs:
        return []
    if ray.is_initialized():
        manager = get_existing_lease_manager()
        if manager is not None:
            expired, deleted = await manager.release_with_status.remote(refs, owner_id)
            if not deleted and store is not None:
                for ref in expired:
                    store.release(ref)
            return list(expired)
    return _release_locally(refs, owner_id, store)


def release_payload_owner(owner_id: str | None) -> list[PayloadRef]:
    """Release all external refs held by ``owner_id``."""
    if not owner_id:
        return []
    if ray.is_initialized():
        manager = get_existing_lease_manager()
        if manager is not None:
            return list(ray.get(manager.release_owner.remote(owner_id)))
    return get_local_lease_manager().release_owner(owner_id, delete=True)
