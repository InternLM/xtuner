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
    RayPayloadStore,
    create_payload_store,
    parse_byte_size,
)


_LEASE_MANAGER_NAME = "payload_lease_manager"
_LEASE_MANAGER_NAMESPACE = "xtuner_rollout"
_actor_handles_by_name: dict[str, Any] = {}
_active_run_id: str = ""
_owner_run_ids: dict[str, set[str]] = {}
_local_fallback_manager: LocalPayloadLeaseManager | None = None
_local_lock = threading.Lock()
_shared_stores: dict[tuple[str, bool, bool], PayloadStore] = {}
_shared_store_lock = threading.Lock()


def _store_config_identity(cfg: PayloadStoreConfig) -> tuple[Any, ...]:
    if cfg.backend != "mooncake":
        return (cfg.backend, cfg.resolved_run_id())
    mc = cfg.mooncake
    return (
        cfg.backend,
        mc.master_server_address,
        mc.metadata_server,
        mc.protocol,
        mc.key_prefix,
        mc.run_id,
    )


def _lease_manager_actor_name(run_id: str | None = None) -> str:
    resolved_run_id = (_active_run_id if run_id is None else run_id).strip()
    if resolved_run_id:
        return f"{_LEASE_MANAGER_NAME}_{resolved_run_id}"
    return _LEASE_MANAGER_NAME


def _record_owner_run_id(owner_id: str, run_id: str) -> None:
    if not owner_id:
        return
    with _local_lock:
        _owner_run_ids.setdefault(owner_id, set()).add(run_id)


def _consume_owner_run_ids(owner_id: str) -> list[str]:
    with _local_lock:
        recorded = _owner_run_ids.pop(owner_id, None)
    if not recorded:
        return []
    return sorted(recorded)


def _group_refs_by_run_id(refs: list[PayloadRef]) -> dict[str, list[PayloadRef]]:
    grouped: dict[str, list[PayloadRef]] = {}
    for ref in refs:
        rid = (ref.run_id or _active_run_id or "").strip()
        grouped.setdefault(rid, []).append(ref)
    return grouped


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

    Each owner (e.g. ``trace:{session_id}`` or ``state:{uuid}``) can idempotently retain and release references. A
    stored payload is deleted only when its last active owner releases it.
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
        self._pending_deletes: dict[str, PayloadRef] = {}
        self._deleting_keys: set[str] = set()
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
                if self._store_config is not None and _store_config_identity(
                    self._store_config
                ) != _store_config_identity(store_config):
                    if self._owners_by_key or self._pending_deletes or self._deleting_keys:
                        raise RuntimeError(
                            "Cannot reconfigure an active PayloadLeaseManager with a different store endpoint "
                            "while leases or pending deletes remain tracked. Use distinct run_id values to "
                            "isolate concurrent runs."
                        )
                    if self._store is not None:
                        self._store.close()
                        self._store = None
                self._store_config = store_config
            if deleter is not None:
                self._deleter = deleter

    def _get_deleter_for_ref(self, ref: PayloadRef) -> Callable[[PayloadRef], None] | None:
        if self._deleter is not None:
            return self._deleter
        if ref.backend == "ray":
            if ray.is_initialized():
                return RayPayloadStore(run_id=ref.run_id).release
            return None
        if ref.backend == "mooncake":
            if self._store is None and self._store_config is not None and self._store_config.backend == "mooncake":
                # cleanup_dataproto() reads each object manifest before removing keys, so the
                # lease deleter needs a small non-zero local transfer buffer.
                capped_bytes = min(parse_byte_size(self._store_config.mooncake.local_buffer_size), 64 * 1024 * 1024)
                if capped_bytes <= 0:
                    capped_bytes = 64 * 1024 * 1024
                deleter_config = self._store_config.model_copy(
                    update={
                        "mooncake": self._store_config.mooncake.model_copy(
                            update={"local_buffer_size": int(capped_bytes)}
                        )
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
            ref_list = list(refs)
            for ref in ref_list:
                key = ref.resolved_lease_key()
                if key in self._deleting_keys:
                    raise RuntimeError(f"Cannot retain payload {key!r} while deletion is in progress")
            added = 0
            owner_keys = self._keys_by_owner.setdefault(owner_id, set())
            for ref in ref_list:
                key = ref.resolved_lease_key()
                self._pending_deletes.pop(key, None)
                owners = self._owners_by_key.setdefault(key, set())
                self._refs_by_key.setdefault(key, ref)
                if owner_id not in owners:
                    owners.add(owner_id)
                    owner_keys.add(key)
                    added += 1
            return added

    def has_deleter(self) -> bool:
        with self._lock:
            if self._deleter is not None:
                return True
            if self._store_config is not None and self._store_config.backend == "mooncake":
                return True
            return ray.is_initialized() and (self._store_config is None or self._store_config.backend == "ray")

    def get_store_config(self) -> PayloadStoreConfig | None:
        with self._lock:
            return self._store_config

    def _delete_refs(self, expired: list[PayloadRef]) -> tuple[list[PayloadRef], bool]:
        with self._lock:
            candidates: dict[str, PayloadRef] = dict(self._pending_deletes)
            for ref in expired:
                key = ref.resolved_lease_key()
                if key not in self._owners_by_key:
                    candidates[key] = ref
            claimed: list[tuple[str, PayloadRef, Callable[[PayloadRef], None] | None]] = []
            for key, ref in candidates.items():
                if key in self._owners_by_key:
                    self._pending_deletes.pop(key, None)
                    continue
                if key in self._deleting_keys:
                    continue
                deleter = self._get_deleter_for_ref(ref)
                if deleter is None:
                    self._pending_deletes[key] = ref
                    claimed.append((key, ref, None))
                else:
                    self._deleting_keys.add(key)
                    claimed.append((key, ref, deleter))
        if not claimed:
            return [], True

        undeleted: list[PayloadRef] = []
        for key, ref, deleter in claimed:
            if deleter is None:
                undeleted.append(ref)
                continue
            try:
                deleter(ref)
            except Exception as exc:
                get_logger().warning(f"Failed to delete released payload {key}: {exc}")
                with self._lock:
                    self._deleting_keys.discard(key)
                    if key not in self._owners_by_key:
                        self._pending_deletes[key] = ref
                undeleted.append(ref)
            else:
                with self._lock:
                    self._deleting_keys.discard(key)
                    self._pending_deletes.pop(key, None)
        return undeleted, len(undeleted) == 0

    def flush_pending_deletes(self) -> tuple[list[PayloadRef], bool]:
        """Retry deleting any previously failed or deferred expired payload
        refs."""
        return self._delete_refs([])

    def pending_delete_count(self) -> int:
        with self._lock:
            return len(self._pending_deletes)

    def ack_deleted(self, lease_keys: Iterable[str]) -> None:
        with self._lock:
            for key in lease_keys:
                self._pending_deletes.pop(key, None)

    def _pop_released_refs(self, refs: Iterable[PayloadRef], owner_id: str) -> list[PayloadRef]:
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
        return expired

    def release(
        self,
        refs: Iterable[PayloadRef],
        owner_id: str,
        *,
        delete: bool = True,
    ) -> list[PayloadRef]:
        """Release ``owner_id`` from ``refs``; returns refs whose count hit
        0."""
        expired = self._pop_released_refs(refs, owner_id)
        if delete:
            self._delete_refs(expired)
        return expired

    def release_and_report(
        self,
        refs: Iterable[PayloadRef],
        owner_id: str,
    ) -> tuple[list[PayloadRef], list[PayloadRef], bool]:
        """Release ``owner_id`` from ``refs`` and report undeleted expired
        refs."""
        expired = self._pop_released_refs(refs, owner_id)
        undeleted, all_deleted = self._delete_refs(expired)
        return expired, undeleted, all_deleted

    def release_owner(self, owner_id: str, *, delete: bool = True) -> list[PayloadRef]:
        """Release every ref currently retained by ``owner_id``."""
        if not owner_id:
            return []
        expired: list[PayloadRef] = []
        with self._lock:
            owner_keys = self._keys_by_owner.pop(owner_id, None)
            if not owner_keys:
                if delete and self._pending_deletes:
                    self._delete_refs([])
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
            self._delete_refs(expired)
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
            if not delete:
                self._pending_deletes.clear()
        if delete:
            self._delete_refs(remaining)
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
            self._pending_deletes.clear()
            self._deleting_keys.clear()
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
        self._manager.flush_pending_deletes()

    def get_store_config(self) -> PayloadStoreConfig | None:
        return self._manager.get_store_config()

    def retain(self, refs: list[PayloadRef], owner_id: str) -> int:
        return self._manager.retain(refs, owner_id)

    def release(self, refs: list[PayloadRef], owner_id: str) -> list[PayloadRef]:
        return self._manager.release(refs, owner_id, delete=True)

    def release_with_status(self, refs: list[PayloadRef], owner_id: str) -> tuple[list[PayloadRef], bool]:
        expired, _undeleted, all_deleted = self._manager.release_and_report(refs, owner_id)
        return expired, all_deleted

    def release_and_report(
        self,
        refs: list[PayloadRef],
        owner_id: str,
    ) -> tuple[list[PayloadRef], list[PayloadRef], bool]:
        return self._manager.release_and_report(refs, owner_id)

    def ack_deleted(self, lease_keys: list[str]) -> None:
        self._manager.ack_deleted(lease_keys)

    def flush_pending_deletes(self) -> int:
        undeleted, _ = self._manager.flush_pending_deletes()
        return len(undeleted)

    def pending_delete_count(self) -> int:
        return self._manager.pending_delete_count()

    def release_owner(self, owner_id: str) -> list[PayloadRef]:
        return self._manager.release_owner(owner_id, delete=True)

    def active_count(self) -> int:
        return self._manager.active_count()

    def owners_for(self, lease_key: str) -> set[str]:
        return self._manager.owners_for(lease_key)

    def shutdown(self) -> None:
        self._manager.flush_pending_deletes()
        self._manager.clear(delete=False)
        self._manager.close()

    def reset(self) -> None:
        self._manager.clear(delete=False)
        self._manager.close()


def get_local_lease_manager() -> LocalPayloadLeaseManager:
    global _local_fallback_manager
    with _local_lock:
        if _local_fallback_manager is None:
            _local_fallback_manager = LocalPayloadLeaseManager()
        return _local_fallback_manager


def get_lease_manager(run_id: str | None = None) -> Any:
    """Get or create the run-scoped ``PayloadLeaseManagerActor``."""
    if not ray.is_initialized():
        with _local_lock:
            _actor_handles_by_name.clear()
            _owner_run_ids.clear()
        raise RuntimeError("Ray must be initialized before acquiring PayloadLeaseManagerActor")

    actor_name = _lease_manager_actor_name(run_id)
    with _local_lock:
        cached = _actor_handles_by_name.get(actor_name)
    if cached is not None:
        return cached

    try:
        actor = ray.get_actor(actor_name, namespace=_LEASE_MANAGER_NAMESPACE)
        with _local_lock:
            _actor_handles_by_name[actor_name] = actor
        return actor
    except ValueError:
        pass

    for attempt in range(10):
        try:
            actor = PayloadLeaseManagerActor.options(  # type: ignore[attr-defined]
                name=actor_name,
                namespace=_LEASE_MANAGER_NAMESPACE,
            ).remote()
            with _local_lock:
                _actor_handles_by_name[actor_name] = actor
            return actor
        except ValueError:
            try:
                actor = ray.get_actor(actor_name, namespace=_LEASE_MANAGER_NAMESPACE)
                with _local_lock:
                    _actor_handles_by_name[actor_name] = actor
                return actor
            except ValueError:
                time.sleep(0.2 * (attempt + 1))

    raise RuntimeError(f"Failed to acquire named actor {actor_name!r} in namespace {_LEASE_MANAGER_NAMESPACE!r}")


def get_existing_lease_manager(run_id: str | None = None) -> Any | None:
    """Return the existing run-scoped lease manager actor without creating
    one."""
    if not ray.is_initialized():
        with _local_lock:
            _actor_handles_by_name.clear()
            _owner_run_ids.clear()
        return None
    actor_name = _lease_manager_actor_name(run_id)
    with _local_lock:
        cached = _actor_handles_by_name.get(actor_name)
    if cached is not None:
        return cached
    try:
        actor = ray.get_actor(actor_name, namespace=_LEASE_MANAGER_NAMESPACE)
    except ValueError:
        return None
    with _local_lock:
        _actor_handles_by_name[actor_name] = actor
    return actor


def configure_lease_manager(store_config: PayloadStoreConfig) -> None:
    """Ensure the active run's lease manager knows how to delete expired
    objects."""
    global _active_run_id
    run_id = store_config.resolved_run_id().strip()
    _active_run_id = run_id
    get_local_lease_manager().configure(store_config)
    if store_config.backend != "mooncake":
        return
    if ray.is_initialized():
        manager = get_lease_manager(run_id=run_id)
        ray.get(manager.configure.remote(store_config))


def shutdown_lease_manager(run_id: str | None = None) -> None:
    """Flush, close, and terminate the run-scoped lease manager actor."""
    global _active_run_id
    target_run_id = (_active_run_id if run_id is None else run_id).strip()
    actor_name = _lease_manager_actor_name(target_run_id)
    get_local_lease_manager().close()
    if ray.is_initialized():
        actor = get_existing_lease_manager(run_id=target_run_id)
        with _local_lock:
            _actor_handles_by_name.pop(actor_name, None)
            for owners_rids in _owner_run_ids.values():
                owners_rids.discard(target_run_id)
        if actor is not None:
            try:
                ray.get(actor.shutdown.remote())
            except Exception as exc:
                get_logger().warning(f"Failed to flush lease manager {actor_name!r} before shutdown: {exc}")
            try:
                ray.kill(actor, no_restart=True)
            except Exception as exc:
                get_logger().warning(f"Failed to kill lease manager actor {actor_name!r}: {exc}")
    if _active_run_id == target_run_id:
        _active_run_id = ""


def get_configured_store_config(run_id: str | None = None) -> PayloadStoreConfig | None:
    """Return the configured external store config for ``run_id`` if any."""
    target_run_id = run_id.strip() if run_id is not None else None
    local_cfg = get_local_lease_manager().get_store_config()
    if local_cfg is not None and (target_run_id is None or local_cfg.resolved_run_id() == target_run_id):
        return local_cfg
    if ray.is_initialized():
        manager = get_existing_lease_manager(run_id=target_run_id)
        if manager is not None:
            return ray.get(manager.get_store_config.remote())
    return local_cfg if target_run_id is None else None


def _release_locally(
    refs: list[PayloadRef],
    owner_id: str,
    store: PayloadStore | None,
) -> list[PayloadRef]:
    if store is None:
        return get_local_lease_manager().release(refs, owner_id, delete=True)
    expired = get_local_lease_manager().release(refs, owner_id, delete=False)
    for ref in expired:
        store.release(ref)
    return expired


def retain_payload_lease(value: Any, *, owner_id: str) -> int:
    """Retain ``owner_id`` on any external payload refs inside ``value``."""
    refs = iter_external_refs(value)
    if not refs:
        return 0
    if ray.is_initialized():
        added = 0
        for rid, group_refs in _group_refs_by_run_id(refs).items():
            _record_owner_run_id(owner_id, rid)
            added += int(ray.get(get_lease_manager(run_id=rid).retain.remote(group_refs, owner_id)))
        return added
    return get_local_lease_manager().retain(refs, owner_id)


async def async_retain_payload_lease(value: Any, *, owner_id: str) -> int:
    """Async variant of :func:`retain_payload_lease`."""
    refs = iter_external_refs(value)
    if not refs:
        return 0
    if ray.is_initialized():
        added = 0
        for rid, group_refs in _group_refs_by_run_id(refs).items():
            _record_owner_run_id(owner_id, rid)
            added += int(await get_lease_manager(run_id=rid).retain.remote(group_refs, owner_id))
        return added
    return get_local_lease_manager().retain(refs, owner_id)


def _fallback_store_release(manager: Any, undeleted: list[PayloadRef], store: PayloadStore | None) -> None:
    if not undeleted or store is None:
        return
    acked: list[str] = []
    for ref in undeleted:
        store.release(ref)
        acked.append(ref.resolved_lease_key())
    if acked:
        ray.get(manager.ack_deleted.remote(acked))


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
        expired_all: list[PayloadRef] = []
        unmanaged_refs: list[PayloadRef] = []
        for rid, group_refs in _group_refs_by_run_id(refs).items():
            manager = get_existing_lease_manager(run_id=rid)
            if manager is None:
                unmanaged_refs.extend(group_refs)
                continue
            expired, undeleted, _ = ray.get(manager.release_and_report.remote(group_refs, owner_id))
            _fallback_store_release(manager, undeleted, store)
            expired_all.extend(expired)
        if unmanaged_refs:
            expired_all.extend(_release_locally(unmanaged_refs, owner_id, store))
        return expired_all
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
        expired_all: list[PayloadRef] = []
        unmanaged_refs: list[PayloadRef] = []
        for rid, group_refs in _group_refs_by_run_id(refs).items():
            manager = get_existing_lease_manager(run_id=rid)
            if manager is None:
                unmanaged_refs.extend(group_refs)
                continue
            expired, undeleted, _ = await manager.release_and_report.remote(group_refs, owner_id)
            if undeleted and store is not None:
                acked: list[str] = []
                for ref in undeleted:
                    store.release(ref)
                    acked.append(ref.resolved_lease_key())
                if acked:
                    await manager.ack_deleted.remote(acked)
            expired_all.extend(expired)
        if unmanaged_refs:
            expired_all.extend(_release_locally(unmanaged_refs, owner_id, store))
        return expired_all
    return _release_locally(refs, owner_id, store)


def release_payload_owner(owner_id: str | None, *, run_id: str | None = None) -> list[PayloadRef]:
    """Release all external refs held by ``owner_id``."""
    if not owner_id:
        return []
    if ray.is_initialized():
        candidate_run_ids: list[str] = []
        if run_id is not None:
            candidate_run_ids.append(run_id.strip())
        for rid in _consume_owner_run_ids(owner_id):
            if rid not in candidate_run_ids:
                candidate_run_ids.append(rid)
        active = _active_run_id.strip()
        if active not in candidate_run_ids:
            candidate_run_ids.append(active)
        with _local_lock:
            cached_names = list(_actor_handles_by_name)
        prefix = f"{_LEASE_MANAGER_NAME}_"
        for actor_name in cached_names:
            rid = actor_name[len(prefix) :] if actor_name.startswith(prefix) else ""
            if rid not in candidate_run_ids:
                candidate_run_ids.append(rid)

        released: list[PayloadRef] = []
        found_manager = False
        for rid in candidate_run_ids:
            manager = get_existing_lease_manager(run_id=rid)
            if manager is None:
                continue
            found_manager = True
            released.extend(ray.get(manager.release_owner.remote(owner_id)))
        if found_manager:
            return released
    return get_local_lease_manager().release_owner(owner_id, delete=True)
