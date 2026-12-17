import threading
import time
from collections.abc import Iterable
from typing import TYPE_CHECKING
from uuid import uuid4

import ray

from xtuner.v1.rl.utils.misc import (
    check_chat_completions,
    delete_from_routedapiproxy,
    register_to_routedapiproxy,
)
from xtuner.v1.utils import get_logger

from .health_manager import RolloutWorkerLifecycleListener


if TYPE_CHECKING:
    from .worker import RolloutConfig
    from .worker_registry import WorkerGroup


class RolloutProxyManager(RolloutWorkerLifecycleListener):
    """Keep routed API proxy registrations in sync with rollout worker
    lifecycle."""

    _CHECK_ATTEMPTS = 5
    _CHECK_INTERVAL_SECONDS = 3.0
    _PROBE_MAX_TOKENS = 1024

    def __init__(self, config: "RolloutConfig"):
        for field, env in (
            ("routed_proxy_url", "ROLLOUT_PROXY_URL"),
            ("routed_proxy_admin_url", "ROLLOUT_PROXY_ADMIN_URL"),
        ):
            if not getattr(config, field):
                raise ValueError(f"RolloutConfig must set {field} (e.g. from {env}) when enable_proxy=True.")
        self._cross_weight_update_rollout = config.cross_weight_update_rollout is not None
        self._model_name = config.model_name
        self._routed_proxy_url = config.routed_proxy_url
        self._routed_proxy_admin_url = config.routed_proxy_admin_url
        self._registered_session_urls: set[str] = set()
        self._logger = get_logger(log_dir=config.worker_log_dir, tag="RolloutProxyManager")
        # `session_settle` and `default` run on different OS threads; the lock makes the affinity handle swap atomic.
        self._lock = threading.Lock()
        self._affinity = None
        if config.session_affinity:
            from .affinity_router import SessionAffinityRouter

            self._affinity = SessionAffinityRouter(
                ray.util.get_node_ip_address(), client_max_size=config.session_http_max_body_bytes
            )

    def replace_registered_session_urls(self, session_urls: Iterable[str]) -> None:
        with self._lock:
            affinity = self._affinity
        if affinity is not None:
            affinity.replace_backends(list(session_urls))
            session_urls = [affinity.url]
        model_name = self._get_model_name()
        delete_from_routedapiproxy(self._routed_proxy_admin_url, model_name)
        self._registered_session_urls.clear()
        self._logger.info(f"Deleted routed API proxy registrations for model {model_name}.")

        unique_session_urls = sorted(set(session_urls))
        register_result = None
        for session_url in unique_session_urls:
            register_result = self._register_session_url(session_url, raise_on_error=True, log_success=False)
        self._logger.info(
            f"Registered {len(unique_session_urls)} rollout session servers to routed API proxy. "
            f"session_urls={unique_session_urls}, proxy_result={register_result}"
        )

    def validate_registered_session_urls(self) -> None:
        if not self._registered_session_urls:
            return
        self._validate_routed_proxy()

    def on_worker_group_inactive(self, group: "WorkerGroup") -> None:
        """Remove inactive request entrypoints from routed API proxy."""
        with self._lock:
            affinity = self._affinity
        for worker in group.workers:
            if worker.is_request_entrypoint:
                if affinity is not None:
                    affinity.set_backend(worker.session_url, False)
                else:
                    self._delete_session_url(worker.session_url)

    def on_worker_group_active(self, group: "WorkerGroup") -> None:
        """Register active request entrypoints to routed API proxy."""
        with self._lock:
            affinity = self._affinity
        for worker in group.workers:
            if worker.is_request_entrypoint:
                if affinity is not None:
                    affinity.set_backend(worker.session_url, True)
                else:
                    self._register_session_url(worker.session_url)

    def retire_sessions(self, session_ids: list[str]) -> None:
        with self._lock:
            affinity = self._affinity
        if affinity is not None:
            affinity.retire_sessions(session_ids)

    async def retire_sessions_async(self, session_ids: list[str]) -> None:
        """Retire sessions without blocking the caller's event loop.

        Args:
            session_ids (list[str]): Agent sessions to retire.
        """
        with self._lock:
            affinity = self._affinity
        if affinity is not None:
            await affinity.retire_sessions_async(session_ids)

    def close(self) -> None:
        try:
            for session_url in list(self._registered_session_urls):
                self._delete_session_url(session_url, raise_on_error=True)
        finally:
            # 先原子摘除引用再停路由器，彻底消灭“已停循环但引用仍非空”的跨线程窗口。
            with self._lock:
                affinity, self._affinity = self._affinity, None
            if affinity is not None:
                affinity.close()

    def _register_session_url(
        self,
        session_url: str | None,
        *,
        raise_on_error: bool = False,
        log_success: bool = True,
    ) -> dict | None:
        if session_url is None or session_url in self._registered_session_urls:
            return None
        model_name = self._get_model_name()
        try:
            result = register_to_routedapiproxy(self._routed_proxy_admin_url, model_name, session_url)
            self._registered_session_urls.add(session_url)
            if log_success:
                self._logger.info(f"Registered rollout session server to routed API proxy: {session_url}")
            return result
        except Exception:
            self._logger.exception(f"Failed to register rollout session server to routed API proxy: {session_url}")
            if raise_on_error:
                raise
            return None

    def _delete_session_url(self, session_url: str | None, *, raise_on_error: bool = False) -> None:
        if session_url is None or session_url not in self._registered_session_urls:
            return
        try:
            delete_from_routedapiproxy(self._routed_proxy_admin_url, self._get_model_name(), session_url)
            self._registered_session_urls.discard(session_url)
            self._logger.info(f"Deleted rollout session server from routed API proxy: {session_url}")
        except Exception:
            self._logger.exception(f"Failed to delete rollout session server from routed API proxy: {session_url}")
            if raise_on_error:
                raise

    def _get_model_name(self) -> str:
        if self._model_name is None:
            raise ValueError("RolloutConfig.model_name must be set when enable_proxy=True.")
        return self._model_name

    def _validate_routed_proxy(self) -> None:
        model_name = self._get_model_name()
        self._logger.info(
            f"Validating routed API proxy chat completions: url={self._routed_proxy_url}, model={model_name}"
        )
        # Turn mode must probe after publication with a session it can retire; an unowned probe would leave a
        # live session that the next barrier has to drain.
        attempts = self._CHECK_ATTEMPTS
        for attempt in range(1, attempts + 1):
            if self._cross_weight_update_rollout:
                session_id = uuid4().hex
                try:
                    succeeded = check_chat_completions(
                        self._routed_proxy_url, model_name, max_tokens=self._PROBE_MAX_TOKENS, session_id=session_id
                    )
                finally:
                    from .trace_store import get_existing_store

                    store = get_existing_store()
                    try:
                        if store is not None:
                            ray.get(store.release_sessions.remote([session_id]))
                    finally:
                        self.retire_sessions([session_id])
            else:
                succeeded = check_chat_completions(self._routed_proxy_url, model_name)
            if succeeded:
                return
            if attempt < attempts:
                self._logger.warning(
                    f"check chat completions failed for routed API proxy {self._routed_proxy_url}, "
                    f"retrying {attempt}/{self._CHECK_ATTEMPTS - 1} after {self._CHECK_INTERVAL_SECONDS}s"
                )
                time.sleep(self._CHECK_INTERVAL_SECONDS)
        raise RuntimeError(f"check chat completions failed for routed API proxy: {self._routed_proxy_url}")
