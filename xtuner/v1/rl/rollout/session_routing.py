"""One identity rule for URL-scoped and body-scoped Agent sessions."""

from __future__ import annotations

from urllib.parse import urlsplit


DEFAULT_SESSION_HTTP_MAX_BODY_BYTES = 16 * 1024**2


def backend_host(url: str | None) -> str:
    if not url:
        return ""
    try:
        return urlsplit(url if "://" in url else f"//{url}").hostname or url
    except ValueError:
        return url


def validate_client_max_size(value: int) -> int:
    if type(value) is not int or value <= 0:
        raise ValueError("client_max_size must be a positive integer")
    return value


def split_session_path(path: str) -> tuple[str | None, str]:
    path = "/" + path.lstrip("/")
    if not path.startswith("/sessions/"):
        return None, path
    parts = path.split("/", 3)
    if len(parts) != 4 or not parts[2] or not parts[3].startswith("v1/"):
        raise ValueError("invalid session URL")
    return parts[2], "/" + parts[3]


def bind_session_id(body: object, session_id: str) -> dict[str, object]:
    if not isinstance(body, dict):
        raise ValueError("session request body must be a JSON object")
    body_id = body.get("session_id")
    if body_id is not None and (type(body_id) not in (str, int) or str(body_id) != session_id):
        raise ValueError("URL and body session_id differ")
    return {**body, "session_id": session_id}
