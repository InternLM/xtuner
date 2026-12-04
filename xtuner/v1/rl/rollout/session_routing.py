"""One identity rule for URL-scoped and body-scoped Agent sessions."""

from __future__ import annotations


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
