"""Bounded snapshots of declared workspace files, never verifier inputs."""

import base64
import json
import os
import stat
from pathlib import Path, PurePosixPath


MAX_BYTES = 1024 * 1024
MAX_SNAPSHOTS = 16


def read_file(root: Path, name: str, limit: int) -> bytes:
    path = PurePosixPath(name)
    if path.is_absolute() or ".." in path.parts or not path.parts:
        raise ValueError("invalid workspace path")
    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
    fd = os.open(root, flags | os.O_DIRECTORY)
    try:
        for item in path.parts:
            child = os.open(item, flags, dir_fd=fd)
            os.close(fd)
            fd = child
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_size > limit:
            raise ValueError("unsupported snapshot file")
        with os.fdopen(fd, "rb", closefd=False) as stream:
            content = stream.read(limit + 1)
        if len(content) != info.st_size:
            raise ValueError("unstable snapshot file")
        return content
    finally:
        os.close(fd)


class TurnRecorder:
    def __init__(self, workspace: str, files: list[str]):
        self.root = Path(workspace)
        self.files = files
        self.snapshots = []
        self.steps = []
        self.pending = None
        self.previous = None
        self.remaining = 8 * MAX_BYTES
        self.initial = self.capture()

    def capture(self):
        try:
            payload = {}
            size = 0
            for name in self.files:
                raw = read_file(self.root, name, MAX_BYTES - size)
                size += len(raw)
                payload[name] = base64.b64encode(raw).decode("ascii")
        except (OSError, ValueError):
            return None
        if payload in self.snapshots:
            return self.snapshots.index(payload)
        if len(self.snapshots) >= MAX_SNAPSHOTS or size > self.remaining:
            return None
        self.remaining -= size
        self.snapshots.append(payload)
        return len(self.snapshots) - 1

    def received(self, reply):
        tools = {b["id"] for b in reply.get("content", []) if b.get("type") == "tool_use"}
        self.pending = (reply["id"], tools)

    def before_request(self, messages):
        if self.pending is None:
            return
        rid, tools = self.pending
        self.pending = None
        if tools:
            blocks = messages[-1].get("content") if messages else None
            seen = (
                {b.get("tool_use_id") for b in blocks if isinstance(b, dict) and b.get("type") == "tool_result"}
                if isinstance(blocks, list)
                else set()
            )
            index = self.capture() if tools == seen else None
            self.steps.append(dict(request=rid, parent=self.previous, snapshot=index))
            self.previous = rid

    def publish(self, path: Path):
        path.write_text(json.dumps(dict(initial=self.initial, steps=self.steps, snapshots=self.snapshots)))
