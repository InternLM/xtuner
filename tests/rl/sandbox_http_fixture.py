"""External sandbox HTTP fixture backed by real local shell/file operations."""

import asyncio
import json
import re
from pathlib import Path

from aiohttp import web


class SandboxPlatform:
    def __init__(self, root, on_upload=None, *, native_cwd=None):
        self.root = Path(root)
        self.root.mkdir()
        self.deleted = False
        self.calls = []
        self.on_upload = on_upload
        self.native_cwd = native_cwd

    def path(self, value):
        return re.sub(r"/private(?=/|\s|$)", lambda _: str(self.root / "private"), value)

    async def __call__(self, request):
        self.calls.append((request.method, request.path))
        if request.path.endswith("/files/upload"):
            parts = await request.multipart()
            metadata, content = {}, b""
            async for part in parts:
                if part.name == "metadata":
                    metadata = json.loads(await part.read())
                elif part.name == "file":
                    content = await part.read()
            if self.on_upload is not None:
                await self.on_upload(metadata["path"])
            path = Path(self.path(metadata["path"]))
            if path.suffix == ".sh":
                content = self.path(content.decode()).encode()
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)
            return web.json_response({"ok": True})
        if request.path.endswith("/files/download"):
            path = Path(self.path(request.query["path"]))
            return web.Response(body=path.read_bytes()) if path.exists() else web.Response(status=404)
        if request.path.endswith("/command"):
            body = await request.json()
            cwd = self.path(body["cwd"]) if "cwd" in body else self.native_cwd
            assert cwd is not None
            process = await asyncio.create_subprocess_exec(
                "bash",
                "-c",
                self.path(body["command"]),
                cwd=cwd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            stdout, stderr = await process.communicate()
            events = [
                {"type": "stdout", "timestamp": 0, "text": stdout.decode()},
                {"type": "stderr", "timestamp": 0, "text": stderr.decode()},
            ]
            if process.returncode:
                events.append(
                    {
                        "type": "error",
                        "timestamp": 0,
                        "error": {"ename": "CommandExecError", "evalue": str(process.returncode)},
                    }
                )
            events.append({"type": "execution_complete", "timestamp": 0})
            return web.Response(
                text="".join("data: " + json.dumps(item) + "\n\n" for item in events), content_type="text/event-stream"
            )
        if request.method == "POST":
            self.deleted = False
            return web.json_response({"id": "owned-main"})
        if request.method == "DELETE":
            self.deleted = True
            return web.Response(status=204)
        if request.path.endswith("/ping"):
            return web.json_response({"ok": True})
        return web.Response(status=404) if self.deleted else web.json_response({"state": "running"})
