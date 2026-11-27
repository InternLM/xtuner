"""External sandbox HTTP fixture backed by real local shell/file operations."""

import asyncio
import json
from pathlib import Path

from aiohttp import web


class SandboxPlatform:
    def __init__(self, root):
        self.root = Path(root)
        self.root.mkdir()
        self.deleted = False
        self.calls = []

    def path(self, value):
        return value.replace("/private", str(self.root / "private"))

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
            path = Path(self.path(metadata["path"]))
            if path.suffix == ".sh":
                content = content.replace(b"/private", str(self.root / "private").encode())
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)
            return web.json_response({"ok": True})
        if request.path.endswith("/files/download"):
            path = Path(self.path(request.query["path"]))
            return web.Response(body=path.read_bytes()) if path.exists() else web.Response(status=404)
        if request.path.endswith("/command"):
            body = await request.json()
            process = await asyncio.create_subprocess_exec(
                "bash",
                "-c",
                self.path(body["command"]),
                cwd=self.path(body["cwd"]),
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
            return web.json_response({"id": "owned-main"})
        if request.method == "DELETE":
            self.deleted = True
            return web.Response(status=204)
        if request.path.endswith("/ping"):
            return web.json_response({"ok": True})
        return web.Response(status=404) if self.deleted else web.json_response({"state": "running"})
