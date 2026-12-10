"""Native platform responses for exercising the public named Trial through HTTP."""

import asyncio
import json

from aiohttp import web
from mini_agent import AgentReport, encode_worker_result


class NamedSandboxPlatform:
    def __init__(self, *, proof=b"proof\r\n", fault=None):
        self.proof, self.fault = proof, fault
        self.creates, self.commands, self.files, self.deletes, self.calls = [], {}, {}, [], []
        self.deleted, self.settled, self.workspaces = set(), False, {}
        self.delete_started, self.finish_delete = asyncio.Event(), asyncio.Event()

    @staticmethod
    def events(*rows):
        return web.Response(text="".join(json.dumps(row) + "\n" for row in rows))

    async def __call__(self, req):
        self.calls.append((req.method, req.path))
        if req.path == "/v1/sandboxes" and req.method == "POST":
            payload = await req.json()
            sid = f"box{len(self.creates)}"
            self.creates.append(payload)
            self.files[sid] = {}
            return web.json_response({"id": sid}, status=202)
        sid = req.path.split("/")[3]
        if req.path == f"/v1/sandboxes/{sid}":
            if req.method == "DELETE":
                self.deletes.append(sid)
                self.delete_started.set()
                if self.fault == "cancel-delete":
                    await self.finish_delete.wait()
                if self.fault != f"release-{sid}" or self.deletes.count(sid) > 1:
                    self.deleted.add(sid)
                return web.Response(status=204)
            return web.Response(status=404) if sid in self.deleted else web.json_response({"state": "running"})
        assert sid not in self.deleted
        if req.path.endswith("/ping"):
            return web.json_response({"ok": True})
        if "/endpoints/" in req.path:
            return web.json_response({"endpoint": "http://lookup.test:8080"})
        assert req.headers["X-EXECD-ACCESS-TOKEN"]
        if req.path.endswith("/files/upload"):
            parts = await req.multipart()
            metadata, content = {}, b""
            async for part in parts:
                if part.name == "metadata":
                    metadata = json.loads(await part.read())
                elif part.name == "file":
                    content = await part.read()
            path = metadata["path"]
            self.files[sid][path] = content
            if path.endswith("/request.json"):
                self.workspaces[sid] = json.loads(content)["workspace"]
            if path.endswith("/private-grader"):
                assert self.settled, "private grader uploaded before model settlement"
            return web.Response(status=204)
        if req.path.endswith("/files/download"):
            target = req.query["path"]
            if target == self.workspaces.get(sid, "") + "/work/a":
                return web.Response(status=404) if self.fault == "missing" else web.Response(body=self.proof)
            if target.endswith("/worker-fatal.txt"):
                return web.Response(status=404)
            if target.endswith("/results/grade.json"):
                return web.json_response({"score": 1})
            if target.endswith("/result.json"):
                return web.Response(
                    body=encode_worker_result(AgentReport("MaxTurns", None, ["observed-a", "observed-b"]))
                )
            return (
                web.Response(body=self.files[sid][target]) if target in self.files[sid] else web.Response(status=404)
            )
        if req.path.endswith("/command"):
            body = await req.json()
            command = body["command"]
            if not body.get("background"):
                stdout = "LANG=C.UTF-8\0" if "env -0" in command else ""
                return self.events({"type": "stdout", "text": stdout}, {"type": "execution_complete"})
            cid = str(len(self.commands))
            self.commands[cid] = (sid, command)
            return self.events({"type": "init", "text": cid})
        if "/command/status/" in req.path:
            _, command = self.commands[req.path.rsplit("/", 1)[-1]]
            return web.json_response({"running": "serve-fixture" in command, "exit_code": 0})
        if req.path.endswith("/command/interrupt"):
            return web.Response(status=204)
        if req.path.endswith("/logs"):
            return web.Response(text="")
        raise AssertionError((req.method, req.path))
