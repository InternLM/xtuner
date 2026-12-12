"""Installed external Harness used by real worker CLI lifecycle tests."""

import os
import sys
import time
from dataclasses import dataclass

from mini_agent.harness_api import HarnessAdapter, HarnessOutcome, Invocation


@dataclass
class HarnessConfig:
    mode: str

    def build(self):
        return ControlledHarness(self.mode)


class ControlledHarness(HarnessAdapter):
    protocol = "chat"

    def __init__(self, mode):
        self.mode = mode

    def prepare(self, options, ctx):
        if self.mode == "inner_timeout":
            raise TimeoutError("external Harness prepare timed out before the Agent timer")

        if self.mode in {"stop_only", "cancel_execution", "cancel_cleanup", "repeat_cleanup", "bridge_crash"}:
            import asyncio

            import psutil

            children = psutil.Process.children
            owner, loop = asyncio.current_task(), asyncio.get_running_loop()
            stop_started = None
            mode = self.mode

            class UnconfirmedChild:
                def send_signal(self, sig):
                    nonlocal stop_started
                    (ctx.work_dir / "stop-started").touch()
                    if stop_started is None:
                        stop_started = time.monotonic()
                        if mode == "repeat_cleanup":
                            loop.call_soon(owner.cancel, "first cleanup wait cancellation")
                            loop.call_later(0.01, owner.cancel, "repeated cleanup wait cancellation")

            def unconfirmed_children(process, recursive=True):
                # Replace only the external process census. Real children
                # are still signalled/reaped; one reported child never clears.
                found = children(process, recursive=recursive)
                return [*found, UnconfirmedChild()] if process.pid == os.getpid() else found

            psutil.Process.children = unconfirmed_children
            if self.mode in {"cancel_cleanup", "repeat_cleanup"}:
                waitpid = os.waitpid

                def waiting_census(pid, options):
                    try:
                        return waitpid(pid, options)
                    except ChildProcessError:
                        waiting = (
                            not (ctx.work_dir / "allow-stop-finish").exists()
                            if mode == "cancel_cleanup"
                            else stop_started is not None and time.monotonic() - stop_started < 0.15
                        )
                        if pid == -1 and options == os.WNOHANG and waiting:
                            return 0, 0
                        raise

                os.waitpid = waiting_census

        if self.mode in {"bridge_crash", "close_error"}:
            import httpx

            if self.mode == "bridge_crash":

                async def failed_request(*args, **kwargs):
                    raise RuntimeError("external model transport crashed")

                httpx.AsyncClient.post = failed_request
            else:
                original_close = httpx.AsyncClient.aclose

                async def failed_close(client):
                    await original_close(client)
                    raise RuntimeError("external Bridge client close failed")

                httpx.AsyncClient.aclose = failed_close

        script = """import sys, time, urllib.request
from pathlib import Path
with Path('harness-started').open('a') as started:
    started.write('once')
if sys.argv[1] == 'cancel_execution':
    time.sleep(60)
elif sys.argv[1] == 'bridge_crash':
    request = urllib.request.Request(sys.argv[2] + '/v1/chat/completions',
        data=b'{"messages": []}', headers={'Authorization': 'Bearer ' + sys.argv[3],
        'Content-Type': 'application/json'})
    urllib.request.urlopen(request)
elif sys.argv[1] == 'idle_silent':
    import subprocess
    child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'], start_new_session=True,
                             stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    Path('idle-descendant.pid').write_text(str(child.pid))
    time.sleep(60)
elif sys.argv[1] in ('idle_slow', 'idle_gaps'):
    import json
    for index in range(2 if sys.argv[1] == 'idle_slow' else 3):
        request = urllib.request.Request(sys.argv[2] + '/v1/chat/completions',
            data=json.dumps({'messages': []}).encode(),
            headers={'Authorization': 'Bearer ' + sys.argv[3], 'Content-Type': 'application/json'})
        urllib.request.urlopen(request).read()
        if sys.argv[1] == 'idle_gaps':
            time.sleep(0.2)
"""
        return Invocation(
            (sys.executable, "-c", script, self.mode, ctx.bridge_url, ctx.bridge_token),
            ctx.workspace,
            dict(os.environ),
        )

    def interpret(self, output, ctx):
        (ctx.work_dir / "interpreted").write_text(str(output.exit_code))
        return HarnessOutcome("Complete")
