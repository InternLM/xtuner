"""Native mini-swe tools with bounded output collection, before prompt rendering."""

from __future__ import annotations

import codecs
import io
import os
import selectors
import shlex
import signal
import subprocess
from dataclasses import dataclass
from time import monotonic
from typing import Any

from minisweagent.environments.local import LocalEnvironment

from ..harness_api import restricted_argv


# Keep ordinary outputs and final submissions intact; owned templates expose
# the first/last 5000 characters of larger outputs to the model.
_OUTPUT_CHARS = 1024 * 1024


@dataclass(frozen=True)
class _ToolOutput:
    text: str
    chars: int
    returncode: int
    error: subprocess.TimeoutExpired | None


def _capture(command: str, cwd: str, env: dict[str, str], timeout: int) -> _ToolOutput:
    # Match text=True's UTF-8 replacement and universal newline handling even
    # when a multibyte character or CRLF pair crosses an OS read boundary.
    decoder = io.IncrementalNewlineDecoder(codecs.getincrementaldecoder("utf-8")("replace"), translate=True)
    prefix, tail, chars = "", "", 0

    def consume(data: bytes, *, final: bool = False) -> None:
        nonlocal prefix, tail, chars
        text = decoder.decode(data, final=final)
        chars += len(text)
        prefix += text[: max(0, _OUTPUT_CHARS - len(prefix))]
        tail = (tail + text)[-_OUTPUT_CHARS // 2 :]

    with selectors.DefaultSelector() as selector:
        process = subprocess.Popen(
            command,
            shell=True,
            cwd=cwd,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        assert process.stdout is not None
        started = monotonic()
        completed = False
        error: subprocess.TimeoutExpired | None = None
        try:
            selector.register(process.stdout, selectors.EVENT_READ)
            try:
                while selector.get_map():
                    remaining = timeout - (monotonic() - started)
                    if remaining <= 0 or not selector.select(remaining):
                        raise subprocess.TimeoutExpired(command, timeout)
                    data = os.read(process.stdout.fileno(), 65536)
                    if data:
                        consume(data)
                    else:
                        selector.unregister(process.stdout)
                process.wait(timeout=max(0, timeout - (monotonic() - started)))
                completed = True
            except subprocess.TimeoutExpired as exc:
                error = exc
        finally:
            if not completed:
                # As in the native executor, timeout owns this command's group.
                # Successful background services keep their existing lifetime.
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            returncode = process.wait()
            if error is not None:
                # Drain only bytes already available after stopping the group;
                # an escaped child must not extend the expired command budget.
                while selector.get_map() and selector.select(0):
                    data = os.read(process.stdout.fileno(), 65536)
                    if not data:
                        break
                    consume(data)
            process.stdout.close()
    consume(b"", final=True)
    text = prefix if chars <= _OUTPUT_CHARS else prefix[: _OUTPUT_CHARS // 2] + tail
    if error is not None:
        error.output = text
    return _ToolOutput(text, chars, returncode, error)


class MiniSweEnvironment(LocalEnvironment):
    """Keep native submission/error semantics while bounding tool output memory."""

    def __init__(self, *, tool_user: str | None = None, tool_env: dict[str, str] | None = None, **kwargs: Any):
        super().__init__(**kwargs)
        self.tool_user = tool_user
        self.tool_env = dict(tool_env or {})
        if tool_user is None:
            self.config.env.update(self.tool_env)

    def execute(self, action: dict, cwd: str = "", *, timeout: int | None = None) -> dict[str, Any]:
        command = action.get("command", "")
        if self.tool_user is not None:
            command = shlex.join(
                restricted_argv(
                    self.tool_user,
                    self.tool_env,
                    ("bash", "--noprofile", "--norc", "-c", command),
                )
            )
        output: dict[str, Any]
        error: Exception | None
        try:
            captured = _capture(
                command,
                cwd or self.config.cwd or os.getcwd(),
                os.environ | self.config.env,
                timeout or self.config.timeout,
            )
            output = {
                "output": captured.text,
                "output_chars": captured.chars,
                "returncode": captured.returncode,
                "exception_info": "",
            }
            error = captured.error
        except Exception as exc:
            # Match LocalEnvironment's public error result; the native terminal
            # check below still raises Submitted for successful final output.
            output = {"output": "", "output_chars": 0, "returncode": -1, "exception_info": ""}
            error = exc
        if error is not None:
            output.update(
                returncode=-1,
                exception_info=f"An error occurred while executing the command: {error}",
                extra={"exception_type": type(error).__name__, "exception": str(error)},
            )
        self._check_finished(output)
        return output
