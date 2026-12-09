"""Real CLI signals wait for the original owner and restore handlers."""

import os
import signal
import subprocess
import sys
import time


def test_repeated_cli_signals_cannot_interrupt_owned_finally(tmp_path):
    script = tmp_path / "owner.py"
    script.write_text("""import asyncio,signal
from pathlib import Path
from mini_agent.async_utils import run_with_signals
previous=signal.getsignal(signal.SIGTERM)
async def owner():
    Path('ready').touch()
    try:
        await asyncio.Event().wait()
    finally:
        Path('cleaning').touch()
        await asyncio.sleep(0.2)
        Path('cleaned').touch()
try:
    run_with_signals(owner())
finally:
    assert signal.getsignal(signal.SIGTERM)==previous
    Path('restored').touch()
""")
    proc = subprocess.Popen(
        [sys.executable, str(script)],
        cwd=tmp_path,
        env=os.environ.copy(),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    try:
        deadline = time.monotonic() + 5
        for marker, sig in (("ready", signal.SIGTERM), ("cleaning", signal.SIGINT)):
            while not (tmp_path / marker).exists():
                assert proc.poll() is None
                assert time.monotonic() < deadline
                time.sleep(0.01)
            proc.send_signal(sig)
        proc.communicate(timeout=5)
        assert proc.returncode != 0
        assert (tmp_path / "cleaned").exists() and (tmp_path / "restored").exists()
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.communicate()
