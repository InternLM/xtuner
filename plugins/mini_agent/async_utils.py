"""CLI ownership helpers; deliberately independent of the training environment."""

import asyncio
import signal
from typing import Any, Coroutine, TypeVar


T = TypeVar("T")


def run_with_signals(coro: Coroutine[Any, Any, T]) -> T:
    """Run a main-thread CLI owner, cancelling it once on SIGINT/SIGTERM.

    The owner must await its children and cleanup. Repeated signals cannot
    cancel its finally a second time; unrelated tasks are never broadcast to.
    Original handlers are restored after the owner ends. This is intentionally
    the host helper's algorithm without its 128+signal exit mapping: workers
    preserve CancelledError, which must not become an unknown fatal report.
    """

    async def run() -> T:
        loop = asyncio.get_running_loop()
        owner = asyncio.current_task()
        assert owner is not None
        previous = {sig: signal.getsignal(sig) for sig in (signal.SIGINT, signal.SIGTERM)}
        interrupted = False

        def cancel() -> None:
            nonlocal interrupted
            if not interrupted:
                interrupted = True
                owner.cancel()

        for sig in previous:
            loop.add_signal_handler(sig, cancel)
        try:
            return await coro
        finally:
            for sig, handler in previous.items():
                loop.remove_signal_handler(sig)
                signal.signal(sig, handler)

    return asyncio.run(run())
