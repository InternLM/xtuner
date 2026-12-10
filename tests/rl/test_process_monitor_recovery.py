"""Bounded PID and exit-code recovery for native detached Trial jobs."""

import asyncio
import time
import unittest
from types import SimpleNamespace

import httpx
import pytest
from mini_agent import Failure

from xtuner.v1.rl.agent_loop.trial_agent_loop.sandbox import process_monitor as monitor
from xtuner.v1.rl.agent_loop.trial_agent_loop.sandbox.jobs import DetachedJob
from xtuner.v1.rl.agent_loop.trial_agent_loop.sandbox.types import ResourceHandle
from xtuner.v1.rl.agent_loop.trial_agent_loop.trial.base import Budgets


class RecoveryTests(unittest.IsolatedAsyncioTestCase):
    def client(self, outcomes, state="running"):
        values = iter(outcomes)

        async def probe(pid):
            value = next(values, outcomes[-1])
            if isinstance(value, BaseException):
                raise value
            return value

        async def lifecycle():
            return state

        return SimpleNamespace(is_pid_running=probe, get_lifecycle_state=lifecycle)

    async def run_monitor(self, client, rc=None, **kw):
        async def read_rc():
            return rc

        return await monitor.observe_process(
            client,
            pid=123,
            timeout=kw.get("timeout", 0.5),
            recovery_timeout=kw.get("recovery_timeout", 0.1),
            poll_interval=0.01,
            retry_interval=0.01,
            rc_wait_timeout=0.03,
            rc_poll_interval=0.01,
            read_rc=read_rc,
        )

    async def test_more_than_three_errors_can_recover(self):
        result = await self.run_monitor(self.client([httpx.RemoteProtocolError("fixture")] * 5 + [False]), rc=0)
        # rc is already trusted, so completion can occur before probe recovery.
        self.assertEqual(result[0], "entry_completed")
        seen = 0
        client = self.client([httpx.RemoteProtocolError("fixture")] * 5 + [False])

        async def read_rc():
            nonlocal seen
            seen += 1
            return 0 if seen > 5 else None

        result = await monitor.observe_process(
            client,
            pid=123,
            timeout=0.5,
            recovery_timeout=0.2,
            poll_interval=0.01,
            retry_interval=0.01,
            rc_wait_timeout=0.03,
            rc_poll_interval=0.01,
            read_rc=read_rc,
        )
        self.assertEqual(result[0], "entry_completed")
        self.assertEqual(result[2]["pid_check_errors_total"], 5)

    async def test_persistent_unknown_and_terminal(self):
        started = time.monotonic()
        result = await self.run_monitor(self.client([httpx.ReadError("fixture")]), recovery_timeout=0.05)
        self.assertEqual(result[0], "pid_monitor_error")
        self.assertLess(time.monotonic() - started, 0.2)
        self.assertTrue(result[2]["recovery_deadline_reached"])
        result = await self.run_monitor(self.client([httpx.ReadError("fixture")], state="failed"))
        self.assertEqual(result[0], "sandbox_unavailable")

    async def test_entry_deadline_and_cancellation(self):
        result = await self.run_monitor(self.client([httpx.ReadError("fixture")]), timeout=0.04, recovery_timeout=120)
        self.assertEqual(result[0], "pid_monitor_error")
        self.assertTrue(result[2]["deadline_reached"])
        with self.assertRaises(asyncio.CancelledError):
            await self.run_monitor(self.client([asyncio.CancelledError()]))

    async def test_exit_rc_missing_zombie_and_unknown_boolean(self):
        self.assertEqual((await self.run_monitor(self.client([False]), rc=7))[:2], ("entry_failed", 7))
        self.assertEqual((await self.run_monitor(self.client([False])))[0], "rc_missing")
        self.assertEqual((await self.run_monitor(self.client([True]), timeout=0.03))[0], "timeout")
        self.assertEqual((await self.run_monitor(self.client([None]), recovery_timeout=0.03))[0], "pid_monitor_error")

    async def test_rc_errors_are_not_missing_and_good_pid_does_not_reset_budget(self):
        async def read_rc():
            raise httpx.ReadTimeout("fixture")

        for recovery in (0, 0.04):
            result = await monitor.observe_process(
                self.client([False]),
                pid=123,
                timeout=0.3,
                recovery_timeout=recovery,
                poll_interval=0.01,
                retry_interval=0.01,
                rc_wait_timeout=0.01,
                rc_poll_interval=0.01,
                read_rc=read_rc,
            )
            self.assertEqual(result[0], "pid_monitor_error")
            self.assertEqual(result[2]["probe_kind"], "rc")
            self.assertLessEqual(len(result[2]["rc_checks"]), 3)

    async def test_python310_asyncio_timeout_is_an_unknown_observation(self):
        from unittest.mock import patch

        class LegacyAsyncioTimeout(Exception):
            pass

        with patch.object(monitor.asyncio, "TimeoutError", LegacyAsyncioTimeout):
            result = await self.run_monitor(self.client([LegacyAsyncioTimeout()]), recovery_timeout=0.03)
        self.assertEqual(result[0], "pid_monitor_error")
        self.assertGreater(result[2]["pid_check_errors_total"], 0)

    async def test_rc_recovers_after_read_outage(self):
        reads = iter([httpx.ReadError("fixture"), None, 0])

        async def read_rc():
            value = next(reads)
            if isinstance(value, Exception):
                raise value
            return value

        result = await monitor.observe_process(
            self.client([False]),
            pid=123,
            timeout=0.3,
            recovery_timeout=0.1,
            poll_interval=0.01,
            retry_interval=0.01,
            rc_wait_timeout=0.05,
            rc_poll_interval=0.01,
            read_rc=read_rc,
        )
        self.assertEqual(result[:2], ("entry_completed", 0))
        self.assertEqual(result[2]["rc_check_errors_total"], 1)


def detached_job(tmp_path, pid_result, rc):
    directory = "/private/jobs/fixture"

    async def exec_command(_, command, **kwargs):
        assert command == "kill -0 123 2>/dev/null"
        return pid_result

    async def download(_, path, **kwargs):
        assert path in {directory + "/pid", directory + "/rc"}
        return b"123" if path.endswith("/pid") else rc

    return DetachedJob(
        id="fixture",
        resource=ResourceHandle("main", "sandbox"),
        kind="agent",
        directory=directory,
        client=SimpleNamespace(exec=exec_command, download=download),
        budgets=Budgets(),
        output_dir=tmp_path,
    )


@pytest.mark.asyncio
async def test_detached_job_uses_exit_code_when_pid_query_is_unavailable(tmp_path):
    job = detached_job(tmp_path, Failure("SANDBOX_HTTP", "exec", "PID observation unavailable"), b"7\n")

    assert await job.wait(0.2) == 7


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("rc", "reason"),
    [
        (None, "rc_missing"),
        (b"broken", "pid_monitor_error"),
        (Failure("SANDBOX_HTTP", "download", "capture unavailable"), "pid_monitor_error"),
    ],
)
async def test_detached_job_distinguishes_unreadable_and_missing_exit_codes(tmp_path, rc, reason):
    job = detached_job(tmp_path, SimpleNamespace(return_code=1), rc)

    assert await job.wait(0.05) == Failure("JOB_LOST", "monitor", reason)
