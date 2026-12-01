"""The synchronous training entrypoint must retain Ray until owned Trials end."""

import asyncio
import os
import signal
import sys
from pathlib import Path

import pytest


@pytest.mark.parametrize("signum", [signal.SIGINT, signal.SIGTERM])
def test_signal_waits_for_original_cpu_trial_cleanup_before_ray_shutdown(tmp_path, signum):
    async def scenario():
        started, cleaned, alive, closing = (tmp_path / name for name in ("started", "cleaned", "ray-alive", "closing"))
        driver = tmp_path / "driver.py"
        driver.write_text(
            """import asyncio\nfrom pathlib import Path\nimport ray\nfrom uuid import uuid4\nfrom mini_agent import ModelSettings,SequenceLimits\nfrom xtuner.v1.rl.utils import register_cleanup\nfrom xtuner.v1.rl.utils.async_utils import run_with_signals\nfrom xtuner.v1.rl.agent_loop.trial_agent_loop.trial.base import TrialContext,Budgets,TaskInput\nfrom xtuner.v1.rl.agent_loop.trial_agent_loop.trial.execution import start_trial\nfrom signal_trial_fixture import SignalTrialConfig\nregister_cleanup()\nray.init(address="local",num_cpus=1,num_gpus=0,include_dashboard=False,_temp_dir="/tmp/ray-signal-"+uuid4().hex[:8],log_to_driver=False)\n"""
            + f"""task=TaskInput(("signal","1"),"test",{{"started":{str(started)!r},"cleaned":{str(cleaned)!r},"closing":{str(closing)!r}}})\nctx=TrialContext(task, "signal",Path({str(tmp_path)!r}),Budgets(),ModelSettings("unused","signal","test",{{}},SequenceLimits(100,100,10)),None)\ntry:\n    async def main():\n        return await start_trial(SignalTrialConfig(),ctx)\n    run_with_signals(main())\nfinally:\n    Path({str(alive)!r}).write_text(str(ray.is_initialized()))\n"""
        )
        env = {
            **os.environ,
            "CUDA_VISIBLE_DEVICES": "",
            "PYTHONPATH": os.environ.get("PYTHONPATH", "") + ":" + str(Path(__file__).parent),
        }
        proc = await asyncio.create_subprocess_exec(
            sys.executable, str(driver), env=env, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE
        )
        try:
            async with asyncio.timeout(60):
                while not started.exists() and proc.returncode is None:
                    await asyncio.sleep(0.1)
            assert started.exists(), await proc.communicate()
            proc.send_signal(signum)
            async with asyncio.timeout(10):
                while not closing.exists():
                    await asyncio.sleep(0.01)
            proc.send_signal(signum)  # A repeated signal must not abandon owned cleanup.
            stdout, stderr = await asyncio.wait_for(proc.communicate(), 30)
            assert proc.returncode == 128 + signum, (stdout.decode(), stderr.decode())
            assert cleaned.read_text() == "original Trial finally completed"
            assert alive.read_text() == "True"
        finally:
            if proc.returncode is None:
                proc.kill()
                await proc.wait()

    asyncio.run(scenario())
