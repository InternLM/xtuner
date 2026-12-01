"""A third-party complete Trial used by the real driver signal regression."""

import asyncio
from pathlib import Path

from xtuner.v1.rl.agent_loop.trial_agent_loop.trial.base import TrialResult, Trial, TrialConfig


class SignalTrial(Trial):
    async def run(self, task, ctx):
        Path(task.data["started"]).write_text("ready")
        try:
            await asyncio.sleep(60)
        finally:
            Path(task.data["closing"]).write_text("closing")
            await asyncio.sleep(0.4)
            Path(task.data["cleaned"]).write_text("original Trial finally completed")
        return TrialResult(1)


class SignalTrialConfig(TrialConfig):
    def build(self):
        return SignalTrial()
