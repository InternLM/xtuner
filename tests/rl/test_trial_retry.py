"""TestTrialRetry
- test_single_flight
- test_retry_budget
- test_receipts
- test_cancel
"""

import asyncio

from mini_agent import Failure
from ray.exceptions import ObjectLostError

from xtuner.v1.data_proto.rl_data import RolloutState
from xtuner.v1.rl.agent_loop.trial_agent_loop.retry import (
    SettledFailure,
    TrialRetryConfig,
    collect_trace,
    run_attempts,
)


def policy(**kwargs):
    return TrialRetryConfig(mode="enforce", total_timeout_s=20, wait_window_s=0.001, backoff_s=0, **kwargs)


class TestTrialRetry:
    """执行预算及收集请求所有权。"""

    def test_single_flight(self):
        # 短等待不会重发，只有已结束的返回对象丢失才会重读。
        calls = []

        async def read(index):
            calls.append(index)
            await asyncio.sleep(0.01)
            if index == 0:
                raise ObjectLostError("00", None, "test")
            return Failure("TRACE_INCOMPLETE", "trace", "no R3")

        assert asyncio.run(collect_trace(read, policy())).code == "TRACE_INCOMPLETE"
        assert calls == [0, 1]

    def test_retry_budget(self):
        # 四次执行共享一个名额，不复用已结算的 SID。
        seen = set()

        async def attempt(state):
            seen.add(state.session_id)
            state.extra_fields.update(
                trial_retryable=True, agent_failure={"code": "RESOURCE_RATE_LIMITED", "phase": "create"}
            )
            return [state]

        source = RolloutState(message=[], group_id=1, rollout_id=8, session_id=99)
        out = asyncio.run(run_attempts(source, attempt, policy(), cooldown=1))[0]
        assert len(seen) == 4 and 99 in seen and out.rollout_id == 8
        assert out.extra_fields["trial_resolution"] == "exhausted"
        assert "trial_failures" not in source.extra_fields

    def test_receipts(self):
        # 未确认创建与 worker 缺回执不进入 grader 恢复。
        cfg = policy(grader_outputs=("result",))
        assert SettledFailure("RESULT_MISSING", "job", "result", "result").eligible(cfg)
        assert not SettledFailure("RESULT_MISSING", "worker", "result").eligible(cfg)
        assert not SettledFailure("CREATE_FAILED", "create", "500").eligible(cfg)

    def test_cancel(self):
        # 调用方取消后仍等待原导出完成。
        async def run():
            started = asyncio.Event()
            completed = asyncio.Event()

            async def read(index):
                started.set()
                await asyncio.sleep(0.01)
                completed.set()

            task = asyncio.create_task(collect_trace(read, policy()))
            await started.wait()
            task.cancel()
            assert isinstance((await asyncio.gather(task, return_exceptions=True))[0], asyncio.CancelledError)
            assert completed.is_set()

        asyncio.run(run())
