"""TestEvalTrajectory
test_eval_segments_and_failure
test_disabled_and_training
test_unsettled_session
test_write_failure
"""

import asyncio
import json

from mini_agent import Failure
from test_segmented_agent_loop import (  # noqa: F401
    cpu_ray_and_tokenizer,
    get_store,
    services,
    ship_test_runners,
    state,
)

from xtuner.v1.data_proto.rl_data import discard_rollout_state
from xtuner.v1.rl.agent_loop.trial_agent_loop.trial.base import Trial, TrialConfig


class UnsettledTrial(Trial):
    async def run(self):
        return Failure("MODEL_UNSETTLED", "model/settle", "timeout")


class UnsettledConfig(TrialConfig):
    def build(self, ctx):
        return UnsettledTrial(self, ctx)


class TestEvalTrajectory:
    """评测轨迹不影响真实成绩、训练转换和会话释放。"""

    def test_eval_segments_and_failure(self, tmp_path, cpu_ray_and_tokenizer):  # noqa: F811
        # 真实零分与无分数失败均保留服务端分段。
        async def scenario():
            async with services(tmp_path) as rig:
                loop, _ = rig.build(mode="eval", dispatch_mode="ray_task", save_eval_trajectory=True)
                sample = state(21, "one", score=0)
                sample.extra_fields["task"]["data"]["truncated"] = ["right"]
                result = await loop.generate_sample(sample)
                assert result[0].reward == {"score": 0}
                output = tmp_path / "attempts"
                saved = json.loads((output / "21/trajectory.json").read_text())
                assert saved["task_key"] == ["test", "one"] and saved["session_id"] == "21"
                assert saved["reward"] == 0 and saved["failure"] is None and len(saved["segments"]) == 2
                assert {part["finish_reason"] for part in saved["segments"]} == {"stop", "length"}
                for part in saved["segments"]:
                    assert part["text"] and part["response_ids"] and part["request_ids"]
                    assert part["input_ids"][part["prompt_len"] :] == part["response_ids"]
                failed = await loop.generate_sample(state(22, "failure"))
                saved = json.loads((output / "22/trajectory.json").read_text())
                assert failed[0].reward is None and saved["reward"] is None
                assert saved["failure"]["code"] == "TASK_FAILED" and saved["segments"]
                assert not await get_store().list_sessions.remote()

        asyncio.run(scenario())

    def test_disabled_and_training(self, tmp_path, cpu_ray_and_tokenizer):  # noqa: F811
        # 默认评测和显式配置的训练均不写诊断文件。
        async def scenario():
            async with services(tmp_path) as rig:
                loop, _ = rig.build(mode="eval")
                assert (await loop.generate_sample(state(21)))[0].reward == {"score": 1}
                train, _ = rig.build(save_eval_trajectory=True)
                parts = await train.generate_sample(state(22))
                assert len(parts) == 2
                for part in parts:
                    discard_rollout_state(part)
                assert not list((tmp_path / "attempts").glob("*/trajectory.json"))
                assert not await get_store().list_sessions.remote()

        asyncio.run(scenario())

    def test_unsettled_session(self, tmp_path, cpu_ray_and_tokenizer):  # noqa: F811
        # 未结算的会话只留下失败信息。
        async def scenario():
            async with services(tmp_path) as rig:
                loop, _ = rig.build(mode="eval", trial_cfg=UnsettledConfig(), save_eval_trajectory=True)
                result = await loop.generate_sample(state(99))
                saved = json.loads((tmp_path / "attempts/99/trajectory.json").read_text())
                assert saved["failure"]["code"] == "MODEL_UNSETTLED"
                assert result[0].reward is None and saved["reward"] is None
                assert saved["segments"] == [] and saved["export_failure"] == saved["failure"]
                assert not await get_store().list_sessions.remote()

        asyncio.run(scenario())

    def test_write_failure(self, tmp_path, cpu_ray_and_tokenizer):  # noqa: F811
        # 目标路径被目录占用时仍然返回原始分数并清理临时文件。
        async def scenario():
            async with services(tmp_path) as rig:
                loop, _ = rig.build(mode="eval", save_eval_trajectory=True)
                dst = tmp_path / "attempts/21/trajectory.json"
                dst.mkdir(parents=True)
                assert (await loop.generate_sample(state(21)))[0].reward == {"score": 1}
                assert not dst.with_suffix(".json.tmp").exists()
                assert not await get_store().list_sessions.remote()

        asyncio.run(scenario())
