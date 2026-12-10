import asyncio
import json
import os
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np
import ray

from xtuner.v1.data_proto.rl_data import RolloutState
from xtuner.v1.rl.utils import (
    CPUResourceManager,
    CPUResourcesConfig,
    clear_cpu_resource_manager,
    set_cpu_resource_manager,
)


MODEL_PATH = os.environ.get("ROLLOUT_MODEL_PATH")
DATA_PATH = os.environ.get("ROLLOUT_DATA_PATH")
VERL_ROLLOUT_DATA_PATH = os.environ.get("VERL_ROLLOUT_DATA_PATH")
DAPO_DATA_PATH = os.environ.get("ROLLOUT_DAPO_DATA_PATH")
FAKE_JUDGER_INPUT_ITEM = RolloutState(
    message=[
        {
            "role": "user",
            "content": 'Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May. How many clips did Natalia sell altogether in April and May? Let\'s think step by step and output the final answer after "####"',
        }
    ],
    reward_model={"ground_truth": "72", "style": "rule"},
    response="<think>\nOkay, let's see. Natalia sold clips to 48 friends in April. Then in May, she sold half as many. So first, I need to figure out how many she sold in May. Half of 48 is 24, right? Because 48 divided by 2 is 24. So in May, she sold 24 clips.\n\nNow, to find the total number of clips sold in both months, I need to add the number from April and May together. That would be 48 (April) plus 24 (May). Let me do the addition: 48 + 24. Hmm, 40 + 20 is 60, and 8 + 4 is 12. So 60 + 12 is 72. So altogether, she sold 72 clips.\n\nWait, let me check that again. 48 plus 24. Yes, 48 + 20 is 68, then plus 4 more is 72. Yep, that seems right. So the total is 72.\n</think>\n\nNatalia sold 48 clips in April. In May, she sold half as many, which is 48 ÷ 2 = 24 clips. Adding both months together: 48 + 24 = 72.  \n\n#### 72<|im_end|>",
)


def construct_gsm8k_judger_data(data_path) -> tuple[list[RolloutState], list[float]]:
    states = []
    history_reward = []
    if not data_path or not os.path.exists(data_path):
        return states, history_reward
    with open(data_path, "r", encoding="utf-8") as f:
        for line in f:
            item = json.loads(line.strip())
            prompt = item["input"][5:-11]
            response = item["output"]
            gt = item["gts"]
            states.append(
                RolloutState(
                    message=[{"role": "user", "content": prompt}],
                    response=response,
                    reward_model={"ground_truth": str(gt)},
                )
            )
            history_reward.append(item["reward"])
    return states, history_reward


def construct_geo3k_dapo_judger_data(data_path) -> tuple[list[RolloutState], list[float]]:
    states = []
    history_reward = []
    if not data_path or not os.path.exists(data_path):
        return states, history_reward
    with open(data_path, "r", encoding="utf-8") as f:
        lines = f.readlines()
        for i in range(0, len(lines), 7):
            group = "".join(lines[i : i + 7]).strip()
            if not group:
                continue
            item = json.loads(group)
            states.append(
                RolloutState(
                    message=[{"role": "user", "content": ""}],
                    response=item["response"],
                    reward_model={"ground_truth": str(item["label"])},
                )
            )
            history_reward.append(item["reward"])
    return states, history_reward


class TestComposedJudgerUnit(unittest.TestCase):
    def _build_composed_judger_config(self, merge_fn=None):
        from xtuner.v1.rl.judger import ComposedJudgerConfig, JudgerConfig

        def reward_a(response, label, extra_info):
            return {"score": 1.0, "source": "a"}

        def reward_b(response, label, extra_info):
            return {"score": 0.25, "source": "b"}

        return ComposedJudgerConfig(
            branches={
                "correctness": JudgerConfig(judger_name="correctness", reward_handler=reward_a),
                "format": JudgerConfig(judger_name="format", reward_handler=reward_b),
            },
            merge_fn=merge_fn,
        )

    def _make_rollout_state(self, data_source):
        rollout_state = FAKE_JUDGER_INPUT_ITEM.model_copy(deep=True)
        rollout_state.data_source = data_source
        return rollout_state

    def test_cancelled_remote_judge_cancels_only_its_request(self):
        from xtuner.v1.rl.judger import RemoteJudger

        async def scenario(cancel_error):
            ref = asyncio.get_running_loop().create_future()
            actor = Mock()
            actor.judge_payload.remote.return_value = ref
            judger = RemoteJudger(actor, judger_name="test")
            with (
                patch("xtuner.v1.rl.judger.native.ray.cancel", side_effect=cancel_error) as cancel,
                patch("xtuner.v1.rl.judger.native.ray.kill") as kill,
            ):
                pending = asyncio.create_task(judger.judge_payload({"response": "answer"}))
                await asyncio.sleep(0)
                pending.cancel("original cancellation")
                with self.assertRaisesRegex(asyncio.CancelledError, "original cancellation"):
                    await pending
                cancel.assert_called_once_with(ref, force=False, recursive=False)
                kill.assert_not_called()

        for cancel_error in (None, RuntimeError("cancel RPC failed")):
            with self.subTest(cancel_error=cancel_error):
                asyncio.run(scenario(cancel_error))

    def test_payload_only_remote_judger_rejects_judge_and_preprocess(self):
        from xtuner.v1.rl.judger import RemoteJudger

        async def scenario():
            ref = asyncio.get_running_loop().create_future()
            ref.set_result({"score": 1.0})
            actor = Mock()
            actor.judge_payload.remote.return_value = ref
            judger = RemoteJudger(actor, judger_name="payload-only")
            rollout_state = FAKE_JUDGER_INPUT_ITEM.model_copy(deep=True)

            # payload-only 代理无本地 preprocess_judger，judge()/preprocess()/postprocess()
            # 在调用端立即报错，不会静默走基类默认契约。
            with self.assertRaisesRegex(RuntimeError, "payload-only proxy"):
                judger.preprocess(rollout_state)
            with self.assertRaisesRegex(RuntimeError, "payload-only proxy"):
                await judger.judge(rollout_state)
            with self.assertRaisesRegex(RuntimeError, "payload-only proxy"):
                judger.postprocess(rollout_state, {"score": 1.0})

            output = await judger.judge_payload({"response": "answer"})
            self.assertEqual(output, {"score": 1.0})

        asyncio.run(scenario())

    def test_trial_cancels_only_its_shared_remote_judge_request(self):
        from concurrent.futures import ThreadPoolExecutor

        from mini_agent import SequenceLimits

        from xtuner.v1.rl.agent_loop.trial_agent_loop import TrialAgentLoopConfig
        from xtuner.v1.rl.agent_loop.trial_agent_loop.trial import (
            Budgets,
            TaskInput,
            Trial,
            TrialConfig,
            TrialResult,
        )
        from xtuner.v1.rl.judger import Judger, JudgerPool, RemoteJudger

        async def scenario(executor):
            actor = Mock()
            ref = asyncio.get_running_loop().create_future()
            actor.judge_payload.remote.return_value = ref
            preprocessor = Judger()
            preprocessor.executor = executor
            remote = RemoteJudger(actor, judger_name="shared", preprocess_judger=preprocessor)
            serial_remote = RemoteJudger("shared-judge-actor", judger_name="shared", preprocess_judger=preprocessor)
            store = Mock()
            rollout_ctl = Mock()
            released = []
            settled = []

            async def release_sessions(session_ids):
                released.extend(session_ids)
                return session_ids

            async def finish_session(session_id, timeout):
                settled.append(session_id)

            store.release_sessions.remote = release_sessions
            rollout_ctl.finish_agent_session.remote = finish_session

            class JudgeTrial(Trial):
                async def run(self):
                    if self.ctx.task.instruction == "roundtrip":
                        ctx = ray.cloudpickle.loads(ray.cloudpickle.dumps(self.ctx))
                        assert ctx.judger.actor == "shared-judge-actor"
                        assert ctx.judger.get_judger_name() == "shared"
                        assert ctx.judger.preprocess_judger is None
                    elif self.ctx.task.instruction == "wait":
                        assert self.ctx.judger is not remote
                        assert self.ctx.judger.actor is remote.actor
                        assert self.ctx.judger.get_judger_name() == "shared"
                        assert self.ctx.judger.preprocess_judger is None
                        await self.ctx.judger.judge_payload({"response": "answer"})
                    else:
                        assert self.ctx.judger is None
                    return TrialResult(1.0)

            class JudgeTrialConfig(TrialConfig):
                def build(self, ctx):
                    return JudgeTrial(self, ctx)

            variants = [
                ("none", None, False),
                ("local", Judger(), False),
                ("batch", remote, True),
                ("pool", JudgerPool([remote], judger_name="pool"), False),
                ("roundtrip", serial_remote, False),
                ("remote", remote, False),
            ]
            with (
                tempfile.TemporaryDirectory() as work_dir,
                patch("xtuner.v1.rl.agent_loop.agent_loop.load_tokenizer", return_value=Mock()),
                patch("xtuner.v1.rl.agent_loop.agent_loop.load_processor", return_value=Mock()),
                patch("xtuner.v1.rl.agent_loop.trial_agent_loop.trial_agent_loop.get_store", return_value=store),
                patch("xtuner.v1.rl.judger.native.ray.cancel") as cancel,
                patch("xtuner.v1.rl.judger.native.ray.kill") as kill,
            ):
                for index, (name, judger, enable_batch_judge) in enumerate(variants):
                    with self.subTest(judger=name):
                        loop = TrialAgentLoopConfig(
                            hf_checkpoint="unused",
                            mode="eval",
                            trial_cfg=JudgeTrialConfig(),
                            model_name="test",
                            model_url="http://unused",
                            work_dir=f"{work_dir}/{name}",
                            limits=SequenceLimits(100, 100, 10),
                            budgets=Budgets(attempt=5, request=1),
                            dispatch_mode="local",
                            enable_batch_judge=enable_batch_judge,
                            observability=False,
                        ).build_local(rollout_ctl, judger)
                        instruction = "wait" if name == "remote" else name
                        task = TaskInput(("test", name), instruction, {})
                        state = RolloutState(
                            session_id=index,
                            message=[],
                            extra_fields={"task": task.to_dict()},
                        )
                        if name != "remote":
                            result = await loop.generate_sample(state)
                            self.assertEqual(result[0].reward, {"score": 1.0})
                            continue
                        owner = asyncio.create_task(loop.generate_sample(state))
                        while actor.judge_payload.remote.call_count == 0:
                            if owner.done():
                                await owner
                            await asyncio.sleep(0)
                        owner.cancel()
                        with self.assertRaises(asyncio.CancelledError):
                            await owner
                        cancel.assert_called_once_with(ref, force=False, recursive=False)
                        kill.assert_not_called()
                self.assertEqual(actor.judge_payload.remote.call_count, 1)
                self.assertEqual(set(released), {str(index) for index in range(len(variants))})
                self.assertEqual(released, [str(index) for index in range(len(variants))])
                self.assertEqual(settled, released)

        with ThreadPoolExecutor(max_workers=1) as executor:
            asyncio.run(scenario(executor))

    def test_composed_judger_single_branch_from_data_source(self):
        judger = self._build_composed_judger_config().build()
        rollout_state = asyncio.run(judger.judge(self._make_rollout_state("correctness")))

        self.assertEqual(rollout_state.reward["score"], 1.0)
        self.assertEqual(rollout_state.reward["source"], "a")

    def test_composed_judger_batch_single_branch_from_data_source(self):
        from xtuner.v1.rl.judger import ComposedJudger, Judger

        class BatchJudger(Judger):
            async def judge_payload(self, payload):
                if isinstance(payload, list):
                    return [{"score": 1.0, "source": "a"} for _ in payload]
                return {"score": 1.0, "source": "a"}

        judger = ComposedJudger(branches={"correctness": BatchJudger()})
        rollout_states = [
            self._make_rollout_state("correctness"),
            self._make_rollout_state("correctness"),
        ]

        rollout_states = asyncio.run(judger.batch_judge(rollout_states))

        self.assertEqual([state.reward["score"] for state in rollout_states], [1.0, 1.0])
        self.assertEqual([state.reward["source"] for state in rollout_states], ["a", "a"])

    def test_composed_judger_rejects_base_judger_only_branch(self):
        from xtuner.v1.rl.judger import BaseJudger, ComposedJudger

        class JudgeOnlyJudger(BaseJudger):
            async def judge(self, rollout_state):
                rollout_state.reward = {"score": 2.0, "source": "judge"}
                return rollout_state

        with self.assertRaisesRegex(TypeError, "must inherit Judger, not only BaseJudger"):
            ComposedJudger(branches={"custom": JudgeOnlyJudger()})

    def test_native_judger_batch_judge_not_supported(self):
        from xtuner.v1.rl.judger import JudgerConfig

        judger = JudgerConfig(judger_name="native", reward_handler=lambda **kwargs: {"score": 1.0}).build()

        with self.assertRaisesRegex(NotImplementedError, "does not support batch_judge"):
            asyncio.run(judger.batch_judge([self._make_rollout_state("correctness")]))

    def test_remote_judger_preserves_driver_side_judger_contract(self):
        from xtuner.v1.rl.judger import Judger, RemoteJudger

        class CustomJudger(Judger):
            def preprocess(self, rollout_state):
                return {"custom_value": rollout_state.extra_fields["custom_value"]}

            def postprocess(self, rollout_state, output):
                rollout_state.reward = {
                    "score": output["raw_score"],
                    "postprocessed": True,
                }
                return rollout_state

        class RemoteMethod:
            def __init__(self):
                self.payload = None

            async def remote(self, payload):
                self.payload = payload
                return {"raw_score": payload["custom_value"]}

        class FakeActor:
            def __init__(self):
                self.judge_payload = RemoteMethod()

        actor = FakeActor()
        judger = RemoteJudger(
            actor=actor,
            judger_name="remote_custom_contract",
            preprocess_judger=CustomJudger(),
        )
        rollout_state = self._make_rollout_state("correctness")
        rollout_state.extra_fields["custom_value"] = 7

        judged_state = asyncio.run(judger.judge(rollout_state))

        self.assertEqual(actor.judge_payload.payload, {"custom_value": 7})
        self.assertEqual(judged_state.reward, {"score": 7, "postprocessed": True})

    def test_composed_judger_pool_preserves_branch_contract_and_routing(self):
        from xtuner.v1.rl.judger import ComposedJudger, Judger, JudgerPool, RemoteJudger

        class CustomJudger(Judger):
            def preprocess(self, rollout_state):
                return {
                    "response": rollout_state.response,
                    "reward_model": rollout_state.reward_model,
                    "finish_reason": rollout_state.finish_reason,
                    "extra_fields": rollout_state.extra_fields,
                }

            def postprocess(self, rollout_state, output):
                rollout_state.reward = {
                    "score": output["raw_score"],
                    "postprocessed": True,
                }
                return rollout_state

        class RemoteMethod:
            def __init__(self):
                self.payload = None

            async def remote(self, payload):
                self.payload = payload
                return {"raw_score": payload["extra_fields"]["expected_score"]}

        class FakeActor:
            def __init__(self):
                self.judge_payload = RemoteMethod()

        branch_judger = CustomJudger()
        actors = [FakeActor(), FakeActor()]
        replicas = [
            RemoteJudger(
                actor=actor,
                judger_name="remote_custom_contract",
                preprocess_judger=branch_judger,
            )
            for actor in actors
        ]
        judger = ComposedJudger(
            branches={
                "biology": JudgerPool(
                    replicas=replicas,
                    judger_name="biology",
                )
            }
        )
        rollout_states = [self._make_rollout_state("biology"), self._make_rollout_state("biology")]
        for expected_score, rollout_state in enumerate(rollout_states, start=1):
            rollout_state.finish_reason = "stop"
            rollout_state.extra_fields = {
                "expected_score": expected_score,
                "task_name": "MCC",
            }

        async def judge_all():
            return [await judger.judge(state) for state in rollout_states]

        judged_states = asyncio.run(judge_all())

        for expected_score, (actor, state) in enumerate(zip(actors, judged_states), start=1):
            self.assertEqual(
                actor.judge_payload.payload,
                {
                    "response": state.response,
                    "reward_model": state.reward_model,
                    "finish_reason": "stop",
                    "extra_fields": {
                        "expected_score": expected_score,
                        "task_name": "MCC",
                    },
                },
            )
            self.assertEqual(state.reward, {"score": expected_score, "postprocessed": True})

    def test_composed_judger_config(self):
        def merge_fn(original, judged):
            original.reward = {
                "correctness": judged["correctness"]["score"],
                "format": judged["format"]["score"],
            }
            return original

        judger = self._build_composed_judger_config(merge_fn=merge_fn).build()
        rollout_state = self._make_rollout_state({"correctness": 1.0, "format": 1.0})
        rollout_state = asyncio.run(judger.judge(rollout_state))

        self.assertEqual(rollout_state.reward["correctness"], 1.0)
        self.assertEqual(rollout_state.reward["format"], 0.25)

    def test_composed_judger_requires_merge_fn_for_multiple_branches(self):
        judger = self._build_composed_judger_config().build()
        rollout_state = self._make_rollout_state({"correctness": 1.0, "format": 1.0})

        with self.assertRaisesRegex(ValueError, "merge_fn is not provided"):
            asyncio.run(judger.judge(rollout_state))

    def test_composed_judger_data_source_validation(self):
        judger = self._build_composed_judger_config().build()

        with self.assertRaisesRegex(ValueError, "requires rollout_state.data_source"):
            asyncio.run(judger.judge(self._make_rollout_state(None)))

        with self.assertRaisesRegex(KeyError, "Unknown judger branch"):
            asyncio.run(judger.judge(self._make_rollout_state("unknown")))

        with self.assertRaisesRegex(ValueError, "must contain at least one judger branch"):
            asyncio.run(judger.judge(self._make_rollout_state({})))

        with self.assertRaisesRegex(KeyError, "Unknown judger branch"):
            asyncio.run(judger.judge(self._make_rollout_state({"unknown": 1.0})))


class TestJudgerController(unittest.TestCase):
    def setUp(self):
        ray.init(num_cpus=80, ignore_reinit_error=True)
        set_cpu_resource_manager(CPUResourceManager(accelerator_placement_groups=None))
        self.temp_dir = tempfile.TemporaryDirectory()
        self.worker_log_dir = os.path.join(self.temp_dir.name, "work_dirs")

    def tearDown(self):
        clear_cpu_resource_manager()
        ray.shutdown()
        self.temp_dir.cleanup()

    async def _judger_batch(self, judger_router, states):
        return await asyncio.gather(*(judger_router.judge(s) for s in states))

    @unittest.skipUnless(
        VERL_ROLLOUT_DATA_PATH and os.path.exists(VERL_ROLLOUT_DATA_PATH),
        "requires VERL_ROLLOUT_DATA_PATH",
    )
    def test_gsm8k_judger(self):
        from xtuner.v1.rl.judger.gsm8k import GSM8KJudgerConfig

        gsm8k_judger_config = GSM8KJudgerConfig(
            judger_name="openai/gsm8k",
            cpu_resources=CPUResourcesConfig(num_workers=1, num_cpus_per_worker=1),
        )
        # Test Case 1: NativeJudger
        native_judger = GSM8KJudgerConfig(judger_name="openai/gsm8k").build()
        res1 = asyncio.run(native_judger.judge(FAKE_JUDGER_INPUT_ITEM))
        self.assertEqual(res1.reward["score"], 1.0)

        # Test Case 2: remote judger
        native_judger_actors = gsm8k_judger_config.build()
        res2 = asyncio.run(native_judger_actors.judge(FAKE_JUDGER_INPUT_ITEM))
        self.assertEqual(res2.reward["score"], 1.0)
        del native_judger_actors

        # Test Case 3: JudgerPool + 一批数据的分数是否正确
        judger_router = gsm8k_judger_config.build()
        states, history_reward = construct_gsm8k_judger_data(VERL_ROLLOUT_DATA_PATH)
        rollout_states = asyncio.run(self._judger_batch(judger_router, states))
        rewards = [s.reward["score"] for s in rollout_states]
        expected_avg_score = np.mean(history_reward)
        self.assertEqual(round(np.mean(rewards), 4), round(expected_avg_score, 4))

    @unittest.skipUnless(
        MODEL_PATH and DAPO_DATA_PATH and os.path.exists(DAPO_DATA_PATH),
        "requires ROLLOUT_MODEL_PATH and ROLLOUT_DAPO_DATA_PATH",
    )
    def test_dapo_batch_judge_score(self):
        # 测试 dapo judger + 1 个实例池 的评判分数是否正确
        from transformers import AutoTokenizer
        from xtuner.v1.rl.judger.dapo_math import DapoMathJudgerConfig
        from xtuner.v1.utils.rl_test_utils import get_eos_token

        # 构建数据
        states, history_reward = construct_geo3k_dapo_judger_data(DAPO_DATA_PATH)
        tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
        eos_token = get_eos_token(MODEL_PATH)
        eos_token_str = tokenizer.convert_ids_to_tokens(eos_token)
        # 定义 Judger Config
        config = DapoMathJudgerConfig(
            judger_name="dapo_math",
            cpu_resources=CPUResourcesConfig(num_workers=1, num_cpus_per_worker=1),
            eos_token=eos_token_str,
            enable_overlong_buffer=True,
            max_response_len=32768,
            overlong_buffer_len=4096,
            overlong_penalty_factor=1.0,
            tokenizer=tokenizer,
        )
        router = config.build()
        rollout_states = asyncio.run(self._judger_batch(router, states))
        rewards = [s.reward["score"] for s in rollout_states]
        expected_avg_score = np.mean(history_reward)
        self.assertEqual(round(np.mean(rewards), 4), round(expected_avg_score, 4))

    @unittest.skipUnless(
        VERL_ROLLOUT_DATA_PATH and os.path.exists(VERL_ROLLOUT_DATA_PATH),
        "requires VERL_ROLLOUT_DATA_PATH",
    )
    def test_multi_judger_router(self):
        from xtuner.v1.rl.judger.gsm8k import GSM8KJudgerConfig

        gsm8k_config_1 = GSM8KJudgerConfig(
            judger_name="openai/gsm8k_1",
            cpu_resources=CPUResourcesConfig(num_workers=2, num_cpus_per_worker=1),
        )
        gsm8k_config_2 = GSM8KJudgerConfig(
            judger_name="openai/gsm8k_2",
            cpu_resources=CPUResourcesConfig(num_workers=8, num_cpus_per_worker=2),
        )

        gsm8k_router_1 = gsm8k_config_1.build()
        gsm8k_router_2 = gsm8k_config_2.build()

        states, history_reward = construct_gsm8k_judger_data(VERL_ROLLOUT_DATA_PATH)
        gsm8k_results_1 = asyncio.run(self._judger_batch(gsm8k_router_1, states))
        gsm8k_results_2 = asyncio.run(self._judger_batch(gsm8k_router_2, states))

        gsm8k_rewards_1 = [s.reward["score"] for s in gsm8k_results_1]
        gsm8k_rewards_2 = [s.reward["score"] for s in gsm8k_results_2]

        expected_avg_score = np.mean(history_reward)
        self.assertEqual(round(np.mean(gsm8k_rewards_1), 4), round(expected_avg_score, 4))
        self.assertEqual(round(np.mean(gsm8k_rewards_2), 4), round(expected_avg_score, 4))
        self.assertEqual(len(gsm8k_router_1.get_worker_status()), 2)
        self.assertEqual(len(gsm8k_router_2.get_worker_status()), 8)

    def test_gsm8k_remote_judger(self):
        # 测试输入remote_url时 + 1个实例 + 裸的NativeJudger的评判分数是否正确
        from xtuner.v1.utils.rl_test_utils import GSM8KRemoteJudgerConfig, JudgerServer

        server = JudgerServer(port=8018)
        server.start()
        try:
            remote_judger_config = GSM8KRemoteJudgerConfig(judger_name="openai/gsm8k", reward_handler=server.url)
            native_remote_judger = remote_judger_config.build()
            res = asyncio.run(native_remote_judger.judge(FAKE_JUDGER_INPUT_ITEM))
            self.assertEqual(res.reward["score"], 1.0)
        finally:
            server.stop()


if __name__ == "__main__":
    unittest.main()
