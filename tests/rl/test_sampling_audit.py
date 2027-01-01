"""TestSamplingAudit
- test_attribution
- test_journal
"""

from xtuner.v1.data_proto.rl_data import RolloutState
from xtuner.v1.rl.observability.sampling import SamplingAudit, observe_answer, sample_group


class TestSamplingAudit:
    """跨进程和重试的独立作答统计。"""

    def test_attribution(self, tmp_path):
        # 不依赖到达顺序，不把等待、旧叶或取消调度算作执行。
        audit = SamplingAudit()

        def add(kind, index=0, **data):
            audit.add(
                dict(
                    event_id=str((kind, index, data)),
                    event=kind,
                    sample_group_id="g",
                    trial_id="t",
                    attempt_index=index,
                    session_id=str(index),
                    data=data,
                )
            )

        add("group_sampled", trial_ids=["t"])
        add("answer_finished", score=0)
        add("model_request", 1, generated_tokens=17, request_id="x")
        add("admission_decided", 1, stage="group", accepted=False, reason="same_reward")
        for i in [1, 0, 1]:
            add("attempt_started", i)
            add("attempt_finished", i, duration_s=7)
        add("collection_started", 1, collect_index=0)
        add("collection_wait", 1, collect_index=0)
        add("retry_scheduled", 1, scope="collection", code="transport")
        stats = audit.metrics()
        assert stats["retry/filtered_extra"] == stats["retry/recovered"] == 1
        assert stats["retry/all_generated_tokens"] == 17
        assert stats["retry/collection_retries"] == 0
        assert stats["retry/all_wall_seconds"] == 7

    def test_journal(self, tmp_path):
        # 从真实 JSONL 增量读取，包括零次执行就结束的作答。
        states = [RolloutState(message=[], group_id=0, rollout_id=i) for i in range(2)]
        sample_group(tmp_path, "run", "task", states)
        audit = SamplingAudit()
        assert audit.read(tmp_path)["retry/unfinished"] == 2
        for state in states:
            with observe_answer(state) as result:
                result["status"] = "not_dispatched"
        assert audit.read(tmp_path)["retry/unfinished"] == 0
        assert audit.read(tmp_path)["retry/slots"] == 2
