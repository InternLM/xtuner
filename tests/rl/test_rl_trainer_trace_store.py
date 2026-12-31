from tempfile import TemporaryDirectory

import pytest
import ray

from xtuner.v1.rl.rollout.trace_store import get_existing_store, get_store
from xtuner.v1.train.cli.rl import main
from xtuner.v1.utils import Config


@pytest.mark.parametrize("entry", ["cli", "python"])
@pytest.mark.parametrize("mode", ["full", "debug_rollout", "debug_train"])
def test_trainer_bootstraps_trace_store_only_for_online_rollouts(tmp_path, entry, mode):
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text('{"model_type": "qwen3"}')
    config = tmp_path / "trainer.py"
    config.write_text(
        f"""
from xtuner.v1.config import AdamWConfig, FSDPConfig, LRConfig
from xtuner.v1.data_proto.rl_data import SampleParams
from xtuner.v1.datasets.config import DataloaderConfig
from xtuner.v1.model.dense.qwen3 import Qwen3Dense4BConfig
from xtuner.v1.rl.agent_loop import SingleTurnAgentLoopConfig
from xtuner.v1.rl.agent_loop_manager import AgentLoopManagerConfig, SamplerConfig
from xtuner.v1.rl.loss import GRPOLossConfig
from xtuner.v1.rl.rollout.worker import RolloutConfig
from xtuner.v1.rl.trainer import WorkerConfig
from xtuner.v1.rl.utils import AcceleratorResourcesConfig
from xtuner.v1.train.rl_trainer import RLColocateTrainerConfig

model = {str(model)!r}
trainer = RLColocateTrainerConfig(
    resources=AcceleratorResourcesConfig(num_workers=1),
    train_worker_cfg=WorkerConfig(
        model_cfg=Qwen3Dense4BConfig(),
        optim_cfg=AdamWConfig(lr=1e-6, weight_decay=0.0),
        loss_cfg=GRPOLossConfig(policy_loss_cfg=dict(loss_type="vanilla", cliprange_low=0.2, cliprange_high=0.2)),
        lr_cfg=LRConfig(lr_type="constant", warmup_ratio=0.0, lr_min=1e-6),
        fsdp_cfg=FSDPConfig(),
        load_from=model,
        pack_max_length=256,
    ),
    rollout_config=RolloutConfig(model_path=model, tokenizer_path=model, model_name="qwen3", context_length=256, trace_store_matcher="claude_code"),
    agent_loop_manager_cfg=AgentLoopManagerConfig(tasks=dict(
        task_name="test",
        agent_loop_config=SingleTurnAgentLoopConfig(hf_checkpoint=model, sample_params=SampleParams(max_tokens=2)),
        sampler_config=SamplerConfig(dataloader_cfg=DataloaderConfig()),
    )),
    tokenizer_path=model,
    load_from=model,
    train_batch_size=1,
    total_train_steps=1,
    enable_evaluate=False,
    work_dir={str(tmp_path / "work")!r},
    exp_tracker="jsonl",
    debug_rollout={mode == "debug_rollout"},
    debug_train={mode == "debug_train"},
    debug_rollout_dir={str(tmp_path / "rollouts")!r},
)
"""
    )

    with TemporaryDirectory(prefix="xt-store-") as ray_dir:
        ray.init(address="local", num_cpus=2, num_gpus=0, include_dashboard=False, _temp_dir=ray_dir)
        try:
            assert get_existing_store() is None
            # 本地 CPU 集群在申请训练 GPU 时退出，之前已走过真实的 driver 初始化。
            with pytest.raises(AssertionError, match="Not enough available GPUS"):
                if entry == "cli":
                    main(config=config)
                else:
                    Config.fromfile(config).trainer.build()

            store = get_existing_store()
            if mode == "debug_train":
                assert store is None
            else:
                assert store is not None
                assert ray.get(store.get_matcher_name.remote(), timeout=30) == "claude_code"
                assert ray.get(store.list_sessions.remote(), timeout=30) == []
                with pytest.raises(ValueError, match="already initialized with matcher='claude_code'"):
                    get_store(matcher="strict")
        finally:
            ray.shutdown()
            get_existing_store()


def test_get_store_matcher_singleton_and_fail_fast_conflict():
    with TemporaryDirectory(prefix="xt-store-matcher-") as ray_dir:
        ray.init(address="local", num_cpus=1, num_gpus=0, include_dashboard=False, _temp_dir=ray_dir)
        try:
            handle = get_store(matcher="claude_code")
            assert ray.get(handle.get_matcher_name.remote(), timeout=30) == "claude_code"
            assert ray.get(get_store().get_matcher_name.remote(), timeout=30) == "claude_code"
            assert ray.get(get_store(matcher="claude_code").get_matcher_name.remote(), timeout=30) == "claude_code"
            with pytest.raises(ValueError, match="already initialized with matcher='claude_code'"):
                get_store(matcher="strict")
            with pytest.raises(ValueError, match="Unknown message matcher alias"):
                get_store(matcher="unknown")  # type: ignore[arg-type]
        finally:
            ray.shutdown()
            get_existing_store()
