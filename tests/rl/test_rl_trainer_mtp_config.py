"""Validate rollout/train MTP compatibility without starting training workers."""

import pytest
from pydantic import ValidationError

from xtuner.v1.config import AdamWConfig, FSDPConfig, LRConfig
from xtuner.v1.model.compose.qwen3_5.qwen3_5_config import Qwen3_5_VLMoE35BA3Config
from xtuner.v1.module.mtp import MTPConfig
from xtuner.v1.rl.agent_loop_manager import AgentLoopManagerConfig
from xtuner.v1.rl.loss import GRPOLossConfig
from xtuner.v1.rl.rollout.worker import RolloutConfig
from xtuner.v1.rl.trainer import WorkerConfig
from xtuner.v1.train.rl_trainer import BaseRLTrainerConfig


def _trainer_config(tmp_path, monkeypatch, multimodal, mtp_config, algorithm):
    monkeypatch.setenv("XTUNER_USE_LMDEPLOY", "1")
    monkeypatch.setenv("XTUNER_USE_SGLANG", "0")
    monkeypatch.setenv("XTUNER_USE_VLLM", "0")
    model_cfg = Qwen3_5_VLMoE35BA3Config()
    model_cfg.text_config.mtp_config = mtp_config
    if not multimodal:
        model_cfg = model_cfg.text_config
    return BaseRLTrainerConfig(
        train_worker_cfg=WorkerConfig(
            model_cfg=model_cfg,
            optim_cfg=AdamWConfig(),
            loss_cfg=GRPOLossConfig(policy_loss_cfg={"loss_type": "vanilla"}),
            lr_cfg=LRConfig(),
            fsdp_cfg=FSDPConfig(),
            load_from=tmp_path,
            pack_max_length=128,
        ),
        rollout_config=RolloutConfig(
            model_path=tmp_path,
            context_length=128,
            worker_log_dir=tmp_path / "rollout",
            extra_rollout_config={
                "lmdeploy_speculative_algorithm": algorithm,
                "lmdeploy_speculative_num_draft_tokens": 3,
            },
        ),
        tokenizer_path=tmp_path,
        load_from=tmp_path,
        agent_loop_manager_cfg=AgentLoopManagerConfig(tasks=[]),
        total_train_steps=1,
        train_batch_size=1,
    )


@pytest.mark.parametrize("multimodal", [False, True])
@pytest.mark.parametrize("mtp_config", [None, MTPConfig(num_layers=0)])
@pytest.mark.parametrize("algorithm", ["deepseek_mtp", "hy3_mtp", "qwen3_5_mtp"])
def test_rollout_mtp_requires_training_mtp(tmp_path, monkeypatch, multimodal, mtp_config, algorithm):
    with pytest.raises(ValidationError, match="Rollout MTP .* requires training-side mtp_config"):
        _trainer_config(tmp_path, monkeypatch, multimodal, mtp_config, algorithm)


@pytest.mark.parametrize("multimodal", [False, True])
@pytest.mark.parametrize("frozen", [False, True])
def test_rollout_mtp_accepts_trainable_or_frozen_mtp(tmp_path, monkeypatch, multimodal, frozen):
    _trainer_config(tmp_path, monkeypatch, multimodal, MTPConfig(num_layers=1, frozen=frozen), "qwen3_5_mtp")


@pytest.mark.parametrize("algorithm", [None, "eagle", "eagle3", "dflash"])
def test_rollout_without_mtp_does_not_require_training_mtp(tmp_path, monkeypatch, algorithm):
    _trainer_config(tmp_path, monkeypatch, False, None, algorithm)


@pytest.mark.parametrize("algorithm", ["QWEN3_5_MTP", "invalid_mtp", 1])
def test_unknown_algorithm_does_not_trigger_training_mtp_check(tmp_path, monkeypatch, algorithm):
    # LMDeploy owns algorithm validation; these are not registered MTP methods.
    _trainer_config(tmp_path, monkeypatch, False, None, algorithm)
