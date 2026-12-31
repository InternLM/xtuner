from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from xtuner.v1.float8.config import Float8Config, ScalingGranularity
from xtuner.v1.float8.fsdp_utils import _RL_FP8_QUANTIZE_IN_BF16_ENV
from xtuner.v1.rl.trainer.worker import (
    WorkerConfig,
    _build_training_worker_runtime_env_vars,
)


def _dummy_worker_cfg(*, model_cfg, critic_cfg=None):
    return SimpleNamespace(model_cfg=model_cfg, critic_cfg=critic_cfg)


def test_runtime_env_vars_omits_rl_fp8_roundtrip_without_fp8(monkeypatch):
    monkeypatch.delenv(_RL_FP8_QUANTIZE_IN_BF16_ENV, raising=False)
    for model_cfg in (
        SimpleNamespace(float8_cfg=None),
        SimpleNamespace(float8_cfg=Float8Config()),
        SimpleNamespace(text_config=SimpleNamespace(float8_cfg=None)),
    ):
        env_vars = _build_training_worker_runtime_env_vars(_dummy_worker_cfg(model_cfg=model_cfg))
        assert _RL_FP8_QUANTIZE_IN_BF16_ENV not in env_vars


def test_runtime_env_vars_defaults_rl_fp8_roundtrip_for_moe_fp8(monkeypatch):
    monkeypatch.delenv(_RL_FP8_QUANTIZE_IN_BF16_ENV, raising=False)
    model_cfg = SimpleNamespace(
        float8_cfg=Float8Config(
            scaling_granularity_gemm=None,
            scaling_granularity_grouped_gemm=ScalingGranularity.TILEWISE,
        )
    )
    env_vars = _build_training_worker_runtime_env_vars(_dummy_worker_cfg(model_cfg=model_cfg))
    assert env_vars[_RL_FP8_QUANTIZE_IN_BF16_ENV] == "1"


def test_runtime_env_vars_defaults_rl_fp8_roundtrip_for_compose_and_critic_fp8(monkeypatch):
    monkeypatch.delenv(_RL_FP8_QUANTIZE_IN_BF16_ENV, raising=False)
    fp8_cfg = Float8Config(
        scaling_granularity_gemm=None,
        scaling_granularity_grouped_gemm=ScalingGranularity.TILEWISE,
    )
    compose_cfg = _dummy_worker_cfg(model_cfg=SimpleNamespace(text_config=SimpleNamespace(float8_cfg=fp8_cfg)))
    assert _build_training_worker_runtime_env_vars(compose_cfg)[_RL_FP8_QUANTIZE_IN_BF16_ENV] == "1"

    critic_fp8_cfg = _dummy_worker_cfg(
        model_cfg=SimpleNamespace(float8_cfg=None),
        critic_cfg=SimpleNamespace(model_cfg=SimpleNamespace(float8_cfg=fp8_cfg)),
    )
    assert _build_training_worker_runtime_env_vars(critic_fp8_cfg)[_RL_FP8_QUANTIZE_IN_BF16_ENV] == "1"


def test_runtime_env_vars_respects_explicit_driver_env_override(monkeypatch):
    monkeypatch.setenv(_RL_FP8_QUANTIZE_IN_BF16_ENV, "0")
    model_cfg = SimpleNamespace(float8_cfg=Float8Config(scaling_granularity_grouped_gemm=ScalingGranularity.TILEWISE))
    env_vars = _build_training_worker_runtime_env_vars(_dummy_worker_cfg(model_cfg=model_cfg))
    assert env_vars[_RL_FP8_QUANTIZE_IN_BF16_ENV] == "0"


def test_runtime_env_vars_respects_ray_job_runtime_env_override(monkeypatch):
    monkeypatch.delenv(_RL_FP8_QUANTIZE_IN_BF16_ENV, raising=False)
    model_cfg = SimpleNamespace(float8_cfg=Float8Config(scaling_granularity_grouped_gemm=ScalingGranularity.TILEWISE))
    fake_ctx = SimpleNamespace(runtime_env=SimpleNamespace(env_vars=lambda: {_RL_FP8_QUANTIZE_IN_BF16_ENV: "0"}))
    with (
        patch("xtuner.v1.rl.trainer.worker.ray.is_initialized", return_value=True),
        patch("xtuner.v1.rl.trainer.worker.ray.get_runtime_context", return_value=fake_ctx),
    ):
        env_vars = _build_training_worker_runtime_env_vars(_dummy_worker_cfg(model_cfg=model_cfg))
    assert env_vars[_RL_FP8_QUANTIZE_IN_BF16_ENV] == "0"


def test_worker_config_build_passes_default_rl_fp8_env_to_ray_remote(monkeypatch):
    monkeypatch.delenv(_RL_FP8_QUANTIZE_IN_BF16_ENV, raising=False)
    model_cfg = SimpleNamespace(float8_cfg=Float8Config(scaling_granularity_grouped_gemm=ScalingGranularity.TILEWISE))
    worker_cfg = _dummy_worker_cfg(model_cfg=model_cfg)
    captured: dict = {}

    def fake_ray_remote(*, runtime_env):
        captured["runtime_env"] = runtime_env
        return lambda cls: cls

    fake_worker = MagicMock()
    with (
        patch("xtuner.v1.rl.trainer.worker.ray.is_initialized", return_value=False),
        patch("xtuner.v1.rl.trainer.worker.ray.remote", side_effect=fake_ray_remote),
        patch("xtuner.v1.rl.trainer.worker.ray.wait", return_value=([], [])),
        patch(
            "xtuner.v1.rl.utils.AutoAcceleratorWorkers.from_placement_group",
            return_value=([fake_worker], None),
        ),
        patch("xtuner.v1.rl.trainer.controller.TrainingController", return_value=MagicMock()),
    ):
        WorkerConfig.build(worker_cfg, placement_group=MagicMock())

    assert captured["runtime_env"]["env_vars"][_RL_FP8_QUANTIZE_IN_BF16_ENV] == "1"
