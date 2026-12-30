# Copyright (c) OpenMMLab. All rights reserved.
"""Tests for LMDeploy rollout server configuration.

- TestLMDeployPrefixCaching
  - test_legacy_engine_accepts_default_ssm_settings
  - test_legacy_engine_accepts_disabled_ssm_controls
  - test_legacy_engine_warns_about_all_five_ignored_options
  - test_partial_engine_accepts_supported_ssm_setting
  - test_partial_engine_warns_only_about_ignored_options
  - test_supported_engine_receives_rollout_defaults
  - test_supported_engine_receives_all_five_settings
- TestLMDeployLanguageModelOnly
  - test_language_model_only_reaches_pytorch_engine_config
  - test_language_model_only_defaults_to_false
- TestLMDeployGenerationConfig
  - test_defaults_generation_config_to_lmdeploy
  - test_respects_explicit_generation_config_override
  - test_wrapper_strips_generation_config_for_legacy_serve_without_mutating_namespace
  - test_wrapper_forwards_generation_config_when_serve_accepts_it
"""

import importlib
import json
from argparse import Namespace
from dataclasses import dataclass
from pathlib import Path

import pytest

from xtuner.v1.rl.rollout.lmdeploy import LMDeployWorker, _model_dir_declares_custom_code, run_lmdeploy_server_wrapper
from xtuner.v1.rl.rollout.worker import RolloutConfig
from xtuner.v1.utils import get_logger


pytest.importorskip("lmdeploy")


@pytest.fixture(autouse=True)
def _select_lmdeploy_backend(monkeypatch):
    monkeypatch.delenv("XTUNER_USE_SGLANG", raising=False)
    monkeypatch.delenv("XTUNER_USE_VLLM", raising=False)
    monkeypatch.setenv("XTUNER_USE_LMDEPLOY", "1")


class _StubLaunchSpec:
    placement_group_bundle_idxs = [0, 1]


@dataclass(kw_only=True)
class _LegacyPytorchEngineConfig:
    tp: int
    ep: int
    dp: int
    dp_rank: int
    max_batch_size: int
    empty_init: bool
    distributed_executor_backend: str
    mp_engine_backend: str
    device_type: str
    logprobs_mode: str
    session_len: int | None
    model_format: str | None
    cache_max_entry_count: float
    enable_prefix_caching: bool = False


@dataclass(kw_only=True)
class _PartialPytorchEngineConfig(_LegacyPytorchEngineConfig):
    prefix_cache_state_budget: int
    prefill_save_alignment: int = 256


@dataclass(kw_only=True)
class _SupportedPytorchEngineConfig(_PartialPytorchEngineConfig):
    prefill_save_alignment: int = 1024
    prefix_cache_decode_save_first: bool = False
    prefix_cache_decode_state_interval: int = 0
    prefill_save_last_only: bool = False


def _write_tokenizer_config(directory: Path, with_auto_map: bool) -> str:
    directory.mkdir(parents=True, exist_ok=True)
    config = {"tokenizer_class": "Glm5Tokenizer"} if with_auto_map else {"tokenizer_class": "PreTrainedTokenizerFast"}
    if with_auto_map:
        config["auto_map"] = {"AutoTokenizer": ["tokenization_glm5.Glm5Tokenizer"]}
    (directory / "tokenizer_config.json").write_text(json.dumps(config))
    return str(directory)


def _server_config(tmp_path: Path, with_auto_map: bool, extra: dict | None = None, **rollout_options) -> Namespace:
    model_path = _write_tokenizer_config(tmp_path / ("custom" if with_auto_map else "stock"), with_auto_map)
    worker = LMDeployWorker.__new__(LMDeployWorker)
    worker.config = RolloutConfig(
        model_path=model_path,
        context_length=128,
        rollout_max_batch_size_per_instance=1,
        extra_rollout_config={"lmdeploy_backend": "turbomind", **(extra or {})},
        **rollout_options,
    )
    worker.model_name = "test-model"
    worker.host = "127.0.0.1"
    worker.server_port = 12345
    worker.api_keys = None
    worker.accelerator = "GPU"
    worker.server_launch_spec = _StubLaunchSpec()
    return worker._transform_rollout_config_to_server_configs()


def test_detection_reads_auto_map(tmp_path):
    custom = _write_tokenizer_config(tmp_path / "custom", with_auto_map=True)
    stock = _write_tokenizer_config(tmp_path / "stock", with_auto_map=False)
    assert _model_dir_declares_custom_code(custom) is True
    assert _model_dir_declares_custom_code(stock) is False
    assert _model_dir_declares_custom_code(tmp_path / "missing") is False


def test_trust_remote_code_follows_auto_map_declaration(tmp_path):
    assert _server_config(tmp_path, with_auto_map=True).trust_remote_code is True
    assert _server_config(tmp_path, with_auto_map=False).trust_remote_code is False


def test_trust_remote_code_override_wins_both_ways(tmp_path):
    opt_out = _server_config(tmp_path, with_auto_map=True, extra={"lmdeploy_trust_remote_code": False})
    opt_in = _server_config(tmp_path, with_auto_map=False, extra={"lmdeploy_trust_remote_code": True})
    assert opt_out.trust_remote_code is False
    assert opt_in.trust_remote_code is True


class TestLMDeployPrefixCaching:
    @pytest.fixture
    def logged_warnings(self):
        messages = []
        logger = get_logger()
        sink = logger.add(messages.append, level="WARNING", format="{message}")
        try:
            yield messages
        finally:
            logger.remove(sink)

    @pytest.fixture(autouse=True)
    def _stub_ray_placement(self, monkeypatch):
        monkeypatch.setattr("ray.get_runtime_context", lambda: Namespace(namespace="test"))
        monkeypatch.setattr("ray.util.get_current_placement_group", lambda: None)
        monkeypatch.setattr("xtuner.v1.rl.rollout.lmdeploy.placement_group_table", lambda _: {"name": "test"})

    @pytest.mark.parametrize("enabled", [False, True])
    def test_legacy_engine_accepts_default_ssm_settings(self, tmp_path, monkeypatch, enabled):
        monkeypatch.setattr("lmdeploy.messages.PytorchEngineConfig", _LegacyPytorchEngineConfig)
        server = _server_config(
            tmp_path, with_auto_map=False, extra={"lmdeploy_backend": "pytorch"}, enable_prefix_caching=enabled
        )
        assert server.backend_config.enable_prefix_caching is enabled

    def test_legacy_engine_accepts_disabled_ssm_controls(self, tmp_path, monkeypatch):
        monkeypatch.setattr("lmdeploy.messages.PytorchEngineConfig", _LegacyPytorchEngineConfig)
        server = _server_config(
            tmp_path,
            with_auto_map=False,
            extra={"lmdeploy_backend": "pytorch"},
            enable_prefix_caching=True,
            prefix_cache_state_budget=0,
            prefill_save_last_only=False,
            prefix_cache_decode_save_first=False,
            prefix_cache_decode_state_interval=0,
        )
        assert server.backend_config.enable_prefix_caching is True

    def test_legacy_engine_warns_about_all_five_ignored_options(self, tmp_path, monkeypatch, logged_warnings):
        monkeypatch.setattr("lmdeploy.messages.PytorchEngineConfig", _LegacyPytorchEngineConfig)
        server = _server_config(
            tmp_path, False, {"lmdeploy_backend": "pytorch"}, enable_prefix_caching=True, prefill_save_alignment=1024
        )
        assert server.backend_config.enable_prefix_caching is True
        (warning,) = logged_warnings
        assert "prefill_save_alignment=1024 (explicit)" in warning
        assert "prefill_save_last_only=True (rollout default)" in warning
        assert "prefix_cache_decode_save_first=True (rollout default)" in warning
        assert "prefix_cache_decode_state_interval=1024 (rollout default)" in warning
        assert "prefix_cache_state_budget=0 (rollout default)" in warning

    def test_partial_engine_accepts_supported_ssm_setting(self, tmp_path, monkeypatch):
        monkeypatch.setattr("lmdeploy.messages.PytorchEngineConfig", _PartialPytorchEngineConfig)
        server = _server_config(
            tmp_path, with_auto_map=False, extra={"lmdeploy_backend": "pytorch"}, prefix_cache_state_budget=3
        )
        assert server.backend_config.prefix_cache_state_budget == 3
        assert server.backend_config.prefill_save_alignment == 64

    def test_partial_engine_warns_only_about_ignored_options(self, tmp_path, monkeypatch, logged_warnings):
        monkeypatch.setattr("lmdeploy.messages.PytorchEngineConfig", _PartialPytorchEngineConfig)
        server = _server_config(
            tmp_path,
            False,
            {"lmdeploy_backend": "pytorch"},
            prefix_cache_state_budget=3,
            prefix_cache_decode_save_first=True,
            prefix_cache_decode_state_interval=0,
        )
        assert server.backend_config.prefix_cache_state_budget == 3
        (warning,) = logged_warnings
        assert "prefix_cache_decode_save_first=True (explicit)" in warning
        assert "prefix_cache_decode_state_interval=0 (explicit)" in warning
        assert "prefill_save_last_only=True (rollout default)" in warning
        assert "prefix_cache_state_budget" not in warning
        assert "prefill_save_alignment" not in warning

    @pytest.mark.parametrize("enabled", [False, True])
    def test_supported_engine_receives_rollout_defaults(self, tmp_path, monkeypatch, enabled, logged_warnings):
        monkeypatch.setattr("lmdeploy.messages.PytorchEngineConfig", _SupportedPytorchEngineConfig)
        server = _server_config(
            tmp_path, with_auto_map=False, extra={"lmdeploy_backend": "pytorch"}, enable_prefix_caching=enabled
        )
        cfg = server.backend_config
        assert cfg.prefill_save_alignment == 64
        assert cfg.prefill_save_last_only is True
        assert cfg.prefix_cache_decode_save_first is True
        assert cfg.prefix_cache_decode_state_interval == 1024
        assert cfg.prefix_cache_state_budget == 0
        assert cfg.enable_prefix_caching is enabled
        assert not logged_warnings

    def test_supported_engine_receives_all_five_settings(self, tmp_path, monkeypatch):
        monkeypatch.setattr("lmdeploy.messages.PytorchEngineConfig", _SupportedPytorchEngineConfig)
        settings = {
            "prefill_save_alignment": 512,
            "prefix_cache_state_budget": 3,
            "prefix_cache_decode_save_first": False,
            "prefix_cache_decode_state_interval": 0,
            "prefill_save_last_only": False,
        }
        server = _server_config(
            tmp_path,
            with_auto_map=False,
            extra={"lmdeploy_backend": "pytorch"},
            enable_prefix_caching=True,
            **settings,
        )
        assert {name: getattr(server.backend_config, name) for name in settings} == settings


@dataclass(kw_only=True)
class _LanguageModelOnlyEngineConfig(_LegacyPytorchEngineConfig):
    language_model_only: bool = False


class TestLMDeployLanguageModelOnly:
    @pytest.fixture(autouse=True)
    def _stub_ray_placement(self, monkeypatch):
        monkeypatch.setattr("ray.get_runtime_context", lambda: Namespace(namespace="test"))
        monkeypatch.setattr("ray.util.get_current_placement_group", lambda: None)
        monkeypatch.setattr("xtuner.v1.rl.rollout.lmdeploy.placement_group_table", lambda _: {"name": "test"})

    def test_language_model_only_reaches_pytorch_engine_config(self, tmp_path, monkeypatch):
        monkeypatch.setattr("lmdeploy.messages.PytorchEngineConfig", _LanguageModelOnlyEngineConfig)
        server = _server_config(
            tmp_path,
            with_auto_map=False,
            extra={"lmdeploy_backend": "pytorch", "lmdeploy_language_model_only": True},
        )
        assert server.backend_config.language_model_only is True
        assert "language_model_only" not in vars(server)

    def test_language_model_only_defaults_to_false(self, tmp_path, monkeypatch):
        monkeypatch.setattr("lmdeploy.messages.PytorchEngineConfig", _LanguageModelOnlyEngineConfig)
        server = _server_config(tmp_path, with_auto_map=False, extra={"lmdeploy_backend": "pytorch"})
        assert server.backend_config.language_model_only is False
        assert "language_model_only" not in vars(server)


class TestLMDeployGenerationConfig:
    """LMDeploy 服务端 generation_config 默认值、覆写与旧版 serve 签名兼容测试。"""

    def test_defaults_generation_config_to_lmdeploy(self, tmp_path):
        # 未显式配置时默认注入 generation_config="lmdeploy"，禁止隐式继承 HF generation_config.json 采样参数。
        # 示例:
        #   extra_rollout_config: {}
        #   改前: Namespace 无 generation_config 字段 (LMDeploy 默认 "auto")
        #   改后: server.generation_config == "lmdeploy"
        server = _server_config(tmp_path, with_auto_map=False)
        assert server.generation_config == "lmdeploy"

    def test_respects_explicit_generation_config_override(self, tmp_path):
        # 调用方通过 extra_rollout_config["lmdeploy_generation_config"] 显式指定 "auto" 或文件路径时必须尊重覆写。
        # 示例:
        #   extra={"lmdeploy_generation_config": "auto"} -> server.generation_config == "auto"
        #   extra={"lmdeploy_generation_config": "/tmp/gen.json"} -> server.generation_config == "/tmp/gen.json"
        custom_path = str(tmp_path / "custom_generation_config.json")
        auto_server = _server_config(tmp_path, with_auto_map=False, extra={"lmdeploy_generation_config": "auto"})
        custom_server = _server_config(
            tmp_path, with_auto_map=False, extra={"lmdeploy_generation_config": custom_path}
        )
        assert auto_server.generation_config == "auto"
        assert custom_server.generation_config == custom_path

    def test_wrapper_strips_generation_config_for_legacy_serve_without_mutating_namespace(self, monkeypatch):
        # 旧版 LMDeploy serve 既无 generation_config 形参也无 **kwargs 时优雅剥离且不原地污染调用方 Namespace。
        # 示例:
        #   serve(model_path, backend) + Namespace(generation_config="lmdeploy")
        #   改前: 抛出 TypeError: unexpected keyword argument 'generation_config'
        #   改后: 剥离后正常调用，且 ns.generation_config 保持 "lmdeploy"
        api_server = importlib.import_module("lmdeploy.serve.openai.api_server")

        captured = []

        def legacy_serve(model_path, backend):
            captured.append({"model_path": model_path, "backend": backend})

        monkeypatch.setattr(api_server, "serve", legacy_serve)
        ns = Namespace(model_path="/tmp/model", backend="pytorch", generation_config="lmdeploy")

        run_lmdeploy_server_wrapper(ns)

        assert captured == [{"model_path": "/tmp/model", "backend": "pytorch"}]
        assert ns.generation_config == "lmdeploy"

    @pytest.mark.parametrize("serve_kind", ["explicit_param", "var_keyword"])
    def test_wrapper_forwards_generation_config_when_serve_accepts_it(self, monkeypatch, serve_kind):
        # 新版 LMDeploy serve 声明 generation_config 形参或接收 **kwargs 时精确透传 "lmdeploy"。
        # 示例:
        #   serve(..., generation_config="auto") 或 serve(..., **kwargs)
        #   调用后上游收到 generation_config == "lmdeploy"
        api_server = importlib.import_module("lmdeploy.serve.openai.api_server")

        captured = []

        def explicit_serve(model_path, backend, generation_config="auto"):
            captured.append({"model_path": model_path, "backend": backend, "generation_config": generation_config})

        def varkw_serve(model_path, backend, **kwargs):
            captured.append({"model_path": model_path, "backend": backend, **kwargs})

        serve_stub = explicit_serve if serve_kind == "explicit_param" else varkw_serve
        monkeypatch.setattr(api_server, "serve", serve_stub)
        ns = Namespace(model_path="/tmp/model", backend="pytorch", generation_config="lmdeploy")

        run_lmdeploy_server_wrapper(ns)

        assert captured == [{"model_path": "/tmp/model", "backend": "pytorch", "generation_config": "lmdeploy"}]
        assert ns.generation_config == "lmdeploy"
