"""续训配置兼容性验证钩子（XTunerBaseModelConfig / BaseComposeConfig / Trainer）的行为测试。

TestResumeCompatibility
    test_load_checkpoint_validates_trainer_config_json_before_load_dcp     优先读 trainer_config.json['model_cfg'] 并在 load_dcp 前 fail-fast。
    test_load_checkpoint_fallback_to_model_config_json_and_maybe_save      无 trainer_cfg 时 _maybe_save 写 model_config.json，续训自动回退校验。
    test_compose_config_delegates_validate_resume_compatibility            BaseComposeConfig 将续训校验递归委托给 text/vision/projector 子配置。
    test_load_checkpoint_warns_and_allows_legacy_checkpoint_without_cfg    老 checkpoint 缺失配置文件时记录警告并兼容放行。
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest
import torch
import torch.nn as nn

from xtuner.v1.config import AdamWConfig, LRConfig
from xtuner.v1.datasets.config import DataloaderConfig
from xtuner.v1.model.core.compose import BaseComposeConfig
from xtuner.v1.model.core.types import TransformerConfig, XTunerBaseModelConfig
from xtuner.v1.module.decoder_layer.contract import SelfAttentionConfig
from xtuner.v1.train.trainer import LoadCheckpointConfig, Trainer, TrainerConfig


class _GuardedTransformerConfig(TransformerConfig):
    """Concrete TransformerConfig validating invariant table addressing fields on resume."""

    table_rows: int = 1024
    routing_policy: str = "direct"

    def validate_resume_compatibility(self, saved_model_cfg: Mapping[str, Any]) -> None:
        saved_rows = saved_model_cfg.get("table_rows")
        if saved_rows is not None and saved_rows != self.table_rows:
            raise ValueError(f"table_rows mismatch on resume: saved={saved_rows} != current={self.table_rows}")


class _GuardedSubConfig(XTunerBaseModelConfig):
    """Minimal sub-tower config validating a single invariant key on resume."""

    signature: str = "v1"

    def validate_resume_compatibility(self, saved_model_cfg: Mapping[str, Any]) -> None:
        saved_sig = saved_model_cfg.get("signature")
        if saved_sig is not None and saved_sig != self.signature:
            raise ValueError(f"sub-tower signature mismatch: saved={saved_sig!r} != current={self.signature!r}")


class _TestAttentionConfig(SelfAttentionConfig):
    """Minimal concrete SelfAttentionConfig for resume-compatibility tests."""

    num_key_value_heads: int = 4

    def build(self, *args: Any, **kwargs: Any) -> Any:
        raise NotImplementedError


def _make_text_cfg(*, table_rows: int = 1024, routing_policy: str = "direct") -> _GuardedTransformerConfig:
    return _GuardedTransformerConfig(
        vocab_size=256,
        max_position_embeddings=128,
        eos_token_id=2,
        num_hidden_layers=1,
        hidden_size=32,
        attention=_TestAttentionConfig(num_attention_heads=4, num_key_value_heads=4, head_dim=8),
        table_rows=table_rows,
        routing_policy=routing_policy,
    )


class _RecordingEngine:
    """Minimal TrainEngine stand-in recording call order and DCP invocations."""

    def __init__(self, model_cfg: XTunerBaseModelConfig, events: list[str] | None = None) -> None:
        self.model_cfg = model_cfg
        self.events = events if events is not None else []
        self.load_dcp_calls: list[Path] = []
        self.save_dcp_calls: list[Path] = []
        self._param = nn.Parameter(torch.zeros(2, 2))
        self.optimizer = torch.optim.SGD([self._param], lr=1e-3)

    def load_dcp(self, weights_dir: Path, load_states: bool = True, load_args: bool = True) -> None:
        self.events.append("load_dcp")
        self.load_dcp_calls.append(weights_dir)

    def save_dcp(self, weights_dir: Path, save_optimizer: bool = True) -> None:
        weights_dir.mkdir(parents=True, exist_ok=True)
        self.save_dcp_calls.append(weights_dir)


def _prepare_checkpoint_dir(ckpt_dir: Path, *, step: int = 5) -> None:
    (ckpt_dir / Trainer._SAVE_WEIGHTS_DIR).mkdir(parents=True, exist_ok=True)
    (ckpt_dir / Trainer._SAVE_TRAIN_STATE_PATH).write_text(
        json.dumps({"cur_step": step, "cur_epoch": 1, "total_consumed_tokens": 128, "train_time_offset": 1.0}),
        encoding="utf-8",
    )


def _make_resume_trainer(ckpt_dir: Path, engine: _RecordingEngine) -> Trainer:
    trainer: Any = object.__new__(Trainer)
    trainer._engine = engine
    trainer._model_cfg = engine.model_cfg
    trainer._load_checkpoint_cfg = LoadCheckpointConfig(
        checkpoint_path=ckpt_dir,
        load_optimizer_states=False,
        load_optimizer_args=False,
        load_dataset=False,
        load_scheduler=False,
    )
    trainer._cur_step = 0
    trainer._cur_epoch = 1
    trainer._total_step = 20
    trainer._lr_cfg = LRConfig(lr_type="constant", warmup_ratio=0.0, lr_min=1e-6)
    trainer._lr_scheduler = None
    return trainer


def _make_save_trainer(
    tmp_path: Path,
    ckpt_dir: Path,
    engine: _RecordingEngine,
    *,
    trainer_cfg: TrainerConfig | None,
    monkeypatch: pytest.MonkeyPatch,
) -> Trainer:
    trainer: Any = object.__new__(Trainer)
    trainer._engine = engine
    trainer._model_cfg = engine.model_cfg
    trainer._trainer_cfg = trainer_cfg
    trainer._checkpoint_interval = 5
    trainer._snapshot_interval = None
    trainer._cur_step = 5
    trainer._cur_epoch = 1
    trainer._total_step = 10
    trainer._pending_checkpoint = None
    trainer._pending_checkpoint_finalize_done = None
    trainer._async_checkpoint = False
    trainer._work_dir = tmp_path
    trainer._local_total_consumed_tokens = 64
    trainer._init_total_tokens = 0
    trainer._train_time = 1.0
    trainer._train_time_offset = 0.0
    trainer._lr_scheduler = MagicMock()
    trainer._lr_scheduler.state_dict.return_value = {"last_epoch": 5}
    trainer._get_checkpoint_path = lambda **_: ckpt_dir
    trainer._reduce_number_across_rank = lambda x: x
    trainer._save_dataloader = lambda path: path.write_bytes(b"dl")
    trainer._finalize_dcp_save = lambda **_: None
    monkeypatch.setattr("xtuner.v1.train.trainer.get_rank", lambda: 0)
    monkeypatch.setattr("xtuner.v1.train.trainer.dist.barrier", lambda: None)
    monkeypatch.setattr("xtuner.v1.train.trainer.DEVICE_MODULE.empty_cache", lambda: None, raising=False)
    return trainer


class TestResumeCompatibility:
    """续训前模型配置兼容性校验与 checkpoint 元数据落盘行为测试。"""

    def test_load_checkpoint_validates_trainer_config_json_before_load_dcp(self, tmp_path: Path) -> None:
        # _load_checkpoint 必须在调用 load_dcp 之前读取 trainer_config.json['model_cfg'] 并校验不变量：
        # 示例:
        #   saved table_rows=1024, current table_rows=2048 -> 抛 ValueError 且 load_dcp 零调用
        #   saved routing_policy='direct', current='fsdp'  -> 校验先于 load_dcp 执行并放行
        ckpt_dir = tmp_path / "ckpt_trainer_cfg"
        _prepare_checkpoint_dir(ckpt_dir)
        saved_cfg = _make_text_cfg(table_rows=1024, routing_policy="direct")
        (ckpt_dir / "trainer_config.json").write_text(
            json.dumps({"model_cfg": saved_cfg.model_dump()}),
            encoding="utf-8",
        )

        # Incompatible config must fail fast BEFORE load_dcp is ever called.
        bad_engine = _RecordingEngine(_make_text_cfg(table_rows=2048, routing_policy="direct"))
        bad_trainer = _make_resume_trainer(ckpt_dir, bad_engine)
        with pytest.raises(ValueError, match="table_rows mismatch"):
            bad_trainer._load_checkpoint()
        assert bad_engine.load_dcp_calls == []

        # Compatible config (different non-invariant routing_policy) validates first, then calls load_dcp.
        events: list[str] = []

        class _OrderTrackedConfig(_GuardedTransformerConfig):
            def validate_resume_compatibility(self, saved_model_cfg: Mapping[str, Any]) -> None:
                events.append("validate")
                super().validate_resume_compatibility(saved_model_cfg)

        ok_cfg = _OrderTrackedConfig(
            vocab_size=256,
            max_position_embeddings=128,
            eos_token_id=2,
            num_hidden_layers=1,
            hidden_size=32,
            attention=_TestAttentionConfig(num_attention_heads=4, num_key_value_heads=4, head_dim=8),
            table_rows=1024,
            routing_policy="fsdp",
        )
        ok_engine = _RecordingEngine(ok_cfg, events=events)
        ok_trainer = _make_resume_trainer(ckpt_dir, ok_engine)
        ok_trainer._load_checkpoint()
        assert events == ["validate", "load_dcp"]
        assert ok_trainer._cur_step == 5

    def test_load_checkpoint_fallback_to_model_config_json_and_maybe_save(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # 当 _trainer_cfg 为 None 时，_maybe_save 写出 model_config.json；续训无 trainer_config.json 时
        # 自动回退读取 model_config.json 并在 load_dcp 之前 fail-fast。
        saved_cfg = _make_text_cfg(table_rows=512)
        ckpt_dir = tmp_path / "exp" / "ckpt-step-5"
        engine = _RecordingEngine(saved_cfg)

        # Exercise Trainer._maybe_save with _trainer_cfg=None on rank 0.
        trainer = _make_save_trainer(tmp_path, ckpt_dir, engine, trainer_cfg=None, monkeypatch=monkeypatch)

        assert trainer._maybe_save() is True
        assert not (ckpt_dir / "trainer_config.json").exists()
        model_cfg_file = ckpt_dir / "model_config.json"
        assert model_cfg_file.is_file()
        assert json.loads(model_cfg_file.read_text(encoding="utf-8"))["table_rows"] == 512

        # Resuming with mismatched table_rows reads model_config.json and aborts before load_dcp.
        mismatched_engine = _RecordingEngine(_make_text_cfg(table_rows=768))
        resume_trainer = _make_resume_trainer(ckpt_dir, mismatched_engine)
        with pytest.raises(ValueError, match="table_rows mismatch"):
            resume_trainer._load_checkpoint()
        assert mismatched_engine.load_dcp_calls == []

        # Resuming with matching table_rows succeeds and reaches load_dcp.
        matching_engine = _RecordingEngine(_make_text_cfg(table_rows=512, routing_policy="fsdp"))
        matching_trainer = _make_resume_trainer(ckpt_dir, matching_engine)
        matching_trainer._load_checkpoint()
        assert len(matching_engine.load_dcp_calls) == 1

    def test_compose_config_delegates_validate_resume_compatibility(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # BaseComposeConfig 将续训兼容性校验递归委托给 text_config / vision_config / projector_config，
        # 且 _maybe_save 写出的 trainer_config.json 保留全部多态子配置字段，任一子配置漂移均在 load_dcp 前 fail-fast。
        saved_compose = BaseComposeConfig(
            text_config=_make_text_cfg(table_rows=1024),
            vision_config=_GuardedSubConfig(signature="vis-v1"),
            projector_config=_GuardedSubConfig(signature="proj-v1"),
        )
        ckpt_dir = tmp_path / "ckpt_compose"
        trainer_cfg = TrainerConfig(
            model_cfg=saved_compose,
            dataloader_cfg=DataloaderConfig(),
            optim_cfg=AdamWConfig(),
            lr_cfg=LRConfig(),
            global_batch_size=2,
            total_step=10,
        )

        # Save trainer_config.json via real Trainer._maybe_save to verify polymorphic subclass serialization.
        save_trainer = _make_save_trainer(
            tmp_path,
            ckpt_dir,
            _RecordingEngine(saved_compose),
            trainer_cfg=trainer_cfg,
            monkeypatch=monkeypatch,
        )
        assert save_trainer._maybe_save() is True
        assert (ckpt_dir / "trainer_config.json").is_file()

        # Drift in text_config.
        bad_text_compose = BaseComposeConfig(
            text_config=_make_text_cfg(table_rows=2048),
            vision_config=_GuardedSubConfig(signature="vis-v1"),
            projector_config=_GuardedSubConfig(signature="proj-v1"),
        )
        eng_text = _RecordingEngine(bad_text_compose)
        with pytest.raises(ValueError, match="table_rows mismatch"):
            _make_resume_trainer(ckpt_dir, eng_text)._load_checkpoint()
        assert eng_text.load_dcp_calls == []

        # Drift in vision_config.
        bad_vision_compose = BaseComposeConfig(
            text_config=_make_text_cfg(table_rows=1024),
            vision_config=_GuardedSubConfig(signature="vis-v2"),
            projector_config=_GuardedSubConfig(signature="proj-v1"),
        )
        eng_vis = _RecordingEngine(bad_vision_compose)
        with pytest.raises(ValueError, match="sub-tower signature mismatch"):
            _make_resume_trainer(ckpt_dir, eng_vis)._load_checkpoint()
        assert eng_vis.load_dcp_calls == []

        # Drift in projector_config.
        bad_proj_compose = BaseComposeConfig(
            text_config=_make_text_cfg(table_rows=1024),
            vision_config=_GuardedSubConfig(signature="vis-v1"),
            projector_config=_GuardedSubConfig(signature="proj-v2"),
        )
        eng_proj = _RecordingEngine(bad_proj_compose)
        with pytest.raises(ValueError, match="sub-tower signature mismatch"):
            _make_resume_trainer(ckpt_dir, eng_proj)._load_checkpoint()
        assert eng_proj.load_dcp_calls == []

        # Compatible compose config passes validation and invokes load_dcp.
        ok_compose = BaseComposeConfig(
            text_config=_make_text_cfg(table_rows=1024, routing_policy="fsdp"),
            vision_config=_GuardedSubConfig(signature="vis-v1"),
            projector_config=_GuardedSubConfig(signature="proj-v1"),
        )
        eng_ok = _RecordingEngine(ok_compose)
        _make_resume_trainer(ckpt_dir, eng_ok)._load_checkpoint()
        assert len(eng_ok.load_dcp_calls) == 1

    def test_load_checkpoint_warns_and_allows_legacy_checkpoint_without_cfg(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # 历史遗留 checkpoint 既无 trainer_config.json 也无 model_config.json 时，打印 warning 并兼容放行。
        ckpt_dir = tmp_path / "ckpt_legacy"
        _prepare_checkpoint_dir(ckpt_dir)

        warnings: list[str] = []
        monkeypatch.setattr(
            "xtuner.v1.train.trainer.log_rank0.warning", lambda msg, *a, **k: warnings.append(str(msg))
        )

        engine = _RecordingEngine(_make_text_cfg(table_rows=2048))
        _make_resume_trainer(ckpt_dir, engine)._load_checkpoint()
        assert len(engine.load_dcp_calls) == 1
        assert any("skipping resume model config compatibility check" in w for w in warnings)
