"""续训配置兼容性校验与 checkpoint 配置落盘公开函数行为测试（零 Trainer 内部属性伪造）。

TestResumeCompatibility
    test_load_checkpoint_validates_trainer_config_json_before_load_dcp     优先读 trainer_config.json['model_cfg'] 并在返回前校验失败即抛错
    test_load_checkpoint_fallback_to_model_config_json_and_maybe_save      trainer_cfg=None 时写 model_config.json，续训回退校验且 trainer_config.json 优先
    test_compose_config_delegates_validate_resume_compatibility            BaseComposeConfig 递归校验 text/vision/projector 且保留多态字段序列化
    test_load_checkpoint_warns_and_allows_legacy_checkpoint_without_cfg    缺失配置文件时记录真实 warning 日志并返回 None 放行
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest

from xtuner._testing.utils import LogCapture
from xtuner.v1.config import AdamWConfig, LRConfig
from xtuner.v1.datasets.config import DataloaderConfig
from xtuner.v1.model.core.compose import BaseComposeConfig
from xtuner.v1.model.core.types import TransformerConfig, XTunerBaseModelConfig
from xtuner.v1.module.decoder_layer.contract import SelfAttentionConfig
from xtuner.v1.train.trainer import (
    TrainerConfig,
    validate_resume_model_config,
    write_resume_config_files,
)
from xtuner.v1.utils import get_logger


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


class TestResumeCompatibility:
    """续训前模型配置兼容性校验与 checkpoint 配置落盘公开接口测试。"""

    def test_load_checkpoint_validates_trainer_config_json_before_load_dcp(self, tmp_path: Path) -> None:
        # trainer_config.json['model_cfg'] 优先于 model_config.json：不匹配配置在读取返回前抛 ValueError，匹配配置返回已校验字典
        ckpt_dir = tmp_path / "ckpt_trainer_cfg"
        ckpt_dir.mkdir(parents=True)
        saved_cfg = _make_text_cfg(table_rows=1024, routing_policy="direct")
        (ckpt_dir / "trainer_config.json").write_text(
            json.dumps({"model_cfg": saved_cfg.model_dump()}),
            encoding="utf-8",
        )
        # 同目录再放一份更宽松的 model_config.json，若优先级颠倒则不会抛 table_rows 错误
        (ckpt_dir / "model_config.json").write_text(
            json.dumps(_make_text_cfg(table_rows=2048).model_dump()),
            encoding="utf-8",
        )

        with pytest.raises(ValueError, match="table_rows mismatch"):
            validate_resume_model_config(ckpt_dir, _make_text_cfg(table_rows=2048))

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
        validated = validate_resume_model_config(ckpt_dir, ok_cfg)
        assert events == ["validate"]
        assert validated is not None and validated["table_rows"] == 1024

    def test_load_checkpoint_fallback_to_model_config_json_and_maybe_save(self, tmp_path: Path) -> None:
        # trainer_cfg=None 写 model_config.json（不写 trainer_config.json）；续训无 trainer_config.json 时回退读取并校验
        saved_cfg = _make_text_cfg(table_rows=512)
        ckpt_dir = tmp_path / "exp" / "ckpt-step-5"
        write_resume_config_files(ckpt_dir, trainer_cfg=None, model_cfg=saved_cfg)

        assert not (ckpt_dir / "trainer_config.json").exists()
        model_cfg_file = ckpt_dir / "model_config.json"
        assert model_cfg_file.is_file()
        assert json.loads(model_cfg_file.read_text(encoding="utf-8"))["table_rows"] == 512

        with pytest.raises(ValueError, match="table_rows mismatch"):
            validate_resume_model_config(ckpt_dir, _make_text_cfg(table_rows=768))
        validated = validate_resume_model_config(ckpt_dir, _make_text_cfg(table_rows=512, routing_policy="fsdp"))
        assert validated is not None and validated["table_rows"] == 512

        # 放入 trainer_config.json 后优先读取其中的 model_cfg
        write_resume_config_files(
            ckpt_dir,
            trainer_cfg=TrainerConfig(
                model_cfg=_make_text_cfg(table_rows=256),
                dataloader_cfg=DataloaderConfig(),
                optim_cfg=AdamWConfig(),
                lr_cfg=LRConfig(),
                global_batch_size=2,
                total_step=10,
            ),
            model_cfg=None,
        )
        with pytest.raises(ValueError, match="table_rows mismatch"):
            validate_resume_model_config(ckpt_dir, _make_text_cfg(table_rows=512))

    def test_compose_config_delegates_validate_resume_compatibility(self, tmp_path: Path) -> None:
        # BaseComposeConfig 经公开落盘与校验函数递归校验 text/vision/projector 子配置且保留多态序列化字段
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
        write_resume_config_files(ckpt_dir, trainer_cfg=trainer_cfg, model_cfg=saved_compose)
        assert (ckpt_dir / "trainer_config.json").is_file()
        assert (ckpt_dir / "trainer_config.bin").is_file()
        assert not (ckpt_dir / "model_config.json").exists()
        saved_json = json.loads((ckpt_dir / "trainer_config.json").read_text(encoding="utf-8"))
        assert saved_json["model_cfg"]["vision_config"]["signature"] == "vis-v1"

        bad_text_compose = BaseComposeConfig(
            text_config=_make_text_cfg(table_rows=2048),
            vision_config=_GuardedSubConfig(signature="vis-v1"),
            projector_config=_GuardedSubConfig(signature="proj-v1"),
        )
        with pytest.raises(ValueError, match="table_rows mismatch"):
            validate_resume_model_config(ckpt_dir, bad_text_compose)

        bad_vision_compose = BaseComposeConfig(
            text_config=_make_text_cfg(table_rows=1024),
            vision_config=_GuardedSubConfig(signature="vis-v2"),
            projector_config=_GuardedSubConfig(signature="proj-v1"),
        )
        with pytest.raises(ValueError, match="sub-tower signature mismatch"):
            validate_resume_model_config(ckpt_dir, bad_vision_compose)

        bad_proj_compose = BaseComposeConfig(
            text_config=_make_text_cfg(table_rows=1024),
            vision_config=_GuardedSubConfig(signature="vis-v1"),
            projector_config=_GuardedSubConfig(signature="proj-v2"),
        )
        with pytest.raises(ValueError, match="sub-tower signature mismatch"):
            validate_resume_model_config(ckpt_dir, bad_proj_compose)

        ok_compose = BaseComposeConfig(
            text_config=_make_text_cfg(table_rows=1024, routing_policy="fsdp"),
            vision_config=_GuardedSubConfig(signature="vis-v1"),
            projector_config=_GuardedSubConfig(signature="proj-v1"),
        )
        assert validate_resume_model_config(ckpt_dir, ok_compose) is not None

    def test_load_checkpoint_warns_and_allows_legacy_checkpoint_without_cfg(self, tmp_path: Path) -> None:
        # 历史遗留 checkpoint 无 trainer_config.json 与 model_config.json 时记录真实 warning 日志并返回 None 放行
        ckpt_dir = tmp_path / "ckpt_legacy"
        ckpt_dir.mkdir(parents=True)
        with LogCapture(get_logger()) as cap:
            result = validate_resume_model_config(ckpt_dir, _make_text_cfg(table_rows=2048))
            out = cap.get_output()
        assert result is None
        assert "skipping resume model config compatibility check" in out
