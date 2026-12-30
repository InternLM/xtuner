"""Compose model two-stage HF loading tests.

- TestComposeHFLoading
  - test_materialize_prepared_hf_forwards_device_to_every_submodel
    materialize_prepared_hf 将 device 与各塔 prepared 数据经真实 ComposeCheckpointIO 转发到全部子塔
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import torch
from torch import nn

from xtuner.v1.model_core.base import BaseModel
from xtuner.v1.model_core.compose import BaseComposeConfig, BaseComposeModel
from xtuner.v1.model_core.types import XTunerBaseModelConfig
from xtuner.v1.model_hf import StandardHFWeightAdapter, bind_compose_checkpoint_io, bind_hf_checkpoint_io


class _TinyTower(BaseModel):
    def __init__(self, config: "_TinyTowerConfig") -> None:
        super().__init__(config)
        self.proj = nn.Linear(config.width, config.width, bias=False)
        bind_hf_checkpoint_io(self, adapter=StandardHFWeightAdapter(prefix=config.hf_prefix, unprefixed_roots=()))
        self._notify_weights_rematerialized()


class _TinyTowerConfig(XTunerBaseModelConfig):
    width: int = 4
    hf_prefix: str = "model."

    def build(self) -> _TinyTower:
        return _TinyTower(self)


class _TinyComposeConfig(BaseComposeConfig):
    vision_config: _TinyTowerConfig
    projector_config: _TinyTowerConfig
    text_config: _TinyTowerConfig


class TestComposeHFLoading:
    """BaseComposeModel 两阶段加载的子模型转发行为。"""

    def test_materialize_prepared_hf_forwards_device_to_every_submodel(self) -> None:
        # 验证 materialize_prepared_hf 将 device 与各塔 prepared 数据转发给全部三个非 None 子塔并落到 CPU
        torch.manual_seed(0)
        cfg = _TinyComposeConfig(
            compile_cfg=False,
            vision_config=_TinyTowerConfig(hf_prefix="model.vision."),
            projector_config=_TinyTowerConfig(hf_prefix="model.projector."),
            text_config=_TinyTowerConfig(hf_prefix="model.language."),
        )
        with tempfile.TemporaryDirectory() as tmp:
            src = BaseComposeModel(cfg).to(dtype=torch.bfloat16)
            bind_compose_checkpoint_io(src)
            src.save_hf(Path(tmp) / "hf")

            with torch.device("meta"):
                target = BaseComposeModel(cfg)
            bind_compose_checkpoint_io(target)
            prepared = target.prepare_hf(Path(tmp) / "hf", strict=True)
            assert set(prepared) == {"language_model", "vision_tower", "multi_modal_projector"}

            target.materialize_prepared_hf(prepared, device="cpu")
            for spec in target.named_towers():
                assert spec.module is not None
                params = list(spec.module.parameters())
                assert params, spec.name
                assert all(p.device.type == "cpu" for p in params)
            for (name_t, p_t), (name_s, p_s) in zip(target.named_parameters(), src.named_parameters(), strict=True):
                assert name_t == name_s
                torch.testing.assert_close(p_t, p_s.to(dtype=p_t.dtype), rtol=0, atol=0)
