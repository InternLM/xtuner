"""WeightIterator 多塔 HF-bucket 权重导出委派测试（Turbomind iter_layer_batches 不在范围内）。

TestComposeHFWeightIteratorTowers
    test_iter_batch_groups_follows_declared_tower_order  自定义多塔顺序与 None 塔下按 iter_weight_sync_towers 逐塔导出且末组发结束包
    test_qwen3vl_visual_prefix_and_frozen_param_export  非标准 visual 键前缀与冻结参数经 HF bucket 原样导出
    test_language_only_delegates_to_iter_weight_sync_towers  lmdeploy_language_model_only 下通过 language_only=True 仅导出语言塔
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, cast

import pytest
import torch
import torch.nn as nn

from xtuner.v1.model.core.base import BaseModel, XTunerBaseModelConfig
from xtuner.v1.model.core.compose import BaseComposeConfig, BaseComposeModel, TowerSpec
from xtuner.v1.model.hf import StandardHFWeightAdapter, bind_hf_checkpoint_io
from xtuner.v1.rl.weight_update.data import (
    RolloutBackend,
    RolloutWeightUpdateInfo,
    RolloutWeightUpdateTarget,
    WeightUpdateBatch,
)
from xtuner.v1.rl.weight_update.weight_iterator import WeightIterator
from xtuner.v1.utils import get_device


class _ParamConfig(XTunerBaseModelConfig):
    param_name: str
    hf_prefix: str
    fill: float = 1.0

    def build(self) -> "_ParamModel":
        return _ParamModel(self)


class _ParamModel(BaseModel):
    def __init__(self, config: _ParamConfig) -> None:
        super().__init__(config)
        bind_hf_checkpoint_io(self, adapter=StandardHFWeightAdapter(prefix=config.hf_prefix, unprefixed_roots=()))
        self.config: _ParamConfig = config
        setattr(self, config.param_name, nn.Parameter(torch.full((3, 2), config.fill, device=get_device())))
        self._notify_weights_rematerialized()


class _TowerComposeConfig(BaseComposeConfig):
    pass


class _CustomOrderCompose(BaseComposeModel):
    """声明非默认塔顺序（projector 在 vision 前，且 vision 为 None 或自定义 HF 前缀）的 compose 模型。"""

    def __init__(self, config: _TowerComposeConfig) -> None:
        super().__init__(config)
        self.extra_projector = _ParamConfig(param_name="extra_proj", hf_prefix="model.audio.proj.", fill=4.0).build()

    def named_towers(self) -> tuple[TowerSpec, ...]:
        return (
            TowerSpec("multi_modal_projector", self.multi_modal_projector, "model-visual-proj"),
            TowerSpec("language_model", self.language_model, "model-language", is_language=True),
            TowerSpec("vision_tower", None, "model-vision"),  # None 塔必须被跳过
            TowerSpec("extra_projector", self.extra_projector, "model-audio-proj"),
        )


def _build_model() -> _CustomOrderCompose:
    cfg = _TowerComposeConfig(
        vision_config=_ParamConfig(param_name="vis", hf_prefix="model.visual."),
        projector_config=_ParamConfig(param_name="proj", hf_prefix="model.visual.merger.", fill=2.0),
        text_config=_ParamConfig(param_name="lang_w", hf_prefix="model.language_model.", fill=3.0),
    )
    model = _CustomOrderCompose(cfg)
    model.language_model.frozen_mtp = nn.Parameter(torch.ones(2, 2, device=get_device()), requires_grad=False)
    model.language_model._notify_weights_rematerialized()
    return model


def _rollout_info(backend: RolloutBackend, transport_type: str, extra_rollout_config: dict | None = None):
    return RolloutWeightUpdateInfo(
        rollout_config=cast(
            Any,
            SimpleNamespace(
                extra_rollout_config=extra_rollout_config,
                expert_parallel_size=1,
                tensor_parallel_size=1,
            ),
        ),
        weight_update_targets=(
            RolloutWeightUpdateTarget(
                endpoint_rank=0,
                update_ranks=(0,),
                inference_engine_ranks=(0,),
                server_url="http://rollout",
                lifecycle_state="active",
            ),
        ),
        train_rank=0,
        transport_type=cast(Any, transport_type),
        backend=backend,
    )


def _iterator(
    model: BaseComposeModel,
    *,
    backend: RolloutBackend = "pytorch",
    transport_type: str = "ipc",
    extra_rollout_config: dict | None = None,
) -> WeightIterator:
    return WeightIterator(
        config=SimpleNamespace(update_weight_bucket_size_in_gb=1, model_cfg=model.config),
        engine=SimpleNamespace(model=model),
        rollout_info=_rollout_info(backend, transport_type, extra_rollout_config),
        global_hf_keys_mapping_cache={},
    )


def _keys(batches: list[WeightUpdateBatch]) -> set[str]:
    return {k for b in batches for k in b.state_dict}


class TestComposeHFWeightIteratorTowers:
    """HF-bucket 路径按 model.iter_weight_sync_towers 导出组合模型各塔。"""

    @pytest.mark.parametrize(
        ("backend", "transport_type"),
        [
            ("pytorch", "ipc"),
            ("pytorch", "nccl"),
            ("vllm", "ipc"),
            ("sglang", "checkpoint_engine"),
        ],
    )
    def test_iter_batch_groups_follows_declared_tower_order(
        self, backend: RolloutBackend, transport_type: str
    ) -> None:
        # 声明顺序 [projector, language, vision(None), extra_projector] 被严格执行，跳过 None 塔且仅末组在支持后端发结束包
        model = _build_model()
        groups = [
            list(g) for g in _iterator(model, backend=backend, transport_type=transport_type).iter_batch_groups()
        ]

        # 4 个 TowerSpec 中 vision_tower=None 被跳过，实际 3 个非 None 塔按声明顺序导出
        assert len(groups) == 3
        assert [_keys(g) for g in groups] == [
            {"model.visual.merger.proj"},
            {"model.language_model.lang_w", "model.language_model.frozen_mtp"},
            {"model.audio.proj.extra_proj"},
        ]

        non_marker_batches = [b for g in groups for b in g if not b.finished]
        assert all(not b.finished for b in non_marker_batches)
        if backend in ("pytorch", "vllm"):
            finished = [b for g in groups for b in g if b.finished]
            assert len(finished) == 1 and finished[0].state_dict == {}
            assert groups[-1][-1].finished
        else:
            assert all(not b.finished for g in groups for b in g)

    def test_qwen3vl_visual_prefix_and_frozen_param_export(self) -> None:
        # Qwen3-VL 风格 model.visual.* 键前缀无需 isinstance 特判即可经 HF bucket 原样导出，冻结参数一并导出
        model = _build_model()
        groups = [list(g) for g in _iterator(model, backend="pytorch", transport_type="ipc").iter_batch_groups()]
        all_sd = {k: v for g in groups for b in g for k, v in b.state_dict.items()}
        assert "model.visual.merger.proj" in all_sd
        assert torch.all(all_sd["model.visual.merger.proj"] == 2.0)
        assert not model.language_model.frozen_mtp.requires_grad
        assert torch.all(all_sd["model.language_model.frozen_mtp"] == 1.0)

    def test_language_only_delegates_to_iter_weight_sync_towers(self) -> None:
        # backend=pytorch + lmdeploy_language_model_only=True 时仅导出 is_language 塔并带唯一结束包
        model = _build_model()
        groups = [
            list(g)
            for g in _iterator(
                model,
                backend="pytorch",
                transport_type="nccl",
                extra_rollout_config={"lmdeploy_language_model_only": True},
            ).iter_batch_groups()
        ]
        assert len(groups) == 1
        assert _keys(groups[0]) == {"model.language_model.lang_w", "model.language_model.frozen_mtp"}
        assert groups[0][-1].finished and groups[0][-1].state_dict == {}
