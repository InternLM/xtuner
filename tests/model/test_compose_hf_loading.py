"""Compose model HF loading and saving tests.

Coverage map:
- TestComposeHFLoading
  - test_materialize_prepared_hf_forwards_device_to_every_submodel
- TestHFShardIndex
  - test_transformers_reads_sync_async_and_merged_indexes
"""

from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import MagicMock, patch

import torch
import torch.distributed as dist

from transformers.utils.hub import get_checkpoint_shard_files
from xtuner.v1.model.base import BaseModel, XTunerBaseModelConfig
from xtuner.v1.model.compose.base import BaseComposeModel


class TestComposeHFLoading(TestCase):
    """BaseComposeModel 两阶段加载的子模型转发行为。"""

    def test_materialize_prepared_hf_forwards_device_to_every_submodel(self) -> None:
        # 行为:materialize_prepared_hf 将 device 与各子模型专属的 prepared
        # 数据转发给全部三个子模型。
        compose = SimpleNamespace(
            language_model=MagicMock(),
            vision_tower=MagicMock(),
            multi_modal_projector=MagicMock(),
        )
        prepared = {
            "language_model": object(),
            "vision_tower": object(),
            "multi_modal_projector": object(),
        }

        BaseComposeModel.materialize_prepared_hf(compose, prepared, device="cpu")  # type: ignore[arg-type]

        compose.language_model.materialize_prepared_hf.assert_called_once_with(
            prepared["language_model"], device="cpu"
        )
        compose.vision_tower.materialize_prepared_hf.assert_called_once_with(prepared["vision_tower"], device="cpu")
        compose.multi_modal_projector.materialize_prepared_hf.assert_called_once_with(
            prepared["multi_modal_projector"], device="cpu"
        )


class _TinyModel(BaseModel):
    def __init__(self, source: Path, name: str) -> None:
        super().__init__(XTunerBaseModelConfig())
        self.set_hf(source)
        self.register_parameter(name, torch.nn.Parameter(torch.ones(1)))
        self._init_load_spec()

    def _model_hf_keys(self, key: str) -> list[str]:
        return [key]


class TestHFShardIndex:
    """Transformers 对 XTuner 导出分片索引的兼容性。"""

    def test_transformers_reads_sync_async_and_merged_indexes(self, tmp_path: Path) -> None:
        # 行为：Transformers 能读取同步、异步和组合模型的索引，并找到每个参数对应的分片。
        source = tmp_path / "source"
        source.mkdir()
        language = _TinyModel(source, "language")
        compose = SimpleNamespace(
            language_model=language,
            vision_tower=_TinyModel(source, "vision"),
            multi_modal_projector=_TinyModel(source, "projector"),
        )
        dist.init_process_group("gloo", init_method=f"file://{tmp_path}/store", rank=0, world_size=1)
        try:
            language.async_save_hf(tmp_path / "async").result()
            # CPU 没有同步保存用的显存统计和缓存接口。
            with patch.multiple(
                torch.cpu,
                create=True,
                reset_peak_memory_stats=lambda: None,
                max_memory_allocated=lambda: 0,
                empty_cache=lambda: None,
            ):
                language.save_hf(tmp_path / "sync")
                BaseComposeModel.save_hf(compose, tmp_path / "merged")  # type: ignore[arg-type]
        finally:
            language.destroy_async_hf_resources()
            dist.destroy_process_group()

        for name in ("sync", "async", "merged"):
            keys = {"language", "vision", "projector"} if name == "merged" else {"language"}
            path = tmp_path / name
            _, metadata = get_checkpoint_shard_files(str(path), str(path / "model.safetensors.index.json"))
            assert set(metadata["weight_map"]) == keys
            assert set(metadata["weight_map"].values()) == {file.name for file in path.glob("*.safetensors")}
