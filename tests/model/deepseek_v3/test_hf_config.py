"""DeepSeekV3Config HF config 导出与往返保真单元测试。

- TestDeepSeekV3HFConfigExport
  - test_default_hf_config_exports_non_null_eos_token_id
  - test_explicit_eos_and_pad_token_ids_are_preserved
  - test_from_hf_and_hf_config_roundtrip_preserves_token_ids
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from xtuner.v1.model.deepseek_v3 import DeepSeekV3Config


def _tiny_deepseek_v3_cfg(**overrides: object) -> DeepSeekV3Config:
    """Construct a small DeepSeekV3Config for fast pure-CPU config export
    checks."""
    kwargs: dict[str, object] = {
        "vocab_size": 1024,
        "max_position_embeddings": 2048,
        "num_hidden_layers": 2,
        "first_k_dense_replace": 1,
        "max_window_layers": 2,
        "hidden_size": 64,
    }
    kwargs.update(overrides)
    return DeepSeekV3Config(**kwargs)  # type: ignore[arg-type]


class TestDeepSeekV3HFConfigExport:
    """DeepSeekV3Config.hf_config 导出与 from_hf 往返的 token ID 保真行为测试。"""

    def test_default_hf_config_exports_non_null_eos_token_id(self) -> None:
        # 默认构造的 DeepSeekV3Config 导出 hf_config 时保留默认 eos_token_id=1（非 None），pad_token_id 保持 None。
        # 示例:
        #   DeepSeekV3Config() -> eos_token_id=1, pad_token_id=None
        #   改前 hf_config: eos_token_id=None (被 self.pad_token_id 覆盖)
        #   改后 hf_config: eos_token_id=1, pad_token_id=None
        cfg = _tiny_deepseek_v3_cfg()
        hf_cfg = cfg.hf_config

        assert hf_cfg.eos_token_id is not None
        assert hf_cfg.eos_token_id == cfg.eos_token_id == 1
        assert hf_cfg.pad_token_id is None

    @pytest.mark.parametrize("pad_token_id", [None, 0, 128])
    def test_explicit_eos_and_pad_token_ids_are_preserved(self, pad_token_id: int | None) -> None:
        # 显式指定 eos_token_id 与 pad_token_id（含 None 与整数）时，hf_config 分别原样透传且互不串值。
        # 示例:
        #   DeepSeekV3Config(eos_token_id=2, pad_token_id=None) -> hf_config(eos=2, pad=None)  (改前 eos=None)
        #   DeepSeekV3Config(eos_token_id=2, pad_token_id=0)    -> hf_config(eos=2, pad=0)     (改前 eos=0, pad=None)
        cfg = _tiny_deepseek_v3_cfg(eos_token_id=2, pad_token_id=pad_token_id)
        hf_cfg = cfg.hf_config

        assert hf_cfg.eos_token_id == 2
        assert hf_cfg.pad_token_id == pad_token_id

    @pytest.mark.parametrize("pad_token_id", [None, 0])
    def test_from_hf_and_hf_config_roundtrip_preserves_token_ids(
        self, tmp_path: Path, pad_token_id: int | None
    ) -> None:
        # from_hf -> hf_config -> config.json -> from_hf 往返后 eos_token_id 非空且与 pad_token_id 完全保真。
        # 示例:
        #   raw config.json(eos=2, pad=None/0) -> from_hf -> hf_config -> save_pretrained -> from_hf
        #   全程保持 eos_token_id=2 且 pad_token_id 与输入一致
        source_cfg = _tiny_deepseek_v3_cfg(eos_token_id=2, pad_token_id=pad_token_id)
        source_dict = source_cfg.hf_config.to_dict()
        source_dict["eos_token_id"] = 2
        source_dict["pad_token_id"] = pad_token_id

        src_dir = tmp_path / f"src_pad_{pad_token_id}"
        src_dir.mkdir()
        (src_dir / "config.json").write_text(json.dumps(source_dict), encoding="utf-8")

        loaded = DeepSeekV3Config.from_hf(src_dir)
        assert loaded.eos_token_id == 2
        assert loaded.pad_token_id == pad_token_id

        exported_hf = loaded.hf_config
        assert exported_hf.eos_token_id == 2
        assert exported_hf.pad_token_id == pad_token_id

        out_dir = tmp_path / f"out_pad_{pad_token_id}"
        exported_hf.save_pretrained(out_dir)
        reloaded = DeepSeekV3Config.from_hf(out_dir)
        assert reloaded.eos_token_id == 2
        assert reloaded.pad_token_id == pad_token_id
