"""CPU import checks for the NCP Dense 9B 64K/256K and 8K recipes."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from xtuner.v1.datasets.config import DataloaderConfig


REPO = Path(__file__).resolve().parents[2]
LONGCTX_CONFIG = REPO / "examples/v1/config/ncp_dense_9b_muon_s1s2.py"
EIGHT_K_CONFIG = REPO / "examples/v1/config/ncp_dense_9b_8k.py"


def _base_env(tmp_path: Path, stage: int) -> dict[str, str]:
    model_dir = tmp_path / "model"
    model_dir.mkdir(exist_ok=True)
    if stage == 2:
        (model_dir / "config.json").write_text(
            json.dumps({"max_position_embeddings": 65536, "rope_parameters": {"factor": 8}})
        )
    return {
        "NCP_STAGE": str(stage),
        "NCP_MODEL_PATH": str(model_dir),
        "INIT_CHECKPOINT": str(model_dir),
        "NCP_PACK_PATH": str(tmp_path / "packed"),
        "WORK_DIR": str(tmp_path / f"work-stage{stage}"),
        "TOTAL_STEP": "6",
        "PHASE_STEPS": "6",
        "SEQUENCE_LENGTH": str(65536 if stage == 1 else 262144),
        "SP_SIZE": "8" if stage == 1 else "16",
        "WORLD_SIZE": "8" if stage == 1 else "16",
        "GLOBAL_BATCH_SIZE": "1",
    }


def _load(path: Path, env: dict[str, str]):
    import runpy

    with pytest.MonkeyPatch.context() as monkeypatch:
        for name in list(os.environ):
            if name.startswith(("NCP_", "XTUNER_", "STAGE", "GLOBAL_", "SP_", "WORLD_", "MICRO_", "PHASE_", "TOTAL_", "RECOMPUTE_")):
                monkeypatch.delenv(name, raising=False)
        for key, value in env.items():
            monkeypatch.setenv(key, value)
        return runpy.run_path(str(path))


@pytest.mark.parametrize("sp_size", [8, 16, 32])
def test_longctx_recipe_accepts_supported_sp_sizes(tmp_path: Path, sp_size: int) -> None:
    env = _base_env(tmp_path, 2)
    env["SP_SIZE"] = str(sp_size)
    env["WORLD_SIZE"] = str(sp_size)
    env["GLOBAL_BATCH_SIZE"] = "1"
    namespace = _load(LONGCTX_CONFIG, env)
    trainer = namespace["trainer"]
    assert trainer.model_cfg.max_position_embeddings == 262144
    assert trainer.sp_size == sp_size
    assert trainer.dataloader_cfg.dp_attention_balance is True
    assert trainer.hooks_config.after_train_step is None


def test_longctx_recipe_strict_guard_is_opt_in(tmp_path: Path) -> None:
    env = _base_env(tmp_path, 1)
    env["NCP_DENSE_9B_STRICT_GUARD"] = "1"
    trainer = _load(LONGCTX_CONFIG, env)["trainer"]
    assert trainer.hooks_config.after_train_step is not None


def test_longctx_stage2_rejects_non_stage1_checkpoint_without_direct_flag(tmp_path: Path) -> None:
    env = _base_env(tmp_path, 2)
    (Path(env["NCP_MODEL_PATH"]) / "config.json").write_text(
        json.dumps({"max_position_embeddings": 8192, "rope_parameters": {"factor": 1}})
    )
    with pytest.raises(ValueError, match="Stage2 requires"):
        _load(LONGCTX_CONFIG, env)


def test_8k_recipe_imports(tmp_path: Path) -> None:
    tokenizer = tmp_path / "tokenizer"
    tokenizer.mkdir()
    env = {
        "DATA_PATH": str(tmp_path / "packed-8k"),
        "TOKENIZER_PATH": str(tokenizer),
        "WORK_DIR": str(tmp_path / "work-8k"),
        "SP_SIZE": "1",
        "GLOBAL_BATCH_SIZE": "2",
        "TOTAL_STEP": "4",
    }
    namespace = _load(EIGHT_K_CONFIG, env)
    trainer = namespace["trainer"]
    assert trainer.model_cfg.max_position_embeddings == 8192
    assert trainer.sp_size == 1
    assert trainer.load_from is None
    assert trainer.dataloader_cfg.collator == "ncp_packed_collator"
    assert isinstance(trainer.dataloader_cfg, DataloaderConfig)
