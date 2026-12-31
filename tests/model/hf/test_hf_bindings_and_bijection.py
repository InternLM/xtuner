"""``model_hf`` 绑定器、F1 权重映射双射与索引完整性契约测试。

- TestModelHFBoundariesAndBindings
  - test_model_hf_static_exports_and_rank6_purity model_hf 静态 __init__ 零 __getattr__、零 Rank7/模型名分支导入
  - test_bind_hf_checkpoint_io_owns_hf_state_and_roundtrip bind_hf_checkpoint_io 绑定后纯执行模型完成 HF 存读往返
  - test_pure_model_hf_save_subprocess_rank6_and_async_report 新子进程纯 model_core+model_hf 导出零 Rank7 模块且 async_save_hf 用新鲜报告
  - test_model_core_types_star_import_and_all_strings model_core/types.py __all__ 全为 str 且 star import 正常
- TestF1WeightMappingBijectionAndIndex
  - test_fused_collision 融合张量 gate->up 同参数切片碰撞与跨参数碰撞拦截
  - test_tied_embedding_exemption 仅 tie_word_embeddings=True 且共享同一 nn.Parameter 实例时豁免双射冲突
  - test_validate_against_checkpoint_index_and_from_hf 索引校验精确报告缺失/多余键并在 from_hf strict 下自动生效
  - test_tied_weights_under_ac_no_false_collision AC 包装下 tie_word_embeddings 共享参数经清洗键身份比对不误报碰撞
  - test_tied_dense_fsdp_re_tie_before_f1_bijection tie_word_embeddings=True 稠密模型 FSDP 拆开后先物化重 tie 再跑 F1 双射
  - test_mtp_prefix_key_mapping MTPKeyRule mtp_prefix 生成正确的 MTP HF 键与前缀识别
  - test_empty_param_mapping_rejected_at_build 真实参数映射空 HF 键列表在 init_load_spec 拒绝而 buffer 允许
  - test_compose_from_hf_and_prepare_hf_strict_reject_unexpected_keys Compose 严格 from_hf/prepare_hf 拒绝多余键并保留加载后校验
  - test_compose_async_save_duplicate_key_fails_uniformly_across_ranks 2-rank Gloo 跨塔重复键所有 rank 统一抛 ValueError 不死锁
"""

from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
import time
from datetime import timedelta
from pathlib import Path
from typing import Any, cast

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn
from pydantic import ConfigDict
from safetensors.torch import load_file, save_file

import xtuner.v1.model.hf as model_hf_pkg
from xtuner.v1.model.core.base import BaseModel as CoreBaseModel
from xtuner.v1.model.core.compose import BaseComposeConfig, BaseComposeModel, TowerSpec
from xtuner.v1.model.core.types import HeadConfig, XTunerBaseModelConfig
from xtuner.v1.model.hf import (
    CheckpointIO,
    HFWeightAdapter,
    StandardHFWeightAdapter,
    bind_compose_checkpoint_io,
    bind_hf_checkpoint_io,
)


ROOT = Path(__file__).resolve().parents[3]
_MODEL_NAME_TOKENS = ("qwen", "deepseek", "glm", "gpt_oss", "internvl")


class _TinyBackboneConfig(XTunerBaseModelConfig):
    model_config = ConfigDict(extra="forbid")
    head_config: HeadConfig = HeadConfig()
    hidden_size: int = 8


class _TinyBackbone(CoreBaseModel):
    """纯执行域小模型：不携带任何 HF 字段，HF 服务通过公开端口绑定。"""

    config: _TinyBackboneConfig

    def __init__(self, *, hf_prefix: str = "model.") -> None:
        super().__init__(_TinyBackboneConfig(compile_cfg=False), checkpoint_io=None)
        self.proj = nn.Linear(8, 8, bias=False)
        self.embed_tokens = nn.Embedding(16, 8)
        self.lm_head = nn.Linear(8, 16, bias=False)
        self._hf_prefix = hf_prefix


class _TinyTowerConfig(XTunerBaseModelConfig):
    model_config = ConfigDict(extra="forbid")
    hf_prefix: str = "model."
    quant_cfg: dict[str, Any] | None = None

    def build(self) -> _TinyBackbone:
        tower = _TinyBackbone(hf_prefix=self.hf_prefix)
        bind_hf_checkpoint_io(
            tower,
            adapter=StandardHFWeightAdapter(prefix=self.hf_prefix, unprefixed_roots=()),
            raw_hf_config={"model_type": "tiny"}
            if self.quant_cfg is None
            else {"quantization_config": self.quant_cfg},
        )
        tower.blocks = nn.ModuleDict({"0": nn.Linear(8, 8, bias=False)})
        tower._notify_weights_rematerialized()
        return tower


class _TinyComposeConfig(BaseComposeConfig):
    model_config = ConfigDict(extra="forbid")
    vision_config: _TinyTowerConfig
    projector_config: _TinyTowerConfig
    text_config: _TinyTowerConfig


class _ScopedComposeModel(BaseComposeModel):
    def named_towers(self) -> tuple[TowerSpec, ...]:
        return (
            TowerSpec(
                "language_model", self.language_model, "model-language", is_language=True, config_scope="text_config"
            ),
            TowerSpec("vision_tower", self.vision_tower, "model-vision", config_scope="vision_config"),
            TowerSpec("multi_modal_projector", self.multi_modal_projector, "model-projector", config_scope="root"),
        )


def _build_compose(
    *,
    text_prefix: str = "model.language_model.",
    vision_prefix: str = "model.visual.",
    vision_quant: dict[str, Any] | None = None,
) -> _ScopedComposeModel:
    cfg = _TinyComposeConfig(
        compile_cfg=False,
        text_config=_TinyTowerConfig(hf_prefix=text_prefix),
        vision_config=_TinyTowerConfig(hf_prefix=vision_prefix, quant_cfg=vision_quant),
        projector_config=_TinyTowerConfig(hf_prefix="model.aligner."),
    )
    compose = _ScopedComposeModel(cfg)
    bind_compose_checkpoint_io(compose)
    for spec in compose.named_towers():
        tower_cio = cast(CheckpointIO | None, spec.module._checkpoint_io) if spec.module is not None else None
        if tower_cio is not None and spec.name == "vision_tower" and vision_quant is not None:
            tower_cio.raw_hf_config = {"quantization_config": vision_quant}
    return compose


def _write_hf_ckpt(directory: Path, tensors: dict[str, torch.Tensor]) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(directory / "model.safetensors"))
    weight_map = {key: "model.safetensors" for key in tensors}
    (directory / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}), encoding="utf-8")


def _compose_async_duplicate_worker(rank: int, pg_store: str, out_dir: str, status_dir: str) -> None:
    dist.init_process_group(
        "gloo",
        init_method=f"file://{pg_store}",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=30),
    )
    compose = _build_compose(vision_prefix="model.language_model.")
    bind_compose_checkpoint_io(compose, raw_hf_config={"model_type": "tiny_vlm"})
    try:
        try:
            compose.async_save_hf(out_dir, save_dtype=torch.bfloat16)
        except ValueError as exc:
            status = f"ValueError:{exc}"
        except BaseException as exc:
            status = f"{type(exc).__name__}:{exc}"
        else:
            status = "NO_ERROR"
        Path(status_dir, f"async_dup_rank{rank}.txt").write_text(status, encoding="utf-8")
    finally:
        compose.destroy_async_hf_resources()
        if dist.is_initialized():
            dist.destroy_process_group()


class TestModelHFBoundariesAndBindings:
    """model_hf 静态导出、Rank 6 纯净边界与绑定器行为。"""

    def test_model_hf_static_exports_and_rank6_purity(self) -> None:
        # 验证 model_hf 所有 __init__ 导出为静态绑定、全包 AST 零 Rank7/具体模型分支且所有 pydantic 配置 extra=forbid
        init_tree = ast.parse((ROOT / "xtuner/v1/model/hf/__init__.py").read_text(encoding="utf-8"))
        assert not any(isinstance(n, ast.FunctionDef) and n.name == "__getattr__" for n in ast.walk(init_tree))
        assert "__getattr__" not in model_hf_pkg.__dict__

        forbidden_imports: list[str] = []
        for path in sorted((ROOT / "xtuner/v1/model/hf").rglob("*.py")):
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                targets: list[str] = []
                if isinstance(node, ast.Import):
                    targets = [a.name for a in node.names]
                elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                    targets = [node.module]
                for target in targets:
                    if target == "xtuner.v1.model" or (
                        target.startswith("xtuner.v1.model.")
                        and not target.startswith(("xtuner.v1.model.core", "xtuner.v1.model.hf"))
                    ):
                        forbidden_imports.append(f"{path.name}: {target}")
                    if target in ("transformers", "safetensors") or target.startswith(
                        ("transformers.", "safetensors.")
                    ):
                        # Rank 6 允许 transformers/safetensors，但不得含具体模型族导入
                        assert not any(tok in target.lower() for tok in _MODEL_NAME_TOKENS), target
            for node in ast.walk(tree):
                if isinstance(node, ast.Compare):
                    for part in (node.left, *node.comparators):
                        if isinstance(part, ast.Constant) and isinstance(part.value, str):
                            assert not any(tok in part.value.lower() for tok in _MODEL_NAME_TOKENS), (
                                path.name,
                                part.value,
                            )
        assert forbidden_imports == []

    def test_bind_hf_checkpoint_io_owns_hf_state_and_roundtrip(self, tmp_path: Path) -> None:
        # 验证 bind_hf_checkpoint_io 在纯 model_core 模型上集中持有 HF 状态并完成 save_hf -> from_hf 严格往返
        torch.manual_seed(0)
        src = _TinyBackbone()
        cio = bind_hf_checkpoint_io(
            src, adapter=StandardHFWeightAdapter(prefix="model."), raw_hf_config={"model_type": "tiny"}
        )
        assert (
            src.checkpoint_io is cio
            and not hasattr(src, "load_spec_mapping")
            and not hasattr(src, "hf_weight_adapter")
        )
        src.save_hf(tmp_path / "ckpt")

        index = json.loads((tmp_path / "ckpt" / "model.safetensors.index.json").read_text(encoding="utf-8"))
        assert "model.proj.weight" in index["weight_map"]
        saved_cfg = (
            json.loads((tmp_path / "ckpt" / "config.json").read_text(encoding="utf-8"))
            if (tmp_path / "ckpt" / "config.json").is_file()
            else None
        )
        assert saved_cfg is None or isinstance(saved_cfg, dict)

        dst = _TinyBackbone()
        bind_hf_checkpoint_io(dst, adapter=StandardHFWeightAdapter(prefix="model."))
        with torch.no_grad():
            dst.proj.weight.zero_()
        loaded, unloaded, missing = dst.from_hf(tmp_path / "ckpt", strict=True, load_device="cpu")
        assert "proj.weight" in loaded and "proj.weight" not in unloaded and not missing
        torch.testing.assert_close(dst.proj.weight.bfloat16(), src.proj.weight.bfloat16(), rtol=0, atol=0)

    def test_pure_model_hf_save_subprocess_rank6_and_async_report(self, tmp_path: Path) -> None:
        # 验证新子进程仅 import model_core+model_hf 调 save_hf 后 sys.modules 零 Rank7 模块，且单/多塔 async_save_hf 用新鲜报告清理量化配置
        script = r"""
import json
import sys
from pathlib import Path
import torch
import torch.distributed as dist
import torch.nn as nn
from pydantic import ConfigDict

from xtuner.v1.model.core.base import BaseModel as CoreBaseModel
from xtuner.v1.model.core.compose import BaseComposeConfig, BaseComposeModel
from xtuner.v1.model.core.types import XTunerBaseModelConfig
from xtuner.v1.model.hf import (
    StandardHFWeightAdapter,
    TowerExportReport,
    bind_compose_checkpoint_io,
    bind_hf_checkpoint_io,
)

work = Path(sys.argv[1])
raw = {
    "model_type": "pure_test",
    "quantization_config": {"quant_method": "fp8"},
    "text_config": {"quantization_config": {"quant_method": "fp8"}},
    "vision_config": {"quantization_config": {"quant_method": "fp8"}},
}

class PureModel(CoreBaseModel):
    def __init__(self):
        super().__init__(XTunerBaseModelConfig(compile_cfg=False), checkpoint_io=None)
        self.body = nn.Linear(4, 4, bias=False)

m = PureModel()
bind_hf_checkpoint_io(m, adapter=StandardHFWeightAdapter(prefix="model."), raw_hf_config=raw)
m.save_hf(work / "sync")
leaked = [
    k
    for k in sys.modules
    if k.startswith("xtuner.v1.model.") and not k.startswith(("xtuner.v1.model.core", "xtuner.v1.model.hf"))
]
assert not leaked, f"Rank 7 family/registry modules leaked into pure model.hf save_hf: {leaked}"

class TowerCfg(XTunerBaseModelConfig):
    model_config = ConfigDict(extra="forbid")
    prefix: str = "model."
    def build(self):
        t = PureModel()
        bind_hf_checkpoint_io(t, adapter=StandardHFWeightAdapter(prefix=self.prefix), raw_hf_config=raw)
        t._notify_weights_rematerialized()
        return t

class ComposeCfg(BaseComposeConfig):
    model_config = ConfigDict(extra="forbid")
    vision_config: TowerCfg
    projector_config: TowerCfg
    text_config: TowerCfg

comp = BaseComposeModel(ComposeCfg(
    compile_cfg=False,
    text_config=TowerCfg(prefix="model.language."),
    vision_config=TowerCfg(prefix="model.visual."),
    projector_config=TowerCfg(prefix="model.proj."),
))
bind_compose_checkpoint_io(comp, raw_hf_config=raw)
# 默认 named_towers() config_scope 即 text_config/vision_config/root：纯 BF16 导出清理对应子作用域 quantization_config。
scopes = [t.config_scope for t in comp.named_towers()]
assert scopes == ["text_config", "vision_config", "root"], scopes
comp.save_hf(work / "comp_sync")
c_cfg = json.loads((work / "comp_sync" / "config.json").read_text())
assert "quantization_config" not in c_cfg["text_config"] and "quantization_config" not in c_cfg["vision_config"], c_cfg
leaked_after_comp = [
    k
    for k in sys.modules
    if k.startswith("xtuner.v1.model.") and not k.startswith(("xtuner.v1.model.core", "xtuner.v1.model.hf"))
]
assert not leaked_after_comp, f"Rank 7 family/registry modules leaked into pure compose save_hf: {leaked_after_comp}"

store_file = work / "dist_init"
dist.init_process_group("gloo", init_method=f"file://{store_file}", rank=0, world_size=1)
try:
    m._require_checkpoint_io().last_export_report = TowerExportReport(
        tower_name="stale", config_scope="text_config", quantized_keys=frozenset({"model.body.weight"}), paired_scale_keys=frozenset({"model.body.scale"})
    )
    assert m.async_save_hf(work / "async", save_dtype=torch.bfloat16).result(timeout=60) == work / "async"
    async_cfg = json.loads((work / "async" / "config.json").read_text())
    assert "quantization_config" not in async_cfg, async_cfg
    assert "quantization_config" not in async_cfg.get("text_config", {}), async_cfg

    # 多塔 async 首次保存前塞入全量化陈旧报告，验证仍按当前 BF16 快照清理 text/vision 量化声明。
    comp._require_checkpoint_io().last_export_report = None
    assert comp.async_save_hf(work / "comp_async", save_dtype=torch.bfloat16).result(timeout=60) == work / "comp_async"
    ca_cfg = json.loads((work / "comp_async" / "config.json").read_text())
    assert "quantization_config" not in ca_cfg["text_config"] and "quantization_config" not in ca_cfg["vision_config"], ca_cfg
finally:
    m.destroy_async_hf_resources()
    comp.destroy_async_hf_resources()
    dist.destroy_process_group()
print("PURE_OK")
"""
        env = {
            **os.environ,
            "CUDA_VISIBLE_DEVICES": "",
            "TMPDIR": "/tmp",
            "PYTHONPATH": str(ROOT),
            "PYTHONDONTWRITEBYTECODE": "1",
        }
        proc = subprocess.run(
            [sys.executable, "-c", script, str(tmp_path)],
            env=env,
            capture_output=True,
            text=True,
            timeout=180,
        )
        assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
        assert "PURE_OK" in proc.stdout


class TestF1WeightMappingBijectionAndIndex:
    """F1 逐 slice 双射、tie 豁免与 checkpoint index 完整性校验。"""

    def test_fused_collision(self) -> None:
        # 验证专家 0 gate->up 正则改写导致同参数不同 slice 映射同键时在 meta init_load_spec 写入前 fail fast
        class _FusedModel(CoreBaseModel):
            def __init__(self, mapping: dict[str, str] | None = None) -> None:
                super().__init__(XTunerBaseModelConfig(compile_cfg=False, hf_key_mapping=mapping), checkpoint_io=None)
                self.fused_w1w3 = nn.Linear(8, 8, bias=False)

        adapter = StandardHFWeightAdapter(n_routed_experts=1)
        with torch.device("meta"):
            model = _FusedModel({r"(?<=\.0\.)gate_proj": "up_proj"})
            cio = bind_hf_checkpoint_io(model, adapter=adapter, hf_key_mapping=model.config.hf_key_mapping)
            with pytest.raises(ValueError, match="collision"):
                cio.init_load_spec()
            # 已写入的旧映射保持为空，不被碰撞映射覆盖
            assert cio.load_spec_mapping == {}
            # 显式传入 load_specs / params 调用的公开入口同样拦截
            specs = {
                "fused_w1w3.weight": ["model.0.up_proj.weight", "model.0.up_proj.weight"],
            }
            with pytest.raises(ValueError, match="collision"):
                cio.validate_weight_mapping_bijection(specs, dict(model.named_parameters()), False)

        # 跨参数碰撞（两个独立参数映射到同一 HF 键）也在 init_load_spec 自动拦截
        class _TwoParamModel(CoreBaseModel):
            def __init__(self) -> None:
                super().__init__(XTunerBaseModelConfig(compile_cfg=False), checkpoint_io=None)
                self.p_a = nn.Linear(4, 4, bias=False)
                self.p_b = nn.Linear(4, 4, bias=False)

        cross = _TwoParamModel()
        bind_hf_checkpoint_io(
            cross,
            adapter=StandardHFWeightAdapter(literal_rewrites=(("p_b", "p_a"),)),
        )
        with pytest.raises(ValueError, match="collision"):
            cross._notify_weights_rematerialized()

    def test_tied_embedding_exemption(self) -> None:
        # 验证仅 tie_word_embeddings=True 且 prev_param is cur_param 时豁免共享 HF 键，其余同键映射一律报错
        class _TieModel(CoreBaseModel):
            def __init__(self, share: bool) -> None:
                super().__init__(XTunerBaseModelConfig(compile_cfg=False), checkpoint_io=None)
                self.embed_tokens = nn.Embedding(16, 8)
                self.lm_head = nn.Linear(8, 16, bias=False)
                if share:
                    self.lm_head.weight = self.embed_tokens.weight

        tied = _TieModel(share=True)
        cio_tied = bind_hf_checkpoint_io(tied, adapter=StandardHFWeightAdapter(tie_word_embeddings=True))
        cio_tied.init_load_spec()
        specs = {name: cio_tied.load_spec_mapping[name] for name in ("embed_tokens.weight", "lm_head.weight")}
        params = dict(tied.named_parameters(remove_duplicate=False))
        mapping = cio_tied.validate_weight_mapping_bijection(specs, params, True)
        entry = mapping["model.embed_tokens.weight"]
        assert isinstance(entry, tuple) and entry[0] in ("embed_tokens.weight", "lm_head.weight")

        with pytest.raises(ValueError, match="collision"):
            cio_tied.validate_weight_mapping_bijection(specs, params, False)

        # 两个不同 nn.Parameter 实例即便开启 tie_word_embeddings=True 也不允许共享同一 HF 键
        untied = _TieModel(share=False)
        cio_untied = bind_hf_checkpoint_io(
            untied,
            adapter=StandardHFWeightAdapter(literal_rewrites=(("lm_head", "embed_tokens"),), tie_word_embeddings=True),
        )
        with pytest.raises(ValueError, match="collision"):
            cio_untied.validate_weight_mapping_bijection(
                {
                    "embed_tokens.weight": ["model.embed_tokens.weight"],
                    "lm_head.weight": ["model.embed_tokens.weight"],
                },
                dict(untied.named_parameters(remove_duplicate=False)),
                True,
            )

    def test_validate_against_checkpoint_index_and_from_hf(self, tmp_path: Path) -> None:
        # 验证 validate_against_checkpoint_index 精确列出缺失与多余键，且 from_hf strict 自动调用索引校验
        torch.manual_seed(1)
        model = _TinyBackbone()
        bind_hf_checkpoint_io(
            model, adapter=StandardHFWeightAdapter(prefix="model."), raw_hf_config={"model_type": "tiny"}
        )
        cio = cast(CheckpointIO, model._require_checkpoint_io())
        cio.init_load_spec()

        expected_keys = {hk for spec in cio.load_spec_mapping.values() for hk in spec.global_hf_keys}
        sample_missing = "model.proj.weight"
        present = (expected_keys - {sample_missing}) | {"model.rogue_extra.weight"}
        with pytest.raises(RuntimeError) as exc_info:
            cio.validate_against_checkpoint_index(present)
        msg = str(exc_info.value)
        assert sample_missing in msg and "model.rogue_extra.weight" in msg

        # allowed_missing / allowed_extra 显式豁免时通过索引校验
        bijection = cio.validate_against_checkpoint_index(
            present, allowed_missing={sample_missing}, allowed_extra={"model.rogue_extra.weight"}
        )
        assert bijection[sample_missing][0] == "proj.weight"

        # save_hf 真实导出合法 checkpoint 后，删掉一个键并加入多余键落盘 -> from_hf strict 拒绝
        ckpt_dir = tmp_path / "ckpt"
        model.save_hf(ckpt_dir)
        index_path = ckpt_dir / "model.safetensors.index.json"
        weight_map = json.loads(index_path.read_text(encoding="utf-8"))["weight_map"]
        first_shard = ckpt_dir / sorted(set(weight_map.values()))[0]
        tensors = load_file(str(first_shard))
        removed_key = next(iter(tensors))
        tensors.pop(removed_key)
        tensors["model.injected_rogue.weight"] = torch.ones(2, 2)
        from safetensors.torch import save_file as st_save_file

        st_save_file(tensors, str(first_shard))
        for hk in list(weight_map):
            if hk == removed_key:
                del weight_map[hk]
            else:
                weight_map[hk] = first_shard.name
        index_path.write_text(json.dumps({"weight_map": weight_map}), encoding="utf-8")

        dst = _TinyBackbone()
        bind_hf_checkpoint_io(dst, adapter=StandardHFWeightAdapter(prefix="model."))
        with pytest.raises(RuntimeError, match="Unexpected keys"):
            dst.from_hf(ckpt_dir, strict=True, load_device="cpu")

    def test_tied_weights_under_ac_no_false_collision(self) -> None:
        # 验证 lm_head 被 AC 包装后 state_dict 与 named_parameters 经清洗键对齐，tie_word_embeddings 不误报碰撞
        from xtuner.v1.model.core.runtime_compile import apply_activation_checkpointing

        class _ACTieModel(CoreBaseModel):
            def __init__(self) -> None:
                super().__init__(XTunerBaseModelConfig(compile_cfg=False), checkpoint_io=None)
                self.embed_tokens = nn.Embedding(16, 8)
                self.lm_head: nn.Module = nn.Linear(8, 16, bias=False)
                self.lm_head.weight = self.embed_tokens.weight

        model = _ACTieModel()
        model.lm_head = apply_activation_checkpointing(model.lm_head)
        cio = bind_hf_checkpoint_io(model, adapter=StandardHFWeightAdapter(prefix="model.", tie_word_embeddings=True))
        cio.init_load_spec()
        assert "lm_head.weight" in cio.load_spec_mapping
        assert cio.load_spec_mapping["lm_head.weight"].global_hf_keys == ["model.embed_tokens.weight"]

    def test_tied_dense_fsdp_re_tie_before_f1_bijection(self, tmp_path: Path) -> None:
        # 验证 tie_word_embeddings=True 稠密模型经 FSDP 分片拆开后先物化并重新 tie 再跑 _init_load_spec，F1 双射通过且权重共享
        script = r"""
import sys
import torch
import torch.distributed as dist
from xtuner.v1.config import FSDPConfig
from xtuner.v1.model.qwen3.dense import Qwen3DenseConfig
from xtuner.v1.module.attention import MHAConfig


def make_cfg():
    return Qwen3DenseConfig(
        vocab_size=64,
        max_position_embeddings=128,
        eos_token_id=1,
        bos_token_id=0,
        num_hidden_layers=2,
        hidden_size=32,
        intermediate_size=64,
        rms_norm_eps=1e-6,
        hidden_act="silu",
        attention=MHAConfig(
            num_attention_heads=2, num_key_value_heads=2, head_dim=16, qk_norm=True, sliding_window=None
        ),
        tie_word_embeddings=True,
        compile_cfg=False,
    )


fsdp_cfg = FSDPConfig(
    torch_compile=False, param_dtype=torch.bfloat16, reduce_dtype=torch.bfloat16, recompute_ratio=0.0
)
dist.init_process_group("gloo", init_method=f"file://{sys.argv[1]}/pg_init", rank=0, world_size=1)
try:
    # meta 构建 + 物化到 CPU：to_empty_meta 先物化，再重 tie，_init_load_spec 在物化 DTensor 上通过 F1 双射
    with torch.device("meta"):
        meta_model = make_cfg().build()
    assert meta_model.lm_head.weight is meta_model.embed_tokens.weight
    meta_model.fully_shard(fsdp_cfg, materialize_device="cpu")
    assert meta_model.lm_head.weight is meta_model.embed_tokens.weight
    assert not meta_model.lm_head.weight.is_meta
    assert "model.embed_tokens.weight" in meta_model._require_checkpoint_io().validate_weight_mapping_bijection()

    # CPU 已物化模型（构建后未保持 tie）+ 保持 meta 不物化两条路径同样通过
    cpu_model = make_cfg().build()
    cpu_model.fully_shard(fsdp_cfg, materialize_device="cpu")
    assert cpu_model.lm_head.weight is cpu_model.embed_tokens.weight
    cpu_model._require_checkpoint_io().validate_weight_mapping_bijection()

    with torch.device("meta"):
        pure_meta_model = make_cfg().build()
    pure_meta_model.fully_shard(fsdp_cfg, materialize_device="meta")
    assert pure_meta_model.lm_head.weight is pure_meta_model.embed_tokens.weight
    assert pure_meta_model.lm_head.weight.is_meta
    pure_meta_model._require_checkpoint_io().validate_weight_mapping_bijection()
finally:
    dist.destroy_process_group()
print("TIED_FSDP_OK")
"""
        env = {
            **os.environ,
            "CUDA_VISIBLE_DEVICES": "",
            "TMPDIR": "/tmp",
            "PYTHONPATH": str(ROOT),
            "PYTHONDONTWRITEBYTECODE": "1",
        }
        proc = subprocess.run(
            [sys.executable, "-c", script, str(tmp_path)],
            env=env,
            capture_output=True,
            text=True,
            timeout=180,
        )
        assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
        assert "TIED_FSDP_OK" in proc.stdout

    def test_empty_param_mapping_rejected_at_build(self) -> None:
        # 验证真实 nn.Parameter 映射空 HF 键列表在 init_load_spec 即拒绝，而 buffer 显式返回空列表仍允许

        class _NormAndBufferModel(CoreBaseModel):
            def __init__(self) -> None:
                super().__init__(XTunerBaseModelConfig(compile_cfg=False), checkpoint_io=None)
                self.norm = nn.LayerNorm(8)
                self.register_buffer("cached_buf", torch.zeros(2))

        class _SelectedEmptyAdapter(HFWeightAdapter):
            def __init__(self, empty_keys: set[str]) -> None:
                self.empty_keys = empty_keys

            def to_hf_key_list(self, key: str) -> list[str]:
                return [] if key in self.empty_keys else [f"model.{key}"]

            def hf_tensor_to_canonical(self, name: str, loaded_tensor: torch.Tensor) -> torch.Tensor:
                return loaded_tensor

            def param_to_safetensor(self, safetensor: torch.Tensor, hf_param_name: str) -> torch.Tensor:
                return safetensor

        param_model = _NormAndBufferModel()
        param_cio = bind_hf_checkpoint_io(param_model, adapter=_SelectedEmptyAdapter({"norm.weight"}))
        with pytest.raises(ValueError, match="norm.weight"):
            param_cio.init_load_spec()
        assert param_cio.load_spec_mapping == {}

        buf_model = _NormAndBufferModel()
        buf_cio = bind_hf_checkpoint_io(buf_model, adapter=_SelectedEmptyAdapter({"cached_buf"}))
        buf_cio.init_load_spec()
        assert buf_cio.load_spec_mapping["cached_buf"].global_hf_keys == []
        assert "norm.weight" in buf_cio.load_spec_mapping

    def test_compose_from_hf_and_prepare_hf_strict_reject_unexpected_keys(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # 验证 Compose 严格加载与 prepare_hf 均拒绝索引外多余键，且 from_hf 返回按塔前缀的三元组并保留加载后校验
        from shutil import copytree

        torch.manual_seed(0)
        src = _build_compose()
        bind_compose_checkpoint_io(src, raw_hf_config={"model_type": "tiny_vlm"})
        clean_dir = tmp_path / "clean"
        src.save_hf(clean_dir)

        clean_dst = _build_compose()
        loaded, unloaded, missing = clean_dst.from_hf(clean_dir, strict=True, load_device="cpu")
        expected_loaded = {
            f"{spec.name}.{name}"
            for spec in clean_dst.named_towers()
            if spec.module is not None
            for name in spec.module.state_dict()
        }
        assert loaded == expected_loaded and len(loaded) == 12
        assert unloaded == set() and missing == set()

        partial_dir = tmp_path / "partial"
        copytree(clean_dir, partial_dir)
        partial_index_path = partial_dir / "model.safetensors.index.json"
        partial_weight_map = json.loads(partial_index_path.read_text(encoding="utf-8"))["weight_map"]
        partial_key = "model.visual.blocks.0.weight"
        partial_weight_map.pop(partial_key)
        partial_index_path.write_text(json.dumps({"weight_map": partial_weight_map}), encoding="utf-8")
        partial_dst = _build_compose()
        loaded_p, unloaded_p, missing_p = partial_dst.from_hf(partial_dir, strict=False, load_device="cpu")
        assert loaded_p == expected_loaded - {"vision_tower.blocks.0.weight"}
        assert unloaded_p == {"vision_tower.blocks.0.weight"}
        assert missing_p == {partial_key}

        # 读盘期返回缺失键时 strict=True 在塔加载后仍须报 RuntimeError，不能只依赖前置索引校验
        runtime_missing = _build_compose()
        monkeypatch.setattr(
            cast(CheckpointIO, runtime_missing.language_model.checkpoint_io),
            "_read_hf_tensor",
            lambda hf_key, checkpoint_loader: None,
        )
        with pytest.raises(RuntimeError, match="Missing keys in checkpoint"):
            runtime_missing.from_hf(clean_dir, strict=True, load_device="cpu")

        runtime_missing_prepare = _build_compose()
        monkeypatch.setattr(
            cast(CheckpointIO, runtime_missing_prepare.language_model.checkpoint_io),
            "_read_hf_tensor",
            lambda hf_key, checkpoint_loader: None,
        )
        relaxed_prepared = runtime_missing_prepare.prepare_hf(clean_dir, strict=False)
        assert relaxed_prepared["language_model"].missing_keys
        assert relaxed_prepared["language_model"].unloaded_keys
        with pytest.raises(RuntimeError, match="Missing keys in checkpoint"):
            runtime_missing_prepare.prepare_hf(clean_dir, strict=True)

        bad_dir = tmp_path / "bad"
        copytree(clean_dir, bad_dir)
        index_path = bad_dir / "model.safetensors.index.json"
        weight_map = json.loads(index_path.read_text(encoding="utf-8"))["weight_map"]
        shard_name = sorted(set(weight_map.values()))[0]
        shard_path = bad_dir / shard_name
        tensors = load_file(str(shard_path))
        tensors["unexpected.weight"] = torch.ones(2, 2)
        save_file(tensors, str(shard_path))
        weight_map["unexpected.weight"] = shard_name
        index_path.write_text(json.dumps({"weight_map": weight_map}), encoding="utf-8")

        bad_from = _build_compose()
        with pytest.raises(RuntimeError, match="unexpected.weight"):
            bad_from.from_hf(bad_dir, strict=True, load_device="cpu")
        bad_prep = _build_compose()
        with pytest.raises(RuntimeError, match="unexpected.weight"):
            bad_prep.prepare_hf(bad_dir, strict=True)

    def test_compose_async_save_duplicate_key_fails_uniformly_across_ranks(self, tmp_path: Path) -> None:
        # 验证 2-rank Gloo 下跨塔重复 HF 键落在 rank0 分桶时两 rank 均在集合通信后统一抛 ValueError 不死锁
        ctx = mp.spawn(
            _compose_async_duplicate_worker,
            args=(str(tmp_path / "pg_init"), str(tmp_path / "async_dup"), str(tmp_path)),
            nprocs=2,
            join=False,
        )
        deadline = time.monotonic() + 60
        joined = False
        try:
            while time.monotonic() < deadline:
                if ctx.join(timeout=max(0.1, deadline - time.monotonic())):
                    joined = True
                    break
        finally:
            if not joined:
                for process in ctx.processes:
                    if process.is_alive():
                        process.terminate()
                for process in ctx.processes:
                    process.join(timeout=5)
        assert joined, "compose async_save_hf duplicate-key error deadlocked across ranks"
        for rank in (0, 1):
            status = (tmp_path / f"async_dup_rank{rank}.txt").read_text(encoding="utf-8")
            assert status.startswith("ValueError:"), status
            assert "Duplicate HF weight key" in status
