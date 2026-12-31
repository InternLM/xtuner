"""BaseComposeModel 多塔基础设施与声明式 FSDPBlockGroup 分片的行为测试。

TestNamedTowersAndPrefetchChain
    test_default_three_tower_named_and_prefetch  默认 3 塔声明顺序、hf_save_prefix 与预取边精确串接
    test_none_tower_skipped_everywhere  vision/projector 为 None 时预取链与权重同步塔列表自动跳过
    test_four_tower_omni_prefetch_chain  4+ 塔 Omni（音频+视觉+双投影）按 named_towers 顺序串接首尾块
    test_iter_weight_sync_towers_language_only  language_only 仅保留 is_language 塔且跳过 None 塔
    test_prefetch_chain_no_embed_tokens_self_prefetch_guard  语言塔无 embed_tokens 时不产生 (lang, [lang]) 自预取边
TestShardVisionTowerGuards
    test_shard_vision_tower_list_blocks_ac_fail_fast  FSDPBlockGroup 非 ModuleList 且触发 AC 时立即 TypeError 无副作用
TestBaseComposeModelLifecycle
    test_multitower_save_and_from_hf_roundtrip  多塔 save_hf 前缀/索引与 from_hf 精确还原、跳过 None 塔
    test_async_save_hf_skips_none_tower  异步 save_hf 按 named_towers 与 hf_save_prefix 导出并跳过 None 塔
    test_prepare_and_materialize_prepared_hf_skips_none  两阶段 HF 加载按 named_towers 键名转发并跳过 None 塔
    test_materialize_prepared_hf_missing_key_raises  materialize_prepared_hf 缺少对应塔 prepared 键时显式 KeyError
    test_init_weights_and_freeze_skip_none  init_weights 与 freeze 配置在 None 塔下正常执行
    test_real_vlm_subclasses_default_towers  InternS1/Qwen3VL/GLM53 子类直接继承默认接口且契约一致
TestAttachZeroDummyVisual
    test_zero_dummy_preserves_values_and_backward  dummy*0 不改数值且把 dummy 计算图接入反向
    test_zero_dummy_casts_to_inputs_dtype  dummy 输出不同 dtype 时乘积转换回 inputs_embeds dtype 保持数值不变
    test_only_llm_forward_skips_dummy  only_llm_forward=True 时跳过 dummy 前向
    test_unsharded_subtower_preserves_fp32_param_names_and_only_llm_skips_prefetch  fully_shard=False 视觉塔保留 fp32_param_names 精度且 only_llm_forward=True 跳过非语言预取边
TestShardVisionTowerAndFSDPSymmetry (2-GPU distributed via mp.spawn)
    test_shard_vision_tower_fp32_ac_fsdp_forward_backward  FSDPSharder+FSDPBlockGroup 下 fp32 主权重、vision AC、DTensor 分片及 list+ratio=0 正控
    test_compose_fully_shard_none_tower_and_dummy_symmetry  含 None 塔的 compose fully_shard 成功且空媒体 dummy 保证 FSDP 对称
"""

from __future__ import annotations

import os
import tempfile
from collections.abc import Sequence
from datetime import timedelta
from pathlib import Path
from typing import Any, cast
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn
from torch.distributed.device_mesh import DeviceMesh, init_device_mesh
from torch.distributed.fsdp import FSDPModule, fully_shard
from torch.distributed.tensor import DTensor

from xtuner.v1.config import FSDPConfig
from xtuner.v1.model.core import (
    BaseComposeConfig,
    BaseComposeModel,
    BaseModel,
    FSDPBlockGroup,
    FSDPSharder,
    FSDPShardPlan,
    ParallelTopology,
    TowerSpec,
    XTunerBaseModelConfig,
)
from xtuner.v1.model.glm53 import Glm53BaseConfig
from xtuner.v1.model.hf import StandardHFWeightAdapter, bind_compose_checkpoint_io, bind_hf_checkpoint_io
from xtuner.v1.model.intern_s1 import InternS1MiniConfig
from xtuner.v1.model.qwen3_vl import Qwen3VLDense2BConfig


class _TowerConfig(XTunerBaseModelConfig):
    kind: str = "block"
    hidden: int = 16
    n_blocks: int = 2
    hf_prefix: str = "model.tower."
    fully_shard: bool = True

    def build(self) -> _TinyTower:
        if self.kind == "plain":
            return _TinyTower(self)
        return _BlockTower(self)


class _TinyTower(BaseModel):
    def __init__(self, config: _TowerConfig) -> None:
        super().__init__(config)
        bind_hf_checkpoint_io(
            self,
            adapter=StandardHFWeightAdapter(prefix=config.hf_prefix, unprefixed_roots=()),
        )
        self.config: _TowerConfig = config
        self.blocks = nn.ModuleList(
            [nn.Linear(config.hidden, config.hidden, bias=False) for _ in range(config.n_blocks)]
        )
        self.proj = nn.Linear(config.hidden, config.hidden, bias=False)
        self._notify_weights_rematerialized()

    @torch.no_grad()
    def init_weights(self) -> None:
        for idx, p in enumerate(self.parameters()):
            vals = torch.sin(torch.arange(p.numel(), dtype=torch.float32).reshape(p.shape) * 0.21 + idx * 0.7)
            p.copy_(vals.reshape(p.shape).to(p.dtype) + 0.1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x
        for blk in self.blocks:
            h = torch.relu(blk(h)) + h
        return self.proj(h)


class _BlockTower(_TinyTower):
    def fsdp_block_groups(self, fsdp_config: FSDPConfig) -> Sequence[FSDPBlockGroup]:
        return (
            FSDPBlockGroup(
                blocks=self.blocks,
                recompute_ratio=fsdp_config.vision_recompute_ratio,
                shard_each_block=bool(self.config.fully_shard),
                cast_forward_inputs=False,
                reshard_after_forward=True,
                prefetch=True,
            ),
        )


class _BareLangModel(BaseModel):
    """Minimal language backbone without embed_tokens or layers for self-
    prefetch guard tests."""

    def __init__(self) -> None:
        super().__init__(XTunerBaseModelConfig())
        bind_hf_checkpoint_io(self, adapter=StandardHFWeightAdapter(prefix="model.", unprefixed_roots=()))
        self.w = nn.Linear(4, 4, bias=False)


class _LanguageTower(_BlockTower):
    def __init__(self, config: _TowerConfig) -> None:
        super().__init__(config)
        self.embed_tokens = nn.Embedding(64, config.hidden)
        self.layers = nn.ModuleDict({"0": nn.Linear(config.hidden, config.hidden, bias=False)})

    def fully_shard(self, fsdp_config: FSDPConfig, *, materialize_device: Any = None) -> Any:
        topo = ParallelTopology.build(simple_1d=True)
        self.fsdp_config = fsdp_config
        self._apply_topology(topo)
        mp_policy = torch.distributed.fsdp.MixedPrecisionPolicy(
            param_dtype=fsdp_config.param_dtype, reduce_dtype=fsdp_config.reduce_dtype
        )
        self.precision.set_default_mp_policy(mp_policy)
        self.sync_precision()
        fully_shard(self.embed_tokens, mesh=topo.shard_mesh, mp_policy=mp_policy)
        for blk in self.blocks:
            fully_shard(blk, mesh=topo.shard_mesh, mp_policy=mp_policy)
        for layer in self.layers.values():
            fully_shard(layer, mesh=topo.shard_mesh, mp_policy=mp_policy)
        self._sharder.shard_module(
            self,
            self,
            mesh=topo.shard_mesh,
            world_mesh=topo.world_mesh,
            precision=self.precision,
            reshard_after_forward=fsdp_config.reshard_after_forward,
            offload_policy=None,
        )
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.embed_tokens(x) if x.dtype in (torch.long, torch.int) else x
        for blk in self.blocks:
            h = h + blk(h)
        return self.layers["0"](h)


class _LangConfig(_TowerConfig):
    def build(self) -> _LanguageTower:
        return _LanguageTower(self)


class _NoneComposeConfig(BaseComposeConfig):
    vision_config: _TowerConfig | None = None  # type: ignore[assignment]
    projector_config: _TowerConfig | None = None  # type: ignore[assignment]
    text_config: _LangConfig  # type: ignore[assignment]


def _tiny_lm_cfg(prefix: str = "model.language_model.") -> _LangConfig:
    return _LangConfig(kind="lang", hf_prefix=prefix)


class _ForwardCompose(BaseComposeModel):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        lang: Any = self.language_model
        emb = lang.embed_tokens(x) if x.dtype in (torch.long, torch.int) else x
        if self.multi_modal_projector is not None:
            proj: Any = self.multi_modal_projector
            emb = self.attach_zero_dummy_visual(
                emb,
                lambda: proj(torch.randn(1, emb.shape[1], emb.shape[-1], device=emb.device, dtype=emb.dtype)),
            )
        return lang(emb)


def _build_compose(vision: _TowerConfig | None, proj: _TowerConfig | None) -> BaseComposeModel:
    cfg = _NoneComposeConfig(vision_config=vision, projector_config=proj, text_config=_tiny_lm_cfg())
    model = BaseComposeModel(cfg)
    bind_compose_checkpoint_io(model)
    return model


class _OmniComposeConfig(BaseComposeConfig):
    vision_config: _TowerConfig | None = None  # type: ignore[assignment]
    projector_config: _TowerConfig | None = None  # type: ignore[assignment]
    text_config: _LangConfig  # type: ignore[assignment]
    audio_tower_config: _TowerConfig | None = None
    audio_projector_config: _TowerConfig | None = None


class _OmniComposeModel(BaseComposeModel):
    def __init__(self, config: _OmniComposeConfig) -> None:
        super().__init__(config)
        self.audio_tower = config.audio_tower_config.build() if config.audio_tower_config is not None else None
        self.audio_projector = (
            config.audio_projector_config.build() if config.audio_projector_config is not None else None
        )

    def named_towers(self) -> tuple[TowerSpec, ...]:
        return (
            TowerSpec("language_model", self.language_model, "model-language", is_language=True),
            TowerSpec("audio_tower", self.audio_tower, "model-audio"),
            TowerSpec("audio_projector", self.audio_projector, "model-audio-proj"),
            TowerSpec("vision_tower", self.vision_tower, "model-vision"),
            TowerSpec("multi_modal_projector", self.multi_modal_projector, "model-projector"),
        )


def _named_module_names(
    chain: list[tuple[nn.Module, list[nn.Module]]], compose: BaseComposeModel
) -> list[tuple[str, list[str]]]:
    name_by_id: dict[int, str] = {}
    for mod_name, mod in compose.named_modules():
        name_by_id.setdefault(id(mod), mod_name)
    return [(name_by_id[id(src)], [name_by_id.get(id(t), type(t).__name__) for t in tgts]) for src, tgts in chain]


class TestNamedTowersAndPrefetchChain:
    """多塔声明、动态预取链与 RL 同步塔列表的契约。"""

    def test_default_three_tower_named_and_prefetch(self) -> None:
        # 默认 3 塔顺序为 language/vision/projector，预取链串接 embed_tokens -> ViT 首末块 -> projector -> LM -> layers.0
        compose = _build_compose(
            _TowerConfig(hf_prefix="model.visual."), _TowerConfig(kind="plain", hf_prefix="model.visual.merger.")
        )
        specs = compose.named_towers()
        assert [(s.name, s.hf_save_prefix, s.is_language) for s in specs] == [
            ("language_model", "model-language", True),
            ("vision_tower", "model-vision", False),
            ("multi_modal_projector", "model-projector", False),
        ]
        named_edges = _named_module_names(compose.prefetch_chain(), compose)
        assert named_edges == [
            ("language_model.embed_tokens", ["vision_tower.blocks.0"]),
            ("vision_tower.blocks.1", ["multi_modal_projector"]),
            ("multi_modal_projector", ["language_model"]),
            ("language_model", ["language_model.layers.0"]),
        ]

    def test_none_tower_skipped_everywhere(self) -> None:
        # vision_tower 为 None 时预取链直连 projector，iter_weight_sync_towers 跳过 None 塔
        compose = _build_compose(None, _TowerConfig(kind="plain", hf_prefix="model.multi_modal_projector."))
        named_edges = _named_module_names(compose.prefetch_chain(), compose)
        assert named_edges == [
            ("language_model.embed_tokens", ["multi_modal_projector"]),
            ("multi_modal_projector", ["language_model"]),
            ("language_model", ["language_model.layers.0"]),
        ]
        assert [n for n, _ in compose.iter_weight_sync_towers()] == ["language_model", "multi_modal_projector"]
        assert compose.vision_tower is None

        compose_all_none = _build_compose(None, None)
        assert _named_module_names(compose_all_none.prefetch_chain(), compose_all_none) == [
            ("language_model.embed_tokens", ["language_model"]),
            ("language_model", ["language_model.layers.0"]),
        ]
        assert [n for n, _ in compose_all_none.iter_weight_sync_towers()] == ["language_model"]

    def test_four_tower_omni_prefetch_chain(self) -> None:
        # 4+ 塔 Omni 按 named_towers 声明顺序串接非语言塔首尾块，无 fsdp_block_groups 的塔整塔接入，None 塔跳过
        cfg = _OmniComposeConfig(
            text_config=_tiny_lm_cfg(),
            audio_tower_config=_TowerConfig(kind="block", n_blocks=3),
            audio_projector_config=_TowerConfig(kind="plain"),
            vision_config=None,
            projector_config=_TowerConfig(kind="plain"),
        )
        omni = _OmniComposeModel(cfg)
        assert omni.vision_tower is None
        # 无 fsdp_block_groups 整塔接入：用 _TinyTower（有）与 _PlainTower（无）核对差异
        named_edges = _named_module_names(omni.prefetch_chain(), omni)
        assert named_edges == [
            ("language_model.embed_tokens", ["audio_tower.blocks.0"]),
            ("audio_tower.blocks.2", ["audio_projector"]),
            ("audio_projector", ["multi_modal_projector"]),
            ("multi_modal_projector", ["language_model"]),
            ("language_model", ["language_model.layers.0"]),
        ]

        # 蓝图 Section 8 形态：audio_projector 与 multi_modal_projector 均参与，中间 vision_tower=None
        assert [n for n, _ in omni.iter_weight_sync_towers()] == [
            "language_model",
            "audio_tower",
            "audio_projector",
            "multi_modal_projector",
        ]

    def test_iter_weight_sync_towers_language_only(self) -> None:
        # language_only=True 仅导出 is_language=True 的塔，False 时按声明顺序导出全部非 None 塔
        cfg = _OmniComposeConfig(
            text_config=_tiny_lm_cfg(),
            audio_tower_config=_TowerConfig(kind="block"),
            audio_projector_config=_TowerConfig(kind="plain"),
            vision_config=_TowerConfig(kind="block"),
            projector_config=_TowerConfig(kind="plain"),
        )
        omni = _OmniComposeModel(cfg)
        full = omni.iter_weight_sync_towers(language_only=False)
        assert [n for n, _ in full] == [
            "language_model",
            "audio_tower",
            "audio_projector",
            "vision_tower",
            "multi_modal_projector",
        ]
        for name, mod in full:
            assert getattr(omni, name) is mod
        lang_only = omni.iter_weight_sync_towers(language_only=True)
        assert [n for n, _ in lang_only] == ["language_model"]

    def test_prefetch_chain_no_embed_tokens_self_prefetch_guard(self) -> None:
        # 语言塔无 embed_tokens 且无非语言塔时跳过 (lang, [lang])；有非语言塔时只形成跨塔双向边无自环
        bare = _BareLangModel()
        compose_only = _build_compose(None, None)
        compose_only.language_model = bare
        assert compose_only.prefetch_chain() == []

        compose_with_proj = _build_compose(None, _TowerConfig(kind="plain"))
        compose_with_proj.language_model = bare
        proj = compose_with_proj.multi_modal_projector
        chain = compose_with_proj.prefetch_chain()
        assert chain == [(bare, [proj]), (proj, [bare])]
        assert all(src is not tgt for src, tgts in chain for tgt in tgts)


class TestShardVisionTowerGuards:
    """FSDPBlockGroup 的 AC 容器 fail-fast 守卫。"""

    def test_shard_vision_tower_list_blocks_ac_fail_fast(self) -> None:
        # 传入普通 list 且 recompute_ratio>0 时 FSDPSharder 立即抛 TypeError，且不修改 tower 块容器
        tower = _TinyTower(_TowerConfig(kind="plain", n_blocks=4))
        fsdp_cfg = FSDPConfig(vision_recompute_ratio=0.5, torch_compile=False)
        blocks_copy = list(tower.blocks)
        plan = FSDPShardPlan(
            fsdp_config=fsdp_cfg,
            topology=ParallelTopology(world_mesh=None, fsdp_mesh=cast(DeviceMesh, object())),
            precision=tower.precision,
            block_groups=(
                FSDPBlockGroup(
                    blocks=blocks_copy,
                    recompute_ratio=fsdp_cfg.vision_recompute_ratio,
                    shard_each_block=False,
                ),
            ),
            shard_root=False,
            should_materialize_meta=False,
        )
        with pytest.raises(TypeError, match="nn.ModuleList"):
            FSDPSharder().shard(tower, plan)
        assert tower.fsdp_config is None
        assert list(tower.blocks) == blocks_copy


class TestBaseComposeModelLifecycle:
    """HF 保存/加载、两阶段加载、初始化与冻结在多塔声明下的一致性。"""

    def test_materialize_prepared_hf_missing_key_raises(self) -> None:
        # 非 None 塔缺少 prepared[spec.name] 时直接索引抛出 KeyError，不静默跳过导致塔留在 meta
        compose = _build_compose(None, None)
        with pytest.raises(KeyError):
            compose.materialize_prepared_hf({}, device="cpu")

    def test_multitower_save_and_from_hf_roundtrip(self) -> None:
        # 自定义 4 塔（含一个 None 塔）save_hf 生成各塔 hf_save_prefix 文件与完整索引，from_hf 精确恢复非对称权重
        cfg = _OmniComposeConfig(
            text_config=_tiny_lm_cfg("model.language_model."),
            audio_tower_config=_TowerConfig(hf_prefix="model.audio_tower."),
            audio_projector_config=None,
            vision_config=_TowerConfig(hf_prefix="model.visual."),
            projector_config=_TowerConfig(hf_prefix="model.visual.merger."),
        )
        model = _OmniComposeModel(cfg)
        bind_compose_checkpoint_io(model)
        for idx, p in enumerate(model.parameters()):
            with torch.no_grad():
                vals = (
                    torch.sin(torch.arange(p.numel(), dtype=torch.float32).reshape(p.shape) * 0.37 + idx * 1.3) + 2.0
                )
                p.copy_(vals)
        expected_params = {k: v.detach().clone() for k, v in model.named_parameters()}

        with tempfile.TemporaryDirectory() as tmp:
            src_dir = Path(tmp) / "src_meta"
            src_dir.mkdir()
            model.set_hf(src_dir)
            save_dir = Path(tmp) / "saved"
            model.save_hf(save_dir, save_dtype=torch.bfloat16)
            import json

            with open(save_dir / "model.safetensors.index.json") as f:
                weight_map = json.load(f)["weight_map"]
            files = set(weight_map.values())
            assert any(fn.startswith("model-language-") for fn in files)
            assert any(fn.startswith("model-vision-") for fn in files)
            assert any(fn.startswith("model-projector-") for fn in files)
            assert any(fn.startswith("model-audio-") for fn in files)
            assert not any(fn.startswith("model-audio-proj-") for fn in files)
            # 各塔自身 HF 参数前缀互不串扰（视觉与音频用各自 StandardHFWeightAdapter）
            assert any(k.startswith("model.visual.") for k in weight_map)
            assert any(k.startswith("model.audio_tower.") for k in weight_map)

            fresh = _OmniComposeModel(cfg)
            bind_compose_checkpoint_io(fresh)
            with torch.no_grad():
                for p in fresh.parameters():
                    p.zero_()
            fresh.from_hf(save_dir, strict=True)
            for name, p in fresh.named_parameters():
                assert torch.equal(p.detach().to(torch.bfloat16), expected_params[name].to(torch.bfloat16)), name

            # strict=True 时本地索引缺少任一塔参数必须报错暴露（纯本地目录，不触发网络）
            import json
            from shutil import copy2

            broken_dir = Path(tmp) / "broken"
            broken_dir.mkdir()
            for st_file in save_dir.glob("*.safetensors"):
                copy2(st_file, broken_dir / st_file.name)
            broken_map = dict(list(weight_map.items())[1:])
            with open(broken_dir / "model.safetensors.index.json", "w") as f:
                json.dump({"weight_map": broken_map}, f)
            with pytest.raises(RuntimeError, match="Missing parameters"):
                fresh.from_hf(broken_dir, strict=True)

    def test_async_save_hf_skips_none_tower(self) -> None:
        # 含 None 塔的模型调用 async_save_hf：异步 writer 只写非 None 塔文件并合并完整索引，参数值与 save_hf 一致
        import json

        model = _build_compose(None, _TowerConfig(hf_prefix="model.multi_modal_projector."))
        for idx, p in enumerate(model.parameters()):
            with torch.no_grad():
                p.fill_(0.5 + idx)
        with tempfile.TemporaryDirectory() as tmp:
            created_pg = not dist.is_initialized()
            if created_pg:
                dist.init_process_group("gloo", rank=0, world_size=1, init_method=f"file://{Path(tmp) / 'pg_store'}")
            try:
                src_dir = Path(tmp) / "src_meta"
                src_dir.mkdir()
                model.set_hf(src_dir)
                async_dir = Path(tmp) / "async_hf"
                future = model.async_save_hf(async_dir, save_dtype=torch.bfloat16)
                future.result(timeout=60)
            finally:
                if created_pg:
                    dist.destroy_process_group()

            with open(async_dir / "model.safetensors.index.json") as f:
                weight_map = json.load(f)["weight_map"]
            assert not any(fn.startswith("model-vision-") for fn in weight_map.values())
            assert any(fn.startswith("model-language-") for fn in weight_map.values())
            assert any(fn.startswith("model-projector-") for fn in weight_map.values())

            fresh = _build_compose(None, _TowerConfig(hf_prefix="model.multi_modal_projector."))
            fresh.from_hf(async_dir, strict=True)
            expected_params = dict(model.named_parameters())
            for name, p in fresh.named_parameters():
                assert torch.equal(p.detach().to(torch.bfloat16), expected_params[name].detach().to(torch.bfloat16)), (
                    name
                )

    def test_prepare_and_materialize_prepared_hf_skips_none(self) -> None:
        # 两阶段加载 prepare_hf/materialize_prepared_hf 以 spec.name 为键并跳过 None 塔
        model = _build_compose(None, _TowerConfig(hf_prefix="model.multi_modal_projector."))
        for p in model.parameters():
            with torch.no_grad():
                p.fill_(0.75)
        with tempfile.TemporaryDirectory() as tmp:
            src_dir = Path(tmp) / "src_meta"
            src_dir.mkdir()
            model.set_hf(src_dir)
            save_dir = Path(tmp) / "hf"
            model.save_hf(save_dir, save_dtype=torch.bfloat16)

            with torch.device("meta"):
                cfg = _NoneComposeConfig(
                    vision_config=None,
                    projector_config=_TowerConfig(hf_prefix="model.multi_modal_projector."),
                    text_config=_tiny_lm_cfg(),
                )
                target = BaseComposeModel(cfg)
            bind_compose_checkpoint_io(target)
            prepared = target.prepare_hf(save_dir, strict=True)
            assert set(prepared) == {"language_model", "multi_modal_projector"}
            target.materialize_prepared_hf(prepared, device="cpu")
            for p in target.parameters():
                assert torch.allclose(p.detach().float(), torch.tensor(0.75, dtype=p.dtype), atol=1e-2)

    def test_init_weights_and_freeze_skip_none(self) -> None:
        # vision/projector 为 None 且开启 freeze 配置时 __init__/_freeze_modules/init_weights 不报错
        cfg = _NoneComposeConfig(
            vision_config=None,
            projector_config=None,
            text_config=_tiny_lm_cfg(),
            freeze_vision=True,
            freeze_projector=True,
            freeze_language=True,
        )
        compose = BaseComposeModel(cfg)
        assert all(not p.requires_grad for p in compose.parameters())
        compose.init_weights()
        for p in compose.parameters():
            assert torch.isfinite(p).all()

    def test_real_vlm_subclasses_default_towers(self) -> None:
        # 现有 InternS1、Qwen3-VL、GLM-5.3 compose 子类不改代码即继承默认 named_towers/prefetch_chain/iter_weight_sync_towers
        glm_cfg = Glm53BaseConfig(compile_cfg=False)
        cpu_attn = glm_cfg.text_config.attention.model_copy(
            update={"sparse_mla_backend": "torch", "indexer_backend": "torch"}
        )
        # GLM-5.3 默认 sparse_mla 后端要求 CUDA；CPU 元数据构建改用 torch 后端以聚焦 compose 默认契约
        glm_cfg = glm_cfg.model_copy(
            update={"text_config": glm_cfg.text_config.model_copy(update={"attention": cpu_attn})}
        )
        with patch("torch.cuda.Stream"), torch.device("meta"):
            m_intern = InternS1MiniConfig(compile_cfg=False).build()
            m_qwen = Qwen3VLDense2BConfig(compile_cfg=False).build()
            m_glm = glm_cfg.build()
        for m in (m_intern, m_qwen, m_glm):
            assert isinstance(m, BaseComposeModel)
            lm: Any = m.language_model
            specs = m.named_towers()
            assert [(s.name, s.hf_save_prefix, s.is_language) for s in specs] == [
                ("language_model", "model-language", True),
                ("vision_tower", "model-vision", False),
                ("multi_modal_projector", "model-projector", False),
            ]
            chain = m.prefetch_chain()
            assert len(chain) == 4
            assert chain[0][0] is lm.embed_tokens
            assert chain[-1][0] is m.language_model and chain[-1][1] == [lm.layers["0"]]
            assert [n for n, _ in m.iter_weight_sync_towers()] == [
                "language_model",
                "vision_tower",
                "multi_modal_projector",
            ]
            assert [n for n, _ in m.iter_weight_sync_towers(language_only=True)] == ["language_model"]
            vt: Any = m.vision_tower
            groups = vt.fsdp_block_groups(FSDPConfig())
            assert len(groups) == 1
            if m is m_intern:
                # InternS1 视觉塔声明 encoder.layer 为 FSDPBlockGroup，预取链按首末 vision block 衔接
                assert groups[0].blocks is vt.encoder.layer
                assert chain[0] == (m.language_model.embed_tokens, [vt.encoder.layer[0]])
                assert chain[1] == (vt.encoder.layer[-1], [m.multi_modal_projector])
            else:
                # Qwen3-VL / GLM-5.3 视觉塔统一经 fsdp_block_groups 声明 self.blocks，预取链直连首末 block
                assert groups[0].blocks is vt.blocks
                assert chain[0] == (m.language_model.embed_tokens, [vt.blocks[0]])
                assert chain[1] == (vt.blocks[-1], [m.multi_modal_projector])


class TestAttachZeroDummyVisual:
    """空媒体/脏样本丢弃时的零梯度 dummy 视觉前向辅助函数。"""

    def test_zero_dummy_preserves_values_and_backward(self) -> None:
        # 输出数值与 inputs_embeds 完全相等，反向同时到达 inputs_embeds 与 dummy 参数
        compose = _build_compose(None, None)
        dummy_param = nn.Parameter(torch.randn(4, 4))
        dummy_calls: list[int] = []

        def dummy_fn() -> torch.Tensor:
            dummy_calls.append(1)
            return torch.nn.functional.linear(torch.ones(1, 4), dummy_param)

        x = torch.randn(1, 6, 4, requires_grad=True)
        out = compose.attach_zero_dummy_visual(x, dummy_fn)
        assert torch.equal(out, x)
        assert dummy_calls == [1]
        out.sum().backward()
        assert x.grad is not None and torch.equal(x.grad, torch.ones_like(x))
        assert dummy_param.grad is not None  # dummy 计算图被追踪，保证 FSDP 反向通信钩子触发

    def test_zero_dummy_casts_to_inputs_dtype(self) -> None:
        # dummy 输出 float64 而 inputs_embeds 为 bfloat16 时结果保持 bfloat16 且数值逐位不变、图仍连通
        compose = _build_compose(None, None)
        dummy_param = nn.Parameter(torch.ones(4, dtype=torch.float64))
        x = torch.randn(1, 5, 4, dtype=torch.bfloat16, requires_grad=True)
        out = compose.attach_zero_dummy_visual(x, lambda: torch.ones(1, 4, dtype=torch.float64) @ dummy_param)
        assert out.dtype == torch.bfloat16
        assert torch.equal(out, x)
        out.sum().backward()
        assert x.grad is not None and dummy_param.grad is not None

    def test_only_llm_forward_skips_dummy(self) -> None:
        # only_llm_forward=True 时原样返回 inputs_embeds 且不调用 dummy_fn
        compose = _build_compose(None, None)
        compose.only_llm_forward = True
        called: list[bool] = []

        def _dummy() -> torch.Tensor:
            called.append(True)
            return torch.ones(1, 8)

        x = torch.randn(1, 3, 8)
        out = compose.attach_zero_dummy_visual(x, _dummy)
        assert out is x and called == []

    def test_unsharded_subtower_preserves_fp32_param_names_and_only_llm_skips_prefetch(self, tmp_path: Path) -> None:
        # 验证 F2：fully_shard=False 视觉塔经 compose.fully_shard(BF16) 后 fp32_param_names 保持 FP32 且有非零梯度，
        # 同时 only_llm_forward=True 的 prefetch_chain 不再包含任何非语言子塔预取边。
        class _StrictFP32Norm(nn.Module):
            fp32_param_names = ("weight",)

            def __init__(self, dim: int) -> None:
                super().__init__()
                self.weight = nn.Parameter(torch.ones(dim, dtype=torch.float32))

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                # 与 DeepseekV41VisionRMSNorm 契约一致：fp32_param_names 在 FSDP2 下保持 Replicate FP32 DTensor
                weight = self.weight.to_local() if isinstance(self.weight, DTensor) else self.weight
                if weight.dtype != torch.float32:
                    raise RuntimeError(f"fp32 norm weight was downcast to {weight.dtype}")
                return (x.float() * weight).to(x.dtype)

        class _FP32VisionTower(_BlockTower):
            def __init__(self, config: _TowerConfig) -> None:
                super().__init__(config)
                self.fp32_norm = _StrictFP32Norm(config.hidden)
                self._notify_weights_rematerialized()

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return super().forward(self.fp32_norm(x))

        class _FP32VisionConfig(_TowerConfig):
            def build(self) -> Any:
                return _FP32VisionTower(self)

        class _VisionCompose(BaseComposeModel):
            def forward(self, ids: torch.Tensor, vis_x: torch.Tensor) -> torch.Tensor:
                assert self.vision_tower is not None and self.multi_modal_projector is not None
                vision_tower = cast(Any, self.vision_tower)
                projector = cast(Any, self.multi_modal_projector)
                language_model = cast(Any, self.language_model)
                v = projector(vision_tower(vis_x))
                return language_model(language_model.embed_tokens(ids) + v)

        cfg = _NoneComposeConfig(
            vision_config=_FP32VisionConfig(fully_shard=False, hf_prefix="model.vision_tower."),
            projector_config=_TowerConfig(kind="plain", hf_prefix="model.multi_modal_projector."),
            text_config=_tiny_lm_cfg(),
        )
        compose = _VisionCompose(cfg)
        bind_compose_checkpoint_io(compose)

        # only_llm_forward=False 包含非语言塔预取边；设为 True 后预取链只留语言塔。
        full_chain = compose.prefetch_chain()
        assert any(
            compose.vision_tower in targets or compose.multi_modal_projector in targets for _, targets in full_chain
        )
        compose.only_llm_forward = True
        llm_only_chain = compose.prefetch_chain()
        non_lang = {compose.vision_tower, compose.multi_modal_projector}
        assert all(src not in non_lang and all(t not in non_lang for t in targets) for src, targets in llm_only_chain)
        compose.only_llm_forward = False

        dist.init_process_group("gloo", init_method=f"file://{tmp_path}/f2_gloo", rank=0, world_size=1)
        try:
            fsdp_cfg = FSDPConfig(
                param_dtype=torch.bfloat16,
                reduce_dtype=torch.float32,
                reshard_after_forward=False,
                torch_compile=False,
            )
            compose.fully_shard(fsdp_cfg)
            vision = cast(_FP32VisionTower, compose.vision_tower)
            assert not isinstance(vision, FSDPModule)
            assert vision.fp32_norm.weight.dtype == torch.float32

            ids = torch.randint(0, 32, (1, 4))
            vis_x = torch.randn(1, 4, 16, dtype=torch.bfloat16)
            out = cast(Any, compose)(ids, vis_x)
            assert vision.fp32_norm.weight.dtype == torch.float32
            out.float().square().mean().backward()
            compose.scale_and_reduce_grad()
            grad = vision.fp32_norm.weight.grad
            assert grad is not None
            grad_local = grad.full_tensor() if isinstance(grad, DTensor) else grad
            assert torch.isfinite(grad_local).all() and grad_local.abs().sum().item() > 0
        finally:
            dist.destroy_process_group()


# =============================================================================
# 2-GPU distributed tests (real FSDP2 + NCCL, tiny modules)
# =============================================================================


def _free_port() -> int:
    import socket

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _shard_vision_worker(rank: int, port: int) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", rank=rank, world_size=2, timeout=timedelta(seconds=45))
    try:
        mesh = init_device_mesh("cuda", (2,))
        torch.manual_seed(123)

        # 1) 未分片参考模型（bf16 初始权重）
        ref_tower: Any = _TinyTower(_TowerConfig(hidden=16, n_blocks=4)).to("cuda", torch.bfloat16)
        ref_tower.init_weights()
        ref_tower.eval()

        for ratio in (1.0, 0.0):
            cfg = _TowerConfig(hidden=16, n_blocks=4, hf_prefix="model.vision_tower.")
            tower: Any = _BlockTower(cfg)
            tower.load_state_dict(ref_tower.state_dict())
            # 以 bf16 初始权重构建，验证声明式 FSDPBlockGroup 转成 fp32 主权重
            tower.to(torch.bfloat16)
            fsdp_cfg = FSDPConfig(
                vision_recompute_ratio=ratio,
                param_dtype=torch.bfloat16,
                reduce_dtype=torch.bfloat16,
                requires_grad=True,
                torch_compile=False,
            )
            tower.fully_shard(fsdp_cfg)

            # fp32 主权重 + DTensor 分片
            for p in tower.parameters():
                assert p.dtype == torch.float32, f"Expected fp32 master param, got {p.dtype}"
                assert isinstance(p, DTensor), "Vision block/root params should be sharded DTensors"
            assert all(isinstance(b, FSDPModule) for b in tower.blocks)

            # 声明 fsdp_block_groups 的塔自动首末块接入预取链，未声明的 plain 塔整塔接入
            probe = _build_compose(None, _TowerConfig(kind="plain"))
            probe.vision_tower = tower
            probe_chain = probe.prefetch_chain()
            assert probe_chain[0] == (probe.language_model.embed_tokens, [tower.blocks[0]])
            assert probe_chain[1] == (tower.blocks[-1], [probe.multi_modal_projector])
            plain_t = _TinyTower(cfg)
            probe.vision_tower = plain_t
            assert probe.prefetch_chain()[0] == (probe.language_model.embed_tokens, [plain_t])
            probe.vision_tower = None

            x = torch.randn(2, 16, device="cuda", dtype=torch.bfloat16)
            out_sharded = tower(x)
            with torch.no_grad():
                out_ref = ref_tower(x)
            torch.testing.assert_close(out_sharded.float(), out_ref.float(), rtol=2e-2, atol=2e-2)
            out_sharded.float().square().mean().backward()
            grads = [p.grad for p in tower.parameters() if p.grad is not None]
            assert grads and all(torch.isfinite(g.full_tensor() if isinstance(g, DTensor) else g).all() for g in grads)
            tower.zero_grad(set_to_none=True)

        # 2) requires_grad=False 分支关闭参数梯度
        frozen_cfg = _TowerConfig(hidden=16, n_blocks=2)
        frozen_tower: Any = _BlockTower(frozen_cfg)
        frozen_tower.fully_shard(FSDPConfig(requires_grad=False, torch_compile=False))
        assert all(not p.requires_grad for p in frozen_tower.parameters())

        # 正控：recompute_ratio=0.0 不需要 AC 时，普通 list（引用已注册 block）允许正常分片
        list_tower: Any = _TinyTower(_TowerConfig(hidden=16, n_blocks=2))
        topo = ParallelTopology(world_mesh=mesh, fsdp_mesh=mesh)
        FSDPSharder().shard(
            list_tower,
            FSDPShardPlan(
                fsdp_config=FSDPConfig(vision_recompute_ratio=0.0, torch_compile=False),
                topology=topo,
                precision=list_tower.precision,
                block_groups=(FSDPBlockGroup(blocks=list(list_tower.blocks), recompute_ratio=0.0),),
            ),
        )
        assert isinstance(list_tower.blocks[0], FSDPModule)
        dist.barrier()
    finally:
        dist.destroy_process_group()


def _compose_none_and_dummy_fsdp_worker(rank: int, port: int) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", rank=rank, world_size=2, timeout=timedelta(seconds=45))
    try:
        # 3 塔中 vision_tower=None：fully_shard 遍历 named_towers 不触碰 None，预取链跳过 vision 直连 projector
        cfg = _NoneComposeConfig(
            vision_config=None,
            projector_config=_TowerConfig(kind="plain", hf_prefix="model.multi_modal_projector."),
            text_config=_tiny_lm_cfg(),
        )
        compose: Any = _ForwardCompose(cfg)
        compose.fully_shard(FSDPConfig(torch_compile=False, param_dtype=torch.bfloat16, reduce_dtype=torch.bfloat16))
        assert isinstance(compose.language_model.embed_tokens, FSDPModule)
        # 通过 compose 根模块 forward 入口触发 FSDP2 根 _lazy_init，跨模块预取共享同一 comm_ctx
        x = torch.randint(0, 32, (1, 8), device="cuda")
        out = compose(x)
        out.float().sum().backward()
        compose.scale_and_reduce_grad()

        # 纯 FSDP2 模块模拟视觉塔：rank 0 有图走真实前向，rank 1 空图走 dummy 前向；两者都必须触发 1 次塔 all-gather
        vit: Any = _TinyTower(_TowerConfig(hidden=16, n_blocks=2, hf_prefix="model.vision_tower.")).to(
            "cuda", torch.bfloat16
        )
        vit.init_weights()
        fsdp_mesh = init_device_mesh("cuda", (2,))
        fully_shard(vit.blocks[0], mesh=fsdp_mesh)
        fully_shard(vit.blocks[1], mesh=fsdp_mesh)
        fully_shard(vit, mesh=fsdp_mesh)

        has_image = rank == 0
        pv = torch.randn(2, 16, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        if has_image:
            feats = vit(pv)
        else:
            feats = compose.attach_zero_dummy_visual(
                pv.new_zeros((1, 16)),
                lambda: vit(torch.randn(2, 16, device="cuda", dtype=torch.bfloat16)),
            )
        # 两 rank 对各自输入求标量损失，反向必须无 NCCL 集合通信错配地完成
        loss = feats.float().square().mean() if has_image else feats.float().sum()
        loss.backward()
        dist.barrier()
    finally:
        dist.destroy_process_group()


class TestShardVisionTowerAndFSDPSymmetry:
    """真实 2-GPU NCCL 下验证 FSDPSharder+FSDPBlockGroup 与 None 塔/dummy 的 FSDP
    集合通信对称性。"""

    def test_shard_vision_tower_fp32_ac_fsdp_forward_backward(self) -> None:
        # 2 卡执行 FSDPSharder+FSDPBlockGroup：fp32 主权重、vision_recompute_ratio=1.0/0.0 前后向数值正确
        if not torch.cuda.is_available() or torch.cuda.device_count() < 2:
            pytest.skip("Requires 2 CUDA devices")
        mp.spawn(_shard_vision_worker, args=(_free_port(),), nprocs=2, join=True)

    def test_compose_fully_shard_none_tower_and_dummy_symmetry(self) -> None:
        # 2 卡验证含 None 塔的 compose.fully_shard 与 attach_zero_dummy_visual 空媒体 FSDP 前反向不死锁
        if not torch.cuda.is_available() or torch.cuda.device_count() < 2:
            pytest.skip("Requires 2 CUDA devices")
        mp.spawn(_compose_none_and_dummy_fsdp_worker, args=(_free_port(),), nprocs=2, join=True)
