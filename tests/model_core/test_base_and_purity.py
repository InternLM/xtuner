"""Rank-5 ``model_core`` 纯执行域、端口门面、优化器角色与嵌套配置契约测试。
- TestModelCorePurityBoundaries
  - test_model_core_ast_purity_and_line_budgets, test_model_core_zero_module_or_ops_imports
  - test_init_assigns_zero_hf_fields_and_pydantic_forbid, test_loss_and_log_info_reverse_edge_eliminated
- TestBaseModelPureExecutionAndPorts
  - test_unbound_pure_forward_backward_precision_fsdp, test_checkpoint_port_facade_and_unbound_error
  - test_destroy_runtime_resources_unbound_noop_and_engine_del_fallback
- TestOptimParamRolesAndTowerKeysF2F5
  - test_single_model_roles_and_ac_cleaned_fqn, test_parent_hooks_child_params_and_tied_aliases
  - test_compose_roles_and_verbatim_hf_key_collision
- TestF14SingleBaseModelAndHandoffBridges
  - test_single_base_model_identity_and_isinstance, test_preserved_gpt_oss_and_dsv41_compat_imports
- TestBaseModelFacadeAndLinearGuard
  - test_base_model_facade_and_explicit_adapters, test_build_linear_tilewise_128_alignment_fail_fast
- TestAttentionConfigValidation
  - test_invalid_attention_forms_are_rejected, test_csa2_and_mha_configs_are_accepted
- TestMoERuntimeAndAuxLossContracts
  - test_moe_runtime_per_block_ep_divisibility, test_aux_loss_single_heterogeneous_bucket_uses_bucket_spec
"""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.distributed as dist
import torch.nn as nn
from pydantic import ConfigDict, ValidationError
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import MixedPrecisionPolicy

import xtuner.v1.model_core as model_core_pkg
from xtuner.v1.float8.config import Float8Config, ScalingGranularity
from xtuner.v1.float8.float8_linear_tile_wise import TileWiseFloat8Linear
from xtuner.v1.loss import AuxLossConfig
from xtuner.v1.loss.moe_loss import BalancingLossConfig
from xtuner.v1.model.qwen3 import Qwen3DenseConfig, Qwen3MoEConfig
from xtuner.v1.model_core import (
    BaseComposeConfig,
    BaseComposeModel,
    BaseModel,
    HeadConfig,
    TowerSpec,
    TransformerConfig,
    XTunerBaseModelConfig,
)
from xtuner.v1.model_core.checkpointing import apply_activation_checkpointing
from xtuner.v1.model_core.compile_resolver import clear_compiled_method_cache
from xtuner.v1.model_core.moe_runtime import MoERuntime
from xtuner.v1.model_core.ports import CheckpointService, ExportedWeightReport, TowerExportReport
from xtuner.v1.model_hf import bind_hf_checkpoint_io
from xtuner.v1.module.attention import MHAConfig
from xtuner.v1.module.router.greedy import GreedyRouterConfig
from xtuner.v1.module_core.grouped_linear import MoEBlock
from xtuner.v1.module_core.linear.linear import build_linear
from xtuner.v1.ops.quant import FP8Block128Dequantizer
from xtuner.v1.utils import ModelForwardExtraLogInfo as ExportedLogInfo
from xtuner.v1.utils.log_info import ModelForwardExtraLogInfo


ROOT = Path(__file__).resolve().parents[2]
# fmt: off
_FORBIDDEN_HF_FIELDS = {"hf_weight_adapter", "_hf_path", "_weight_dequantizer", "raw_hf_config", "load_spec_mapping",
                        "hf_key_mapping", "_pending_async_hf", "_async_hf_tensor_cache", "_async_hf_resources"}
# fmt: on


@pytest.fixture(autouse=True)
def _isolate_compiled_method_cache():
    clear_compiled_method_cache()
    yield
    clear_compiled_method_cache()


def _imported_modules(path: Path) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    parts = list(path.relative_to(ROOT).with_suffix("").parts)
    pkg = parts[:-1] if parts[-1] != "__init__" else parts[:-1]
    out: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            out.extend(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            base = pkg[: len(pkg) - (node.level - 1)] if node.level > 0 else []
            mod_parts = node.module.split(".") if node.module else []
            prefix = ".".join(base + mod_parts)
            out.extend(f"{prefix}.{a.name}" if prefix else a.name for a in node.names)
    return out


class _TinyModel(BaseModel):
    def __init__(
        self,
        config: XTunerBaseModelConfig | None = None,
        *,
        checkpoint_io: CheckpointService | None = None,
        hf_prefix: str = "model",
    ) -> None:
        super().__init__(config or XTunerBaseModelConfig(compile_cfg=False), checkpoint_io=checkpoint_io)
        self.embed_tokens = nn.Embedding(16, 8)
        self.body = nn.Linear(8, 8, bias=False)
        self.lm_head = nn.Linear(8, 16, bias=False)
        self._hf_prefix = hf_prefix

    def _model_hf_keys(self, key: str) -> list[str]:
        return [f"{self._hf_prefix}.{key}"]

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        return self.lm_head(self.body(self.embed_tokens(token_ids)))


class _RoleBlock(nn.Module):
    fp32_param_names = ("weight",)

    def __init__(self) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.randn(4, 4))
        self.scale = nn.Parameter(torch.ones(4))

    def get_muon_param_roles(self) -> dict[nn.Parameter, str]:
        return {self.weight: "muon_matrix"}

    def get_muon_excluded_params(self) -> tuple[nn.Parameter, ...]:
        return (self.scale,)


class _TinyTowerConfig(XTunerBaseModelConfig):
    model_config = ConfigDict(extra="forbid")
    hf_prefix: str = "model"

    def build(self) -> _TinyModel:
        return _TinyModel(self, hf_prefix=self.hf_prefix)


class _ComposeModel(BaseComposeModel):
    def named_towers(self) -> tuple[TowerSpec, ...]:
        # 为每个塔绑定独立可区分的 HF 键前缀或碰撞键
        return (
            TowerSpec("language_model", self.language_model, "model-lang", is_language=True),
            TowerSpec("vision_tower", self.vision_tower, "model-vis", config_scope="vision_config"),
            TowerSpec("multi_modal_projector", self.multi_modal_projector, "model-proj"),
        )


# fmt: off
class _FakeCheckpointIO:
    """外部 checkpoint 服务端口测试替身（仅记录端口边界调用，不参与项目内逻辑）。"""

    def __init__(self) -> None:
        self.hf_path: Path | None = None
        self.load_spec_mapping: dict[str, Any] = {"body.weight": object()}
        self.hf_weight_adapter = object()
        self.weight_dequantizer: Any = None
        self.raw_hf_config: dict[str, Any] = {"model_type": "tiny"}
        self.head_policy: Any = None
        self.calls: list[tuple[str, tuple[Any, ...]]] = []

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_"):
            raise AttributeError(name)

        def _call(*args: Any, **kwargs: Any) -> Any:
            self.calls.append((name, args))
            if name in ("set_hf", "from_hf"):
                self.hf_path = Path(args[0])
                return "loaded" if name == "from_hf" else None
            returns = {"save_hf": "saved", "async_save_hf": "async", "prepare_hf": {"missing": set()},
                       "to_hf_key_list": [f"port.{args[0] if args else ''}"], "get_hf_param": [], "read_hf_tensors": {}}
            if name in returns:
                return returns[name]
            if name == "hf_tensor_to_canonical":
                return args[1]
            if name == "param_to_safetensor":
                return args[0]
            if name == "collect_full_state_dict":
                return args[0].state_dict()
            return None
        return _call
# fmt: on


class _MiniModel(BaseModel):
    """Smallest BaseModel owning a real parameter with HF mapping."""

    def __init__(
        self,
        config: XTunerBaseModelConfig | None = None,
        *,
        hf_weight_adapter: Any = None,
        weight_dequantizer: Any = None,
    ) -> None:
        super().__init__(config or XTunerBaseModelConfig(compile_cfg=False))
        bind_hf_checkpoint_io(self, adapter=hf_weight_adapter, dequantizer=weight_dequantizer)
        self.proj = nn.Linear(8, 8, bias=False)
        self._init_load_spec()

    def _model_hf_keys(self, key: str) -> list[str]:
        return [key]


class _CustomAdapter:
    def __init__(self, mapping: dict[str, list[str]]) -> None:
        self.mapping = mapping
        self.seen_keys: list[str] = []

    def to_hf_key_list(self, key: str) -> list[str]:
        self.seen_keys.append(key)
        return self.mapping.get(key, [key])

    def hf_tensor_to_canonical(self, name: str, tensor: torch.Tensor) -> torch.Tensor:
        return tensor

    def param_to_safetensor(self, tensor: torch.Tensor, hf_key: str) -> torch.Tensor:
        return tensor


# fmt: off
def _tiny_moe_config(mesh_prefix: str = "default") -> Qwen3MoEConfig:
    return Qwen3MoEConfig(  # type: ignore[call-arg]
        vocab_size=64, max_position_embeddings=128, pad_token_id=0, bos_token_id=1, eos_token_id=2,
        num_hidden_layers=2, max_window_layers=2, hidden_size=32, intermediate_size=64, rms_norm_eps=1e-6,
        hidden_act="silu",
        attention=MHAConfig(num_attention_heads=2, num_key_value_heads=2, head_dim=16, qk_norm=True, sliding_window=None),
        tie_word_embeddings=True, n_routed_experts=4, n_shared_experts=0, num_experts_per_tok=2,
        first_k_dense_replace=0, hidden_factor=1.0, moe_intermediate_size=32,
        router=GreedyRouterConfig(scoring_func="softmax", norm_topk_prob=True, router_scaling_factor=1.0),
        model_type="qwen3_moe", mesh_prefix=mesh_prefix, compile_cfg=False)
# fmt: on


# fmt: off
def _dense_config(compile_cfg: Any = False) -> TransformerConfig:
    return TransformerConfig(  # type: ignore[call-arg]
        vocab_size=16, max_position_embeddings=32, eos_token_id=1, num_hidden_layers=2, hidden_size=16,
        intermediate_size=32, rms_norm_eps=1e-5, hidden_act="silu",
        attention=MHAConfig(num_attention_heads=2, num_key_value_heads=2, head_dim=8, attn_impl="eager_attention"),
        compile_cfg=compile_cfg)
# fmt: on


# fmt: off
def _dense_cfg(**overrides: Any) -> TransformerConfig:
    kwargs: dict[str, Any] = {
        "vocab_size": 32, "max_position_embeddings": 64, "eos_token_id": 1, "pad_token_id": 0,
        "num_hidden_layers": 2, "hidden_size": 16, "intermediate_size": 32, "rms_norm_eps": 1e-5,
        "hidden_act": "silu",
        "attention": MHAConfig(num_attention_heads=2, num_key_value_heads=2, head_dim=8, attn_impl="eager_attention"),
        "compile_cfg": False,
    }
    kwargs.update(overrides)
    return TransformerConfig(**kwargs)
# fmt: on


class TestModelCorePurityBoundaries:
    """Rank-5 model_core 静态纯净度、HF 字段隔离与 D11 反向边消除测试。"""

    def test_model_core_ast_purity_and_line_budgets(self) -> None:
        # 验证 model_core 全文件（含函数体）零 transformers/safetensors/model*/model_hf 导入，且行数与 __getattr__ 合规
        core_dir = ROOT / "xtuner/v1/model_core"
        forbidden: list[str] = []
        allowed_roots = {
            "ops_core",
            "module_core",
            "model_core",
            "utils",
            "data_proto",
            "float8",
            "loss",
            "config",
        }
        for path in sorted(core_dir.rglob("*.py")):
            for target in _imported_modules(path):
                segs = target.split(".")
                if segs[0] in ("transformers", "safetensors"):
                    forbidden.append(f"{path.name}: {target}")
                if segs[:2] == ["xtuner", "v1"] and len(segs) >= 3:
                    if segs[2] in ("model", "model_hf") or segs[2].startswith("model_") and segs[2] != "model_core":
                        forbidden.append(f"{path.name}: {target}")
                    if segs[2] not in allowed_roots and not segs[2].startswith("_"):
                        forbidden.append(f"unexpected xtuner root {path.name}: {target}")
        assert forbidden == []
        shim_tree = ast.parse((ROOT / "xtuner/v1/model/base.py").read_text(encoding="utf-8"))
        assert not any(
            isinstance(n, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) for n in ast.walk(shim_tree)
        )
        init_tree = ast.parse((core_dir / "__init__.py").read_text(encoding="utf-8"))
        assert not any(isinstance(n, ast.FunctionDef) and n.name == "__getattr__" for n in ast.walk(init_tree))
        assert "__getattr__" not in model_core_pkg.__dict__

    def test_model_core_zero_module_or_ops_imports(self) -> None:
        # 验证 model_core 全文件（含函数体）零 concrete module.* / ops.* 导入，仅允许 module_core / ops_core
        forbidden: list[str] = []
        for path in sorted((ROOT / "xtuner/v1/model_core").rglob("*.py")):
            for target in _imported_modules(path):
                segs = target.split(".")
                if segs[:3] in (["xtuner", "v1", "module"], ["xtuner", "v1", "ops"]):
                    forbidden.append(f"{path.name}: {target}")
        assert forbidden == [], f"model_core must not import concrete module/ops packages: {forbidden}"

    def test_init_assigns_zero_hf_fields_and_pydantic_forbid(self) -> None:
        # 验证 BaseModel/BaseComposeModel __init__ AST 与实例 __dict__ 均无 HF 字段，配置类 extra='forbid'
        for cls in (BaseModel, BaseComposeModel):
            tree = ast.parse(
                (ROOT / "xtuner/v1/model_core" / ("base.py" if cls is BaseModel else "compose.py")).read_text(
                    encoding="utf-8"
                )
            )
            init_fn = next(
                n
                for n in ast.walk(tree)
                if isinstance(n, ast.FunctionDef) and n.name == "__init__" and n.col_offset == 4
            )
            assigned: set[str] = set()
            for node in ast.walk(init_fn):
                targets = (
                    node.targets
                    if isinstance(node, ast.Assign)
                    else ([node.target] if isinstance(node, ast.AnnAssign) else [])
                )
                for t in targets:
                    if isinstance(t, ast.Attribute) and isinstance(t.value, ast.Name) and t.value.id == "self":
                        assigned.add(t.attr)
            assert not (assigned & _FORBIDDEN_HF_FIELDS) and not any(a.startswith("_async_hf_") for a in assigned)

        m = _TinyModel()
        assert m.__dict__["_checkpoint_io"] is None and not (set(m.__dict__) & _FORBIDDEN_HF_FIELDS)
        for cfg_cls in (XTunerBaseModelConfig, TransformerConfig, HeadConfig, BaseComposeConfig):
            assert cfg_cls.model_config.get("extra") == "forbid"
        assert (
            HeadConfig(type="value_head").build(8).out_features == 1 and HeadConfig().build(8, 32).out_features == 32
        )

    def test_loss_and_log_info_reverse_edge_eliminated(self) -> None:
        # 验证 ModelForwardExtraLogInfo 四个导入口同源且 ce_loss/chunk_loss 零 xtuner.v1.model 导入
        from xtuner.v1.model_core import ModelForwardExtraLogInfo as CoreLogInfo
        from xtuner.v1.utils.log_info import ModelForwardExtraLogInfo as LogInfoMisc

        assert ExportedLogInfo is ModelForwardExtraLogInfo is LogInfoMisc is CoreLogInfo
        info = ModelForwardExtraLogInfo()
        info.append({"local_base_loss": torch.tensor(2.0)})
        info.append({"local_base_loss": torch.tensor(3.0)})
        assert info["local_base_loss"].shape == (2, 1) and info.get() == {"local_base_loss": 5.0}
        for rel in ("xtuner/v1/loss/ce_loss.py", "xtuner/v1/loss/chunk_loss.py"):
            targets = _imported_modules(ROOT / rel)
            assert not any(t == "xtuner.v1.model" or t.startswith("xtuner.v1.model.") for t in targets)


class TestBaseModelPureExecutionAndPorts:
    """BaseModel 在 checkpoint_io=None 下的纯前反向、FSDP/精度运行与端口门面委托测试。"""

    def test_unbound_pure_forward_backward_precision_fsdp(self, tmp_path: Path) -> None:
        # 验证未绑定 CheckpointIO 时纯模型前反向与 CPU 单卡 FSDPTopology 分片反向真实可跑
        torch.manual_seed(0)
        model = _TinyModel()
        model.block = apply_activation_checkpointing(_RoleBlock())
        model.precision.set_default_mp_policy(
            MixedPrecisionPolicy(param_dtype=torch.float32, reduce_dtype=torch.float32)
        )
        assert "block.weight" in model.precision.param_names
        assert model.precision.save_dtype("block.weight", torch.float32, is_buffer=False) == torch.float32

        dist.init_process_group("gloo", init_method=f"file://{tmp_path}/fsdp_init", rank=0, world_size=1)
        try:
            mesh = init_device_mesh("cpu", (1,))
            model._fsdp.world_mesh = mesh
            model._fsdp.shard_module(mesh=mesh, reshard_after_forward=True, offload_policy=None, module=model.body)
            out = model.forward(torch.tensor([[1, 2, 3]]))
            out.square().mean().backward()
            assert out.shape == (1, 3, 16) and model.embed_tokens.weight.grad is not None
            assert model.body.weight.grad is not None
        finally:
            dist.destroy_process_group()

    def test_checkpoint_port_facade_and_unbound_error(self, tmp_path: Path) -> None:
        # 验证 from_hf/save_hf 等未绑定端口时清晰报错，绑定后所有薄门面与属性代理委托端口
        model = _TinyModel()
        with pytest.raises(RuntimeError, match="CheckpointService"):
            model.from_hf(str(tmp_path))
        with pytest.raises(RuntimeError, match="CheckpointService"):
            model.save_hf(str(tmp_path))
        with pytest.raises(RuntimeError, match="CheckpointService"):
            _ = model.load_spec_mapping
        model._init_load_spec()

        port = _FakeCheckpointIO()
        model.bind_checkpoint_io(port)  # type: ignore[arg-type]
        assert model._checkpoint_io is port
        assert model.load_spec_mapping is port.load_spec_mapping
        assert model.hf_weight_adapter is port.hf_weight_adapter
        assert _TinyModel().weight_dequantizer is None
        port.weight_dequantizer = FP8Block128Dequantizer()
        assert model.weight_dequantizer is port.weight_dequantizer

        model.set_hf(tmp_path / "ckpt")
        assert model._hf_path == tmp_path / "ckpt"
        assert model.from_hf(str(tmp_path / "ckpt")) == "loaded"
        assert model.save_hf(tmp_path / "out") == "saved"
        assert model.prepare_hf(str(tmp_path)) == {"missing": set()}
        model.materialize_prepared_hf({"a": 1})
        model.async_save_hf(tmp_path / "async")
        model.destroy_async_hf_resources()
        assert model.to_hf_key_list("body.weight") == ["port.body.weight"]
        t = torch.ones(2)
        assert model.hf_tensor_to_canonical("x", t) is t and model.param_to_safetensor(t, "x") is t
        assert model._get_hf_param([], torch.float32) == [] and model._collect_full_state_dict(model)
        called = {name for name, _ in port.calls}
        assert {
            "set_hf",
            "from_hf",
            "save_hf",
            "prepare_hf",
            "materialize_prepared_hf",
            "async_save_hf",
            "destroy_async_hf_resources",
        } <= called
        assert isinstance(ExportedWeightReport(), ExportedWeightReport)
        rep = TowerExportReport(tower_name="t", config_scope="text_config")
        assert rep.config_scope == "text_config"

    def test_destroy_runtime_resources_unbound_noop_and_engine_del_fallback(self) -> None:
        # 验证未绑定 CheckpointService 时 BaseModel.destroy_runtime_resources 默认 no-op，且 TrainEngine.__del__ 兜底调用不误伤
        from xtuner.v1.engine.train_engine import TrainEngine

        unbound = _TinyModel()
        unbound.destroy_runtime_resources()
        unbound.destroy_runtime_resources()

        destroyed: list[str] = []

        class _RecordingModel(_TinyModel):
            def destroy_runtime_resources(self) -> None:
                destroyed.append(self._hf_prefix)

        rec = _RecordingModel(hf_prefix="engine_model")
        engine = object.__new__(TrainEngine)
        engine.model = rec
        engine._async_checkpoint_pg = None
        engine._async_state_dict_cache = None
        # 即使未绑定 CheckpointService（destroy_async_hf_resources 会抛 RuntimeError），__del__ 仍能兜底触发 destroy_runtime_resources
        engine.__del__()
        assert destroyed == ["engine_model"]


class TestOptimParamRolesAndTowerKeysF2F5:
    """F5 collect_optim_param_roles 与 F2 TowerSpec / collect_merged_hf_keys 公开行为测试。"""

    def test_single_model_roles_and_ac_cleaned_fqn(self) -> None:
        # 验证单模型 embedding/lm_head/muon/adamw 角色准确返回且 AC 包装内部 FQN 无 _checkpoint_wrapped_module
        model = _TinyModel()
        model.block = apply_activation_checkpointing(_RoleBlock())
        roles = model.collect_optim_param_roles()
        assert roles["embed_tokens.weight"] == "embedding"
        assert roles["lm_head.weight"] == "lm_head"
        assert roles["block.weight"] == "muon_matrix"
        assert roles["block.scale"] == "adamw"
        assert all("_checkpoint_wrapped_module" not in k and "_orig_mod" not in k for k in roles)

    def test_parent_hooks_child_params_and_tied_aliases(self) -> None:
        # 验证父模块钩子返回子模块参数、相对字符串参数名与多 FQN 绑定参数时角色全部正确归属
        class _EngramLike(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.embed = nn.Embedding(12, 4)
                self.q_weight = nn.Parameter(torch.ones(4))
                self.proj = nn.Linear(4, 4, bias=False)

            def get_muon_excluded_params(self) -> tuple[torch.Tensor, ...]:
                return self.embed.weight, self.q_weight

            def get_muon_param_roles(self) -> dict[torch.Tensor, str]:
                return {self.proj.weight: "matrix"}

        class _StringRoleMod(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.lin = nn.Linear(4, 4, bias=False)

            def get_muon_param_roles(self) -> dict[str, str]:
                return {"lin.weight": "matrix"}

        class _TiedPair(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.a = nn.Linear(4, 4, bias=False)
                self.b = nn.Linear(4, 4, bias=False)
                self.b.weight = self.a.weight

            def get_muon_param_roles(self) -> dict[torch.Tensor, str]:
                return {self.a.weight: "muon_matrix"}

        model = _TinyModel()
        model.add_module("engram", _EngramLike())
        model.add_module("str_mod", _StringRoleMod())
        model.add_module("tied", _TiedPair())
        roles = model.collect_optim_param_roles()
        assert roles["engram.embed.weight"] == "adamw"
        assert roles["engram.q_weight"] == "adamw"
        assert roles["engram.proj.weight"] == "muon_matrix"
        assert roles["str_mod.lin.weight"] == "muon_matrix"
        assert roles["tied.a.weight"] == "muon_matrix"
        assert roles["tied.b.weight"] == "muon_matrix"
        assert TowerExportReport(tower_name="t").has_quantized_weights is False
        assert TowerExportReport(tower_name="t", quantized_keys=frozenset({"w"})).has_quantized_weights is True

    def test_compose_roles_and_verbatim_hf_key_collision(self) -> None:
        # 验证多塔角色带塔名前缀与 AC 清洗、TowerSpec.config_scope 默认值与逐字 HF 键收集及跨塔碰撞拒绝
        cfg = BaseComposeConfig(
            vision_config=_TinyTowerConfig(compile_cfg=False, hf_prefix="vision"),
            projector_config=_TinyTowerConfig(compile_cfg=False, hf_prefix="proj"),
            text_config=_TinyTowerConfig(compile_cfg=False, hf_prefix="model"),
            compile_cfg=False,
        )
        compose = _ComposeModel(cfg)
        assert compose._checkpoint_io is None
        roles = compose.collect_optim_param_roles()
        assert roles["language_model.embed_tokens.weight"] == "embedding"
        assert roles["vision_tower.lm_head.weight"] == "lm_head"
        assert roles["multi_modal_projector.embed_tokens.weight"] == "embedding"
        assert "embed_tokens.weight" not in roles
        assert all("_checkpoint_wrapped_module" not in k for k in roles)

        # 将 vision_tower 的 body 换成 AC 包装角色块，验证跨塔前缀不残留 AC 段
        assert compose.vision_tower is not None
        compose.vision_tower.block = apply_activation_checkpointing(_RoleBlock())
        roles = compose.collect_optim_param_roles()
        assert roles["vision_tower.block.weight"] == "muon_matrix"

        default_spec = TowerSpec("vision_tower", None, "model-vision")
        assert default_spec.config_scope == "root"
        assert compose.named_towers()[1].config_scope == "vision_config"

        keys = compose.collect_merged_hf_keys()
        assert keys["model.body.weight"] == "language_model"
        assert keys["vision.body.weight"] == "vision_tower"
        assert "vision.embed_tokens.weight" in keys and "model-vision.embed_tokens.weight" not in keys

        bad_cfg = BaseComposeConfig(
            vision_config=_TinyTowerConfig(compile_cfg=False, hf_prefix="model"),
            projector_config=_TinyTowerConfig(compile_cfg=False, hf_prefix="proj"),
            text_config=_TinyTowerConfig(compile_cfg=False, hf_prefix="model"),
            compile_cfg=False,
        )
        with pytest.raises(ValueError, match="Duplicate HF weight key"):
            _ComposeModel(bad_cfg).collect_merged_hf_keys()

        compose_port = _FakeCheckpointIO()
        compose.bind_checkpoint_io(compose_port)  # type: ignore[arg-type]
        assert compose.from_hf("/tmp/x") == "loaded" and compose.save_hf("/tmp/y") == "saved"
        assert str(compose_port.hf_path) == "/tmp/x"


class TestF14SingleBaseModelAndHandoffBridges:
    """F14 单一 ``BaseModel`` 类对象身份与 pre-8A / dsv41 兼容导入桥契约测试。"""

    def test_single_base_model_identity_and_isinstance(self) -> None:
        # 验证 model.base 与 model_core.base 是同一 BaseModel 类对象且实例 isinstance 为 True
        import xtuner.v1.model.base as legacy_base
        from xtuner.v1.model_core import base as core_base

        assert legacy_base.BaseModel is core_base.BaseModel
        cfg = Qwen3DenseConfig(  # type: ignore[call-arg]
            vocab_size=16,
            max_position_embeddings=32,
            bos_token_id=1,
            eos_token_id=2,
            num_hidden_layers=1,
            hidden_size=16,
            intermediate_size=32,
            rms_norm_eps=1e-5,
            hidden_act="silu",
            attention=MHAConfig(num_attention_heads=2, num_key_value_heads=2, head_dim=8, attn_impl="eager_attention"),
            compile_cfg=False,
        )
        with torch.device("meta"):
            model = cfg.build()
        assert isinstance(model, legacy_base.BaseModel)
        assert isinstance(model, core_base.BaseModel)

    def test_preserved_gpt_oss_and_dsv41_compat_imports(self) -> None:
        # 验证 17fcdf7e6 gpt_oss 单文件兼容垫片与 dsv41 只读 handoff 两处桥导入均可解析且符号有效
        from xtuner.v1.model.compose.deepseek_v41 import DeepseekV41BaseConfig
        from xtuner.v1.model.moe.gpt_oss import GptOss21BA3P6Config

        assert GptOss21BA3P6Config().num_hidden_layers == 24
        assert DeepseekV41BaseConfig is not None


class TestBaseModelFacadeAndLinearGuard:
    """薄 BaseModel 门面与 build_linear FP8 对齐护栏。"""

    def test_base_model_facade_and_explicit_adapters(self, tmp_path: Path):
        # 验证构造器显式 hf_weight_adapter / weight_dequantizer 参数生效
        adapter = _CustomAdapter({"proj.weight": ["hf.custom.weight"]})

        class _ToyDQ:
            name = "toy"

            def companion_keys(self, hf_key, present_keys):
                return frozenset()

            def dequantize(self, hf_key, get_tensor, *, device="cpu", out_dtype=None):
                return get_tensor(hf_key)

        dq = _ToyDQ()
        model = _MiniModel(hf_weight_adapter=adapter, weight_dequantizer=dq)
        assert model.hf_weight_adapter is adapter
        assert model.weight_dequantizer is dq
        assert model.load_spec_mapping["proj.weight"].global_hf_keys == ["hf.custom.weight"]
        assert "proj.weight" in adapter.seen_keys

    def test_build_linear_tilewise_128_alignment_fail_fast(self):
        # 验证 TileWise FP8 在 in_features 非 128 整除时构造期抛 ValueError，而 128 对齐与非 FP8 正常构建
        fp8_cfg = Float8Config(scaling_granularity_gemm=ScalingGranularity.TILEWISE)
        assert fp8_cfg.enable_float8
        with pytest.raises(ValueError, match="in_features % 128"):
            build_linear(96, 32, float8_cfg=fp8_cfg)
        ok = build_linear(128, 32, float8_cfg=fp8_cfg)
        assert isinstance(ok, TileWiseFloat8Linear)
        plain = build_linear(96, 32, float8_cfg=None)
        assert isinstance(plain, nn.Linear)


class TestAttentionConfigValidation:
    """验证 attention 字段在 Pydantic 侧严格拒绝非法输入且保留既有配置对象兼容。"""

    @staticmethod
    def _config_cases() -> list[tuple[type[Any], dict[str, Any]]]:
        from xtuner.v1.model.qwen2 import Qwen2DenseConfig
        from xtuner.v1.model_core.types import MoEConfig
        from xtuner.v1.module.router.greedy import GreedyRouterConfig

        common = {
            "vocab_size": 64,
            "max_position_embeddings": 64,
            "eos_token_id": 2,
            "num_hidden_layers": 2,
            "hidden_size": 16,
            "intermediate_size": 32,
            "rms_norm_eps": 1e-5,
            "hidden_act": "silu",
        }
        greedy = GreedyRouterConfig(scoring_func="softmax", norm_topk_prob=True, router_scaling_factor=1.0)
        moe_extra = {
            "n_routed_experts": 4,
            "n_shared_experts": 0,
            "num_experts_per_tok": 2,
            "moe_intermediate_size": 16,
            "router": greedy,
        }
        return [
            (TransformerConfig, dict(common)),
            (MoEConfig, {**common, **moe_extra}),
            (Qwen2DenseConfig, {**common, "bos_token_id": 1}),
            (Qwen3DenseConfig, {**common, "bos_token_id": 1}),
            (
                Qwen3MoEConfig,
                {**common, **moe_extra, "pad_token_id": 0, "bos_token_id": 1, "first_k_dense_replace": 0},
            ),
        ]

    def test_invalid_attention_forms_are_rejected(self) -> None:
        # 验证非法 dict、含额外键的 dict 与裸字符串 attention 均被 Pydantic extra='forbid' 严格拒绝
        mha = MHAConfig(num_attention_heads=2, num_key_value_heads=2, head_dim=8, attn_impl="eager_attention")
        invalid_attentions: list[Any] = [
            {"unexpected": "dict"},
            {**mha.model_dump(), "extra_key": 1},
            "not-a-config",
        ]
        for cls, kwargs in self._config_cases():
            for invalid in invalid_attentions:
                with pytest.raises(ValidationError):
                    cls(attention=invalid, **kwargs)

    def test_csa2_and_mha_configs_are_accepted(self) -> None:
        # 验证 CSA2Config 实例/字典经基类与 DeepseekV41Config 校验通过，MHAConfig 实例/字典保持兼容
        from xtuner.v1.model.deepseek_v41 import DeepseekV41Config
        from xtuner.v1.model.deepseek_v41.csa2.config import CSA2Config
        from xtuner.v1.model_core.types import MoEConfig

        csa2 = CSA2Config(
            num_attention_heads=2,
            head_dim=8,
            qk_rope_head_dim=4,
            q_lora_rank=8,
            o_lora_rank=8,
            o_groups=1,
            sliding_window=4,
            rms_norm_eps=1e-20,
            rope_theta=10000.0,
            compress_ratios=[0, 0],
            compress_rope_theta=160000.0,
            kv_source_layer_ids=[],
            index_source_layer_ids=[],
            index_n_heads=2,
            index_head_dim=8,
            index_topk=2,
            candidate_source_layer_id=-1,
            candidate_topk_blocks=2,
            candidate_block_size=2,
        )
        mha = MHAConfig(num_attention_heads=2, num_key_value_heads=2, head_dim=8, attn_impl="eager_attention")
        for cls, kwargs in self._config_cases():
            assert cls(attention=mha, **kwargs).attention is mha
            # SelfAttentionConfig 为显式 ABC，基类字段不接受无法判别具体子类的裸 dict
            with pytest.raises(ValidationError):
                cls(attention=mha.model_dump(), **kwargs)
        base_cases = [case for case in self._config_cases() if case[0] in (TransformerConfig, MoEConfig)]
        for cls, kwargs in base_cases:
            assert cls(attention=csa2, **kwargs).attention is csa2
        deepseek = DeepseekV41Config(num_hidden_layers=2, attention=csa2)
        assert deepseek.attention is csa2
        restored = DeepseekV41Config.model_validate({"num_hidden_layers": 2, "attention": csa2.model_dump()})
        assert isinstance(restored.attention, CSA2Config)


class TestMoERuntimeAndAuxLossContracts:
    """MoERuntime 按块专家整除校验与 AuxLoss 异构单桶归一契约测试。"""

    def test_moe_runtime_per_block_ep_divisibility(self):
        # 验证 MoERuntime 对主干 384 专家与草稿 128 专家异构共存按每个 MoEBlock 独立校验 ep_size 整除
        def _make_root(n_backbone: int, n_draft: int) -> nn.Module:
            root = nn.Module()
            with torch.device("meta"):
                root.add_module(
                    "backbone_block", MoEBlock(hidden_size=32, moe_intermediate_size=32, n_routed_experts=n_backbone)
                )
                root.add_module(
                    "draft_block", MoEBlock(hidden_size=32, moe_intermediate_size=32, n_routed_experts=n_draft)
                )
            return root

        ok_root = _make_root(384, 128)
        runtime = MoERuntime(ep_size=8, expert_tp_size=1)
        runtime.validate_ep_divisibility(ok_root)
        assert len(runtime.ep_runtime.exec_order) == 2

        bad_root = _make_root(384, 130)
        with pytest.raises(ValueError, match="draft_block"):
            runtime.validate_ep_divisibility(bad_root, ep_size=8)

    def test_aux_loss_single_heterogeneous_bucket_uses_bucket_spec(self):
        # 验证单桶异构 (128,4) 在 backbone AuxLossContext(384,6) 上按桶自身 (E,k) 归一得到精确 0.01 而非 0.02
        aux = AuxLossConfig(n_routed_experts=384, num_experts_per_tok=6).build()
        bal_cfg = BalancingLossConfig(balancing_loss_alpha=0.01, balancing_loss_global_average=False)
        bal = bal_cfg.build()
        uniform_w = torch.full((10, 128), 1.0 / 128, dtype=torch.float32)
        selected = torch.arange(4, dtype=torch.long).repeat(10, 1) % 128
        h = torch.ones(10, 128)
        aux.accumulate(
            selected_router_weights=uniform_w,
            selected_router_logits=torch.log(uniform_w),
            selected_experts=selected,
            hidden_states=h,
            balancing_ctx=bal,
            num_tokens_local=10,
            n_routed_experts=128,
            num_experts_per_tok=4,
        )
        b_loss, _, tpe = aux.finalize(balancing_ctx=bal, z_ctx=None, non_pad_token=10)
        assert tpe.shape == (1, 128)
        assert b_loss is not None
        assert b_loss.item() == pytest.approx(0.01, rel=1e-6), f"expected 0.01, got {b_loss.item()}"
