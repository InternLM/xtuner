"""Rank-5 ``model_core`` 纯执行域、端口门面、优化器角色与嵌套配置契约测试。

- TestModelCorePurityBoundaries
  - test_model_core_ast_purity_and_line_budgets, test_model_core_zero_module_or_ops_imports
  - test_init_assigns_zero_hf_fields_and_pydantic_forbid, test_loss_and_log_info_reverse_edge_eliminated
- TestBaseModelPureExecutionAndPorts
  - test_unbound_pure_forward_backward_precision_fsdp, test_checkpoint_port_facade_and_unbound_error
  - test_destroy_runtime_resources_idempotent_delegates_to_ep_and_towers
- TestOptimParamRolesAndTowerKeysF2F5
  - test_single_model_roles_and_ac_cleaned_fqn, test_parent_hooks_child_params_and_tied_aliases
  - test_compose_roles_and_verbatim_hf_key_collision（纯未绑根按 state_dict 清洗键查重，绑 ComposeCheckpointIO 按 HF 映射键合并）
- TestBaseModelFacadeAndLinearGuard
  - test_base_model_facade_and_explicit_adapters, test_build_linear_tilewise_128_alignment_fail_fast
- TestAttentionConfigValidation
  - test_invalid_attention_forms_are_rejected, test_mha_config_is_accepted
- TestMoERuntimeAndAuxLossContracts
  - test_moe_runtime_per_block_ep_divisibility, test_aux_loss_single_heterogeneous_bucket_uses_bucket_spec
- TestZeroSyncBatchHooksAndOffload
  - test_pre_micro_batch_forward_zero_sync_matches_mask_across_sp_and_multibatch
  - test_post_micro_batch_forward_batched_all_reduce_deterministic_order_and_empty_guard
  - test_activation_offload_config_lock_and_env_fallback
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

import xtuner.v1.model.core as model_core_pkg
from xtuner.v1.float8.config import Float8Config, ScalingGranularity
from xtuner.v1.float8.float8_linear_tile_wise import TileWiseFloat8Linear
from xtuner.v1.loss import AuxLossConfig
from xtuner.v1.loss.moe_loss import BalancingLossConfig
from xtuner.v1.model.core import (
    BaseComposeConfig,
    BaseComposeModel,
    BaseModel,
    HeadConfig,
    MoEConfig,
    TowerSpec,
    TransformerConfig,
    XTunerBaseModelConfig,
)
from xtuner.v1.model.core.backbone import Dense, MoE
from xtuner.v1.model.core.base import CheckpointService, ExportedWeightReport, TowerExportReport
from xtuner.v1.model.core.fsdp import FSDPSharder
from xtuner.v1.model.core.moe_runtime import DefaultEPExecutionRuntime, MoERuntime
from xtuner.v1.model.core.runtime_compile import apply_activation_checkpointing, clear_compiled_method_cache
from xtuner.v1.model.hf import StandardHFWeightAdapter, bind_compose_checkpoint_io, bind_hf_checkpoint_io
from xtuner.v1.module.attention import MHAConfig
from xtuner.v1.module.grouped_linear import MoEBlock
from xtuner.v1.module.linear.linear import build_linear
from xtuner.v1.module.router.greedy import GreedyRouterConfig
from xtuner.v1.ops.quant import FP8Block128Dequantizer
from xtuner.v1.utils import ModelForwardExtraLogInfo as ExportedLogInfo
from xtuner.v1.utils.log_info import ModelForwardExtraLogInfo


ROOT = Path(__file__).resolve().parents[3]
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
        model = _TinyModel(self, hf_prefix=self.hf_prefix)
        bind_hf_checkpoint_io(
            model,
            adapter=StandardHFWeightAdapter(prefix=f"{self.hf_prefix}.", unprefixed_roots=()),
        )
        model._notify_weights_rematerialized()
        return model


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
        self._notify_weights_rematerialized()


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


class _SyntheticDenseConfig(TransformerConfig):
    """Minimal core-only dense config subclass for mechanism tests (zero Rank-7
    family dependency)."""

    bos_token_id: int | None = None

    def build(self) -> Dense:
        model = Dense(self)
        bind_hf_checkpoint_io(
            model,
            adapter=StandardHFWeightAdapter(prefix="model.", unprefixed_roots=("lm_head.",)),
            raw_hf_config={"model_type": "synthetic_dense", "hidden_size": self.hidden_size},
        )
        model._notify_weights_rematerialized()
        return model


class _SyntheticMoEConfig(MoEConfig):
    """Minimal core-only MoE config subclass for mechanism tests (zero Rank-7
    family dependency)."""

    bos_token_id: int | None = None

    def build(self) -> MoE:
        model = super().build()
        bind_hf_checkpoint_io(
            model,
            adapter=StandardHFWeightAdapter(
                prefix="model.",
                n_routed_experts=self.n_routed_experts,
                tie_word_embeddings=self.tie_word_embeddings,
                unprefixed_roots=("lm_head.",),
            ),
            raw_hf_config={"model_type": "synthetic_moe", "hidden_size": self.hidden_size},
        )
        model._notify_weights_rematerialized()
        return model


# fmt: off
def _tiny_moe_config(mesh_prefix: str = "default") -> MoEConfig:
    return _SyntheticMoEConfig(  # type: ignore[call-arg]
        vocab_size=64, max_position_embeddings=128, pad_token_id=0, eos_token_id=2,
        num_hidden_layers=2, max_window_layers=2, hidden_size=32, intermediate_size=64, rms_norm_eps=1e-6,
        hidden_act="silu",
        attention=MHAConfig(num_attention_heads=2, num_key_value_heads=2, head_dim=16, qk_norm=True, sliding_window=None),
        tie_word_embeddings=True, n_routed_experts=4, n_shared_experts=0, num_experts_per_tok=2,
        first_k_dense_replace=0, hidden_factor=1.0, moe_intermediate_size=32,
        router=GreedyRouterConfig(scoring_func="softmax", norm_topk_prob=True, router_scaling_factor=1.0),
        model_type="synthetic_moe", mesh_prefix=mesh_prefix, compile_cfg=False)
# fmt: on


# fmt: off
def _dense_config(compile_cfg: Any = False) -> TransformerConfig:
    return _SyntheticDenseConfig(  # type: ignore[call-arg]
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
    return _SyntheticDenseConfig(**kwargs)  # type: ignore[arg-type]
# fmt: on


class TestModelCorePurityBoundaries:
    """Rank-5 model/core 静态纯净度、HF 字段隔离与 D11 反向边消除测试。"""

    def test_model_core_ast_purity_and_line_budgets(self) -> None:
        # 验证 model/core 全文件（含函数体）零 transformers/safetensors/model.hf/Rank-7 model 导入，且行数与 __getattr__ 合规
        core_dir = ROOT / "xtuner/v1/model/core"
        forbidden: list[str] = []
        allowed_roots = {
            "ops",
            "module",
            "model",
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
                    if segs[2] == "model" and (len(segs) < 4 or segs[3] != "core"):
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
        # 验证 model/core 全文件（含函数体）零 Rank-2 ops 与 Rank-4 module 导入，仅允许 Rank-1 ops 与 Rank-3 module
        rank1_ops = frozenset({"base", "comm", "tensor_parallel"})
        rank3_mods = frozenset({"linear", "grouped_linear", "rms_norm", "head", "dispatcher", "decoder_layer"})
        forbidden: list[str] = []
        for path in sorted((ROOT / "xtuner/v1/model/core").rglob("*.py")):
            for target in _imported_modules(path):
                segs = target.split(".")
                if segs[:3] == ["xtuner", "v1", "ops"] and (len(segs) < 4 or segs[3] not in rank1_ops):
                    forbidden.append(f"{path.name}: {target}")
                if segs[:3] == ["xtuner", "v1", "module"]:
                    is_rank3 = (len(segs) >= 4 and segs[3] in rank3_mods) or (
                        len(segs) >= 5 and segs[3] == "rope" and segs[4] == "protocol"
                    )
                    if not is_rank3:
                        forbidden.append(f"{path.name}: {target}")
        assert forbidden == [], f"model/core must not import Rank-2 ops or Rank-4 module packages: {forbidden}"

    def test_init_assigns_zero_hf_fields_and_pydantic_forbid(self) -> None:
        # 验证 BaseModel/BaseComposeModel __init__ AST 与实例 __dict__ 均无 HF 字段，配置类 extra='forbid'
        for cls in (BaseModel, BaseComposeModel):
            tree = ast.parse(
                (ROOT / "xtuner/v1/model/core" / ("base.py" if cls is BaseModel else "compose.py")).read_text(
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
        from xtuner.v1.model.core import ModelForwardExtraLogInfo as CoreLogInfo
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
        # 验证未绑定 CheckpointIO 时纯模型前反向与 CPU 单卡 FSDPSharder 分片反向真实可跑
        torch.manual_seed(0)
        model = _TinyModel()
        model.block = apply_activation_checkpointing(_RoleBlock())
        model.sync_precision()
        model.precision.set_default_mp_policy(
            MixedPrecisionPolicy(param_dtype=torch.float32, reduce_dtype=torch.float32)
        )
        assert "block.weight" in model.precision.param_names
        assert model.precision.save_dtype("block.weight", torch.float32, is_buffer=False) == torch.float32

        dist.init_process_group("gloo", init_method=f"file://{tmp_path}/fsdp_init", rank=0, world_size=1)
        try:
            mesh = init_device_mesh("cpu", (1,))
            FSDPSharder.shard_module(
                model,
                model.body,
                mesh=mesh,
                world_mesh=mesh,
                precision=model.precision,
                reshard_after_forward=True,
                offload_policy=None,
            )
            out = model.forward(torch.tensor([[1, 2, 3]]))
            out.square().mean().backward()
            assert out.shape == (1, 3, 16) and model.embed_tokens.weight.grad is not None
            assert model.body.weight.grad is not None
        finally:
            dist.destroy_process_group()

    def test_checkpoint_port_facade_and_unbound_error(self, tmp_path: Path) -> None:
        # 验证 BaseModel 已清除低层 HF 代理、未绑定端口时高层入口报错，绑定后仅高层入口与 on_weights_rematerialized 委托端口
        model = _TinyModel()
        assert model.checkpoint_io is None
        for removed in (
            "to_hf_key_list",
            "_model_hf_keys",
            "hf_tensor_to_canonical",
            "param_to_safetensor",
            "_get_hf_param",
            "_read_hf_tensor",
            "_collect_full_state_dict",
            "load_spec_mapping",
            "hf_weight_adapter",
            "_hf_path",
            "_init_load_spec",
            "weight_dequantizer",
        ):
            assert not hasattr(model, removed), f"BaseModel must not expose deleted HF proxy {removed!r}"
        with pytest.raises(RuntimeError, match="CheckpointService"):
            model.from_hf(str(tmp_path))
        with pytest.raises(RuntimeError, match="CheckpointService"):
            model.save_hf(str(tmp_path))
        model._notify_weights_rematerialized()

        port = _FakeCheckpointIO()
        model.bind_checkpoint_io(port)  # type: ignore[arg-type]
        assert model.checkpoint_io is port
        port.weight_dequantizer = FP8Block128Dequantizer()
        assert model.checkpoint_io.weight_dequantizer is port.weight_dequantizer

        model._notify_weights_rematerialized()
        model.set_hf(tmp_path / "ckpt")
        assert model.checkpoint_io.hf_path == tmp_path / "ckpt"
        assert model.from_hf(str(tmp_path / "ckpt")) == "loaded"
        assert model.save_hf(tmp_path / "out") == "saved"
        assert model.prepare_hf(str(tmp_path)) == {"missing": set()}
        model.materialize_prepared_hf({"a": 1})
        model.async_save_hf(tmp_path / "async")
        model.destroy_async_hf_resources()
        called = {name for name, _ in port.calls}
        assert {
            "on_weights_rematerialized",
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

    def test_destroy_runtime_resources_idempotent_delegates_to_ep_and_towers(self) -> None:
        # 验证未绑 CheckpointService 时 BaseModel/MoE 主干与 BaseComposeModel 的 destroy_runtime_resources 幂等且委托 MoERuntime/EPRuntime.destroy
        unbound = _TinyModel()
        assert unbound.checkpoint_io is None
        unbound.destroy_runtime_resources()
        unbound.destroy_runtime_resources()

        # 纯核心 MoE 主干（checkpoint_io=None）自动持有 MoERuntime 并注册 MoEBlock，释放时清空 EP 运行时与 hook 且幂等
        backbone = MoE(_tiny_moe_config())
        moe_rt = backbone.moe_runtime
        assert backbone.checkpoint_io is None and moe_rt is not None
        ep_rt = moe_rt.ep_runtime
        assert isinstance(ep_rt, DefaultEPExecutionRuntime) and ep_rt.exec_order
        moe_rt.set_recv_tokens_hook(moe_rt._record_ep_recv_tokens, backbone)
        ffn_hooks = [m.recv_tokens_hook for _, m in moe_rt.iter_moe_ffns(backbone)]
        assert ffn_hooks and all(h is not None for h in ffn_hooks)
        backbone.destroy_runtime_resources()
        backbone.destroy_runtime_resources()
        assert moe_rt._ep_recv_tokens is None
        assert all(m.recv_tokens_hook is None for _, m in moe_rt.iter_moe_ffns(backbone))
        assert ep_rt.blocks == [] and ep_rt.exec_order == []

        class _MoETowerCfg(XTunerBaseModelConfig):
            def build(self) -> MoE:
                return MoE(_tiny_moe_config())

        compose = _ComposeModel(
            BaseComposeConfig(
                vision_config=_MoETowerCfg(compile_cfg=False),
                projector_config=_MoETowerCfg(compile_cfg=False),
                text_config=_MoETowerCfg(compile_cfg=False),
                compile_cfg=False,
            )
        )
        assert compose.checkpoint_io is None
        tower_eps: list[DefaultEPExecutionRuntime] = []
        for spec in compose.named_towers():
            if spec.module is None:
                continue
            assert isinstance(spec.module, MoE) and spec.module.moe_runtime is not None
            tower_ep = spec.module.moe_runtime.ep_runtime
            assert isinstance(tower_ep, DefaultEPExecutionRuntime) and tower_ep.exec_order
            tower_eps.append(tower_ep)
        assert len(tower_eps) == 3
        compose.destroy_runtime_resources()
        compose.destroy_runtime_resources()
        assert all(ep.blocks == [] and ep.exec_order == [] for ep in tower_eps)


class TestOptimParamRolesAndTowerKeysF2F5:
    """F5 collect_optim_param_roles 与 F2 TowerSpec / collect_merged_hf_keys
    公开行为测试。"""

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

        # 纯 Rank-5 未绑 Compose 端口时按清洗后 state_dict 键合并，三塔同名 body.weight 触发重复键拒绝
        with pytest.raises(ValueError, match="Duplicate HF weight key"):
            compose.collect_merged_hf_keys()

        # 绑定 ComposeCheckpointIO 后按各塔 HF 前缀映射键合并，不再出现跨塔误碰撞
        bind_compose_checkpoint_io(compose)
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
        bad_compose = _ComposeModel(bad_cfg)
        with pytest.raises(ValueError, match="Duplicate HF weight key"):
            bad_compose.collect_merged_hf_keys()
        bind_compose_checkpoint_io(bad_compose)
        with pytest.raises(ValueError, match="Duplicate HF weight key"):
            bad_compose.collect_merged_hf_keys()

        compose_port = _FakeCheckpointIO()
        compose.bind_checkpoint_io(compose_port)  # type: ignore[arg-type]
        assert compose.from_hf("/tmp/x") == "loaded" and compose.save_hf("/tmp/y") == "saved"
        assert str(compose_port.hf_path) == "/tmp/x"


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
        assert model.checkpoint_io is not None
        cio: Any = model.checkpoint_io
        assert cio.hf_weight_adapter is adapter
        assert cio.weight_dequantizer is dq
        assert cio.load_spec_mapping["proj.weight"].global_hf_keys == ["hf.custom.weight"]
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
            (_SyntheticDenseConfig, {**common, "bos_token_id": 1}),
            (
                _SyntheticMoEConfig,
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

    def test_mha_config_is_accepted(self) -> None:
        # 验证 MHAConfig 实例经核心基类与合成子类校验通过，而裸 dict 因 ABC 无法判别子类被拒绝
        mha = MHAConfig(num_attention_heads=2, num_key_value_heads=2, head_dim=8, attn_impl="eager_attention")
        for cls, kwargs in self._config_cases():
            assert cls(attention=mha, **kwargs).attention is mha
            # SelfAttentionConfig 为显式 ABC，基类字段不接受无法判别具体子类的裸 dict
            with pytest.raises(ValidationError):
                cls(attention=mha.model_dump(), **kwargs)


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


class _SyncTrapTensor(torch.Tensor):
    """系统边界 D2H 同步陷阱：禁止对 device 侧 cu_seq_lens 触发 .item() / .tolist()。"""

    @staticmethod
    def __new__(cls, data: torch.Tensor) -> _SyncTrapTensor:
        return torch.Tensor._make_subclass(cls, data, data.requires_grad)

    def item(self) -> Any:
        raise RuntimeError("D2H sync trap triggered: .item() called on cu_seq_lens")

    def tolist(self) -> Any:
        raise RuntimeError("D2H sync trap triggered: .tolist() called on cu_seq_lens")


def _post_micro_batch_gloo_worker(rank: int, world_size: int, store_path: str, out_dir: str) -> None:
    import json
    from unittest.mock import patch

    from xtuner.v1.model.core.outputs import MoEModelOutputs

    dist.init_process_group("gloo", init_method=f"file://{store_path}", rank=rank, world_size=world_size)
    try:
        model = _TinyModel()
        # 两 rank 故意按相反顺序出现可选 loss（rank 0 先 z_loss 后 balancing_loss；rank 1 先 balancing_loss 后 z_loss）
        if rank == 0:
            batch_outputs = [
                MoEModelOutputs(
                    loss=torch.tensor(1.0),
                    z_loss=torch.tensor([10.0]),
                    extra_info={"local_base_loss": torch.tensor(1.0)},
                ),
                MoEModelOutputs(
                    loss=torch.tensor(2.0),
                    balancing_loss=torch.tensor(100.0),
                    extra_info={"local_base_loss": torch.tensor(2.0)},
                ),
            ]
        else:
            batch_outputs = [
                MoEModelOutputs(
                    loss=torch.tensor(3.0),
                    balancing_loss=torch.tensor([200.0]),
                    extra_info={"local_base_loss": torch.tensor(3.0)},
                ),
                MoEModelOutputs(
                    loss=torch.tensor(4.0),
                    z_loss=torch.tensor(20.0),
                    extra_info={"local_base_loss": torch.tensor(4.0)},
                ),
            ]

        all_reduce_calls = 0
        orig_all_reduce = dist.all_reduce

        def _counting_all_reduce(*args: Any, **kwargs: Any) -> Any:
            nonlocal all_reduce_calls
            all_reduce_calls += 1
            return orig_all_reduce(*args, **kwargs)

        with patch.object(dist, "all_reduce", _counting_all_reduce):
            info = model.post_micro_batch_forward(batch_outputs)
            empty_info = model.post_micro_batch_forward([])

        payload = {
            "logs_info": info["logs_info"],
            "extra_sum": info["extra_info"].get()["local_base_loss"],
            "empty_logs_info": empty_info["logs_info"],
            "all_reduce_calls": all_reduce_calls,
        }
        (Path(out_dir) / f"rank{rank}.json").write_text(json.dumps(payload), encoding="utf-8")
    finally:
        dist.destroy_process_group()


class TestZeroSyncBatchHooksAndOffload:
    """BaseModel 热路径零同步统计、批量 all_reduce 与 FSDPConfig.activation_offload
    缓存契约测试。"""

    def test_pre_micro_batch_forward_zero_sync_matches_mask_across_sp_and_multibatch(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # 验证 pre_micro_batch_forward 0-sync、0 seq_ctx.mask 分配，并在单卡/多 batch/inputs_embeds/SP 下与原 mask 语义逐 bit 一致
        # 示例:
        #   SP=2 全局 10 token (doc 6+4), pad=3:
        #     rank0: local shape=(1,5), num_padding=0 -> seqlen=5, consumed=5 (改前按 cu_seq_lens[-1] 会错放大 2x 成 10)
        #     rank1: local shape=(1,5), num_padding=3 -> seqlen=5, consumed=2
        from types import SimpleNamespace

        from xtuner.v1.data_proto import SequenceContext

        model = _TinyModel()

        # 空批次安全不除零
        empty = model.pre_micro_batch_forward([])
        assert empty["step_consumed_tokens"] == 0 and empty["step_seqlen_tokens"] == 0
        assert empty["efficient_attn_ratio"] == 0.0 and empty["step_consumed_img_tokens"] == 0.0

        # 0) 真实 SequenceContext.from_input_ids 路径与原 mask 语义逐 bit 对齐
        real_ctx = SequenceContext.from_input_ids(
            (torch.arange(1, 7).unsqueeze(0), torch.arange(1, 5).unsqueeze(0)),
            device="cpu",
        )
        expected_seqlen = int(real_ctx.mask.numel())
        expected_consumed = int(real_ctx.mask.sum().item())

        # 构造带同步陷阱的 cu_seq_lens_k（验证热路径只读 cu_seq_lens_q_cpu 且绝不触发 seq_ctx.mask）
        raw_cu = torch.tensor([0, 6, 10], dtype=torch.int32)
        trap_cu = _SyncTrapTensor(raw_cu.clone())

        def _forbid_mask(self: Any) -> Any:
            raise AssertionError("pre_micro_batch_forward must not allocate seq_ctx.mask")

        monkeypatch.setattr(SequenceContext, "mask", property(_forbid_mask))

        info_real = model.pre_micro_batch_forward([{"seq_ctx": real_ctx, "loss_ctx": None}])
        assert info_real["step_seqlen_tokens"] == expected_seqlen
        assert info_real["step_consumed_tokens"] == expected_consumed
        assert info_real["efficient_attn_ratio"] == pytest.approx(52.0 / 100.0, rel=1e-6)

        # 1) SP=2 rank0 (pad=0) 与 rank1 (pad=3) + 图像 token 统计
        sp_mesh = SimpleNamespace(size=lambda: 2, get_local_rank=lambda: 0)
        ctx_r0 = SequenceContext(
            input_ids=torch.zeros(1, 5, dtype=torch.long),  # type: ignore[arg-type]
            cu_seq_lens_q=trap_cu,  # type: ignore[arg-type]
            cu_seq_lens_k=trap_cu,  # type: ignore[arg-type]
            cu_seq_lens_q_cpu=raw_cu,  # type: ignore[arg-type]
            max_length_q=6,
            max_length_k=6,
            num_padding=0,
            sequence_parallel_mesh=sp_mesh,  # type: ignore[arg-type]
            position_ids=torch.zeros(1, 5, dtype=torch.long),  # type: ignore[arg-type]
            num_img_tokens=[[2, 4]],
        )
        # CPU 构造时 SequenceContext.__init__ 会把 cu_seq_lens_q_cpu 别名到 cu_seq_lens_q；
        # 显式挂回独立 host 副本以复现 CUDA 态「device cu_seq_lens + host cu_seq_lens_q_cpu」布局
        ctx_r0.cu_seq_lens_q_cpu = raw_cu  # type: ignore[assignment]
        ctx_r1 = SequenceContext(
            input_ids=torch.zeros(1, 5, dtype=torch.long),  # type: ignore[arg-type]
            cu_seq_lens_q=trap_cu,  # type: ignore[arg-type]
            cu_seq_lens_k=trap_cu,  # type: ignore[arg-type]
            cu_seq_lens_q_cpu=raw_cu,  # type: ignore[arg-type]
            max_length_q=6,
            max_length_k=6,
            num_padding=3,
            sequence_parallel_mesh=sp_mesh,  # type: ignore[arg-type]
            position_ids=torch.zeros(1, 5, dtype=torch.long),  # type: ignore[arg-type]
            num_img_tokens=[[2, 4]],
        )
        ctx_r1.cu_seq_lens_q_cpu = raw_cu  # type: ignore[assignment]
        info_r0 = model.pre_micro_batch_forward([{"seq_ctx": ctx_r0, "loss_ctx": None}])
        info_r1 = model.pre_micro_batch_forward([{"seq_ctx": ctx_r1, "loss_ctx": None}])
        assert info_r0["step_seqlen_tokens"] == 5 and info_r0["step_consumed_tokens"] == 5
        assert info_r1["step_seqlen_tokens"] == 5 and info_r1["step_consumed_tokens"] == 2
        # efficient_attn_ratio = (6^2 + 4^2) / 10^2 = 52 / 100 = 0.52
        assert info_r0["efficient_attn_ratio"] == pytest.approx(0.52, rel=1e-6)
        assert info_r1["efficient_attn_ratio"] == pytest.approx(0.52, rel=1e-6)
        # step_consumed_img_tokens = (2+4)/sp_size(2) = 3.0; img_efficient_attn_ratio = (4+16)/(36+1e-8)
        assert info_r0["step_consumed_img_tokens"] == pytest.approx(3.0)
        assert info_r0["img_efficient_attn_ratio"] == pytest.approx(20.0 / (36.0 + 1e-8), rel=1e-6)

        # 2) 多 batch (B=2, S=4, pad=1) + inputs_embeds-only (B=1, S=4, H=8, pad=6 超长截断为 0)
        cu_mb = torch.tensor([0, 4], dtype=torch.int32)
        trap_mb = _SyncTrapTensor(cu_mb.clone())
        ctx_b2 = SequenceContext(
            input_ids=torch.zeros(2, 4, dtype=torch.long),  # type: ignore[arg-type]
            cu_seq_lens_q=trap_mb,  # type: ignore[arg-type]
            cu_seq_lens_k=trap_mb,  # type: ignore[arg-type]
            cu_seq_lens_q_cpu=cu_mb,  # type: ignore[arg-type]
            max_length_q=4,
            max_length_k=4,
            num_padding=1,
            position_ids=torch.zeros(2, 4, dtype=torch.long),  # type: ignore[arg-type]
        )
        ctx_b2.cu_seq_lens_q_cpu = cu_mb  # type: ignore[assignment]
        ctx_emb = SequenceContext(
            input_ids=None,
            inputs_embeds=torch.zeros(1, 4, 8),  # type: ignore[arg-type]
            cu_seq_lens_q=trap_mb,  # type: ignore[arg-type]
            cu_seq_lens_k=trap_mb,  # type: ignore[arg-type]
            cu_seq_lens_q_cpu=cu_mb,  # type: ignore[arg-type]
            max_length_q=4,
            max_length_k=4,
            num_padding=6,
            position_ids=torch.zeros(1, 4, dtype=torch.long),  # type: ignore[arg-type]
        )
        ctx_emb.cu_seq_lens_q_cpu = cu_mb  # type: ignore[assignment]
        info_mb = model.pre_micro_batch_forward(
            [{"seq_ctx": ctx_b2, "loss_ctx": None}, {"seq_ctx": ctx_emb, "loss_ctx": None}]
        )
        # ctx_b2: seqlen=8, consumed=8-2*1=6; ctx_emb: seqlen=4, consumed=0 -> total seqlen=12, consumed=6
        assert info_mb["step_seqlen_tokens"] == 12
        assert info_mb["step_consumed_tokens"] == 6
        assert info_mb["efficient_attn_ratio"] == pytest.approx(1.0)

    def test_post_micro_batch_forward_batched_all_reduce_deterministic_order_and_empty_guard(
        self, tmp_path: Path
    ) -> None:
        # 验证 post_micro_batch_forward 跨 rank 确定性键序仅 1 次 all_reduce 归约全部 loss，且空/无 loss 安全返回 {}
        # 示例:
        #   rank0: loss=1+2=3, z_loss=10, balancing_loss=100 (按 z -> balancing 顺序出现)
        #   rank1: loss=3+4=7, balancing_loss=200, z_loss=20 (按 balancing -> z 顺序出现)
        #   all_reduce 次数=1, 两 rank 均得 llm=5.0, balancing=150.0, z=15.0
        import json

        import torch.multiprocessing as mp

        from xtuner.v1.model.core.outputs import ModelOutputs

        model = _TinyModel()
        assert model.post_micro_batch_forward([])["logs_info"] == {}
        assert model.post_micro_batch_forward([ModelOutputs(logits=torch.ones(1, 2))])["logs_info"] == {}

        store = tmp_path / "gloo_store"
        out_dir = tmp_path / "out"
        out_dir.mkdir()
        mp.spawn(
            _post_micro_batch_gloo_worker,
            args=(2, str(store), str(out_dir)),
            nprocs=2,
            join=True,
        )
        for rank in (0, 1):
            res = json.loads((out_dir / f"rank{rank}.json").read_text(encoding="utf-8"))
            assert res["all_reduce_calls"] == 1
            assert res["empty_logs_info"] == {}
            assert res["logs_info"]["reduced_llm_loss"] == pytest.approx(5.0)
            assert res["logs_info"]["reduced_balancing_loss"] == pytest.approx(150.0)
            assert res["logs_info"]["reduced_z_loss"] == pytest.approx(15.0)
            assert "reduced_loss" not in res["logs_info"]
            assert res["extra_sum"] == pytest.approx(3.0 if rank == 0 else 7.0)

    def test_activation_offload_config_lock_and_env_fallback(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # 验证未分片模型动态回退 XTUNER_ACTIVATION_OFFLOAD；fully_shard 后按 FSDPConfig 锁定并 0 次读环境变量
        import os

        from xtuner.v1.config import FSDPConfig

        m_unsharded = _TinyModel()
        monkeypatch.setenv("XTUNER_ACTIVATION_OFFLOAD", "0")
        assert m_unsharded.activation_offload_enabled is False
        monkeypatch.setenv("XTUNER_ACTIVATION_OFFLOAD", "1")
        assert m_unsharded.activation_offload_enabled is True

        dist.init_process_group("gloo", init_method=f"file://{tmp_path}/offload_pg", rank=0, world_size=1)
        try:
            # 显式 FSDPConfig.activation_offload=False 覆写环境变量 "1"，锁定后不再调用 os.getenv
            m_false = _TinyModel().fully_shard(FSDPConfig(activation_offload=False))
            # FSDPConfig.activation_offload=None 捕获分片时环境变量 "1"，之后修改环境变量不影响缓存结果
            m_env = _TinyModel().fully_shard(FSDPConfig(activation_offload=None))
            monkeypatch.setenv("XTUNER_ACTIVATION_OFFLOAD", "0")

            getenv_calls = 0
            orig_getenv = os.getenv

            def _spy_getenv(*args: Any, **kwargs: Any) -> Any:
                nonlocal getenv_calls
                getenv_calls += 1
                return orig_getenv(*args, **kwargs)

            monkeypatch.setattr(os, "getenv", _spy_getenv)
            assert m_false.activation_offload_enabled is False
            assert m_env.activation_offload_enabled is True
            assert getenv_calls == 0
        finally:
            dist.destroy_process_group()
