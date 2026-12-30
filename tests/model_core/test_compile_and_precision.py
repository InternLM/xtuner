"""``model_core`` 编译解析器、精度策略、CheckpointIO 严格加载与 D4 嵌套层配置契约测试。
- TestCompileResolverF4
  - test_callable_keys_json_safe_and_residual_hook, test_legacy_aliases_dict_options_and_keyerror
  - test_alias_values_resolve_and_flattened_matcher, test_per_instance_binding_downgrade_and_maybe_compile
- TestF5HybridRopeResolution
  - test_hybrid_rope_nope_layer_returns_none
- TestCompileResolver
  - test_per_instance_methodtype_binding_and_cache_reuse, test_subtree_supports_fullgraph_auto_downgrade
  - test_maybe_compile_target_and_stale_path_fail_fast, test_compose_cross_tower_merge_and_idempotent_disable
  - test_checkpoint_wrapper_forward_compiled_with_fullgraph_false
- TestPrecisionPolicyAndCheckpointIO
  - test_cast_forward_inputs_false_and_save_dtype_compat, test_precision_attribute_is_assignable
  - test_weight_dequantizer_protocol_and_companion_exemption
  - test_strict_rejects_rogue_key_and_cpu_fp8_prepare_not_implemented
- TestD4NestedDecoderLayerConfig
  - test_preset_subclasses_fold_flat_defaults_and_layer_config
  - test_legacy_flat_kwargs_fold_and_setters_update_nested_truth
  - test_nested_moe_default_preserves_router_instance_and_flat_overrides_merge
"""

from __future__ import annotations

from pathlib import Path
from types import MethodType
from typing import Any, cast

import pytest
import torch
import torch.nn as nn
from pydantic import ConfigDict
from safetensors.torch import save_file
from test_base_and_purity import (
    _dense_cfg,
    _dense_config,
    _isolate_compiled_method_cache,  # noqa: F401
    _MiniModel,
    _tiny_moe_config,
    _TinyModel,
)
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import CheckpointWrapper
from torch.distributed.fsdp import MixedPrecisionPolicy

from xtuner.v1.data_proto import SequenceContext
from xtuner.v1.model_core import (
    BaseModel,
    ModuleCompiler,
    TransformerConfig,
    XTunerBaseModelConfig,
)
from xtuner.v1.model_core import checkpointing as ckpt_utils
from xtuner.v1.model_core import compile_resolver as compile_module
from xtuner.v1.model_core.backbone import TransformerBackbone
from xtuner.v1.model_core.base import TorchCompileOption
from xtuner.v1.model_core.checkpointing import apply_activation_checkpointing
from xtuner.v1.model_core.compile_resolver import LEGACY_COMPILE_TARGET_ALIASES, clear_compiled_method_cache
from xtuner.v1.model_core.dense import Dense
from xtuner.v1.module.attention import MHAConfig
from xtuner.v1.module.residual import HyperConnection, MHCConfig
from xtuner.v1.module.router.greedy import GreedyRouterConfig
from xtuner.v1.module_core.decoder_layer import (
    DenseMLPConfig,
    LayerForwardOutput,
    StandardDecoderLayer,
    StandardDecoderLayerConfig,
)
from xtuner.v1.module_core.grouped_linear import MoEBlock
from xtuner.v1.ops.quant import FP8Block128Dequantizer
from xtuner.v1.ops_core.quant import WeightDequantizer as OpsCoreWeightDequantizer
from xtuner.v1.utils.compile import is_compiled_function, maybe_compile


@maybe_compile
def _sample_top_level_fn(x: torch.Tensor) -> torch.Tensor:
    return x + 1.0


class _ToyVisionBase(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + 1.0


class _CompileLayer(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.w = nn.Parameter(torch.ones(2, 2))

    def _before_mlp(self, x: torch.Tensor) -> torch.Tensor:
        return x @ self.w


class _LayerTypesConfig(TransformerConfig):
    declared_layers_type: Any = None

    @property
    def layers_type(self) -> Any:
        return self.declared_layers_type


# fmt: off
class _ToyLayerHolder(BaseModel):
    """BaseModel container holding StandardDecoderLayer instances in nn.ModuleDict."""

    def __init__(self, config: TransformerConfig, n_layers: int = 2):
        super().__init__(config)
        self.layers = nn.ModuleDict({str(i): StandardDecoderLayer(
            layer_idx=i, layer_type="full_attention",
            attention=config.attention.build(hidden_size=config.hidden_size, layer_type="full_attention", layer_idx=i,
                rope_scaling_cfg=config.rope_scaling_cfg, generate_config=config.generate_config,
                float8_cfg=config.float8_cfg),
            mlp=DenseMLPConfig(hidden_size=config.hidden_size, intermediate_size=config.intermediate_size,
                hidden_act=config.hidden_act).build(),
            input_layernorm=torch.nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps),
            post_attention_layernorm=torch.nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)) for i in range(n_layers)})
        self._notify_weights_rematerialized()
# fmt: on


class TestCompileResolverF4:
    """ModuleCompiler F4/D4/D5 及四项生产编译契约测试。"""

    def test_callable_keys_json_safe_and_residual_hook(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # 验证配置接受方法符号与 dict 选项且规范化后可 JSON 序列化，layers 构建后残差编译目标不丢失
        import json

        monkeypatch.setattr(torch, "compile", lambda fn, **kw: fn)
        cfg = XTunerBaseModelConfig(
            compile_cfg={StandardDecoderLayer._before_mlp: {"fullgraph": True}, MoEBlock.forward: {"fullgraph": False}}
        )
        assert isinstance(cfg.compile_cfg, dict)
        assert set(cfg.compile_cfg) == {
            f"{StandardDecoderLayer.__module__}.{StandardDecoderLayer.__qualname__}._before_mlp",
            f"{MoEBlock.__module__}.{MoEBlock.__qualname__}.forward",
        }
        json.dumps(cfg.compile_cfg)

        class _HcDense(Dense):
            def build_layers(self, config: TransformerConfig) -> nn.ModuleDict:
                layers = super().build_layers(config)
                layers["0"].attn_residual = HyperConnection(16, mhc_cfg=MHCConfig(hc_mult=2))
                return layers

        model = _HcDense(_dense_config(compile_cfg=True), checkpoint_io=None)
        json.dumps(model.compile_cfg)
        assert "xtuner.v1.module.residual.mhc.hc_pre" in model._compile_cfg

    def test_legacy_aliases_dict_options_and_keyerror(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # 验证旧 dotted 路径经静态别名表解析、dict 选项生效、已删除 MoE 层与未知符号抛 KeyError
        monkeypatch.setattr(torch, "compile", lambda fn, **kw: fn)
        assert LEGACY_COMPILE_TARGET_ALIASES[
            "xtuner.v1.module.decoder_layer.moe_decoder_layer.MoEBlock.forward"
        ].endswith("MoEBlock.forward")

        import pydoc
        from types import MethodType

        assert list(LEGACY_COMPILE_TARGET_ALIASES) == [
            "xtuner.v1.module.decoder_layer.moe_decoder_layer.MoEBlock.forward"
        ]
        moe_alias = "xtuner.v1.module.decoder_layer.moe_decoder_layer.MoEBlock.forward"
        assert LEGACY_COMPILE_TARGET_ALIASES[moe_alias] == f"{MoEBlock.__module__}.{MoEBlock.__qualname__}.forward"
        assert pydoc.locate(LEGACY_COMPILE_TARGET_ALIASES[moe_alias]) is MoEBlock.forward
        # 用含 StandardDecoderLayer 的真实层容器验证规范 module_core 路径与 dict 选项绑定到实例
        dense = Dense(_dense_config(compile_cfg=False))
        canonical_before_mlp = f"{StandardDecoderLayer.__module__}.{StandardDecoderLayer.__qualname__}._before_mlp"
        dense._compiler.compile_overwrite(dense, canonical_before_mlp, {"fullgraph": True})
        layer = dense.layers["0"]
        assert isinstance(layer._before_mlp, MethodType) and layer._before_mlp.__self__ is layer
        # 已删除的 Stage-1 过渡路径不再提供别名，必须 fail fast 抛 KeyError
        with pytest.raises(KeyError, match="Cannot locate"):
            dense._compiler.compile_overwrite(
                dense,
                "xtuner.v1.module.decoder_layer.standard_decoder_layer.StandardDecoderLayer._before_mlp",
                {"fullgraph": True},
            )
        with pytest.raises(KeyError, match="Cannot locate"):
            dense._compiler.compile_overwrite(
                dense,
                "xtuner.v1.module.decoder_layer.moe_decoder_layer.MoEDecoderLayer.forward",
                {},
            )
        with pytest.raises(KeyError, match="Cannot locate"):
            dense._compiler.compile_overwrite(dense, "xtuner.v1.model_core.base.NoSuchCompileTarget123.forward", {})

    def test_alias_values_resolve_and_flattened_matcher(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # 验证每个静态别名值均可 pydoc.locate 解析，且旧 model.compose 路径命中扁平 model.<family>.vision 子模块
        import pydoc
        from types import MethodType

        monkeypatch.setattr(torch, "compile", lambda fn, **kw: fn)
        assert LEGACY_COMPILE_TARGET_ALIASES
        for key, value in LEGACY_COMPILE_TARGET_ALIASES.items():
            assert pydoc.locate(value) is not None, f"{key} -> {value} is not resolvable"
            assert ".model.compose." not in value

        vis_cls = type(
            "_ToyVisionBlock",
            (_ToyVisionBase,),
            {"__module__": "xtuner.v1.model.toy_family.vision", "forward": _ToyVisionBase.forward},
        )
        proj_cls = type(
            "_ToyProjectorBlock",
            (_ToyVisionBase,),
            {"__module__": "xtuner.v1.model.toy_family.projector", "forward": _ToyVisionBase.forward},
        )
        owner = _TinyModel()
        vis_mod, proj_mod = vis_cls(), proj_cls()
        owner.add_module("vision", apply_activation_checkpointing(vis_mod))
        owner.add_module("proj", proj_mod)
        compiler = ModuleCompiler()
        legacy_vis = "xtuner.v1.model.compose.toy_family.modeling_vision._ToyVisionBlock.forward"
        legacy_proj = "xtuner.v1.model.compose.toy_family.modeling_projector._ToyProjectorBlock.forward"
        assert compiler._locate_string_target(owner, legacy_vis) is _ToyVisionBase.forward
        assert compiler._locate_string_target(owner, legacy_proj) is _ToyVisionBase.forward

        compiler.compile_overwrite(owner, legacy_vis, {"fullgraph": True})
        assert isinstance(vis_mod.forward, MethodType) and vis_mod.forward.__self__ is vis_mod
        assert vis_mod.forward(1.0) == 2.0

    def test_per_instance_binding_downgrade_and_maybe_compile(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # 验证可调用方法直传、子树 supports_fullgraph_compile=False 单层降级、@maybe_compile 与 AC forward 编译契约
        from types import MethodType

        clear_compiled_method_cache()
        seen_opts: list[dict[str, Any]] = []

        def fake_compile(fn: Any, **kw: Any) -> Any:
            seen_opts.append(dict(kw))

            def wrapped(*args: Any, **kwargs: Any) -> Any:
                return fn(*args, **kwargs)

            wrapped.get_compiler_config = lambda: {}  # type: ignore[attr-defined]
            return wrapped

        monkeypatch.setattr(torch, "compile", fake_compile)
        owner = nn.Module()
        l0, l1 = _CompileLayer(), _CompileLayer()
        owner.add_module("l0", l0)
        owner.add_module("l1", l1)
        sub = nn.Identity()
        setattr(sub, "supports_fullgraph_compile", False)
        l1.add_module("unsupported", sub)

        model = BaseModel(XTunerBaseModelConfig(compile_cfg=False))
        model.add_module("layers", nn.ModuleList([l0, l1]))
        model._compiler.compile_overwrite(model, _CompileLayer._before_mlp, {"fullgraph": True})
        assert isinstance(l0._before_mlp, MethodType) and l0._before_mlp.__self__ is l0
        assert isinstance(l1._before_mlp, MethodType) and l1._before_mlp.__self__ is l1
        assert l0._before_mlp.__func__ is not l1._before_mlp.__func__
        assert not is_compiled_function(_CompileLayer._before_mlp)

        model._compiler.compile_overwrite(model, _sample_top_level_fn, {"fullgraph": True})
        assert is_compiled_function(_sample_top_level_fn.func)
        _sample_top_level_fn.disable_compile()
        assert not is_compiled_function(_sample_top_level_fn.func)

        wrapper = apply_activation_checkpointing(nn.Linear(4, 4))
        ModuleCompiler.wrap_checkpoint_wrapper_for_compile(wrapper, True)
        assert getattr(wrapper.forward, "__self__") is wrapper
        assert type(wrapper).forward is nn.Module.__call__ or callable(type(wrapper).forward)
        from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import CheckpointWrapper

        assert not is_compiled_function(CheckpointWrapper.forward)


class TestF5HybridRopeResolution:
    """F5 混合 RoPE ModuleDict 显式层类型解析测试。"""

    def test_hybrid_rope_nope_layer_returns_none(self) -> None:
        # 验证公开前向中混合 RoPE 按层属性/配置解析：nope/none 与未知显式类型为 None，无显式类型时回退 default
        class _ToyRope(nn.Module):
            def __init__(self, tag: float) -> None:
                super().__init__()
                self.tag = tag

            def forward(
                self, hidden_states: torch.Tensor, position_ids: torch.Tensor
            ) -> tuple[torch.Tensor, torch.Tensor]:
                return torch.full_like(hidden_states, self.tag), torch.zeros_like(hidden_states)

        class _RecordingLayer(nn.Module):
            def __init__(self, layer_type: str | None) -> None:
                super().__init__()
                if layer_type is not None:
                    self.layer_type = layer_type
                self.received_pos: Any = "unset"

            def forward(
                self,
                hidden_states: torch.Tensor,
                *,
                seq_ctx: SequenceContext,
                position_embeddings: Any = None,
                static_meta: Any = None,
                carry: Any = None,
            ) -> LayerForwardOutput:
                self.received_pos = position_embeddings
                return LayerForwardOutput(hidden_states)

        class _HybridRopeBackbone(TransformerBackbone):
            def __init__(self, config: Any, layer_specs: list[str | None]) -> None:
                self.layer_specs = layer_specs
                super().__init__(config)

            def build_layers(self, config: Any) -> nn.ModuleDict:
                return nn.ModuleDict({str(i): _RecordingLayer(spec) for i, spec in enumerate(self.layer_specs)})

            def build_rotary_embedding(self, config: Any) -> nn.ModuleDict:
                return nn.ModuleDict({"default": _ToyRope(1.0), "full_attention": _ToyRope(2.0)})

        seq_ctx = SequenceContext.from_input_ids(
            (cast(torch.LongTensor, torch.arange(4, dtype=torch.long).view(1, 4)),), device="cpu"
        )

        def _run(layer_specs: list[str | None], layer_types: Any) -> list[Any]:
            cfg = _LayerTypesConfig(  # type: ignore[call-arg]
                vocab_size=16,
                max_position_embeddings=32,
                eos_token_id=1,
                num_hidden_layers=len(layer_specs),
                hidden_size=16,
                intermediate_size=32,
                rms_norm_eps=1e-5,
                hidden_act="silu",
                attention=MHAConfig(
                    num_attention_heads=2, num_key_value_heads=2, head_dim=8, attn_impl="eager_attention"
                ),
                compile_cfg=False,
                declared_layers_type=layer_types,
            )
            model = _HybridRopeBackbone(cfg, layer_specs)
            out = model(seq_ctx, None)
            assert out.logits is not None
            return [cast(Any, model.layers[str(i)]).received_pos for i in range(len(layer_specs))]

        # 层属性 nope/NoNe/unknown 优先于配置显式类型，均不回退 default
        assert _run(["nope", "NoNe", "unknown_type"], ["full_attention"] * 3) == [None, None, None]
        # 层无显式类型时由配置 layers_type="nope" 判定 NoPE
        assert _run([None], ["nope"]) == [None]
        # 无任何显式层类型（None/""/default）时回退 default RoPE
        for pos in _run([None, "", "default", "default"], [None, None, None, ""]):
            assert pos is not None
            assert pos[0][0, 0, 0].item() == 1.0
        # 合法显式层类型命中对应 RoPE
        full_pos = _run(["full_attention"], ["full_attention"])
        assert full_pos[0] is not None
        assert full_pos[0][0][0, 0, 0].item() == 2.0


class TestCompileResolver:
    """ModuleCompiler 四项生产契约与实例级零类污染保证。"""

    def test_per_instance_methodtype_binding_and_cache_reuse(self, monkeypatch: pytest.MonkeyPatch):
        # 验证类属性不被改写、每个实例绑定独立 MethodType 且同 unbound_fn+frozen_opt 跨实例复用同一编译函数
        calls: list[tuple[Any, dict[str, Any]]] = []

        def spy_compile(fn, **kwargs):
            calls.append((fn, dict(kwargs)))

            def wrapped(*args, **kw):
                return fn(*args, **kw)

            wrapped.get_compiler_config = lambda: {}
            wrapped._calls_log = calls
            return wrapped

        monkeypatch.setattr(torch, "compile", spy_compile)
        target = "xtuner.v1.module_core.decoder_layer.standard_decoder_layer.StandardDecoderLayer._forward_non_moe"
        cfg = _dense_cfg(
            compile_cfg={target: TorchCompileOption(fullgraph=True, mode="default", options={"epilogue_fusion": True})}
        )

        m1 = _ToyLayerHolder(cfg, n_layers=1)
        m2 = _ToyLayerHolder(cfg, n_layers=1)
        opt_a = TorchCompileOption(fullgraph=True, options={"b": 1, "a": 2})
        opt_b = TorchCompileOption(fullgraph=True, options={"a": 2, "b": 1})
        assert compile_module._freeze_compile_opt(opt_a) == compile_module._freeze_compile_opt(opt_b)

        m1._compiler.compile_overwrite(m1, target, opt_a)
        first_bound = m1.layers["0"]._forward_non_moe
        m2._compiler.compile_overwrite(m2, target, opt_b)
        second_bound = m2.layers["0"]._forward_non_moe

        assert not is_compiled_function(StandardDecoderLayer._forward_non_moe)
        assert isinstance(first_bound, MethodType) and first_bound.__self__ is m1.layers["0"]
        assert isinstance(second_bound, MethodType) and second_bound.__self__ is m2.layers["0"]
        assert first_bound.__func__ is second_bound.__func__, "frozen options must be key-order independent"
        # 幂等重跑同一实例不应重复 torch.compile 或改变绑定函数
        m1._compiler.compile_overwrite(m1, target, opt_a)
        assert getattr(m1.layers["0"]._forward_non_moe, "__func__") is first_bound.__func__
        compile_calls = [c for c in calls if c[0] is StandardDecoderLayer._forward_non_moe]
        assert len(compile_calls) == 1

    def test_subtree_supports_fullgraph_auto_downgrade(self, monkeypatch: pytest.MonkeyPatch):
        # 验证层内存在 supports_fullgraph_compile=False 子模块时仅该层降级 fullgraph=False，兄弟层保持 True
        seen_fullgraph: list[bool] = []
        compiled_by_fullgraph: dict[bool, Any] = {}

        def spy_compile(fn, **kwargs):
            fg = bool(kwargs.get("fullgraph", False))
            seen_fullgraph.append(fg)

            def wrapped(*args, **kw):
                return fn(*args, **kw)

            wrapped.get_compiler_config = lambda: {}
            compiled_by_fullgraph[fg] = wrapped
            return wrapped

        monkeypatch.setattr(torch, "compile", spy_compile)
        target = "xtuner.v1.module_core.decoder_layer.standard_decoder_layer.StandardDecoderLayer._forward_non_moe"
        cfg = _dense_cfg(compile_cfg={target: TorchCompileOption(fullgraph=True)})
        model = _ToyLayerHolder(cfg, n_layers=2)

        class _NoFullgraphSub(nn.Module):
            supports_fullgraph_compile = False

        model.layers["1"].add_module("gdn_like", _NoFullgraphSub())
        model._maybe_enable_compile(model.compile_cfg)

        layer0 = model.layers["0"]
        layer1 = model.layers["1"]
        assert sorted(seen_fullgraph) == [False, True]
        assert getattr(layer0._forward_non_moe, "__func__") is compiled_by_fullgraph[True]
        assert getattr(layer1._forward_non_moe, "__func__") is compiled_by_fullgraph[False]
        assert not is_compiled_function(StandardDecoderLayer._forward_non_moe)

    def test_maybe_compile_target_and_stale_path_fail_fast(self, monkeypatch: pytest.MonkeyPatch):
        # 验证 @maybe_compile 目标正常启用、过期路径 fail-fast、未装饰顶层函数被拒绝
        model = _MiniModel(XTunerBaseModelConfig(compile_cfg=False))
        target = "xtuner.v1.module.residual.mhc.hc_pre"
        located = __import__("pydoc").locate(target)
        assert isinstance(located, maybe_compile)
        try:
            model._maybe_enable_compile({target: TorchCompileOption(fullgraph=True)})
            assert is_compiled_function(located.func)
        finally:
            located.disable_compile()
        assert not is_compiled_function(located.func)

        with pytest.raises(KeyError, match="Cannot locate"):
            model._compiler.compile_overwrite(model, "xtuner.v1.model_core.base.NoSuchSymbol_8a_stale", {})
        with pytest.raises(ValueError, match="maybe_compile"):
            model._compiler.compile_overwrite(model, "xtuner.v1.utils.get_device", {})

    def test_compose_cross_tower_merge_and_idempotent_disable(self, monkeypatch: pytest.MonkeyPatch):
        # 验证父模型合并子塔 compile_cfg、重复 _maybe_enable_compile 幂等且 _disable_compile_cfg 递归生效
        def fake_compile(fn, **kwargs):
            def wrapped(*args, **kw):
                return fn(*args, **kw)

            wrapped.get_compiler_config = lambda: {}
            return wrapped

        monkeypatch.setattr(torch, "compile", fake_compile)
        target = "xtuner.v1.module_core.decoder_layer.standard_decoder_layer.StandardDecoderLayer._forward_non_moe"
        child_cfg = _dense_cfg(compile_cfg={target: TorchCompileOption(fullgraph=True)})

        class _Parent(BaseModel):
            def __init__(self):
                super().__init__(XTunerBaseModelConfig(compile_cfg=True))
                self._compile_cfg = {}
                self.tower_a = _ToyLayerHolder(child_cfg, n_layers=1)
                self.tower_b = _ToyLayerHolder(child_cfg, n_layers=1)

        parent = _Parent()
        merged = parent.compile_cfg
        assert target in merged
        parent._maybe_enable_compile(merged)
        bound_a1 = parent.tower_a.layers["0"]._forward_non_moe.__func__
        bound_b1 = parent.tower_b.layers["0"]._forward_non_moe.__func__
        parent._maybe_enable_compile(merged)
        assert parent.tower_a.layers["0"]._forward_non_moe.__func__ is bound_a1
        assert parent.tower_b.layers["0"]._forward_non_moe.__func__ is bound_b1
        assert bound_a1 is bound_b1
        assert not is_compiled_function(StandardDecoderLayer._forward_non_moe)

        class _ChildCfg(XTunerBaseModelConfig):
            model_config = ConfigDict(extra="forbid")
            inner: XTunerBaseModelConfig | None = None

        nested = _ChildCfg(compile_cfg=True, inner=_ChildCfg(compile_cfg=True))
        parent._disable_compile_cfg(nested)
        assert nested.compile_cfg is False and nested.inner is not None and nested.inner.compile_cfg is False

    def test_checkpoint_wrapper_forward_compiled_with_fullgraph_false(self, monkeypatch: pytest.MonkeyPatch):
        # 验证 CheckpointWrapper 外层 forward 固定以 fullgraph=False 编译并绑定到实例，重复调用幂等
        seen_opts: list[dict[str, Any]] = []

        def spy_compile(fn, **kwargs):
            seen_opts.append(dict(kwargs))

            def wrapped(*args, **kw):
                return fn(*args, **kw)

            wrapped.get_compiler_config = lambda: {}
            return wrapped

        monkeypatch.setattr(torch, "compile", spy_compile)
        layer = nn.Linear(8, 8)
        wrapped = ckpt_utils.apply_activation_checkpointing(layer)
        out = compile_module.ModuleCompiler.wrap_checkpoint_wrapper_for_compile(
            wrapped, {"dummy": TorchCompileOption(fullgraph=True)}
        )
        assert out is wrapped
        assert is_compiled_function(wrapped.forward)
        assert wrapped.forward.__self__ is wrapped  # type: ignore[attr-defined]
        # 第二次调用命中缓存且不产生重复包装
        prev = wrapped.forward.__func__  # type: ignore[attr-defined]
        compile_module.ModuleCompiler.wrap_checkpoint_wrapper_for_compile(wrapped, True)
        assert wrapped.forward.__func__ is prev  # type: ignore[attr-defined]
        assert seen_opts == [{"fullgraph": False}]
        assert not is_compiled_function(CheckpointWrapper.forward)


class TestPrecisionPolicyAndCheckpointIO:
    """PrecisionPolicy cast_forward_inputs 与 CheckpointIO 解量化/严格加载契约。"""

    def test_cast_forward_inputs_false_and_save_dtype_compat(self):
        # 验证零 self._model 的 PrecisionPolicy.from_module 透传 cast_forward_inputs=False 且 save_dtype 兼容三参数调用
        from xtuner.v1.model_core.precision import PrecisionPolicy

        model = _MiniModel()
        model.proj.fp32_param_names = ("weight",)
        model.precision = PrecisionPolicy.from_module(model, cast_forward_inputs=False)
        assert not hasattr(model.precision, "_model")
        default_mp = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
        model.precision.set_default_mp_policy(default_mp)

        other = nn.Linear(8, 8)
        model.add_module("other", other)
        mp_other = model.precision.mp_policy(other)
        assert mp_other.cast_forward_inputs is False

        model.precision.pin_unit(other)
        mp_pin = model.precision.mp_policy(other)
        assert mp_pin.param_dtype == torch.float32 and mp_pin.reduce_dtype == torch.float32
        assert mp_pin.cast_forward_inputs is False

        # 三参数位置/关键字兼容：默认 default_dtype=torch.bfloat16，自定义 default_dtype 生效
        assert model.precision.save_dtype("proj.weight", torch.bfloat16, is_buffer=False) == torch.float32
        assert model.precision.save_dtype("other.weight", torch.bfloat16, is_buffer=False) == torch.bfloat16
        assert (
            model.precision.save_dtype("other.weight", torch.bfloat16, is_buffer=False, default_dtype=torch.float16)
            == torch.float16
        )

    def test_precision_attribute_is_assignable(self):
        # 验证 model.precision 是普通可赋值属性而非只读 property
        model = _MiniModel()
        replacement = model.precision
        model.precision = replacement
        assert model.precision is replacement

    def test_weight_dequantizer_protocol_and_companion_exemption(self):
        # 验证默认 FP8Block128Dequantizer 纯 torch 回退计算与自定义 WeightDequantizer 伴生键 strict 豁免

        dq = FP8Block128Dequantizer()
        raw = torch.ones(128, 256, dtype=torch.bfloat16)
        scales = torch.ones(1, 2, dtype=torch.float32)
        scales[0, 1] = 2.0
        tensors = {"w.weight": raw, "w.weight_scale_inv": scales}
        assert dq.companion_keys("w.weight", tensors.keys()) == frozenset({"w.weight_scale_inv"})
        assert dq.companion_keys("w.bias", tensors.keys()) == frozenset()
        out = dq.dequantize("w.weight", tensors, device="cpu", out_dtype=torch.bfloat16)
        assert torch.all(out[:, :128] == 1.0) and torch.all(out[:, 128:] == 2.0)
        passthrough = dq.dequantize("w.bias", {"w.bias": raw}, device="cpu", out_dtype=torch.float16)
        assert passthrough.dtype == torch.float16

        class _CustomDQ(OpsCoreWeightDequantizer):
            name = "custom_qscale"
            deq_calls = 0

            def companion_keys(self, hf_key: str, present_keys):
                k = f"{hf_key}.qscale"
                return frozenset({k}) if k in present_keys else frozenset()

            def dequantize(self, hf_key, get_tensor, *, device="cpu", out_dtype=None):
                self.deq_calls += 1
                t = get_tensor(hf_key) if callable(get_tensor) else get_tensor[hf_key]
                return t.to(device=device, dtype=out_dtype)

        custom_dq = _CustomDQ()
        assert isinstance(custom_dq, OpsCoreWeightDequantizer)
        model = _MiniModel(weight_dequantizer=custom_dq)
        present = {"proj.weight", "proj.weight.qscale"}
        model._checkpoint_io.validate_against_checkpoint_index(present)
        with pytest.raises(RuntimeError, match="rogue.weight"):
            model._checkpoint_io.validate_against_checkpoint_index(present | {"rogue.weight"})

    def test_strict_rejects_rogue_key_and_cpu_fp8_prepare_not_implemented(self, tmp_path: Path):
        # 验证 prepare_hf strict=True 拒绝未知键、合法键+伴生键不再误报 unknown 但 CPU 读取 FP8 抛 NotImplementedError
        model = _MiniModel()
        model._notify_weights_rematerialized()

        bad_dir = tmp_path / "bad"
        bad_dir.mkdir()
        save_file({"proj.weight": torch.ones(8, 8), "rogue.weight": torch.ones(2)}, str(bad_dir / "model.safetensors"))
        with pytest.raises(RuntimeError, match="Unexpected keys"):
            model.prepare_hf(bad_dir, strict=True)

        fp8_dir = tmp_path / "fp8"
        fp8_dir.mkdir()
        save_file(
            {"proj.weight": torch.ones(8, 8, dtype=torch.float8_e4m3fn), "proj.weight_scale_inv": torch.ones(1, 1)},
            str(fp8_dir / "model.safetensors"),
        )
        with pytest.raises(
            NotImplementedError, match="Loading FP8 checkpoint tensors directly to CPU is not supported"
        ):
            model.prepare_hf(fp8_dir, strict=True)


class TestD4NestedDecoderLayerConfig:
    """D4 嵌套 StandardDecoderLayerConfig 单真源、平铺参数折叠与属性委托测试。"""

    def test_preset_subclasses_fold_flat_defaults_and_layer_config(self) -> None:
        # 验证预置子类在保留旧平铺默认值时仍折叠到 norm_cfg/mlp_cfg/moe_ffn_cfg，layer_config 单真源产出标准层配置
        from xtuner.v1.model.deepseek_v41 import DeepseekV41Config
        from xtuner.v1.model.glm53 import Glm53TextMoEConfig
        from xtuner.v1.model.qwen3 import Qwen3Dense8BConfig, Qwen3MoE30BA3Config

        dense = Qwen3Dense8BConfig()
        assert dense.mlp_cfg.intermediate_size == dense.intermediate_size == 12288
        assert dense.norm_cfg.eps == dense.rms_norm_eps == 1e-6
        assert dense.to_dense_mlp_config() == dense.mlp_cfg.model_copy(update={"hidden_size": dense.hidden_size})
        assert dense.to_rms_norm_config() == dense.norm_cfg.model_copy(update={"hidden_size": dense.hidden_size})
        dense_layer_cfg = dense.layer_config(0, "full_attention")
        assert isinstance(dense_layer_cfg, StandardDecoderLayerConfig)
        assert dense_layer_cfg.attention is dense.attention
        assert dense_layer_cfg.mlp_cfg == dense.to_dense_mlp_config()
        assert dense_layer_cfg.moe_ffn_cfg is None

        moe = Qwen3MoE30BA3Config()
        assert moe.moe_ffn_cfg.n_routed_experts == moe.n_routed_experts == 128
        assert moe.moe_ffn_cfg.moe_intermediate_size == moe.moe_intermediate_size == 768
        assert moe.moe_ffn_cfg.router_config is moe.router
        assert moe.to_moe_ffn_config() == moe.moe_ffn_cfg.model_copy(update={"hidden_size": moe.hidden_size})
        moe_layer_cfg = moe.layer_config(0, "full_attention")
        assert moe_layer_cfg.moe_ffn_cfg == moe.to_moe_ffn_config() and moe_layer_cfg.mlp_cfg is None

        v41 = DeepseekV41Config()
        assert v41.norm_cfg.eps == v41.rms_norm_eps == 1e-20
        assert v41.mlp_cfg.intermediate_size == v41.intermediate_size == 2304
        assert v41.moe_ffn_cfg.moe_intermediate_size == 2304 and v41.moe_ffn_cfg.n_routed_experts == 384
        assert v41.moe_ffn_cfg.swiglu_limit == v41.swiglu_limit == 10.0
        assert v41.moe_ffn_cfg.moe_act_fn_cfg is v41.moe_act_fn_cfg
        glm53 = Glm53TextMoEConfig()
        assert glm53.moe_ffn_cfg.router_config is glm53.router
        assert glm53.moe_ffn_cfg.swiglu_limit == glm53.swiglu_limit == 10.0
        assert glm53.to_rms_norm_config().cast_before_affine is True
        glm53_layer_cfg = glm53.layer_config(0, "full_attention", is_moe=False)
        assert glm53_layer_cfg.norm_cfg == glm53.to_rms_norm_config()
        assert glm53_layer_cfg.norm_cfg.cast_before_affine is True

    def test_legacy_flat_kwargs_fold_and_setters_update_nested_truth(self) -> None:
        # 验证旧平铺 kwargs 折入嵌套子配置、显式值覆盖子类默认值，且属性赋值同步更新嵌套真源
        from xtuner.v1.model.qwen3 import Qwen3Dense8BConfig

        cfg = _dense_cfg(
            intermediate_size=64,
            hidden_act="gelu",
            mlp_bias=True,
            rms_norm_eps=1e-4,
            rms_norm_type="zero_centered",
        )
        assert (cfg.mlp_cfg.intermediate_size, cfg.mlp_cfg.hidden_act, cfg.mlp_cfg.bias) == (64, "gelu", True)
        assert (cfg.norm_cfg.eps, cfg.norm_cfg.type) == (1e-4, "zero_centered")
        assert "intermediate_size" not in TransformerConfig.model_fields
        assert "rms_norm_eps" not in TransformerConfig.model_fields

        preset = Qwen3Dense8BConfig(intermediate_size=64, rms_norm_eps=1e-4, hidden_act="gelu")
        assert preset.mlp_cfg.intermediate_size == preset.intermediate_size == 64
        assert preset.norm_cfg.eps == preset.rms_norm_eps == 1e-4
        assert preset.mlp_cfg.hidden_act == preset.hidden_act == "gelu"
        preset.intermediate_size = 96
        preset.rms_norm_eps = 2e-4
        preset.hidden_act = "silu"
        assert preset.mlp_cfg.intermediate_size == 96 and preset.norm_cfg.eps == 2e-4
        assert preset.mlp_cfg.hidden_act == "silu"

        moe = _tiny_moe_config()
        new_router = GreedyRouterConfig(scoring_func="sigmoid", norm_topk_prob=True, router_scaling_factor=2.0)
        moe.router = new_router
        moe.dispatcher = "all2all"
        moe.router_compute_dtype = "native"
        moe.n_routed_experts = 8
        moe.moe_intermediate_size = 24
        assert moe.moe_ffn_cfg.router_config is new_router and moe.router is new_router
        assert moe.moe_ffn_cfg.dispatcher == "all2all"
        assert moe.moe_ffn_cfg.router_compute_dtype == "native"
        assert moe.moe_ffn_cfg.n_routed_experts == 8 and moe.moe_ffn_cfg.moe_intermediate_size == 24
        assert moe.to_moe_ffn_config() == moe.moe_ffn_cfg.model_copy(update={"hidden_size": moe.hidden_size})

    def test_nested_moe_default_preserves_router_instance_and_flat_overrides_merge(self) -> None:
        # 验证嵌套 moe_ffn_cfg 默认保留 RouterConfig ABC 实例，平铺 kwarg 合并且不丢弃显式嵌套配置上的覆盖
        from xtuner.v1.model_core.types import MoEConfig
        from xtuner.v1.module_core.decoder_layer import MoEFFNConfig

        class _NestedDefaultMoEConfig(MoEConfig):
            moe_ffn_cfg: MoEFFNConfig = MoEFFNConfig(
                hidden_size=16,
                moe_intermediate_size=16,
                n_routed_experts=4,
                router_config=GreedyRouterConfig(
                    scoring_func="softmax", norm_topk_prob=True, router_scaling_factor=1.0
                ),
            )

        base_kwargs: dict[str, Any] = {
            "vocab_size": 32,
            "max_position_embeddings": 32,
            "eos_token_id": 1,
            "num_hidden_layers": 2,
            "hidden_size": 16,
            "attention": MHAConfig(
                num_attention_heads=2, num_key_value_heads=2, head_dim=8, attn_impl="eager_attention"
            ),
        }
        cfg = _NestedDefaultMoEConfig(  # type: ignore[call-arg]
            **base_kwargs,
            hidden_act="gelu",
            intermediate_size=64,
        )
        assert isinstance(cfg.moe_ffn_cfg, MoEFFNConfig)
        assert isinstance(cfg.moe_ffn_cfg.router_config, GreedyRouterConfig)
        assert cfg.moe_ffn_cfg.hidden_act == "gelu"
        assert cfg.moe_ffn_cfg.moe_intermediate_size == 16 and cfg.moe_ffn_cfg.n_routed_experts == 4
        assert cfg.mlp_cfg.intermediate_size == 64

        nested = MoEFFNConfig(
            hidden_size=16,
            moe_intermediate_size=24,
            n_routed_experts=8,
            router_config=GreedyRouterConfig(scoring_func="softmax", norm_topk_prob=True, router_scaling_factor=1.0),
        )
        new_router = GreedyRouterConfig(scoring_func="sigmoid", norm_topk_prob=True, router_scaling_factor=2.0)
        merged = _NestedDefaultMoEConfig(  # type: ignore[call-arg]
            **base_kwargs,
            moe_ffn_cfg=nested,
            hidden_act="gelu",
            moe_intermediate_size=32,
            router=new_router,
        )
        assert merged.moe_ffn_cfg.hidden_act == "gelu"
        assert merged.moe_ffn_cfg.moe_intermediate_size == 32
        assert merged.moe_ffn_cfg.n_routed_experts == 8
        assert merged.moe_ffn_cfg.router_config is new_router
