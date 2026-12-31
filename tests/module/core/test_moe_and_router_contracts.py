"""Rank-3 ``module_core`` 边界、注意力输出、MoE 组件、路由/线性/SP 与领域构造器契约测试。

- TestModuleCoreBoundaryContracts
  - test_module_core_zero_forbidden_imports module_core 全文件 AST 零 Rank 4/module/model*/transformers/safetensors 导入
  - test_rope_py_zero_model_imports rope.py 模块顶层与函数体零 xtuner.v1.model* 导入
  - test_package_inits_have_no_module_getattr module_core 与 module 的 __init__.py 无 __getattr__
- TestAttentionOutputContracts
  - test_attention_modules_return_attention_output MHA/MLA/KDA/GatedDeltaNet forward 均返回 AttentionOutput
  - test_standard_decoder_layer_consumes_attention_output StandardDecoderLayer 仅消费 AttentionOutput 并拒绝旧 dict 输出
- TestMoEBlockAndResidualContracts
  - test_moe_block_identity_canonical MoEBlock 与 StandardDecoderLayer 规范 module_core 类对象及 pydoc 路径唯一
  - test_residual_default_compile_targets PlainResidual 与 HyperConnection 的默认编译目标钩子契约
  - test_router_protocol_and_config_contract Router/RouterConfig ABC 同源、具体配置满足基类且 Pydantic 往返不丢类型
- TestF5F6LayerRouterLinearAndSPContracts
  - test_standard_decoder_layer_single_batch_forwards_shared_input_and_route_step_idx 单批转发 MoEInput 字段且 RouterResults 键为 tokens_per_expert
  - test_build_linear_enable_float8_false_returns_plain_linear enable_float8=False 时 build_linear 返回普通线性层
  - test_tile_wise_float8_linear_rejects_non_128_in_features TileWiseFloat8Linear 构造期拒绝非 128 对齐 in_features
  - test_from_broadcast_dict_refreshes_sp_rank 广播反序列化按本地 SP mesh 刷新 _sp_rank
- TestCoreDomainConfigBuilds
  - test_dense_mlp_config_build_contract DenseMLPConfig 严格字段、默认值、float8 build 参数与固定子模块名
  - test_rms_norm_config_build_contract RMSNormConfig 字段校验、默认值及 zero_centered/default build 参数落位
  - test_moe_ffn_requires_explicit_config_without_legacy_aliases MoEFFN.__init__ 仅接受显式 MoEFFNConfig，移除 cfg= 与 **overrides 旧入口
  - test_mha_mla_cohesive_config_constructors MHA/MLA 构造器首参为 config，静态超参直接取自配置对象
- TestDeviceContextAndCPUModuleContracts
  - test_meta_modules_device_invariants 直接模块 meta 全量 is_meta 且 FoPE 各张量形状与 CPU 构建一致
  - test_meta_modules_subprocess_keeps_cuda_uninitialized 新子进程 GPU 可见下构建 Rank-3/4 模块 meta 不初始化 CUDA
  - test_cpu_router_histc_int64_dtype_and_sentinel CPU 路由 histc 返回 int64 且与 CUDA 一致忽略 -1 哨兵
"""

from __future__ import annotations

import ast
import inspect
import os
import pydoc
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest
import torch
from torch import nn

import xtuner.v1.module as legacy_module
import xtuner.v1.module.decoder_layer as decoder_layer_pkg
from xtuner.v1.data_proto import SequenceContext
from xtuner.v1.float8.config import Float8Config, ScalingGranularity
from xtuner.v1.float8.float8_linear_tile_wise import TileWiseFloat8Linear
from xtuner.v1.module.attention import AttentionOutput
from xtuner.v1.module.attention.gated_deltanet import GatedDeltaNet
from xtuner.v1.module.attention.kda import KimiDeltaAttention
from xtuner.v1.module.attention.mha import MHAConfig, MultiHeadAttention
from xtuner.v1.module.decoder_layer import (
    DenseMLPConfig,
    DispatchTicket,
    MoEFFN,
    MoEFFNConfig,
    MoEInput,
    PlainResidual,
    ResidualConnector,
    Router,
    RouterConfig,
    RouterResults,
    StandardDecoderLayer,
)
from xtuner.v1.module.linear import build_linear
from xtuner.v1.module.residual import HyperConnection, MHCConfig, SinglePassHC
from xtuner.v1.module.residual.mhc import hc_pre
from xtuner.v1.module.rms_norm import RMSNorm
from xtuner.v1.module.rope import RopeParametersConfig
from xtuner.v1.module.rope.rope import FourierEmbedding, RotaryEmbedding
from xtuner.v1.module.router import GreedyRouterConfig, NoAuxRouterConfig
from xtuner.v1.module.router.greedy import GreedyRouter
from xtuner.v1.module.router.noaux_router import NoAuxRouter
from xtuner.v1.ops.base import OpBackendConfig


ROOT = Path(__file__).resolve().parents[3]


def _resolve_imported_modules(path: Path, tree: ast.AST) -> list[str]:
    """Resolve every absolute/relative import target (including function-body
    imports) to dotted names."""
    rel = path.relative_to(ROOT).with_suffix("").parts
    pkg_parts = list(rel[:-1] if rel[-1] != "__init__" else rel[:-1])
    targets: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            targets.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            base = pkg_parts[: len(pkg_parts) - (node.level - 1)] if node.level > 0 else []
            mod_parts = node.module.split(".") if node.module else []
            base_str = ".".join(base + mod_parts)
            for alias in node.names:
                targets.append(f"{base_str}.{alias.name}" if base_str else alias.name)
    return targets


class TestModuleCoreBoundaryContracts:
    """Rank-3 module 核心原语与 F6 rope.py 静态依赖边界测试。"""

    def test_module_core_zero_forbidden_imports(self) -> None:
        # 验证 Rank-3 module 目录与 rope/protocol.py（含函数体）零 Rank-4 module、model*、transformers、safetensors 导入
        rank3_dirs = ("linear", "grouped_linear", "rms_norm", "head", "dispatcher", "decoder_layer")
        rank4_dirs = frozenset({"attention", "router", "residual", "mtp", "rope"})
        rank3_files = [
            *(p for sub in rank3_dirs for p in sorted((ROOT / "xtuner/v1/module" / sub).rglob("*.py"))),
            ROOT / "xtuner/v1/module/rope/protocol.py",
        ]
        forbidden: list[str] = []
        for path in rank3_files:
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for target in _resolve_imported_modules(path, tree):
                segs = target.split(".")
                if segs[0] in ("transformers", "safetensors"):
                    forbidden.append(f"{path.name}: {target}")
                elif segs[:2] == ["xtuner", "v1"] and len(segs) >= 3:
                    if segs[2].startswith("model"):
                        forbidden.append(f"{path.name}: {target}")
                    elif segs[2] == "module":
                        if len(segs) == 3:
                            forbidden.append(f"{path.name}: {target}")
                        elif segs[3] in rank4_dirs and not (
                            len(segs) >= 5 and segs[3] == "rope" and segs[4] == "protocol"
                        ):
                            forbidden.append(f"{path.name}: {target}")
        assert forbidden == []

    def test_rope_py_zero_model_imports(self) -> None:
        # 验证 rope.py 模块顶层与函数体内均无任何 xtuner.v1.model* 反向导入
        rope_path = ROOT / "xtuner/v1/module/rope/rope.py"
        tree = ast.parse(rope_path.read_text(encoding="utf-8"), filename=str(rope_path))
        bad = [
            t
            for t in _resolve_imported_modules(rope_path, tree)
            if t.split(".")[:2] == ["xtuner", "v1"] and len(t.split(".")) >= 3 and t.split(".")[2].startswith("model")
        ]
        assert bad == []

    def test_package_inits_have_no_module_getattr(self) -> None:
        # 验证 module 与 decoder_layer 入口均为纯静态导出（无 __getattr__），且 deepseek_v41 未进入 decoder_layer
        assert "__getattr__" not in decoder_layer_pkg.__dict__
        assert "__getattr__" not in legacy_module.__dict__
        assert not (ROOT / "xtuner/v1/module/decoder_layer/deepseek_v41").exists()


class _FixedAttn(nn.Module):
    """最小测试注意力：按构造参数返回 AttentionOutput 或旧式 dict。"""

    def __init__(self, as_namedtuple: bool) -> None:
        super().__init__()
        self.as_namedtuple = as_namedtuple
        self.linear = nn.Linear(16, 16, bias=False)

    def forward(self, x: torch.Tensor, **kwargs: Any):
        proj = self.linear(x)
        extra = {"tag": "extra-token"}
        if self.as_namedtuple:
            return AttentionOutput(projected_output=proj, raw_output=proj, layer_extra=extra)
        return {"projected_output": proj, "layer_extra": extra}


class TestAttentionOutputContracts:
    """AttentionOutput(NamedTuple) 在四种注意力与 StandardDecoderLayer 的公开契约测试。"""

    def test_attention_modules_return_attention_output(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # 验证 MHA/MLA/KDA/GatedDeltaNet 在真实 forward 代码路径下均返回 AttentionOutput（仅替换 GPU 内核边界）
        import importlib

        import xtuner.v1.module.attention.kda as kda_mod
        import xtuner.v1.module.attention.mla as mla_mod
        from xtuner.v1.module.attention.mha import MHAConfig
        from xtuner.v1.module.attention.mla import MLAConfig

        with pytest.raises(ModuleNotFoundError):
            importlib.import_module("xtuner.v1.module.attention.attn_outputs")
        assert not hasattr(legacy_module, "AttnOutputs") and AttentionOutput.__name__ == "AttentionOutput"
        seq_ctx = SequenceContext.from_input_ids(
            (cast(torch.LongTensor, torch.ones(1, 8, dtype=torch.long)),), device="cpu"
        )
        x = torch.randn(1, 8, 32)

        mha = MHAConfig(num_attention_heads=4, num_key_value_heads=4, head_dim=8, attn_impl="torch").build(
            hidden_size=32
        )
        mha_out = mha(x, None, seq_ctx)
        assert isinstance(mha_out, AttentionOutput) and mha_out.projected_output.shape == (1, 8, 32)

        # MLA 仅替换外部 flash_attn_varlen_func 内核边界
        monkeypatch.setattr(
            mla_mod,
            "flash_attn_varlen_func",
            lambda q, k, v, **kw: (q, torch.ones(q.shape[1], q.shape[0])),
        )
        mla = MLAConfig(
            num_attention_heads=4,
            kv_lora_rank=16,
            q_lora_rank=None,
            qk_rope_head_dim=4,
            qk_nope_head_dim=12,
            v_head_dim=12,
            head_dim=16,
        ).build(hidden_size=32, op_cfg=OpBackendConfig(attn="torch"))
        mla_out = mla(x, (torch.randn(1, 8, 4), torch.randn(1, 8, 4)), seq_ctx)
        assert isinstance(mla_out, AttentionOutput) and mla_out.softmax_lse is not None

        # KDA 仅替换外部 Triton gate/chunk/norm 内核边界（卷积走 CPU TorchCausalConv1dOp 真实路径）
        monkeypatch.setattr(kda_mod, "chunk_kda", lambda **kw: (kw["q"], None))
        monkeypatch.setattr(kda_mod, "fused_kda_gate", lambda g, a_log, **kw: g)
        monkeypatch.setattr(
            "xtuner.v1.ops.gated_deltanet._rms_norm_gated.rms_norm_gated",
            lambda x, g, w, b, act, **kw: x * torch.sigmoid(g),
        )
        kda_out = KimiDeltaAttention(
            hidden_size=32,
            num_heads=4,
            head_dim=8,
            op_cfg=OpBackendConfig(causal_conv1d="torch"),
        )(x, seq_ctx)
        assert isinstance(kda_out, AttentionOutput) and kda_out.raw_output is not None and kda_out.softmax_lse is None

        # GatedDeltaNet 仅替换外部门控 delta 内核边界（卷积走 CPU TorchCausalConv1dOp 真实路径）
        gdn = GatedDeltaNet(
            hidden_size=32,
            num_value_heads=4,
            num_key_heads=4,
            key_head_dim=8,
            value_head_dim=8,
            conv_kernel_dim=4,
            hidden_act="silu",
            rms_norm_eps=1e-6,
            op_cfg=OpBackendConfig(causal_conv1d="torch"),
        )
        monkeypatch.setattr(gdn, "causal_conv1d_fn", lambda x, **kw: x)
        monkeypatch.setattr(gdn, "chunk_gated_delta_rule", lambda q, k, v, **kw: (v, None))
        gdn_out = gdn(x, seq_ctx, (torch.randn(1, 8, 8), torch.randn(1, 8, 8)))
        assert isinstance(gdn_out, AttentionOutput) and gdn_out.raw_output is None

    def test_standard_decoder_layer_consumes_attention_output(self) -> None:
        # 验证 StandardDecoderLayer 仅消费单一 AttentionOutput 契约（含 layer_extra），旧 dict 输出直接 fail-fast
        seq_ctx = SequenceContext.from_input_ids(
            (cast(torch.LongTensor, torch.ones(1, 6, dtype=torch.long)),), device="cpu"
        )
        layer = StandardDecoderLayer(
            layer_idx=0,
            attention=_FixedAttn(as_namedtuple=True),
            mlp=DenseMLPConfig(hidden_size=16, intermediate_size=32, hidden_act="silu").build(),
        )
        out = layer(torch.randn(1, 6, 16), seq_ctx=seq_ctx)
        assert torch.isfinite(out.hidden_states).all()
        assert out.next_carry == {"tag": "extra-token"} and out.router_results is None

        legacy_layer = StandardDecoderLayer(
            layer_idx=0,
            attention=_FixedAttn(as_namedtuple=False),
            mlp=DenseMLPConfig(hidden_size=16, intermediate_size=32, hidden_act="silu").build(),
        )
        with pytest.raises(AttributeError):
            legacy_layer(torch.randn(1, 6, 16), seq_ctx=seq_ctx)


class TestMoEBlockAndResidualContracts:
    """MoEBlock 兼容同一性、Router 与 residual 编译目标契约测试。"""

    def test_moe_block_identity_canonical(self) -> None:
        # 验证 MoEBlock/StandardDecoderLayer 类对象在规范 Rank-3 module 路径唯一且 pydoc.locate 命中同一方法
        from xtuner.v1.module.grouped_linear import MoEBlock
        from xtuner.v1.module.grouped_linear import moe_block as moe_block_mod
        from xtuner.v1.module.grouped_linear.moe_block import MoEBlock as DirectMoEBlock

        assert MoEBlock is DirectMoEBlock is moe_block_mod.MoEBlock
        assert (
            pydoc.locate(f"{StandardDecoderLayer.__module__}.{StandardDecoderLayer.__qualname__}._forward_non_moe")
            is StandardDecoderLayer._forward_non_moe
        )
        assert pydoc.locate(f"{MoEBlock.__module__}.{MoEBlock.__qualname__}.forward") is MoEBlock.forward
        assert not hasattr(decoder_layer_pkg, "HyperConnection")
        assert not hasattr(decoder_layer_pkg, "SinglePassHC")

    def test_residual_default_compile_targets(self) -> None:
        # 验证 PlainResidual 默认空编译目标，HyperConnection/SinglePassHC 声明可解析的 mHC 编译目标
        plain: ResidualConnector = PlainResidual()
        assert plain.default_compile_targets() == {}
        hyper_targets = HyperConnection(16, mhc_cfg=MHCConfig(hc_mult=4)).default_compile_targets()

        assert hc_pre in hyper_targets
        for target in list(hyper_targets) + list(SinglePassHC(16).default_compile_targets()):
            fn = getattr(target, "origin_func", target)
            assert callable(target) and pydoc.locate(f"{fn.__module__}.{fn.__qualname__}") is not None

    def test_router_protocol_and_config_contract(self) -> None:
        # 验证 Router/RouterConfig 规范 module_core 来源可用，已删除旧 router.protocol shim 与过渡 Protocol 别名，具体配置继承 ABC 且默认 router 满足 Router
        import importlib

        with pytest.raises(ModuleNotFoundError):
            importlib.import_module("xtuner.v1.module.router.protocol")
        assert not hasattr(decoder_layer_pkg, "RouterProtocol")
        assert not hasattr(decoder_layer_pkg, "RouterConfigProtocol")
        assert decoder_layer_pkg.RouterResults is RouterResults
        greedy = GreedyRouterConfig(scoring_func="softmax", router_scaling_factor=1.0, norm_topk_prob=True)
        noaux = NoAuxRouterConfig(
            scoring_func="sigmoid",
            router_scaling_factor=1.0,
            norm_topk_prob=True,
            n_group=1,
            topk_group=1,
        )
        assert isinstance(greedy, RouterConfig) and isinstance(noaux, RouterConfig)
        assert isinstance(greedy.build(4, 1), Router) and isinstance(noaux.build(4, 1), Router)
        base_cfg = MoEFFNConfig(
            hidden_size=16,
            moe_intermediate_size=16,
            n_routed_experts=4,
            num_experts_per_tok=1,
            hidden_factor=2.0,
            router_config=greedy,
        )
        mlp = MoEFFN(base_cfg)
        assert isinstance(mlp.gate.router, Router)
        default_mlp = MoEFFNConfig(
            hidden_size=16,
            moe_intermediate_size=16,
            n_routed_experts=4,
            num_experts_per_tok=1,
        ).build()
        assert isinstance(default_mlp.gate.router, Router)


class TestF5F6LayerRouterLinearAndSPContracts:
    """F5 单批 MoEInput 转发、RouterResults 键名与 F6 线性/SP 广播契约测试。"""

    def test_standard_decoder_layer_single_batch_forwards_shared_input_and_route_step_idx(self) -> None:
        # 验证单批 StandardDecoderLayer 向 MoEFFN 透传 shared_input/route_step_idx，且 RouterResults 使用 tokens_per_expert 键
        hidden, seq_len = 16, 4
        cfg = MoEFFNConfig(
            hidden_size=hidden,
            moe_intermediate_size=16,
            n_routed_experts=4,
            num_experts_per_tok=2,
        )
        torch.manual_seed(0)
        recorded: dict[str, Any] = {}

        class _RecordingMoEFFN(MoEFFN):
            def pre_dispatch(
                self,
                ffn_input: torch.Tensor,
                seq_ctx: SequenceContext | None = None,
                *,
                shared_input: torch.Tensor | None = None,
                route_step_idx: int | None = None,
                async_op: bool = True,
                **router_kwargs: Any,
            ) -> DispatchTicket:
                recorded["shared_input"] = shared_input
                recorded["route_step_idx"] = route_step_idx
                return super().pre_dispatch(
                    ffn_input,
                    seq_ctx,
                    shared_input=shared_input,
                    route_step_idx=route_step_idx,
                    async_op=async_op,
                    **router_kwargs,
                )

        mlp = _RecordingMoEFFN(
            config=cfg,
            layer_idx=0,
            op_cfg=OpBackendConfig(group_gemm="torch", moe_permute="torch"),
        )
        shared_sentinel = torch.randn(1, seq_len, hidden)

        class _InjectStepLayer(StandardDecoderLayer):
            def _before_mlp(
                self,
                hidden_states: torch.Tensor,
                *,
                seq_ctx: SequenceContext,
                pos_emb: Any = None,
                static_meta: Any = None,
                carry: Any = None,
            ) -> tuple[torch.Tensor | MoEInput, Any, Any, torch.Tensor | None]:
                moe_in, state, next_carry, tap = super()._before_mlp(
                    hidden_states, seq_ctx=seq_ctx, pos_emb=pos_emb, static_meta=static_meta, carry=carry
                )
                assert isinstance(moe_in, torch.Tensor)
                return (
                    MoEInput(moe_in, shared_input=shared_sentinel, route_step_idx=2),
                    state,
                    next_carry,
                    tap,
                )

        layer = _InjectStepLayer(layer_idx=0, attention=_FixedAttn(as_namedtuple=True), mlp=mlp)
        seq_ctx = SequenceContext.from_input_ids(
            (cast(torch.LongTensor, torch.arange(seq_len).view(1, seq_len)),), device="cpu"
        )
        out = layer(torch.randn(1, seq_len, hidden), seq_ctx=seq_ctx)
        assert out.router_results is not None
        router_results = cast(dict[str, Any], out.router_results)
        assert recorded["shared_input"] is shared_sentinel
        assert recorded["route_step_idx"] == 2
        assert set(router_results) == {
            "logits",
            "router_weights",
            "topk_weights",
            "topk_ids",
            "tokens_per_expert",
        }
        assert set(RouterResults.__annotations__) == {
            "logits",
            "router_weights",
            "topk_weights",
            "topk_ids",
            "tokens_per_expert",
        }
        for router_cfg in (
            GreedyRouterConfig(scoring_func="softmax", router_scaling_factor=1.0, norm_topk_prob=True),
            NoAuxRouterConfig(
                scoring_func="sigmoid", router_scaling_factor=1.0, norm_topk_prob=True, n_group=1, topk_group=1
            ),
        ):
            router = router_cfg.build(n_routed_experts=4, num_experts_per_tok=2)
            correction_bias = next(router.buffers(), None)
            router_device = (
                correction_bias.device if isinstance(correction_bias, torch.Tensor) else torch.device("cpu")
            )
            results = cast(
                dict[str, Any],
                router(torch.randn(seq_len, 4, device=router_device)),
            )
            assert results["tokens_per_expert"].shape == (4,)
            assert set(results) == {
                "logits",
                "router_weights",
                "topk_weights",
                "topk_ids",
                "tokens_per_expert",
            }

    def test_build_linear_enable_float8_false_returns_plain_linear(self) -> None:
        # 验证 Float8Config.enable_float8=False 时即使配置了 gemm 粒度也返回普通线性层而非 TileWise FP8 层
        class _DisabledFloat8Config(Float8Config):
            @property
            def enable_float8(self) -> bool:
                return False

        cfg = _DisabledFloat8Config(scaling_granularity_gemm=ScalingGranularity.TILEWISE)
        assert not cfg.enable_float8
        layer = build_linear(96, 32, float8_cfg=cfg)
        assert isinstance(layer, nn.Linear) and not isinstance(layer, TileWiseFloat8Linear)
        assert layer.weight.shape == (32, 96)

    def test_tile_wise_float8_linear_rejects_non_128_in_features(self) -> None:
        # 验证 TileWiseFloat8Linear 构造期直接拒绝非 128 对齐 in_features，128 对齐可正常构建
        with pytest.raises(ValueError, match=r"in_features % 128 == 0, got 96"):
            TileWiseFloat8Linear(96, 32)
        layer = TileWiseFloat8Linear(128, 32, bias=False)
        assert layer.in_features == 128

    def test_from_broadcast_dict_refreshes_sp_rank(self) -> None:
        # 验证 from_broadcast_dict 依据本地 SP mesh 重算 _sp_rank，不继承广播源 rank 0
        class _FakeSpMesh:
            def __init__(self, rank: int) -> None:
                self._rank = rank

            def get_local_rank(self) -> int:
                return self._rank

        ctx = SequenceContext.from_input_ids((cast(torch.LongTensor, torch.arange(6).view(1, 6)),), device="cpu")
        fields = dict(vars(ctx))
        assert fields["_sp_rank"] == 0
        rebuilt = SequenceContext.from_broadcast_dict(fields, sequence_parallel_mesh=cast(Any, _FakeSpMesh(1)))
        assert rebuilt.sp_rank == 1
        assert fields["_sp_rank"] == 0
        stale_fields = {**fields, "_sp_rank": 3}
        plain = SequenceContext.from_broadcast_dict(stale_fields, sequence_parallel_mesh=None)
        assert plain.sp_rank == 0
        assert stale_fields["_sp_rank"] == 3


class TestCoreDomainConfigBuilds:
    """D3 核心领域 ``XXX = XXXConfig.build(...)`` 与紧化构造器契约测试。"""

    def test_dense_mlp_config_build_contract(self) -> None:
        # 验证 DenseMLPConfig 严格字段、默认值、float8 build 参数与固定子模块名
        from pydantic import ValidationError

        from xtuner.v1.module.decoder_layer.dense_mlp import DenseMLP, DenseMLPConfig

        cfg = DenseMLPConfig(hidden_size=128, intermediate_size=128)
        assert cfg.bias is False and cfg.is_gated is True and cfg.hidden_act == "silu" and cfg.swiglu_limit is None
        with pytest.raises(ValidationError):
            DenseMLPConfig(hidden_size=128, intermediate_size=128, mlp_bias=True)  # type: ignore[call-arg]
        sig = inspect.signature(DenseMLP.__init__)
        assert list(sig.parameters)[:3] == ["self", "config", "float8_cfg"]
        assert "bias" not in sig.parameters and "mlp_bias" not in sig.parameters
        with pytest.raises(TypeError):
            DenseMLP(hidden_size=16, intermediate_size=32, hidden_act="silu")  # type: ignore[call-arg]

        mlp = cfg.build(float8_cfg=Float8Config(scaling_granularity_gemm=ScalingGranularity.TILEWISE))
        assert isinstance(mlp, DenseMLP)
        assert set(mlp.state_dict()) == {"gate_proj.weight", "up_proj.weight", "down_proj.weight"}
        assert isinstance(mlp.gate_proj, TileWiseFloat8Linear)
        plain = DenseMLPConfig(hidden_size=16, intermediate_size=32, bias=True).build()
        assert set(plain.state_dict()) == {
            "gate_proj.weight",
            "gate_proj.bias",
            "up_proj.weight",
            "up_proj.bias",
            "down_proj.weight",
            "down_proj.bias",
        }

    def test_rms_norm_config_build_contract(self) -> None:
        # 验证 RMSNormConfig 字段校验、默认值及 zero_centered/default build 参数落位
        from pydantic import ValidationError

        from xtuner.v1.module.rms_norm.rms_norm import RMSNormConfig

        cfg = RMSNormConfig(hidden_size=16)
        assert (cfg.eps, cfg.type, cfg.op_backend) == (1e-6, "default", "auto")
        with pytest.raises(ValidationError):
            RMSNormConfig(hidden_size=16, unknown=True)  # type: ignore[call-arg]
        norm = cfg.build()
        assert isinstance(norm, RMSNorm) and norm.variance_epsilon == 1e-6 and not norm.zero_centered
        torch.testing.assert_close(norm.weight, torch.ones(16))
        zc = RMSNormConfig(hidden_size=8, eps=1e-5, type="zero_centered").build()
        assert zc.zero_centered and zc.variance_epsilon == 1e-5
        torch.testing.assert_close(zc.weight, torch.zeros(8))

    def test_moe_ffn_requires_explicit_config_without_legacy_aliases(self) -> None:
        # 验证 MoEFFN.__init__ 仅接受显式 MoEFFNConfig，移除 cfg= 与 **overrides 旧入口
        from pydantic import ValidationError

        sig = inspect.signature(MoEFFN.__init__)
        assert "cfg" not in sig.parameters
        assert not any(p.kind is inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
        with pytest.raises(ValidationError):
            MoEFFNConfig(hidden_size=16, moe_intermediate_size=16, n_routed_experts=4, unknown=1)  # type: ignore[call-arg]
        cfg = MoEFFNConfig(
            hidden_size=16,
            moe_intermediate_size=16,
            n_routed_experts=4,
            num_experts_per_tok=2,
            hidden_factor=2.0,
            router_config=GreedyRouterConfig(scoring_func="softmax", router_scaling_factor=1.0, norm_topk_prob=True),
        )
        mlp = cfg.build(layer_idx=0)
        assert isinstance(mlp, MoEFFN) and mlp.hidden_factor == 2.0
        with pytest.raises(TypeError):
            MoEFFN(config=cfg, hidden_factor=3.0)  # type: ignore[call-arg]

    def test_mha_mla_cohesive_config_constructors(self) -> None:
        # 验证 MHA/MLA 构造器首参为 config，静态超参直接取自配置对象
        from xtuner.v1.module.attention.mla import MLAConfig, MultiLatentAttention

        for cls in (MultiHeadAttention, MultiLatentAttention):
            params = list(inspect.signature(cls.__init__).parameters)
            assert params[1] == "config"
            assert "num_attention_heads" not in params and "head_dim" not in params

        mha_cfg = MHAConfig(
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            qk_norm=True,
            with_sink=True,
            with_gate=True,
            v_head_dim=4,
            attn_impl="torch",
            sliding_window=16,
        )
        mha = mha_cfg.build(hidden_size=32, layer_type="sliding_attention", layer_idx=3)
        assert isinstance(mha, MultiHeadAttention)
        assert mha.num_attention_heads == 4 and mha.num_key_value_heads == 2 and mha.head_dim == 8
        assert mha.v_head_dim == 4 and mha.q_proj.out_features == 4 * (8 + 4)
        assert mha.q_norm.weight.shape == (8,) and mha.window_size == (16, 16) and mha.layer_idx == 3

        mla_cfg = MLAConfig(
            num_attention_heads=4,
            head_dim=16,
            kv_lora_rank=16,
            q_lora_rank=8,
            qk_rope_head_dim=4,
            qk_nope_head_dim=12,
            v_head_dim=12,
            sliding_window=24,
            rms_norm_eps=1e-5,
        )
        mla = mla_cfg.build(hidden_size=32, layer_type="sliding_attention", layer_idx=2)
        assert isinstance(mla, MultiLatentAttention)
        assert mla.num_attention_heads == 4 and mla.kv_lora_rank == 16 and mla.q_head_dim == 16
        assert mla.q_a_layernorm.variance_epsilon == 1e-5
        assert mla.window_size == (24, 24) and mla.layer_idx == 2


def _tiny_rope_cfg(fope: bool = False, fope_sep_head: bool = False) -> SimpleNamespace:
    rope_cfg = (
        RopeParametersConfig(rope_type="default", num_inv_freq=2, fope_sep_head=fope_sep_head, fope_init_factor=1.0)
        if fope
        else RopeParametersConfig(rope_type="default")
    )
    return SimpleNamespace(
        max_position_embeddings=64,
        hidden_size=32,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        rope_parameters_cfg=rope_cfg,
        rope_scaling_cfg=None,
    )


class TestDeviceContextAndCPUModuleContracts:
    """F1 Rank-3/4 模块设备上下文初始化、Meta 形状对齐与无补丁 CPU histc 公开行为测试。"""

    def test_meta_modules_device_invariants(self) -> None:
        # 验证 NoAuxRouter/RotaryEmbedding/FourierEmbedding 直接 meta 构造全部张量 meta 且形状与 CPU 构建严格一致
        with torch.device("meta"):
            fourier_sep = FourierEmbedding(_tiny_rope_cfg(fope=True, fope_sep_head=True), device=None)
            meta_modules = [
                NoAuxRouter(
                    n_routed_experts=4,
                    num_experts_per_tok=2,
                    router_scaling_factor=1.0,
                    scoring_func="sigmoid",
                    n_group=1,
                    topk_group=1,
                ),
                RotaryEmbedding(_tiny_rope_cfg(), device=None),
                fourier_sep,
                FourierEmbedding(_tiny_rope_cfg(fope=True, fope_sep_head=False), device=None),
            ]
        with torch.device("cpu"):
            cpu_modules = [
                NoAuxRouter(
                    n_routed_experts=4,
                    num_experts_per_tok=2,
                    router_scaling_factor=1.0,
                    scoring_func="sigmoid",
                    n_group=1,
                    topk_group=1,
                ),
                RotaryEmbedding(_tiny_rope_cfg(), device=None),
                FourierEmbedding(_tiny_rope_cfg(fope=True, fope_sep_head=True), device=None),
                FourierEmbedding(_tiny_rope_cfg(fope=True, fope_sep_head=False), device=None),
            ]

        for meta_mod, cpu_mod in zip(meta_modules, cpu_modules, strict=True):
            assert [t.shape for t in meta_mod.buffers()] == [t.shape for t in cpu_mod.buffers()]
            assert all(t.is_meta for t in (*meta_mod.parameters(), *meta_mod.buffers()))
            assert all(t.device.type == "cpu" for t in (*cpu_mod.parameters(), *cpu_mod.buffers()))
        # num_inv_freq=2 时 meta inv_freq 也精确切到 2，sin_coef/cos_coef 宽度对齐
        assert fourier_sep.inv_freq.shape[-1] == 2

    def test_meta_modules_subprocess_keeps_cuda_uninitialized(self) -> None:
        # 验证全新子进程（继承 CUDA_VISIBLE_DEVICES 不清卡）下纯模块 meta 构建不初始化 CUDA
        script = r"""
from types import SimpleNamespace
import torch
from xtuner.v1.module.rope import RopeParametersConfig
from xtuner.v1.module.rope.rope import FourierEmbedding, RotaryEmbedding
from xtuner.v1.module.router.noaux_router import NoAuxRouter

assert not torch.cuda.is_initialized()
with torch.device("meta"):
    router = NoAuxRouter(
        n_routed_experts=4, num_experts_per_tok=2, router_scaling_factor=1.0,
        scoring_func="sigmoid", n_group=1, topk_group=1,
    )
    base_rope = RopeParametersConfig(rope_type="default")
    fope_rope = RopeParametersConfig(rope_type="default", num_inv_freq=2, fope_sep_head=True, fope_init_factor=1.0)
    r_cfg = SimpleNamespace(max_position_embeddings=64, hidden_size=32, num_attention_heads=4,
                            num_key_value_heads=2, head_dim=8, rope_parameters_cfg=base_rope, rope_scaling_cfg=None)
    f_cfg = SimpleNamespace(max_position_embeddings=64, hidden_size=32, num_attention_heads=4,
                            num_key_value_heads=2, head_dim=8, rope_parameters_cfg=fope_rope, rope_scaling_cfg=None)
    modules = [router, RotaryEmbedding(r_cfg), FourierEmbedding(f_cfg)]
    assert all(t.is_meta for m in modules for t in (*m.parameters(), *m.buffers()))
    assert modules[2].inv_freq.shape[-1] == 2

assert not torch.cuda.is_initialized()
print("META_CUDA_OK")
"""
        env = dict(os.environ, PYTHONPATH=str(ROOT))
        proc = subprocess.run(
            [sys.executable, "-c", script],
            cwd=str(ROOT),
            env=env,
            capture_output=True,
            text=True,
            timeout=120,
        )
        assert proc.returncode == 0, f"meta subprocess failed:\n{proc.stdout}\n{proc.stderr}"
        assert "META_CUDA_OK" in proc.stdout

    def test_cpu_router_histc_int64_dtype_and_sentinel(self) -> None:
        # 验证 GreedyRouter 与 NaiveDispatcher 在 CPU 上的 tokens_per_expert 为 int64 且 histc 忽略 -1 哨兵与 CUDA 一致
        greedy = GreedyRouter(n_routed_experts=4, num_experts_per_tok=2, scoring_func="softmax")
        res = greedy(
            torch.randn(3, 4),
            rollout_routed_experts=torch.tensor([[0, 1], [1, 2], [3, 0]]),
        )
        assert res["tokens_per_expert"].dtype == torch.int64
        torch.testing.assert_close(res["tokens_per_expert"], torch.tensor([2, 2, 1, 1]))

        from xtuner.v1.module.dispatcher.base import NaiveDispatcher

        dispatcher = NaiveDispatcher(n_routed_experts=4, moe_permute_backend="torch", device="cpu")
        topk_ids = torch.tensor([[0, 1], [-1, 2], [3, -1]])
        topk_w = torch.full((3, 2), 0.5)
        pre = dispatcher.dispatch_preprocess(hidden_states=torch.randn(3, 8), topk_ids=topk_ids, topk_weights=topk_w)
        disp = dispatcher.dispatch(pre_dispatched=pre, topk_weights=topk_w)
        post = dispatcher.dispatch_postprocess(pre_dispatched=pre, dispatched=disp)
        assert post["tokens_per_expert"].dtype == torch.int64
        torch.testing.assert_close(post["tokens_per_expert"], torch.tensor([1, 1, 1, 1]))

        noaux = NoAuxRouter(
            n_routed_experts=4,
            num_experts_per_tok=2,
            router_scaling_factor=1.0,
            scoring_func="sigmoid",
            n_group=1,
            topk_group=1,
        )
        assert noaux.e_score_correction_bias.device.type == "cpu"
        assert torch.count_nonzero(noaux.e_score_correction_bias) == 0
