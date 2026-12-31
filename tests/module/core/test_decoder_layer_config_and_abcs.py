"""Rank-3 module_core ABCs、StandardDecoderLayerConfig、RMSNorm F1.3 与 Dispatcher
F7.3 公开行为测试。

- TestRank3ABCContracts  Rank-3 配置与模块 ABC 基类契约测试。
    - test_config_abcs_reject_abstract_and_roundtrip_concrete  Attention/SelfAttention/Router/Residual/RoPE/DraftHead 配置 ABC 拒绝直接实例化且具体子类可 Pydantic 序列化往返
    - test_module_abcs_reject_abstract_and_support_concrete  Router/BaseRotaryEmbedding/DraftHead 模块 ABC 拒绝直接实例化，具体子类可用且 Router 默认钩子为空操作
    - test_default_rope_config_is_concrete_rank3_contract  DefaultRoPEConfig 与 DefaultRotaryEmbedding 为可实例化具体类
- TestDefaultRoPEContract  纯 PyTorch Rank-3 默认 RoPE 契约测试。
    - test_default_rope_build_and_forward_on_cpu_without_transformers  DefaultRoPEConfig.build 在 CPU 上工作且导入/构建过程零 transformers 依赖，数值与手工 RoPE 参考一致
- TestRotaryEmbeddingScalingContracts  Rank-4 RotaryEmbedding 缩放参数本地实现契约测试。
    - test_linear_yarn_llama3_parameters_match_hf_bitwise  linear/yarn/llama3 的 inv_freq 与 attention_scaling 和 HF ROPE_INIT_FUNCTIONS 完全一致
    - test_rotary_scaling_and_mrope_build_without_transformers_in_subprocess  屏蔽 transformers/safetensors/huggingface_hub 后 linear/yarn/llama3/mrope 构建与 CPU 前向正常
- TestStandardDecoderLayerConfig  StandardDecoderLayerConfig 嵌套配置构造与可选 hidden_size 解析测试。
    - test_dense_and_moe_layer_config_build_and_forward  同时构造 Dense 与 MoE 标准层并完成 CPU 前向
    - test_optional_hidden_size_resolution_and_missing_error  RMSNorm/DenseMLP/MoEFFN 缺省 hidden_size 可由 build 参数解析，二者皆缺报错
- TestRMSNormF13Dispatch  RMSNorm cast_before_affine 生产融合与 HF oracle 分派测试。
    - test_cast_before_affine_production_vs_oracle_dispatch  生产模式走融合算子，XTUNER_HF_IMPL=true 实时切到 cast_before_affine oracle
    - test_cast_before_affine_rejects_zero_centered  cast_before_affine 拒绝 zero_centered 而零中心仍使用自身 oracle
- TestDispatcherF73Contracts  Dispatcher 激活内路由权重下沉 MoEPermuteOp 与零 ops.moe.cuda 导入测试。
    - test_dispatcher_passes_topk_weights_to_permute_op   NaiveDispatcher 直接把 topk_weights 传入 permute 并使用返回的第二项权重，旧 _permute_topk_weights 已删除
    - test_module_core_has_zero_ops_moe_cuda_imports  module_core 无 ops.moe.cuda.* 导入且 torch_all2all 复用 ops_core.moe_permute
"""

from __future__ import annotations

import ast
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest
import torch
import torch.nn as nn
from pydantic import ValidationError

from xtuner.v1.data_proto import SequenceContext
from xtuner.v1.module.decoder_layer.contract import (
    AttentionConfig,
    AttentionOutput,
    ResidualConfig,
    Router,
    RouterConfig,
    RouterResults,
    SelfAttentionConfig,
)
from xtuner.v1.module.decoder_layer.dense_mlp import DenseMLPConfig
from xtuner.v1.module.decoder_layer.draft_head import DraftHead, DraftHeadConfig, DraftHeadOutput
from xtuner.v1.module.decoder_layer.moe_ffn import MoEFFNConfig
from xtuner.v1.module.decoder_layer.standard_decoder_layer import (
    StandardDecoderLayer,
    StandardDecoderLayerConfig,
)
from xtuner.v1.module.dispatcher.base import NaiveDispatcher
from xtuner.v1.module.rms_norm.rms_norm import RMSNorm, RMSNormConfig
from xtuner.v1.module.rope.protocol import (
    BaseRotaryEmbedding,
    DefaultRoPEConfig,
    DefaultRotaryEmbedding,
    RoPEConfig,
)
from xtuner.v1.ops.base import OpBackendConfig
from xtuner.v1.ops.moe import TORCH_MOE_PERMUTE
from xtuner.v1.ops.moe.protocol import MoEPermuteOp
from xtuner.v1.ops.rms_norm import ZERO_CENTERED_RMS_NORM, TorchRMSNormOp


_REPO_ROOT = Path(__file__).resolve().parents[3]


class _ToyAttention(nn.Module):
    """最小注意力：仅投影并返回 AttentionOutput。"""

    def __init__(
        self, hidden_size: int, layer_idx: int = 0, scale: float = 1.0, custom_tag: str | None = None
    ) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.scale = scale
        self.custom_tag = custom_tag
        self.proj = nn.Linear(hidden_size, hidden_size, bias=False)

    def forward(self, hidden_states: torch.Tensor, **kwargs: Any) -> AttentionOutput:
        return AttentionOutput(projected_output=self.proj(hidden_states) * self.scale)


class _ToyAttentionConfig(AttentionConfig):
    scale: float = 1.0

    def build(
        self, *, hidden_size: int, layer_idx: int = 0, custom_tag: str | None = None, **kwargs: Any
    ) -> nn.Module:
        return _ToyAttention(hidden_size, layer_idx=layer_idx, scale=self.scale, custom_tag=custom_tag)


class _ToySelfAttentionConfig(SelfAttentionConfig):
    scale: float = 1.0

    def build(self, *, hidden_size: int, layer_idx: int = 0, **kwargs: Any) -> nn.Module:
        return _ToyAttention(hidden_size, layer_idx=layer_idx, scale=self.scale)


class _ToyRouter(Router):
    def __init__(self, n_routed_experts: int, top_k: int, bias_update_calls: list[tuple[Any, Any]] | None = None):
        super().__init__()
        self.n_routed_experts = n_routed_experts
        self.top_k = top_k
        self.bias_update_calls = bias_update_calls if bias_update_calls is not None else []

    def forward(self, logits: torch.Tensor, rollout_routed_experts: torch.Tensor | None = None) -> RouterResults:
        probs = torch.softmax(logits, dim=-1)
        topk_weights, topk_ids = probs.topk(self.top_k, dim=-1)
        return {
            "logits": logits,
            "router_weights": probs,
            "topk_weights": topk_weights,
            "topk_ids": topk_ids,
            "tokens_per_expert": torch.bincount(topk_ids.reshape(-1), minlength=self.n_routed_experts).to(
                logits.dtype
            ),
        }


class _ToyRouterConfig(RouterConfig):
    router_scale: float = 1.0

    def build(self, n_routed_experts: int, num_experts_per_tok: int) -> Router:
        return _ToyRouter(n_routed_experts, num_experts_per_tok)


class _PlainResidualConfig(ResidualConfig):
    def build(
        self,
        hidden_size: int,
        layer_idx: int = 0,
        *,
        op_cfg: OpBackendConfig | None = None,
    ) -> nn.Module:
        from xtuner.v1.module.decoder_layer.residual_connector import PlainResidual

        del hidden_size, layer_idx, op_cfg
        return PlainResidual()


class _ToyDraftHead(DraftHead):
    def __init__(self) -> None:
        super().__init__()
        self.stage = nn.Linear(2, 2, bias=False)

    def iter_stages(self) -> list[nn.Module]:
        return [self.stage]

    def forward_draft(self, **kwargs: Any) -> DraftHeadOutput:
        return DraftHeadOutput(loss=self.stage(kwargs["hidden_states"]).sum())


class _ToyDraftHeadConfig(DraftHeadConfig):
    num_stages: int = 1

    def build(self, *args: Any, **kwargs: Any) -> DraftHead:
        return _ToyDraftHead()


class _RecordingPermuteOp(MoEPermuteOp):
    """记录 dispatcher 传入的 topk_weights，并把数学运算委托给真实 torch 后端。"""

    name = "recording"

    def __init__(self) -> None:
        self.permute_calls: list[dict[str, Any]] = []
        self._inner = TORCH_MOE_PERMUTE

    def oracle_op(self) -> MoEPermuteOp:
        return self

    def permute(
        self,
        hidden_states: torch.Tensor,
        topk_ids: torch.Tensor,
        *,
        topk_weights: torch.Tensor | None = None,
        num_out_tokens: int | None = None,
        num_negative_one_in_indices: int | None = None,
        expert_ordered_backward: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None, Any]:
        self.permute_calls.append(
            {
                "topk_weights": topk_weights,
                "num_out_tokens": num_out_tokens,
                "expert_ordered_backward": expert_ordered_backward,
            }
        )
        return self._inner.permute(
            hidden_states,
            topk_ids,
            topk_weights=topk_weights,
            num_out_tokens=num_out_tokens,
            num_negative_one_in_indices=num_negative_one_in_indices,
            expert_ordered_backward=expert_ordered_backward,
        )

    def unpermute(
        self,
        expert_out: torch.Tensor,
        row_id_map: Any,
        *,
        num_tokens: int,
        topk: int,
        probs: torch.Tensor | None = None,
        sum_fp32: bool = False,
        expert_order: bool = False,
    ) -> torch.Tensor:
        return self._inner.unpermute(
            expert_out,
            row_id_map,
            num_tokens=num_tokens,
            topk=topk,
            probs=probs,
            sum_fp32=sum_fp32,
            expert_order=expert_order,
        )


def _make_seq_ctx(seq_len: int) -> SequenceContext:
    cu = cast(torch.IntTensor, torch.tensor([0, seq_len], dtype=torch.int32))
    return SequenceContext(
        input_ids=cast(torch.LongTensor, torch.zeros(1, seq_len, dtype=torch.long)),
        cu_seq_lens_q=cu,
        cu_seq_lens_k=cu,
        max_length_q=seq_len,
        max_length_k=seq_len,
    )


class TestRank3ABCContracts:
    """Rank-3 配置与模块 ABC 基类契约测试。"""

    def test_config_abcs_reject_abstract_and_roundtrip_concrete(self) -> None:
        # 验证所有 Rank-3 配置 ABC 拒绝直接实例化，具体子类支持字段校验与 Pydantic 序列化往返
        for cls in (AttentionConfig, SelfAttentionConfig, RouterConfig, ResidualConfig, RoPEConfig, DraftHeadConfig):
            with pytest.raises(TypeError):
                cls()  # type: ignore[abstract, call-arg]

        class _IncompleteSelfAttention(SelfAttentionConfig):
            pass

        with pytest.raises(TypeError):
            _IncompleteSelfAttention(num_attention_heads=2, head_dim=8)  # type: ignore[abstract]

        with pytest.raises(ValidationError):
            _ToySelfAttentionConfig(num_attention_heads=2)  # type: ignore[call-arg]

        attention = _ToyAttentionConfig(scale=2.0)
        assert isinstance(attention, AttentionConfig)
        assert _ToyAttentionConfig(**attention.model_dump()) == attention

        self_attention = _ToySelfAttentionConfig(num_attention_heads=4, head_dim=8, scale=0.5)
        assert isinstance(self_attention, AttentionConfig)
        dump = self_attention.model_dump()
        assert dump["num_attention_heads"] == 4 and dump["head_dim"] == 8 and dump["scale"] == 0.5
        assert _ToySelfAttentionConfig(**dump) == self_attention

        router_cfg = _ToyRouterConfig()
        assert router_cfg.supports_bias_update is False
        assert _ToyRouterConfig(**router_cfg.model_dump()) == router_cfg
        assert isinstance(router_cfg.build(4, 2), Router)

        residual_cfg = _PlainResidualConfig()
        assert _PlainResidualConfig(**residual_cfg.model_dump()) == residual_cfg
        assert isinstance(residual_cfg.build(hidden_size=8), nn.Module)

        rope_cfg = DefaultRoPEConfig(rope_theta=500000.0, partial_rotary_factor=0.5)
        rope_roundtrip = DefaultRoPEConfig(**rope_cfg.model_dump())
        assert rope_roundtrip == rope_cfg

        draft_cfg = _ToyDraftHeadConfig(num_stages=2)
        assert _ToyDraftHeadConfig(**draft_cfg.model_dump()) == draft_cfg
        assert draft_cfg.validate_with_backbone(None) is None  # type: ignore[func-returns-value]
        assert isinstance(draft_cfg.build(), DraftHead)

    def test_module_abcs_reject_abstract_and_support_concrete(self) -> None:
        # 验证 Router/BaseRotaryEmbedding/DraftHead 模块 ABC 拒绝直接实例化，具体子类可用且 Router 默认钩子无副作用
        for cls in (Router, BaseRotaryEmbedding, DraftHead):
            with pytest.raises(TypeError):
                cls()  # type: ignore[abstract]

        router = _ToyRouter(n_routed_experts=4, top_k=2)
        assert isinstance(router, nn.Module) and isinstance(router, Router)
        assert router.reset_router_buffers() is None  # type: ignore[func-returns-value]
        assert router.update_bias(torch.zeros(4), speed=0.1) is None  # type: ignore[func-returns-value]
        results = router(torch.randn(3, 4))
        assert set(results) == {"logits", "router_weights", "topk_weights", "topk_ids", "tokens_per_expert"}
        assert results["topk_ids"].shape == (3, 2)

        default_output = DraftHeadOutput()
        assert default_output.loss is None and default_output.router_logits is None
        assert default_output.extra_losses is None and default_output.extra_log_info is None
        draft = _ToyDraftHead()
        assert isinstance(draft, nn.Module) and len(draft.iter_stages()) == 1
        draft_out = draft.forward_draft(hidden_states=torch.ones(1, 2))
        assert isinstance(draft_out, DraftHeadOutput) and draft_out.loss is not None

    def test_default_rope_config_is_concrete_rank3_contract(self) -> None:
        # 验证 DefaultRoPEConfig 是具体 RoPEConfig 子类且 DefaultRotaryEmbedding 是具体 BaseRotaryEmbedding
        assert issubclass(DefaultRoPEConfig, RoPEConfig)
        assert issubclass(DefaultRotaryEmbedding, BaseRotaryEmbedding)
        assert not getattr(DefaultRoPEConfig, "__abstractmethods__", False)
        assert not getattr(DefaultRotaryEmbedding, "__abstractmethods__", False)


class TestDefaultRoPEContract:
    """纯 PyTorch Rank-3 默认 RoPE 契约测试。"""

    def test_default_rope_build_and_forward_on_cpu_without_transformers(self) -> None:
        # 验证 DefaultRoPEConfig.build 在 CPU 数值正确，且新进程导入与构建期间完全不加载 transformers
        rope_path = _REPO_ROOT / "xtuner/v1/module/rope/protocol.py"
        tree = ast.parse(rope_path.read_text(encoding="utf-8"))
        imported_modules: list[str] = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported_modules.extend(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported_modules.append(node.module)
        assert not any(target.split(".")[0] == "transformers" for target in imported_modules)

        script = (
            "import sys\n"
            "from types import SimpleNamespace\n"
            "import torch\n"
            "from xtuner.v1.module.rope.protocol import DefaultRoPEConfig, DefaultRotaryEmbedding\n"
            "assert 'transformers' not in sys.modules\n"
            "cfg = SimpleNamespace(hidden_size=16, num_attention_heads=2, max_position_embeddings=32)\n"
            "rope = DefaultRoPEConfig().build(cfg)\n"
            "assert isinstance(rope, DefaultRotaryEmbedding)\n"
            "cos, sin = rope(torch.randn(1, 4, 8, 8), torch.arange(8).unsqueeze(0))\n"
            "assert cos.shape == (1, 8, 8) and sin.shape == (1, 8, 8)\n"
            "assert 'transformers' not in sys.modules\n"
        )
        env = dict(os.environ, PYTHONPATH=str(_REPO_ROOT))
        proc = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
            timeout=120,
            env=env,
            cwd=str(_REPO_ROOT),
        )
        assert proc.returncode == 0, f"rope subprocess failed:\n{proc.stdout}\n{proc.stderr}"

        cfg = SimpleNamespace(hidden_size=16, num_attention_heads=2, max_position_embeddings=32)
        rope = DefaultRoPEConfig(rope_theta=10000.0, partial_rotary_factor=1.0).build(cfg)
        assert isinstance(rope, DefaultRotaryEmbedding)
        x = torch.randn(1, 4, 8, 8)
        position_ids = torch.arange(8).unsqueeze(0)
        cos, sin = rope(x, position_ids)
        inv_freq = 1.0 / (10000.0 ** (torch.arange(0, 8, 2, dtype=torch.int64).float() / 8))
        freqs = torch.outer(position_ids[0].float(), inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        torch.testing.assert_close(cos[0].float(), emb.cos(), atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(sin[0].float(), emb.sin(), atol=1e-6, rtol=1e-6)


class TestRotaryEmbeddingScalingContracts:
    """RotaryEmbedding 非默认缩放类型本地参数计算与 HF 数值对照及零 HF 依赖契约。"""

    def test_linear_yarn_llama3_parameters_match_hf_bitwise(self) -> None:
        # 验证 linear/yarn/llama3 本地纯 PyTorch 参数函数与 HF ROPE_INIT_FUNCTIONS 在 inv_freq 上逐位一致、缩放系数完全相等
        from transformers import PreTrainedConfig
        from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS
        from xtuner.v1.module.rope.rope import RopeParametersConfig, RotaryEmbedding

        cases = [
            dict(rope_type="linear", rope_theta=10000.0, factor=2.0),
            dict(rope_type="linear", rope_theta=50000.0, factor=4.0, partial_rotary_factor=0.5),
            dict(
                rope_type="yarn",
                rope_theta=10000.0,
                factor=4.0,
                original_max_position_embeddings=8192,
                beta_fast=32.0,
                beta_slow=1.0,
                mscale=1.0,
                mscale_all_dim=1.0,
                truncate=True,
            ),
            dict(
                rope_type="yarn",
                rope_theta=10000.0,
                factor=4.0,
                original_max_position_embeddings=16384,
                mscale=None,
                mscale_all_dim=None,
                truncate=False,
            ),
            dict(
                rope_type="llama3",
                rope_theta=500000.0,
                factor=8.0,
                low_freq_factor=1.0,
                high_freq_factor=4.0,
                original_max_position_embeddings=8192,
            ),
        ]
        for kw in cases:
            rtype = kw["rope_type"]
            rparams = RopeParametersConfig(**kw)
            xt_cfg = SimpleNamespace(
                max_position_embeddings=32768,
                hidden_size=64,
                num_attention_heads=8,
                head_dim=8,
                rope_parameters_cfg=rparams,
                rope_scaling_cfg=None,
            )
            emb = RotaryEmbedding(xt_cfg, device="cpu")
            keep = {"rope_type", "rope_theta", "factor", "partial_rotary_factor"}
            if rtype == "yarn":
                keep |= {
                    "original_max_position_embeddings",
                    "beta_fast",
                    "beta_slow",
                    "mscale",
                    "mscale_all_dim",
                    "truncate",
                }
            elif rtype == "llama3":
                keep |= {"original_max_position_embeddings", "low_freq_factor", "high_freq_factor"}
            rope_params_dict = rparams.to_rope_parameters_dict()
            assert rope_params_dict is not None
            rope_dict = {k: v for k, v in rope_params_dict.items() if k in keep and v is not None}
            hf_cfg = PreTrainedConfig(
                hidden_size=64,
                num_attention_heads=8,
                head_dim=8,
                max_position_embeddings=32768,
                rope_theta=kw["rope_theta"],
                rope_parameters=rope_dict,
            )
            ref_inv, ref_att = ROPE_INIT_FUNCTIONS[rtype](hf_cfg, torch.device("cpu"))
            torch.testing.assert_close(emb.inv_freq.cpu(), ref_inv, rtol=0, atol=0)
            assert emb.attention_scaling == ref_att, (rtype, emb.attention_scaling, ref_att)
            cos, sin = emb.to("cpu")(torch.randn(1, 8, 64), torch.arange(8)[None])
            assert torch.isfinite(cos).all() and torch.isfinite(sin).all()

    def test_rotary_scaling_and_mrope_build_without_transformers_in_subprocess(self) -> None:
        # 验证屏蔽 transformers/safetensors/huggingface_hub 后 linear/yarn/llama3/mrope 构建与 CPU 前向全程成功
        script = (
            "import sys\n"
            "from types import SimpleNamespace\n"
            "import torch\n"
            "BLOCKED = {'transformers', 'safetensors', 'huggingface_hub'}\n"
            "class _Blocker:\n"
            "    def find_spec(self, fullname, path=None, target=None):\n"
            "        if fullname.split('.', 1)[0] in BLOCKED:\n"
            "            raise ModuleNotFoundError('Blocked HF dependency: ' + fullname)\n"
            "        return None\n"
            "sys.meta_path.insert(0, _Blocker())\n"
            "from xtuner.v1.module.rope.rope import InterleavedMRoPEEmbedding, RotaryEmbedding, RopeParametersConfig\n"
            "base = dict(max_position_embeddings=4096, hidden_size=32, num_attention_heads=4, head_dim=8, rope_scaling_cfg=None)\n"
            "specs = [\n"
            "    (RopeParametersConfig(rope_type='linear', factor=2.0), RotaryEmbedding),\n"
            "    (RopeParametersConfig(rope_type='yarn', factor=4.0, original_max_position_embeddings=1024), RotaryEmbedding),\n"
            "    (RopeParametersConfig(rope_type='llama3', factor=8.0, low_freq_factor=1.0, high_freq_factor=4.0,"
            " original_max_position_embeddings=1024), RotaryEmbedding),\n"
            "    (RopeParametersConfig(rope_type='mrope_interleaved', mrope_section=[2, 1, 1]), InterleavedMRoPEEmbedding),\n"
            "]\n"
            "for rpc, cls in specs:\n"
            "    cfg = SimpleNamespace(**base, rope_parameters_cfg=rpc)\n"
            "    emb = cls(cfg, device='cpu').to('cpu')\n"
            "    cos, sin = emb(torch.randn(1, 8, 32), torch.arange(8)[None])\n"
            "    assert torch.isfinite(cos).all() and torch.isfinite(sin).all()\n"
            "assert 'transformers' not in sys.modules and not (set(sys.modules) & BLOCKED)\n"
            "print('LOCAL_ROPE_NO_HF_OK')\n"
        )
        env = dict(os.environ, PYTHONPATH=str(_REPO_ROOT), CUDA_VISIBLE_DEVICES="")
        proc = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
            timeout=120,
            env=env,
            cwd=str(_REPO_ROOT),
        )
        assert proc.returncode == 0, f"{proc.stdout}\n{proc.stderr}"
        assert "LOCAL_ROPE_NO_HF_OK" in proc.stdout


class TestStandardDecoderLayerConfig:
    """StandardDecoderLayerConfig 嵌套配置构造与可选 hidden_size 解析测试。"""

    def test_dense_and_moe_layer_config_build_and_forward(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # 验证 StandardDecoderLayerConfig 能构造 Dense 与 MoE 标准层并覆盖残差/分支 norm/hidden_factor 等全部参数
        orig_histc = torch.histc

        def _histc_cpu(input: torch.Tensor, bins: int = 100, min: float = 0, max: float = 0) -> torch.Tensor:
            if input.device.type == "cpu" and not input.is_floating_point():
                return torch.bincount(input.reshape(-1).long().clamp(0, bins - 1), minlength=bins).to(torch.float32)[
                    :bins
                ]
            return orig_histc(input, bins=bins, min=min, max=max)

        monkeypatch.setattr(torch, "histc", _histc_cpu)

        dense_cfg = StandardDecoderLayerConfig(
            attention=_ToyAttentionConfig(scale=1.5),
            norm_cfg=RMSNormConfig(eps=1e-5),
            mlp_cfg=DenseMLPConfig(intermediate_size=24),
            residual_cfg=_PlainResidualConfig(),
            layer_type="full_attention",
            hidden_factor=1.5,
            activation_checkpoint_override=True,
            attn_output_norm_cfg=RMSNormConfig(eps=1e-5),
            mlp_output_norm_cfg=RMSNormConfig(eps=1e-5),
            attn_kwargs={"custom_tag": "from_cfg"},
        )
        dense_layer = dense_cfg.build(hidden_size=16, layer_idx=3)
        assert isinstance(dense_layer, StandardDecoderLayer)
        assert getattr(dense_layer.self_attn, "custom_tag", None) == "from_cfg"
        override_layer = dense_cfg.build(hidden_size=16, layer_idx=3, attn_kwargs={"custom_tag": "from_call"})
        assert getattr(override_layer.self_attn, "custom_tag", None) == "from_call"
        assert dense_layer.layer_idx == 3 and dense_layer.layer_type == "full_attention"
        assert dense_layer.hidden_factor == 1.5 and dense_layer.activation_checkpoint_override is True
        assert dense_layer.input_layernorm is not None and dense_layer.post_attention_layernorm is not None
        assert dense_layer.attn_output_norm is not None and dense_layer.mlp_output_norm is not None
        assert dense_layer.attn_residual is not None and dense_layer.mlp_residual is not None
        assert not dense_layer.is_moe
        dense_out = dense_layer(torch.randn(1, 5, 16), seq_ctx=_make_seq_ctx(5))
        assert dense_out.hidden_states.shape == (1, 5, 16) and torch.isfinite(dense_out.hidden_states).all()

        moe_cfg = StandardDecoderLayerConfig(
            attention=_ToyAttentionConfig(),
            norm_cfg=RMSNormConfig(eps=1e-5),
            moe_ffn_cfg=MoEFFNConfig(
                moe_intermediate_size=8,
                n_routed_experts=2,
                num_experts_per_tok=1,
                hidden_factor=2.0,
            ),
            layer_type="full_attention",
        )
        assert moe_cfg.moe_ffn_cfg is not None and moe_cfg.moe_ffn_cfg.hidden_size is None
        moe_layer = moe_cfg.build(
            hidden_size=16,
            layer_idx=1,
            op_cfg=OpBackendConfig(group_gemm="torch", moe_permute="torch"),
        )
        assert isinstance(moe_layer, StandardDecoderLayer) and moe_layer.is_moe
        assert moe_cfg.moe_ffn_cfg.hidden_size is None
        assert moe_layer.mlp is not None and moe_layer.mlp.gate.gating_dim == 16  # type: ignore[union-attr]
        torch.manual_seed(0)
        for param in moe_layer.parameters():
            nn.init.normal_(param, std=0.05)
        moe_out = moe_layer(torch.randn(1, 5, 16), seq_ctx=_make_seq_ctx(5))
        assert moe_out.hidden_states.shape == (1, 5, 16) and torch.isfinite(moe_out.hidden_states).all()
        assert moe_out.router_results is not None and "tokens_per_expert" in moe_out.router_results

        with pytest.raises(ValidationError):
            StandardDecoderLayerConfig(
                attention=_ToyAttentionConfig(),
                mlp_cfg=DenseMLPConfig(intermediate_size=8),
                moe_ffn_cfg=MoEFFNConfig(moe_intermediate_size=8, n_routed_experts=2),
            )
        with pytest.raises(ValueError, match="at least one of attention or mlp"):
            StandardDecoderLayerConfig(norm_cfg=RMSNormConfig()).build(hidden_size=16, layer_idx=0)

    def test_optional_hidden_size_resolution_and_missing_error(self) -> None:
        # 验证 RMSNorm/DenseMLP/MoEFFN 的 hidden_size 可由 build(..., hidden_size=...) 解析，双双缺失时保持 fail-fast
        with pytest.raises(ValueError, match="hidden_size"):
            RMSNormConfig().build()
        norm = RMSNormConfig(eps=1e-5).build(hidden_size=8)
        assert isinstance(norm, RMSNorm) and norm.weight.shape == (8,)

        with pytest.raises(ValueError, match="hidden_size"):
            DenseMLPConfig(intermediate_size=12).build()
        dense = DenseMLPConfig(intermediate_size=12).build(hidden_size=8)
        assert dense.gate_proj is not None and dense.gate_proj.in_features == 8
        dense_hidden = DenseMLPConfig(hidden_size=8, intermediate_size=12).build()
        assert dense_hidden.down_proj.out_features == 8

        with pytest.raises(ValueError, match="hidden_size"):
            MoEFFNConfig(moe_intermediate_size=8, n_routed_experts=2).build()
        moe_cfg = MoEFFNConfig(moe_intermediate_size=8, n_routed_experts=2)
        moe = moe_cfg.build(hidden_size=8)
        assert moe.gate.gating_dim == 8 and moe.experts.hidden_size == 8
        assert moe_cfg.hidden_size is None
        moe_hidden = MoEFFNConfig(hidden_size=8, moe_intermediate_size=8, n_routed_experts=2).build()
        assert moe_hidden.gate.gating_dim == 8


class TestRMSNormF13Dispatch:
    """RMSNorm cast_before_affine 生产融合与 HF oracle 分派测试。"""

    def test_cast_before_affine_production_vs_oracle_dispatch(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # 验证 cast_before_affine=True 时生产路径走融合算子，XTUNER_HF_IMPL=true 才实时切到 cast_before_affine oracle
        monkeypatch.delenv("XTUNER_HF_IMPL", raising=False)
        monkeypatch.delenv("XTUNER_USE_NATIVE_RMSNORM", raising=False)
        norm = RMSNorm(16, cast_before_affine=True)
        assert not getattr(norm.rms_norm_op, "cast_before_affine", False)
        assert isinstance(norm._oracle_op, TorchRMSNormOp) and norm._oracle_op.cast_before_affine
        assert norm.rms_norm_op is not norm._oracle_op

        torch.manual_seed(0)
        x = torch.randn(2, 4, 16, dtype=torch.bfloat16)
        weight = torch.randn(16, dtype=torch.bfloat16) * 3 + 5
        norm.weight.data = weight
        expected_prod = norm.rms_norm_op(x, norm.weight, norm.variance_epsilon)
        expected_oracle = norm._oracle_op(x, norm.weight, norm.variance_epsilon)
        assert not torch.equal(expected_prod, expected_oracle)

        out_prod = norm(x)
        torch.testing.assert_close(out_prod, expected_prod, atol=0, rtol=0)

        monkeypatch.setenv("XTUNER_HF_IMPL", "true")
        out_oracle = norm(x)
        torch.testing.assert_close(out_oracle, expected_oracle, atol=0, rtol=0)

        monkeypatch.setenv("XTUNER_HF_IMPL", "false")
        torch.testing.assert_close(norm(x), expected_prod, atol=0, rtol=0)

    def test_cast_before_affine_rejects_zero_centered(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # 验证 cast_before_affine 拒绝 zero_centered，且 zero_centered 仍解析到自身算子并响应 oracle 切换
        with pytest.raises(ValueError, match="zero_centered"):
            RMSNorm(8, type="zero_centered", cast_before_affine=True)
        monkeypatch.delenv("XTUNER_HF_IMPL", raising=False)
        norm = RMSNorm(8, type="zero_centered")
        assert norm.rms_norm_op is ZERO_CENTERED_RMS_NORM
        assert norm._oracle_op is ZERO_CENTERED_RMS_NORM
        x = torch.randn(1, 4, 8)
        out_prod = norm(x)
        monkeypatch.setenv("XTUNER_HF_IMPL", "true")
        torch.testing.assert_close(norm(x), out_prod, atol=0, rtol=0)


class TestDispatcherF73Contracts:
    """Dispatcher 激活内路由权重下沉 MoEPermuteOp 与零 ops.moe.cuda 导入测试。"""

    def test_dispatcher_passes_topk_weights_to_permute_op(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # 验证 NaiveDispatcher 直接把 topk_weights 传入 permute 并消费返回的第二项权重，旧外置权重置换 helper 已删除
        import xtuner.v1.module.dispatcher.base as base_mod

        assert not hasattr(base_mod, "_permute_topk_weights")
        assert not hasattr(base_mod, "_is_cuda_grouped_permute")

        recorder = _RecordingPermuteOp()
        monkeypatch.setattr(base_mod, "resolve_moe_permute_op", lambda *args, **kwargs: recorder)

        for router_weight_in_activation in (False, True):
            dispatcher = NaiveDispatcher(n_routed_experts=4, router_weight_in_activation=router_weight_in_activation)
            torch.manual_seed(3)
            hidden_states = torch.randn(3, 8, requires_grad=True)
            topk_ids = torch.tensor([[0, 1], [2, 3], [1, 0]], dtype=torch.float32)
            topk_weights = torch.softmax(torch.randn(3, 2), dim=-1).requires_grad_(True)
            pre = dispatcher.dispatch_preprocess(
                hidden_states=hidden_states, topk_ids=topk_ids, topk_weights=topk_weights
            )
            dispatched = dispatcher.dispatch(pre_dispatched=pre, topk_weights=topk_weights)
            calls_before = len(recorder.permute_calls)
            post = dispatcher.dispatch_postprocess(pre_dispatched=pre, dispatched=dispatched)
            assert len(recorder.permute_calls) == calls_before + 1
            call = recorder.permute_calls[-1]
            expected_x, expected_weights, _ = TORCH_MOE_PERMUTE.permute(
                hidden_states.detach(),
                topk_ids.to(torch.int32),
                topk_weights=topk_weights.detach() if router_weight_in_activation else None,
                num_out_tokens=topk_ids.numel(),
                num_negative_one_in_indices=0,
            )
            torch.testing.assert_close(post["hidden_states"], expected_x)
            if router_weight_in_activation:
                assert call["topk_weights"] is topk_weights
                assert post["permuted_weights"] is not None
                torch.testing.assert_close(post["permuted_weights"], expected_weights)
                loss = post["hidden_states"].sum() + post["permuted_weights"].sum()
                loss.backward()
                assert hidden_states.grad is not None and topk_weights.grad is not None
                assert topk_weights.grad.abs().sum() > 0
            else:
                assert call["topk_weights"] is None
                assert post["permuted_weights"] is None
                post["hidden_states"].sum().backward()
                assert hidden_states.grad is not None

    def test_module_core_has_zero_ops_moe_cuda_imports(self) -> None:
        # 验证 Rank-3 module 任何文件均不导入 ops.moe.cuda.*，且 torch_all2all 复用 ops.moe.protocol 公共原语
        rank3_dirs = ("linear", "grouped_linear", "rms_norm", "head", "dispatcher", "decoder_layer")
        rank3_files = [
            *(p for sub in rank3_dirs for p in sorted((_REPO_ROOT / "xtuner/v1/module" / sub).rglob("*.py"))),
            _REPO_ROOT / "xtuner/v1/module/rope/protocol.py",
        ]
        violations: list[str] = []
        torch_all2all_imports: list[str] = []
        for path in rank3_files:
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    targets = [alias.name for alias in node.names]
                elif isinstance(node, ast.ImportFrom):
                    targets = [f"{node.module}.{alias.name}" if node.module else alias.name for alias in node.names]
                else:
                    continue
                for target in targets:
                    if target.startswith("xtuner.v1.ops.moe.cuda"):
                        violations.append(f"{path.relative_to(_REPO_ROOT)}: {target}")
                    if path.name == "torch_all2all.py" and target.startswith("xtuner.v1.ops.moe.protocol"):
                        torch_all2all_imports.append(target)
        assert violations == []
        assert any(name.endswith("routing_weights_by_row") for name in torch_all2all_imports)
        assert any(name.endswith("permuted_rows_of") for name in torch_all2all_imports)

        grouped_linear_src = (_REPO_ROOT / "xtuner/v1/module/grouped_linear/moe_group_linear.py").read_text(
            encoding="utf-8"
        )
        assert "self.group_gemm_op.warmup()" in grouped_linear_src
        assert "warmup_triton_kernels" not in grouped_linear_src
