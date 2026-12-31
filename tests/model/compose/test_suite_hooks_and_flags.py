"""``SyntheticModelConformanceSpec`` 开关与可插拔 hook 的分支契约测试。

- TestTinyMoEModelConformance
  - 继承 SyntheticModelConformanceSuite 在 tiny MoE 模型上执行全部继承门禁（M1/M2/M3/I2/I4/I5 编译与 SP/I6）
- TestSuiteHooksAndFlags: SyntheticModelConformanceSpec 开关与可插拔 hook 分支契约
  - test_disabled_flags_return_without_skip / test_custom_hooks_are_invoked / test_dp2ep_without_hook_uses_default_distributed_gate
  - test_ac_gate_wraps_real_spec_layers_and_falsifiable / test_compose_tower_hf_key_mapping_weight_iterator_parity
  - test_ep_gate_with_cpu_spec_device_and_move_device_preference / test_compile_gate_honors_forward_fn
  - test_i6_dcp_default_return_and_missing_hook_contract / test_m1_fp32_pin_is_actually_verified
  - test_compile_zero_grad_noise_floor_is_scoped
  - test_m1_compose_tower_fp32_pin_persistence / test_internal_text_samples_honor_caller_seed_for_distinct_domino_micro_batches
"""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace
from typing import Any, NamedTuple, cast

import pytest
import torch
import torch.distributed as dist
import torch.distributed.nn.functional as distF
import torch.nn as nn
import torch.nn.functional as F
from model._mounted_conformance import make_internal_text_samples
from torch.distributed.tensor import DTensor

from xtuner._testing.model_conformance import ModelConformanceSpec, _assert_rel_l2_close, _sample_inputs_with_seed
from xtuner._testing.synthetic_conformance import (
    SyntheticModelConformanceSpec,
    SyntheticModelConformanceSuite,
    _collect_fp32_pinned_params,
    _move_to_model_device,
)
from xtuner.v1.config import FSDPConfig
from xtuner.v1.data_proto import SequenceContext
from xtuner.v1.model.core.base import BaseModel, XTunerBaseModelConfig
from xtuner.v1.model.core.compose import BaseComposeConfig, BaseComposeModel
from xtuner.v1.model.core.precision import PrecisionPolicy
from xtuner.v1.model.hf import StandardHFWeightAdapter, bind_hf_checkpoint_io
from xtuner.v1.model.hf.checkpoint_io import CheckpointIO


class _TinyMoELayer(nn.Module):
    """Compile-friendly tiny attention + top-2 routed MoE layer (row-wise
    experts)."""

    def __init__(self, d: int, n_experts: int) -> None:
        super().__init__()
        self.d = d
        self.n_experts = n_experts
        self.q_proj = nn.Linear(d, d, bias=False)
        self.k_proj = nn.Linear(d, d, bias=False)
        self.v_proj = nn.Linear(d, d, bias=False)
        self.o_proj = nn.Linear(d, d, bias=False)
        self.router = nn.Linear(d, n_experts, bias=False)
        self.experts = nn.ModuleList([nn.Linear(d, d, bias=False) for _ in range(n_experts)])

    def forward(self, h: torch.Tensor, sp_mesh: Any = None) -> tuple[torch.Tensor, torch.Tensor]:
        if sp_mesh is not None and sp_mesh.size() > 1:
            sp_group = sp_mesh.get_group()
            sp_rank = dist.get_rank(sp_group)
            l_local = h.shape[1]
            h_full = torch.cat(list(distF.all_gather(h.contiguous(), group=sp_group)), dim=1)
            q = self.q_proj(h)
            k = self.k_proj(h_full)
            v = self.v_proj(h_full)
            q_pos = (sp_rank * l_local + torch.arange(l_local, device=h.device))[:, None]
            k_pos = torch.arange(h_full.shape[1], device=h.device)[None, :]
            causal_bias = torch.where(k_pos <= q_pos, 0.0, float("-inf")).to(dtype=h.dtype)
        else:
            seq_len = h.shape[1]
            q = self.q_proj(h)
            k = self.k_proj(h)
            v = self.v_proj(h)
            pos = torch.arange(seq_len, device=h.device)
            causal_bias = torch.where(pos[None, :] <= pos[:, None], 0.0, float("-inf")).to(dtype=h.dtype)
        scores = (q @ k.transpose(-1, -2)) * (self.d**-0.5) + causal_bias
        attn = torch.softmax(scores, dim=-1)
        h = h + self.o_proj(attn @ v)

        router_logits = self.router(h)
        probs = torch.softmax(router_logits.float(), dim=-1)
        topk_w, topk_ids = probs.topk(2, dim=-1)
        sparse_w = torch.zeros_like(probs).scatter(-1, topk_ids, topk_w)
        sparse_w = sparse_w / sparse_w.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        moe_out = torch.zeros_like(h)
        for e, expert in enumerate(self.experts):
            moe_out = moe_out + expert(h) * sparse_w[..., e : e + 1].to(h.dtype)
        return h + moe_out, probs


def _tiny_balancing_loss(layer_probs: list[torch.Tensor], n_experts: int) -> torch.Tensor:
    balancing_loss = torch.zeros((), device=layer_probs[0].device if layer_probs else "cpu", dtype=torch.float32)
    for p in layer_probs:
        p_mean = p.mean(dim=0)
        top1 = p.argmax(dim=-1)
        counts = torch.bincount(top1, minlength=n_experts).float() / p.shape[0]
        balancing_loss = balancing_loss + n_experts * (counts * p_mean).sum()
    return balancing_loss / max(1, len(layer_probs))


class _TinyMoEConfig(XTunerBaseModelConfig):
    vocab_size: int = 24
    hidden_size: int = 16
    num_layers: int = 2
    n_experts: int = 4
    hf_prefix: str = "model."

    def build(self) -> _TinyMoEModel:
        return _TinyMoEModel(self)


class _FP32Scale(nn.Module):
    # 声明 weight 为 FP32 落盘参数（fp32_param_names 走 precision.param_names 以 FP32 保存）；FSDP 下读取本地 Replicate 张量。
    fp32_param_names: tuple[str, ...] = ("weight",)

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.weight.to_local() if isinstance(self.weight, DTensor) else self.weight
        return x * w


class _TinyMoEModel(BaseModel):
    def __init__(self, config: _TinyMoEConfig) -> None:
        super().__init__(config)
        bind_hf_checkpoint_io(
            self,
            adapter=StandardHFWeightAdapter(prefix=config.hf_prefix, unprefixed_roots=()),
        )
        self.config: _TinyMoEConfig = config
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleDict(
            {str(i): _TinyMoELayer(config.hidden_size, config.n_experts) for i in range(config.num_layers)}
        )
        self.norm = nn.LayerNorm(config.hidden_size)
        self.fp32_scale = _FP32Scale(config.hidden_size)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self._notify_weights_rematerialized()

    def _forward_from_hidden(self, h: torch.Tensor, sp_mesh: Any = None) -> tuple[torch.Tensor, torch.Tensor]:
        layer_probs: list[torch.Tensor] = []
        for layer in self.layers.values():
            h, probs = layer(h, sp_mesh=sp_mesh)
            layer_probs.append(probs.reshape(-1, self.config.n_experts))
        h = self.fp32_scale(self.norm(h))
        logits = self.lm_head(h)
        # Switch 风格 pooled AuxLoss：负载比例与平均路由概率的乘积在合并 token 池上计算
        balancing_loss = _tiny_balancing_loss(layer_probs, self.config.n_experts)
        return logits, balancing_loss

    def _forward_core(self, input_ids: torch.Tensor, sp_mesh: Any = None) -> tuple[torch.Tensor, torch.Tensor]:
        return self._forward_from_hidden(self.embed_tokens(input_ids), sp_mesh=sp_mesh)

    def forward(self, seq_ctx: SequenceContext | list[SequenceContext], loss_ctx: Any = None) -> dict[str, Any]:
        input_ids: Any = None
        inputs_embeds: torch.Tensor | None = None
        labels: Any = None
        if isinstance(seq_ctx, list):
            input_ids = torch.cat([c.input_ids for c in seq_ctx if c.input_ids is not None], dim=1)
            labels = torch.cat(list(loss_ctx), dim=1) if loss_ctx is not None else None
            sp_mesh = seq_ctx[0].sequence_parallel_mesh
        else:
            input_ids = seq_ctx.input_ids
            inputs_embeds = seq_ctx.inputs_embeds
            labels = loss_ctx
            sp_mesh = seq_ctx.sequence_parallel_mesh
        assert input_ids is not None or inputs_embeds is not None
        h_in = inputs_embeds if inputs_embeds is not None else cast(torch.Tensor, self.embed_tokens(input_ids))
        logits, balancing_loss = self._forward_from_hidden(h_in, sp_mesh=sp_mesh)
        if labels is None:
            return {"logits": logits, "balancing_loss": balancing_loss}
        ce_loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]).float(), labels.reshape(-1))
        return {
            "loss": ce_loss + 0.05 * balancing_loss,
            "balancing_loss": balancing_loss,
            "logits": logits,
        }

    def _micro_batch_forward(self, seq_ctx_list: list[SequenceContext], loss_ctx_list: list[Any]) -> dict[str, Any]:
        # Domino 微批：合并所有微批的非填充 token 池后统一计算 LM loss 与 AuxLoss（保证 AuxLoss 与单批严格等价）
        return self.forward(seq_ctx_list, loss_ctx_list)


class _CarrySample(NamedTuple):
    value: torch.Tensor
    gate: torch.Tensor


class _StaticMetaSample:
    def __init__(self, tag: int) -> None:
        self.tag = tag


def _build_sample_inputs(model: Any) -> tuple[SequenceContext, torch.Tensor]:
    vocab = model.config.vocab_size if isinstance(model, _TinyMoEModel) else 24
    input_ids = torch.tensor([[3, 5, 7, 2, 11, 13, 17, 19]], dtype=torch.long)
    labels = torch.tensor([[5, 7, 2, 11, 13, 17, 19, 4]], dtype=torch.long)
    assert int(input_ids.max().item()) < vocab
    cu = torch.tensor([0, 8], dtype=torch.int32)
    position_ids = torch.arange(8, dtype=torch.long).unsqueeze(0)
    seq_ctx = SequenceContext(
        input_ids=cast(torch.LongTensor, input_ids),
        cu_seq_lens_q=cast(torch.IntTensor, cu),
        cu_seq_lens_k=cast(torch.IntTensor, cu),
        max_length_q=8,
        max_length_k=8,
        num_padding=0,
        position_ids=cast(torch.LongTensor, position_ids),
    )
    return seq_ctx, labels


class _AlwaysBf16SavePolicy(PrecisionPolicy):
    """故意忽略 fp32_param_names 落盘 FP32 约定的测试策略，用于证明 M1 的 FP32 落盘断言可证伪。"""

    def save_dtype(
        self, name: str, runtime_dtype: torch.dtype, *, is_buffer: bool, default_dtype: torch.dtype = torch.bfloat16
    ) -> torch.dtype:
        if is_buffer:
            return runtime_dtype
        return torch.bfloat16


_HAS_CUDA = torch.cuda.is_available()

_FULL_CONFORMANCE_SPEC = SyntheticModelConformanceSpec(
    name="TinySyntheticMoE",
    build_tiny_config=lambda: _TinyMoEConfig(compile_cfg=False),
    build_sample_inputs=_build_sample_inputs,
    device="cuda" if _HAS_CUDA else "cpu",
    supports_sp=True,
    supports_domino=True,
    supports_ep=True,
    supports_compile=True,
    supports_rl_weight_sync=_HAS_CUDA,
    supports_ac_carry=True,
    supports_dp2ep=False,
    build_fsdp_config=lambda ep_size: FSDPConfig(
        ep_size=ep_size,
        recompute_ratio=0.0,
        torch_compile=False,
        param_dtype=torch.float32,
        reduce_dtype=torch.float32,
    ),
    build_extra_hygiene_samples=lambda: [_CarrySample(torch.ones(2, 2), torch.zeros(2, 2)), _StaticMetaSample(7)],
    rtol=1e-4,
    atol=1e-5,
    ac_rtol=1e-5,
    ac_atol=1e-6,
)


class _ComposeTinyConfig(BaseComposeConfig):
    vision_config: _TinyMoEConfig
    projector_config: _TinyMoEConfig
    text_config: _TinyMoEConfig

    def build(self) -> BaseComposeModel:
        return BaseComposeModel(self)


class TestTinyMoEModelConformance(SyntheticModelConformanceSuite):
    """纯继承 SyntheticModelConformanceSuite 并在 tiny MoE 模型上执行全部继承门禁（仅声明
    SPEC，零覆写）。"""

    SPEC = _FULL_CONFORMANCE_SPEC


class TestSuiteHooksAndFlags:
    """SyntheticModelConformanceSpec 开关与可插拔 hook 的分支契约。"""

    def _instance(self, spec: SyntheticModelConformanceSpec) -> SyntheticModelConformanceSuite:
        cls = type("_BoundSuite", (SyntheticModelConformanceSuite,), {"SPEC": spec})
        return cls()

    def test_disabled_flags_return_without_skip(self) -> None:
        # 所有 supports_* 关闭且 M2/M3 未配 hook/twin 时，对应门禁方法显式不适用并干净返回（零 SkipTest）
        spec = SyntheticModelConformanceSpec(
            name="Disabled",
            build_tiny_config=lambda: _TinyMoEConfig(compile_cfg=False),
            build_sample_inputs=_build_sample_inputs,
            supports_hf_roundtrip=False,
            supports_rl_weight_sync=False,
            supports_domino=False,
            supports_sp=False,
            supports_ep=False,
            supports_dp2ep=False,
            supports_compile=False,
            supports_ac_carry=False,
        )
        inst = self._instance(spec)
        for method_name in (
            "test_hf_save_load_byte_equal_roundtrip",
            "test_rl_weight_iterator_hf_parity",
            "test_domino_micro_batch_loss_and_grad_parity",
            "test_activation_checkpointing_preserves_cross_layer_carry_grads",
            "test_fsdp2_non_dataclass_hygiene",
            "test_sequence_parallel_matches_single_rank",
            "test_moe_ep_parity",
            "test_dp2ep_parity",
            "test_torch_compile_matches_eager",
            "test_dcp_save_load_roundtrip",
        ):
            assert getattr(inst, method_name)() is None

    def test_custom_hooks_are_invoked(self) -> None:
        # 配置自定义 hook 后，Suite 将 SPEC 传给 hook 执行而不走默认分布式 spawn
        calls: list[str] = []

        def rec(tag: str):
            def hook(spec: SyntheticModelConformanceSpec) -> None:
                assert spec.name == "Hooks"
                calls.append(tag)

            return hook

        spec = SyntheticModelConformanceSpec(
            name="Hooks",
            build_tiny_config=lambda: _TinyMoEConfig(compile_cfg=False),
            build_sample_inputs=_build_sample_inputs,
            sp_check_fn=rec("sp"),
            ep_check_fn=rec("ep"),
            dp2ep_check_fn=rec("dp2ep"),
            compile_check_fn=rec("compile"),
            ac_carry_check_fn=rec("ac_carry"),
            supports_sp=True,
            supports_ep=True,
            supports_dp2ep=True,
            supports_compile=True,
            supports_ac_carry=True,
        )
        inst = self._instance(spec)
        inst.test_sequence_parallel_matches_single_rank()
        inst.test_moe_ep_parity()
        inst.test_dp2ep_parity()
        inst.test_torch_compile_matches_eager()
        inst.test_activation_checkpointing_preserves_cross_layer_carry_grads()
        assert calls == ["sp", "ep", "dp2ep", "compile", "ac_carry"]

    def test_dp2ep_without_hook_uses_default_distributed_gate(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # supports_dp2ep=True 且未配 dp2ep_check_fn 时回落到默认 DP×EP 分布式门禁（不再报缺 hook）
        import xtuner._testing.synthetic_conformance as synthetic_conformance

        calls: list[tuple[str, str]] = []

        def rec_gate(spec: SyntheticModelConformanceSpec, gate: str) -> None:
            calls.append((spec.name, gate))

        monkeypatch.setattr(synthetic_conformance, "_run_distributed_gate", rec_gate)
        spec = SyntheticModelConformanceSpec(
            name="DefaultGate",
            build_tiny_config=lambda: _TinyMoEConfig(compile_cfg=False),
            build_sample_inputs=_build_sample_inputs,
            supports_dp2ep=True,
        )
        inst = self._instance(spec)
        inst.test_dp2ep_parity()
        assert calls == [("DefaultGate", "dp2ep")]

    def test_ac_gate_wraps_real_spec_layers_and_falsifiable(self) -> None:
        # AC 门禁包装 SPEC 模型自身的 .layers：eager 模型未包装、AC 模型层为 Checkpoint 包装；篡改前向 loss 后立即被抓
        seen_wrapped: list[bool] = []

        def tracking_forward(model: Any, seq_ctx: Any, loss_ctx: Any) -> Any:
            has_ckpt = any("Checkpoint" in type(m).__name__ for m in model.layers.values())
            seen_wrapped.append(has_ckpt)
            return model(seq_ctx, loss_ctx)

        inst = self._instance(
            SyntheticModelConformanceSpec(
                name="RealLayersAC",
                build_tiny_config=lambda: _TinyMoEConfig(compile_cfg=False),
                build_sample_inputs=_build_sample_inputs,
                device="cpu",
                ac_rtol=1e-5,
                ac_atol=1e-6,
                forward_fn=tracking_forward,
            )
        )
        inst.test_activation_checkpointing_preserves_cross_layer_carry_grads()
        assert True in seen_wrapped and False in seen_wrapped

        # 可证伪性：只对 AC 包装后的模型实例给 loss 加 1.0，在 ac_rtol=ac_atol=0 严格门禁下必须触发差异断言
        def corrupt_ac_loss(model: Any, seq_ctx: Any, loss_ctx: Any) -> Any:
            out = model(seq_ctx, loss_ctx)
            has_ckpt = any("Checkpoint" in type(m).__name__ for m in model.layers.values())
            return {**out, "loss": out["loss"] + (1.0 if has_ckpt else 0.0)}

        bad_inst = self._instance(
            SyntheticModelConformanceSpec(
                name="RealLayersACStrict",
                build_tiny_config=lambda: _TinyMoEConfig(compile_cfg=False),
                build_sample_inputs=_build_sample_inputs,
                device="cpu",
                ac_rtol=0.0,
                ac_atol=0.0,
                forward_fn=corrupt_ac_loss,
            )
        )
        with pytest.raises(AssertionError):
            bad_inst.test_activation_checkpointing_preserves_cross_layer_carry_grads()

        # 无 .layers 且无 ac_carry_check_fn 的模型显式 AssertionError 要求 hook（不回落玩具 stack）
        class _NoLayersModel(BaseModel):
            def __init__(self) -> None:
                super().__init__(XTunerBaseModelConfig())
                self.w = nn.Linear(8, 8, bias=False)

            def forward(self, seq_ctx: Any, loss_ctx: Any = None) -> dict[str, Any]:
                return {"loss": self.w(torch.ones(1, 8)).sum()}

        no_layers_spec = SyntheticModelConformanceSpec(
            name="NoLayers",
            build_tiny_config=lambda: _NoLayersModel(),
            build_sample_inputs=_build_sample_inputs,
            device="cpu",
        )
        with pytest.raises(AssertionError, match="ac_carry_check_fn"):
            self._instance(no_layers_spec).test_activation_checkpointing_preserves_cross_layer_carry_grads()

        # BaseComposeModel 根无 .layers 时回退 language_model.layers 正常执行
        comp_cfg = _ComposeTinyConfig(
            vision_config=_TinyMoEConfig(compile_cfg=False, hf_prefix="model.v."),
            projector_config=_TinyMoEConfig(compile_cfg=False, hf_prefix="model.p."),
            text_config=_TinyMoEConfig(compile_cfg=False),
        )
        compose_ac_spec = SyntheticModelConformanceSpec(
            name="ComposeLM",
            build_tiny_config=lambda: comp_cfg,
            build_sample_inputs=_build_sample_inputs,
            forward_fn=lambda m, s, l: m.language_model(s, l),
            device="cpu",
            ac_rtol=1e-5,
            ac_atol=1e-6,
        )
        self._instance(compose_ac_spec).test_activation_checkpointing_preserves_cross_layer_carry_grads()

    def test_compose_tower_hf_key_mapping_weight_iterator_parity(self) -> None:
        # 语言塔声明 hf_key_mapping 把 model.* 映射为 model.language_model.*，WeightIterator 与 load_spec_mapping 对齐
        if not torch.cuda.is_available():
            pytest.skip("WeightIterator HF-bucket parity requires CUDA device module")

        def make_cfg() -> _ComposeTinyConfig:
            return _ComposeTinyConfig(
                vision_config=_TinyMoEConfig(compile_cfg=False, hf_prefix="model.vision_tower."),
                projector_config=_TinyMoEConfig(compile_cfg=False, hf_prefix="model.multi_modal_projector."),
                text_config=_TinyMoEConfig(
                    compile_cfg=False,
                    hf_prefix="model.",
                    hf_key_mapping={r"^model\.": "model.language_model."},
                ),
            )

        # 前置确认映射确实改变导出键（使旧 to_hf_key_list 算法在本用例必然失败）
        probe_model = BaseComposeModel(make_cfg())
        probe_model.language_model._notify_weights_rematerialized()
        lang_cio = cast(CheckpointIO, probe_model.language_model.checkpoint_io)
        assert lang_cio is not None
        ls_keys = {k for s in lang_cio.load_spec_mapping.values() for k in s.global_hf_keys}
        raw_keys = {
            k
            for n in probe_model.language_model.state_dict()
            for k in lang_cio.to_hf_key_list(probe_model.language_model._clean_param_name(n))
        }
        assert ls_keys != raw_keys
        assert all(k.startswith("model.language_model.") for k in ls_keys)

        spec = SyntheticModelConformanceSpec(
            name="MappedCompose",
            build_tiny_config=make_cfg,
            build_sample_inputs=_build_sample_inputs,
            device="cpu",
        )
        self._instance(spec).test_rl_weight_iterator_hf_parity()

    def test_ep_gate_with_cpu_spec_device_and_move_device_preference(self) -> None:
        # spec.device="cpu" 但 EP 分片后模型在 CUDA：fully_shard 前已 .to(device) 且输入跟随模型参数设备，前反向梯度等价
        ep_cpu_spec = replace(_FULL_CONFORMANCE_SPEC, device="cpu")
        self._instance(ep_cpu_spec).test_moe_ep_parity()

        # _move_to_model_device 优先参数设备（CUDA 可用时实测 CUDA 参数），参数为空模型回退 spec.device
        if torch.cuda.is_available():
            m_cuda = nn.Linear(4, 4).cuda()
            moved = _move_to_model_device(torch.ones(2, 4), ep_cpu_spec, m_cuda)
            assert moved.device == m_cuda.weight.device
        paramless = nn.Module()
        fallback = _move_to_model_device(torch.ones(2), ep_cpu_spec, paramless)
        assert fallback.device.type == "cpu"

    def test_compile_gate_honors_forward_fn(self) -> None:
        # 编译分支经 _run_model 走 spec.forward_fn（含非平凡 loss 变换），否则编译 loss/梯度会与 eager 不一致而失败
        calls: list[str] = []

        def scaled_forward(model: Any, seq_ctx: Any, loss_ctx: Any) -> Any:
            calls.append("called")
            out = model(seq_ctx, loss_ctx)
            return {**out, "loss": out["loss"] * 3.0 + 0.5}

        spec = SyntheticModelConformanceSpec(
            name="CompileForwardFn",
            build_tiny_config=lambda: _TinyMoEConfig(compile_cfg=False),
            build_sample_inputs=_build_sample_inputs,
            forward_fn=scaled_forward,
            device="cuda" if torch.cuda.is_available() else "cpu",
            supports_compile=True,
            rtol=1e-4,
            atol=1e-5,
        )
        self._instance(spec).test_torch_compile_matches_eager()
        assert len(calls) >= 2  # eager 与 compiled 均调用 forward_fn

    def test_i6_dcp_default_return_and_missing_hook_contract(self) -> None:
        # I6 默认显式不适用返回；supports_dcp_roundtrip=True 缺 dcp_check_fn 报 AssertionError；配 hook 后原样调用
        base_kwargs: dict[str, Any] = dict(
            name="I6",
            build_tiny_config=lambda: _TinyMoEConfig(compile_cfg=False),
            build_sample_inputs=_build_sample_inputs,
        )
        default_suite = self._instance(SyntheticModelConformanceSpec(**base_kwargs))
        assert getattr(default_suite, "test_dcp_save_load_roundtrip")() is None

        with pytest.raises(AssertionError, match="dcp_check_fn"):
            self._instance(
                SyntheticModelConformanceSpec(**base_kwargs, supports_dcp_roundtrip=True)
            ).test_dcp_save_load_roundtrip()

        calls: list[str] = []

        def dcp_hook(spec: SyntheticModelConformanceSpec) -> None:
            calls.append(spec.name)

        self._instance(
            SyntheticModelConformanceSpec(**base_kwargs, supports_dcp_roundtrip=True, dcp_check_fn=dcp_hook)
        ).test_dcp_save_load_roundtrip()
        assert calls == ["I6"]

    def test_m1_fp32_pin_is_actually_verified(self) -> None:
        # M1 正向确认 FP32 钉住参数在 bf16 导出下保 FP32 落盘且精确还原；若保存策略退化为全 bf16 则 M1 立即拦截
        clean_spec = SyntheticModelConformanceSpec(
            name="M1FP32Clean",
            build_tiny_config=lambda: _TinyMoEConfig(compile_cfg=False),
            build_sample_inputs=_build_sample_inputs,
            device="cpu",
        )
        self._instance(clean_spec).test_hf_save_load_byte_equal_roundtrip()

        def build_broken_model() -> _TinyMoEModel:
            model = _TinyMoEConfig(compile_cfg=False).build()
            model.precision = _AlwaysBf16SavePolicy.from_module(model)
            return model

        bad_spec = SyntheticModelConformanceSpec(
            name="M1FP32Broken",
            build_tiny_config=build_broken_model,
            build_sample_inputs=_build_sample_inputs,
            device="cpu",
        )
        with pytest.raises(AssertionError, match="pinned FP32 param"):
            self._instance(bad_spec).test_hf_save_load_byte_equal_roundtrip()

    def test_m1_compose_tower_fp32_pin_persistence(self) -> None:
        # 验证 BaseComposeModel 的 M1 通过 named_towers() 收集各塔 precision.param_names 并经 load_spec_mapping（含 hf_key_mapping）映射到 HF key
        def make_cfg() -> _ComposeTinyConfig:
            return _ComposeTinyConfig(
                vision_config=_TinyMoEConfig(compile_cfg=False, hf_prefix="model.vision_tower."),
                projector_config=_TinyMoEConfig(compile_cfg=False, hf_prefix="model.multi_modal_projector."),
                text_config=_TinyMoEConfig(
                    compile_cfg=False,
                    hf_prefix="model.",
                    hf_key_mapping={r"^model\.": "model.language_model."},
                ),
            )

        probe = BaseComposeModel(make_cfg())
        rt_names, hf_keys = _collect_fp32_pinned_params(probe)
        assert rt_names == {
            "language_model.fp32_scale.weight",
            "vision_tower.fp32_scale.weight",
            "multi_modal_projector.fp32_scale.weight",
        }
        assert "model.language_model.fp32_scale.weight" in hf_keys
        assert rt_names <= set(dict(probe.named_parameters()))

        spec = SyntheticModelConformanceSpec(
            name="ComposeFP32M1",
            build_tiny_config=make_cfg,
            build_sample_inputs=_build_sample_inputs,
            device="cpu",
        )
        self._instance(spec).test_hf_save_load_byte_equal_roundtrip()

    def test_internal_text_samples_honor_caller_seed_for_distinct_domino_micro_batches(self) -> None:
        # 101/102 两个 seed 经 _sample_inputs_with_seed 产出不同 input_ids，证明 Domino 微批不是克隆数据
        model = _TinyMoEConfig(compile_cfg=False).build()
        builder = make_internal_text_samples(vocab_size=64, device="cpu", seq_len=16)
        spec = cast(ModelConformanceSpec, SimpleNamespace(build_sample_inputs=builder, device="cpu"))
        ctx0, _ = _sample_inputs_with_seed(spec, model, seed=101)
        ctx1, _ = _sample_inputs_with_seed(spec, model, seed=102)
        assert ctx0.input_ids is not None and ctx1.input_ids is not None
        assert not torch.equal(ctx0.input_ids, ctx1.input_ids)

    def test_compile_zero_grad_noise_floor_is_scoped(self) -> None:
        # 编译逐参数梯度 atol=1e-6 接受 1.2e-7 vs 1.6e-7 零梯度残差；非零梯度 >1e-2 rel_l2 仍被拒绝
        _assert_rel_l2_close(torch.tensor([1.2e-7]), torch.tensor([1.6e-7]), 1e-2, "zero-grad dust", atol=1e-6)
        with pytest.raises(AssertionError, match="compile grad mismatch"):
            _assert_rel_l2_close(torch.tensor([1.0]), torch.tensor([0.9]), 1e-2, "compile grad mismatch", atol=1e-6)
        with pytest.raises(AssertionError, match="default strict mismatch"):
            _assert_rel_l2_close(torch.tensor([1.0]), torch.tensor([0.9]), 1e-2, "default strict mismatch")
