"""ModelConformanceSpec 与 ModelConformanceSuite 在合成小模型上的自测与契约测试。

TestTinyMoEModelConformance (subclass of ModelConformanceSuite, runs all inherited gates via SPEC only)
    test_hf_save_load_byte_equal_roundtrip  非对称权重 HF save/load/save 字节级一致且 FP32 钉住参数保 FP32 落盘（继承）
    test_rl_weight_iterator_hf_parity  WeightIterator 在 IPC/NCCL/checkpoint_engine 下 HF bucket 与 save_hf 一致（继承，无 CUDA 时跳过）
    test_decoder_layer_fwd_bwd_bitwise_parity_with_hf  配置 build_hf_reference_layer 后单层前反向逐位一致（继承）
    test_domino_micro_batch_loss_and_grad_parity  单批与 Domino 微批 loss/AuxLoss/参数梯度一致（继承）
    test_activation_checkpointing_preserves_cross_layer_carry_grads  SPEC 真实层栈包重入 AC 的 loss 与梯度与 eager 一致（继承）
    test_fsdp2_non_dataclass_hygiene  SequenceContext/StaticMeta 非 dataclass 且 FSDP2 不 replace（继承）
    test_sequence_parallel_matches_single_rank  SP 前向 logits 与聚合参数梯度和单卡一致（继承）
    test_moe_ep_parity  EP 配置下分片前向 loss 与反向聚合参数梯度和 eager 一致（继承）
    test_dp2ep_parity  supports_dp2ep=False 时抛出 SkipTest 由 pytest 记为跳过（继承）
    test_torch_compile_matches_eager  torch.compile 前向 loss 与反向梯度与 eager 一致（继承）
    test_m2_reduced_hf_twin_e2e_oracle_bitwise_fwd_bwd  M2 裁层 HF Twin 在 XTUNER_HF_IMPL=true 下 logits/loss/输入梯度逐位一致（继承）
    test_m3_fsdp2_prod_loss_logits_and_key_param_grads_vs_hf  M3 生产路径多样本 token 加权 loss/logits/关键探针梯度对齐 HF Twin（继承）
    test_dcp_save_load_roundtrip  默认 supports_dcp_roundtrip=False 时 SkipTest（继承）
TestSuiteHooksAndFlags
    test_disabled_flags_skip_cleanly  所有能力开关关闭且未配 M2/M3 hook 时各 test_* 方法抛出 unittest.SkipTest
    test_custom_hooks_are_invoked  配置 sp/ep/dp2ep/compile/ac_carry hook 后 Suite 原样调用 hook
    test_dp2ep_without_hook_fails_fast  supports_dp2ep=True 但未提供 dp2ep_check_fn 时显式报错
    test_hf_reference_layer_gate_and_hygiene_namedtuple  配置 build_hf_reference_layer 后逐位比对前反向，NamedTuple Carry 过 FSDP2 检查
    test_ac_gate_wraps_real_spec_layers_and_falsifiable  AC 门禁包装 SPEC 真实 .layers / language_model.layers、无层栈报错且能抓差异
    test_compose_tower_hf_key_mapping_weight_iterator_parity  塔声明 hf_key_mapping 后按 load_spec_mapping 比对 WeightIterator 导出
    test_ep_gate_with_cpu_spec_device_and_move_device_preference  spec.device=cpu 时 EP 门禁跟随模型参数设备且梯度等价
    test_compile_gate_honors_forward_fn  compile 编译分支同样调用 spec.forward_fn 使 loss 与梯度一致
    test_hf_env_var_unset_raises_skiptest  hf_checkpoint_env_var 已配置但未设置环境变量时抛出 SkipTest 而非传当前目录
    test_m2_env_flag_hook_and_skip_contract  M2 设置 XTUNER_HF_IMPL=true 且异常/正常退出均恢复，无配置时 SkipTest
    test_m3_env_flag_hook_and_skip_contract  M3 设置 XTUNER_HF_IMPL=false 且异常/正常退出均恢复，无配置时 SkipTest
    test_i6_dcp_skip_hook_and_missing_hook_contract  I6 默认跳过、开启缺 hook 报 AssertionError、配 hook 正常调用
    test_m2_and_m3_falsifiable_on_twin_weight_and_probe_grad_perturbation  扰动 Twin 权重或探针梯度必被 M2/M3 拦截
    test_m1_fp32_pin_is_actually_verified  M1 真实校验 FP32 落盘：FP32 策略被破坏时必报 AssertionError
    test_m1_compose_tower_fp32_pin_persistence  M1 经 named_towers() 收集各塔 FP32 钉住参数（含 hf_key_mapping）并保 FP32 落盘
    test_m3_rejects_missing_hf_param_grad  HF Twin 探针 Parameter.grad 为 None 时 M3 报梯度缺失而非用权重兜底
    test_m3_rejects_zero_supervised_tokens  样本全为 IGNORE 标签（监督 token 数为 0）时 M3 拒绝零权重空跑通过
"""

from __future__ import annotations

import os
import unittest
from dataclasses import replace
from typing import Any, NamedTuple, cast

import pytest
import torch
import torch.distributed as dist
import torch.distributed.nn.functional as distF
import torch.nn as nn
import torch.nn.functional as F
from torch.distributed.tensor import DTensor

from xtuner._testing.model_conformance import (
    ModelConformanceSpec,
    ModelConformanceSuite,
    _collect_fp32_pinned_params,
    _move_to_model_device,
)
from xtuner.v1.config import FSDPConfig
from xtuner.v1.data_proto import SequenceContext
from xtuner.v1.model.base import BaseModel, PrecisionPolicy, XTunerBaseModelConfig
from xtuner.v1.model.compose.base import BaseComposeConfig, BaseComposeModel


class _TinyMoELayer(nn.Module):
    """Compile-friendly tiny attention + top-2 routed MoE layer (row-wise experts)."""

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

    def build(self) -> "_TinyMoEModel":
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
        self.config: _TinyMoEConfig = config
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleDict(
            {str(i): _TinyMoELayer(config.hidden_size, config.n_experts) for i in range(config.num_layers)}
        )
        self.norm = nn.LayerNorm(config.hidden_size)
        self.fp32_scale = _FP32Scale(config.hidden_size)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self._init_load_spec()

    def _model_hf_keys(self, key: str) -> list[str]:
        return [self.config.hf_prefix + key]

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


def _build_hf_oracle(hf_dir: Any, layer_idx: int):
    torch.manual_seed(321 + layer_idx)
    hf_layer = nn.Linear(8, 8, bias=False)
    xt_layer = nn.Linear(8, 8, bias=False)
    xt_layer.load_state_dict(hf_layer.state_dict())
    base_x = torch.randn(3, 8)

    def make_args_kwargs():
        return ((base_x.clone().requires_grad_(True),), {})

    return hf_layer, xt_layer, make_args_kwargs


class _TinyHFBackbone(nn.Module):
    def __init__(self, config: _TinyMoEConfig) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList(
            [_TinyMoELayer(config.hidden_size, config.n_experts) for _ in range(config.num_layers)]
        )
        self.norm = nn.LayerNorm(config.hidden_size)
        self.fp32_scale = nn.Parameter(torch.ones(config.hidden_size))


class _TinyMoEHFTwin(nn.Module):
    """独立 HF 参数命名空间（model.* 与顶层 lm_head.*）的参考 Twin，计算顺序与 XT 模型一致。"""

    def __init__(self, config: _TinyMoEConfig) -> None:
        super().__init__()
        self.config = config
        self.model = _TinyHFBackbone(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

    def forward_loss(self, inputs_embeds: torch.Tensor, labels: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = inputs_embeds
        layer_probs: list[torch.Tensor] = []
        for layer in self.model.layers:
            h, probs = layer(h)
            layer_probs.append(probs.reshape(-1, self.config.n_experts))
        h = self.model.norm(h) * self.model.fp32_scale
        logits = self.lm_head(h)
        balancing_loss = _tiny_balancing_loss(layer_probs, self.config.n_experts)
        ce_loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]).float(), labels.reshape(-1))
        return logits, ce_loss + 0.05 * balancing_loss


_TWIN_PROBES: tuple[str | tuple[str, str], ...] = (
    ("layers.0.q_proj.weight", "model.layers.0.q_proj.weight"),
    ("layers.1.experts.0.weight", "model.layers.1.experts.0.weight"),
    ("fp32_scale.weight", "model.fp32_scale"),
    "lm_head.weight",
)


def _twin_make_samples() -> list[tuple[SequenceContext, torch.Tensor]]:
    # 两条长度与监督 token 数不同的样本（5 个 vs 2 个非 IGNORE 标签），让 token 加权权重非均匀且每次返回独立新张量
    raw = [
        ([3, 5, 7, 2, 11, 13, 17, 19], [-100, 5, -100, 2, 11, -100, 13, 19]),
        ([4, 6, 8, 10, 12, 14], [-100, -100, -100, 10, -100, 14]),
    ]
    samples: list[tuple[SequenceContext, torch.Tensor]] = []
    for idx, (ids, lbl) in enumerate(raw):
        input_ids = torch.tensor([ids], dtype=torch.long)
        labels = torch.tensor([lbl], dtype=torch.long)
        seq_len = len(ids)
        embeds = torch.sin(torch.arange(seq_len * 16, dtype=torch.float32).reshape(1, seq_len, 16) * 0.17 + idx + 0.3)
        cu = torch.tensor([0, seq_len], dtype=torch.int32)
        seq_ctx = SequenceContext(
            input_ids=cast(torch.LongTensor, input_ids),
            inputs_embeds=cast(torch.FloatTensor, embeds.detach().clone().requires_grad_(True)),
            cu_seq_lens_q=cast(torch.IntTensor, cu),
            cu_seq_lens_k=cast(torch.IntTensor, cu),
            max_length_q=seq_len,
            max_length_k=seq_len,
            num_padding=0,
        )
        samples.append((seq_ctx, labels))
    return samples


def _build_tiny_twin(
    *, mutate_weight: bool = False, corrupt_probe_grad: bool = False, drop_probe_grad: bool = False
) -> tuple[Any, Any, Any]:
    cfg = _TinyMoEConfig(compile_cfg=False)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(1234)
        xt_model = cfg.build()
        hf_model = _TinyMoEHFTwin(cfg)

    def xt_to_hf_key(key: str) -> str:
        if key.startswith("lm_head."):
            return key
        if key == "fp32_scale.weight":
            return "model.fp32_scale"
        return f"model.{key}"

    hf_state = {xt_to_hf_key(k): v.detach().clone() for k, v in xt_model.state_dict().items()}
    hf_model.load_state_dict(hf_state, strict=True)
    if mutate_weight:
        with torch.no_grad():
            # 放大 3 倍确保同时超出 M2 逐位容差与 M3 3%~6% 容差
            hf_model.lm_head.weight.mul_(3.0)

    def hf_twin_runner(sample_in: Any, sample_target: torch.Tensor) -> dict[str, Any]:
        hf_model.zero_grad(set_to_none=True)
        src_emb = sample_in.inputs_embeds if isinstance(sample_in, SequenceContext) else sample_in["inputs_embeds"]
        assert src_emb is not None
        hf_emb = src_emb.detach().clone().requires_grad_(True)
        logits, loss = hf_model.forward_loss(hf_emb, sample_target)
        loss.backward()
        if corrupt_probe_grad:
            # 只篡改 HF 侧一个探针参数的梯度（不改前向数值），专测 M3 参数梯度相对 L2 门禁本身
            layer0 = cast(_TinyMoELayer, hf_model.model.layers[0])
            grad = layer0.q_proj.weight.grad
            assert grad is not None
            with torch.no_grad():
                grad.add_(0.5)
        if drop_probe_grad:
            # 模拟 HF Twin 漏回传探针参数梯度：将 nn.Parameter.grad 置 None，检验 M3 缺失梯度必须报错
            layer0 = cast(_TinyMoELayer, hf_model.model.layers[0])
            layer0.q_proj.weight.grad = None
        return {
            "logits": logits.detach(),
            "loss": loss.detach(),
            "inputs_embeds": hf_emb,
            "params": dict(hf_model.named_parameters()),
        }

    return hf_twin_runner, xt_model, _twin_make_samples


class _AlwaysBf16SavePolicy(PrecisionPolicy):
    """故意忽略 fp32_param_names 落盘 FP32 约定的测试策略，用于证明 M1 的 FP32 落盘断言可证伪。"""

    def save_dtype(self, name: str, runtime_dtype: torch.dtype, *, is_buffer: bool) -> torch.dtype:
        if is_buffer:
            return runtime_dtype
        return torch.bfloat16


_HAS_CUDA = torch.cuda.is_available()

_FULL_CONFORMANCE_SPEC = ModelConformanceSpec(
    name="TinySyntheticMoE",
    build_tiny_config=lambda: _TinyMoEConfig(compile_cfg=False),
    build_sample_inputs=_build_sample_inputs,
    device="cuda" if _HAS_CUDA else "cpu",
    build_hf_reference_layer=_build_hf_oracle,
    build_reduced_hf_twin=lambda: _build_tiny_twin(),
    key_grad_probe_names=_TWIN_PROBES,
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


class TestTinyMoEModelConformance(ModelConformanceSuite):
    """纯继承 ModelConformanceSuite 并在 tiny MoE 模型上执行全部继承门禁（仅声明 SPEC，零覆写）。"""

    SPEC = _FULL_CONFORMANCE_SPEC


class TestSuiteHooksAndFlags:
    """ModelConformanceSpec 开关与可插拔 hook 的分支契约。"""

    def _instance(self, spec: ModelConformanceSpec) -> ModelConformanceSuite:
        cls = type("_BoundSuite", (ModelConformanceSuite,), {"SPEC": spec})
        return cls()

    def test_disabled_flags_skip_cleanly(self) -> None:
        # 所有 supports_* 关闭且 M2/M3 未配 hook/twin 时，对应门禁方法均抛出 unittest.SkipTest
        spec = ModelConformanceSpec(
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
            "test_decoder_layer_fwd_bwd_bitwise_parity_with_hf",
            "test_domino_micro_batch_loss_and_grad_parity",
            "test_activation_checkpointing_preserves_cross_layer_carry_grads",
            "test_fsdp2_non_dataclass_hygiene",
            "test_sequence_parallel_matches_single_rank",
            "test_moe_ep_parity",
            "test_dp2ep_parity",
            "test_torch_compile_matches_eager",
            "test_m2_reduced_hf_twin_e2e_oracle_bitwise_fwd_bwd",
            "test_m3_fsdp2_prod_loss_logits_and_key_param_grads_vs_hf",
            "test_dcp_save_load_roundtrip",
        ):
            with pytest.raises(unittest.SkipTest):
                getattr(inst, method_name)()

    def test_custom_hooks_are_invoked(self) -> None:
        # 配置自定义 hook 后，Suite 将 SPEC 传给 hook 执行而不走默认分布式 spawn
        calls: list[str] = []

        def rec(tag: str):
            def hook(spec: ModelConformanceSpec) -> None:
                assert spec.name == "Hooks"
                calls.append(tag)

            return hook

        spec = ModelConformanceSpec(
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

    def test_dp2ep_without_hook_fails_fast(self) -> None:
        # supports_dp2ep=True 但未配 dp2ep_check_fn 时显式 AssertionError（杜绝假接缝静默通过）
        spec = ModelConformanceSpec(
            name="MissingHook",
            build_tiny_config=lambda: _TinyMoEConfig(compile_cfg=False),
            build_sample_inputs=_build_sample_inputs,
            supports_dp2ep=True,
        )
        inst = self._instance(spec)
        with pytest.raises(AssertionError, match="dp2ep_check_fn"):
            inst.test_dp2ep_parity()

    def test_hf_reference_layer_gate_and_hygiene_namedtuple(
        self, tmp_path: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # build_hf_reference_layer 配置后执行逐位前反向门禁；hf_checkpoint_env_var 存在时解析真实目录传入工厂
        seen_dirs: list[str] = []

        def factory(hf_dir: Any, idx: int):
            seen_dirs.append(str(hf_dir))
            return _build_hf_oracle(hf_dir, idx)

        monkeypatch.setenv("XTUNER_TEST_FAKE_HF_DIR", str(tmp_path))
        spec = ModelConformanceSpec(
            name="Oracle",
            build_tiny_config=lambda: _TinyMoEConfig(compile_cfg=False),
            build_sample_inputs=_build_sample_inputs,
            build_hf_reference_layer=factory,
            hf_checkpoint_env_var="XTUNER_TEST_FAKE_HF_DIR",
            build_extra_hygiene_samples=lambda: [_CarrySample(torch.ones(2, 2), torch.ones(2, 2))],
        )
        inst = self._instance(spec)
        inst.test_decoder_layer_fwd_bwd_bitwise_parity_with_hf()
        assert seen_dirs == [str(tmp_path)]
        inst.test_fsdp2_non_dataclass_hygiene()

    def test_ac_gate_wraps_real_spec_layers_and_falsifiable(self) -> None:
        # AC 门禁包装 SPEC 模型自身的 .layers：eager 模型未包装、AC 模型层为 Checkpoint 包装；篡改前向 loss 后立即被抓
        seen_wrapped: list[bool] = []

        def tracking_forward(model: Any, seq_ctx: Any, loss_ctx: Any) -> Any:
            has_ckpt = any("Checkpoint" in type(m).__name__ for m in model.layers.values())
            seen_wrapped.append(has_ckpt)
            return model(seq_ctx, loss_ctx)

        inst = self._instance(
            ModelConformanceSpec(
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
            ModelConformanceSpec(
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

            def _model_hf_keys(self, key: str) -> list[str]:
                return [key]

            def forward(self, seq_ctx: Any, loss_ctx: Any = None) -> dict[str, Any]:
                return {"loss": self.w(torch.ones(1, 8)).sum()}

        no_layers_spec = ModelConformanceSpec(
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
        compose_ac_spec = ModelConformanceSpec(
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
        probe_model.language_model._init_load_spec()
        ls_keys = {k for s in probe_model.language_model.load_spec_mapping.values() for k in s.global_hf_keys}
        raw_keys = {
            k
            for n in probe_model.language_model.state_dict()
            for k in probe_model.language_model.to_hf_key_list(probe_model.language_model._clean_param_name(n))
        }
        assert ls_keys != raw_keys
        assert all(k.startswith("model.language_model.") for k in ls_keys)

        spec = ModelConformanceSpec(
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

        spec = ModelConformanceSpec(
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

    def test_hf_env_var_unset_raises_skiptest(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # 配置了 hf_checkpoint_env_var 但环境变量未设置或为空 -> SkipTest 且不调用工厂；设置后正常执行
        env_name = "XTUNER_STAGE1C_UNSET_HF_ENV"
        monkeypatch.delenv(env_name, raising=False)
        calls: list[str] = []

        def factory(hf_dir: Any, idx: int) -> Any:
            calls.append(str(hf_dir))
            return _build_hf_oracle(hf_dir, idx)

        spec = ModelConformanceSpec(
            name="EnvOracle",
            build_tiny_config=lambda: _TinyMoEConfig(compile_cfg=False),
            build_sample_inputs=_build_sample_inputs,
            build_hf_reference_layer=factory,
            hf_checkpoint_env_var=env_name,
        )
        inst = self._instance(spec)
        with pytest.raises(unittest.SkipTest):
            inst.test_decoder_layer_fwd_bwd_bitwise_parity_with_hf()
        assert calls == []
        monkeypatch.setenv(env_name, "")
        with pytest.raises(unittest.SkipTest):
            inst.test_decoder_layer_fwd_bwd_bitwise_parity_with_hf()
        assert calls == []

    def test_m2_env_flag_hook_and_skip_contract(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # M2 执行 hook 期间 XTUNER_HF_IMPL 为 true，正常或异常返回后恢复原环境变量；缺配置时干净 SkipTest
        monkeypatch.delenv("XTUNER_HF_IMPL", raising=False)
        base_kwargs: dict[str, Any] = dict(
            name="M2Hook",
            build_tiny_config=lambda: _TinyMoEConfig(compile_cfg=False),
            build_sample_inputs=_build_sample_inputs,
        )
        inst = self._instance(ModelConformanceSpec(**base_kwargs))
        with pytest.raises(unittest.SkipTest):
            inst.test_m2_reduced_hf_twin_e2e_oracle_bitwise_fwd_bwd()
        assert "XTUNER_HF_IMPL" not in os.environ

        seen: list[tuple[str | None, bool]] = []

        def ok_hook(spec: ModelConformanceSpec) -> None:
            seen.append((os.environ.get("XTUNER_HF_IMPL"), spec.name == "M2Hook"))

        monkeypatch.setenv("XTUNER_HF_IMPL", "false")
        self._instance(
            ModelConformanceSpec(**base_kwargs, m2_check_fn=ok_hook)
        ).test_m2_reduced_hf_twin_e2e_oracle_bitwise_fwd_bwd()
        assert seen == [("true", True)]
        assert os.environ.get("XTUNER_HF_IMPL") == "false"

        def raising_hook(spec: ModelConformanceSpec) -> None:
            assert os.environ.get("XTUNER_HF_IMPL") == "true"
            raise RuntimeError("m2 boom")

        monkeypatch.delenv("XTUNER_HF_IMPL", raising=False)
        with pytest.raises(RuntimeError, match="m2 boom"):
            self._instance(
                ModelConformanceSpec(**base_kwargs, m2_check_fn=raising_hook)
            ).test_m2_reduced_hf_twin_e2e_oracle_bitwise_fwd_bwd()
        assert "XTUNER_HF_IMPL" not in os.environ

    def test_m3_env_flag_hook_and_skip_contract(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # M3 执行 hook 期间 XTUNER_HF_IMPL 为 false，正常或异常返回后恢复原环境变量；缺配置时干净 SkipTest
        monkeypatch.setenv("XTUNER_HF_IMPL", "true")
        base_kwargs: dict[str, Any] = dict(
            name="M3Hook",
            build_tiny_config=lambda: _TinyMoEConfig(compile_cfg=False),
            build_sample_inputs=_build_sample_inputs,
        )
        inst = self._instance(ModelConformanceSpec(**base_kwargs))
        with pytest.raises(unittest.SkipTest):
            inst.test_m3_fsdp2_prod_loss_logits_and_key_param_grads_vs_hf()
        assert os.environ.get("XTUNER_HF_IMPL") == "true"

        seen: list[tuple[str | None, bool]] = []

        def ok_hook(spec: ModelConformanceSpec) -> None:
            seen.append((os.environ.get("XTUNER_HF_IMPL"), spec.name == "M3Hook"))

        self._instance(
            ModelConformanceSpec(**base_kwargs, m3_check_fn=ok_hook)
        ).test_m3_fsdp2_prod_loss_logits_and_key_param_grads_vs_hf()
        assert seen == [("false", True)]
        assert os.environ.get("XTUNER_HF_IMPL") == "true"

        def raising_hook(spec: ModelConformanceSpec) -> None:
            assert os.environ.get("XTUNER_HF_IMPL") == "false"
            raise RuntimeError("m3 boom")

        monkeypatch.delenv("XTUNER_HF_IMPL", raising=False)
        with pytest.raises(RuntimeError, match="m3 boom"):
            self._instance(
                ModelConformanceSpec(**base_kwargs, m3_check_fn=raising_hook)
            ).test_m3_fsdp2_prod_loss_logits_and_key_param_grads_vs_hf()
        assert "XTUNER_HF_IMPL" not in os.environ

    def test_i6_dcp_skip_hook_and_missing_hook_contract(self) -> None:
        # I6 默认 SkipTest；supports_dcp_roundtrip=True 缺 dcp_check_fn 报 AssertionError；配 hook 后原样调用
        base_kwargs: dict[str, Any] = dict(
            name="I6",
            build_tiny_config=lambda: _TinyMoEConfig(compile_cfg=False),
            build_sample_inputs=_build_sample_inputs,
        )
        with pytest.raises(unittest.SkipTest):
            self._instance(ModelConformanceSpec(**base_kwargs)).test_dcp_save_load_roundtrip()

        with pytest.raises(AssertionError, match="dcp_check_fn"):
            self._instance(
                ModelConformanceSpec(**base_kwargs, supports_dcp_roundtrip=True)
            ).test_dcp_save_load_roundtrip()

        calls: list[str] = []

        def dcp_hook(spec: ModelConformanceSpec) -> None:
            calls.append(spec.name)

        self._instance(
            ModelConformanceSpec(**base_kwargs, supports_dcp_roundtrip=True, dcp_check_fn=dcp_hook)
        ).test_dcp_save_load_roundtrip()
        assert calls == ["I6"]

    def test_m2_and_m3_falsifiable_on_twin_weight_and_probe_grad_perturbation(self) -> None:
        # 正向基线真实跑通 M2/M3；扰动 Twin 权重后 M2 与 M3 均报 AssertionError；仅扰动探针梯度时 M3 也必报 AssertionError
        base_kwargs: dict[str, Any] = dict(
            name="TwinFalsify",
            build_tiny_config=lambda: _TinyMoEConfig(compile_cfg=False),
            build_sample_inputs=_build_sample_inputs,
            device="cpu",
            key_grad_probe_names=_TWIN_PROBES,
        )
        good = self._instance(ModelConformanceSpec(**base_kwargs, build_reduced_hf_twin=lambda: _build_tiny_twin()))
        good.test_m2_reduced_hf_twin_e2e_oracle_bitwise_fwd_bwd()
        good.test_m3_fsdp2_prod_loss_logits_and_key_param_grads_vs_hf()

        bad_weight = self._instance(
            ModelConformanceSpec(**base_kwargs, build_reduced_hf_twin=lambda: _build_tiny_twin(mutate_weight=True))
        )
        with pytest.raises(AssertionError):
            bad_weight.test_m2_reduced_hf_twin_e2e_oracle_bitwise_fwd_bwd()
        with pytest.raises(AssertionError):
            bad_weight.test_m3_fsdp2_prod_loss_logits_and_key_param_grads_vs_hf()

        bad_grad = self._instance(
            ModelConformanceSpec(
                **base_kwargs, build_reduced_hf_twin=lambda: _build_tiny_twin(corrupt_probe_grad=True)
            )
        )
        # 仅参数探针梯度被篡改、前向完全未变：M2（前向+输入梯度）仍过，M3（参数探针梯度）必须抓出
        bad_grad.test_m2_reduced_hf_twin_e2e_oracle_bitwise_fwd_bwd()
        with pytest.raises(AssertionError, match="relative L2"):
            bad_grad.test_m3_fsdp2_prod_loss_logits_and_key_param_grads_vs_hf()

    def test_m1_fp32_pin_is_actually_verified(self) -> None:
        # M1 正向确认 FP32 钉住参数在 bf16 导出下保 FP32 落盘且精确还原；若保存策略退化为全 bf16 则 M1 立即拦截
        clean_spec = ModelConformanceSpec(
            name="M1FP32Clean",
            build_tiny_config=lambda: _TinyMoEConfig(compile_cfg=False),
            build_sample_inputs=_build_sample_inputs,
            device="cpu",
        )
        self._instance(clean_spec).test_hf_save_load_byte_equal_roundtrip()

        def build_broken_model() -> _TinyMoEModel:
            model = _TinyMoEConfig(compile_cfg=False).build()
            model.precision = _AlwaysBf16SavePolicy(model)
            return model

        bad_spec = ModelConformanceSpec(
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

        spec = ModelConformanceSpec(
            name="ComposeFP32M1",
            build_tiny_config=make_cfg,
            build_sample_inputs=_build_sample_inputs,
            device="cpu",
        )
        self._instance(spec).test_hf_save_load_byte_equal_roundtrip()

    def test_m3_rejects_missing_hf_param_grad(self) -> None:
        # HF Twin 探针 nn.Parameter.grad 为 None 时 M3 必须报梯度缺失 AssertionError，严禁回退用权重张量冒充梯度
        spec = ModelConformanceSpec(
            name="M3MissingHFGrad",
            build_tiny_config=lambda: _TinyMoEConfig(compile_cfg=False),
            build_sample_inputs=_build_sample_inputs,
            device="cpu",
            key_grad_probe_names=_TWIN_PROBES,
            build_reduced_hf_twin=lambda: _build_tiny_twin(drop_probe_grad=True),
        )
        with pytest.raises(AssertionError, match="grad missing"):
            self._instance(spec).test_m3_fsdp2_prod_loss_logits_and_key_param_grads_vs_hf()

    def test_m3_rejects_zero_supervised_tokens(self) -> None:
        # 所有样本 labels 全为 IGNORE（监督 token 数为 0）时 M3 立即报 AssertionError，拒绝零权重空跑通过
        def make_all_ignore_samples() -> list[tuple[SequenceContext, torch.Tensor]]:
            return [(s, torch.full_like(lbl, -100)) for s, lbl in _twin_make_samples()]

        def build_zero_token_twin() -> tuple[Any, Any, Any]:
            hf_runner, xt_model, _ = _build_tiny_twin()
            return hf_runner, xt_model, make_all_ignore_samples

        spec = ModelConformanceSpec(
            name="M3ZeroTokens",
            build_tiny_config=lambda: _TinyMoEConfig(compile_cfg=False),
            build_sample_inputs=_build_sample_inputs,
            device="cpu",
            key_grad_probe_names=_TWIN_PROBES,
            build_reduced_hf_twin=build_zero_token_twin,
        )
        with pytest.raises(AssertionError, match="at least one supervised token"):
            self._instance(spec).test_m3_fsdp2_prod_loss_logits_and_key_param_grads_vs_hf()
