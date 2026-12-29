"""Compose 小模型 ``SyntheticModelConformanceSuite`` 端到端门禁、跨流接缝与 harness 加固测试。

- TestComposeMoEConformance 继承 SyntheticModelConformanceSuite 门禁在合成小模型上端到端验证（M1/M2/M3/I2/I4/I5/I6）
- TestCrossStreamSeams
  - test_sp_broadcast_extras_matches_single_rank_forward follower 原本为 None 时经 NCCL broadcast_batch 拿到完整 extras，SP 切分后聚合 logits 与单卡参考一致
  - test_inputs_embeds_priority_keeps_input_ids 同时给 input_ids 与 inputs_embeds 时 compose 主干用 inputs_embeds 且不改写 input_ids，并验证 extras/router 梯度
- TestConformanceHarnessHardening
  - test_module_import_does_not_mutate_cuda_stream_or_histc 子进程无卡导入模块后 torch.cuda.Stream 与 torch.histc 身份不变
  - test_m1_exempt_key_enforces_finite_and_close_values M1 豁免键对 NaN 与大偏差报错、对接近有限值通过
  - test_tier2_distributed_worker_requires_cuda_without_gloo_fallback 无 CUDA 时 Tier-2 分布式门禁与 worker 立即 RuntimeError，绝不 spawn/退回 Gloo
"""

from __future__ import annotations

import contextlib
import os
import socket
import subprocess
import sys
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn
from torch.distributed.device_mesh import DeviceMesh, init_device_mesh

from xtuner._testing.model_conformance import (
    _assert_m1_source_parity,
    _dist_worker_entry,
    _run_distributed_gate,
)
from xtuner._testing.synthetic_conformance import SyntheticModelConformanceSpec, SyntheticModelConformanceSuite
from xtuner.v1.data_proto import DeepStackExtra, SequenceContext
from xtuner.v1.model.qwen3 import Qwen3MoE, Qwen3MoEConfig
from xtuner.v1.model_core.base import BaseModel, XTunerBaseModelConfig
from xtuner.v1.model_core.compose import BaseComposeConfig, BaseComposeModel
from xtuner.v1.model_core.moe import MoEConfig
from xtuner.v1.model_core.stack_hooks import StackHooks
from xtuner.v1.model_hf import bind_hf_checkpoint_io
from xtuner.v1.module import RMSNorm
from xtuner.v1.module.attention import MHAConfig
from xtuner.v1.module.router import GreedyRouterConfig, RouterResults
from xtuner.v1.module_core.decoder_layer.moe_ffn import (
    LayerForwardOutput,
    MoEFFN,
    MoEFFNConfig,
    PreMLPStep,
    forward_domino_moe_layer,
)
from xtuner.v1.train.sp_batch_broadcast import broadcast_batch


_HIDDEN = 32
_VOCAB = 64
_SEQ_LEN = 16
_VIS_POSITIONS = (2, 5, 10, 13)


class _DummyStream:
    """CPU 无卡环境下替代 torch.cuda.Stream 的外部 CUDA 运行时边界桩。"""

    def __init__(self, *args: Any, **kwargs: Any) -> None: ...


_ORIG_HISTC = torch.histc


def _cpu_safe_histc(input: torch.Tensor, bins: int = 100, min: float = 0, max: float = 0) -> torch.Tensor:
    if input.device.type == "cpu" and not input.is_floating_point():
        return torch.bincount(input.reshape(-1).long(), minlength=bins).to(torch.float32)[:bins]
    return _ORIG_HISTC(input, bins=bins, min=min, max=max)


@pytest.fixture
def cpu_moe_runtime_patch(monkeypatch: pytest.MonkeyPatch) -> None:
    """Scoped CPU-only MoE runtime shims (never mutate torch at module import time)."""
    if torch.cuda.is_available():
        return
    monkeypatch.setattr(torch.cuda, "Stream", _DummyStream)
    monkeypatch.setattr(torch, "histc", _cpu_safe_histc)


@contextlib.contextmanager
def _cpu_forward_compat() -> Any:
    # mp.spawn 子进程会重新导入模块但不执行 pytest fixture：仅在无卡前向作用域内补齐 histc(int64) 语义。
    if torch.cuda.is_available():
        yield
        return
    with patch("torch.histc", _cpu_safe_histc):
        yield


class _DeepStackSPExtra(DeepStackExtra):
    """Allow SP split for local DeepStack inputs (DeepStackExtra default forbids SP>1 pass-through)."""

    def split_sp(self, sp_mesh: DeviceMesh, *, pad_len: int) -> _DeepStackSPExtra:
        seq_len = self.visual_pos_masks.shape[-1]
        shard_size = (seq_len + pad_len) // sp_mesh.size()
        start = shard_size * sp_mesh.get_local_rank()
        end = start + shard_size
        mask = self.visual_pos_masks
        if pad_len > 0:
            mask = torch.nn.functional.pad(mask, (0, pad_len), value=False)
        local_mask = mask[..., start:end].contiguous()
        row_start = int(mask[..., :start].sum().item())
        row_end = row_start + int(local_mask.sum().item())
        return type(self)(
            visual_embeds=[v[row_start:row_end] for v in self.visual_embeds],
            visual_pos_masks=local_mask,
        )


class _ComposeMoEMoEFFNLayer(nn.Module):
    """Minimal attention + layer.mlp=MoEFFN(router_weight_in_activation=True) decoder layer."""

    def __init__(self, config: MoEConfig, layer_idx: int) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.self_attn = config.attention.build(
            hidden_size=config.hidden_size,
            layer_idx=layer_idx,
            generate_config=config.generate_config,
            rope_scaling_cfg=config.rope_scaling_cfg,
            layer_type="full_attention",
            float8_cfg=None,
        )
        self.post_attention_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.mlp: MoEFFN = MoEFFNConfig(
            hidden_size=config.hidden_size,
            moe_intermediate_size=config.moe_intermediate_size,
            n_routed_experts=config.n_routed_experts,
            num_experts_per_tok=config.num_experts_per_tok,
            n_shared_experts=0,
            router_config=cast(Any, config.router),
            router_weight_in_activation=True,
        ).build(layer_idx=layer_idx)

    def _before_mlp(
        self, h: torch.Tensor, *, seq_ctx: SequenceContext, pos_emb: Any, layer_ctx: Any = None
    ) -> PreMLPStep[torch.Tensor]:
        attn_out = self.self_attn(
            self.input_layernorm(h), position_embeddings=pos_emb, seq_ctx=seq_ctx
        ).projected_output
        h_post = h + attn_out
        ffn_in = self.post_attention_layernorm(h_post)
        return PreMLPStep(ffn_input=ffn_in, state=h_post)

    def _after_mlp(self, out: Any, rr: RouterResults, step: PreMLPStep[torch.Tensor]) -> LayerForwardOutput:
        return LayerForwardOutput(hidden_states=step.state + out, router_results=rr)

    def forward(
        self,
        hidden_states: torch.Tensor | list[torch.Tensor],
        *,
        seq_ctx: SequenceContext | list[SequenceContext],
        position_embeddings: Any,
        layer_ctx: Any = None,
    ) -> Any:
        if isinstance(hidden_states, list):
            assert isinstance(seq_ctx, list)
            pos_list = (
                position_embeddings
                if isinstance(position_embeddings, list)
                else [position_embeddings] * len(hidden_states)
            )
            return forward_domino_moe_layer(
                self.mlp,
                hidden_states,
                seq_ctx_list=seq_ctx,
                position_embeddings_list=pos_list,
                before_mlp=self._before_mlp,
                after_mlp=self._after_mlp,
                layer_ctx_list=layer_ctx,
            )
        assert isinstance(seq_ctx, SequenceContext)
        step = self._before_mlp(hidden_states, seq_ctx=seq_ctx, pos_emb=position_embeddings)
        out, rr = self.mlp(step.ffn_input, seq_ctx)
        return self._after_mlp(out, rr, step)


class _TestDeepStackHooks(StackHooks[DeepStackExtra, None]):
    """测试局部 DeepStack 钩子：从 extras["deepstack"] 读取视觉嵌入并按层注入 hidden_states。"""

    def before_stack(self, hidden_states: torch.Tensor, seq_ctx: SequenceContext):
        return hidden_states, seq_ctx.get_extra("deepstack", DeepStackExtra), None

    def after_layer(
        self, layer_idx: int, hidden_states: torch.Tensor, layer_out: LayerForwardOutput, static_meta: Any, carry: Any
    ) -> tuple[torch.Tensor, None]:
        if static_meta is not None and layer_idx < len(static_meta.visual_embeds):
            mask = static_meta.visual_pos_masks.to(device=hidden_states.device)
            emb = static_meta.visual_embeds[layer_idx].to(device=hidden_states.device, dtype=hidden_states.dtype)
            hidden_states[mask, :] = hidden_states[mask, :].clone() + emb
        return hidden_states, carry


class _ComposeMoETextConfig(Qwen3MoEConfig):
    def build(self) -> _ComposeMoETextMoE:
        return _ComposeMoETextMoE(self)


class _ComposeMoETextMoE(Qwen3MoE):
    """Qwen3MoE with MoEFFN layers and local _TestDeepStackHooks reading extras["deepstack"]."""

    def build_layers(self, config: MoEConfig) -> nn.ModuleDict:  # type: ignore[override]
        return nn.ModuleDict({str(i): _ComposeMoEMoEFFNLayer(config, i) for i in range(config.num_hidden_layers)})

    def _build_stack_hooks(self) -> StackHooks[Any, Any]:
        return _TestDeepStackHooks()


class _ComposeMoETowerConfig(XTunerBaseModelConfig):
    hidden_size: int = _HIDDEN
    hf_prefix: str = "model."
    nested_tanh: bool = False

    def build(self) -> _ComposeMoETower:
        return _ComposeMoETower(self)


class _ComposeMoEVisionConfig(_ComposeMoETowerConfig):
    hf_prefix: str = "model.visual."
    nested_tanh: bool = True


class _ComposeMoEProjectorConfig(_ComposeMoETowerConfig):
    hf_prefix: str = "model.multi_modal_projector."


class _ComposeMoETower(BaseModel):
    """vision/projector 塔复用两层线性前向，并由配置声明各自 HF 键前缀与 tanh 嵌套层数。"""

    config: _ComposeMoETowerConfig

    def __init__(self, config: _ComposeMoETowerConfig) -> None:
        super().__init__(config)
        bind_hf_checkpoint_io(self)
        self.fc1 = nn.Linear(config.hidden_size, config.hidden_size, bias=False)
        self.fc2 = nn.Linear(config.hidden_size, config.hidden_size, bias=False)
        self._init_load_spec()

    def _model_hf_keys(self, key: str) -> list[str]:
        return [self.config.hf_prefix + key]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        inner = torch.tanh(self.fc1(x))
        return torch.tanh(self.fc2(inner)) if self.config.nested_tanh else self.fc2(inner)


class _ComposeMoEComposeConfig(BaseComposeConfig):
    vision_config: _ComposeMoEVisionConfig
    projector_config: _ComposeMoEProjectorConfig
    text_config: _ComposeMoETextConfig

    def build(self) -> _ComposeMoEComposeModel:
        return _ComposeMoEComposeModel(self)


class _ComposeMoEComposeModel(BaseComposeModel):
    """Compose VLM wiring vision/projector into inputs_embeds and DeepStack extras into language_model."""

    def _merge_inputs_embeds(self, seq_ctx: SequenceContext) -> torch.Tensor:
        lang: Any = self.language_model
        vis: Any = self.vision_tower
        proj: Any = self.multi_modal_projector
        assert vis is not None and proj is not None
        if seq_ctx.inputs_embeds is not None:
            base = seq_ctx.inputs_embeds.clone()
        else:
            assert seq_ctx.input_ids is not None
            base = lang.embed_tokens(seq_ctx.input_ids)
        extra = seq_ctx.get_extra("deepstack", DeepStackExtra)
        if extra is not None:
            local_mask = extra.visual_pos_masks.to(device=base.device)
            vis_in = base[local_mask]
            if vis_in.shape[0] == 0:
                return self.attach_zero_dummy_visual(base, lambda: proj(vis(base.new_zeros(1, _HIDDEN))).sum())
            vis_feat = proj(vis(vis_in.to(dtype=base.dtype))).to(dtype=base.dtype)
            base[local_mask] = base[local_mask] + vis_feat
        return base

    def forward(self, seq_ctx: SequenceContext | list[SequenceContext], loss_ctx: Any = None) -> dict[str, Any]:
        if isinstance(seq_ctx, list):
            seqs = [s.copy(inputs_embeds=self._merge_inputs_embeds(s)) for s in seq_ctx]
            out = self.language_model(seqs, loss_ctx)
        else:
            merged = self._merge_inputs_embeds(seq_ctx)
            out = self.language_model(seq_ctx.copy(inputs_embeds=merged), loss_ctx)
        logits = out.logits
        return {"logits": logits} if out.loss is None else {"logits": logits, "loss": out.loss}


def _make_compose_config() -> _ComposeMoEComposeConfig:
    text_cfg = _ComposeMoETextConfig(  # type: ignore[call-arg]
        vocab_size=_VOCAB,
        max_position_embeddings=64,
        pad_token_id=0,
        bos_token_id=0,
        eos_token_id=1,
        num_hidden_layers=2,
        hidden_size=_HIDDEN,
        intermediate_size=64,
        rms_norm_eps=1e-6,
        hidden_act="silu",
        attention=MHAConfig(num_attention_heads=2, num_key_value_heads=2, head_dim=16, attn_impl="eager_attention"),
        n_routed_experts=4,
        n_shared_experts=0,
        num_experts_per_tok=2,
        moe_intermediate_size=32,
        first_k_dense_replace=0,
        router=GreedyRouterConfig(scoring_func="softmax", router_scaling_factor=1.0, norm_topk_prob=True),
        balancing_loss_cfg=None,
        z_loss_cfg=None,
        compile_cfg=False,
        mtp_config=None,
    )
    return _ComposeMoEComposeConfig(
        vision_config=_ComposeMoEVisionConfig(compile_cfg=False),
        projector_config=_ComposeMoEProjectorConfig(compile_cfg=False),
        text_config=text_cfg,
        compile_cfg=False,
    )


def _build_tiny_compose() -> _ComposeMoEComposeModel:
    model = _make_compose_config().build()
    model.to(dtype=torch.bfloat16)
    model.init_weights()
    return model


def _make_seq_ctx(device: torch.device | str, *, with_embeds: bool = False, seed: int = 1234) -> SequenceContext:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    ids = torch.randint(0, _VOCAB, (1, _SEQ_LEN), generator=gen, dtype=torch.long)
    cu = torch.tensor([0, _SEQ_LEN], dtype=torch.int32)
    pos = torch.arange(_SEQ_LEN, dtype=torch.long).unsqueeze(0)
    mask = torch.zeros(1, _SEQ_LEN, dtype=torch.bool)
    mask[0, list(_VIS_POSITIONS)] = True
    visual_embeds = [torch.randn(4, _HIDDEN, generator=gen) * 0.2 for _ in range(2)]
    extra = _DeepStackSPExtra(
        visual_embeds=[v.to(device=device, dtype=torch.bfloat16) for v in visual_embeds],
        visual_pos_masks=mask.to(device),
    )
    inputs_embeds = (
        (torch.randn(1, _SEQ_LEN, _HIDDEN, generator=gen) * 0.5).to(device=device, dtype=torch.bfloat16)
        if with_embeds
        else None
    )
    return SequenceContext(
        input_ids=cast("torch.LongTensor", ids.to(device)),
        inputs_embeds=cast("torch.FloatTensor | None", inputs_embeds),
        cu_seq_lens_q=cast("torch.IntTensor", cu.to(device)),
        cu_seq_lens_k=cast("torch.IntTensor", cu.to(device)),
        max_length_q=_SEQ_LEN,
        max_length_k=_SEQ_LEN,
        num_padding=0,
        position_ids=cast("torch.LongTensor", pos.to(device)),
        device=device,
        extras={"deepstack": extra},
    )


def _sample_inputs(model: Any) -> tuple[SequenceContext, Any]:
    device = next(model.parameters()).device
    gen_seed = int(torch.randint(0, 100000, (1,)).item())
    seq_ctx = _make_seq_ctx(device, seed=gen_seed)
    assert seq_ctx.input_ids is not None
    labels = ((seq_ctx.input_ids + 1) % _VOCAB).clone()
    loss_ctx = model.build_loss_ctx_batch([{"seq_ctx": seq_ctx, "shifted_labels": labels}], sp_mesh=None)[0]
    return seq_ctx, loss_ctx


def _run_forward(model: Any, seq_ctx: Any, loss_ctx: Any) -> Any:
    with _cpu_forward_compat():
        return model(seq_ctx, loss_ctx)


def _run_domino(model: Any, seqs: list[Any], loss_ctxs: list[Any]) -> Any:
    with _cpu_forward_compat():
        return model(seqs, loss_ctxs)


_COMPOSE_MOE_SPEC = SyntheticModelConformanceSpec(
    name="ComposeMoE",
    build_tiny_config=_build_tiny_compose,
    build_sample_inputs=_sample_inputs,
    forward_fn=_run_forward,
    domino_forward_fn=_run_domino,
    device="cuda" if torch.cuda.is_available() else "cpu",
    supports_rl_weight_sync=torch.cuda.is_available(),
    supports_domino=True,
    supports_compile=False,
    rtol=5e-2,
    atol=2e-2,
    ac_rtol=1e-3,
    ac_atol=1e-4,
    build_extra_hygiene_samples=lambda: [
        DeepStackExtra((torch.ones(2, _HIDDEN),), torch.ones(1, 4, dtype=torch.bool))
    ],
)


class TestComposeMoEConformance(SyntheticModelConformanceSuite):
    """SyntheticModelConformanceSuite 直接继承门禁在 1A+1B+1C 合成小模型上的端到端验证（仅声明 SPEC）。"""

    SPEC = _COMPOSE_MOE_SPEC

    @pytest.fixture(autouse=True)
    def _scoped_cpu_moe_runtime(self, cpu_moe_runtime_patch: None) -> None:
        # 仅该套件在无卡 CPU 运行时临时启用 MoE 算子边界桩；模块导入期与其它测试完全不受影响。
        return None


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _broadcast_sp_worker(rank: int, world_size: int, port: int) -> None:
    torch.cuda.set_device(rank)
    dist.init_process_group(
        "nccl",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=world_size,
        timeout=timedelta(seconds=120),
    )
    try:
        device = torch.device("cuda", rank)
        sp_mesh = init_device_mesh("cuda", (world_size,))
        group = sp_mesh.get_group()

        with torch.random.fork_rng(devices=[rank]):
            torch.manual_seed(2026)
            model = _build_tiny_compose().to(device)

        full_ctx = _make_seq_ctx(device, seed=4321)
        ref_logits = model(full_ctx, None)["logits"].detach().clone()

        # 仅 leader 持有完整 extras，follower 传 None 全靠 broadcast_batch 还原
        batch_in = {"seq_ctx": full_ctx} if rank == 0 else None
        got_batch, _, _ = broadcast_batch(batch_in, group)
        got_ctx = got_batch["seq_ctx"]

        expected_extra = full_ctx.get_extra("deepstack", DeepStackExtra)
        got_extra = got_ctx.get_extra("deepstack", DeepStackExtra)
        assert expected_extra is not None and got_extra is not None
        assert torch.equal(got_extra.visual_pos_masks.cpu(), expected_extra.visual_pos_masks.cpu())
        for g, e in zip(got_extra.visual_embeds, expected_extra.visual_embeds):
            assert torch.equal(g.cpu(), e.cpu())

        local_ctx = got_ctx.to(device).split(sp_mesh)
        local_logits = model(local_ctx, None)["logits"]
        gathered_list = [torch.empty_like(local_logits) for _ in range(world_size)]
        dist.all_gather(gathered_list, local_logits.contiguous(), group=group)
        gathered = torch.cat(gathered_list, dim=1)[:, :_SEQ_LEN]
        torch.testing.assert_close(gathered, ref_logits, rtol=2e-2, atol=2e-2)
        dist.barrier()
    finally:
        dist.destroy_process_group()


class TestCrossStreamSeams:
    """验证跨 1A/1B/1C 的广播+SP、inputs_embeds 优先级与激活内路由权重梯度链路。"""

    @pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires 2 CUDA devices")
    def test_sp_broadcast_extras_matches_single_rank_forward(self) -> None:
        # 验证 follower 原本为 None 时经 NCCL broadcast_batch 拿到完整 extras，SP 切分后聚合 logits 与单卡参考一致
        mp.spawn(_broadcast_sp_worker, args=(2, _free_port()), nprocs=2, join=True)

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
    def test_inputs_embeds_priority_keeps_input_ids(self) -> None:
        # 验证同时给 input_ids 与 inputs_embeds 时 compose 主干用 inputs_embeds 且不改写 input_ids，并验证 extras/router 梯度
        torch.manual_seed(123)
        device = torch.device("cuda", torch.cuda.current_device())
        model = _build_tiny_compose().to(device)
        seq_base = _make_seq_ctx(device, seed=777)
        ids_a = cast(torch.Tensor, seq_base.input_ids)
        ids_b = cast(torch.Tensor, (ids_a + 7) % _VOCAB)
        assert not torch.equal(ids_a, ids_b)
        emb = torch.randn(1, _SEQ_LEN, _HIDDEN, device=device, dtype=torch.bfloat16) * 0.3

        def forward_only(ctx: SequenceContext, labels: torch.Tensor) -> Any:
            lc = model.build_loss_ctx_batch([{"seq_ctx": ctx, "shifted_labels": labels}], sp_mesh=None)[0]
            return model(ctx, lc)

        labels = ((ids_a + 1) % _VOCAB).clone()
        ctx_a = seq_base.copy(inputs_embeds=emb.clone())
        ctx_b = seq_base.copy(input_ids=ids_b.clone(), inputs_embeds=emb.clone())
        out_a = forward_only(ctx_a, labels)
        out_b = forward_only(ctx_b, labels)

        # 1) inputs_embeds 优先级：input_ids 不同但 inputs_embeds 相同 -> logits/loss 逐位一致且 input_ids 未被改写
        assert torch.equal(out_a["logits"], out_b["logits"])
        assert torch.equal(out_a["loss"], out_b["loss"])
        assert torch.equal(cast(torch.Tensor, ctx_a.input_ids), ids_a)
        assert torch.equal(cast(torch.Tensor, ctx_b.input_ids), ids_b)

        # 2) inputs_embeds 改变 -> logits 改变（证明确实消费 inputs_embeds 而非 input_ids）
        ctx_c = seq_base.copy(inputs_embeds=(emb + 0.5).clone())
        out_c = forward_only(ctx_c, labels)
        assert not torch.equal(out_a["logits"], out_c["logits"])

        # 3) 1A extras 驱动 1B StackHooks：同一 inputs_embeds 去掉 extras["deepstack"] 后 logits 改变
        ctx_no_extra = SequenceContext(
            input_ids=ctx_a.input_ids,
            inputs_embeds=ctx_a.inputs_embeds,
            cu_seq_lens_q=ctx_a.cu_seq_lens_q,
            cu_seq_lens_k=ctx_a.cu_seq_lens_k,
            max_length_q=_SEQ_LEN,
            max_length_k=_SEQ_LEN,
            num_padding=0,
            position_ids=ctx_a.position_ids,
            device=device,
        )
        out_no_extra = model(ctx_no_extra, None)
        assert not torch.equal(out_a["logits"], out_no_extra["logits"])

        # 4) 1B router_weight_in_activation=True：反向穿过激活内权重乘法后 router gate 梯度非零
        model.zero_grad(set_to_none=True)
        out_a["loss"].backward()
        gate_grad = dict(model.language_model.named_parameters())["layers.0.mlp.gate.weight"].grad
        expert_grad = dict(model.language_model.named_parameters())["layers.0.mlp.experts.fused_w2.weight"].grad
        assert gate_grad is not None and gate_grad.abs().sum() > 0
        assert expert_grad is not None and expert_grad.abs().sum() > 0


class TestConformanceHarnessHardening:
    """Core Verification #3（RED -> GREEN）：种子区分、导入零副作用、M1 豁免数值与 Tier-2 无 CUDA 即时报错。"""

    def test_module_import_does_not_mutate_cuda_stream_or_histc(self) -> None:
        # 子进程模拟无卡环境导入模块后，torch.cuda.Stream 与 torch.histc 保持原始对象（零导入期全局篡改）
        repo_root = Path(__file__).resolve().parents[3]
        test_file = Path(__file__).resolve()
        script = (
            "import importlib.util, pathlib, torch\n"
            "stream, histc = torch.cuda.Stream, torch.histc\n"
            f"path = pathlib.Path({str(test_file)!r})\n"
            "spec = importlib.util.spec_from_file_location('_import_probe_conformance', path)\n"
            "module = importlib.util.module_from_spec(spec)\n"
            "assert spec.loader is not None\n"
            "spec.loader.exec_module(module)\n"
            "assert torch.cuda.Stream is stream, 'import mutated torch.cuda.Stream'\n"
            "assert torch.histc is histc, 'import mutated torch.histc'\n"
        )
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = ""
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        pythonpath = f"{repo_root}{os.pathsep}{repo_root / 'tests'}"
        if env.get("PYTHONPATH"):
            pythonpath = f"{pythonpath}{os.pathsep}{env['PYTHONPATH']}"
        env["PYTHONPATH"] = pythonpath
        proc = subprocess.run([sys.executable, "-c", script], cwd=repo_root, env=env, capture_output=True, text=True)
        assert proc.returncode == 0, proc.stderr

    def test_m1_exempt_key_enforces_finite_and_close_values(self) -> None:
        # M1 豁免键必须通过 isfinite + allclose(1e-2)：接近有限值通过，NaN 与大偏差均 AssertionError
        spec = SimpleNamespace(name="M1ExemptBounds", m1_source_conversion_exempt_keys=frozenset({"conv.weight"}))
        source = {
            "model.weight": torch.ones(4, 4, dtype=torch.float32),
            "conv.weight": torch.ones(2, 3, dtype=torch.bfloat16),
        }
        close = {
            "model.weight": torch.ones(4, 4, dtype=torch.float32),
            "conv.weight": (torch.ones(2, 3, dtype=torch.float32) * 1.005).contiguous(),
        }
        _assert_m1_source_parity(spec, source, close)

        nan_saved = {**close, "conv.weight": torch.full((2, 3), float("nan"), dtype=torch.float32)}
        with pytest.raises(AssertionError, match="non-finite"):
            _assert_m1_source_parity(spec, source, nan_saved)

        drifted = {**close, "conv.weight": torch.full((2, 3), 1.5, dtype=torch.float32)}
        with pytest.raises(AssertionError, match="value drift"):
            _assert_m1_source_parity(spec, source, drifted)

    def test_tier2_distributed_worker_requires_cuda_without_gloo_fallback(self, monkeypatch) -> None:
        # 无 CUDA 时 Tier-2 分布式门禁与 worker 立即 RuntimeError，不 spawn 也不退回 CPU Gloo
        import xtuner._testing.model_conformance as conformance_mod

        def _fail_spawn(*args: Any, **kwargs: Any) -> Any:
            raise AssertionError("Tier-2 distributed gate must not spawn without CUDA")

        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
        monkeypatch.setattr(conformance_mod.mp, "spawn", _fail_spawn)
        spec = SimpleNamespace(name="NoCudaTier2", world_size=2)
        with pytest.raises(RuntimeError, match="CUDA"):
            _run_distributed_gate(spec, "sp")
        with pytest.raises(RuntimeError, match="CUDA"):
            _dist_worker_entry(0, b"", "sp", 2, 0)
        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
        with pytest.raises(RuntimeError, match="requires 2 CUDA devices"):
            _run_distributed_gate(spec, "sp")
