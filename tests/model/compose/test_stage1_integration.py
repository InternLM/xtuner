"""Stage 1（1A SequenceContext/extras + 1B StackHooks/MoEFFN + 1C Compose/WeightIterator）端到端集成测试。

TestStage1ComposeConformance
    test_hf_save_load_byte_equal_roundtrip  ModelConformanceSuite 继承：三塔 HF save/load/save 字节级 round-trip
    test_rl_weight_iterator_hf_parity  ModelConformanceSuite 继承：WeightIterator HF-bucket 多塔导出与 save_hf 完全一致
    test_decoder_layer_fwd_bwd_bitwise_parity_with_hf  ModelConformanceSuite 继承：未配置 HF 单层 oracle 时按契约跳过
    test_domino_micro_batch_loss_and_grad_parity  ModelConformanceSuite 继承：Domino 微批与单批拼接 loss/参数梯度一致
    test_activation_checkpointing_preserves_cross_layer_carry_grads  ModelConformanceSuite 继承：真实层栈重入 AC 前后 loss/梯度一致
    test_fsdp2_non_dataclass_hygiene  ModelConformanceSuite 继承：SequenceContext 与 extra 负载非 dataclass 且不被 FSDP2 replace
    test_sequence_parallel_matches_single_rank  ModelConformanceSuite 继承：2 卡 SP 前向 logits 与聚合参数梯度一致
    test_moe_ep_parity  ModelConformanceSuite 继承：supports_ep=False 时按契约跳过
    test_dp2ep_parity  ModelConformanceSuite 继承：supports_dp2ep=False 时按契约跳过
    test_torch_compile_matches_eager  ModelConformanceSuite 继承：supports_compile=False 时按契约跳过
TestStage1CrossStreamSeams
    test_sp_broadcast_extras_matches_single_rank_forward  2 卡 NCCL broadcast_batch 把 extras 广播到从 rank 后 SP 切分前向与单卡一致
    test_inputs_embeds_priority_keeps_input_ids  compose 前向优先消费 inputs_embeds 且不改写 input_ids，extras 与激活内路由权重均生效
"""

from __future__ import annotations

import socket
from datetime import timedelta
from typing import Any, cast

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn
from torch.distributed.device_mesh import DeviceMesh, init_device_mesh

from xtuner._testing.model_conformance import ModelConformanceSpec, ModelConformanceSuite
from xtuner.v1.data_proto import DeepStackExtra, SequenceContext
from xtuner.v1.model.base import BaseModel, XTunerBaseModelConfig
from xtuner.v1.model.compose.base import BaseComposeConfig, BaseComposeModel
from xtuner.v1.model.moe.moe import MoEConfig
from xtuner.v1.model.moe.qwen3 import Qwen3MoE, Qwen3MoEConfig
from xtuner.v1.model.moe.stack_hooks import StackHooks
from xtuner.v1.module import RMSNorm
from xtuner.v1.module.attention import MHAConfig
from xtuner.v1.module.decoder_layer.moe_ffn import (
    LayerForwardOutput,
    MoEFFN,
    MoEFFNConfig,
    PreMLPStep,
    forward_domino_moe_layer,
)
from xtuner.v1.module.router import GreedyRouterConfig, RouterResults
from xtuner.v1.ops.moe.cuda.permute_unpermute import cuda_token_permute_torch, cuda_token_unpermute_torch
from xtuner.v1.train.sp_batch_broadcast import broadcast_batch


_HIDDEN = 32
_VOCAB = 64
_SEQ_LEN = 16
_VIS_POSITIONS = (2, 5, 10, 13)


class _DummyStream:
    """CPU 无卡环境下替代 torch.cuda.Stream 的外部 CUDA 运行时边界桩（mp.spawn 子进程导入模块时同样生效）。"""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        pass


def _ensure_cpu_moe_runtime() -> None:
    if torch.cuda.is_available():
        return
    orig_histc = torch.histc

    def _group_gemm_torch(x: torch.Tensor, weight: torch.Tensor, split_sizes: torch.Tensor) -> torch.Tensor:
        outs = []
        offset = 0
        for i, count in enumerate(split_sizes.to(torch.long).tolist()):
            if count > 0:
                outs.append(torch.nn.functional.linear(x[offset : offset + count], weight[i]))
            offset += count
        return torch.cat(outs, dim=0) if outs else x.new_empty((0, weight.shape[1]))

    def _histc_cpu(input: torch.Tensor, bins: int = 100, min: float = 0, max: float = 0) -> torch.Tensor:
        if input.device.type == "cpu" and not input.is_floating_point():
            return torch.bincount(input.reshape(-1).long(), minlength=bins).to(torch.float32)[:bins]
        return orig_histc(input, bins=bins, min=min, max=min)

    import xtuner.v1.module.dispatcher.base as _disp_base
    import xtuner.v1.module.grouped_linear.moe_group_linear as _mgl

    setattr(torch.cuda, "Stream", _DummyStream)
    setattr(_disp_base, "permute", cuda_token_permute_torch)
    setattr(_disp_base, "unpermute", cuda_token_unpermute_torch)
    setattr(_mgl, "group_gemm", _group_gemm_torch)
    setattr(torch, "histc", _histc_cpu)


_ensure_cpu_moe_runtime()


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


class _Stage1MoEFFNLayer(nn.Module):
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
            router_config=config.router,
            router_weight_in_activation=True,
        ).build(layer_idx=layer_idx)

    def _before_mlp(
        self, h: torch.Tensor, *, seq_ctx: SequenceContext, pos_emb: Any, layer_ctx: Any = None
    ) -> PreMLPStep[torch.Tensor]:
        attn_out = self.self_attn(self.input_layernorm(h), position_embeddings=pos_emb, seq_ctx=seq_ctx)[
            "projected_output"
        ]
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
        self,
        layer_idx: int,
        hidden_states: torch.Tensor,
        layer_out: LayerForwardOutput,
        static_meta: DeepStackExtra | None,
        carry: None,
    ) -> tuple[torch.Tensor, None]:
        if static_meta is not None and layer_idx < len(static_meta.visual_embeds):
            mask = static_meta.visual_pos_masks.to(device=hidden_states.device)
            emb = static_meta.visual_embeds[layer_idx].to(device=hidden_states.device, dtype=hidden_states.dtype)
            hidden_states[mask, :] = hidden_states[mask, :].clone() + emb
        return hidden_states, carry


class _Stage1TextConfig(Qwen3MoEConfig):
    def build(self) -> _Stage1TextMoE:
        return _Stage1TextMoE(self)


class _Stage1TextMoE(Qwen3MoE):
    """Qwen3MoE with MoEFFN layers and local _TestDeepStackHooks reading extras["deepstack"]."""

    def build_layers(self, config: MoEConfig) -> nn.ModuleDict:
        return nn.ModuleDict({str(i): _Stage1MoEFFNLayer(config, i) for i in range(config.num_hidden_layers)})

    def _build_stack_hooks(self) -> StackHooks[Any, Any]:
        return _TestDeepStackHooks()


class _Stage1VisionConfig(XTunerBaseModelConfig):
    hidden_size: int = _HIDDEN

    def build(self) -> _Stage1VisionTower:
        return _Stage1VisionTower(self)


class _Stage1VisionTower(BaseModel):
    def __init__(self, config: _Stage1VisionConfig) -> None:
        super().__init__(config)
        self.config: _Stage1VisionConfig = config
        self.fc1 = nn.Linear(config.hidden_size, config.hidden_size, bias=False)
        self.fc2 = nn.Linear(config.hidden_size, config.hidden_size, bias=False)
        self._init_load_spec()

    def _model_hf_keys(self, key: str) -> list[str]:
        return ["model.visual." + key]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.fc2(torch.tanh(self.fc1(x))))


class _Stage1ProjectorConfig(XTunerBaseModelConfig):
    hidden_size: int = _HIDDEN

    def build(self) -> _Stage1ProjectorTower:
        return _Stage1ProjectorTower(self)


class _Stage1ProjectorTower(BaseModel):
    def __init__(self, config: _Stage1ProjectorConfig) -> None:
        super().__init__(config)
        self.config: _Stage1ProjectorConfig = config
        self.fc1 = nn.Linear(config.hidden_size, config.hidden_size, bias=False)
        self.fc2 = nn.Linear(config.hidden_size, config.hidden_size, bias=False)
        self._init_load_spec()

    def _model_hf_keys(self, key: str) -> list[str]:
        return ["model.multi_modal_projector." + key]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(torch.tanh(self.fc1(x)))


class _Stage1ComposeConfig(BaseComposeConfig):
    vision_config: _Stage1VisionConfig
    projector_config: _Stage1ProjectorConfig
    text_config: _Stage1TextConfig

    def build(self) -> _Stage1ComposeModel:
        return _Stage1ComposeModel(self)


class _Stage1ComposeModel(BaseComposeModel):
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
        res: dict[str, Any] = {"logits": out.logits}
        if out.loss is not None:
            res["loss"] = out.loss
        return res


def _make_compose_config() -> _Stage1ComposeConfig:
    text_cfg = _Stage1TextConfig(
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
    return _Stage1ComposeConfig(
        vision_config=_Stage1VisionConfig(compile_cfg=False),
        projector_config=_Stage1ProjectorConfig(compile_cfg=False),
        text_config=text_cfg,
        compile_cfg=False,
    )


def _build_tiny_compose() -> _Stage1ComposeModel:
    _ensure_cpu_moe_runtime()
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
    return model(seq_ctx, loss_ctx)


def _run_domino(model: Any, seqs: list[Any], loss_ctxs: list[Any]) -> Any:
    return model(seqs, loss_ctxs)


_STAGE1_SPEC = ModelConformanceSpec(
    name="Stage1ComposeMoE",
    build_tiny_config=_build_tiny_compose,
    build_sample_inputs=_sample_inputs,
    forward_fn=_run_forward,
    domino_forward_fn=_run_domino,
    device="cuda" if torch.cuda.is_available() else "cpu",
    supports_hf_roundtrip=True,
    supports_rl_weight_sync=torch.cuda.is_available(),
    supports_domino=True,
    supports_sp=True,
    supports_ep=False,
    supports_dp2ep=False,
    supports_compile=False,
    supports_ac_carry=True,
    rtol=5e-2,
    atol=2e-2,
    ac_rtol=1e-3,
    ac_atol=1e-4,
    build_extra_hygiene_samples=lambda: [
        DeepStackExtra((torch.ones(2, _HIDDEN),), torch.ones(1, 4, dtype=torch.bool))
    ],
)


class TestStage1ComposeConformance(ModelConformanceSuite):
    """ModelConformanceSuite 直接继承门禁在 1A+1B+1C 合成小模型上的端到端验证（仅声明 SPEC）。"""

    SPEC = _STAGE1_SPEC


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


class TestStage1CrossStreamSeams:
    """验证跨 1A/1B/1C 的广播+SP、inputs_embeds 优先级与激活内路由权重梯度链路。"""

    @pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires 2 CUDA devices")
    def test_sp_broadcast_extras_matches_single_rank_forward(self) -> None:
        # 验证 follower 原本为 None 时经 NCCL broadcast_batch 拿到完整 extras，SP 切分后聚合 logits 与单卡参考一致
        # 示例:
        #   rank 0: batch={"seq_ctx": 带 DeepStackExtra 的 16-token ctx}；rank 1: batch=None
        #   broadcast_batch 后两 rank 各自 split(sp_mesh) 前向，all_gather 拼接 == rank 0 整段前向 logits
        mp.spawn(_broadcast_sp_worker, args=(2, _free_port()), nprocs=2, join=True)

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
    def test_inputs_embeds_priority_keeps_input_ids(self) -> None:
        # 验证同时给 input_ids 与 inputs_embeds 时 compose 主干用 inputs_embeds 且不改写 input_ids，并验证 extras/router 梯度
        # 示例:
        #   ctx_a(input_ids=A, inputs_embeds=E) vs ctx_b(input_ids=B, inputs_embeds=E) -> logits 逐位相等
        #   ctx_c(input_ids=A, inputs_embeds=E2) -> logits 改变；去掉 extras["deepstack"] -> logits 也改变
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
