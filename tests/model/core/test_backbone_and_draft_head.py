"""``TransformerBackbone`` 核心、``DraftHead`` 与 ``MoERuntime``/AuxLoss 异构扩展契约测试。

- TestBackboneCoreContracts
  - test_dense_moe_thin_shells_and_config_composers, test_unified_mtp_draft_head_protocol_single_and_domino
- TestBackboneDraftHeadAndMoERuntime
  - test_single_rope_module_dict_and_nope_resolution
  - test_freeze_backbone_stateless_draft_context_single_and_domino
  - test_aux_loss_heterogeneous_buckets_and_homogeneous_compat, test_inputs_embeds_offload_storage_safety
  - test_domino_module_dict_rope_per_micro_batch_cache, test_domino_joint_training_draft_protocol_and_full_merge
  - test_ep_execution_runtime_four_stages_and_exec_order, test_domino_legacy_mtp_zloss_attached_to_main_loss
  - test_ep_execution_runtime_five_stages_destroy_and_four_method_compat
  - test_destroy_runtime_resources_cascades_compose_and_preserves_device_mesh
- TestIsMoEDecouplingAndCastPolicy
  - test_moe_without_aux_loss_returns_moe_outputs_and_router_logits
  - test_plain_transformer_config_with_moe_layer_and_fsdp_cast_policy_protocol
  - test_d2_router_logits_contract_and_f5_update_bias_frozen_hetero_mtp
- TestDominoMixedInputsAndDenseNonzero
  - test_domino_mixed_embeds_and_ids_matches_single_micro_batch 混合 inputs_embeds/input_ids 逐条解析且前向与梯度与单跑一致
  - test_dense_forward_has_zero_aten_nonzero Dense 前反向零 aten::nonzero 而带 aux_loss 的 MoE 仍计算 nonzero
- TestMoEDeviceContextAndCPUBuild
  - test_moe_config_meta_device_and_cuda_init 核心 MoEConfig 参数与持久 buffer 全 meta 且新子进程不初始化 CUDA
  - test_cpu_moe_forward_backward_without_kernel_shims 默认 CPU 构建无 histc/repeat_interleave 补丁前反向且全部可训练参数梯度非零
"""

from __future__ import annotations

import inspect
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, cast
from unittest.mock import patch

import pytest
import torch
import torch.nn as nn
from test_base_and_purity import (
    _dense_cfg,
    _isolate_compiled_method_cache,  # noqa: F401
)
from test_fsdp_topology import (
    _DraftBackbone,
    _gloo_1rank,
    _TinyBackbone,
    _ToyDraftHead,
)

from xtuner.v1.config import FSDPConfig
from xtuner.v1.data_proto import SequenceContext
from xtuner.v1.loss import AuxLossConfig, ZLossConfig
from xtuner.v1.loss.moe_loss import BalancingLossConfig
from xtuner.v1.model.core import DraftHead, DraftHeadOutput, TransformerConfig, merge_draft_output
from xtuner.v1.model.core.backbone import Dense, TransformerBackbone
from xtuner.v1.model.core.moe_runtime import EPExecutionRuntime, MoERuntime
from xtuner.v1.model.core.stack_hooks import StackHooks
from xtuner.v1.module.attention import MHAConfig
from xtuner.v1.module.decoder_layer import (
    LayerForwardOutput,
)
from xtuner.v1.module.decoder_layer.draft_head import DraftHead as ModuleCoreDraftHead
from xtuner.v1.module.grouped_linear import MoEBlock
from xtuner.v1.module.mtp import MTPBlock, MTPConfig
from xtuner.v1.module.router.greedy import GreedyRouterConfig


class TestBackboneCoreContracts:
    """D5-Backbone 薄壳与 D3 配置/钩子/8-slot 公开行为契约。"""

    @staticmethod
    def _build_meta(cfg: Any) -> Any:
        with patch("torch.cuda.Stream"), torch.device("meta"):
            return cfg.build()

    def test_dense_moe_thin_shells_and_config_composers(self):
        # 验证合成 TransformerConfig/MoEConfig 经 Dense/MoE 薄壳构建后继承 TransformerBackbone 且子配置组合器字段正确
        from xtuner.v1.model.core.backbone import MoE as MoEShell
        from xtuner.v1.model.core.types import MoEConfig, TransformerConfig
        from xtuner.v1.module.decoder_layer.dense_mlp import DenseMLPConfig
        from xtuner.v1.module.rms_norm import RMSNormConfig

        dense_cfg = TransformerConfig(
            vocab_size=64,
            max_position_embeddings=64,
            eos_token_id=2,
            num_hidden_layers=1,
            hidden_size=16,
            mlp_cfg=DenseMLPConfig(hidden_size=16, intermediate_size=32, bias=True, hidden_act="silu"),
            norm_cfg=RMSNormConfig(hidden_size=16, eps=1e-5),
            attention=MHAConfig(num_attention_heads=2, num_key_value_heads=2, head_dim=8, attn_impl="torch"),
            compile_cfg=False,
        )
        with patch("torch.cuda.Stream"), torch.device("meta"):
            dense = Dense(dense_cfg)
        assert isinstance(dense, Dense) and isinstance(dense, TransformerBackbone)
        dense_mlp_cfg = dense_cfg.to_dense_mlp_config()
        assert (dense_mlp_cfg.hidden_size, dense_mlp_cfg.intermediate_size, dense_mlp_cfg.bias) == (16, 32, True)
        assert dense_cfg.to_rms_norm_config().eps == 1e-5
        assert isinstance(dense_cfg.build_norm(), torch.nn.Module)

        moe_cfg = MoEConfig(
            vocab_size=64,
            max_position_embeddings=64,
            pad_token_id=0,
            eos_token_id=1,
            num_hidden_layers=2,
            first_k_dense_replace=1,
            hidden_size=16,
            intermediate_size=32,
            moe_intermediate_size=16,
            rms_norm_eps=1e-5,
            hidden_act="silu",
            attention=MHAConfig(num_attention_heads=2, num_key_value_heads=2, head_dim=8, attn_impl="torch"),
            n_routed_experts=4,
            n_shared_experts=1,
            num_experts_per_tok=2,
            hidden_factor=2.0,
            router=GreedyRouterConfig(scoring_func="softmax", router_scaling_factor=1.0, norm_topk_prob=True),
            compile_cfg=False,
        )
        with patch("torch.cuda.Stream"), torch.device("meta"):
            moe = MoEShell(moe_cfg)
        assert isinstance(moe, MoEShell) and isinstance(moe, TransformerBackbone)
        moe_ffn_cfg = moe_cfg.to_moe_ffn_config()
        assert (moe_ffn_cfg.hidden_size, moe_ffn_cfg.n_routed_experts, moe_ffn_cfg.hidden_factor) == (16, 4, 2.0)
        assert (moe_ffn_cfg.n_shared_experts, moe_ffn_cfg.num_experts_per_tok) == (1, 2)

    def test_unified_mtp_draft_head_protocol_single_and_domino(self):
        # 验证真实 MTPBlock 继承 DraftHead、get_draft_head 直接返回 mtp_block 且迭代阶段为 mtp_block.layers
        assert DraftHead is ModuleCoreDraftHead
        cfg = _dense_cfg(
            num_hidden_layers=2,
            mtp_config=MTPConfig(num_layers=1, frozen=True, share_weights=False, loss_scaling_factor=0.5),
        )
        model = Dense(cfg)
        assert isinstance(model.mtp_block, MTPBlock)
        assert isinstance(model.mtp_block, DraftHead)
        assert model.get_draft_head() is model.mtp_block
        assert model.mtp_block.iter_stages() == list(model.mtp_block.layers)
        assert model.iter_draft_stages() == []
        draft_out = model.mtp_block.forward_draft(
            hidden_states=torch.randn(1, 4, cfg.hidden_size),
            seq_ctx=SequenceContext.from_input_ids((torch.ones(1, 4, dtype=torch.long),), device="cpu"),
            loss_ctx=None,
            draft_context=None,
            embed_tokens=model.embed_tokens,
            target_norm=model.norm,
            lm_head=model.lm_head,
            rotary_emb=model.rotary_emb,
            position_embeddings=None,
        )
        assert isinstance(draft_out, DraftHeadOutput) and draft_out.loss is None


class TestBackboneDraftHeadAndMoERuntime:
    """TransformerBackbone RoPE/DraftHead 与 MoERuntime/AuxLoss 异构扩展。"""

    def test_single_rope_module_dict_and_nope_resolution(self):
        # 验证单 RoPE 缓存复用、ModuleDict 按 layer_type 分类型缓存解析与 None NoPE 三种位置嵌入解析
        cfg = _dense_cfg(num_hidden_layers=2, use_sliding_window=True, max_window_layers=1)
        ids = torch.arange(6, dtype=torch.long).view(1, 6)
        seq_ctx = SequenceContext.from_input_ids((ids,), device="cpu")

        single = _TinyBackbone(cfg.model_copy(update={"num_hidden_layers": 2}), rotary_kind="single")
        out_s = single(seq_ctx, None)
        assert out_s.logits is not None
        assert single.layers["0"].received_pos is not None
        assert single.layers["0"].received_pos is single.layers["1"].received_pos
        assert single.rotary_emb.calls == 1

        hybrid = _TinyBackbone(cfg, rotary_kind="moddict")
        out_h = hybrid(seq_ctx, None)
        assert out_h.logits is not None
        assert hybrid.layers["0"].received_pos is not hybrid.layers["1"].received_pos
        assert hybrid.rotary_emb["full_attention"].calls == 1
        assert hybrid.rotary_emb["sliding_attention"].calls == 1

        nope = _TinyBackbone(cfg, rotary_kind="nope")
        out_n = nope(seq_ctx, None)
        assert out_n.logits is not None
        assert nope.layers["0"].received_pos is None and nope.layers["1"].received_pos is None

    def test_freeze_backbone_stateless_draft_context_single_and_domino(self):
        # 验证 freeze_backbone=True 时主干 no_grad、无状态 extract_draft_context 交接及草稿头在单批/微批路径梯度回传
        cfg = _dense_cfg(freeze_backbone=True, num_hidden_layers=2)
        model = _DraftBackbone(cfg)
        backbone_param = next(model.layers["0"].parameters())
        draft_param = model._draft.proj.weight
        assert not backbone_param.requires_grad and draft_param.requires_grad
        assert not hasattr(model.stack_hooks, "captured")

        ids = torch.randint(2, 30, (1, 6))
        seq_ctx = SequenceContext.from_input_ids((ids,), device="cpu")
        out_single = model(seq_ctx, None)
        assert out_single.loss is not None
        out_single.loss.backward()
        assert draft_param.grad is not None and draft_param.grad.abs().sum() > 0
        assert all(
            p.grad is None
            for m in (model.layers, model.embed_tokens, model.norm, model.lm_head)
            for p in m.parameters()
        )
        assert model._draft.grad_enabled_flags == [True]
        assert isinstance(model._draft.seen_contexts[0], tuple)

        model._draft.proj.weight.grad = None
        mb_out = model([seq_ctx, seq_ctx], [{"lm": None}, {"lm": None}])
        assert mb_out.loss is not None
        mb_out.loss.backward()
        assert draft_param.grad is not None and draft_param.grad.abs().sum() > 0
        assert all(
            p.grad is None
            for m in (model.layers, model.embed_tokens, model.norm, model.lm_head)
            for p in m.parameters()
        )
        assert len(model._draft.grad_enabled_flags) == 2 and model._draft.grad_enabled_flags[-1] is True
        assert isinstance(model._draft.seen_contexts[-1], list) and len(model._draft.seen_contexts[-1]) == 2

    def test_aux_loss_heterogeneous_buckets_and_homogeneous_compat(self):
        # 验证同质模型返回精确 [L, E] 而异构 (8,2)+(4,1) 按分桶求和 balancing loss 并暴露 tokens_per_expert_by_spec
        loss_cfg = AuxLossConfig(n_routed_experts=8, num_experts_per_tok=2)
        bal_cfg = BalancingLossConfig(balancing_loss_alpha=0.01)
        z_cfg = ZLossConfig(z_loss_alpha=0.01)

        def _run_homogeneous():
            aux = loss_cfg.build()
            bal = bal_cfg.build()
            z = z_cfg.build()
            weights = []
            for _ in range(3):
                logits = torch.randn(10, 8)
                w = torch.softmax(logits, dim=-1).requires_grad_(True)
                weights.append(w)
                ids = torch.randint(0, 8, (10, 2))
                h = torch.ones(10, 8, requires_grad=True)
                aux.accumulate(
                    selected_router_weights=w,
                    selected_router_logits=logits,
                    selected_experts=ids,
                    hidden_states=h,
                    balancing_ctx=bal,
                    z_ctx=z,
                    num_tokens_local=10,
                )
            b_loss, z_loss, tpe = aux.finalize(balancing_ctx=bal, z_ctx=z, non_pad_token=10)
            return b_loss, z_loss, tpe, aux.tokens_per_expert_by_spec

        torch.manual_seed(0)
        b1, z1, t1, by_spec1 = _run_homogeneous()
        assert t1.shape == (3, 8) and by_spec1[(8, 2)].shape == (3, 8)
        assert b1 is not None and z1 is not None

        aux_h = AuxLossConfig(n_routed_experts=8, num_experts_per_tok=2).build()
        bal_h = bal_cfg.build()
        w_big = torch.softmax(torch.randn(12, 8), dim=-1).requires_grad_(True)
        w_small = torch.softmax(torch.randn(12, 4), dim=-1).requires_grad_(True)
        h = torch.ones(12, 8)
        aux_h.accumulate(
            selected_router_weights=w_big,
            selected_router_logits=torch.randn(12, 8),
            selected_experts=torch.randint(0, 8, (12, 2)),
            hidden_states=h,
            balancing_ctx=bal_h,
            num_tokens_local=12,
            n_routed_experts=8,
            num_experts_per_tok=2,
        )
        aux_h.accumulate(
            selected_router_weights=w_small,
            selected_router_logits=torch.randn(12, 4),
            selected_experts=torch.randint(0, 4, (12, 1)),
            hidden_states=h,
            balancing_ctx=bal_h,
            num_tokens_local=12,
            n_routed_experts=4,
            num_experts_per_tok=1,
        )
        b_loss, _, tpe_global = aux_h.finalize(balancing_ctx=bal_h, z_ctx=None, non_pad_token=12)
        assert tpe_global.shape == (1, 8), "primary (backbone) bucket tensor returned for backward compat"
        assert set(aux_h.tokens_per_expert_by_spec) == {(8, 2), (4, 1)}
        assert aux_h.tokens_per_expert_by_spec[(8, 2)].sum().item() == 12 * 2
        assert aux_h.tokens_per_expert_by_spec[(4, 1)].sum().item() == 12 * 1
        assert b_loss is not None and torch.isfinite(b_loss)
        b_loss.backward()
        assert w_big.grad is not None and w_small.grad is not None

    def test_inputs_embeds_offload_storage_safety(self, monkeypatch: pytest.MonkeyPatch):
        # 验证 XTUNER_ACTIVATION_OFFLOAD=1 时 inputs_embeds 克隆隔离存储防原地 resize_(0)，关闭时零冗余拷贝
        model = _TinyBackbone(_dense_cfg())
        embeds: Any = torch.randn(1, 5, 16)
        ids: Any = torch.randint(0, 20, (1, 5), dtype=torch.long)
        seq_ctx = SequenceContext.from_input_ids((ids,), device="cpu")
        seq_ctx.inputs_embeds = embeds

        monkeypatch.setenv("XTUNER_ACTIVATION_OFFLOAD", "0")
        h_off = model._embed_inputs(seq_ctx)
        assert h_off is embeds

        input_ids_before = cast(torch.Tensor, seq_ctx.input_ids).clone()
        monkeypatch.setenv("XTUNER_ACTIVATION_OFFLOAD", "1")
        h_on = model._embed_inputs(seq_ctx)
        assert h_on.data_ptr() != embeds.data_ptr()
        h_on.untyped_storage().resize_(0)
        assert embeds.untyped_storage().size() == 16 * 5 * embeds.element_size()
        assert seq_ctx.input_ids is not None and torch.equal(seq_ctx.input_ids, input_ids_before)

    def test_domino_module_dict_rope_per_micro_batch_cache(self):
        # 验证 Domino + ModuleDict RoPE 每个微批使用各自 position_ids 计算缓存，且同 layer_type 跨层复用同一缓存
        cfg = _dense_cfg(num_hidden_layers=4, use_sliding_window=True, max_window_layers=2)
        model = _TinyBackbone(cfg, rotary_kind="moddict")
        ids0 = torch.arange(4, dtype=torch.long).view(1, 4)
        ids1 = (torch.arange(4, dtype=torch.long) + 20).view(1, 4)
        ctx0 = SequenceContext.from_input_ids((ids0,), device="cpu")
        ctx1 = SequenceContext.from_input_ids((ids1,), device="cpu")
        pos0 = torch.tensor([[0, 1, 2, 3]], dtype=torch.long)
        pos1 = torch.tensor([[10, 11, 12, 13]], dtype=torch.long)
        ctx0.position_ids = pos0
        ctx1.position_ids = pos1

        out = model([ctx0, ctx1], [{}, {}])
        assert out.logits is not None
        # layers 0,1 are full_attention (theta=100), layers 2,3 are sliding_attention (theta=1)
        l0, l1, l2, l3 = (model.layers[k] for k in ("0", "1", "2", "3"))
        assert len(l0.last_pos_list) == 2 and len(l1.last_pos_list) == 2
        expected0_mb0 = torch.cos(pos0[0].float() / 100.0)
        expected0_mb1 = torch.cos(pos1[0].float() / 100.0)
        torch.testing.assert_close(l0.last_pos_list[0][0][0, :, 0], expected0_mb0)
        torch.testing.assert_close(l0.last_pos_list[1][0][0, :, 0], expected0_mb1)
        assert l1.last_pos_list[1][0] is l0.last_pos_list[1][0], (
            "same layer_type must reuse cached pos emb across layers"
        )
        torch.testing.assert_close(l2.last_pos_list[1][0][0, :, 0], torch.cos(pos1[0].float()))
        assert model.rotary_emb["full_attention"].calls == 2
        assert model.rotary_emb["sliding_attention"].calls == 2

    def test_domino_joint_training_draft_protocol_and_full_merge(self):
        # 验证 freeze_backbone=False 的 Domino 路径执行自定义 DraftHead 并合并 loss/router/extra_losses/extra_log_info 全字段
        cfg = _dense_cfg(freeze_backbone=False, num_hidden_layers=2)
        model = _DraftBackbone(cfg)

        class _FullDraftHead(_ToyDraftHead):
            def __init__(self, h: int):
                super().__init__(h)
                self.extra_w = nn.Parameter(torch.tensor(0.5))
                self.calls = 0

            def forward_draft(self, **kwargs: Any) -> DraftHeadOutput:
                self.calls += 1
                base_loss = super().forward_draft(**kwargs).loss
                extra_loss = (self.extra_w * self.extra_w) * 2.0
                return DraftHeadOutput(
                    loss=base_loss,
                    router_logits={"draft_rl": torch.ones(2, 3)},
                    extra_losses={"draft_el": extra_loss},
                    extra_log_info={"draft_metric": torch.tensor(7.0)},
                )

        full_draft = _FullDraftHead(cfg.hidden_size)
        model._draft = full_draft
        ids = torch.randint(2, 30, (1, 6))
        ctx0 = SequenceContext.from_input_ids((ids,), device="cpu")
        ctx1 = SequenceContext.from_input_ids((ids + 1,), device="cpu")

        # Non-MoE joint Domino with loss_ctx_list=None exercises loss_ctx normalization + all field merges
        out = model._forward_domino([ctx0, ctx1], None)
        assert full_draft.calls == 1, "custom DraftHead.forward_draft must run when freeze_backbone=False"
        assert out.loss is not None and out.loss.requires_grad
        assert isinstance(out.extra_info, dict)
        assert "draft_metric" in out.extra_info and "draft_el" in out.extra_info
        # extra_loss = 2 * extra_w^2 -> 若精确并入 out.loss，d(out.loss)/d(extra_w) 应包含解析导数 4*extra_w = 2.0
        out.loss.backward()
        assert full_draft.extra_w.grad is not None
        assert full_draft.extra_w.grad.item() == pytest.approx(2.0, rel=1e-5)

        # MoE branch merge path places router/mtp_loss/extra fields onto MoEModelOutputs without dropping fields
        from xtuner.v1.model.core.backbone import MoEModelOutputs

        moe_out_dict: dict[str, Any] = {
            "tokens_per_expert_global": torch.zeros(1, 8, dtype=torch.long),
            "router_logits": {"layer0": torch.ones(1, 8)},
        }
        merge_draft_output(
            moe_out_dict,
            DraftHeadOutput(
                loss=torch.tensor(1.25),
                router_logits={"draft_l0": torch.ones(1, 4)},
                extra_losses={"draft_el": torch.tensor(0.5)},
                extra_log_info={"draft_metric": torch.tensor(7.0)},
            ),
            is_moe=True,
        )
        moe_obj = MoEModelOutputs(**moe_out_dict)
        assert moe_obj.mtp_loss.item() == 1.25
        assert set(moe_obj.router_logits) == {"layer0", "draft_l0"}
        assert "router_weights" not in MoEModelOutputs.model_fields
        assert moe_obj.extra_info is not None and moe_obj.extra_info["draft_metric"].item() == 7.0

    def test_ep_execution_runtime_four_stages_and_exec_order(self):
        # 验证自定义 EPExecutionRuntime 收到全部 4 个生命周期回调且 moe_blocks 顺序为 layer_schedule + 草稿阶段非去重序列
        from xtuner.v1.model.core.moe_runtime import MoERuntime as _MoeRt

        class _BlockHolder(nn.Module):
            def __init__(self, h: int, layer_idx: int, n_exp: int = 8):
                super().__init__()
                self.block = MoEBlock(hidden_size=h, moe_intermediate_size=h * 2, n_routed_experts=n_exp)
                self.lin = nn.Linear(h, h, bias=False)
                self.layer_idx = layer_idx

            def forward(self, x, *, seq_ctx, position_embeddings=None, static_meta=None, carry=None):
                return LayerForwardOutput(self.lin(x))

        class _Rt(EPExecutionRuntime):
            def __init__(self):
                self.calls: list[str] = []
                self.shard_blocks: list[MoEBlock] = []
                self.registered_blocks: list[MoEBlock] = []

            def register_moe_blocks(self, blocks):
                self.calls.append("register_moe_blocks")
                self.registered_blocks = [b for _, b in blocks]

            def shard_and_attach(self, model, fsdp_config, **kwargs):
                self.calls.append("shard_and_attach")
                self.shard_blocks = [b for _, b in kwargs.get("moe_blocks", [])]

            def prepare_forward(self, seq_ctx):
                self.calls.append("prepare_forward")

            def scale_and_reduce_grad(self, model):
                self.calls.append("scale_and_reduce_grad")

        class _LoopHooks(StackHooks[Any, Any]):
            def layer_schedule(self, layer_keys):
                return ["0", "1", "0", "2"]

        class _MoeBackbone(TransformerBackbone):
            def build_layers(self, config):
                return nn.ModuleDict({str(i): _BlockHolder(config.hidden_size, i) for i in range(3)})

            def _build_optional_mtp_block(self, config):
                return None

            def __init__(self, cfg):
                super().__init__(cfg)
                self.draft_blocks = nn.ModuleList([_BlockHolder(cfg.hidden_size, 3, n_exp=4)])
                self.stack_hooks = _LoopHooks()
                self._draft_head = _DraftHead(self)

            def get_draft_head(self):
                return self._draft_head

        class _DraftHead:
            def __init__(self, owner):
                self.owner = owner

            def iter_stages(self):
                return list(self.owner.draft_blocks)

            def forward_draft(self, **kwargs: Any):
                return DraftHeadOutput()

        with _gloo_1rank():
            cfg = _dense_cfg(num_hidden_layers=3)
            model = _MoeBackbone(cfg)
            assert isinstance(model.moe_runtime, _MoeRt), (
                "moe_runtime must auto-init on TransformerBackbone with MoE blocks"
            )
            custom_rt = _Rt()
            model.moe_runtime.ep_runtime = custom_rt
            raw_b0, raw_b1, raw_b2 = (model.layers[k].block for k in ("0", "1", "2"))
            raw_d0 = model.draft_blocks[0].block

            fsdp_cfg = FSDPConfig(param_dtype=torch.bfloat16, reduce_dtype=torch.float32, recompute_ratio=0.0)
            model.fully_shard(fsdp_cfg, materialize_device="cpu")
            expected_order = [raw_b0, raw_b1, raw_b0, raw_b2, raw_d0]
            assert len(custom_rt.shard_blocks) == len(expected_order)
            assert all(a is b for a, b in zip(custom_rt.shard_blocks, expected_order))
            assert len(custom_rt.registered_blocks) == len(expected_order)

            dev = model.layers["0"].lin.weight.device
            ids = torch.randint(2, 30, (1, 6), device=dev)
            seq_ctx = SequenceContext.from_input_ids((ids,), device=dev)
            seq_ctx.inputs_embeds = torch.randn(
                1, 6, cfg.hidden_size, device=dev, dtype=model.layers["0"].lin.weight.dtype
            )
            model(seq_ctx, None)
            model.scale_and_reduce_grad()
            assert "prepare_forward" in custom_rt.calls
            assert "scale_and_reduce_grad" in custom_rt.calls
            assert "register_moe_blocks" in custom_rt.calls and "shard_and_attach" in custom_rt.calls

    def test_domino_legacy_mtp_zloss_attached_to_main_loss(self):
        # 验证 Domino 草稿头经 DraftHead.forward_draft 接入 aux_loss，z_loss 挂载到草稿激活使 mtp_loss 梯度回传 router_logits
        from xtuner.v1.loss import ZLossConfig
        from xtuner.v1.model.core.backbone import MoEModelOutputs

        class _ToyLmHead(nn.Module):
            def forward(self, h, loss_ctx):
                return h.square().mean(), (h, None)

        class _DraftStub(DraftHead):
            def __init__(self) -> None:
                super().__init__()
                self.w = nn.Parameter(torch.tensor(0.7))
                self.logits_ref: torch.Tensor | None = None

            def iter_stages(self) -> list[nn.Module]:
                return []

            def forward_draft(
                self,
                *,
                hidden_states,
                seq_ctx,
                loss_ctx,
                draft_context,
                embed_tokens,
                target_norm,
                lm_head,
                rotary_emb,
                position_embeddings,
                aux_loss=None,
                return_router_logits: bool = False,
            ) -> DraftHeadOutput:
                total_loss: torch.Tensor | None = None
                for mb, h in enumerate(hidden_states):
                    logits = (self.w * h[..., 0:1].expand(-1, -1, 4)).reshape(-1, 4) + torch.tensor(
                        [0.0, 0.3, -0.2, 0.5]
                    )
                    logits.retain_grad()
                    self.logits_ref = logits
                    weights = torch.softmax(logits, dim=-1)
                    topk = torch.argmax(logits, dim=-1, keepdim=True)
                    if aux_loss is not None:
                        z_ctx = loss_ctx[mb].get("z_loss") if isinstance(loss_ctx, list) else None
                        h = aux_loss.accumulate(
                            selected_router_weights=weights,
                            selected_router_logits=logits,
                            selected_experts=topk,
                            hidden_states=h,
                            balancing_ctx=None,
                            z_ctx=z_ctx,
                            num_tokens_local=h.shape[0] * h.shape[1],
                            n_routed_experts=4,
                            num_experts_per_tok=1,
                        )
                    loss, _ = lm_head(h, None)
                    total_loss = loss if total_loss is None else total_loss + loss
                return DraftHeadOutput(loss=total_loss)

        class _MtpBackbone(_TinyBackbone):
            def _build_optional_mtp_block(self, config):
                return _DraftStub()

        cfg = _dense_cfg(
            num_hidden_layers=2,
            mtp_config=MTPConfig(num_layers=1, frozen=False, share_weights=False, loss_scaling_factor=0.5),
        )
        model = _MtpBackbone(cfg, rotary_kind="single")
        model.lm_head = _ToyLmHead()
        model.aux_loss = AuxLossConfig(n_routed_experts=4, num_experts_per_tok=1).build()
        model.moe_runtime = MoERuntime()
        z_cfg = ZLossConfig(z_loss_alpha=1.0, z_loss_global_average=False)

        ids = torch.randint(2, 30, (1, 6))
        ctx0 = SequenceContext.from_input_ids((ids,), device="cpu")
        ctx1 = SequenceContext.from_input_ids((ids + 1,), device="cpu")
        loss_ctx_list = [
            {
                "lm": None,
                "balancing": None,
                "z_loss": z_cfg.build(),
                "mtp": None,
                "mtp_e2e_tv": None,
            }
            for _ in range(2)
        ]
        out = model([ctx0, ctx1], loss_ctx_list)
        assert isinstance(out, MoEModelOutputs)
        assert out.mtp_loss is not None
        out.mtp_loss.backward()
        assert model.mtp_block.logits_ref is not None and model.mtp_block.logits_ref.grad is not None, (
            "mtp_router_logits must receive gradient from the z-loss hook on draft activations"
        )
        assert model.mtp_block.logits_ref.grad.abs().sum() > 0

    def test_ep_execution_runtime_five_stages_destroy_and_four_method_compat(self):
        # 验证 EPExecutionRuntime 5 阶段含 destroy() 回调、DefaultEPExecutionRuntime/MoERuntime 清理及旧 4 方法子类默认 no-op 兼容
        from xtuner.v1.model.core.moe_runtime import DefaultEPExecutionRuntime
        from xtuner.v1.module.decoder_layer.moe_ffn import MoEFFNConfig

        class _LegacyFourMethodRt(EPExecutionRuntime):
            def register_moe_blocks(self, blocks):
                pass

            def shard_and_attach(self, model, fsdp_config, **kwargs):
                pass

            def prepare_forward(self, seq_ctx):
                pass

            def scale_and_reduce_grad(self, model):
                pass

        class _FiveStageRt(EPExecutionRuntime):
            def __init__(self) -> None:
                self.calls: list[str] = []

            def register_moe_blocks(self, blocks):
                self.calls.append("register_moe_blocks")

            def shard_and_attach(self, model, fsdp_config, **kwargs):
                self.calls.append("shard_and_attach")

            def prepare_forward(self, seq_ctx):
                self.calls.append("prepare_forward")

            def scale_and_reduce_grad(self, model):
                self.calls.append("scale_and_reduce_grad")

            def destroy(self) -> None:
                self.calls.append("destroy")

        class _SingleMoEBackbone(_TinyBackbone):
            def __init__(self, cfg):
                super().__init__(cfg)
                self.moe_ffn = MoEFFNConfig(
                    hidden_size=cfg.hidden_size,
                    moe_intermediate_size=cfg.hidden_size,
                    n_routed_experts=4,
                    num_experts_per_tok=2,
                    router_config=GreedyRouterConfig(
                        scoring_func="softmax", router_scaling_factor=1.0, norm_topk_prob=True
                    ),
                ).build()
                self.moe_runtime = MoERuntime(ep_size=1)
                self.moe_runtime.validate_ep_divisibility(self)

        model = _SingleMoEBackbone(_dense_cfg(num_hidden_layers=1))
        assert isinstance(model.moe_runtime, MoERuntime)
        assert isinstance(model.moe_runtime.ep_runtime, DefaultEPExecutionRuntime)
        assert len(model.moe_runtime.ep_runtime.blocks) == 1
        assert len(model.moe_runtime.ep_runtime.exec_order) == 1

        # 挂载 step 级 recv_tokens_hook 后执行 destroy_runtime_resources 应清空状态、摘除钩子且幂等
        model.moe_runtime._ep_recv_tokens = [4, 8]
        model.moe_runtime.set_recv_tokens_hook(model.moe_runtime._record_ep_recv_tokens, model)
        assert model.moe_ffn.recv_tokens_hook is not None
        model.destroy_runtime_resources()
        model.destroy_runtime_resources()
        assert model.moe_runtime._ep_recv_tokens is None
        assert model.moe_ffn.recv_tokens_hook is None
        assert model.moe_runtime.ep_runtime.blocks == []
        assert model.moe_runtime.ep_runtime.exec_order == []

        # 旧 4 方法子类未覆写 destroy() 时默认 no-op 不报错
        model.moe_runtime.ep_runtime = _LegacyFourMethodRt()
        model.destroy_runtime_resources()

        # 5 阶段子类覆写 destroy() 时经 model.destroy_runtime_resources() 收到 destroy 回调
        five_rt = _FiveStageRt()
        model.moe_runtime.ep_runtime = five_rt
        model.moe_runtime.validate_ep_divisibility(model)
        five_rt.prepare_forward(SequenceContext.from_input_ids((torch.ones(1, 4, dtype=torch.long),), device="cpu"))
        model.scale_and_reduce_grad()
        model.destroy_runtime_resources()
        assert five_rt.calls == ["register_moe_blocks", "prepare_forward", "scale_and_reduce_grad", "destroy"]

    def test_destroy_runtime_resources_cascades_compose_and_preserves_device_mesh(self):
        # 验证 BaseComposeModel.destroy_runtime_resources 级联全部非 None 塔释放，且严禁销毁 get_device_mesh 缓存通信组
        import torch.distributed as dist

        from xtuner.v1.model.core import (
            BaseComposeConfig,
            BaseComposeModel,
            BaseModel,
            TowerSpec,
            XTunerBaseModelConfig,
        )
        from xtuner.v1.utils.dist_utils import get_device_mesh

        events: list[str] = []

        class _TrackedRt(EPExecutionRuntime):
            def register_moe_blocks(self, blocks):
                pass

            def shard_and_attach(self, model, fsdp_config, **kwargs):
                pass

            def prepare_forward(self, seq_ctx):
                pass

            def scale_and_reduce_grad(self, model):
                pass

            def destroy(self) -> None:
                events.append("language_ep_destroy")

        class _TrackedVision(BaseModel):
            def destroy_runtime_resources(self) -> None:
                events.append("vision_destroy")

        class _TrackedVisionCfg(XTunerBaseModelConfig):
            def build(self) -> _TrackedVision:
                return _TrackedVision(self)

        class _TrackedLangCfg(XTunerBaseModelConfig):
            def build(self) -> _TinyBackbone:
                m = _TinyBackbone(_dense_cfg(num_hidden_layers=1))
                m.moe_runtime = MoERuntime(ep_runtime=_TrackedRt())
                return m

        class _TrackedCompose(BaseComposeModel):
            def __init__(self, cfg: BaseComposeConfig) -> None:
                BaseModel.__init__(self, cfg)
                self.language_model = cfg.text_config.build()
                self.vision_tower = cfg.vision_config.build()
                self.multi_modal_projector = None

            def named_towers(self) -> tuple[TowerSpec, ...]:
                return (
                    TowerSpec("language_model", self.language_model, "model-lang", is_language=True),
                    TowerSpec("vision_tower", self.vision_tower, "model-vision"),
                    TowerSpec("multi_modal_projector", None, "model-proj"),
                )

        with _gloo_1rank():
            mesh = get_device_mesh("cpu", (1,), mesh_dim_names=("test_ep_destroy_preserve",))
            compose = _TrackedCompose(
                BaseComposeConfig(
                    vision_config=_TrackedVisionCfg(compile_cfg=False),
                    projector_config=_TrackedVisionCfg(compile_cfg=False),
                    text_config=_TrackedLangCfg(compile_cfg=False),
                    compile_cfg=False,
                )
            )
            compose.destroy_runtime_resources()
            assert events == ["language_ep_destroy", "vision_destroy"]
            # 硬不变量：get_device_mesh 缓存通信组保持原实例且集合通信仍可用
            assert dist.is_initialized()
            same_mesh = get_device_mesh("cpu", (1,), mesh_dim_names=("test_ep_destroy_preserve",))
            assert same_mesh is mesh
            probe = torch.tensor([1.0])
            dist.all_reduce(probe, group=same_mesh.get_group())
            assert probe.item() == 1.0


class TestIsMoEDecouplingAndCastPolicy:
    """self.is_moe 与 aux_loss 解耦、纯 TransformerConfig 混插 MoE 层及
    FSDPCastPolicyModule 契约测试。"""

    def test_moe_without_aux_loss_returns_moe_outputs_and_router_logits(self) -> None:
        # 回归：aux_loss_cfg=None 的 MoE 模型在单批与 Domino 下均返回 MoEModelOutputs 与 router_logits（改前会静默退化并丢路由）
        # 示例:
        #   MoEConfig(aux_loss_cfg=None, n_routed_experts=4, num_hidden_layers=2)
        #   single(T=6) -> isinstance(MoEModelOutputs), router_logits["layer0"].shape == (1, 6, 4), tokens_per_expert_global is None
        #   domino(2x6) -> isinstance(MoEModelOutputs), router_logits["layer0"].shape == (1, 2, 6, 4)
        from xtuner.v1.model.core.backbone import MoE
        from xtuner.v1.model.core.outputs import MoEModelOutputs
        from xtuner.v1.model.core.types import MoEConfig
        from xtuner.v1.ops.base import OpBackendConfig

        cfg = MoEConfig(  # type: ignore[call-arg]
            vocab_size=32,
            max_position_embeddings=64,
            eos_token_id=1,
            pad_token_id=0,
            num_hidden_layers=2,
            hidden_size=16,
            intermediate_size=32,
            moe_intermediate_size=16,
            rms_norm_eps=1e-5,
            hidden_act="silu",
            attention=MHAConfig(num_attention_heads=2, num_key_value_heads=2, head_dim=8, attn_impl="eager_attention"),
            n_routed_experts=4,
            n_shared_experts=0,
            num_experts_per_tok=2,
            first_k_dense_replace=0,
            router=GreedyRouterConfig(scoring_func="softmax", norm_topk_prob=True, router_scaling_factor=1.0),
            aux_loss_cfg=None,
            balancing_loss_cfg=None,
            z_loss_cfg=None,
            compile_cfg=False,
            op_cfg=OpBackendConfig(group_gemm="torch", moe_permute="torch"),
        )
        model = MoE(cfg)
        assert model.is_moe is True
        assert model.aux_loss is None

        ids = cast(torch.LongTensor, torch.randint(1, 30, (1, 6), dtype=torch.long))
        seq_ctx = SequenceContext.from_input_ids((ids,), device="cpu")
        out_single = model(seq_ctx, None, return_router_logits=True)
        assert isinstance(out_single, MoEModelOutputs)
        assert out_single.tokens_per_expert_global is None
        assert out_single.router_logits is not None
        assert set(out_single.router_logits) == {"layer0", "layer1"}
        assert out_single.router_logits["layer0"].shape == (1, 6, 4)

        out_domino = model([seq_ctx, seq_ctx], [{}, {}], return_router_logits=True)
        assert isinstance(out_domino, MoEModelOutputs)
        assert out_domino.tokens_per_expert_global is None
        assert out_domino.router_logits is not None
        assert set(out_domino.router_logits) == {"layer0", "layer1"}
        assert out_domino.router_logits["layer0"].shape == (1, 2, 6, 4)

        # post_micro_batch_forward 在无 tokens_per_expert_global 时安全跳过 maxvio 而不崩溃
        post = model.post_micro_batch_forward([out_single])
        assert "maxvio" not in post["logs_info"]

    def test_plain_transformer_config_with_moe_layer_and_fsdp_cast_policy_protocol(self) -> None:
        # 验证合成 TransformerConfig 混插 MoE 层时 is_moe=True 且 fsdp_block_groups 保留末层不重计算，FSDPCastPolicyModule 核心契约正确
        from torch.distributed.fsdp import MixedPrecisionPolicy

        from xtuner.v1.model.core.precision import FSDPCastPolicyModule
        from xtuner.v1.module.decoder_layer import (
            DecoderLayerContract,
            MoEFFNConfig,
            StandardDecoderLayer,
        )
        from xtuner.v1.ops.base import OpBackendConfig

        class _MixedMoEBackbone(TransformerBackbone):
            def build_layers(self, config: Any) -> nn.ModuleDict:
                moe_mlp = MoEFFNConfig(
                    hidden_size=config.hidden_size,
                    moe_intermediate_size=16,
                    n_routed_experts=4,
                    num_experts_per_tok=2,
                    router_config=GreedyRouterConfig(
                        scoring_func="softmax", norm_topk_prob=True, router_scaling_factor=1.0
                    ),
                ).build(layer_idx=0, op_cfg=OpBackendConfig(group_gemm="torch", moe_permute="torch"))
                layer0 = StandardDecoderLayer(layer_idx=0, attention=None, mlp=moe_mlp)
                layer1 = self._build_decoder_layer(config, 1, "full_attention", is_moe=False)
                return nn.ModuleDict({"0": layer0, "1": layer1})

        cfg = _dense_cfg(num_hidden_layers=2)
        assert not hasattr(cfg, "ep_size")
        mixed = _MixedMoEBackbone(cfg)
        assert mixed.is_moe is True
        assert mixed.moe_runtime is not None
        # MoE 末层保留不重计算语义（纯 Dense ratio=1.0 会重计算全部层）
        ac_indices = mixed.fsdp_block_groups(FSDPConfig(recompute_ratio=1.0))[0].recompute_block_indices
        assert ac_indices == frozenset({0})

        # 核心合成类 ClassVar 契约与 FSDPCastPolicyModule 协议校验（具体家族类断言见各家族测试文件）
        assert DecoderLayerContract.fsdp_cast_forward_inputs is True
        assert StandardDecoderLayer.fsdp_cast_forward_inputs is True

        class _NoCastLayer(DecoderLayerContract):
            fsdp_cast_forward_inputs = False

        no_cast = _NoCastLayer()
        plain_linear = nn.Linear(8, 8)
        assert isinstance(no_cast, FSDPCastPolicyModule)
        assert isinstance(mixed.layers["0"], FSDPCastPolicyModule)
        assert not isinstance(plain_linear, FSDPCastPolicyModule)

        mixed.precision.set_default_mp_policy(
            MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
        )
        layer0 = cast(nn.Module, mixed.layers["0"])
        assert mixed.precision.mp_policy(layer0).cast_forward_inputs is True
        assert mixed.precision.mp_policy(no_cast).cast_forward_inputs is False
        assert mixed.precision.mp_policy(plain_linear).cast_forward_inputs is True
        mixed.precision.pin_unit(no_cast)
        pinned_mp = mixed.precision.mp_policy(no_cast)
        assert pinned_mp.param_dtype == torch.float32 and pinned_mp.cast_forward_inputs is False

    def test_d2_router_logits_contract_and_f5_update_bias_frozen_hetero_mtp(self) -> None:
        # 验证 D2/F5.1/F6.1：MoERuntime 零反向指针；MoEModelOutputs/DraftHeadOutput 移除 router_weights 且 router_logits 为 3D/4D detached；
        # freeze_backbone=True + 异构专家 MTPBlock (主干8专家/MTP4专家) 下 update_bias 保持冻结主干 bias 不变并正确更新可训练 MTP bias（零 IndexError）。
        from xtuner.v1.model.core.backbone import MoE, MoEModelOutputs
        from xtuner.v1.model.core.types import MoEConfig
        from xtuner.v1.module.decoder_layer import MoEFFNConfig, StandardDecoderLayer
        from xtuner.v1.module.mtp import MTPConfig
        from xtuner.v1.module.rms_norm import RMSNormConfig
        from xtuner.v1.module.router import NoAuxRouter, NoAuxRouterConfig
        from xtuner.v1.ops.base import OpBackendConfig

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        class _HeteroMTPMoE(MoE):
            def build_mtp_block(self, config: Any) -> DraftHead:
                assert config.mtp_config is not None
                mtp_router = NoAuxRouterConfig(
                    scoring_func="sigmoid",
                    router_scaling_factor=1.0,
                    norm_topk_prob=True,
                    n_group=1,
                    topk_group=1,
                    router_bias_update_speed=0.05,
                )

                def _build_hetero_layer(offset: int) -> StandardDecoderLayer:
                    mlp = MoEFFNConfig(
                        hidden_size=config.hidden_size,
                        moe_intermediate_size=16,
                        n_routed_experts=4,
                        num_experts_per_tok=2,
                        router_config=mtp_router,
                    ).build(layer_idx=config.num_hidden_layers + offset, op_cfg=config.op_cfg)
                    return StandardDecoderLayer(
                        layer_idx=config.num_hidden_layers + offset,
                        attention=None,
                        mlp=mlp,
                        post_attention_layernorm=RMSNormConfig(
                            hidden_size=config.hidden_size, eps=config.rms_norm_eps
                        ).build(op_cfg=config.op_cfg),
                    )

                return config.mtp_config.build(config, build_decoder_layer=_build_hetero_layer, op_cfg=config.op_cfg)

        torch.manual_seed(17)
        router_cfg = NoAuxRouterConfig(
            scoring_func="sigmoid",
            router_scaling_factor=1.0,
            norm_topk_prob=True,
            n_group=1,
            topk_group=1,
            router_bias_update_speed=0.05,
        )
        cfg = MoEConfig(  # type: ignore[call-arg]
            vocab_size=32,
            max_position_embeddings=32,
            pad_token_id=0,
            eos_token_id=2,
            num_hidden_layers=2,
            hidden_size=16,
            intermediate_size=32,
            rms_norm_eps=1e-6,
            attention=MHAConfig(num_attention_heads=2, num_key_value_heads=2, head_dim=8, attn_impl="torch"),
            n_routed_experts=8,
            n_shared_experts=0,
            num_experts_per_tok=2,
            moe_intermediate_size=16,
            first_k_dense_replace=0,
            router=router_cfg,
            aux_loss_cfg=AuxLossConfig(n_routed_experts=8, num_experts_per_tok=2),
            balancing_loss_cfg=None,
            z_loss_cfg=None,
            freeze_backbone=True,
            mtp_config=MTPConfig(num_layers=1, frozen=False, share_weights=False),
            compile_cfg=False,
            op_cfg=OpBackendConfig(group_gemm="torch", moe_permute="torch", rms_norm="torch"),
        )
        model = _HeteroMTPMoE(cfg).to(device=device)
        # F6.1: MoERuntime 零反向指针
        assert model.moe_runtime is not None
        assert "_model" not in model.moe_runtime.__dict__
        assert "model" not in inspect.signature(MoERuntime.__init__).parameters
        # D2: 输出模型不再暴露跨层 router_weights 字段
        assert "router_weights" not in MoEModelOutputs.model_fields
        assert "router_weights" not in DraftHeadOutput._fields

        for module in model.modules():
            if isinstance(module, NoAuxRouter):
                module.reset_router_buffers()

        ids = cast(torch.LongTensor, torch.randint(1, 30, (1, 6), dtype=torch.long, device=device))
        seq_ctx = SequenceContext.from_input_ids((ids,), device=device)
        loss_ctx_single = model.build_loss_ctx_batch([{"seq_ctx": seq_ctx, "shifted_labels": ids.clone()}])[0]

        out_single = model(seq_ctx, loss_ctx_single, return_router_logits=True)
        assert isinstance(out_single, MoEModelOutputs)
        assert out_single.router_logits is not None
        assert out_single.router_logits["layer0"].shape == (1, 6, 8)
        assert out_single.router_logits["mtp_layer0"].shape == (1, 6, 4)
        assert all(not t.requires_grad for t in out_single.router_logits.values())

        # Domino 路径 router_logits 为 4D [1, M, S, E] 且全部 detached
        loss_ctx_domino = model.build_loss_ctx_batch(
            [{"seq_ctx": seq_ctx, "shifted_labels": ids.clone()}, {"seq_ctx": seq_ctx, "shifted_labels": ids.clone()}]
        )
        out_domino = model([seq_ctx, seq_ctx], loss_ctx_domino, return_router_logits=True)
        assert isinstance(out_domino, MoEModelOutputs) and out_domino.router_logits is not None
        assert out_domino.router_logits["layer0"].shape == (1, 2, 6, 8)
        assert out_domino.router_logits["mtp_layer0"].shape == (1, 2, 6, 4)
        assert all(not t.requires_grad for t in out_domino.router_logits.values())

        # F5.1: 冻结主干 bias 不被 update_bias 修改；异构 4 专家可训练 MTP bias 正常更新且无 IndexError
        backbone_biases = [
            cast(NoAuxRouter, cast(Any, layer).mlp.gate.router).e_score_correction_bias.clone()
            for layer in model.layers.values()
        ]
        mtp_router = cast(NoAuxRouter, cast(Any, model.mtp_block).layers[0].decoder_layer.mlp.gate.router)
        mtp_bias_before = mtp_router.e_score_correction_bias.clone()

        model.post_micro_batch_forward([out_single])

        for layer, before in zip(model.layers.values(), backbone_biases):
            after = cast(NoAuxRouter, cast(Any, layer).mlp.gate.router).e_score_correction_bias
            assert torch.equal(after, before), "frozen backbone router bias must not be mutated"
        assert not torch.equal(mtp_router.e_score_correction_bias, mtp_bias_before), (
            "trainable hetero-expert MTP router bias must be updated"
        )


class TestDominoMixedInputsAndDenseNonzero:
    """Domino 混合输入逐条解析与 Dense 热路径零 ``aten::nonzero`` 公开行为测试。"""

    @staticmethod
    def _tiny_dense_cfg() -> TransformerConfig:
        return _dense_cfg(num_hidden_layers=1)

    @pytest.mark.parametrize("embed_index", [0, 1])
    def test_domino_mixed_embeds_and_ids_matches_single_micro_batch(self, embed_index: int) -> None:
        # 两条微批仅 embed_index 条带可微外部向量：Domino 两路输出均与单跑一致，且 external 梯度非零并与单跑一致
        torch.manual_seed(123)
        model = self._tiny_dense_cfg().build()
        model.init_weights()
        batch = [SequenceContext.from_input_ids((torch.tensor([[1, 2, 3, 4]]),), device="cpu") for _ in range(2)]
        external = torch.randn(1, 4, 16, requires_grad=True)
        batch[embed_index].inputs_embeds = cast(torch.FloatTensor, external)

        expected_embeds = model(batch[embed_index]).logits
        ref_grad = torch.autograd.grad(expected_embeds.sum(), external)[0]
        assert ref_grad.norm() > 0
        expected_ids = model(batch[1 - embed_index]).logits

        domino_logits = model(batch, [{}, {}]).logits.chunk(2, dim=1)
        torch.testing.assert_close(domino_logits[embed_index], expected_embeds)
        torch.testing.assert_close(domino_logits[1 - embed_index], expected_ids)
        domino_logits[embed_index].sum().backward()
        assert external.grad is not None and external.grad.norm() > 0
        torch.testing.assert_close(external.grad, ref_grad)

    def test_dense_forward_has_zero_aten_nonzero(self) -> None:
        # I7：Dense 前向+反向不再派发 aten::nonzero；带 aux_loss 的 MoE 仍走 nonzero 统计非填充 token（对照）
        from torch.utils._python_dispatch import TorchDispatchMode

        from xtuner.v1.loss import AuxLossConfig
        from xtuner.v1.model.core import MoEConfig
        from xtuner.v1.module.router import NoAuxRouterConfig
        from xtuner.v1.ops.base import OpBackendConfig

        class _NonzeroCounter(TorchDispatchMode):
            def __init__(self) -> None:
                super().__init__()
                self.count = 0

            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                if getattr(func, "_overloadpacket", func) is torch.ops.aten.nonzero:
                    self.count += 1
                return func(*args, **(kwargs or {}))

        torch.manual_seed(7)
        dense = self._tiny_dense_cfg().build()
        dense.init_weights()
        ctx = SequenceContext.from_input_ids((torch.tensor([[1, 2, 3, 4]]),), device="cpu")
        counter = _NonzeroCounter()
        with counter:
            dense(ctx, None).logits.sum().backward()
        assert counter.count == 0

        moe_cfg = MoEConfig(  # type: ignore[call-arg]
            vocab_size=32,
            max_position_embeddings=64,
            eos_token_id=1,
            pad_token_id=0,
            num_hidden_layers=1,
            hidden_size=16,
            intermediate_size=32,
            rms_norm_eps=1e-5,
            hidden_act="silu",
            compile_cfg=False,
            attention=MHAConfig(num_attention_heads=2, num_key_value_heads=2, head_dim=8, attn_impl="eager_attention"),
            moe_intermediate_size=16,
            n_routed_experts=4,
            n_shared_experts=0,
            num_experts_per_tok=2,
            first_k_dense_replace=0,
            op_cfg=OpBackendConfig(group_gemm="torch", moe_permute="torch", rms_norm="torch"),
            aux_loss_cfg=AuxLossConfig(n_routed_experts=4, num_experts_per_tok=2),
            router=NoAuxRouterConfig(
                scoring_func="sigmoid", norm_topk_prob=True, router_scaling_factor=1.0, n_group=1, topk_group=1
            ),
        )
        moe = moe_cfg.build()
        moe.init_weights()
        moe_counter = _NonzeroCounter()
        moe_ctx = SequenceContext.from_input_ids((torch.tensor([[1, 1, 1, 1]]),), device="cpu")
        with moe_counter:
            moe(moe_ctx, None)
        assert moe_counter.count > 0


class TestMoEDeviceContextAndCPUBuild:
    """F1 核心合成 MoEConfig 的 Meta 零 CUDA 初始化与无补丁 CPU 前反向行为测试。"""

    @staticmethod
    def _moe_cfg(**overrides: Any) -> Any:
        from xtuner.v1.loss import AuxLossConfig
        from xtuner.v1.model.core.types import MoEConfig
        from xtuner.v1.module.router import NoAuxRouterConfig
        from xtuner.v1.ops.base import OpBackendConfig

        cfg_kwargs: dict[str, Any] = dict(
            vocab_size=32,
            max_position_embeddings=64,
            eos_token_id=1,
            pad_token_id=0,
            num_hidden_layers=2,
            hidden_size=16,
            intermediate_size=32,
            rms_norm_eps=1e-5,
            hidden_act="silu",
            compile_cfg=False,
            attention=MHAConfig(num_attention_heads=2, num_key_value_heads=2, head_dim=8, attn_impl="eager_attention"),
            moe_intermediate_size=16,
            n_routed_experts=4,
            n_shared_experts=0,
            num_experts_per_tok=2,
            first_k_dense_replace=0,
            op_cfg=OpBackendConfig(group_gemm="torch", moe_permute="torch", rms_norm="torch"),
            aux_loss_cfg=AuxLossConfig(n_routed_experts=4, num_experts_per_tok=2),
            router=NoAuxRouterConfig(
                scoring_func="sigmoid", norm_topk_prob=True, router_scaling_factor=1.0, n_group=1, topk_group=1
            ),
        )
        cfg_kwargs.update(overrides)
        return MoEConfig(**cfg_kwargs)

    def test_moe_config_meta_device_and_cuda_init(self) -> None:
        # 验证核心 MoEConfig meta 构建参数与持久 buffer 全 meta 且无 CUDA 张量，新子进程 meta 构建不初始化 CUDA
        with torch.device("meta"):
            model = self._moe_cfg(moe_bias=True).build()
        assert list(model.parameters()) and all(p.is_meta for p in model.parameters())
        assert all(t.is_meta for t in model.state_dict().values())
        assert all(not t.is_cuda for t in (*model.parameters(), *model.buffers()))
        assert model.rotary_emb.inv_freq.device.type == "cpu"

        repo_root = Path(__file__).resolve().parents[3]
        script = r"""
import torch
from xtuner.v1.model.core.types import MoEConfig
from xtuner.v1.module.attention import MHAConfig
from xtuner.v1.module.router.noaux_router import NoAuxRouterConfig
from xtuner.v1.ops.base import OpBackendConfig

assert not torch.cuda.is_initialized()
with torch.device("meta"):
    cfg = MoEConfig(
        vocab_size=32, max_position_embeddings=64, eos_token_id=1, pad_token_id=0, num_hidden_layers=2,
        hidden_size=16, intermediate_size=32, moe_intermediate_size=16, rms_norm_eps=1e-5, hidden_act="silu",
        n_routed_experts=4, n_shared_experts=0, num_experts_per_tok=2, first_k_dense_replace=0,
        compile_cfg=False, attention=MHAConfig(num_attention_heads=2, num_key_value_heads=2, head_dim=8, attn_impl="eager_attention"),
        op_cfg=OpBackendConfig(group_gemm="torch", moe_permute="torch", rms_norm="torch"),
        router=NoAuxRouterConfig(scoring_func="sigmoid", norm_topk_prob=True, router_scaling_factor=1.0, n_group=1, topk_group=1),
    )
    m = cfg.build()
assert all(p.is_meta for p in m.parameters()) and all(t.is_meta for t in m.state_dict().values())
assert all(not t.is_cuda for t in (*m.parameters(), *m.buffers()))
assert not torch.cuda.is_initialized()
print("MOE_META_CUDA_OK")
"""
        proc = subprocess.run(
            [sys.executable, "-c", script],
            cwd=str(repo_root),
            env=dict(os.environ, PYTHONPATH=str(repo_root)),
            capture_output=True,
            text=True,
            timeout=120,
        )
        assert proc.returncode == 0, f"MoE meta subprocess failed:\n{proc.stdout}\n{proc.stderr}"
        assert "MOE_META_CUDA_OK" in proc.stdout

    def test_cpu_moe_forward_backward_without_kernel_shims(self) -> None:
        # 验证默认 CPU 构建（含 moe_bias）在无 histc/repeat_interleave 猴补丁下前反向成功且所有可训练参数梯度非零
        torch.manual_seed(7)
        model = self._moe_cfg(moe_bias=True).build()
        assert next(model.parameters()).device.type == "cpu"
        assert all(t.device.type == "cpu" for t in model.buffers())
        assert torch.count_nonzero(model.rotary_emb.inv_freq) > 0
        model.init_weights()
        ctx = SequenceContext.from_input_ids((torch.tensor([[1, 2, 3, 4]]),), device="cpu")
        out = model(ctx, None)
        out.logits.sum().backward()
        trainable = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
        assert trainable
        for name, p in trainable:
            assert p.grad is not None and torch.isfinite(p.grad).all(), name
            assert p.grad.norm().item() > 0, name
