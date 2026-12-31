# Copyright (c) OpenMMLab. All rights reserved.
"""MTP DraftHead Domino aux_loss 梯度与 build 覆盖公开行为测试。

- TestMTPDraftHeadDominoAuxLoss  MTPBlock.forward_draft 在 Domino 微批与冻结主干输入下的 aux_loss 梯度与单批尺寸契约。
    - test_domino_aux_loss_grad_flows_to_router_gate_under_frozen_backbone  freeze_backbone 输入无梯度时，Domino 路径的 aux_loss 仍在 lm_head 前挂载并回流到 MTP gate 参数
    - test_single_batch_aux_loss_uses_explicit_router_dimensions  单批路径显式传入 MTP router 的 n_routed_experts/num_experts_per_tok
- TestMTPConfigBuild  MTPConfig.build 支持 mtp_layer_cls/mtp_block_cls 覆盖与虚拟 decoder layer 工厂。
    - test_build_honors_layer_and_block_overrides  自定义 MTPLayer/MTPBlock 子类被用于构建并保持 layers 挂载
"""

from __future__ import annotations

import copy
from typing import Any, cast

import pytest
import torch
from torch import nn

from xtuner.v1.data_proto import SequenceContext
from xtuner.v1.loss import AuxLossConfig, BalancingLossConfig, ZLossConfig
from xtuner.v1.module.decoder_layer.moe_ffn import MoEFFN, MoEFFNConfig
from xtuner.v1.module.decoder_layer.standard_decoder_layer import StandardDecoderLayer
from xtuner.v1.module.mtp import MTPBlock, MTPConfig, MTPLayer
from xtuner.v1.module.rms_norm import RMSNormConfig
from xtuner.v1.module.router import GreedyRouterConfig
from xtuner.v1.ops.base import OpBackendConfig


def _install_cpu_histc(monkeypatch: pytest.MonkeyPatch) -> None:
    """仅替换 PyTorch 外部内核边界 torch.histc 的 CPU int 支持，项目内模块全部走真实路径。"""
    orig_histc = torch.histc

    def _histc_cpu(input: torch.Tensor, bins: int = 100, min: float = 0, max: float = 0) -> torch.Tensor:
        if input.device.type == "cpu":
            idx = input.reshape(-1).long().clamp(0, bins - 1)
            counts = torch.zeros(bins, dtype=torch.float32, device=input.device)
            counts.scatter_add_(0, idx, torch.ones_like(idx, dtype=torch.float32))
            return counts
        return orig_histc(input, bins=bins, min=min, max=max)

    monkeypatch.setattr(torch, "histc", _histc_cpu)


def _build_tiny_moe_mtp_block(hidden_size: int = 8, num_layers: int = 2) -> MTPBlock:
    torch.manual_seed(0)
    mlp = MoEFFNConfig(
        hidden_size=hidden_size,
        moe_intermediate_size=hidden_size,
        n_routed_experts=4,
        num_experts_per_tok=2,
        router_config=GreedyRouterConfig(scoring_func="softmax", router_scaling_factor=1.0, norm_topk_prob=True),
    ).build(layer_idx=0, op_cfg=OpBackendConfig(moe_permute="torch", group_gemm="torch"))
    decoder_layer = StandardDecoderLayer(
        layer_idx=0,
        attention=None,
        mlp=mlp,
        post_attention_layernorm=RMSNormConfig(hidden_size=hidden_size, eps=1e-6).build(),
    )
    mtp_layer = MTPLayer(
        hidden_size=hidden_size,
        rms_norm_eps=1e-6,
        rms_norm_type="default",
        decoder_layer=decoder_layer,
    )
    block = MTPBlock(
        mtp_config=MTPConfig(num_layers=num_layers, share_weights=True, frozen=False),
        mtp_layers=[mtp_layer],
    )
    with torch.no_grad():
        for name, param in block.named_parameters():
            if "norm" in name or "layernorm" in name:
                param.fill_(1.0)
            else:
                param.normal_(0, 0.1)
    return block


class _DummyMTPCtx:
    pass


def _gate_weight(block: MTPBlock) -> nn.Parameter:
    layer = cast(MTPLayer, block.layers[0])
    decoder_layer = cast(StandardDecoderLayer, layer.decoder_layer)
    mlp = cast(MoEFFN, decoder_layer.mlp)
    return cast(nn.Parameter, mlp.gate.weight)


class _SquareMeanLMHead(nn.Module):
    def forward(self, hidden_states: Any, _loss_ctx: Any) -> tuple[torch.Tensor, tuple[torch.Tensor, None]]:
        return hidden_states.square().mean(), (hidden_states, None)


class TestMTPDraftHeadDominoAuxLoss:
    """MTPBlock.forward_draft 的 Domino aux_loss 梯度与单批显式专家维度测试。"""

    def test_domino_aux_loss_grad_flows_to_router_gate_under_frozen_backbone(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # 验证 freeze_backbone 输入无梯度时，Domino 路径 aux_loss 仍挂到 mb0 草稿激活并回流到 MTP gate/router 参数
        _install_cpu_histc(monkeypatch)
        hidden_size = 8
        base_block = _build_tiny_moe_mtp_block(hidden_size=hidden_size, num_layers=2)
        block_plain = copy.deepcopy(base_block)
        block_aux = copy.deepcopy(base_block)

        ids = torch.tensor([[1, 2, 3, 4, 5, 6]])
        seq_ctx = SequenceContext.from_input_ids((cast(torch.LongTensor, ids),), device="cpu")
        hidden_states = [torch.randn(1, 6, hidden_size), torch.randn(1, 6, hidden_size) + 0.1]
        embed_tokens = nn.Embedding(16, hidden_size)
        with torch.no_grad():
            embed_tokens.weight.normal_(0, 0.1)
        lm_head = _SquareMeanLMHead()

        def _run(block: MTPBlock, *, z_alpha: float, bal_alpha: float) -> tuple[torch.Tensor, list[Any]]:
            aux_loss = AuxLossConfig(n_routed_experts=4, num_experts_per_tok=2).build()
            balancing_ctxs = [
                BalancingLossConfig(balancing_loss_alpha=bal_alpha).build() if bal_alpha > 0 else None
                for _ in range(2)
            ]
            z_ctxs = [ZLossConfig(z_loss_alpha=z_alpha, z_loss_global_average=False).build() for _ in range(2)]
            loss_ctx_list = [
                {"mtp": [_DummyMTPCtx(), _DummyMTPCtx()], "balancing": b, "z_loss": z}
                for b, z in zip(balancing_ctxs, z_ctxs)
            ]
            out = block.forward_draft(
                hidden_states=hidden_states,
                seq_ctx=[seq_ctx, seq_ctx],
                loss_ctx=loss_ctx_list,
                draft_context=None,
                embed_tokens=embed_tokens,
                target_norm=nn.Identity(),
                lm_head=lm_head,
                rotary_emb=None,
                position_embeddings=None,
                aux_loss=aux_loss,
                return_router_logits=True,
            )
            assert out.loss is not None
            out.loss.backward()
            return out.loss.detach(), balancing_ctxs

        loss_plain, _ = _run(block_plain, z_alpha=0.0, bal_alpha=0.0)
        loss_aux, balancing_ctxs = _run(block_aux, z_alpha=0.05, bal_alpha=0.01)
        torch.testing.assert_close(loss_plain, loss_aux)

        gate_plain = _gate_weight(block_plain)
        gate_aux = _gate_weight(block_aux)
        assert gate_plain.grad is not None and gate_aux.grad is not None
        plain_norm = gate_plain.grad.norm().item()
        aux_norm = gate_aux.grad.norm().item()
        assert aux_norm > 0 and torch.isfinite(gate_aux.grad).all()
        assert aux_norm > max(plain_norm * 10.0, 1e-3)
        assert balancing_ctxs and all(ctx is not None and ctx.routing_weights_sum_list for ctx in balancing_ctxs)

    def test_single_batch_aux_loss_uses_explicit_router_dimensions(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # 验证单批 forward_draft 显式传入 MTP router 实际 n_routed_experts/num_experts_per_tok，而非沿用 aux_loss 默认配置
        _install_cpu_histc(monkeypatch)
        hidden_size = 8
        block = _build_tiny_moe_mtp_block(hidden_size=hidden_size, num_layers=1)
        seq_ctx = SequenceContext.from_input_ids(
            (cast(torch.LongTensor, torch.tensor([[1, 2, 3, 4, 5, 6]])),), device="cpu"
        )
        hidden_states = torch.randn(1, 6, hidden_size)
        embed_tokens = nn.Embedding(16, hidden_size)
        with torch.no_grad():
            embed_tokens.weight.normal_(0, 0.1)
        # aux_loss 配置故意声明 8 专家，实际 MTP router 仅 4 专家；单批路径必须显式传 4 覆盖默认配置
        aux_loss = AuxLossConfig(n_routed_experts=8, num_experts_per_tok=2).build()
        loss_ctx = {"mtp": [_DummyMTPCtx()], "balancing": None, "z_loss": None}
        out = block.forward_draft(
            hidden_states=hidden_states,
            seq_ctx=seq_ctx,
            loss_ctx=loss_ctx,
            draft_context=None,
            embed_tokens=embed_tokens,
            target_norm=nn.Identity(),
            lm_head=_SquareMeanLMHead(),
            rotary_emb=None,
            position_embeddings=None,
            aux_loss=aux_loss,
        )
        assert out.loss is not None
        _, _, tokens_per_expert = aux_loss.finalize(balancing_ctx=None, z_ctx=None, non_pad_token=6)
        assert (4, 2) in aux_loss.tokens_per_expert_by_spec
        assert (8, 2) not in aux_loss.tokens_per_expert_by_spec
        assert tokens_per_expert.shape == (1, 4)
        out.loss.backward()
        gate_weight = _gate_weight(block)
        assert gate_weight.grad is not None and gate_weight.grad.norm().item() > 0


class TestMTPConfigBuild:
    """MTPConfig.build 覆盖 mtp_layer_cls/mtp_block_cls 的构建契约测试。"""

    def test_build_honors_layer_and_block_overrides(self) -> None:
        # 验证 MTPConfig.build 使用传入的 mtp_layer_cls/mtp_block_cls 且保持 layers 子模块挂载
        class _CustomLayer(MTPLayer):
            pass

        class _CustomBlock(MTPBlock):
            pass

        cfg = MTPConfig(num_layers=2, share_weights=False, frozen=False)
        block = cfg.build(
            hidden_size=8,
            rms_norm_eps=1e-6,
            rms_norm_type="default",
            build_decoder_layer=lambda _idx: nn.Linear(8, 8),
            mtp_layer_cls=_CustomLayer,
            mtp_block_cls=_CustomBlock,
        )
        assert isinstance(block, _CustomBlock) and isinstance(block, MTPBlock)
        assert len(block.layers) == 2
        assert all(isinstance(layer, _CustomLayer) for layer in block.layers)
        assert block.mtp_config is cfg
