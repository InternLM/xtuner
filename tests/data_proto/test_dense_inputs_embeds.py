"""Dense.forward inputs_embeds 优先级公开行为测试（8A Stage 1 PR 1.1）。

- TestDenseInputsEmbedsPriority
  - test_dual_field_prefers_inputs_embeds_keeps_input_ids_and_gradients
  - test_input_ids_only_path_matches_embedding_reference
"""

from __future__ import annotations

from typing import cast

import pytest
import torch

from xtuner.v1.data_proto import SequenceContext
from xtuner.v1.model.dense.qwen3 import Qwen3Dense, Qwen3DenseConfig
from xtuner.v1.module.attention import MHAConfig


def _build_tiny_dense() -> Qwen3Dense:
    torch.manual_seed(7)
    cfg = Qwen3DenseConfig(
        vocab_size=128,
        max_position_embeddings=256,
        bos_token_id=1,
        eos_token_id=2,
        pad_token_id=0,
        num_hidden_layers=2,
        hidden_size=64,
        intermediate_size=128,
        rms_norm_eps=1e-6,
        hidden_act="silu",
        attention=MHAConfig(num_attention_heads=4, num_key_value_heads=2, head_dim=16, qk_norm=True),
        compile_cfg=False,
    )
    return cfg.build().cuda().to(torch.bfloat16).eval()


class TestDenseInputsEmbedsPriority:
    """验证 Dense.forward 在 input_ids 与 inputs_embeds 共存时优先消费 inputs_embeds 且不破坏输入。"""

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="MHA flash attention requires CUDA")
    def test_dual_field_prefers_inputs_embeds_keeps_input_ids_and_gradients(self) -> None:
        # 验证双字段共存时优先使用 inputs_embeds、input_ids 原样保留、inputs_embeds 存储不被破坏且梯度非零
        model = _build_tiny_dense()
        seq_len = 10
        ids = cast(torch.LongTensor, torch.randint(3, 100, (1, seq_len), device="cuda", dtype=torch.long))
        base = SequenceContext.from_input_ids((ids,), device="cuda")
        torch.manual_seed(99)
        embeds = cast(
            torch.FloatTensor, torch.randn(1, seq_len, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        )
        embeds_snapshot = embeds.detach().clone()

        dual_ctx = SequenceContext(
            input_ids=ids,
            inputs_embeds=embeds,
            cu_seq_lens_q=base.cu_seq_lens_q,
            cu_seq_lens_k=base.cu_seq_lens_k,
            max_length_q=seq_len,
            max_length_k=seq_len,
            position_ids=base.position_ids,
        )
        out_dual = model(dual_ctx)
        loss = out_dual["logits"].float().square().mean()
        loss.backward()

        assert dual_ctx.input_ids is ids and torch.equal(dual_ctx.input_ids, ids)
        assert torch.equal(embeds.detach(), embeds_snapshot)
        assert embeds.untyped_storage().size() > 0
        assert embeds.grad is not None and torch.isfinite(embeds.grad).all() and embeds.grad.abs().sum() > 0

        with torch.no_grad():
            embeds_only_ctx = dual_ctx.copy(input_ids=None)
            out_embeds_only = model(embeds_only_ctx)
            ids_only = SequenceContext.from_input_ids((ids,), device="cuda")
            out_ids_only = model(ids_only)

        torch.testing.assert_close(out_dual["logits"], out_embeds_only["logits"], rtol=0, atol=0)
        assert not torch.allclose(out_dual["logits"].float(), out_ids_only["logits"].float(), atol=1e-2)

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="MHA flash attention requires CUDA")
    def test_input_ids_only_path_matches_embedding_reference(self) -> None:
        # 验证仅 input_ids 路径仍走 embed_tokens 查表，与手动 embed_tokens 得到的 inputs_embeds 结果一致
        model = _build_tiny_dense()
        ids = cast(torch.LongTensor, torch.randint(3, 100, (1, 8), device="cuda", dtype=torch.long))
        ctx_ids = SequenceContext.from_input_ids((ids,), device="cuda")
        with torch.no_grad():
            out_ids = model(ctx_ids)
            ctx_emb = ctx_ids.copy(input_ids=None, inputs_embeds=model.embed_tokens(ids))
            out_emb = model(ctx_emb)
        torch.testing.assert_close(out_ids["logits"], out_emb["logits"], rtol=0, atol=0)
